//! MCP multi-Server connection management (P2-1): lazy startup + idle reaping + connection pooling.
//!
//! 100+ Servers each holding a dedicated client directly = hundreds of long-lived handles,
//! exhausting memory and file descriptors. This module provides a managed registry:
//!
//! - **Lazy startup**: `register` only records the `ServerSpec`; the first `client(name)` actually
//!   builds the client. The stateless track has no connection state, so construction is infallible.
//! - **Idle reaping**: a background task scans periodically; non-`keep_alive` Servers idle longer than
//!   `max_idle` get `close()`d; stateful Servers marked `keep_alive` are exempt.
//! - **Connection pooling**: `client()` on the same `ManagedServer` is idempotent; later calls reuse
//!   the handle.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_mcp::{ConnectionManager, ServerSpec};
//!
//! let manager = ConnectionManager::new();
//! manager.register(ServerSpec::new("fs", "http://mcp-fs.internal:8080/mcp")).await?;
//! manager.register(ServerSpec::new("db", "http://mcp-db.internal:8080/mcp").keep_alive()).await?;
//!
//! // The client is built lazily, only on first call
//! let client = manager.client("fs").await?;
//! ```

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tokio::sync::RwLock;
use tokio::time::sleep;

use crate::auth::AuthScheme;
use crate::client_stateless::StatelessMcpClient;
use crate::health::{probe_health, BreakerState, CircuitBreaker, HealthStatus, ServerHealth};
use crate::protocol::MCPError;
use crate::tool_client::McpToolClient;
use crate::types::{ListToolsResult, MCPToolDefinition, MCPToolResult};

/// Default idle-reap scan interval.
const DEFAULT_REAP_INTERVAL: Duration = Duration::from_secs(60);

/// Declaration of a single managed Server.
#[derive(Debug, Clone)]
pub struct ServerSpec {
    /// Server name (registry key / tool namespace prefix).
    pub name: String,
    /// Stateless endpoint URL.
    pub url: String,
    /// Stateful-Server flag: not reaped while idle (default false).
    pub keep_alive: bool,
    /// Idle-reap threshold: connections unused beyond this duration are closed to free resources.
    pub max_idle: Duration,
    /// Health-breaker threshold (P2-5): tripped and removed after N consecutive failures (default 3).
    pub max_failures: u32,
    /// Per-server authentication (0.22.4 A16): attached to every request the
    /// lazily-built client sends. `None` sends unauthenticated requests.
    pub auth: Option<AuthScheme>,
}

impl ServerSpec {
    /// Creates a managed Server declaration.
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            keep_alive: false,
            max_idle: Duration::from_secs(300),
            max_failures: 3,
            auth: None,
        }
    }

    /// Marks a stateful Server: not reaped while idle.
    pub fn keep_alive(mut self) -> Self {
        self.keep_alive = true;
        self
    }

    /// Sets the idle-reap threshold.
    pub fn with_max_idle(mut self, max_idle: Duration) -> Self {
        self.max_idle = max_idle;
        self
    }

    /// Sets the health-breaker threshold (P2-5): trips after N consecutive failures, refusing requests until the backoff elapses.
    pub fn with_max_failures(mut self, max_failures: u32) -> Self {
        self.max_failures = max_failures.max(1);
        self
    }

    /// Attaches per-server authentication (A16): the lazily-built client sends
    /// it on every request (e.g. `Authorization: Bearer <token>`).
    pub fn with_auth(mut self, auth: AuthScheme) -> Self {
        self.auth = Some(auth);
        self
    }
}

/// Runtime state of a managed Server: lazy connection + last-used time + health breaker.
struct ManagedServer {
    spec: ServerSpec,
    /// Lazy init: connects only on the first `client()`, reused afterwards.
    client: tokio::sync::Mutex<Option<StatelessMcpClient>>,
    /// Last-used time (basis for idle-reap decisions).
    last_used: tokio::sync::Mutex<Instant>,
    /// Health breaker (P2-5): trips on consecutive failures + exponential backoff retry.
    breaker: tokio::sync::Mutex<CircuitBreaker>,
    /// Time of the last health probe (P2-5).
    last_probe: tokio::sync::Mutex<Option<Instant>>,
}

impl ManagedServer {
    fn new(spec: ServerSpec) -> Self {
        let max_failures = spec.max_failures;
        Self {
            spec,
            client: tokio::sync::Mutex::new(None),
            last_used: tokio::sync::Mutex::new(Instant::now()),
            breaker: tokio::sync::Mutex::new(CircuitBreaker::new(max_failures)),
            last_probe: tokio::sync::Mutex::new(None),
        }
    }

    /// Lazily gets the client: connects on the first call, reuses afterwards; also refreshes the last-used time.
    ///
    /// Breaker gating (P2-5): `Open` with the backoff still running → fast-fail (no more requests to a
    /// broken Server).
    ///
    /// A17: stateless construction is purely local and infallible, so it must
    /// NOT feed the breaker. Feeding it a success here let zero-cost client
    /// churn (`release`/idle-reap → re-acquire) reset the consecutive-failure
    /// count, diluting and delaying the trip of a persistently failing node.
    /// Breaker state moves only on real outcomes: probes ([`ManagedServer::probe`])
    /// and reported call results ([`ConnectionManager::report`]).
    async fn client(&self) -> Result<StatelessMcpClient, MCPError> {
        {
            let mut breaker = self.breaker.lock().await;
            // F-20: gate with `gate_request`, NOT `allow_request`. Acquiring a
            // client here is purely local (stateless construction does no
            // network I/O), so it must neither grant nor consume the half-open
            // probe slot — consuming it without a resolution left
            // `probe_in_flight` stuck true, permanently blocking the recovery
            // probe and blacklisting the server. Only real probe I/O (probe /
            // report outcomes) moves the breaker.
            if !breaker.gate_request() {
                return Err(MCPError::new(
                    -1,
                    format!(
                        "MCP server '{}' is circuit-broken, refusing connections during backoff",
                        self.spec.name
                    ),
                ));
            }
        }
        let mut guard = self.client.lock().await;
        if guard.is_none() {
            log::debug!(
                target: "lc_mcp::connection_manager",
                "server '{}' first use, lazily starting connection",
                self.spec.name
            );
            // Stateless construction is infallible (no handshake): failures
            // surface on the first request and feed the breaker there.
            // A16: attach the per-server auth scheme when the spec declares one.
            let client = match self.spec.auth.clone() {
                Some(auth) => StatelessMcpClient::connect_with_auth(self.spec.url.clone(), auth),
                None => StatelessMcpClient::connect(self.spec.url.clone()),
            };
            *guard = Some(client);
            // A17: no record_success() here — no real request happened yet (see
            // the method docs); the success/failure of the first request feeds
            // the breaker through `probe()` / `ConnectionManager::report()`.
        }
        *self.last_used.lock().await = Instant::now();
        Ok(guard
            .as_ref()
            .ok_or_else(|| MCPError::new(-1, "client not initialized".to_string()))?
            .clone())
    }

    /// Health probe (P2-5): `list_tools` acts as the probe; the result feeds the breaker.
    ///
    /// A17: client acquisition no longer feeds the breaker, so the probe
    /// result recorded here is the only outcome a probe contributes.
    async fn probe(&self) -> Result<(), MCPError> {
        *self.last_probe.lock().await = Some(Instant::now());
        // The probe first needs an immaterial client handle. Because `client()`
        // now gates (not grants), this does not consume the half-open probe.
        let client = match self.client().await {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        // F-20: the probe grant is acquired HERE, right before the network I/O,
        // and resolved by the record below — so exactly one concurrent probe
        // does I/O in the half-open window, and a grant is never left dangling.
        let granted = {
            let mut breaker = self.breaker.lock().await;
            breaker.allow_request()
        };
        if !granted {
            return Err(MCPError::new(
                -1,
                format!(
                    "MCP server '{}' has no free probe slot (backoff running or a probe already in flight)",
                    self.spec.name
                ),
            ));
        }
        let result = probe_health(&client).await;
        let mut breaker = self.breaker.lock().await;
        if result.is_ok() {
            breaker.record_success();
        } else {
            breaker.record_failure();
        }
        result
    }

    /// Derives the current health status from the breaker (P2-5).
    async fn status(&self) -> HealthStatus {
        self.breaker.lock().await.health_status()
    }

    /// Idle duration (since the last use).
    async fn idle_duration(&self) -> Duration {
        self.last_used.lock().await.elapsed()
    }

    /// Closes the connection and releases the client (idle reap / explicit deactivation). No-op if not connected.
    async fn close(&self) -> Result<(), MCPError> {
        let mut guard = self.client.lock().await;
        if let Some(client) = guard.take() {
            let result = client.close().await;
            // Reset the timer after release so it isn't counted twice in the same reap round.
            *self.last_used.lock().await = Instant::now();
            result
        } else {
            Ok(())
        }
    }
}

/// MCP multi-Server connection manager.
///
/// `register` lazily records → `client(name)` connects on first call → background idle reaping.
/// On `Drop`, sends a shutdown signal to the reaper task, which then exits.
pub struct ConnectionManager {
    /// Registry: name → managed Server.
    servers: Arc<RwLock<HashMap<String, Arc<ManagedServer>>>>,
    /// Idle-reap scan interval.
    _reap_interval: Duration,
    /// Reaper-task shutdown signal; sent on `shutdown()` or Drop.
    shutdown_tx: watch::Sender<bool>,
}

impl Default for ConnectionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectionManager {
    /// Creates the connection manager, starting the background idle-reap task.
    pub fn new() -> Self {
        Self::with_reap_interval(DEFAULT_REAP_INTERVAL)
    }

    /// Creates the connection manager with a custom reap scan interval.
    pub fn with_reap_interval(reap_interval: Duration) -> Self {
        let servers = Arc::new(RwLock::new(HashMap::new()));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let reaper_servers = servers.clone();
        let mut reaper_shutdown = shutdown_rx;
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    // Exits on a shutdown signal (false→managed) or when the sender is dropped (Closed → Err).
                    changed = reaper_shutdown.changed() => {
                        if changed.is_err() || *reaper_shutdown.borrow() {
                            break;
                        }
                    }
                    _ = sleep(reap_interval) => {
                        reap_idle(&reaper_servers).await;
                    }
                }
            }
        });

        Self {
            servers,
            _reap_interval: reap_interval,
            shutdown_tx,
        }
    }

    /// Registers a managed Server (lazily; no connection yet).
    ///
    /// Re-registering the same name returns an error, preventing accidental overwrite.
    pub async fn register(&self, spec: ServerSpec) -> Result<(), MCPError> {
        let mut map = self.servers.write().await;
        if map.contains_key(&spec.name) {
            return Err(MCPError::new(
                -1,
                format!("MCP server '{}' is already registered", spec.name),
            ));
        }
        log::debug!(
            target: "lc_mcp::connection_manager",
            "register server '{}' (keep_alive={}, max_idle={:?})",
            spec.name,
            spec.keep_alive,
            spec.max_idle
        );
        map.insert(spec.name.clone(), Arc::new(ManagedServer::new(spec)));
        Ok(())
    }

    /// Gets a Server's client (lazily connects on first call, reuses afterwards).
    pub async fn client(&self, name: &str) -> Result<StatelessMcpClient, MCPError> {
        let map = self.servers.read().await;
        let server = map
            .get(name)
            .ok_or_else(|| MCPError::new(-1, format!("MCP server '{name}' is not registered")))?;
        server.client().await
    }

    /// Reports a tool-call outcome to a Server's circuit breaker (0.22.0 H-P6).
    ///
    /// The gateway previously logged call failures to the audit trail but
    /// never fed the breaker, so a node whose *calls* kept failing was never
    /// tripped — the breaker only watched connects and health probes, leaving
    /// a persistently-failing node "Closed". Feeding actual call success /
    /// failure here lets the breaker fast-fail bad nodes and recover on the
    /// first success.
    pub async fn report(&self, name: &str, ok: bool) -> Result<(), MCPError> {
        let map = self.servers.read().await;
        let server = map
            .get(name)
            .ok_or_else(|| MCPError::new(-1, format!("MCP server '{name}' is not registered")))?;
        let mut breaker = server.breaker.lock().await;
        if ok {
            breaker.record_success();
        } else {
            breaker.record_failure();
        }
        Ok(())
    }

    /// Explicitly closes and releases a Server's connection (rebuilt lazily on the next `client`).
    pub async fn release(&self, name: &str) -> Result<(), MCPError> {
        let map = self.servers.read().await;
        if let Some(server) = map.get(name) {
            server.close().await
        } else {
            Ok(())
        }
    }

    /// Unregisters and closes a Server, removing it from the registry.
    pub async fn unregister(&self, name: &str) -> Result<(), MCPError> {
        let mut map = self.servers.write().await;
        if let Some(server) = map.remove(name) {
            server.close().await
        } else {
            Ok(())
        }
    }

    /// Number of registered Servers.
    pub async fn len(&self) -> usize {
        self.servers.read().await.len()
    }

    /// Whether the registry is empty.
    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    /// Manually triggers one idle-reap round, returning the number of reaped Servers.
    ///
    /// `keep_alive` Servers are exempt; those idle beyond `max_idle` are closed and counted.
    pub async fn reap_idle(&self) -> usize {
        reap_idle(&self.servers).await
    }

    /// Health probe (P2-5): runs one `list_tools` probe on the Server and returns a health snapshot.
    ///
    /// The probe result feeds the breaker — after `max_failures` consecutive failures the status goes
    /// `Down`, and `client()` then fast-fails while the backoff is running. Unregistered Servers return
    /// an error.
    pub async fn health(&self, name: &str) -> Result<ServerHealth, MCPError> {
        let map = self.servers.read().await;
        let server = map
            .get(name)
            .ok_or_else(|| MCPError::new(-1, format!("MCP server '{name}' is not registered")))?;
        let _ = server.probe().await; // Trigger one probe; the breaker records it internally
        let status = server.status().await;
        let failures = server.breaker.lock().await.failures();
        let last_check = *server.last_probe.lock().await;
        Ok(ServerHealth {
            status,
            failures,
            last_check,
            max_failures: server.spec.max_failures,
        })
    }

    /// Removes all tripped Servers (P2-5), returning the names of the removed Servers.
    ///
    /// Servers tripped by consecutive failures (`BreakerState::Open`) are removed from the registry and
    /// closed; the caller can re-register by name (a new registration resets the breaker count).
    pub async fn reap_unhealthy(&self) -> Vec<String> {
        let mut removed = Vec::new();
        {
            let map = self.servers.read().await;
            for server in map.values() {
                if server.breaker.lock().await.state() == BreakerState::Open {
                    removed.push(server.spec.name.clone());
                }
            }
        }
        for name in &removed {
            log::info!(
                target: "lc_mcp::connection_manager",
                "reap unhealthy server '{}'",
                name
            );
            let _ = self.unregister(name).await;
        }
        removed
    }

    /// Closes all connections and stops the background reaper task.
    pub async fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        let map = self.servers.read().await;
        for server in map.values() {
            let _ = server.close().await;
        }
    }
}

/// An [`McpToolClient`] that routes every operation through a
/// [`ConnectionManager`] entry (FA-47).
///
/// Holding a pre-acquired `StatelessMcpClient` forever bypasses the manager's
/// health breaker: calls keep flowing to a server after its breaker opened, and
/// their failures are never reported. This wrapper instead re-enters
/// [`ConnectionManager::client`] on every operation (which applies the breaker
/// gate) and reports each tool-call outcome via
/// [`ConnectionManager::report`], so `as_base_tools` adapters observe exactly
/// the same breaker state as `MCPGateway::call`.
pub(crate) struct ManagedToolClient {
    manager: Arc<ConnectionManager>,
    server: String,
}

impl ManagedToolClient {
    pub(crate) fn new(manager: Arc<ConnectionManager>, server: impl Into<String>) -> Self {
        Self {
            manager,
            server: server.into(),
        }
    }
}

#[async_trait::async_trait]
impl McpToolClient for ManagedToolClient {
    async fn list_tools(&self) -> Result<Vec<MCPToolDefinition>, MCPError> {
        let client = self.manager.client(&self.server).await?;
        let result = client.list_tools().await;
        // List operations traverse the same connection: feed their outcomes to
        // the breaker as well, so an agent that only enumerates tools can still
        // trip/recover a failing server.
        let _ = self.manager.report(&self.server, result.is_ok()).await;
        result
    }

    async fn list_tools_page(&self, cursor: Option<String>) -> Result<ListToolsResult, MCPError> {
        let client = self.manager.client(&self.server).await?;
        let result = client.list_tools_page(cursor).await;
        let _ = self.manager.report(&self.server, result.is_ok()).await;
        result
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<MCPToolResult, MCPError> {
        let client = self.manager.client(&self.server).await?;
        let result = client.call_tool(name, arguments).await;
        // H-P6 for the adapter path: feed real call outcomes to the breaker so
        // an adapter-only agent can trip and recover servers like `call` does.
        let _ = self.manager.report(&self.server, result.is_ok()).await;
        result
    }
}

/// Scans the registry, reaping non-`keep_alive` connections idle beyond the threshold.
async fn reap_idle(servers: &Arc<RwLock<HashMap<String, Arc<ManagedServer>>>>) -> usize {
    let mut to_reap = Vec::new();
    {
        let map = servers.read().await;
        for server in map.values() {
            if server.spec.keep_alive {
                continue;
            }
            if server.idle_duration().await >= server.spec.max_idle {
                to_reap.push(server.clone());
            }
        }
    }
    let mut reaped = 0usize;
    for server in to_reap {
        log::info!(
            target: "lc_mcp::connection_manager",
            "reap idle connection for server '{}'",
            server.spec.name
        );
        if server.close().await.is_ok() {
            reaped += 1;
        }
    }
    reaped
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEAD_URL: &str = "http://127.0.0.1:1";

    /// Lazy startup: register doesn't connect; the client is constructed on
    /// the first `client()` call (stateless construction is infallible —
    /// failures surface on the first request).
    #[tokio::test]
    async fn test_lazy_start_register_does_not_connect() {
        let manager = ConnectionManager::new();
        let spec = ServerSpec::new("lazy", DEAD_URL);
        manager
            .register(spec)
            .await
            .expect("register should not connect");
        assert_eq!(manager.len().await, 1);

        // First client() constructs the stateless client (no network I/O).
        let _ = manager.client("lazy").await.expect("lazy client");
    }

    /// Re-registering the same Server name errors.
    #[tokio::test]
    async fn test_register_duplicate_rejected() {
        let manager = ConnectionManager::new();
        let spec = ServerSpec::new("dup", DEAD_URL);
        manager
            .register(spec.clone())
            .await
            .expect("first register should succeed");
        let err = manager.register(spec).await.unwrap_err();
        assert!(err.to_string().contains("already registered"), "{}", err);
    }

    /// Getting a client for an unregistered Server errors.
    #[tokio::test]
    async fn test_client_unknown_server_errors() {
        let manager = ConnectionManager::new();
        let result = manager.client("ghost").await;
        match result {
            Err(e) => assert!(e.to_string().contains("not registered"), "{}", e),
            Ok(_) => panic!("unknown server should error"),
        }
    }

    /// Idle reaping: non-keep_alive Servers with max_idle zero are reaped;
    /// keep_alive ones are exempt.
    #[tokio::test]
    async fn test_reap_idle_respects_keep_alive() {
        let manager = ConnectionManager::new();
        manager
            .register(ServerSpec::new("idle", DEAD_URL).with_max_idle(Duration::ZERO))
            .await
            .expect("register idle server");
        manager
            .register(
                ServerSpec::new("sticky", DEAD_URL)
                    .keep_alive()
                    .with_max_idle(Duration::ZERO),
            )
            .await
            .expect("register keep_alive server");

        // idle isn't connected, so close is a no-op, but it still counts as reaped for being idle beyond the threshold.
        let reaped = manager.reap_idle().await;
        assert_eq!(reaped, 1, "non keep_alive idle server should be reaped");
        // keep_alive is exempt, not reaped.
        assert_eq!(
            manager.len().await,
            2,
            "registry should be unaffected by reaping"
        );
    }

    /// release is idempotent: releasing a not-yet-connected Server doesn't error.
    #[tokio::test]
    async fn test_release_unconnected_is_noop() {
        let manager = ConnectionManager::new();
        manager
            .register(ServerSpec::new("x", DEAD_URL))
            .await
            .expect("register should succeed");
        manager
            .release("x")
            .await
            .expect("release without connection should be a no-op");
        manager
            .release("missing")
            .await
            .expect("release of unknown server should be a no-op");
    }

    /// Registry capacity and unregistration.
    #[tokio::test]
    async fn test_len_and_unregister() {
        let manager = ConnectionManager::new();
        for i in 0..3 {
            let spec = ServerSpec::new(format!("s{i}"), DEAD_URL);
            manager.register(spec).await.unwrap();
        }
        assert_eq!(manager.len().await, 3);
        manager
            .unregister("s1")
            .await
            .expect("unregister should succeed");
        assert_eq!(manager.len().await, 2);
        assert!(!manager.is_empty().await);
    }

    /// Health probe: consecutive failures escalate Degraded → Down at the
    /// threshold (P2-5). The probe is a stateless `list_tools` request to a
    /// dead URL — it fails, feeding the breaker.
    #[tokio::test]
    async fn test_health_probe_tracks_degraded_then_down() {
        let manager = ConnectionManager::new();
        manager
            .register(ServerSpec::new("bad", DEAD_URL).with_max_failures(2))
            .await
            .expect("register should succeed");

        let h1 = manager
            .health("bad")
            .await
            .expect("health probe should not error");
        assert_eq!(h1.status, HealthStatus::Degraded, "1 failure -> Degraded");
        assert_eq!(h1.failures, 1);
        assert!(h1.last_check.is_some(), "probe should record the time");

        let h2 = manager
            .health("bad")
            .await
            .expect("health probe should not error");
        assert_eq!(
            h2.status,
            HealthStatus::Down,
            "2 consecutive failures -> Down"
        );
        assert_eq!(h2.failures, 2);
    }

    /// After tripping, `client()` fast-fails while the backoff runs (P2-5).
    #[tokio::test]
    async fn test_client_blocked_when_circuit_open() {
        let manager = ConnectionManager::new();
        manager
            .register(ServerSpec::new("bad", DEAD_URL).with_max_failures(1))
            .await
            .expect("register should succeed");

        // One failed probe trips the breaker.
        let health = manager
            .health("bad")
            .await
            .expect("health probe should not error");
        assert_eq!(health.status, HealthStatus::Down);

        let err = manager
            .client("bad")
            .await
            .err()
            .expect("should error while circuit is open");
        assert!(err.to_string().contains("circuit"), "{}", err);
    }

    /// Removes tripped Servers (P2-5): healthy ones are unaffected; tripped
    /// ones are removed and their names returned.
    #[tokio::test]
    async fn test_reap_unhealthy_removes_down_servers() {
        let manager = ConnectionManager::new();
        // "ok" never probes, so its breaker stays Closed.
        manager
            .register(ServerSpec::new("ok", DEAD_URL))
            .await
            .expect("register ok");
        manager
            .register(ServerSpec::new("bad", DEAD_URL).with_max_failures(1))
            .await
            .expect("register bad");

        manager
            .health("bad")
            .await
            .expect("should trigger circuit breaker");
        assert_eq!(manager.len().await, 2);

        let removed = manager.reap_unhealthy().await;
        assert_eq!(
            removed,
            vec!["bad".to_string()],
            "should reap the circuit-broken bad"
        );
        assert_eq!(
            manager.len().await,
            1,
            "bad should be removed from the registry"
        );
        assert!(
            manager.health("ok").await.is_ok(),
            "ok should be unaffected"
        );
    }

    /// Health-probing an unregistered Server errors.
    #[tokio::test]
    async fn test_health_unknown_server_errors() {
        let manager = ConnectionManager::new();
        let err = manager.health("ghost").await.unwrap_err();
        assert!(err.to_string().contains("not registered"), "{}", err);
    }

    /// F-20: acquiring a client (free, purely-local construction) must NOT consume
    /// the half-open probe slot. Before the fix, `client()` called
    /// `allow_request()`, which on a half-open window set `probe_in_flight`
    /// without doing any network I/O (and nothing resolved it) — a stuck marker
    /// that left the breaker Open forever and permanently blocked the real
    /// recovery probe: a fake permanent blacklist.
    #[tokio::test]
    async fn test_client_acquisition_does_not_consume_probe_slot() {
        let server = Arc::new(ManagedServer::new(
            ServerSpec::new("probe", DEAD_URL).with_max_failures(1),
        ));
        // Force an immediately-grantable half-open window (Open, backoff expired).
        server.breaker.lock().await.force_half_open();

        // A plain client() acquisition is local (no network I/O) and is served…
        server
            .client()
            .await
            .expect("half-open local acquisition served");

        // …and MUST NOT leave a probe marked in flight (the F-20 bug did).
        {
            let breaker = server.breaker.lock().await;
            assert!(
                !breaker.probe_in_flight(),
                "client() is not a probe and must not consume the probe slot"
            );
        }
        // The single real probe is therefore still grantable to a genuine probe.
        assert!(
            server.breaker.lock().await.allow_request(),
            "the probe grant must survive a client() acquisition"
        );
    }

    /// FA-47: a `ManagedToolClient` (the client behind `as_base_tools`
    /// adapters) re-enters the manager on every call, so an open breaker
    /// rejects the call before any network I/O, and a failed call is reported
    /// back to the breaker.
    #[tokio::test]
    async fn managed_tool_client_routes_through_breaker() {
        use crate::test_support::{start_fake_stateless_server, StatelessMode};
        use serde_json::json;

        let fake = start_fake_stateless_server(StatelessMode::Normal).await;
        let manager = Arc::new(ConnectionManager::new());
        manager
            .register(ServerSpec::new("s", &fake.url).with_max_failures(1))
            .await
            .unwrap();
        let client = ManagedToolClient::new(manager.clone(), "s");

        // A real call goes through the manager and reports its success.
        client
            .call_tool("echo", json!({"msg": "hi"}))
            .await
            .expect("first call should reach the server");

        // Trip the breaker (same report path a gateway call uses).
        manager.report("s", false).await.unwrap();
        let before = fake.request_count.load(std::sync::atomic::Ordering::SeqCst);
        let err = client
            .call_tool("echo", json!({}))
            .await
            .expect_err("open breaker must reject the call");
        assert!(err.to_string().contains("circuit"), "{}", err);
        assert_eq!(
            fake.request_count.load(std::sync::atomic::Ordering::SeqCst),
            before,
            "a breaker-rejected adapter call must not reach the server"
        );
    }

    /// A16: a `ServerSpec::with_auth` scheme rides along on the lazily-built
    /// client — the bearer header is present on the first (and every) request.
    #[tokio::test]
    async fn test_auth_scheme_attached_to_requests() {
        use crate::auth::AuthScheme;
        use crate::test_support::{start_fake_stateless_server, StatelessMode};

        let fake = start_fake_stateless_server(StatelessMode::Normal).await;
        let manager = ConnectionManager::new();
        manager
            .register(
                ServerSpec::new("authsrv", fake.url.as_str())
                    .with_auth(AuthScheme::Bearer("mgr-token".to_string())),
            )
            .await
            .unwrap();

        let client = manager.client("authsrv").await.expect("lazy client");
        client
            .list_tools()
            .await
            .expect("authenticated tools/list should succeed");

        let seen = fake.auth_headers_seen.lock().unwrap();
        assert!(
            seen.iter().any(|h| h == "Bearer mgr-token"),
            "managed client must send the configured bearer token, saw: {seen:?}"
        );
    }

    /// A17: purely local client churn (release → lazy re-acquisition) must not
    /// reset the breaker's consecutive-failure count. Stateless construction
    /// and `close()` do no network I/O, so only real request/probe outcomes
    /// move the breaker; repeated zero-cost acquisitions against a failing
    /// node must not dilute the count and delay the trip.
    #[tokio::test]
    async fn test_local_rebuilds_do_not_reset_breaker_failures() {
        let manager = ConnectionManager::new();
        manager
            .register(ServerSpec::new("bad", DEAD_URL).with_max_failures(3))
            .await
            .expect("register should succeed");

        // Two failed real calls feed the breaker (the gateway's report path).
        manager.report("bad", false).await.unwrap();
        manager.report("bad", false).await.unwrap();

        // Zero-cost local churn: release the client and re-acquire, repeatedly.
        for _ in 0..5 {
            manager.release("bad").await.unwrap();
            manager
                .client("bad")
                .await
                .expect("2 failures < threshold; client acquisition must still be served");
        }

        // One more real (failed) probe must land on count 3 and trip the
        // breaker. Had rebuilds reset the count, this probe would show
        // Degraded (count 1) instead of Down.
        let h = manager
            .health("bad")
            .await
            .expect("health probe should not error");
        assert_eq!(
            h.failures, 3,
            "local rebuilds must not dilute the consecutive-failure count"
        );
        assert_eq!(h.status, HealthStatus::Down);
        manager
            .client("bad")
            .await
            .err()
            .expect("the tripped breaker must fast-fail acquisition");
    }
}
