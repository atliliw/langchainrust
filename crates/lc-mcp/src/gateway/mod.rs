//! MCP Gateway (P2-8): unified entry point, on-demand internal dispatch.
//!
//! In a 100+ server scenario you want exactly one external entry point: the caller `register`s all
//! servers, then calls by the `server:tool` full name, and the gateway routes internally to the
//! right server. This module folds the P2-1~P2-6 capabilities into one unified tool registry:
//!
//! - **P2-1** lazy connection / idle reaping / connection pooling ([`ConnectionManager`]);
//! - **P2-2** tool namespacing + conflict policy ([`ToolNamespace`]);
//! - **P2-3** static-layer + dynamic-layer tool discovery ([`ToolDiscovery`]);
//! - **P2-4** per-tool timeout + Progress reset ([`ToolSpec`](crate::tool_timeout::ToolSpec));
//! - **P2-5** health checks + circuit breaking ([`crate::ServerHealth`]);
//! - **P2-6** per-server security sandbox ([`ServerSandbox`](crate::sandbox::ServerSandbox));
//! - **Rate limiting**: fixed-window limit per server ([`RateLimiter`]);
//! - **Unified audit**: the Gateway entry records every allow/block ([`GatewayAuditRecord`]).
//! - **Fail-closed execution gate (0.22.4 A16)**: a registered server's tools do not execute
//!   until the spec declares a sandbox ([`GatewayServerSpec::with_sandbox`]), explicit
//!   unattended execution ([`GatewayServerSpec::allow_unattended_execution`]), or the Gateway
//!   carries a [`ToolCallApprover`] confirmation gate.
//!
//! # Unified registry
//!
//! `register` only records the server + policy (lazy: no connection, no tool pull); `sync` /
//! `sync_all` actually connect the server, fetch `tools/list`, and namespace it into the registry.
//! A `call` that misses the registry auto-`sync`s by the `server:tool` prefix (on-demand dispatch).
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_mcp::{MCPGateway, GatewayServerSpec, ToolConflict};
//! use std::time::Duration;
//!
//! let gw = MCPGateway::new();
//! gw.register(
//!     GatewayServerSpec::new("fs", "http://mcp-fs.internal:8080/mcp")
//!         .with_conflict(ToolConflict::Prefix)
//!         .allow_unattended_execution() // or .with_sandbox(..) / gw.with_approver(..)
//!         .with_rate_limit(60, Duration::from_secs(60)),
//! ).await?;
//! gw.sync("fs").await?;                      // pull tools into the unified registry
//! let out = gw.call("fs:read_file", serde_json::json!({"path": "/tmp/a.txt"})).await?;
//! ```

mod audit;
mod method_rate_limiter;
mod policy;
mod rate_limiter;

pub use audit::GatewayAuditRecord;
pub use method_rate_limiter::MethodRateLimiter;
pub use policy::GatewayServerSpec;
pub use rate_limiter::RateLimiter;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::SystemTime;

use serde_json::Value;
use tokio::sync::{Mutex, RwLock};

use crate::connection_manager::{ConnectionManager, ManagedToolClient};
use crate::execution::{authorize_call, ToolCallApprover};
use crate::health::ServerHealth;
use crate::protocol::MCPError;
use crate::tool_adapter::{from_mcp_error, result_to_string_or_error, MCPToolAdapter};
use crate::tool_client::McpToolClient;
use crate::tool_discovery::ToolDiscovery;
use crate::tool_namespace::{NamespacedTool, ToolConflict, ToolNamespace};
use crate::tool_timeout::call_tool_with_timeout;
use crate::types::MCPToolDefinition;
use lc_core::tools::ToolError;
use lc_core::BaseTool;
use policy::ServerPolicy;

/// MCP Gateway (P2-8): unified entry point + unified tool registry + on-demand dispatch.
///
/// Folds together the P2-1~P2-6 capabilities:
/// - connection management ([`ConnectionManager`], lazy / idle reaping / circuit breaking);
/// - namespacing ([`ToolNamespace`]) and static/dynamic discovery ([`ToolDiscovery`]);
/// - per-tool timeouts ([`ToolSpec`](crate::tool_timeout::ToolSpec)), security sandbox ([`ServerSandbox`](crate::sandbox::ServerSandbox));
/// - per-server rate limiting ([`RateLimiter`]) + unified audit ([`GatewayAuditRecord`]).
///
/// Exposes the unified tool registry ([`tools`](Self::tools)), callable directly via `call("server:tool")`
/// or converted into [`BaseTool`](Self::as_base_tools) adapters to attach to an Agent.
pub struct MCPGateway {
    /// Shared with `as_base_tools` adapters (FA-47): an adapter routes each
    /// invocation back through the manager so the health breaker is applied
    /// and call outcomes are reported.
    manager: Arc<ConnectionManager>,
    /// Server name → policy.
    policies: RwLock<HashMap<String, ServerPolicy>>,
    /// Unified tool registry: full_name → (server, raw) routing + definition.
    namespace: RwLock<ToolNamespace>,
    /// full_name → tool definition (for select / as_base_tools).
    definitions: RwLock<HashMap<String, MCPToolDefinition>>,
    /// Static-layer + dynamic-layer discovery (indexed by full_name).
    discovery: RwLock<ToolDiscovery>,
    /// Server names whose tools have been synced (idempotent sync).
    synced: RwLock<HashSet<String>>,
    /// Serializes `sync` so two concurrent calls for the same server cannot
    /// both pass the `synced` check and double-register its tools.
    sync_lock: Mutex<()>,
    /// Per-server rate limiter. Stored behind an `Arc<StdMutex<_>>` so the
    /// same shared bucket can be handed to `as_base_tools` adapters (M1, framework
    /// review): a tool reduced to a `BaseTool` must throttle against the *same*
    /// count as a `gateway.call`, not a private clone that lets limits be bypassed.
    rate_limiters: Mutex<HashMap<String, Arc<StdMutex<RateLimiter>>>>,
    /// Runtime per-call approval gate (A16): consulted for servers left on the
    /// default [`crate::ToolExecutionPolicy::RequireApproval`] policy.
    approver: RwLock<Option<Arc<dyn ToolCallApprover>>>,
    /// Unified audit ring buffer.
    audit: Arc<StdMutex<VecDeque<GatewayAuditRecord>>>,
    max_audit: usize,
}

impl Default for MCPGateway {
    fn default() -> Self {
        Self::new()
    }
}

impl MCPGateway {
    /// Creates a Gateway (default audit cap 1000 entries).
    pub fn new() -> Self {
        Self {
            manager: Arc::new(ConnectionManager::new()),
            policies: RwLock::new(HashMap::new()),
            namespace: RwLock::new(ToolNamespace::new()),
            definitions: RwLock::new(HashMap::new()),
            discovery: RwLock::new(ToolDiscovery::new()),
            synced: RwLock::new(HashSet::new()),
            sync_lock: Mutex::new(()),
            rate_limiters: Mutex::new(HashMap::new()),
            approver: RwLock::new(None),
            audit: Arc::new(StdMutex::new(VecDeque::new())),
            max_audit: 1000,
        }
    }

    /// Sets a custom audit-log cap (minimum 1).
    pub fn with_max_audit(mut self, max_audit: usize) -> Self {
        self.max_audit = max_audit.max(1);
        self
    }

    /// Attaches a runtime approval gate (A16): every call to a server left on
    /// the default fail-closed policy is presented to the approver
    /// (`server` = namespace, `tool` = raw server-side name, arguments) before
    /// dispatch; a denial becomes [`ToolError::PermissionDenied`] and is audited.
    ///
    /// Servers with their own sandbox or an explicit unattended-execution opt-in
    /// do not consult the approver.
    pub fn with_approver(mut self, approver: Arc<dyn ToolCallApprover>) -> Self {
        self.approver = RwLock::new(Some(approver));
        self
    }

    /// Installs or replaces (or with `None`, clears) the approval gate at
    /// runtime — the shared-gateway counterpart of [`MCPGateway::with_approver`]
    /// for containers such as [`crate::TenantGateway`] that build the Gateway
    /// themselves.
    pub async fn set_approver(&self, approver: Option<Arc<dyn ToolCallApprover>>) {
        *self.approver.write().await = approver;
    }

    /// Registers a server (lazy: no connection, no tool pull — only stores the declaration + policy).
    pub async fn register(&self, spec: GatewayServerSpec) -> Result<(), MCPError> {
        let rate_limit = spec.rate_limit;
        self.manager.register(spec.to_server_spec()).await?;
        if let Some((max_calls, window)) = rate_limit {
            self.rate_limiters.lock().await.insert(
                spec.name.clone(),
                Arc::new(StdMutex::new(RateLimiter::new(max_calls, window))),
            );
        }
        let policy = ServerPolicy {
            conflict: spec.conflict,
            timeout: spec.default_timeout,
            execution: spec.execution,
            pin_all: spec.pin_all,
        };
        self.policies.write().await.insert(spec.name, policy);
        Ok(())
    }

    /// Syncs a server's tools into the unified registry (lazy connection; idempotent).
    ///
    /// Returns an error on connection failure / conflict-policy rejection. FA-04:
    /// namespace registration is transactional, so a rejected tool set leaves the
    /// namespace untouched (no partially inserted tools, no synced marker) and an
    /// ordinary retry can succeed once the conflict is resolved.
    pub async fn sync(&self, server: &str) -> Result<Vec<NamespacedTool>, MCPError> {
        // One sync at a time: the `synced` check below must not race a second
        // caller into registering the same tools (the second registration used
        // to fail on already-present names, despite the idempotency contract).
        let _guard = self.sync_lock.lock().await;
        if self.synced.read().await.contains(server) {
            return Ok(self.tools_for_server(server).await);
        }
        let policy = self.policies.read().await.get(server).cloned();
        let conflict = policy
            .as_ref()
            .map(|p| p.conflict)
            .unwrap_or(ToolConflict::Prefix);
        let client = self.manager.client(server).await?;
        let tools = client.list_tools().await?;
        let namespaced = {
            let mut ns = self.namespace.write().await;
            ns.register(server, tools, conflict)?
        };
        {
            let mut defs = self.definitions.write().await;
            let mut disc = self.discovery.write().await;
            let pin_all = policy.as_ref().map(|p| p.pin_all).unwrap_or(false);
            for nt in &namespaced {
                defs.insert(nt.full_name.clone(), nt.definition.clone());
                // The discovery layer indexes by full name; select returns the `server:tool` the LLM sees.
                let mut renamed = nt.definition.clone();
                renamed.name = nt.full_name.clone();
                disc.register(renamed);
                if pin_all {
                    disc.pin(&nt.full_name);
                }
            }
        }
        self.synced.write().await.insert(server.to_string());
        Ok(namespaced)
    }

    /// Syncs all registered servers' tools, returning how many synced successfully (a single failure doesn't abort).
    pub async fn sync_all(&self) -> Result<usize, MCPError> {
        let names: Vec<String> = self.policies.read().await.keys().cloned().collect();
        let mut ok = 0usize;
        for name in names {
            if self.sync(&name).await.is_ok() {
                ok += 1;
            }
        }
        Ok(ok)
    }

    /// Unified tool registry (namespaced tools of synced servers).
    pub async fn tools(&self) -> Vec<NamespacedTool> {
        let ns = self.namespace.read().await;
        let defs = self.definitions.read().await;
        ns.names()
            .into_iter()
            .filter_map(|full| {
                let (server, _) = ns.resolve(&full)?;
                let definition = defs.get(&full)?.clone();
                Some(NamespacedTool {
                    full_name: full,
                    server: server.to_string(),
                    definition,
                })
            })
            .collect()
    }

    /// Static-layer + dynamic-layer tool selection (P2-3): takes top-k from synced tools by query.
    ///
    /// The returned tools' `name` is the `server:tool` full name, fed straight to the LLM.
    pub async fn select(
        &self,
        query: &str,
        top_k: usize,
        static_limit: usize,
    ) -> Vec<MCPToolDefinition> {
        self.discovery
            .read()
            .await
            .select(query, top_k, static_limit)
    }

    /// Pins a full-name tool into the static layer (high-frequency resident); returns false if not synced.
    pub async fn pin(&self, full_name: &str) -> bool {
        self.discovery.write().await.pin(full_name)
    }

    /// Unified call entry: dispatches to the right server by the `server:tool` full name.
    ///
    /// Internal order: resolve (auto-`sync` by prefix if unsynced) → rate limit → the A16
    /// fail-closed execution gate (sandbox / explicit unattended opt-in / approval) → get the
    /// client (lazy connection + breaker gate) → timed call. Every allow/block is recorded in the
    /// unified audit. A gate denial happens before any network I/O.
    pub async fn call(&self, full_name: &str, arguments: Value) -> Result<String, ToolError> {
        let (server, raw) = match self.resolve(full_name).await {
            Some(x) => x,
            None => {
                // A registered-but-unsynced server: auto-sync by the server:tool prefix (on-demand dispatch).
                let Some((s, _)) = ToolNamespace::parse(full_name) else {
                    return Err(ToolError::ToolNotFound(full_name.to_string()));
                };
                if !self.policies.read().await.contains_key(s) {
                    return Err(ToolError::ToolNotFound(full_name.to_string()));
                }
                self.sync(s).await.map_err(from_mcp_error)?;
                match self.resolve(full_name).await {
                    Some(x) => x,
                    None => return Err(ToolError::ToolNotFound(full_name.to_string())),
                }
            }
        };

        // Rate limit (fixed window).
        {
            let limiters = self.rate_limiters.lock().await;
            if let Some(limiter) = limiters.get(&server) {
                let mut limiter = limiter.lock().unwrap_or_else(|e| e.into_inner());
                if !limiter.allow() {
                    self.record(
                        &server,
                        full_name,
                        false,
                        Some("rate limit exceeded".to_string()),
                    );
                    return Err(ToolError::ExecutionFailed(format!(
                        "MCP server '{server}' exceeded rate limit, request rejected"
                    )));
                }
            }
        }

        // A16 fail-closed execution gate: sandbox parameter check, explicit
        // unattended opt-in, or runtime approval. Runs BEFORE the client is
        // built: a denial must perform no network I/O at all.
        let execution = {
            let policies = self.policies.read().await;
            policies.get(&server).map(|p| p.execution.clone())
        }
        .unwrap_or_default();
        let approver = self.approver.read().await.clone();
        if let Err(e) = authorize_call(
            &execution,
            approver.as_ref(),
            full_name,
            &server,
            &raw,
            &arguments,
        )
        .await
        {
            self.record(&server, full_name, false, Some(e.to_string()));
            return Err(e);
        }

        // Get the client: lazy connection + breaker gate (P2-1 / P2-5).
        let client = self.manager.client(&server).await.map_err(from_mcp_error)?;

        // Timed call (P2-4); on failure record an audit entry and keep code/message.
        let timeout = self
            .policies
            .read()
            .await
            .get(&server)
            .and_then(|p| p.timeout.clone());
        let result = match timeout {
            Some(spec) => call_tool_with_timeout(&client, &raw, arguments, &spec).await,
            None => client.call_tool(&raw, arguments).await,
        };
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                // 0.22.0 H-P6: feed the breaker with the real call failure, so
                // a node whose calls keep failing gets tripped (previously only
                // the audit was recorded and the breaker stayed "Closed").
                let _ = self.manager.report(&server, false).await;
                self.record(&server, full_name, false, Some(e.message.clone()));
                return Err(from_mcp_error(e));
            }
        };
        let out = result_to_string_or_error(&result);
        self.record(&server, full_name, out.is_ok(), None);
        // H-P6: a successful call recovers the breaker.
        let _ = self.manager.report(&server, out.is_ok()).await;
        out
    }

    /// Converts the unified registry into a `BaseTool` adapter list (for attaching to an Agent).
    ///
    /// Each adapter automatically carries the namespace prefix + per-server timeout and the
    /// same A16 fail-closed execution gate the unified `call` entry enforces (sandbox / explicit
    /// unattended opt-in / the Gateway's approval gate) — invoking an adapter directly cannot
    /// bypass it. FA-47: adapters are also manager-backed, so every invocation re-checks the
    /// health breaker and reports success/failure, just like `call` (a stale pre-acquired client
    /// can no longer keep calling a server after its breaker opened). Tools must be `sync`ed
    /// first before they can be converted.
    pub async fn as_base_tools(&self) -> Result<Vec<Arc<dyn BaseTool>>, MCPError> {
        let approver = self.approver.read().await.clone();
        // M1 (framework review): the ring is shared (Arc) with the unified `call`
        // entry, so audit coverage is preserved on this reduced-to-BaseTool path.
        let shared_audit = self.audit.clone();
        // Per-server shared limiter buckets, looked up once and reused for every
        // tool of the same server so they throttle against the same fixed window.
        let limiter_by_server: HashMap<String, Arc<StdMutex<RateLimiter>>> =
            self.rate_limiters.lock().await.clone();
        let mut out = Vec::new();
        for nt in self.tools().await {
            let policy = self.policies.read().await.get(&nt.server).cloned();
            let execution = policy
                .as_ref()
                .map(|p| p.execution.clone())
                .unwrap_or_default();
            // FA-47: do NOT hand the adapter a pre-acquired client. The adapter
            // gets a manager-backed client so every invocation re-checks the
            // breaker and reports its outcome, exactly like `call`.
            let client: Arc<dyn McpToolClient> = Arc::new(ManagedToolClient::new(
                self.manager.clone(),
                nt.server.clone(),
            ));
            let mut adapter =
                MCPToolAdapter::namespaced_from_client(client, &nt.server, nt.definition)
                    .with_execution_policy(execution)
                    .with_shared_audit(shared_audit.clone());
            if let Some(limiter) = limiter_by_server.get(&nt.server) {
                adapter = adapter.with_shared_rate_limiter(Arc::clone(limiter));
            }
            if let Some(approver) = approver.clone() {
                adapter = adapter.with_approver(approver);
            }
            if let Some(t) = policy.as_ref().and_then(|p| p.timeout.clone()) {
                adapter = adapter.with_timeout(t);
            }
            out.push(Arc::new(adapter) as Arc<dyn BaseTool>);
        }
        Ok(out)
    }

    /// Health probe (P2-5): delegates to the connection manager.
    pub async fn health(&self, name: &str) -> Result<ServerHealth, MCPError> {
        self.manager.health(name).await
    }

    /// Reaps all tripped (broken) servers (P2-5).
    ///
    /// FA-44: reaping also drops every gateway-side registration for the
    /// removed servers (policy, synced marker, namespace/definitions/discovery
    /// entries and rate limiter). A later registration under the same name then
    /// performs a fresh `tools/list` and cannot keep serving the old tool set.
    pub async fn reap_unhealthy(&self) -> Vec<String> {
        let removed = self.manager.reap_unhealthy().await;
        if !removed.is_empty() {
            // Serialize against `sync` so a concurrent sync cannot re-install
            // entries for a server this reap is forgetting.
            let _guard = self.sync_lock.lock().await;
            for name in &removed {
                self.forget_server(name).await;
            }
        }
        removed
    }

    /// Manually triggers a round of idle reaping.
    pub async fn reap_idle(&self) -> usize {
        self.manager.reap_idle().await
    }

    /// Explicitly closes a server's connection (lazily rebuilt on the next `call`).
    pub async fn release(&self, name: &str) -> Result<(), MCPError> {
        self.manager.release(name).await
    }

    /// Closes all connections and stops the background reaping task.
    pub async fn shutdown(&self) {
        self.manager.shutdown().await
    }

    /// Number of registered servers.
    pub async fn server_count(&self) -> usize {
        self.policies.read().await.len()
    }

    /// Unified audit log (in chronological order).
    pub fn audit_log(&self) -> Vec<GatewayAuditRecord> {
        self.audit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    /// Clears the unified audit log.
    pub fn clear_audit(&self) {
        self.audit.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// Resolves the routing target from a full name; returns `None` if not registered.
    async fn resolve(&self, full_name: &str) -> Option<(String, String)> {
        self.namespace
            .read()
            .await
            .resolve(full_name)
            .map(|(s, r)| (s.to_string(), r.to_string()))
    }

    /// A server's synced, namespaced tools.
    async fn tools_for_server(&self, server: &str) -> Vec<NamespacedTool> {
        let ns = self.namespace.read().await;
        let defs = self.definitions.read().await;
        ns.names()
            .into_iter()
            .filter_map(|full| {
                let (s, _) = ns.resolve(&full)?;
                if s != server {
                    return None;
                }
                let definition = defs.get(&full)?.clone();
                Some(NamespacedTool {
                    full_name: full,
                    server: server.to_string(),
                    definition,
                })
            })
            .collect()
    }

    /// Drops all gateway-side state for a server that was reaped (FA-44).
    ///
    /// The connection manager has already removed the server; leaving the
    /// policy/synced/namespace/definitions/discovery/limiter entries behind
    /// made a same-name re-registration replay the stale tool list instead of
    /// fetching the new server's tools.
    async fn forget_server(&self, server: &str) {
        let removed_tools = self.namespace.write().await.remove_server(server);
        {
            let mut defs = self.definitions.write().await;
            let mut disc = self.discovery.write().await;
            for full_name in &removed_tools {
                defs.remove(full_name);
                disc.remove(full_name);
            }
        }
        self.synced.write().await.remove(server);
        self.policies.write().await.remove(server);
        self.rate_limiters.lock().await.remove(server);
    }

    /// Records one unified audit entry (ring buffer, cap max_audit).
    fn record(&self, server: &str, tool: &str, allowed: bool, reason: Option<String>) {
        let rec = GatewayAuditRecord {
            server: server.to_string(),
            tool: tool.to_string(),
            allowed,
            reason,
            at: SystemTime::now(),
        };
        let mut audit = self.audit.lock().unwrap_or_else(|e| e.into_inner());
        if audit.len() >= self.max_audit {
            audit.pop_front();
        }
        audit.push_back(rec);
    }
}

#[cfg(test)]
mod tests;
