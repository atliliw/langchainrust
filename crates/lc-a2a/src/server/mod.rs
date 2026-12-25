//! A2A Server - handler functions for the Agent-to-Agent protocol.
//!
//! Provides `A2AServer` which holds an underlying agent (a `BaseChain`) and
//! exposes handler functions that can be plugged into any HTTP framework
//! (axum, actix, warp, etc.) rather than running its own server.
//!
//! # Endpoints
//!
//! - `GET /.well-known/agent-card.json` -> returns `AgentCard` (via `get_agent_card`)
//! - `POST /` -> accepts `A2ARequest`, dispatches, returns `A2AResponse`
//!   (via `handle_a2a_request` / `handle_a2a_request_authenticated`)
//!
//! # Task Model
//!
//! `tasks/send` follows the A2A asynchronous task lifecycle. The request is
//! acknowledged immediately with a `submitted` task and the chain runs in the
//! background, transitioning the task `submitted -> working -> completed`
//! (or `failed`). Poll `tasks/get` to observe progress. Every transition is
//! guarded by the [`TaskStatus`] state machine, so a task cancelled while the
//! chain is still running is never clobbered back to a live state.
//!
//! # Multi-turn & Input-Required (P2-2/P2-3)
//!
//! Re-sending `tasks/send` with a `taskId` appends a message to the existing
//! task's history and re-runs the chain over the whole conversation. A chain
//! that needs more information returns a `ChainError::MissingInput` /
//! `ChainError::InputError`, which the server maps to the `input-required`
//! state; the client then resumes with `tasks/send {taskId, message}`.
//!
//! # Ownership & Idempotency (P1-4/P1-6)
//!
//! Tasks carry an optional `owner` taken from request metadata. `tasks/get`
//! and `tasks/cancel` from a caller whose metadata `owner` does not match the
//! task's are rejected (`-32003`). A `message_id` in request metadata makes
//! `tasks/send` idempotent: re-sending the same id returns the already
//! created task instead of running the chain twice.
//!
//! **Scope of `message_id` idempotency (FA-65):** the table lives inside this
//! `A2AServer` instance (and, for [`FileTaskStore`](crate::store::FileTaskStore),
//! the task data in one directory). It does **not** coordinate with another
//! independent A2A server. Reusing an id across fallback agents therefore only
//! deduplicates when those agents share one durable idempotency authority; a
//! client cannot assume exactly-once delivery across independent servers.
//!
//! # Task Persistence (P1-1)
//!
//! Tasks are stored through the [`TaskStore`] trait, defaulting to an
//! in-memory [`InMemoryTaskStore`] shared with background workers. Swap in
//! your own backend with [`A2AServer::with_store`]. Terminal tasks older than
//! the configured TTL are cleaned up lazily on read access.
//!
//! # Streaming (P2-1)
//!
//! Enable [`A2AServer::with_streaming`] to get a `broadcast` channel of
//! [`TaskPushNotification`]s (`subscribe()`), which an HTTP layer can expose
//! as an SSE endpoint. The agent card then advertises `{"sse": true}`.
//!
//! # Skill routing (P2-4)
//!
//! [`A2AServer::with_skill_router`] dispatches `tasks/send` requests that
//! carry a `skillId` param to a different chain based on the card's skills.
//!
//! # Example
//!
//! ```ignore
//! use lc_a2a::{A2AServer, AgentCard};
//! use lc_chains::LLMChain;
//! use std::sync::Arc;
//!
//! let chain = Arc::new(LLMChain::new(llm, "You are a helpful assistant"));
//! let server = A2AServer::new(chain)
//!     .with_card(AgentCard::new("my-agent", "A helpful agent", "http://localhost:8080"));
//!
//! // In your HTTP handler:
//! let response = server.handle_a2a_request(request).await;
//! ```

mod auth;
mod execution;
mod handlers;
mod message;
mod push;
mod routes;

pub use auth::{AuthError, Authenticator, Principal, StaticBearer};
pub use push::PushNotificationConfig;

/// Reserved owner used for tasks created by a shared/system bearer token on an
/// auth-configured server. Keeping such tasks owned by the shared principal
/// prevents identity-bound tenants from reading or mutating them (and vice
/// versa).
pub(crate) const SHARED_OWNER: &str = "__shared__";

/// Boundary-resolved caller identity passed to request handlers.
#[derive(Debug, Clone, Default)]
pub(crate) struct Caller {
    pub(crate) owner: Option<String>,
    pub(crate) tenant_id: Option<String>,
    /// True when authenticated by the shared/system token (no identity).
    pub(crate) shared: bool,
}

impl Caller {
    fn anonymous() -> Self {
        Self::default()
    }

    fn shared() -> Self {
        Self {
            owner: Some(SHARED_OWNER.to_string()),
            tenant_id: None,
            shared: true,
        }
    }

    fn from_principal(principal: &Principal) -> Self {
        Self {
            owner: Some(principal.as_str().to_string()),
            tenant_id: principal.tenant_id().map(str::to_string),
            shared: false,
        }
    }

    fn legacy_owner(owner: &str) -> Self {
        Self {
            owner: Some(owner.to_string()),
            tenant_id: None,
            shared: false,
        }
    }
}

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::sync::{broadcast, RwLock, Semaphore};

use lc_agents::AgentExecutor;
use lc_chains::base::BaseChain;

use super::agent_adapter::AgentExecutorChain;

use super::protocol::{
    A2AErrorData, A2AMessage, A2ARequest, A2AResponse, A2ATask, A2AWorkflow, AgentCard, AgentSkill,
    TaskFilter, TaskPushNotification, TaskStatus,
};
use super::rate_limiter::RateLimiter;
use super::router::{SkillMapRouter, SkillRouter};
use super::store::{InMemoryTaskStore, StoredTask, TaskStore, DEFAULT_MAX_TASKS};
use crate::security::SandboxConfig;

#[allow(unused_imports)] // `read_with_retry` is used by `#[cfg(test)]` (server/tests.rs)
use execution::{
    read_with_retry, run_task, run_workflow, sweep_expired_tasks, InflightResume,
    MAX_WORKFLOW_STEPS,
};
use handlers::{forbidden, publish_status, task_details_response, task_not_found};
use message::extract_message;

/// Error surfaced by `task_scoped_stream` when the broadcast buffer lagged.
///
/// Falling behind used to be swallowed (`item.ok()?`), so the subscriber kept
/// consuming a stream with silently missing task-state events. It is now an
/// explicit item: the caller knows the sequence has a gap.
#[cfg(feature = "axum")]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TaskStreamError {
    /// The subscriber fell behind and this many events were dropped.
    #[error("task event stream lagged; {skipped} event(s) were dropped")]
    Lagged {
        /// Number of events the broadcast dropped before this error.
        skipped: u64,
    },
}

/// Boxed stream of task-scoped push notifications, with explicit lag errors.
#[cfg(feature = "axum")]
pub type TaskEventStream = std::pin::Pin<
    Box<dyn tokio_stream::Stream<Item = Result<TaskPushNotification, TaskStreamError>> + Send>,
>;

/// Wraps a raw broadcast receiver as a stream narrowed to one task id
/// (0.27.0 T2: multi-way concurrency protection).
///
/// The process-global bus delivers every task's [`TaskPushNotification`] to
/// every subscriber; this drops any event whose task id does not match
/// `task_id`, so back-to-back tasks on the same bus surface to their own
/// consumers independently. A lagged broadcast is surfaced as
/// [`TaskStreamError::Lagged`] instead of being silently skipped.
#[cfg(feature = "axum")]
fn task_scoped_stream(
    rx: broadcast::Receiver<TaskPushNotification>,
    task_id: String,
) -> TaskEventStream {
    use tokio_stream::StreamExt;
    Box::pin(
        tokio_stream::wrappers::BroadcastStream::new(rx).filter_map(move |item| match item {
            Ok(notification) => (notification.id() == task_id.as_str()).then_some(Ok(notification)),
            Err(tokio_stream::wrappers::errors::BroadcastStreamRecvError::Lagged(skipped)) => {
                Some(Err(TaskStreamError::Lagged { skipped }))
            }
        }),
    )
}

/// Default task time-to-live before expiry cleanup (24 hours).
const DEFAULT_TASK_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// Default cap on concurrent in-flight executions (F-06).
///
/// Without a bound, each `tasks/send` acks and spawns a worker; a burst lets a
/// remote caller drive unbounded CPU/upstream load. This ceiling rejects a task
/// (busy error) instead of spawning yet another worker when exhausted.
const DEFAULT_MAX_IN_FLIGHT: usize = 64;

/// Maximum number of tracked idempotency keys before the oldest entry is
/// evicted (0.22.0 audit fix H-P5: the `message_id` table used to grow
/// unboundedly).
const MAX_MESSAGE_IDS: usize = 10_000;

/// Bounded insertion-ordered map backing the `message_id -> task_id`
/// idempotency table (0.22.0 audit fix H-P5).
///
/// The `map` holds the reservation state (empty `task_id` = in-flight claim);
/// `order` records insertion order so the oldest entry can be evicted when
/// the table reaches [`MAX_MESSAGE_IDS`]. Aborted keys leave a stale entry in
/// `order`, which eviction skips over.
#[derive(Default)]
struct MessageIdTable {
    map: HashMap<String, String>,
    order: VecDeque<String>,
}

impl MessageIdTable {
    fn get(&self, mid: &str) -> Option<&String> {
        self.map.get(mid)
    }

    fn insert(&mut self, mid: String, task_id: String) {
        if !self.map.contains_key(&mid) {
            // At capacity, pop-oldest and remove it from the map; skip
            // entries that were already aborted.
            while self.map.len() >= MAX_MESSAGE_IDS {
                match self.order.pop_front() {
                    Some(oldest) if self.map.remove(&oldest).is_some() => {
                        // B5 (0.26.0): an evicted message_id can no longer
                        // dedupe a re-sent retry, so the same request could
                        // claim and re-run the chain a second time. This is the
                        // documented cost of the bounded table (not an error),
                        // but leave a diagnostic trail so callers aren't blind
                        // to the weakened idempotency window.
                        log::debug!(
                            "message_id table at capacity: evicted `{oldest}`; \
                             idempotent re-sends of it will no longer dedupe"
                        );
                        break;
                    }
                    Some(_) => continue,
                    None => break,
                }
            }
            self.order.push_back(mid.clone());
        }
        self.map.insert(mid, task_id);
    }

    fn remove(&mut self, mid: &str) {
        self.map.remove(mid);
        // Drop the insertion-order entry too. Leaving it behind grew `order`
        // without bound for every aborted send.
        if let Some(position) = self.order.iter().position(|stored| stored == mid) {
            self.order.remove(position);
        }
    }
}

/// A stateful cancellation signal shared between `tasks/cancel` and an
/// in-flight worker (F-26).
///
/// `tokio::sync::Notify` alone is a *lost-wakeup* hazard: `notify_one()` issued
/// before the worker's `select!` has registered its `notified()` waiter is
/// dropped, so a cancel that lands right after the task is created never stops
/// the running chain even though the status flips to `cancelled`. Recording the
/// signal in an `AtomicBool` lets such an early cancel take effect once the
/// worker reaches its `select!`. The retry loop below additionally re-checks the
/// flag after constructing the `notified` future, closing the check-then-await
/// race against a `cancel()` landing between those two steps.
#[derive(Clone, Default)]
pub(crate) struct CancelSignal {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl CancelSignal {
    fn new() -> Self {
        Self::default()
    }

    /// Record the cancellation and wake any worker already parked in `select!`.
    fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether [`Self::cancel`] has been called, even before the worker parked.
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Resolve when the signal fires; returns immediately if it already fired.
    async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            // Re-check after building the waiter so a `cancel()` landing between
            // an earlier check and `notified()` is not lost.
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

/// A2A Server - wraps an agent and provides handler functions.
///
/// The server does NOT start its own HTTP listener. Instead, it provides
/// `handle_a2a_request()` and `get_agent_card()` that you can call from
/// any HTTP framework's route handler.
///
/// Tasks are stored through the [`TaskStore`] trait so that `tasks/get` can
/// retrieve them and `tasks/cancel` can transition their status. When the
/// default in-memory store exceeds its capacity, the least recently updated
/// **terminal** task is evicted (LRU); live/running tasks are never discarded
/// and may cause temporary overflow (FA-69).
pub struct A2AServer {
    /// The underlying chain/agent.
    chain: Arc<dyn BaseChain>,
    /// The agent card metadata.
    card: AgentCard,
    /// Task persistence backend (P1-1).
    store: Arc<dyn TaskStore>,
    /// `message_id -> task_id` map for idempotent `tasks/send` (P1-6).
    ///
    /// A mapping whose value is the empty string marks a `message_id` claimed
    /// by an in-flight request whose task has not been created yet; concurrent
    /// retries with the same id see it and are rejected instead of
    /// double-executing. The table is bounded (see [`MAX_MESSAGE_IDS`]).
    ///
    /// The table is **per server instance**: it neither persists nor
    /// coordinates with another independent server, so the same `message_id`
    /// deduplicates only against this server (FA-65). Clients must not treat a
    /// reused id as exactly-once across fallback agents unless those agents
    /// share a durable idempotency authority.
    message_ids: Arc<RwLock<MessageIdTable>>,
    /// Task ids currently being resumed by `tasks/send_continue`.
    ///
    /// Guards the read-check-write of the resume path so two concurrent
    /// resumes of the same `input-required` task cannot both pass the state
    /// check and spawn racing workers (P2-3). A `std::sync::Mutex` suffices:
    /// the critical section is a short contains+insert with no awaits.
    inflight_resumes: Arc<std::sync::Mutex<HashSet<String>>>,
    /// Optional skill -> chain router (P2-4).
    skill_router: Option<Arc<dyn SkillRouter>>,
    /// Optional SSE event bus (P2-1).
    event_bus: Option<Arc<broadcast::Sender<TaskPushNotification>>>,
    /// Expected bearer token for authenticated requests (None = auth disabled).
    expected_token: Option<String>,
    /// Per-identity bearer tokens (`token -> owner principal`). When non-empty,
    /// the presented token must match one of these (or `expected_token`); the
    /// matched principal overrides any client-supplied owner and drives SSE
    /// notification filtering (0.25.0 authz fix: self-reported `owner` used to
    /// be a privilege-escalation hole).
    auth_principals: HashMap<String, Principal>,
    /// Explicit multi-tenant mode. Single-tenant remains the default: legacy
    /// ownerless tasks stay accessible. When enabled, access requires both
    /// matching tenant id and owner, and legacy ownerless tasks must be
    /// migrated by the administrator.
    multi_tenant: bool,
    /// Optional rate limiter applied to every request.
    rate_limiter: Option<Arc<RateLimiter>>,
    /// Time-to-live for tasks before they expire.
    task_ttl: Option<Duration>,
    /// Optional least-privilege sandbox applied to incoming requests
    /// (0.25.0: `SandboxConfig` used to have no production call site). Only
    /// its payload-size limit is enforceable at this layer; path/network
    /// rules are for the agent's own tool execution.
    sandbox: Option<Arc<SandboxConfig>>,
    /// A2A `protocolVersion` values this server will accept on incoming
    /// requests (0.25.0 contract enforcement). Requests whose metadata
    /// carries an unsupported version are rejected with `-32600`.
    allowed_protocol_versions: HashSet<String>,
    /// Optional pluggable authenticator (B7). When set it is the sole authority
    /// for resolving a bearer token to a principal; otherwise a
    /// [`StaticBearer`] built from `expected_token`/`auth_principals` is used.
    authenticator: Option<Arc<dyn Authenticator>>,
    /// Whether the unauthenticated boundary may trust a client-supplied
    /// metadata `owner` (B7 escape hatch). The *authenticated* boundary never
    /// trusts metadata — the principal is authoritative. Hardened deployments
    /// set this to `false` so self-reported owners are ignored on every path.
    trust_metadata_owner: bool,
    /// task_id -> cancellation signal, so `tasks/cancel` can terminate an
    /// in-flight `run_task` future rather than only flip status (B7). Uses a
    /// stateful [`CancelSignal`] (F-26) so a cancel issued before the worker is
    /// parked is remembered instead of lost (a bare `Notify` would drop it).
    cancellations: Arc<RwLock<HashMap<String, Arc<CancelSignal>>>>,
    /// Bounds concurrent in-flight task/workflow executions (F-06).
    ///
    /// A2A acks `tasks/send` immediately and runs each chain in a spawned
    /// worker. Without a cap, a burst of requests spawns an unbounded number of
    /// `tokio::spawn` workers, letting a remote caller drive CPU/upstream load.
    /// A default ceiling is installed; use
    /// [`A2AServer::with_max_inflight_tasks`](Self::with_max_inflight_tasks) to
    /// tune it (or `0` to disable). When the budget is exhausted a new task is
    /// rejected with a busy error instead of spawning another worker.
    in_flight: Arc<Semaphore>,
    /// Per-task push-notification webhook configuration (PROTO-02).
    ///
    /// In-memory only (config per task id); nothing triggers delivery. Exposed
    /// through `tasks/pushNotificationConfig/set|get|list|delete` and the
    /// matching [`A2AServer::set_push_notification_config`] accessors.
    push_configs: std::sync::RwLock<HashMap<String, PushNotificationConfig>>,
}

/// Tenant ids are compatible only when both are absent (legacy) or both are
/// present and equal. A tenant-bound caller and a tenant-less legacy task (or
/// vice versa) never match.
pub(crate) fn tenant_ids_match(task: Option<&str>, caller: Option<&str>) -> bool {
    match (task, caller) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

impl A2AServer {
    /// Create a new A2A server backed by a `BaseChain`.
    pub fn new(chain: Arc<dyn BaseChain>) -> Self {
        let card = AgentCard::new(
            chain.name(),
            format!("Agent backed by {}", chain.name()),
            "http://localhost:8080",
        )
        .with_skill(AgentSkill::new(
            "default",
            chain.name(),
            format!("Agent backed by {}", chain.name()),
        ));
        Self {
            chain,
            card,
            store: Arc::new(InMemoryTaskStore::with_max_tasks(DEFAULT_MAX_TASKS)),
            message_ids: Arc::new(RwLock::new(MessageIdTable::default())),
            inflight_resumes: Arc::new(std::sync::Mutex::new(HashSet::new())),
            skill_router: None,
            event_bus: None,
            expected_token: None,
            auth_principals: HashMap::new(),
            multi_tenant: false,
            rate_limiter: None,
            task_ttl: Some(DEFAULT_TASK_TTL),
            sandbox: None,
            allowed_protocol_versions: {
                let mut versions = HashSet::new();
                // 0.3.0 and the accepted A2A 1.0 lines (B7 A2A-1.0 compat fix):
                // real 1.0 clients advertise "1.0"/"1.0.1" and must not be
                // rejected as speaking an unknown version.
                for v in ["0.3.0", "1.0", "1.0.1"] {
                    versions.insert(v.to_string());
                }
                versions
            },
            authenticator: None,
            // 0.25.0 secure default (C-A2A-1): do NOT trust a client-supplied
            // `owner` in request metadata. A self-reported owner is only honored
            // when the operator explicitly opts back in via
            // `with_trust_metadata_owner(true)`; owner is otherwise issued by the
            // server (auth principal stamp) or absent.
            trust_metadata_owner: false,
            cancellations: Arc::new(RwLock::new(HashMap::new())),
            in_flight: Arc::new(Semaphore::new(DEFAULT_MAX_IN_FLIGHT)),
            push_configs: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// Create a server backed directly by a stateful agent (P1-8).
    ///
    /// The [`AgentExecutor`] is adapted to the chain interface, so A2A tasks
    /// get genuine conversational continuity. Attach memory to the executor
    /// (`.with_memory(...)`) before wrapping for multi-turn state.
    pub fn from_agent(executor: Arc<AgentExecutor>) -> Self {
        Self::new(Arc::new(AgentExecutorChain::new(executor)))
    }

    /// Replace the default in-memory task store with a custom backend (P1-1).
    pub fn with_store(mut self, store: Arc<dyn TaskStore>) -> Self {
        self.store = store;
        self
    }

    /// Set the soft maximum number of tasks before LRU eviction.
    ///
    /// Only **terminal** tasks are evicted (FA-69): while every stored task is
    /// still live, the store temporarily exceeds this cap rather than dropping
    /// a running task whose worker may still persist a result.
    ///
    /// Replaces the store with a fresh in-memory store of the given capacity,
    /// discarding any tasks stored so far. Call this before sending tasks.
    pub fn with_max_tasks(mut self, max: usize) -> Self {
        self.store = Arc::new(InMemoryTaskStore::with_max_tasks(max.max(1)));
        self
    }

    /// Bound how many task/workflow executions may be in flight at once (F-06).
    ///
    /// A cap is installed by default (`DEFAULT_MAX_IN_FLIGHT`); use this to
    /// tune it. A `max` of `0` disables the bound (unbounded spawned workers).
    /// When the budget is exhausted a new `tasks/send` is rejected with a busy
    /// error (HTTP 429) rather than spawning yet another worker — a remote
    /// caller cannot drive unbounded CPU/upstream load through a burst.
    pub fn with_max_inflight_tasks(mut self, max: usize) -> Self {
        let permits = if max == 0 {
            Semaphore::MAX_PERMITS
        } else {
            max
        };
        self.in_flight = Arc::new(Semaphore::new(permits));
        self
    }

    /// Attach a skill router so `tasks/send` requests with a `skillId` are
    /// dispatched to a different chain (P2-4).
    pub fn with_skill_router(mut self, router: Arc<dyn SkillRouter>) -> Self {
        self.skill_router = Some(router);
        self
    }

    /// Attach a default skill router built from a static `skill_id -> chain`
    /// map (P2-4).
    pub fn with_skill_map(mut self, map: SkillMapRouter) -> Self {
        self.skill_router = Some(Arc::new(map));
        self
    }

    /// Enable streaming push notifications over an SSE-compatible channel
    /// (P2-1).
    ///
    /// Creates a `broadcast` channel with the given capacity and advertises
    /// `{"sse": true}` on the agent card. Subscribe with
    /// [`A2AServer::subscribe`].
    pub fn with_streaming(mut self, capacity: usize) -> Self {
        let (tx, _rx) = broadcast::channel(capacity.max(1));
        self.event_bus = Some(Arc::new(tx));
        self.card = self.card.clone().with_interfaces(json!({ "sse": true }));
        self
    }

    /// Subscribe to task push notifications, if streaming is enabled (P2-1).
    ///
    /// Returns `None` when the server was not built with
    /// [`A2AServer::with_streaming`].
    ///
    /// The returned receiver is the **raw process-global broadcast**: every
    /// subscriber receives every task's status/artifact events, with no
    /// per-task (or per-owner) isolation — the consuming layer must filter
    /// downstream (the HTTP `GET /events` endpoint does; this method alone
    /// does not). When you follow a single task, prefer
    /// `A2AServer::subscribe_task` (an `axum`-feature method), which narrows the
    /// bus at this boundary.
    pub fn subscribe(&self) -> Option<broadcast::Receiver<TaskPushNotification>> {
        self.event_bus.as_ref().map(|tx| tx.subscribe())
    }

    /// Subscribe to task push notifications for **one** task (0.27.0 T2:
    /// multi-way concurrency protection at the in-process boundary).
    ///
    /// [`A2AServer::subscribe`] leaks every task's events to every subscriber;
    /// this narrows the broadcast to `task_id` so an in-process consumer
    /// following one task never sees another's transitions — the same task
    /// isolation the HTTP `GET /events?taskId=` endpoint applies on the wire,
    /// multiplexed per subscriber here instead of shipping the whole bus to
    /// each connection. Ownership checks remain the caller's concern (the
    /// HTTP layer enforces them via [`A2AServer`]'s principal filter).
    ///
    /// Returns `None` when streaming was not enabled with `with_streaming`.
    #[cfg(feature = "axum")]
    pub fn subscribe_task(&self, task_id: impl Into<String>) -> Option<TaskEventStream> {
        self.event_bus
            .as_ref()
            .map(|tx| task_scoped_stream(tx.subscribe(), task_id.into()))
    }

    /// Require a bearer token on every request.
    ///
    /// Enables authentication on the server and advertises `bearer` as a
    /// supported scheme on the agent card. Requests without a matching
    /// `Authorization: Bearer <token>` header are rejected with a 401.
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.expected_token = Some(token.into());
        self.card = self
            .card
            .clone()
            .with_authentication(vec!["bearer".to_string()]);
        self
    }

    /// Register a per-identity bearer token bound to an owner principal.
    ///
    /// Unlike [`A2AServer::with_auth_token`] (one token shared by every
    /// caller, so no per-tenant identity exists), every token registered here
    /// names a distinct principal: requests authenticated with it run as that
    /// owner regardless of any `owner` field the client supplies, and the SSE
    /// stream only delivers notifications for that owner's tasks. Register one
    /// token per tenant/principal.
    pub fn with_auth_identity(
        mut self,
        token: impl Into<String>,
        owner: impl Into<String>,
    ) -> Self {
        if self.auth_principals.is_empty() && self.expected_token.is_none() {
            self.card = self
                .card
                .clone()
                .with_authentication(vec!["bearer".to_string()]);
        }
        self.auth_principals
            .insert(token.into(), Principal::from_owner(owner.into()));
        self
    }

    /// Register a bearer token bound to a shared `lc_core::Principal`
    /// (tenant id + subject).
    ///
    /// This is the multi-tenant entry: tasks created with the token persist
    /// both `tenant_id` and `owner`, and every task operation checks both. Use
    /// [`Self::with_multi_tenant`] to enable strict multi-tenant authorization
    /// (legacy ownerless tasks are then rejected until migrated).
    pub fn with_auth_principal(
        mut self,
        token: impl Into<String>,
        principal: lc_core::Principal,
    ) -> Self {
        if self.auth_principals.is_empty() && self.expected_token.is_none() {
            self.card = self
                .card
                .clone()
                .with_authentication(vec!["bearer".to_string()]);
        }
        self.auth_principals
            .insert(token.into(), Principal::from_core(&principal));
        self
    }

    /// Enables explicit multi-tenant authorization.
    ///
    /// Default (`false`) keeps the legacy single-tenant compatibility where
    /// ownerless tasks are open. When enabled, callers must present an
    /// identity-bound principal with matching tenant id and owner; shared
    /// tokens only access shared-owned tasks, and legacy ownerless tasks are
    /// denied until an administrator migrates them.
    pub fn with_multi_tenant(mut self, enabled: bool) -> Self {
        self.multi_tenant = enabled;
        self
    }

    /// Administrator migration: bind an existing legacy (ownerless or
    /// single-tenant) task to a tenant-aware principal.
    ///
    /// Multi-tenant mode denies legacy ownerless tasks until an administrator
    /// migrates them explicitly. This method is intentionally not exposed over
    /// the A2A wire; hosts call it from an authenticated administrative path.
    pub async fn migrate_task_owner(
        &self,
        task_id: &str,
        principal: &lc_core::Principal,
    ) -> Result<A2ATask, String> {
        if principal.tenant_id.trim().is_empty() || principal.subject.trim().is_empty() {
            return Err("migration requires a non-empty tenant_id and subject".to_string());
        }
        let stored = self
            .store
            .get(task_id)
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| format!("task '{task_id}' not found"))?;
        let expected_owner = stored.task.owner.clone();
        let expected_tenant = stored.task.tenant_id.clone();
        let migrated = self
            .store
            .migrate_task_owner(
                task_id,
                expected_owner.as_deref(),
                expected_tenant.as_deref(),
                principal,
            )
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| {
                format!(
                    "task '{task_id}' ownership changed concurrently; reload and retry migration"
                )
            })?;
        Ok(migrated.task)
    }

    /// Install a custom [`Authenticator`] as the sole authority for resolving
    /// a bearer token to a [`Principal`].
    ///
    /// When set, `check_auth` delegates to it and ignores the legacy
    /// `expected_token`/`auth_principals` tables. The returned principal drives
    /// owner-based authorization and SSE notification filtering.
    pub fn with_authenticator(mut self, authenticator: Arc<dyn Authenticator>) -> Self {
        self.authenticator = Some(authenticator);
        self.card = self
            .card
            .clone()
            .with_authentication(vec!["bearer".to_string()]);
        self
    }

    /// Whether a client-supplied metadata `owner` is trusted on the
    /// *unauthenticated* boundary (defaults to `false` — the 0.25.0 secure
    /// default, see MIGRATION).
    ///
    /// The authenticated boundary (via [`Self::with_auth_token`] /
    /// [`Self::with_auth_identity`] / [`Self::with_authenticator`]) never trusts
    /// metadata: the server stamps the request with the authenticated principal,
    /// and any client `owner` is ignored regardless of this flag. With this flag
    /// off (default), an unauthenticated caller's self-reported `owner` is
    /// ignored too, so no request can create or claim an owned task without
    /// authenticating. Opt in to `true` only to restore the legacy pre-0.25
    /// behavior where a naked metadata `owner` is believed on servers that front
    /// the crate with their own authenticating proxy.
    pub fn with_trust_metadata_owner(mut self, trust: bool) -> Self {
        self.trust_metadata_owner = trust;
        self
    }

    /// Whether any authentication is configured on this server.
    pub fn has_auth(&self) -> bool {
        self.authenticator.is_some()
            || self.expected_token.is_some()
            || !self.auth_principals.is_empty()
    }

    /// Attach a rate limiter applied to every incoming request.
    pub fn with_rate_limiter(mut self, limiter: Arc<RateLimiter>) -> Self {
        self.rate_limiter = Some(limiter);
        self
    }

    /// Attach a sandbox policy. Its payload-size limit is enforced on every
    /// incoming request (oversized envelopes get a `-32600`/HTTP 413 error);
    /// its path/network rules govern the delegated agent's own tool access
    /// and are checked via [`SandboxConfig::check`] there (0.25.0).
    pub fn with_sandbox(mut self, sandbox: Arc<SandboxConfig>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    /// The configured sandbox, if any. Used by HTTP layers that can measure
    /// the raw wire body before JSON-RPC parsing.
    pub fn sandbox(&self) -> Option<&SandboxConfig> {
        self.sandbox.as_deref()
    }

    /// Accept an additional A2A `protocolVersion` on incoming requests
    /// (0.25.0). `0.3.0` is accepted by default; only requests that
    /// explicitly carry a `protocolVersion` are checked.
    pub fn with_supported_protocol_version(mut self, version: impl Into<String>) -> Self {
        self.allowed_protocol_versions.insert(version.into());
        self
    }

    /// Set the task time-to-live before expiry cleanup (`None` disables expiry).
    pub fn with_task_ttl(mut self, ttl: Option<Duration>) -> Self {
        self.task_ttl = ttl;
        self
    }

    /// Spawn a background sweeper that periodically scans for expired tasks
    /// (P1-2), in addition to the lazy cleanup on the read paths.
    ///
    /// The loop calls `sweep_expired_tasks` every `interval` (clamped to at
    /// least 1s). It runs until the current Tokio runtime shuts down. If the
    /// server has no TTL configured (`with_task_ttl(None)`), no task is
    /// spawned — there is nothing to expire.
    pub fn with_background_cleanup(self, interval: Duration) -> Self {
        let Some(ttl) = self.task_ttl else {
            return self;
        };
        let store = self.store.clone();
        // Clamp away a zero interval (which `tokio::time::interval` rejects);
        // sub-second intervals are allowed so tests can drive the sweeper fast.
        let interval = interval.max(Duration::from_millis(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            // The first tick completes immediately; consume it so the first
            // sweep happens after one full interval.
            ticker.tick().await;
            loop {
                ticker.tick().await;
                sweep_expired_tasks(&store, ttl).await;
            }
        });
        self
    }

    /// Set a custom agent card.
    pub fn with_card(mut self, card: AgentCard) -> Self {
        self.card = card;
        self
    }

    /// Get the agent card (for `GET /.well-known/agent-card.json`).
    pub fn get_agent_card(&self) -> &AgentCard {
        &self.card
    }

    /// Handle an incoming A2A request (for `POST /`).
    ///
    /// Applies the optional rate limiter, then dispatches based on the
    /// request method:
    /// - `tasks/send` -> acknowledge a new async task (or continue one)
    /// - `tasks/get` -> return a stored task
    /// - `tasks/cancel` -> cancel a stored task
    /// - `tasks/list` -> list stored tasks
    /// - unknown method -> method_not_found error
    pub async fn handle_a2a_request(&self, req: A2ARequest) -> A2AResponse {
        // C-A2A-1 fail-closed: this plain (in-process) entry has no bearer
        // channel of its own — the HTTP/SSE layers extract `Authorization` and
        // call [`Self::handle_a2a_request_authenticated`]. Delegate here with
        // `bearer = None` so an auth-configured server surfaces a 401 instead of
        // silently serving an unauthenticated caller (the legacy behavior
        // honored a self-reported metadata `owner` without any credential).
        self.handle_a2a_request_authenticated(req, None).await
    }

    /// Legacy compatibility funnel: dispatch with a boundary-resolved owner
    /// only (tenant-less single-tenant caller).
    #[allow(dead_code)]
    pub(crate) async fn handle_a2a_request_with_owner(
        &self,
        req: A2ARequest,
        owner: Option<&str>,
    ) -> A2AResponse {
        let caller = owner
            .map(Caller::legacy_owner)
            .unwrap_or_else(Caller::anonymous);
        self.handle_a2a_request_with_caller(req, caller).await
    }

    /// Shared dispatch funnel: apply the JSON-RPC / protocol-version / sandbox /
    /// rate-limit checks, then dispatch with the boundary-resolved caller.
    pub(crate) async fn handle_a2a_request_with_caller(
        &self,
        req: A2ARequest,
        caller: Caller,
    ) -> A2AResponse {
        // 0.25.0 contract enforcement: the JSON-RPC envelope must be 2.0 and
        // an explicitly advertised A2A protocolVersion must be one this
        // server speaks. Failures use the JSON-RPC invalid-request code.
        if req.jsonrpc != "2.0" {
            return A2AResponse::error(
                req.id,
                -32600,
                format!("unsupported JSON-RPC version: {}", req.jsonrpc),
            );
        }
        if let Some(version) = req.protocol_version() {
            if !self.allowed_protocol_versions.contains(version) {
                return A2AResponse::error(
                    req.id,
                    -32600,
                    format!("unsupported A2A protocolVersion: {version}"),
                );
            }
        }
        if let Some(sandbox) = &self.sandbox {
            // Framework-neutral fallback: measure the re-serialized request.
            // The axum layer additionally measures the raw wire body.
            let size = serde_json::to_vec(&req).map(|b| b.len()).unwrap_or(0);
            if !sandbox.accepts_payload(size) {
                return A2AResponse::error(
                    req.id,
                    413,
                    format!("request payload of {size} bytes exceeds sandbox limit"),
                );
            }
        }
        // 0.22.0 audit fix (H-P3): bind the permit in the enclosing scope so
        // it is held across the dispatch await. Holding it in a temporary
        // `if let` value dropped it at the end of the statement, before the
        // dispatch ran, so the concurrency cap never applied.
        let _permit = match &self.rate_limiter {
            Some(limiter) => match limiter.try_acquire().await {
                Ok(permit) => Some(permit),
                Err(e) => return A2AResponse::error(req.id, 429, e.to_string()),
            },
            None => None,
        };
        self.dispatch(req, caller).await
    }

    /// Handle an incoming request with an optional bearer token.
    ///
    /// If the server was configured with [`A2AServer::with_auth_token`],
    /// requests without a matching bearer token are rejected with a 401.
    pub async fn handle_a2a_request_authenticated(
        &self,
        req: A2ARequest,
        bearer: Option<&str>,
    ) -> A2AResponse {
        let principal = match self.check_auth(req.id, bearer) {
            Ok(principal) => principal,
            Err(resp) => return *resp,
        };
        // C-A2A-1: the authenticated principal is authoritative and is stamped
        // as the task owner regardless of the legacy `trust_metadata_owner`
        // flag; a client self-reported owner can never impersonate another
        // tenant. When a shared/system token resolves no principal, ownership
        // falls back to the unauthenticated rules in [`Self::resolve_owner`].
        let caller = self.resolve_caller(&req, principal.as_ref());
        self.handle_a2a_request_with_caller(req, caller).await
    }

    /// Validate the bearer token if the server requires one.
    ///
    /// Returns `Ok(())` when no token is configured or the token matches;
    /// otherwise `Err` carries the 401 [`A2AResponse`] to return to the caller.
    ///
    /// Shared by the JSON-RPC handler and the SSE streaming endpoint so a
    /// `with_auth_token` server cannot be bypassed by connecting to `/events`
    /// directly (0.20.0 S4 G1).
    // Err 装箱:A2AResponse 最宽 136+ 字节,clippy::result_large_err 要求收窄;
    // 401 响应是仅有的 Err 形态,装箱后调用方按需解包。
    /// Authenticate a presented bearer token.
    ///
    /// Returns the owner principal when the token is identity-bound
    /// ([`A2AServer::with_auth_identity`]); `None` for the shared
    /// [`A2AServer::with_auth_token`] token or an auth-disabled server.
    pub(crate) fn check_auth(
        &self,
        req_id: u64,
        bearer: Option<&str>,
    ) -> Result<Option<Principal>, Box<A2AResponse>> {
        // A custom authenticator is the sole authority when installed (B7).
        // Otherwise materialize the legacy fields into the default StaticBearer
        // so there is exactly one authentication path (constant-time compare).
        let authenticator: Arc<dyn Authenticator> = match &self.authenticator {
            Some(a) => a.clone(),
            None => Arc::new(self.static_bearer()),
        };
        match authenticator.authenticate(bearer) {
            Ok(Some(principal)) => Ok(Some(principal)),
            Ok(None) => Ok(None),
            // 0.27.x: echo the request id so a JSON-RPC caller gets a 401 whose id
            // matches its request (JSON-RPC requires the response id to mirror it).
            Err(e) => Err(Box::new(A2AResponse::error(req_id, 401, e.to_string()))),
        }
    }

    /// The default static-bearer authenticator built from the legacy
    /// `expected_token` / `auth_principals` configuration. Constant-time
    /// comparison; identity tokens resolve to a principal, the shared token to
    /// none.
    fn static_bearer(&self) -> StaticBearer {
        let mut bearer = StaticBearer::new();
        if let Some(token) = &self.expected_token {
            bearer = bearer.with_shared_token(token.clone());
        }
        for (token, principal) in &self.auth_principals {
            bearer = bearer.with_principal(token.clone(), principal.clone());
        }
        bearer
    }

    /// Whether `principal` may receive a push notification for `task_id`.
    ///
    /// An identity-bound SSE connection only sees its own tasks; an unknown or
    /// already-evicted task is hidden rather than leaked. An open or
    /// shared-token server (`principal == None`) preserves the prior behavior
    /// of delivering every notification.
    //
    // The only production call site lives in the axum SSE handler; with the
    // default feature set (no axum) the method is exercised only by tests.
    #[allow(dead_code)]
    pub(crate) async fn notification_visible(
        &self,
        principal: Option<&str>,
        task_id: &str,
    ) -> bool {
        match principal {
            Some(owner) => {
                self.task_visible_to_caller(&Caller::legacy_owner(owner), task_id)
                    .await
            }
            // Open server keeps the legacy "deliver everything" behavior.
            None if !self.has_auth() => true,
            // Shared/system token connection on an auth-configured server: only
            // tasks owned by the shared principal are visible.
            None => {
                self.task_visible_to_caller(&Caller::shared(), task_id)
                    .await
            }
        }
    }

    /// Resolves the boundary caller for an authenticated principal (or shared /
    /// anonymous when `principal` is `None`).
    #[allow(dead_code)]
    pub(crate) fn caller_for_principal(&self, principal: Option<&Principal>) -> Caller {
        match principal {
            Some(principal) => Caller::from_principal(principal),
            None if self.has_auth() => Caller::shared(),
            None => Caller::anonymous(),
        }
    }

    /// Whether `caller` may see notifications for `task_id`.
    pub(crate) async fn task_visible_to_caller(&self, caller: &Caller, task_id: &str) -> bool {
        match self.store.get(task_id).await {
            Ok(Some(stored)) => self.caller_owns(caller, &stored.task),
            _ => false,
        }
    }

    /// Dispatch a request to the matching handler.
    ///
    /// Requests carrying a W3C-style `trace_id` in metadata are logged so a
    /// distributed trace can be followed across agents (P1-5).
    async fn dispatch(&self, req: A2ARequest, caller: Caller) -> A2AResponse {
        if let Some(trace_id) = req.trace_id() {
            log::debug!(
                "a2a request method={} id={} trace_id={}",
                req.method,
                req.id,
                trace_id
            );
        }
        match req.method.as_str() {
            "tasks/send" | "message/send" | "SendMessage" => {
                self.handle_tasks_send(req, caller).await
            }
            // P2-9: streaming subscribe — acknowledged like `tasks/send`, then
            // increments are pushed over the SSE/broadcast bus.
            "tasks/sendSubscribe" | "message/stream" | "SendStreamingMessage" => {
                self.handle_tasks_send_subscribe(req, caller).await
            }
            "tasks/get" | "task/get" | "GetTask" => self.handle_tasks_get(req, caller).await,
            "tasks/cancel" | "task/cancel" | "CancelTask" => {
                self.handle_tasks_cancel(req, caller).await
            }
            "tasks/list" => self.handle_tasks_list(req, caller).await,
            // PROTO-02: per-task webhook configuration (stored, not delivered).
            "tasks/pushNotificationConfig/set" => self.handle_push_config_set(req, caller).await,
            "tasks/pushNotificationConfig/get" => self.handle_push_config_get(req, caller).await,
            "tasks/pushNotificationConfig/list" => self.handle_push_config_list(req, caller).await,
            "tasks/pushNotificationConfig/delete" => {
                self.handle_push_config_delete(req, caller).await
            }
            // PROTO-02: re-attach to a task's stream without re-sending it.
            "tasks/resubscribe" => self.handle_tasks_resubscribe(req, caller).await,
            "tasks/runWorkflow" => self.handle_workflow_run(req, caller).await,
            _ => A2AResponse::from_error_data(req.id, A2AErrorData::method_not_found()),
        }
    }

    /// Resolve the trusted caller for a request (C-A2A-1 + multi-tenant).
    ///
    /// The authenticated principal is authoritative. A shared/system token on
    /// an auth-configured server maps to the reserved shared owner so it cannot
    /// access identity-bound tenant tasks (and vice versa). On an open server
    /// the legacy metadata-owner trust only applies when explicitly enabled.
    fn resolve_caller(&self, req: &A2ARequest, principal: Option<&Principal>) -> Caller {
        if let Some(principal) = principal {
            return Caller::from_principal(principal);
        }
        if self.has_auth() {
            return Caller::shared();
        }
        if self.trust_metadata_owner {
            if let Some(owner) = req.owner() {
                if !owner.trim().is_empty() {
                    return Caller::legacy_owner(owner);
                }
            }
        }
        Caller::anonymous()
    }

    /// Whether `caller` may access a task.
    ///
    /// Single-tenant default: legacy ownerless tasks stay accessible, owned
    /// tasks require the same resolved owner. Multi-tenant mode: both tenant id
    /// and owner must match an identity-bound principal; shared tokens only
    /// access shared-owned tasks; ownerless legacy tasks are denied until
    /// migrated.
    fn caller_owns(&self, caller: &Caller, task: &A2ATask) -> bool {
        if self.multi_tenant {
            if caller.shared {
                return task.owner.as_deref() == Some(SHARED_OWNER) && task.tenant_id.is_none();
            }
            return match (
                task.owner.as_deref(),
                task.tenant_id.as_deref(),
                caller.owner.as_deref(),
                caller.tenant_id.as_deref(),
            ) {
                (Some(task_owner), Some(task_tenant), Some(owner), Some(tenant)) => {
                    task_owner == owner && task_tenant == tenant
                }
                _ => false,
            };
        }
        // Single-tenant compatibility: ownerless legacy tasks remain open;
        // owned tasks require the same owner. When either side carries a tenant
        // id, tenant ids must also match exactly (both Some and equal).
        match (&task.owner, &caller.owner) {
            (Some(task_owner), Some(caller_owner)) => {
                task_owner == caller_owner
                    && tenant_ids_match(task.tenant_id.as_deref(), caller.tenant_id.as_deref())
            }
            (Some(_), None) => false,
            (None, _) => match (&task.tenant_id, &caller.tenant_id) {
                (Some(task_tenant), Some(caller_tenant)) => task_tenant == caller_tenant,
                (Some(_), None) => false,
                _ => true,
            },
        }
    }

    /// Namespace a `message_id` by the caller's tenant/owner so unrelated
    /// principals can safely reuse the same client-chosen id.
    fn scoped_message_id(&self, caller: &Caller, mid: &str) -> String {
        let tenant = caller.tenant_id.as_deref().unwrap_or("");
        let owner = if caller.shared {
            SHARED_OWNER
        } else {
            caller.owner.as_deref().unwrap_or("")
        };
        format!("{}:{tenant}:{}:{owner}:{mid}", tenant.len(), owner.len())
    }

    /// Resolve the chain for a skill id, falling back to the default chain
    /// (P2-4).
    fn resolve_chain(&self, skill_id: Option<&str>) -> Arc<dyn BaseChain> {
        if let Some(sid) = skill_id {
            if let Some(router) = &self.skill_router {
                if let Some(chain) = router.chain_for(sid) {
                    return chain;
                }
            }
        }
        self.chain.clone()
    }

    /// Reserve a `message_id` for an idempotent `tasks/send` (P1-6).
    ///
    /// The reservation makes the check-then-act atomic: only the caller that
    /// wins the claim may create the task, so two concurrent retries with the
    /// same `message_id` cannot both run the chain.
    ///
    /// Returns:
    /// - `Ok(Some(task_id))`: a prior send with this `message_id` completed
    ///   and its task still exists.
    /// - `Ok(None)`: this caller won the reservation; it must create the task
    ///   and then call [`Self::finish_message_id`], or [`Self::abort_message_id`]
    ///   if creation fails.
    /// - `Err(())`: another request with the same `message_id` is being
    ///   processed right now; the caller should return a retryable error.
    async fn reserve_message_id(&self, mid: &str) -> Result<Option<String>, ()> {
        // Read the current mapping under a short lock; never await inside it.
        let mapped = { self.message_ids.read().await.get(mid).cloned() };
        if let Some(task_id) = mapped {
            if !task_id.is_empty() {
                return match self.store.get(&task_id).await {
                    Ok(Some(_)) => Ok(Some(task_id)),
                    // Referenced task evicted/expired: reclaim the id.
                    _ => {
                        // 0.27.x: surface the silent eviction-path reclaim (the
                        // referenced task was LRU-evicted or expired) instead of
                        // silently re-binding the message id.
                        log::warn!(
                            "message id {mid} referenced task {task_id} that is no longer \
                             stored (evicted/expired); reclaiming the id"
                        );
                        // `claim_message_id` cannot reclaim here: it treats a
                        // non-empty mapping as a finished send and returns the
                        // stale task id again, so the caller aborts without
                        // clearing the reservation and every retry re-runs the
                        // chain. Replace the stale mapping with an in-flight one.
                        self.reclaim_message_id(mid, &task_id).await
                    }
                };
            }
            // In-flight reservation by another request.
            return Err(());
        }
        self.claim_message_id(mid).await
    }

    /// Atomically claim `mid`, inserting an in-flight marker.
    async fn claim_message_id(&self, mid: &str) -> Result<Option<String>, ()> {
        let mut guard = self.message_ids.write().await;
        match guard.get(mid).cloned() {
            Some(task_id) if !task_id.is_empty() => Ok(Some(task_id)), // finished concurrently
            Some(_) => Err(()),                                        // claimed concurrently
            None => {
                guard.insert(mid.to_string(), String::new());
                Ok(None)
            }
        }
    }

    /// Replaces a mapping that points at an evicted/expired task with a fresh
    /// in-flight reservation, atomically.
    ///
    /// The stale mapping must still be the one observed by the caller: between
    /// the read and this write another request may have finished a real task
    /// for `mid`, in which case that result is returned instead of stealing it.
    async fn reclaim_message_id(
        &self,
        mid: &str,
        stale_task_id: &str,
    ) -> Result<Option<String>, ()> {
        let mut guard = self.message_ids.write().await;
        match guard.get(mid).map(String::as_str) {
            Some(current) if current == stale_task_id => {
                guard.remove(mid);
                guard.insert(mid.to_string(), String::new());
                Ok(None)
            }
            // Another request is currently processing this id.
            Some("") => Err(()),
            // A concurrent send already rebound it to a live task.
            Some(current) => Ok(Some(current.to_string())),
            None => {
                guard.insert(mid.to_string(), String::new());
                Ok(None)
            }
        }
    }

    /// Record that a send carrying `mid` created task `task_id`.
    async fn finish_message_id(&self, mid: &str, task_id: &str) {
        self.message_ids
            .write()
            .await
            .insert(mid.to_string(), task_id.to_string());
    }

    /// Release an unused `message_id` reservation (task creation failed).
    async fn abort_message_id(&self, mid: &str) {
        self.message_ids.write().await.remove(mid);
    }

    /// Release a `message_id` reservation held by a continuation that failed
    /// before completing, so a retry can claim it again.
    async fn release_resume_id(&self, message_id: &Option<String>) {
        if let Some(mid) = message_id {
            self.abort_message_id(mid).await;
        }
    }

    /// Claim a task id for an in-flight resume (P2-3).
    ///
    /// Returns `None` if the task is already being resumed by another request.
    /// The returned guard releases the claim on drop, covering every exit path
    /// (early returns included).
    fn begin_resume(&self, task_id: &str) -> Option<InflightResume> {
        let mut guard = self
            .inflight_resumes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.contains(task_id) {
            return None;
        }
        guard.insert(task_id.to_string());
        Some(InflightResume {
            inner: self.inflight_resumes.clone(),
            task_id: task_id.to_string(),
        })
    }

    /// Lazily expire tasks older than the configured TTL.
    ///
    /// Terminal tasks older than the TTL are removed to bound memory; live
    /// tasks older than the TTL are transitioned to `expired`.
    async fn cleanup_expired_tasks(&self) {
        let Some(ttl) = self.task_ttl else {
            return;
        };
        sweep_expired_tasks(&self.store, ttl).await;
    }
}

#[cfg(test)]
mod tests;
