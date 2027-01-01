//! Durable run submission, worker loop and read API for the runtime.
//!
//! The service is transport-independent: [`RunService`] owns a journal, a
//! scheduler and a [`RunRunner`]. [`router`] exposes it over HTTP:
//!
//! - `POST /v1/runs` — enqueue `{"input": "...", "run_id"?: "..."}`
//! - `GET /v1/runs/{id}` — queue state, run status and output
//! - `GET /v1/runs/{id}/events` — the recorded event stream

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::extract::{Form, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::FutureExt;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::ReceiverStream;

use lc_agents::durable::{
    RedactionField, RunEvent, RunEventDraft, RunEventKind, RunHandle, RunJournal, RunRequest,
    RunRequestStatus, RunScheduler, RunStatus,
};
use lc_agents::ChatBackend;
use lc_core::{Principal, RunOwnership};
use lc_schema::Message;

use crate::claims::{ClaimOutcome, ClaimStore, MemoryClaimStore, DEFAULT_CLAIM_TTL_MS};
use crate::identity::{
    ownership_from_events, ownership_payload, IdentityConfig, IdentityResolution,
    RUN_OWNERSHIP_ABORTED_EVENT, RUN_OWNERSHIP_EVENT,
};
use crate::progress::{progress_from_events, HandoffRecord, TaskProgress};
mod ag_ui;
#[cfg(feature = "artifacts")]
mod artifacts;
mod diagnostics;
mod inbox;
pub use diagnostics::{DiagnosticComparison, DiagnosticEvent, RunDiagnostics};
pub use inbox::{InboxCursor, InboxEntry, InboxFilter, InboxPage};

use crate::trace::{
    build_trace_with_queue, ActionChannel, TraceActionError, TraceActionLog, TraceActionRequest,
    TraceActionResult, TraceActionStatus, TraceExtras, TracePendingKind, TraceView,
};

/// Error returned by the run service.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// Journal backend failure.
    #[error("run journal: {0}")]
    Journal(String),
    /// Scheduler backend failure.
    #[error("run scheduler: {0}")]
    Scheduler(String),
    /// Runner failure.
    #[error("run runner: {0}")]
    Runner(String),
    /// The run was cancelled while the worker was executing it.
    #[error("run cancelled: {0}")]
    Cancelled(String),
    /// The journal is not complete enough to rebuild the run.
    #[error("run recovery data is incomplete: {0}")]
    RecoveryIncomplete(String),
    /// No journal events or queue entry exist for the run.
    #[error("run not found: {0}")]
    NotFound(String),
    /// The id is already queued, leased, completed or cancelled.
    #[error("run id already exists: {0}")]
    Duplicate(String),
    /// The service and runner are configured with different journals.
    #[error("run configuration error: {0}")]
    Configuration(String),
    /// The resume marker is recorded, but the queue update failed. Recovery
    /// will enqueue the run on the next worker start.
    #[error("resume intent recorded; queue update pending: {0}")]
    ResumePending(String),
    /// Evidence report store failure.
    #[error("evidence store: {0}")]
    Evidence(String),
    /// Trace context store failure.
    #[error("trace context: {0}")]
    TraceContext(String),
    /// Caller is not authorized for this run (multi-tenant ownership).
    #[error("run forbidden: {0}")]
    Forbidden(String),
    /// Another instance is currently executing this exact action/input.
    #[error("run action in progress: {0}")]
    InProgress(String),
    /// Shared claim store failure.
    #[error("run claim store: {0}")]
    Claim(String),
}

/// Typed result of one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunOutcome {
    /// The run produced an answer.
    Succeeded {
        /// Final answer.
        output: String,
    },
    /// The run failed.
    Failed {
        /// Error text.
        error: String,
    },
    /// The run cannot continue until an external condition changes.
    Paused {
        /// Reason.
        reason: String,
    },
    /// The run was cancelled.
    Cancelled {
        /// Reason.
        reason: String,
    },
}

/// Executes one claimed run.
#[async_trait]
pub trait RunRunner: Send + Sync {
    /// Runs the task and returns its final answer.
    async fn run(&self, run_id: &str, input: &str) -> Result<String, String>;

    /// Typed outcome used by the scheduler. The default maps `run` into
    /// success/failure; agent runners override it to distinguish a paused run
    /// (for example an unknown tool result) from a permanent failure.
    async fn run_outcome(&self, run_id: &str, input: &str) -> Result<RunOutcome, String> {
        match self.run(run_id, input).await {
            Ok(output) => Ok(RunOutcome::Succeeded { output }),
            Err(error) => Ok(RunOutcome::Failed { error }),
        }
    }

    /// Fenced variant used when the runner writes to a journal. The default
    /// ignores the fence (backends without journal ownership).
    async fn run_outcome_fenced(
        &self,
        run_id: &str,
        input: &str,
        fence: u64,
    ) -> Result<RunOutcome, String> {
        let _ = fence;
        self.run_outcome(run_id, input).await
    }

    /// Fenced variant with optional bounded context (for example a handoff
    /// prompt) prepended for the model. The journal `RunStarted.input` remains
    /// the original task input.
    async fn run_outcome_fenced_with_context(
        &self,
        run_id: &str,
        input: &str,
        context: Option<&str>,
        fence: u64,
    ) -> Result<RunOutcome, String> {
        match context.filter(|context| !context.trim().is_empty()) {
            Some(context) => {
                let combined = format!("{context}\n\n{input}");
                self.run_outcome_fenced(run_id, &combined, fence).await
            }
            None => self.run_outcome_fenced(run_id, input, fence).await,
        }
    }

    /// Requests a cooperative pause for a running run. Returns `true` when the
    /// runner accepted the request; the run pauses at its next safe boundary.
    fn request_pause(&self, _run_id: &str) -> bool {
        false
    }

    /// Whether the runner's executor writes `RunStarted` and the terminal
    /// events itself. When true the service does not duplicate them.
    fn owns_lifecycle(&self) -> bool {
        false
    }

    /// Store id of the journal the runner's executors write to, when known.
    fn journal_store_id(&self) -> Option<String> {
        None
    }
}

/// Adapts a [`ChatBackend`] into a single-turn run runner.
pub struct BackendRunner<B: ChatBackend> {
    backend: Arc<B>,
}

impl<B: ChatBackend> BackendRunner<B> {
    /// Wraps a chat backend.
    pub fn new(backend: Arc<B>) -> Self {
        Self { backend }
    }
}

#[async_trait]
impl<B: ChatBackend + 'static> RunRunner for BackendRunner<B> {
    async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
        let result = self
            .backend
            .complete(vec![Message::human(input.to_string())])
            .await?;
        Ok(result.content)
    }
}

/// A factory that builds an [`lc_agents::AgentExecutor`] for a given durable run id.
///
/// The factory owns the journal, checkpointer and tool set. It should pass the
/// received `run_id` to `with_durable_run_id` (and use it as the checkpoint
/// thread id) so a restarted worker resumes the same run instead of starting a
/// new one.
pub type AgentExecutorFactory =
    Arc<dyn Fn(&str) -> Result<Arc<lc_agents::AgentExecutor>, String> + Send + Sync>;

/// Adapts an [`lc_agents::AgentExecutor`] into a [`RunRunner`].
///
/// Unlike [`BackendRunner`], this drives the full agent loop and lets the
/// executor's journal/checkpoint recovery reuse completed work after a crash.
pub struct AgentExecutorRunner {
    journal_store_id: String,
    factory: AgentExecutorFactory,
    /// Active run controls so the service can request a cooperative pause.
    controls: std::sync::Mutex<std::collections::HashMap<String, lc_agents::executor::RunControl>>,
}

impl AgentExecutorRunner {
    /// Creates the runner from the runtime journal and an executor factory.
    ///
    /// The factory's executor must attach the same journal (store id) and the
    /// run id it is called with; otherwise the runtime and the agent would
    /// write to different histories.
    pub fn new(journal: Arc<dyn RunJournal>, factory: AgentExecutorFactory) -> Self {
        Self {
            journal_store_id: journal.store_id(),
            factory,
            controls: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn build(&self, run_id: &str, fence: u64) -> Result<Arc<lc_agents::AgentExecutor>, String> {
        let mut executor = (self.factory)(run_id)?;
        if !executor.has_durable_journal()
            || executor.durable_run_id() != Some(run_id)
            || executor.durable_journal_store_id().as_deref()
                != Some(self.journal_store_id.as_str())
        {
            return Err(format!(
                "executor factory must use the runtime journal and run id '{run_id}'"
            ));
        }
        Arc::get_mut(&mut executor)
            .ok_or_else(|| "executor factory must return a fresh executor".to_string())?
            .set_durable_fence(fence);
        let control = lc_agents::executor::RunControl::new();
        self.controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(run_id.to_string(), control.clone());
        let owned = Arc::try_unwrap(executor)
            .map_err(|_| "executor factory must return a fresh executor".to_string())?;
        Ok(Arc::new(owned.with_run_control(control)))
    }

    async fn invoke_fenced(
        &self,
        run_id: &str,
        input: &str,
        fence: u64,
        context: Option<&str>,
    ) -> Result<RunOutcome, String> {
        let executor = self.build(run_id, fence)?;
        let combined = match context.filter(|context| !context.trim().is_empty()) {
            Some(context) => format!("{context}\n\n{input}"),
            None => input.to_string(),
        };
        let outcome = std::panic::AssertUnwindSafe(executor.invoke(combined))
            .catch_unwind()
            .await;
        self.controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(run_id);
        match outcome {
            Ok(Ok(output)) => Ok(RunOutcome::Succeeded { output }),
            Ok(Err(error)) => Ok(agent_error_outcome(error)),
            Err(_) => Ok(RunOutcome::Failed {
                error: "agent executor panicked".to_string(),
            }),
        }
    }
}

#[async_trait]
impl RunRunner for AgentExecutorRunner {
    async fn run(&self, run_id: &str, input: &str) -> Result<String, String> {
        let executor = self.build(run_id, 0)?;
        let output = std::panic::AssertUnwindSafe(executor.invoke(input.to_string()))
            .catch_unwind()
            .await;
        self.controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(run_id);
        match output {
            Ok(result) => result.map_err(|error| error.to_string()),
            Err(_) => Err("agent executor panicked".to_string()),
        }
    }

    async fn run_outcome(&self, run_id: &str, input: &str) -> Result<RunOutcome, String> {
        self.invoke_fenced(run_id, input, 0, None).await
    }

    async fn run_outcome_fenced(
        &self,
        run_id: &str,
        input: &str,
        fence: u64,
    ) -> Result<RunOutcome, String> {
        self.invoke_fenced(run_id, input, fence, None).await
    }

    async fn run_outcome_fenced_with_context(
        &self,
        run_id: &str,
        input: &str,
        context: Option<&str>,
        fence: u64,
    ) -> Result<RunOutcome, String> {
        self.invoke_fenced(run_id, input, fence, context).await
    }

    fn request_pause(&self, run_id: &str) -> bool {
        self.controls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(run_id)
            .is_some_and(|control| {
                control.request_pause();
                true
            })
    }

    fn owns_lifecycle(&self) -> bool {
        // The executor writes RunStarted and its own terminal event.
        true
    }

    fn journal_store_id(&self) -> Option<String> {
        Some(self.journal_store_id.clone())
    }
}

fn agent_error_outcome(error: lc_agents::AgentError) -> RunOutcome {
    // `is_resume` also sees a `BatchAborted` wrapping a recoverable error, so
    // a parallel-batch pause does not become a permanent failure.
    if error.is_resume() {
        RunOutcome::Paused {
            reason: error.to_string(),
        }
    } else {
        RunOutcome::Failed {
            error: error.to_string(),
        }
    }
}

/// Journal + scheduler + runner.
pub struct RunService {
    #[cfg(feature = "managed")]
    pub(crate) managed: Option<crate::managed::Store>,
    #[cfg(feature = "managed")]
    cancel_worker: Arc<tokio::sync::Mutex<()>>,
    journal: Arc<dyn RunJournal>,
    scheduler: Arc<dyn RunScheduler>,
    runner: Arc<dyn RunRunner>,
    worker: String,
    lease: Duration,
    policy: Arc<lc_agents::durable::DurablePolicy>,
    evidence: Arc<dyn crate::evidence::EvidenceReportStore>,
    #[cfg(feature = "artifacts")]
    workspace_artifacts: Option<Arc<lc_tools::execution_env::WorkspaceArtifactStore>>,
    approvals: Option<Arc<dyn crate::governance::ApprovalStore>>,
    operations: Option<Arc<dyn crate::operations::RemoteOperationStore>>,
    trace_actions: Mutex<HashMap<String, Arc<Mutex<TraceActionLog>>>>,
    /// Owner/tenant exposed on every trace for this service. When set, trace
    /// pages require an authenticated actor matching this owner.
    trace_owner: Option<String>,
    /// Header name trusted as the authenticated actor for trace actions (for
    /// example set by a host proxy that strips client-supplied values). When
    /// unset, the header is ignored and only ownerless runs accept the
    /// default `http-client` actor.
    trusted_actor_header: Option<String>,
    identity: IdentityConfig,
    claims: Arc<dyn ClaimStore>,
    /// When true, action/input submissions fail unless the configured claim
    /// store is shared across processes (for example `FileClaimStore`).
    require_shared_claims: bool,
    /// Counts completed claim operations; every `claim_prune_interval`
    /// completions the service prunes old completed claims.
    claim_ops: AtomicU64,
    /// 0 disables automatic pruning (hosts can call
    /// [`RunService::prune_completed_claims`] explicitly).
    claim_prune_interval: u64,
    /// Test-only barrier between the cancellation check and the runner call.
    #[cfg(test)]
    before_start: Option<BeforeStartHook>,
    /// Test-only barrier between the journal resume marker and the queue update.
    #[cfg(test)]
    before_resume: Option<BeforeStartHook>,
}

#[cfg(test)]
type BeforeStartHook = Arc<
    dyn Fn(String) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync,
>;

impl RunService {
    /// Builds a service. `worker` identifies this process in the scheduler.
    pub fn new(
        journal: Arc<dyn RunJournal>,
        scheduler: Arc<dyn RunScheduler>,
        runner: Arc<dyn RunRunner>,
    ) -> Self {
        Self::try_new(journal, scheduler, runner)
            .expect("runner and run service must use the same journal")
    }

    /// Builds a service and verifies that the runner uses the same journal.
    pub fn try_new(
        journal: Arc<dyn RunJournal>,
        scheduler: Arc<dyn RunScheduler>,
        runner: Arc<dyn RunRunner>,
    ) -> Result<Self, RunError> {
        let journal_id = journal.store_id();
        if let Some(runner_id) = runner.journal_store_id() {
            if runner_id != journal_id {
                return Err(RunError::Configuration(format!(
                    "runner journal '{runner_id}' does not match service journal '{journal_id}'"
                )));
            }
        }
        Ok(Self {
            #[cfg(feature = "managed")]
            managed: None,
            #[cfg(feature = "managed")]
            cancel_worker: Default::default(),
            journal,
            scheduler,
            runner,
            worker: format!("worker-{}", uuid_like()),
            lease: Duration::from_secs(60),
            policy: Arc::new(lc_agents::durable::DurablePolicy::default()),
            evidence: Arc::new(crate::evidence::MemoryEvidenceReportStore::new()),
            #[cfg(feature = "artifacts")]
            workspace_artifacts: None,
            approvals: None,
            operations: None,
            trace_actions: Mutex::new(HashMap::new()),
            trace_owner: None,
            trusted_actor_header: None,
            identity: IdentityConfig::default(),
            claims: Arc::new(MemoryClaimStore::new()),
            require_shared_claims: false,
            claim_ops: AtomicU64::new(0),
            claim_prune_interval: 256,
            #[cfg(test)]
            before_start: None,
            #[cfg(test)]
            before_resume: None,
        })
    }

    #[cfg(test)]
    fn with_before_start_hook(mut self, hook: BeforeStartHook) -> Self {
        self.before_start = Some(hook);
        self
    }

    #[cfg(test)]
    fn with_before_resume_hook(mut self, hook: BeforeStartHook) -> Self {
        self.before_resume = Some(hook);
        self
    }

    /// Applies the same redaction/retention policy the executor uses to the
    /// events this service writes (run start/finish/cancel).
    ///
    /// The service cannot introspect an `AgentExecutor` returned by a factory,
    /// so this must be configured to match the executor's policy explicitly.
    /// If only one side is configured, the other side writes unprotected data.
    pub fn with_policy(mut self, policy: lc_agents::durable::DurablePolicy) -> Self {
        self.policy = Arc::new(policy);
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            store.set_policy(self.policy.clone());
        }
        self
    }

    /// Overrides the claim lease.
    pub fn with_lease(mut self, lease: Duration) -> Self {
        self.lease = lease;
        self
    }

    /// Uses a specific evidence report store (defaults to in-memory).
    pub fn with_evidence_store(
        mut self,
        store: Arc<dyn crate::evidence::EvidenceReportStore>,
    ) -> Self {
        self.evidence = store;
        self
    }

    /// Uses a specific approval store when projecting trace context and
    /// applying trace-page approval decisions.
    pub fn with_approval_store(mut self, store: Arc<dyn crate::governance::ApprovalStore>) -> Self {
        self.approvals = Some(store);
        self
    }

    /// Uses a specific remote-operation store when projecting trace context
    /// and applying trace-page host resolutions.
    pub fn with_operation_store(
        mut self,
        store: Arc<dyn crate::operations::RemoteOperationStore>,
    ) -> Self {
        self.operations = Some(store);
        self
    }

    /// Sets the owner/tenant stamped on trace views and required for trace
    /// actions. Without it the service behaves like the rest of the run API
    /// (shared-token access) and only ownerless traces accept `http-client`.
    pub fn with_trace_owner(mut self, owner: impl Into<String>) -> Self {
        self.trace_owner = Some(owner.into());
        self
    }

    /// Configures the header that carries the authenticated actor for trace
    /// actions. Only set this when a trusted proxy strips any client-supplied
    /// value; the default ignores the header entirely.
    pub fn with_trusted_actor_header(mut self, header: impl Into<String>) -> Self {
        self.trusted_actor_header = Some(header.into());
        self
    }

    /// Enables or disables multi-tenant ownership enforcement. Defaults to
    /// `false`: legacy single-tenant behavior (including ownerless runs) stays
    /// compatible.
    pub fn with_multi_tenant(mut self, enabled: bool) -> Self {
        self.identity.multi_tenant = enabled;
        self
    }

    /// Registers a trusted bearer token mapped to an authenticated principal.
    pub fn with_principal(mut self, token: impl Into<String>, principal: Principal) -> Self {
        self.identity
            .principals_by_token
            .insert(token.into(), principal);
        self
    }

    /// Configures trusted proxy headers (tenant, subject) for principal
    /// resolution. Only use when the host proxy strips client-supplied values.
    pub fn with_trusted_identity_headers(
        mut self,
        tenant_header: impl Into<String>,
        subject_header: impl Into<String>,
    ) -> Self {
        self.identity.trusted_tenant_header = Some(tenant_header.into());
        self.identity.trusted_subject_header = Some(subject_header.into());
        self
    }

    /// Uses a shared claim store for cross-instance atomic action/input claims.
    ///
    /// The default is an in-process [`MemoryClaimStore`], which only protects
    /// one service instance. Multi-instance deployments sharing a journal must
    /// configure a shared store (for example [`crate::claims::FileClaimStore`]).
    pub fn with_claim_store(mut self, store: Arc<dyn ClaimStore>) -> Self {
        self.claims = store;
        self
    }

    /// Requires the configured claim store to be shared across processes.
    ///
    /// Enable this in multi-instance deployments to fail fast if a host forgets
    /// to configure a shared store instead of silently relying on the default
    /// in-process store.
    pub fn with_shared_claims_required(mut self, required: bool) -> Self {
        self.require_shared_claims = required;
        self
    }

    /// Whether the configured claim store is shared across processes.
    pub fn claims_are_shared(&self) -> bool {
        self.claims.is_shared()
    }

    fn ensure_shared_claims(&self) -> Result<(), RunError> {
        if self.require_shared_claims && !self.claims.is_shared() {
            return Err(RunError::Configuration(
                "shared claims are required but the configured ClaimStore is process-local"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Sets how many completed claim operations trigger automatic pruning of
    /// completed claims older than the claim TTL. `0` disables automatic
    /// pruning; hosts can still call [`Self::prune_completed_claims`].
    pub fn with_claim_prune_interval(mut self, operations: u64) -> Self {
        self.claim_prune_interval = operations;
        self
    }

    /// Removes completed claims older than `older_than_ms` from the configured
    /// store, returning the number of removed records.
    pub async fn prune_completed_claims(&self, older_than_ms: u64) -> Result<usize, RunError> {
        self.claims
            .prune_completed(older_than_ms)
            .await
            .map_err(|error| RunError::Claim(error.to_string()))
    }

    async fn note_claim_completed(&self) {
        let count = self.claim_ops.fetch_add(1, Ordering::Relaxed) + 1;
        if self.claim_prune_interval > 0 && count % self.claim_prune_interval == 0 {
            let _ = self.claims.prune_completed(DEFAULT_CLAIM_TTL_MS).await;
        }
    }

    /// Returns whether multi-tenant ownership checks are enabled.
    pub fn is_multi_tenant(&self) -> bool {
        self.identity.multi_tenant
    }

    /// Returns the identity configuration.
    pub fn identity_config(&self) -> &IdentityConfig {
        &self.identity
    }

    /// Resolves the authenticated principal from trusted request context.
    pub fn resolve_principal(&self, headers: &HeaderMap) -> Option<Principal> {
        self.identity.resolve_headers(headers)
    }

    /// Authorizes `principal` for `run_id`.
    ///
    /// Persisted ownership applies in every mode. In multi-tenant
    /// mode a principal is required and must match the run's persisted
    /// ownership; legacy ownerless runs are rejected until an administrator
    /// calls [`Self::migrate_run_owner`].
    pub async fn authorize_run(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<(), RunError> {
        self.authorized_events(run_id, principal).await.map(drop)
    }

    // Authorization must apply to the exact journal snapshot being returned.
    // Re-reading after an ownership check could expose a newly adopted run.
    async fn authorized_events(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Vec<RunEvent>, RunError> {
        if self.identity.multi_tenant && principal.is_none() {
            return Err(RunError::Forbidden(
                "multi-tenant mode requires an authenticated principal".to_string(),
            ));
        }
        let events = self.events_raw(run_id).await?;
        if !self.identity.multi_tenant
            && !self.identity.is_configured()
            && ownership_from_events(&events).is_none()
        {
            return Ok(events);
        }
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Err(RunError::NotFound(run_id.to_string()));
        }
        let Some(owner) = ownership_from_events(&events) else {
            if self.identity.multi_tenant {
                return Err(RunError::Forbidden(format!(
                    "run '{run_id}' has no persisted owner; administrator migration required"
                )));
            }
            // Configured single-tenant deployments keep legacy ownerless runs
            // accessible; owned runs below require the matching principal.
            return Ok(events);
        };
        let Some(principal) = principal else {
            return Err(RunError::Forbidden(format!(
                "run '{run_id}' requires an authenticated principal"
            )));
        };
        if owner.is_owned_by(principal) {
            Ok(events)
        } else {
            Err(RunError::Forbidden(format!(
                "run '{run_id}' is not owned by this principal"
            )))
        }
    }

    /// Returns the persisted ownership of a run, when present.
    pub async fn run_ownership(&self, run_id: &str) -> Result<Option<RunOwnership>, RunError> {
        let events = self.events_raw(run_id).await?;
        Ok(ownership_from_events(&events))
    }

    /// Returns the persisted principal/owner of a run, when present.
    ///
    /// Hosts can use this in per-run governance callbacks (for example to bind
    /// tool approvals or credentials to the run's tenant/subject).
    pub async fn principal_for_run(&self, run_id: &str) -> Result<Option<Principal>, RunError> {
        Ok(self
            .run_ownership(run_id)
            .await?
            .map(|owner| Principal::new(owner.tenant_id, owner.owner)))
    }

    /// Explicit administrator migration for a legacy ownerless run.
    ///
    /// Rejects empty tenant/owner values and serializes concurrent migration
    /// attempts through the shared claim store.
    pub async fn migrate_run_owner(
        &self,
        run_id: &str,
        owner: RunOwnership,
    ) -> Result<(), RunError> {
        if owner.tenant_id.trim().is_empty() || owner.owner.trim().is_empty() {
            return Err(RunError::Configuration(
                "tenant_id and owner must not be empty".to_string(),
            ));
        }
        self.ensure_shared_claims()?;
        // Share the create claim with `submit_with_id_as` so a concurrent
        // initial submission cannot race a legacy owner migration.
        let claim_key = format!("create:run:{run_id}");
        let claim_owner = format!("{}:migrate:{run_id}", self.worker);
        let claim_token = match self
            .claims
            .claim(&claim_key, &claim_owner, DEFAULT_CLAIM_TTL_MS)
            .await
            .map_err(|error| RunError::Claim(error.to_string()))?
        {
            ClaimOutcome::Acquired(record) => Some(record.token),
            ClaimOutcome::InProgress(_) => {
                return Err(RunError::InProgress(format!(
                    "run '{run_id}' owner migration is already in progress"
                )))
            }
            ClaimOutcome::Completed(_) => None,
        };
        let result = self.migrate_run_owner_inner(run_id, &owner).await;
        if let Some(token) = &claim_token {
            match &result {
                Ok(()) => {
                    let _ = self.claims.complete(&claim_key, token, "migrated").await;
                    self.note_claim_completed().await;
                }
                Err(_) => {
                    let _ = self.claims.release(&claim_key, token).await;
                }
            }
        }
        result
    }

    async fn migrate_run_owner_inner(
        &self,
        run_id: &str,
        owner: &RunOwnership,
    ) -> Result<(), RunError> {
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id);
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Err(RunError::NotFound(run_id.to_string()));
        }
        match ownership_from_events(&events) {
            Some(existing) if &existing == owner => return Ok(()),
            Some(_) => {
                return Err(RunError::Configuration(format!(
                    "run '{run_id}' already has a different owner"
                )))
            }
            None => {}
        }
        handle
            .append_custom(RUN_OWNERSHIP_EVENT, ownership_payload(owner))
            .await
            .map(|_| ())
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    async fn trace_action_log(&self, run_id: &str) -> Arc<Mutex<TraceActionLog>> {
        let mut actions = self.trace_actions.lock().await;
        Arc::clone(
            actions
                .entry(run_id.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(TraceActionLog::new()))),
        )
    }

    /// Returns whether the journal already contains a terminal event matching
    /// `matcher`. Used to distinguish "another writer already finished" from
    /// "this writer's fenced append was rejected".
    async fn journal_has_terminal(
        &self,
        handle: &RunHandle,
        matcher: impl Fn(&RunEventKind) -> bool,
    ) -> Result<bool, RunError> {
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        Ok(events.iter().any(|event| matcher(&event.event)))
    }

    /// Returns the journal.
    pub fn journal(&self) -> Arc<dyn RunJournal> {
        Arc::clone(&self.journal)
    }

    /// Appends a terminal event only if the run has none. Returns whether this
    /// caller won the terminal transition.
    async fn append_terminal_if_absent(
        &self,
        handle: &RunHandle,
        kind: RunEventKind,
        fence: Option<u64>,
    ) -> Result<bool, RunError> {
        let (root, parent) = handle
            .identity()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?
            .unwrap_or_else(|| (handle.run_id().to_string(), None));
        let original = serde_json::to_string(&kind).ok();
        let kind = self.policy.sanitize(kind);
        let changed = original.is_some() && serde_json::to_string(&kind).ok() != original;
        let draft = RunEventDraft::new(
            handle.run_id().to_string(),
            root.clone(),
            parent.clone(),
            kind,
        );
        let appended = match fence {
            Some(fence) => {
                if changed {
                    self.journal
                        .append_fenced_pair(
                            RunEventDraft::new(
                                handle.run_id().to_string(),
                                root,
                                parent,
                                RunEventKind::RecoveryDataIncomplete {
                                    reason: "terminal payload redacted or truncated".to_string(),
                                },
                            ),
                            draft,
                            fence,
                        )
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?
                } else {
                    self.journal
                        .append_fenced(draft, fence)
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?
                }
            }
            None => {
                if changed {
                    self.journal
                        .append(RunEventDraft::new(
                            handle.run_id().to_string(),
                            root.clone(),
                            parent.clone(),
                            RunEventKind::RecoveryDataIncomplete {
                                reason: "terminal payload redacted or truncated".to_string(),
                            },
                        ))
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?;
                }
                self.journal
                    .append_if_no_terminal(draft)
                    .await
                    .map_err(|error| RunError::Journal(error.to_string()))?
            }
        };
        Ok(appended.is_some())
    }

    /// Enqueues a run and returns its id (single-tenant legacy entry).
    pub async fn submit(&self, input: String) -> Result<String, RunError> {
        if self.identity.multi_tenant {
            return Err(RunError::Forbidden(
                "multi-tenant mode requires a principal; use submit_as".to_string(),
            ));
        }
        let run_id = self.journal.new_run_id();
        self.enqueue_run_owned(run_id.clone(), input, None, None)
            .await?;
        Ok(run_id)
    }

    /// Enqueues a run for an authenticated principal and persists ownership.
    pub async fn submit_as(
        &self,
        principal: &Principal,
        input: String,
    ) -> Result<String, RunError> {
        let run_id = self.journal.new_run_id();
        self.enqueue_run_owned(run_id.clone(), input, None, Some(principal.ownership()))
            .await?;
        Ok(run_id)
    }

    /// Enqueues a run with a caller-supplied id (single-tenant legacy entry).
    pub async fn submit_with_id(&self, run_id: String, input: String) -> Result<(), RunError> {
        if self.identity.multi_tenant {
            return Err(RunError::Forbidden(
                "multi-tenant mode requires a principal; use submit_with_id_as".to_string(),
            ));
        }
        self.enqueue_run_owned(run_id, input, None, None).await
    }

    /// Enqueues a run with an explicit id for an authenticated principal.
    pub async fn submit_with_id_as(
        &self,
        principal: &Principal,
        run_id: String,
        input: String,
    ) -> Result<(), RunError> {
        self.enqueue_run_owned(run_id, input, None, Some(principal.ownership()))
            .await
    }

    /// Enqueues a run whose runner receives a bounded handoff prompt before the
    /// original task input. The recorded `RunStarted.input` stays original.
    pub async fn submit_handoff(
        &self,
        input: String,
        handoff: &HandoffRecord,
        max_bytes: usize,
    ) -> Result<String, RunError> {
        if self.identity.multi_tenant {
            return Err(RunError::Forbidden(
                "multi-tenant mode requires a principal; use submit_handoff_as".to_string(),
            ));
        }
        let run_id = self.journal.new_run_id();
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run_owned(run_id.clone(), input, Some(context), None)
            .await?;
        Ok(run_id)
    }

    /// Handoff submission for an authenticated principal.
    pub async fn submit_handoff_as(
        &self,
        principal: &Principal,
        input: String,
        handoff: &HandoffRecord,
        max_bytes: usize,
    ) -> Result<String, RunError> {
        let run_id = self.journal.new_run_id();
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run_owned(
            run_id.clone(),
            input,
            Some(context),
            Some(principal.ownership()),
        )
        .await?;
        Ok(run_id)
    }

    /// Enqueues a run with an explicit id and bounded context.
    pub async fn submit_handoff_with_id(
        &self,
        run_id: String,
        input: String,
        handoff: &HandoffRecord,
        max_bytes: usize,
    ) -> Result<(), RunError> {
        if self.identity.multi_tenant {
            return Err(RunError::Forbidden(
                "multi-tenant mode requires a principal; use submit_handoff_with_id_as".to_string(),
            ));
        }
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run_owned(run_id, input, Some(context), None)
            .await
    }

    /// Handoff submission with an explicit id for an authenticated principal.
    pub async fn submit_handoff_with_id_as(
        &self,
        principal: &Principal,
        run_id: String,
        input: String,
        handoff: &HandoffRecord,
        max_bytes: usize,
    ) -> Result<(), RunError> {
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run_owned(run_id, input, Some(context), Some(principal.ownership()))
            .await
    }

    async fn enqueue_run_owned(
        &self,
        run_id: String,
        input: String,
        context: Option<String>,
        owner: Option<RunOwnership>,
    ) -> Result<(), RunError> {
        if owner.is_some() {
            self.ensure_shared_claims()?;
        }
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            return store.enqueue_owned(run_id, input, context, owner).await;
        }
        // Serialize "check ownership -> persist ownership -> enqueue" across
        // service instances. A completed creation claim is still re-checked by
        // the inner idempotency/ownership logic, so recovery/re-enqueue of an
        // existing unfinished run keeps working.
        let claim_key = format!("create:run:{run_id}");
        let claim_owner = format!("{}:create:{run_id}", self.worker);
        let mut create_token: Option<String> = None;
        for attempt in 0..200u32 {
            match self
                .claims
                .claim(&claim_key, &claim_owner, DEFAULT_CLAIM_TTL_MS)
                .await
                .map_err(|error| RunError::Claim(error.to_string()))?
            {
                ClaimOutcome::Acquired(record) => {
                    create_token = Some(record.token);
                    break;
                }
                ClaimOutcome::Completed(_) => break,
                ClaimOutcome::InProgress(_) => {
                    if attempt == 199 {
                        return Err(RunError::InProgress(format!(
                            "run '{run_id}' creation is already in progress"
                        )));
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        }
        let result = self
            .enqueue_run_owned_inner(run_id, input, context, owner)
            .await;
        if let Some(token) = &create_token {
            match &result {
                Ok(()) => {
                    let _ = self.claims.complete(&claim_key, token, "created").await;
                    self.note_claim_completed().await;
                }
                Err(_) => {
                    let _ = self.claims.release(&claim_key, token).await;
                }
            }
        }
        result
    }

    async fn enqueue_run_owned_inner(
        &self,
        run_id: String,
        input: String,
        context: Option<String>,
        owner: Option<RunOwnership>,
    ) -> Result<(), RunError> {
        if !lc_agents::durable::is_valid_run_id(&run_id) {
            return Err(RunError::Scheduler(format!("invalid run id: {run_id:?}")));
        }
        if let Some(owner) = &owner {
            if owner.tenant_id.trim().is_empty() || owner.owner.trim().is_empty() {
                return Err(RunError::Configuration(
                    "tenant_id and owner must not be empty".to_string(),
                ));
            }
        }
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id.clone());
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        // Never overwrite an existing run with a different input.
        if events.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        }) {
            return Err(RunError::Duplicate(run_id));
        }
        let existing_owner = ownership_from_events(&events);
        // Ownership/abort bookkeeping events alone do not make a run legacy or
        // stateful; only real journal state blocks a fresh ownership write.
        let stateful_events = events.iter().any(|event| {
            !matches!(
                &event.event,
                RunEventKind::Custom { name, .. }
                    if name == RUN_OWNERSHIP_EVENT || name == RUN_OWNERSHIP_ABORTED_EVENT
            )
        });
        match (&existing_owner, &owner) {
            (Some(existing), requested) if requested.as_ref() != Some(existing) => {
                return Err(RunError::Forbidden(format!(
                    "run '{run_id}' is owned by another principal"
                )));
            }
            (None, Some(_)) if stateful_events => {
                return Err(RunError::Forbidden(format!(
                    "run '{run_id}' has no persisted owner (legacy); administrator migration required"
                )));
            }
            _ => {}
        }
        let started_input = events.iter().find_map(|event| match &event.event {
            RunEventKind::RunStarted { input, .. } => Some(input),
            _ => None,
        });
        if let Some(recorded) = started_input {
            if recorded != &input {
                return Err(RunError::Duplicate(run_id));
            }
        }
        // Persist ownership before enqueueing so a crash or queue failure can
        // never leave a queued run that is unreachable to its owner. Existing
        // ownership is never rewritten (no last-wins ownership append).
        let mut wrote_owner = false;
        if let (Some(owner), None) = (&owner, &existing_owner) {
            let queue = self
                .scheduler
                .status(&run_id)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            if stateful_events || queue.is_some() {
                return Err(RunError::Forbidden(format!(
                    "run '{run_id}' has no persisted owner (legacy); administrator migration required"
                )));
            }
            handle
                .append_custom(RUN_OWNERSHIP_EVENT, ownership_payload(owner))
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            wrote_owner = true;
        }
        let enqueue_result = self
            .scheduler
            .enqueue_if_absent(RunRequest::new(run_id.clone(), input).with_context(context))
            .await;
        let inserted = match enqueue_result {
            Ok(inserted) => inserted,
            Err(error) => {
                if wrote_owner {
                    let _ = handle
                        .append_custom(
                            RUN_OWNERSHIP_ABORTED_EVENT,
                            json!({"reason": "enqueue failed"}),
                        )
                        .await;
                }
                return Err(RunError::Scheduler(error.to_string()));
            }
        };
        if !inserted {
            if wrote_owner {
                let _ = handle
                    .append_custom(
                        RUN_OWNERSHIP_ABORTED_EVENT,
                        json!({"reason": "run already enqueued"}),
                    )
                    .await;
            }
            return Err(RunError::Duplicate(run_id));
        }
        Ok(())
    }

    /// Cancels a run: persists a terminal cancellation event and cancels its queue
    /// entry. A cancelled run is never re-enqueued by `recover_unfinished`.
    pub async fn cancel(&self, run_id: &str) -> Result<(), RunError> {
        self.cancel_as(run_id, None).await
    }

    /// Cancels a run after ownership authorization.
    pub async fn cancel_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<(), RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            return self
                .managed_control(run_id, principal, crate::managed::Action::Cancel)
                .await;
        }
        self.authorize_run(run_id, principal).await?;
        let handle =
            RunHandle::new(Arc::clone(&self.journal), run_id).with_policy(Arc::clone(&self.policy));
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let status = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && status.is_none() {
            return Err(RunError::NotFound(run_id.to_string()));
        }
        // Persist the cancellation even when RunStarted was never written, so a
        // racing first start cannot slip past a queue-only cancellation.
        let won = self
            .append_terminal_if_absent(
                &handle,
                RunEventKind::RunCancelled {
                    reason: "cancelled by caller".to_string(),
                },
                None,
            )
            .await?;
        if won {
            let _ = self.scheduler.cancel(run_id).await;
        }
        Ok(())
    }

    /// Pauses a run.
    ///
    /// A running agent run receives a cooperative pause request and stops at
    /// its next safe boundary; a queued run is paused before any worker claims
    /// it. A leased run whose runner cannot observe pause requests returns an
    /// explicit error rather than pretending it paused.
    pub async fn pause(&self, run_id: &str) -> Result<(), RunError> {
        self.pause_as(run_id, None).await
    }

    /// Pauses a run after ownership authorization.
    pub async fn pause_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<(), RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            return self
                .managed_control(run_id, principal, crate::managed::Action::Pause)
                .await;
        }
        self.authorize_run(run_id, principal).await?;
        let handle =
            RunHandle::new(Arc::clone(&self.journal), run_id).with_policy(Arc::clone(&self.policy));
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if events.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        }) {
            return Err(RunError::Scheduler(format!(
                "run '{run_id}' is already terminal"
            )));
        }
        let status = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        match status {
            None => Err(RunError::NotFound(run_id.to_string())),
            Some(RunRequestStatus::Paused) => Ok(()),
            Some(RunRequestStatus::Queued) => {
                // Queue-level pause: the run has not started, so do not write a
                // lifecycle event before RunStarted. Progress derives Paused
                // from the queue state and resume re-enqueues it cleanly.
                self.scheduler
                    .pause(run_id)
                    .await
                    .map_err(|error| RunError::Scheduler(error.to_string()))
            }
            Some(RunRequestStatus::Leased { .. }) => {
                // Persist the intent first. If this process crashes before the
                // runner observes the request, the next worker sees the intent
                // and pauses the run instead of continuing it.
                if self
                    .append_custom_if_no_terminal(
                        run_id,
                        "pause_requested",
                        json!({"reason": "pause requested by caller"}),
                    )
                    .await?
                    .is_none()
                {
                    return Err(RunError::Scheduler(format!(
                        "run '{run_id}' is already terminal"
                    )));
                }
                if !self.runner.request_pause(run_id) {
                    // The runner cannot pause cooperatively: clear the durable
                    // intent so a later worker does not pause the run.
                    let _ = self
                        .append_custom_if_no_terminal(
                            run_id,
                            "pause_aborted",
                            json!({"reason": "runner does not support cooperative pause"}),
                        )
                        .await;
                    return Err(RunError::Scheduler(format!(
                        "run '{run_id}' is executing and its runner does not support cooperative pause"
                    )));
                }
                Ok(())
            }
            Some(RunRequestStatus::Completed | RunRequestStatus::Cancelled) => Err(
                RunError::Scheduler(format!("run '{run_id}' is already terminal")),
            ),
        }
    }

    /// Moves a paused run back to the queue so a worker can continue it.
    pub async fn resume(&self, run_id: &str) -> Result<(), RunError> {
        self.resume_as(run_id, None).await
    }

    /// Resumes a run after ownership authorization.
    pub async fn resume_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<(), RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            return self
                .managed_control(run_id, principal, crate::managed::Action::Continue)
                .await;
        }
        self.authorize_run(run_id, principal).await?;
        let handle =
            RunHandle::new(Arc::clone(&self.journal), run_id).with_policy(Arc::clone(&self.policy));
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let terminal = events.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        });
        if terminal {
            return Err(RunError::Scheduler(format!(
                "run '{run_id}' is already terminal"
            )));
        }
        let status = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        match status {
            None => return Err(RunError::NotFound(run_id.to_string())),
            Some(RunRequestStatus::Paused) => {}
            Some(_) => {
                return Err(RunError::Scheduler(format!("run '{run_id}' is not paused")));
            }
        }
        // Write the intent while the queue is still paused. A worker can only
        // claim after `resume` returns, so it always sees `RunResumed`. Reject
        // if a terminal event landed concurrently instead of appending after it.
        if self
            .append_event_if_no_terminal(
                run_id,
                RunEventKind::RunResumed {
                    reason: "resumed by caller".to_string(),
                },
            )
            .await?
            .is_none()
        {
            return Err(RunError::Scheduler(format!(
                "run '{run_id}' is already terminal"
            )));
        }
        #[cfg(test)]
        if let Some(hook) = &self.before_resume {
            hook(run_id.to_string()).await;
        }
        self.scheduler.resume(run_id).await.map_err(|error| {
            // The journal intent is durable; the queue can be repaired by
            // `recover_unfinished` on the next worker start.
            RunError::ResumePending(format!(
                "run '{run_id}' has a resume marker, but the queue update failed: {error}"
            ))
        })?;
        Ok(())
    }

    /// Claims and executes at most one queued run.
    pub async fn process_one(&self) -> Result<Option<String>, RunError> {
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            // The database fences each attempt across processes. Limit the
            // background lane to one in-flight request per service without
            // holding up normal claims or spawning an unbounded task queue.
            if store
                .wake(self.is_multi_tenant())
                .await
                .map_err(RunError::Scheduler)?
            {
                if let Ok(permit) = self.cancel_worker.clone().try_lock_owned() {
                    let store = store.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Err(error) = store.reconcile_one().await {
                            log::warn!(target: "lc_runtime::runs", "cancellation reconciliation failed: {error}");
                        }
                    });
                }
            }
        }
        let Some(request) = self
            .scheduler
            .claim(&self.worker, self.lease)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?
        else {
            return Ok(None);
        };

        let handle = RunHandle::new(Arc::clone(&self.journal), request.run_id.clone())
            .with_policy(Arc::clone(&self.policy));
        let existing = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        // The previous worker may have written the terminal event and died
        // before completing the queue entry. Never run a finished run again.
        if existing.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        }) {
            if let Err(error) = self
                .scheduler
                .complete_owned(&request.run_id, &self.worker, request.fence)
                .await
            {
                log::warn!(target: "lc_runtime::runs", "failed to complete an already-finished run: {error}");
            }
            return Ok(None);
        }
        if !existing.is_empty() {
            let readiness = lc_agents::durable::readiness_from_events(&existing);
            if !readiness.complete {
                let _ = self
                    .scheduler
                    .pause_owned(&request.run_id, &self.worker, request.fence)
                    .await;
                return Err(RunError::RecoveryIncomplete(format!(
                    "run '{}': {}",
                    request.run_id,
                    readiness.warnings.join("; ")
                )));
            }
            // A pause may have been persisted before the queue was flipped to
            // Paused (crash between the two). Use the same status derivation as
            // every other consumer; lease renewals are annotations, not state.
            if matches!(
                lc_agents::durable::status_from_events(&existing),
                RunStatus::Paused
            ) {
                self.scheduler
                    .pause_owned(&request.run_id, &self.worker, request.fence)
                    .await
                    .map_err(|error| RunError::Scheduler(error.to_string()))?;
                return Ok(None);
            }
        }
        let owns_lifecycle = self.runner.owns_lifecycle();
        // Bind every event this worker writes to the lease generation. A stale
        // claim (lower fence than the journal already has) is rejected.
        let (root, parent) = handle
            .identity()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?
            .unwrap_or_else(|| (request.run_id.clone(), None));
        let claimed = self
            .journal
            .append_claim(
                RunEventDraft::new(
                    request.run_id.clone(),
                    root.clone(),
                    parent.clone(),
                    RunEventKind::RunClaimed {
                        worker: self.worker.clone(),
                        fence: request.fence,
                        expires_at_ms: request.expires_at_ms,
                    },
                ),
                request.fence,
            )
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if claimed.is_none() {
            return Err(RunError::Scheduler(format!(
                "run '{}': fencing generation {} is stale",
                request.run_id, request.fence
            )));
        }

        if pause_intent_recorded(&existing) {
            let paused = self
                .journal
                .append_fenced(
                    RunEventDraft::new(
                        request.run_id.clone(),
                        root,
                        parent,
                        RunEventKind::RunPaused {
                            reason: "pause requested by caller".to_string(),
                        },
                    ),
                    request.fence,
                )
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            if paused.is_none() {
                return Err(RunError::Scheduler(format!(
                    "run '{}': pause event was rejected by the fence",
                    request.run_id
                )));
            }
            self.scheduler
                .pause_owned(&request.run_id, &self.worker, request.fence)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            return Ok(None);
        }

        let has_started = existing
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunStarted { .. }));
        if !has_started && !owns_lifecycle {
            let appended = handle
                .append_fenced(
                    RunEventKind::RunStarted {
                        input: request.input.clone(),
                        agent: request.agent.clone(),
                        fork_of: None,
                    },
                    request.fence,
                )
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            if appended.is_none() {
                return Err(RunError::Scheduler(format!(
                    "run '{}': start event was rejected by the fence",
                    request.run_id
                )));
            }
        }

        // The run may have been cancelled after the claim but before the
        // journal was written (queue-only cancellation). Do not start it.
        if matches!(
            self.scheduler
                .status(&request.run_id)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?,
            Some(RunRequestStatus::Cancelled)
        ) {
            let _ = self
                .append_terminal_if_absent(
                    &handle,
                    RunEventKind::RunCancelled {
                        reason: "cancelled by caller".to_string(),
                    },
                    Some(request.fence),
                )
                .await;
            return Ok(None);
        }

        #[cfg(test)]
        if let Some(hook) = &self.before_start {
            hook(request.run_id.clone()).await;
        }

        // Confirm the lease immediately before invoking the runner. A custom
        // runner must still honor the fence for its own side effects; the
        // default `run_outcome_fenced` only passes it through.
        let expiry = match self
            .scheduler
            .heartbeat(&request.run_id, &self.worker, request.fence, self.lease)
            .await
        {
            Ok(Some(expiry)) => expiry,
            _ => {
                return Err(RunError::Scheduler(format!(
                    "lease for run '{}' was lost before the runner started",
                    request.run_id
                )));
            }
        };
        let (root, parent) = handle
            .identity()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?
            .unwrap_or_else(|| (request.run_id.clone(), None));
        let renewed = self
            .journal
            .append_claim(
                RunEventDraft::new(
                    request.run_id.clone(),
                    root,
                    parent,
                    RunEventKind::RunClaimed {
                        worker: self.worker.clone(),
                        fence: request.fence,
                        expires_at_ms: expiry,
                    },
                ),
                request.fence,
            )
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if renewed.is_none() {
            return Err(RunError::Scheduler(format!(
                "journal claim for run '{}' was lost before the runner started",
                request.run_id
            )));
        }

        let run_id = request.run_id.clone();
        let run_input = request.input.clone();
        let run_context = request.context.clone();
        let run_future = self.runner.run_outcome_fenced_with_context(
            &run_id,
            &run_input,
            run_context.as_deref(),
            request.fence,
        );
        tokio::pin!(run_future);
        let period = (self.lease / 3).max(Duration::from_millis(10));
        let mut heartbeat = tokio::time::interval(period);
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        heartbeat.tick().await;
        let result = loop {
            tokio::select! {
                result = &mut run_future => break result,
                _ = heartbeat.tick() => {
                    // The caller may cancel while the runner is executing;
                    // the journal marker is the durable signal, independent of
                    // the queue backend (cancelling also flips the queue state,
                    // so heartbeat would otherwise report a lost lease).
                    let events = self
                        .journal
                        .events(&run_id)
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?;
                    if events.iter().any(|event| {
                        matches!(event.event, RunEventKind::RunCancelled { .. })
                    }) {
                        return Err(RunError::Cancelled(run_id.clone()));
                    }
                    match self
                        .scheduler
                        .heartbeat(&run_id, &self.worker, request.fence, self.lease)
                        .await
                    {
                        Ok(Some(expiry)) => {
                            // Keep the journal's claim expiry in step with the
                            // scheduler lease so fenced writes stay valid.
                            let renewal = match handle.identity().await {
                                Ok(Some((root, parent))) => {
                                    self.journal
                                        .append_claim(
                                            RunEventDraft::new(
                                                run_id.clone(),
                                                root,
                                                parent,
                                                RunEventKind::RunClaimed {
                                                    worker: self.worker.clone(),
                                                    fence: request.fence,
                                                    expires_at_ms: expiry,
                                                },
                                            ),
                                            request.fence,
                                        )
                                        .await
                                }
                                _ => return Err(RunError::Journal(format!(
                                    "cannot renew the journal claim for run '{run_id}'"
                                ))),
                            };
                            if !matches!(renewal, Ok(Some(_))) {
                                #[cfg(feature = "managed")]
                                if let Some(store) = &self.managed {
                                    if store.committed_by(&run_id, &self.worker, request.fence).await? {
                                        break run_future.await;
                                    }
                                }
                                return Err(RunError::Scheduler(format!(
                                    "journal claim for run '{run_id}' was lost; stopping"
                                )));
                            }
                        }
                        Ok(None) => {
                            #[cfg(feature = "managed")]
                            if let Some(store) = &self.managed {
                                if store.committed_by(&run_id, &self.worker, request.fence).await? {
                                    break run_future.await;
                                }
                            }
                            if matches!(
                                self.scheduler
                                    .status(&run_id)
                                    .await
                                    .map_err(|error| RunError::Scheduler(error.to_string()))?,
                                Some(RunRequestStatus::Cancelled)
                            ) {
                                let _ = self
                                    .append_terminal_if_absent(
                                        &handle,
                                        RunEventKind::RunCancelled {
                                            reason: "cancelled by caller".to_string(),
                                        },
                                        Some(request.fence),
                                    )
                                    .await;
                                return Err(RunError::Cancelled(run_id.clone()));
                            }
                            return Err(RunError::Scheduler(format!(
                                "lease for run '{run_id}' was lost; stopping without a terminal write"
                            )));
                        }
                        Err(error) => {
                            return Err(RunError::Scheduler(error.to_string()));
                        }
                    }
                }
            }
        };
        // Managed runners commit their journal entry and queue transition together.
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            result.map_err(RunError::Scheduler)?;
            return Ok(Some(run_id.clone()));
        }
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(error) => RunOutcome::Failed { error },
        };
        // The executor may already have written a terminal or paused event.
        // The scheduler layer only fills the gap; it never overwrites one.
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let has_terminal = events.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        });
        let last_paused = matches!(
            events.last().map(|event| &event.event),
            Some(RunEventKind::RunPaused { .. })
        );

        // Verify the scheduler still owns the lease immediately before writing.
        // The journal also checks the claim expiry, closing the window where a
        // new worker claimed but has not written its claim yet. An executor
        // that owns its lifecycle may already have written the terminal event,
        // in which case only the queue completion remains.
        let current = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let terminal_now = current.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        });
        if !terminal_now {
            let expiry = match self
                .scheduler
                .heartbeat(&request.run_id, &self.worker, request.fence, self.lease)
                .await
            {
                Ok(Some(expiry)) => expiry,
                _ => {
                    return Err(RunError::Scheduler(format!(
                        "lease for run '{}' was lost before the terminal write",
                        request.run_id
                    )));
                }
            };
            let (root, parent) = handle
                .identity()
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?
                .unwrap_or_else(|| (request.run_id.clone(), None));
            let renewed = self
                .journal
                .append_claim(
                    RunEventDraft::new(
                        request.run_id.clone(),
                        root,
                        parent,
                        RunEventKind::RunClaimed {
                            worker: self.worker.clone(),
                            fence: request.fence,
                            expires_at_ms: expiry,
                        },
                    ),
                    request.fence,
                )
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            if renewed.is_none() {
                return Err(RunError::Scheduler(format!(
                    "journal claim for run '{}' was lost before the terminal write",
                    request.run_id
                )));
            }
        }

        match outcome {
            RunOutcome::Succeeded { output } => {
                let won = self
                    .append_terminal_if_absent(
                        &handle,
                        RunEventKind::RunFinished {
                            output,
                            tool_calls: 0,
                            tokens: None,
                        },
                        Some(request.fence),
                    )
                    .await?;
                if !won {
                    let finished = self
                        .journal_has_terminal(&handle, |event| {
                            matches!(
                                event,
                                RunEventKind::RunFinished { .. }
                                    | RunEventKind::RunFailed { .. }
                                    | RunEventKind::RunCancelled { .. }
                            )
                        })
                        .await?;
                    if !finished {
                        return Err(RunError::Scheduler(format!(
                            "run '{}': terminal append was rejected by the fence",
                            request.run_id
                        )));
                    }
                    log::info!(
                        target: "lc_runtime::runs",
                        "run '{}' already has a terminal event",
                        request.run_id
                    );
                }
                if let Err(error) = self
                    .scheduler
                    .complete_owned(&request.run_id, &self.worker, request.fence)
                    .await
                {
                    log::warn!(target: "lc_runtime::runs", "failed to complete run: {error}");
                }
            }
            RunOutcome::Failed { error } => {
                let won = self
                    .append_terminal_if_absent(
                        &handle,
                        RunEventKind::RunFailed { error },
                        Some(request.fence),
                    )
                    .await?;
                if !won {
                    let failed = self
                        .journal_has_terminal(&handle, |event| {
                            matches!(
                                event,
                                RunEventKind::RunFinished { .. }
                                    | RunEventKind::RunFailed { .. }
                                    | RunEventKind::RunCancelled { .. }
                            )
                        })
                        .await?;
                    if !failed {
                        return Err(RunError::Scheduler(format!(
                            "run '{}': terminal append was rejected by the fence",
                            request.run_id
                        )));
                    }
                    log::info!(
                        target: "lc_runtime::runs",
                        "run '{}' already has a terminal event",
                        request.run_id
                    );
                }
                if let Err(error) = self
                    .scheduler
                    .complete_owned(&request.run_id, &self.worker, request.fence)
                    .await
                {
                    log::warn!(target: "lc_runtime::runs", "failed to complete run: {error}");
                }
            }
            RunOutcome::Paused { reason } => {
                let paused_recorded = if owns_lifecycle {
                    let current = handle
                        .events()
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?;
                    matches!(
                        lc_agents::durable::status_from_events(&current),
                        RunStatus::Paused
                    )
                } else if last_paused {
                    // The runner already wrote RunPaused itself.
                    true
                } else if !has_terminal {
                    let (root, parent) = handle
                        .identity()
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?
                        .unwrap_or_else(|| (handle.run_id().to_string(), None));
                    self.journal
                        .append_fenced(
                            RunEventDraft::new(
                                handle.run_id().to_string(),
                                root,
                                parent,
                                RunEventKind::RunPaused {
                                    reason: reason.clone(),
                                },
                            ),
                            request.fence,
                        )
                        .await
                        .map_err(|error| RunError::Journal(error.to_string()))?
                        .is_some()
                } else {
                    false
                };
                if !paused_recorded {
                    return Err(RunError::Journal(format!(
                        "run '{}' paused without a recorded RunPaused event: {reason}",
                        request.run_id
                    )));
                }
                if let Err(error) = self
                    .scheduler
                    .pause_owned(&request.run_id, &self.worker, request.fence)
                    .await
                {
                    // A concurrent cancel may have won the queue state.
                    log::warn!(target: "lc_runtime::runs", "failed to pause run: {error}");
                }
            }
            RunOutcome::Cancelled { reason } => {
                let won = self
                    .append_terminal_if_absent(
                        &handle,
                        RunEventKind::RunCancelled { reason },
                        Some(request.fence),
                    )
                    .await?;
                if won {
                    let _ = self.scheduler.cancel(&request.run_id).await;
                } else {
                    let cancelled = self
                        .journal_has_terminal(&handle, |event| {
                            matches!(
                                event,
                                RunEventKind::RunFinished { .. }
                                    | RunEventKind::RunFailed { .. }
                                    | RunEventKind::RunCancelled { .. }
                            )
                        })
                        .await?;
                    if !cancelled {
                        return Err(RunError::Scheduler(format!(
                            "run '{}': cancel append was rejected by the fence",
                            request.run_id
                        )));
                    }
                    let _ = self.scheduler.cancel(&request.run_id).await;
                }
            }
        }
        Ok(Some(request.run_id))
    }

    /// Re-enqueues every unfinished run from the journal.
    ///
    /// Called once when a worker starts: a process that died mid-run leaves a
    /// non-terminal journal entry, and the queue entry may already be gone.
    /// Managed admission is durable. Claims recover expired leases and the
    /// wake loop handles due waits. Re-enqueueing a stale journal snapshot
    /// here could undo a concurrent pause or adopt an unrelated run.
    pub async fn recover_unfinished(&self) -> Result<usize, RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            return Ok(0);
        }
        let runs = self
            .journal
            .unfinished_runs()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let mut recovered = 0;
        for summary in runs {
            let queue_status = self
                .scheduler
                .status(&summary.run_id)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            let events = self
                .journal
                .events(&summary.run_id)
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            // A queue-level pause must not be turned back into a queued run by
            // recovery unless the journal already carries a durable resume
            // intent (the crash window between writing `RunResumed` and
            // updating the queue). Completed/cancelled entries never resume.
            let resume_pending = events
                .iter()
                .rev()
                .find_map(|event| match &event.event {
                    RunEventKind::RunResumed { .. } => Some(true),
                    RunEventKind::RunPaused { .. } => Some(false),
                    _ => None,
                })
                .unwrap_or(false);
            if matches!(
                queue_status,
                Some(RunRequestStatus::Completed) | Some(RunRequestStatus::Cancelled)
            ) || (queue_status == Some(RunRequestStatus::Paused) && !resume_pending)
            {
                continue;
            }
            let readiness = lc_agents::durable::readiness_from_events(&events);
            if !readiness.complete {
                log::warn!(
                    target: "lc_runtime::runs",
                    "not re-enqueueing run '{}': {}",
                    summary.run_id,
                    readiness.warnings.join("; ")
                );
                continue;
            }
            let journal_input = events.iter().find_map(|event| match &event.event {
                RunEventKind::RunStarted { input, .. } => Some(input.clone()),
                _ => None,
            });
            // A crash between `RunClaimed` and `RunStarted` leaves no input in
            // the journal; the persistent queue still has the original task.
            let scheduled = self.scheduler.request(&summary.run_id).await.ok().flatten();
            let Some(input) =
                journal_input.or_else(|| scheduled.as_ref().map(|request| request.input.clone()))
            else {
                log::warn!(
                    target: "lc_runtime::runs",
                    "cannot re-enqueue run '{}': no journal input and no queued request",
                    summary.run_id
                );
                continue;
            };
            let fence = lc_agents::durable::latest_claim_fence(&events).unwrap_or(0);
            let mut request = RunRequest::new(summary.run_id.clone(), input).with_fence(fence);
            if let Some(context) = scheduled
                .as_ref()
                .and_then(|request| request.context.clone())
            {
                request = request.with_context(Some(context));
            }
            if let Some(agent) = scheduled.as_ref().and_then(|request| request.agent.clone()) {
                request = request.with_agent(agent);
            }
            self.scheduler
                .enqueue(request)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            recovered += 1;
        }
        Ok(recovered)
    }

    /// Spawns a background worker that polls the queue.
    pub fn spawn_worker(self: Arc<Self>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            match self.recover_unfinished().await {
                Ok(0) => {}
                Ok(count) => {
                    log::info!(target: "lc_runtime::runs", "re-enqueued {count} unfinished run(s)");
                }
                Err(error) => {
                    log::warn!(target: "lc_runtime::runs", "could not recover unfinished runs: {error}");
                }
            }
            loop {
                // A panicking RunRunner must not take the whole worker loop
                // down with it; log it and continue with the next run.
                let outcome = std::panic::AssertUnwindSafe(self.process_one())
                    .catch_unwind()
                    .await;
                match outcome {
                    Ok(Ok(Some(run_id))) => {
                        log::info!(target: "lc_runtime::runs", "completed run {run_id}");
                    }
                    Ok(Ok(None)) => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    Ok(Err(error)) => {
                        log::warn!(target: "lc_runtime::runs", "worker error: {error}");
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    Err(_) => {
                        log::error!(
                            target: "lc_runtime::runs",
                            "run runner panicked; worker continues"
                        );
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
            }
        })
    }

    async fn events_raw(&self, run_id: &str) -> Result<Vec<RunEvent>, RunError> {
        RunHandle::new(Arc::clone(&self.journal), run_id)
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    /// Returns the recorded events for one run after ownership authorization.
    pub async fn events_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Vec<RunEvent>, RunError> {
        let events = self.authorized_events(run_id, principal).await?;
        if events.is_empty() {
            let queue = self
                .scheduler
                .status(run_id)
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            if queue.is_none() {
                return Err(RunError::NotFound(run_id.to_string()));
            }
        }
        Ok(events)
    }

    /// Returns the recorded events for one run.
    pub async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, RunError> {
        self.events_as(run_id, None).await
    }

    async fn inspect_snapshot(
        &self,
        run_id: &str,
        events: Vec<RunEvent>,
    ) -> Result<Option<serde_json::Value>, RunError> {
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        let status = run_status(&events);
        let output = events.iter().rev().find_map(|event| match &event.event {
            RunEventKind::RunFinished { output, .. }
            | RunEventKind::Plan {
                output: Some(output),
                ..
            } => Some(output),
            _ => None,
        });
        let progress = progress_from_events(run_id, &events, queue.as_ref());
        Ok(Some(json!({
            "run_id": run_id,
            "status": status_name(status),
            "output": output,
            "queue": queue_name(queue),
            "event_count": events.len(),
            "phase": progress.phase,
            "progress": progress,
            "owner": ownership_from_events(&events),
        })))
    }

    /// Returns the queue state, run status and output after authorization.
    pub async fn inspect_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<serde_json::Value>, RunError> {
        let events = self.authorized_events(run_id, principal).await?;
        self.inspect_snapshot(run_id, events).await
    }

    /// Returns the queue state, run status and output.
    pub async fn inspect(&self, run_id: &str) -> Result<Option<serde_json::Value>, RunError> {
        self.inspect_as(run_id, None).await
    }

    /// Rebuilds progress from the same events used for the ownership decision.
    pub async fn progress_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<TaskProgress>, RunError> {
        let events = self.authorized_events(run_id, principal).await?;
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        Ok(Some(progress_from_events(run_id, &events, queue.as_ref())))
    }

    /// Rebuilds the task progress view from the journal and queue state.
    pub async fn progress(&self, run_id: &str) -> Result<Option<TaskProgress>, RunError> {
        self.progress_as(run_id, None).await
    }

    /// Rebuilds progress after authorization and applies external recovery facts.
    pub async fn progress_with_recovery_as(
        &self,
        run_id: &str,
        facts: &crate::progress::RecoveryFacts,
        principal: Option<&Principal>,
    ) -> Result<Option<TaskProgress>, RunError> {
        let Some(mut progress) = self.progress_as(run_id, principal).await? else {
            return Ok(None);
        };
        progress.apply_recovery_facts(facts);
        Ok(Some(progress))
    }

    /// Rebuilds progress and applies external checkpoint/workspace/tool-state
    /// recovery facts supplied by the executor or host.
    pub async fn progress_with_recovery(
        &self,
        run_id: &str,
        facts: &crate::progress::RecoveryFacts,
    ) -> Result<Option<TaskProgress>, RunError> {
        self.progress_with_recovery_as(run_id, facts, None).await
    }

    /// Builds a handoff snapshot after ownership authorization.
    pub async fn handoff_as(
        &self,
        run_id: &str,
        constraints: Vec<String>,
        principal: Option<&Principal>,
    ) -> Result<Option<HandoffRecord>, RunError> {
        Ok(self
            .progress_as(run_id, principal)
            .await?
            .map(|progress| HandoffRecord::from_progress(&progress, constraints)))
    }

    /// Builds a version-0 handoff snapshot from the current progress.
    pub async fn handoff(
        &self,
        run_id: &str,
        constraints: Vec<String>,
    ) -> Result<Option<HandoffRecord>, RunError> {
        self.handoff_as(run_id, constraints, None).await
    }

    /// Builds the read-only trace view after ownership authorization.
    pub async fn trace_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<TraceView>, RunError> {
        self.trace_with_extras_as(run_id, TraceExtras::default(), principal)
            .await
    }

    /// Builds the read-only trace view for a run from its journal events and
    /// configured evidence/approval/operation stores.
    pub async fn trace(&self, run_id: &str) -> Result<Option<TraceView>, RunError> {
        self.trace_as(run_id, None).await
    }

    /// Builds a trace view after ownership authorization, filling empty context
    /// slices from configured stores (filtered to the run/tenant).
    pub async fn trace_with_extras_as(
        &self,
        run_id: &str,
        mut extras: TraceExtras,
        principal: Option<&Principal>,
    ) -> Result<Option<TraceView>, RunError> {
        let events = self.authorized_events(run_id, principal).await?;
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        let ownership = ownership_from_events(&events);
        // In multi-tenant mode the persisted ownership is authoritative. In
        // single-tenant mode a configured `trace_owner` is authoritative over
        // caller-provided extras; only when neither is configured do we fall
        // back to persisted ownership or caller extras.
        if self.identity.multi_tenant {
            extras.owner = ownership.as_ref().map(|owner| owner.owner.clone());
        } else if let Some(configured) = &self.trace_owner {
            extras.owner = Some(configured.clone());
        } else if extras.owner.is_none() {
            extras.owner = ownership.as_ref().map(|owner| owner.owner.clone());
        }
        // Fall back to the authenticated principal's tenant for legacy
        // ownerless runs so records from another tenant are never mixed in.
        let effective_tenant = ownership
            .as_ref()
            .map(|owner| owner.tenant_id.clone())
            .or_else(|| principal.map(|principal| principal.tenant_id.clone()));
        let tenant = effective_tenant.as_deref();
        if extras.operations.is_empty() {
            if let Some(store) = &self.operations {
                extras.operations = store
                    .list()
                    .await
                    .map_err(|error| RunError::TraceContext(error.to_string()))?;
            }
        }
        // Caller-provided extras are also filtered: a trace can only contain
        // operations/approvals/evidence belonging to this run and tenant.
        extras.operations.retain(|record| {
            record.run_id == run_id && tenant.is_none_or(|tenant| record.tenant == tenant)
        });
        if extras.approvals.is_empty() {
            if let Some(store) = &self.approvals {
                extras.approvals = store
                    .list()
                    .await
                    .map_err(|error| RunError::TraceContext(error.to_string()))?;
            }
        }
        let operation_ids: HashSet<&str> = extras
            .operations
            .iter()
            .filter(|record| !record.operation_id.is_empty())
            .map(|record| record.operation_id.as_str())
            .collect();
        extras.approvals.retain(|approval| {
            tenant.is_none_or(|tenant| approval.tenant == tenant)
                && (approval.run_id.as_deref() == Some(run_id)
                    || (!approval.operation_id.is_empty()
                        && operation_ids.contains(approval.operation_id.as_str())))
        });
        extras
            .operations
            .sort_by(|left, right| left.operation_id.cmp(&right.operation_id));
        extras
            .approvals
            .sort_by(|left, right| left.approval_id.cmp(&right.approval_id));
        // Evidence is scoped by tenant+owner. Caller-provided evidence is only
        // accepted if it matches the report stored under the caller's scope;
        // it cannot smuggle a report from another scope through TraceExtras.
        let mut stored_report = self.evidence_report_as(run_id, principal).await?;
        if !extras.evidence.is_empty() {
            extras
                .evidence
                .retain(|report| report.run_id == run_id && stored_report.as_ref() == Some(report));
        }
        if extras.evidence.is_empty() {
            if let Some(report) = stored_report.take() {
                extras.evidence.push(report);
            }
        }
        let view = build_trace_with_queue(run_id, &events, queue.as_ref(), &extras);
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            return store
                .trace_with_waits(view)
                .await
                .map(Some)
                .map_err(RunError::TraceContext);
        }
        Ok(Some(view))
    }

    /// Builds a trace view and fills empty context slices from configured stores.
    pub async fn trace_with_extras(
        &self,
        run_id: &str,
        extras: TraceExtras,
    ) -> Result<Option<TraceView>, RunError> {
        self.trace_with_extras_as(run_id, extras, None).await
    }

    fn find_input_event<'a>(events: &'a [RunEvent], request_id: &str) -> Option<&'a RunEvent> {
        events.iter().rev().find(|event| match &event.event {
            RunEventKind::Custom { name, payload } if name == "task_input_provided" => {
                payload
                    .get("request_id")
                    .and_then(serde_json::Value::as_str)
                    == Some(request_id)
            }
            _ => false,
        })
    }

    async fn append_event_if_no_terminal(
        &self,
        run_id: &str,
        event: RunEventKind,
    ) -> Result<Option<RunEvent>, RunError> {
        let handle =
            RunHandle::new(Arc::clone(&self.journal), run_id).with_policy(Arc::clone(&self.policy));
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let (root, parent) = match events.first() {
            Some(first) => (first.root_run_id.clone(), first.parent_run_id.clone()),
            None => (run_id.to_string(), None),
        };
        let kind = self.policy.sanitize(event);
        let draft = RunEventDraft::new(run_id.to_string(), root, parent, kind);
        self.journal
            .append_if_no_terminal(draft)
            .await
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    async fn append_custom_if_no_terminal(
        &self,
        run_id: &str,
        name: &str,
        payload: serde_json::Value,
    ) -> Result<Option<RunEvent>, RunError> {
        self.append_event_if_no_terminal(
            run_id,
            RunEventKind::Custom {
                name: name.to_string(),
                payload,
            },
        )
        .await
    }

    async fn submit_input_raw(
        &self,
        run_id: &str,
        request_id: Option<&str>,
        value: &str,
    ) -> Result<RunEvent, RunError> {
        #[cfg(feature = "managed")]
        if self.managed.is_some() {
            return Err(RunError::Configuration("managed input requires command(Action::Answer) with the original revision, generation and key".into()));
        }
        let events = self.events_raw(run_id).await?;
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Err(RunError::NotFound(run_id.to_string()));
        }
        if matches!(
            run_status(&events),
            RunStatus::Succeeded | RunStatus::Failed | RunStatus::Cancelled
        ) {
            return Err(RunError::Configuration(format!(
                "run '{run_id}' is already terminal; input cannot be submitted"
            )));
        }
        let supplied = request_id.filter(|id| !id.trim().is_empty());
        let value_hash = input_value_hash(value);
        // A delayed retry belongs to the original question, even after a new
        // question has opened. Never replace an explicit id with the latest id.
        if let Some(id) = supplied {
            if let Some(existing) = Self::find_input_event(&events, id) {
                return Self::checked_existing_input(existing, id, value, &value_hash);
            }
        }
        let mut questions = events.iter().rev().filter_map(|event| match &event.event {
            RunEventKind::Custom { name, payload }
                if name == "task_input_required" && payload["question"].is_string() =>
            {
                let id = payload["request_id"]
                    .as_str()
                    .filter(|id| !id.trim().is_empty());
                Some((event.seq, id))
            }
            _ => None,
        });
        let current_id;
        let normalized_request_id = match questions.next() {
            None => supplied,
            Some((seq, id)) => {
                current_id = id
                    .map(str::to_owned)
                    .unwrap_or_else(|| crate::progress::implicit_question_id(seq));
                // An id-less answer is unambiguous only for the first legacy
                // question. Subsequent ones expose their id through progress.
                let legacy = id.is_none() && !questions.any(|(_, prior)| prior.is_none());
                if supplied != Some(&current_id) && !(legacy && supplied.is_none()) {
                    if legacy {
                        if let Some(existing) = Self::find_input_event(&events, &current_id) {
                            return Self::checked_existing_input(
                                existing,
                                &current_id,
                                value,
                                &value_hash,
                            );
                        }
                    }
                    return Err(RunError::Configuration(format!(
                        "input must match question '{current_id}'"
                    )));
                }
                Some(current_id.as_str())
            }
        };
        let mut acquired_claim: Option<(String, String)> = None;
        if let Some(request_id) = normalized_request_id {
            self.ensure_shared_claims()?;
            let claim_key = format!("input:{run_id}:{request_id}");
            let claim_owner = format!("{}:input:{run_id}:{request_id}", self.worker);
            match self
                .claims
                .claim(&claim_key, &claim_owner, DEFAULT_CLAIM_TTL_MS)
                .await
                .map_err(|error| RunError::Claim(error.to_string()))?
            {
                ClaimOutcome::Completed(record) => {
                    // Re-read after claiming: another instance may have written
                    // the event after our initial snapshot.
                    if let Some(stored_hash) = claim_result_value_hash(record.result.as_deref()) {
                        if stored_hash != value_hash {
                            return Err(RunError::Configuration(format!(
                                "request id '{request_id}' was already used with a different value"
                            )));
                        }
                    }
                    let fresh = self.events_raw(run_id).await?;
                    if let Some(existing) = Self::find_input_event(&fresh, request_id) {
                        return Self::checked_existing_input(
                            existing,
                            request_id,
                            value,
                            &value_hash,
                        );
                    }
                    return Err(RunError::InProgress(format!(
                        "input request '{request_id}' was already processed"
                    )));
                }
                ClaimOutcome::InProgress(_) => {
                    let fresh = self.events_raw(run_id).await?;
                    if let Some(existing) = Self::find_input_event(&fresh, request_id) {
                        return Self::checked_existing_input(
                            existing,
                            request_id,
                            value,
                            &value_hash,
                        );
                    }
                    return Err(RunError::InProgress(format!(
                        "input request '{request_id}' is already being processed"
                    )));
                }
                ClaimOutcome::Acquired(record) => {
                    let token = record.token;
                    let fresh = self.events_raw(run_id).await?;
                    if matches!(
                        run_status(&fresh),
                        RunStatus::Succeeded | RunStatus::Failed | RunStatus::Cancelled
                    ) {
                        let _ = self.claims.release(&claim_key, &token).await;
                        return Err(RunError::Configuration(format!(
                            "run '{run_id}' is already terminal; input cannot be submitted"
                        )));
                    }
                    if let Some(existing) = Self::find_input_event(&fresh, request_id) {
                        if let Err(error) =
                            Self::checked_existing_input(existing, request_id, value, &value_hash)
                        {
                            let _ = self.claims.release(&claim_key, &token).await;
                            return Err(error);
                        }
                        let _ = self
                            .claims
                            .complete(
                                &claim_key,
                                &token,
                                &format!("seq:{}:v={value_hash}", existing.seq),
                            )
                            .await;
                        self.note_claim_completed().await;
                        return Ok(existing.clone());
                    }
                    let queue = self
                        .scheduler
                        .status(run_id)
                        .await
                        .map_err(|error| RunError::Scheduler(error.to_string()))?;
                    let progress = progress_from_events(run_id, &fresh, queue.as_ref());
                    if let Some(question) = &progress.open_question {
                        if !question.request_id.is_empty() && question.request_id != request_id {
                            let _ = self.claims.release(&claim_key, &token).await;
                            return Err(RunError::Configuration(format!(
                                "request id '{request_id}' does not match open question '{}'",
                                question.request_id
                            )));
                        }
                    }
                    acquired_claim = Some((claim_key, token));
                }
            }
        }
        let appended = self
            .append_custom_if_no_terminal(
                run_id,
                "task_input_provided",
                json!({
                    "request_id": normalized_request_id.unwrap_or(""),
                    "value": value,
                    "value_hash": value_hash,
                }),
            )
            .await;
        match appended {
            Ok(Some(event)) => {
                if let Some((key, token)) = &acquired_claim {
                    let _ = self
                        .claims
                        .complete(key, token, &format!("seq:{}:v={value_hash}", event.seq))
                        .await;
                    self.note_claim_completed().await;
                }
                Ok(event)
            }
            Ok(None) => {
                if let Some((key, token)) = &acquired_claim {
                    let _ = self.claims.release(key, token).await;
                }
                Err(RunError::Configuration(format!(
                    "run '{run_id}' became terminal before input could be recorded"
                )))
            }
            Err(error) => {
                if let Some((key, token)) = &acquired_claim {
                    let _ = self.claims.release(key, token).await;
                }
                Err(error)
            }
        }
    }

    fn checked_existing_input(
        existing: &RunEvent,
        request_id: &str,
        value: &str,
        value_hash: &str,
    ) -> Result<RunEvent, RunError> {
        if let RunEventKind::Custom { payload, .. } = &existing.event {
            if let Some(recorded_hash) = payload
                .get("value_hash")
                .and_then(serde_json::Value::as_str)
            {
                if recorded_hash != value_hash {
                    return Err(RunError::Configuration(format!(
                        "request id '{request_id}' was already used with a different value"
                    )));
                }
                return Ok(existing.clone());
            }
            let recorded_value = payload.get("value").and_then(serde_json::Value::as_str);
            if recorded_value.is_some_and(|recorded| recorded != value) {
                return Err(RunError::Configuration(format!(
                    "request id '{request_id}' was already used with a different value"
                )));
            }
        }
        Ok(existing.clone())
    }

    /// Records a mid-flight answer after ownership authorization.
    pub async fn submit_input_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
        request_id: Option<&str>,
        value: &str,
    ) -> Result<RunEvent, RunError> {
        self.authorize_run(run_id, principal).await?;
        self.submit_input_raw(run_id, request_id, value).await
    }

    /// Records a mid-flight answer for a run as a `task_input_provided` event.
    ///
    /// Answers to terminal runs are rejected. A later `progress` call clears
    /// the matching open question.
    pub async fn submit_input(
        &self,
        run_id: &str,
        request_id: Option<&str>,
        value: &str,
    ) -> Result<RunEvent, RunError> {
        self.submit_input_as(run_id, None, request_id, value).await
    }

    pub(crate) fn sanitize_evidence_report(
        policy: &lc_agents::durable::DurablePolicy,
        mut report: crate::evidence::EvidenceReport,
    ) -> crate::evidence::EvidenceReport {
        report = report.reclassified();
        if let Some(redactor) = policy.redactor.as_ref() {
            if let Some(error) = report.tool_error.as_mut() {
                *error = redactor.redact(RedactionField::Error, error);
            }
            for check in &mut report.checks {
                if let Some(reason) = check.reason.as_mut() {
                    *reason = redactor.redact(RedactionField::Error, reason);
                }
                for evidence in &mut check.evidence_refs {
                    *evidence = redactor.redact(RedactionField::Observation, evidence);
                }
            }
        }
        report
    }

    /// Persists an evidence report after ownership authorization and policy
    /// redaction of free-text fields.
    pub async fn save_evidence_report_as(
        &self,
        report: &crate::evidence::EvidenceReport,
        principal: Option<&Principal>,
    ) -> Result<(), RunError> {
        self.authorize_run(&report.run_id, principal).await?;
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            if store
                .completion_report(&report.run_id)
                .await
                .map_err(RunError::Evidence)?
                .is_some()
            {
                return Err(RunError::Evidence(
                    "managed completion report is immutable".into(),
                ));
            }
        }
        let report = Self::sanitize_evidence_report(&self.policy, report.clone());
        let scope = evidence_scope(
            self.run_ownership(&report.run_id).await?.as_ref(),
            principal,
        );
        self.evidence
            .save_scoped(&scope, &report)
            .await
            .map_err(|error| RunError::Evidence(error.to_string()))
    }

    /// Persists an evidence report for a run.
    pub async fn save_evidence_report(
        &self,
        report: &crate::evidence::EvidenceReport,
    ) -> Result<(), RunError> {
        self.save_evidence_report_as(report, None).await
    }

    /// Loads the last persisted evidence report after ownership authorization.
    pub async fn evidence_report_as(
        &self,
        run_id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<crate::evidence::EvidenceReport>, RunError> {
        self.authorize_run(run_id, principal).await?;
        #[cfg(feature = "managed")]
        if let Some(store) = &self.managed {
            if let Some(report) = store
                .completion_report(run_id)
                .await
                .map_err(RunError::Evidence)?
            {
                return Ok(Some(report));
            }
        }
        let scope = evidence_scope(self.run_ownership(run_id).await?.as_ref(), principal);
        self.evidence
            .load_scoped(&scope, run_id)
            .await
            .map_err(|error| RunError::Evidence(error.to_string()))
    }

    /// Loads the last persisted evidence report for a run.
    pub async fn evidence_report(
        &self,
        run_id: &str,
    ) -> Result<Option<crate::evidence::EvidenceReport>, RunError> {
        self.evidence_report_as(run_id, None).await
    }

    async fn trace_action_result(
        &self,
        run_id: &str,
        request_id: &str,
        expected_action_id: &str,
        expected_value: &str,
    ) -> Result<Option<TraceActionResult>, RunError> {
        let events = self.events_raw(run_id).await?;
        for event in events.iter().rev() {
            let RunEventKind::Custom { name, payload } = &event.event else {
                continue;
            };
            if name != "trace_action_recorded"
                || payload
                    .get("request_id")
                    .and_then(serde_json::Value::as_str)
                    != Some(request_id)
            {
                continue;
            }
            let Some(action_id) = payload.get("action_id").and_then(serde_json::Value::as_str)
            else {
                continue;
            };
            let value_matches = payload
                .get("value_hash")
                .and_then(serde_json::Value::as_str)
                .is_none_or(|stored| stored == trace_action_value_hash(expected_value));
            if action_id != expected_action_id || !value_matches {
                return Err(RunError::Configuration(
                    "request_id was already used with a different action or value".to_string(),
                ));
            }
            let channel = payload
                .get("channel")
                .cloned()
                .and_then(|value| serde_json::from_value::<ActionChannel>(value).ok())
                .unwrap_or(ActionChannel::Ui);
            let resulting_version = payload
                .get("resulting_version")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| event.seq.saturating_add(1));
            let message = payload
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("accepted")
                .to_string();
            return Ok(Some(TraceActionResult {
                request_id: request_id.to_string(),
                action_id: action_id.to_string(),
                channel,
                status: TraceActionStatus::Accepted,
                resulting_version,
                message,
            }));
        }
        Ok(None)
    }

    async fn append_trace_record(
        &self,
        run_id: &str,
        payload: serde_json::Value,
    ) -> Result<(), RunError> {
        let handle =
            RunHandle::new(Arc::clone(&self.journal), run_id).with_policy(Arc::clone(&self.policy));
        handle
            .append_custom("trace_action_recorded", payload)
            .await
            .map(|_| ())
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    async fn ensure_run_not_terminal(&self, run_id: &str) -> Result<(), RunError> {
        let events = self.events_raw(run_id).await?;
        if matches!(
            run_status(&events),
            RunStatus::Succeeded | RunStatus::Failed | RunStatus::Cancelled
        ) {
            return Err(RunError::Configuration(format!(
                "run '{run_id}' is already terminal"
            )));
        }
        Ok(())
    }

    async fn apply_trace_action(
        &self,
        run_id: &str,
        actor: &str,
        pending: &crate::trace::TracePendingAction,
        value: &str,
    ) -> Result<(), RunError> {
        match pending.kind {
            TracePendingKind::AnswerInput => self
                .submit_input_raw(run_id, Some(&pending.target_id), value)
                .await
                .map(|_| ()),
            TracePendingKind::ConfirmApproval => {
                self.ensure_run_not_terminal(run_id).await?;
                let approved = match value {
                    "approve" => true,
                    "deny" => false,
                    _ => {
                        return Err(RunError::Configuration(
                            "approval value must be 'approve' or 'deny'".to_string(),
                        ))
                    }
                };
                let now = epoch_ms();
                if let Some(store) = &self.approvals {
                    let approvals = crate::governance::DynamicApprovals::new(Arc::clone(store));
                    if let Some(approval) = approvals
                        .get(&pending.target_id)
                        .await
                        .map_err(|error| RunError::TraceContext(error.to_string()))?
                    {
                        if approval
                            .run_id
                            .as_deref()
                            .is_some_and(|approval_run| approval_run != run_id)
                        {
                            return Err(RunError::Configuration(format!(
                                "approval '{}' belongs to another run",
                                pending.target_id
                            )));
                        }
                        let verdict = if approved {
                            crate::governance::ApprovalVerdict::Allow
                        } else {
                            crate::governance::ApprovalVerdict::Deny
                        };
                        approvals
                            .decide(&pending.target_id, verdict, actor, now)
                            .await
                            .map_err(|error| RunError::TraceContext(error.to_string()))?;
                        return Ok(());
                    }
                }
                let journal_pending =
                    self.events_raw(run_id)
                        .await?
                        .iter()
                        .any(|event| match &event.event {
                            RunEventKind::ApprovalRequested { tool_call_id, tool } => {
                                match tool_call_id {
                                    Some(id) => id == &pending.target_id,
                                    None => tool == &pending.target_id,
                                }
                            }
                            _ => false,
                        });
                if !journal_pending {
                    return Err(RunError::Configuration(format!(
                        "approval '{}' is not present in the configured approval store or journal",
                        pending.target_id
                    )));
                }
                let handle = RunHandle::new(Arc::clone(&self.journal), run_id)
                    .with_policy(Arc::clone(&self.policy));
                handle
                    .append(RunEventKind::ApprovalDecided {
                        tool_call_id: Some(pending.target_id.clone()),
                        approved,
                        decision: None,
                    })
                    .await
                    .map(|_| ())
                    .map_err(|error| RunError::Journal(error.to_string()))
            }
            TracePendingKind::ResolveOperation => {
                let store = self.operations.as_ref().ok_or_else(|| {
                    RunError::Configuration(
                        "remote operation store is not configured for trace actions".to_string(),
                    )
                })?;
                if let Some(operation) = store
                    .load(&pending.target_id)
                    .await
                    .map_err(|error| RunError::TraceContext(error.to_string()))?
                {
                    if operation.run_id != run_id {
                        return Err(RunError::Configuration(format!(
                            "operation '{}' belongs to another run",
                            pending.target_id
                        )));
                    }
                }
                let resolution = match value {
                    "succeeded" => crate::operations::RemoteResolution::Succeeded(format!(
                        "resolved via trace by {actor}"
                    )),
                    "failed" => crate::operations::RemoteResolution::Failed(format!(
                        "failed via trace by {actor}"
                    )),
                    "cancelled" => crate::operations::RemoteResolution::Cancelled(format!(
                        "cancelled via trace by {actor}"
                    )),
                    "unknown" => crate::operations::RemoteResolution::Unknown(format!(
                        "kept unknown via trace by {actor}"
                    )),
                    "needs_review" => crate::operations::RemoteResolution::NeedsReview(format!(
                        "sent to review via trace by {actor}"
                    )),
                    _ => {
                        return Err(RunError::Configuration(
                            "invalid operation resolution value".to_string(),
                        ))
                    }
                };
                crate::operations::resolve_host_decision(
                    store.as_ref(),
                    &pending.target_id,
                    resolution,
                )
                .await
                .map_err(|error| RunError::TraceContext(error.to_string()))?;
                Ok(())
            }
        }
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Stable non-reversible fingerprint stored with trace action audit records so
/// duplicate request ids with different values can be rejected after restart
/// without persisting the submitted value itself.
fn input_value_hash(value: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in value.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn claim_result_value_hash(result: Option<&str>) -> Option<String> {
    result
        .and_then(|text| text.rsplit_once(":v="))
        .map(|(_, hash)| hash.to_string())
}

fn evidence_scope(ownership: Option<&RunOwnership>, principal: Option<&Principal>) -> String {
    // Length-prefixed encoding prevents collisions when tenant/owner ids
    // contain `:` or other separators (e.g. tenant "a:b"+owner "c" vs
    // tenant "a"+owner "b:c").
    fn encode(tenant: &str, owner: &str) -> String {
        format!("{}:{}:{}:{}", tenant.len(), tenant, owner.len(), owner)
    }
    match (ownership, principal) {
        (Some(owner), _) => encode(&owner.tenant_id, &owner.owner),
        (None, Some(principal)) => encode(&principal.tenant_id, &principal.subject),
        (None, None) => String::new(),
    }
}

fn trace_action_value_hash(value: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in value.trim().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[derive(Debug, Deserialize)]
struct SubmitBody {
    input: String,
    #[serde(default)]
    run_id: Option<String>,
}

fn request_principal(
    service: &RunService,
    headers: &HeaderMap,
) -> Result<Option<Principal>, RunError> {
    match service.identity.resolve(headers) {
        IdentityResolution::Authenticated(principal) => Ok(Some(principal)),
        IdentityResolution::Anonymous if service.identity.multi_tenant => Err(RunError::Forbidden(
            "multi-tenant mode requires an authenticated principal".to_string(),
        )),
        IdentityResolution::Anonymous => Ok(None),
        IdentityResolution::Invalid => Err(RunError::Forbidden(
            "authentication required or invalid credentials".to_string(),
        )),
    }
}

fn run_error_response(error: RunError) -> Response {
    match error {
        RunError::Forbidden(message) => {
            (StatusCode::FORBIDDEN, Json(json!({"error": message}))).into_response()
        }
        RunError::NotFound(message) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("run not found: {message}")})),
        )
            .into_response(),
        RunError::Duplicate(message) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("run id already exists: {message}")})),
        )
            .into_response(),
        RunError::InProgress(message) | RunError::Configuration(message) => {
            (StatusCode::CONFLICT, Json(json!({"error": message}))).into_response()
        }
        other => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": other.to_string()})),
        )
            .into_response(),
    }
}

async fn submit(
    State(service): State<Arc<RunService>>,
    headers: HeaderMap,
    Json(body): Json<SubmitBody>,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    if service.is_multi_tenant() && principal.is_none() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": "multi-tenant mode requires an authenticated principal"})),
        )
            .into_response();
    }
    let result = match (body.run_id, principal.as_ref()) {
        (Some(run_id), Some(principal)) => service
            .submit_with_id_as(principal, run_id.clone(), body.input)
            .await
            .map(|()| run_id),
        (None, Some(principal)) => service.submit_as(principal, body.input).await,
        (Some(run_id), None) => service
            .submit_with_id(run_id.clone(), body.input)
            .await
            .map(|()| run_id),
        (None, None) => service.submit(body.input).await,
    };
    match result {
        Ok(run_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "queued"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.inspect_as(&run_id, principal.as_ref()).await {
        Ok(Some(value)) => (StatusCode::OK, Json(value)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn list_events(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.events_as(&run_id, principal.as_ref()).await {
        Ok(events) => (StatusCode::OK, Json(events)).into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_progress(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.progress_as(&run_id, principal.as_ref()).await {
        Ok(Some(progress)) => (StatusCode::OK, Json(progress)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_handoff(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service
        .handoff_as(&run_id, Vec::new(), principal.as_ref())
        .await
    {
        Ok(Some(handoff)) => (StatusCode::OK, Json(handoff)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_trace(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.trace_as(&run_id, principal.as_ref()).await {
        Ok(Some(trace)) => (StatusCode::OK, Json(trace)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_trace_text(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.trace_as(&run_id, principal.as_ref()).await {
        Ok(Some(trace)) => (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; charset=utf-8",
            )],
            trace.render_text(),
        )
            .into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_trace_html(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.trace_as(&run_id, principal.as_ref()).await {
        Ok(Some(trace)) => (
            StatusCode::OK,
            [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
            trace.render_html(),
        )
            .into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

#[derive(Debug, Deserialize)]
struct TraceActionForm {
    action_id: String,
    expected_version: u64,
    request_id: String,
    #[serde(default)]
    value: String,
    #[serde(default)]
    channel: Option<String>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct ClaimedActionResult {
    fingerprint: String,
    result: TraceActionResult,
}

fn trace_action_fingerprint(action_id: &str, value: &str) -> String {
    format!("{action_id}\0{}", value.trim())
}

fn serialize_claimed_result(action_id: &str, value: &str, result: &TraceActionResult) -> String {
    serde_json::to_string(&ClaimedActionResult {
        fingerprint: trace_action_fingerprint(action_id, value),
        result: result.clone(),
    })
    .unwrap_or_default()
}

type HeldClaim = (String, String);

fn claim_token_for<'a>(claims: &'a [HeldClaim], key: &str) -> &'a str {
    claims
        .iter()
        .find(|(held_key, _)| held_key == key)
        .map(|(_, token)| token.as_str())
        .unwrap_or("")
}

async fn release_trace_claims(service: &RunService, claims: &[HeldClaim]) {
    for (key, token) in claims {
        let _ = service.claims.release(key, token).await;
    }
}

async fn complete_trace_claims(service: &RunService, claims: &[HeldClaim], result: &str) {
    for (key, token) in claims {
        let _ = service.claims.complete(key, token, result).await;
    }
    service.note_claim_completed().await;
}

async fn release_trace_claim(service: &RunService, key: &str, token: &str) {
    let _ = service.claims.release(key, token).await;
}

async fn complete_trace_claim(service: &RunService, key: &str, token: &str, result: &str) {
    let _ = service.claims.complete(key, token, result).await;
    service.note_claim_completed().await;
}

async fn submit_trace_action(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
    Form(form): Form<TraceActionForm>,
) -> Response {
    let channel = match form.channel.as_deref() {
        Some("text") => ActionChannel::Text,
        Some("api") => ActionChannel::Api,
        _ => ActionChannel::Ui,
    };
    let request = TraceActionRequest::new(
        form.action_id.clone(),
        form.expected_version,
        form.request_id.clone(),
        channel,
    )
    .with_value(form.value.clone());
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    if let Err(error) = service.authorize_run(&run_id, principal.as_ref()).await {
        return run_error_response(error);
    }
    let trusted_actor = service
        .trusted_actor_header
        .as_deref()
        .and_then(|header| headers.get(header))
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);

    let log_arc = service.trace_action_log(&run_id).await;
    let mut log = log_arc.lock().await;

    let trace = match service
        .trace_with_extras_as(&run_id, TraceExtras::default(), principal.as_ref())
        .await
    {
        Ok(Some(trace)) => trace,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": "run not found"})),
            )
                .into_response();
        }
        Err(error) => return run_error_response(error),
    };
    let actor = match (&trace.owner, &principal, trusted_actor) {
        (_, Some(principal), _) => {
            if trace
                .owner
                .as_deref()
                .is_some_and(|owner| owner != principal.subject)
            {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({"error": "action rejected: unauthorized"})),
                )
                    .into_response();
            }
            principal.subject.clone()
        }
        (Some(owner), None, Some(actor)) if owner == &actor => actor,
        (None, None, Some(actor)) => actor,
        (None, None, None) => "http-client".to_string(),
        _ => {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"error": "action rejected: unauthorized"})),
            )
                .into_response();
        }
    };

    // Cross-instance atomic claim for this request id.
    if form.request_id.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "action rejected: request_id must not be empty"})),
        )
            .into_response();
    }
    if let Err(error) = service.ensure_shared_claims() {
        return run_error_response(error);
    }
    let request_key = format!("trace:req:{run_id}:{}", form.request_id);
    let claim_owner = format!("{}:{}", service.worker, form.request_id);
    let request_token = match service
        .claims
        .claim(&request_key, &claim_owner, DEFAULT_CLAIM_TTL_MS)
        .await
    {
        Ok(ClaimOutcome::Completed(record)) => {
            if let Some(serialized) = record.result {
                if let Ok(claimed) = serde_json::from_str::<ClaimedActionResult>(&serialized) {
                    if claimed.fingerprint != trace_action_fingerprint(&form.action_id, &form.value)
                    {
                        return (
                            StatusCode::CONFLICT,
                            Json(json!({
                                "error": "request_id was already used with a different action or value"
                            })),
                        )
                            .into_response();
                    }
                    let mut existing = claimed.result;
                    existing.status = TraceActionStatus::Duplicate;
                    existing.channel = channel;
                    return (StatusCode::OK, Json(existing)).into_response();
                }
            }
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": "action already completed"})),
            )
                .into_response();
        }
        Ok(ClaimOutcome::InProgress(_)) => {
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": "action is already in progress"})),
            )
                .into_response()
        }
        Ok(ClaimOutcome::Acquired(record)) => record.token,
        Err(error) => return run_error_response(RunError::Claim(error.to_string())),
    };
    let mut held_claims: Vec<HeldClaim> = vec![(request_key.clone(), request_token)];

    // The journal is the durable idempotency record across service restarts.
    match service
        .trace_action_result(&run_id, &form.request_id, &form.action_id, &form.value)
        .await
    {
        Ok(Some(mut existing)) => {
            existing.status = TraceActionStatus::Duplicate;
            existing.channel = channel;
            let serialized = serialize_claimed_result(&form.action_id, &form.value, &existing);
            complete_trace_claims(&service, &held_claims, &serialized).await;
            return (StatusCode::OK, Json(existing)).into_response();
        }
        Ok(None) => {}
        Err(RunError::Configuration(error)) => {
            release_trace_claims(&service, &held_claims).await;
            return (StatusCode::CONFLICT, Json(json!({"error": error}))).into_response();
        }
        Err(error) => {
            release_trace_claims(&service, &held_claims).await;
            return run_error_response(error);
        }
    }

    // Version claim prevents two different request ids at the same trace
    // version from both passing on different service instances.
    let version_key = format!("trace:ver:{run_id}:v{}", form.expected_version);
    match service
        .claims
        .claim(&version_key, &claim_owner, DEFAULT_CLAIM_TTL_MS)
        .await
    {
        Ok(ClaimOutcome::Acquired(record)) => held_claims.push((version_key.clone(), record.token)),
        Ok(ClaimOutcome::Completed(_)) => {
            release_trace_claims(&service, &held_claims).await;
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": "action for this trace version already completed; reload the page"})),
            )
                .into_response();
        }
        Ok(ClaimOutcome::InProgress(_)) => {
            release_trace_claims(&service, &held_claims).await;
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": "another action for this trace version is in progress"})),
            )
                .into_response();
        }
        Err(error) => {
            release_trace_claims(&service, &held_claims).await;
            return run_error_response(RunError::Claim(error.to_string()));
        }
    }

    let pending = trace
        .pending_actions
        .iter()
        .find(|action| action.action_id == form.action_id)
        .cloned();
    let result = match log.submit(&trace, Some(&actor), request) {
        Ok(result) => result,
        Err(error) => {
            release_trace_claims(&service, &held_claims).await;
            let status = match error {
                TraceActionError::Unauthorized => StatusCode::FORBIDDEN,
                TraceActionError::StalePage { .. } => StatusCode::CONFLICT,
                TraceActionError::UnknownAction(_) | TraceActionError::InvalidValue(_) => {
                    StatusCode::BAD_REQUEST
                }
            };
            return (status, Json(json!({"error": error.to_string()}))).into_response();
        }
    };
    if result.status == TraceActionStatus::Duplicate {
        let serialized = serialize_claimed_result(&form.action_id, &form.value, &result);
        complete_trace_claims(&service, &held_claims, &serialized).await;
        return (StatusCode::OK, Json(result)).into_response();
    }
    let Some(pending) = pending else {
        log.rollback(&form.request_id);
        release_trace_claims(&service, &held_claims).await;
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "pending action disappeared before dispatch"})),
        )
            .into_response();
    };
    // Extend both leases while the side effect is dispatched. Losing either
    // lease means another instance may take over and apply the action; abort
    // before any side effect rather than continuing with an expired claim.
    let request_renewed = service
        .claims
        .renew(
            &request_key,
            claim_token_for(&held_claims, &request_key),
            DEFAULT_CLAIM_TTL_MS,
        )
        .await
        .unwrap_or(false);
    let version_renewed = service
        .claims
        .renew(
            &version_key,
            claim_token_for(&held_claims, &version_key),
            DEFAULT_CLAIM_TTL_MS,
        )
        .await
        .unwrap_or(false);
    if !request_renewed || !version_renewed {
        log.rollback(&form.request_id);
        release_trace_claims(&service, &held_claims).await;
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "trace action claim lease was lost before dispatch; reload and retry"})),
        )
            .into_response();
    }
    if let Err(error) = service
        .apply_trace_action(&run_id, &actor, &pending, &form.value)
        .await
    {
        log.rollback(&form.request_id);
        release_trace_claims(&service, &held_claims).await;
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": error.to_string()})),
        )
            .into_response();
    }
    let current_version = match service.trace_as(&run_id, principal.as_ref()).await {
        Ok(Some(trace)) => trace.version,
        Ok(None) => result.resulting_version.saturating_sub(1),
        Err(error) => {
            // The side effect was already applied. Keep the request claim
            // completed so a retry is a duplicate, but release the version
            // claim so other pending actions at the same version are not
            // blocked forever.
            let serialized = serialize_claimed_result(&form.action_id, &form.value, &result);
            complete_trace_claim(
                &service,
                &request_key,
                claim_token_for(&held_claims, &request_key),
                &serialized,
            )
            .await;
            release_trace_claim(
                &service,
                &version_key,
                claim_token_for(&held_claims, &version_key),
            )
            .await;
            log.rollback(&form.request_id);
            return run_error_response(error);
        }
    };
    let resulting_version = current_version.saturating_add(1);
    let record_result = service
        .append_trace_record(
            &run_id,
            json!({
                "request_id": result.request_id,
                "action_id": result.action_id,
                "value_hash": trace_action_value_hash(&form.value),
                "channel": result.channel,
                "resulting_version": resulting_version,
                "message": "accepted",
                "actor": actor,
            }),
        )
        .await;
    let mut result = result;
    if let Err(error) = record_result {
        // The side effect already happened. Complete the request claim so a
        // retry is a duplicate, but release the version claim because the
        // audit failure may leave the trace version unchanged; otherwise every
        // later action at this version would be blocked permanently.
        result.resulting_version = current_version;
        let serialized = serialize_claimed_result(&form.action_id, &form.value, &result);
        complete_trace_claim(
            &service,
            &request_key,
            claim_token_for(&held_claims, &request_key),
            &serialized,
        )
        .await;
        release_trace_claim(
            &service,
            &version_key,
            claim_token_for(&held_claims, &version_key),
        )
        .await;
        log.update_result_version(&form.request_id, current_version);
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": format!("action applied but audit record failed: {error}")
            })),
        )
            .into_response();
    }
    result.resulting_version = resulting_version;
    log.update_result_version(&form.request_id, resulting_version);
    let serialized = serialize_claimed_result(&form.action_id, &form.value, &result);
    complete_trace_claims(&service, &held_claims, &serialized).await;
    (StatusCode::OK, Json(result)).into_response()
}

#[derive(Debug, Deserialize)]
struct InputBody {
    #[serde(default)]
    request_id: Option<String>,
    value: String,
}

async fn submit_input(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<InputBody>,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service
        .submit_input_as(
            &run_id,
            principal.as_ref(),
            body.request_id.as_deref(),
            &body.value,
        )
        .await
    {
        Ok(event) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "seq": event.seq, "status": "input_recorded"})),
        )
            .into_response(),
        Err(RunError::NotFound(_)) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn show_report(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service
        .evidence_report_as(&run_id, principal.as_ref())
        .await
    {
        Ok(Some(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "evidence report not found"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn save_report(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
    Json(mut report): Json<crate::evidence::EvidenceReport>,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    if report.run_id.is_empty() {
        report.run_id = run_id.clone();
    }
    if report.run_id != run_id {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "report run_id does not match path run_id"})),
        )
            .into_response();
    }
    match service
        .save_evidence_report_as(&report, principal.as_ref())
        .await
    {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"run_id": run_id, "conclusion": report.reclassified().conclusion})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn cancel_run(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.cancel_as(&run_id, principal.as_ref()).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "cancelled"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn pause_run(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.pause_as(&run_id, principal.as_ref()).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "paused"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

async fn resume_run(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    match service.resume_as(&run_id, principal.as_ref()).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "queued"})),
        )
            .into_response(),
        Err(error) => run_error_response(error),
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RunStreamFormat {
    #[default]
    Journal,
    AgUi,
}

#[derive(Debug, Deserialize)]
struct StreamParams {
    #[serde(default)]
    after: Option<u64>,
    #[serde(default)]
    snapshot: bool,
    #[serde(default)]
    format: RunStreamFormat,
}

// A retained identity event followed by a gap is not a replayable prefix.
fn stream_needs_reset(events: &[RunEvent], after: u64) -> bool {
    let Some(last) = events.last() else {
        return true;
    };
    if after > last.seq {
        return true;
    }
    let mut expected = after.checked_add(1);
    for event in events.iter().filter(|event| event.seq > after) {
        if Some(event.seq) != expected {
            return true;
        }
        expected = event.seq.checked_add(1);
    }
    false
}

async fn run_subscription_snapshot(
    service: &RunService,
    id: &str,
    principal: Option<&Principal>,
    events: &[RunEvent],
) -> Result<(Option<u64>, serde_json::Value), RunError> {
    #[cfg(feature = "managed")]
    if service.managed.is_some() {
        let (progress, control) = service.managed_client_snapshot(id, principal).await?;
        return Ok((
            progress.last_seq,
            json!({"progress":progress, "control":control}),
        ));
    }
    let _ = principal;
    let queue = service
        .scheduler
        .status(id)
        .await
        .map_err(|err| RunError::Scheduler(err.to_string()))?;
    let snapshot = progress_from_events(id, events, queue.as_ref());
    let cursor = snapshot.last_seq;
    let value = serde_json::to_value(snapshot).map_err(|err| RunError::Runner(err.to_string()))?;
    Ok((cursor, value))
}

async fn send_run_frame(channel: &mpsc::Sender<Result<Event, Infallible>>, frame: Event) -> bool {
    tokio::time::timeout(Duration::from_secs(15), channel.send(Ok(frame)))
        .await
        .is_ok_and(|result| result.is_ok())
}

async fn stream_events(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    Query(params): Query<StreamParams>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&service, &headers) {
        Ok(principal) => principal,
        Err(error) => return run_error_response(error),
    };
    if let Err(error) = service.authorize_run(&run_id, principal.as_ref()).await {
        return run_error_response(error);
    }
    match service.events_as(&run_id, principal.as_ref()).await {
        Ok(events) => {
            if events.is_empty()
                && service
                    .scheduler
                    .status(&run_id)
                    .await
                    .ok()
                    .flatten()
                    .is_none()
            {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": "run not found"})),
                )
                    .into_response();
            }
        }
        Err(error) => return run_error_response(error),
    }
    let mut after = params.after;
    if let Some(last) = headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
    {
        after = Some(after.map_or(last, |after| after.max(last)));
    }
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let mut initial = true;
        loop {
            let events = match service.events_as(&run_id, principal.as_ref()).await {
                Ok(events) => events,
                Err(error) => {
                    let message = if matches!(error, RunError::Forbidden(_)) {
                        "run access denied"
                    } else {
                        "run stream unavailable"
                    };
                    let _ =
                        send_run_frame(&tx, Event::default().event("error").data(message)).await;
                    return;
                }
            };
            if params.snapshot
                && ((initial && after.is_none())
                    || after.is_some_and(|seq| stream_needs_reset(&events, seq)))
            {
                let (cursor, snapshot) =
                    match run_subscription_snapshot(&service, &run_id, principal.as_ref(), &events)
                        .await
                    {
                        Ok(snapshot) => snapshot,
                        Err(_) => {
                            let _ = send_run_frame(
                                &tx,
                                Event::default()
                                    .event("error")
                                    .data("run state unavailable"),
                            )
                            .await;
                            return;
                        }
                    };
                let mut frame = Event::default();
                if matches!(params.format, RunStreamFormat::Journal) {
                    frame = frame.event("run_snapshot");
                }
                frame = frame.id(cursor.map(|seq| seq.to_string()).unwrap_or_default());
                let frame = match params.format {
                    RunStreamFormat::Journal => frame.json_data(&snapshot),
                    RunStreamFormat::AgUi => {
                        frame.json_data(json!({"type":"STATE_SNAPSHOT","snapshot":snapshot}))
                    }
                };
                let Ok(frame) = frame else {
                    return;
                };
                if !send_run_frame(&tx, frame).await {
                    return;
                }
                after = cursor;
            }
            initial = false;
            let terminal = matches!(
                lc_agents::durable::status_from_events(&events),
                RunStatus::Succeeded | RunStatus::Failed | RunStatus::Cancelled
            );
            let new_events: Vec<_> = events
                .iter()
                .filter(|event| match after {
                    // No cursor: include the first event (seq 0).
                    None => true,
                    Some(after) => event.seq > after,
                })
                .cloned()
                .collect();
            for event in new_events {
                after = Some(event.seq);
                let frame = Event::default().id(event.seq.to_string());
                let frame = match params.format {
                    RunStreamFormat::Journal => frame.event("run_event").json_data(&event),
                    RunStreamFormat::AgUi => match ag_ui::project(&event) {
                        Some(payload) => frame.json_data(payload),
                        None => continue,
                    },
                };
                let Ok(frame) = frame else {
                    return;
                };
                if !send_run_frame(&tx, frame).await {
                    return;
                }
            }
            if terminal || tx.is_closed() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    Sse::new(ReceiverStream::new(rx)).into_response()
}

/// HTTP routes for the run service.
pub fn router(service: Arc<RunService>) -> Router {
    let routes = Router::new();
    #[cfg(feature = "managed")]
    let routes = if service.managed.is_some() {
        routes.route(
            "/v1/runs/{run_id}/control",
            get(managed_status).post(managed_command),
        )
    } else {
        routes
    };
    #[cfg(feature = "artifacts")]
    let routes = routes.route(
        "/v1/runs/{run_id}/artifacts/{version}",
        get(artifacts::download),
    );
    routes
        .route("/v1/runs", get(inbox::list).post(submit))
        .route("/v1/runs/{run_id}", get(show))
        .route("/v1/runs/{run_id}/events", get(list_events))
        .route("/v1/runs/{run_id}/events/stream", get(stream_events))
        .route("/v1/runs/{run_id}/progress", get(show_progress))
        .route("/v1/runs/{run_id}/handoff", get(show_handoff))
        .route("/v1/runs/{run_id}/trace", get(show_trace))
        .route("/v1/runs/{run_id}/diagnostics", get(diagnostics::export))
        .route("/v1/runs/{run_id}/trace.txt", get(show_trace_text))
        .route("/v1/runs/{run_id}/trace.html", get(show_trace_html))
        .route("/v1/runs/{run_id}/input", post(submit_input))
        .route("/v1/runs/{run_id}/actions", post(submit_trace_action))
        .route(
            "/v1/runs/{run_id}/report",
            get(show_report).post(save_report),
        )
        .route("/v1/runs/{run_id}/cancel", post(cancel_run))
        .route("/v1/runs/{run_id}/pause", post(pause_run))
        .route("/v1/runs/{run_id}/resume", post(resume_run))
        .with_state(service)
}

fn pause_intent_recorded(events: &[RunEvent]) -> bool {
    for event in events.iter().rev() {
        match &event.event {
            RunEventKind::Custom { name, .. } if name == "pause_requested" => return true,
            RunEventKind::Custom { name, .. } if name == "pause_aborted" => return false,
            RunEventKind::RunPaused { .. }
            | RunEventKind::RunResumed { .. }
            | RunEventKind::RunFinished { .. }
            | RunEventKind::RunFailed { .. }
            | RunEventKind::RunCancelled { .. } => return false,
            _ => {}
        }
    }
    false
}

fn run_status(events: &[RunEvent]) -> RunStatus {
    lc_agents::durable::status_from_events(events)
}

fn status_name(status: RunStatus) -> &'static str {
    match status {
        RunStatus::Running => "running",
        RunStatus::Succeeded => "succeeded",
        RunStatus::Failed => "failed",
        RunStatus::Paused => "paused",
        RunStatus::Cancelled => "cancelled",
        RunStatus::Unknown => "unknown",
    }
}

fn queue_name(status: Option<RunRequestStatus>) -> &'static str {
    match status {
        Some(RunRequestStatus::Queued) => "queued",
        Some(RunRequestStatus::Leased { .. }) => "leased",
        Some(RunRequestStatus::Completed) => "completed",
        Some(RunRequestStatus::Paused) => "paused",
        Some(RunRequestStatus::Cancelled) => "cancelled",
        None => "unknown",
    }
}

fn uuid_like() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{now:x}")
}

#[cfg(feature = "managed")]
async fn managed_status(
    State(s): State<Arc<RunService>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let principal = match request_principal(&s, &headers) {
        Ok(p) => p,
        Err(e) => return run_error_response(e),
    };
    match s.managed_view(&id, principal.as_ref()).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => run_error_response(e),
    }
}
#[cfg(feature = "managed")]
async fn managed_command(
    State(s): State<Arc<RunService>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(command): Json<crate::managed::Command>,
) -> Response {
    let principal = match request_principal(&s, &headers) {
        Ok(p) => p,
        Err(e) => return run_error_response(e),
    };
    match s.command(&id, principal.as_ref(), command).await {
        Ok(v) => Json(v).into_response(),
        Err(RunError::Scheduler(message)) => {
            (StatusCode::CONFLICT, Json(json!({"error":message}))).into_response()
        }
        Err(e) => run_error_response(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::{InProcessScheduler, MemoryRunJournal};
    use lc_agents::{
        AgentAction, AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent, ToolInput,
    };
    use lc_core::tools::{BaseTool, ToolError};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FinishAgent;

    #[async_trait]
    impl BaseAgent for FinishAgent {
        async fn plan(
            &self,
            _intermediate_steps: &[AgentStep],
            inputs: &HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            Ok(AgentOutput::Finish(AgentFinish::new(
                inputs.get("input").cloned().unwrap_or_default(),
                String::new(),
            )))
        }
    }

    #[tokio::test]
    async fn cancel_between_queue_check_and_agent_start_prevents_execution() {
        struct ActionAgent;
        #[async_trait]
        impl BaseAgent for ActionAgent {
            async fn plan(
                &self,
                steps: &[AgentStep],
                _inputs: &HashMap<String, String>,
                _config: Option<&lc_core::runnables::RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                if steps.is_empty() {
                    Ok(AgentOutput::Action(AgentAction {
                        tool: "hit".to_string(),
                        tool_input: ToolInput::String {
                            value: "x".to_string(),
                        },
                        log: String::new(),
                        tool_call_id: Some("call-1".to_string()),
                        server_executed: false,
                    }))
                } else {
                    Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
                }
            }
        }

        struct HitTool(Arc<AtomicUsize>);
        #[async_trait]
        impl BaseTool for HitTool {
            fn name(&self) -> &str {
                "hit"
            }
            fn description(&self) -> &str {
                "counts executions"
            }
            async fn run(&self, _input: String) -> Result<String, ToolError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok("ok".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler = Arc::new(InProcessScheduler::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let factory_journal = Arc::clone(&journal);
        let factory_calls = Arc::clone(&calls);
        let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(
                    Arc::new(ActionAgent),
                    vec![Arc::new(HitTool(Arc::clone(&factory_calls)))],
                )
                .with_durable_journal(Arc::clone(&factory_journal))
                .with_durable_run_id(run_id),
            ))
        });

        let hook_journal = Arc::clone(&journal);
        let hook_scheduler = Arc::clone(&scheduler);
        let runner_journal = Arc::clone(&journal);
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(AgentExecutorRunner::new(runner_journal, factory)),
        )
        .with_before_start_hook(Arc::new(
            move |run_id: String| -> std::pin::Pin<
                Box<dyn std::future::Future<Output = ()> + Send>,
            > {
                let journal = Arc::clone(&hook_journal);
                let scheduler = Arc::clone(&hook_scheduler);
                Box::pin(async move {
                    // Exactly in the window between the queue check and the
                    // executor's RunStarted write.
                    journal
                        .append_if_no_terminal(RunEventDraft::new(
                            run_id.clone(),
                            run_id.clone(),
                            None,
                            RunEventKind::RunCancelled {
                                reason: "cancelled by caller".to_string(),
                            },
                        ))
                        .await
                        .unwrap();
                    scheduler.cancel(&run_id).await.unwrap();
                })
            },
        ));

        let run_id = service.submit("go".to_string()).await.unwrap();
        let _ = service.process_one().await;

        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the tool must not run after the cancellation won"
        );
        let events = service.events(&run_id).await.unwrap();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunStarted { .. })),
            "the agent must not write a start event after cancellation"
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })));
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(
                    event.event,
                    RunEventKind::RunCancelled { .. }
                        | RunEventKind::RunFinished { .. }
                        | RunEventKind::RunFailed { .. }
                ))
                .count(),
            1
        );
        assert_eq!(
            scheduler.status(&run_id).await.unwrap(),
            Some(RunRequestStatus::Cancelled)
        );
    }

    #[tokio::test]
    async fn agent_runner_rejects_a_different_journal_store() {
        let runtime_journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let other_journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let factory_journal = Arc::clone(&other_journal);
        let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(Arc::new(FinishAgent), vec![])
                    .with_durable_journal(Arc::clone(&factory_journal))
                    .with_durable_run_id(run_id),
            ))
        });
        let service = RunService::new(
            Arc::clone(&runtime_journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(AgentExecutorRunner::new(
                Arc::clone(&runtime_journal),
                factory,
            )),
        );

        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&run_id).await.unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunFailed { .. })),
            "a mismatched journal must fail the run"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunStarted { .. })),
            "the executor must not start in a different journal"
        );
    }

    #[tokio::test]
    async fn agent_executor_runner_builds_with_the_run_id() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let factory_journal = Arc::clone(&journal);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_factory = Arc::clone(&seen);
        let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
            seen_factory
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(run_id.to_string());
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(Arc::new(FinishAgent), vec![])
                    .with_durable_journal(Arc::clone(&factory_journal))
                    .with_durable_run_id(run_id),
            ))
        });
        let runner_journal = Arc::clone(&journal);
        let service = RunService::new(
            journal,
            Arc::new(InProcessScheduler::new()),
            Arc::new(AgentExecutorRunner::new(runner_journal, factory)),
        );
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.process_one().await.unwrap();

        assert_eq!(
            seen.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_slice(),
            std::slice::from_ref(&run_id)
        );
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFinished { output, .. } if output == "hello"
        ));
    }

    struct EchoRunner;

    #[async_trait]
    impl RunRunner for EchoRunner {
        async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
            Ok(format!("echo:{input}"))
        }
    }

    fn service() -> RunService {
        RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
    }

    #[tokio::test]
    async fn persisted_pause_intent_is_honored_after_restart() {
        struct CountingRunner(Arc<AtomicUsize>);
        #[async_trait]
        impl RunRunner for CountingRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok("done".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "paused-intent")
            .append(RunEventKind::RunStarted {
                input: "resume me".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        RunHandle::new(Arc::clone(&journal), "paused-intent")
            .append_custom(
                "pause_requested",
                json!({"reason": "pause requested by caller"}),
            )
            .await
            .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let service = RunService::new(
            journal,
            Arc::new(InProcessScheduler::new()),
            Arc::new(CountingRunner(Arc::clone(&calls))),
        );
        service
            .submit_with_id("paused-intent".to_string(), "resume me".to_string())
            .await
            .unwrap();
        assert!(service.process_one().await.unwrap().is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(service
            .events("paused-intent")
            .await
            .unwrap()
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunPaused { .. })));

        service.resume("paused-intent").await.unwrap();
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("paused-intent")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn pause_queued_run_then_resume_completes_without_running_while_paused() {
        let service = service();
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.pause(&run_id).await.unwrap();
        assert!(
            service.process_one().await.unwrap().is_none(),
            "a paused queued run must not be claimed"
        );
        let progress = service.progress(&run_id).await.unwrap().unwrap();
        assert_eq!(progress.phase, crate::progress::TaskPhase::Paused);
        assert_eq!(progress.queue_status.as_deref(), Some("paused"));
        // Pausing twice is idempotent.
        service.pause(&run_id).await.unwrap();
        service.resume(&run_id).await.unwrap();
        let processed = service.process_one().await.unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn recover_unfinished_keeps_queue_paused_owned_runs_paused() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let alice = Principal::new("tenant-a", "alice");
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .with_multi_tenant(true);
        service
            .submit_with_id_as(&alice, "paused-owned".to_string(), "task".to_string())
            .await
            .unwrap();
        service
            .pause_as("paused-owned", Some(&alice))
            .await
            .unwrap();
        assert_eq!(
            scheduler.status("paused-owned").await.unwrap(),
            Some(RunRequestStatus::Paused)
        );
        // Simulate a restart with a fresh service over the same journal/queue.
        let restarted = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .with_multi_tenant(true);
        assert_eq!(restarted.recover_unfinished().await.unwrap(), 0);
        assert_eq!(
            scheduler.status("paused-owned").await.unwrap(),
            Some(RunRequestStatus::Paused),
            "recovery must not turn a paused queue entry back into Queued"
        );
        assert!(restarted.process_one().await.unwrap().is_none());
        let progress = restarted
            .progress_as("paused-owned", Some(&alice))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(progress.phase, crate::progress::TaskPhase::Paused);
    }

    #[tokio::test]
    async fn trace_http_routes_agree_with_json_text_and_html() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "<b>scope?</b> <script>x</script>"}),
            )
            .await
            .unwrap();
        let view = service.trace(&run_id).await.unwrap().expect("trace");
        assert_eq!(view.pending_actions.len(), 1);
        let action = view.pending_actions[0].clone();
        let app = crate::runs::router(Arc::clone(&service));

        let json_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/runs/{run_id}/trace"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(json_response.status(), StatusCode::OK);
        let json_bytes = json_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let parsed: TraceView = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed, view);

        let text_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/runs/{run_id}/trace.txt"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(text_response.status(), StatusCode::OK);
        let text = String::from_utf8(
            text_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains(&action.action_id));
        assert!(text.contains(&format!("expected_version={}", view.version)));

        let html_response = app
            .oneshot(
                Request::builder()
                    .uri(format!("/v1/runs/{run_id}/trace.html"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(html_response.status(), StatusCode::OK);
        let html = String::from_utf8(
            html_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(html.contains(&action.action_id));
        assert!(html.contains(&format!("value=\"{}\"", view.version)));
        assert!(html.contains("&lt;b&gt;scope?&lt;/b&gt;"));
        assert!(!html.contains("<script"));
    }

    #[tokio::test]
    async fn trace_action_route_updates_approval_and_operation_stores() {
        use crate::governance::{
            ApprovalSnapshot, ApprovalState, ApprovalStore, DynamicApprovals, MemoryApprovalStore,
        };
        use crate::operations::{
            MemoryRemoteOperationStore, RemoteOperationRecord, RemoteOperationState,
            RemoteOperationStore,
        };
        use crate::trace::TraceActionResult;
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let approval_store: Arc<dyn ApprovalStore> = Arc::new(MemoryApprovalStore::new());
        let operation_store: Arc<dyn RemoteOperationStore> =
            Arc::new(MemoryRemoteOperationStore::new());
        let service = Arc::new(
            service()
                .with_approval_store(Arc::clone(&approval_store))
                .with_operation_store(Arc::clone(&operation_store)),
        );
        let run_id = service.submit("hello".to_string()).await.unwrap();
        let now = epoch_ms();
        operation_store
            .create(RemoteOperationRecord {
                operation_id: "op-1".to_string(),
                tenant: "tenant-a".to_string(),
                service: "remote".to_string(),
                run_id: run_id.clone(),
                params_hash: "hash".to_string(),
                verification: Default::default(),
                handle: None,
                state: RemoteOperationState::Unknown,
                owner_id: Some("worker".to_string()),
                owner_fence: 1,
                revision: 0,
                observation: None,
                error: Some("unknown outcome".to_string()),
                first_attempt_at_ms: now,
                cancel_requested_at_ms: None,
                related_operation_id: None,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        let approvals = DynamicApprovals::new(Arc::clone(&approval_store));
        approvals
            .request(ApprovalSnapshot {
                approval_id: "ap-1".to_string(),
                tenant: "tenant-a".to_string(),
                subject: "alice".to_string(),
                run_id: Some(run_id.clone()),
                action: "publish".to_string(),
                params_hash: "hash".to_string(),
                resource_id: "report".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "op-1".to_string(),
                expires_at_ms: now + 60_000,
                state: ApprovalState::Pending,
                verdict: None,
                decided_by: None,
                consumed_by_operation_id: None,
                created_at_ms: 0,
                updated_at_ms: 0,
                revision: 0,
            })
            .await
            .unwrap();
        let trace = service.trace(&run_id).await.unwrap().expect("trace");
        assert_eq!(trace.pending_actions.len(), 2);
        let app = crate::runs::router(Arc::clone(&service));

        let approval_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(format!(
                        "action_id=approval%3Aap-1&expected_version={}&request_id=req-ap&value=approve",
                        trace.version
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(approval_response.status(), StatusCode::OK);
        let result: TraceActionResult = serde_json::from_slice(
            &approval_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        assert_eq!(result.status, TraceActionStatus::Accepted);
        assert_eq!(
            approval_store.load("ap-1").await.unwrap().unwrap().state,
            ApprovalState::Approved
        );

        let trace = service.trace(&run_id).await.unwrap().expect("trace");
        assert_eq!(trace.version, result.resulting_version);
        assert_eq!(trace.pending_actions.len(), 1);
        let operation_response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(format!(
                        "action_id=operation%3Aop-1&expected_version={}&request_id=req-op&value=cancelled",
                        trace.version
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(operation_response.status(), StatusCode::OK);
        assert_eq!(
            operation_store.load("op-1").await.unwrap().unwrap().state,
            RemoteOperationState::Cancelled
        );
        assert!(service
            .trace(&run_id)
            .await
            .unwrap()
            .unwrap()
            .pending_actions
            .is_empty());
    }

    #[tokio::test]
    async fn trace_action_route_dispatches_input_and_is_idempotent() {
        use crate::trace::TraceActionResult;
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "which scope?"}),
            )
            .await
            .unwrap();
        let before = service.trace(&run_id).await.unwrap().expect("trace");
        assert_eq!(before.pending_actions.len(), 1);
        let app = crate::runs::router(Arc::clone(&service));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-1&value=scope+B",
            before.version
        );
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let result: TraceActionResult = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(result.status, TraceActionStatus::Accepted);
        assert!(service
            .progress(&run_id)
            .await
            .unwrap()
            .unwrap()
            .open_question
            .is_none());

        let duplicate = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(duplicate.status(), StatusCode::OK);
        let bytes = duplicate.into_body().collect().await.unwrap().to_bytes();
        let duplicate: TraceActionResult = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(duplicate.status, TraceActionStatus::Duplicate);
        assert_eq!(
            service.trace(&run_id).await.unwrap().unwrap().version,
            result.resulting_version
        );

        // Simulate a new process: the in-memory action log is gone, but the
        // journal record still makes the request id idempotent.
        service.trace_actions.lock().await.remove(&run_id);
        let after_restart = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(after_restart.status(), StatusCode::OK);
        let bytes = after_restart
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let after_restart: TraceActionResult = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(after_restart.status, TraceActionStatus::Duplicate);
        assert_eq!(after_restart.resulting_version, result.resulting_version);

        // Reusing the same request_id with a different value is rejected even
        // after restart (the journal stores a value fingerprint, not the value).
        let mismatched = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(Body::from(body.replace("scope+B", "different+scope")))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mismatched.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn trace_actions_require_trusted_actor_matching_the_trace_owner() {
        use axum::body::Body;
        use axum::http::Request;
        use tower::ServiceExt;

        let owned_service = Arc::new(
            service()
                .with_trace_owner("alice")
                .with_trusted_actor_header("x-run-actor"),
        );
        let run_id = owned_service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(owned_service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let trace = owned_service.trace(&run_id).await.unwrap().unwrap();
        assert_eq!(trace.owner.as_deref(), Some("alice"));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-auth&value=scope+B",
            trace.version
        );
        let app = crate::runs::router(Arc::clone(&owned_service));
        let post = |actor: Option<&'static str>| {
            let app = app.clone();
            let uri = format!("/v1/runs/{run_id}/actions");
            let body = body.clone();
            async move {
                let mut builder = Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/x-www-form-urlencoded");
                if let Some(actor) = actor {
                    builder = builder.header("x-run-actor", actor);
                }
                app.oneshot(builder.body(Body::from(body)).unwrap())
                    .await
                    .unwrap()
                    .status()
            }
        };
        assert_eq!(post(None).await, StatusCode::FORBIDDEN);
        assert_eq!(post(Some("bob")).await, StatusCode::FORBIDDEN);
        assert_eq!(post(Some("alice")).await, StatusCode::OK);

        // Without a configured trusted header a client-supplied x-run-actor
        // header cannot satisfy an owned trace.
        let untrusted = Arc::new(service().with_trace_owner("alice"));
        let run_id = untrusted.submit("hello".to_string()).await.unwrap();
        RunHandle::new(untrusted.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let trace = untrusted.trace(&run_id).await.unwrap().unwrap();
        let app = crate::runs::router(untrusted);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(format!(
                        "action_id=answer%3Aq-1&expected_version={}&request_id=req-spoof&value=scope+B",
                        trace.version
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn concurrent_trace_actions_with_the_same_version_have_one_winner() {
        use axum::body::Body;
        use axum::http::Request;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let trace = service.trace(&run_id).await.unwrap().unwrap();
        let app = crate::runs::router(Arc::clone(&service));
        let request_for = |request_id: &'static str| {
            let app = app.clone();
            let uri = format!("/v1/runs/{run_id}/actions");
            let body = format!(
                "action_id=answer%3Aq-1&expected_version={}&request_id={request_id}&value=scope+B",
                trace.version
            );
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/x-www-form-urlencoded")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap()
                .status()
            }
        };
        let (first, second) = tokio::join!(
            request_for("req-concurrent-a"),
            request_for("req-concurrent-b")
        );
        assert!(first == StatusCode::OK || second == StatusCode::OK);
        assert!(first == StatusCode::CONFLICT || second == StatusCode::CONFLICT);
        let events = service.events(&run_id).await.unwrap();
        let input_events = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        let audit_events = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "trace_action_recorded")
            })
            .count();
        assert_eq!(input_events, 1);
        assert_eq!(audit_events, 1);
    }

    #[tokio::test]
    async fn trace_action_appends_one_audit_record_for_an_approval_decision() {
        use crate::governance::{
            ApprovalSnapshot, ApprovalState, ApprovalStore, DynamicApprovals, MemoryApprovalStore,
        };
        use crate::trace::TraceActionResult;
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let store: Arc<dyn ApprovalStore> = Arc::new(MemoryApprovalStore::new());
        let service = Arc::new(service().with_approval_store(Arc::clone(&store)));
        let run_id = service.submit("hello".to_string()).await.unwrap();
        let now = epoch_ms();
        DynamicApprovals::new(Arc::clone(&store))
            .request(ApprovalSnapshot {
                approval_id: "ap-one".to_string(),
                tenant: "tenant-a".to_string(),
                subject: "alice".to_string(),
                run_id: Some(run_id.clone()),
                action: "publish".to_string(),
                params_hash: "hash".to_string(),
                resource_id: "report".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "op-one".to_string(),
                expires_at_ms: now + 60_000,
                state: ApprovalState::Pending,
                verdict: None,
                decided_by: None,
                consumed_by_operation_id: None,
                created_at_ms: 0,
                updated_at_ms: 0,
                revision: 0,
            })
            .await
            .unwrap();
        let trace = service.trace(&run_id).await.unwrap().unwrap();
        let app = crate::runs::router(Arc::clone(&service));
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(Body::from(format!(
                        "action_id=approval%3Aap-one&expected_version={}&request_id=req-one&value=approve",
                        trace.version
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let result: TraceActionResult =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let events = service.events(&run_id).await.unwrap();
        let audit_events = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "trace_action_recorded")
            })
            .count();
        assert_eq!(audit_events, 1);
        assert_eq!(
            service.trace(&run_id).await.unwrap().unwrap().version,
            result.resulting_version
        );
    }

    #[tokio::test]
    async fn pause_failure_on_unsupported_runner_clears_the_durable_intent() {
        use tokio::sync::Notify;

        struct BlockingRunner {
            started: Arc<Notify>,
            release: Arc<Notify>,
        }
        #[async_trait]
        impl RunRunner for BlockingRunner {
            async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
                self.started.notify_one();
                self.release.notified().await;
                Ok(format!("echo:{input}"))
            }
        }
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let service = Arc::new(RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(BlockingRunner {
                started: Arc::clone(&started),
                release: Arc::clone(&release),
            }),
        ));
        let run_id = service.submit("hello".to_string()).await.unwrap();
        let worker = {
            let service = Arc::clone(&service);
            tokio::spawn(async move { service.process_one().await })
        };
        started.notified().await;
        let error = service.pause(&run_id).await.unwrap_err();
        assert!(error
            .to_string()
            .contains("does not support cooperative pause"));
        release.notify_one();
        worker.await.unwrap().unwrap();
        let events = service.events(&run_id).await.unwrap();
        assert!(events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::Custom { name, .. } if name == "pause_requested"
        )));
        assert!(events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::Custom { name, .. } if name == "pause_aborted"
        )));
        assert!(!events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunPaused { .. })));
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn late_retry_does_not_close_the_next_legacy_question() {
        let service = service();
        let id = service.submit("job".into()).await.unwrap();
        let handle = RunHandle::new(service.journal(), &id);
        handle
            .append_custom(
                "task_input_required",
                json!({"request_id":"q1","question":"first"}),
            )
            .await
            .unwrap();
        let first = service.submit_input(&id, Some("q1"), "A").await.unwrap();
        handle
            .append_custom("task_input_required", json!({"question":"second"}))
            .await
            .unwrap();
        let retry = service.submit_input(&id, Some("q1"), "A").await.unwrap();
        assert_eq!(first.seq, retry.seq);
        assert!(service
            .submit_input(&id, Some("q1"), "changed")
            .await
            .is_err());
        assert!(service
            .submit_input(&id, Some("unknown"), "A")
            .await
            .is_err());
        let second = service
            .progress(&id)
            .await
            .unwrap()
            .unwrap()
            .open_question
            .unwrap();
        assert_eq!(second.question, "second");
        service
            .submit_input(&id, Some(&second.request_id), "B")
            .await
            .unwrap();
        handle
            .append_custom("task_input_required", json!({"question":"third"}))
            .await
            .unwrap();
        assert!(service.submit_input(&id, None, "B").await.is_err());
        service
            .submit_input(&id, Some(&second.request_id), "B")
            .await
            .unwrap();
        let third = service
            .progress(&id)
            .await
            .unwrap()
            .unwrap()
            .open_question
            .unwrap();
        assert_ne!(second.request_id, third.request_id);
        service
            .submit_input(&id, Some(&third.request_id), "C")
            .await
            .unwrap();
        assert!(service
            .progress(&id)
            .await
            .unwrap()
            .unwrap()
            .open_question
            .is_none());
    }

    #[tokio::test]
    async fn input_requires_the_current_question_id_and_deduplicates_legacy_answers() {
        let service = service();
        let run_id = service.submit("task".to_string()).await.unwrap();
        let handle = RunHandle::new(service.journal(), &run_id);
        handle
            .append_custom("task_input_required", json!({"question": "scope?"}))
            .await
            .unwrap();
        let first = service.submit_input(&run_id, None, "A").await.unwrap();
        let retry = service.submit_input(&run_id, Some(" "), "A").await.unwrap();
        let named_retry = service
            .submit_input(&run_id, Some("retry"), "A")
            .await
            .unwrap();
        assert_eq!(first.seq, named_retry.seq);
        assert_eq!(first.seq, retry.seq);
        handle
            .append_custom(
                "task_input_required",
                json!({"request_id": "q2", "question": "publish?"}),
            )
            .await
            .unwrap();
        for id in [None, Some(" ")] {
            assert!(matches!(
                service.submit_input(&run_id, id, "late").await,
                Err(RunError::Configuration(_))
            ));
        }
        handle
            .append_custom(
                "task_input_provided",
                json!({"request_id": "", "value": "late"}),
            )
            .await
            .unwrap();
        let progress = service.progress(&run_id).await.unwrap().unwrap();
        assert_eq!(progress.open_question.unwrap().request_id, "q2");
        service
            .submit_input(&run_id, Some("q2"), "yes")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn input_report_and_trace_round_trip_through_the_service() {
        use crate::evidence::{EvidenceCheck, EvidenceReport, ExecutionState};

        let service = service();
        let run_id = service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "which scope?"}),
            )
            .await
            .unwrap();
        let waiting = service.progress(&run_id).await.unwrap().unwrap();
        assert_eq!(waiting.phase, crate::progress::TaskPhase::WaitingInput);
        let first_input = service
            .submit_input(&run_id, Some("q-1"), "scope B")
            .await
            .unwrap();
        let duplicate_input = service
            .submit_input(&run_id, Some("q-1"), "scope B")
            .await
            .unwrap();
        assert_eq!(duplicate_input.seq, first_input.seq);
        let answered = service.progress(&run_id).await.unwrap().unwrap();
        assert!(answered.open_question.is_none());

        let report = EvidenceReport::assemble(
            &run_id,
            "v2",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "v2")],
        );
        service.save_evidence_report(&report).await.unwrap();
        assert_eq!(
            service.evidence_report(&run_id).await.unwrap(),
            Some(report)
        );

        service.process_one().await.unwrap();
        assert!(matches!(
            service.submit_input(&run_id, None, "late").await,
            Err(RunError::Configuration(_))
        ));
        let trace = service.trace(&run_id).await.unwrap().expect("trace");
        assert_eq!(trace.run_id, run_id);
        assert!(trace
            .entries
            .iter()
            .any(|entry| entry.kind == crate::trace::TraceEntryKind::Finish));
    }

    #[tokio::test]
    async fn submit_handoff_prepends_context_but_records_the_original_goal() {
        let service = service();
        let handoff = HandoffRecord {
            schema_version: crate::progress::HANDOFF_SCHEMA_VERSION,
            run_id: "old-run".to_string(),
            version: 2,
            goal: Some("old goal".to_string()),
            completed: vec!["check[c1] -> ok".to_string()],
            pending: vec!["publish[c2]".to_string()],
            open_questions: vec!["which scope?".to_string()],
            constraints: vec!["must stay offline".to_string()],
            artifacts: Vec::new(),
            source_last_seq: Some(3),
            source_event_count: 4,
            created_at_ms: 1,
        };
        let run_id = service
            .submit_handoff("continue the task".to_string(), &handoff, 4096)
            .await
            .unwrap();
        let processed = service.process_one().await.unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
        let events = service.events(&run_id).await.unwrap();
        let recorded_input = events.iter().find_map(|event| match &event.event {
            RunEventKind::RunStarted { input, .. } => Some(input.clone()),
            _ => None,
        });
        assert_eq!(recorded_input.as_deref(), Some("continue the task"));
        let output = events.iter().rev().find_map(|event| match &event.event {
            RunEventKind::RunFinished { output, .. } => Some(output.clone()),
            _ => None,
        });
        let output = output.unwrap();
        assert!(output.contains("<handoff_context>"), "{output}");
        assert!(output.contains("must stay offline"), "{output}");
        assert!(output.contains("continue the task"), "{output}");
        let progress = service.progress(&run_id).await.unwrap().unwrap();
        assert_eq!(progress.input.as_deref(), Some("continue the task"));
    }

    #[tokio::test]
    async fn submitted_run_is_journaled_and_completed() {
        let service = service();
        let run_id = service.submit("hello".to_string()).await.unwrap();
        assert_eq!(
            service.events(&run_id).await.unwrap().len(),
            0,
            "nothing is recorded before a worker claims the run"
        );

        let processed = service.process_one().await.unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            events.first().unwrap().event,
            RunEventKind::RunClaimed { .. }
        ));
        assert!(events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunStarted { .. })));
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFinished { output, .. } if output == "echo:hello"
        ));
        let inspected = service.inspect(&run_id).await.unwrap().unwrap();
        assert_eq!(inspected["status"], "succeeded");
        assert_eq!(inspected["output"], "echo:hello");
    }

    #[tokio::test]
    async fn http_routes_submit_inspect_and_list_events() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let app = router(Arc::clone(&service));

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"input":"hello"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let submitted: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let run_id = submitted["run_id"].as_str().unwrap().to_string();

        service.process_one().await.unwrap();

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let inspected: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(inspected["status"], "succeeded");
        assert_eq!(inspected["output"], "echo:hello");

        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}/events"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let events: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            events.as_array().unwrap().len() >= 3,
            "claim, start and terminal events must be present"
        );
    }

    #[tokio::test]
    async fn worker_heartbeats_its_lease() {
        struct GatedRunner {
            started: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait]
        impl RunRunner for GatedRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.started.notify_one();
                self.release.notified().await;
                Ok("slow".to_string())
            }
        }

        let scheduler = Arc::new(InProcessScheduler::new());
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let lease = Duration::from_millis(60);
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                scheduler.clone(),
                Arc::new(GatedRunner {
                    started: Arc::clone(&started),
                    release: Arc::clone(&release),
                }),
            )
            .with_lease(lease),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        let processing = tokio::spawn({
            let service = Arc::clone(&service);
            async move { service.process_one().await }
        });
        started.notified().await;
        // The runner is held open by the gate; wait well past the original
        // lease so only heartbeats keep the claim alive.
        tokio::time::sleep(lease * 3).await;
        assert!(
            scheduler
                .claim("other-worker", lease)
                .await
                .unwrap()
                .is_none(),
            "the lease must stay alive while the runner is executing"
        );
        release.notify_one();
        let processed = processing.await.unwrap().unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
    }

    #[tokio::test]
    async fn worker_requeues_unfinished_runs() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "crashed-run")
            .append(RunEventKind::RunStarted {
                input: "resume me".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();

        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("crashed-run")
        );
        let events = service.events("crashed-run").await.unwrap();
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn a_finished_run_is_not_executed_again() {
        struct CountingRunner(Arc<std::sync::atomic::AtomicUsize>);
        #[async_trait]
        impl RunRunner for CountingRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok("should not run".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "done-run");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunFinished {
                output: "previous".to_string(),
                tool_calls: 0,
                tokens: None,
            })
            .await
            .unwrap();

        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("done-run", "x"))
            .await
            .unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler),
            Arc::new(CountingRunner(Arc::clone(&calls))),
        );

        assert!(service.process_one().await.unwrap().is_none());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(
            scheduler.status("done-run").await.unwrap(),
            Some(RunRequestStatus::Completed)
        );
    }

    #[tokio::test]
    async fn a_panicking_runner_does_not_kill_the_worker_loop() {
        struct PanicOnce {
            calls: Arc<std::sync::atomic::AtomicUsize>,
            ran_after_panic: Arc<std::sync::atomic::AtomicBool>,
        }
        #[async_trait]
        impl RunRunner for PanicOnce {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    panic!("runner exploded");
                }
                self.ran_after_panic
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                Ok("second".to_string())
            }
        }

        let ran_after_panic = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let service = Arc::new(RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(PanicOnce {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                ran_after_panic: Arc::clone(&ran_after_panic),
            }),
        ));
        // Queue order is not submission order, so enqueue several and let the
        // runner itself record that a call happened after the panic.
        for input in ["one", "two", "three"] {
            service.submit(input.to_string()).await.unwrap();
        }
        let worker = Arc::clone(&service).spawn_worker();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !ran_after_panic.load(std::sync::atomic::Ordering::SeqCst) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the worker did not survive the panic"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        worker.abort();
    }

    #[tokio::test]
    async fn cancelling_a_queued_run_prevents_execution() {
        let scheduler = Arc::new(InProcessScheduler::new());
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.cancel(&run_id).await.unwrap();

        assert!(service.process_one().await.unwrap().is_none());
        // The cancellation is persisted even though RunStarted was never written,
        // so a racing first start cannot slip past it.
        let events = service.events(&run_id).await.unwrap();
        assert!(events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunCancelled { .. })));
        assert_eq!(
            scheduler.status(&run_id).await.unwrap(),
            Some(RunRequestStatus::Cancelled)
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn cancelling_a_running_run_stops_the_worker() {
        struct GatedRunner {
            started: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait]
        impl RunRunner for GatedRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.started.notify_one();
                self.release.notified().await;
                Ok("too late".to_string())
            }
        }

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(GatedRunner {
                    started: Arc::clone(&started),
                    release: Arc::clone(&release),
                }),
            )
            .with_lease(Duration::from_millis(60)),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        let worker = tokio::spawn({
            let service = Arc::clone(&service);
            async move { service.process_one().await }
        });
        // Cancel only after the runner has actually started executing.
        started.notified().await;
        service.cancel(&run_id).await.unwrap();

        let result = worker.await.unwrap();
        assert!(matches!(result, Err(RunError::Cancelled(_))));
    }

    #[cfg(feature = "artifacts")]
    #[tokio::test]
    async fn downloads_only_verified_artifacts_for_the_authorized_run() {
        use lc_tools::execution_env::{WorkspaceArtifact, WorkspaceArtifactStore};
        use sha2::{Digest, Sha256};
        use tower::ServiceExt;
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(WorkspaceArtifactStore::new(dir.path()).unwrap());
        let alice = Principal::new("shared-tenant", "alice");
        let bob = Principal::new("shared-tenant", "bob");
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_principal("alice", alice.clone())
            .with_principal("bob", bob.clone())
            .with_workspace_artifacts(store.clone()),
        );
        for (principal, id) in [(&alice, "one"), (&alice, "other"), (&bob, "foreign")] {
            service
                .submit_with_id_as(principal, id.into(), "inspect".into())
                .await
                .unwrap();
        }
        let bytes = b"verified artifact bytes";
        let item = store
            .publish_verified(
                &alice,
                "one",
                &WorkspaceArtifact {
                    environment_id: "workspace-1".into(),
                    path: "result.bin".into(),
                    workspace_version: format!("{:x}", Sha256::digest(b"manifest")),
                    digest: format!("{:x}", Sha256::digest(bytes)),
                },
                bytes,
            )
            .unwrap();
        for (actor, run, version, expected) in [
            ("alice", "one", item.id.as_str(), StatusCode::OK),
            ("alice", "other", item.id.as_str(), StatusCode::NOT_FOUND),
            ("bob", "one", item.id.as_str(), StatusCode::NOT_FOUND),
            ("bob", "foreign", item.id.as_str(), StatusCode::NOT_FOUND),
            ("alice", "one", "not-a-version", StatusCode::NOT_FOUND),
        ] {
            let response = router(service.clone())
                .oneshot(
                    axum::http::Request::builder()
                        .uri(format!("/v1/runs/{run}/artifacts/{version}"))
                        .header("authorization", format!("Bearer {actor}"))
                        .body(axum::body::Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
            if expected == StatusCode::OK {
                assert_eq!(response.headers()["cache-control"], "private, no-store");
                assert_eq!(response.headers()["content-disposition"], "attachment");
                assert_eq!(
                    axum::body::to_bytes(response.into_body(), 1024)
                        .await
                        .unwrap()
                        .as_ref(),
                    bytes
                );
            }
        }
    }

    #[tokio::test]
    async fn inbox_http_scopes_each_page_and_only_exports_metadata() {
        use tower::ServiceExt;
        let a = Principal::new("tenant-a", "alice");
        let b = Principal::new("tenant-b", "bob");
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_principal("alice-key", a.clone()),
        );
        for (owner, id) in [(&a, "a-first"), (&b, "foreign"), (&a, "a-last")] {
            service
                .submit_with_id_as(owner, id.into(), "sensitive contents".into())
                .await
                .unwrap();
        }
        let first = service
            .inbox_as(Some(&a), InboxFilter::All, None, 1)
            .await
            .unwrap();
        assert_eq!(first.entries.len(), 1);
        let cursor = first.next_cursor.unwrap();
        let response = router(service)
            .oneshot(
                axum::http::Request::builder()
                    .uri(format!(
                        "/v1/runs?limit=1&after_started_at_ms={}&after_run_id={}",
                        cursor.started_at_ms, cursor.run_id
                    ))
                    .header("authorization", "Bearer alice-key")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
            .await
            .unwrap();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["entries"].as_array().unwrap().len(), 1);
        assert!(payload["next_cursor"].is_null());
        let id = payload["entries"][0]["run_id"].as_str().unwrap();
        assert!(["a-first", "a-last"].contains(&id) && id != cursor.run_id);
        assert!(!String::from_utf8_lossy(&body).contains("sensitive contents"));
    }

    #[tokio::test]
    async fn sse_snapshot_recovers_from_a_cursor_ahead_of_the_journal() {
        use tower::ServiceExt;
        let service = Arc::new(RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        ));
        let id = service.submit("hello".into()).await.unwrap();
        service.process_one().await.unwrap();
        let result = router(service)
            .oneshot(
                axum::http::Request::builder()
                    .uri(format!(
                        "/v1/runs/{id}/events/stream?snapshot=true&after=9999"
                    ))
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(result.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(result.into_body(), 16 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(body.contains("event: run_snapshot") && body.contains("\"phase\":\"succeeded\""));
        assert!(!body.contains("event: run_event"));
    }

    #[tokio::test]
    async fn journal_ag_ui_projection_uses_retained_cursor_and_terminal_event() {
        use tower::ServiceExt;
        let service = Arc::new(RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        ));
        let id = service.submit("sensitive prompt".into()).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&id).await.unwrap();
        let started = events
            .iter()
            .find(|event| matches!(event.event, RunEventKind::RunStarted { .. }))
            .unwrap()
            .seq;
        let res = router(service.clone())
            .oneshot(
                axum::http::Request::builder()
                    .uri(format!(
                        "/v1/runs/{id}/events/stream?format=ag_ui&after={started}"
                    ))
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(res.into_body(), 16 * 1024)
            .await
            .unwrap();
        let output = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(output.contains("RUN_FINISHED"));
        assert!(!output.contains("RUN_STARTED"));
        let report = service
            .export_diagnostics_as(&id, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(report.schema_version, 1);
        assert_eq!(report.phase, crate::progress::TaskPhase::Succeeded);
        let comparison = report.compare(&report).unwrap();
        assert_eq!(
            comparison.baseline_elapsed_ms,
            comparison.candidate_elapsed_ms
        );
        assert!(comparison.baseline_elapsed_ms.is_some());
        assert!(!serde_json::to_string(&report)
            .unwrap()
            .contains("sensitive prompt"));
    }

    #[tokio::test]
    async fn sse_events_stream_resumes_after_the_last_event_id() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        let app = router(Arc::clone(&service));

        let started_seq = service
            .events(&run_id)
            .await
            .unwrap()
            .iter()
            .find(|event| matches!(event.event, RunEventKind::RunStarted { .. }))
            .unwrap()
            .seq;
        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}/events/stream"))
                    .header("last-event-id", started_seq.to_string())
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("run_event"), "sse body: {text:?}");
        assert!(text.contains("run_finished"));
        assert!(
            !text.contains("run_started"),
            "events at or before Last-Event-ID must be skipped"
        );
    }

    #[tokio::test]
    async fn sse_without_cursor_includes_the_first_event() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        let app = router(Arc::clone(&service));

        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}/events/stream"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8_lossy(&body);
        assert!(
            text.contains("run_started"),
            "the first event (seq 0) must be delivered without a cursor: {text:?}"
        );
        assert!(text.contains("run_finished"));
    }

    #[test]
    fn batch_aborted_resume_maps_to_paused() {
        let error = lc_agents::AgentError::BatchAborted {
            cause: Box::new(lc_agents::AgentError::Resume("unknown".to_string())),
            partial: Vec::new(),
        };
        assert!(matches!(
            agent_error_outcome(error),
            RunOutcome::Paused { .. }
        ));
    }

    #[tokio::test]
    async fn paused_outcome_pauses_the_queue_and_can_resume() {
        struct PauseThenSucceed {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        #[async_trait]
        impl RunRunner for PauseThenSucceed {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                Ok("unused".to_string())
            }

            async fn run_outcome(&self, _run_id: &str, _input: &str) -> Result<RunOutcome, String> {
                if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    Ok(RunOutcome::Paused {
                        reason: "waiting for operator".to_string(),
                    })
                } else {
                    Ok(RunOutcome::Succeeded {
                        output: "resumed".to_string(),
                    })
                }
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler = Arc::new(InProcessScheduler::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(PauseThenSucceed {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        service.process_one().await.unwrap();

        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunPaused { .. }
        ));
        assert_eq!(
            scheduler.status(&run_id).await.unwrap(),
            Some(RunRequestStatus::Paused)
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 0);
        assert!(service.process_one().await.unwrap().is_none());

        service.resume(&run_id).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&run_id).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event.event, RunEventKind::RunFinished { .. }))
                .count(),
            1
        );
        assert_eq!(
            scheduler.status(&run_id).await.unwrap(),
            Some(RunRequestStatus::Completed)
        );
    }

    #[tokio::test]
    async fn runtime_policy_redacts_and_marks_recovery_incomplete() {
        use lc_agents::durable::{RedactionField, Redactor};

        struct SecretRedactor;
        impl Redactor for SecretRedactor {
            fn redact(&self, _field: RedactionField, value: &str) -> String {
                value.replace("secret", "[REDACTED]")
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_policy(lc_agents::durable::DurablePolicy {
            redactor: Some(Arc::new(SecretRedactor)),
            ..Default::default()
        });
        let run_id = service.submit("secret input".to_string()).await.unwrap();
        service.process_one().await.unwrap();

        let events = service.events(&run_id).await.unwrap();
        let started = events
            .iter()
            .find_map(|event| match &event.event {
                RunEventKind::RunStarted { input, .. } => Some(input.clone()),
                _ => None,
            })
            .expect("run started");
        assert_eq!(started, "[REDACTED] input");
        assert!(events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RecoveryDataIncomplete { .. })));
        let readiness = RunHandle::new(journal, &run_id)
            .recovery_readiness()
            .await
            .unwrap();
        assert!(!readiness.complete);
    }

    #[tokio::test]
    async fn recover_skips_incomplete_journals() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "incomplete");
        handle
            .append(RunEventKind::RunStarted {
                input: "secret".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RecoveryDataIncomplete {
                reason: "redacted".to_string(),
            })
            .await
            .unwrap();

        let service = RunService::new(
            journal,
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn a_journal_paused_run_is_not_executed_again() {
        struct CountingRunner(Arc<std::sync::atomic::AtomicUsize>);
        #[async_trait]
        impl RunRunner for CountingRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok("should not run".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "paused");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            })
            .await
            .unwrap();

        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("paused", "x"))
            .await
            .unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(CountingRunner(Arc::clone(&calls))),
        );

        assert!(service.process_one().await.unwrap().is_none());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(
            scheduler.status("paused").await.unwrap(),
            Some(RunRequestStatus::Paused)
        );
    }

    #[tokio::test]
    async fn agent_runner_fresh_redacted_input_is_not_treated_as_recovery() {
        use lc_agents::durable::{DurablePolicy, RedactionField, Redactor};

        struct SecretRedactor;
        impl Redactor for SecretRedactor {
            fn redact(&self, _field: RedactionField, value: &str) -> String {
                value.replace("secret", "[REDACTED]")
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let policy = DurablePolicy {
            redactor: Some(Arc::new(SecretRedactor)),
            ..Default::default()
        };
        let factory_journal = Arc::clone(&journal);
        let factory_policy = policy.clone();
        let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(Arc::new(FinishAgent), vec![])
                    .with_durable_journal(Arc::clone(&factory_journal))
                    .with_durable_run_id(run_id)
                    .with_durable_policy(factory_policy.clone()),
            ))
        });
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(AgentExecutorRunner::new(Arc::clone(&journal), factory)),
        )
        .with_policy(policy);

        let run_id = service.submit("secret input".to_string()).await.unwrap();
        service.process_one().await.unwrap();

        let events = service.events(&run_id).await.unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })),
            "a fresh run must execute even when its persisted input was redacted"
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunPaused { .. })));
    }

    #[tokio::test]
    async fn resume_marker_survives_a_crash_before_the_queue_update() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "crashed-resume");
        for event in [
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            },
            RunEventKind::RunResumed {
                reason: "resumed by caller".to_string(),
            },
        ] {
            handle.append(event).await.unwrap();
        }

        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("crashed-resume", "x"))
            .await
            .unwrap();
        let claimed = scheduler
            .claim("dead-worker", Duration::from_millis(500))
            .await
            .unwrap()
            .unwrap();
        scheduler
            .pause_owned("crashed-resume", "dead-worker", claimed.fence)
            .await
            .unwrap();

        let service = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );
        // The queue is still Paused, but the journal says the run was resumed.
        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            scheduler.status("crashed-resume").await.unwrap(),
            Some(RunRequestStatus::Queued)
        );
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("crashed-resume")
        );
        let events = service.events("crashed-resume").await.unwrap();
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn try_new_rejects_a_runner_with_another_journal() {
        let service_journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let runner_journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let factory: AgentExecutorFactory = Arc::new(|run_id: &str| {
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(Arc::new(FinishAgent), vec![])
                    .with_durable_run_id(run_id),
            ))
        });
        let result = RunService::try_new(
            Arc::clone(&service_journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(AgentExecutorRunner::new(runner_journal, factory)),
        );
        assert!(matches!(result, Err(RunError::Configuration(_))));
    }

    #[tokio::test]
    async fn cancel_of_an_unknown_run_is_not_found() {
        let service = service();
        let result = service.cancel("does-not-exist").await;
        assert!(matches!(result, Err(RunError::NotFound(_))));
        assert!(matches!(
            service.events("does-not-exist").await,
            Err(RunError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn resuming_a_queued_run_does_not_write_a_marker() {
        let service = service();
        service
            .submit_with_id("queued".to_string(), "x".to_string())
            .await
            .unwrap();
        assert!(service.resume("queued").await.is_err());
        assert!(service.events("queued").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn duplicate_run_ids_are_rejected() {
        let service = service();
        service
            .submit_with_id("dup".to_string(), "first".to_string())
            .await
            .unwrap();
        let result = service
            .submit_with_id("dup".to_string(), "second".to_string())
            .await;
        assert!(matches!(result, Err(RunError::Duplicate(_))));
    }

    #[tokio::test]
    async fn sse_completes_when_annotations_follow_the_terminal() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let run_id = service.submit("hello".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        RunHandle::new(service.journal(), run_id.clone())
            .append(RunEventKind::Custom {
                name: "after-terminal".to_string(),
                payload: serde_json::json!({}),
            })
            .await
            .unwrap();

        let app = router(Arc::clone(&service));
        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}/events/stream"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = tokio::time::timeout(Duration::from_secs(5), response.into_body().collect())
            .await
            .expect("the stream must close after the terminal event")
            .unwrap()
            .to_bytes();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("run_finished"), "sse body: {text:?}");
    }

    #[tokio::test]
    async fn a_claim_only_journal_recovers_from_the_queue_input() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "claim-only")
            .append(RunEventKind::RunClaimed {
                worker: "dead".to_string(),
                fence: 1,
                expires_at_ms: u64::MAX,
            })
            .await
            .unwrap();
        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("claim-only", "task").with_fence(1))
            .await
            .unwrap();
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );

        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("claim-only")
        );
        let events = service.events("claim-only").await.unwrap();
        assert!(events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::RunStarted { input, .. } if input == "task"
        )));
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFinished { output, .. } if output == "echo:task"
        ));
    }

    #[tokio::test]
    async fn recovery_continues_the_journal_fence_after_a_queue_restart() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "fence-seed")
            .append(RunEventKind::RunClaimed {
                worker: "dead".to_string(),
                fence: 5,
                expires_at_ms: u64::MAX,
            })
            .await
            .unwrap();
        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("fence-seed", "task"))
            .await
            .unwrap();
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );

        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("fence-seed")
        );
        let events = service.events("fence-seed").await.unwrap();
        let claims: Vec<u64> = events
            .iter()
            .filter_map(|event| match event.event {
                RunEventKind::RunClaimed { fence, .. } => Some(fence),
                _ => None,
            })
            .collect();
        assert_eq!(claims.first(), Some(&5));
        assert_eq!(claims.last(), Some(&6));
        assert!(claims.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn concurrent_duplicate_submissions_have_one_winner() {
        let service = service();
        let (left, right) = tokio::join!(
            service.submit_with_id("race".to_string(), "left".to_string()),
            service.submit_with_id("race".to_string(), "right".to_string())
        );
        let winners = [left.is_ok(), right.is_ok()]
            .into_iter()
            .filter(|won| *won)
            .count();
        assert_eq!(winners, 1);
    }

    #[tokio::test]
    async fn resume_marker_is_written_before_the_queue_becomes_claimable() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "resume-race");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            })
            .await
            .unwrap();

        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("resume-race", "x"))
            .await
            .unwrap();
        let claimed = scheduler
            .claim("dead", Duration::from_millis(500))
            .await
            .unwrap()
            .unwrap();
        scheduler
            .pause_owned("resume-race", "dead", claimed.fence)
            .await
            .unwrap();

        let hook_journal = Arc::clone(&journal);
        let hook_scheduler = Arc::clone(&scheduler);
        let service = RunService::new(
        Arc::clone(&journal),
        Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
        Arc::new(EchoRunner),
    )
    .with_before_resume_hook(Arc::new(
        move |run_id: String| -> std::pin::Pin<
            Box<dyn std::future::Future<Output = ()> + Send>,
        > {
            let journal = Arc::clone(&hook_journal);
            let scheduler = Arc::clone(&hook_scheduler);
            Box::pin(async move {
                let events = journal.events(&run_id).await.unwrap();
                assert!(matches!(
                    events.last().unwrap().event,
                    RunEventKind::RunResumed { .. }
                ));
                assert_eq!(
                    scheduler.status(&run_id).await.unwrap(),
                    Some(RunRequestStatus::Paused)
                );
            })
        },
    ));

        service.resume("resume-race").await.unwrap();
        assert_eq!(
            scheduler.status("resume-race").await.unwrap(),
            Some(RunRequestStatus::Queued)
        );
    }

    #[tokio::test]
    async fn a_fenced_terminal_rejection_does_not_complete_the_queue() {
        struct NoTerminalJournal {
            inner: Arc<dyn RunJournal>,
        }

        #[async_trait]
        impl RunJournal for NoTerminalJournal {
            fn store_id(&self) -> String {
                self.inner.store_id()
            }

            async fn append(
                &self,
                draft: RunEventDraft,
            ) -> Result<RunEvent, lc_agents::durable::JournalError> {
                self.inner.append(draft).await
            }

            async fn append_if_no_terminal(
                &self,
                _draft: RunEventDraft,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                Ok(None)
            }

            async fn append_fenced(
                &self,
                _draft: RunEventDraft,
                _fence: u64,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                Ok(None)
            }

            async fn append_claim(
                &self,
                draft: RunEventDraft,
                fence: u64,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                self.inner.append_claim(draft, fence).await
            }

            async fn events(
                &self,
                run_id: &str,
            ) -> Result<Vec<RunEvent>, lc_agents::durable::JournalError> {
                self.inner.events(run_id).await
            }

            async fn list_runs(
                &self,
            ) -> Result<Vec<lc_agents::durable::RunSummary>, lc_agents::durable::JournalError>
            {
                self.inner.list_runs().await
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(NoTerminalJournal {
            inner: Arc::new(MemoryRunJournal::new()),
        });
        let scheduler = Arc::new(InProcessScheduler::new());
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();

        assert!(service.process_one().await.is_err());
        assert!(
            !matches!(
                scheduler.status(&run_id).await.unwrap(),
                Some(RunRequestStatus::Completed)
            ),
            "the queue must not complete without a journal terminal"
        );
        let events = service.events(&run_id).await.unwrap();
        assert!(!events.iter().any(|event| matches!(
            event.event,
            RunEventKind::RunFinished { .. }
                | RunEventKind::RunFailed { .. }
                | RunEventKind::RunCancelled { .. }
        )));
    }

    #[tokio::test]
    async fn recover_skips_a_paused_run_with_a_later_claim() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "paused-renewal");
        for event in [
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            },
            RunEventKind::RunClaimed {
                worker: "worker".to_string(),
                fence: 1,
                expires_at_ms: u64::MAX,
            },
        ] {
            handle.append(event).await.unwrap();
        }
        let service = RunService::new(
            journal,
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn a_missing_agent_pause_event_does_not_pause_the_queue() {
        struct ResumeAgent;
        #[async_trait]
        impl BaseAgent for ResumeAgent {
            async fn plan(
                &self,
                _steps: &[AgentStep],
                _inputs: &HashMap<String, String>,
                _config: Option<&lc_core::runnables::RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                Err(AgentError::Resume("waiting for operator".to_string()))
            }
        }

        struct DropPausedJournal {
            inner: Arc<dyn RunJournal>,
        }

        #[async_trait]
        impl RunJournal for DropPausedJournal {
            fn store_id(&self) -> String {
                self.inner.store_id()
            }

            async fn append(
                &self,
                draft: RunEventDraft,
            ) -> Result<RunEvent, lc_agents::durable::JournalError> {
                self.inner.append(draft).await
            }

            async fn append_if_no_terminal(
                &self,
                draft: RunEventDraft,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                self.inner.append_if_no_terminal(draft).await
            }

            async fn append_fenced(
                &self,
                draft: RunEventDraft,
                fence: u64,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                if matches!(draft.event, RunEventKind::RunPaused { .. }) {
                    Ok(None)
                } else {
                    self.inner.append_fenced(draft, fence).await
                }
            }

            async fn append_claim(
                &self,
                draft: RunEventDraft,
                fence: u64,
            ) -> Result<Option<RunEvent>, lc_agents::durable::JournalError> {
                self.inner.append_claim(draft, fence).await
            }

            async fn events(
                &self,
                run_id: &str,
            ) -> Result<Vec<RunEvent>, lc_agents::durable::JournalError> {
                self.inner.events(run_id).await
            }

            async fn list_runs(
                &self,
            ) -> Result<Vec<lc_agents::durable::RunSummary>, lc_agents::durable::JournalError>
            {
                self.inner.list_runs().await
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(DropPausedJournal {
            inner: Arc::new(MemoryRunJournal::new()),
        });
        let factory_journal = Arc::clone(&journal);
        let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
            Ok(Arc::new(
                lc_agents::AgentExecutor::new(Arc::new(ResumeAgent), vec![])
                    .with_durable_journal(Arc::clone(&factory_journal))
                    .with_durable_run_id(run_id),
            ))
        });
        let scheduler = Arc::new(InProcessScheduler::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(AgentExecutorRunner::new(Arc::clone(&journal), factory)),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();

        assert!(service.process_one().await.is_err());
        assert!(
            !matches!(
                scheduler.status(&run_id).await.unwrap(),
                Some(RunRequestStatus::Paused)
            ),
            "the queue must not pause without a RunPaused journal event"
        );
        let events = service.events(&run_id).await.unwrap();
        assert!(!events
            .iter()
            .any(|event| matches!(event.event, RunEventKind::RunPaused { .. })));
    }

    #[tokio::test]
    async fn an_expired_lease_on_a_paused_run_is_repaused_not_executed() {
        struct CountingRunner(Arc<AtomicUsize>);
        #[async_trait]
        impl RunRunner for CountingRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok("must not run".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "paused-leased");
        for event in [
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            },
            RunEventKind::RunClaimed {
                worker: "dead".to_string(),
                fence: 1,
                expires_at_ms: u64::MAX,
            },
        ] {
            handle.append(event).await.unwrap();
        }

        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("paused-leased", "x"))
            .await
            .unwrap();
        let expired = scheduler
            .claim("dead", Duration::from_millis(10))
            .await
            .unwrap()
            .unwrap();
        assert!(expired.expires_at_ms > 0);
        // Wait until the real-time lease deadline has passed (polling with a
        // generous deadline instead of assuming a fixed sleep is enough).
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_millis() as u64)
                .unwrap_or(0);
            if now_ms >= expired.expires_at_ms {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "leased run did not expire before deadline"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(CountingRunner(Arc::clone(&calls))),
        );
        assert!(service.process_one().await.unwrap().is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            scheduler.status("paused-leased").await.unwrap(),
            Some(RunRequestStatus::Paused)
        );
    }

    #[tokio::test]
    async fn a_failed_queue_update_keeps_the_resume_intent_for_recovery() {
        struct FailingResume(Arc<InProcessScheduler>);

        #[async_trait]
        impl RunScheduler for FailingResume {
            async fn enqueue(
                &self,
                request: RunRequest,
            ) -> Result<(), lc_agents::durable::SchedulerError> {
                self.0.enqueue(request).await
            }

            async fn enqueue_if_absent(
                &self,
                request: RunRequest,
            ) -> Result<bool, lc_agents::durable::SchedulerError> {
                self.0.enqueue_if_absent(request).await
            }

            async fn claim(
                &self,
                worker: &str,
                lease: Duration,
            ) -> Result<Option<RunRequest>, lc_agents::durable::SchedulerError> {
                self.0.claim(worker, lease).await
            }

            async fn heartbeat(
                &self,
                run_id: &str,
                worker: &str,
                fence: u64,
                lease: Duration,
            ) -> Result<Option<u64>, lc_agents::durable::SchedulerError> {
                self.0.heartbeat(run_id, worker, fence, lease).await
            }

            async fn complete(
                &self,
                run_id: &str,
            ) -> Result<(), lc_agents::durable::SchedulerError> {
                self.0.complete(run_id).await
            }

            async fn complete_owned(
                &self,
                run_id: &str,
                worker: &str,
                fence: u64,
            ) -> Result<(), lc_agents::durable::SchedulerError> {
                self.0.complete_owned(run_id, worker, fence).await
            }

            async fn pause_owned(
                &self,
                run_id: &str,
                worker: &str,
                fence: u64,
            ) -> Result<(), lc_agents::durable::SchedulerError> {
                self.0.pause_owned(run_id, worker, fence).await
            }

            async fn resume(
                &self,
                _run_id: &str,
            ) -> Result<(), lc_agents::durable::SchedulerError> {
                Err(lc_agents::durable::SchedulerError::Backend(
                    "simulated queue failure".to_string(),
                ))
            }

            async fn cancel(&self, run_id: &str) -> Result<(), lc_agents::durable::SchedulerError> {
                self.0.cancel(run_id).await
            }

            async fn status(
                &self,
                run_id: &str,
            ) -> Result<Option<RunRequestStatus>, lc_agents::durable::SchedulerError> {
                self.0.status(run_id).await
            }

            async fn request(
                &self,
                run_id: &str,
            ) -> Result<Option<RunRequest>, lc_agents::durable::SchedulerError> {
                self.0.request(run_id).await
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "resume-fail");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            })
            .await
            .unwrap();
        let inner = Arc::new(InProcessScheduler::new());
        inner
            .enqueue(RunRequest::new("resume-fail", "x"))
            .await
            .unwrap();
        let claimed = inner
            .claim("dead", Duration::from_millis(500))
            .await
            .unwrap()
            .unwrap();
        inner
            .pause_owned("resume-fail", "dead", claimed.fence)
            .await
            .unwrap();

        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(FailingResume(Arc::clone(&inner))),
            Arc::new(EchoRunner),
        );
        let result = service.resume("resume-fail").await;
        assert!(matches!(result, Err(RunError::ResumePending(_))));
        assert!(matches!(
            journal
                .events("resume-fail")
                .await
                .unwrap()
                .last()
                .unwrap()
                .event,
            RunEventKind::RunResumed { .. }
        ));
        assert_eq!(
            inner.status("resume-fail").await.unwrap(),
            Some(RunRequestStatus::Paused)
        );

        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            inner.status("resume-fail").await.unwrap(),
            Some(RunRequestStatus::Queued)
        );
    }

    #[tokio::test]
    async fn a_failing_runner_records_run_failed() {
        struct Failing;
        #[async_trait]
        impl RunRunner for Failing {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                Err("boom".to_string())
            }
        }
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(Failing),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFailed { .. }
        ));
    }
    async fn http_call(
        app: &Router,
        method: &str,
        uri: &str,
        token: Option<&str>,
        body: Option<&str>,
        content_type: &str,
    ) -> (StatusCode, String) {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(token) = token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let body = match body {
            Some(body) => {
                builder = builder.header("content-type", content_type);
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response = app
            .clone()
            .oneshot(builder.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    #[tokio::test]
    async fn multi_tenant_http_enforces_ownership_and_admin_migration() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let multi = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_principal("tok-alice", Principal::new("tenant-a", "alice"))
            .with_principal("tok-bob", Principal::new("tenant-a", "bob"))
            .with_principal("tok-carol", Principal::new("tenant-b", "carol")),
        );
        let app = crate::runs::router(Arc::clone(&multi));

        // Missing principal and legacy direct submit are rejected in multi-tenant mode.
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs",
            None,
            Some(r#"{"input":"hi","run_id":"owned-run"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(matches!(
            multi.submit("hi".to_string()).await,
            Err(RunError::Forbidden(_))
        ));

        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs",
            Some("tok-bob"),
            Some(r#"{"input":"hi","run_id":"owned-run"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let ownership = multi.run_ownership("owned-run").await.unwrap().unwrap();
        assert_eq!(ownership.tenant_id, "tenant-a");
        assert_eq!(ownership.owner, "bob");

        // Non-trace endpoints enforce the same ownership checks.
        let protected = [
            ("GET", "/v1/runs/owned-run"),
            ("GET", "/v1/runs/owned-run/events"),
            ("GET", "/v1/runs/owned-run/progress"),
            ("GET", "/v1/runs/owned-run/handoff"),
            ("GET", "/v1/runs/owned-run/trace"),
            ("GET", "/v1/runs/owned-run/trace.txt"),
            ("GET", "/v1/runs/owned-run/trace.html"),
            ("GET", "/v1/runs/owned-run/report"),
            ("POST", "/v1/runs/owned-run/input"),
            ("POST", "/v1/runs/owned-run/pause"),
            ("POST", "/v1/runs/owned-run/resume"),
            ("POST", "/v1/runs/owned-run/cancel"),
        ];
        for (method, uri) in protected {
            let body = if uri.ends_with("/input") {
                Some(r#"{"value":"x"}"#)
            } else {
                None
            };
            for token in ["tok-alice", "tok-carol"] {
                let (status, _) =
                    http_call(&app, method, uri, Some(token), body, "application/json").await;
                assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri} as {token}");
            }
        }

        // Owner can read/control and write a report.
        let (status, body) = http_call(
            &app,
            "GET",
            "/v1/runs/owned-run/trace",
            Some("tok-bob"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/owned-run/input",
            Some("tok-bob"),
            Some(r#"{"value":"x"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let report = crate::evidence::EvidenceReport::assemble(
            "owned-run",
            "v1",
            None,
            crate::evidence::ExecutionState::Confirmed,
            None,
            vec![crate::evidence::EvidenceCheck::passed("c1", "v1", "v1")],
        );
        let report_json = serde_json::to_string(&report).unwrap();
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/owned-run/report",
            Some("tok-bob"),
            Some(&report_json),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/owned-run/pause",
            Some("tok-bob"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/owned-run/resume",
            Some("tok-bob"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/owned-run/cancel",
            Some("tok-bob"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert!(matches!(
            multi.events_as("owned-run", None).await,
            Err(RunError::Forbidden(_))
        ));
        assert!(multi
            .events_as("owned-run", Some(&Principal::new("tenant-a", "bob")))
            .await
            .is_ok());

        // Legacy ownerless run requires explicit administrator migration.
        let legacy_journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let legacy_scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        RunService::new(
            Arc::clone(&legacy_journal),
            Arc::clone(&legacy_scheduler),
            Arc::new(EchoRunner),
        )
        .submit_with_id("legacy-run".to_string(), "legacy".to_string())
        .await
        .unwrap();
        let mt = Arc::new(
            RunService::new(
                Arc::clone(&legacy_journal),
                Arc::clone(&legacy_scheduler),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_principal("tok-alice", Principal::new("tenant-a", "alice"))
            .with_principal("tok-bob", Principal::new("tenant-a", "bob")),
        );
        let app = crate::runs::router(Arc::clone(&mt));
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/legacy-run",
            Some("tok-alice"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        mt.migrate_run_owner(
            "legacy-run",
            Principal::new("tenant-a", "alice").ownership(),
        )
        .await
        .unwrap();
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/legacy-run",
            Some("tok-alice"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/legacy-run",
            Some("tok-bob"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn two_services_sharing_journal_and_file_claims_execute_action_once() {
        let dir = tempfile::tempdir().unwrap();
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let claims_a: Arc<dyn crate::claims::ClaimStore> =
            Arc::new(crate::claims::FileClaimStore::new(dir.path()).unwrap());
        let claims_b: Arc<dyn crate::claims::ClaimStore> =
            Arc::new(crate::claims::FileClaimStore::new(dir.path()).unwrap());
        let service_a = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_claim_store(claims_a),
        );
        let service_b = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_claim_store(claims_b),
        );

        // Same request_id concurrently from two services.
        service_a
            .submit_with_id("shared-a".to_string(), "task".to_string())
            .await
            .unwrap();
        RunHandle::new(Arc::clone(&journal), "shared-a")
            .append_custom(
                "task_input_required",
                json!({"request_id":"q-1","question":"scope?"}),
            )
            .await
            .unwrap();
        let trace = service_a.trace("shared-a").await.unwrap().unwrap();
        let app_a = crate::runs::router(Arc::clone(&service_a));
        let app_b = crate::runs::router(Arc::clone(&service_b));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-shared&value=scope+B",
            trace.version
        );
        let uri = "/v1/runs/shared-a/actions";
        let (left, right) = tokio::join!(
            http_call(
                &app_a,
                "POST",
                uri,
                None,
                Some(&body),
                "application/x-www-form-urlencoded"
            ),
            http_call(
                &app_b,
                "POST",
                uri,
                None,
                Some(&body),
                "application/x-www-form-urlencoded"
            )
        );
        for (status, body) in [&left, &right] {
            assert!(
                *status == StatusCode::OK || *status == StatusCode::CONFLICT,
                "unexpected status {status}: {body}"
            );
        }
        assert!(left.0 == StatusCode::OK || right.0 == StatusCode::OK);
        let events = service_a.events("shared-a").await.unwrap();
        let inputs = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        let records = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "trace_action_recorded")
            })
            .count();
        assert_eq!(inputs, 1);
        assert_eq!(records, 1);

        // Different request ids at the same expected version: only one wins.
        service_a
            .submit_with_id("shared-b".to_string(), "task".to_string())
            .await
            .unwrap();
        RunHandle::new(Arc::clone(&journal), "shared-b")
            .append_custom(
                "task_input_required",
                json!({"request_id":"q-2","question":"scope?"}),
            )
            .await
            .unwrap();
        let trace = service_a.trace("shared-b").await.unwrap().unwrap();
        let body_a = format!(
            "action_id=answer%3Aq-2&expected_version={}&request_id=req-a&value=scope+B",
            trace.version
        );
        let body_b = format!(
            "action_id=answer%3Aq-2&expected_version={}&request_id=req-b&value=scope+C",
            trace.version
        );
        let uri = "/v1/runs/shared-b/actions";
        let (left, right) = tokio::join!(
            http_call(
                &app_a,
                "POST",
                uri,
                None,
                Some(&body_a),
                "application/x-www-form-urlencoded"
            ),
            http_call(
                &app_b,
                "POST",
                uri,
                None,
                Some(&body_b),
                "application/x-www-form-urlencoded"
            )
        );
        let mut statuses = [left.0, right.0];
        statuses.sort_by_key(|status| status.as_u16());
        assert!(statuses.contains(&StatusCode::OK), "{left:?} {right:?}");
        assert!(
            statuses.contains(&StatusCode::CONFLICT),
            "{left:?} {right:?}"
        );
        let events = service_a.events("shared-b").await.unwrap();
        let inputs = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        assert_eq!(inputs, 1);
    }

    struct MaskSecrets;

    fn mask_json(mut value: serde_json::Value) -> serde_json::Value {
        match &mut value {
            serde_json::Value::String(text) => {
                *text = text.replace("SECRET", "[REDACTED]");
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    *item = mask_json(item.clone());
                }
            }
            serde_json::Value::Object(map) => {
                for child in map.values_mut() {
                    *child = mask_json(child.clone());
                }
            }
            _ => {}
        }
        value
    }

    impl lc_agents::durable::Redactor for MaskSecrets {
        fn redact(&self, _field: lc_agents::durable::RedactionField, value: &str) -> String {
            value.replace("SECRET", "[REDACTED]")
        }

        fn redact_json(
            &self,
            _field: lc_agents::durable::RedactionField,
            value: serde_json::Value,
        ) -> serde_json::Value {
            mask_json(value)
        }
    }

    #[tokio::test]
    async fn submit_input_and_evidence_reports_apply_policy_redaction() {
        let policy = lc_agents::durable::DurablePolicy {
            redactor: Some(Arc::new(MaskSecrets)),
            ..Default::default()
        };
        let service = service().with_policy(policy);
        let run_id = service.submit("task".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                json!({"request_id":"q-1","question":"scope?"}),
            )
            .await
            .unwrap();
        service
            .submit_input(&run_id, Some("q-1"), "my SECRET answer")
            .await
            .unwrap();
        let events = service.events_raw(&run_id).await.unwrap();
        let input_event = events
            .iter()
            .rev()
            .find(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .unwrap();
        let serialized = serde_json::to_string(&input_event.event).unwrap();
        assert!(!serialized.contains("SECRET"), "{serialized}");
        assert!(serialized.contains("[REDACTED]"), "{serialized}");

        let report = crate::evidence::EvidenceReport::assemble(
            &run_id,
            "v1",
            None,
            crate::evidence::ExecutionState::Confirmed,
            Some("SECRET tool error".to_string()),
            vec![
                crate::evidence::EvidenceCheck::failed("c1", "v1", "v1", "SECRET reason")
                    .with_evidence("SECRET ref"),
            ],
        );
        service.save_evidence_report(&report).await.unwrap();
        let stored = service
            .evidence_report(&run_id)
            .await
            .unwrap()
            .expect("report");
        let serialized = serde_json::to_string(&stored).unwrap();
        assert!(!serialized.contains("SECRET"), "{serialized}");
        assert_eq!(stored.tool_error.as_deref(), Some("[REDACTED] tool error"));
        assert_eq!(
            stored.checks[0].reason.as_deref(),
            Some("[REDACTED] reason")
        );
        assert_eq!(stored.checks[0].evidence_refs, vec!["[REDACTED] ref"]);
    }

    #[tokio::test]
    async fn runner_written_pause_and_terminal_type_mismatch_do_not_err() {
        struct PausingRunner(Arc<dyn RunJournal>);
        #[async_trait]
        impl RunRunner for PausingRunner {
            async fn run(&self, _: &str, _: &str) -> Result<String, String> {
                unreachable!()
            }
            async fn run_outcome(&self, run_id: &str, _input: &str) -> Result<RunOutcome, String> {
                RunHandle::new(Arc::clone(&self.0), run_id)
                    .append(RunEventKind::RunPaused {
                        reason: "paused by runner".to_string(),
                    })
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(RunOutcome::Paused {
                    reason: "paused by runner".to_string(),
                })
            }
        }
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(PausingRunner(Arc::clone(&journal))),
        );
        let run_id = service.submit("task".to_string()).await.unwrap();
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some(run_id.as_str())
        );
        assert_eq!(
            service.progress(&run_id).await.unwrap().unwrap().phase,
            crate::progress::TaskPhase::Paused
        );

        struct LyingRunner(Arc<dyn RunJournal>);
        #[async_trait]
        impl RunRunner for LyingRunner {
            async fn run(&self, _: &str, _: &str) -> Result<String, String> {
                unreachable!()
            }
            fn owns_lifecycle(&self) -> bool {
                true
            }
            async fn run_outcome(&self, run_id: &str, _input: &str) -> Result<RunOutcome, String> {
                RunHandle::new(Arc::clone(&self.0), run_id)
                    .append(RunEventKind::RunFailed {
                        error: "executor failed".to_string(),
                    })
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(RunOutcome::Succeeded {
                    output: "claimed success".to_string(),
                })
            }
        }
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(LyingRunner(Arc::clone(&journal))),
        );
        let run_id = service.submit("task".to_string()).await.unwrap();
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some(run_id.as_str())
        );
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFailed { .. }
        ));
        let progress = service.progress(&run_id).await.unwrap().unwrap();
        assert_eq!(progress.phase, crate::progress::TaskPhase::Failed);
    }

    #[tokio::test]
    async fn recover_preserves_handoff_context_and_unknown_run_http_is_404() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "claim-only")
            .append(RunEventKind::RunClaimed {
                worker: "dead".to_string(),
                fence: 1,
                expires_at_ms: u64::MAX,
            })
            .await
            .unwrap();
        let scheduler = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(
                RunRequest::new("claim-only", "task")
                    .with_fence(1)
                    .with_context(Some("handoff prompt".to_string())),
            )
            .await
            .unwrap();
        let recovery_service = RunService::new(
            Arc::clone(&journal) as Arc<dyn RunJournal>,
            Arc::clone(&scheduler) as Arc<dyn RunScheduler>,
            Arc::new(EchoRunner),
        );
        assert_eq!(recovery_service.recover_unfinished().await.unwrap(), 1);
        let recovered = scheduler.request("claim-only").await.unwrap().unwrap();
        assert_eq!(recovered.context.as_deref(), Some("handoff prompt"));

        let web = Arc::new(service());
        let app = crate::runs::router(web);
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/missing/events",
            None,
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/missing/events/stream",
            None,
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn trace_action_decides_approval_without_tool_call_id() {
        let service = Arc::new(service());
        let run_id = service.submit("task".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append(RunEventKind::ApprovalRequested {
                tool_call_id: None,
                tool: "shell".to_string(),
            })
            .await
            .unwrap();
        let trace = service.trace(&run_id).await.unwrap().unwrap();
        assert_eq!(trace.pending_actions.len(), 1);
        assert_eq!(trace.pending_actions[0].action_id, "approval:shell");
        let app = crate::runs::router(Arc::clone(&service));
        let body = format!(
            "action_id=approval%3Ashell&expected_version={}&request_id=req-shell&value=approve",
            trace.version
        );
        let (status, response) = http_call(
            &app,
            "POST",
            &format!("/v1/runs/{run_id}/actions"),
            None,
            Some(&body),
            "application/x-www-form-urlencoded",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{response}");
        let events = service.events(&run_id).await.unwrap();
        assert!(events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::ApprovalDecided {
                tool_call_id: Some(id),
                approved: true,
                ..
            } if id == "shell"
        )));
    }
    #[tokio::test]
    async fn two_services_shared_input_claim_executes_once() {
        let dir = tempfile::tempdir().unwrap();
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let service_a = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_claim_store(Arc::new(
                crate::claims::FileClaimStore::new(dir.path()).unwrap(),
            )),
        );
        let service_b = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_claim_store(Arc::new(
                crate::claims::FileClaimStore::new(dir.path()).unwrap(),
            )),
        );
        service_a
            .submit_with_id("input-run".to_string(), "task".to_string())
            .await
            .unwrap();
        RunHandle::new(Arc::clone(&journal), "input-run")
            .append_custom(
                "task_input_required",
                json!({"request_id":"q-1","question":"scope?"}),
            )
            .await
            .unwrap();
        let app_a = crate::runs::router(Arc::clone(&service_a));
        let app_b = crate::runs::router(Arc::clone(&service_b));
        let body = r#"{"request_id":"q-1","value":"scope B"}"#;
        let uri = "/v1/runs/input-run/input";
        let (left, right) = tokio::join!(
            http_call(&app_a, "POST", uri, None, Some(body), "application/json"),
            http_call(&app_b, "POST", uri, None, Some(body), "application/json")
        );
        for (status, body) in [&left, &right] {
            assert!(
                *status == StatusCode::ACCEPTED || *status == StatusCode::CONFLICT,
                "unexpected status {status}: {body}"
            );
        }
        assert!(left.0 == StatusCode::ACCEPTED || right.0 == StatusCode::ACCEPTED);
        let events = service_a.events("input-run").await.unwrap();
        let inputs = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        assert_eq!(inputs, 1);
    }

    #[tokio::test]
    async fn d17_inspection_uses_only_the_authorized_journal_snapshot() {
        use lc_agents::durable::{JournalError, RunSummary};
        struct Counting {
            inner: MemoryRunJournal,
            reads: AtomicUsize,
        }
        #[async_trait]
        impl RunJournal for Counting {
            fn store_id(&self) -> String {
                self.inner.store_id()
            }
            async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, JournalError> {
                self.inner.append(draft).await
            }
            async fn events(&self, id: &str) -> Result<Vec<RunEvent>, JournalError> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                self.inner.events(id).await
            }
            async fn list_runs(&self) -> Result<Vec<RunSummary>, JournalError> {
                self.inner.list_runs().await
            }
        }
        let journal = Arc::new(Counting {
            inner: MemoryRunJournal::new(),
            reads: AtomicUsize::new(0),
        });
        let service = RunService::new(
            journal.clone(),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        let owner = Principal::new("store", "alice");
        journal
            .append(RunEventDraft {
                run_id: "adopted".into(),
                root_run_id: "adopted".into(),
                parent_run_id: None,
                event: RunEventKind::Custom {
                    name: crate::identity::RUN_OWNERSHIP_EVENT.into(),
                    payload: json!({"owner":"alice","tenant_id":"store"}),
                },
            })
            .await
            .unwrap();
        assert!(matches!(
            service.inspect("adopted").await,
            Err(RunError::Forbidden(_))
        ));
        journal.reads.store(0, Ordering::SeqCst);
        service
            .inspect_as("adopted", Some(&owner))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(journal.reads.swap(0, Ordering::SeqCst), 1);
        service.events_as("adopted", Some(&owner)).await.unwrap();
        assert_eq!(journal.reads.swap(0, Ordering::SeqCst), 1);
        service
            .progress_as("adopted", Some(&owner))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(journal.reads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn ownership_is_persisted_pre_enqueue_and_cannot_be_hijacked() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let alice = Principal::new("tenant-a", "alice");
        let bob = Principal::new("tenant-a", "bob");
        let service = Arc::new(
            RunService::new(
                Arc::clone(&journal),
                Arc::clone(&scheduler),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true),
        );
        service
            .submit_with_id_as(&bob, "owned-pre".to_string(), "task".to_string())
            .await
            .unwrap();
        let events = service.events_as("owned-pre", Some(&bob)).await.unwrap();
        assert!(matches!(
            &events.first().unwrap().event,
            RunEventKind::Custom { name, .. } if name == crate::identity::RUN_OWNERSHIP_EVENT
        ));
        // Another principal cannot take over the run, even with the same input.
        let error = service
            .submit_with_id_as(&alice, "owned-pre".to_string(), "task".to_string())
            .await
            .unwrap_err();
        assert!(matches!(error, RunError::Forbidden(_)));
        // Queue loss + same owner re-enqueue succeeds without a second
        // ownership event.
        let restarted = Arc::new(RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        ));
        restarted
            .submit_with_id_as(&bob, "owned-pre".to_string(), "task".to_string())
            .await
            .unwrap();
        let events = restarted.events_as("owned-pre", Some(&bob)).await.unwrap();
        let ownership_events = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == crate::identity::RUN_OWNERSHIP_EVENT)
            })
            .count();
        assert_eq!(ownership_events, 1);
        // Anonymous legacy requests cannot enqueue work as an existing owner.
        let single = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        assert!(matches!(
            single
                .submit_with_id("owned-pre".to_string(), "task".to_string())
                .await,
            Err(RunError::Forbidden(_))
        ));
        assert_eq!(
            service.run_ownership("owned-pre").await.unwrap(),
            Some(bob.ownership())
        );
    }

    #[tokio::test]
    async fn single_tenant_configured_identity_rejects_missing_and_unknown_tokens() {
        let authed =
            Arc::new(service().with_principal("tok-alice", Principal::new("tenant-a", "alice")));
        let app = crate::runs::router(Arc::clone(&authed));
        for headers in [None, Some("wrong-token")] {
            let (status, _) = http_call(
                &app,
                "POST",
                "/v1/runs",
                headers,
                Some(r#"{"input":"hi","run_id":"single-auth"}"#),
                "application/json",
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "create as {headers:?}");
        }
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs",
            Some("tok-alice"),
            Some(r#"{"input":"hi","run_id":"single-auth"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        for path in [
            "/v1/runs/single-auth",
            "/v1/runs/single-auth/events",
            "/v1/runs/single-auth/trace",
            "/v1/runs/single-auth/report",
        ] {
            for headers in [None, Some("wrong-token")] {
                let (status, _) =
                    http_call(&app, "GET", path, headers, None, "application/json").await;
                assert_eq!(status, StatusCode::FORBIDDEN, "{path} as {headers:?}");
            }
        }
        let (status, _) = http_call(
            &app,
            "GET",
            "/v1/runs/single-auth",
            Some("tok-alice"),
            None,
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // A configured trusted-header source also rejects missing identity.
        let trusted = Arc::new(service().with_trusted_identity_headers("x-tenant", "x-subject"));
        let app = crate::runs::router(trusted);
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs",
            None,
            Some(r#"{"input":"hi","run_id":"trusted-auth"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn single_tenant_configured_identity_enforces_persisted_ownership() {
        let service = Arc::new(
            service()
                .with_principal("tok-alice", Principal::new("tenant-a", "alice"))
                .with_principal("tok-bob", Principal::new("tenant-a", "bob")),
        );
        let app = crate::runs::router(Arc::clone(&service));
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs",
            Some("tok-alice"),
            Some(r#"{"input":"hi","run_id":"single-owned"}"#),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);

        let protected = [
            ("GET", "/v1/runs/single-owned", None),
            ("GET", "/v1/runs/single-owned/events", None),
            ("GET", "/v1/runs/single-owned/progress", None),
            ("GET", "/v1/runs/single-owned/handoff", None),
            ("GET", "/v1/runs/single-owned/trace", None),
            ("GET", "/v1/runs/single-owned/report", None),
            (
                "POST",
                "/v1/runs/single-owned/input",
                Some(r#"{"value":"x"}"#),
            ),
            ("POST", "/v1/runs/single-owned/pause", None),
            ("POST", "/v1/runs/single-owned/resume", None),
            ("POST", "/v1/runs/single-owned/cancel", None),
        ];
        for (method, uri, body) in protected {
            let (status, _) =
                http_call(&app, method, uri, Some("tok-bob"), body, "application/json").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri} as bob");
            let (status, _) = http_call(
                &app,
                method,
                uri,
                Some("tok-alice"),
                body,
                "application/json",
            )
            .await;
            assert_ne!(status, StatusCode::FORBIDDEN, "{method} {uri} as alice");
        }
        // Report write is also owner-scoped in configured single-tenant mode.
        let report = crate::evidence::EvidenceReport::assemble(
            "single-owned",
            "v1",
            None,
            crate::evidence::ExecutionState::Confirmed,
            None,
            vec![crate::evidence::EvidenceCheck::passed("c1", "v1", "v1")],
        );
        let body = serde_json::to_string(&report).unwrap();
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/single-owned/report",
            Some("tok-bob"),
            Some(&body),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, _) = http_call(
            &app,
            "POST",
            "/v1/runs/single-owned/report",
            Some("tok-alice"),
            Some(&body),
            "application/json",
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Legacy ownerless runs stay reachable in configured single-tenant mode.
        service
            .submit_with_id("legacy-ownerless".to_string(), "legacy".to_string())
            .await
            .unwrap();
        for token in ["tok-alice", "tok-bob"] {
            let (status, _) = http_call(
                &app,
                "GET",
                "/v1/runs/legacy-ownerless",
                Some(token),
                None,
                "application/json",
            )
            .await;
            assert_eq!(status, StatusCode::OK, "legacy read as {token}");
        }
    }

    #[tokio::test]
    async fn trace_action_aborts_before_dispatch_when_claim_renewal_fails() {
        use crate::claims::{ClaimError, ClaimOutcome, ClaimRecord, ClaimStore, MemoryClaimStore};
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        struct NoRenewClaims(MemoryClaimStore);

        #[async_trait]
        impl ClaimStore for NoRenewClaims {
            async fn claim(
                &self,
                key: &str,
                owner: &str,
                ttl_ms: u64,
            ) -> Result<ClaimOutcome, ClaimError> {
                self.0.claim(key, owner, ttl_ms).await
            }
            async fn complete(
                &self,
                key: &str,
                token: &str,
                result: &str,
            ) -> Result<(), ClaimError> {
                self.0.complete(key, token, result).await
            }
            async fn renew(&self, key: &str, token: &str, ttl_ms: u64) -> Result<bool, ClaimError> {
                if key.starts_with("trace:") {
                    return Ok(false);
                }
                self.0.renew(key, token, ttl_ms).await
            }
            async fn release(&self, key: &str, token: &str) -> Result<(), ClaimError> {
                self.0.release(key, token).await
            }
            async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError> {
                self.0.lookup(key).await
            }
        }

        let service =
            Arc::new(service().with_claim_store(Arc::new(NoRenewClaims(MemoryClaimStore::new()))));
        let run_id = service.submit("hello".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                serde_json::json!({"request_id": "q-1", "question": "which scope?"}),
            )
            .await
            .unwrap();
        let before = service.trace(&run_id).await.unwrap().expect("trace");
        let app = crate::runs::router(Arc::clone(&service));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-lost&value=scope+B",
            before.version
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/runs/{run_id}/actions"))
                    .header("content-type", "application/x-www-form-urlencoded")
                    .header("x-run-actor", "alice")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains("claim lease"));
        let events = service.events(&run_id).await.unwrap();
        assert!(
            !events.iter().any(|event| matches!(
                &event.event,
                RunEventKind::Custom { name, .. } if name == "task_input_provided"
            )),
            "the action must not be applied after losing the claim lease"
        );
        // The claims were released so a later authenticated attempt can run.
        assert!(service
            .claims
            .lookup(&format!("trace:req:{run_id}:req-lost"))
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn trace_action_replay_requires_actor_before_duplicate_result() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let owned_service = Arc::new(
            service()
                .with_principal("tok-alice", Principal::new("tenant-a", "alice"))
                .with_principal("tok-bob", Principal::new("tenant-a", "bob")),
        );
        let alice = Principal::new("tenant-a", "alice");
        let run_id = "trace-owned".to_string();
        owned_service
            .submit_with_id_as(&alice, run_id.clone(), "hi".to_string())
            .await
            .unwrap();
        RunHandle::new(owned_service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let trace = owned_service
            .trace_with_extras_as(&run_id, TraceExtras::default(), Some(&alice))
            .await
            .unwrap()
            .unwrap();
        let app = crate::runs::router(Arc::clone(&owned_service));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-replay&value=scope+B",
            trace.version
        );
        let call = |token: &'static str| {
            let app = app.clone();
            let uri = format!("/v1/runs/{run_id}/actions");
            let body = body.clone();
            async move {
                let response = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(uri)
                            .header("authorization", format!("Bearer {token}"))
                            .header("content-type", "application/x-www-form-urlencoded")
                            .body(Body::from(body))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let text = String::from_utf8(
                    response
                        .into_body()
                        .collect()
                        .await
                        .unwrap()
                        .to_bytes()
                        .to_vec(),
                )
                .unwrap();
                (status, text)
            }
        };
        let (status, alice_body) = call("tok-alice").await;
        assert_eq!(status, StatusCode::OK, "{alice_body}");
        let (status, bob_body) = call("tok-bob").await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{bob_body}");
        assert!(!bob_body.contains("resulting_version"));

        // Even an ownerless run with a configured trace owner must reject a
        // different actor before returning a cached duplicate result.
        let legacy = Arc::new(
            service()
                .with_trace_owner("alice")
                .with_trusted_actor_header("x-run-actor"),
        );
        let legacy_run = "trace-legacy".to_string();
        legacy
            .submit_with_id(legacy_run.clone(), "hi".to_string())
            .await
            .unwrap();
        RunHandle::new(legacy.journal(), &legacy_run)
            .append_custom(
                "task_input_required",
                json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let trace = legacy.trace(&legacy_run).await.unwrap().unwrap();
        let app = crate::runs::router(Arc::clone(&legacy));
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-legacy&value=scope+B",
            trace.version
        );
        let post = |actor: &'static str| {
            let app = app.clone();
            let uri = format!("/v1/runs/{legacy_run}/actions");
            let body = body.clone();
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("x-run-actor", actor)
                        .header("content-type", "application/x-www-form-urlencoded")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap()
                .status()
            }
        };
        assert_eq!(post("alice").await, StatusCode::OK);
        // Same request_id from a different actor must be rejected before the
        // cached claim result is returned.
        assert_eq!(post("bob").await, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn submit_input_with_redactor_is_idempotent_for_same_value() {
        use lc_agents::durable::{RedactionField, Redactor};

        struct SecretRedactor;
        impl Redactor for SecretRedactor {
            fn redact(&self, _field: RedactionField, value: &str) -> String {
                value.replace("secret", "[REDACTED]")
            }
            fn redact_json(
                &self,
                field: RedactionField,
                value: serde_json::Value,
            ) -> serde_json::Value {
                match value {
                    serde_json::Value::String(text) => {
                        serde_json::Value::String(self.redact(field, &text))
                    }
                    serde_json::Value::Array(items) => serde_json::Value::Array(
                        items
                            .into_iter()
                            .map(|item| self.redact_json(field, item))
                            .collect(),
                    ),
                    serde_json::Value::Object(map) => serde_json::Value::Object(
                        map.into_iter()
                            .map(|(key, item)| (key, self.redact_json(field, item)))
                            .collect(),
                    ),
                    other => other,
                }
            }
        }
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_policy(lc_agents::durable::DurablePolicy {
            redactor: Some(Arc::new(SecretRedactor)),
            ..Default::default()
        });
        let run_id = "redact-input-run";
        service
            .submit_with_id(run_id.to_string(), "task".to_string())
            .await
            .unwrap();
        RunHandle::new(service.journal(), run_id)
            .append_custom(
                "task_input_required",
                json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let first = service
            .submit_input(run_id, Some("q-1"), "secret scope")
            .await
            .unwrap();
        let events = service.events(run_id).await.unwrap();
        let input = events
            .iter()
            .rev()
            .find_map(|event| match &event.event {
                RunEventKind::Custom { name, payload } if name == "task_input_provided" => {
                    Some(payload.clone())
                }
                _ => None,
            })
            .expect("input event");
        assert_eq!(input["value"], "[REDACTED] scope");
        assert!(input["value_hash"].is_string());
        let second = service
            .submit_input(run_id, Some("q-1"), "secret scope")
            .await
            .unwrap();
        assert_eq!(second.seq, first.seq);
        let error = service
            .submit_input(run_id, Some("q-1"), "other scope")
            .await
            .unwrap_err();
        assert!(matches!(error, RunError::Configuration(_)));
    }

    struct FailOnceScheduler {
        inner: InProcessScheduler,
        fail: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl RunScheduler for FailOnceScheduler {
        async fn enqueue(
            &self,
            request: RunRequest,
        ) -> Result<(), lc_agents::durable::SchedulerError> {
            self.inner.enqueue(request).await
        }
        async fn enqueue_if_absent(
            &self,
            request: RunRequest,
        ) -> Result<bool, lc_agents::durable::SchedulerError> {
            if self.fail.swap(false, std::sync::atomic::Ordering::SeqCst) {
                return Err(lc_agents::durable::SchedulerError::Backend(
                    "injected enqueue failure".to_string(),
                ));
            }
            self.inner.enqueue_if_absent(request).await
        }
        async fn claim(
            &self,
            worker: &str,
            lease: Duration,
        ) -> Result<Option<RunRequest>, lc_agents::durable::SchedulerError> {
            self.inner.claim(worker, lease).await
        }
        async fn heartbeat(
            &self,
            run_id: &str,
            worker: &str,
            fence: u64,
            lease: Duration,
        ) -> Result<Option<u64>, lc_agents::durable::SchedulerError> {
            self.inner.heartbeat(run_id, worker, fence, lease).await
        }
        async fn complete(&self, run_id: &str) -> Result<(), lc_agents::durable::SchedulerError> {
            self.inner.complete(run_id).await
        }
        async fn cancel(&self, run_id: &str) -> Result<(), lc_agents::durable::SchedulerError> {
            self.inner.cancel(run_id).await
        }
        async fn status(
            &self,
            run_id: &str,
        ) -> Result<Option<RunRequestStatus>, lc_agents::durable::SchedulerError> {
            self.inner.status(run_id).await
        }
    }

    #[tokio::test]
    async fn enqueue_failure_aborts_orphan_ownership_and_retry_recovers() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler = Arc::new(FailOnceScheduler {
            inner: InProcessScheduler::new(),
            fail: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        });
        let service = RunService::new(Arc::clone(&journal), scheduler, Arc::new(EchoRunner));
        let alice = Principal::new("tenant-a", "alice");
        let error = service
            .submit_with_id_as(&alice, "orphan-run".to_string(), "hi".to_string())
            .await
            .unwrap_err();
        assert!(matches!(error, RunError::Scheduler(_)));
        let events = service.events("orphan-run").await.unwrap();
        assert!(ownership_from_events(&events).is_none());
        assert!(events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::Custom { name, .. } if name == RUN_OWNERSHIP_ABORTED_EVENT
        )));
        // A retry can create the run and persist ownership again.
        service
            .submit_with_id_as(&alice, "orphan-run".to_string(), "hi".to_string())
            .await
            .unwrap();
        assert_eq!(
            service.run_ownership("orphan-run").await.unwrap(),
            Some(RunOwnership::new("tenant-a", "alice"))
        );
        assert!(service.progress("orphan-run").await.is_err());
        assert!(service
            .progress_as("orphan-run", Some(&alice))
            .await
            .unwrap()
            .is_some());
    }

    #[test]
    fn evidence_scope_encoding_does_not_collide_on_colons() {
        let left = evidence_scope(Some(&RunOwnership::new("a:b", "c")), None);
        let right = evidence_scope(Some(&RunOwnership::new("a", "b:c")), None);
        assert_ne!(left, right);
        let principal_left = evidence_scope(None, Some(&Principal::new("a:b", "c")));
        let principal_right = evidence_scope(None, Some(&Principal::new("a", "b:c")));
        assert_ne!(principal_left, principal_right);
        assert_eq!(evidence_scope(None, None), "");
    }

    #[tokio::test]
    async fn evidence_scoped_reports_are_isolated_by_tenant_and_owner() {
        use crate::evidence::{
            EvidenceCheck, EvidenceReport, EvidenceReportStore, ExecutionState,
            MemoryEvidenceReportStore,
        };
        let store = Arc::new(MemoryEvidenceReportStore::new());
        let make = |principal: Principal| {
            let service = RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_evidence_store(Arc::clone(&store) as Arc<dyn EvidenceReportStore>);
            let run_id = "same-run".to_string();
            let service = Arc::new(service);
            let principal_clone = principal.clone();
            let service_clone = Arc::clone(&service);
            async move {
                service_clone
                    .submit_with_id_as(&principal_clone, run_id.clone(), "task".to_string())
                    .await
                    .unwrap();
                service
            }
        };
        let alice = Principal::new("tenant-a", "alice");
        let bob = Principal::new("tenant-a", "bob");
        let alice_service = make(alice.clone()).await;
        let bob_service = make(bob.clone()).await;
        let report_alice = EvidenceReport::assemble(
            "same-run",
            "alice-version",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "alice-version")],
        );
        let report_bob = EvidenceReport::assemble(
            "same-run",
            "bob-version",
            None,
            ExecutionState::Confirmed,
            None,
            vec![EvidenceCheck::passed("c1", "v1", "bob-version")],
        );
        alice_service
            .save_evidence_report_as(&report_alice, Some(&alice))
            .await
            .unwrap();
        bob_service
            .save_evidence_report_as(&report_bob, Some(&bob))
            .await
            .unwrap();
        assert_eq!(
            alice_service
                .evidence_report_as("same-run", Some(&alice))
                .await
                .unwrap()
                .unwrap()
                .target_version,
            "alice-version"
        );
        assert_eq!(
            bob_service
                .evidence_report_as("same-run", Some(&bob))
                .await
                .unwrap()
                .unwrap()
                .target_version,
            "bob-version"
        );
    }

    #[tokio::test]
    async fn concurrent_create_same_run_id_with_different_principals_has_one_owner() {
        let dir = tempfile::tempdir().unwrap();
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        let make = || {
            Arc::new(
                RunService::new(
                    Arc::clone(&journal),
                    Arc::clone(&scheduler),
                    Arc::new(EchoRunner),
                )
                .with_claim_store(Arc::new(
                    crate::claims::FileClaimStore::new(dir.path()).unwrap(),
                )),
            )
        };
        let service_a = make();
        let service_b = make();
        let alice = Principal::new("tenant-a", "alice");
        let bob = Principal::new("tenant-a", "bob");
        let (first, second) = tokio::join!(
            service_a.submit_with_id_as(&alice, "race-run".to_string(), "input-a".to_string()),
            service_b.submit_with_id_as(&bob, "race-run".to_string(), "input-b".to_string())
        );
        let successes = [first.is_ok(), second.is_ok()];
        assert_eq!(successes.iter().filter(|ok| **ok).count(), 1);
        let winner = if first.is_ok() { &alice } else { &bob };
        let loser = if first.is_ok() { &bob } else { &alice };
        let failed = if first.is_ok() { second } else { first };
        assert!(matches!(failed, Err(RunError::Forbidden(_))));
        let events = service_a.events_raw("race-run").await.unwrap();
        let ownership_events = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == crate::identity::RUN_OWNERSHIP_EVENT)
            })
            .count();
        assert_eq!(ownership_events, 1);
        assert_eq!(
            service_a.run_ownership("race-run").await.unwrap(),
            Some(winner.ownership())
        );
        assert!(scheduler.status("race-run").await.unwrap().is_some());
        assert!(service_a
            .run_ownership("race-run")
            .await
            .unwrap()
            .is_some_and(|owner| !owner.is_owned_by(loser)));
    }

    #[tokio::test]
    async fn submit_input_rejects_reused_request_id_with_different_value() {
        let service = service();
        let run_id = service.submit("task".to_string()).await.unwrap();
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                json!({"request_id":"q-1","question":"scope?"}),
            )
            .await
            .unwrap();
        service
            .submit_input(&run_id, Some("q-1"), "scope A")
            .await
            .unwrap();
        let error = service
            .submit_input(&run_id, Some("q-1"), "scope B")
            .await
            .unwrap_err();
        assert!(
            matches!(error, RunError::Configuration(_)),
            "unexpected error: {error}"
        );
        assert!(error.to_string().contains("different value"));
        // Same value remains idempotent and does not append a second event.
        service
            .submit_input(&run_id, Some("q-1"), "scope A")
            .await
            .unwrap();
        let events = service.events(&run_id).await.unwrap();
        let inputs = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        assert_eq!(inputs, 1);
    }

    #[tokio::test]
    async fn queued_legacy_ownerless_run_cannot_be_claimed_by_principal() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .submit_with_id("legacy-q".to_string(), "legacy".to_string())
        .await
        .unwrap();
        let multi = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .with_multi_tenant(true);
        let error = multi
            .submit_with_id_as(
                &Principal::new("tenant-a", "alice"),
                "legacy-q".to_string(),
                "legacy".to_string(),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RunError::Forbidden(_)));
        assert!(multi.run_ownership("legacy-q").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn anonymous_submit_cannot_recover_an_owned_run_in_single_tenant_mode() {
        let alice = Principal::new("tenant-a", "alice");
        let service = service().with_principal("token", alice.clone());
        RunHandle::new(service.journal(), "pre-owned")
            .append_custom(
                crate::identity::RUN_OWNERSHIP_EVENT,
                crate::identity::ownership_payload(&alice.ownership()),
            )
            .await
            .unwrap();
        assert!(matches!(
            service
                .submit_with_id("pre-owned".into(), "other".into())
                .await,
            Err(RunError::Forbidden(_))
        ));
        service
            .submit_with_id_as(&alice, "pre-owned".into(), "original".into())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn ownership_only_after_crash_allows_same_owner_to_enqueue() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let alice = Principal::new("tenant-a", "alice");
        RunHandle::new(Arc::clone(&journal), "pre-owned")
            .append_custom(
                crate::identity::RUN_OWNERSHIP_EVENT,
                crate::identity::ownership_payload(&alice.ownership()),
            )
            .await
            .unwrap();
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_multi_tenant(true);
        service
            .submit_with_id_as(&alice, "pre-owned".to_string(), "task".to_string())
            .await
            .unwrap();
        let events = service.events_as("pre-owned", Some(&alice)).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| {
                    matches!(&event.event, RunEventKind::Custom { name, .. } if name == crate::identity::RUN_OWNERSHIP_EVENT)
                })
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn migrate_run_owner_validates_and_serializes() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .submit_with_id("legacy-mig".to_string(), "task".to_string())
        .await
        .unwrap();
        let claims = Arc::new(crate::claims::MemoryClaimStore::new());
        let service = RunService::new(
            Arc::clone(&journal),
            Arc::clone(&scheduler),
            Arc::new(EchoRunner),
        )
        .with_claim_store(claims.clone());
        let alice = Principal::new("tenant-a", "alice");
        let bob = Principal::new("tenant-a", "bob");
        assert!(matches!(
            service
                .migrate_run_owner("legacy-mig", RunOwnership::new("", "alice"))
                .await,
            Err(RunError::Configuration(_))
        ));
        assert!(matches!(
            service
                .migrate_run_owner("legacy-mig", RunOwnership::new("tenant-a", " "))
                .await,
            Err(RunError::Configuration(_))
        ));
        let key = "create:run:legacy-mig";
        let held = match claims.claim(key, "other", 60_000).await.unwrap() {
            ClaimOutcome::Acquired(record) => record,
            other => panic!("expected acquired claim, got {other:?}"),
        };
        assert!(matches!(
            service
                .migrate_run_owner("legacy-mig", alice.ownership())
                .await,
            Err(RunError::InProgress(_))
        ));
        claims.release(key, &held.token).await.unwrap();
        service
            .migrate_run_owner("legacy-mig", alice.ownership())
            .await
            .unwrap();
        service
            .migrate_run_owner("legacy-mig", alice.ownership())
            .await
            .unwrap();
        assert!(matches!(
            service
                .migrate_run_owner("legacy-mig", bob.ownership())
                .await,
            Err(RunError::Configuration(_))
        ));
        assert_eq!(
            service.principal_for_run("legacy-mig").await.unwrap(),
            Some(alice)
        );
    }

    #[tokio::test]
    async fn multi_tenant_trace_owner_comes_from_persisted_ownership() {
        let alice = Principal::new("tenant-a", "alice");
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_multi_tenant(true)
        .with_trace_owner("legacy-static-owner");
        service
            .submit_with_id_as(&alice, "mt-trace".to_string(), "task".to_string())
            .await
            .unwrap();
        let trace = service
            .trace_as("mt-trace", Some(&alice))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(trace.owner.as_deref(), Some("alice"));
        assert_eq!(
            service.principal_for_run("mt-trace").await.unwrap(),
            Some(alice)
        );
    }

    #[tokio::test]
    async fn shared_claims_can_be_required_explicitly() {
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_shared_claims_required(true);
        assert!(!service.claims_are_shared());
        let run_id = service.submit("task".to_string()).await.unwrap();
        // Administrative migration also refuses to run without shared claims.
        assert!(matches!(
            service
                .migrate_run_owner(&run_id, RunOwnership::new("tenant-a", "alice"))
                .await,
            Err(RunError::Configuration(_))
        ));
        RunHandle::new(service.journal(), &run_id)
            .append_custom(
                "task_input_required",
                json!({"request_id": "q-1", "question": "scope?"}),
            )
            .await
            .unwrap();
        let error = service
            .submit_input(&run_id, Some("q-1"), "scope B")
            .await
            .unwrap_err();
        assert!(matches!(error, RunError::Configuration(_)));
        let trace = service.trace(&run_id).await.unwrap().unwrap();
        let body = format!(
            "action_id=answer%3Aq-1&expected_version={}&request_id=req-shared&value=scope+B",
            trace.version
        );
        let app = crate::runs::router(Arc::new(service));
        let (status, _) = http_call(
            &app,
            "POST",
            &format!("/v1/runs/{run_id}/actions"),
            None,
            Some(&body),
            "application/x-www-form-urlencoded",
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn trace_extras_filtered_by_run_and_tenant() {
        use crate::evidence::{EvidenceReport, ExecutionState};
        use crate::operations::{
            MemoryRemoteOperationStore, RemoteOperationRecord, RemoteOperationState,
            RemoteOperationStore,
        };

        let operations: Arc<dyn RemoteOperationStore> = Arc::new(MemoryRemoteOperationStore::new());
        let record = |operation_id: &str, run_id: &str, tenant: &str| RemoteOperationRecord {
            operation_id: operation_id.to_string(),
            tenant: tenant.to_string(),
            service: "svc".to_string(),
            run_id: run_id.to_string(),
            params_hash: "h".to_string(),
            verification: Default::default(),
            handle: None,
            state: RemoteOperationState::Unknown,
            owner_id: None,
            owner_fence: 0,
            revision: 0,
            observation: None,
            error: Some("unknown".to_string()),
            first_attempt_at_ms: 1,
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: 1,
        };
        for item in [
            record("op-own", "run-filter", "tenant-a"),
            record("op-other-run", "other-run", "tenant-a"),
            record("op-other-tenant", "run-filter", "tenant-b"),
        ] {
            operations.create(item).await.unwrap();
        }
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_operation_store(operations);
        service
            .submit_with_id_as(
                &Principal::new("tenant-a", "alice"),
                "run-filter".to_string(),
                "task".to_string(),
            )
            .await
            .unwrap();
        // Default trace loads only this run/tenant from the stores.
        let trace = service
            .trace_with_extras_as(
                "run-filter",
                TraceExtras::default(),
                Some(&Principal::new("tenant-a", "alice")),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(trace.conclusion.is_none());
        let operation_entries: Vec<_> = trace
            .entries
            .iter()
            .filter(|entry| entry.kind == crate::trace::TraceEntryKind::Operation)
            .collect();
        assert_eq!(operation_entries.len(), 1);
        assert!(operation_entries[0].summary.contains("op-own"));
        assert!(trace
            .pending_actions
            .iter()
            .any(|action| action.action_id == "operation:op-own"));
        assert!(!trace
            .pending_actions
            .iter()
            .any(|action| action.action_id == "operation:op-other-run"));
        assert!(!trace
            .pending_actions
            .iter()
            .any(|action| action.action_id == "operation:op-other-tenant"));

        // Caller-provided extras are filtered too: cross-run/tenant records
        // never enter the trace.
        let spoofed = TraceExtras {
            owner: None,
            operations: vec![record("op-spoof", "other-run", "tenant-b")],
            approvals: Vec::new(),
            evidence: vec![EvidenceReport::assemble(
                "other-run",
                "v1",
                None,
                ExecutionState::Confirmed,
                None,
                Vec::new(),
            )],
            max_text_bytes: 512,
        };
        let trace = service
            .trace_with_extras_as(
                "run-filter",
                spoofed,
                Some(&Principal::new("tenant-a", "alice")),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(trace.conclusion.is_none());
        assert!(trace
            .entries
            .iter()
            .all(|entry| entry.kind != crate::trace::TraceEntryKind::Operation));
        assert!(!trace
            .pending_actions
            .iter()
            .any(|action| action.action_id == "operation:op-spoof"));
    }

    #[tokio::test]
    async fn trace_extras_reject_foreign_evidence_scope_and_mixed_legacy_tenants() {
        use crate::evidence::{
            CheckStatus, EvidenceCheck, EvidenceReport, EvidenceReportStore, ExecutionState,
            MemoryEvidenceReportStore,
        };
        use crate::governance::{ApprovalSnapshot, ApprovalState};
        use crate::operations::{
            MemoryRemoteOperationStore, RemoteOperationRecord, RemoteOperationState,
        };

        let alice = Principal::new("tenant-a", "alice");
        let evidence_store: Arc<dyn EvidenceReportStore> =
            Arc::new(MemoryEvidenceReportStore::new());
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(EchoRunner),
            )
            .with_multi_tenant(true)
            .with_evidence_store(Arc::clone(&evidence_store)),
        );
        service
            .submit_with_id_as(&alice, "ev-run".to_string(), "task".to_string())
            .await
            .unwrap();
        let check = |id: &str| EvidenceCheck {
            check_id: id.to_string(),
            verifier_version: "v1".to_string(),
            required: true,
            status: CheckStatus::Passed,
            reason: None,
            evidence_refs: Vec::new(),
            target_version: "v1".to_string(),
            artifact_digest: None,
        };
        let stored = EvidenceReport::assemble(
            "ev-run",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![check("check")],
        );
        let scope = evidence_scope(Some(&alice.ownership()), None);
        evidence_store.save_scoped(&scope, &stored).await.unwrap();
        let fake = EvidenceReport::assemble(
            "ev-run",
            "v1",
            None,
            ExecutionState::Confirmed,
            None,
            vec![check("check"), check("forged")],
        );
        let trace = service
            .trace_with_extras_as(
                "ev-run",
                TraceExtras {
                    evidence: vec![fake],
                    ..TraceExtras::default()
                },
                Some(&alice),
            )
            .await
            .unwrap()
            .unwrap();
        // Forged evidence is dropped (verified report is still loaded from the store).
        let evidence_entries: Vec<_> = trace
            .entries
            .iter()
            .filter(|entry| entry.kind == crate::trace::TraceEntryKind::Evidence)
            .collect();
        assert_eq!(evidence_entries.len(), 1);
        assert!(evidence_entries[0].summary.contains("(1 checks)"));
        let trace = service
            .trace_with_extras_as(
                "ev-run",
                TraceExtras {
                    evidence: vec![stored],
                    ..TraceExtras::default()
                },
                Some(&alice),
            )
            .await
            .unwrap()
            .unwrap();
        let evidence_entries: Vec<_> = trace
            .entries
            .iter()
            .filter(|entry| entry.kind == crate::trace::TraceEntryKind::Evidence)
            .collect();
        assert_eq!(evidence_entries.len(), 1);
        assert!(evidence_entries[0].summary.contains("(1 checks)"));

        // Legacy ownerless run: with a principal tenant, records from another
        // tenant must not leak into the trace extras.
        let legacy = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
        .with_operation_store(Arc::new(MemoryRemoteOperationStore::new()));
        let run_id = legacy.submit("legacy".to_string()).await.unwrap();
        let now = epoch_ms();
        let make_op = |op: &str, tenant: &str| RemoteOperationRecord {
            operation_id: op.to_string(),
            tenant: tenant.to_string(),
            service: "remote".to_string(),
            run_id: run_id.clone(),
            params_hash: "hash".to_string(),
            verification: Default::default(),
            handle: None,
            state: RemoteOperationState::Unknown,
            owner_id: None,
            owner_fence: 0,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: now,
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: now,
        };
        let make_approval = |id: &str, tenant: &str| ApprovalSnapshot {
            approval_id: id.to_string(),
            tenant: tenant.to_string(),
            subject: "alice".to_string(),
            run_id: Some(run_id.clone()),
            action: "publish".to_string(),
            params_hash: "hash".to_string(),
            resource_id: "report".to_string(),
            resource_version: "v1".to_string(),
            policy_version: "p1".to_string(),
            operation_id: format!("op-{id}"),
            expires_at_ms: now + 60_000,
            state: ApprovalState::Pending,
            verdict: None,
            decided_by: None,
            consumed_by_operation_id: None,
            created_at_ms: 0,
            updated_at_ms: 0,
            revision: 0,
        };
        let trace = legacy
            .trace_with_extras_as(
                &run_id,
                TraceExtras {
                    operations: vec![
                        make_op("op-own", "tenant-a"),
                        make_op("op-foreign", "tenant-b"),
                    ],
                    approvals: vec![
                        make_approval("own", "tenant-a"),
                        make_approval("foreign", "tenant-b"),
                    ],
                    ..TraceExtras::default()
                },
                Some(&alice),
            )
            .await
            .unwrap()
            .unwrap();
        let summaries: Vec<_> = trace.entries.iter().map(|entry| &entry.summary).collect();
        assert!(summaries.iter().any(|summary| summary.contains("op-own")));
        assert!(!summaries
            .iter()
            .any(|summary| summary.contains("op-foreign")));
        assert!(summaries.iter().any(|summary| summary.contains("own")));
        assert!(!summaries.iter().any(|summary| summary.contains("foreign")));
    }
}
