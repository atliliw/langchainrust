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
    RunEvent, RunEventDraft, RunEventKind, RunHandle, RunJournal, RunRequest, RunRequestStatus,
    RunScheduler, RunStatus,
};
use lc_agents::ChatBackend;
use lc_schema::Message;

use crate::progress::{progress_from_events, HandoffRecord, TaskProgress};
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

/// A factory that builds an [`AgentExecutor`] for a given durable run id.
///
/// The factory owns the journal, checkpointer and tool set. It should pass the
/// received `run_id` to `with_durable_run_id` (and use it as the checkpoint
/// thread id) so a restarted worker resumes the same run instead of starting a
/// new one.
pub type AgentExecutorFactory =
    Arc<dyn Fn(&str) -> Result<Arc<lc_agents::AgentExecutor>, String> + Send + Sync>;

/// Adapts an [`AgentExecutor`] into a [`RunRunner`].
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
    journal: Arc<dyn RunJournal>,
    scheduler: Arc<dyn RunScheduler>,
    runner: Arc<dyn RunRunner>,
    worker: String,
    lease: Duration,
    policy: Arc<lc_agents::durable::DurablePolicy>,
    evidence: Arc<dyn crate::evidence::EvidenceReportStore>,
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
            journal,
            scheduler,
            runner,
            worker: format!("worker-{}", uuid_like()),
            lease: Duration::from_secs(60),
            policy: Arc::new(lc_agents::durable::DurablePolicy::default()),
            evidence: Arc::new(crate::evidence::MemoryEvidenceReportStore::new()),
            approvals: None,
            operations: None,
            trace_actions: Mutex::new(HashMap::new()),
            trace_owner: None,
            trusted_actor_header: None,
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

    /// Enqueues a run and returns its id.
    pub async fn submit(&self, input: String) -> Result<String, RunError> {
        let run_id = self.journal.new_run_id();
        self.submit_with_id(run_id.clone(), input).await?;
        Ok(run_id)
    }

    /// Enqueues a run with a caller-supplied id.
    pub async fn submit_with_id(&self, run_id: String, input: String) -> Result<(), RunError> {
        self.enqueue_run(run_id, input, None).await
    }

    /// Enqueues a run whose runner receives a bounded handoff prompt before the
    /// original task input. The recorded `RunStarted.input` stays original.
    pub async fn submit_handoff(
        &self,
        input: String,
        handoff: &HandoffRecord,
        max_bytes: usize,
    ) -> Result<String, RunError> {
        let run_id = self.journal.new_run_id();
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run(run_id.clone(), input, Some(context))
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
        let context = handoff.render_for_prompt(max_bytes);
        self.enqueue_run(run_id, input, Some(context)).await
    }

    async fn enqueue_run(
        &self,
        run_id: String,
        input: String,
        context: Option<String>,
    ) -> Result<(), RunError> {
        if !lc_agents::durable::is_valid_run_id(&run_id) {
            return Err(RunError::Scheduler(format!("invalid run id: {run_id:?}")));
        }
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id.clone());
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
            return Err(RunError::Duplicate(run_id));
        }
        let inserted = self
            .scheduler
            .enqueue_if_absent(RunRequest::new(run_id.clone(), input).with_context(context))
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        if !inserted {
            return Err(RunError::Duplicate(run_id));
        }
        Ok(())
    }

    /// Cancels a run: persists a terminal cancellation event and cancels its queue
    /// entry. A cancelled run is never re-enqueued by `recover_unfinished`.
    pub async fn cancel(&self, run_id: &str) -> Result<(), RunError> {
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
                handle
                    .append_custom(
                        "pause_requested",
                        json!({"reason": "pause requested by caller"}),
                    )
                    .await
                    .map_err(|error| RunError::Journal(error.to_string()))?;
                if !self.runner.request_pause(run_id) {
                    // The runner cannot pause cooperatively: clear the durable
                    // intent so a later worker does not pause the run.
                    let _ = handle
                        .append_custom(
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
        // claim after `resume` returns, so it always sees `RunResumed`.
        handle
            .append(RunEventKind::RunResumed {
                reason: "resumed by caller".to_string(),
            })
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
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
                                return Err(RunError::Scheduler(format!(
                                    "journal claim for run '{run_id}' was lost; stopping"
                                )));
                            }
                        }
                        Ok(None) => {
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
                            matches!(event, RunEventKind::RunFinished { .. })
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
                            matches!(event, RunEventKind::RunFailed { .. })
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
                } else if !has_terminal && !last_paused {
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
                            matches!(event, RunEventKind::RunCancelled { .. })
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
    pub async fn recover_unfinished(&self) -> Result<usize, RunError> {
        let runs = self
            .journal
            .unfinished_runs()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let mut recovered = 0;
        for summary in runs {
            let events = self
                .journal
                .events(&summary.run_id)
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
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
            if let Some(agent) = scheduled.and_then(|request| request.agent) {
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

    /// Returns the recorded events for one run.
    pub async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, RunError> {
        RunHandle::new(Arc::clone(&self.journal), run_id)
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    /// Returns the queue state, run status and output.
    pub async fn inspect(&self, run_id: &str) -> Result<Option<serde_json::Value>, RunError> {
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id);
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        let status = run_status(&events);
        let output = handle
            .output()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let progress = progress_from_events(run_id, &events, queue.as_ref());
        Ok(Some(json!({
            "run_id": run_id,
            "status": status_name(status),
            "output": output,
            "queue": queue_name(queue),
            "event_count": events.len(),
            "phase": progress.phase,
            "progress": progress,
        })))
    }

    /// Rebuilds the task progress view from the journal and queue state.
    pub async fn progress(&self, run_id: &str) -> Result<Option<TaskProgress>, RunError> {
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        let events = RunHandle::new(Arc::clone(&self.journal), run_id)
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        Ok(Some(progress_from_events(run_id, &events, queue.as_ref())))
    }

    /// Rebuilds progress and applies external checkpoint/workspace/tool-state
    /// recovery facts supplied by the executor or host.
    pub async fn progress_with_recovery(
        &self,
        run_id: &str,
        facts: &crate::progress::RecoveryFacts,
    ) -> Result<Option<TaskProgress>, RunError> {
        let Some(mut progress) = self.progress(run_id).await? else {
            return Ok(None);
        };
        progress.apply_recovery_facts(facts);
        Ok(Some(progress))
    }

    /// Builds a version-0 handoff snapshot from the current progress.
    ///
    /// Persist it through a [`crate::progress::HandoffStore`] to assign a
    /// version and make it available to another executor.
    pub async fn handoff(
        &self,
        run_id: &str,
        constraints: Vec<String>,
    ) -> Result<Option<HandoffRecord>, RunError> {
        Ok(self
            .progress(run_id)
            .await?
            .map(|progress| HandoffRecord::from_progress(&progress, constraints)))
    }

    /// Builds the read-only trace view for a run from its journal events and
    /// configured evidence/approval/operation stores.
    ///
    /// Returns `None` when the run has no events and no queue entry.
    pub async fn trace(&self, run_id: &str) -> Result<Option<TraceView>, RunError> {
        self.trace_with_extras(run_id, TraceExtras::default()).await
    }

    /// Builds a trace view and fills any empty context slices from the stores
    /// configured on this service. Caller-provided context is preserved.
    pub async fn trace_with_extras(
        &self,
        run_id: &str,
        mut extras: TraceExtras,
    ) -> Result<Option<TraceView>, RunError> {
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        let events = self.events(run_id).await?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        if extras.owner.is_none() {
            extras.owner = self.trace_owner.clone();
        }
        if extras.operations.is_empty() {
            if let Some(store) = &self.operations {
                let mut operations = store
                    .list()
                    .await
                    .map_err(|error| RunError::TraceContext(error.to_string()))?;
                operations.retain(|record| record.run_id == run_id);
                extras.operations = operations;
            }
        }
        if extras.approvals.is_empty() {
            if let Some(store) = &self.approvals {
                let operation_ids: HashSet<&str> = extras
                    .operations
                    .iter()
                    .filter(|record| !record.operation_id.is_empty())
                    .map(|record| record.operation_id.as_str())
                    .collect();
                let mut approvals = store
                    .list()
                    .await
                    .map_err(|error| RunError::TraceContext(error.to_string()))?;
                approvals.retain(|approval| {
                    approval.run_id.as_deref() == Some(run_id)
                        || (!approval.operation_id.is_empty()
                            && operation_ids.contains(approval.operation_id.as_str()))
                });
                extras.approvals = approvals;
            }
        }
        extras
            .operations
            .sort_by(|left, right| left.operation_id.cmp(&right.operation_id));
        extras
            .approvals
            .sort_by(|left, right| left.approval_id.cmp(&right.approval_id));
        if extras.evidence.is_empty() {
            if let Some(report) = self
                .evidence
                .load(run_id)
                .await
                .map_err(|error| RunError::Evidence(error.to_string()))?
            {
                extras.evidence.push(report);
            }
        }
        Ok(Some(build_trace_with_queue(
            run_id,
            &events,
            queue.as_ref(),
            &extras,
        )))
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
        if matches!(
            run_status(&events),
            RunStatus::Succeeded | RunStatus::Failed | RunStatus::Cancelled
        ) {
            return Err(RunError::Configuration(format!(
                "run '{run_id}' is already terminal; input cannot be submitted"
            )));
        }
        let normalized_request_id = request_id.filter(|value| !value.trim().is_empty());
        if let Some(request_id) = normalized_request_id {
            if let Some(existing) = events.iter().rev().find(|event| match &event.event {
                RunEventKind::Custom { name, payload } if name == "task_input_provided" => {
                    payload
                        .get("request_id")
                        .and_then(serde_json::Value::as_str)
                        == Some(request_id)
                }
                _ => false,
            }) {
                return Ok(existing.clone());
            }
            let progress = progress_from_events(run_id, &events, queue.as_ref());
            if let Some(question) = &progress.open_question {
                if !question.request_id.is_empty() && question.request_id != request_id {
                    return Err(RunError::Configuration(format!(
                        "request id '{request_id}' does not match open question '{}'",
                        question.request_id
                    )));
                }
            }
        }
        handle
            .append_custom(
                "task_input_provided",
                json!({
                    "request_id": normalized_request_id.unwrap_or(""),
                    "value": value,
                }),
            )
            .await
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    /// Persists an evidence report for a run.
    pub async fn save_evidence_report(
        &self,
        report: &crate::evidence::EvidenceReport,
    ) -> Result<(), RunError> {
        let report = report.clone().reclassified();
        self.evidence
            .save(&report)
            .await
            .map_err(|error| RunError::Evidence(error.to_string()))
    }

    /// Loads the last persisted evidence report for a run.
    pub async fn evidence_report(
        &self,
        run_id: &str,
    ) -> Result<Option<crate::evidence::EvidenceReport>, RunError> {
        self.evidence
            .load(run_id)
            .await
            .map_err(|error| RunError::Evidence(error.to_string()))
    }

    async fn trace_action_result(
        &self,
        run_id: &str,
        request_id: &str,
        expected_action_id: &str,
        expected_value: &str,
    ) -> Result<Option<TraceActionResult>, RunError> {
        let events = self.events(run_id).await?;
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
        let events = self.events(run_id).await?;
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
            TracePendingKind::AnswerInput => {
                let request_id =
                    (pending.target_id.as_str() != "pending").then_some(pending.target_id.as_str());
                self.submit_input(run_id, request_id, value)
                    .await
                    .map(|_| ())
            }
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
                let journal_pending = self.events(run_id).await?.iter().any(|event| {
                    matches!(
                        &event.event,
                        RunEventKind::ApprovalRequested {
                            tool_call_id: Some(id),
                            ..
                        } if id == &pending.target_id
                    )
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

async fn submit(State(service): State<Arc<RunService>>, Json(body): Json<SubmitBody>) -> Response {
    let result = match body.run_id {
        Some(run_id) => service
            .submit_with_id(run_id.clone(), body.input)
            .await
            .map(|()| run_id),
        None => service.submit(body.input).await,
    };
    match result {
        Ok(run_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "queued"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show(State(service): State<Arc<RunService>>, Path(run_id): Path<String>) -> Response {
    match service.inspect(&run_id).await {
        Ok(Some(value)) => (StatusCode::OK, Json(value)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn list_events(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.events(&run_id).await {
        Ok(events) => (StatusCode::OK, Json(events)).into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_progress(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.progress(&run_id).await {
        Ok(Some(progress)) => (StatusCode::OK, Json(progress)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_handoff(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.handoff(&run_id, Vec::new()).await {
        Ok(Some(handoff)) => (StatusCode::OK, Json(handoff)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_trace(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.trace(&run_id).await {
        Ok(Some(trace)) => (StatusCode::OK, Json(trace)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_trace_text(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.trace(&run_id).await {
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
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_trace_html(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.trace(&run_id).await {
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
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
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
    // Only a host-configured trusted header can carry an actor identity; the
    // client-supplied `x-run-actor` convention is not trusted by default.
    let trusted_actor = service
        .trusted_actor_header
        .as_deref()
        .and_then(|header| headers.get(header))
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);

    // Serialize actions per run and read the trace *inside* the lock so two
    // concurrent requests with the same old expected_version cannot both pass.
    let log_arc = service.trace_action_log(&run_id).await;
    let mut log = log_arc.lock().await;
    let trace = match service
        .trace_with_extras(&run_id, TraceExtras::default())
        .await
    {
        Ok(Some(trace)) => trace,
        Ok(None) => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": "run not found"})),
            )
                .into_response()
        }
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": error.to_string()})),
            )
                .into_response()
        }
    };
    let actor = match (&trace.owner, trusted_actor) {
        (Some(owner), Some(actor)) if owner == &actor => actor,
        (None, Some(actor)) => actor,
        (None, None) => "http-client".to_string(),
        (Some(_), None) | (Some(_), Some(_)) => {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"error": "action rejected: unauthorized"})),
            )
                .into_response()
        }
    };
    // The journal is the durable idempotency record across service restarts.
    match service
        .trace_action_result(&run_id, &form.request_id, &form.action_id, &form.value)
        .await
    {
        Ok(Some(mut existing)) => {
            existing.status = TraceActionStatus::Duplicate;
            existing.channel = channel;
            return (StatusCode::OK, Json(existing)).into_response();
        }
        Ok(None) => {}
        Err(RunError::Configuration(error)) => {
            return (StatusCode::CONFLICT, Json(json!({"error": error}))).into_response()
        }
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": error.to_string()})),
            )
                .into_response()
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
        return (StatusCode::OK, Json(result)).into_response();
    }
    let Some(pending) = pending else {
        log.rollback(&form.request_id);
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "pending action disappeared before dispatch"})),
        )
            .into_response();
    };
    if let Err(error) = service
        .apply_trace_action(&run_id, &actor, &pending, &form.value)
        .await
    {
        log.rollback(&form.request_id);
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": error.to_string()})),
        )
            .into_response();
    }
    let current_version = match service.trace(&run_id).await {
        Ok(Some(trace)) => trace.version,
        Ok(None) => result.resulting_version.saturating_sub(1),
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": error.to_string()})),
            )
                .into_response()
        }
    };
    let resulting_version = current_version.saturating_add(1);
    if let Err(error) = service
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
        .await
    {
        // The side effect already happened. Keep the in-memory result so a
        // retry with the same request_id is a duplicate instead of re-applying.
        log.update_result_version(&form.request_id, current_version);
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": format!("action applied but audit record failed: {error}")
            })),
        )
            .into_response();
    }
    let mut result = result;
    result.resulting_version = resulting_version;
    log.update_result_version(&form.request_id, resulting_version);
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
    Json(body): Json<InputBody>,
) -> Response {
    match service
        .submit_input(&run_id, body.request_id.as_deref(), &body.value)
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
        Err(error) => (
            StatusCode::CONFLICT,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show_report(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.evidence_report(&run_id).await {
        Ok(Some(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "evidence report not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn save_report(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    Json(mut report): Json<crate::evidence::EvidenceReport>,
) -> Response {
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
    report = report.reclassified();
    match service.save_evidence_report(&report).await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"run_id": run_id, "conclusion": report.conclusion})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn cancel_run(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.cancel(&run_id).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "cancelled"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn pause_run(State(service): State<Arc<RunService>>, Path(run_id): Path<String>) -> Response {
    match service.pause(&run_id).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "paused"})),
        )
            .into_response(),
        Err(RunError::NotFound(_)) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::CONFLICT,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn resume_run(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.resume(&run_id).await {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "queued"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct StreamParams {
    #[serde(default)]
    after: Option<u64>,
}

async fn stream_events(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
    Query(params): Query<StreamParams>,
    headers: HeaderMap,
) -> Sse<ReceiverStream<Result<Event, Infallible>>> {
    let mut after = params.after;
    if let Some(last) = headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
    {
        after = Some(after.map_or(last, |after| after.max(last)));
    }
    let (tx, rx) = mpsc::channel(64);
    tokio::spawn(async move {
        loop {
            let events = match service.events(&run_id).await {
                Ok(events) => events,
                Err(error) => {
                    let _ = tx
                        .send(Ok(Event::default().event("error").data(error.to_string())))
                        .await;
                    return;
                }
            };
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
                let data = serde_json::to_string(&event).unwrap_or_default();
                if tx
                    .send(Ok(Event::default()
                        .id(event.seq.to_string())
                        .event("run_event")
                        .data(data)))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            if terminal || tx.is_closed() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    });
    Sse::new(ReceiverStream::new(rx))
}

/// HTTP routes for the run service.
pub fn router(service: Arc<RunService>) -> Router {
    Router::new()
        .route("/v1/runs", post(submit))
        .route("/v1/runs/{run_id}", get(show))
        .route("/v1/runs/{run_id}/events", get(list_events))
        .route("/v1/runs/{run_id}/events/stream", get(stream_events))
        .route("/v1/runs/{run_id}/progress", get(show_progress))
        .route("/v1/runs/{run_id}/handoff", get(show_handoff))
        .route("/v1/runs/{run_id}/trace", get(show_trace))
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
        struct SlowRunner;
        #[async_trait]
        impl RunRunner for SlowRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                tokio::time::sleep(Duration::from_millis(120)).await;
                Ok("slow".to_string())
            }
        }

        let scheduler = Arc::new(InProcessScheduler::new());
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                scheduler.clone(),
                Arc::new(SlowRunner),
            )
            .with_lease(Duration::from_millis(60)),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        let processing = tokio::spawn({
            let service = Arc::clone(&service);
            async move { service.process_one().await }
        });
        tokio::time::sleep(Duration::from_millis(90)).await;
        assert!(
            scheduler
                .claim("other-worker", Duration::from_millis(60))
                .await
                .unwrap()
                .is_none(),
            "the lease must stay alive while the runner is executing"
        );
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
            tokio::time::sleep(Duration::from_millis(50)).await;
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
        struct SlowRunner;
        #[async_trait]
        impl RunRunner for SlowRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                tokio::time::sleep(Duration::from_millis(300)).await;
                Ok("too late".to_string())
            }
        }

        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                Arc::new(InProcessScheduler::new()),
                Arc::new(SlowRunner),
            )
            .with_lease(Duration::from_millis(60)),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        let worker = tokio::spawn({
            let service = Arc::clone(&service);
            async move { service.process_one().await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        service.cancel(&run_id).await.unwrap();

        let result = worker.await.unwrap();
        assert!(matches!(result, Err(RunError::Cancelled(_))));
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
        assert!(service.events("does-not-exist").await.unwrap().is_empty());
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
        tokio::time::sleep(Duration::from_millis(30)).await;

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
}
