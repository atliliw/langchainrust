//! Durable runs (0.35.0).
//!
//! A *run* is one logical agent execution. This module turns it into a
//! framework-level object: a stable id, an append-only event journal, a run
//! tree for sub-agents, and replay/fork/diff over the recorded events.
//!
//! # Ports, not databases
//!
//! The core defines [`RunJournal`] and
//! [`RunScheduler`] and ships only
//! dependency-free backends ([`MemoryRunJournal`],
//! [`FileRunJournal`],
//! [`InProcessScheduler`]). Database- or queue-backed
//! optional adapters; they are not part of the default build.
//!
//! # What a journal is *not*
//!
//! Tool de-duplication and crash recovery of side effects stay owned by
//! [`crate::reliable::ToolOperationStore`]. The journal records what happened
//! so a run can be audited, replayed and compared; it never overrides the
//! operation store's decision.

pub mod environment;
pub mod failpoint;
mod journal;
#[cfg(feature = "graph")]
mod langgraph;
pub mod policy;
mod scheduler;
#[cfg(feature = "sqlite-store")]
mod sqlite;

#[cfg(test)]
mod tests;

pub use environment::{
    branch_state, EnvironmentError, EnvironmentSnapshot, LocalWorkspaceAdapter, SnapshotPolicy,
    SnapshotStorageUsage, ToolStateEntry,
};
pub use failpoint::{Failpoint, FailpointError, FailpointHook, NoFailpoints};
pub use journal::{FileRunJournal, MemoryRunJournal};
#[cfg(feature = "graph")]
pub use langgraph::JournaledCheckpointer;
pub use policy::{
    DurablePolicy, RecordPolicy, RedactionField, Redactor, RetentionPolicy, UnknownContext,
    UnknownDecision, UnknownHandler, UnknownPolicy,
};
pub use scheduler::{
    InProcessScheduler, RunRequest, RunRequestStatus, RunScheduler, SchedulerError,
};
#[cfg(feature = "sqlite-store")]
pub use sqlite::{SqliteRunJournal, SqliteRunScheduler};

use crate::types::{AgentAction, AgentStep};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Lifecycle state of one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// The run is still executing.
    Running,
    /// The run finished with an answer.
    Succeeded,
    /// The run failed.
    Failed,
    /// The run paused for a decision (approval or unknown tool outcome).
    Paused,
    /// The run was cancelled by the caller.
    Cancelled,
    /// The recorded outcome could not be established.
    Unknown,
}

/// Outcome of one tool execution as recorded in the journal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOutcome {
    /// The tool returned an observation.
    Ok,
    /// The tool ran and returned an error.
    Error,
    /// The call was refused (approval, policy, or hook).
    Refused,
    /// The call was never executed.
    NotExecuted,
    /// The outcome could not be established.
    Unknown,
}

/// Outcome reported by a finished child run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChildStatus {
    /// The child produced a result.
    Succeeded,
    /// The child failed.
    Failed,
    /// The child's outcome is unknown.
    Unknown,
}

/// One recorded event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RunEventKind {
    /// The run started.
    RunStarted {
        /// Task input.
        input: String,
        /// Optional agent/worker class.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agent: Option<String>,
        /// Set when this run was forked from another run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fork_of: Option<String>,
    },
    /// A worker claimed the run with a fencing generation.
    RunClaimed {
        /// Worker that owns the lease.
        worker: String,
        /// Fencing generation returned by `claim`.
        fence: u64,
        /// Lease expiry (Unix ms). Fenced writes are rejected after it.
        #[serde(default)]
        expires_at_ms: u64,
    },
    /// One planning round decided an action, a batch, or the final answer.
    Plan {
        /// Zero-based iteration index.
        iteration: usize,
        /// Actions planned by the model (empty when `output` is set).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        actions: Vec<AgentAction>,
        /// Final answer, when the model finished.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
    },
    /// A tool call is about to run.
    ToolStarted {
        /// Provider or framework tool-call id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        /// Tool name.
        tool: String,
        /// Serialized input.
        input: String,
    },
    /// A tool call returned.
    ToolFinished {
        /// Provider or framework tool-call id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        /// Tool name.
        tool: String,
        /// Recorded outcome.
        outcome: ToolOutcome,
        /// Observation, when one was produced.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        observation: Option<String>,
        /// Error text, when one was produced.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// The step was folded into the model context.
    StepApplied {
        /// Exact action.
        action: AgentAction,
        /// Observation fed back to the model.
        observation: String,
        /// Whether a tool actually ran.
        executed: bool,
    },
    /// Approval was requested before a tool call.
    ApprovalRequested {
        /// Tool-call id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        /// Tool name.
        tool: String,
    },
    /// An approval decision was applied.
    ApprovalDecided {
        /// Tool-call id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        /// Whether the call was approved.
        approved: bool,
        /// Full decision, when recorded by 0.36.0 and later. Old journals have
        /// only `approved`, so reason/argument changes remain unknown.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decision: Option<crate::approval::ApprovalDecision>,
    },
    /// A child run was spawned.
    ChildSpawned {
        /// Child run id.
        child_run_id: String,
        /// Child agent/worker name.
        agent: String,
        /// Delegated task.
        task: String,
    },
    /// A child run finished.
    ChildFinished {
        /// Child run id.
        child_run_id: String,
        /// Child outcome.
        status: ChildStatus,
        /// Child output, when available.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
    },
    /// The run paused for an external decision.
    RunPaused {
        /// Reason.
        reason: String,
    },
    /// The run was cancelled by the caller. Terminal for recovery.
    RunCancelled {
        /// Reason.
        reason: String,
    },
    /// A paused run was explicitly resumed. Lifecycle event: a later resume
    /// marker returns the run to `Running`.
    RunResumed {
        /// Reason.
        reason: String,
    },
    /// The journal no longer holds recovery-complete data (redaction,
    /// truncation or pruning). Written by the append path when sanitization
    /// changes an event.
    RecoveryDataIncomplete {
        /// Reason.
        reason: String,
    },
    /// The run returned an answer.
    RunFinished {
        /// Final answer.
        output: String,
        /// Executed tool calls.
        #[serde(default)]
        tool_calls: usize,
        /// Reported tokens, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tokens: Option<usize>,
    },
    /// The run failed.
    RunFailed {
        /// Error text.
        error: String,
    },
    /// A user-defined annotation.
    Custom {
        /// Event name.
        name: String,
        /// Structured payload.
        payload: Value,
    },
}

/// An event before the journal assigns its sequence number.
#[derive(Debug, Clone)]
pub struct RunEventDraft {
    /// Run that owns the event.
    pub run_id: String,
    /// Root of the run tree.
    pub root_run_id: String,
    /// Direct parent run, when nested.
    pub parent_run_id: Option<String>,
    /// Event payload.
    pub event: RunEventKind,
}

impl RunEventDraft {
    /// Builds a draft for a run.
    pub fn new(
        run_id: impl Into<String>,
        root_run_id: impl Into<String>,
        parent_run_id: Option<String>,
        event: RunEventKind,
    ) -> Self {
        Self {
            run_id: run_id.into(),
            root_run_id: root_run_id.into(),
            parent_run_id,
            event,
        }
    }

    pub(crate) fn into_event(self, seq: u64) -> RunEvent {
        RunEvent {
            run_id: self.run_id,
            root_run_id: self.root_run_id,
            parent_run_id: self.parent_run_id,
            seq,
            at_ms: now_ms(),
            event: self.event,
        }
    }
}

/// One persisted event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunEvent {
    /// Run that owns the event.
    pub run_id: String,
    /// Root of the run tree.
    pub root_run_id: String,
    /// Direct parent run, when nested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_run_id: Option<String>,
    /// Monotonic sequence within the run.
    pub seq: u64,
    /// Wall-clock time (Unix ms).
    pub at_ms: u64,
    /// Event payload.
    pub event: RunEventKind,
}

/// Journal failure.
#[derive(Debug, thiserror::Error)]
pub enum JournalError {
    /// Storage failure.
    #[error("run journal I/O: {0}")]
    Io(String),
    /// Serialization failure.
    #[error("run journal serialization: {0}")]
    Serde(String),
    /// Backend contract failure.
    #[error("run journal backend: {0}")]
    Backend(String),
}

/// Returns `true` when `run_id` is a stable id accepted by the runtime and by
/// checkpoint recovery. Keep the two layers on one contract.
pub fn is_valid_run_id(run_id: &str) -> bool {
    !run_id.is_empty()
        && run_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Append-only event log for runs.
///
/// # Implementing a backend
///
/// The framework ships [`MemoryRunJournal`], [`FileRunJournal`] and (with the
/// `sqlite-store` feature) `SqliteRunJournal`. A shared database or object
/// store is application infrastructure: implement this trait against the store
/// you already operate. The contract is:
///
/// - `append` assigns the next `seq` for that run atomically and durably; two
///   concurrent writers must never receive the same sequence;
/// - `events` returns a run's events in ascending `seq` order;
/// - `list_runs` returns every run, oldest first;
/// - `prune` may drop old events but must keep the run readable;
/// - `unfinished_runs` defaults to `list_runs` filtered by status.
#[async_trait]
pub trait RunJournal: Send + Sync {
    /// Appends one event and returns it with its assigned `seq`.
    async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, JournalError>;
    /// Appends `draft` only when the run has no terminal event yet.
    ///
    /// Returns `None` when a terminal (`RunFinished` / `RunFailed` /
    /// `RunCancelled`) already exists. **Backends must implement this
    /// atomically**; the default fails closed so a backend that cannot provide
    /// the guarantee does not silently race.
    async fn append_if_no_terminal(
        &self,
        draft: RunEventDraft,
    ) -> Result<Option<RunEvent>, JournalError> {
        let _ = draft;
        Err(JournalError::Backend(
            "this journal backend does not implement an atomic terminal append".to_string(),
        ))
    }
    /// Appends an event only when the latest `RunClaimed` event carries `fence`
    /// and no terminal event exists. This binds a worker's write to its lease.
    async fn append_fenced(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        let _ = (draft, fence);
        Err(JournalError::Backend(
            "this journal backend does not implement fenced appends".to_string(),
        ))
    }
    /// Records a claim only when its fencing generation is newer than every
    /// claim already in the journal. Returns `None` for a stale worker.
    async fn append_claim(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        let _ = (draft, fence);
        Err(JournalError::Backend(
            "this journal backend does not implement claim fencing".to_string(),
        ))
    }
    /// Appends an integrity marker and its target event atomically under
    /// `fence`. Returns the target event, or `None` when the claim is stale.
    async fn append_fenced_pair(
        &self,
        marker: RunEventDraft,
        event: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        let _ = (marker, event, fence);
        Err(JournalError::Backend(
            "this journal backend does not implement atomic fenced pairs".to_string(),
        ))
    }
    /// Loads every event for a run in order.
    async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, JournalError>;
    /// Stable identifier of the backing store.
    ///
    /// Two handles with the same id refer to the same storage. The runtime uses
    /// it to verify that an executor and the run service share one journal
    /// (otherwise cancellation and recovery would read different histories).
    fn store_id(&self) -> String;
    /// Lists every run, oldest first.
    async fn list_runs(&self) -> Result<Vec<RunSummary>, JournalError>;
    /// Lists runs whose last event is not terminal.
    async fn unfinished_runs(&self) -> Result<Vec<RunSummary>, JournalError> {
        Ok(self
            .list_runs()
            .await?
            .into_iter()
            .filter(|summary| {
                summary.status == RunStatus::Running || summary.status == RunStatus::Unknown
            })
            .collect())
    }
    /// Keeps only the newest `keep` events for a run.
    ///
    /// Optional retention: the default is a no-op. Pruning drops replay
    /// history; callers opt in through
    /// [`RetentionPolicy::max_events_per_run`](crate::durable::RetentionPolicy).
    async fn prune(&self, _run_id: &str, _keep: usize) -> Result<(), JournalError> {
        Ok(())
    }
    /// Returns the first unused run id.
    fn new_run_id(&self) -> String {
        uuid::Uuid::new_v4().simple().to_string()
    }
}

/// Summary row for one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSummary {
    /// Run id.
    pub run_id: String,
    /// Root run id.
    pub root_run_id: String,
    /// Parent run id.
    pub parent_run_id: Option<String>,
    /// Derived status.
    pub status: RunStatus,
    /// First event time.
    pub started_at_ms: u64,
    /// Last event time.
    pub updated_at_ms: u64,
    /// Number of events.
    pub event_count: usize,
}

impl RunSummary {
    fn from_events(run_id: &str, events: &[RunEvent]) -> Option<Self> {
        let first = events.first()?;
        let last = events.last()?;
        Some(Self {
            run_id: run_id.to_string(),
            root_run_id: first.root_run_id.clone(),
            parent_run_id: first.parent_run_id.clone(),
            status: status_from_events(events),
            started_at_ms: first.at_ms,
            updated_at_ms: last.at_ms,
            event_count: events.len(),
        })
    }
}

pub(crate) fn is_terminal_kind(kind: &RunEventKind) -> bool {
    matches!(
        kind,
        RunEventKind::RunFinished { .. }
            | RunEventKind::RunFailed { .. }
            | RunEventKind::RunCancelled { .. }
    )
}

/// Fencing generation and expiry of the most recent claim, if any.
pub fn latest_claim(events: &[RunEvent]) -> Option<(u64, u64)> {
    events.iter().rev().find_map(|event| match &event.event {
        RunEventKind::RunClaimed {
            fence,
            expires_at_ms,
            ..
        } => Some((*fence, *expires_at_ms)),
        _ => None,
    })
}

/// Fencing generation of the most recent claim, if any.
pub fn latest_claim_fence(events: &[RunEvent]) -> Option<u64> {
    latest_claim(events).map(|(fence, _)| fence)
}

/// Returns `true` when the run has history that recovery would need to
/// rebuild. A run whose only events are `RunStarted` (and annotations) has
/// nothing to replay, so it can proceed even if its input was redacted.
pub fn has_recovery_history(events: &[RunEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event.event,
            RunEventKind::Plan { .. }
                | RunEventKind::ToolStarted { .. }
                | RunEventKind::ToolFinished { .. }
                | RunEventKind::StepApplied { .. }
                | RunEventKind::ChildSpawned { .. }
        )
    })
}

/// Reports whether a recorded event stream is complete enough to rebuild a
/// run. Empty histories are complete (the run has not started).
pub fn readiness_from_events(events: &[RunEvent]) -> RecoveryReadiness {
    let mut warnings = Vec::new();
    if events.is_empty() {
        // A not-yet-started run has no history to be incomplete about.
        return RecoveryReadiness {
            complete: true,
            warnings,
        };
    }
    if events.first().map(|event| event.seq) != Some(0) {
        warnings.push("journal was pruned: the first recorded event is not seq 0".to_string());
    }
    if !events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunStarted { .. }))
        && has_recovery_history(events)
    {
        // A journal that only contains a claim (crash before RunStarted) has
        // no history to rebuild; the queue's input can start it safely.
        warnings.push("run journal has no RunStarted event".to_string());
    }
    if events.windows(2).any(|pair| pair[1].seq != pair[0].seq + 1) {
        warnings.push("journal has sequence gaps: events were pruned".to_string());
    }
    if events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RecoveryDataIncomplete { .. }))
    {
        warnings.push(
            "journal contains redacted or truncated recovery data; a full replay is not possible"
                .to_string(),
        );
    }
    let truncated = events.iter().any(|event| {
        serde_json::to_string(&event.event)
            .map(|text| text.contains("[truncated]"))
            .unwrap_or(false)
    });
    if truncated {
        warnings.push("one or more payloads were truncated by retention".to_string());
    }
    RecoveryReadiness {
        complete: warnings.is_empty(),
        warnings,
    }
}

/// Derives a run's status from its event stream. Terminal events are sticky;
/// lifecycle events ignore later annotations. This is the single status
/// derivation used by `RunHandle`, summaries and the runtime.
pub fn status_from_events(events: &[RunEvent]) -> RunStatus {
    // Terminal state is sticky. Later annotations (a custom event, a child
    // result restored after the parent finished) must not flip a finished run
    // back to Running.
    if events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunFinished { .. }))
    {
        return RunStatus::Succeeded;
    }
    if events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunFailed { .. }))
    {
        return RunStatus::Failed;
    }
    if events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunCancelled { .. }))
    {
        return RunStatus::Cancelled;
    }
    lifecycle_status(events)
}

/// Derives status from lifecycle events only, ignoring annotations written
/// after them (custom events, integrity markers).
fn lifecycle_status(events: &[RunEvent]) -> RunStatus {
    for event in events.iter().rev() {
        match &event.event {
            RunEventKind::RunPaused { .. } => return RunStatus::Paused,
            RunEventKind::RunResumed { .. } => return RunStatus::Running,
            RunEventKind::Custom { .. }
            | RunEventKind::RecoveryDataIncomplete { .. }
            | RunEventKind::RunClaimed { .. } => {
                // Lease renewals and annotations do not change lifecycle state.
                continue;
            }
            _ => return RunStatus::Running,
        }
    }
    RunStatus::Unknown
}

/// Applies count-based retention while keeping run identity and terminal state.
///
/// Retain the newest `keep` events (at least one) along with markers
/// needed to reconstruct run identity, authorization and terminal status.
pub(crate) fn retain_events(mut events: Vec<RunEvent>, keep: usize) -> Vec<RunEvent> {
    let keep = keep.max(1);
    if events.len() <= keep {
        return events;
    }
    let first_started = events
        .iter()
        .find(|event| matches!(event.event, RunEventKind::RunStarted { .. }))
        .cloned();
    // Only real terminal states may define the run outcome. Integrity markers
    // and pause/resume events are annotations, not a successful end.
    let terminal = events
        .iter()
        .rev()
        .find(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        })
        .cloned();
    let incomplete = events
        .iter()
        .rev()
        .find(|event| matches!(event.event, RunEventKind::RecoveryDataIncomplete { .. }))
        .cloned();
    // Keep the first valid ownership after the last aborted admission. Losing
    // that record would make an owned run appear public to a single-tenant API.
    let ownership_aborted = events.iter().rev().find(|event| {
        matches!(&event.event, RunEventKind::Custom { name, .. } if name == "run_ownership_aborted")
    }).cloned();
    let ownership = events.iter().find(|event| {
        ownership_aborted.as_ref().is_none_or(|aborted| event.seq > aborted.seq)
            && matches!(&event.event, RunEventKind::Custom { name, payload }
                if name == "run_ownership" && ["tenant_id", "owner"].iter().all(|field|
                    payload.get(*field).and_then(Value::as_str).is_some_and(|value| !value.is_empty())))
    }).cloned();
    let mut retained: Vec<RunEvent> = events.drain(events.len() - keep..).collect();
    retained.extend([ownership_aborted, ownership].into_iter().flatten());
    if let Some(started) = first_started {
        if retained.first().map(|event| event.seq) != Some(started.seq) {
            retained.insert(0, started);
        }
    }
    if let Some(terminal) = terminal {
        if !retained.iter().any(|event| event.seq == terminal.seq) {
            retained.push(terminal);
        }
    }
    if let Some(incomplete) = incomplete {
        if !retained.iter().any(|event| event.seq == incomplete.seq) {
            retained.push(incomplete);
        }
    }
    retained.sort_by_key(|event| event.seq);
    retained.dedup_by_key(|event| event.seq);
    retained
}

/// Whether a journal is complete enough for replay/fork/recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReadiness {
    /// `false` when required history is missing or payloads were truncated.
    pub complete: bool,
    /// Human-readable reasons; empty when `complete`.
    pub warnings: Vec<String>,
}

/// A run reconstructed from its journal.
#[derive(Debug, Clone)]
pub struct ReplayedRun {
    /// Run id.
    pub run_id: String,
    /// Derived status.
    pub status: RunStatus,
    /// Steps in execution order.
    pub steps: Vec<AgentStep>,
    /// Final answer, when recorded.
    pub output: Option<String>,
    /// Every event.
    pub events: Vec<RunEvent>,
    /// Whether the journal is complete enough to trust as a full replay.
    pub complete: bool,
    /// Reasons the replay may be incomplete.
    pub warnings: Vec<String>,
}

/// One side of a divergence.
#[derive(Debug, Clone)]
pub struct RunDivergence {
    /// Sequence number where the runs differ.
    pub seq: u64,
    /// Left event (`None` when the left run ended first).
    pub left: Option<RunEvent>,
    /// Right event (`None` when the right run ended first).
    pub right: Option<RunEvent>,
}

/// Result of comparing two runs.
#[derive(Debug, Clone)]
pub struct RunDiff {
    /// Number of matching leading events.
    pub common_prefix: usize,
    /// Left event count.
    pub left_len: usize,
    /// Right event count.
    pub right_len: usize,
    /// First differing event.
    pub first_divergence: Option<RunDivergence>,
}

/// Handle to one durable run.
#[derive(Clone)]
pub struct RunHandle {
    journal: Arc<dyn RunJournal>,
    run_id: String,
    /// Optional policy applied to events appended through this handle.
    policy: Option<Arc<DurablePolicy>>,
}

impl std::fmt::Debug for RunHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RunHandle")
            .field("run_id", &self.run_id)
            .field("has_policy", &self.policy.is_some())
            .finish()
    }
}

impl RunHandle {
    /// Creates a handle for an existing or not-yet-started run.
    pub fn new(journal: Arc<dyn RunJournal>, run_id: impl Into<String>) -> Self {
        Self {
            journal,
            run_id: run_id.into(),
            policy: None,
        }
    }

    /// Applies a durable policy to events appended through this handle
    /// (redaction, truncation and record filtering for custom events).
    pub fn with_policy(mut self, policy: Arc<DurablePolicy>) -> Self {
        self.policy = Some(policy);
        self
    }

    fn with_optional_policy(mut self, policy: Option<Arc<DurablePolicy>>) -> Self {
        self.policy = policy;
        self
    }

    /// Returns the run id.
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Returns the journal backing this run.
    pub fn journal(&self) -> Arc<dyn RunJournal> {
        Arc::clone(&self.journal)
    }

    /// Appends an event using the identity recorded by the first event.
    pub async fn append(&self, event: RunEventKind) -> Result<RunEvent, JournalError> {
        let original = serde_json::to_string(&event).ok();
        let event = match &self.policy {
            Some(policy) => policy.sanitize(event),
            None => event,
        };
        let changed = original.is_some()
            && serde_json::to_string(&event).ok() != original
            && !matches!(
                event,
                RunEventKind::Custom { .. } | RunEventKind::RecoveryDataIncomplete { .. }
            );
        let events = self.journal.events(&self.run_id).await?;
        let (root, parent) = match events.first() {
            Some(first) => (first.root_run_id.clone(), first.parent_run_id.clone()),
            None => (self.run_id.clone(), None),
        };
        let appended = if changed {
            // Marker first: a crash after the marker but before the changed
            // event is conservative (false "incomplete"), never the reverse.
            self.journal
                .append(RunEventDraft::new(
                    self.run_id.clone(),
                    root.clone(),
                    parent.clone(),
                    RunEventKind::RecoveryDataIncomplete {
                        reason: "payload redacted or truncated".to_string(),
                    },
                ))
                .await?;
            self.journal
                .append(RunEventDraft::new(self.run_id.clone(), root, parent, event))
                .await?
        } else {
            self.journal
                .append(RunEventDraft::new(self.run_id.clone(), root, parent, event))
                .await?
        };
        Ok(appended)
    }

    /// Appends an event only if the live claim matches `fence`. Applies the
    /// same redaction/marker handling as [`RunHandle::append`].
    pub async fn append_fenced(
        &self,
        event: RunEventKind,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        let original = serde_json::to_string(&event).ok();
        let event = match &self.policy {
            Some(policy) => policy.sanitize(event),
            None => event,
        };
        let changed = original.is_some()
            && serde_json::to_string(&event).ok() != original
            && !matches!(
                event,
                RunEventKind::Custom { .. } | RunEventKind::RecoveryDataIncomplete { .. }
            );
        let events = self.journal.events(&self.run_id).await?;
        let (root, parent) = match events.first() {
            Some(first) => (first.root_run_id.clone(), first.parent_run_id.clone()),
            None => (self.run_id.clone(), None),
        };
        if changed {
            return self
                .journal
                .append_fenced_pair(
                    RunEventDraft::new(
                        self.run_id.clone(),
                        root.clone(),
                        parent.clone(),
                        RunEventKind::RecoveryDataIncomplete {
                            reason: "payload redacted or truncated".to_string(),
                        },
                    ),
                    RunEventDraft::new(self.run_id.clone(), root, parent, event),
                    fence,
                )
                .await;
        }
        self.journal
            .append_fenced(
                RunEventDraft::new(self.run_id.clone(), root, parent, event),
                fence,
            )
            .await
    }

    /// Returns the recorded root and parent ids for this run.
    pub async fn identity(&self) -> Result<Option<(String, Option<String>)>, JournalError> {
        let events = self.events().await?;
        Ok(events
            .first()
            .map(|event| (event.root_run_id.clone(), event.parent_run_id.clone())))
    }

    /// Returns the policy attached to this handle, if any.
    pub fn policy(&self) -> Option<Arc<DurablePolicy>> {
        self.policy.clone()
    }

    /// Loads every event.
    pub async fn events(&self) -> Result<Vec<RunEvent>, JournalError> {
        self.journal.events(&self.run_id).await
    }

    /// Returns the derived status.
    pub async fn status(&self) -> Result<RunStatus, JournalError> {
        Ok(status_from_events(&self.events().await?))
    }

    /// Returns the final answer, when recorded.
    pub async fn output(&self) -> Result<Option<String>, JournalError> {
        let events = self.events().await?;
        Ok(events.iter().rev().find_map(|event| match &event.event {
            RunEventKind::RunFinished { output, .. } => Some(output.clone()),
            RunEventKind::Plan {
                output: Some(output),
                ..
            } => Some(output.clone()),
            _ => None,
        }))
    }

    /// Reconstructs the applied steps.
    pub async fn steps(&self) -> Result<Vec<AgentStep>, JournalError> {
        Ok(self.replay().await?.steps)
    }

    /// Rebuilds the run without calling a model or a tool.
    pub async fn replay(&self) -> Result<ReplayedRun, JournalError> {
        let events = self.events().await?;
        let readiness = readiness_from_events(&events);
        let mut steps = Vec::new();
        let mut output = None;
        for event in &events {
            match &event.event {
                RunEventKind::StepApplied {
                    action,
                    observation,
                    ..
                } => steps.push(AgentStep::new(action.clone(), observation.clone())),
                RunEventKind::RunFinished { output: answer, .. } => {
                    output = Some(answer.clone());
                }
                RunEventKind::Plan {
                    output: Some(answer),
                    ..
                } => output = Some(answer.clone()),
                _ => {}
            }
        }
        Ok(ReplayedRun {
            run_id: self.run_id.clone(),
            status: status_from_events(&events),
            steps,
            output,
            events,
            complete: readiness.complete,
            warnings: readiness.warnings,
        })
    }

    /// Reports whether the journal is complete enough to replay, fork or resume.
    pub async fn recovery_readiness(&self) -> Result<RecoveryReadiness, JournalError> {
        Ok(readiness_from_events(&self.events().await?))
    }

    /// Creates a new run whose applied steps are copied from `from_seq`.
    ///
    /// The new run keeps the source root and points `parent_run_id` at the
    /// source run; callers can then drive it with a different prompt/model.
    pub async fn fork(&self, from_seq: u64) -> Result<RunHandle, JournalError> {
        let source = self.events().await?;
        let readiness = readiness_from_events(&source);
        if !readiness.complete {
            return Err(JournalError::Backend(format!(
                "cannot fork run '{}': {}",
                self.run_id,
                readiness.warnings.join("; ")
            )));
        }
        if source.is_empty() {
            return Err(JournalError::Backend(format!(
                "cannot fork run '{}': it has no recorded events",
                self.run_id
            )));
        }
        let last_seq = source.last().map(|event| event.seq).unwrap_or(0);
        if from_seq > last_seq {
            return Err(JournalError::Backend(format!(
                "cannot fork run '{}' at seq {from_seq}: the last event is seq {last_seq}",
                self.run_id
            )));
        }
        let first = source.first();
        let root = first
            .map(|event| event.root_run_id.clone())
            .unwrap_or_else(|| self.run_id.clone());
        let input = source
            .iter()
            .find_map(|event| match &event.event {
                RunEventKind::RunStarted { input, .. } => Some(input.clone()),
                _ => None,
            })
            .unwrap_or_default();
        let agent = source.iter().find_map(|event| match &event.event {
            RunEventKind::RunStarted { agent, .. } => agent.clone(),
            _ => None,
        });
        let parent = Some(self.run_id.clone());
        let forked_id = self.journal.new_run_id();
        self.journal
            .append(RunEventDraft::new(
                forked_id.clone(),
                root.clone(),
                parent.clone(),
                RunEventKind::RunStarted {
                    input,
                    agent,
                    fork_of: Some(self.run_id.clone()),
                },
            ))
            .await?;
        for event in source.iter().filter(|event| event.seq <= from_seq) {
            if matches!(
                event.event,
                RunEventKind::RunStarted { .. }
                    | RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunPaused { .. }
                    | RunEventKind::RunCancelled { .. }
                    | RunEventKind::RunResumed { .. }
                    | RunEventKind::RecoveryDataIncomplete { .. }
                    // Child references point at runs that are not copied by a
                    // fork; copying them would create dangling links.
                    | RunEventKind::ChildSpawned { .. }
                    | RunEventKind::ChildFinished { .. }
            ) {
                continue;
            }
            self.journal
                .append(RunEventDraft::new(
                    forked_id.clone(),
                    root.clone(),
                    parent.clone(),
                    event.event.clone(),
                ))
                .await?;
        }
        Ok(RunHandle::new(Arc::clone(&self.journal), forked_id)
            .with_optional_policy(self.policy.clone()))
    }

    /// Compares this run with another by event content.
    pub async fn diff(&self, other: &RunHandle) -> Result<RunDiff, JournalError> {
        let left = self.events().await?;
        let right = other.events().await?;
        let shared = left.len().min(right.len());
        let mut common_prefix = 0;
        for index in 0..shared {
            if comparable(&left[index].event) == comparable(&right[index].event) {
                common_prefix += 1;
            } else {
                return Ok(RunDiff {
                    common_prefix,
                    left_len: left.len(),
                    right_len: right.len(),
                    first_divergence: Some(RunDivergence {
                        seq: left[index].seq.min(right[index].seq),
                        left: Some(left[index].clone()),
                        right: Some(right[index].clone()),
                    }),
                });
            }
        }
        let first_divergence = if left.len() != right.len() {
            Some(RunDivergence {
                seq: shared as u64,
                left: left.get(shared).cloned(),
                right: right.get(shared).cloned(),
            })
        } else {
            None
        };
        Ok(RunDiff {
            common_prefix,
            left_len: left.len(),
            right_len: right.len(),
            first_divergence,
        })
    }

    /// Spawns a child run and records the spawn on both sides.
    pub async fn child(
        &self,
        agent: impl Into<String>,
        task: impl Into<String>,
    ) -> Result<RunHandle, JournalError> {
        let child_id = self.journal.new_run_id();
        self.child_with_id(child_id, agent, task).await
    }

    /// Spawns (or adopts) a child run with a caller-supplied stable id.
    ///
    /// Repeating the same logical delegation with the same id reuses the
    /// existing child run instead of creating a second one. A child whose
    /// journal is already non-empty is not restarted.
    pub async fn child_with_id(
        &self,
        child_id: impl Into<String>,
        agent: impl Into<String>,
        task: impl Into<String>,
    ) -> Result<RunHandle, JournalError> {
        let child_id = child_id.into();
        let agent = agent.into();
        let task = task.into();
        let events = self.events().await?;
        let root = events
            .first()
            .map(|event| event.root_run_id.clone())
            .unwrap_or_else(|| self.run_id.clone());

        let handle = RunHandle::new(Arc::clone(&self.journal), child_id.clone())
            .with_optional_policy(self.policy.clone());
        let already_spawned = events.iter().any(|event| {
            matches!(
                &event.event,
                RunEventKind::ChildSpawned { child_run_id, .. } if child_run_id == &child_id
            )
        });

        let child_events = self.journal.events(&child_id).await?;
        if child_events.is_empty() && !already_spawned {
            let started = RunEventKind::RunStarted {
                input: task.clone(),
                agent: Some(agent.clone()),
                fork_of: None,
            };
            let started = match &self.policy {
                Some(policy) => policy.sanitize(started),
                None => started,
            };
            self.journal
                .append(RunEventDraft::new(
                    child_id.clone(),
                    root.clone(),
                    Some(self.run_id.clone()),
                    started,
                ))
                .await?;
        }
        if !already_spawned {
            self.journal
                .append(RunEventDraft::new(
                    self.run_id.clone(),
                    root,
                    None,
                    RunEventKind::ChildSpawned {
                        child_run_id: child_id,
                        agent,
                        task,
                    },
                ))
                .await?;
        }
        Ok(handle)
    }

    /// Records a child run's completion on the parent.
    ///
    /// The child's own journal is closed first (unless it already has a
    /// terminal event), so a child spawned by an orchestrator is not left
    /// permanently "running" after the parent recorded its result.
    pub async fn finish_child(
        &self,
        child: &RunHandle,
        status: ChildStatus,
        output: Option<String>,
    ) -> Result<RunEvent, JournalError> {
        let parent_events = self.events().await?;
        if let Some(existing) = parent_events.iter().rev().find(|event| {
            matches!(
                &event.event,
                RunEventKind::ChildFinished { child_run_id, .. }
                    if child_run_id == &child.run_id
            )
        }) {
            return Ok(existing.clone());
        }
        let child_events = self.journal.events(&child.run_id).await?;
        let has_terminal = child_events.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            )
        });
        if !has_terminal {
            let (root, parent) = match child_events.first() {
                Some(first) => (first.root_run_id.clone(), first.parent_run_id.clone()),
                None => (self.run_id.clone(), Some(self.run_id.clone())),
            };
            let event = match status {
                ChildStatus::Succeeded => RunEventKind::RunFinished {
                    output: output.clone().unwrap_or_default(),
                    tool_calls: 0,
                    tokens: None,
                },
                ChildStatus::Failed => RunEventKind::RunFailed {
                    error: output
                        .clone()
                        .unwrap_or_else(|| "child run failed".to_string()),
                },
                ChildStatus::Unknown => RunEventKind::RunPaused {
                    reason: "child outcome unknown".to_string(),
                },
            };
            let event = match child.policy.as_ref().or(self.policy.as_ref()) {
                Some(policy) => policy.sanitize(event),
                None => event,
            };
            self.journal
                .append(RunEventDraft::new(
                    child.run_id.clone(),
                    root,
                    parent,
                    event,
                ))
                .await?;
        }
        self.append(RunEventKind::ChildFinished {
            child_run_id: child.run_id.clone(),
            status,
            output,
        })
        .await
    }

    /// Appends a user-defined event to this run.
    pub async fn append_custom(
        &self,
        name: impl Into<String>,
        payload: Value,
    ) -> Result<RunEvent, JournalError> {
        self.append(RunEventKind::Custom {
            name: name.into(),
            payload,
        })
        .await
    }
}

/// Returns a comparable view of an event kind: identity fields that change
/// between otherwise identical runs (`tool_call_id`) are dropped.
fn comparable(kind: &RunEventKind) -> Value {
    let mut value = serde_json::to_value(kind).unwrap_or(Value::Null);
    strip_identity(&mut value);
    value
}

fn strip_identity(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("tool_call_id");
            for nested in map.values_mut() {
                strip_identity(nested);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_identity(item);
            }
        }
        _ => {}
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}
