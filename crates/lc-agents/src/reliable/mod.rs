//! Reliable tool execution (0.34.0).
//!
//! Provides the building blocks for reliable tool execution:
//!
//! - a stable operation id derived from the run and tool-call id;
//! - a persisted state machine (`Prepared` → `InFlight` → terminal);
//! - an opt-in query/reconcile contract on [`lc_core::tools::BaseTool`];
//! - in-memory, file-backed and SQLite-backed stores, an atomic claim with a
//!   lease heartbeat, and an operator resolution path for unknown/needs-review
//!   operations.
//!
//! Ordinary tools never enter this module. A tool opts in by returning
//! [`lc_core::tools::ToolReliability::Idempotent`] or
//! [`lc_core::tools::ToolReliability::Recoverable`] from
//! [`lc_core::tools::BaseTool::reliability`].
//!
//! The memory store is for tests; [`crate::reliable::FileToolOperationStore`]
//! is the single-machine durable backend; [`crate::reliable::SqliteToolOperationStore`]
//! (feature `sqlite-store`) supports multiple local processes on one host. A
//! backend can implement [`crate::reliable::ToolOperationStore`] without
//! changing the tool contract.

mod executor;
#[cfg(feature = "sqlite-store")]
mod sqlite_store;
mod store;

#[cfg(test)]
mod tests;

pub use executor::{
    execute_reliable, operation_id_for, operation_input_hash, resolve_operation,
    OperationResolution,
};
#[cfg(feature = "sqlite-store")]
pub use sqlite_store::SqliteToolOperationStore;
pub use store::{FileToolOperationStore, MemoryToolOperationStore};

use async_trait::async_trait;
use lc_core::tools::{ToolError, ToolOperationContext};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Persistent state of one logical tool operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOperationState {
    /// Intent persisted; no external call has been made yet.
    Prepared,
    /// The executor is about to call, or is calling, the tool.
    InFlight,
    /// A result is persisted.
    Succeeded,
    /// A definite failure is persisted.
    Failed,
    /// The tool may have run, but the outcome could not be confirmed.
    Unknown,
    /// Automatic recovery is unsafe; an operator must decide.
    NeedsReview,
}

impl ToolOperationState {
    /// Stable SQL/index spelling; kept in sync with the serde rename.
    #[cfg(feature = "sqlite-store")]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Prepared => "prepared",
            Self::InFlight => "in_flight",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Unknown => "unknown",
            Self::NeedsReview => "needs_review",
        }
    }
}

/// One persisted tool operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OperationRecord {
    /// Stable operation id shared by every attempt.
    pub operation_id: String,
    /// Run/trace that owns the operation.
    pub run_id: String,
    /// Tool name at execution time.
    pub tool_name: String,
    /// Model/tool-call id that identifies the logical call.
    pub tool_call_id: String,
    /// Hash of the exact input; a changed input under the same id is rejected.
    pub input_hash: String,
    /// Exact serialized input, persisted so a resumed agent can retry or query
    /// the tool after the original process is gone. Callers must redact secrets
    /// before opting a tool in; the record store retains this value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// Current state.
    pub state: ToolOperationState,
    /// Persisted success observation.
    pub observation: Option<String>,
    /// Persisted failure/unknown detail (already redacted by the caller/tool).
    pub error: Option<String>,
    /// Current owner (worker) for in-flight execution.
    pub owner: Option<String>,
    /// When the current owner's claim expires (Unix ms), if any.
    pub owner_expires_at_ms: Option<u64>,
    /// Number of execution attempts.
    pub attempts: u32,
    /// When the operation was first prepared (Unix ms). Never updated.
    ///
    /// Records written before 0.35.0 deserialize as `0` (unknown), and an
    /// unknown age is treated as unsafe to retry.
    #[serde(default)]
    pub first_attempt_at_ms: u64,
    /// Last instant (Unix ms) at which retrying with the same operation id is
    /// still safe, computed once when the first attempt starts:
    /// first attempt + [`lc_core::tools::BaseTool::idempotency_window`] minus
    /// the safety margin.
    ///
    /// The deadline is frozen on the record so a later config, code or
    /// provider-documentation change cannot retroactively stretch or shrink a
    /// key that was already sent. `None` means the tool declared no window at
    /// the first attempt (or the record predates this field); recovery refuses
    /// the retry when the tool declares a window but no deadline was stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_deadline_at_ms: Option<u64>,
    /// Optimistic-concurrency version. `compare_and_swap` sets the next version.
    pub version: u64,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
}

/// Store failure (I/O, version conflict, unavailable backend).
#[derive(Debug, thiserror::Error)]
pub enum OperationStoreError {
    /// Backend/storage failure.
    #[error("operation store backend error: {0}")]
    Backend(String),
    /// The requested operation does not exist.
    #[error("operation not found: {0}")]
    NotFound(String),
}

/// Persistence contract for reliable tool operations.
///
/// Implementations must make `create`, `claim` and `compare_and_swap` atomic. A
/// durable backend should also provide crash recovery, ownership leases and
/// retention; the bundled [`MemoryToolOperationStore`] is process-local.
///
/// A multi-host backend is application infrastructure: implement this trait
/// against the database you already operate, and enforce fencing with a
/// conditional update or an equivalent server-side check. The framework ships
/// memory, file and (with `sqlite-store`) single-machine SQLite backends only.
#[async_trait]
pub trait ToolOperationStore: Send + Sync {
    /// Loads one operation, if present.
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError>;

    /// Inserts a new record. Returns `false` when the id already exists.
    async fn create(&self, record: OperationRecord) -> Result<bool, OperationStoreError>;

    /// Replaces a record only when its current version is `expected_version`.
    async fn compare_and_swap(
        &self,
        expected_version: u64,
        next: OperationRecord,
    ) -> Result<bool, OperationStoreError>;

    /// Claims the operation for `owner` unless another live owner holds it.
    async fn claim(&self, operation_id: &str, owner: &str) -> Result<bool, OperationStoreError>;

    /// Lease duration used by the executor's claim heartbeat.
    ///
    /// The executor renews the claim at one third of this interval while a tool
    /// is running, so a tool longer than the lease is not taken over by a second
    /// worker. Durable backends should use the same value for their row lease.
    fn claim_ttl(&self) -> Duration {
        Duration::from_secs(60)
    }

    /// Releases the operation if `owner` still holds it.
    async fn release(&self, operation_id: &str, owner: &str) -> Result<(), OperationStoreError>;

    /// Lists non-terminal operations for a run (operator/recovery tooling).
    async fn unfinished_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError>;

    /// Lists every operation for a run, including terminal results that may
    /// not yet be present in the agent's checkpoint steps.
    ///
    /// Implementations must include `Succeeded`/`Failed` records so a crash
    /// between the tool and the checkpoint append can still be reconciled.
    /// The default fails closed because listing only unfinished records could
    /// cause an already completed side effect to be executed again.
    async fn operations_for_run(
        &self,
        _run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        Err(OperationStoreError::Backend(
            "operation store does not support listing all run operations".to_string(),
        ))
    }
}

/// Why the executor refused to reuse an operation id.
///
/// A refusal is a conservative decision: the framework cannot prove that the
/// provider still de-duplicates the original request. Applications can use
/// [`RetryRefusalReason::as_str`] as a stable metric label; the framework does
/// not aggregate or report these counts itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RetryRefusalReason {
    /// The stored retry deadline has passed.
    DeadlinePassed,
    /// The tool declares an idempotency window, but the record has no stored
    /// deadline (a record written before 0.36.0, or a hand-built record).
    MissingDeadline,
    /// `first_attempt_at_ms` is in the future: the clock moved backwards.
    FirstAttemptInFuture,
}

impl RetryRefusalReason {
    /// Stable, machine-readable code suitable for logs and metric labels.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeadlinePassed => "deadline_passed",
            Self::MissingDeadline => "missing_deadline",
            Self::FirstAttemptInFuture => "first_attempt_in_future",
        }
    }
}

/// Evidence for one refused idempotent retry.
///
/// The executor returns [`ReliableExecutionError::RetryRefused`] with this value
/// instead of a plain message so callers can count refusals without parsing
/// English text. The persisted record keeps only the human-readable
/// [`fmt::Display`] form in its error note.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryRefused {
    /// Stable operation id whose retry was refused.
    pub operation_id: String,
    /// Run that owns the operation.
    pub run_id: String,
    /// Tool name at execution time.
    pub tool_name: String,
    /// Why the retry was refused.
    pub reason: RetryRefusalReason,
    /// First attempt timestamp stored on the record (Unix ms; `0` means unknown).
    pub first_attempt_at_ms: u64,
    /// Deadline frozen on the record at the first attempt (Unix ms).
    pub retry_deadline_at_ms: Option<u64>,
    /// Instant at which recovery evaluated the record (Unix ms).
    pub now_ms: u64,
}

impl fmt::Display for RetryRefused {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.reason {
            RetryRefusalReason::FirstAttemptInFuture => write!(
                formatter,
                "operation {} first-attempt timestamp is in the future; clock moved \
                 backwards, refusing an idempotent retry",
                self.operation_id
            ),
            RetryRefusalReason::DeadlinePassed => match self.retry_deadline_at_ms {
                Some(deadline) => write!(
                    formatter,
                    "operation {} retry deadline {deadline} ms has passed (now \
                     {} ms); the provider may no longer de-duplicate the \
                     original id",
                    self.operation_id, self.now_ms
                ),
                None => write!(
                    formatter,
                    "operation {} retry deadline has passed (now {} ms); the \
                     provider may no longer de-duplicate the original id",
                    self.operation_id, self.now_ms
                ),
            },
            RetryRefusalReason::MissingDeadline => write!(
                formatter,
                "operation {} has no stored retry deadline although the tool \
                 declares an idempotency window; refusing an idempotent retry \
                 with an unknown key age",
                self.operation_id
            ),
        }
    }
}

/// Failure from the reliable executor.
#[derive(Debug)]
#[non_exhaustive]
pub enum ReliableExecutionError {
    /// A tool failure. `definitely_not_executed` is true only when the tool
    /// contract proves no external side effect happened; otherwise the caller
    /// must treat the outcome as unknown.
    Tool {
        /// Sanitized tool error.
        error: ToolError,
        /// Whether the error proves the tool never reached its side effect.
        definitely_not_executed: bool,
    },
    /// The tool may have run, but its outcome could not be established.
    /// Callers apply their [`DurablePolicy`](crate::durable::DurablePolicy).
    Unknown {
        /// Human-readable reason.
        message: String,
    },
    /// The executor refused to reuse an operation id because the provider may
    /// no longer de-duplicate it. This is still an unknown outcome; callers
    /// apply their [`DurablePolicy`](crate::durable::DurablePolicy).
    RetryRefused(RetryRefused),
    /// Store failure, ownership conflict, parameter mismatch, or a
    /// needs-review state. Callers must not automatically retry.
    Hard(String),
}

impl fmt::Display for ReliableExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tool { error, .. } => write!(formatter, "{error}"),
            Self::Unknown { message } => formatter.write_str(message),
            Self::RetryRefused(refusal) => refusal.fmt(formatter),
            Self::Hard(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ReliableExecutionError {}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

impl OperationRecord {
    fn prepared(context: &ToolOperationContext, input_hash: String, input: String) -> Self {
        Self {
            operation_id: context.operation_id.clone(),
            run_id: context.run_id.clone(),
            tool_name: context.tool_name.clone(),
            tool_call_id: context.tool_call_id.clone(),
            input_hash,
            input: Some(input),
            state: ToolOperationState::Prepared,
            observation: None,
            error: None,
            owner: None,
            owner_expires_at_ms: None,
            attempts: 0,
            first_attempt_at_ms: now_ms(),
            retry_deadline_at_ms: None,
            version: 0,
            updated_at_ms: now_ms(),
        }
    }

    fn with_state(
        mut self,
        state: ToolOperationState,
        observation: Option<String>,
        error: Option<String>,
    ) -> Self {
        self.state = state;
        self.observation = observation;
        self.error = error;
        self.updated_at_ms = now_ms();
        self
    }
}
