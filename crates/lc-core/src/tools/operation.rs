// lc-core/src/tools/operation.rs
//! Reliable tool-execution contract (0.34.0).
//!
//! A tool that changes external state (payment, email, database write, cloud
//! resource creation) can succeed even when the process crashes before the
//! result is persisted. The types here let an executor give such a tool a
//! stable operation id and ask it, after an interruption, whether the operation
//! already happened.
//!
//! The framework cannot make an arbitrary external service exactly-once. A tool
//! is only "recoverable" when the service behind it implements idempotency or a
//! query/reconcile contract; otherwise the executor keeps the operation
//! unknown and pauses for the caller.

/// How much recovery support a tool declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolReliability {
    /// Ordinary tool: keep the existing execution path. No operation record is
    /// written and no retry guarantee is claimed.
    Ordinary,
    /// The tool accepts the same operation id on a retry and the external
    /// service de-duplicates it. The executor may retry an unknown operation
    /// with the original id.
    Idempotent,
    /// The tool implements [`super::BaseTool::recover_operation`] and can
    /// reconcile an unknown operation by its original id.
    Recoverable,
}

/// Stable identity passed to a reliable tool execution.
///
/// `operation_id` is the same for every attempt of one logical tool call. It is
/// derived from the run and the tool-call id, not from a fresh random value per
/// attempt. The id is only meaningful to a tool/service that implements the
/// corresponding de-duplication or lookup contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOperationContext {
    /// Stable id for this logical operation (retries reuse it).
    pub operation_id: String,
    /// Run/trace that owns the operation.
    pub run_id: String,
    /// Tool name at execution time.
    pub tool_name: String,
    /// Model/tool-call id that identifies the logical call.
    pub tool_call_id: String,
    /// 1-based attempt number (informational; the id stays the same).
    pub attempt: u32,
}

/// Result of asking a tool to reconcile an operation whose outcome is unknown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryResult {
    /// The operation completed; the contained value is the observation that
    /// would have been returned normally. The executor persists and returns it
    /// without executing the tool again.
    Succeeded(String),
    /// The tool/service confirms the operation did not happen. Retrying with the
    /// same operation id is safe.
    ConfirmedNotExecuted,
    /// The operation completed with a definite failure. `partial_effect` says
    /// whether some external effect may still have occurred.
    ConfirmedFailed {
        /// Whether the caller may safely retry.
        retryable: bool,
        /// Whether a partial external effect may exist.
        partial_effect: bool,
        /// Human-readable, already-redacted reason.
        message: String,
    },
    /// The external service is still processing the operation.
    StillRunning,
    /// The tool cannot determine what happened. Keep the operation unknown and
    /// pause for the caller.
    Unknown,
}
