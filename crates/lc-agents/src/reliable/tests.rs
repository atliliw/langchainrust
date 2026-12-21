use super::*;
use crate::executor::{AgentRunState, MemoryRunCheckpointer, RunCheckpointer};
use crate::hooks::{AgentHook, ToolCallAction, ToolCallContext};
use crate::resume::ResumeError;
use crate::{
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent,
    ToolInput,
};
use async_trait::async_trait;
use lc_core::runnables::RunnableConfig;
use lc_core::tools::{BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct SimTool {
    runs: AtomicUsize,
    fail_first: bool,
    reliability: ToolReliability,
    recovery: RecoveryResult,
    seen_operation_id: std::sync::Mutex<Option<String>>,
    seen_attempt: std::sync::Mutex<Option<u32>>,
    window: std::sync::Mutex<Option<std::time::Duration>>,
}

impl SimTool {
    fn new(reliability: ToolReliability, fail_first: bool, recovery: RecoveryResult) -> Self {
        Self {
            runs: AtomicUsize::new(0),
            fail_first,
            reliability,
            recovery,
            seen_operation_id: std::sync::Mutex::new(None),
            seen_attempt: std::sync::Mutex::new(None),
            window: std::sync::Mutex::new(None),
        }
    }

    fn with_idempotency_window(self, window: std::time::Duration) -> Self {
        *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(window);
        self
    }

    fn set_window(&self, window: Option<std::time::Duration>) {
        *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = window;
    }

    fn runs(&self) -> usize {
        self.runs.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl BaseTool for SimTool {
    fn name(&self) -> &str {
        "pay"
    }

    fn description(&self) -> &str {
        "simulated payment"
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        let run = self.runs.fetch_add(1, Ordering::SeqCst);
        if self.fail_first && run == 0 {
            Err(ToolError::ExecutionFailed("response lost".to_string()))
        } else {
            Ok("ok".to_string())
        }
    }

    fn reliability(&self) -> ToolReliability {
        self.reliability
    }

    fn idempotency_window(&self) -> Option<std::time::Duration> {
        *self
            .window
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    async fn run_with_operation(
        &self,
        context: &ToolOperationContext,
        input: String,
    ) -> Result<String, ToolError> {
        *self
            .seen_operation_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(context.operation_id.clone());
        *self
            .seen_attempt
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(context.attempt);
        self.run(input).await
    }

    async fn recover_operation(
        &self,
        _context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        Ok(self.recovery.clone())
    }
}

struct FailingStore;

struct InvalidTool {
    confirms_not_executed: bool,
    runs: AtomicUsize,
}

#[async_trait]
impl BaseTool for InvalidTool {
    fn name(&self) -> &str {
        "invalid"
    }

    fn description(&self) -> &str {
        "returns a validation error"
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        Err(ToolError::InvalidInput("bad field".to_string()))
    }

    fn reliability(&self) -> ToolReliability {
        ToolReliability::Idempotent
    }

    fn error_means_not_executed(&self, error: &ToolError) -> bool {
        self.confirms_not_executed && matches!(error, ToolError::InvalidInput(_))
    }
}

#[async_trait]
impl ToolOperationStore for FailingStore {
    async fn load(
        &self,
        _operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        // The operation does not exist yet; `create` is the failing step.
        Ok(None)
    }

    async fn create(&self, _record: OperationRecord) -> Result<bool, OperationStoreError> {
        Err(OperationStoreError::Backend(
            "store unavailable".to_string(),
        ))
    }

    async fn compare_and_swap(
        &self,
        _expected_version: u64,
        _next: OperationRecord,
    ) -> Result<bool, OperationStoreError> {
        Err(OperationStoreError::Backend(
            "store unavailable".to_string(),
        ))
    }

    async fn claim(&self, _operation_id: &str, _owner: &str) -> Result<bool, OperationStoreError> {
        Err(OperationStoreError::Backend(
            "store unavailable".to_string(),
        ))
    }

    async fn release(&self, _operation_id: &str, _owner: &str) -> Result<(), OperationStoreError> {
        Ok(())
    }

    async fn unfinished_for_run(
        &self,
        _run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        Err(OperationStoreError::Backend(
            "store unavailable".to_string(),
        ))
    }
}

fn context() -> ToolOperationContext {
    ToolOperationContext {
        operation_id: "op-test".to_string(),
        run_id: "run-1".to_string(),
        tool_name: "pay".to_string(),
        tool_call_id: "call-1".to_string(),
        attempt: 1,
    }
}

#[tokio::test]
async fn store_without_complete_run_listing_fails_closed() {
    let error = FailingStore.operations_for_run("run-1").await.unwrap_err();
    assert!(error.to_string().contains("does not support listing all"));
}

#[test]
fn operation_ids_are_path_safe() {
    let id = operation_id_for("run/1", "pay", "call-1").expect("explicit id");
    assert!(
        id.chars().all(|character| character.is_ascii_alphanumeric()
            || character == '-'
            || character == '_'),
        "generated id must be file-store safe: {id}"
    );
    assert!(operation_id_for("run/1", "pay", "").is_none());
}

#[tokio::test]
async fn success_is_persisted_and_not_re_executed() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown);
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    assert_eq!(
        execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None)
            .await
            .unwrap(),
        "ok"
    );
    assert_eq!(tool.runs(), 1);
    assert_eq!(
        tool.seen_operation_id.lock().unwrap().as_deref(),
        Some(ctx.operation_id.as_str()),
        "the tool must receive the stable operation id"
    );
    assert_eq!(
        execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None)
            .await
            .unwrap(),
        "ok"
    );
    assert_eq!(tool.runs(), 1, "a succeeded operation must not re-execute");
    let record = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(record.state, ToolOperationState::Succeeded);
    assert_eq!(record.observation.as_deref(), Some("ok"));
}

#[tokio::test]
async fn ambiguous_failure_is_unknown_and_recovery_avoids_rerun() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        true,
        RecoveryResult::Succeeded("recovered".to_string()),
    );
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert_eq!(second.unwrap(), "recovered");
    assert_eq!(tool.runs(), 1, "recovery must not execute the tool again");
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Succeeded
    );
}

#[tokio::test]
async fn confirmed_not_executed_retries_with_the_same_id() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        true,
        RecoveryResult::ConfirmedNotExecuted,
    );
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    assert!(matches!(
        execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await,
        Err(ReliableExecutionError::Unknown { .. })
    ));
    assert_eq!(tool.runs(), 1);

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert_eq!(second.unwrap(), "ok");
    assert_eq!(tool.runs(), 2, "confirmed-not-executed allows one retry");
    let record = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(record.state, ToolOperationState::Succeeded);
    assert_eq!(record.attempts, 2);
}

#[tokio::test]
async fn still_running_stays_unknown_and_does_not_run() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        true,
        RecoveryResult::StillRunning,
    );
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    assert!(matches!(
        execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await,
        Err(ReliableExecutionError::Unknown { .. })
    ));
    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        second,
        Err(ReliableExecutionError::Unknown { .. })
    ));
    assert_eq!(tool.runs(), 1);
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[tokio::test]
async fn idempotent_retry_within_window_runs_and_advances_attempt() {
    let tool = SimTool::new(ToolReliability::Idempotent, true, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_secs(60));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert_eq!(second.unwrap(), "ok");
    assert_eq!(tool.runs(), 2);
    assert_eq!(
        *tool
            .seen_attempt
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
        Some(2),
        "the retry must see attempt 2, not a hardcoded 1"
    );
}

#[tokio::test]
async fn idempotent_retry_after_window_is_refused() {
    let tool = SimTool::new(ToolReliability::Idempotent, true, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_millis(20));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        second,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::DeadlinePassed
    ));
    assert_eq!(tool.runs(), 1, "an expired window must not be retried");
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[tokio::test]
async fn confirmed_not_executed_after_window_is_refused() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        true,
        RecoveryResult::ConfirmedNotExecuted,
    )
    .with_idempotency_window(std::time::Duration::from_millis(20));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        second,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::DeadlinePassed
    ));
    assert_eq!(
        tool.runs(),
        1,
        "confirmed-not-executed is unsafe once the provider key expired"
    );
}

#[tokio::test]
async fn legacy_record_without_first_attempt_is_refused() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_secs(60));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".into());
    record.state = ToolOperationState::Unknown;
    record.attempts = 1;
    record.first_attempt_at_ms = 0;
    store.create(record).await.unwrap();

    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::MissingDeadline
    ));
    assert_eq!(
        tool.runs(),
        0,
        "a record without a first-attempt timestamp has no key age and must not retry"
    );
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[tokio::test]
async fn future_first_attempt_is_refused() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_secs(60));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".into());
    record.state = ToolOperationState::Unknown;
    record.attempts = 1;
    record.first_attempt_at_ms = now_ms() + 60_000;
    store.create(record).await.unwrap();

    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::FirstAttemptInFuture
    ));
    assert_eq!(
        tool.runs(),
        0,
        "a first attempt in the future means the clock moved backwards"
    );
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[tokio::test]
async fn zero_window_is_refused() {
    let tool = SimTool::new(ToolReliability::Idempotent, true, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::ZERO);
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        second,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::DeadlinePassed
    ));
    assert_eq!(
        tool.runs(),
        1,
        "a window that cannot absorb the safety margin is unusable"
    );
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[tokio::test]
async fn later_window_change_does_not_stretch_an_old_key() {
    let tool = SimTool::new(ToolReliability::Idempotent, true, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_millis(20));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    // Only our declared view of the provider window changes; the key itself is
    // already gone. Recovery must use the deadline frozen at the first attempt.
    tool.set_window(Some(std::time::Duration::from_secs(3600)));
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        second,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::DeadlinePassed
    ));
    assert_eq!(
        tool.runs(),
        1,
        "raising the declared window must not revive an expired key"
    );
}

#[tokio::test]
async fn later_window_change_does_not_shrink_a_live_key() {
    let tool = SimTool::new(ToolReliability::Idempotent, true, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_secs(3600));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let first = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    assert_eq!(tool.runs(), 1);

    // Shrinking the declared window must not retroactively expire a key that
    // was sent while the longer window was in effect.
    tool.set_window(Some(std::time::Duration::from_millis(20)));
    tokio::time::sleep(std::time::Duration::from_millis(60)).await;

    let second = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert_eq!(second.unwrap(), "ok");
    assert_eq!(tool.runs(), 2);
}

#[tokio::test]
async fn record_without_stored_deadline_is_refused() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown)
        .with_idempotency_window(std::time::Duration::from_secs(60));
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".into());
    record.state = ToolOperationState::Unknown;
    record.attempts = 1;
    store.create(record).await.unwrap();

    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::RetryRefused(ref refusal))
            if refusal.reason == RetryRefusalReason::MissingDeadline
    ));
    assert_eq!(
        tool.runs(),
        0,
        "a declared window without a frozen deadline cannot prove the key's age"
    );
    let record = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(record.state, ToolOperationState::Unknown);
    assert!(
        record
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("no stored retry deadline"),
        "the persisted note must stay human-readable"
    );
}

#[test]
fn retry_refusal_codes_are_stable() {
    assert_eq!(
        RetryRefusalReason::DeadlinePassed.as_str(),
        "deadline_passed"
    );
    assert_eq!(
        RetryRefusalReason::MissingDeadline.as_str(),
        "missing_deadline"
    );
    assert_eq!(
        RetryRefusalReason::FirstAttemptInFuture.as_str(),
        "first_attempt_in_future"
    );
}

#[test]
fn retry_refusal_display_keeps_operator_context() {
    let refusal = RetryRefused {
        operation_id: "op-test".to_string(),
        run_id: "run-test".to_string(),
        tool_name: "send_message".to_string(),
        reason: RetryRefusalReason::DeadlinePassed,
        first_attempt_at_ms: 1_000,
        retry_deadline_at_ms: Some(2_000),
        now_ms: 3_000,
    };
    let text = refusal.to_string();
    assert!(text.contains("op-test"));
    assert!(text.contains("2000 ms"));
    assert!(text.contains("3000 ms"));

    let missing = RetryRefused {
        reason: RetryRefusalReason::MissingDeadline,
        retry_deadline_at_ms: None,
        ..refusal.clone()
    };
    assert!(missing.to_string().contains("no stored retry deadline"));

    let future = RetryRefused {
        reason: RetryRefusalReason::FirstAttemptInFuture,
        ..refusal
    };
    assert!(future.to_string().contains("clock moved backwards"));
}

#[tokio::test]
async fn changed_input_under_the_same_id_is_rejected() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown);
    let store = MemoryToolOperationStore::new();
    let ctx = context();

    assert_eq!(
        execute_reliable(
            &tool,
            &ctx,
            "{\"amount\":1}".into(),
            &store,
            "owner-a",
            None
        )
        .await
        .unwrap(),
        "ok"
    );
    let second = execute_reliable(
        &tool,
        &ctx,
        "{\"amount\":2}".into(),
        &store,
        "owner-b",
        None,
    )
    .await;
    assert!(matches!(second, Err(ReliableExecutionError::Hard(_))));
    assert_eq!(tool.runs(), 1);
}

#[tokio::test]
async fn store_failure_blocks_execution() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown);
    let result =
        execute_reliable(&tool, &context(), "{}".into(), &FailingStore, "owner", None).await;
    assert!(matches!(result, Err(ReliableExecutionError::Hard(_))));
    assert_eq!(tool.runs(), 0);
}

/// Fails the first CAS (the `InFlight` transition) but otherwise delegates.
#[derive(Default)]
struct InFlightFailingStore {
    inner: MemoryToolOperationStore,
    cas_calls: AtomicUsize,
}

#[async_trait]
impl ToolOperationStore for InFlightFailingStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        self.inner.load(operation_id).await
    }

    async fn create(&self, record: OperationRecord) -> Result<bool, OperationStoreError> {
        self.inner.create(record).await
    }

    async fn compare_and_swap(
        &self,
        expected_version: u64,
        next: OperationRecord,
    ) -> Result<bool, OperationStoreError> {
        if self.cas_calls.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(OperationStoreError::Backend(
                "in-flight state write failed".to_string(),
            ));
        }
        self.inner.compare_and_swap(expected_version, next).await
    }

    async fn claim(&self, operation_id: &str, owner: &str) -> Result<bool, OperationStoreError> {
        self.inner.claim(operation_id, owner).await
    }

    async fn release(&self, operation_id: &str, owner: &str) -> Result<(), OperationStoreError> {
        self.inner.release(operation_id, owner).await
    }

    async fn unfinished_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        self.inner.unfinished_for_run(run_id).await
    }

    async fn operations_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        self.inner.operations_for_run(run_id).await
    }
}

#[tokio::test]
async fn in_flight_write_failure_blocks_the_tool() {
    let tool = SimTool::new(ToolReliability::Idempotent, false, RecoveryResult::Unknown);
    let store = InFlightFailingStore::default();
    let result = execute_reliable(&tool, &context(), "{}".into(), &store, "owner", None).await;
    assert!(matches!(result, Err(ReliableExecutionError::Hard(_))));
    assert_eq!(
        tool.runs(),
        0,
        "no tool may run when InFlight cannot be persisted"
    );
}

#[tokio::test]
async fn live_owner_blocks_a_second_worker() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        true,
        RecoveryResult::StillRunning,
    );
    let store = MemoryToolOperationStore::new();
    let ctx = context();
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record.state = ToolOperationState::Unknown;
    store.create(record).await.unwrap();
    assert!(store.claim(&ctx.operation_id, "owner-a").await.unwrap());

    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner-b", None).await;
    assert!(matches!(result, Err(ReliableExecutionError::Hard(_))));
    assert_eq!(tool.runs(), 0);
}

#[tokio::test]
async fn operator_resolution_marks_success_without_rerun() {
    let tool = SimTool::new(ToolReliability::Recoverable, false, RecoveryResult::Unknown);
    let store = MemoryToolOperationStore::new();
    let ctx = context();
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record.state = ToolOperationState::Unknown;
    store.create(record).await.unwrap();

    let resolved = resolve_operation(
        &store,
        &ctx.operation_id,
        "operator",
        OperationResolution::Succeeded("manual".to_string()),
    )
    .await
    .unwrap();
    assert_eq!(resolved.state, ToolOperationState::Succeeded);

    let output = execute_reliable(&tool, &ctx, "{}".into(), &store, "worker", None)
        .await
        .unwrap();
    assert_eq!(output, "manual");
    assert_eq!(tool.runs(), 0);
}

#[tokio::test]
async fn in_flight_after_crash_uses_recovery() {
    let tool = SimTool::new(
        ToolReliability::Recoverable,
        false,
        RecoveryResult::Succeeded("queried".to_string()),
    );
    let store = MemoryToolOperationStore::new();
    let ctx = context();
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record.state = ToolOperationState::InFlight;
    record.attempts = 1;
    store.create(record).await.unwrap();

    let output = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner", None)
        .await
        .unwrap();
    assert_eq!(output, "queried");
    assert_eq!(tool.runs(), 0, "the pre-crash attempt must not be replayed");
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Succeeded
    );
}

#[tokio::test]
async fn expired_claim_can_be_taken_over() {
    let store = MemoryToolOperationStore::new().with_claim_ttl(std::time::Duration::from_millis(1));
    let ctx = context();
    let record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    store.create(record).await.unwrap();

    assert!(store.claim(&ctx.operation_id, "owner-a").await.unwrap());
    assert!(!store.claim(&ctx.operation_id, "owner-b").await.unwrap());
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(store.claim(&ctx.operation_id, "owner-b").await.unwrap());
}

#[tokio::test]
async fn file_store_round_trips_and_fences_owner() {
    let dir = tempfile::tempdir().unwrap();
    let store = FileToolOperationStore::new(dir.path()).unwrap();
    let ctx = context();
    let record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());

    assert!(store.create(record.clone()).await.unwrap());
    assert!(!store.create(record).await.unwrap());
    assert!(store.claim(&ctx.operation_id, "owner-a").await.unwrap());
    assert!(!store.claim(&ctx.operation_id, "owner-b").await.unwrap());

    let loaded = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(loaded.owner.as_deref(), Some("owner-a"));
    let next = loaded.with_state(ToolOperationState::InFlight, None, None);
    let version = next.version;
    assert!(store.compare_and_swap(version, next.clone()).await.unwrap());
    assert!(
        !store.compare_and_swap(version, next).await.unwrap(),
        "a stale version must be rejected"
    );

    store.release(&ctx.operation_id, "owner-a").await.unwrap();
    assert!(store.claim(&ctx.operation_id, "owner-b").await.unwrap());
    let unfinished = store.unfinished_for_run("run-1").await.unwrap();
    assert_eq!(unfinished.len(), 1);
    assert_eq!(unfinished[0].state, ToolOperationState::InFlight);
}

#[tokio::test]
async fn file_store_instances_share_claim_state() {
    let dir = tempfile::tempdir().unwrap();
    let store_a = FileToolOperationStore::new(dir.path()).unwrap();
    let store_b = FileToolOperationStore::new(dir.path()).unwrap();
    let ctx = context();
    let record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());

    assert!(store_a.create(record).await.unwrap());
    assert!(store_a.claim(&ctx.operation_id, "owner-a").await.unwrap());
    assert!(!store_b.claim(&ctx.operation_id, "owner-b").await.unwrap());
    store_a.release(&ctx.operation_id, "owner-a").await.unwrap();
    assert!(store_b.claim(&ctx.operation_id, "owner-b").await.unwrap());
}

struct FailingRunCheckpointer;

#[async_trait]
impl RunCheckpointer for FailingRunCheckpointer {
    async fn save(&self, _thread_id: &str, _state: &AgentRunState) -> Result<(), ResumeError> {
        Err(ResumeError::Io("deliberate save failure".to_string()))
    }

    async fn load(&self, _thread_id: &str) -> Result<Option<AgentRunState>, ResumeError> {
        Ok(None)
    }

    async fn save_if_absent(
        &self,
        _thread_id: &str,
        _state: &AgentRunState,
    ) -> Result<bool, ResumeError> {
        Err(ResumeError::Io("deliberate save failure".to_string()))
    }

    async fn clear(&self, _thread_id: &str) -> Result<(), ResumeError> {
        Ok(())
    }
}

struct CallPayAgent;

#[async_trait]
impl BaseAgent for CallPayAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps.is_empty() {
            return Ok(AgentOutput::Action(AgentAction {
                tool: "pay".to_string(),
                tool_input: ToolInput::Object {
                    value: serde_json::json!({}),
                },
                log: String::new(),
                tool_call_id: Some("call-1".to_string()),
                server_executed: false,
            }));
        }
        Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
    }
}

struct FinishIfStepAgent;

#[async_trait]
impl BaseAgent for FinishIfStepAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps.is_empty() {
            return Err(AgentError::Other(
                "the recovered operation was not applied before planning".to_string(),
            ));
        }
        Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
    }
}

struct AlwaysFinish;

#[async_trait]
impl BaseAgent for AlwaysFinish {
    async fn plan(
        &self,
        _steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
    }
}

#[tokio::test]
async fn checkpoint_resume_accepts_a_runtime_style_run_id() {
    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: Some("order-42".to_string()),
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                steps: Vec::new(),
                iteration: 0,
                tool_calls: 0,
                tokens: None,
                completed: false,
                pending_actions: Vec::new(),
                applied_tool_calls: Vec::new(),
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let executor = AgentExecutor::new(Arc::new(AlwaysFinish), vec![])
        .with_run_checkpointer(checkpointer, "thread");
    assert_eq!(executor.invoke("goal".to_string()).await.unwrap(), "done");
}

/// 0.34.0: a run checkpoint carries a stable run id; an in-flight reliable
/// operation is reconciled before the model plans again, so a crash during the
/// tool call cannot be bypassed by a new tool-call id.
#[tokio::test]
async fn run_checkpoint_reconciles_inflight_operation_before_replanning() {
    let run_id = uuid::Uuid::now_v7().to_string();
    let ctx = ToolOperationContext {
        operation_id: "op-resume".to_string(),
        run_id: run_id.clone(),
        tool_name: "pay".to_string(),
        tool_call_id: "call-1".to_string(),
        attempt: 1,
    };
    let operation_store = Arc::new(MemoryToolOperationStore::new());
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record.state = ToolOperationState::InFlight;
    record.attempts = 1;
    operation_store.create(record).await.unwrap();

    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    let state = AgentRunState {
        run_id: Some(run_id),
        parent_run_id: None,
        source_checkpoint_id: None,
        inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
        steps: Vec::new(),
        iteration: 0,
        tool_calls: 0,
        tokens: None,
        completed: false,
        pending_actions: Vec::new(),
        applied_tool_calls: Vec::new(),
        task_constraints: Vec::new(),
    };
    checkpointer.save("thread", &state).await.unwrap();

    let tool = Arc::new(SimTool::new(
        ToolReliability::Recoverable,
        false,
        RecoveryResult::Succeeded("recovered".to_string()),
    ));
    // 0.36.0: checkpointed executors with tools must declare a managed
    // workspace so runs and workspace snapshots can coordinate their writes.
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(FinishIfStepAgent), vec![tool.clone()])
        .with_run_checkpointer(checkpointer, "thread")
        .with_workspace_directory(workspace.path())
        .unwrap()
        .with_operation_store(operation_store.clone());

    let answer = executor.invoke("goal".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(tool.runs(), 0, "the recovered tool must not execute again");
    assert_eq!(
        operation_store
            .load("op-resume")
            .await
            .unwrap()
            .unwrap()
            .state,
        ToolOperationState::Succeeded
    );
}

/// Two independent runs may share one trace id. Their reliable-operation ids
/// must still be distinct: run identity is the logical run, not the trace.
#[tokio::test]
async fn same_trace_two_runs_get_distinct_operation_ids() {
    let operation_store = Arc::new(MemoryToolOperationStore::new());
    let tool_a = Arc::new(SimTool::new(
        ToolReliability::Idempotent,
        false,
        RecoveryResult::Succeeded("ok".to_string()),
    ));
    let tool_b = Arc::new(SimTool::new(
        ToolReliability::Idempotent,
        false,
        RecoveryResult::Succeeded("ok".to_string()),
    ));
    // Separate workspaces: a workspace is bound to one checkpointer thread.
    let workspace_a = tempfile::tempdir().unwrap();
    let workspace_b = tempfile::tempdir().unwrap();
    let executor_a = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool_a.clone()])
        .with_run_checkpointer(Arc::new(MemoryRunCheckpointer::new()), "thread-a")
        .with_workspace_directory(workspace_a.path())
        .unwrap()
        .with_operation_store(operation_store.clone());
    let executor_b = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool_b.clone()])
        .with_run_checkpointer(Arc::new(MemoryRunCheckpointer::new()), "thread-b")
        .with_workspace_directory(workspace_b.path())
        .unwrap()
        .with_operation_store(operation_store);
    let trace_id = "550e8400-e29b-41d4-a716-446655440000";
    let config = RunnableConfig::new().with_metadata("trace_id", serde_json::json!(trace_id));

    executor_a
        .invoke_with_config("goal".to_string(), Some(config.clone()))
        .await
        .unwrap();
    executor_b
        .invoke_with_config("goal".to_string(), Some(config))
        .await
        .unwrap();

    let id_a = tool_a
        .seen_operation_id
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .expect("run A operation id");
    let id_b = tool_b
        .seen_operation_id
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .expect("run B operation id");
    assert_ne!(
        id_a, id_b,
        "same trace must not collapse two runs into one operation"
    );
}

#[tokio::test]
async fn operations_for_run_includes_terminal_results() {
    let store = MemoryToolOperationStore::new();
    let mut succeeded = OperationRecord::prepared(
        &ToolOperationContext {
            operation_id: "op-1".to_string(),
            ..context()
        },
        operation_input_hash("{}"),
        "{}".to_string(),
    );
    succeeded = succeeded.with_state(
        ToolOperationState::Succeeded,
        Some("done".to_string()),
        None,
    );
    let mut failed = OperationRecord::prepared(
        &ToolOperationContext {
            operation_id: "op-2".to_string(),
            ..context()
        },
        operation_input_hash("{}"),
        "{}".to_string(),
    );
    failed = failed.with_state(ToolOperationState::Failed, None, Some("failed".to_string()));
    store.create(succeeded).await.unwrap();
    store.create(failed).await.unwrap();

    assert_eq!(store.operations_for_run("run-1").await.unwrap().len(), 2);
    assert!(store.unfinished_for_run("run-1").await.unwrap().is_empty());
}

#[tokio::test]
async fn tool_error_is_unknown_unless_the_tool_proves_not_executed() {
    let tool = InvalidTool {
        confirms_not_executed: false,
        runs: AtomicUsize::new(0),
    };
    let store = MemoryToolOperationStore::new();
    let ctx = context();
    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::Unknown { .. })
    ));
    assert_eq!(tool.runs.load(Ordering::SeqCst), 1);
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown,
        "a tool-returned InvalidInput must not be treated as proof of no side effect"
    );
}

#[tokio::test]
async fn tool_can_declare_a_validation_error_as_not_executed() {
    let tool = InvalidTool {
        confirms_not_executed: true,
        runs: AtomicUsize::new(0),
    };
    let store = MemoryToolOperationStore::new();
    let ctx = context();
    let result = execute_reliable(&tool, &ctx, "{}".into(), &store, "owner", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::Tool {
            error: ToolError::InvalidInput(_),
            ..
        })
    ));
    assert_eq!(tool.runs.load(Ordering::SeqCst), 1);
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Failed
    );
}

/// 0.34.0: a failed run-checkpoint write must stop the loop before any tool
/// runs when reliable execution is configured; otherwise the process could
/// execute a side effect with no durable run identity to recover it.
#[tokio::test]
async fn checkpoint_save_failure_stops_before_tool_with_reliable_execution() {
    let tool = Arc::new(SimTool::new(
        ToolReliability::Idempotent,
        false,
        RecoveryResult::Unknown,
    ));
    let executor = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool.clone()])
        .with_run_checkpointer(Arc::new(FailingRunCheckpointer), "thread")
        .with_operation_store(Arc::new(MemoryToolOperationStore::new()));

    let error = executor.invoke("goal".to_string()).await.unwrap_err();
    assert!(matches!(error, AgentError::Resume(_)), "got {error:?}");
    assert_eq!(
        tool.runs(),
        0,
        "no side effect may run without a checkpoint"
    );
}

/// 0.34.0: reliable execution requires a durable run checkpoint + thread id.
/// Without them the tool fails closed before executing.
#[tokio::test]
async fn reliable_tool_without_run_checkpoint_fails_closed() {
    let tool = Arc::new(SimTool::new(
        ToolReliability::Idempotent,
        false,
        RecoveryResult::Unknown,
    ));
    let executor = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool.clone()])
        .with_operation_store(Arc::new(MemoryToolOperationStore::new()));

    let error = executor.invoke("goal".to_string()).await.unwrap_err();
    assert!(matches!(error, AgentError::Resume(_)), "got {error:?}");
    assert_eq!(tool.runs(), 0);
}

fn planned_action(tool_call_id: &str) -> AgentAction {
    AgentAction {
        tool: "pay".to_string(),
        tool_input: ToolInput::Object {
            value: serde_json::json!({}),
        },
        log: String::new(),
        tool_call_id: Some(tool_call_id.to_string()),
        server_executed: false,
    }
}

/// 0.34.0: a single planned action is persisted before execution and replayed
/// on resume instead of asking the model to plan again.
#[tokio::test]
async fn resume_replays_a_single_pending_action() {
    let run_id = uuid::Uuid::now_v7().to_string();
    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: Some(run_id),
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                steps: Vec::new(),
                iteration: 0,
                tool_calls: 0,
                tokens: None,
                completed: false,
                pending_actions: vec![planned_action("call-1")],
                applied_tool_calls: Vec::new(),
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let tool = Arc::new(SimTool::new(
        ToolReliability::Ordinary,
        false,
        RecoveryResult::Unknown,
    ));
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool.clone()])
        .with_run_checkpointer(checkpointer, "thread")
        .with_workspace_directory(workspace.path())
        .unwrap();
    let answer = executor.invoke("goal".to_string()).await.unwrap();

    assert_eq!(answer, "done");
    assert_eq!(tool.runs(), 1);
}

/// 0.34.0: the entire parallel batch is persisted before any member starts, so
/// a crash with only a subset of operation records still resumes every action.
#[tokio::test]
async fn resume_replays_a_parallel_pending_batch() {
    let run_id = uuid::Uuid::now_v7().to_string();
    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: Some(run_id),
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                steps: Vec::new(),
                iteration: 0,
                tool_calls: 0,
                tokens: None,
                completed: false,
                pending_actions: vec![planned_action("call-1"), planned_action("call-2")],
                applied_tool_calls: Vec::new(),
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let tool = Arc::new(SimTool::new(
        ToolReliability::Ordinary,
        false,
        RecoveryResult::Unknown,
    ));
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool.clone()])
        .with_run_checkpointer(checkpointer, "thread")
        .with_workspace_directory(workspace.path())
        .unwrap();
    let answer = executor.invoke("goal".to_string()).await.unwrap();

    assert_eq!(answer, "done");
    assert_eq!(
        tool.runs(),
        2,
        "both actions from the persisted batch must run"
    );
}

/// 0.34.0 boundary: a checkpoint written before run ids existed cannot be
/// matched to reliable operation records. With an operation store configured,
/// resume fails closed instead of running a tool with a fresh identity.
#[tokio::test]
async fn old_checkpoint_without_run_id_fails_closed() {
    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: None,
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                steps: Vec::new(),
                iteration: 0,
                tool_calls: 0,
                tokens: None,
                completed: false,
                pending_actions: Vec::new(),
                applied_tool_calls: Vec::new(),
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let tool = Arc::new(SimTool::new(
        ToolReliability::Idempotent,
        false,
        RecoveryResult::Unknown,
    ));
    let executor = AgentExecutor::new(Arc::new(CallPayAgent), vec![tool.clone()])
        .with_run_checkpointer(checkpointer, "thread")
        .with_operation_store(Arc::new(MemoryToolOperationStore::new()));

    let error = executor.invoke("goal".to_string()).await.unwrap_err();
    assert!(matches!(error, AgentError::Resume(_)), "got {error:?}");
    assert_eq!(tool.runs(), 0);
}

struct PanicHook;

impl AgentHook for PanicHook {
    fn on_before_tool_call(&self, _ctx: &mut ToolCallContext) -> ToolCallAction {
        panic!("hooks must not re-run when a persisted operation is recovered");
    }

    fn on_after_tool_call(
        &self,
        ctx: &mut crate::hooks::ToolResultContext,
    ) -> Result<(), crate::hooks::HookError> {
        ctx.result = "filtered-observation".to_string();
        Ok(())
    }
}

/// 0.34.0: recovery uses the operation record's final tool name/arguments, not
/// the model's original action. Hooks/approval are not re-applied for an
/// operation that already reached the tool.
#[tokio::test]
async fn recovery_uses_the_final_hook_modified_call() {
    let run_id = uuid::Uuid::now_v7().to_string();
    let final_input = r#"{"amount":2}"#;
    let final_ctx = ToolOperationContext {
        operation_id: "op-final".to_string(),
        run_id: run_id.clone(),
        tool_name: "pay".to_string(),
        tool_call_id: "call-1".to_string(),
        attempt: 1,
    };
    let operation_store = Arc::new(MemoryToolOperationStore::new());
    let mut record = OperationRecord::prepared(
        &final_ctx,
        operation_input_hash(final_input),
        final_input.to_string(),
    );
    record.state = ToolOperationState::InFlight;
    record.attempts = 1;
    operation_store.create(record).await.unwrap();

    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    let mut original = planned_action("call-1");
    original.tool = "original_tool_name".to_string();
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: Some(run_id),
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                steps: Vec::new(),
                iteration: 0,
                tool_calls: 0,
                tokens: None,
                completed: false,
                pending_actions: vec![original],
                applied_tool_calls: Vec::new(),
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let tool = Arc::new(SimTool::new(
        ToolReliability::Recoverable,
        false,
        RecoveryResult::Succeeded("final-observation".to_string()),
    ));
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(FinalObservationAgent), vec![tool.clone()])
        .with_run_checkpointer(checkpointer, "thread")
        .with_workspace_directory(workspace.path())
        .unwrap()
        .with_operation_store(operation_store)
        .hook(PanicHook);

    let answer = executor.invoke("goal".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(
        tool.runs(),
        0,
        "the final call must be recovered from the operation record"
    );
}

struct FinalObservationAgent;

#[async_trait]
impl BaseAgent for FinalObservationAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps
            .iter()
            .any(|step| step.observation.contains("filtered-observation"))
        {
            return Ok(AgentOutput::Finish(AgentFinish::new("done", "")));
        }
        Err(AgentError::Other(
            "recovery did not use the final operation record".to_string(),
        ))
    }
}

struct AlwaysFinishAgent;

#[async_trait]
impl BaseAgent for AlwaysFinishAgent {
    async fn plan(
        &self,
        _steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
    }
}

/// 0.34.0: context compaction can remove old steps. The checkpoint's applied
/// tool-call set must prevent recovery from adding those operations back.
#[tokio::test]
async fn compaction_does_not_reapply_old_operations_on_resume() {
    let run_id = uuid::Uuid::now_v7().to_string();
    let ctx = ToolOperationContext {
        operation_id: "op-old".to_string(),
        run_id: run_id.clone(),
        tool_name: "pay".to_string(),
        tool_call_id: "call-old".to_string(),
        attempt: 1,
    };
    let operation_store = Arc::new(MemoryToolOperationStore::new());
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record = record.with_state(
        ToolOperationState::Succeeded,
        Some("old result".to_string()),
        None,
    );
    operation_store.create(record).await.unwrap();

    let checkpointer = Arc::new(MemoryRunCheckpointer::new());
    checkpointer
        .save(
            "thread",
            &AgentRunState {
                run_id: Some(run_id),
                parent_run_id: None,
                source_checkpoint_id: None,
                inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
                // Simulate compaction removing the old step.
                steps: Vec::new(),
                iteration: 3,
                tool_calls: 1,
                tokens: None,
                completed: false,
                pending_actions: Vec::new(),
                applied_tool_calls: vec!["call-old".to_string()],
                task_constraints: Vec::new(),
            },
        )
        .await
        .unwrap();

    let executor = AgentExecutor::new(Arc::new(AlwaysFinishAgent), vec![])
        .with_run_checkpointer(checkpointer, "thread")
        .with_operation_store(operation_store);

    let answer = executor.invoke("goal".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(
        executor.last_metrics().unwrap().tool_calls,
        1,
        "a compacted, already-applied operation must not be re-added"
    );
}

struct HangingRecoveryTool;

#[async_trait]
impl BaseTool for HangingRecoveryTool {
    fn name(&self) -> &str {
        "slow-recover"
    }

    fn description(&self) -> &str {
        "never finishes its recovery query"
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        Ok("unused".to_string())
    }

    fn reliability(&self) -> ToolReliability {
        ToolReliability::Recoverable
    }

    async fn recover_operation(
        &self,
        _context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        Ok(RecoveryResult::Unknown)
    }
}

/// 0.34.0: a recovery query uses the same timeout as execution; it must not
/// hang the Agent forever, and a timeout keeps the operation unknown.
#[tokio::test]
async fn recovery_query_times_out_and_stays_unknown() {
    let ctx = context();
    let store = MemoryToolOperationStore::new();
    let mut record = OperationRecord::prepared(&ctx, operation_input_hash("{}"), "{}".to_string());
    record.state = ToolOperationState::InFlight;
    record.attempts = 1;
    store.create(record).await.unwrap();

    let tool = HangingRecoveryTool;
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        execute_reliable(
            &tool,
            &ctx,
            "{}".into(),
            &store,
            "owner",
            Some(std::time::Duration::from_millis(20)),
        ),
    )
    .await
    .expect("recovery must be bounded by the tool timeout");

    assert!(matches!(
        outcome,
        Err(ReliableExecutionError::Unknown { .. })
    ));
    assert_eq!(
        store.load(&ctx.operation_id).await.unwrap().unwrap().state,
        ToolOperationState::Unknown
    );
}

#[derive(Default)]
struct RecordingCheckpointer {
    saved: std::sync::Mutex<Vec<AgentRunState>>,
}

#[async_trait]
impl RunCheckpointer for RecordingCheckpointer {
    async fn save(&self, _thread_id: &str, state: &AgentRunState) -> Result<(), ResumeError> {
        self.saved
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(state.clone());
        Ok(())
    }

    async fn load(&self, _thread_id: &str) -> Result<Option<AgentRunState>, ResumeError> {
        Ok(None)
    }

    async fn save_if_absent(
        &self,
        thread_id: &str,
        state: &AgentRunState,
    ) -> Result<bool, ResumeError> {
        self.save(thread_id, state).await?;
        Ok(true)
    }

    async fn clear(&self, _thread_id: &str) -> Result<(), ResumeError> {
        Ok(())
    }
}

/// 0.34.0: approval recovery must carry the full applied set, not rebuild it
/// only from the retained (possibly compacted) steps. A second interruption
/// after this resume must not re-apply the compacted operation.
#[tokio::test]
async fn approval_recovery_preserves_compacted_applied_calls() {
    use crate::approval::ApprovalDecision;
    use crate::resume::{MemoryResumeStore, PendingApproval, ResumeStore};

    let run_id = uuid::Uuid::now_v7().to_string();
    let resume_store = Arc::new(MemoryResumeStore::new());
    let pending = PendingApproval {
        tool_name: "pay".to_string(),
        arguments: serde_json::json!({}),
        tool_id: "call-current".to_string(),
        inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
        steps: Vec::new(),
        iteration: 0,
        tool_calls_consumed: 0,
        tokens_consumed: None,
        run_id: Some(run_id.clone()),
        trace_id: Some(run_id),
        skip_tool: false,
        // The old step was removed by compaction, but its operation was applied.
        applied_tool_calls: vec!["call-old".to_string()],
    };
    resume_store.save_pending(&pending).await.unwrap();

    let checkpointer = Arc::new(RecordingCheckpointer::default());
    let tool = Arc::new(SimTool::new(
        ToolReliability::Ordinary,
        false,
        RecoveryResult::Unknown,
    ));
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(AlwaysFinishAgent), vec![tool.clone()])
        .with_resume_store(resume_store)
        .with_run_checkpointer(checkpointer.clone(), "thread")
        .with_workspace_directory(workspace.path())
        .unwrap();

    let answer = executor
        .resume(ApprovalDecision::Allow)
        .await
        .unwrap()
        .expect("resume should produce an answer");
    assert_eq!(answer, "done");
    assert_eq!(tool.runs(), 1);

    let saved = checkpointer
        .saved
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(
        saved
            .iter()
            .any(|state| state.applied_tool_calls.iter().any(|id| id == "call-old")),
        "approval recovery must preserve compacted applied tool-call ids"
    );
}

struct FixedCheckpointer {
    state: AgentRunState,
}

#[async_trait]
impl RunCheckpointer for FixedCheckpointer {
    async fn save(&self, _thread_id: &str, _state: &AgentRunState) -> Result<(), ResumeError> {
        Ok(())
    }

    async fn load(&self, _thread_id: &str) -> Result<Option<AgentRunState>, ResumeError> {
        Ok(Some(self.state.clone()))
    }

    async fn save_if_absent(
        &self,
        _thread_id: &str,
        _state: &AgentRunState,
    ) -> Result<bool, ResumeError> {
        Ok(false)
    }

    async fn clear(&self, _thread_id: &str) -> Result<(), ResumeError> {
        Ok(())
    }
}

struct FailingPlanAgent;

#[async_trait]
impl BaseAgent for FailingPlanAgent {
    async fn plan(
        &self,
        _steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Err(AgentError::Other(
            "deliberate post-resume failure".to_string(),
        ))
    }
}

/// 0.34.0: when a resumed approval fails after executing more tools, the
/// latest checkpoint's applied set must be folded into the approval, including
/// operations whose steps were compacted away.
#[tokio::test]
async fn failed_resume_folds_latest_applied_calls_into_the_approval() {
    use crate::approval::ApprovalDecision;
    use crate::resume::{MemoryResumeStore, PendingApproval, ResumeStore};

    let run_id = uuid::Uuid::now_v7().to_string();
    let resume_store = Arc::new(MemoryResumeStore::new());
    let pending = PendingApproval {
        tool_name: "pay".to_string(),
        arguments: serde_json::json!({}),
        tool_id: "call-new".to_string(),
        inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
        steps: Vec::new(),
        iteration: 0,
        tool_calls_consumed: 0,
        tokens_consumed: None,
        run_id: Some(run_id.clone()),
        trace_id: Some(run_id.clone()),
        skip_tool: false,
        applied_tool_calls: vec!["call-old".to_string()],
    };
    resume_store.save_pending(&pending).await.unwrap();

    let checkpointer = Arc::new(FixedCheckpointer {
        state: AgentRunState {
            run_id: Some(run_id),
            parent_run_id: None,
            source_checkpoint_id: None,
            inputs: HashMap::from([("input".to_string(), "goal".to_string())]),
            steps: Vec::new(),
            iteration: 1,
            tool_calls: 1,
            tokens: None,
            completed: false,
            pending_actions: Vec::new(),
            applied_tool_calls: vec!["call-old".to_string(), "call-new".to_string()],
            task_constraints: Vec::new(),
        },
    });
    let tool = Arc::new(SimTool::new(
        ToolReliability::Ordinary,
        false,
        RecoveryResult::Unknown,
    ));
    let workspace = tempfile::tempdir().unwrap();
    let executor = AgentExecutor::new(Arc::new(FailingPlanAgent), vec![tool.clone()])
        .with_resume_store(resume_store.clone())
        .with_run_checkpointer(checkpointer, "thread")
        .with_workspace_directory(workspace.path())
        .unwrap();

    let result = executor.resume(ApprovalDecision::Allow).await;
    assert!(result.is_err(), "the resumed plan must fail");
    assert_eq!(tool.runs(), 1, "the pending tool ran exactly once");

    let updated = resume_store
        .load_pending()
        .await
        .unwrap()
        .expect("the approval should remain for retry");
    assert!(
        updated.applied_tool_calls.iter().any(|id| id == "call-old"),
        "the old compacted operation must be preserved"
    );
    assert!(
        updated.applied_tool_calls.iter().any(|id| id == "call-new"),
        "the newly executed operation must be folded into the approval"
    );
}
