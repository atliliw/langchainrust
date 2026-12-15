use super::{
    now_ms, OperationRecord, OperationStoreError, ReliableExecutionError, RetryRefusalReason,
    RetryRefused, ToolOperationState, ToolOperationStore,
};
use lc_core::tools::{BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability};
use lc_shared::decision::content_hash;
use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

/// Derives the stable id for one logical tool call.
///
/// Requires a non-empty tool-call id: anonymous calls cannot be distinguished
/// from a new call after a crash, so reliable execution fails closed instead of
/// pretending to be safe.
pub fn operation_id_for(run_id: &str, tool_name: &str, tool_call_id: &str) -> Option<String> {
    if tool_call_id.is_empty() {
        return None;
    }
    let fingerprint = serde_json::json!([run_id, tool_name, tool_call_id]).to_string();
    // `content_hash` is prefixed with `fnv1a64:`; keep the id path-safe for the
    // file store.
    Some(format!(
        "op-{}",
        content_hash(&fingerprint).replace(':', "-")
    ))
}

/// Hashes the exact tool input so a reused operation id with different
/// parameters is rejected. JSON object keys are canonicalized first: the
/// workspace may enable `serde_json/preserve_order`, and a re-serialized
/// argument map must not look like a different operation.
pub fn operation_input_hash(input: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(input) {
        Ok(value) => content_hash(&canonical_json(&value)),
        Err(_) => content_hash(input),
    }
}

fn canonical_json(value: &serde_json::Value) -> String {
    serde_json::to_string(&canonical_value(value)).unwrap_or_else(|_| value.to_string())
}

fn canonical_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<_, _> = map
                .iter()
                .map(|(key, value)| (key.clone(), canonical_value(value)))
                .collect();
            serde_json::Value::Object(sorted.into_iter().collect())
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonical_value).collect())
        }
        other => other.clone(),
    }
}

/// Runs one tool with the reliable state machine.
///
/// `owner` must be unique to this worker/attempt. The function claims the
/// operation, consults the tool's recovery capability when the previous outcome
/// is unknown, and persists every transition. It returns the observation on
/// success; `ReliableExecutionError::Tool` is safe to soften, while
/// `ReliableExecutionError::Hard` must abort and leave the operation for the
/// caller/operator.
pub async fn execute_reliable(
    tool: &dyn BaseTool,
    context: &ToolOperationContext,
    input: String,
    store: &dyn ToolOperationStore,
    owner: &str,
    timeout: Option<Duration>,
) -> Result<String, ReliableExecutionError> {
    let input_hash = operation_input_hash(&input);
    let mut record = match store
        .load(&context.operation_id)
        .await
        .map_err(store_error)?
    {
        Some(record) => record,
        None => {
            let prepared = OperationRecord::prepared(context, input_hash.clone(), input.clone());
            if store.create(prepared.clone()).await.map_err(store_error)? {
                log::debug!(
                    target: "lc_agents::reliable",
                    "operation {} prepared for tool {}",
                    context.operation_id,
                    context.tool_name
                );
                prepared
            } else {
                // Another worker created it between load and create.
                store
                    .load(&context.operation_id)
                    .await
                    .map_err(store_error)?
                    .ok_or_else(|| {
                        hard(format!(
                            "operation {} disappeared after a concurrent create",
                            context.operation_id
                        ))
                    })?
            }
        }
    };

    if record.input_hash != input_hash {
        return Err(hard(format!(
            "operation {} was reused with different parameters; manual review required",
            context.operation_id
        )));
    }

    match record.state {
        ToolOperationState::Succeeded => {
            return record.observation.ok_or_else(|| {
                hard(format!(
                    "operation {} is marked succeeded but has no stored result",
                    context.operation_id
                ))
            });
        }
        ToolOperationState::Failed => {
            return Err(ReliableExecutionError::Tool {
                error: ToolError::ExecutionFailed(
                    record
                        .error
                        .unwrap_or_else(|| "previous operation failed".to_string()),
                ),
                definitely_not_executed: true,
            });
        }
        ToolOperationState::NeedsReview => {
            return Err(unknown(format!(
                "operation {} needs operator review{}",
                context.operation_id,
                record
                    .error
                    .as_deref()
                    .map(|error| format!(": {error}"))
                    .unwrap_or_default()
            )));
        }
        ToolOperationState::Prepared
        | ToolOperationState::InFlight
        | ToolOperationState::Unknown => {}
    }

    if !store
        .claim(&context.operation_id, owner)
        .await
        .map_err(store_error)?
    {
        return Err(hard(format!(
            "operation {} is currently owned by another worker",
            context.operation_id
        )));
    }
    // Keep the local copy aligned with the claim so `compare_and_swap` can
    // fence a stale owner.
    record.owner = Some(owner.to_string());
    log::debug!(
        target: "lc_agents::reliable",
        "operation {} claimed by {}",
        context.operation_id,
        owner
    );

    let result = run_claimed(tool, context, input, store, owner, timeout, record).await;
    if let Err(error) = store.release(&context.operation_id, owner).await {
        log::warn!(
            target: "lc_agents::reliable",
            "failed to release operation {}: {error}",
            context.operation_id
        );
    }
    result
}

/// Operator decision for an operation whose outcome cannot be determined
/// automatically.
#[derive(Debug, Clone)]
pub enum OperationResolution {
    /// The external operation is known to have succeeded; store this result.
    Succeeded(String),
    /// The external operation is known to have failed; store this reason.
    Failed(String),
    /// Keep the operation blocked for further review with a note.
    NeedsReview(String),
    /// Return it to the unknown pool so a later recovery may try again.
    Unknown(String),
}

/// Applies an operator decision to a non-terminal operation.
///
/// The operator must win the claim (a live worker still executing blocks this),
/// the transition is persisted with compare-and-swap, and the claim is released.
/// The decision note is stored in `error` for audit.
pub async fn resolve_operation(
    store: &dyn ToolOperationStore,
    operation_id: &str,
    operator: &str,
    resolution: OperationResolution,
) -> Result<OperationRecord, ReliableExecutionError> {
    let Some(record) = store.load(operation_id).await.map_err(store_error)? else {
        return Err(hard(format!("operation {operation_id} not found")));
    };
    if !store
        .claim(operation_id, operator)
        .await
        .map_err(store_error)?
    {
        return Err(hard(format!(
            "operation {operation_id} is currently owned by another worker"
        )));
    }
    let (state, observation, error) = match resolution {
        OperationResolution::Succeeded(observation) => {
            (ToolOperationState::Succeeded, Some(observation), None)
        }
        OperationResolution::Failed(message) => (ToolOperationState::Failed, None, Some(message)),
        OperationResolution::NeedsReview(note) => {
            (ToolOperationState::NeedsReview, None, Some(note))
        }
        OperationResolution::Unknown(note) => (ToolOperationState::Unknown, None, Some(note)),
    };
    let mut next = record.with_state(state, observation, error);
    next.owner = Some(operator.to_string());
    let result = cas(store, &mut next).await;
    if let Err(error) = store.release(operation_id, operator).await {
        log::warn!(
            target: "lc_agents::reliable",
            "failed to release operation {operation_id} after operator resolution: {error}"
        );
    }
    result?;
    log::info!(
        target: "lc_agents::reliable",
        "operation {operation_id} resolved by {operator}: {:?}",
        next.state
    );
    Ok(next)
}

async fn run_claimed(
    tool: &dyn BaseTool,
    context: &ToolOperationContext,
    input: String,
    store: &dyn ToolOperationStore,
    owner: &str,
    timeout: Option<Duration>,
    mut record: OperationRecord,
) -> Result<String, ReliableExecutionError> {
    // An in-flight/unknown operation needs reconciliation before a retry. An
    // idempotent tool may retry directly; a recoverable tool is asked first.
    if matches!(
        record.state,
        ToolOperationState::InFlight | ToolOperationState::Unknown
    ) {
        match tool.reliability() {
            ToolReliability::Recoverable => {
                // Recovery sees the prior attempt count, not a hardcoded 1.
                let mut recovery_context = context.clone();
                recovery_context.attempt = record.attempts;
                let recovery = match recover_with_heartbeat(
                    tool,
                    &recovery_context,
                    &input,
                    store,
                    owner,
                    timeout,
                )
                .await
                {
                    Ok(recovery) => recovery,
                    Err(error) => {
                        let message = error.to_string();
                        // A query timeout/failure leaves the external outcome
                        // unknown; persist that conservative state before
                        // returning the hard pause.
                        let mut next = record.with_state(
                            ToolOperationState::Unknown,
                            None,
                            Some(message.clone()),
                        );
                        if let Err(cas_error) = cas(store, &mut next).await {
                            log::warn!(
                                target: "lc_agents::reliable",
                                "could not persist unknown state for operation {}: {cas_error}",
                                context.operation_id
                            );
                        }
                        return Err(unknown(format!(
                            "recovery query for operation {} did not complete: {message}",
                            context.operation_id
                        )));
                    }
                };
                match recovery {
                    RecoveryResult::Succeeded(observation) => {
                        let mut next = record.with_state(
                            ToolOperationState::Succeeded,
                            Some(observation.clone()),
                            None,
                        );
                        cas(store, &mut next).await?;
                        return Ok(observation);
                    }
                    RecoveryResult::ConfirmedNotExecuted => {
                        // The provider confirmed it did not run, but its
                        // idempotency key may already be outside the retention
                        // window. Retrying then is a new request at the
                        // provider; keep the operation unknown instead.
                        if let Some(refusal) = retry_window_exhausted(tool, &record, now_ms()) {
                            let mut next = record.with_state(
                                ToolOperationState::Unknown,
                                None,
                                Some(refusal.to_string()),
                            );
                            cas(store, &mut next).await?;
                            return Err(ReliableExecutionError::RetryRefused(refusal));
                        }
                    }
                    RecoveryResult::ConfirmedFailed {
                        retryable,
                        partial_effect,
                        message,
                    } => {
                        if partial_effect {
                            let mut next = record.with_state(
                                ToolOperationState::NeedsReview,
                                None,
                                Some(message.clone()),
                            );
                            cas(store, &mut next).await?;
                            return Err(unknown(format!(
                                "operation {} failed with a possible partial effect: {message}",
                                context.operation_id
                            )));
                        }
                        let mut next = record.with_state(
                            ToolOperationState::Failed,
                            None,
                            Some(message.clone()),
                        );
                        cas(store, &mut next).await?;
                        return Err(ReliableExecutionError::Tool {
                            error: ToolError::ExecutionFailed(if retryable {
                                format!("{message} (retryable)")
                            } else {
                                message
                            }),
                            definitely_not_executed: true,
                        });
                    }
                    RecoveryResult::StillRunning => {
                        let mut next = record.with_state(
                            ToolOperationState::Unknown,
                            None,
                            Some("recovery query says the operation is still running".to_string()),
                        );
                        cas(store, &mut next).await?;
                        return Err(unknown(format!(
                            "operation {} is still running; retry after it settles",
                            context.operation_id
                        )));
                    }
                    RecoveryResult::Unknown => {
                        let mut next = record.with_state(
                            ToolOperationState::Unknown,
                            None,
                            Some("recovery query could not determine the outcome".to_string()),
                        );
                        cas(store, &mut next).await?;
                        return Err(unknown(format!(
                            "operation {} has an unknown result; no automatic retry",
                            context.operation_id
                        )));
                    }
                }
            }
            ToolReliability::Idempotent => {
                // The tool's contract says the same id is safe to retry — but
                // only while the provider still remembers the id. Once its
                // declared window is exhausted, a retry is a new operation.
                if let Some(refusal) = retry_window_exhausted(tool, &record, now_ms()) {
                    let mut next = record.with_state(
                        ToolOperationState::Unknown,
                        None,
                        Some(refusal.to_string()),
                    );
                    cas(store, &mut next).await?;
                    return Err(ReliableExecutionError::RetryRefused(refusal));
                }
            }
            ToolReliability::Ordinary => {
                return Err(hard(format!(
                    "tool {} uses reliable execution without declaring a reliability contract",
                    context.tool_name
                )));
            }
        }
    }

    // Freeze the retry deadline when the first attempt starts. Computing it
    // during recovery instead would let a later config/tool change
    // retroactively stretch or shrink a key that was already sent.
    if record.attempts == 0 {
        record.retry_deadline_at_ms = tool
            .idempotency_window()
            .map(|window| compute_retry_deadline_ms(now_ms(), window));
    }

    // Persist the intent to call before the side effect. A failure here must
    // block the call.
    record.attempts = record.attempts.saturating_add(1);
    let mut attempt_context = context.clone();
    attempt_context.attempt = record.attempts;
    record = record.with_state(ToolOperationState::InFlight, None, None);
    cas(store, &mut record).await?;

    let result = match call_tool_with_heartbeat(
        tool,
        &attempt_context,
        input,
        store,
        owner,
        timeout,
    )
    .await
    {
        Ok(result) => result,
        Err(error) => return Err(error),
    };
    match result {
        Ok(observation) => {
            let mut next = record.with_state(
                ToolOperationState::Succeeded,
                Some(observation.clone()),
                None,
            );
            cas(store, &mut next).await?;
            Ok(observation)
        }
        Err(error) => {
            // Only the tool can prove that no external side effect happened;
            // the default is conservative (`Unknown`).
            let pre_execution = tool.error_means_not_executed(&error);
            // Honor the tool's sanitizer before persisting/returning the error;
            // the raw variant may embed paths, argv or service credentials.
            let error = tool.handle_error(error).await;
            if pre_execution {
                let mut next =
                    record.with_state(ToolOperationState::Failed, None, Some(error.to_string()));
                cas(store, &mut next).await?;
                return Err(ReliableExecutionError::Tool {
                    error,
                    definitely_not_executed: true,
                });
            }
            let message = format!(
                "operation {} may have executed; result unknown: {error}",
                context.operation_id
            );
            log::warn!(target: "lc_agents::reliable", "{message}");
            let mut next =
                record.with_state(ToolOperationState::Unknown, None, Some(error.to_string()));
            // Losing this transition is not recoverable by the executor; the
            // record stays in flight and a later recovery treats it as unknown.
            cas(store, &mut next).await?;
            Err(unknown(message))
        }
    }
}

/// Runs the tool while renewing the operation claim at one third of the store's
/// lease. Without this, a tool that outlives the lease could be taken over by a
/// second worker and executed twice.
/// Awaits a tool-side future while renewing the operation claim at one third of
/// the store's lease. Without this, a tool or recovery query that outlives the
/// lease could be taken over by a second worker and executed twice.
async fn run_with_heartbeat<F, T>(
    future: F,
    store: &dyn ToolOperationStore,
    context: &ToolOperationContext,
    owner: &str,
) -> Result<Result<T, ToolError>, ReliableExecutionError>
where
    F: Future<Output = Result<T, ToolError>>,
{
    tokio::pin!(future);
    let period = (store.claim_ttl() / 3).max(Duration::from_millis(10));
    let mut heartbeat = tokio::time::interval(period);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // The first tick is immediate; the claim was just taken, so consume it.
    heartbeat.tick().await;
    loop {
        tokio::select! {
            result = &mut future => return Ok(result),
            _ = heartbeat.tick() => {
                if !store
                    .claim(&context.operation_id, owner)
                    .await
                    .map_err(store_error)?
                {
                    return Err(hard(format!(
                        "operation {} claim lease was lost; aborting without retry",
                        context.operation_id
                    )));
                }
            }
        }
    }
}

async fn call_tool_with_heartbeat(
    tool: &dyn BaseTool,
    context: &ToolOperationContext,
    input: String,
    store: &dyn ToolOperationStore,
    owner: &str,
    timeout: Option<Duration>,
) -> Result<Result<String, ToolError>, ReliableExecutionError> {
    run_with_heartbeat(
        call_tool(tool, context, input, timeout),
        store,
        context,
        owner,
    )
    .await
}

/// Queries the tool for an existing operation, with the same timeout and claim
/// heartbeat as normal execution.
async fn recover_with_heartbeat(
    tool: &dyn BaseTool,
    context: &ToolOperationContext,
    input: &str,
    store: &dyn ToolOperationStore,
    owner: &str,
    timeout: Option<Duration>,
) -> Result<RecoveryResult, ReliableExecutionError> {
    let query = async {
        match timeout {
            Some(limit) => {
                match tokio::time::timeout(limit, tool.recover_operation(context, input)).await {
                    Ok(result) => result,
                    Err(_) => Err(ToolError::Timeout(limit.as_secs().max(1))),
                }
            }
            None => tool.recover_operation(context, input).await,
        }
    };
    match run_with_heartbeat(query, store, context, owner).await? {
        Ok(recovery) => Ok(recovery),
        Err(error) => Err(unknown(format!(
            "recovery query for operation {} failed: {error}",
            context.operation_id
        ))),
    }
}

async fn call_tool(
    tool: &dyn BaseTool,
    context: &ToolOperationContext,
    input: String,
    timeout: Option<Duration>,
) -> Result<String, ToolError> {
    match timeout {
        Some(limit) => {
            match tokio::time::timeout(limit, tool.run_with_operation(context, input)).await {
                Ok(result) => result,
                Err(_) => Err(ToolError::Timeout(limit.as_secs().max(1))),
            }
        }
        None => tool.run_with_operation(context, input).await,
    }
}

async fn cas(
    store: &dyn ToolOperationStore,
    record: &mut OperationRecord,
) -> Result<(), ReliableExecutionError> {
    let expected_version = record.version;
    if store
        .compare_and_swap(expected_version, record.clone())
        .await
        .map_err(store_error)?
    {
        record.version = expected_version.saturating_add(1);
        Ok(())
    } else {
        Err(hard(
            "operation state changed concurrently; refusing to continue".to_string(),
        ))
    }
}

fn store_error(error: OperationStoreError) -> ReliableExecutionError {
    hard(format!("tool operation store failed: {error}"))
}

/// Safety margin subtracted from a tool's idempotency window to absorb clock
/// skew and request latency: at most 10% of the window, capped at 5 minutes.
const MAX_IDEMPOTENCY_MARGIN: Duration = Duration::from_secs(300);

fn idempotency_margin(window: Duration) -> Duration {
    (window / 10).min(MAX_IDEMPOTENCY_MARGIN)
}

/// Returns the absolute instant (Unix ms) after which retrying with the same
/// operation id is no longer safe.
///
/// `attempt_at_ms` is when this first attempt starts, not when recovery runs:
/// the provider's retention window starts when the request is sent, so the
/// deadline must be frozen then. A window too large for Unix ms saturates,
/// which keeps the retry allowed rather than misreporting an age.
fn compute_retry_deadline_ms(attempt_at_ms: u64, window: Duration) -> u64 {
    let margin = idempotency_margin(window);
    let effective = window.checked_sub(margin).unwrap_or_default();
    let effective_ms = u64::try_from(effective.as_millis()).unwrap_or(u64::MAX);
    attempt_at_ms.saturating_add(effective_ms)
}

/// Returns typed evidence when retrying the same operation id is no longer safe.
///
/// Only retries (`attempts > 0`) are checked. The verdict uses the deadline
/// stored on the record at the first attempt, never the tool's current window:
/// a later config or tool change must not change how long a key that was
/// already sent remains deduplicated. Records without a stored deadline are
/// refused whenever the tool declares a window, and keep the legacy
/// "unqualified idempotency" behavior only while the tool declares none.
fn retry_window_exhausted(
    tool: &dyn BaseTool,
    record: &OperationRecord,
    now_ms: u64,
) -> Option<RetryRefused> {
    if record.attempts == 0 {
        return None;
    }
    let first = record.first_attempt_at_ms;
    if first != 0 && now_ms < first {
        return Some(retry_refused(
            record,
            RetryRefusalReason::FirstAttemptInFuture,
            now_ms,
        ));
    }
    match record.retry_deadline_at_ms {
        Some(deadline) => {
            if now_ms >= deadline {
                Some(retry_refused(
                    record,
                    RetryRefusalReason::DeadlinePassed,
                    now_ms,
                ))
            } else {
                None
            }
        }
        None => {
            if tool.idempotency_window().is_none() {
                None
            } else {
                Some(retry_refused(
                    record,
                    RetryRefusalReason::MissingDeadline,
                    now_ms,
                ))
            }
        }
    }
}

fn retry_refused(
    record: &OperationRecord,
    reason: RetryRefusalReason,
    now_ms: u64,
) -> RetryRefused {
    RetryRefused {
        operation_id: record.operation_id.clone(),
        run_id: record.run_id.clone(),
        tool_name: record.tool_name.clone(),
        reason,
        first_attempt_at_ms: record.first_attempt_at_ms,
        retry_deadline_at_ms: record.retry_deadline_at_ms,
        now_ms,
    }
}

fn hard(message: String) -> ReliableExecutionError {
    ReliableExecutionError::Hard(message)
}

fn unknown(message: String) -> ReliableExecutionError {
    ReliableExecutionError::Unknown { message }
}
