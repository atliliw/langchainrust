use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::broadcast;
use tracing::Instrument;

use lc_chains::base::BaseChain;

use crate::protocol::{
    A2AArtifact, A2AMessage, A2ATaskResult, TaskFilter, TaskPushNotification, TaskStatus,
    WorkflowStep,
};
use crate::store::{StoredTask, TaskStore};

use super::handlers::{publish_artifact, publish_status};
use super::message::{
    build_chain_input, build_chain_input_from_history, extract_output, is_auth_required,
    is_input_required,
};
use super::CancelSignal;

/// Maximum number of steps a `workflow/run` request may carry (0.20.0 S4 G2).
///
/// A client-supplied workflow is unbounded input: without a cap, a single request
/// could drive an arbitrarily long serial chain run. The `tasks/runWorkflow`
/// handler rejects workflows beyond this limit with an `invalid_params` error.
pub(crate) const MAX_WORKFLOW_STEPS: usize = 50;

/// RAII guard releasing an in-flight resume claim on drop.
///
/// Uses `std::sync::Mutex` so the release is synchronous and works from `Drop`
/// (no await in drop); the critical section is a single set removal.
pub(crate) struct InflightResume {
    pub(crate) inner: Arc<std::sync::Mutex<HashSet<String>>>,
    pub(crate) task_id: String,
}

impl Drop for InflightResume {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.remove(&self.task_id);
        }
    }
}

/// Sweep tasks older than `ttl` (P1-2).
///
/// Terminal tasks are deleted to bound memory; live tasks that may transition
/// are marked `expired`. Shared by the lazy read-path cleanup and the
/// background [`super::A2AServer::with_background_cleanup`] sweeper.
pub(crate) async fn sweep_expired_tasks(store: &Arc<dyn TaskStore>, ttl: Duration) {
    let Ok(list) = store.list(&TaskFilter::new()).await else {
        return;
    };
    for stored in list {
        if stored.age() < ttl {
            continue;
        }
        if stored.task.status.is_terminal() {
            // Free memory for tasks that have been terminal for > ttl.
            let _ = store.delete(&stored.task.id).await;
        } else if stored.task.status.can_transition_to(&TaskStatus::Expired) {
            let mut expired = stored;
            expired.task.status = TaskStatus::Expired;
            expired.touch();
            let _ = store.upsert(expired).await;
        }
    }
}

/// Runs a compare-and-update transition, reporting conflicts instead of
/// silently dropping them (0.27.0 T2).
///
/// `stored` must already carry the intended next status (the atomic CAS swaps
/// it as-is). Returns `true` when this writer won and the caller should publish
/// its own transition event.
///
/// On `false` a concurrent writer moved the task before ours landed — most
/// commonly a `tasks/cancel` flipping it terminal in the 0.22.0 audit window.
/// That is no longer swallowed: a `tracing::warn` reports the lost race (the
/// winner already broadcast its own state, so we deliberately do *not* double
/// emit). A store `Err` is also surfaced via `tracing::error` instead of the
/// old `.unwrap_or(false)` that collapsed both failure modes into silence.
async fn cas_apply(store: &Arc<dyn TaskStore>, task_id: &str, stored: &StoredTask) -> bool {
    let intended = stored.task.status;
    match store.compare_and_update(task_id, stored.clone()).await {
        Ok(true) => true,
        Ok(false) => {
            tracing::warn!(
                task_id,
                %intended,
                "CAS transition lost to a concurrent writer (e.g. tasks/cancel); the winner already broadcast its own update — not re-publishing",
            );
            false
        }
        Err(e) => {
            tracing::error!(task_id, %intended, error = %e, "store rejected CAS transition");
            false
        }
    }
}

/// Number of attempts (including the first) for a task-transition store read.
const STORE_READ_ATTEMPTS: usize = 3;
/// Delay between retried store reads.
const STORE_READ_RETRY_DELAY: Duration = Duration::from_millis(20);

/// Read a task with bounded retries so a transient store failure does not leave
/// it permanently stuck in a live (`working`) state (F-25).
///
/// The transition points in `run_task` used `if let Ok(Some(s)) =
/// store.get(...)`, which silently swallowed both `Err` and `Ok(None)`: a single
/// backend read hiccup while moving to `completed` meant the transition was
/// skipped and the task sat in `working` forever while the client polled. A
/// bounded retry closes that window; a persistent failure is surfaced via
/// `tracing` instead of disappearing into the `if let`.
pub(crate) async fn read_with_retry(
    store: &Arc<dyn TaskStore>,
    task_id: &str,
) -> Option<StoredTask> {
    for attempt in 0..STORE_READ_ATTEMPTS {
        match store.get(task_id).await {
            Ok(Some(s)) => return Some(s),
            // Task removed/expired; there is nothing left to transition.
            Ok(None) => return None,
            Err(e) if attempt + 1 < STORE_READ_ATTEMPTS => {
                tracing::warn!(
                    task_id, error = %e, attempt,
                    "store read failed; retrying the transition read"
                );
                tokio::time::sleep(STORE_READ_RETRY_DELAY).await;
            }
            Err(e) => {
                tracing::error!(
                    task_id, error = %e, attempt,
                    "store read failed after retries; the task may remain in a live state"
                );
                return None;
            }
        }
    }
    None
}

/// Execute a task in the background: `submitted -> working ->
/// completed/failed/input-required`, guarded by the task state machine so it
/// never clobbers a terminal status (e.g. a task cancelled while the chain
/// was still running).
///
/// Instrumented with a `tracing` span so a trace can follow a single task
/// through its transitions (0.27.0 T2: observability 埋点 / trace 贯通).
#[tracing::instrument(skip_all, fields(task_id = %task_id))]
pub(crate) async fn run_task(
    store: &Arc<dyn TaskStore>,
    chain: Arc<dyn BaseChain>,
    task_id: &str,
    history: Vec<A2AMessage>,
    event_bus: Option<Arc<broadcast::Sender<TaskPushNotification>>>,
    cancel: Arc<CancelSignal>,
) {
    // submitted / input-required -> working
    if let Some(mut stored) = read_with_retry(store, task_id).await {
        // FA-07: a cancel can land between task persistence and the worker
        // starting. The state-transition guard alone is not enough — it merely
        // skips the Working write and then still invokes the chain. A terminal
        // status observed here means the cancellation (or a concurrent finish)
        // already won, so the chain must not run at all: no side effects after
        // a successful cancel.
        if stored.task.status.is_terminal() {
            tracing::debug!(
                status = %stored.task.status,
                "task already terminal before the worker started; skipping the chain"
            );
            return;
        }
        if stored.task.status.can_transition_to(&TaskStatus::Working) {
            stored.task.status = TaskStatus::Working;
            stored.task.status_message = None;
            stored.touch();
            // 0.22.0 audit fix: compare-and-update so a terminal state written
            // concurrently (e.g. tasks/cancel) is not clobbered by this write.
            if cas_apply(store, task_id, &stored).await {
                tracing::debug!("task transitioning to working");
                publish_status(
                    &event_bus,
                    task_id,
                    stored.task.context_id.as_deref(),
                    stored.subscription_id.as_deref(),
                    TaskStatus::Working,
                    None,
                );
            }
        }
    }
    // FA-07: the cancellation handle is registered before the task becomes
    // observable, so a signal that fired before this worker reached here is
    // visible as a pre-set flag (not a lost notification).
    if cancel.is_cancelled() {
        tracing::debug!("cancellation signalled before the chain started; skipping the chain");
        return;
    }

    let input = build_chain_input_from_history(&history, chain.as_ref());
    // B7 point 6: run the chain inside a select so a `tasks/cancel` that flips
    // the task to `cancelled` (and fires the per-task Notify) *terminates* the
    // in-flight execution by dropping the invoke future — it no longer just
    // marks a status and lets the chain keep burning cycles.
    let outcome = tokio::select! {
        result = chain.invoke(input) => result,
        _ = cancel.cancelled() => {
            // Already flipped to `cancelled` by tasks/cancel's CAS before this
            // notification fired; do not transition to a live state.
            tracing::debug!("task cancelled while chain in flight");
            return;
        }
    };
    match outcome {
        Ok(result) => {
            let output = extract_output(&result, &chain.output_keys());
            if let Some(mut stored) = read_with_retry(store, task_id).await {
                if stored.task.status.can_transition_to(&TaskStatus::Completed) {
                    // Persist the artifact with the completed snapshot so a
                    // client that missed the broadcast stream (or reconnects
                    // later) can still read the output from resubscribe /
                    // tasks/get instead of getting an empty artifact list.
                    let artifact = A2AArtifact::text(task_id, output.clone());
                    if !stored
                        .task
                        .artifacts
                        .iter()
                        .any(|existing| existing.artifact_id() == artifact.artifact_id())
                    {
                        stored.task.push_artifact(artifact.clone());
                    }
                    stored.task.status = TaskStatus::Completed;
                    stored.task.status_message = None;
                    stored.result = Some(A2ATaskResult::new(output.clone()));
                    stored.error = None;
                    stored.touch();
                    // 0.22.0 audit fix: CAS so a concurrent cancel/complete
                    // cannot be overwritten (check-then-act race).
                    if cas_apply(store, task_id, &stored).await {
                        tracing::debug!(output_len = output.chars().count(), "task completed");
                        let context_id = stored.task.context_id.clone();
                        let subscription_id = stored.subscription_id.clone();
                        publish_status(
                            &event_bus,
                            task_id,
                            context_id.as_deref(),
                            subscription_id.as_deref(),
                            TaskStatus::Completed,
                            None,
                        );
                        // The streamed artifact carries the output as a text
                        // part (A2A v0.3 TaskArtifact), not a bare string.
                        publish_artifact(
                            &event_bus,
                            task_id,
                            context_id.as_deref(),
                            subscription_id.as_deref(),
                            artifact,
                        );
                    }
                }
            } else {
                // FA-69: the store never evicts a running task now, but a TTL
                // sweep or an external delete can still remove it. Surface the
                // lost write instead of silently discarding a side-effecting
                // chain's result.
                tracing::error!(
                    task_id,
                    "task vanished before its successful result could be persisted; the outcome is lost"
                );
            }
        }
        Err(e) => {
            if is_input_required(&e) || is_auth_required(&e) {
                // P2-3: the chain is asking the client for more information, or
                // for credentials (`auth-required`); both are resumable with
                // another `tasks/send {taskId, message}`.
                let prompt = e.to_string();
                let target = if is_input_required(&e) {
                    TaskStatus::InputRequired
                } else {
                    TaskStatus::AuthRequired
                };
                if let Some(mut stored) = read_with_retry(store, task_id).await {
                    if stored.task.status.can_transition_to(&target) {
                        stored.task.status = target;
                        stored.task.status_message = Some(A2AMessage::agent(prompt.clone()));
                        stored.error = Some(prompt.clone());
                        stored.touch();
                        // 0.22.0 audit fix: CAS transition (see above).
                        if cas_apply(store, task_id, &stored).await {
                            tracing::debug!("task awaiting input/auth");
                            publish_status(
                                &event_bus,
                                task_id,
                                stored.task.context_id.as_deref(),
                                stored.subscription_id.as_deref(),
                                target,
                                Some(&prompt),
                            );
                        }
                    }
                }
            } else if let Some(mut stored) = read_with_retry(store, task_id).await {
                if stored.task.status.can_transition_to(&TaskStatus::Failed) {
                    stored.task.status = TaskStatus::Failed;
                    stored.task.status_message = Some(A2AMessage::agent(e.to_string()));
                    stored.error = Some(e.to_string());
                    stored.touch();
                    // 0.22.0 audit fix: CAS transition (see above).
                    if cas_apply(store, task_id, &stored).await {
                        tracing::error!(error = %e, "task failed");
                        publish_status(
                            &event_bus,
                            task_id,
                            stored.task.context_id.as_deref(),
                            stored.subscription_id.as_deref(),
                            TaskStatus::Failed,
                            Some(&e.to_string()),
                        );
                    }
                }
            } else {
                // FA-69: same diagnostic as the success path — a vanished task
                // silently loses the chain failure (and any side effects).
                tracing::error!(
                    task_id,
                    "task vanished before its failure could be persisted; the chain error is lost"
                );
            }
        }
    }
}

/// Execute a workflow in the background: run each step's chain in order, aggregate
/// per-step outputs, and finalize the backing task (`working -> completed/failed`),
/// guarded by the task state machine so a cancelled task is not clobbered.
///
/// The handler acknowledges the `working` task immediately and spawns this; the
/// client polls `tasks/get` for the outcome (0.20.0 S4 G2).
///
/// Instrumented with a `tracing` span (0.27.0 T2: observability 埋点).
#[tracing::instrument(skip_all, fields(task_id = %task_id))]
pub(crate) async fn run_workflow(
    store: &Arc<dyn TaskStore>,
    steps: Vec<WorkflowStep>,
    chains: Vec<Arc<dyn BaseChain>>,
    task_id: &str,
    event_bus: Option<Arc<broadcast::Sender<TaskPushNotification>>>,
    cancel: Arc<CancelSignal>,
) {
    let mut results: Vec<(String, String)> = Vec::new();
    let mut failure: Option<(String, String)> = None; // (step_id, message)
    let mut cancelled = false;
    for (step, chain) in steps.iter().zip(chains.iter()) {
        if cancel.is_cancelled() {
            cancelled = true;
            break;
        }
        let span = tracing::debug_span!("run_workflow.step", step_id = %step.id);
        let input = build_chain_input(&step.message.content, chain.as_ref());
        // Mirror `run_task`: a cancel while the step is in flight drops the
        // chain future instead of letting every remaining step run.
        let step_result = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
            result = chain.invoke(input).instrument(span) => result,
        };
        match step_result {
            Ok(result) => {
                let output = extract_output(&result, &chain.output_keys());
                tracing::debug!(step_id = %step.id, "workflow step completed");
                // B2 (0.26.0): aggregate as an ordered `Vec<(step_id, output)>`
                // keyed by execution index, NOT a serde_json::Map — with
                // `preserve_order` off the map is a BTreeMap that reorders by
                // step_id alphabetically, so `["s2","s1"]` became
                // `"second\nfirst"`, breaking the documented execution order.
                results.push((step.id.clone(), output));
            }
            Err(e) => {
                tracing::warn!(step_id = %step.id, error = %e, "workflow step failed");
                failure = Some((step.id.clone(), e.to_string()));
                break;
            }
        }
    }
    // `tasks/cancel` already CAS-transitioned the task; do not write a
    // completion/failure over it.
    if cancelled {
        tracing::debug!("workflow cancelled before completion");
        return;
    }

    let aggregated = results
        .iter()
        .map(|(_, output)| output.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let Ok(Some(mut finalize)) = store.get(task_id).await else {
        return;
    };
    match failure {
        Some((step_id, message)) => {
            if finalize.task.status.can_transition_to(&TaskStatus::Failed) {
                finalize.task.status = TaskStatus::Failed;
                finalize.task.status_message = Some(A2AMessage::agent(format!(
                    "step `{step_id}` failed: {message}"
                )));
                // B2 (0.26.0): a failing workflow no longer discards the outputs
                // of steps that already ran — routes.rs:432 documents that "the
                // results already aggregated are still returned" on failure, but
                // the code only ever wrote `error` and never `result`. Surface
                // the partial aggregation (may be empty when the first step
                // failed) so callers see what completed before the failure.
                let mut artifact = None;
                if !aggregated.is_empty() {
                    finalize.result = Some(A2ATaskResult::new(aggregated.clone()));
                    let partial = A2AArtifact::text(task_id, aggregated.clone());
                    finalize.task.push_artifact(partial.clone());
                    artifact = Some(partial);
                }
                finalize.error = Some(format!("step `{step_id}` failed: {message}"));
                let error = finalize.error.clone();
                finalize.touch();
                // 0.22.0 audit fix: CAS so a concurrent cancel cannot be
                // overwritten by the workflow's failure write.
                if cas_apply(store, task_id, &finalize).await {
                    let context_id = finalize.task.context_id.clone();
                    let subscription_id = finalize.subscription_id.clone();
                    publish_status(
                        &event_bus,
                        task_id,
                        context_id.as_deref(),
                        subscription_id.as_deref(),
                        TaskStatus::Failed,
                        error.as_deref(),
                    );
                    if let Some(artifact) = artifact {
                        publish_artifact(
                            &event_bus,
                            task_id,
                            context_id.as_deref(),
                            subscription_id.as_deref(),
                            artifact,
                        );
                    }
                }
            }
        }
        None => {
            if finalize
                .task
                .status
                .can_transition_to(&TaskStatus::Completed)
            {
                finalize.task.status = TaskStatus::Completed;
                finalize.task.status_message = None;
                let task_result = A2ATaskResult::new(aggregated.clone());
                finalize.result = Some(task_result);
                let artifact = A2AArtifact::text(task_id, aggregated);
                finalize.task.push_artifact(artifact.clone());
                finalize.error = None;
                finalize.touch();
                // 0.22.0 audit fix: CAS so a concurrent cancel cannot be
                // overwritten by the workflow's completion write.
                if cas_apply(store, task_id, &finalize).await {
                    let context_id = finalize.task.context_id.clone();
                    let subscription_id = finalize.subscription_id.clone();
                    publish_status(
                        &event_bus,
                        task_id,
                        context_id.as_deref(),
                        subscription_id.as_deref(),
                        TaskStatus::Completed,
                        None,
                    );
                    publish_artifact(
                        &event_bus,
                        task_id,
                        context_id.as_deref(),
                        subscription_id.as_deref(),
                        artifact,
                    );
                }
            }
        }
    }
}
