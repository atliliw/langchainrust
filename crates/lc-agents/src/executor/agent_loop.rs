// lc-agents/src/executor/agent_loop.rs
//! `AgentExecutor`'s decision loop: the main agent loop plus sequential/parallel tool
//! execution.
//!
//! Works alongside `executor.rs` (struct + builder + invoke/stream entry points) and
//! `plan.rs` (cached planning).

use super::budget::{
    budget_cost_gate, budget_iteration_gate, budget_token_gate, budget_tool_gate, BudgetConfig,
};
use super::engine::{AgentExecutor, MaxIterationsPolicy};
use super::tool_gate::{ResumeCtx, ToolGate};
use super::tools::{tool_error_observation, wrap_tool_output};
use super::AgentError;
use crate::approval::ApprovalDecision;
use crate::hooks::ToolResultContext;
use crate::metrics::AgentMetrics;
use crate::reliable::{execute_reliable, OperationRecord, ReliableExecutionError};
use crate::resume::PendingApproval;
use crate::types::{AgentAction, AgentOutput, AgentStep, ToolInput};
use lc_callbacks::RunTree;
use lc_core::runnables::RunnableConfig;
use lc_core::tools::ToolOperationContext;
use lc_shared::decision::content_hash;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

/// Gives every planned action a stable tool-call id (0.35.0).
///
/// Text-parsed agents (ReAct) do not carry a provider id. Recovery filters and
/// reliable-tool de-duplication need one, so the id is derived from the run,
/// iteration, index and exact call, and persisted with the plan. Re-deriving it
/// for the same planned call is deterministic.
pub(crate) fn ensure_tool_call_ids(output: &mut AgentOutput, run_id: &str, iteration: usize) {
    match output {
        AgentOutput::Action(action) => ensure_one_tool_call_id(action, run_id, iteration, 0),
        AgentOutput::Actions(actions) => {
            for (index, action) in actions.iter_mut().enumerate() {
                ensure_one_tool_call_id(action, run_id, iteration, index);
            }
        }
        AgentOutput::Finish(_) => {}
    }
}

// Recovery keys receipts by call ID. A repeated ID could consume the first
// receipt and send the second action through the fresh-execution path.
pub(super) fn validate_batch_ids(actions: &[AgentAction]) -> Result<(), AgentError> {
    let mut seen = std::collections::HashSet::new();
    for id in actions.iter().filter_map(|a| a.tool_call_id.as_deref()) {
        if !seen.insert(id) {
            return Err(AgentError::Other(
                "duplicate tool call ID in action batch".into(),
            ));
        }
    }
    Ok(())
}

fn ensure_one_tool_call_id(action: &mut AgentAction, run_id: &str, iteration: usize, index: usize) {
    if action
        .tool_call_id
        .as_deref()
        .is_some_and(|id| !id.is_empty())
    {
        return;
    }
    let input = serde_json::to_string(&action.tool_input).unwrap_or_default();
    let fingerprint = format!("{run_id}:{iteration}:{index}:{}:{input}", action.tool);
    action.tool_call_id = Some(format!(
        "call-{}",
        content_hash(&fingerprint).replace(':', "-")
    ));
}

// Provider call IDs are the checkpoint's only link to approved operations.
// Distinct business IDs can create distinct records even when a provider
// reused one call ID across planning rounds. Never guess which receipt wins.
fn validate_recovery_records(run_id: &str, records: &[OperationRecord]) -> Result<(), AgentError> {
    let mut calls = std::collections::HashSet::new();
    for record in records {
        if record.run_id != run_id || record.tool_call_id.is_empty() {
            return Err(AgentError::Resume(
                "operation record lacks a matching run or stable tool call ID".into(),
            ));
        }
        if !calls.insert(record.tool_call_id.as_str()) {
            return Err(AgentError::Resume(
                "ambiguous operation records for one tool call ID; reconcile before recovery"
                    .into(),
            ));
        }
    }
    Ok(())
}

//
// The checkpoint context + approval-decision application live in `super::tool_gate`
// (`ResumeCtx` / `apply_approval_decision`) so the stream path shares them.

/// Metadata key carrying the logical run id (distinct from the trace id).
pub(crate) const RUN_ID_METADATA_KEY: &str = "lc_run_id";

/// Returns the logical run id stamped on `root_run`, falling back to the
/// per-execution `RunTree.id` for callers that never stamped one.
pub(crate) fn current_run_id(root_run: &RunTree) -> String {
    root_run
        .metadata
        .get(RUN_ID_METADATA_KEY)
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| root_run.id.to_string())
}

/// Stamps and returns the logical run id for this root run.
pub(crate) fn stamp_run_id(root_run: &mut RunTree) -> String {
    let run_id = current_run_id(root_run);
    root_run.metadata.insert(
        RUN_ID_METADATA_KEY.to_string(),
        Value::String(run_id.clone()),
    );
    run_id
}

/// Records that an operation's observation was folded into the run. The set is
/// checkpointed independently of `steps`, so context compaction cannot make a
/// completed operation look unapplied.
pub(crate) fn mark_applied_tool_call(applied: &mut Vec<String>, tool_call_id: Option<&str>) {
    let Some(tool_call_id) = tool_call_id.filter(|id| !id.is_empty()) else {
        return;
    };
    if !applied.iter().any(|existing| existing == tool_call_id) {
        applied.push(tool_call_id.to_string());
    }
}

/// Best-effort classification for the parallel path, where the gate returns
/// observations rather than typed per-call outcomes.
pub(crate) fn classify_tool_observation(observation: &str) -> crate::durable::ToolOutcome {
    if observation.starts_with("[Tool execution error") {
        crate::durable::ToolOutcome::Error
    } else if observation.starts_with("[DENIED") {
        crate::durable::ToolOutcome::Refused
    } else if observation.starts_with("[Tool not found") {
        crate::durable::ToolOutcome::NotExecuted
    } else {
        crate::durable::ToolOutcome::Ok
    }
}

impl AgentExecutor {
    /// Runs the agent loop from scratch.
    ///
    /// Accumulates `metrics` (LLM calls, tool calls, token usage) as it goes.
    pub(crate) async fn run_agent_loop(
        &self,
        inputs: HashMap<String, String>,
        intermediate_steps: Vec<AgentStep>,
        root_run: &mut RunTree,
        metrics: &mut AgentMetrics,
        config: Option<&RunnableConfig>,
    ) -> Result<String, AgentError> {
        // 0.34.0: every run has a stable identity before any checkpoint or
        // reliable operation record is written. A resumed checkpoint overwrites
        // this with the identity saved by the original process.
        if root_run.trace_id.is_none() {
            root_run.trace_id = Some(root_run.id);
        }
        let mut resumed = false;
        let mut resumed_run_id: Option<String> = None;
        // AGENT-02: resume a previously checkpointed run for this thread.
        let (
            inputs,
            mut intermediate_steps,
            mut start_iteration,
            pending_actions,
            mut applied_tool_calls,
        ) = match (&self.run_checkpointer, &self.thread_id) {
            (Some(checkpointer), Some(thread)) => {
                // Same-process fallback for the case where BOTH the persisted
                // completion marker and the clear failed: this executor knows
                // the thread's last run returned success, so it must not resume
                // the stale checkpoint. One-shot: the marker is removed so a
                // subsequent run can checkpoint normally.
                let completed_in_memory = self
                    .completed_threads
                    .lock()
                    .map(|mut threads| threads.remove(thread))
                    .unwrap_or(false);
                if completed_in_memory {
                    if let Err(error) = checkpointer.clear(thread).await {
                        log::warn!(
                            target: "lc_agents::checkpoint",
                            "failed to clear a completed run checkpoint for thread '{thread}': {error}"
                        );
                    }
                    (inputs, intermediate_steps, 0, Vec::new(), Vec::new())
                } else {
                    match checkpointer.load(thread).await {
                        Ok(Some(state)) if state.completed => {
                            // The previous run finished but its clear failed. Never
                            // resume a finished run's inputs/steps; start fresh and
                            // retire the marker.
                            if let Err(error) = checkpointer.clear(thread).await {
                                log::warn!(
                                    target: "lc_agents::checkpoint",
                                    "failed to clear completed run checkpoint for thread '{thread}': {error}"
                                );
                            }
                            (inputs, intermediate_steps, 0, Vec::new(), Vec::new())
                        }
                        Ok(Some(state)) => {
                            self.task_constraints
                                .restore_or_validate(&state.task_constraints)
                                .map_err(AgentError::Resume)?;
                            if state.run_id.is_none() && self.operation_store.is_some() {
                                return Err(AgentError::Resume(format!(
                                    "run checkpoint for thread '{thread}' has no run_id; reliable \
                                     execution cannot match its operation records"
                                )));
                            }
                            if let Some(run_id) = &state.run_id {
                                if !crate::durable::is_valid_run_id(run_id) {
                                    return Err(AgentError::Resume(format!(
                                        "run checkpoint for thread '{thread}' has an invalid run_id \
                                         '{run_id}'; refusing to resume"
                                    )));
                                }
                                resumed_run_id = Some(run_id.clone());
                            }
                            resumed = true;
                            metrics.tool_calls = state.tool_calls;
                            metrics.total_tokens = state.tokens;
                            (
                                state.inputs,
                                state.steps,
                                state.iteration,
                                state.pending_actions,
                                state.applied_tool_calls,
                            )
                        }
                        Ok(None) => (inputs, intermediate_steps, 0, Vec::new(), Vec::new()),
                        // Do NOT restart from scratch: the checkpoint's completed steps
                        // may contain tools with side effects, and replaying them can
                        // duplicate those effects. A load failure is a resume failure.
                        Err(error) => {
                            return Err(AgentError::Resume(format!(
                                "failed to load run checkpoint for thread '{thread}': {error}"
                            )));
                        }
                    }
                }
            }
            _ => (inputs, intermediate_steps, 0, Vec::new(), Vec::new()),
        };

        let mut inputs = inputs;
        self.bind_catalog(&mut inputs, resumed)?;
        let run_id = self
            .durable_run_id
            .clone()
            .unwrap_or_else(|| resumed_run_id.unwrap_or_else(|| root_run.id.to_string()));
        root_run.metadata.insert(
            RUN_ID_METADATA_KEY.to_string(),
            Value::String(run_id.clone()),
        );

        // 0.35.0: open the durable record before any planning/tool work. A
        // journal write failure aborts here, before a side effect can run.
        let journal_input = inputs.get("input").cloned().unwrap_or_default();
        let created_run = self.durable_begin(root_run, &journal_input).await?;

        // 0.35.0: without a run checkpoint, the journal is the recovery source.
        // Only a non-terminal run is resumed; a finished run must not replay.
        let mut recovered_output: Option<String> = None;
        if !resumed {
            if let Some(journal) = &self.durable_journal {
                let events = journal.events(&run_id).await.map_err(|error| {
                    AgentError::Resume(format!("durable journal read failed: {error}"))
                })?;
                let readiness = crate::durable::readiness_from_events(&events);
                if !created_run && !readiness.complete {
                    // Never rebuild steps from a journal whose recovery data was
                    // redacted, truncated or pruned.
                    return Err(AgentError::Resume(format!(
                        "durable journal for run '{run_id}' is not recovery-complete: {}",
                        readiness.warnings.join("; ")
                    )));
                }
                let terminal = events.last().is_some_and(|event| {
                    matches!(
                        event.event,
                        crate::durable::RunEventKind::RunFinished { .. }
                            | crate::durable::RunEventKind::RunFailed { .. }
                    )
                });
                if !terminal {
                    let mut journal_steps = Vec::new();
                    let mut last_iteration = 0usize;
                    let mut last_plan_actions: Vec<AgentAction> = Vec::new();
                    for event in &events {
                        match &event.event {
                            crate::durable::RunEventKind::StepApplied {
                                action,
                                observation,
                                ..
                            } => {
                                journal_steps
                                    .push(AgentStep::new(action.clone(), observation.clone()));
                                mark_applied_tool_call(
                                    &mut applied_tool_calls,
                                    action.tool_call_id.as_deref(),
                                );
                            }
                            crate::durable::RunEventKind::Plan {
                                iteration,
                                actions,
                                output,
                            } => {
                                last_iteration = last_iteration.max(*iteration);
                                last_plan_actions = actions.clone();
                                if let Some(answer) = output {
                                    recovered_output = Some(answer.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                    if !journal_steps.is_empty() {
                        intermediate_steps = journal_steps;
                        start_iteration = last_iteration.saturating_add(1);
                    }
                    // A crash between `Plan` and `StepApplied` leaves planned
                    // calls with no result. Replay them through the normal
                    // gate before asking the model to plan again; reliable
                    // tools reconcile by operation id instead of re-running.
                    if !last_plan_actions.is_empty()
                        && self
                            .resume_pending_actions(
                                &last_plan_actions,
                                root_run,
                                last_iteration,
                                &mut intermediate_steps,
                                metrics,
                                &mut applied_tool_calls,
                            )
                            .await?
                    {
                        start_iteration = last_iteration.saturating_add(1);
                    }
                }
            }
        }

        if resumed {
            // Replay the exact batch that was planned before the crash first.
            let processed_pending = if pending_actions.is_empty() {
                false
            } else {
                self.resume_pending_actions(
                    &pending_actions,
                    root_run,
                    start_iteration,
                    &mut intermediate_steps,
                    metrics,
                    &mut applied_tool_calls,
                )
                .await?
            };
            // Also fold in reliable operations that may predate the batch
            // checkpoint (old checkpoints / operations created before this
            // field existed).
            let processed_operations = if self.operation_store.is_some() {
                self.reconcile_pending_operations(
                    &run_id,
                    root_run,
                    &mut intermediate_steps,
                    metrics,
                    &mut applied_tool_calls,
                )
                .await?
            } else {
                false
            };
            if processed_pending || processed_operations {
                // The recovered work belonged to the checkpointed iteration;
                // continue with the next one.
                start_iteration = start_iteration.saturating_add(1);
            }
        }

        let result = match recovered_output {
            Some(output) => {
                // The model had already produced the final answer before the
                // crash; do not call it again just to recreate the same text.
                self.record_durable_terminal(
                    root_run,
                    crate::durable::RunEventKind::RunFinished {
                        output: output.clone(),
                        tool_calls: metrics.tool_calls,
                        tokens: metrics.total_tokens,
                    },
                )
                .await;
                Ok(output)
            }
            None => {
                self.run_agent_loop_from(
                    inputs,
                    intermediate_steps,
                    applied_tool_calls,
                    start_iteration,
                    root_run,
                    metrics,
                    config,
                    None,
                )
                .await
            }
        };

        if result.is_ok() {
            let _ = self.mark_workspace_dirty();
            if let (Some(checkpointer), Some(thread)) = (&self.run_checkpointer, &self.thread_id) {
                // In-process completion record: valid even when the two disk
                // operations below both fail.
                if let Ok(mut threads) = self.completed_threads.lock() {
                    threads.insert(thread.clone());
                }
                // Publish a completion marker BEFORE clearing. If the clear
                // fails (the reported bug), the next invocation would otherwise
                // reload this run's old inputs/steps and replay it. With the
                // marker, `load` treats it as finished and starts fresh.
                let finished = super::run_checkpoint::AgentRunState {
                    run_id: None,
                    parent_run_id: None,
                    source_checkpoint_id: None,
                    inputs: HashMap::new(),
                    steps: Vec::new(),
                    iteration: 0,
                    tool_calls: metrics.tool_calls,
                    tokens: metrics.total_tokens,
                    completed: true,
                    pending_actions: Vec::new(),
                    applied_tool_calls: Vec::new(),
                    task_constraints: self.task_constraints.snapshot(),
                };
                if let Err(error) = checkpointer.save(thread, &finished).await {
                    log::warn!(
                        target: "lc_agents::checkpoint",
                        "failed to mark run checkpoint completed for thread '{thread}': {error}"
                    );
                }
                // A failed clear no longer risks replaying the run: the marker
                // above is authoritative. Keep the answer.
                if let Err(error) = checkpointer.clear(thread).await {
                    log::warn!(
                        target: "lc_agents::checkpoint",
                        "failed to clear run checkpoint for thread '{thread}': {error}"
                    );
                }
            }
        }
        result
    }

    /// Persists one run-checkpoint state.
    ///
    /// With reliable execution configured, a write failure is fatal: continuing
    /// would execute a side effect that cannot be found by `run_id` after a
    /// restart. Ordinary agents keep the previous warning-only behavior.
    pub(crate) async fn persist_run_state(
        &self,
        state: &super::run_checkpoint::AgentRunState,
    ) -> Result<(), AgentError> {
        let (Some(checkpointer), Some(thread)) = (&self.run_checkpointer, &self.thread_id) else {
            return Ok(());
        };
        if !state.pending_actions.is_empty() {
            self.mark_workspace_dirty()?;
        }
        if let Err(error) = checkpointer.save(thread, state).await {
            self.checkpoint_capture_invalid
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = self.mark_workspace_dirty();
            if self.operation_store.is_some() || self.workspace_directory.is_some() {
                return Err(AgentError::Resume(format!(
                    "failed to save run checkpoint for thread '{thread}': {error}"
                )));
            }
            log::warn!(
                target: "lc_agents::run_checkpoint",
                "failed to save run checkpoint for thread '{thread}': {error}"
            );
        } else if state.pending_actions.is_empty() {
            if let Err(error) = self.mark_workspace_checkpoint_clean(state) {
                self.checkpoint_capture_invalid
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let _ = self.mark_workspace_dirty();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Captures a snapshot at a committed, tool-idle step boundary and records
    /// its id in the run journal. The caller holds the run's workspace lock, so
    /// no other coordinated writer can change the directory during the copy.
    ///
    /// A capture failure after the checkpoint commit is recorded as an
    /// `environment_snapshot_failed` event and does not abort the run: the
    /// snapshot is evidence, not part of the checkpoint contract. Failure to
    /// write either event is still reported because the journal itself is then
    /// unreliable.
    pub(crate) async fn capture_auto_snapshot(
        &self,
        state: &super::run_checkpoint::AgentRunState,
        config: &super::AutoCaptureConfig,
        root_run: &RunTree,
    ) -> Result<(), AgentError> {
        let workdir = self.workspace_directory.as_deref().ok_or_else(|| {
            AgentError::Other("auto environment capture requires a workspace".to_string())
        })?;
        let journal = self.durable_journal.as_ref().ok_or_else(|| {
            AgentError::Other("auto environment capture requires a durable journal".to_string())
        })?;
        let (run_id, _, _) = self.durable_identity(root_run).ok_or_else(|| {
            AgentError::Other("auto environment capture requires a run id".to_string())
        })?;
        // Source check: never attribute a snapshot to a run whose checkpoint
        // state came from another run id.
        if let Some(checkpoint_run) = state.run_id.as_deref() {
            if checkpoint_run != run_id {
                let message = format!(
                    "checkpoint run id '{checkpoint_run}' does not match durable run '{run_id}'"
                );
                log::warn!(
                    target: "lc_agents::environment",
                    "automatic environment capture rejected at iteration {}: {message}",
                    state.iteration
                );
                return self
                    .record_durable_event(
                        root_run,
                        crate::durable::RunEventKind::Custom {
                            name: "environment_snapshot_failed".to_string(),
                            payload: serde_json::json!({
                                "error": message,
                                "policy_version": config.policy_version,
                                "iteration": state.iteration,
                            }),
                        },
                    )
                    .await;
            }
        }
        let seq = journal
            .events(&run_id)
            .await
            .map_err(|error| AgentError::Resume(format!("auto environment capture: {error}")))?
            .last()
            .map(|event| event.seq + 1)
            .unwrap_or(0);
        let captured = self.capture_tool_states(workdir).and_then(|tool_states| {
            config
                .adapter
                .capture_for_checkpoint(state, seq, &config.policy_version, workdir, tool_states)
                .map_err(|error| AgentError::Other(error.to_string()))
        });
        let snapshot = match captured {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let message = error.to_string();
                log::warn!(
                    target: "lc_agents::environment",
                    "automatic environment capture failed at iteration {}: {message}",
                    state.iteration
                );
                return self
                    .record_durable_event(
                        root_run,
                        crate::durable::RunEventKind::Custom {
                            name: "environment_snapshot_failed".to_string(),
                            payload: serde_json::json!({
                                "error": message,
                                "policy_version": config.policy_version,
                                "iteration": state.iteration,
                            }),
                        },
                    )
                    .await;
            }
        };
        self.record_durable_event(
            root_run,
            crate::durable::RunEventKind::Custom {
                name: "environment_snapshot".to_string(),
                payload: serde_json::json!({
                    "snapshot_id": snapshot.id,
                    "policy_version": snapshot.policy_version,
                    "iteration": state.iteration,
                    "workspace": workdir
                        .canonicalize()
                        .unwrap_or_else(|_| workdir.to_path_buf())
                        .to_string_lossy(),
                }),
            },
        )
        .await
    }

    /// Applies one persisted reliable operation, using the final tool name and
    /// arguments recorded after hooks/approval.
    async fn apply_operation_record(
        &self,
        record: OperationRecord,
        planned: Option<(&AgentAction, usize, usize)>,
        steps: &mut Vec<AgentStep>,
        metrics: &mut AgentMetrics,
        applied: &mut Vec<String>,
    ) -> Result<(), AgentError> {
        let (original_action, iteration, action_index) = match planned {
            Some((action, iteration, index)) => (Some(action), iteration, index),
            // Legacy operation-only checkpoints have no planned call position.
            None => (None, steps.len(), 0),
        };
        let applied_id = record.tool_call_id.clone();
        let Some(store) = &self.operation_store else {
            return Err(AgentError::Resume(format!(
                "operation {} exists but no operation store is configured",
                record.operation_id
            )));
        };
        if record.tool_call_id.is_empty() {
            return Err(AgentError::Resume(format!(
                "operation {} has no stable tool call id; refusing to re-plan",
                record.operation_id
            )));
        }
        let Some(input) = record.input.clone() else {
            return Err(AgentError::Resume(format!(
                "operation {} has no persisted input; cannot recover reliably",
                record.operation_id
            )));
        };
        let Some(tool) = self.tools_by_name.get(&record.tool_name) else {
            return Err(AgentError::Resume(format!(
                "operation {} references unknown tool '{}'",
                record.operation_id, record.tool_name
            )));
        };
        // An older checkpoint may predate the current host restrictions.
        // Recovery can issue a remote query and, if safe, retry the call.
        if let Some(policy) = &self.tool_policy {
            policy
                .check(&record.tool_name)
                .map_err(|error| AgentError::Resume(error.to_string()))?;
        }
        if self.rule_of_two && tool.risk().count_armed() >= 3 {
            return Err(AgentError::Resume(format!(
                "operation {} blocked by Rule of Two for tool '{}'",
                record.operation_id, record.tool_name
            )));
        }
        let business_key = if self.business_fields.contains_key(&record.tool_name) {
            let args: Value = serde_json::from_str(&input)
                .map_err(|_| AgentError::Resume("invalid stored business arguments".into()))?;
            super::effects::business_key(&self.business_fields, &record.tool_name, &args)?
        } else {
            None
        };
        let compatible = match &business_key {
            Some(key) => {
                super::effects::business_operation_id(&record.run_id, key) == record.operation_id
            }
            None => !record.operation_id.starts_with("op-business-"),
        };
        if !compatible {
            return Err(AgentError::Resume(
                "business operation binding changed during recovery".into(),
            ));
        }
        let context = ToolOperationContext {
            operation_id: record.operation_id.clone(),
            run_id: record.run_id.clone(),
            tool_name: record.tool_name.clone(),
            tool_call_id: record.tool_call_id.clone(),
            attempt: 1,
        };
        let owner = uuid::Uuid::now_v7().to_string();
        let governor = self.dispatch_governor();
        if let Some(governor) = &governor {
            let request = crate::ToolGovernanceRequest {
                run_id: context.run_id.clone(),
                tool: context.tool_name.clone(),
                tool_call_id: context.tool_call_id.clone(),
                arguments: serde_json::from_str(&input).map_err(|_| {
                    AgentError::Resume("invalid stored governance arguments".into())
                })?,
                resuming: true,
                principal: self.governance_principal.clone(),
                operation_id: Some(context.operation_id.clone()),
                iteration,
                action_index,
            };
            match governor
                .authorize(&request)
                .await
                .map_err(AgentError::Resume)?
            {
                crate::ToolGovernanceDecision::Allow => {}
                crate::ToolGovernanceDecision::Deny { reason }
                | crate::ToolGovernanceDecision::Pause { reason } => {
                    return Err(AgentError::Resume(reason))
                }
            }
        }
        // A crash can leave a raw operation result without its post-hook receipt.
        // Only the existing operation ID may reconcile an outstanding reservation.
        let mut confirmed = None;
        let effect = if let Some(ledger) = &self.effect_ledger {
            let args: Value = serde_json::from_str(&input)
                .map_err(|_| AgentError::Resume("invalid stored effect arguments".into()))?;
            let (key, parameters) =
                super::effects::reservation(&record.tool_name, &args, business_key);
            match ledger
                .reserve(&key, &parameters)
                .await
                .map_err(AgentError::Resume)?
            {
                super::EffectPermit::Confirmed(output) => {
                    if record.state != crate::reliable::ToolOperationState::Succeeded {
                        return Err(AgentError::Resume(format!(
                            "effect {key} already confirmed but operation {} is unresolved",
                            record.operation_id
                        )));
                    }
                    confirmed = Some(output);
                }
                super::EffectPermit::Send | super::EffectPermit::Unknown => {}
            }
            Some((ledger, key))
        } else {
            None
        };
        let observation = match crate::governance::scope_tool_governance(
            governor,
            self.governance_principal.clone(),
            execute_reliable(
                tool.as_ref(),
                &context,
                input.clone(),
                store.as_ref(),
                &owner,
                self.tool_timeout,
            ),
        )
        .await
        {
            Ok(observation) => {
                metrics.tool_calls = metrics.tool_calls.saturating_add(1);
                if let Some(receipt) = confirmed {
                    receipt
                } else {
                    // Operation records contain the raw result. Recovery must apply
                    // the same output hooks and spotlighting as the live tool gate
                    // before exposing that result to the model.
                    let mut result = ToolResultContext {
                        name: record.tool_name.clone(),
                        result: observation,
                        tool_id: record.tool_call_id.clone(),
                    };
                    for hook in &self.hooks {
                        if let Err(error) = hook.on_after_tool_call(&mut result) {
                            log::warn!("Hook on_after_tool_call error: {}", error);
                        }
                    }
                    let output = if self.spotlight_tool_output {
                        wrap_tool_output(&result.result)
                    } else {
                        result.result
                    };
                    if let Some((ledger, key)) = effect {
                        ledger
                            .confirm(&key, &output)
                            .await
                            .map_err(AgentError::Resume)?;
                    }
                    output
                }
            }
            Err(ReliableExecutionError::Tool { error, .. }) => {
                // Confirmed pre-execution failure: give the model the same
                // error observation it would have seen during the live run.
                format!("[Tool execution error: {error}]")
            }
            Err(ReliableExecutionError::Unknown { message }) => {
                let decision = self
                    .durable_policy
                    .unknown
                    .decide(&crate::durable::UnknownContext {
                        run_id: &record.run_id,
                        tool: &record.tool_name,
                        operation_id: &record.operation_id,
                        message: &message,
                        refusal: None,
                    })
                    .await;
                let text = format!(
                    "unfinished reliable operation {} could not be resolved: {message}",
                    record.operation_id
                );
                return match decision {
                    crate::durable::UnknownDecision::Pause => Err(AgentError::Resume(text)),
                    crate::durable::UnknownDecision::Fail => Err(AgentError::Other(text)),
                };
            }
            Err(ReliableExecutionError::RetryRefused(refusal)) => {
                let message = refusal.to_string();
                let decision = self
                    .durable_policy
                    .unknown
                    .decide(&crate::durable::UnknownContext {
                        run_id: &record.run_id,
                        tool: &record.tool_name,
                        operation_id: &record.operation_id,
                        message: &message,
                        refusal: Some(&refusal),
                    })
                    .await;
                let text = format!(
                    "unfinished reliable operation {} could not be resolved: {message}",
                    record.operation_id
                );
                return match decision {
                    crate::durable::UnknownDecision::Pause => Err(AgentError::Resume(text)),
                    crate::durable::UnknownDecision::Fail => Err(AgentError::Other(text)),
                };
            }
            Err(ReliableExecutionError::Hard(message)) => {
                return Err(AgentError::Resume(format!(
                    "unfinished reliable operation {} could not be resolved: {message}",
                    record.operation_id
                )));
            }
        };

        // Keep the original action in the model-visible step (the live loop did
        // the same); if it is unavailable, reconstruct the final call.
        let action = match original_action
            .filter(|action| action.tool_call_id.as_deref() == Some(record.tool_call_id.as_str()))
        {
            Some(action) => action.clone(),
            None => {
                let tool_input = match serde_json::from_str::<serde_json::Value>(&input) {
                    Ok(value) => ToolInput::Object { value },
                    Err(_) => ToolInput::String { value: input },
                };
                AgentAction {
                    tool: record.tool_name,
                    tool_input,
                    log: String::new(),
                    tool_call_id: Some(record.tool_call_id),
                    server_executed: false,
                }
            }
        };
        steps.push(AgentStep::new(action, observation));
        mark_applied_tool_call(applied, Some(applied_id.as_str()));
        Ok(())
    }

    /// Replays the exact action batch that was planned before a crash.
    ///
    /// For an action whose reliable operation record already exists, the record
    /// is authoritative: the final tool name/arguments are used and hooks or
    /// approval are not re-run. Actions with no record never produced a side
    /// effect; they go through the normal gate again.
    pub(crate) async fn resume_pending_actions(
        &self,
        actions: &[AgentAction],
        root_run: &RunTree,
        iteration: usize,
        steps: &mut Vec<AgentStep>,
        metrics: &mut AgentMetrics,
        applied: &mut Vec<String>,
    ) -> Result<bool, AgentError> {
        validate_batch_ids(actions)?;
        // Approval identity includes the original position, even when earlier
        // actions from this batch have already been committed.
        let pending: Vec<_> = actions
            .iter()
            .enumerate()
            .filter(|(_, action)| {
                action.tool_call_id.as_deref().is_none_or(|id| {
                    !applied.iter().any(|applied_id| applied_id == id)
                        && !steps
                            .iter()
                            .any(|step| step.action.tool_call_id.as_deref() == Some(id))
                })
            })
            .collect();
        if pending.is_empty() {
            return Ok(false);
        }

        let mut records_by_call = HashMap::new();
        if let Some(store) = &self.operation_store {
            let run_id = current_run_id(root_run);
            let records = store.operations_for_run(&run_id).await.map_err(|error| {
                AgentError::Resume(format!("load unfinished operations: {error}"))
            })?;
            validate_recovery_records(&run_id, &records)?;
            records_by_call = records
                .into_iter()
                .map(|record| (record.tool_call_id.clone(), record))
                .collect();
        }

        for (action_index, action) in pending {
            if action.tool == crate::react::agent::PARSE_ERROR_TOOL {
                let observation = match &action.tool_input {
                    ToolInput::String { value } => value.clone(),
                    ToolInput::Object { value } => value.to_string(),
                };
                let applied_id = action.tool_call_id.clone();
                steps.push(AgentStep::new(action.clone(), observation));
                mark_applied_tool_call(applied, applied_id.as_deref());
                self.record_replayed_step(root_run, steps, false).await?;
                continue;
            }

            if let Some(record) = action
                .tool_call_id
                .as_deref()
                .and_then(|id| records_by_call.remove(id))
            {
                if let Some(error) = budget_tool_gate(self.budget.as_ref(), metrics, Instant::now())
                {
                    return Err(error);
                }
                self.apply_operation_record(
                    record,
                    Some((action, iteration, action_index)),
                    steps,
                    metrics,
                    applied,
                )
                .await?;
                self.record_replayed_step(root_run, steps, true).await?;
                continue;
            }

            // No operation record: the original attempt never reached the
            // external side effect. Re-run the normal gate so hooks/approval
            // still apply to this fresh attempt.
            if let Some(error) = budget_tool_gate(self.budget.as_ref(), metrics, Instant::now()) {
                return Err(error);
            }
            let (observation, executed) = match self
                .execute_tool_inner(action, root_run, None, None, iteration, action_index)
                .await
            {
                Ok(pair) => pair,
                Err(error @ AgentError::ToolExecutionError(_)) => {
                    (tool_error_observation(&error), true)
                }
                Err(AgentError::ToolNotFound(name)) => (format!("[Tool not found: {name}]"), false),
                Err(error) => return Err(error),
            };
            if executed {
                metrics.tool_calls = metrics.tool_calls.saturating_add(1);
            }
            let applied_id = action.tool_call_id.clone();
            steps.push(AgentStep::new(action.clone(), observation));
            mark_applied_tool_call(applied, applied_id.as_deref());
            self.record_replayed_step(root_run, steps, executed).await?;
        }
        Ok(true)
    }

    /// Reconciles reliable operations left by a crashed run before the model is
    /// asked to plan again.
    ///
    /// Returns `true` when at least one operation was applied to `steps`, which
    /// means the checkpointed iteration already consumed its tool call and the
    /// loop should continue at the next iteration.
    pub(crate) async fn reconcile_pending_operations(
        &self,
        run_id: &str,
        root_run: &RunTree,
        steps: &mut Vec<AgentStep>,
        metrics: &mut AgentMetrics,
        applied: &mut Vec<String>,
    ) -> Result<bool, AgentError> {
        let Some(store) = &self.operation_store else {
            return Ok(false);
        };
        let records = store
            .operations_for_run(run_id)
            .await
            .map_err(|error| AgentError::Resume(format!("load unfinished operations: {error}")))?;
        validate_recovery_records(run_id, &records)?;
        let mut applied_any = false;
        for record in records {
            // A terminal operation already folded into the checkpoint's steps
            // must not be appended twice. `applied` also covers operations whose
            // steps were removed by context compaction.
            if applied
                .iter()
                .any(|applied_id| applied_id == &record.tool_call_id)
                || steps.iter().any(|step| {
                    step.action.tool_call_id.as_deref() == Some(record.tool_call_id.as_str())
                })
            {
                continue;
            }
            self.apply_operation_record(record, None, steps, metrics, applied)
                .await?;
            self.record_replayed_step(root_run, steps, true).await?;
            applied_any = true;
        }
        Ok(applied_any)
    }

    /// Runs the agent loop starting at a given iteration.
    ///
    /// Cross-process resume (§4.2) uses this to continue from a pending iteration: the
    /// iteration / tool-call budgets keep counting from the checkpoint's accumulated
    /// amounts, and already-completed intermediate steps are not replayed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn run_agent_loop_from(
        &self,
        inputs: HashMap<String, String>,
        mut intermediate_steps: Vec<AgentStep>,
        applied_tool_calls: Vec<String>,
        start_iteration: usize,
        root_run: &mut RunTree,
        metrics: &mut AgentMetrics,
        // A18: per-round planning config (callbacks + trace linkage).
        config: Option<&RunnableConfig>,
        // Set by the approval-resume path: cancelled when the cross-process
        // claim is reclaimed, so this run stops before starting more side
        // effects instead of racing the new owner.
        lease: Option<&lc_core::runnables::CancellationToken>,
    ) -> Result<String, AgentError> {
        let mut applied_tool_calls = applied_tool_calls;
        // Budget gate (§4.2): start the loop timer, used by the max_duration /
        // max_iterations checks.
        let loop_start = Instant::now();

        // G7 → P0-5: the cost gate below reads THIS run's scoped spend
        // (CostTracker::run_cost_usd(root_run.id)) rather than a global baseline
        // delta. The planning LLM is `Arc`-shared across concurrent runs, so two
        // parallel runs each capturing `total_cost_usd()` at start would see the
        // other's interleaved spend in their "incremental" — crossing run scopes
        // via `build_plan_config`'s `RUN_META_COST_SCOPE` metadata keeps each
        // run's bucket isolated.

        for iteration in start_iteration..self.max_iterations {
            if let Some(lease) = lease {
                if lease.is_cancelled() {
                    return Err(AgentError::Resume(
                        "approval claim was reclaimed by another process; stopped the resumed \
                         run to avoid duplicate execution"
                            .to_string(),
                    ));
                }
            }
            // AGENT-02: persist the completed steps before the next planning
            // round. A crash during this round replays only the in-flight step.
            if self.run_checkpointer.is_some() && self.thread_id.is_some() {
                let state = super::run_checkpoint::AgentRunState {
                    run_id: Some(stamp_run_id(root_run)),
                    parent_run_id: None,
                    source_checkpoint_id: None,
                    inputs: inputs.clone(),
                    steps: intermediate_steps.clone(),
                    iteration,
                    tool_calls: metrics.tool_calls,
                    tokens: metrics.total_tokens,
                    completed: false,
                    pending_actions: Vec::new(),
                    applied_tool_calls: applied_tool_calls.clone(),
                    task_constraints: self.task_constraints.snapshot(),
                };
                self.persist_run_state(&state).await?;
                if let Some(config) = &self.auto_capture {
                    if iteration > 0 && iteration % config.every_steps.max(1) == 0 {
                        self.capture_auto_snapshot(&state, config, root_run).await?;
                    }
                }
            }

            if self
                .run_control
                .as_ref()
                .is_some_and(|control| control.is_pause_requested())
            {
                if self.run_checkpointer.is_none() {
                    return Err(AgentError::Other(
                        "pause requires a run checkpointer so the run can continue".to_string(),
                    ));
                }
                // The invoke/resume error handlers record the terminal
                // `RunPaused` event from `AgentError::Paused`; recording it
                // here would duplicate the journal entry.
                return Err(AgentError::Paused(
                    "run paused at a planning boundary; call continue_run".to_string(),
                ));
            }

            // Budget gate: iteration-level (iteration count + wall-clock). Off by default
            // (returns None immediately when the config is None).
            if let Some(err) = budget_iteration_gate(
                self.budget.as_ref(),
                self.max_iterations,
                iteration,
                loop_start,
            ) {
                return Err(err);
            }

            if self.verbose {
                log::info!("=== Iteration {} ===", iteration + 1);
            }

            // 0.21.0 S6.1: context compaction (off by default). Checked before
            // every plan round; drops the oldest whole steps (action + pair
            // observation stay together) when the trigger fires. The same
            // semantics run in the streaming path — the two paths cannot diverge.
            if let Some(config) = &self.compaction {
                let tokens = metrics.total_tokens.unwrap_or(0);
                let (kept, dropped) = config.compact(&intermediate_steps, tokens);
                if dropped > 0 {
                    log::info!(
                        target: "lc_agents::compaction",
                        "compacted {} of {} steps ({} remain)",
                        dropped,
                        dropped + kept.len(),
                        kept.len()
                    );
                    intermediate_steps = kept;
                    metrics.compactions += 1;
                }
            }

            let plan_steps = self.steps_with_constraints(&intermediate_steps)?;
            let planning_run_id = current_run_id(root_run);
            let mut output = self
                .plan_cached(
                    &planning_run_id,
                    iteration,
                    &plan_steps,
                    &inputs,
                    metrics,
                    config,
                    loop_start,
                )
                .await?;
            ensure_tool_call_ids(&mut output, &current_run_id(root_run), iteration);
            if let AgentOutput::Actions(batch) = &output {
                validate_batch_ids(batch)?;
            }

            // 0.35.0: record the planning decision before any tool runs.
            if self.durable_journal.is_some() {
                let event = match &output {
                    AgentOutput::Finish(finish) => crate::durable::RunEventKind::Plan {
                        iteration,
                        actions: Vec::new(),
                        output: Some(finish.output().unwrap_or("").to_string()),
                    },
                    AgentOutput::Action(action) => crate::durable::RunEventKind::Plan {
                        iteration,
                        actions: vec![action.clone()],
                        output: None,
                    },
                    AgentOutput::Actions(actions) => crate::durable::RunEventKind::Plan {
                        iteration,
                        actions: actions.clone(),
                        output: None,
                    },
                };
                self.record_durable_event(root_run, event).await?;
            }

            // Budget gate: cumulative tokens after an LLM call; hard-stops when the limit
            // is exceeded.
            if let Some(err) = budget_token_gate(self.budget.as_ref(), metrics) {
                return Err(err);
            }

            // B3 (0.22.4): cumulative USD spend gate after the LLM call. Reads the
            // shared CostTracker — the same Arc the tracking LLM records into, so the
            // spend reflects the call that just returned. No tracker → no measurement
            // → the limit cannot trip. P0-5: reads THIS run's scoped spend keyed by
            // its root run id (the same label `build_plan_config` stamps into the
            // planning config), so concurrent runs sharing the tracker never bleed
            // spend into each other's incremental budget.
            if let Some(tracker) = &self.cost_tracker {
                let scope = root_run.id.to_string();
                if let Some(err) =
                    budget_cost_gate(self.budget.as_ref(), tracker.run_cost_usd(&scope).await)
                {
                    return Err(err);
                }
            }

            match output {
                AgentOutput::Finish(finish) => {
                    if self.verbose {
                        log::info!("Final answer: {:?}", finish.return_values);
                    }
                    return Ok(finish.output().unwrap_or("").to_string());
                }

                AgentOutput::Action(action) => {
                    // The lease can be lost while the planning LLM call is in
                    // flight; do not start the planned tool after that.
                    if lease.is_some_and(|token| token.is_cancelled()) {
                        return Err(AgentError::Resume(
                            "approval claim was reclaimed by another process; stopped before \
                             executing a tool"
                                .to_string(),
                        ));
                    }
                    // 0.22.0 audit fix (H-A5): the ReAct parse-repair pseudo-tool is
                    // not a real tool — never executed. Its input is fed back as the
                    // observation so the model can re-emit in the correct format;
                    // the agent hard-fails if it fails to parse twice in a row.
                    if action.tool == crate::react::agent::PARSE_ERROR_TOOL {
                        let observation = match &action.tool_input {
                            ToolInput::String { value } => value.clone(),
                            ToolInput::Object { value } => value.to_string(),
                        };
                        if self.verbose {
                            log::info!("Parse repair observation: {}", observation);
                        }
                        if self.durable_journal.is_some() {
                            self.record_durable_event(
                                root_run,
                                crate::durable::RunEventKind::StepApplied {
                                    action: action.clone(),
                                    observation: observation.clone(),
                                    executed: false,
                                },
                            )
                            .await?;
                        }
                        let applied_id = action.tool_call_id.clone();
                        intermediate_steps.push(AgentStep::new(action, observation));
                        mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                        continue;
                    }

                    if self.verbose {
                        log::info!("Action: {}({})", action.tool, action.tool_input);
                    }

                    // Budget gate: check cumulative call count and wall-clock before the
                    // tool runs. H2: `metrics.tool_calls` counts *executed* tools only
                    // (no pre-increment) — a denied / not-found call must not consume
                    // `max_tool_calls` nor trip the gate prematurely.
                    if let Some(err) = budget_tool_gate(self.budget.as_ref(), metrics, loop_start) {
                        return Err(err);
                    }

                    // Persist the exact action before executing it. A crash
                    // during the tool call then resumes this action instead of
                    // re-planning and generating a new tool-call id.
                    if self.run_checkpointer.is_some() && self.thread_id.is_some() {
                        let state = super::run_checkpoint::AgentRunState {
                            run_id: Some(stamp_run_id(root_run)),
                            parent_run_id: None,
                            source_checkpoint_id: None,
                            inputs: inputs.clone(),
                            steps: intermediate_steps.clone(),
                            iteration,
                            tool_calls: metrics.tool_calls,
                            tokens: metrics.total_tokens,
                            completed: false,
                            pending_actions: vec![action.clone()],
                            applied_tool_calls: applied_tool_calls.clone(),
                            task_constraints: self.task_constraints.snapshot(),
                        };
                        self.persist_run_state(&state).await?;
                    }

                    // Cross-process resume (§4.2): build the checkpoint context (only when
                    // a store is configured). Carries a snapshot of the loop context only;
                    // tool_name / arguments / tool_id are filled in by execute_tool_inner
                    // with the final values the approval sees, once the sync hooks finish.
                    // `inputs` / `intermediate_steps` are cloned as snapshots so resume
                    // continues from this batch of intermediate steps without replaying
                    // already-completed tool calls.
                    let pending = PendingApproval {
                        tool_name: action.tool.clone(),
                        arguments: serde_json::Value::Null,
                        tool_id: String::new(),
                        inputs: inputs.clone(),
                        steps: intermediate_steps.clone(),
                        iteration,
                        // H2 / §4.2: the checkpoint stores the *executed-only* count
                        // (no pre-increment, matching `metrics.tool_calls`). The in-flight
                        // tool is neither executed nor counted yet; whether it consumes
                        // `max_tool_calls` is decided on resume against the actual result.
                        tool_calls_consumed: metrics.tool_calls,
                        tokens_consumed: metrics.total_tokens,
                        run_id: Some(stamp_run_id(root_run)),
                        trace_id: root_run.trace_id.map(|id| id.to_string()),
                        skip_tool: false,
                        applied_tool_calls: applied_tool_calls.clone(),
                    };
                    let resume_ctx = self.resume_store.as_ref().map(|store| ResumeCtx {
                        pending: &pending,
                        store,
                    });

                    // 0.20.0 S3.1:工具**执行**错误(工具真的跑了、失败返回 ToolError)
                    // 转 observation 喂回循环,agent 可自救——四条执行路径(顺序/并行 ×
                    // invoke/stream)一致。框架级守卫拒绝(权限策略 / hook 拒绝 /
                    // ControlAbort 交接环与深度中止)不是执行失败,仍
                    // 硬失败上抛:agent 无法靠重规划绕过它们,软化成 observation 会让
                    // 策略拒绝、预算配额与交接环检测形同虚设。
                    // stage-G G1:造化出的 / 未注册工具名 (`ToolNotFound`) 是**软**
                    // observation(工具从未执行,model 可重规划),与 0.20.0 A-H3 并行
                    // 路径钉死的语义一致——同一输入在顺序/并行两条路径不再一硬一软。
                    if self.durable_journal.is_some() {
                        self.record_durable_event(
                            root_run,
                            crate::durable::RunEventKind::ToolStarted {
                                tool_call_id: action.tool_call_id.clone(),
                                tool: action.tool.clone(),
                                input: serde_json::to_string(&action.tool_input)
                                    .unwrap_or_default(),
                            },
                        )
                        .await?;
                    }

                    let (observation, executed, tool_outcome) = match self
                        .execute_tool_inner(
                            &action,
                            root_run,
                            resume_ctx.as_ref(),
                            None,
                            iteration,
                            0,
                        )
                        .await
                    {
                        Ok(pair) => (pair.0, pair.1, crate::durable::ToolOutcome::Ok),
                        Err(e @ AgentError::ToolExecutionError(_)) => {
                            // The tool actually ran and failed (possibly after a
                            // side effect): it consumes a max_tool_calls slot,
                            // exactly like the parallel path's F-21 handling.
                            (
                                tool_error_observation(&e),
                                true,
                                crate::durable::ToolOutcome::Error,
                            )
                        }
                        Err(AgentError::ToolNotFound(name)) => (
                            format!("[Tool not found: {name}]"),
                            false,
                            crate::durable::ToolOutcome::NotExecuted,
                        ),
                        Err(e) => return Err(e),
                    };
                    if self.durable_journal.is_some() {
                        self.record_durable_event(
                            root_run,
                            crate::durable::RunEventKind::ToolFinished {
                                tool_call_id: action.tool_call_id.clone(),
                                tool: action.tool.clone(),
                                outcome: tool_outcome,
                                observation: Some(observation.clone()),
                                error: None,
                            },
                        )
                        .await?;
                    }

                    // stage-G G6 / H2: count the call only when it actually executed.
                    // The gate's typed outcome decides this; tool output cannot spoof it.
                    if executed {
                        metrics.tool_calls += 1;
                    }

                    if self.verbose {
                        log::info!("Observation: {}", observation);
                    }

                    if self.durable_journal.is_some() {
                        self.record_durable_event(
                            root_run,
                            crate::durable::RunEventKind::StepApplied {
                                action: action.clone(),
                                observation: observation.clone(),
                                executed,
                            },
                        )
                        .await?;
                    }

                    let applied_id = action.tool_call_id.clone();
                    intermediate_steps.push(AgentStep::new(action, observation));
                    mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                }

                AgentOutput::Actions(actions) => {
                    if lease.is_some_and(|token| token.is_cancelled()) {
                        return Err(AgentError::Resume(
                            "approval claim was reclaimed by another process; stopped before \
                             executing a tool batch"
                                .to_string(),
                        ));
                    }
                    if self.verbose {
                        log::info!("Parallel actions: {} count", actions.len());
                        for action in &actions {
                            log::info!("  - {}({})", action.tool, action.tool_input);
                        }
                    }

                    // Budget gate: check cumulative call count and wall-clock before the
                    // tool runs.
                    if let Some(err) = budget_tool_gate(self.budget.as_ref(), metrics, loop_start) {
                        return Err(err);
                    }

                    // Persist the whole batch before any member starts. A crash
                    // after only some members created operation records then
                    // still resumes every planned action.
                    if self.run_checkpointer.is_some() && self.thread_id.is_some() {
                        let state = super::run_checkpoint::AgentRunState {
                            run_id: Some(stamp_run_id(root_run)),
                            parent_run_id: None,
                            source_checkpoint_id: None,
                            inputs: inputs.clone(),
                            steps: intermediate_steps.clone(),
                            iteration,
                            tool_calls: metrics.tool_calls,
                            tokens: metrics.total_tokens,
                            completed: false,
                            pending_actions: actions.clone(),
                            applied_tool_calls: applied_tool_calls.clone(),
                            task_constraints: self.task_constraints.snapshot(),
                        };
                        self.persist_run_state(&state).await?;
                    }

                    if self.durable_journal.is_some() {
                        for action in &actions {
                            self.record_durable_event(
                                root_run,
                                crate::durable::RunEventKind::ToolStarted {
                                    tool_call_id: action.tool_call_id.clone(),
                                    tool: action.tool.clone(),
                                    input: serde_json::to_string(&action.tool_input)
                                        .unwrap_or_default(),
                                },
                            )
                            .await?;
                        }
                    }

                    let (observations, executed) = self
                        .execute_tools_parallel(
                            &actions,
                            root_run,
                            self.budget.as_ref(),
                            loop_start,
                            metrics.tool_calls,
                            iteration,
                        )
                        .await?;

                    // The gate returns the executed count; no string sniffing.
                    metrics.tool_calls += executed;

                    if self.verbose {
                        for (i, obs) in observations.iter().enumerate() {
                            log::info!("Observation {}: {}", i + 1, obs);
                        }
                    }

                    // zip 第二参数本身收 IntoIterator,不必显式 .into_iter()
                    // (stable clippy::useless_conversion)。
                    for (action, observation) in actions.into_iter().zip(observations) {
                        if self.durable_journal.is_some() {
                            let outcome = classify_tool_observation(&observation);
                            self.record_durable_event(
                                root_run,
                                crate::durable::RunEventKind::ToolFinished {
                                    tool_call_id: action.tool_call_id.clone(),
                                    tool: action.tool.clone(),
                                    outcome,
                                    observation: Some(observation.clone()),
                                    error: None,
                                },
                            )
                            .await?;
                            self.record_durable_event(
                                root_run,
                                crate::durable::RunEventKind::StepApplied {
                                    action: action.clone(),
                                    observation: observation.clone(),
                                    executed: outcome == crate::durable::ToolOutcome::Ok,
                                },
                            )
                            .await?;
                        }
                        let applied_id = action.tool_call_id.clone();
                        intermediate_steps.push(AgentStep::new(action, observation));
                        mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                    }
                }
            }
        }

        // 0.22.0 C4 fix: the iteration cap is a failure, not a silent
        // placeholder. Default policy fails the run with `MaxIterationsReached`
        // so callers (PlanExecute included) can distinguish "did not converge"
        // from a real answer; `MaxIterationsPolicy::Placeholder` restores the
        // legacy ≤ 0.21.x behavior.
        log::warn!(
            "agent reached max iterations {} without returning a final answer (policy: {:?})",
            self.max_iterations,
            self.on_max_iterations
        );
        if self.on_max_iterations == MaxIterationsPolicy::Error {
            return Err(AgentError::MaxIterationsReached);
        }

        let finish = self.agent.return_stopped_response(&intermediate_steps);
        Ok(finish.output().unwrap_or("").to_string())
    }

    /// Executes multiple tools in parallel.
    ///
    /// Collects successful results and reports failures as error observations
    /// rather than discarding partial results when one tool fails. A tool that
    /// ran and failed (`ToolExecutionError`) or that was never registered
    /// (`ToolNotFound` — e.g. an LLM hallucinated name, 0.20.0 A-H3) becomes an
    /// observation, so the batch's other results survive and the loop can
    /// recover. Non-recoverable framework guardrails — approval `Deny`, hook
    /// `Reject`, permission policy, `ControlAbort` — abort the whole batch hard
    /// (B5): siblings are cancelled via `JoinSet::abort_all`, matching S3.1
    /// semantics. Concurrency is capped by the executor's global
    /// `concurrency_sem`.
    async fn execute_tools_parallel(
        &self,
        actions: &[AgentAction],
        root_run: &RunTree,
        budget: Option<&BudgetConfig>,
        loop_start: Instant,
        base_tool_calls: usize,
        iteration: usize,
    ) -> Result<(Vec<String>, usize), AgentError> {
        let gate = ToolGate::from_executor(self).with_iteration(iteration);
        gate.execute_many(actions, root_run, budget, loop_start, base_tool_calls)
            .await
    }

    /// Executes a single tool with optional cross-process resume integration.
    ///
    /// Delegates to the shared [`ToolGate`] (the same chain the stream path uses),
    /// translating an approval **Deny** into the `[DENIED by approval: …]`
    /// observation the loop feeds back so the model can re-plan.
    ///
    /// - `resume_ctx`: when non-None, the checkpoint (including the final
    ///   `tool_name` / `arguments` / `tool_id` after synchronous-hook mutation) is
    ///   persisted **before** the approval gate and cleared once the decision lands.
    ///   The parallel path (`execute_tools_parallel` → `execute_many`) passes `None` so
    ///   concurrent multi-tool approvals never persist and cannot overwrite each other.
    /// - `pre_decided`: when non-None, the approval handler is skipped and the given
    ///   decision is used directly (cross-process resume).
    pub(crate) async fn execute_tool_inner(
        &self,
        action: &AgentAction,
        root_run: &RunTree,
        resume_ctx: Option<&ResumeCtx<'_>>,
        pre_decided: Option<ApprovalDecision>,
        iteration: usize,
        action_index: usize,
    ) -> Result<(String, bool), AgentError> {
        let gate = ToolGate::from_executor(self)
            .with_iteration(iteration)
            .with_action_index(action_index);
        let outcome = gate
            .execute_one(action, root_run, resume_ctx, pre_decided)
            .await?;
        let executed = outcome.executed();
        Ok((outcome.into_observation(), executed))
    }
}
