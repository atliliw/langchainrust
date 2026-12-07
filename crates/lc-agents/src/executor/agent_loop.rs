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
use super::tools::tool_error_observation;
use super::AgentError;
use crate::approval::ApprovalDecision;
use crate::metrics::AgentMetrics;
use crate::resume::PendingApproval;
use crate::types::{AgentAction, AgentOutput, AgentStep, ToolInput};
use lc_callbacks::RunTree;
use lc_core::runnables::RunnableConfig;
use std::collections::HashMap;
use std::time::Instant;

//
// The checkpoint context + approval-decision application live in `super::tool_gate`
// (`ResumeCtx` / `apply_approval_decision`) so the stream path shares them.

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
        // AGENT-02: resume a previously checkpointed run for this thread.
        let (inputs, intermediate_steps, start_iteration) = match (
            &self.run_checkpointer,
            &self.thread_id,
        ) {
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
                    (inputs, intermediate_steps, 0)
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
                            (inputs, intermediate_steps, 0)
                        }
                        Ok(Some(state)) => {
                            metrics.tool_calls = state.tool_calls;
                            metrics.total_tokens = state.tokens;
                            (state.inputs, state.steps, state.iteration)
                        }
                        Ok(None) => (inputs, intermediate_steps, 0),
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
            _ => (inputs, intermediate_steps, 0),
        };

        let result = self
            .run_agent_loop_from(
                inputs,
                intermediate_steps,
                start_iteration,
                root_run,
                metrics,
                config,
                None,
            )
            .await;

        if result.is_ok() {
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
                    inputs: HashMap::new(),
                    steps: Vec::new(),
                    iteration: 0,
                    tool_calls: metrics.tool_calls,
                    tokens: metrics.total_tokens,
                    completed: true,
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
            if let (Some(checkpointer), Some(thread)) = (&self.run_checkpointer, &self.thread_id) {
                let state = super::run_checkpoint::AgentRunState {
                    inputs: inputs.clone(),
                    steps: intermediate_steps.clone(),
                    iteration,
                    tool_calls: metrics.tool_calls,
                    tokens: metrics.total_tokens,
                    completed: false,
                };
                if let Err(error) = checkpointer.save(thread, &state).await {
                    log::warn!(
                        target: "lc_agents::run_checkpoint",
                        "failed to save run checkpoint for thread '{thread}': {error}"
                    );
                }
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

            let output = self
                .plan_cached(&intermediate_steps, &inputs, metrics, config)
                .await?;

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
                        intermediate_steps.push(AgentStep::new(action, observation));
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
                        trace_id: root_run.trace_id.map(|id| id.to_string()),
                        skip_tool: false,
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
                    let (observation, executed) = match self
                        .execute_tool_inner(&action, root_run, resume_ctx.as_ref(), None)
                        .await
                    {
                        Ok(pair) => pair,
                        Err(e @ AgentError::ToolExecutionError(_)) => {
                            // The tool actually ran and failed (possibly after a
                            // side effect): it consumes a max_tool_calls slot,
                            // exactly like the parallel path's F-21 handling.
                            (tool_error_observation(&e), true)
                        }
                        Err(AgentError::ToolNotFound(name)) => {
                            (format!("[Tool not found: {name}]"), false)
                        }
                        Err(e) => return Err(e),
                    };

                    // stage-G G6 / H2: count the call only when it actually executed.
                    // The gate's typed outcome decides this; tool output cannot spoof it.
                    if executed {
                        metrics.tool_calls += 1;
                    }

                    if self.verbose {
                        log::info!("Observation: {}", observation);
                    }

                    intermediate_steps.push(AgentStep::new(action, observation));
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

                    let (observations, executed) = self
                        .execute_tools_parallel(
                            &actions,
                            root_run,
                            self.budget.as_ref(),
                            loop_start,
                            metrics.tool_calls,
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
                        intermediate_steps.push(AgentStep::new(action, observation));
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
    ) -> Result<(Vec<String>, usize), AgentError> {
        let gate = ToolGate::from_executor(self);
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
    ) -> Result<(String, bool), AgentError> {
        let gate = ToolGate::from_executor(self);
        let outcome = gate
            .execute_one(action, root_run, resume_ctx, pre_decided)
            .await?;
        let executed = outcome.executed();
        Ok((outcome.into_observation(), executed))
    }
}
