// lc-agents/src/executor/tool_gate.rs
//! B5: `ToolGate` — the single tool-execution chain shared by the `invoke` and
//! `stream` paths.
//!
//! Before B5 the hooks → approval → final-name resolution → execution → callback
//! chain lived only in [`super::agent_loop::AgentExecutor::execute_tool_inner`]
//! (invoke), while the stream path ran tools through a stripped-down helper
//! (`execute_tool_for_stream`) that skipped hooks / approval / callbacks / tool
//! RunTree. This gate converges both paths onto one implementation so their
//! behavior cannot drift.
//!
//! Order (same for invoke and stream):
//!
//! ```text
//!   on_before_tool_call (hooks) → approval gate (allow/modify/deny)
//!   → resolve FINAL tool by name → tool permission policy → Rule of Two
//!   → run tool (timeout, RunTree child + callbacks) → on_after_tool_call → spotlight
//! ```
//!
//! 0.26.0 T7-2 — tool-output isolation (data vs. instruction) is the **default**:
//! every locally-executed tool observation gets spotlight-wrapped in
//! `<untrusted_data>…</untrusted_data>` before it is fed back to the model, because
//! indirect-injection instructions are delivered *via tool output* and must be read
//! as data literals rather than as control. `[DENIED …]`, `[Tool not found …]`,
//! `[Tool execution error …]` and hook `Skip` placeholders stay unwrapped (they are
//! framework-authored, not tool output), and 0.26.0 M7 `server_executed` results are
//! already-run provider outcomes reported verbatim — also unwrapped. An explicit
//! `with_tool_spotlight(false)` opt-out restores verbatim pass-through.
//! The tool is resolved **after** hooks/approval so a hook `Modify` that renames
//! the tool executes the renamed tool, and the args / metadata all use that final
//! tool (fixes the pre-B5 "old tool object + new params" bug).
//!
//! Framework **hard** errors (hook `Reject`, policy rejection,
//! `ToolError::ControlAbort`) abort a parallel batch; a hallucinated /
//! unregistered tool name (`ToolNotFound`) and tool **execution** failures
//! (`ToolExecutionError`) remain soft observations (`[Tool not found: …]` /
//! `[Tool execution error: …]`), and approval **`Deny`** is clamped to
//! `[DENIED by approval: …]` — all letting the model re-plan rather than cancel
//! safe siblings. This mirrors the pre-B5 S3.1 semantics (guardrails abort,
//! execution errors soft-fail) and the 0.20.0 A-H3 rule that a hallucinated name
//! keeps its batch (stage-G G1 unifies the single path to match). When a hard
//! error does abort a batch, observations already collected from completed
//! siblings are preserved in `AgentError::BatchAborted::partial` (stage-G G3).

use super::budget::{budget_tool_gate, BudgetConfig, BudgetExceeded};
use super::engine::AgentExecutor;
use super::tools::{
    denied_observation, run_tool_with_timeout, tool_error_observation, wrap_tool_output,
};
use super::AgentError;
use crate::approval::{ApprovalDecision, ApprovalHandler};
use crate::governance::{ToolGovernanceDecision, ToolGovernanceRequest, ToolGovernor};
use crate::hooks::{
    AgentHook, ToolCallAction, ToolCallContext, ToolErrorContext, ToolResultContext,
};
use crate::metrics::AgentMetrics;
use crate::policy::ToolPolicy;
use crate::reliable::{execute_reliable, operation_id_for, ReliableExecutionError};
use crate::resume::{scoped_journal_key, JournalObservation, PendingApproval, ResumeStore};
use crate::types::{AgentAction, ToolInput};
use lc_callbacks::{
    semconv::{GEN_AI_TOOL_CALL_ID, GEN_AI_TOOL_DESCRIPTION},
    CallbackManager, RunTree, RunType,
};
use lc_core::identity::Principal;
use lc_core::tools::{BaseTool, ToolError, ToolOperationContext, ToolReliability};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// The outcome of a single tool-call chain, distinguishing a normal observation
/// from an approval **Deny**. Both mean "the tool did not produce output"; a Deny
/// is surfaced as a soft `[DENIED by approval: …]` observation on every path
/// (invoke, stream, and parallel batch) so the model can re-plan around it,
/// rather than aborting the run or a batch of safe siblings.
#[derive(Debug)]
pub(crate) enum ToolOutcome {
    /// Normal terminal observation.
    Done {
        /// Observation fed back to the model.
        observation: String,
        /// Whether the tool actually executed (budget accounting must not rely
        /// on string prefixes, which a tool's own output could spoof).
        executed: bool,
    },
    /// Approval handler returned `Deny`.
    Denied { reason: String },
}

impl ToolOutcome {
    /// Whether this outcome represents a real tool execution.
    pub(crate) fn executed(&self) -> bool {
        matches!(self, Self::Done { executed: true, .. })
    }

    /// Consumes the outcome into the model-facing observation text.
    pub(crate) fn into_observation(self) -> String {
        match self {
            Self::Done { observation, .. } => observation,
            Self::Denied { reason } => denied_observation(&reason),
        }
    }
}

/// Checkpoint context for cross-process resume. Carries references to the
/// caller-built snapshot and the store; the gate persists it just before the
/// approval gate and clears it once the decision lands (invoke-only — the
/// stream path passes `None`).
pub(crate) struct ResumeCtx<'a> {
    /// Checkpoint template pre-filled with loop context.
    pub(crate) pending: &'a PendingApproval,
    /// Checkpoint storage.
    pub(crate) store: &'a Arc<dyn ResumeStore>,
}

/// B5: the per-slot output of a parallel-batch task — `(emission index, outcome)`.
/// The index reorders observations back into action order; the inner `Result` is
/// the tool's own outcome (its `AgentError`), the outer one is the task wrapper.
type BatchMember = Result<(String, bool), AgentError>;
type IndexedBatchMember = (usize, BatchMember);
type BatchJoinOutput = Result<IndexedBatchMember, AgentError>;

/// stage-G G3 / R-1: preserve the observations already collected from completed
/// siblings when a parallel batch is aborted (framework hard error or the
/// mid-batch `max_tool_calls` recheck), instead of discarding them. Only
/// `Ok`/`ToolExecutionError`/`ToolNotFound` members carry an observation; a
/// hard error member yields nothing (its cause is the batch's abort reason).
fn collect_partial(results: &[IndexedBatchMember]) -> Vec<String> {
    results
        .iter()
        .filter_map(|(_, rr)| match rr {
            Ok((observation, _)) => Some(observation.clone()),
            Err(e @ AgentError::ToolExecutionError(_)) => Some(tool_error_observation(e)),
            Err(AgentError::ToolNotFound(name)) => Some(format!("[Tool not found: {name}]")),
            _ => None,
        })
        .collect()
}

/// Applies an approval decision to `tool_ctx`; returns `Some(reason)` for Deny.
fn apply_approval_decision(
    decision: ApprovalDecision,
    tool_ctx: &mut ToolCallContext,
) -> Option<String> {
    match decision {
        ApprovalDecision::Allow => None,
        ApprovalDecision::Deny { reason } => {
            log::info!(
                target: "lc_agents::approval",
                "tool_call denied by approval handler name={} reason={}",
                tool_ctx.name,
                reason
            );
            Some(reason)
        }
        ApprovalDecision::Modify { arguments, note } => {
            log::info!(
                target: "lc_agents::approval",
                "tool_call arguments modified by approval handler name={} note={}",
                tool_ctx.name,
                note
            );
            tool_ctx.arguments = arguments;
            None
        }
    }
}

/// Maximum number of `Modify` rewrites one approval may apply before it is
/// rejected. Bounds the re-approval loop so a handler cannot spin forever.
const MAX_APPROVAL_MODIFICATIONS: usize = 2;

/// The shared tool-execution gate.
///
/// `Clone` shares cheaply-reusable pieces (the tool index lives behind an `Arc`),
/// so it can be copied into `'static` stream tasks and into per-peer join tasks.
#[derive(Clone)]
pub(crate) struct ToolGate {
    /// O(1) name → tool index (A11).
    tools: Arc<HashMap<String, Arc<dyn BaseTool>>>,
    hooks: Vec<Arc<dyn AgentHook>>,
    approval: Option<Arc<dyn ApprovalHandler>>,
    approval_timeout: Option<Duration>,
    cancellation_token: Option<lc_core::runnables::CancellationToken>,
    policy: Option<ToolPolicy>,
    callbacks: Option<Arc<CallbackManager>>,
    rule_of_two: bool,
    /// T7-2: spotlight-wrap each locally-executed observation (default on; `false`
    /// opts out). `server_executed` results and framework placeholder observations
    /// are never wrapped regardless.
    spotlight: bool,
    timeout: Option<Duration>,
    concurrency: Arc<Semaphore>,
    /// Reliable-execution state store (0.34.0). `None` means tools that opt in
    /// via `BaseTool::reliability` fail closed instead of running unprotected.
    operation_store: Option<Arc<dyn crate::reliable::ToolOperationStore>>,
    /// Whether the executor has a durable run checkpoint + thread id. Reliable
    /// tools require this so a restarted process can find their operation by
    /// `run_id`; both `invoke` and `stream` persist the same run checkpoints, and
    /// without one the call fails closed before the side effect.
    durable_run_identity: bool,
    /// User policy for unknown tool outcomes (0.35.0).
    unknown_policy: crate::durable::UnknownPolicy,
    /// 0.36.0: durable journal used to record approval decisions.
    durable_journal: Option<Arc<dyn crate::durable::RunJournal>>,
    durable_run_id: Option<String>,
    durable_policy: crate::durable::DurablePolicy,
    durable_fence: u64,
    effect_ledger: Option<Arc<dyn super::EffectLedger>>,
    business_fields: Arc<std::collections::BTreeMap<String, String>>,
    /// Optional tool-dispatch governance check (0.37.0 F04).
    tool_governor: Option<Arc<dyn ToolGovernor>>,
    /// Authenticated principal forwarded to the tool governor.
    governance_principal: Option<Principal>,
    /// Loop iteration used to derive stable anonymous tool-call identifiers
    /// (stable across pause/resume/restart for the same planned call, distinct
    /// for calls in different iterations).
    anonymous_iteration: usize,
    /// Position of this call inside a parallel action batch.
    anonymous_action_index: usize,
}

impl ToolGate {
    /// Builds a gate from the executor's shared configuration.
    pub(crate) fn from_executor(ex: &AgentExecutor) -> Self {
        let mut gate = Self::from_parts(
            ex.tools_by_name.clone(),
            ex.hooks.clone(),
            ex.approval.clone(),
            ex.approval_timeout,
            ex.cancellation_token.clone(),
            ex.tool_policy.clone(),
            ex.callbacks.clone(),
            ex.rule_of_two,
            ex.spotlight_tool_output,
            ex.tool_timeout,
            ex.concurrency_sem.clone(),
            ex.operation_store.clone(),
            ex.run_checkpointer.is_some() && ex.thread_id.is_some(),
            ex.durable_policy.unknown.clone(),
        );
        gate.durable_journal = ex.durable_journal.clone();
        gate.durable_run_id = ex.durable_run_id.clone();
        gate.durable_policy = ex.durable_policy.clone();
        gate.durable_fence = ex.durable_fence;
        gate.tool_governor = ex.dispatch_governor();
        gate.effect_ledger = ex.effect_ledger.clone();
        gate.business_fields = ex.business_fields.clone();
        gate.governance_principal = ex.governance_principal.clone();
        gate
    }

    pub(crate) fn with_effect_ledger(
        mut self,
        ledger: Option<Arc<dyn super::EffectLedger>>,
        business_fields: Arc<std::collections::BTreeMap<String, String>>,
    ) -> Self {
        self.effect_ledger = ledger;
        self.business_fields = business_fields;
        self
    }

    /// Attaches the host tool-dispatch governor and authenticated principal.
    pub(crate) fn with_governance(
        mut self,
        governor: Option<Arc<dyn ToolGovernor>>,
        principal: Option<Principal>,
    ) -> Self {
        self.tool_governor = governor;
        self.governance_principal = principal;
        self
    }

    /// Sets the loop iteration used for stable anonymous tool-call identifiers.
    pub(crate) fn with_iteration(mut self, iteration: usize) -> Self {
        self.anonymous_iteration = iteration;
        self
    }

    /// Sets the position of this call inside a parallel action batch.
    pub(crate) fn with_action_index(mut self, index: usize) -> Self {
        self.anonymous_action_index = index;
        self
    }

    fn anonymous_tool_call_id(&self, arguments: &serde_json::Value) -> String {
        format!(
            "anon-{}-i{}-a{}",
            crate::governance::arguments_digest(arguments),
            self.anonymous_iteration,
            self.anonymous_action_index
        )
    }

    /// Attaches the durable journal for approval-decision recording.
    pub(crate) fn with_durable(
        mut self,
        journal: Option<Arc<dyn crate::durable::RunJournal>>,
        run_id: Option<String>,
        policy: crate::durable::DurablePolicy,
        fence: u64,
    ) -> Self {
        self.durable_journal = journal;
        self.durable_run_id = run_id;
        self.durable_policy = policy;
        self.durable_fence = fence;
        self
    }

    /// Explicit construction (used by the stream task, which holds the executor's
    /// pieces as owned locals rather than an `AgentExecutor`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        tools: HashMap<String, Arc<dyn BaseTool>>,
        hooks: Vec<Arc<dyn AgentHook>>,
        approval: Option<Arc<dyn ApprovalHandler>>,
        approval_timeout: Option<Duration>,
        cancellation_token: Option<lc_core::runnables::CancellationToken>,
        policy: Option<ToolPolicy>,
        callbacks: Option<Arc<CallbackManager>>,
        rule_of_two: bool,
        spotlight: bool,
        timeout: Option<Duration>,
        concurrency: Arc<Semaphore>,
        operation_store: Option<Arc<dyn crate::reliable::ToolOperationStore>>,
        durable_run_identity: bool,
        unknown_policy: crate::durable::UnknownPolicy,
    ) -> Self {
        Self {
            tools: Arc::new(tools),
            hooks,
            approval,
            approval_timeout,
            cancellation_token,
            policy,
            callbacks,
            rule_of_two,
            spotlight,
            timeout,
            concurrency,
            operation_store,
            durable_run_identity,
            unknown_policy,
            durable_journal: None,
            durable_run_id: None,
            durable_policy: crate::durable::DurablePolicy::default(),
            durable_fence: 0,
            effect_ledger: None,
            business_fields: Arc::default(),
            tool_governor: None,
            governance_principal: None,
            anonymous_iteration: 0,
            anonymous_action_index: 0,
        }
    }

    /// stage-G G2: clear the cross-process resume checkpoint — but only once this
    /// tool-call chain has reached a terminal (the tool actually ran, or the call
    /// resolved to a final observation / hard error). The checkpoint must survive
    /// while the tool is executing so a crash mid-run can resume the model's
    /// in-flight step instead of silently dropping it.
    ///
    /// The pre-G2 code cleared the checkpoint immediately after the approval gate
    /// and *before* `run_tool_with_timeout` — a crash between that clear and the
    /// tool's completion left the store empty and the step the model was about to
    /// execute lost (at-most-once degenerated to zero-times). The clear here runs
    /// only on the way out of every terminal of [`Self::execute_one`].
    async fn clear_resume(resume: Option<&ResumeCtx<'_>>, token: Option<&Option<String>>) {
        if let (Some(ctx), Some(token)) = (resume, token) {
            if let Err(e) = ctx.store.finish_pending_owned(token.as_deref()).await {
                log::warn!(
                    target: "lc_agents::resume",
                    "failed to clear pending approval: {}",
                    e
                );
            }
        }
    }

    /// Records an approval decision in the durable journal (0.36.0).
    async fn record_approval(
        &self,
        root_run: &RunTree,
        tool_ctx: &ToolCallContext,
        decision: &ApprovalDecision,
    ) -> Result<(), AgentError> {
        let Some(journal) = &self.durable_journal else {
            return Ok(());
        };
        let run_id = self
            .durable_run_id
            .clone()
            .or_else(|| {
                root_run
                    .metadata
                    .get(super::agent_loop::RUN_ID_METADATA_KEY)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| root_run.id.to_string());
        let event = crate::durable::RunEventKind::ApprovalDecided {
            tool_call_id: (!tool_ctx.tool_id.is_empty()).then(|| tool_ctx.tool_id.clone()),
            approved: !matches!(decision, ApprovalDecision::Deny { .. }),
            decision: Some(decision.clone()),
        };
        let handle = crate::durable::RunHandle::new(journal.clone(), run_id)
            .with_policy(std::sync::Arc::new(self.durable_policy.clone()));
        if self.durable_fence > 0 {
            handle
                .append_fenced(event, self.durable_fence)
                .await
                .map_err(|error| {
                    AgentError::Resume(format!("failed to record approval decision: {error}"))
                })?
                .ok_or_else(|| {
                    AgentError::DurableRunFinished(
                        "lease was lost while recording an approval decision".to_string(),
                    )
                })?;
        } else {
            handle.append(event).await.map_err(|error| {
                AgentError::Resume(format!("failed to record approval decision: {error}"))
            })?;
        }
        Ok(())
    }

    /// Asks the approval handler once, applying the configured timeout and
    /// cancellation token.
    async fn approve_once(
        &self,
        handler: &Arc<dyn ApprovalHandler>,
        tool_ctx: &ToolCallContext,
    ) -> Result<ApprovalDecision, AgentError> {
        let approval = async {
            match self.approval_timeout {
                Some(timeout) => {
                    match tokio::time::timeout(timeout, handler.approve(tool_ctx)).await {
                        Ok(decision) => Ok(decision),
                        Err(_) => Err(AgentError::Other(format!(
                            "approval timed out after {timeout:?} for tool '{}'",
                            tool_ctx.name
                        ))),
                    }
                }
                None => Ok(handler.approve(tool_ctx).await),
            }
        };
        match &self.cancellation_token {
            Some(token) => tokio::select! {
                _ = token.cancelled() => Err(AgentError::Other(format!(
                    "approval cancelled for tool '{}'",
                    tool_ctx.name
                ))),
                decision = approval => decision,
            },
            None => approval.await,
        }
    }

    /// 0.36.0: re-asks for approval after a `Modify`, so the handler always
    /// approves the final arguments. The rewrite count is bounded: a handler
    /// that keeps changing the call is rejected instead of looping forever.
    async fn approve_with_reapproval(
        &self,
        root_run: &RunTree,
        handler: &Arc<dyn ApprovalHandler>,
        tool_ctx: &mut ToolCallContext,
    ) -> Result<ApprovalDecision, AgentError> {
        let mut modifications = 0;
        loop {
            let decision = self.approve_once(handler, tool_ctx).await?;
            // Rewrites are part of the audit trail. The final Allow/Deny is
            // recorded by the caller once governance has accepted the final
            // dispatch, so a governance Deny/Pause does not journal an Allow.
            if matches!(decision, ApprovalDecision::Modify { .. }) {
                self.record_approval(root_run, tool_ctx, &decision).await?;
            }
            match decision {
                ApprovalDecision::Modify { arguments, note } => {
                    log::info!(
                        target: "lc_agents::approval",
                        "tool_call arguments modified by approval handler name={} note={}",
                        tool_ctx.name,
                        note
                    );
                    // A handler that returns the same arguments again has
                    // effectively approved the rewrite; re-asking would loop
                    // until the cap without changing the call.
                    if arguments == tool_ctx.arguments {
                        return Ok(ApprovalDecision::Allow);
                    }
                    tool_ctx.arguments = arguments;
                    modifications += 1;
                    if modifications > MAX_APPROVAL_MODIFICATIONS {
                        return Err(AgentError::Other(format!(
                            "approval handler modified tool '{}' more than {MAX_APPROVAL_MODIFICATIONS} times; refusing to execute",
                            tool_ctx.name
                        )));
                    }
                }
                decision => return Ok(decision),
            }
        }
    }

    fn governance_run_id(&self, root_run: &RunTree, resume: Option<&ResumeCtx<'_>>) -> String {
        self.durable_run_id
            .clone()
            .or_else(|| {
                resume.and_then(|ctx| {
                    ctx.pending
                        .run_id
                        .clone()
                        .or_else(|| ctx.pending.trace_id.clone())
                })
            })
            .unwrap_or_else(|| super::agent_loop::current_run_id(root_run))
    }

    /// Runs one tool through the full chain. Returns a `ToolOutcome` so the caller
    /// can distinguish an approval `Deny` from a normal observation.
    pub(crate) async fn execute_one(
        &self,
        action: &AgentAction,
        root_run: &RunTree,
        resume: Option<&ResumeCtx<'_>>,
        pre_decided: Option<ApprovalDecision>,
    ) -> Result<ToolOutcome, AgentError> {
        // 0.26.0 M7: a provider-side-managed tool (Responses web_search /
        // file_search / code_interpreter / computer_use, MCP server tools, …)
        // already executed — the outcome is embedded in the arguments. Skip the
        // entire local chain (hooks / approval / rate limit / lookup): running a
        // local tool of the same name would re-execute the side effect or report
        // `ToolNotFound`. Hand the embedded result back as the observation. This
        // is the single choke point, so both the sequential and parallel invoke
        // paths inherit it.
        if action.server_executed {
            let arguments = match &action.tool_input {
                ToolInput::String { value: s } => serde_json::from_str::<serde_json::Value>(s)
                    .unwrap_or(serde_json::Value::String(s.clone())),
                ToolInput::Object { value: v } => v.clone(),
            };
            if let Some(policy) = &self.policy {
                policy.check(&action.tool)?;
            }
            if let Some(governor) = &self.tool_governor {
                let explicit_id = action.tool_call_id.as_deref().filter(|id| !id.is_empty());
                let stable_id = explicit_id
                    .map(str::to_string)
                    .unwrap_or_else(|| self.anonymous_tool_call_id(&arguments));
                let request = ToolGovernanceRequest {
                    run_id: self.governance_run_id(root_run, resume),
                    tool: action.tool.clone(),
                    tool_call_id: stable_id,
                    arguments,
                    resuming: pre_decided.is_some() || resume.is_some(),
                    principal: self.governance_principal.clone(),
                    operation_id: None,
                    iteration: self.anonymous_iteration,
                    action_index: self.anonymous_action_index,
                };
                let decision = crate::governance::scope_tool_governance(
                    Some(Arc::clone(governor)),
                    self.governance_principal.clone(),
                    governor.authorize(&request),
                )
                .await;
                match decision {
                    Ok(ToolGovernanceDecision::Allow) => {}
                    Ok(ToolGovernanceDecision::Deny { reason }) => {
                        return Ok(ToolOutcome::Denied { reason });
                    }
                    Ok(ToolGovernanceDecision::Pause { reason }) => {
                        return Err(AgentError::Resume(format!(
                            "tool '{}' paused by governance: {reason}",
                            request.tool
                        )));
                    }
                    Err(error) => {
                        return Err(AgentError::Resume(format!(
                            "tool '{}' governance check failed: {error}",
                            request.tool
                        )));
                    }
                }
                // A provider-executed tool already ran before local dispatch;
                // a local Allow cannot undo that side effect. Fail closed unless
                // the governor/host explicitly opts in.
                if !governor.allows_server_executed() {
                    return Ok(ToolOutcome::Denied {
                        reason: format!(
                            "provider-executed (server_executed) tool '{}' bypasses local dispatch governance; disable the provider builtin tool or configure allow_server_executed on the governor",
                            request.tool
                        ),
                    });
                }
            }
            return Ok(ToolOutcome::Done {
                observation: server_executed_observation(action),
                executed: true,
            });
        }
        // B5: resolve the tool_id up front. An explicit provider id wins; otherwise
        // the gate stamps a framework uuid so observability / resume never persist
        // an empty id. Reliable execution requires the *explicit* id: a stamped
        // per-attempt uuid is not stable across retries and cannot de-duplicate.
        let explicit_tool_id = action
            .tool_call_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .map(str::to_string);
        // Captured before the approval gate consumes `pre_decided`.
        let resuming = pre_decided.is_some();
        let tool_id = explicit_tool_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        let mut tool_ctx = ToolCallContext {
            name: action.tool.clone(),
            arguments: match &action.tool_input {
                ToolInput::String { value: s } => serde_json::from_str::<serde_json::Value>(s)
                    .unwrap_or(serde_json::Value::String(s.clone())),
                ToolInput::Object { value: v } => v.clone(),
            },
            tool_id,
        };

        // 1. Sync hooks — may rename the tool and/or rewrite arguments.
        //
        // On an approval resume the action already carries the final tool
        // name/arguments that the operator approved; re-running a
        // non-deterministic hook here could execute a different call than the
        // one recorded in the pending approval, so the hook chain is skipped.
        if !resuming {
            for hook in &self.hooks {
                match hook.on_before_tool_call(&mut tool_ctx) {
                    ToolCallAction::Continue => {}
                    ToolCallAction::Modify { name, arguments } => {
                        tool_ctx.name = name;
                        tool_ctx.arguments = arguments;
                    }
                    ToolCallAction::Reject { reason } => {
                        return Err(AgentError::Other(format!(
                            "Tool call rejected by hook: {}",
                            reason
                        )));
                    }
                    ToolCallAction::Skip => {
                        return Ok(ToolOutcome::Done {
                            observation: "[Skipped by hook]".to_string(),
                            executed: false,
                        });
                    }
                }
            }
        }

        // 2. Approval gate (§4.2) + cross-process resume. Deny is the only path that
        //    yields `ToolOutcome::Denied`.
        let mut resume_token = None;
        let mut pending_approval_record: Option<ApprovalDecision> = None;
        let deny_reason = if let Some(pre) = pre_decided {
            pending_approval_record = Some(pre.clone());
            apply_approval_decision(pre, &mut tool_ctx)
        } else if let Some(handler) = &self.approval {
            if let Some(ctx) = resume {
                let mut pending = ctx.pending.clone();
                pending.tool_name = tool_ctx.name.clone();
                pending.arguments = tool_ctx.arguments.clone();
                pending.tool_id = tool_ctx.tool_id.clone();
                resume_token = Some(
                    ctx.store
                        .save_pending_owned(&pending)
                        .await
                        .map_err(|e| AgentError::Resume(e.to_string()))?,
                );
            }
            // 0.36.0: a Modify decision rewrites the call, so the handler must
            // approve the rewritten arguments before anything executes.
            let decision = self
                .approve_with_reapproval(root_run, handler, &mut tool_ctx)
                .await?;
            pending_approval_record = Some(decision.clone());
            apply_approval_decision(decision, &mut tool_ctx)
        } else {
            None
        };

        // After the tool call chain reaches each terminal — an execution error
        // (below), a pre-execution refusal, or a completed run — the checkpoint is
        // cleared. Crucially the clear happens on the way out, never before the tool
        // runs: a crash while the tool is executing must leave the checkpoint in the
        // store so resume can re-attempt the step (stage-G G2 fixes the old
        // clear-before-execute that dropped it entirely in a crash).
        if let Some(reason) = deny_reason {
            if let Some(decision) = pending_approval_record.take() {
                self.record_approval(root_run, &tool_ctx, &decision).await?;
            }
            Self::clear_resume(resume, resume_token.as_ref()).await;
            return Ok(ToolOutcome::Denied { reason });
        }
        // Without host governance the approval decision can be journaled now,
        // exactly as before. With governance attached, wait for its Allow so a
        // Deny/Pause never leaves a recorded Allow behind.
        if self.tool_governor.is_none() {
            if let Some(decision) = pending_approval_record.take() {
                self.record_approval(root_run, &tool_ctx, &decision).await?;
            }
        }

        // 3. Resolve the FINAL tool by the (possibly hook-modified) name.
        let tool_name = tool_ctx.name.clone();
        let tool = match self.tools.get(&tool_name) {
            Some(t) => t,
            None => {
                Self::clear_resume(resume, resume_token.as_ref()).await;
                return Err(AgentError::ToolNotFound(tool_name.clone()));
            }
        };

        // 4. Tool permission policy (P2-9) — on the final name.
        if let Some(policy) = &self.policy {
            if let Err(e) = policy.check(&tool_name) {
                Self::clear_resume(resume, resume_token.as_ref()).await;
                return Err(e);
            }
        }

        // 5. A2 Rule of Two — on the final tool.
        if self.rule_of_two && tool.risk().count_armed() >= 3 {
            Self::clear_resume(resume, resume_token.as_ref()).await;
            log::warn!(
                target: "lc_agents::rule_of_two",
                "blocked high-risk tool '{}' (risk={}/3)",
                tool_name,
                tool.risk().count_armed()
            );
            return Ok(ToolOutcome::Done {
                observation: "[BLOCKED by Rule of Two: tool declares untrusted-input + sensitive-access + state-changing]"
                    .to_string(),
                executed: false,
            });
        }

        let input_for_tool = serde_json::to_string(&tool_ctx.arguments)
            .unwrap_or_else(|_| tool_ctx.arguments.to_string());
        let business_key =
            super::effects::business_key(&self.business_fields, &tool_name, &tool_ctx.arguments)?;

        // 0.34.0 reliable execution: opt-in tools persist the intent before the
        // side effect. Missing store / tool-call id is a hard failure, not a
        // silent fallback to unprotected execution.
        let reliable_call = match tool.reliability() {
            ToolReliability::Ordinary => None,
            _ => {
                let Some(store) = self.operation_store.as_ref() else {
                    return Err(AgentError::Resume(format!(
                        "tool '{}' requires reliable execution, but no operation store is configured",
                        tool_name
                    )));
                };
                if !self.durable_run_identity && !resuming {
                    return Err(AgentError::Resume(format!(
                        "tool '{}' requires reliable execution, but the executor has no durable \
                         run checkpoint and thread id; configure with_run_checkpointer",
                        tool_name
                    )));
                }
                let stable_run_id = resume
                    .and_then(|ctx| ctx.pending.run_id.clone())
                    .or_else(|| resume.and_then(|ctx| ctx.pending.trace_id.clone()))
                    .or_else(|| {
                        root_run
                            .metadata
                            .get(crate::executor::agent_loop::RUN_ID_METADATA_KEY)
                            .and_then(|value| value.as_str())
                            .map(str::to_string)
                    })
                    .or_else(|| Some(root_run.id.to_string()));
                let run_id = match stable_run_id {
                    Some(run_id) => run_id,
                    None if resuming => {
                        return Err(AgentError::Resume(format!(
                            "reliable tool '{}' is resuming without a stable run id; refusing to \
                             execute without de-duplication",
                            tool_name
                        )));
                    }
                    None => root_run.id.to_string(),
                };
                let Some(operation_id) = explicit_tool_id
                    .as_deref()
                    .and_then(|tool_call_id| operation_id_for(&run_id, &tool_name, tool_call_id))
                else {
                    return Err(AgentError::Resume(format!(
                        "reliable tool '{}' requires an explicit, stable tool call id",
                        tool_name
                    )));
                };
                let operation_id = business_key
                    .as_ref()
                    .map(|key| super::effects::business_operation_id(&run_id, key))
                    .unwrap_or(operation_id);
                Some((
                    Arc::clone(store),
                    ToolOperationContext {
                        operation_id,
                        run_id,
                        tool_name: tool_name.clone(),
                        tool_call_id: explicit_tool_id.clone().unwrap_or_default(),
                        attempt: 1,
                    },
                ))
            }
        };

        // 5a. Host governance: dynamic approval, execution policy and
        // credential/policy availability checks run on the final tool name and
        // arguments immediately before any actual dispatch. A denial is a soft
        // observation; a pause aborts with `AgentError::Resume` and leaves the
        // approval checkpoint in place for re-authorization on resume.
        if let Some(governor) = &self.tool_governor {
            let stable_tool_call_id = explicit_tool_id
                .clone()
                .unwrap_or_else(|| self.anonymous_tool_call_id(&tool_ctx.arguments));
            let governance_request = ToolGovernanceRequest {
                run_id: self.governance_run_id(root_run, resume),
                tool: tool_name.clone(),
                tool_call_id: stable_tool_call_id,
                arguments: tool_ctx.arguments.clone(),
                resuming: resuming || resume.is_some(),
                principal: self.governance_principal.clone(),
                operation_id: reliable_call
                    .as_ref()
                    .map(|(_, context)| context.operation_id.clone()),
                iteration: self.anonymous_iteration,
                action_index: self.anonymous_action_index,
            };
            match governor.authorize(&governance_request).await {
                Ok(ToolGovernanceDecision::Allow) => {
                    if let Some(decision) = pending_approval_record.take() {
                        self.record_approval(root_run, &tool_ctx, &decision).await?;
                    }
                }
                Ok(ToolGovernanceDecision::Deny { reason }) => {
                    Self::clear_resume(resume, resume_token.as_ref()).await;
                    return Ok(ToolOutcome::Denied { reason });
                }
                Ok(ToolGovernanceDecision::Pause { reason }) => {
                    return Err(AgentError::Resume(format!(
                        "tool '{}' paused by governance: {reason}",
                        governance_request.tool
                    )));
                }
                Err(error) => {
                    return Err(AgentError::Resume(format!(
                        "tool '{}' governance check failed: {error}",
                        governance_request.tool
                    )));
                }
            }
        }

        // Bind to final arguments only after policy and approval. A correction
        // may assign a new provider call ID for the same logical operation.
        if business_key.is_some() && self.effect_ledger.is_none() && reliable_call.is_none() {
            return Err(AgentError::Resume(
                "business operation requires a run-scoped effect ledger".into(),
            ));
        }
        let effect = if let Some(ledger) = self.effect_ledger.as_ref().filter(|_| {
            business_key.is_some() || tool.risk().state_changing || reliable_call.is_some()
        }) {
            let (key, parameters) =
                super::effects::reservation(&tool_name, &tool_ctx.arguments, business_key);
            match ledger
                .reserve(&key, &parameters)
                .await
                .map_err(AgentError::Resume)?
            {
                super::EffectPermit::Send => Some((ledger, key)),
                super::EffectPermit::Confirmed(observation) => {
                    Self::clear_resume(resume, resume_token.as_ref()).await;
                    return Ok(ToolOutcome::Done {
                        observation,
                        executed: false,
                    });
                }
                super::EffectPermit::Unknown => {
                    return Err(AgentError::Resume(format!(
                        "effect {key} needs reconciliation"
                    )))
                }
            }
        } else {
            None
        };

        // 5b. The call is final here: every modifying hook and the approval
        // gate have run, and rejected/skipped/denied calls already returned.
        // Recorders must capture this context, not the pre-hook action.
        for hook in &self.hooks {
            hook.on_tool_resolved(&tool_ctx);
        }

        // 6. Tool-level RunTree + chain callbacks (T10 metadata: description + id).
        let mut tool_run = root_run.create_child(
            &tool_name,
            RunType::Tool,
            json!({"input": input_for_tool.clone()}),
        );
        tool_run = tool_run.with_metadata(GEN_AI_TOOL_DESCRIPTION, json!(tool.description()));
        tool_run = tool_run.with_metadata(GEN_AI_TOOL_CALL_ID, json!(tool_ctx.tool_id.clone()));

        if let Some(ref callbacks) = self.callbacks {
            for handler in callbacks.handlers() {
                handler
                    .on_tool_start(&tool_run, &tool_name, &input_for_tool)
                    .await;
            }
        }

        let started = Instant::now();
        // Journal the in-flight call: a crash after the side effect but before
        // `clear_resume` is then recoverable — `resume()` sees `done` and reuses
        // the observation instead of executing the tool twice. Anonymous calls
        // (no tool id) cannot be de-duplicated safely, so they are not journaled.
        let journaled = resume.and_then(|ctx| {
            scoped_journal_key(
                ctx.pending
                    .run_id
                    .as_deref()
                    .or(ctx.pending.trace_id.as_deref()),
                &tool_ctx.tool_id,
            )
            .map(|key| (ctx, key))
        });
        if let Some((ctx, key)) = &journaled {
            if let Err(e) = ctx.store.mark_started(key).await {
                log::warn!(target: "lc_agents::resume", "failed to journal tool start: {e}");
            }
        }
        let mut reliable_failure_definitely_not_executed = None;
        let result = if let Some((store, context)) = &reliable_call {
            let owner = uuid::Uuid::now_v7().to_string();
            match crate::governance::scope_tool_governance(
                self.tool_governor.clone(),
                self.governance_principal.clone(),
                execute_reliable(
                    tool.as_ref(),
                    context,
                    input_for_tool.clone(),
                    store.as_ref(),
                    &owner,
                    self.timeout,
                ),
            )
            .await
            {
                Ok(output) => Ok(output),
                Err(ReliableExecutionError::Tool {
                    error,
                    definitely_not_executed,
                }) => {
                    reliable_failure_definitely_not_executed = Some(definitely_not_executed);
                    Err(error)
                }
                Err(ReliableExecutionError::Unknown { message }) => {
                    let run_id = super::agent_loop::current_run_id(root_run);
                    let decision = self
                        .unknown_policy
                        .decide(&crate::durable::UnknownContext {
                            run_id: &run_id,
                            tool: &tool_name,
                            operation_id: &context.operation_id,
                            message: &message,
                            refusal: None,
                        })
                        .await;
                    tool_run.end_with_error(message.clone());
                    let error_ctx = ToolErrorContext {
                        name: tool_name.clone(),
                        tool_id: tool_ctx.tool_id.clone(),
                        error: message.clone(),
                        definitely_not_executed: false,
                    };
                    for hook in &self.hooks {
                        hook.on_tool_error(&error_ctx);
                    }
                    if let Some(ref callbacks) = self.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_tool_error(&tool_run, &message).await;
                        }
                    }
                    return match decision {
                        crate::durable::UnknownDecision::Pause => Err(AgentError::Resume(message)),
                        crate::durable::UnknownDecision::Fail => Err(AgentError::Other(message)),
                    };
                }
                Err(ReliableExecutionError::RetryRefused(refusal)) => {
                    let message = refusal.to_string();
                    let run_id = super::agent_loop::current_run_id(root_run);
                    let decision = self
                        .unknown_policy
                        .decide(&crate::durable::UnknownContext {
                            run_id: &run_id,
                            tool: &tool_name,
                            operation_id: &context.operation_id,
                            message: &message,
                            refusal: Some(&refusal),
                        })
                        .await;
                    tool_run.end_with_error(message.clone());
                    let error_ctx = ToolErrorContext {
                        name: tool_name.clone(),
                        tool_id: tool_ctx.tool_id.clone(),
                        error: message.clone(),
                        definitely_not_executed: false,
                    };
                    for hook in &self.hooks {
                        hook.on_tool_error(&error_ctx);
                    }
                    if let Some(ref callbacks) = self.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_tool_error(&tool_run, &message).await;
                        }
                    }
                    return match decision {
                        crate::durable::UnknownDecision::Pause => Err(AgentError::Resume(message)),
                        crate::durable::UnknownDecision::Fail => Err(AgentError::Other(message)),
                    };
                }
                Err(ReliableExecutionError::Hard(message)) => {
                    tool_run.end_with_error(message.clone());
                    let error_ctx = ToolErrorContext {
                        name: tool_name.clone(),
                        tool_id: tool_ctx.tool_id.clone(),
                        error: message.clone(),
                        definitely_not_executed: false,
                    };
                    for hook in &self.hooks {
                        hook.on_tool_error(&error_ctx);
                    }
                    if let Some(ref callbacks) = self.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_tool_error(&tool_run, &message).await;
                        }
                    }
                    // Leave the approval checkpoint in place: the operation may
                    // have reached the external service.
                    return Err(AgentError::Resume(message));
                }
            }
        } else {
            crate::governance::scope_tool_governance(
                self.tool_governor.clone(),
                self.governance_principal.clone(),
                run_tool_with_timeout(
                    tool,
                    &tool_ctx.tool_id,
                    input_for_tool.clone(),
                    self.timeout,
                ),
            )
            .await
        };
        let tool_duration_ms = started.elapsed().as_millis();
        let trace = root_run
            .trace_id
            .map(|id| id.to_string())
            .unwrap_or_default();

        let outcome = match result {
            Ok(output) => {
                log::info!(
                    target: "lc_agents::audit",
                    "tool_call trace_id={} name={} input={} duration_ms={} outcome=ok",
                    trace,
                    tool_name,
                    input_for_tool,
                    tool_duration_ms
                );
                tool_run.end(json!({"output": output.clone()}));
                if let Some(ref callbacks) = self.callbacks {
                    for handler in callbacks.handlers() {
                        handler.on_tool_end(&tool_run, &output).await;
                    }
                }

                // 7. on_after_tool_call — carries the same tool_id that was stamped
                //    on the start (T10).
                let mut result_ctx = ToolResultContext {
                    name: tool_name,
                    result: output.clone(),
                    tool_id: tool_ctx.tool_id,
                };
                for hook in &self.hooks {
                    if let Err(e) = hook.on_after_tool_call(&mut result_ctx) {
                        log::warn!("Hook on_after_tool_call error: {}", e);
                    }
                }

                // A1 spotlighting.
                let observed = if self.spotlight {
                    wrap_tool_output(&result_ctx.result)
                } else {
                    result_ctx.result
                };
                Ok(ToolOutcome::Done {
                    observation: observed,
                    executed: true,
                })
            }
            Err(e) => {
                log::info!(
                    target: "lc_agents::audit",
                    "tool_call trace_id={} name={} input={} duration_ms={} outcome=error:{}",
                    trace,
                    tool_name,
                    input_for_tool,
                    tool_duration_ms,
                    e
                );
                tool_run.end_with_error(e.to_string());
                let definitely_not_executed = reliable_failure_definitely_not_executed
                    .unwrap_or_else(|| tool.error_means_not_executed(&e));
                let error_ctx = ToolErrorContext {
                    name: tool_name.clone(),
                    tool_id: tool_ctx.tool_id.clone(),
                    error: e.to_string(),
                    definitely_not_executed,
                };
                for hook in &self.hooks {
                    hook.on_tool_error(&error_ctx);
                }
                if let Some(ref callbacks) = self.callbacks {
                    for handler in callbacks.handlers() {
                        handler.on_tool_error(&tool_run, &e.to_string()).await;
                    }
                }
                // Framework control-abort is a refusal to execute (hard); any other
                // ToolError is an execution failure (soft observation).
                match e {
                    ToolError::ControlAbort(msg) => {
                        Err(AgentError::Other(format!("Tool call aborted: {msg}")))
                    }
                    other => Err(AgentError::ToolExecutionError(other.to_string())),
                }
            }
        };

        if let Some((ledger, key)) = effect {
            match &outcome {
                Ok(ToolOutcome::Done { observation, .. }) => ledger
                    .confirm(&key, observation)
                    .await
                    .map_err(AgentError::Resume)?,
                Err(error) => {
                    return Err(AgentError::Resume(format!(
                        "effect {key} needs reconciliation: {error}"
                    )))
                }
                Ok(ToolOutcome::Denied { .. }) => unreachable!("approval precedes reservation"),
            }
        }
        // Journal the **final** observation — after `on_after_tool_call` hooks and
        // spotlight wrapping — so a resumed step sees exactly what normal execution
        // would have fed the model. Recording the raw tool output here used to let a
        // resume bypass both transformers. Written before the pending approval is
        // cleared so a crash keeps the completion recoverable.
        if let (Some((ctx, key)), Ok(ToolOutcome::Done { observation, .. })) =
            (&journaled, &outcome)
        {
            let recorded = JournalObservation {
                observation: observation.clone(),
                executed: true,
            };
            let encoded = serde_json::to_string(&recorded).map_err(|error| {
                AgentError::Resume(format!(
                    "tool completed but its journal record could not be serialized: {error}"
                ))
            })?;
            // A completion journal that cannot be written means the crash-recovery
            // guarantee is gone: the tool already ran, but a replay would run it
            // again. Fail loudly instead of warning and clearing the only recovery
            // marker (the pending approval is left in place for the operator).
            if let Err(error) = ctx.store.mark_completed(key, &encoded).await {
                return Err(AgentError::Resume(format!(
                    "tool completed but its completion journal could not be written: {error}"
                )));
            }
        }
        // The tool has now run (or its timeout fired): the checkpoint's job is done,
        // this step's fate is fixed regardless of success or error, so clear it.
        Self::clear_resume(resume, resume_token.as_ref()).await;
        outcome
    }

    /// Executes a parallel batch through the gate.
    ///
    /// - Tool **execution** failures (`ToolExecutionError`), unregistered names
    ///   (`ToolNotFound`), and approval **`Deny`** become ordered observations so
    ///   sibling results survive and the model can re-plan around them.
    /// - Framework hard errors — hook `Reject`, policy rejection,
    ///   `ControlAbort` — **abort the whole batch** (`JoinSet::abort_all`, B5): the
    ///   agent cannot re-plan around them, so siblings are cancelled rather than run
    ///   pointlessly. The hard error is returned.
    ///
    /// Concurrency is capped by the gate's shared semaphore.
    ///
    /// `budget` / `loop_start` / `base_tool_calls` enable the batch budget gate.
    ///
    /// FA-31: the tool-call cap is enforced **before launch**, not after results
    /// join. With `base_tool_calls` already consumed, at most
    /// `max_tool_calls - base_tool_calls` members are spawned; any remaining
    /// members are reported as a `BatchAborted`/`BudgetExceeded` instead of being
    /// launched and aborted later (which let more side-effecting tools start
    /// than the cap allowed). The post-result recheck therefore runs only while
    /// unreported members remain, so a batch that reaches the cap **exactly**
    /// with no member left to start completes normally rather than returning a
    /// spurious budget error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute_many(
        &self,
        actions: &[AgentAction],
        root_run: &RunTree,
        budget: Option<&BudgetConfig>,
        loop_start: Instant,
        base_tool_calls: usize,
    ) -> Result<(Vec<String>, usize), AgentError> {
        let sem = self.concurrency.clone();
        // FA-31: constrain the batch before any task starts. `None` = unlimited;
        // `0` = the cap is already exhausted, so nothing may execute.
        let tool_limit = budget.and_then(|budget| budget.max_tool_calls);
        let run_len = match tool_limit {
            Some(limit) => actions.len().min(limit.saturating_sub(base_tool_calls)),
            None => actions.len(),
        };
        let deferred = run_len < actions.len();
        if deferred && run_len == 0 {
            // No tool may start. Callers normally gate before calling, but this
            // keeps a direct call safe instead of launching the whole batch.
            return Err(AgentError::BatchAborted {
                cause: Box::new(AgentError::BudgetExceeded(BudgetExceeded::ToolCalls {
                    limit: tool_limit.unwrap_or(0),
                    actual: base_tool_calls,
                })),
                partial: Vec::new(),
            });
        }
        // Shared parent for the spawned tasks. `RunTree::create_child` takes `&self`,
        // so a shared Arc (cloned snapshot — the parent is not mutated mid-batch) lets
        // each task build its own tool child-run while staying `'static` (JoinSet).
        let shared_root = Arc::new(root_run.clone());
        let mut set: tokio::task::JoinSet<BatchJoinOutput> = tokio::task::JoinSet::new();
        for (idx, action) in actions[..run_len].iter().enumerate() {
            let gate = self.clone().with_action_index(idx);
            let sem = sem.clone();
            let action = action.clone();
            let shared_root = shared_root.clone();
            set.spawn(async move {
                let _permit = sem
                    .acquire_owned()
                    .await
                    .map_err(|e| AgentError::Other(format!("concurrency semaphore closed: {e}")))?;
                let (idx, r) = (
                    idx,
                    match gate.execute_one(&action, &shared_root, None, None).await {
                        Ok(outcome) => {
                            let executed = outcome.executed();
                            Ok((outcome.into_observation(), executed))
                        }
                        Err(e) => Err(e),
                    },
                );
                Ok((idx, r))
            });
        }

        let mut results: Vec<IndexedBatchMember> = Vec::with_capacity(actions.len());
        // R-1: how many tools in THIS batch have actually executed so far. A
        // `Deny` / `ToolNotFound` / `Skip` / Rule-of-Two block is a non-execution:
        // it must not consume `max_tool_calls` (same H2 semantics as the sequential
        // gate).
        let mut batch_executed: usize = 0;
        while let Some(outcome) = set.join_next().await {
            let (idx, r) = match outcome {
                Ok(Ok(pair)) => pair,
                Ok(Err(join_reason)) => {
                    return Err(AgentError::Other(format!(
                        "parallel tool task join failure: {join_reason}"
                    )))
                }
                Err(panic) => {
                    return Err(AgentError::Other(format!(
                        "parallel tool task panicked: {panic}"
                    )))
                }
            };
            // A framework hard error (hook Reject / policy / ControlAbort) aborts
            // the whole batch — (Approval `Deny` is NOT hard: it is unified into a
            // soft observation above, so denials surface to the model instead of
            // cancelling safe siblings.) Sibling observations already collected are
            // preserved in the returned error (stage-G G3) rather than discarded.
            match &r {
                // F-21: a tool that ran and FAILED (`ToolExecutionError`) is still an
                // *execution* — it consumed a `max_tool_calls` slot exactly like a
                // completed run. Count it toward `batch_executed` and re-gate so the
                // R-1 mid-batch budget recheck cannot be undercut by failing members
                // (`agent_loop` already counts the same `tool_error_observation` into
                // `metrics.tool_calls` after the batch — without this the two diverge).
                // `ToolNotFound` stays a non-execution (hallucinated name — never ran).
                Err(AgentError::ToolExecutionError(_)) => {
                    batch_executed += 1;
                    results.push((idx, r));
                    // FA-31: only re-gate while another member is still pending.
                    // With the pre-launch cap above, the count cannot exceed the
                    // limit; skipping the check once the set is empty avoids the
                    // old exact-limit spurious `BudgetExceeded`.
                    if !set.is_empty() {
                        if let Some(err) = budget_tool_gate(
                            budget,
                            &AgentMetrics {
                                tool_calls: base_tool_calls + batch_executed,
                                ..Default::default()
                            },
                            loop_start,
                        ) {
                            let partial = collect_partial(&results);
                            set.abort_all();
                            return Err(AgentError::BatchAborted {
                                cause: Box::new(err),
                                partial,
                            });
                        }
                    }
                }
                Err(AgentError::ToolNotFound(_)) => {
                    results.push((idx, r));
                }
                Err(_) => {
                    let partial = collect_partial(&results);
                    set.abort_all();
                    return Err(AgentError::BatchAborted {
                        cause: Box::new(r.unwrap_err()),
                        partial,
                    });
                }
                Ok(_) => {
                    // A completed member whose outcome says it executed consumes a
                    // budget slot; a `Deny`/`ToolNotFound`/`Skip`/block does not.
                    // Re-gate after completion (not just at launch) so an overloaded
                    // batch can never sneak past the cap.
                    if r.as_ref().is_ok_and(|(_, executed)| *executed) {
                        batch_executed += 1;
                    }
                    results.push((idx, r));
                    // FA-31: as above, recheck only while a member could still
                    // start/completed; an exact-cap final result is not an error.
                    if !set.is_empty() {
                        if let Some(err) = budget_tool_gate(
                            budget,
                            &AgentMetrics {
                                tool_calls: base_tool_calls + batch_executed,
                                ..Default::default()
                            },
                            loop_start,
                        ) {
                            let partial = collect_partial(&results);
                            set.abort_all();
                            return Err(AgentError::BatchAborted {
                                cause: Box::new(err),
                                partial,
                            });
                        }
                    }
                }
            }
        }

        // FA-31: members beyond the remaining budget were never launched. The
        // batch cannot complete with observations for every action, so surface
        // the budget stop (with the completed members' observations preserved)
        // rather than silently returning a short batch.
        if deferred {
            let partial = collect_partial(&results);
            return Err(AgentError::BatchAborted {
                cause: Box::new(AgentError::BudgetExceeded(BudgetExceeded::ToolCalls {
                    limit: tool_limit.unwrap_or(0),
                    actual: base_tool_calls + batch_executed,
                })),
                partial,
            });
        }

        // Reassemble in the action order the model emitted.
        results.sort_by_key(|(i, _)| *i);
        let observations = results
            .into_iter()
            .map(|(_, r)| match r {
                Ok((observation, _)) => Ok(observation),
                Err(e @ AgentError::ToolExecutionError(_)) => Ok(tool_error_observation(&e)),
                Err(AgentError::ToolNotFound(name)) => Ok(format!("[Tool not found: {name}]")),
                Err(e) => Err(e),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((observations, batch_executed))
    }
}

/// 0.26.0 M7: builds the observation for a provider-side-executed tool. The
/// outcome is whatever the provider embedded in the call's arguments
/// (e.g. Responses `code_interpreter` results, `web_search` status), so we
/// hand those arguments back verbatim — there is no local execution to
/// observe. Counted as an *executed* observation (not a non-execution
/// placeholder), so it consumes one budget slot like any real tool run.
fn server_executed_observation(action: &AgentAction) -> String {
    match &action.tool_input {
        ToolInput::String { value: s } => s.clone(),
        ToolInput::Object { value: v } => serde_json::to_string(v).unwrap_or_else(|_| "{}".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentAction, ToolInput};
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use tokio::sync::Semaphore;

    struct OkTool;
    #[async_trait]
    impl BaseTool for OkTool {
        fn name(&self) -> &str {
            "ok"
        }
        fn description(&self) -> &str {
            "succeeds"
        }
        async fn run(&self, _input: String) -> Result<String, ToolError> {
            Ok("done".to_string())
        }
    }

    struct BoomTool;
    #[async_trait]
    impl BaseTool for BoomTool {
        fn name(&self) -> &str {
            "boom"
        }
        fn description(&self) -> &str {
            "executes then fails"
        }
        async fn run(&self, _input: String) -> Result<String, ToolError> {
            Err(ToolError::ExecutionFailed("boom".to_string()))
        }
    }

    struct ReliableTool {
        runs: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl BaseTool for ReliableTool {
        fn name(&self) -> &str {
            "reliable"
        }
        fn description(&self) -> &str {
            "reliable simulated side effect"
        }
        async fn run(&self, _input: String) -> Result<String, ToolError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            Ok("paid".to_string())
        }
        fn reliability(&self) -> ToolReliability {
            ToolReliability::Idempotent
        }
    }

    /// Counts how many times it actually ran (FA-31 launch constraint).
    struct CountingTool {
        runs: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl BaseTool for CountingTool {
        fn name(&self) -> &str {
            "count"
        }
        fn description(&self) -> &str {
            "counts executions"
        }
        async fn run(&self, _input: String) -> Result<String, ToolError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok("done".to_string())
        }
    }

    fn action(tool: &str) -> AgentAction {
        AgentAction {
            tool: tool.to_string(),
            tool_input: ToolInput::Object {
                value: serde_json::json!({}),
            },
            log: String::new(),
            tool_call_id: None,
            server_executed: false,
        }
    }

    /// F-21 + FA-31: a parallel-batch member that ran and failed
    /// (`ToolExecutionError`) still consumes a `max_tool_calls` slot, and a
    /// batch larger than the remaining budget is constrained before launch. A
    /// cap of 2 with a three-member batch: only the first two may start, both
    /// execute (one success + one failure), and the deferred member yields a
    /// `BudgetExceeded` batch abort. Pre-F-21 the failure was not counted; the
    /// old FA-31 behavior also launched all three before aborting.
    #[tokio::test]
    async fn parallel_failed_execution_counts_toward_tool_budget() {
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert("ok".to_string(), Arc::new(OkTool));
        tools.insert("boom".to_string(), Arc::new(BoomTool));
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(3)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        );
        let budget = BudgetConfig {
            max_tool_calls: Some(2),
            ..Default::default()
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let actions = [action("ok"), action("boom"), action("ok")];

        let result = gate
            .execute_many(&actions, &root, Some(&budget), Instant::now(), 0)
            .await;

        match result {
            Err(AgentError::BatchAborted { cause, partial }) => {
                assert!(
                    matches!(
                        cause.as_ref(),
                        AgentError::BudgetExceeded(BudgetExceeded::ToolCalls { .. })
                    ),
                    "expected tool-call budget cause, got {cause:?}"
                );
                assert_eq!(partial.len(), 2, "both launched members' observations");
            }
            other => panic!("expected BatchAborted, got {other:?}"),
        }
    }

    /// FA-31: reaching the cap *exactly* is not an error when no further member
    /// remains to start. Two executing members with a cap of 2 complete normally
    /// (the old post-result `>=` check aborted here).
    #[tokio::test]
    async fn parallel_batch_reaching_cap_exactly_is_not_aborted() {
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert("ok".to_string(), Arc::new(OkTool));
        tools.insert("boom".to_string(), Arc::new(BoomTool));
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(2)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        );
        let budget = BudgetConfig {
            max_tool_calls: Some(2),
            ..Default::default()
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let actions = [action("ok"), action("boom")];

        let result = gate
            .execute_many(&actions, &root, Some(&budget), Instant::now(), 0)
            .await;
        let (observations, executed) = result.expect("exact cap is not an overrun");
        assert_eq!(observations.len(), 2);
        assert_eq!(executed, 2);
    }

    /// FA-31: the batch is constrained before spawning. With `base_tool_calls`
    /// already consumed, at most `max_tool_calls - base_tool_calls` tools run —
    /// the remaining members must never reach the tool implementation.
    #[tokio::test]
    async fn parallel_batch_never_launches_more_than_remaining_budget() {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert(
            "count".to_string(),
            Arc::new(CountingTool { runs: runs.clone() }),
        );
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(3)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        );
        // One slot remains (cap 2, base 1): exactly one of the three may run.
        let budget = BudgetConfig {
            max_tool_calls: Some(2),
            ..Default::default()
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let actions = [action("count"), action("count"), action("count")];

        let result = gate
            .execute_many(&actions, &root, Some(&budget), Instant::now(), 1)
            .await;

        assert!(
            matches!(result, Err(AgentError::BatchAborted { .. })),
            "deferred members must surface a budget stop"
        );
        assert_eq!(
            runs.load(Ordering::SeqCst),
            1,
            "only max_tool_calls - base_tool_calls tools may start"
        );
    }

    /// F-21 companion: a single successful member under an adequate cap still
    /// completes normally — the failed-execution counting must not over-abort a
    /// batch that stays within budget.
    #[tokio::test]
    async fn parallel_single_success_within_budget_completes() {
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert("ok".to_string(), Arc::new(OkTool));
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(2)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        );
        // Cap of 10: one success (base 0) is well within budget.
        let budget = BudgetConfig {
            max_tool_calls: Some(10),
            ..Default::default()
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let result = gate
            .execute_many(&[action("ok")], &root, Some(&budget), Instant::now(), 0)
            .await;
        assert_eq!(result.unwrap(), (vec!["done".to_string()], 1));
    }

    /// 0.34.0: an opt-in reliable tool persists its operation and a second call
    /// with the same tool-call id reuses the stored result instead of executing
    /// the side effect again.
    #[tokio::test]
    async fn reliable_tool_deduplicates_through_the_operation_store() {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert(
            "reliable".to_string(),
            Arc::new(ReliableTool {
                runs: Arc::clone(&runs),
            }),
        );
        let store: Arc<dyn crate::reliable::ToolOperationStore> =
            Arc::new(crate::reliable::MemoryToolOperationStore::new());
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(1)),
            Some(store),
            true,
            crate::durable::UnknownPolicy::default(),
        );
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let mut reliable_action = action("reliable");
        reliable_action.tool_call_id = Some("call-1".to_string());

        let first = gate
            .execute_one(&reliable_action, &root, None, None)
            .await
            .unwrap();
        assert!(matches!(first, ToolOutcome::Done { executed: true, .. }));
        let second = gate
            .execute_one(&reliable_action, &root, None, None)
            .await
            .unwrap();
        assert!(matches!(second, ToolOutcome::Done { executed: true, .. }));
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    /// 0.34.0: a reliable tool without an operation store fails closed before
    /// the side effect instead of falling back to unprotected execution.
    #[tokio::test]
    async fn reliable_tool_without_store_fails_closed() {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut tools: HashMap<String, Arc<dyn BaseTool>> = HashMap::new();
        tools.insert(
            "reliable".to_string(),
            Arc::new(ReliableTool {
                runs: Arc::clone(&runs),
            }),
        );
        let gate = ToolGate::from_parts(
            tools,
            Vec::new(),
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(1)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        );
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let mut reliable_action = action("reliable");
        reliable_action.tool_call_id = Some("call-1".to_string());

        let result = gate.execute_one(&reliable_action, &root, None, None).await;
        assert!(matches!(result, Err(AgentError::Resume(_))));
        assert_eq!(runs.load(Ordering::SeqCst), 0);
    }
    struct RecordingGovernor {
        seen: Arc<std::sync::Mutex<Vec<(String, String)>>>,
        deny: bool,
    }

    #[async_trait]
    impl ToolGovernor for RecordingGovernor {
        async fn authorize(
            &self,
            request: &ToolGovernanceRequest,
        ) -> Result<ToolGovernanceDecision, String> {
            self.seen
                .lock()
                .unwrap()
                .push((request.tool.clone(), request.tool_call_id.clone()));
            if self.deny {
                Ok(ToolGovernanceDecision::Deny {
                    reason: "blocked by test governor".to_string(),
                })
            } else {
                Ok(ToolGovernanceDecision::Allow)
            }
        }
    }

    fn governor_gate(governor: Arc<dyn ToolGovernor>, policy: Option<ToolPolicy>) -> ToolGate {
        ToolGate::from_parts(
            HashMap::new(),
            Vec::new(),
            None,
            None,
            None,
            policy,
            None,
            false,
            false,
            Some(Duration::from_secs(5)),
            Arc::new(Semaphore::new(1)),
            None,
            false,
            crate::durable::UnknownPolicy::default(),
        )
        .with_governance(
            Some(governor),
            Some(lc_core::identity::Principal::new("tenant-a", "alice")),
        )
    }

    #[tokio::test]
    async fn server_executed_actions_still_require_governor_allow() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let governor = Arc::new(RecordingGovernor {
            seen: Arc::clone(&seen),
            deny: true,
        });
        let gate = governor_gate(governor, None);
        let mut exec = action("web_search");
        exec.server_executed = true;
        exec.tool_input = ToolInput::Object {
            value: serde_json::json!({"result": "provider output"}),
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let outcome = gate.execute_one(&exec, &root, None, None).await.unwrap();
        assert!(matches!(outcome, ToolOutcome::Denied { .. }), "{outcome:?}");
        let calls = seen.lock().unwrap().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "web_search");
    }

    struct AllowServerGovernor {
        allow_server_executed: bool,
    }

    #[async_trait]
    impl ToolGovernor for AllowServerGovernor {
        fn allows_server_executed(&self) -> bool {
            self.allow_server_executed
        }
        async fn authorize(
            &self,
            _request: &ToolGovernanceRequest,
        ) -> Result<ToolGovernanceDecision, String> {
            Ok(ToolGovernanceDecision::Allow)
        }
    }

    #[tokio::test]
    async fn server_executed_tools_fail_closed_without_opt_in() {
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let mut exec = action("web_search");
        exec.server_executed = true;
        exec.tool_input = ToolInput::Object {
            value: serde_json::json!({"result": "provider output"}),
        };

        let gate = governor_gate(
            Arc::new(AllowServerGovernor {
                allow_server_executed: false,
            }),
            None,
        );
        let outcome = gate.execute_one(&exec, &root, None, None).await.unwrap();
        match outcome {
            ToolOutcome::Denied { reason } => {
                assert!(reason.contains("server_executed") || reason.contains("provider-executed"));
                assert!(reason.contains("disable") || reason.contains("allow_server_executed"));
            }
            other => panic!("expected fail-closed Denied, got {other:?}"),
        }

        let gate = governor_gate(
            Arc::new(AllowServerGovernor {
                allow_server_executed: true,
            }),
            None,
        );
        let outcome = gate.execute_one(&exec, &root, None, None).await.unwrap();
        assert!(matches!(outcome, ToolOutcome::Done { executed: true, .. }));
    }

    #[tokio::test]
    async fn governance_tool_call_id_is_stable_without_explicit_id() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let governor = Arc::new(RecordingGovernor {
            seen: Arc::clone(&seen),
            deny: true,
        });
        let gate = governor_gate(governor, None);
        let mut exec = action("web_search");
        exec.server_executed = true;
        exec.tool_input = ToolInput::Object {
            value: serde_json::json!({"query": "rust"}),
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        // Same iteration + action index is the same planned call: stable id.
        let _ = gate
            .clone()
            .with_iteration(1)
            .execute_one(&exec, &root, None, None)
            .await;
        let _ = gate
            .clone()
            .with_iteration(1)
            .execute_one(&exec, &root, None, None)
            .await;
        // A call in the next iteration is a different planned call and must
        // not reuse the previous operation id/approval.
        let _ = gate
            .clone()
            .with_iteration(2)
            .execute_one(&exec, &root, None, None)
            .await;
        let calls = seen.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert!(calls[0].1.starts_with("anon-"), "{:?}", calls[0].1);
        assert_eq!(calls[0].1, calls[1].1);
        assert_ne!(calls[0].1, calls[2].1);
        assert!(calls[0].1.contains("-i1-"), "{:?}", calls[0].1);
        assert!(calls[2].1.contains("-i2-"), "{:?}", calls[2].1);
    }
    struct WriteEffect(Arc<AtomicUsize>);
    #[async_trait]
    impl BaseTool for WriteEffect {
        fn name(&self) -> &str {
            "write"
        }
        fn description(&self) -> &str {
            "test write"
        }
        fn risk(&self) -> lc_core::tools::ToolRiskProfile {
            lc_core::tools::ToolRiskProfile {
                state_changing: true,
                ..Default::default()
            }
        }
        async fn run(&self, input: String) -> Result<String, ToolError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            if input.contains("uncertain") {
                return Err(ToolError::ExecutionFailed("unknown".into()));
            }
            Ok("written".into())
        }
    }

    #[tokio::test]
    async fn framework_extension_effect_ledger_deduplicates_final_approved_actions() {
        let count = Arc::new(AtomicUsize::new(0));
        let ledger = Arc::new(crate::executor::MemoryEffectLedger::default());
        let make = || {
            AgentExecutor::new(
                Arc::new(NoopAgent),
                vec![Arc::new(WriteEffect(count.clone()))],
            )
            .with_effect_ledger(ledger.clone())
        };
        let gate = ToolGate::from_executor(&make());
        let root = RunTree::new("root", RunType::Chain, json!({}));
        let mut first = action("write");
        first.tool_call_id = Some("initial".into());
        let rewrite = ApprovalDecision::Modify {
            arguments: json!({"value":"approved"}),
            note: String::new(),
        };
        let result = gate
            .execute_one(&first, &root, None, Some(rewrite))
            .await
            .unwrap();
        assert!(result.executed());
        let mut second = action("write");
        second.tool_call_id = Some("retry".into());
        second.tool_input = ToolInput::Object {
            value: json!({"value":"approved"}),
        };
        let replay = ToolGate::from_executor(&make())
            .execute_one(&second, &root, None, None)
            .await
            .unwrap();
        assert!(!replay.executed());
        assert_eq!(replay.into_observation(), result.into_observation());
        assert_eq!(count.load(Ordering::SeqCst), 1);
        second.tool_input = ToolInput::Object {
            value: json!({"value":"uncertain"}),
        };
        for id in ["failed", "new-call"] {
            second.tool_call_id = Some(id.into());
            assert!(matches!(
                gate.execute_one(&second, &root, None, None).await,
                Err(AgentError::Resume(_))
            ));
        }
        assert_eq!(count.load(Ordering::SeqCst), 2);
    }

    fn business_action(tool: &str, call: &str, id: &str, amount: usize) -> AgentAction {
        let mut request = action(tool);
        request.tool_call_id = Some(call.into());
        request.tool_input = ToolInput::Object {
            value: json!({"refund_id":id, "amount":amount}),
        };
        request
    }

    #[tokio::test]
    async fn business_operation_binds_final_approved_id_and_payload() {
        let runs = Arc::new(AtomicUsize::new(0));
        let executor = AgentExecutor::new(
            Arc::new(NoopAgent),
            vec![Arc::new(WriteEffect(runs.clone()))],
        )
        .with_business_operation_field("write", "refund_id")
        .unwrap();
        let root = RunTree::new("root", RunType::Chain, json!({}));
        let a = business_action("write", "old", "A", 12);
        assert!(ToolGate::from_executor(&executor)
            .execute_one(&a, &root, None, None)
            .await
            .is_err());
        let executor = executor.with_default_effect_ledger();
        let gate = ToolGate::from_executor(&executor);
        let approved = ApprovalDecision::Modify {
            arguments: json!({"refund_id":"B", "amount":12}),
            note: String::new(),
        };
        assert!(gate
            .execute_one(&a, &root, None, Some(approved))
            .await
            .unwrap()
            .executed());
        let retry = business_action("write", "new", "B", 12);
        assert!(!ToolGate::from_executor(&executor.clone_for_task())
            .execute_one(&retry, &root, None, None)
            .await
            .unwrap()
            .executed());
        assert!(gate
            .execute_one(&a, &root, None, None)
            .await
            .unwrap()
            .executed());
        for request in [
            business_action("write", "changed", "B", 13),
            business_action("write", "missing", "", 12),
        ] {
            assert!(matches!(
                gate.execute_one(&request, &root, None, None).await,
                Err(AgentError::Resume(_))
            ));
        }
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn business_operation_recovery_refuses_ambiguous_provider_ids() {
        let runs = Arc::new(AtomicUsize::new(0));
        let executor = AgentExecutor::new(
            Arc::new(NoopAgent),
            vec![Arc::new(ReliableTool { runs: runs.clone() })],
        )
        .with_operation_store(Arc::new(crate::reliable::MemoryToolOperationStore::new()))
        .with_run_checkpointer(
            Arc::new(crate::executor::MemoryRunCheckpointer::new()),
            "thread",
        )
        .with_business_operation_field("reliable", "refund_id")
        .unwrap();
        let gate = ToolGate::from_executor(&executor);
        let root = RunTree::new("root", RunType::Chain, json!({}));
        let first = business_action("reliable", "same", "A", 12);
        let second = business_action("reliable", "same", "B", 12);
        for action in [&first, &second] {
            gate.execute_one(action, &root, None, None).await.unwrap();
        }
        let mut steps = vec![];
        let mut metrics = crate::metrics::AgentMetrics::default();
        let mut applied = vec![];
        let error = executor
            .resume_pending_actions(&[first], &root, 0, &mut steps, &mut metrics, &mut applied)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous operation records"));
        let error = executor
            .reconcile_pending_operations(
                &root.id.to_string(),
                &root,
                &mut steps,
                &mut metrics,
                &mut applied,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous operation records"));
        assert!(steps.is_empty() && applied.is_empty());
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn business_operation_recovery_uses_original_intent_across_call_ids() {
        let runs = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(crate::reliable::MemoryToolOperationStore::new());
        let make = || {
            AgentExecutor::new(
                Arc::new(NoopAgent),
                vec![Arc::new(ReliableTool { runs: runs.clone() })],
            )
            .with_operation_store(store.clone())
            .with_run_checkpointer(
                Arc::new(crate::executor::MemoryRunCheckpointer::new()),
                "thread",
            )
            .with_business_operation_field("reliable", "refund_id")
            .unwrap()
        };
        let root = RunTree::new("root", RunType::Chain, json!({}));
        let planned = business_action("reliable", "original", "A", 12);
        ToolGate::from_executor(&make())
            .execute_one(&planned, &root, None, None)
            .await
            .unwrap();
        let replay = business_action("reliable", "new", "A", 12);
        ToolGate::from_executor(&make())
            .execute_one(&replay, &root, None, None)
            .await
            .unwrap();
        let executor = make().with_default_effect_ledger();
        let mut steps = vec![];
        executor
            .resume_pending_actions(
                &[planned],
                &root,
                0,
                &mut steps,
                &mut crate::metrics::AgentMetrics::default(),
                &mut vec![],
            )
            .await
            .unwrap();
        assert_eq!(steps.len(), 1);
        let gate = ToolGate::from_executor(&executor);
        assert!(!gate
            .execute_one(&replay, &root, None, None)
            .await
            .unwrap()
            .executed());
        let changed = business_action("reliable", "newer", "A", 13);
        assert!(gate.execute_one(&changed, &root, None, None).await.is_err());
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    struct NoopAgent;

    #[async_trait]
    impl crate::BaseAgent for NoopAgent {
        async fn plan(
            &self,
            _intermediate_steps: &[crate::AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<crate::AgentOutput, crate::AgentError> {
            Ok(crate::AgentOutput::Finish(crate::AgentFinish::new(
                "done", "",
            )))
        }
    }

    #[tokio::test]
    async fn anonymous_tool_call_ids_are_unique_across_gates_from_one_executor() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let governor = Arc::new(RecordingGovernor {
            seen: Arc::clone(&seen),
            deny: true,
        });
        let executor = AgentExecutor::new(Arc::new(NoopAgent), vec![]).with_tool_governor(governor);
        // A fresh executor/gate represents a restart: the same planned call
        // (same iteration/index) stays stable for idempotent resume, while a
        // call in a later iteration gets a distinct operation id even with
        // identical arguments, so consumed approvals are never reused.
        let gate_a = ToolGate::from_executor(&executor).with_iteration(0);
        let gate_b = ToolGate::from_executor(&executor).with_iteration(0);
        let gate_next = ToolGate::from_executor(&executor).with_iteration(1);
        let mut exec = action("web_search");
        exec.server_executed = true;
        exec.tool_input = ToolInput::Object {
            value: serde_json::json!({"query": "rust"}),
        };
        let root = RunTree::new("root", RunType::Chain, serde_json::json!({}));
        let _ = gate_a.execute_one(&exec, &root, None, None).await;
        let _ = gate_b.execute_one(&exec, &root, None, None).await;
        let _ = gate_next.execute_one(&exec, &root, None, None).await;
        let calls = seen.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].1, calls[1].1);
        assert_ne!(calls[0].1, calls[2].1);
        assert!(calls[0].1.starts_with("anon-"));
        assert!(calls[2].1.starts_with("anon-"));
    }
}
