//! Common trait for high-level orchestrators (P1-1)
//!
//! `PlanExecuteAgent` / `DeepResearchAgent` / `CorrectiveRAGAgent` / `AdaptiveRAG`
//! each used to define its own `run()`, with incompatible signatures that could
//! not be composed or plugged into LCEL. This module unifies them:
//!
//! - [`Orchestrator`] defines `run_with_context(input, ctx)`, with errors
//!   unified to [`AgentError`].
//! - [`RunContext`] carries `trace_id` (P1-4 observability) and a cross-step
//!   shared workspace.
//! - [`crate::adapter::OrchestratorRunnable`] lets orchestrators enter LCEL pipelines.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_agents::orchestration::{Orchestrator, RunContext};
//!
//! let plan_agent = PlanExecuteAgent::new(llm, tools);
//! let ctx = RunContext::new("trace-abc");
//! let output = plan_agent.run_with_context("目标".to_string(), &ctx).await?;
//! ```

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use lc_core::decision::{now_ms, DecisionEvent, LedgerError, RunLedger};
use lc_core::runnables::RunnableConfig;
use serde_json::Value;

use crate::AgentError;

mod executor_orchestrator;
mod fan_out_fan_in;
mod governor;
mod group_chat;
mod group_chat_store;
mod impls;
mod lats;
mod reflexion;
mod review;
mod rewoo;
mod self_discover;
mod sequential;
mod supervisor;
mod swarm;
mod task_adapter;
#[cfg(test)]
mod tests;
mod tree_of_thoughts;

pub use executor_orchestrator::ExecutorOrchestrator;
pub use fan_out_fan_in::FanOutFanIn;
pub use governor::{governor, RunGovernor};
pub use group_chat::{
    consensus_score, group_chat_envelope, parse_group_chat_decision, worker_failure_content,
    GroupChat, GroupChatConfig, GroupChatDecision, GroupChatError, GroupChatResult, GroupMessage,
    GroupMessageKind, GroupParticipant, SpeakerSelector, Termination, CONSENSUS_PASS_MARKER,
    GROUP_CHAT_FINISH,
};
pub use group_chat_store::{
    FileGroupChatTranscriptStore, GroupChatTranscriptStore, MemoryGroupChatTranscriptStore,
};
pub use lats::{
    lats_evaluate_envelope, lats_expand_envelope, parse_lats_actions, LatsAgent, LatsConfig,
    LatsEnvironment, LatsNode, LatsResult, LatsStep, LatsStepResult,
};
pub use reflexion::{
    reflexion_actor_envelope, reflexion_eval_envelope, reflexion_reflect_envelope, ReflexionAgent,
    ReflexionAttempt, ReflexionConfig, ReflexionResult,
};
pub use review::{parse_review_verdict, review_envelope, ReviewOrchestrator, ReviewVerdict};
pub use rewoo::{
    parse_rewoo_plan, rewoo_plan_envelope, rewoo_solve_envelope, ReWooAgent, ReWooConfig,
    ReWooError, ReWooObservation, ReWooPlan, ReWooResult, ReWooStep, ReWooToolExecutor,
};
pub use self_discover::{
    default_reasoning_modules, parse_structures, self_discover_envelope,
    self_discover_solve_envelope, DiscoveredStructure, ReasoningModule, SelfDiscoverAgent,
    SelfDiscoverConfig, SelfDiscoverResult,
};
pub use sequential::SequentialPipeline;
pub use supervisor::{
    parse_supervisor_decision, supervisor_envelope, Supervisor, SupervisorNext, SUPERVISOR_FINISH,
};
pub use swarm::{
    parse_swarm_decision, swarm_envelope, Swarm, SwarmAgent, SwarmConfig, SwarmDecision,
    SwarmError, SwarmHandoff, SwarmResult, SWARM_HANDOFF,
};
pub use task_adapter::{task_adapter, TaskAdapter};
pub use tree_of_thoughts::{
    parse_thoughts, parse_tot_score, tot_evaluate_envelope, tot_generate_envelope, ThoughtState,
    TotConfig, TotResult, TreeOfThoughts,
};

/// Common trait for high-level orchestrators.
///
/// Associated types express each orchestrator's different input/output
/// (PlanExecute→String, AdaptiveRAG→AdaptiveRAGResult, etc.); `run_with_context`
/// unifies the signature + [`AgentError`], so orchestrators are composable and
/// can enter LCEL.
#[async_trait]
pub trait Orchestrator: Send + Sync {
    /// Input type (usually a `String` objective/question).
    type Input;
    /// Output type.
    type Output;

    /// Execution entry point carrying the run context.
    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError>;

    /// Exact usage of the most recent run, when the implementation can report it.
    ///
    /// The default is `None`; adapters then fall back to a coarse estimate.
    fn last_usage(&self) -> Option<RunUsage> {
        None
    }

    /// Usage-aware entry point: returns this run's output **and** the usage it
    /// reported, so concurrent workers cannot confuse their records.
    ///
    /// The default wraps [`run_with_context`](Self::run_with_context) and then
    /// reads [`last_usage_for`](Self::last_usage_for). Implementations that can
    /// measure a call directly should override this; a shared worker invoked
    /// with cloned contexts (e.g. `FanOutFanIn` branches) must not rely on
    /// last-write-wins state.
    async fn run_with_context_measured(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<OrchestratorOutcome<Self::Output>, AgentError>
    where
        Self::Input: Send,
    {
        let outcome = self.run_with_context(input, ctx).await;
        let usage = self.last_usage_for(ctx);
        Ok(OrchestratorOutcome {
            output: outcome,
            usage,
            usage_recorded: false,
        })
    }

    /// Usage of the run that just finished for `ctx`, consumed on read.
    ///
    /// `last_usage` reads mutable state on the worker and is only correct when
    /// calls are serialized. Implementations that can report usage per run
    /// override this so concurrent workers cannot overwrite each other's
    /// numbers. The default keeps single-caller implementations working.
    fn last_usage_for(&self, _ctx: &RunContext) -> Option<RunUsage> {
        self.last_usage()
    }
}

/// One orchestrator run plus the usage it reported.
///
/// `output` may itself be an error: usage spent before the failure is still
/// carried, so aggregate budgets see it. The outer `Result` of
/// [`Orchestrator::run_with_context_measured`] only reports failures to start
/// the run at all.
pub struct OrchestratorOutcome<Output> {
    /// The run's output, or its error after usage was recorded.
    pub output: Result<Output, AgentError>,
    /// Usage of this run, when the implementation can report it.
    pub usage: Option<RunUsage>,
    /// Whether `usage` was already added to `ctx.governor` by the worker.
    ///
    /// Adapters record only when this is `false`, so a measured worker that
    /// accumulates its own usage (e.g. `ExecutorOrchestrator`) is not counted
    /// twice when wrapped by `TaskAdapter`.
    pub usage_recorded: bool,
}

/// Policy for decision recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecisionPolicy {
    /// Preserve payloads explicitly attached to custom events. Built-in
    /// orchestrators record hashes and do not attach full payloads.
    pub record_payloads: bool,
}

/// Orchestrator run context.
///
/// `trace_id` propagates across multi-agent / cross-step call chains (P1-4);
/// `shared_state` provides a JSON workspace shared across steps.
///
/// `run_id` identifies one orchestration run. When a [`ledger`](Self::ledger) is
/// attached, orchestrators record their decisions through [`RunContext::record`];
/// without one, nothing is recorded and behavior is unchanged.
#[derive(Clone)]
#[non_exhaustive]
pub struct RunContext {
    /// Stable id of this orchestration run.
    pub run_id: String,
    /// Trace ID: shared across the whole call chain, for log/audit/metric correlation.
    pub trace_id: String,
    /// Parent run id for a separately-started nested run.
    pub parent_run_id: Option<String>,
    /// Workspace shared across steps (optional).
    pub shared_state: Option<Arc<Mutex<Value>>>,
    /// Optional run-level deadline/cancellation shared by orchestrators.
    pub governor: Option<Arc<RunGovernor>>,
    /// Optional decision ledger. `None` records nothing.
    pub ledger: Option<Arc<dyn RunLedger>>,
    /// Optional durable parent run. When set, orchestrators record each
    /// delegated worker as a child run.
    pub durable_parent: Option<crate::durable::RunHandle>,
    /// Recording policy for custom event payloads.
    pub decision_policy: DecisionPolicy,
    /// Enclosing decision step, used to build the decision tree.
    pub(crate) parent_step_id: Option<String>,
    /// Monotonic event sequence shared by every nested orchestrator.
    pub(crate) seq: Arc<AtomicU64>,
    /// Lazily initializes the sequence from persisted events when resuming a run.
    seq_initialized: Arc<tokio::sync::OnceCell<()>>,
}

impl std::fmt::Debug for RunContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext")
            .field("run_id", &self.run_id)
            .field("trace_id", &self.trace_id)
            .field("parent_run_id", &self.parent_run_id)
            .field("has_ledger", &self.ledger.is_some())
            .field("has_durable_parent", &self.durable_parent.is_some())
            .field("parent_step_id", &self.parent_step_id)
            .finish()
    }
}

/// Exact usage reported by a worker after one run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RunUsage {
    /// Total input + output tokens, when the worker can report them.
    pub tokens: Option<usize>,
    /// Total USD cost, when the worker can report it.
    pub cost_usd: Option<f64>,
}

/// Generates a lightweight trace_id (hex timestamp).
pub fn generate_trace_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("trace-{:x}", nanos)
}

impl RunContext {
    /// Creates a context with the given `trace_id`; `run_id` defaults to it.
    pub fn new(trace_id: impl Into<String>) -> Self {
        let trace_id = trace_id.into();
        Self {
            run_id: trace_id.clone(),
            trace_id,
            parent_run_id: None,
            shared_state: None,
            governor: None,
            ledger: None,
            durable_parent: None,
            decision_policy: DecisionPolicy::default(),
            parent_step_id: None,
            seq: Arc::new(AtomicU64::new(0)),
            seq_initialized: Arc::new(tokio::sync::OnceCell::new()),
        }
    }

    /// Creates a context, auto-generating `trace_id`.
    pub fn new_random() -> Self {
        Self::new(generate_trace_id())
    }

    /// Carries the shared workspace.
    pub fn with_shared_state(mut self, shared_state: Arc<Mutex<Value>>) -> Self {
        self.shared_state = Some(shared_state);
        self
    }

    /// Attaches a run-level deadline/cancellation governor shared by every
    /// orchestrator in this run (AGENT-09).
    pub fn with_governor(mut self, governor: Arc<RunGovernor>) -> Self {
        self.governor = Some(governor);
        self
    }

    /// Returns an error when the run's governor is exhausted.
    ///
    /// Orchestrators call this at round/stage boundaries so a deadline,
    /// cancellation, or aggregate token/cost cap stops the run. Without a
    /// governor this is a no-op.
    pub fn check_governor(&self) -> Result<(), AgentError> {
        if let Some(governor) = &self.governor {
            governor.check()?;
        }
        Ok(())
    }

    /// Overrides the run id (defaults to `trace_id`).
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        let run_id = run_id.into();
        if self.run_id != run_id {
            self.seq = Arc::new(AtomicU64::new(0));
            self.seq_initialized = Arc::new(tokio::sync::OnceCell::new());
        }
        self.run_id = run_id;
        self
    }

    /// Attaches a decision ledger. Without one, no decision is recorded.
    pub fn with_ledger(mut self, ledger: Arc<dyn RunLedger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Attaches a durable parent run. Orchestrators then record each delegated
    /// worker as a child run (0.35.0).
    pub fn with_durable_parent(mut self, parent: crate::durable::RunHandle) -> Self {
        self.durable_parent = Some(parent);
        self
    }

    /// Runs one delegated call under a child run when a durable parent is
    /// attached; otherwise just runs the closure.
    pub async fn run_child<F, Fut, T>(
        &self,
        agent: impl Into<String>,
        task: impl Into<String>,
        run: F,
    ) -> Result<T, AgentError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<T, AgentError>>,
    {
        let Some(parent) = &self.durable_parent else {
            return run().await;
        };
        let child = parent
            .child(agent.into(), task.into())
            .await
            .map_err(|error| AgentError::Resume(format!("could not record child run: {error}")))?;
        let result = run().await;
        let status = if result.is_ok() {
            crate::durable::ChildStatus::Succeeded
        } else {
            crate::durable::ChildStatus::Failed
        };
        if let Err(error) = parent.finish_child(&child, status, None).await {
            log::warn!(
                target: "lc_agents::durable",
                "failed to record child run result: {error}"
            );
        }
        result
    }

    /// String-returning variant that also stores the child's output.
    pub async fn run_child_string<F, Fut>(
        &self,
        agent: impl Into<String>,
        task: impl Into<String>,
        run: F,
    ) -> Result<String, AgentError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<String, AgentError>>,
    {
        let Some(parent) = &self.durable_parent else {
            return run().await;
        };
        let child = parent
            .child(agent.into(), task.into())
            .await
            .map_err(|error| AgentError::Resume(format!("could not record child run: {error}")))?;
        let result = run().await;
        match &result {
            Ok(output) => {
                if let Err(error) = parent
                    .finish_child(
                        &child,
                        crate::durable::ChildStatus::Succeeded,
                        Some(output.clone()),
                    )
                    .await
                {
                    log::warn!(
                        target: "lc_agents::durable",
                        "failed to record child run result: {error}"
                    );
                }
            }
            Err(_) => {
                if let Err(error) = parent
                    .finish_child(&child, crate::durable::ChildStatus::Failed, None)
                    .await
                {
                    log::warn!(
                        target: "lc_agents::durable",
                        "failed to record child run result: {error}"
                    );
                }
            }
        }
        result
    }

    /// String-returning variant that hands the child context to the closure
    /// and stores the child's output.
    pub async fn run_child_string_with<F, Fut>(
        &self,
        agent: impl Into<String>,
        task: impl Into<String>,
        run: F,
    ) -> Result<String, AgentError>
    where
        F: FnOnce(RunContext) -> Fut,
        Fut: std::future::Future<Output = Result<String, AgentError>>,
    {
        let Some(parent) = &self.durable_parent else {
            return run(self.clone()).await;
        };
        let child = parent
            .child(agent.into(), task.into())
            .await
            .map_err(|error| AgentError::Resume(format!("could not record child run: {error}")))?;
        let child_ctx = self.clone().with_durable_parent(child.clone());
        let result = run(child_ctx).await;
        match &result {
            Ok(output) => {
                if let Err(error) = parent
                    .finish_child(
                        &child,
                        crate::durable::ChildStatus::Succeeded,
                        Some(output.clone()),
                    )
                    .await
                {
                    log::warn!(
                        target: "lc_agents::durable",
                        "failed to record child run result: {error}"
                    );
                }
            }
            Err(_) => {
                if let Err(error) = parent
                    .finish_child(&child, crate::durable::ChildStatus::Failed, None)
                    .await
                {
                    log::warn!(
                        target: "lc_agents::durable",
                        "failed to record child run result: {error}"
                    );
                }
            }
        }
        result
    }

    /// Sets the recording policy for custom event payloads.
    pub fn with_decision_policy(mut self, policy: DecisionPolicy) -> Self {
        self.decision_policy = policy;
        self
    }

    /// Marks this run as nested under a parent run.
    pub fn with_parent_run_id(mut self, parent_run_id: impl Into<String>) -> Self {
        self.parent_run_id = Some(parent_run_id.into());
        self
    }

    /// Marks every decision recorded through this context as a child of
    /// `step_id`, so nested orchestrators form a tree.
    pub fn with_parent_step(mut self, step_id: impl Into<String>) -> Self {
        self.parent_step_id = Some(step_id.into());
        self
    }

    /// Records one decision.
    ///
    /// Fills `run_id`, `trace_id`, `seq`, `step_id`, `parent_step_id`, and
    /// `timestamp_ms`, then appends to the ledger when one is attached. A ledger
    /// failure is logged and does not interrupt the run. Returns the event's
    /// `step_id`, which callers pass to [`with_parent_step`](Self::with_parent_step)
    /// for nested calls.
    pub async fn record(&self, event: DecisionEvent) -> String {
        self.record_with(|| event).await
    }

    /// Records one decision, building the event only when a ledger is attached.
    ///
    /// Use this at hot decision points so prompt hashing and event construction
    /// cost nothing when the ledger is disabled. Returns an empty step id when no
    /// ledger is attached.
    pub async fn record_with<F>(&self, build: F) -> String
    where
        F: FnOnce() -> DecisionEvent,
    {
        match self.record_checked(build).await {
            Ok(step_id) => step_id,
            Err(error) => {
                log::warn!(
                    target: "lc_agents::decision",
                    "decision ledger append failed (run_id={}): {error}",
                    self.run_id
                );
                String::new()
            }
        }
    }

    /// Like [`record_with`](Self::record_with), but returns the ledger error
    /// instead of logging it. Use this where an audit write must fail the run.
    pub async fn record_checked<F>(&self, build: F) -> Result<String, LedgerError>
    where
        F: FnOnce() -> DecisionEvent,
    {
        let Some(ledger) = &self.ledger else {
            return Ok(String::new());
        };

        self.seq_initialized
            .get_or_try_init(|| async {
                let events = ledger.load(&self.run_id).await?;
                let max_seq = events.iter().map(|event| event.seq).max().unwrap_or(0);
                self.seq.fetch_max(max_seq, Ordering::Relaxed);
                Ok::<(), LedgerError>(())
            })
            .await?;

        let initialized = self.seq.load(Ordering::Relaxed);
        let next_seq = ledger.next_sequence(&self.run_id, initialized).await?;
        self.seq.store(next_seq, Ordering::Relaxed);

        let event = self.prepare_event(build(), next_seq);
        ledger.append(&event).await?;
        Ok(event.step_id)
    }

    /// Fills identity fields and applies the payload policy.
    fn prepare_event(&self, mut event: DecisionEvent, seq: u64) -> DecisionEvent {
        if !self.decision_policy.record_payloads {
            event.input_payload = None;
            event.output_payload = None;
        }

        event.schema_version = lc_core::decision::DECISION_SCHEMA_VERSION;
        // The sequence was allocated for this context's run. Letting the event
        // keep a different run_id would write it under that run with a sequence
        // that belongs to this one, where the ledger could drop it as a
        // duplicate. The context is the single source of run identity.
        event.run_id = self.run_id.clone();
        if event.trace_id.is_empty() {
            event.trace_id = self.trace_id.clone();
        }
        event.seq = seq;
        if event.step_id.is_empty() {
            event.step_id = format!("{}#{}", self.run_id, seq);
        }
        if event.parent_step_id.is_none() {
            event.parent_step_id = self.parent_step_id.clone();
        }
        if event.parent_run_id.is_none() {
            event.parent_run_id = self.parent_run_id.clone();
        }
        if event.timestamp_ms == 0 {
            event.timestamp_ms = now_ms();
        }
        event
    }

    /// Extracts `trace_id` from the LCEL [`RunnableConfig`] (reads
    /// `metadata["trace_id"]`), generating one if missing. Used to thread the
    /// LCEL pipeline's trace through to the orchestrator.
    pub fn from_config(config: &RunnableConfig) -> Self {
        let trace_id = config
            .metadata
            .get("trace_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(generate_trace_id);
        let mut ctx = Self::new(trace_id);
        if let Some(run_id) = config.metadata.get("run_id").and_then(|v| v.as_str()) {
            ctx = ctx.with_run_id(run_id);
        }
        ctx
    }
}
