// lc-agents/src/executor/mod.rs
//! Agent base traits and executor implementation.

use crate::types::{AgentFinish, AgentOutput, AgentStep};
use async_trait::async_trait;
use lc_core::language_models::TokenUsage;
use lc_core::runnables::RunnableConfig;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::AtomicUsize;

/// Cache-namespace counter for each `AgentExecutor` instance.
///
/// P2-1: the same `(inputs, intermediate_steps)` may be planned into different actions
/// by different Agents across executors, so a shared cache would cross-contaminate
/// results. Giving each instance a unique namespace isolates cache keys by construction,
/// without hurting deterministic hits across multiple `invoke`s on the same instance.
static CACHE_NS: AtomicUsize = AtomicUsize::new(0);

/// Agent error types.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AgentError {
    /// Output parsing error.
    #[error("Output parsing error: {0}")]
    OutputParsingError(String),

    /// Tool not found.
    #[error("Tool not found: {0}")]
    ToolNotFound(String),

    /// Tool execution error.
    #[error("Tool execution error: {0}")]
    ToolExecutionError(String),

    /// A parallel tool batch was aborted by a framework **hard** error (hook
    /// `Reject` / policy rejection / `ControlAbort`) — the run stops hard — but the
    /// observations from sibling tools that had **already completed** before the
    /// abort are preserved in `partial` rather than silently discarded (stage-G
    /// G3), so the caller can surface them for diagnostics or recovery.
    #[error("batch aborted: {cause}")]
    BatchAborted {
        /// The framework error that aborted the batch.
        cause: Box<AgentError>,
        /// Observations from sibling tools that completed before the abort.
        partial: Vec<String>,
    },

    /// Max iterations reached.
    #[error("Max iterations reached")]
    MaxIterationsReached,

    /// Budget exceeded (approval/budget gate §4.2). Callers catch it to distinguish a
    /// "budget stop" from "the model did not converge".
    #[error("Budget exceeded: {0:?}")]
    BudgetExceeded(BudgetExceeded),

    /// Cross-process resume (§4.2): checkpoint read / write / restore failed.
    #[error("Resume error: {0}")]
    Resume(String),

    /// The supplied durable run id already reached a terminal state. Start a
    /// new id instead; this is not a resumable condition.
    #[error("Durable run already finished: {0}")]
    DurableRunFinished(String),

    /// The run paused at a planning boundary and can be continued.
    #[error("Run paused: {0}")]
    Paused(String),

    /// Other error.
    #[error("Agent error: {0}")]
    Other(String),
}

impl AgentError {
    /// Returns `true` when the run paused and can be continued.
    pub fn is_paused(&self) -> bool {
        match self {
            Self::Paused(_) => true,
            Self::BatchAborted { cause, .. } => cause.is_paused(),
            _ => false,
        }
    }

    /// Returns `true` when a pause/resume condition is the root cause, including
    /// when a parallel batch wrapped it in [`AgentError::BatchAborted`].
    pub fn is_resume(&self) -> bool {
        match self {
            Self::Resume(_) | Self::Paused(_) => true,
            Self::BatchAborted { cause, .. } => cause.is_resume(),
            _ => false,
        }
    }
}

/// Reserved input key for the serialized, request-scoped chat history.
/// Session adapters use this to distinguish the history from ordinary inputs.
pub const CHAT_MESSAGES_KEY: &str = "__lc_chat_messages";

/// Base Agent trait.
///
/// Defines the core interface for agents. Agent is responsible for planning,
/// not execution. Execution is handled by AgentExecutor.
#[async_trait]
pub trait BaseAgent: Send + Sync {
    /// Plans the next action.
    ///
    /// # Arguments
    /// * `intermediate_steps` - History of executed steps.
    /// * `inputs` - User input.
    /// * `config` - Per-run config for this planning round. The executor
    ///   supplies a config carrying its callback manager plus trace-linkage
    ///   metadata, so the LLM provider fires `on_llm_*` for every planning
    ///   round and the LLM run joins the agent chain's trace tree; `None`
    ///   means "no observers configured" and providers dispatch nothing
    ///   (the pre-0.22.4 behavior). Implementations forward it verbatim to
    ///   `chat` / `stream_chat` and never inspect or strip it.
    ///
    /// # Returns
    /// * `AgentOutput::Action` - Action to execute.
    /// * `AgentOutput::Finish` - Final answer.
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError>;

    /// Plans the next action, streaming any model text through `on_token` as it
    /// is produced.
    ///
    /// # Arguments
    /// * `intermediate_steps` - History of executed steps.
    /// * `inputs` - User input.
    /// * `on_token` - Called with each chunk of model text as it becomes
    ///   available, taking **ownership** of the chunk (so the returned future
    ///   never borrows the token and stays `'static`). Streaming-capable agents
    ///   (e.g. ReAct, function-calling) emit free text per token; steps that
    ///   produce no free text (e.g. a function-calling step invoking a tool)
    ///   emit nothing. Non-streaming agents deliver the whole answer in one
    ///   call.
    ///
    /// # Returns
    /// * `AgentOutput::Action` - Action to execute.
    /// * `AgentOutput::Finish` - Final answer.
    ///
    /// The default implementation delegates to [`BaseAgent::plan`] and forwards
    /// the whole final-answer text as a single chunk — behaviorally identical
    /// to calling `plan()` directly. Streaming-capable agents (e.g. ReAct)
    /// override this to emit per-token chunks from the model's streaming chat
    /// API; callers must still call [`BaseAgent::plan`] for the non-streaming
    /// path (e.g. `invoke`) so that path is unaffected.
    async fn plan_stream(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
        config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        let output = self.plan(intermediate_steps, inputs, config).await?;
        if let AgentOutput::Finish(finish) = &output {
            on_token(finish.output().unwrap_or("").to_string()).await;
        }
        Ok(output)
    }

    /// Plans and returns the usage of **this** call.
    ///
    /// The default wraps [`BaseAgent::plan`] and then reads
    /// [`last_token_usage`](BaseAgent::last_token_usage); implementations that
    /// share one agent between concurrent calls should override this and return
    /// the usage captured inside their own planning future. The usage is
    /// returned even when planning fails, because tokens may already have been
    /// spent before a parse/repair step failed.
    async fn plan_measured(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        let result = self.plan(intermediate_steps, inputs, config).await;
        (result, self.last_token_usage())
    }

    /// Streaming counterpart of [`plan_measured`](BaseAgent::plan_measured).
    async fn plan_stream_measured(
        &self,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send),
        config: Option<&RunnableConfig>,
    ) -> (Result<AgentOutput, AgentError>, Option<TokenUsage>) {
        let result = self
            .plan_stream(intermediate_steps, inputs, on_token, config)
            .await;
        (result, self.last_token_usage())
    }

    /// Check that USD-budgeted calls have verifiable price tracking.
    fn validate_cost_budget(
        &self,
        _tracker: &std::sync::Arc<lc_core::cost::CostTracker>,
    ) -> Result<(), AgentError> {
        Err(AgentError::Other(
            "agent cannot verify model pricing for a USD budget".into(),
        ))
    }

    /// Whether this agent can consume structured request-scoped chat messages.
    fn supports_chat_messages(&self) -> bool {
        false
    }

    /// Validate message features that the agent can represent.
    fn validate_chat_messages(&self, _messages: &[lc_schema::Message]) -> Result<(), AgentError> {
        Ok(())
    }

    /// Returns input keys.
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    /// Returns allowed tools list.
    fn get_allowed_tools(&self) -> Option<Vec<&str>> {
        None
    }

    /// Optional iteration cap the agent wants the executor to run with.
    ///
    /// Default is `None` ("no preference"); `AgentExecutor::new` uses this as
    /// its initial `max_iterations` when the caller never calls
    /// `with_max_iterations`. This lets `AgentBuilder::max_iterations` actually
    /// take effect instead of being a silent no-op (§8.2.2).
    fn max_iterations(&self) -> Option<usize> {
        None
    }

    /// Returns stopped response when max iterations reached.
    fn return_stopped_response(&self, _intermediate_steps: &[AgentStep]) -> AgentFinish {
        AgentFinish::new(
            "Agent stopped due to iteration limit or time limit.".to_string(),
            String::new(),
        )
    }

    /// Returns the token usage from the most recent `plan()` call, if available.
    ///
    /// Agents that make LLM calls inside `plan()` may override this to report
    /// cost metrics to `AgentExecutor` (P1-5). Defaults to `None`.
    fn last_token_usage(&self) -> Option<TokenUsage> {
        None
    }
}

/// Minimum allowed `max_iterations`.
const MIN_MAX_ITERATIONS: usize = 1;

/// Upper bound for `max_iterations` — guards against runaway loops.
const MAX_MAX_ITERATIONS: usize = 100;

/// Default number of tools executed concurrently.
const DEFAULT_MAX_CONCURRENCY: usize = 8;

mod agent_loop;
mod budget;
mod compaction;
mod constraints;
mod effects;
pub use effects::{EffectLedger, EffectPermit, MemoryEffectLedger};
mod engine;
mod experience_planner;
mod file_memory_tool;
#[cfg(test)]
mod framework_extension;
mod hooks;
mod middleware;
pub use middleware::{AgentMiddleware, MiddlewareContext, MiddlewareExit, MiddlewareRelease};
mod run_checkpoint;
mod semantic_memory;
mod stream;
#[cfg(test)]
mod tests;
mod tool_gate;
mod tools;

pub(crate) use semantic_memory::{delimited_memory_block, SEMANTIC_MEMORY_INPUT_KEY};

pub use budget::{BudgetConfig, BudgetExceeded};
pub use compaction::{
    estimate_step_tokens, CompactionConfig, CompactionStrategy, CompactionTrigger,
};
pub use constraints::{TaskConstraint, TaskConstraintSet, CONSTRAINT_STEP_TOOL};
pub use experience_planner::{
    ExperiencePlanner, ExperienceUse, PlanExperience, PlanExperienceContext, EXPERIENCE_INPUT_KEY,
};

/// Cooperative pause/continue/constraint control for a running executor.
///
/// Pause is checked at planning boundaries; an in-flight tool batch finishes
/// before the run pauses. The checkpoint is persisted before [`AgentError::Paused`]
/// is returned, so [`AgentExecutor::continue_run`] can resume it.
#[derive(Clone)]
pub struct RunControl {
    pause: std::sync::Arc<std::sync::atomic::AtomicBool>,
    constraints: Option<TaskConstraintSet>,
}

impl RunControl {
    /// Creates a control with no shared constraint registry.
    pub fn new() -> Self {
        Self {
            pause: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            constraints: None,
        }
    }

    /// Shares `constraints` so updates become visible to the running executor.
    pub fn with_task_constraints(mut self, constraints: TaskConstraintSet) -> Self {
        self.constraints = Some(constraints);
        self
    }

    /// Requests a pause at the next planning boundary.
    pub fn request_pause(&self) {
        self.pause.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Clears a pause request.
    pub fn clear_pause(&self) {
        self.pause.store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether a pause is requested.
    pub fn is_pause_requested(&self) -> bool {
        self.pause.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Adds or replaces a task constraint in the shared registry.
    pub fn update_constraint(&self, constraint: TaskConstraint) -> Result<(), String> {
        self.constraints
            .as_ref()
            .ok_or_else(|| "run control has no shared task constraints".to_string())?
            .update(constraint)
    }
}

impl Default for RunControl {
    fn default() -> Self {
        Self::new()
    }
}
pub use engine::{AgentExecutor, AutoCaptureConfig};
pub use file_memory_tool::{mount, FileMemoryTool};
pub use run_checkpoint::{
    AgentRunState, FileRunCheckpointer, MemoryRunCheckpointer, RunCheckpointer,
};
