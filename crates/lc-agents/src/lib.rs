#![warn(missing_docs)]
// lc-agents/src/lib.rs
//! Agent system for building autonomous LLM applications.
//!
//! Provides core abstractions and implementations for agents.
//!
//! # Core Concepts
//!
//! - **Agent**: Responsible for planning, deciding what action to execute next.
//! - **AgentExecutor**: Responsible for execution loop (plan -> act -> observe).
//! - **Tool**: Callable tools that agents can invoke.
//!
//! # Execution Flow
//!
//! ```text
//! Input question
//!     |
//! Agent.plan() -> AgentAction or AgentFinish
//!     |
//! If Action: execute tool -> get observation
//!     |
//! Add to intermediate_steps
//!     |
//! Loop until AgentFinish returned
//! ```

pub mod adapter;
pub mod adaptive_rag;
pub mod adaptive_run;
#[doc(hidden)]
pub mod correction_policy;
/// Approval gate (§4.2): asynchronous approval gate before tool execution.
/// Implement [`ApprovalHandler`] and inject it via [`AgentExecutor::with_approval`];
/// off by default.
pub mod approval;
pub mod executor;
/// 0.37.0: tool-dispatch governance hook (F04).
pub mod governance;
/// Module alias preserving the historical `lc_agents::base` path.
pub use executor as base;
pub mod builder;
pub mod cache;
pub mod crag;
pub mod deep_research;
/// Durable runs (0.35.0): stable run ids, an append-only event journal, a run
/// tree for sub-agents, and replay/fork/diff over recorded events. Backends are
/// ports with dependency-free defaults; databases and external queues are
/// optional adapters, never default dependencies.
pub mod durable;
/// Function calling based agent module.
pub mod function_calling;
pub mod handoffs;
pub mod hooks;
/// B4 (v0.22.4): LLM-backed semantic-memory extractor turning a completed turn
/// into durable [`lc_memory::MemoryItem`]s.
pub mod memory_extractor;
pub mod metrics;
pub mod orchestrator;
/// Module alias preserving the historical `lc_agents::orchestration` path.
pub use orchestrator as orchestration;
/// Cross-process resume (§4.2 approval/budget gate): suspend-state persistence +
/// recovery. The framework writes/clears checkpoints ([`ResumeStore`]) around
/// approvals; a new process inspects via [`AgentExecutor::pending_approval`] and
/// resumes via [`AgentExecutor::resume`]. Off by default (no [`ResumeStore`] ⇒ no
/// serialization; existing behavior unchanged).
#[cfg(feature = "graph")]
pub mod graph_approval;
#[cfg(feature = "graph")]
pub mod graph_tool;
pub mod plan_execute;
pub mod policy;
pub mod react;
/// Reliable tool execution (0.34.0): stable operation ids, persisted operation
/// state, optional query/reconcile, plus in-memory and file-backed stores.
/// Opt-in per tool via [`lc_core::tools::BaseTool::reliability`].
pub mod reliable;
pub mod resume;
pub mod retry;
pub mod roles;
pub mod streaming;
mod structured;
/// Subagent support: a child agent runs in a fresh context and returns only a
/// structured summary (context isolation), unlike the shared-history
/// orchestrators.
pub mod subagent;
pub mod task;
pub mod types;

pub use adapter::{AgentEventRunnable, AgentRunnable, OrchestratorRunnable};
pub use adaptive_rag::{AdaptiveRAG, AdaptiveRAGError, AdaptiveRAGResult, RagDecision};
pub use approval::{AllowAll, ApprovalDecision, ApprovalHandler};
pub use builder::AgentBuilder;
pub use cache::{MemoryCache, ResponseCache};
pub use crag::{CRAGError, CRAGResult, CorrectiveRAGAgent};
pub use deep_research::{Citation, DeepResearchAgent, ResearchError, ResearchReport};
pub use executor::{
    estimate_step_tokens, AgentError, AgentExecutor, AgentRunState, AutoCaptureConfig, BaseAgent,
    BudgetConfig, BudgetExceeded, CompactionConfig, CompactionStrategy, CompactionTrigger,
    ExperiencePlanner, ExperienceUse, FileRunCheckpointer, MemoryRunCheckpointer, PlanExperience,
    PlanExperienceContext, RunCheckpointer, TaskConstraint, CONSTRAINT_STEP_TOOL,
    EXPERIENCE_INPUT_KEY,
};
pub use function_calling::{FunctionCallingAgent, ToolCallingMode};
pub use governance::{
    arguments_digest, canonical_json, combine_tool_governors, current_tool_governance,
    scope_tool_governance, ToolGovernanceDecision, ToolGovernanceRequest, ToolGovernor,
};
#[cfg(feature = "graph")]
pub use graph_approval::ApprovalGate;
#[cfg(feature = "graph")]
pub use graph_tool::GraphTool;
pub use handoffs::HandoffManager;
pub use hooks::{
    AgentHook, ApprovalHook, CompletionAction, CompletionContext, CompletionId, CompletionResult,
    ContentFilterHook, ErrorAction, HookError, LoggingHook, PromptInjectionHook, StreamAction,
    StreamId, TokenBudgetHook, ToolCallAction, ToolCallContext, ToolErrorContext,
    ToolResultContext,
};
pub use memory_extractor::LlmMemoryExtractor;
pub use metrics::AgentMetrics;
pub use orchestrator::{
    consensus_score, default_reasoning_modules, group_chat_envelope, lats_evaluate_envelope,
    lats_expand_envelope, parse_group_chat_decision, parse_lats_actions, parse_review_verdict,
    parse_rewoo_plan, parse_structures, parse_supervisor_decision, parse_swarm_decision,
    parse_thoughts, parse_tot_score, reflexion_actor_envelope, reflexion_eval_envelope,
    reflexion_reflect_envelope, review_envelope, rewoo_plan_envelope, rewoo_solve_envelope,
    self_discover_envelope, self_discover_solve_envelope, supervisor_envelope, swarm_envelope,
    task_adapter, tot_evaluate_envelope, tot_generate_envelope, worker_failure_content,
    DecisionPolicy, DiscoveredStructure, ExecutorOrchestrator, FanOutFanIn,
    FileGroupChatTranscriptStore, GroupChat, GroupChatConfig, GroupChatDecision, GroupChatError,
    GroupChatResult, GroupChatTranscriptStore, GroupMessage, GroupMessageKind, GroupParticipant,
    LatsAgent, LatsConfig, LatsEnvironment, LatsNode, LatsResult, LatsStep, LatsStepResult,
    MemoryGroupChatTranscriptStore, Orchestrator, ReWooAgent, ReWooConfig, ReWooError,
    ReWooObservation, ReWooPlan, ReWooResult, ReWooStep, ReWooToolExecutor, ReasoningModule,
    ReflexionAgent, ReflexionAttempt, ReflexionConfig, ReflexionResult, ReviewOrchestrator,
    ReviewVerdict, RunContext, RunGovernor, RunUsage, SelfDiscoverAgent, SelfDiscoverConfig,
    SelfDiscoverResult, SequentialPipeline, SpeakerSelector, Supervisor, SupervisorNext, Swarm,
    SwarmAgent, SwarmConfig, SwarmDecision, SwarmError, SwarmHandoff, SwarmResult, TaskAdapter,
    Termination, ThoughtState, TotConfig, TotResult, TreeOfThoughts, CONSENSUS_PASS_MARKER,
    GROUP_CHAT_FINISH, SUPERVISOR_FINISH, SWARM_HANDOFF,
};
pub use plan_execute::{PlanExecuteAgent, PlanExecuteError};
pub use policy::{ToolPolicy, ToolRisk};
pub use react::ReActAgent;
pub use resume::{FileResumeStore, MemoryResumeStore, PendingApproval, ResumeError, ResumeStore};
/// OpenAI-compatible HTTP surface (`/v1/models`, `/v1/chat/completions`).
#[cfg(feature = "openai-server")]
pub mod server;
pub use retry::RetryConfig;
pub use roles::{ModelLimits, RoleConfig, RoleConfigError, RoleModel};
#[cfg(feature = "openai-server")]
pub use server::{openai_compat_router, ChatBackend, ModelBackend};
pub use subagent::{SubagentConfig, SubagentFactory, SubagentTool};
// B8 (v0.22.4): framework-neutral SSE framing is always exported; the axum
// serving pieces come in under the `sse-server` feature.
pub use streaming::{
    agent_sse_frames, encode_sse_frame, sse_event_name, sse_event_payload, AgentEventStream,
    AgentSseRequest, AgentStreamEvent, SseFrame, SseOptions, StreamingFunctionCallingAgent,
    ToolCallState,
};
#[cfg(feature = "sse-server")]
pub use streaming::{
    agent_sse_get_handler, agent_sse_handler, agent_sse_router, agent_sse_router_with,
    serve_agent_sse, serve_agent_sse_on, AgentSseQuery, AgentSseServerConfig, AgentSseState,
    AgentStreamFactory, AgentStreamFuture, DEFAULT_SSE_HEARTBEAT,
};
pub use task::AgentTask;
pub use types::{AgentAction, AgentFinish, AgentOutput, AgentStep, ToolInput};
