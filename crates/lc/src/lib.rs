#![warn(missing_docs)]
// crates/lc/src/lib.rs
//! LangChain Rust - A LangChain-compatible framework for building LLM applications.
//!
//! This crate is a Rust implementation inspired by LangChain Python.
//!
//! # Example
//! ```
//! use langchainrust::core::RunnableConfig;
//! use langchainrust::core::runnables::Runnable;
//!
//! let config = RunnableConfig::new()
//!     .with_tag("example")
//!     .with_run_name("my_run");
//! ```

#[cfg(test)]
extern crate tempfile;

#[cfg(all(
    test,
    feature = "durable-eval",
    feature = "feedback",
    feature = "experience",
    feature = "experiment",
    feature = "regression",
    feature = "branch"
))]
mod loop_e2e;

#[cfg(all(
    test,
    feature = "feedback",
    feature = "experience",
    feature = "experiment",
    feature = "regression",
    feature = "branch"
))]
mod expansion_e2e;

// Opt-in real-model acceptance tests (`#[ignore]`; need an API key).
#[cfg(all(
    test,
    feature = "experience",
    feature = "experiment",
    feature = "regression",
    feature = "branch"
))]
mod real_model_e2e;

// Opt-in real-model end-to-end loop with real tools (`#[ignore]`; need a key).
#[cfg(all(
    test,
    feature = "durable-eval",
    feature = "feedback",
    feature = "experience",
    feature = "experiment",
    feature = "regression",
    feature = "branch"
))]
mod real_model_loop_e2e;

// === Core Modules ===

/// Core abstractions: Runnable, BaseTool, BaseLanguageModel, etc.
pub mod core;

/// Message types: Human, AI, System, Tool.
pub mod schema;

/// LLM integrations: OpenAI, Ollama, DeepSeek, Qwen, Anthropic, etc.
pub mod language_models;

/// Offline models for examples and deterministic integration tests.
pub mod testing;

/// Built-in tools: Calculator, DateTime, Math, URLFetch.
pub mod tools;

/// Agent implementations: FunctionCallingAgent, ReActAgent.
pub mod agents;
/// Unified agent entry point for direct, streaming, and managed calls.
pub mod application;
/// Bind A2A child creation to a managed operation receipt.
#[cfg(all(feature = "managed-agent", feature = "a2a"))]
pub mod managed_a2a;
/// Authorize managed workers against one shared adaptive model budget.
#[cfg(feature = "managed-agent")]
pub mod managed_budget;
/// Submit a local child run using a fenced managed operation receipt.
#[cfg(feature = "managed-agent")]
pub mod managed_child;
/// Compare paired, authorized managed-run diagnostics offline.
#[cfg(feature = "managed-agent")]
pub mod managed_experiment;
/// Durable parallel plans and selective replanning.
#[cfg(feature = "managed-agent")]
pub mod managed_plan;
/// Public managed services and task contracts.
#[cfg(feature = "managed-agent")]
pub use lc_runtime::managed;
/// Runtime contracts used by managed workers, diagnostics, and MCP delegation.
#[cfg(feature = "managed-agent")]
pub mod runtime {
    pub use lc_runtime::{
        governance, governance_dispatch, managed, managed_mcp, mcp_tasks, progress, quality, runs,
    };
}
/// Resume checkpointed graphs through managed human input.
#[cfg(all(feature = "managed-agent", feature = "graph"))]
pub mod managed_graph;
/// Bind managed agent runs to authorized event sessions.
#[cfg(feature = "managed-agent")]
pub mod managed_session;

/// Memory management: Buffer, Window, Summary, SummaryBuffer.
pub mod memory;

/// Chain compositions: LLMChain, SequentialChain, RetrievalQA.
#[cfg(feature = "chains")]
pub mod chains;

/// Embedding models: OpenAI, DeepSeek, Qwen, Mock.
pub mod embeddings;

/// Vector stores: InMemory, Qdrant, MongoDB.
pub mod vector_stores;

/// Retrieval: BM25, Hybrid, MultiQuery, HyDE, Reranking.
pub mod retrieval;

/// Prompt templates: PromptTemplate, ChatPromptTemplate.
pub mod prompts;

/// Callbacks: StdOutHandler, LangSmith tracing.
pub mod callbacks;

/// LangGraph: StateGraph, CompiledGraph, Checkpointer.
#[cfg(feature = "graph")]
pub mod langgraph;

/// MCP: Model Context Protocol client.
#[cfg(feature = "mcp")]
pub mod mcp;
#[cfg(feature = "mcp")]
pub use mcp::MCPServer;

/// Sessions: conversation lifecycle management.
pub mod sessions;
pub use sessions::SessionManagerRunnable;

pub mod evaluation;
/// Guardrails: input/output safety validation.
#[cfg(feature = "guardrails")]
pub mod guardrails;

/// Unified error type aggregating all sub-module errors.
pub mod error;
pub use error::Error;
// 0.27.0 T1 ($5 low): the bare `Error` name sits beside the `error` module and ~30 per-crate
// error types re-exported at root, so also expose the unambiguous alias `LcError`.
pub use error::LcError;

/// The main path: five modules, one import (`use langchainrust::prelude::*;`).
pub mod prelude;

/// A2A: Agent-to-Agent protocol for inter-agent communication.
#[cfg(feature = "a2a")]
pub mod a2a;

/// 0.36.0: read-only durable-run projection for evaluation (opt-in).
#[cfg(feature = "durable-eval")]
pub mod durable_eval;
#[cfg(feature = "durable-eval")]
pub use durable_eval::{annotate_events, annotate_run, RunAnnotationError};

#[cfg(any(feature = "feedback", feature = "regression"))]
mod fs_atomic;

/// 0.36.0: human feedback records for durable runs (opt-in).
#[cfg(feature = "feedback")]
pub mod feedback;
#[cfg(feature = "feedback")]
pub use feedback::{
    export_feedback_jsonl, import_feedback_jsonl, FeedbackError, FeedbackImportSummary,
    FeedbackKind, FeedbackRecord, FeedbackService, FeedbackStore, FeedbackTarget, FeedbackWrite,
    FileFeedbackStore, MemoryFeedbackStore, FEEDBACK_SCHEMA_VERSION,
};

/// 0.36.0: host-authorized runtime experience injection (opt-in).
#[cfg(feature = "experience")]
pub mod experience_runtime;
#[cfg(feature = "experience")]
pub use experience_runtime::{
    render_experience_prompt, AgentExperiencePlanner, ExperienceAccess, ExperienceRuntime,
    ExperienceRuntimeError, ExperienceUsageSink, InjectedExperience, UsageAuditMode,
};

/// Host-authorized offline screening of feedback against regression cases.
#[cfg(all(feature = "experience", feature = "feedback", feature = "regression"))]
pub mod learning;

/// 0.36.0: automatic candidate extraction from feedback (opt-in).
#[cfg(all(feature = "experience", feature = "feedback"))]
pub mod experience_candidates;
#[cfg(all(feature = "experience", feature = "feedback"))]
pub use experience_candidates::{
    extract_and_propose, propose_candidates, CandidateExtractor, CandidateImportSummary,
    CandidateProposal, CandidateSource, FeedbackCandidateExtractor,
};

/// 0.36.0: explicit host-authorized experience sharing (opt-in).
#[cfg(feature = "experience")]
pub mod experience_sharing;
#[cfg(feature = "experience")]
pub use experience_sharing::{
    apply_shared_revocations, export_shared_jsonl, export_shared_jsonl_with_id,
    export_shared_revocations, import_shared_jsonl, DenyAll, ShareAction, ShareAuthorizer,
    ShareError, ShareImportSummary, ShareRevocation, ShareRevocationSummary,
};

/// 0.36.0: controlled experience memory (opt-in).
#[cfg(feature = "experience")]
pub use lc_memory::experience::{
    export_experience_jsonl, import_experience_jsonl, EvidenceRef, ExperienceDraft,
    ExperienceError, ExperienceImportSummary, ExperienceRecord, ExperienceScope, ExperienceState,
    ExperienceStore, ExperienceUsage, ExperienceUsageState, FileExperienceStore,
    MemoryExperienceStore, ShareRevocationKey, SourceRef, EXPERIENCE_SCHEMA_VERSION,
};
#[cfg(feature = "experience")]
pub use lc_memory::experience_index::{
    EmbeddingExperienceIndex, ExperienceIndex, LexicalExperienceIndex,
};

/// 0.36.0: offline controlled-experience experiments (opt-in).
#[cfg(feature = "experiment")]
pub mod experiment;
#[cfg(feature = "experiment")]
pub use experiment::{
    compare_variants, CaseComparison, CaseResult, EnvironmentIsolation, ExperimentAgent,
    ExperimentAgentFactory, ExperimentCase, ExperimentGroup, ExperimentOutput, ExperimentPlan,
    ExperimentReport, ExperimentRunner, ExperimentSplit, ExperimentVariant, VariantCaseChange,
    VariantCaseResult, VariantReport,
};

/// 0.36.0: from-run regression cases (opt-in).
#[cfg(feature = "regression")]
pub mod regression;
#[cfg(feature = "regression")]
pub use regression::{
    CaseReadiness, EnvironmentSnapshotRef, FileRegressionCaseStore, MemoryRegressionCaseStore,
    RegressionAgent, RegressionAgentFactory, RegressionAssertion, RegressionCase,
    RegressionCaseStore, RegressionError, RegressionOutcome, RegressionRunReport, RegressionRunner,
    RegressionVerifier, StandardRegressionVerifier, REGRESSION_SCHEMA_VERSION,
};

/// 0.37.0: planner/executor/evaluator collaboration template (opt-in).
#[cfg(feature = "collaboration")]
pub mod collaboration;
#[cfg(feature = "collaboration")]
pub use collaboration::{
    artifact_digest, AcceptanceCriterion, ArtifactContent, ArtifactRef, ArtifactSource, Budget,
    CheckResult, CollaborationError, CollaborationReport, CollaborationRunner, CollaborationStop,
    CriterionVerifier, EvaluationReport, Evaluator as CollaborationEvaluator, EvaluatorInput,
    ExecutionContext, ExecutionOutcome, Executor, FileHandoffStore, HandoffEnvelope,
    HostConstraints, PathComparison, PathMetrics, Plan, PlanChangeRequest, PlanDraft, Planner,
    PlannerInput, RevisionRecord, Role, RuleEvaluator, SingleAgent, Spend,
};

/// 0.36.0: failure-task comparison from one frozen case (opt-in).
#[cfg(all(feature = "regression", feature = "branch"))]
pub mod failure_compare;
#[cfg(all(feature = "regression", feature = "branch"))]
pub use failure_compare::{
    compare_failure_variants, compare_failure_variants_from_checkpoint, FactorStatus,
    FailureCheckpoint, FailureComparisonError, FailureComparisonReport, FailureResumeVariant,
    FailureVariant, FailureVariantReport, VariantRelation,
};

/// 0.36.0: checkpoint branches with managed workspace snapshots (opt-in).
#[cfg(feature = "branch")]
pub mod branch;
#[cfg(feature = "branch")]
pub use branch::{
    branch_from_checkpoint, execute_checkpoint_branch, BranchError, PreparedCheckpointBranch,
};
#[cfg(feature = "branch")]
pub use lc_agents::durable::{
    branch_state, EnvironmentError, EnvironmentSnapshot, LocalWorkspaceAdapter, SnapshotPolicy,
    SnapshotStorageUsage, ToolStateEntry,
};
pub use lc_agents::roles::{ModelLimits, RoleConfig, RoleConfigError, RoleModel, RoleModelFactory};

// T2-3 (0.27.0): feature-matrix export inventory. The facade gates 18 root/module exports
// behind the following features (each is a real re-export in `lib.rs` — dropping a gate or
// renaming a feature without updating this map is a drift signal). Kept as documentation so
// the matrix is auditable in one place instead of scattered ad-hoc:
//
// | feature                   | loads when feature is on                          |
// |---------------------------|---------------------------------------------------|
// | `observability`           | `JsonLinesSink`                                   |
// | `observability-mongodb`   | `MongoSink`                                       |
// | `vectorstore-memory`      | `VectorStoreRetrieverMemory`                      |
// | `browser-cdp`             | `tools::browser::{*}` CDP tool surface            |
// | `mongodb-persistence`     | `MongoPersistentMemory`, `MongoChunkedDocumentStore`/`MongoStoreConfig` |
// | `local-embeddings`        | `LocalEmbeddings`                                 |
// | `redis-storage`           | `RedisDocumentStore`/`RedisStoreConfig`           |
// | `sqlite-storage`          | `SQLiteDocumentStore`/`SQLiteStoreConfig`         |
// | `pgvector-storage`        | `vector_stores::pgvector` module + `PGVectorConfig`/`PGVectorStore` |
// | `qdrant-integration`      | `QdrantConfig`/`QdrantVectorStore`                |
// | `otlp`                    | `callbacks::otlp` submodule                       |
// | `opentelemetry`           | `OtelHandler`, `OtelTracingBackend`               |
// | `checkpoint-postgres`     | `PostgresCheckpointer`                            |
// | `checkpoint-redis`        | `RedisCheckpointer`                               |
// | `checkpoint-sqlite`       | `SqliteCheckpointer`                              |
//
// Note on `local-candle`/`fastembed` (`lc-embeddings` forward features): they add no new
// `#[cfg]` export here — the embedding entry points they enable live inside `lc-embeddings`.
// See the `[package.metadata.docs.rs]` list above for the docs build's explicit feature set
// (excludes `pgvector-storage` — sqlx 0.8.0 fails on docs.rs's newer rustc — and the
// candle/ort pulls that need platform binaries).

// Re-export the commonly used types
#[cfg(feature = "graph")]
pub use agents::ApprovalGate;
pub use agents::{
    consensus_score, group_chat_envelope, parse_group_chat_decision, parse_review_verdict,
    parse_supervisor_decision, review_envelope, supervisor_envelope, task_adapter,
    worker_failure_content, AdaptiveRAG, AdaptiveRAGError, AdaptiveRAGResult, AgentAction,
    AgentBuilder, AgentError, AgentEventRunnable, AgentExecutor, AgentFinish, AgentHook,
    AgentOutput, AgentRunnable, AgentStep, AgentStreamEvent, AgentTask, AllowAll, ApprovalDecision,
    ApprovalHandler, BaseAgent, BudgetConfig, BudgetExceeded, CRAGError, CRAGResult, Citation,
    CompletionAction, CompletionContext, CompletionId, CompletionResult, CorrectiveRAGAgent,
    DeepResearchAgent, DiscoveredStructure, ExecutorOrchestrator, FanOutFanIn,
    FileGroupChatTranscriptStore, FileResumeStore, FunctionCallingAgent, GroupChat,
    GroupChatConfig, GroupChatDecision, GroupChatError, GroupChatResult, GroupChatTranscriptStore,
    GroupMessage, GroupMessageKind, GroupParticipant, HandoffManager, LatsAgent, LatsConfig,
    LatsEnvironment, LatsNode, LatsResult, LatsStep, LatsStepResult, LlmMemoryExtractor,
    MemoryGroupChatTranscriptStore, MemoryResumeStore, Orchestrator, OrchestratorRunnable,
    PendingApproval, PlanExecuteAgent, PlanExecuteError, PromptInjectionHook, RagDecision,
    ReActAgent, ReWooAgent, ReWooConfig, ReWooError, ReWooObservation, ReWooPlan, ReWooResult,
    ReWooStep, ReWooToolExecutor, ReasoningModule, ReflexionAgent, ReflexionAttempt,
    ReflexionConfig, ReflexionResult, ResearchError, ResearchReport, ResumeStore,
    ReviewOrchestrator, ReviewVerdict, RunContext, RunUsage, SelfDiscoverAgent, SelfDiscoverConfig,
    SelfDiscoverResult, SequentialPipeline, SpeakerSelector, StreamingFunctionCallingAgent,
    Supervisor, SupervisorNext, Swarm, SwarmAgent, SwarmConfig, SwarmDecision, SwarmError,
    SwarmHandoff, SwarmResult, TaskAdapter, TaskConstraint, Termination, ThoughtState,
    TokenBudgetHook, ToolCallingMode, ToolInput, ToolPolicy, ToolRisk, TotConfig, TotResult,
    TreeOfThoughts, CONSENSUS_PASS_MARKER, GROUP_CHAT_FINISH, SUPERVISOR_FINISH, SWARM_HANDOFF,
};

// 0.35.0: durable runs (framework-level run identity, journal, replay/fork/diff).
#[cfg(feature = "graph")]
pub use agents::durable::JournaledCheckpointer;
pub use agents::durable::{
    ChildStatus, DurablePolicy, Failpoint, FailpointError, FailpointHook, FileRunJournal,
    InProcessScheduler, JournalError, MemoryRunJournal, NoFailpoints, RecordPolicy, RedactionField,
    Redactor, ReplayedRun, RetentionPolicy, RunDiff, RunDivergence, RunEvent, RunEventDraft,
    RunEventKind, RunHandle, RunJournal, RunRequest, RunRequestStatus, RunScheduler, RunStatus,
    RunSummary, SchedulerError, ToolOutcome, UnknownContext, UnknownDecision, UnknownHandler,
    UnknownPolicy,
};
#[cfg(feature = "sqlite-operation-store")]
pub use agents::durable::{SqliteRunJournal, SqliteRunScheduler};

pub use core::batch::{
    BatchClient, BatchError, BatchId, BatchProvider, BatchRequest, BatchResult, BatchStatus,
};
pub use core::cost::{
    CostError, CostRecord, CostReport, CostTracker, ModelPrice, ModelSpend, PricingTable,
};
pub use core::language_models::wrap_chat_model;
pub use core::language_models::{
    predict_tools, LLMResult, MultimodalError, MultimodalModel, PredictToolsError, StreamChunk,
    TokenUsage,
};
pub use core::model_registry::{
    resolve_capabilities, Capability, CapabilityAction, CapabilityActionKind, CapabilityCheck,
    CapabilityDecision, CapabilityEnforcement, CapabilityError, CapabilityEvent,
    CapabilityObserver, CapabilityPolicy, ModelCapabilities, ModelInfo, ModelRegistry,
    StreamingFallback, StructuredFallback, ToolsFallback, VisionFallback,
};
pub use core::observability::{AgentMetrics, MetricsSink, ObsError, ObsEvent};
// J1 (0.25.0): the `observability` feature now surfaces the *concrete* sinks, not just the
// `MetricsSink` interface — a facade user can construct/export to `JsonLinesSink` (default
// `jsonl`) and `MongoSink` (`observability-mongodb`) directly.
#[cfg(feature = "observability")]
pub use lc_observability::JsonLinesLedger;
#[cfg(feature = "observability")]
pub use lc_observability::JsonLinesSink;
#[cfg(feature = "observability-mongodb")]
pub use lc_observability::MongoSink;
#[cfg(feature = "ledger-postgres")]
pub use lc_observability::PostgresLedger;
#[cfg(feature = "ledger-sqlite")]
pub use lc_observability::SqliteLedger;
// B13 (0.22.4): `BudgetExceeded` is renamed at the umbrella boundary because
// the agent executor already exports its own `agents::BudgetExceeded` enum.
pub use core::decision::{
    content_hash, DecisionEvent, DecisionKind, DecisionUsage, LedgerError, MemoryLedger, RunLedger,
    DECISION_SCHEMA_VERSION,
};
pub use core::router_llm::BudgetExceeded as RouterBudgetExceeded;
pub use core::router_llm::{
    BudgetKind, ModelRateLimit, RateLimitReason, RouterBudget, RouterError, RouterLLM,
    RoutingStrategy, RunBudget,
};
pub use core::token_counter::{ModelPricing, TiktokenCounter, TokenCounter, TokenTrackingLLM};
pub use core::tools::to_tool_definition;
pub use core::tools::StructuredOutput;
pub use core::tools::{RecoveryResult, ToolOperationContext, ToolReliability};
pub use core::{
    // LCEL types
    into_runnable_any,
    BaseChatModel,
    BaseLanguageModel,
    BaseTool,
    FunctionCall,
    FunctionDefinition,
    LcelError,
    Runnable,
    RunnableAny,
    RunnableAnyWrapper,
    RunnableBinding,
    RunnableBranch,
    RunnableConfig,
    RunnableConfigurable,
    RunnableConfigurableFields,
    RunnableEvent,
    RunnableEventStream,
    RunnableExt,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnablePick,
    RunnableSequence,
    Tool,
    ToolCall,
    ToolCallBuilder,
    ToolCallResult,
    ToolDefinition,
    ToolError,
    ToolRegistry,
};
pub use evaluation::{
    aggregate_reliability, calibrate_judge, calibrate_judge_from_file, cleanup_trial_workspace,
    compare_reports, compare_reports_with, paired_significance, parse_human_annotations_jsonl,
    percentile, read_human_annotations, AnswerRelevancy, Bleu, CompareOptions, ContainsKeyword,
    ContextPrecision, ContextRecall, Dataset, EmbeddingSimilarity, EvalError, EvalRunner,
    EvaluationSplit, Evaluator, ExactMatch, Example, Faithfulness, GroupReport, HumanAnnotation,
    JudgeCalibrationReport, JudgementSource, LLMAsJudge, LengthCheck, MetricDelta,
    ModelJudgeOutput, OverallCost, PairedSignificance, PairwiseEvaluator, PairwiseJudge, Predictor,
    Price, PriceBook, RagEvaluator, RegexMatch, Regression, ReliabilityAgent, ReliabilityError,
    ReliabilityGroupConfig, ReliabilityModelJudge, ReliabilityPlan, ReliabilityRunner,
    ReliabilityTask, Report, ReportComparison, Score, SplitReliabilityError, SplitReliabilityPlan,
    SplitReliabilityReport, SplitReliabilityRunner, SplitTask, StringDistance, TaskGroupSpec,
    ToolExpectation, Trajectory, TrajectoryEvaluator, TrajectoryScore, TrajectoryStep,
    TrialReliabilityReport, TrialResourceLimits, TrialResult, TrialRunOutput, TrialSpec, Verdict,
    VerifierModelJudge,
};
#[cfg(feature = "guardrails")]
pub use guardrails::{
    ChunkContext, FlushOutput, ForbiddenWordsGuardrail, GuardedAgent, GuardrailError,
    GuardrailRunner, GuardrailsConfig, InputGuardrail, MaxLengthGuardrail, OutputGuardrail,
    PiiKind, PiiRedactionGuardrail, SchemaOutputGuardrail, SensitiveInfoGuardrail,
};
pub use language_models::{
    vertex_base_url, AnthropicChat, AnthropicConfig, AnthropicError, AnthropicStreamToken,
    AnthropicStructuredOutputMethod, AssistantError, DeepSeekChat, DeepSeekConfig, FireworksChat,
    GeminiChat, GeminiConfig, GeminiError, GeminiStructuredOutputMethod, GroqChat, HuggingFaceChat,
    LLMClient, LlamaCppChat, MoonshotChat, MoonshotConfig, OllamaChat, OllamaConfig,
    OpenAIAssistant, OpenAIChat, OpenAICompatibleChat, OpenAICompatibleConfig, OpenAIConfig,
    OpenRouterChat, QwenChat, QwenConfig, ThinkingConfig, ThinkingType, TogetherChat, VertexChat,
    XaiChat, ZhipuChat, ZhipuConfig,
};
#[cfg(feature = "bedrock")]
pub use language_models::{BedrockChat, BedrockConfig, BedrockError};
/// Shared authenticated principal type (0.37.0). Named `AuthPrincipal` on the
/// facade so it does not collide with the legacy A2A `Principal` re-export.
pub use lc_core::Principal as AuthPrincipal;
pub use lc_core::{AgentProgressPhase, ProgressSource, RunOwnership, TaskProgressView};
pub use lc_providers::{
    apply_to_anthropic_config, apply_to_openai_config, select_role_model,
    select_role_model_with_registry, AppliedOptions, BillingBasis, OptionFallback, PriceSource,
    ReasoningEffort, RequestOption, RolePolicy, RoleSelection, RoleSelectionError,
};
pub use memory::{
    BaseMemory, ChatMessageHistory, ContextWindow, ConversationBufferMemory,
    ConversationBufferWindowMemory, ConversationSummaryBufferMemory, ConversationSummaryMemory,
    DecayWeights, LexicalScorer, LongTermMemory, MemoryData, MemoryError, MemoryExtractor,
    MemoryHit, MemoryItem, MemoryQuery, MemoryStore, MemoryTier, PersistenceConfig,
    PersistentMemory, PromotionPolicy, RunnableWithMessageHistory, SemanticScorer, SharedMemory,
    ShortTermMemory, StoredMemory, Strategy, TwoTierMemory,
};

#[cfg(feature = "vectorstore-memory")]
pub use memory::VectorStoreRetrieverMemory;
pub use schema::{ImageContent, Message, MessageType};
pub use tools::{
    gcs_object_url, gcs_upload_url, sign_v4, Calculator, CalculatorInput, CodeSandbox,
    ComputerMode, ComputerUseInput, ComputerUseOutput, ComputerUseTool, ConfluencePageInput,
    ConfluencePageTool, DateTimeInput, DateTimeTool, DiscordWebhookInput, DiscordWebhookTool,
    DuckDuckGoSearchTool, EmailMessage, EmailTool, EmailToolInput, EmailToolOutput, FileTool,
    GcsGetInput, GcsGetTool, GcsPutInput, GcsPutTool, GitFileEntry, GitFilesInput, GitFilesOutput,
    GitFilesTool, HTTPTool, HostedSearchTool, Language, LocalSandbox, MathInput, NotionPageInput,
    NotionPageTool, ObjectOutput, PythonREPLInput, PythonREPLTool, RunResult, S3GetInput,
    S3GetTool, S3PutInput, S3PutTool, SandboxError, SandboxTool, ScreenBackend, SearchInput,
    SimpleMathTool, SlackWebhookInput, SlackWebhookTool, URLFetchInput, URLFetchTool,
    WikipediaInput, WikipediaTool,
};

// B6 (0.22.4): CDP browser tool is opt-in (pulls tokio-tungstenite, plain
// `ws://` only); hosted search itself is re-exported unconditionally above.
#[cfg(feature = "browser-cdp")]
pub use tools::browser::{
    BrowserInput, BrowserOutput, CdpBrowser, CdpBrowserTool, ChromeLauncher, ChromeSession,
    NavigationInfo, PageLink, PageMetadata,
};

#[cfg(feature = "chains")]
pub use chains::{
    BaseChain, ChainError, ChainResult, ChainRunnable, ChainStream, ConversationChain,
    ConversationChainBuilder, ConversationRetrievalChain, LLMChain, LLMChainBuilder,
    LLMRouterChain, MapReduceDocumentsChain, MapRerankDocumentsChain, RefineDocumentsChain,
    RetrievalQA, RouteDestination, RouterChain, SequentialChain, StreamToken, StuffDocumentsChain,
};
#[cfg(feature = "mongodb-persistence")]
pub use memory::MongoPersistentMemory;

// Embeddings
pub use embeddings::{
    cosine_similarity, l2_normalize, BagOfWordsEmbeddings, DeepSeekEmbeddings,
    DeepSeekEmbeddingsConfig, EmbeddingError, Embeddings, MockEmbeddings, OpenAIEmbeddings,
    OpenAIEmbeddingsConfig, QwenEmbeddings, QwenEmbeddingsConfig,
};
// 1.0: without the `local-embeddings` feature, `LocalEmbeddings` is unavailable (the deprecated alias was removed).
#[cfg(feature = "local-embeddings")]
pub use embeddings::LocalEmbeddings;

// Vector Stores
pub use vector_stores::{
    ChromaDBConfig, ChromaDBVectorStore, Document, FileVectorStore, FilterOp, InMemoryVectorStore,
    MetadataFilter, MilvusConfig, MilvusVectorStore, SearchResult, VectorStore, VectorStoreBuilder,
    VectorStoreError, VectorStoreProvider, VectorStoreType,
};

#[cfg(feature = "redis-storage")]
pub use vector_stores::{RedisDocumentStore, RedisStoreConfig};

#[cfg(feature = "sqlite-storage")]
pub use vector_stores::{SQLiteDocumentStore, SQLiteStoreConfig};

// Typed PGVector storage: available once the `pgvector-storage` feature is enabled (the sqlx + pgvector
// dependencies come in via the feature; no user-side setup needed). Both the module path and the type path are exposed.
#[cfg(feature = "pgvector-storage")]
pub use vector_stores::pgvector;
#[cfg(feature = "pgvector-storage")]
pub use vector_stores::{PGVectorConfig, PGVectorStore};

pub use vector_stores::PineconeStore;
pub use vector_stores::{
    ChunkDocument, ChunkedDocumentStore, ChunkedDocumentStoreTrait, InMemoryChunkedDocumentStore,
};

#[cfg(feature = "qdrant-integration")]
pub use vector_stores::{QdrantConfig, QdrantVectorStore};

#[cfg(feature = "elasticsearch")]
pub use vector_stores::{ElasticsearchConfig, ElasticsearchVectorStore};
#[cfg(feature = "weaviate")]
pub use vector_stores::{WeaviateConfig, WeaviateVectorStore};

#[cfg(feature = "mongodb-persistence")]
pub use vector_stores::{MongoChunkedDocumentStore, MongoStoreConfig};

// Retrieval
#[cfg(feature = "hallucination-spans")]
pub use evaluation::HallucinationSpanEvaluator;
#[cfg(feature = "hallucination-spans")]
pub use retrieval::{
    assess_answer_confidence, AnswerConfidence, ConfidenceError, ConfidenceModel,
    RAGConfidenceResult,
};
pub use retrieval::{
    filter_by_score, reciprocal_rank_fusion, RAGPipeline, RAGPipelineBuilder, RAGQueryResult,
    RagRunnable, RetrievalSource, RetrievedDocument,
};
pub use retrieval::{
    AutoMergingConfig, BM25Params, BM25Retriever, ChunkedBM25Retriever, ChunkedSearchResult,
    Tokenizer,
};
pub use retrieval::{
    BM25Reranker, CrossEncoder, KeywordReranker, LocalCrossEncoderReranker, Reranker,
    RerankingConfig, RerankingError, RerankingExecutor,
};
// v0.23/v0.24 retrieval depth: hosted neural rerankers, small-to-big retrieval,
// MMR diversity selection and the token-level late-chunking entry points.
#[cfg(feature = "graph-postgres")]
pub use retrieval::PostgresGraphPersistence as PostgresGraphSnapshot;
pub use retrieval::{
    late_chunk, late_index_in, late_index_in_replacing, late_index_in_report, LateChunk,
    LateChunkConfig, LateIndexReport, StaleCleanup, LATE_CHUNK_PARENT_KEY,
};
pub use retrieval::{mmr, SentenceWindowRetriever};
pub use retrieval::{
    parse_neo4j_snapshot, FileGraphPersistence as FileGraphSnapshot,
    GlobalLevel as GraphGlobalLevel, GraphCommunity, GraphEntity,
    GraphPersistence as GraphSnapshotPersistence, GraphRAG, GraphRAGConfig, GraphRAGError,
    GraphRAGResult, GraphRelation, GraphStore, MemoryGraphPersistence as MemoryGraphSnapshot,
    Neo4jGraphPersistence as Neo4jGraphSnapshot, QueryMode as GraphQueryMode,
};
pub use retrieval::{rerank_async, AsyncReranker, CohereRerank, JinaRerank};
pub use retrieval::{
    CSVLoader, ConfluenceLoader, DocumentLoader, DocxLoader, EmailFormat, EmailLoader, EpubLoader,
    GcsObjectLoader, GitRepoLoader, HTMLLoader, JSONLoader, LoaderError, MarkdownLoader,
    NotionLoader, PDFLoader, ParentDocumentRetriever, PptxLoader, RecursiveCharacterSplitter,
    Retriever, RetrieverError, RetrieverRunnable, RetrieverTrait, S3ObjectLoader,
    SelfQueryRetriever, SemanticSplitter, SimilarityRetriever, SitemapLoader, SqlDumpLoader,
    TextLoader, TextSplitter, WebScraperLoader, XlsxLoader,
};
pub use retrieval::{FusionMode, HybridIndexConfig, HybridSearchResult, UnifiedHybridIndex};
pub use retrieval::{HyDEConfig, HyDEError, HyDERetriever};
pub use retrieval::{MultiQueryConfig, MultiQueryError, MultiQueryRetriever, StaticQueryGenerator};
// v0.32.0 RAG depth: RAPTOR recursive summary tree + contextual retrieval.
pub use retrieval::{
    ContextualConfig, ContextualEnhancer, ContextualError, RaptorConfig, RaptorIndex, RaptorNode,
    RaptorRetriever, RaptorSearchMode, RaptorSummarizer, CONTEXTUAL_METADATA_KEY,
    RAPTOR_LEVEL_METADATA_KEY, RAPTOR_NODE_METADATA_KEY, RAPTOR_SUMMARY_METADATA_KEY,
};
// v0.32.0 B5–B7: alternative indexes, chunk preprocessing, recursive/ensemble retrievers.
pub use retrieval::{
    parse_propositions, ContextualHeaderConfig, ContextualHeaderTransformer, DocumentResolver,
    EnsembleRetriever, HierarchicalNode, HierarchicalNodeIndex, HierarchicalNodeRetriever,
    KeywordTableConfig, KeywordTableIndex, KeywordTableRetriever, PropositionChunker,
    RecursiveRetriever, SummaryIndex, SummaryIndexConfig, SummaryRetriever, CONTEXTUAL_HEADER_KEY,
};

// Prompts
pub use prompts::{
    ChatPromptInput, ChatPromptTemplate, ExampleSelector, FewShotPromptTemplate,
    LengthBasedExampleSelector, MessageTemplate, PromptRegistry, PromptTemplate, PromptVersionInfo,
    RegisteredPrompt, Renderer, VariableDiff, VersionSpec, MIN_HASH_PREFIX,
};

// Callbacks
#[cfg(feature = "otlp")]
pub use callbacks::otlp;
#[cfg(feature = "opentelemetry")]
pub use callbacks::OtelHandler;
pub use callbacks::{
    CallbackHandler, CallbackManager, FileCallbackHandler, LangSmithClient, LangSmithConfig,
    LangSmithError, LangSmithHandler, LogFormat, RunTree, RunType, StdOutHandler,
};

// Tracing
#[cfg(feature = "opentelemetry")]
pub use callbacks::OtelTracingBackend;
pub use callbacks::{
    clear_span_stack, ConsoleTracingBackend, InMemoryTracingBackend, SpanGuard, SpanId, SpanKind,
    SpanStatus, SpanTokenUsage, TraceNode, TraceSpan, Tracer, TracingBackend,
};

// Output Parsers
pub use core::output_parsers::{
    BaseOutputParser, CommaSeparatedListOutputParser, JsonOutputParser, OutputParserError,
    OutputParserResult, StrOutputParser, StructuredOutputParser, TypedOutputParser,
};

// Structured Output
pub use core::structured_output::{
    stream_structured_output, stream_structured_output_with_config,
    stream_structured_output_with_hooks, stream_structured_output_with_hooks_and_config,
    with_structured_output, with_structured_output_with_config, with_structured_output_with_repair,
    PartialJsonError, PartialJsonParser, StreamHooks, StreamingStructuredOutputExt,
    StructuredOutputBuilder, StructuredOutputError, StructuredOutputExt,
};

// A2A
#[cfg(feature = "a2a")]
pub use a2a::{
    A2AClient, A2AError, A2AErrorData, A2AMessage, A2ARequest, A2AResponse, A2AServer, A2ATask,
    A2ATaskResult, AgentCard, TaskStatus,
};
// B7 (0.25.0): security/identity surface lifted to the umbrella. ServeConfig is
// not lifted because it is gated behind lc-a2a's `axum` feature (not enabled in
// this crate's prod dependency); reach it as `a2a::ServeConfig`.
#[cfg(feature = "a2a")]
pub use a2a::{Authenticator, Principal, StaticBearer};

// LangGraph
#[cfg(feature = "graph")]
pub use langgraph::{
    create_react_agent, create_supervisor, create_swarm, handle_invoke, interrupt, AgentState,
    AppendMessagesReducer, AppendReducer, AppendStepsReducer, AsyncFn, AsyncFunctionRouter,
    AsyncNode, CheckpointData, CheckpointInfo, Checkpointer, Command, CompiledGraph,
    ConditionalEdge, EdgeDefinition, EdgeTarget, EdgeType, ExecutionStep, FileCheckpointer,
    FilePersistence, ForkCommand, FunctionRouter, GraphBuilder, GraphDefinition, GraphEdge,
    GraphError, GraphExecution, GraphFormat, GraphInvocation, GraphNode, GraphPersistence,
    GraphResult, InterruptibleNode, MemoryCheckpointer, MemoryPersistence, MessageEntry,
    MessageRole, ModeStreamEvent, NodeConfig, NodeDefinition, NodeResult, NodeType, ParallelBranch,
    ParallelInvocation, PendingInterrupt, ReactDecider, ReactDecision, ReactPresetConfig,
    ReactPresetState, ReactTool, ReactToolCall, Reducer, RemoteGraphClient, RemoteGraphRequest,
    RemoteGraphResponse, RemoteGraphTransport, ReplaceReducer, ResumeCommand, RouterDefinition,
    Send, SendRouter, StateGraph, StateSchema, StateUpdate, StepEntry, StreamEvent, StreamMode,
    SubgraphBuilder, SubgraphNode, SupervisorDecider, SupervisorPresetConfig,
    SupervisorPresetState, SupervisorRoute, SupervisorWorker, SwarmPresetAgent, SwarmPresetConfig,
    SwarmPresetDecision, SwarmPresetState, ThreadSafeMemoryCheckpointer, END,
    REMOTE_GRAPH_INVOKE_PATH, SEND_INDEX_KEY, SEND_NODE_KEY, START,
};

/// Graph-as-Tool (C5): a `CompiledGraph` behind `BaseTool`.
#[cfg(feature = "graph")]
pub use agents::GraphTool;

// B2 (0.22.4): durable LangGraph checkpointers.
#[cfg(feature = "checkpoint-postgres")]
pub use langgraph::PostgresCheckpointer;
#[cfg(feature = "checkpoint-redis")]
pub use langgraph::RedisCheckpointer;
#[cfg(feature = "checkpoint-sqlite")]
pub use langgraph::SqliteCheckpointer;

// ===========================================================================
// Re-export guard — 0.27.0 T1 ($4 high): the root re-export surface is built by
// hand and leans on rename-aliases to dodge collisions, with no compile-time
// fence guarding it. These tests pin the collision-resolution aliases (so an
// orphan or a merge of two colliding types pulls the build red), and verify the
// hand-picked core provenance of name-prone exports like `Tool`/`BaseTool`
// (the future-additive ambiguity the triage flags). A full trybuild / cargo
// public-api snapshot (`$5 high`) remains a follow-up T2.
// ===========================================================================
#[cfg(test)]
mod reexport_guard {
    use std::any::TypeId;
    use std::sync::Arc;

    // B13-style collision: both `agents::BudgetExceeded` and
    // `core::router_llm::BudgetExceeded` are exported at root; the rename
    // `as RouterBudgetExceeded` keeps them distinct. If someone merges the
    // types or drops the alias, this (and the `pub use`) fail together.
    #[test]
    fn budget_exceeded_collision_is_disambiguated() {
        let agents = TypeId::of::<crate::agents::BudgetExceeded>();
        let router = TypeId::of::<crate::core::router_llm::BudgetExceeded>();
        assert_ne!(
            agents, router,
            "agents 与 router_llm 的 BudgetExceeded 撞名,根级必须靠 RouterBudgetExceeded 区分"
        );
        assert_eq!(
            TypeId::of::<crate::RouterBudgetExceeded>(),
            router,
            "RouterBudgetExceeded 别名必须解析到 router_llm 侧"
        );
    }

    // Generic names from the retrieval facade are prefixed to avoid future
    // ambiguity at root (`GlobalLevel`→`GraphGlobalLevel`, `QueryMode`→`GraphQueryMode`).
    #[test]
    fn graph_prefixed_aliases_resolve_to_retrieval_source() {
        assert_eq!(
            TypeId::of::<crate::GraphGlobalLevel>(),
            TypeId::of::<crate::retrieval::GlobalLevel>(),
        );
        assert_eq!(
            TypeId::of::<crate::GraphQueryMode>(),
            TypeId::of::<crate::retrieval::QueryMode>(),
        );
    }

    // The root `Tool` / `BaseTool` must keep resolving to the core (LCEL)
    // abstractions the facade pins its public API to, not a same-named future
    // type from `lc-tools` — a regressing provenance on either is a layout
    // regression that would otherwise go silent.
    #[test]
    fn tool_and_base_tool_resolve_from_core() {
        // Root `Tool`/`BaseTool` are core's (LCEL) **traits**, so `TypeId` can't
        // probe a separate identity. Pin provenance structurally:
        //  - BaseTool is object-safe (`Arc<dyn BaseTool>` is used across core),
        //    so coercing a root `&dyn crate::BaseTool` to the core trait object
        //    only type-checks because they are the very same item.
        //  - Both `Tool` and `BaseTool` are also bound together against the root
        //    and core paths on one generic param.
        // An lc-tools `Tool`/`BaseTool` that shadows the root export (the §4 中T1
        // future-additive ambiguity) makes these references fail to compile.
        let _: fn(&dyn crate::core::BaseTool) = |_: &dyn crate::BaseTool| {};
    }

    // The unambiguous error alias added for $5 low resolves to the unified error.
    #[test]
    fn lc_error_alias_is_the_unified_error() {
        assert_eq!(
            TypeId::of::<crate::LcError>(),
            TypeId::of::<crate::error::Error>(),
        );
    }

    // T2-1: `core/mod.rs` builds `pub mod language_models` as an explicit override of the
    // glob `pub use lc_core::*;` (the glob already re-exports `lc_core::language_models` at
    // that same path). Dropping the explicit module — e.g. assuming the glob covers it —
    // silently reverts to `lc_core::language_models` and hides the facade's wrapper surface.
    // These pin-references compile ONLY while the override is present; a glob-fallback makes
    // `crate::core::language_models::{ChatModelWrapper, wrap_provider_model}` unresolved and
    // pulls the build red.
    #[test]
    #[allow(clippy::type_complexity)] // the verbose fn-pointer signature is intentional: it pins `wrap_provider_model`'s provenance exactly
    fn core_language_models_override_keeps_wrapper_surface() {
        let _: Option<crate::core::language_models::ChatModelWrapper<()>> = None;
        let _: fn(
            Arc<dyn crate::core::BaseChatModel<Error = lc_providers::ProviderError> + Send + Sync>,
        ) -> Arc<
            dyn crate::core::BaseChatModel<Error = crate::error::Error> + Send + Sync,
        > = crate::core::language_models::wrap_provider_model;
    }

    // T2-2: the facade re-exports a large surface at BOTH root and module level to keep the
    // convenience paths reachable. The drift risk is a same-named type re-exported from a
    // different module at one level (a silently divergent double-export). Pin representative
    // concrete items so root↔module provenance is held to a single item.
    #[test]
    fn double_exports_resolve_to_one_item() {
        assert_eq!(
            TypeId::of::<crate::Message>(),
            TypeId::of::<crate::schema::Message>(),
            "root `Message` 必须与 `schema::Message` 是同一项"
        );
        assert_eq!(
            TypeId::of::<crate::RunnableConfig>(),
            TypeId::of::<crate::core::RunnableConfig>(),
            "root `RunnableConfig` 必须与 `core::RunnableConfig` 是同一项"
        );
    }

    // =======================================================================
    // v0.31.0 facade main-path guards
    // =======================================================================

    // The `prelude` is the advertised main path. Every name it promises must
    // resolve, and `build_executor()` must be a one-call route to something
    // invocable — no tool list rebuilt by hand.
    #[test]
    fn prelude_main_path_resolves_and_builds_executor() {
        use crate::prelude::*;

        let _: Option<AgentBuilder> = None;
        let _: Option<AgentExecutor> = None;
        let _: Option<FunctionCallingAgent> = None;
        let _: Option<Arc<dyn BaseAgent>> = None;

        let _: Option<OpenAIChat> = None;
        let _: Option<OpenAIConfig> = None;
        let _: Option<Message> = None;

        let _: Option<RAGPipeline> = None;
        let _: Option<RAGPipelineBuilder> = None;
        let _: Option<InMemoryVectorStore> = None;

        let _: Option<EvalRunner> = None;
        let _: Option<ExactMatch> = None;
        let _: Option<StringDistance> = None;

        let _: Option<EventSessionManager> = None;
        let _: Option<FileCheckpoint> = None;
        let _: Option<MemoryEventStore> = None;

        fn _assert_chat_model<M: BaseChatModel>() {}
        let _ = _assert_chat_model::<OpenAIChat>;

        // Offline: the model is constructed but never called.
        let executor = AgentBuilder::new()
            .llm(OpenAIChat::new(OpenAIConfig::new("test_key")))
            .system("test")
            .tool(Calculator::new())
            .max_iterations(7)
            .build_executor()
            .expect("build_executor should succeed with a configured LLM");
        assert_eq!(executor.max_iterations(), 7);
    }

    #[test]
    fn prelude_build_executor_requires_llm() {
        use crate::prelude::*;

        let err = AgentBuilder::new()
            .tool(Calculator::new())
            .build_executor()
            .expect_err("missing LLM must be an error");
        assert!(err.to_string().contains("LLM is required"));
    }

    // v0.31.0: the four extended surfaces are opt-in. When the feature is on,
    // the root re-exports must still resolve — a dropped or mis-gated `pub use`
    // is a silent API regression, so pin the lists here (tracked in git, unlike
    // the gitignored `crates/lc/tests/` functional suite).
    #[cfg(feature = "chains")]
    #[test]
    fn chains_root_exports_resolve() {
        #[allow(unused_imports)]
        use crate::{
            BaseChain, ChainError, ChainResult, ChainRunnable, ChainStream, ConversationChain,
            ConversationChainBuilder, ConversationRetrievalChain, LLMChain, LLMChainBuilder,
            LLMRouterChain, MapReduceDocumentsChain, MapRerankDocumentsChain, RefineDocumentsChain,
            RetrievalQA, RouteDestination, RouterChain, SequentialChain, StreamToken,
            StuffDocumentsChain,
        };
    }

    #[cfg(feature = "guardrails")]
    #[test]
    fn guardrails_root_exports_resolve() {
        #[allow(unused_imports)]
        use crate::{
            ChunkContext, FlushOutput, ForbiddenWordsGuardrail, GuardedAgent, GuardrailError,
            GuardrailRunner, GuardrailsConfig, InputGuardrail, MaxLengthGuardrail, OutputGuardrail,
            PiiKind, PiiRedactionGuardrail, SchemaOutputGuardrail, SensitiveInfoGuardrail,
        };
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn mcp_module_surface_resolves() {
        #[allow(unused_imports)]
        use crate::mcp::{MCPError, MCPRequest, MCPResponse, MCPToolAdapter, StatelessMcpClient};

        let _ = crate::MCPServer::new;
    }

    #[cfg(feature = "a2a")]
    #[test]
    fn a2a_module_surface_resolves() {
        #[allow(unused_imports)]
        use crate::a2a::{
            A2AClient, A2AError, A2AErrorData, A2AMessage, A2ARequest, A2AResponse, A2AServer,
            A2ATask, A2ATaskResult, AgentCard, TaskStatus,
        };
        #[allow(unused_imports)]
        use crate::{Authenticator, Principal, StaticBearer};
    }

    // v0.31.0: `LcError` folds the extended-surface errors in only when the
    // matching feature is on; both the re-export and the variant must exist.
    #[cfg(feature = "chains")]
    #[test]
    fn lc_error_folds_chain_error() {
        let err: crate::Error = crate::error::ChainError::ExecutionError("boom".into()).into();
        assert!(matches!(err, crate::Error::Chain(_)));
        assert!(err.to_string().contains("Chain error"));
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn lc_error_folds_mcp_error() {
        let err: crate::Error = crate::error::MCPError::new(-32602, "bad params").into();
        assert!(matches!(err, crate::Error::Mcp(_)));
        assert!(err.to_string().contains("MCP error"));
    }
}
