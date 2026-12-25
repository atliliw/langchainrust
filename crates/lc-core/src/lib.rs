#![warn(missing_docs)]
// lc-core/src/lib.rs
//! Core abstractions for LangChainRust.
//!
//! This crate provides the foundational traits and types:
//! - `Runnable`: Base execution interface
//! - `BaseLanguageModel`: LLM abstraction
//! - `BaseChatModel`: Chat model interface
//! - `BaseTool`, `Tool`: Tool abstraction
//! - `RunnableConfig`: Execution configuration with callbacks
//! - Output parsers, structured output, caching, token counting, batch API

pub mod batch;
pub mod cache;
pub mod cost;
pub mod crypto;
pub mod http;
/// Shared authenticated principal and run ownership (0.37.0).
pub mod identity;
pub mod json_parse;
pub mod judge;
pub mod language_models;
pub mod math;
pub mod model_registry;
pub mod observability;
pub mod output_parsers;
/// Shared neutral progress phases (0.37.0).
pub mod progress;
pub mod prompt_cache;
pub mod router_llm;
pub mod runnables;
pub mod sensitive;
pub mod ssrf;
pub mod structured_output;
pub mod text;
pub mod token_counter;
pub mod tools;

// Re-export key types at crate root for convenience
pub use cost::{
    CostError, CostRecord, CostReport, CostTracker, CostType, ModelPrice, ModelSpend, PricingTable,
    ScopeCosts,
};
pub use crypto::constant_time_eq;
pub use json_parse::{parse_llm_json, parse_llm_json_with_retry, LlmJsonParseError};
/// Decision ledger lives in `lc-shared` so `lc-langgraph` can use it without
/// depending on `lc-core`; re-exported here for existing `lc_core::decision` paths.
pub use lc_shared::decision;
pub use lc_shared::decision::{
    content_hash, now_ms, DecisionEvent, DecisionKind, DecisionUsage, LedgerError, MemoryLedger,
    RunLedger, DECISION_SCHEMA_VERSION,
};
pub use model_registry::{
    resolve_capabilities, Capability, CapabilityAction, CapabilityActionKind, CapabilityCheck,
    CapabilityDecision, CapabilityEnforcement, CapabilityError, CapabilityEvent,
    CapabilityObserver, CapabilityPolicy, ModelCapabilities, ModelInfo, ModelRegistry,
    StreamingFallback, StructuredFallback, ToolsFallback, VisionFallback,
};

pub use judge::{structured_call, truncate, StructuredJudgeError};

pub use http::{
    normalize_base_url, ApiError, BoundedResponse, HttpClient, HttpClientBuilder, HttpError,
    Profile, RequestOptions, RetryPolicy, SseStream, TransportRetryMode,
};
pub use identity::{Principal, RunOwnership};

pub use language_models::{
    predict_tools, BaseChatModel, BaseLanguageModel, MultimodalError, MultimodalModel,
    PredictToolsError, StreamChunk, TokenUsage,
};
pub use output_parsers::{
    BaseOutputParser, CommaSeparatedListOutputParser, JsonOutputParser, OutputParserError,
    OutputParserResult, StrOutputParser, StructuredOutputParser, TypedOutputParser,
};
pub use progress::{AgentProgressPhase, ProgressSource, TaskProgressView};
pub use prompt_cache::PromptCache;
pub use runnables::{
    into_runnable_any, CancellationToken, LcelError, RetryConfig, RetryOn, Runnable, RunnableAny,
    RunnableAnyWrapper, RunnableAssign, RunnableBinding, RunnableBranch, RunnableConfig,
    RunnableConfigurable, RunnableConfigurableFields, RunnableEvent, RunnableEventStream,
    RunnableExt, RunnableLambda, RunnableParallel, RunnablePassthrough, RunnablePick,
    RunnableRetry, RunnableSequence, RunnableWithFallbacks,
};
pub use sensitive::SensitiveString;
pub use structured_output::{
    stream_structured_output, with_structured_output, JsonSchemaOutput, PartialJsonError,
    PartialJsonParser, StreamingStructuredOutputExt, StructuredOutputError, StructuredOutputExt,
};
pub use tools::{
    BaseTool, FunctionCall, FunctionDefinition, StructuredOutput, Tool, ToolCall, ToolCallBuilder,
    ToolCallResult, ToolDefinition, ToolError, ToolRegistry,
};

/// Unified error type for the lc-core crate.
///
/// Aggregates all core-specific error types so the `?` operator works
/// seamlessly across core module boundaries.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CoreError {
    /// Tool execution error.
    #[error("Tool error: {0}")]
    Tool(#[from] ToolError),

    /// JSON parse error from LLM output.
    #[error("JSON parse error: {0}")]
    JsonParse(#[from] LlmJsonParseError),

    /// Batch processing error.
    #[error("Batch error: {0}")]
    Batch(#[from] batch::BatchError),

    /// Router error.
    #[error("Router error: {0}")]
    Router(#[from] router_llm::RouterError),

    /// Structured output extraction error.
    #[error("Structured output error: {0}")]
    StructuredOutput(#[from] StructuredOutputError),

    /// Partial JSON parsing error.
    #[error("Partial JSON error: {0}")]
    PartialJson(#[from] PartialJsonError),

    /// Output parser error.
    #[error("Output parser error: {0}")]
    OutputParser(#[from] OutputParserError),

    /// Math operation error.
    #[error("Math error: {0}")]
    Math(#[from] math::MathError),

    /// Token counting error.
    #[error("Token counting error: {0}")]
    TokenCount(#[from] token_counter::TokenCounterError),

    /// Any other error (e.g., from providers that haven't been extracted yet).
    #[error("{0}")]
    Other(String),
}

// Allow external error types to convert into CoreError via string wrapping
impl From<std::convert::Infallible> for CoreError {
    fn from(_: std::convert::Infallible) -> Self {
        unreachable!()
    }
}

/// Helper to convert any error into `CoreError::Other`.
/// Use this instead of `?` when the error type is not a known CoreError variant.
pub fn other_error<E: std::fmt::Display>(err: E) -> CoreError {
    CoreError::Other(err.to_string())
}

// Allow CoreError to convert into LcelError for LCEL pipeline compatibility
impl From<CoreError> for runnables::LcelError {
    fn from(err: CoreError) -> Self {
        match &err {
            CoreError::Tool(_) => runnables::LcelError::Tool(err.to_string()),
            CoreError::JsonParse(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::Batch(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::Router(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::StructuredOutput(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::PartialJson(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::OutputParser(_) => runnables::LcelError::OutputParser(err.to_string()),
            CoreError::Math(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::TokenCount(_) => runnables::LcelError::Other(err.to_string()),
            CoreError::Other(_) => runnables::LcelError::Other(err.to_string()),
        }
    }
}
