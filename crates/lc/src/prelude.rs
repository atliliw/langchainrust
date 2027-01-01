//! The main path: five modules, one import.
//!
//! ```
//! use langchainrust::prelude::*;
//!
//! let builder = AgentBuilder::new()
//!     .system("You are a concise assistant.")
//!     .tool(Calculator::new());
//! let _ = builder;
//! ```
//!
//! The five modules covered here are `agents`, `retrieval` (RAG), `sessions`,
//! `evaluation`, and `tools`. Everything else stays reachable through its
//! module path (`langchainrust::mcp`, `langchainrust::a2a`, ...); those
//! extended surfaces are feature-gated and NOT part of the main path.

pub use crate::agents::{
    AgentBuilder, AgentExecutor, BaseAgent, FunctionCallingAgent, ToolCallingMode,
};
pub use crate::core::BaseChatModel;
#[cfg(feature = "hallucination-spans")]
pub use crate::evaluation::HallucinationSpanEvaluator;
pub use crate::evaluation::{EvalRunner, ExactMatch, StringDistance};
pub use crate::language_models::{OpenAIChat, OpenAIConfig};
#[cfg(feature = "hallucination-spans")]
pub use crate::retrieval::{AnswerConfidence, RAGConfidenceResult};
pub use crate::retrieval::{RAGPipeline, RAGPipelineBuilder};
pub use crate::schema::Message;
pub use crate::sessions::{EventSessionManager, FileCheckpoint, MemoryEventStore};
pub use crate::tools::Calculator;
pub use crate::vector_stores::InMemoryVectorStore;

pub use crate::application::{
    AgentApplication, ApplicationError, ApplicationEvent, ApplicationStream, CandidateVerdict,
    CandidateVerifier,
};
#[cfg(feature = "managed-agent")]
pub use crate::application::{
    ApplicationScope, ManagedApplication, ManagedOutputError, ScopeResolver,
};
#[cfg(feature = "managed-agent")]
pub use crate::managed::{RunError, RunService};
#[cfg(feature = "managed-agent")]
pub use crate::managed_session::ManagedSession;
pub use crate::{AuthPrincipal, RunBudget};
pub use lc_agents::builder::{ToolBinding, ToolCatalog, ToolScope};
pub use lc_agents::executor::{AgentMiddleware, MiddlewareContext, MiddlewareExit};
#[cfg(feature = "managed-agent")]
pub use lc_runtime::managed::correction::{CorrectionLoop, Verdict, Verifier};
