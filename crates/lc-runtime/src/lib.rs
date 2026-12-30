//! Production runtime for langchainrust agents.
//!
//! Batch 1 provides the service skeleton:
//!
//! - OpenAI-compatible `POST /v1/chat/completions` (JSON and SSE);
//! - stateful sessions keyed by `session_id`;
//! - constant-time Bearer authentication;
//! - `/healthz`, `/readyz`, and Prometheus `/metrics`;
//! - file + environment configuration.
//!
//! The backend is the [`ChatBackend`](lc_agents::ChatBackend) trait from
//! `lc-agents`, so a bare chat model, a chain, or an agent executor can be
//! served without changing the wire contract. [`ModelBackend`] adapts any
//! `BaseChatModel`.
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use lc_runtime::{run, MemorySessionStore, ModelBackend, RuntimeConfig};
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let config = RuntimeConfig::load()?;
//! let client = lc_providers::LLMClient::from_env()?;
//! let backend = Arc::new(ModelBackend::new(client.into_inner()));
//! let sessions = Arc::new(MemorySessionStore::new(config.max_messages));
//! run(backend, config, sessions).await?;
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub mod auth;
pub mod backend;
pub mod claims;
pub mod config;
pub mod evidence;
mod file_lock;
pub mod governance;
/// 0.37.0: host tool-dispatch governance adapter (F04).
pub mod governance_dispatch;
pub mod identity;
#[cfg(feature = "managed")]
pub mod managed;
#[cfg(feature = "managed")]
pub mod managed_mcp;
pub mod mcp_tasks;
pub mod metrics;
pub mod operations;
pub mod progress;
pub mod quality;
pub mod runs;
pub mod server;
pub mod session;
pub mod trace;

pub use backend::ModelBackend;
pub use claims::{
    ClaimError, ClaimOutcome, ClaimRecord, ClaimStatus, ClaimStore, FileClaimStore,
    MemoryClaimStore, DEFAULT_CLAIM_TTL_MS,
};
pub use config::RuntimeConfig;
pub use evidence::{
    CheckStatus, EvidenceCheck, EvidenceConclusion, EvidenceReport, EvidenceReportStore,
    EvidenceStoreError, ExecutionState, FileEvidenceReportStore, MemoryEvidenceReportStore,
};
pub use governance::{
    ApprovalContext, ApprovalError, ApprovalSnapshot, ApprovalState, ApprovalStore,
    ApprovalVerdict, CredentialBroker, CredentialError, CredentialReference, CredentialResolver,
    DynamicApprovals, ExecutionPolicy, FileApprovalStore, MemoryApprovalStore, ResolvedCredential,
};
pub use governance_dispatch::{
    ApprovalBindingResolver, GovernedExecutorConfig, GovernedToolClass, LiveApprovalBinding,
    PrincipalResolver, RuntimeToolGovernor, ToolCredentialProvider, ToolGovernanceRule,
};
pub use identity::{IdentityConfig, IdentityResolution, RUN_OWNERSHIP_EVENT};
pub use lc_core::{Principal, RunOwnership};
pub use mcp_tasks::{
    FileMcpTaskStore, HttpMcpTaskClient, McpInFlightClaim, McpInputRequest, McpRemoteTask,
    McpTaskBinding, McpTaskClient, McpTaskCoordinator, McpTaskError, McpTaskState, McpTaskStore,
    MemoryMcpTaskStore,
};
pub use operations::{
    resolve_host_decision, FileRemoteOperationStore, MemoryRemoteOperationStore, OperationOwner,
    RemoteCancelOutcome, RemoteOperationBackend, RemoteOperationError, RemoteOperationRecord,
    RemoteOperationSpec, RemoteOperationState, RemoteOperationStore, RemoteOperations,
    RemoteQueryOutcome, RemoteResolution, RemoteSendOutcome, VerificationCapability,
};
pub use progress::{
    progress_from_events, ArtifactRef, FileHandoffStore, HandoffError, HandoffRecord, HandoffStore,
    MemoryHandoffStore, OpenQuestion, PendingApprovalView, RecoveryAssessment, RecoveryFacts,
    TaskPhase, TaskProgress, TaskStepView, HANDOFF_SCHEMA_VERSION,
};
pub use runs::{
    AgentExecutorFactory, AgentExecutorRunner, BackendRunner, RunError, RunRunner, RunService,
};
pub use server::{router, run, RuntimeState};
pub use session::{MemorySessionStore, SessionError, SessionLocks, SessionStore};
pub use trace::{
    build_trace, build_trace_with_queue, redact_trace_text, ActionChannel, TraceActionError,
    TraceActionLog, TraceActionRequest, TraceActionResult, TraceActionStatus, TraceEntry,
    TraceEntryKind, TraceExtras, TracePendingAction, TracePendingKind, TraceView,
};
