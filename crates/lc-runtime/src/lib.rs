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
pub mod config;
pub mod metrics;
pub mod runs;
pub mod server;
pub mod session;

pub use backend::ModelBackend;
pub use config::RuntimeConfig;
pub use runs::{
    AgentExecutorFactory, AgentExecutorRunner, BackendRunner, RunError, RunRunner, RunService,
};
pub use server::{router, run, RuntimeState};
pub use session::{MemorySessionStore, SessionError, SessionLocks, SessionStore};
