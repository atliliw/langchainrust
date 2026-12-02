// lc-observability/src/lib.rs
//! Pluggable observability sinks for LangChainRust.
//!
//! The framework exposes the [`MetricsSink`] interface and an [`ObsEvent`] payload
//! from `lc-core` (written by `TokenTrackingLLM` and `AgentExecutor`). This crate
//! ships concrete sinks that implement it:
//!
//! - [`JsonLinesSink`] (default `jsonl` feature): append each event as one JSON
//!   line to a file.
//! - [`JsonLinesLedger`] (default `jsonl` feature): append-only decision ledger,
//!   one file per run, implementing [`lc_core::decision::RunLedger`].
//! - `SqliteLedger` (`ledger-sqlite` feature) and `PostgresLedger`
//!   (`ledger-postgres` feature): the same ledger contract in a database.
//! - MongoSink (`mongodb` feature): insert each event as a document.
//! - OtlpSink (`otlp` feature): emit each event as one OpenTelemetry span with
//!   GenAI semconv attributes, shipped to a collector over OTLP/HTTP-JSON.
//!
//! Export failures are returned as [`ObsError`]; the framework logs a `warn` and
//! the main flow continues — sinks never interrupt the agent.

#![warn(missing_docs)]

mod jsonl;
#[cfg(feature = "jsonl")]
mod ledger;
#[cfg(feature = "ledger-postgres")]
mod ledger_postgres;
#[cfg(feature = "ledger-sqlite")]
mod ledger_sqlite;
#[cfg(feature = "mongodb")]
mod mongo;
#[cfg(feature = "otlp")]
pub mod otlp;

pub use jsonl::JsonLinesSink;
#[cfg(feature = "jsonl")]
pub use ledger::JsonLinesLedger;
#[cfg(feature = "ledger-postgres")]
pub use ledger_postgres::PostgresLedger;
#[cfg(feature = "ledger-sqlite")]
pub use ledger_sqlite::SqliteLedger;
#[cfg(feature = "mongodb")]
pub use mongo::MongoSink;
#[cfg(feature = "otlp")]
pub use otlp::OtlpSink;

pub use lc_core::observability::{MetricsSink, ObsError, ObsEvent};
