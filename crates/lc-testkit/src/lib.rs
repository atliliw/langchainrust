//! lc-testkit — a record/replay harness for the framework.
//!
//! Lets the framework self-test without an API key:
//! - [`RecordingProvider`]: wraps any `BaseChatModel`, makes one real call, then appends the
//!   request/response pair to a JSONL file.
//! - [`ReplayProvider`]: replays from the recording file in FIFO order, zero network.
//! - N2 (v0.25.0): [`golden_dataset`] / [`ReplayPredictor`] sink recordings into
//!   `lc-evaluation` golden sets and score them offline — the trace → golden → regression loop.
//! - Agent task evaluation: [`ReplayAgent`] (answer-only replay) and
//!   [`ExecutorAgent`] + [`ToolRecorder`] (real non-streaming executor tool events).
//!
//! Data format and usage are described in `docs/internal/v0.16.0/HARNESS_DESIGN.md` Part A.

#![warn(missing_docs)]

mod agent;
mod canon;
mod error;
mod golden;
mod recording;
mod replay;

// T1 (v0.25.0): `wire` loopback mock server, fixed/seq routing — off unless the
// `wire` feature is enabled (consumer test suites pull it in).
#[cfg(feature = "wire")]
pub mod wire;

pub use agent::{ExecutorAgent, ReplayAgent, ToolRecorder};
pub use canon::assert_json_canonical;
pub use error::TestkitError;
pub use golden::{
    golden_dataset, golden_dataset_filtered, golden_dataset_from_file, is_scoring_candidate,
    replay_golden_from_file, write_golden_jsonl, GoldenError, ReplayPredictor,
};
pub use recording::{read_exchanges, RecordedExchange, Recorder, RecordingProvider};
pub use replay::{ExactMatchFilter, MatchDiff, MessageDiff, ReplayProvider, ReplayStrategy};
