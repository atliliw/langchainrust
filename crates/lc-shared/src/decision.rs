//! Decision ledger: a uniform record of orchestration decisions.
//!
//! Multi-agent orchestrators (Supervisor, Swarm, GroupChat, …) each make
//! decisions that used to live only in local variables: which worker to route
//! to, whom to hand control to, who speaks next. Those details either never left
//! the orchestrator or were returned only by a pattern-specific `run_detailed`.
//!
//! This module defines the framework-level contract:
//!
//! - [`DecisionEvent`] — one decision, in a format every orchestrator shares;
//! - [`RunLedger`] — append one event, load every event of a run;
//! - [`MemoryLedger`] — an in-process implementation for tests and debugging.
//!
//! The ledger is **opt-in**: a [`RunContext`](https://docs.rs/lc-agents) without a
//! ledger records nothing and behaves exactly as before. Storage backends live
//! outside this crate (e.g. `JsonLinesLedger` in `lc-observability`).
//!
//! # Example
//!
//! ```
//! use lc_shared::decision::{DecisionEvent, DecisionKind, MemoryLedger, RunLedger};
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let ledger = MemoryLedger::new();
//! let event = DecisionEvent::new(DecisionKind::Route)
//!     .orchestrator("Supervisor")
//!     .run_id("run-1")
//!     .seq(1)
//!     .to("Researcher")
//!     .reason("needs facts");
//! ledger.append(&event).await?;
//!
//! let events = ledger.load("run-1").await?;
//! assert_eq!(events.len(), 1);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Upper bound on runs tracked by the process-wide sequence allocator.
const MAX_TRACKED_RUNS: usize = 4_096;
/// A run idle for longer than this may be forgotten once the registry is full.
const TRACKED_RUN_IDLE_TTL: Duration = Duration::from_secs(3_600);

#[derive(Clone, Copy)]
struct SequenceSlot {
    next: u64,
    last_used: Instant,
}

/// Allocates the next decision sequence for a run, process-wide.
///
/// Independent run contexts and graph executors writing the same `run_id` would
/// otherwise each start from the ledger's max sequence and hand out identical
/// numbers; the ledger then drops the later event as a duplicate. Both
/// `lc-agents::RunContext` and `lc-langgraph` allocate through this registry so
/// their events interleave without collisions.
///
/// `floor` is the highest sequence already persisted for the run; it keeps the
/// allocator ahead of events written by an earlier process or a resumed run.
///
/// The registry is bounded: idle runs are reaped once it reaches
/// `MAX_TRACKED_RUNS`, and the oldest entries are evicted if every tracked
/// run is still recent. Eviction only affects callers that have been idle for
/// a long time; an active run's slot is never reaped.
pub fn allocate_sequence(run_id: &str, floor: u64) -> u64 {
    static REGISTRY: OnceLock<Mutex<HashMap<String, SequenceSlot>>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if registry.len() >= MAX_TRACKED_RUNS {
        let now = Instant::now();
        registry.retain(|_, slot| now.duration_since(slot.last_used) < TRACKED_RUN_IDLE_TTL);
        if registry.len() >= MAX_TRACKED_RUNS {
            let mut by_age: Vec<(String, Instant)> = registry
                .iter()
                .map(|(run, slot)| (run.clone(), slot.last_used))
                .collect();
            by_age.sort_by_key(|(_, last_used)| *last_used);
            let excess = registry.len() - MAX_TRACKED_RUNS + 1;
            for (run, _) in by_age.into_iter().take(excess) {
                registry.remove(&run);
            }
        }
    }

    let now = Instant::now();
    let slot = registry.entry(run_id.to_string()).or_insert(SequenceSlot {
        next: floor,
        last_used: now,
    });
    let next = slot.next.max(floor).saturating_add(1);
    slot.next = next;
    slot.last_used = now;
    next
}

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Current serialized schema version for [`DecisionEvent`].
pub const DECISION_SCHEMA_VERSION: u16 = 1;

/// What kind of decision an event records.
///
/// The taxonomy is intentionally small: patterns map onto a primitive rather
/// than adding one variant per orchestration mode.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    /// One actor chose another (Supervisor routing).
    Route,
    /// Control moved from one agent to another (Swarm, Handoffs, Subagent).
    Handoff,
    /// One actor selected the next speaker (GroupChat).
    Select,
    /// One actor produced a message (GroupChat).
    Speak,
    /// A pipeline stage started or finished (Sequential, Fan-out, Graph node).
    Stage,
    /// A fan-out was created (number of branches, targets).
    FanOut,
    /// A plan or replan was produced (Plan-Execute, ReWOO, DeepResearch).
    Plan,
    /// One attempt of a retry loop (Reflexion).
    Attempt,
    /// The run finished normally.
    Finish,
    /// The run failed.
    Error,
    /// Execution was suspended and can be resumed later.
    Interrupt,
}

impl DecisionKind {
    /// Stable machine label, suitable for logs and metrics dimensions.
    pub fn label(self) -> &'static str {
        match self {
            Self::Route => "route",
            Self::Handoff => "handoff",
            Self::Select => "select",
            Self::Speak => "speak",
            Self::Stage => "stage",
            Self::FanOut => "fan_out",
            Self::Plan => "plan",
            Self::Attempt => "attempt",
            Self::Finish => "finish",
            Self::Error => "error",
            Self::Interrupt => "interrupt",
        }
    }
}

/// Token/cost usage attributed to one decision, when the worker reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DecisionUsage {
    /// Total input + output tokens, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<usize>,
    /// Total USD cost, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// One decision in a run.
///
/// Construct with [`DecisionEvent::new`] and the chainable setters; the run
/// context fills `run_id`, `trace_id`, `seq`, `step_id`, `parent_step_id`, and
/// `timestamp_ms` when `RunContext::record` writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionEvent {
    /// Serialized schema version (defaults to [`DECISION_SCHEMA_VERSION`]).
    #[serde(default = "default_schema_version")]
    pub schema_version: u16,
    /// Stable id of one orchestration run.
    #[serde(default)]
    pub run_id: String,
    /// Trace id shared with logs/metrics.
    #[serde(default)]
    pub trace_id: String,
    /// Parent run id for a separately-started nested run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_run_id: Option<String>,
    /// Monotonic sequence number within the run; `(run_id, seq)` is the idempotency key.
    #[serde(default)]
    pub seq: u64,
    /// Stable id of this decision node.
    #[serde(default)]
    pub step_id: String,
    /// Enclosing decision node, when the caller ran under a parent step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_step_id: Option<String>,
    /// 1-based round, when the pattern has rounds.
    #[serde(default)]
    pub round: usize,
    /// Unix epoch milliseconds.
    #[serde(default)]
    pub timestamp_ms: u64,
    /// Name of the orchestrator that produced this event.
    #[serde(default)]
    pub orchestrator: String,
    /// Decision type.
    pub kind: DecisionKind,
    /// Optional actor label (defaults to `from` semantically).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// Who made the decision / who handed control over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Who received control / was selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    /// The model's stated reason, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The task handed to the next actor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// Content fingerprint of what the decision saw (see [`content_hash`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_hash: Option<String>,
    /// Content fingerprint of what the decision produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_hash: Option<String>,
    /// Full input payload, only when the caller opts in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_payload: Option<serde_json::Value>,
    /// Full output payload, only when the caller opts in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_payload: Option<serde_json::Value>,
    /// Usage attributed to this decision, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<DecisionUsage>,
    /// Error message for [`DecisionKind::Error`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn default_schema_version() -> u16 {
    DECISION_SCHEMA_VERSION
}

impl DecisionEvent {
    /// Creates an event of `kind` with schema defaults and no identity fields.
    pub fn new(kind: DecisionKind) -> Self {
        Self {
            schema_version: DECISION_SCHEMA_VERSION,
            run_id: String::new(),
            trace_id: String::new(),
            parent_run_id: None,
            seq: 0,
            step_id: String::new(),
            parent_step_id: None,
            round: 0,
            timestamp_ms: 0,
            orchestrator: String::new(),
            kind,
            actor: None,
            from: None,
            to: None,
            reason: None,
            task: None,
            input_hash: None,
            output_hash: None,
            input_payload: None,
            output_payload: None,
            usage: None,
            error: None,
        }
    }

    /// Sets the orchestrator name.
    pub fn orchestrator(mut self, orchestrator: impl Into<String>) -> Self {
        self.orchestrator = orchestrator.into();
        self
    }

    /// Sets the run id (normally filled by the run context).
    pub fn run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = run_id.into();
        self
    }

    /// Sets the trace id (normally filled by the run context).
    pub fn trace_id(mut self, trace_id: impl Into<String>) -> Self {
        self.trace_id = trace_id.into();
        self
    }

    /// Sets the sequence number (normally filled by the run context).
    pub fn seq(mut self, seq: u64) -> Self {
        self.seq = seq;
        self
    }

    /// Sets the 1-based round.
    pub fn round(mut self, round: usize) -> Self {
        self.round = round;
        self
    }

    /// Sets the actor label.
    pub fn actor(mut self, actor: impl Into<String>) -> Self {
        self.actor = Some(actor.into());
        self
    }

    /// Sets the source actor.
    pub fn from(mut self, from: impl Into<String>) -> Self {
        self.from = Some(from.into());
        self
    }

    /// Sets the target actor.
    pub fn to(mut self, to: impl Into<String>) -> Self {
        self.to = Some(to.into());
        self
    }

    /// Sets the stated reason.
    pub fn reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    /// Sets the reason only when one is present.
    pub fn maybe_reason(mut self, reason: Option<String>) -> Self {
        self.reason = reason;
        self
    }

    /// Sets the task handed downstream.
    pub fn task(mut self, task: impl Into<String>) -> Self {
        self.task = Some(task.into());
        self
    }

    /// Sets the input fingerprint.
    pub fn input_hash(mut self, hash: impl Into<String>) -> Self {
        self.input_hash = Some(hash.into());
        self
    }

    /// Sets the output fingerprint.
    pub fn output_hash(mut self, hash: impl Into<String>) -> Self {
        self.output_hash = Some(hash.into());
        self
    }

    /// Attaches token/cost usage.
    pub fn usage(mut self, usage: DecisionUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Sets the error message (use with [`DecisionKind::Error`]).
    pub fn error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }
}

/// Stable, dependency-free content fingerprint (FNV-1a 64-bit).
///
/// This is **not** a cryptographic hash: it is a deterministic correlation id
/// for audit records, stable across processes and Rust versions. Use a real
/// cryptographic hash if the value must resist collision attacks.
pub fn content_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("fnv1a64:{hash:016x}")
}

/// Current Unix time in milliseconds (0 before the epoch).
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Ledger failures.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LedgerError {
    /// The run id is empty, too long, or contains unsafe path characters.
    #[error("invalid run id: {0}")]
    InvalidRunId(String),
    /// The storage backend rejected the write/read.
    #[error("ledger backend error: {0}")]
    Backend(String),
    /// An event could not be serialized.
    #[error("ledger serialization error: {0}")]
    Serialization(String),
    /// File-system I/O failed.
    #[error("ledger I/O error: {0}")]
    Io(String),
}

/// Append-only decision store for one or more runs.
#[async_trait]
pub trait RunLedger: Send + Sync {
    /// Appends one event. Implementations must be idempotent on `(run_id, seq)`.
    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError>;

    /// Loads every event of `run_id`, ordered by `seq`.
    async fn load(&self, run_id: &str) -> Result<Vec<DecisionEvent>, LedgerError>;

    /// Allocates the next sequence for `run_id`.
    ///
    /// `floor` is the highest sequence already persisted. The default is the
    /// process-wide allocator; backends shared by several processes (SQLite,
    /// Postgres, files) **must override** this with an atomic backend-side
    /// allocation, otherwise two processes starting from the same floor hand
    /// out identical numbers and the second event is dropped as a duplicate.
    async fn next_sequence(&self, run_id: &str, floor: u64) -> Result<u64, LedgerError> {
        Ok(allocate_sequence(run_id, floor))
    }
}

/// In-process ledger for tests and local debugging.
#[derive(Debug, Default)]
pub struct MemoryLedger {
    events: Mutex<Vec<DecisionEvent>>,
}

impl MemoryLedger {
    /// Creates an empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored events across all runs.
    pub fn len(&self) -> usize {
        self.events
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    /// Whether the ledger holds no events.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drops every stored event.
    pub fn clear(&self) {
        self.events
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }
}

#[async_trait]
impl RunLedger for MemoryLedger {
    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError> {
        let mut events = self
            .events
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if events
            .iter()
            .any(|stored| stored.run_id == event.run_id && stored.seq == event.seq)
        {
            return Ok(());
        }
        events.push(event.clone());
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Vec<DecisionEvent>, LedgerError> {
        let events = self
            .events
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut selected: Vec<DecisionEvent> = events
            .iter()
            .filter(|event| event.run_id == run_id)
            .cloned()
            .collect();
        selected.sort_by_key(|event| event.seq);
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn append_is_idempotent_on_run_and_seq() {
        let ledger = MemoryLedger::new();
        let event = DecisionEvent::new(DecisionKind::Route)
            .run_id("r1")
            .seq(1)
            .to("worker");

        ledger.append(&event).await.unwrap();
        ledger.append(&event).await.unwrap();

        assert_eq!(ledger.len(), 1);
        assert_eq!(ledger.load("r1").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn load_orders_by_seq_and_filters_by_run() {
        let ledger = MemoryLedger::new();
        for (run, seq) in [("r1", 2), ("r2", 1), ("r1", 1)] {
            ledger
                .append(&DecisionEvent::new(DecisionKind::Stage).run_id(run).seq(seq))
                .await
                .unwrap();
        }

        let events = ledger.load("r1").await.unwrap();
        assert_eq!(events.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn allocate_sequence_is_monotonic_per_run_and_respects_the_floor() {
        let run = "allocator-concurrency-test";
        assert_eq!(allocate_sequence(run, 5), 6);
        // A later caller without a floor still gets a fresh number.
        assert_eq!(allocate_sequence(run, 0), 7);
        // A resumed run whose ledger is ahead jumps past the persisted max.
        assert_eq!(allocate_sequence(run, 100), 101);
    }

    #[test]
    fn content_hash_is_stable_and_prefixed() {
        assert_eq!(content_hash("hello"), content_hash("hello"));
        assert_ne!(content_hash("hello"), content_hash("hellO"));
        assert!(content_hash("hello").starts_with("fnv1a64:"));
    }

    #[test]
    fn event_serializes_schema_version_and_kind() {
        let event = DecisionEvent::new(DecisionKind::Handoff)
            .run_id("r1")
            .seq(3);
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["schema_version"], DECISION_SCHEMA_VERSION);
        assert_eq!(json["kind"], "handoff");
        assert_eq!(json["run_id"], "r1");
        assert_eq!(json["seq"], 3);
    }
}
