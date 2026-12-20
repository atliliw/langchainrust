//! Annotated run projections for durable-run evaluation (0.36.0).
//!
//! This module deliberately does not depend on `lc-agents`. The durable-run
//! adapter lives in the facade and feeds these types; evaluation stays usable
//! on its own.
//!
//! A projection keeps three things separate that a plain [`Trajectory`] cannot:
//! the recorded run state, per-call execution status, and data-completeness
//! warnings. Strict projection refuses to score a run whose required fields are
//! missing or ambiguous instead of silently treating unknown data as success.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::trajectory::{ToolExpectation, Trajectory, TrajectoryStep};

/// Final state of the recorded run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotatedRunStatus {
    /// The run produced a final answer.
    Succeeded,
    /// The run failed with an error.
    Failed,
    /// The caller cancelled the run.
    Cancelled,
    /// The run is waiting for an external decision.
    Paused,
    /// The journal has no terminal event and is not paused.
    Running,
    /// The journal cannot establish the state.
    Unknown,
}

/// Execution state of one recorded tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotatedToolStatus {
    /// The tool returned an observation.
    Succeeded,
    /// The tool ran and returned an error.
    Failed,
    /// Policy, approval or a hook refused the call.
    Refused,
    /// The call was planned but never executed.
    NotExecuted,
    /// The call may have run, but the outcome is unknown.
    Unknown,
    /// The journal has a start but no finish.
    Pending,
}

/// How a recorded string argument was interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputStatus {
    /// Valid JSON.
    Json,
    /// Not JSON; kept as plain text.
    PlainText,
    /// Empty input.
    Empty,
}

/// One tool argument payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotatedInput {
    /// Exact recorded text.
    pub raw: String,
    /// Parsed JSON, when the text was valid JSON.
    pub parsed: Option<Value>,
    /// How the text was interpreted.
    pub status: InputStatus,
    /// Whether a redaction/truncation marker makes the payload untrustworthy.
    pub redacted: bool,
}

impl AnnotatedInput {
    /// Builds an input from a recorded string.
    pub fn new(raw: impl Into<String>) -> Self {
        let raw = raw.into();
        if raw.is_empty() {
            return Self {
                raw,
                parsed: None,
                status: InputStatus::Empty,
                redacted: false,
            };
        }
        match serde_json::from_str::<Value>(&raw) {
            Ok(value) => Self {
                raw,
                parsed: Some(value),
                status: InputStatus::Json,
                redacted: false,
            },
            Err(_) => Self {
                raw,
                parsed: None,
                status: InputStatus::PlainText,
                redacted: false,
            },
        }
    }
}

/// Reference to one journal event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventRef {
    /// Run that owns the event.
    pub run_id: String,
    /// Journal sequence number.
    pub seq: u64,
}

/// One tool call reconstructed from the journal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotatedToolCall {
    /// Tool name.
    pub tool: String,
    /// Stable call id, when the journal recorded one.
    pub call_id: Option<String>,
    /// Report-only id for an event that had no call id. Never used for
    /// correlation.
    pub synthetic_id: Option<String>,
    /// Recorded arguments.
    pub input: AnnotatedInput,
    /// Execution state.
    pub status: AnnotatedToolStatus,
    /// Observation, when recorded.
    pub observation: Option<String>,
    /// Error text, when recorded.
    pub error: Option<String>,
    /// Where the call started.
    pub started: Option<EventRef>,
    /// Where the call finished.
    pub finished: Option<EventRef>,
    /// Where the call was applied to the model context.
    pub applied: Option<EventRef>,
}

/// A reason the recorded run is not fully trustworthy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CompletenessIssue {
    /// No `RunStarted` event.
    MissingStart,
    /// No terminal event, although the run is not paused.
    MissingTerminal,
    /// The journal was pruned before its first event.
    PrunedEvents {
        /// First surviving sequence number.
        first_seq: u64,
    },
    /// Sequence numbers are not contiguous.
    SequenceGap {
        /// Expected sequence number.
        expected: u64,
        /// Sequence number found instead.
        found: u64,
    },
    /// A redaction or truncation marker was recorded.
    RedactedOrTruncated {
        /// Sequence number of the marker.
        seq: u64,
    },
    /// A recorded payload contains the retention `[truncated]` marker. The
    /// event exists, but its content is not complete.
    TruncatedPayload {
        /// Sequence number of the event carrying the truncated payload.
        seq: u64,
    },
    /// A tool event could not be matched to exactly one call.
    AmbiguousCorrelation {
        /// Event that could not be matched.
        event: EventRef,
        /// Why it is ambiguous.
        reason: String,
    },
    /// A tool event exists without its counterpart.
    UnmatchedToolEvent {
        /// Event that has no counterpart.
        event: EventRef,
        /// Tool name.
        tool: String,
    },
    /// A tool outcome is explicitly unknown.
    UnknownOutcome {
        /// Event carrying the unknown outcome.
        event: EventRef,
    },
    /// A child run was recorded but is not expanded into this projection.
    ChildRunNotExpanded {
        /// Child run id.
        child_run_id: String,
    },
}

/// Aggregate completeness of an annotated run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completeness {
    /// `true` only when there are no issues.
    pub complete: bool,
    /// Every reason the projection is incomplete.
    pub issues: Vec<CompletenessIssue>,
}

impl Completeness {
    /// Builds a report from issues.
    pub fn from_issues(issues: Vec<CompletenessIssue>) -> Self {
        Self {
            complete: issues.is_empty(),
            issues,
        }
    }

    /// Adds an issue.
    pub fn push(&mut self, issue: CompletenessIssue) {
        self.issues.push(issue);
        self.complete = false;
    }
}

/// A durable run projected for evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotatedRun {
    /// Stable run id.
    pub run_id: String,
    /// Recorded state.
    pub status: AnnotatedRunStatus,
    /// Task input, when recorded.
    pub input: Option<AnnotatedInput>,
    /// Final answer, when recorded.
    pub output: Option<String>,
    /// Failure/cancellation reason, when recorded.
    pub error: Option<String>,
    /// Reconstructed tool calls, in journal order.
    pub tool_calls: Vec<AnnotatedToolCall>,
    /// Whether the projection is complete enough for strict scoring.
    pub completeness: Completeness,
}

/// Why a strict projection refused to produce a [`Trajectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotEvaluable {
    /// Human-readable reasons.
    pub reasons: Vec<String>,
}

impl std::fmt::Display for NotEvaluable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "run is not evaluable: {}",
            self.reasons.join("; ")
        )
    }
}

impl std::error::Error for NotEvaluable {}

impl AnnotatedRun {
    /// Projects to a [`Trajectory`] only when the run reached a successful
    /// terminal state and every contributing call has a trustworthy id and
    /// argument payload.
    ///
    /// Expectations and the reference answer come from the evaluation dataset,
    /// never from the recorded run.
    pub fn project_strict(
        &self,
        expected: Vec<ToolExpectation>,
        reference_answer: Option<String>,
    ) -> Result<Trajectory, NotEvaluable> {
        let mut reasons = Vec::new();
        if self.status != AnnotatedRunStatus::Succeeded {
            reasons.push(format!("run status is {:?}, not succeeded", self.status));
        }
        if !self.completeness.complete {
            reasons.push("run projection is incomplete".to_string());
        }
        let Some(output) = &self.output else {
            reasons.push("run has no final answer".to_string());
            return Err(NotEvaluable { reasons });
        };

        let mut steps = Vec::new();
        for call in &self.tool_calls {
            match call.status {
                AnnotatedToolStatus::Succeeded => {}
                AnnotatedToolStatus::NotExecuted => continue,
                other => {
                    reasons.push(format!(
                        "tool '{}' ({:?}) cannot be scored as a successful call: {:?}",
                        call.tool, call.call_id, other
                    ));
                    continue;
                }
            }
            if call.call_id.is_none() {
                reasons.push(format!(
                    "tool '{}' has no stable call id; refusing to guess correlation",
                    call.tool
                ));
                continue;
            }
            if call.input.redacted {
                reasons.push(format!(
                    "tool '{}' arguments were redacted or truncated",
                    call.tool
                ));
                continue;
            }
            let Some(arguments) = call.input.parsed.clone() else {
                reasons.push(format!(
                    "tool '{}' arguments are not JSON ({:?})",
                    call.tool, call.input.status
                ));
                continue;
            };
            steps.push(TrajectoryStep::new(call.tool.clone(), arguments));
        }

        if !reasons.is_empty() {
            return Err(NotEvaluable { reasons });
        }
        Ok(Trajectory {
            steps,
            expected,
            final_answer: output.clone(),
            reference_answer,
        })
    }
}
