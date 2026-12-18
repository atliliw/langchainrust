//! User-selectable policies for durable runs (0.35.0).
//!
//! The framework fixes only the guarantees that make durability meaningful
//! (write the intent before the side effect, never guess an unknown outcome).
//! Everything else is a policy the caller chooses:
//!
//! - [`RecordPolicy`]: which event categories are journaled;
//! - [`UnknownPolicy`]: what to do when an outcome cannot be established;
//! - [`Redactor`]: how sensitive payloads are sanitized;
//! - [`RetentionPolicy`]: payload truncation and event pruning.

use super::RunEventKind;
use crate::reliable::RetryRefused;
use crate::types::{AgentAction, ToolInput};
use async_trait::async_trait;
use serde_json::Value;
use std::fmt;
use std::sync::Arc;

/// Which event categories the executor records.
///
/// Lifecycle events (`RunStarted`, `RunFinished`, `RunFailed`, `RunPaused`)
/// are always recorded: without them a run has no identity or terminal state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordPolicy {
    /// Record planning decisions.
    pub plans: bool,
    /// Record `ToolStarted` / `ToolFinished`.
    pub tool_events: bool,
    /// Record `StepApplied`.
    pub steps: bool,
    /// Record approval events.
    pub approvals: bool,
    /// Record child-run spawn/finish events.
    pub child_runs: bool,
}

impl Default for RecordPolicy {
    fn default() -> Self {
        Self {
            plans: true,
            tool_events: true,
            steps: true,
            approvals: true,
            child_runs: true,
        }
    }
}

impl RecordPolicy {
    /// Returns whether `kind` should be written.
    pub fn should_record(&self, kind: &RunEventKind) -> bool {
        match kind {
            RunEventKind::RunStarted { .. }
            | RunEventKind::RunFinished { .. }
            | RunEventKind::RunFailed { .. }
            | RunEventKind::RunPaused { .. }
            | RunEventKind::RunCancelled { .. }
            | RunEventKind::RunResumed { .. }
            | RunEventKind::RunClaimed { .. }
            | RunEventKind::RecoveryDataIncomplete { .. }
            | RunEventKind::Custom { .. } => true,
            RunEventKind::Plan { .. } => self.plans,
            RunEventKind::ToolStarted { .. } | RunEventKind::ToolFinished { .. } => {
                self.tool_events
            }
            RunEventKind::StepApplied { .. } => self.steps,
            RunEventKind::ApprovalRequested { .. } | RunEventKind::ApprovalDecided { .. } => {
                self.approvals
            }
            RunEventKind::ChildSpawned { .. } | RunEventKind::ChildFinished { .. } => {
                self.child_runs
            }
        }
    }
}

/// Context passed to an [`UnknownHandler`].
#[derive(Debug)]
pub struct UnknownContext<'a> {
    /// Run that hit the unknown outcome.
    pub run_id: &'a str,
    /// Tool whose result is unknown.
    pub tool: &'a str,
    /// Stable operation id.
    pub operation_id: &'a str,
    /// Human-readable reason.
    pub message: &'a str,
    /// Typed evidence when the unknown outcome is a refused retry-window reuse.
    ///
    /// Present for
    /// [`ReliableExecutionError::RetryRefused`](crate::reliable::ReliableExecutionError::RetryRefused);
    /// handlers can use [`RetryRefused::reason`] as a metric label without
    /// parsing `message`.
    pub refusal: Option<&'a RetryRefused>,
}

/// Decision returned by an [`UnknownHandler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnknownDecision {
    /// Stop the run and leave it for the caller/operator (default).
    Pause,
    /// Fail the run.
    Fail,
}

/// User hook consulted when a tool outcome cannot be established.
#[async_trait]
pub trait UnknownHandler: Send + Sync {
    /// Decides what the executor does next. Must not assume the operation did
    /// not run.
    async fn on_unknown(&self, context: &UnknownContext<'_>) -> UnknownDecision;
}

/// What to do when a tool outcome is unknown.
#[derive(Clone, Default)]
pub enum UnknownPolicy {
    /// Stop the run, persist the unknown state, and leave it for a human.
    #[default]
    Pause,
    /// Fail the run immediately.
    Fail,
    /// Ask the handler; the handler may alert/log and then pause or fail.
    Callback(Arc<dyn UnknownHandler>),
}

impl fmt::Debug for UnknownPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pause => formatter.write_str("Pause"),
            Self::Fail => formatter.write_str("Fail"),
            Self::Callback(_) => formatter.write_str("Callback(..)"),
        }
    }
}

impl UnknownPolicy {
    /// Applies the policy.
    pub async fn decide(&self, context: &UnknownContext<'_>) -> UnknownDecision {
        match self {
            Self::Pause => UnknownDecision::Pause,
            Self::Fail => UnknownDecision::Fail,
            Self::Callback(handler) => handler.on_unknown(context).await,
        }
    }
}

/// Field being redacted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedactionField {
    /// User or tool input.
    Input,
    /// Tool observation.
    Observation,
    /// Error text.
    Error,
    /// Model or run output.
    Output,
    /// Delegated task text.
    Task,
    /// Custom event payload.
    Custom,
}

/// Optional payload sanitizer.
///
/// Implementations should be deterministic and must not panic. The default
/// methods leave values unchanged.
pub trait Redactor: Send + Sync {
    /// Redacts a string field.
    fn redact(&self, _field: RedactionField, value: &str) -> String {
        value.to_string()
    }

    /// Redacts a structured field (tool arguments, custom payloads).
    fn redact_json(&self, _field: RedactionField, value: Value) -> Value {
        value
    }
}

/// Payload truncation and event pruning.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetentionPolicy {
    /// Maximum characters kept per string payload. `None` keeps everything.
    pub max_payload_chars: Option<usize>,
    /// Keep only the newest N events when a run finishes. `None` keeps all.
    ///
    /// Pruning drops replayed steps too; use it only when storage size matters
    /// more than offline replay of the full history.
    pub max_events_per_run: Option<usize>,
}

/// Complete durable-run policy.
#[derive(Clone, Default)]
pub struct DurablePolicy {
    /// Which events to record.
    pub record: RecordPolicy,
    /// What to do on an unknown tool outcome.
    pub unknown: UnknownPolicy,
    /// Optional payload sanitizer.
    pub redactor: Option<Arc<dyn Redactor>>,
    /// Truncation/pruning limits.
    pub retention: RetentionPolicy,
}

impl fmt::Debug for DurablePolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DurablePolicy")
            .field("record", &self.record)
            .field("unknown", &self.unknown)
            .field("has_redactor", &self.redactor.is_some())
            .field("retention", &self.retention)
            .finish()
    }
}

impl DurablePolicy {
    /// Returns whether this event category is enabled.
    pub fn should_record(&self, kind: &RunEventKind) -> bool {
        self.record.should_record(kind)
    }

    /// Applies redaction and payload truncation to an event.
    pub fn sanitize(&self, kind: RunEventKind) -> RunEventKind {
        match kind {
            RunEventKind::RunStarted {
                input,
                agent,
                fork_of,
            } => RunEventKind::RunStarted {
                input: self.string(RedactionField::Input, input),
                agent,
                fork_of,
            },
            RunEventKind::Plan {
                iteration,
                actions,
                output,
            } => RunEventKind::Plan {
                iteration,
                actions: actions
                    .into_iter()
                    .map(|action| self.action(action))
                    .collect(),
                output: output.map(|output| self.string(RedactionField::Output, output)),
            },
            RunEventKind::ToolStarted {
                tool_call_id,
                tool,
                input,
            } => RunEventKind::ToolStarted {
                tool_call_id,
                tool,
                input: self.string(RedactionField::Input, input),
            },
            RunEventKind::ToolFinished {
                tool_call_id,
                tool,
                outcome,
                observation,
                error,
            } => RunEventKind::ToolFinished {
                tool_call_id,
                tool,
                outcome,
                observation: observation
                    .map(|value| self.string(RedactionField::Observation, value)),
                error: error.map(|value| self.string(RedactionField::Error, value)),
            },
            RunEventKind::StepApplied {
                action,
                observation,
                executed,
            } => RunEventKind::StepApplied {
                action: self.action(action),
                observation: self.string(RedactionField::Observation, observation),
                executed,
            },
            RunEventKind::ApprovalRequested { tool_call_id, tool } => {
                RunEventKind::ApprovalRequested { tool_call_id, tool }
            }
            RunEventKind::ApprovalDecided {
                tool_call_id,
                approved,
                decision,
            } => RunEventKind::ApprovalDecided {
                tool_call_id,
                approved,
                decision: decision.map(|decision| self.approval_decision(decision)),
            },
            RunEventKind::ChildSpawned {
                child_run_id,
                agent,
                task,
            } => RunEventKind::ChildSpawned {
                child_run_id,
                agent,
                task: self.string(RedactionField::Task, task),
            },
            RunEventKind::ChildFinished {
                child_run_id,
                status,
                output,
            } => RunEventKind::ChildFinished {
                child_run_id,
                status,
                output: output.map(|value| self.string(RedactionField::Output, value)),
            },
            RunEventKind::RunPaused { reason } => RunEventKind::RunPaused {
                reason: self.string(RedactionField::Error, reason),
            },
            RunEventKind::RunCancelled { reason } => RunEventKind::RunCancelled {
                reason: self.string(RedactionField::Error, reason),
            },
            RunEventKind::RunResumed { reason } => RunEventKind::RunResumed {
                reason: self.string(RedactionField::Error, reason),
            },
            RunEventKind::RunClaimed {
                worker,
                fence,
                expires_at_ms,
            } => RunEventKind::RunClaimed {
                worker: self.string(RedactionField::Error, worker),
                fence,
                expires_at_ms,
            },
            RunEventKind::RecoveryDataIncomplete { reason } => {
                RunEventKind::RecoveryDataIncomplete {
                    reason: self.string(RedactionField::Error, reason),
                }
            }
            RunEventKind::RunFinished {
                output,
                tool_calls,
                tokens,
            } => RunEventKind::RunFinished {
                output: self.string(RedactionField::Output, output),
                tool_calls,
                tokens,
            },
            RunEventKind::RunFailed { error } => RunEventKind::RunFailed {
                error: self.string(RedactionField::Error, error),
            },
            RunEventKind::Custom { name, payload } => RunEventKind::Custom {
                name,
                payload: self.json(RedactionField::Custom, payload),
            },
        }
    }

    fn action(&self, action: AgentAction) -> AgentAction {
        let tool_input = match action.tool_input {
            ToolInput::String { value } => ToolInput::String {
                value: self.string(RedactionField::Input, value),
            },
            ToolInput::Object { value } => ToolInput::Object {
                value: self.json(RedactionField::Input, value),
            },
        };
        AgentAction {
            tool: action.tool,
            tool_input,
            log: self.string(RedactionField::Output, action.log),
            tool_call_id: action.tool_call_id,
            server_executed: action.server_executed,
        }
    }

    fn approval_decision(
        &self,
        decision: crate::approval::ApprovalDecision,
    ) -> crate::approval::ApprovalDecision {
        use crate::approval::ApprovalDecision;
        match decision {
            ApprovalDecision::Allow => ApprovalDecision::Allow,
            ApprovalDecision::Deny { reason } => ApprovalDecision::Deny {
                reason: self.string(RedactionField::Error, reason),
            },
            ApprovalDecision::Modify { arguments, note } => ApprovalDecision::Modify {
                arguments: self.json(RedactionField::Input, arguments),
                note: self.string(RedactionField::Error, note),
            },
        }
    }

    fn string(&self, field: RedactionField, value: String) -> String {
        let value = match &self.redactor {
            Some(redactor) => redactor.redact(field, &value),
            None => value,
        };
        truncate(value, self.retention.max_payload_chars)
    }

    fn json(&self, field: RedactionField, value: Value) -> Value {
        let value = match &self.redactor {
            Some(redactor) => redactor.redact_json(field, value),
            None => value,
        };
        match self.retention.max_payload_chars {
            Some(limit) => match value {
                Value::String(text) => Value::String(truncate(text, Some(limit))),
                Value::Array(items) => Value::Array(
                    items
                        .into_iter()
                        .map(|item| truncate_json(item, Some(limit)))
                        .collect(),
                ),
                Value::Object(map) => Value::Object(
                    map.into_iter()
                        .map(|(key, item)| (key, truncate_json(item, Some(limit))))
                        .collect(),
                ),
                other => other,
            },
            None => value,
        }
    }
}

fn truncate_json(value: Value, limit: Option<usize>) -> Value {
    match value {
        Value::String(text) => Value::String(truncate(text, limit)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| truncate_json(item, limit))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, item)| (key, truncate_json(item, limit)))
                .collect(),
        ),
        other => other,
    }
}

fn truncate(value: String, limit: Option<usize>) -> String {
    let Some(limit) = limit else {
        return value;
    };
    let limit = limit.max(1);
    if value.chars().count() <= limit {
        return value;
    }
    let mut truncated: String = value.chars().take(limit).collect();
    truncated.push_str("...[truncated]");
    truncated
}
