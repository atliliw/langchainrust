//! MCP Tasks extension — durable handles for long-running operations (T3).
//!
//! The spec's Tasks extension lets a server hand a client a durable task handle
//! instead of a one-shot answer, so genuinely long work (a batch job, an agent
//! run) can be polled with `tasks/get` and cancelled with `tasks/cancel` rather
//! than blocking a request for its whole lifetime. A tool call may echo a task
//! object back; the client then polls that handle for completion.
//!
//! This module supplies the wire types plus a [`TaskProvider`] a server
//! registers. Consistent with every other MCP surface here, an unregistered
//! server still answers `tasks/*` with `method_not_found` (an honest boundary,
//! not a silent pretend).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::MCPError;

/// Lifecycle state of a server-side task (spec field `status.state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskState {
    /// The task is waiting to run.
    #[serde(rename = "queued")]
    Queued,
    /// The task is executing.
    #[serde(rename = "running")]
    Running,
    /// The task finished successfully.
    #[serde(rename = "completed")]
    Completed,
    /// The task failed; a `reason` may accompany it.
    #[serde(rename = "failed")]
    Failed,
    /// The task is waiting for additional input from the client.
    #[serde(rename = "input_required")]
    InputRequired,
    /// The task was cancelled before completion.
    #[serde(rename = "cancelled")]
    Cancelled,
}

impl TaskState {
    /// Maps the MCP task state to the shared neutral progress phase.
    pub fn progress_phase(&self) -> lc_core::AgentProgressPhase {
        use lc_core::AgentProgressPhase;
        match self {
            Self::Queued => AgentProgressPhase::Queued,
            Self::Running => AgentProgressPhase::Running,
            Self::InputRequired => AgentProgressPhase::WaitingInput,
            Self::Completed => AgentProgressPhase::Succeeded,
            Self::Failed => AgentProgressPhase::Failed,
            Self::Cancelled => AgentProgressPhase::Cancelled,
        }
    }

    /// Raw MCP wire label (`queued`, `input_required`, ...).
    pub fn wire_name(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::InputRequired => "input_required",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One mid-flight input request carried by a task status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskInputRequest {
    /// Stable request id used to match the later response.
    pub request_id: String,
    /// Human-readable prompt.
    pub prompt: String,
    /// Optional JSON schema for the expected answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
}

/// One response submitted through `tasks/update`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskInputResponse {
    /// Request id being answered.
    pub request_id: String,
    /// Answer value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// Error text when the client rejected the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// `tasks/update` request parameters for sending `inputResponses`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateTaskParams {
    /// Task id.
    pub id: String,
    /// Answers keyed by request id.
    #[serde(rename = "inputResponses", default)]
    pub input_responses: Vec<TaskInputResponse>,
}

/// A `tools/call` result that returns a task handle instead of an inline result.
///
/// The 2026-07-28 Tasks extension uses `resultType` and a `task.taskId` plus a
/// string status; the older nested `status.state` shape is still accepted by
/// [`TaskCallResult::parse`] so existing providers keep working.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskCallResult {
    /// Discriminator; `"task"` when the tool created a task.
    #[serde(rename = "resultType")]
    pub result_type: String,
    /// Task handle.
    pub task: TaskCallHandle,
}

/// The `task` object inside a task-returning `tools/call` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskCallHandle {
    /// Task id.
    #[serde(rename = "taskId")]
    pub task_id: String,
    /// String lifecycle status.
    pub status: String,
}

impl TaskCallResult {
    /// Parses either the new (`resultType` + `task.taskId` + string status) or
    /// legacy (`id` + nested `status.state`) shape.
    pub fn parse(value: &Value) -> Option<Self> {
        if value.get("resultType").and_then(Value::as_str) == Some("task") {
            let task = value.get("task")?;
            let task_id = task.get("taskId").and_then(Value::as_str)?.to_string();
            let status = task.get("status").and_then(Value::as_str)?.to_string();
            return Some(Self {
                result_type: "task".to_string(),
                task: TaskCallHandle { task_id, status },
            });
        }
        let task_id = value
            .get("id")
            .and_then(Value::as_str)
            .or_else(|| {
                value
                    .get("task")
                    .and_then(|task| task.get("id"))
                    .and_then(Value::as_str)
            })?
            .to_string();
        let status = value
            .get("status")
            .and_then(|status| status.get("state").and_then(Value::as_str))
            .unwrap_or("unknown")
            .to_string();
        Some(Self {
            result_type: "task".to_string(),
            task: TaskCallHandle { task_id, status },
        })
    }
}

/// The `status` object field of a task: a lifecycle state plus `extensions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskStatus {
    /// Lifecycle state of the task.
    pub state: TaskState,
    /// Optional provider-specific metadata (e.g. a failure `reason`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Mid-flight input requests when the task is `input_required`.
    #[serde(
        rename = "inputRequests",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub input_requests: Vec<TaskInputRequest>,
    /// Extensions bag carried verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Value>,
}

impl TaskStatus {
    /// Builds a shared progress row while preserving the raw MCP state.
    pub fn progress_view(&self, task_id: impl Into<String>) -> lc_core::TaskProgressView {
        lc_core::TaskProgressView {
            task_id: task_id.into(),
            source: lc_core::ProgressSource::McpTask,
            phase: self.state.progress_phase(),
            raw_status: self.state.wire_name().to_string(),
            detail: self.reason.clone().or_else(|| {
                self.input_requests
                    .first()
                    .map(|request| request.prompt.clone())
            }),
            artifact_count: 0,
        }
    }
}

/// Tells a client how to continue fetching a task (`shipping_label`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShippingLabel {
    /// The method to call to continue (e.g. `tasks/get`).
    pub method: String,
    /// The protocol version the shipping label is valid for.
    pub protocol_version: String,
}

/// `tasks/get` request parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GetTaskParams {
    /// The opaque task id issued by the server.
    pub id: String,
}

/// The full task object returned by `tasks/get`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResponse {
    /// Opaque task id.
    pub id: String,
    /// Human-readable title of the task.
    pub title: String,
    /// Task lifecycle status.
    pub status: TaskStatus,
    /// Discriminator; always `"task"` on the wire.
    #[serde(rename = "type", default = "default_task_kind")]
    pub kind: String,
    /// How the client continues polling — `tasks/get` at the server's version.
    pub shipping_label: ShippingLabel,
    /// When the task's status last changed (RFC 3339).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
    /// Whether a mid-flight/interrupted task can be resumed.
    #[serde(default)]
    pub restorable: bool,
    /// `auto` = server picks the executor; `interactive` = human assist needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner_choice: Option<String>,
    /// When the task is scheduled to run, if deferred (RFC 3339).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_for_time: Option<String>,
    /// Extensions bag carried verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Value>,
}

fn default_task_kind() -> String {
    "task".to_string()
}

/// `tasks/cancel` request parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CancelTaskParams {
    /// The opaque task id to cancel.
    pub id: String,
}

/// Task provider: once a server registers, `tasks/get` / `tasks/cancel` have a
/// data source. An unregistered server still answers `tasks/*` with
/// `method_not_found` (an honest boundary).
#[async_trait]
pub trait TaskProvider: Send + Sync {
    /// Polls a task by id, returning its current status and shipping label.
    /// Returns an error when the id is unknown.
    async fn get_task(&self, id: &str) -> Result<TaskResponse, MCPError>;

    /// Cancels a task by id. Returns `true` when the task was running/queued
    /// and is now cancelled; `false` when it is already finished.
    ///
    /// Providers that do not support cancellation can leave this default (an
    /// explicit unsupported error) rather than pretending to cancel.
    async fn cancel_task(&self, id: &str) -> Result<bool, MCPError> {
        let _ = id;
        Err(MCPError::method_not_found())
    }

    /// Applies mid-flight input responses from `tasks/update`.
    ///
    /// Providers must reject a response whose request id does not belong to the
    /// task/tenant and must make duplicate submissions idempotent so a retried
    /// response does not trigger the side effect twice.
    async fn update_task_input(
        &self,
        _id: &str,
        _responses: &[TaskInputResponse],
    ) -> Result<TaskResponse, MCPError> {
        Err(MCPError::method_not_found())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn task_state_wire_values() {
        assert_eq!(
            serde_json::to_value(TaskState::Queued).unwrap(),
            Value::String("queued".into())
        );
        assert_eq!(
            serde_json::to_value(TaskState::Cancelled).unwrap(),
            Value::String("cancelled".into())
        );
        let running: TaskState = serde_json::from_value("running".into()).unwrap();
        assert_eq!(running, TaskState::Running);
    }

    #[test]
    fn task_response_roundtrip() {
        let resp = TaskResponse {
            id: "t-1".to_string(),
            title: "summarize log".to_string(),
            status: TaskStatus {
                state: TaskState::Running,
                reason: None,
                input_requests: Vec::new(),
                extensions: None,
            },
            kind: "task".to_string(),
            shipping_label: ShippingLabel {
                method: "tasks/get".to_string(),
                protocol_version: "2026-07-28".to_string(),
            },
            last_updated: None,
            restorable: false,
            runner_choice: Some("auto".to_string()),
            scheduled_for_time: None,
            extensions: None,
        };
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["type"], "task");
        assert_eq!(json["status"]["state"], "running");
        assert_eq!(json["shipping_label"]["method"], "tasks/get");
        let back: TaskResponse = serde_json::from_value(json).unwrap();
        assert_eq!(back.id, "t-1");
    }

    #[test]
    fn input_required_status_and_task_call_result_formats() {
        let status = TaskStatus {
            state: TaskState::InputRequired,
            reason: None,
            input_requests: vec![TaskInputRequest {
                request_id: "q1".to_string(),
                prompt: "which scope?".to_string(),
                schema: None,
            }],
            extensions: None,
        };
        let json = serde_json::to_value(&status).unwrap();
        assert_eq!(json["state"], "input_required");
        assert_eq!(json["inputRequests"][0]["request_id"], "q1");

        let modern = json!({
            "resultType": "task",
            "task": {"taskId": "t-9", "status": "input_required"}
        });
        let parsed = TaskCallResult::parse(&modern).unwrap();
        assert_eq!(parsed.task.task_id, "t-9");
        assert_eq!(parsed.task.status, "input_required");

        let legacy = json!({
            "id": "t-old",
            "status": {"state": "running"}
        });
        let parsed = TaskCallResult::parse(&legacy).unwrap();
        assert_eq!(parsed.task.task_id, "t-old");
        assert_eq!(parsed.task.status, "running");
    }

    #[test]
    fn failed_task_carries_reason() {
        let status = TaskStatus {
            state: TaskState::Failed,
            reason: Some("timeout".to_string()),
            input_requests: Vec::new(),
            extensions: None,
        };
        let json = serde_json::to_value(&status).unwrap();
        assert_eq!(json["state"], "failed");
        assert_eq!(json["reason"], "timeout");
    }

    #[test]
    fn mcp_task_states_map_to_shared_progress_and_keep_raw_status() {
        use lc_core::AgentProgressPhase;
        let cases = [
            (TaskState::Queued, AgentProgressPhase::Queued, "queued"),
            (TaskState::Running, AgentProgressPhase::Running, "running"),
            (
                TaskState::InputRequired,
                AgentProgressPhase::WaitingInput,
                "input_required",
            ),
            (
                TaskState::Completed,
                AgentProgressPhase::Succeeded,
                "completed",
            ),
            (TaskState::Failed, AgentProgressPhase::Failed, "failed"),
            (
                TaskState::Cancelled,
                AgentProgressPhase::Cancelled,
                "cancelled",
            ),
        ];
        for (state, phase, raw) in cases {
            let status = TaskStatus {
                state,
                reason: None,
                input_requests: Vec::new(),
                extensions: None,
            };
            let view = status.progress_view("task-1");
            assert_eq!(view.phase, phase);
            assert_eq!(view.raw_status, raw);
            assert_eq!(view.source, lc_core::ProgressSource::McpTask);
            assert_eq!(view.task_id, "task-1");
        }
    }
}
