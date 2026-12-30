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
    /// The task was cancelled before completion.
    #[serde(rename = "cancelled")]
    Cancelled,
    /// The task is waiting for additional input from the client.
    #[serde(rename = "input_required")]
    InputRequired,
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
    #[serde(rename = "requestId", alias = "request_id")]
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
    #[serde(rename = "requestId", alias = "request_id")]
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

impl UpdateTaskParams {
    /// Parse the keyed 2026-07-28 form-response contract. The provider receives
    /// the entire action and content, including explicit decline/cancel.
    pub(crate) fn from_keyed(params: &Value) -> Result<Self, MCPError> {
        let bad = || MCPError::invalid_params("invalid keyed form response or taskId");
        if params.get("id").is_some() {
            return Err(bad());
        }
        let id = params["taskId"].as_str().ok_or_else(bad)?.to_owned();
        let mut input_responses = Vec::new();
        for (key, value) in params["inputResponses"].as_object().ok_or_else(bad)? {
            match value["action"].as_str() {
                Some("accept") if value["content"].is_object() => {}
                Some("decline" | "cancel") if value.get("content").is_none() => {}
                _ => return Err(bad()),
            }
            input_responses.push(TaskInputResponse {
                request_id: key.clone(),
                value: Some(value.clone()),
                error: None,
            });
        }
        let update = Self {
            id,
            input_responses,
        };
        update.validate()?;
        Ok(update)
    }

    /// Validates the basic wire shape before handing responses to a provider.
    ///
    /// Rejects an empty response list, an empty task/request id, a response
    /// that carries neither `value` nor `error` (or an empty error text), and
    /// duplicate request ids within the same batch.
    pub fn validate(&self) -> Result<(), MCPError> {
        if self.id.trim().is_empty() {
            return Err(MCPError::invalid_params(
                "tasks/update requires a non-empty `id`",
            ));
        }
        if self.input_responses.is_empty() {
            return Err(MCPError::invalid_params(
                "tasks/update requires a non-empty `inputResponses` array",
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for response in &self.input_responses {
            if response.request_id.trim().is_empty() {
                return Err(MCPError::invalid_params(
                    "inputResponses entry has an empty request id",
                ));
            }
            let has_value = response.value.is_some();
            let has_error = response
                .error
                .as_deref()
                .is_some_and(|error| !error.trim().is_empty());
            if !has_value && !has_error {
                return Err(MCPError::invalid_params(format!(
                    "input response '{}' must carry either a value or a non-empty error",
                    response.request_id
                )));
            }
            if !seen.insert(response.request_id.as_str()) {
                return Err(MCPError::invalid_params(format!(
                    "duplicate input response for request id '{}'",
                    response.request_id
                )));
            }
        }
        Ok(())
    }
}

/// A `tools/call` result that returns a task handle instead of an inline result.
///
/// The 2026-07-28 Tasks extension uses `resultType`, `taskId` and a string
/// status at the top level; older nested responses are still accepted by
/// [`TaskCallResult::parse`] so existing providers keep working.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskCallResult {
    /// Discriminator; `"task"` when the tool created a task.
    #[serde(rename = "resultType")]
    pub result_type: String,
    /// Task handle encoded at the top level on the current wire.
    #[serde(flatten)]
    pub task: TaskCallHandle,
}

/// The task identity and state normalized from a `tools/call` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskCallHandle {
    /// Task id.
    #[serde(rename = "taskId")]
    pub task_id: String,
    /// String lifecycle status.
    pub status: String,
}

impl<'de> Deserialize<'de> for TaskCallResult {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Self::parse(&value).ok_or_else(|| serde::de::Error::custom("invalid MCP task result"))
    }
}

impl TaskCallResult {
    /// Parses the flat extension result and existing nested preview or legacy results.
    pub fn parse(value: &Value) -> Option<Self> {
        if value["isError"] == true {
            return None;
        }
        if value.get("resultType").and_then(Value::as_str) == Some("task") {
            let task = match value.get("task") {
                Some(nested)
                    if nested.is_object()
                        && value.get("taskId").is_none()
                        && value.get("status").is_none() =>
                {
                    nested
                }
                Some(_) => return None,
                None => value,
            };
            let task_id = task
                .get("taskId")
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())?
                .to_string();
            let status = task.get("status").and_then(Value::as_str)?.to_string();
            return Some(Self {
                result_type: "task".to_string(),
                task: TaskCallHandle { task_id, status },
            });
        }
        // Legacy shape: an object with an id AND an explicit nested
        // `status.state` (or `task.status.state`). Also accepts a task object
        // (`taskId`/`id` plus string status or `status.state`) as returned by
        // modern cancel responses. A plain synchronous result that merely
        // happens to contain an `id` field is not a task handle.
        let legacy_task = value.get("task");
        let task_id = value
            .get("taskId")
            .and_then(Value::as_str)
            .or_else(|| value.get("id").and_then(Value::as_str))
            .or_else(|| {
                legacy_task
                    .and_then(|task| task.get("taskId").or_else(|| task.get("id")))
                    .and_then(Value::as_str)
            })?
            .to_string();
        // String status is accepted only for an explicit task object
        // (`taskId` at top level or nested under `task`); a plain result with
        // `id` + `status: "running"` is not a task handle.
        let explicit_task_object = value.get("taskId").is_some() || legacy_task.is_some();
        let status_value = value
            .get("status")
            .or_else(|| legacy_task.and_then(|task| task.get("status")));
        let status = status_value
            .and_then(|status| {
                status.get("state").and_then(Value::as_str).or_else(|| {
                    if explicit_task_object {
                        status.as_str()
                    } else {
                        None
                    }
                })
            })
            .map(str::to_string)?;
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
    #[serde(rename = "protocolVersion", alias = "protocol_version")]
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
    #[serde(rename = "shippingLabel", alias = "shipping_label")]
    pub shipping_label: ShippingLabel,
    /// When the task's status last changed (RFC 3339).
    #[serde(
        default,
        rename = "lastUpdated",
        alias = "last_updated",
        skip_serializing_if = "Option::is_none"
    )]
    pub last_updated: Option<String>,
    /// Whether a mid-flight/interrupted task can be resumed.
    #[serde(default)]
    pub restorable: bool,
    /// `auto` = server picks the executor; `interactive` = human assist needed.
    #[serde(
        default,
        rename = "runnerChoice",
        alias = "runner_choice",
        skip_serializing_if = "Option::is_none"
    )]
    pub runner_choice: Option<String>,
    /// When the task is scheduled to run, if deferred (RFC 3339).
    #[serde(
        default,
        rename = "scheduledForTime",
        alias = "scheduled_for_time",
        skip_serializing_if = "Option::is_none"
    )]
    pub scheduled_for_time: Option<String>,
    /// Extensions bag carried verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Value>,
}

impl TaskResponse {
    /// Convert the provider snapshot to a 2026-07-28 task. The provider
    /// supplies createdAt, optional ttlMs, pollIntervalMs and final result in
    /// extensions. Do not fabricate timestamps or successful tool output.
    pub fn to_task_snapshot(&self) -> Result<Value, MCPError> {
        use serde_json::json;
        let malformed = || MCPError::new(-32603, "incomplete task provider snapshot");
        let ext = self.extensions.as_ref().ok_or_else(malformed)?;
        let created = ext["createdAt"].as_str().ok_or_else(malformed)?;
        let updated = self
            .last_updated
            .as_deref()
            .or_else(|| ext["lastUpdatedAt"].as_str())
            .ok_or_else(malformed)?;
        let state = self.status.state;
        let status = match state {
            TaskState::Queued | TaskState::Running => "working",
            other => other.wire_name(),
        };
        let mut out = json!({"resultType":"complete","taskId":self.id,"status":status,
            "createdAt":created,"lastUpdatedAt":updated,"ttlMs":ext["ttlMs"]});
        if let Some(ms) = ext.get("pollIntervalMs") {
            out["pollIntervalMs"] = ms.as_u64().ok_or_else(malformed)?.into();
        }
        match state {
            TaskState::InputRequired=>{
                let mut inputs=serde_json::Map::new();
                for question in &self.status.input_requests {
                    if question.request_id.is_empty() || inputs.contains_key(&question.request_id){return Err(malformed())}
                    let schema=question.schema.clone().unwrap_or_else(||json!({"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}));
                    inputs.insert(question.request_id.clone(),json!({"method":"elicitation/create","params":{
                        "mode":"form","message":question.prompt,"requestedSchema":schema}}));
                }
                if inputs.is_empty(){return Err(malformed())}
                out["inputRequests"]=Value::Object(inputs);
            }
            TaskState::Completed=>{
                if !ext["result"].is_object(){return Err(malformed())}
                out["result"]=ext["result"].clone();
            }
            TaskState::Failed=>out["error"]=ext.get("error").cloned().unwrap_or_else(||json!({"code":-32603,"message":self.status.reason.as_deref().unwrap_or("task failed")})),
            _=>{}
        }
        Ok(out)
    }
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

/// Authenticated caller context passed to [`TaskProvider`] operations.
///
/// The server maps verified authentication claims to `principal` (issuer as
/// tenant id, subject as principal id) and passes the transport session id.
/// Providers must reject unknown or cross-tenant task ids.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TaskCallContext {
    /// Verified caller principal, when authentication is enabled.
    pub principal: Option<lc_core::Principal>,
    /// Transport session id, when present.
    pub session: Option<String>,
}

impl TaskCallContext {
    /// Builds a caller context.
    pub fn new(principal: Option<lc_core::Principal>, session: Option<String>) -> Self {
        Self { principal, session }
    }

    /// Tenant id of the verified principal, when present.
    pub fn tenant_id(&self) -> Option<&str> {
        self.principal
            .as_ref()
            .map(|principal| principal.tenant_id.as_str())
    }
}

/// Task provider: once a server registers, `tasks/get` / `tasks/cancel` have a
/// data source. An unregistered server still answers `tasks/*` with
/// `method_not_found` (an honest boundary).
#[async_trait]
pub trait TaskProvider: Send + Sync {
    /// Opt in an already registered tool to async creation when the client
    /// advertises the Tasks extension. Synchronous dispatch remains the default.
    fn accepts_tool(&self, _name: &str) -> bool {
        false
    }

    /// Authorize, durably register and start a tool task. Implementations must
    /// scope any client idempotency key by authenticated caller, tool and input.
    /// An error never triggers a second, synchronous invocation.
    async fn start_tool_with_context(
        &self,
        _name: &str,
        _arguments: &Value,
        _idempotency_key: Option<&str>,
        _caller: &TaskCallContext,
    ) -> Result<TaskResponse, MCPError> {
        Err(MCPError::method_not_found())
    }

    /// Whether this provider enforces the authenticated caller context carried
    /// by [`TaskCallContext`] (the `*_with_context` methods).
    ///
    /// The default is `false` for 0.36 providers that only implement the
    /// legacy context-free methods. When a caller carries an authenticated
    /// principal, the server refuses `tasks/get|cancel|update` against a
    /// provider that does not declare support instead of silently dropping
    /// tenant isolation. Context-aware providers must override this to return
    /// `true`.
    fn supports_tenant_context(&self) -> bool {
        false
    }

    /// Polls a task by id, returning its current status and shipping label.
    ///
    /// This legacy entry point has no authenticated caller context. External
    /// providers built against 0.36 only need to implement this method;
    /// context-aware providers override [`Self::get_task_with_context`].
    async fn get_task(&self, id: &str) -> Result<TaskResponse, MCPError>;

    /// Context-aware poll used by the server. The default delegates to
    /// [`Self::get_task`] for backward compatibility; multi-tenant providers
    /// should override it and reject cross-tenant task ids using `caller`.
    async fn get_task_with_context(
        &self,
        id: &str,
        caller: &TaskCallContext,
    ) -> Result<TaskResponse, MCPError> {
        let _ = caller;
        self.get_task(id).await
    }

    /// Cancels a task by id. Returns `true` when the task was running/queued
    /// and is now cancelled; `false` when it is already finished.
    ///
    /// Providers that do not support cancellation can leave this default (an
    /// explicit unsupported error) rather than pretending to cancel.
    async fn cancel_task(&self, id: &str) -> Result<bool, MCPError> {
        let _ = id;
        Err(MCPError::method_not_found())
    }

    /// Context-aware cancel used by the server. Defaults to the legacy
    /// [`Self::cancel_task`] method.
    async fn cancel_task_with_context(
        &self,
        id: &str,
        caller: &TaskCallContext,
    ) -> Result<bool, MCPError> {
        let _ = caller;
        self.cancel_task(id).await
    }

    /// Applies mid-flight input responses from `tasks/update` (legacy entry
    /// point without caller context).
    ///
    /// Providers must reject a response whose request id does not belong to the
    /// task/tenant and must make duplicate submissions idempotent so a retried
    /// response does not trigger the side effect twice.
    async fn update_task_input(
        &self,
        id: &str,
        responses: &[TaskInputResponse],
    ) -> Result<TaskResponse, MCPError> {
        let _ = (id, responses);
        Err(MCPError::method_not_found())
    }

    /// Context-aware update used by the server. Defaults to the legacy
    /// [`Self::update_task_input`] method.
    async fn update_task_input_with_context(
        &self,
        id: &str,
        responses: &[TaskInputResponse],
        caller: &TaskCallContext,
    ) -> Result<TaskResponse, MCPError> {
        let _ = caller;
        self.update_task_input(id, responses).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn task_state_wire_values() {
        // Append new states after the variants shipped in 0.36.
        assert_eq!(TaskState::Cancelled as usize, 4);
        assert_eq!(
            serde_json::to_value(TaskState::InputRequired).unwrap(),
            Value::String("input_required".into())
        );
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
    fn task_keyed_response_requires_explicit_form_actions() {
        let raw = serde_json::json!({"taskId":"a","inputResponses":{"z":{"action":"decline"},"b":{"action":"accept","content":{"x":2}}}});
        let update = UpdateTaskParams::from_keyed(&raw).unwrap();
        assert_eq!(update.input_responses.len(), 2);
        let mut invalid = raw.clone();
        invalid["inputResponses"]["z"] = true.into();
        assert!(UpdateTaskParams::from_keyed(&invalid).is_err());
        invalid = raw;
        invalid["id"] = "other".into();
        assert!(UpdateTaskParams::from_keyed(&invalid).is_err());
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
        let mut current = resp.clone();
        current.extensions = Some(
            serde_json::json!({"createdAt":"2026-01-01T00:00:00Z","lastUpdatedAt":"2026-01-01T00:01:00Z","pollIntervalMs":250}),
        );
        let snapshot = current.to_task_snapshot().unwrap();
        assert_eq!(snapshot["taskId"], "t-1");
        assert_eq!(snapshot["status"], "working");
        assert_eq!(snapshot["pollIntervalMs"], 250);
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["type"], "task");
        assert_eq!(json["status"]["state"], "running");
        assert_eq!(json["shippingLabel"]["method"], "tasks/get");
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
        assert_eq!(json["inputRequests"][0]["requestId"], "q1");
        let legacy_input: TaskInputRequest =
            serde_json::from_value(json!({"request_id": "old", "prompt": "p"})).unwrap();
        assert_eq!(legacy_input.request_id, "old");

        let modern = json!({"resultType":"task","taskId":"t-9","status":"input_required"});
        let preview =
            json!({"resultType":"task","task":{"taskId":"t-9","status":"input_required"}});
        let parsed = TaskCallResult::parse(&modern).unwrap();
        assert_eq!(parsed.task.task_id, "t-9");
        assert_eq!(parsed.task.status, "input_required");
        assert_eq!(TaskCallResult::parse(&preview), Some(parsed.clone()));
        assert_eq!(serde_json::to_value(&parsed).unwrap(), modern);
        assert_eq!(
            serde_json::from_value::<TaskCallResult>(preview).unwrap(),
            parsed
        );
        assert!(TaskCallResult::parse(&json!({
            "resultType":"task","taskId":"t-9","status":"working",
            "task":{"taskId":"different","status":"working"}
        }))
        .is_none());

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
    #[test]
    fn plain_result_with_id_is_not_parsed_as_a_task() {
        assert!(TaskCallResult::parse(&json!({"id": "row-1"})).is_none());
        assert!(TaskCallResult::parse(&json!({"id": "row-1", "status": "running"})).is_none());
        assert!(
            TaskCallResult::parse(&json!({"content": [{"type": "text", "text": "ok"}]})).is_none()
        );
        let legacy =
            TaskCallResult::parse(&json!({"id": "t-1", "status": {"state": "input_required"}}))
                .expect("legacy task handle");
        assert_eq!(legacy.task.task_id, "t-1");
        assert_eq!(legacy.task.status, "input_required");
    }

    #[test]
    fn update_task_params_validate_rejects_bad_shapes() {
        let empty = UpdateTaskParams {
            id: "t-1".to_string(),
            input_responses: Vec::new(),
        };
        assert!(empty.validate().is_err());
        let missing_value = UpdateTaskParams {
            id: "t-1".to_string(),
            input_responses: vec![TaskInputResponse {
                request_id: "q1".to_string(),
                value: None,
                error: None,
            }],
        };
        assert!(missing_value.validate().is_err());
        let duplicate = UpdateTaskParams {
            id: "t-1".to_string(),
            input_responses: vec![
                TaskInputResponse {
                    request_id: "q1".to_string(),
                    value: Some(Value::String("a".into())),
                    error: None,
                },
                TaskInputResponse {
                    request_id: "q1".to_string(),
                    value: Some(Value::String("b".into())),
                    error: None,
                },
            ],
        };
        assert!(duplicate.validate().is_err());
        let empty_id = UpdateTaskParams {
            id: "t-1".to_string(),
            input_responses: vec![TaskInputResponse {
                request_id: " ".to_string(),
                value: Some(Value::String("a".into())),
                error: None,
            }],
        };
        assert!(empty_id.validate().is_err());
        let ok = UpdateTaskParams {
            id: "t-1".to_string(),
            input_responses: vec![TaskInputResponse {
                request_id: "q1".to_string(),
                value: Some(Value::String("a".into())),
                error: None,
            }],
        };
        assert!(ok.validate().is_ok());
    }
}
