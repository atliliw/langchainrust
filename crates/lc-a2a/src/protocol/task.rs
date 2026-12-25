use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::message::A2AMessage;
use super::part::A2AArtifact;

/// Task lifecycle status.
///
/// Serialized using the wire names from the A2A v0.3 specification
/// (`input-required`, `auth-required`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskStatus {
    /// Task has been submitted but not yet started.
    #[serde(rename = "TASK_STATE_SUBMITTED", alias = "submitted")]
    Submitted,
    /// Task is currently being processed.
    #[serde(rename = "TASK_STATE_WORKING", alias = "working")]
    Working,
    /// Task requires additional input from the user.
    #[serde(rename = "TASK_STATE_INPUT_REQUIRED", alias = "input-required")]
    InputRequired,
    /// Task completed successfully.
    #[serde(rename = "TASK_STATE_COMPLETED", alias = "completed")]
    Completed,
    /// Task failed.
    #[serde(rename = "TASK_STATE_FAILED", alias = "failed")]
    Failed,
    /// Task was cancelled.
    ///
    /// Serializes as `cancelled` (A2A spec). The single-`l` American spelling
    /// `canceled` is accepted on receive so we stay interoperable with clients
    /// that spell it that way (B7 wire-compat fix).
    #[serde(
        rename = "TASK_STATE_CANCELED",
        alias = "cancelled",
        alias = "canceled"
    )]
    Cancelled,
    /// Task was rejected by the agent (e.g. refused work).
    #[serde(rename = "TASK_STATE_REJECTED", alias = "rejected")]
    Rejected,
    /// Task requires authentication before it can proceed.
    #[serde(rename = "TASK_STATE_AUTH_REQUIRED", alias = "auth-required")]
    AuthRequired,
    /// Task expired before reaching a terminal state.
    #[serde(rename = "expired", alias = "TASK_STATE_EXPIRED")]
    Expired,
}

impl TaskStatus {
    /// Whether a task in this status may legally transition to `target`.
    ///
    /// This is the A2A task lifecycle state machine:
    ///
    /// ```text
    ///               ┌──────────────┐
    ///               ▼              │
    /// auth-required ─┐            working ──→ completed
    ///                │             │  ├──→ failed
    /// submitted ─────┼─→ working ──┘  ├──→ input-required ──→ working
    ///    │           │                └──→ cancelled
    ///    ├──→ rejected
    ///    ├──→ cancelled
    ///    └──→ expired
    /// ```
    ///
    /// Terminal states (`completed`, `failed`, `cancelled`, `rejected`,
    /// `expired`) have no outgoing transitions.
    pub fn can_transition_to(&self, target: &TaskStatus) -> bool {
        use TaskStatus::*;
        matches!(
            (self, target),
            (Submitted, Working)
                | (Submitted, Rejected)
                | (Submitted, Cancelled)
                | (Submitted, Expired)
                | (Working, Completed)
                | (Working, Failed)
                | (Working, InputRequired)
                | (Working, AuthRequired)
                | (Working, Cancelled)
                | (Working, Expired)
                | (InputRequired, Working)
                | (InputRequired, Cancelled)
                | (InputRequired, Expired)
                | (AuthRequired, Submitted)
                // B4 (0.26.0): the state-machine diagram above shows
                // `auth-required ──→ working`, but `can_transition_to` lacked
                // that edge — an agent/hook that set a task to `auth-required`
                // (e.g. after supplying missing credentials in-band) could then
                // never legally resume, dead-locking until TTL. Align the code
                // with the documented diagram.
                | (AuthRequired, Working)
                | (AuthRequired, Expired)
        )
    }

    /// Whether this status is terminal (no further transitions allowed).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            TaskStatus::Completed
                | TaskStatus::Failed
                | TaskStatus::Cancelled
                | TaskStatus::Rejected
                | TaskStatus::Expired
        )
    }
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TaskStatus::Submitted => "TASK_STATE_SUBMITTED",
            TaskStatus::Working => "TASK_STATE_WORKING",
            TaskStatus::InputRequired => "TASK_STATE_INPUT_REQUIRED",
            TaskStatus::Completed => "TASK_STATE_COMPLETED",
            TaskStatus::Failed => "TASK_STATE_FAILED",
            TaskStatus::Cancelled => "TASK_STATE_CANCELED",
            TaskStatus::Rejected => "TASK_STATE_REJECTED",
            TaskStatus::AuthRequired => "TASK_STATE_AUTH_REQUIRED",
            TaskStatus::Expired => "expired",
        };
        f.write_str(s)
    }
}

/// A unit of work in the A2A protocol.
///
/// # Wire shape
///
/// Serializes to the A2A spec task object:
///
/// ```json
/// {
///   "kind": "task",
///   "id": "t-1",
///   "contextId": "ctx-1",
///   "status": { "state": "working", "timestamp": "...", "message": {} },
///   "history": [ ... ],
///   "artifacts": [ ... ]
/// }
/// ```
///
/// The legacy flat `status: "working"` string (and the legacy top-level
/// `message` / `messages` fields) is still accepted on deserialize, so
/// pre-spec peers and persisted tasks keep loading.
#[derive(Debug, Clone)]
pub struct A2ATask {
    /// Unique task identifier.
    pub id: String,
    /// The message that initiated this task.
    ///
    /// Kept for single-message compatibility; the full history lives in
    /// [`messages`](A2ATask::messages) and always starts with this message.
    pub message: A2AMessage,
    /// Current status of the task.
    pub status: TaskStatus,
    /// Identifier of the caller/organization that created this task (P1-4).
    ///
    /// Used for ownership authorization: `tasks/get`/`tasks/cancel` from a
    /// different caller are rejected with a `403`-style error.
    pub owner: Option<String>,
    /// Tenant id bound to the task when multi-tenant principals are used.
    ///
    /// Legacy tasks created in single-tenant mode have `None`; a validated
    /// `lc_core::Principal` stamps both `owner` (subject) and `tenant_id`.
    pub tenant_id: Option<String>,
    /// Full message history for multi-turn dialogue (P2-2).
    ///
    /// The first element is the initiating message (equal to [`message`](Self::message));
    /// subsequent turns are appended by `tasks/send` with a `taskId`. The
    /// chain is invoked over this whole history for continued tasks.
    pub messages: Vec<A2AMessage>,
    /// Wire `contextId`, grouping tasks that belong to the same conversation.
    pub context_id: Option<String>,
    /// Additional message attached to the current status (`status.message`),
    /// e.g. the prompt behind `input-required`.
    pub status_message: Option<A2AMessage>,
    /// ISO-8601 timestamp of the last status transition
    /// (`status.timestamp`).
    pub status_timestamp: Option<String>,
    /// Artifacts produced by this task (spec `artifacts`).
    pub artifacts: Vec<A2AArtifact>,
}

impl A2ATask {
    /// Create a new task with `Submitted` status.
    pub fn new(id: impl Into<String>, message: A2AMessage) -> Self {
        let id = id.into();
        Self {
            messages: vec![message.clone()],
            id,
            message,
            status: TaskStatus::Submitted,
            owner: None,
            tenant_id: None,
            context_id: None,
            status_message: None,
            status_timestamp: None,
            artifacts: Vec::new(),
        }
    }

    /// Set the task status.
    pub fn with_status(mut self, status: TaskStatus) -> Self {
        self.status = status;
        self
    }

    /// Set the task owner (P1-4).
    pub fn with_owner(mut self, owner: impl Into<String>) -> Self {
        self.owner = Some(owner.into());
        self
    }

    /// Set the task tenant id (multi-tenant principals).
    pub fn with_tenant_id(mut self, tenant_id: impl Into<String>) -> Self {
        self.tenant_id = Some(tenant_id.into());
        self
    }

    /// Bind task ownership from the shared `lc_core` principal model.
    pub fn with_principal(mut self, principal: &lc_core::Principal) -> Self {
        self.owner = Some(principal.subject.clone());
        self.tenant_id = Some(principal.tenant_id.clone());
        self
    }

    /// Append a message to the multi-turn history (P2-2).
    pub fn push_message(&mut self, msg: A2AMessage) {
        self.messages.push(msg);
    }

    /// The full message history for this task (P2-2).
    ///
    /// Guaranteed to be non-empty and to start with the initiating message.
    /// Borrows the in-memory history when populated; falls back to a
    /// single-element owned history for tasks deserialized from an
    /// old single-message wire payload.
    pub fn message_history(&self) -> std::borrow::Cow<'_, [A2AMessage]> {
        if self.messages.is_empty() {
            std::borrow::Cow::Owned(vec![self.message.clone()])
        } else {
            std::borrow::Cow::Borrowed(&self.messages)
        }
    }

    /// Set the wire `contextId`.
    pub fn with_context_id(mut self, context_id: impl Into<String>) -> Self {
        self.context_id = Some(context_id.into());
        self
    }

    /// Attach a message to the current status (`status.message`).
    pub fn with_status_message(mut self, message: A2AMessage) -> Self {
        self.status_message = Some(message);
        self
    }

    /// Set the `status.timestamp` (ISO-8601).
    pub fn with_status_timestamp(mut self, timestamp: impl Into<String>) -> Self {
        self.status_timestamp = Some(timestamp.into());
        self
    }

    /// Append an artifact produced by this task.
    pub fn push_artifact(&mut self, artifact: A2AArtifact) {
        self.artifacts.push(artifact);
    }

    /// Set the artifacts produced by this task.
    pub fn with_artifacts(mut self, artifacts: Vec<A2AArtifact>) -> Self {
        self.artifacts = artifacts;
        self
    }
}

/// The spec `status` object.
struct StatusObject<'a> {
    state: TaskStatus,
    timestamp: &'a Option<String>,
    message: &'a Option<A2AMessage>,
}

impl Serialize for StatusObject<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("state", &self.state)?;
        if let Some(timestamp) = self.timestamp {
            map.serialize_entry("timestamp", timestamp)?;
        }
        if let Some(message) = self.message {
            map.serialize_entry("message", message)?;
        }
        map.end()
    }
}

impl Serialize for A2ATask {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("kind", "task")?;
        map.serialize_entry("id", &self.id)?;
        if let Some(context_id) = &self.context_id {
            map.serialize_entry("contextId", context_id)?;
        }
        map.serialize_entry(
            "status",
            &StatusObject {
                state: self.status,
                timestamp: &self.status_timestamp,
                message: &self.status_message,
            },
        )?;
        map.serialize_entry("history", &*self.message_history())?;
        map.serialize_entry("artifacts", &self.artifacts)?;
        // `owner` is a langchainrust extension used for authorization; keep it
        // on the wire so older peers (and the server's own round-trip) retain it.
        if let Some(owner) = &self.owner {
            map.serialize_entry("owner", owner)?;
        }
        if let Some(tenant_id) = &self.tenant_id {
            map.serialize_entry("tenantId", tenant_id)?;
        }
        map.end()
    }
}

/// Untagged `status`: accepts the spec object and the legacy flat string.
#[derive(Deserialize)]
#[serde(untagged)]
enum StatusWire {
    Object {
        state: TaskStatus,
        #[serde(default)]
        timestamp: Option<String>,
        #[serde(default)]
        message: Option<A2AMessage>,
    },
    Legacy(TaskStatus),
}

/// Deserialization helper for both wire generations.
#[derive(Deserialize)]
struct A2ATaskWire {
    #[serde(default)]
    id: String,
    #[serde(default, rename = "contextId")]
    context_id: Option<String>,
    #[serde(default)]
    status: Option<StatusWire>,
    #[serde(default)]
    history: Vec<A2AMessage>,
    #[serde(default)]
    artifacts: Vec<A2AArtifact>,
    #[serde(default)]
    owner: Option<String>,
    #[serde(default, rename = "tenantId")]
    tenant_id: Option<String>,
    // Legacy fields (pre-parts, single-message shape).
    #[serde(default)]
    message: Option<A2AMessage>,
    #[serde(default)]
    messages: Vec<A2AMessage>,
}

impl<'de> Deserialize<'de> for A2ATask {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = A2ATaskWire::deserialize(deserializer)?;

        let (status, status_timestamp, status_message) = match wire.status {
            Some(StatusWire::Object {
                state,
                timestamp,
                message,
            }) => (state, timestamp, message),
            Some(StatusWire::Legacy(state)) => (state, None, None),
            None => (TaskStatus::Submitted, None, None),
        };

        // Prefer the spec `history`; fall back to the legacy `messages` array,
        // then to the single legacy `message`.
        let history = if !wire.history.is_empty() {
            wire.history
        } else {
            wire.messages
        };

        let message = wire
            .message
            .or_else(|| history.first().cloned())
            .unwrap_or_else(|| A2AMessage::user(""));
        // `messages` is the multi-turn history only; when it is empty,
        // `message_history()` falls back to the single `message`.

        Ok(Self {
            id: wire.id,
            message,
            status,
            owner: wire.owner,
            tenant_id: wire.tenant_id,
            messages: history,
            context_id: wire.context_id,
            status_message,
            status_timestamp,
            artifacts: wire.artifacts,
        })
    }
}
