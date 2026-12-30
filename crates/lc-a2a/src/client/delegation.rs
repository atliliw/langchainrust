//! Restartable A2A branch bindings. Persist the binding alongside the parent
//! checkpoint. Only authenticated host configuration selects the endpoint,
//! tenant, subscription and capabilities. A push is a wake hint, not evidence.
use super::{A2AClient, A2AError, A2AMessage, A2ATask, TaskPushNotification, TaskStatus};
use crate::protocol::AgentCapabilities;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Host-selected observation strategy. Polling is always the reconciliation path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observation {
    /// A preconfigured authenticated push subscriber.
    Push,
    /// A host-owned stream that can be reconnected independently.
    Stream,
    /// Periodic tasks/get.
    Poll,
}

/// The durable identity of one branch of one parent plan.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Branch {
    /// Authenticated tenant.
    pub tenant: String,
    /// Parent run ID.
    pub parent: String,
    /// Branch name.
    pub branch: String,
    /// Fresh attempt number when re-delegating.
    pub attempt: u64,
    /// Goal revision which authorized this branch.
    pub goal: u64,
}

/// A remote task associated with a local branch. Never stores credentials.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Delegation {
    branch: Branch,
    #[serde(default)]
    v1: bool,
    endpoint: String,
    task: String,
    context: Option<String>,
    owner: Option<String>,
    status: TaskStatus,
    last_digest: Option<String>,
    // Bind the first observation of each (ID, content) to its original
    // goal. Older checkpoints lack this history and require host review.
    // v1 keys included annotations and cannot be migrated from a hash alone.
    // Ignore those maps on restore instead of upgrading old evidence.
    #[serde(default, rename = "artifact_goals_v2")]
    artifact_goals: Option<BTreeMap<String, u64>>,
}

/// A snapshot retains provenance even when the parent no longer accepts it.
#[derive(Debug)]
pub struct ObservationResult {
    /// Bound identity when sent.
    pub branch: Branch,
    /// Current remote state and artifacts.
    pub snapshot: A2ATask,
    /// First observed origin for each entry in snapshot.artifacts, in order.
    /// None means a legacy checkpoint lacked the necessary provenance.
    pub artifact_origins: Vec<Option<Branch>>,
    /// False for unchanged snapshots after reconnect.
    pub changed: bool,
    /// A successful, current snapshot may be submitted for business validation.
    pub eligible: bool,
}

fn v1_message(message: &A2AMessage) -> Result<serde_json::Value, A2AError> {
    use crate::protocol::A2APart;
    use serde_json::json;
    if !matches!(message.role.as_str(), "user" | "ROLE_USER") {
        return Err(A2AError::Parse("delegation requires user role".into()));
    }
    let mut parts = Vec::new();
    for part in &message.parts {
        parts.push(match part {
            A2APart::Text { text } => json!({"text":text}),
            A2APart::Data { data } => json!({"data":data}),
            A2APart::File { .. } => {
                return Err(A2AError::Parse("v1 file delegation is not enabled".into()))
            }
        })
    }
    if parts.is_empty() {
        if message.content.is_empty() {
            return Err(A2AError::Parse("empty A2A message".into()));
        }
        parts.push(json!({"text":message.content}));
    }
    let mut wire = json!({"role":"ROLE_USER","messageId":message.message_id,"parts":parts});
    if let Some(task) = &message.task_id {
        wire["taskId"] = json!(task)
    }
    if let Some(context) = &message.context_id {
        if context.trim().is_empty() {
            return Err(A2AError::Parse("empty A2A context ID".into()));
        }
        wire["contextId"] = json!(context)
    }
    Ok(wire)
}

impl Delegation {
    fn validate_destination(client: &A2AClient, branch: &Branch) -> Result<(), A2AError> {
        let url = reqwest::Url::parse(&client.base_url)
            .map_err(|_| A2AError::Parse("invalid A2A endpoint".into()))?;
        if !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || !matches!(url.scheme(), "http" | "https")
            || [&branch.tenant, &branch.parent, &branch.branch]
                .iter()
                .any(|v| v.trim().is_empty())
        {
            return Err(A2AError::Parse(
                "unscoped branch or unsafe persisted A2A endpoint".into(),
            ));
        }
        Ok(())
    }

    /// Submit a new v1 child once after host authorization. The caller must
    /// reserve a stable message ID and persist the returned binding. An
    /// ambiguous transport error requires verification, never blind resubmission.
    pub async fn start_v1(
        client: &A2AClient,
        branch: Branch,
        message: A2AMessage,
        message_id: &str,
    ) -> Result<(Self, ObservationResult), A2AError> {
        Self::validate_destination(client, &branch)?;
        if message_id.trim().is_empty() || message.task_id.is_some() {
            return Err(A2AError::Parse(
                "a new branch needs a fresh message with a stable id".into(),
            ));
        }
        let message = message.with_message_id(message_id);
        let id = client.alloc_id();
        let req = client.with_context(super::A2ARequest::new(
            id,
            "SendMessage",
            Some(serde_json::json!({"message":v1_message(&message)?})),
        ));
        let response = client.post_request(req).await?;
        if response.id != id {
            return Err(A2AError::Parse("mismatched A2A response ID".into()));
        }
        let task = client.task_from_response(response)?;
        // An explicit conversation is part of the request identity. Validate
        // it before recording even the first artifact or issuing a binding.
        if message.context_id.is_some() && message.context_id != task.context_id {
            return Err(A2AError::Parse("mismatched A2A context ID".into()));
        }
        let mut binding = Self::bind(client, branch.clone(), &task)?.with_v1();
        let first = binding.apply(&branch, task)?;
        Ok((binding, first))
    }

    /// Record an acknowledged task before waiting. Reuse the same attempt and
    /// stable message ID at creation if the remote contracts for deduplication.
    pub fn bind(client: &A2AClient, branch: Branch, task: &A2ATask) -> Result<Self, A2AError> {
        Self::validate_destination(client, &branch)?;
        if task.id.trim().is_empty()
            || task
                .context_id
                .as_ref()
                .is_some_and(|v| v.trim().is_empty())
            || task.tenant_id.as_ref().is_some_and(|v| v != &branch.tenant)
        {
            return Err(A2AError::Parse("invalid delegation identity".into()));
        }
        let mut bound = Self {
            branch,
            v1: false,
            endpoint: client.base_url.clone(),
            task: task.id.clone(),
            context: task.context_id.clone(),
            owner: task.owner.clone(),
            status: task.status,
            last_digest: None,
            artifact_goals: Some(BTreeMap::new()),
        };
        bound.record_artifacts(task)?;
        Ok(bound)
    }

    fn record_artifacts(&mut self, task: &A2ATask) -> Result<Vec<Option<Branch>>, A2AError> {
        let Some(history) = self.artifact_goals.as_mut() else {
            return Ok(vec![None; task.artifacts.len()]);
        };
        task.artifacts
            .iter()
            .map(|artifact| {
                // Changing annotations alone must not promote obsolete evidence.
                use crate::protocol::Part;
                let mut parts = artifact.parts.clone();
                for part in &mut parts {
                    match part {
                        Part::Text { metadata, .. } => *metadata = None,
                        Part::Data { data, metadata } => {
                            *metadata = None;
                            // Also stable with serde_json's preserve_order feature.
                            data.sort_all_objects();
                        }
                        Part::File { file, metadata } => {
                            *metadata = None;
                            file.metadata = None;
                            // The resource or inline content identifies the file.
                            file.name.clear();
                            file.mime_type.clear();
                            file.size = None;
                        }
                    }
                }
                let encoded = serde_json::to_vec(&(artifact.artifact_id(), &parts))
                    .map_err(|e| A2AError::Parse(e.to_string()))?;
                let key = format!("{:x}", Sha256::digest(encoded));
                let goal = *history.entry(key).or_insert(self.branch.goal);
                Ok(Some(Branch {
                    goal,
                    ..self.branch.clone()
                }))
            })
            .collect()
    }
    /// Use the v1 PascalCase JSON-RPC contract when advertised by the peer.
    /// Never switches wire formats after a failed mutation.
    pub fn with_v1(mut self) -> Self {
        self.v1 = true;
        self
    }
    async fn v1_call(
        &self,
        client: &A2AClient,
        method: &str,
        params: serde_json::Value,
    ) -> Result<A2ATask, A2AError> {
        let id = client.alloc_id();
        let req = client.with_context(super::A2ARequest::new(id, method, Some(params)));
        let response = client.post_request(req).await?;
        if response.id != id {
            return Err(A2AError::Parse("mismatched A2A response ID".into()));
        }
        client.task_from_response(response)
    }

    /// Select push only after the host configured a verified receiver.
    pub fn observation(
        caps: &AgentCapabilities,
        verified_push: bool,
        stream_available: bool,
    ) -> Observation {
        if caps.push_notifications && verified_push {
            Observation::Push
        } else if caps.streaming && stream_available {
            Observation::Stream
        } else {
            Observation::Poll
        }
    }
    /// Scope a notification after authenticating the sender at the host.
    pub fn matches_hint(
        &self,
        verified_endpoint: &str,
        tenant: &str,
        hint: &TaskPushNotification,
    ) -> bool {
        self.endpoint == verified_endpoint
            && self.branch.tenant == tenant
            && hint.id() == self.task
            && hint
                .context_id()
                .is_none_or(|ctx| Some(ctx) == self.context.as_deref())
    }
    fn check(&self, client: &A2AClient, current: &Branch) -> Result<(), A2AError> {
        if self.endpoint != client.base_url
            || self.branch.tenant != current.tenant
            || self.branch.parent != current.parent
            || self.branch.branch != current.branch
        {
            return Err(A2AError::Parse("wrong A2A branch or endpoint".into()));
        }
        Ok(())
    }
    fn apply(&mut self, current: &Branch, task: A2ATask) -> Result<ObservationResult, A2AError> {
        if self.task != task.id
            || self.context != task.context_id
            || self.owner != task.owner
            || task
                .tenant_id
                .as_ref()
                .is_some_and(|t| t != &self.branch.tenant)
            || (self.status.is_terminal() && self.status != task.status)
        {
            return Err(A2AError::Parse(
                "remote A2A identity changed or terminal state regressed".into(),
            ));
        }
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&task).map_err(|e| A2AError::Parse(e.to_string()))?)
        );
        let artifact_origins = self.record_artifacts(&task)?;
        let eligible = current == &self.branch
            && task.status == TaskStatus::Completed
            && artifact_origins
                .iter()
                .all(|origin| origin.as_ref() == Some(current));
        let changed = self.last_digest.as_ref() != Some(&digest);
        self.last_digest = Some(digest);
        self.status = task.status;
        Ok(ObservationResult {
            branch: self.branch.clone(),
            snapshot: task,
            changed,
            artifact_origins,
            eligible,
        })
    }
    /// Poll on a timer, authenticated push, stream loss, or checkpoint reload.
    /// Never creates or resubmits the task.
    pub async fn reconcile(
        &mut self,
        client: &A2AClient,
        current: &Branch,
    ) -> Result<ObservationResult, A2AError> {
        self.check(client, current)?;
        let task = if self.v1 {
            self.v1_call(client, "GetTask", serde_json::json!({"id":self.task}))
                .await?
        } else {
            client.get_task(&self.task).await?
        };
        self.apply(current, task)
    }
    /// Refresh first, then reconnect to a host-provided same-origin stream if
    /// the original branch is still active. A failed reconnect falls back to polling.
    pub async fn reconnect(
        &mut self,
        client: &A2AClient,
        current: &Branch,
        stream_path: &str,
    ) -> Result<(ObservationResult, Option<super::A2ASseStream>), A2AError> {
        if !stream_path.starts_with('/')
            || stream_path.starts_with("//")
            || stream_path.contains(['\\', '#', '?'])
            || stream_path.split('/').any(|s| s == "..")
        {
            return Err(A2AError::Parse("invalid host stream path".into()));
        }
        let snapshot = self.reconcile(client, current).await?;
        let stream = if current == &self.branch && !self.status.is_terminal() {
            client
                .connect_sse(&format!("{}{stream_path}", self.endpoint))
                .await
                .ok()
        } else {
            None
        };
        Ok((snapshot, stream))
    }
    /// Send an answer to an open question. Mid-flight instructions require
    /// explicit peer capability; unsupported updates never start a fallback task.
    pub async fn update(
        &mut self,
        client: &A2AClient,
        current: &Branch,
        answer: A2AMessage,
        message_id: &str,
        can_steer: bool,
    ) -> Result<ObservationResult, A2AError> {
        self.check(client, current)?;
        if current.attempt != self.branch.attempt
            || answer.task_id.as_ref().is_some_and(|t| t != &self.task)
            || (answer.context_id.is_some() && answer.context_id != self.context)
            || current.goal < self.branch.goal
            || (current.goal != self.branch.goal && !can_steer)
            || self.status.is_terminal()
            || message_id.trim().is_empty()
            || (self.status != TaskStatus::InputRequired && !can_steer)
        {
            return Err(A2AError::Parse("stale or unsupported branch update".into()));
        }
        let mut answer = answer.with_task_id(&self.task).with_message_id(message_id);
        answer.context_id = self.context.clone();
        let task = if self.v1 {
            self.v1_call(
                client,
                "SendMessage",
                serde_json::json!({"message":v1_message(&answer)?}),
            )
            .await?
        } else {
            client
                .resume_task_with_message_id(&self.task, answer, message_id)
                .await?
        };
        let result = self.apply(current, task)?;
        // Only the response to this targeted update, while the peer still
        // has work in progress, can advance the branch to a new goal. A
        // concurrently completed old artifact remains ineligible.
        if current.goal > self.branch.goal && !self.status.is_terminal() {
            self.branch.goal = current.goal;
            return Ok(ObservationResult {
                branch: self.branch.clone(),
                ..result
            });
        }
        Ok(result)
    }
    /// Send cancellation only to the exact selected branch. On refusal or
    /// response loss, query the actual task and return the original error too.
    pub async fn cancel(
        &mut self,
        client: &A2AClient,
        current: &Branch,
    ) -> Result<(ObservationResult, Option<A2AError>), A2AError> {
        self.check(client, current)?;
        if current != &self.branch {
            return Err(A2AError::Parse("stale cancellation".into()));
        }
        if self.status.is_terminal() {
            return Ok((self.reconcile(client, current).await?, None));
        }
        let response = if self.v1 {
            self.v1_call(client, "CancelTask", serde_json::json!({"id":self.task}))
                .await
        } else {
            client.cancel_task(&self.task).await
        };
        match response {
            Ok(task) => Ok((self.apply(current, task)?, None)),
            Err(error) => Ok((self.reconcile(client, current).await?, Some(error))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn branch() -> Branch {
        Branch {
            tenant: "org".into(),
            parent: "p".into(),
            branch: "one".into(),
            attempt: 1,
            goal: 1,
        }
    }
    fn task() -> A2ATask {
        A2ATask::new("task", A2AMessage::user("inspect"))
            .with_context_id("ctx")
            .with_tenant_id("org")
    }
    #[tokio::test]
    async fn restored_delegation_rejects_foreign_events_updates_and_old_artifacts() {
        let client = A2AClient::new("https://example.test").unwrap();
        let initial = Delegation::bind(&client, branch(), &task()).unwrap();
        let mut binding: Delegation =
            serde_json::from_value(serde_json::to_value(initial).unwrap()).unwrap();
        let hint = TaskPushNotification::status("task", TaskStatus::Working);
        assert!(binding.matches_hint("https://example.test", "org", &hint));
        assert!(!binding.matches_hint("https://example.test", "other", &hint));
        let mut other = branch();
        other.branch = "two".into();
        assert!(binding.cancel(&client, &other).await.is_err());
        assert!(binding
            .update(&client, &branch(), A2AMessage::user("change"), "id", false)
            .await
            .is_err());
        let mut revised = branch();
        revised.goal += 1;
        let complete = task().with_status(TaskStatus::Completed);
        let saved = binding.apply(&revised, complete.clone()).unwrap();
        assert!(saved.changed && !saved.eligible);
        assert!(!binding.apply(&revised, complete).unwrap().changed);
        assert!(binding.apply(&revised, task()).is_err());
    }
    #[test]
    fn transports_are_negotiated() {
        let caps = AgentCapabilities {
            streaming: true,
            push_notifications: true,
            ..Default::default()
        };
        assert_eq!(
            Delegation::observation(&caps, false, false),
            Observation::Poll
        );
        assert_eq!(
            Delegation::observation(&caps, false, true),
            Observation::Stream
        );
        assert_eq!(
            Delegation::observation(&caps, true, true),
            Observation::Push
        );
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn disconnected_stream_and_refused_cancel_only_reconcile_existing_task() {
        use axum::{extract::State, routing::post, Json, Router};
        use serde_json::{json, Value};
        use std::sync::{Arc, Mutex};
        type Log = Arc<Mutex<Vec<String>>>;
        async fn rpc(State(log): State<Log>, Json(r): Json<Value>) -> Json<Value> {
            assert_eq!(r["params"]["id"], "task");
            log.lock()
                .unwrap()
                .push(r["method"].as_str().unwrap().into());
            if r["method"] == "CancelTask" {
                return Json(
                    json!({"jsonrpc":"2.0","id":r["id"],"error":{"code":-32001,"message":"already running"}}),
                );
            }
            assert_eq!(r["method"], "GetTask");
            Json(
                json!({"jsonrpc":"2.0","id":r["id"],"result":task().with_status(TaskStatus::Working)}),
            )
        }
        let calls = Log::default();
        let app = Router::new()
            .route("/", post(rpc))
            .with_state(calls.clone());
        let sock = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = A2AClient::with_http_client(
            format!("http://{}", sock.local_addr().unwrap()),
            reqwest::Client::new(),
        );
        let server = tokio::spawn(async move { axum::serve(sock, app).await.unwrap() });
        let mut binding = Delegation::bind(&client, branch(), &task())
            .unwrap()
            .with_v1();
        let (first, stream) = binding
            .reconnect(&client, &branch(), "/offline")
            .await
            .unwrap();
        assert!(first.changed && stream.is_none());
        let (snapshot, err) = binding.cancel(&client, &branch()).await.unwrap();
        assert!(err.is_some() && !snapshot.changed);
        assert_eq!(snapshot.snapshot.status, TaskStatus::Working);
        assert_eq!(*calls.lock().unwrap(), ["GetTask", "CancelTask", "GetTask"]);
        server.abort();
    }
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn accumulated_artifacts_keep_first_goal_across_update_and_restart() {
        use crate::protocol::A2AArtifact;
        use axum::{routing::post, Json, Router};
        use serde_json::{json, Value};
        async fn peer(Json(r): Json<Value>) -> Json<Value> {
            let snapshot = match r["method"].as_str().unwrap() {
                "SendMessage" => task().with_status(TaskStatus::Working),
                "GetTask" => task()
                    .with_status(TaskStatus::Completed)
                    .with_artifacts(vec![
                        A2AArtifact::new(vec![crate::protocol::Part::text_with_metadata(
                            "old",
                            json!({"timestamp": 2}),
                        )])
                        .with_artifact_id("a"),
                        A2AArtifact::text("b", "new"),
                    ]),
                _ => panic!("unexpected method"),
            };
            Json(json!({"jsonrpc":"2.0","id":r["id"],"result":{"task":snapshot}}))
        }
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = A2AClient::with_http_client(
            format!("http://{}", socket.local_addr().unwrap()),
            reqwest::Client::new(),
        );
        let server = tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(peer)))
                .await
                .unwrap()
        });
        let first = task()
            .with_status(TaskStatus::Working)
            .with_artifacts(vec![A2AArtifact::text("a", "old")]);
        let mut binding = Delegation::bind(&client, branch(), &first)
            .unwrap()
            .with_v1();
        let mut revised = branch();
        revised.goal += 1;
        binding
            .update(&client, &revised, A2AMessage::user("revise"), "edit", true)
            .await
            .unwrap();
        let mut binding: Delegation =
            serde_json::from_slice(&serde_json::to_vec(&binding).unwrap()).unwrap();
        let merged = binding.reconcile(&client, &revised).await.unwrap();
        assert!(!merged.eligible);
        assert_eq!(
            merged.artifact_origins,
            vec![Some(branch()), Some(revised.clone())]
        );
        let changed = task()
            .with_status(TaskStatus::Completed)
            .with_artifacts(vec![A2AArtifact::text("a", "replacement")]);
        assert!(binding.apply(&revised, changed).unwrap().eligible);
        let mut old = serde_json::to_value(binding).unwrap();
        let map = old.as_object_mut().unwrap();
        let history = map.remove("artifact_goals_v2").unwrap();
        map.insert("artifact_goals".into(), history);
        let mut legacy: Delegation = serde_json::from_value(old).unwrap();
        assert!(!legacy.reconcile(&client, &revised).await.unwrap().eligible);
        server.abort();
    }
    #[test]
    fn annotations_cannot_reassign_text_file_or_structured_evidence() {
        use crate::protocol::{A2AArtifact, FilePart, Part};
        use serde_json::json;
        let client = A2AClient::new("https://example.test").unwrap();
        let file = FilePart::new("file", "text/plain").with_uri("https://example.test/doc");
        let first = task().with_artifacts(vec![
            A2AArtifact::text("text", "old"),
            A2AArtifact::new(vec![Part::file(file.clone())]).with_artifact_id("file"),
            A2AArtifact::new(vec![Part::data(json!({"a":1,"b":2}))]).with_artifact_id("data"),
        ]);
        let mut binding = Delegation::bind(&client, branch(), &first).unwrap();
        let mut revised = branch();
        revised.goal += 1;
        binding.branch = revised.clone();
        let meta = json!({"timestamp":2});
        let completed = task()
            .with_status(TaskStatus::Completed)
            .with_artifacts(vec![
                A2AArtifact::text("text", "old"),
                A2AArtifact::new(vec![Part::File {
                    file: file.with_metadata(meta.clone()).with_size(5),
                    metadata: Some(meta.clone()),
                }])
                .with_artifact_id("file"),
                A2AArtifact::new(vec![Part::data_with_metadata(json!({"b":2,"a":1}), meta)])
                    .with_artifact_id("data"),
            ]);
        let observation = binding.apply(&revised, completed).unwrap();
        assert!(!observation.eligible);
        assert_eq!(observation.artifact_origins, vec![Some(branch()); 3]);
    }
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn v1_start_validates_requested_context_before_recording_artifacts() {
        use crate::protocol::A2AArtifact;
        use axum::{routing::post, Json, Router};
        use serde_json::{json, Value};

        async fn peer(Json(req): Json<Value>) -> Json<Value> {
            let msg = &req["params"]["message"];
            let mut remote = A2ATask::new("remote", A2AMessage::user("report"))
                .with_tenant_id("org")
                .with_status(TaskStatus::Completed)
                .with_artifacts(vec![A2AArtifact::text("x", "report")]);
            let expected = match msg["messageId"].as_str().unwrap() {
                "allocate" => {
                    assert!(msg.get("contextId").is_none());
                    Some("B")
                }
                "missing" => None,
                "different" => Some("B"),
                "matching" => Some("A"),
                _ => panic!("unexpected request"),
            };
            if msg["messageId"] != "allocate" {
                assert_eq!(msg["contextId"], "A");
            }
            if let Some(ctx) = expected {
                remote = remote.with_context_id(ctx);
            }
            Json(json!({"jsonrpc":"2.0","id":req["id"],"result":{"task":remote}}))
        }
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = A2AClient::with_http_client(
            format!("http://{}", socket.local_addr().unwrap()),
            reqwest::Client::new(),
        );
        let server = tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(peer)))
                .await
                .unwrap()
        });
        for id in ["missing", "different"] {
            let result = Delegation::start_v1(
                &client,
                branch(),
                A2AMessage::user("new").with_context_id("A"),
                id,
            )
            .await;
            assert!(matches!(result, Err(A2AError::Parse(e)) if e.contains("context ID")));
        }
        for (id, msg, context) in [
            (
                "matching",
                A2AMessage::user("new").with_context_id("A"),
                "A",
            ),
            ("allocate", A2AMessage::user("new"), "B"),
        ] {
            let (binding, observed) = Delegation::start_v1(&client, branch(), msg, id)
                .await
                .unwrap();
            assert_eq!(binding.context.as_deref(), Some(context));
            assert!(observed.eligible);
        }
        server.abort();
    }
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn v1_start_and_targeted_update_keep_context_and_goal() {
        use axum::{routing::post, Json, Router};
        use serde_json::{json, Value};
        async fn peer(Json(r): Json<Value>) -> Json<Value> {
            assert_eq!(r["method"], "SendMessage");
            let msg = &r["params"]["message"];
            assert_eq!(msg["role"], "ROLE_USER");
            assert!(msg["parts"][0]["text"].is_string());
            assert!(msg.get("content").is_none());
            assert!(msg["parts"][0].get("kind").is_none());
            match msg["messageId"].as_str().unwrap() {
                "first" => assert!(msg.get("taskId").is_none()),
                "change" => {
                    assert_eq!(msg["taskId"], "task");
                    assert_eq!(msg["contextId"], "ctx");
                }
                _ => panic!("unknown message id"),
            }
            Json(
                json!({"jsonrpc":"2.0","id":r["id"],"result":{"task":task().with_status(TaskStatus::Working)}}),
            )
        }
        let app = Router::new().route("/", post(peer));
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = A2AClient::with_http_client(
            format!("http://{}", socket.local_addr().unwrap()),
            reqwest::Client::new(),
        );
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let (mut binding, _) =
            Delegation::start_v1(&client, branch(), A2AMessage::user("inspect"), "first")
                .await
                .unwrap();
        for answer in [
            A2AMessage::user("edit").with_context_id("foreign"),
            A2AMessage::user("edit").with_task_id("other"),
        ] {
            assert!(matches!(
                binding
                    .update(&client, &branch(), answer, "wrong", true)
                    .await,
                Err(A2AError::Parse(_))
            ));
        }
        let mut revised = branch();
        revised.goal = 2;
        assert!(binding
            .update(&client, &revised, A2AMessage::user("edit"), "change", false)
            .await
            .is_err());
        let ack = binding
            .update(&client, &revised, A2AMessage::user("edit"), "change", true)
            .await
            .unwrap();
        assert_eq!(ack.branch, revised);
        assert!(binding
            .update(&client, &branch(), A2AMessage::user("stale"), "stale", true)
            .await
            .is_err());
        server.abort();
    }
    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn revised_question_can_be_cancelled_after_reload() {
        use axum::{routing::post, Json, Router};
        use serde_json::{json, Value};
        async fn peer(Json(r): Json<Value>) -> Json<Value> {
            let status = match r["method"].as_str().unwrap() {
                "SendMessage" => TaskStatus::InputRequired,
                "CancelTask" => {
                    assert_eq!(r["params"]["id"], "task");
                    TaskStatus::Cancelled
                }
                _ => panic!("unexpected peer method"),
            };
            Json(json!({"jsonrpc":"2.0","id":r["id"],"result":{"task":task().with_status(status)}}))
        }
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = A2AClient::with_http_client(
            format!("http://{}", socket.local_addr().unwrap()),
            reqwest::Client::new(),
        );
        let server = tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(peer)))
                .await
                .unwrap()
        });
        let mut binding =
            Delegation::bind(&client, branch(), &task().with_status(TaskStatus::Working))
                .unwrap()
                .with_v1();
        let mut current = branch();
        current.goal += 1;
        let update = binding
            .update(&client, &current, A2AMessage::user("edit"), "change", true)
            .await
            .unwrap();
        assert_eq!(update.branch, current);
        assert!(!update.eligible);
        let mut binding: Delegation =
            serde_json::from_slice(&serde_json::to_vec(&binding).unwrap()).unwrap();
        assert!(binding.cancel(&client, &branch()).await.is_err());
        let (confirmed, error) = binding.cancel(&client, &current).await.unwrap();
        assert!(error.is_none());
        assert_eq!(confirmed.snapshot.status, TaskStatus::Cancelled);
        server.abort();
    }
    #[test]
    fn v1_task_preserves_untagged_input_and_artifact_parts() {
        use serde_json::json;
        let msg: A2AMessage = serde_json::from_value(
            json!({"role":"ROLE_AGENT","messageId":"m","parts":[{"text":"which region?"}]}),
        )
        .unwrap();
        assert_eq!(msg.text(), "which region?");
        let artifact: crate::protocol::A2AArtifact = serde_json::from_value(
            json!({"artifactId":"a","parts":[{"text":"summary"},{"data":{"rows":2}}]}),
        )
        .unwrap();
        assert_eq!(artifact.parts[0].as_text(), Some("summary"));
        assert!(serde_json::from_value::<A2AMessage>(
            json!({"role":"ROLE_AGENT","parts":[{"text":"x","data":{}}]})
        )
        .is_err());
    }
}
