//! One durable, explicitly configured MCP invocation per managed run.
//! Use a dedicated tenant-bound coordinator and a durable binding store.
//! The host selects and authorizes the tool and its arguments before submission.
use crate::managed::{ManagedTask, Next, Permit, Step, Wait};
use crate::mcp_tasks::{
    McpTaskBinding, McpTaskClient, McpTaskCoordinator, McpTaskError, McpTaskState, McpTaskStore,
};
use async_trait::async_trait;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::Arc;

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// One future poll per observation, even after a long outage. Never replay
// missed intervals or shorten the host's configured minimum.
fn fallback_poll(minimum: u64, task: &str, attempt: u64) -> (u64, u64) {
    let n = attempt.min(6);
    let ceiling = minimum.max(60_000);
    let base = minimum.saturating_mul(1 << n).min(ceiling);
    let spread = u64::from(Sha256::digest(task.as_bytes())[n as usize]);
    let delay = base.saturating_add(spread % (1 + base / 4));
    (delay.min(ceiling), (n + 1).min(6))
}

/// A single MCP invocation. Scheduling is delegated to RunService, never a
/// sleeping task. Pending questions use their original MCP request keys.
pub struct ManagedMcpTask<S: McpTaskStore, C: McpTaskClient> {
    coordinator: Arc<McpTaskCoordinator<S, C>>,
    tenant: String,
    service: String,
    fallback_ms: u64,
    pinned: Option<(String, String)>,
}
impl<S: McpTaskStore + 'static, C: McpTaskClient> ManagedMcpTask<S, C> {
    /// Bind a service and tenant, with a fallback interval for missing hints.
    pub fn new(
        coordinator: Arc<McpTaskCoordinator<S, C>>,
        tenant: impl Into<String>,
        service: impl Into<String>,
        fallback_ms: u64,
    ) -> Self {
        Self {
            pinned: coordinator.managed_identity(),
            coordinator,
            tenant: tenant.into(),
            service: service.into(),
            fallback_ms: fallback_ms.max(1),
        }
    }
    /// Stable local task key for inspecting prompts and remote evidence.
    pub fn task_key(&self, run_id: &str) -> String {
        format!(
            "{:x}",
            Sha256::digest(
                json!(["managed-v2", self.tenant, self.service, run_id, self.pinned]).to_string()
            )
        )
    }

    fn verify_identity(&self) -> Result<(), String> {
        if self.pinned.is_none() || self.pinned != self.coordinator.managed_identity() {
            return Err("managed MCP requires a stable client and store identity".into());
        }
        Ok(())
    }

    fn legacy_key(&self, run_id: &str) -> String {
        format!(
            "{:x}",
            Sha256::digest(
                json!([self.tenant, self.service, run_id])
                    .to_string()
                    .as_bytes()
            )
        )
    }
    async fn cancellation(
        &self,
        run_id: &str,
        tenant: Option<&str>,
        submit: bool,
    ) -> Result<String, String> {
        if tenant.is_some_and(|t| t != self.tenant) {
            return Err("MCP tenant mismatch".into());
        }
        self.verify_identity()?;
        let key = self.task_key(run_id);
        let Some(mut b) = self
            .coordinator
            .get(&key, &self.tenant, &self.service)
            .await
            .map_err(|e| e.to_string())?
        else {
            return Ok("unbound".into());
        };
        if b.run_id != run_id || b.step != 0 {
            return Err("MCP binding mismatch".into());
        }
        if !b.state.is_terminal() {
            if b.remote_task_id.is_none()
                && (b.create_claim.is_some() || b.state == McpTaskState::Unknown)
            {
                return Ok("unbound".into());
            }
            if b.expires_at_ms.is_some_and(|t| t <= now()) {
                return Ok("unknown".into());
            }
            // The scheduler may have attempted delivery before the create
            // response made the remote ID available. The durable CAS claim,
            // not the scheduler attempt counter, proves a send was attempted.
            if b.cancel_claim.is_none() {
                b = self
                    .coordinator
                    .cancel_once(&key, &self.tenant, &self.service)
                    .await
                    .map_err(|e| e.to_string())?;
            } else if b
                .updated_at_ms
                .saturating_add(b.poll_interval_ms.unwrap_or(self.fallback_ms))
                .max(
                    b.error
                        .as_deref()
                        .and_then(crate::mcp_tasks::throttle_until)
                        .unwrap_or_default(),
                )
                <= now()
            {
                b = self
                    .coordinator
                    .refresh(&key, &self.tenant, &self.service)
                    .await
                    .map_err(|e| e.to_string())?;
            } else {
                return Ok("pending".into());
            }
        }
        Ok(match b.state {
            McpTaskState::Cancelled => "cancelled",
            McpTaskState::Completed => "completed",
            McpTaskState::Failed => "failed",
            McpTaskState::Unknown => "unknown",
            _ if submit => "pending",
            McpTaskState::InputRequired => "input_required",
            McpTaskState::Running => "running",
            McpTaskState::Queued => "queued",
        }
        .into())
    }
    // The answer only authorizes another read of trusted state. Never
    // accept a user-supplied task ID, receipt or result as remote evidence.
    fn verification(key: &str, reason: &str) -> Next {
        Next::Wait(Wait::question(
            "mcp-verify",
            json!({"task":key,"verification":reason}),
        ))
    }

    // A crash can separate the binding CAS from the managed receipt. Close
    // only an operation for which this exact binding has independent evidence.
    async fn reconcile_receipts(ctx: &Step, b: &McpTaskBinding) -> Result<(), String> {
        let pending = ctx.unresolved_operations().await?;
        for operation in pending {
            if operation == "mcp-create" && (b.state.is_terminal() || b.remote_task_id.is_some()) {
                ctx.confirm(&operation, json!(b.task_id)).await?;
            } else if operation.starts_with("mcp-answer-") {
                for id in b.answered_requests.iter().chain(b.in_flight_inputs.keys()) {
                    if operation != format!("mcp-answer-{:x}", Sha256::digest(id.as_bytes())) {
                        continue;
                    }
                    if b.answered_requests.contains(id) {
                        ctx.confirm(&operation, json!(id)).await?;
                    } else if b.state.is_terminal() {
                        // A terminal outcome ends the need for a retry. It
                        // does not prove the peer used this specific answer.
                        ctx.confirm(&operation, json!({"terminal":b.state,"acknowledged":false}))
                            .await?;
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    fn verify_later(
        &self,
        b: &McpTaskBinding,
        retries: u64,
        error: Option<&str>,
    ) -> Result<Next, String> {
        if retries >= 4 {
            return Ok(Self::verification(&b.task_id, "read checks exhausted"));
        }
        let base = b
            .poll_interval_ms
            .unwrap_or(self.fallback_ms)
            .max(1)
            .saturating_mul(1 << retries);
        let jitter = u64::from(Sha256::digest(b.task_id.as_bytes())[retries as usize])
            % (1 + (base / 4).min(250));
        let delay = base.saturating_add(jitter);
        let mut wait = Wait::timer(delay, json!({"task":b.task_id,"checks":retries+1}));
        if let Some(until) = error.and_then(crate::mcp_tasks::throttle_until) {
            wait.due = wait.due.max(Some(until));
        }
        wait.deadline = b.expires_at_ms;
        Ok(Next::Wait(wait))
    }

    fn next(&self, b: McpTaskBinding) -> Result<Next, String> {
        self.next_poll(b, 0)
    }

    fn next_poll(&self, b: McpTaskBinding, attempt: u64) -> Result<Next, String> {
        if b.state.is_terminal() {
            if let Some(error) = b.error {
                return Err(error);
            }
            if b.state != McpTaskState::Completed {
                return Err(format!("MCP task {:?}", b.state));
            }
            return b
                .result
                .map(Next::Done)
                .ok_or_else(|| "completed MCP task has no result".into());
        }
        if b.expires_at_ms.is_some_and(|at| at <= now()) {
            return Ok(Self::verification(&b.task_id, "retention expired"));
        }
        if b.state == McpTaskState::Unknown {
            return Ok(Self::verification(&b.task_id, "unknown remote outcome"));
        }
        let mut pending = b.input_requests.iter().filter(|q| {
            !b.answered_requests.contains(&q.request_id)
                && !b.in_flight_inputs.contains_key(&q.request_id)
        });
        let mut wait = if let Some(q) = pending.next() {
            let mut wait = Wait::question(
                &q.request_id,
                json!({"task":b.task_id,"request":q.request_id}),
            );
            wait.alternate_keys = pending.map(|item| item.request_id.clone()).collect();
            wait
        } else {
            let (delay, polls) = match b.poll_interval_ms {
                Some(ms) => (ms.max(1), 0),
                None => fallback_poll(self.fallback_ms, &b.task_id, attempt),
            };
            Wait::timer(delay, json!({"task":b.task_id, "polls":polls}))
        };
        wait.deadline = b.expires_at_ms;
        Ok(Next::Wait(wait))
    }
}
#[async_trait]
impl<S: McpTaskStore + 'static, C: McpTaskClient + 'static> ManagedTask for ManagedMcpTask<S, C> {
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        self.verify_identity()?;
        let identity = &self.pinned;
        let data = serde_json::to_vec(&("mcp-v1", &self.tenant, &self.service, identity))
            .map_err(|_| "invalid managed MCP contract")?;
        Ok(Some(format!("{:x}", Sha256::digest(data))))
    }

    fn validate_action(&self, action: &crate::managed::Action) -> Result<(), String> {
        use crate::managed::Action;
        if matches!(action, Action::Append { .. } | Action::Revise { .. }) {
            return Err("fixed MCP tool arguments do not support goal edits".into());
        }
        Ok(())
    }
    async fn cancel_remote(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        self.cancellation(run_id, tenant, true).await
    }
    async fn reconcile_cancel(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        self.cancellation(run_id, tenant, false).await
    }
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.tenant.as_deref().is_some_and(|t| t != self.tenant) {
            return Err("MCP tenant mismatch".into());
        }
        self.verify_identity()?;
        let key = self.task_key(&ctx.run_id);
        let tenant = self.tenant.as_str();
        let service = self.service.as_str();
        let existing = self
            .coordinator
            .get(&key, tenant, service)
            .await
            .map_err(|e| e.to_string())?;
        if existing
            .as_ref()
            .is_some_and(|b| b.run_id != ctx.run_id || b.step != 0)
        {
            return Err("MCP binding mismatch".into());
        }
        if let Some(binding) = existing.as_ref() {
            Self::reconcile_receipts(&ctx, binding).await?;
            if binding.state.is_terminal() {
                return self.next(binding.clone());
            }
        }
        if ctx.expired
            || existing
                .as_ref()
                .and_then(|b| b.expires_at_ms)
                .is_some_and(|t| t <= now())
        {
            return Ok(Self::verification(&key, "retention expired"));
        }
        if !ctx.instructions.is_empty() {
            return Err("fixed MCP tool arguments require host review after a goal change".into());
        }
        if existing.is_none() {
            if self
                .coordinator
                .get(&self.legacy_key(&ctx.run_id), tenant, service)
                .await
                .map_err(|e| e.to_string())?
                .is_some()
            {
                return Err("legacy MCP binding requires independent verification".into());
            }
            if !ctx.checkpoint.is_null() && ctx.checkpoint.get("task").is_some() {
                return Ok(Self::verification(&key, "binding unavailable"));
            }
            let permit = ctx
                .reserve(
                    "mcp-create",
                    &json!([key, ctx.input, self.dispatch_identity()?]),
                )
                .await?;
            if permit != Permit::Send {
                return Ok(Self::verification(&key, "submission unconfirmed"));
            }
            let binding = match self
                .coordinator
                .start(&key, tenant, service, &ctx.run_id, 0)
                .await
            {
                Ok(binding) => binding,
                Err(_) => return Ok(Self::verification(&key, "submission unconfirmed")),
            };
            if binding.state != McpTaskState::Unknown {
                ctx.confirm("mcp-create", json!(key)).await?;
            }
            return self.next(binding);
        }
        let binding = existing.unwrap();
        if binding.remote_task_id.is_none()
            && (binding.create_claim.is_some() || binding.state == McpTaskState::Unknown)
        {
            return Ok(Self::verification(&key, "remote identity unconfirmed"));
        }
        if let Some(answer) = ctx
            .answer
            .as_ref()
            .filter(|_| ctx.checkpoint.get("verification").is_none())
        {
            let id = ctx
                .answer_key
                .as_deref()
                .or_else(|| ctx.checkpoint["request"].as_str())
                .ok_or("missing MCP question key")?;
            if !binding.input_requests.iter().any(|q| q.request_id == id)
                || binding.answered_requests.contains(id)
            {
                return self.next(binding);
            }
            if !binding.in_flight_inputs.contains_key(id)
                && self
                    .coordinator
                    .validate_answer(&binding, id, answer)
                    .is_err()
            {
                // No side effect has occurred. Keep the original question open.
                return self.next(binding);
            }
            let op = format!("mcp-answer-{:x}", Sha256::digest(id.as_bytes()));
            match ctx.reserve(&op, &json!([key, id, answer])).await? {
                Permit::Send => {
                    let updated = match self
                        .coordinator
                        .submit_input(&key, tenant, service, id, answer)
                        .await
                    {
                        Ok(value) => value,
                        Err(McpTaskError::Client(error)) => {
                            return self.verify_later(&binding, 0, Some(&error))
                        }
                        Err(e) => return Err(e.to_string()),
                    };
                    if updated.answered_requests.contains(id) {
                        ctx.confirm(&op, json!(id)).await?;
                    }
                    return self.next(updated);
                }
                Permit::Confirmed(_) => return self.next(binding),
                Permit::Unknown => {} // Read-only reconciliation below.
            }
        }
        if !ctx.current().await? {
            return Err("control changed before query".into());
        }
        let earliest = binding
            .updated_at_ms
            .saturating_add(binding.poll_interval_ms.unwrap_or(self.fallback_ms))
            .max(
                binding
                    .error
                    .as_deref()
                    .and_then(crate::mcp_tasks::throttle_until)
                    .unwrap_or_default(),
            );
        if earliest > now() {
            let mut wait = Wait::timer(earliest.saturating_sub(now()), json!({"task":key}));
            wait.deadline = binding.expires_at_ms;
            return Ok(Next::Wait(wait));
        }
        let retries = ctx.checkpoint["checks"].as_u64().unwrap_or(0);
        ctx.record_poll().await?;
        let refreshed = match self.coordinator.refresh(&key, tenant, service).await {
            Ok(value) => value,
            Err(McpTaskError::Client(error)) => {
                return self.verify_later(&binding, retries, Some(&error))
            }
            Err(e) => return Err(e.to_string()),
        };
        Self::reconcile_receipts(&ctx, &refreshed).await?;
        if !refreshed.state.is_terminal()
            && refreshed
                .input_requests
                .iter()
                .any(|q| refreshed.in_flight_inputs.contains_key(&q.request_id))
        {
            return self.verify_later(&refreshed, retries, None);
        }
        self.next_poll(refreshed, ctx.checkpoint["polls"].as_u64().unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        managed::{open, Action, Command},
        mcp_tasks::{FileMcpTaskStore, HttpMcpTaskClient},
    };
    use axum::{extract::State, routing::post, Json, Router};
    use serde_json::Value;
    use std::sync::Mutex;
    type Calls = Arc<Mutex<Vec<Value>>>;

    #[test]
    fn fallback_is_spread_bounded_and_never_shortens_provider_minimum() {
        let delays = (0..64)
            .map(|i| fallback_poll(100, &i.to_string(), 0).0)
            .collect::<std::collections::HashSet<_>>();
        assert!(delays.len() > 1 && delays.iter().all(|ms| (100..=125).contains(ms)));
        assert_eq!(fallback_poll(1000, "a", u64::MAX), (60_000, 6));
        assert_eq!(fallback_poll(90_000, "a", 3).0, 90_000);
    }
    #[test]
    fn different_contracts_cannot_reuse_one_file_binding() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let bridge = |tool| {
            ManagedMcpTask::new(
                Arc::new(McpTaskCoordinator::new(
                    store.clone(),
                    Arc::new(
                        HttpMcpTaskClient::new("http://localhost")
                            .with_create_tool(tool, json!({})),
                    ),
                )),
                "org",
                "test",
                2,
            )
        };
        assert_ne!(
            bridge("lookup").task_key("run"),
            bridge("refund").task_key("run")
        );
    }

    fn service_at(root: &std::path::Path, url: &str) -> crate::runs::RunService {
        let store = Arc::new(FileMcpTaskStore::new(root.join("tasks")).unwrap());
        let client = Arc::new(HttpMcpTaskClient::new(url).with_create_tool("check", json!({})));
        let bridge = ManagedMcpTask::new(
            Arc::new(McpTaskCoordinator::new(store, client)),
            "org",
            "test",
            2,
        );
        open(root.join("managed.db"), bridge).unwrap()
    }
    // Each child opens both stores independently. Only the loopback peer
    // remains alive across creation, responses and final observation.
    #[tokio::test]
    async fn strict_cross_process_reverse_answers() {
        let name = "LC_MCP_T06_TEST_ROOT";
        if let Some(root) = std::env::var_os(name) {
            let url = std::env::var("LC_MCP_T06_PEER").unwrap();
            assert!(url.starts_with("http://127.0.0.1:"));
            let service = service_at(std::path::Path::new(&root), &url);
            let stage = std::env::var("LC_MCP_T06_STAGE").unwrap();
            match stage.as_str() {
                "start" => {
                    service
                        .submit_with_id("test".into(), "check".into())
                        .await
                        .unwrap();
                }
                "second" | "first" => {
                    let view = service.managed_view("test", None).await.unwrap();
                    let key = if stage == "second" {
                        assert_eq!(view.alternate_keys.len(), 1);
                        view.alternate_keys[0].clone()
                    } else {
                        assert!(view.alternate_keys.is_empty());
                        view.key.unwrap()
                    };
                    service
                        .command(
                            "test",
                            None,
                            Command {
                                id: stage.clone(),
                                expected: view.version,
                                action: Action::Answer {
                                    generation: view.generation,
                                    key: key.clone(),
                                    value: json!({"action":"accept","content":{"scope":key}}),
                                },
                            },
                        )
                        .await
                        .unwrap();
                }
                "finish" => {
                    for _ in 0..2 {
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        service.process_one().await.unwrap();
                    }
                    assert!(service
                        .progress("test")
                        .await
                        .unwrap()
                        .unwrap()
                        .output
                        .is_some());
                    return;
                }
                _ => panic!("unexpected stage"),
            }
            service.process_one().await.unwrap();
            return;
        }
        let log = Calls::default();
        let app = Router::new()
            .route("/", post(strict))
            .with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        for stage in ["start", "second", "first", "finish"] {
            let child = tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "managed_mcp::tests::strict_cross_process_reverse_answers",
                    "--nocapture",
                ])
                .env(name, temp.path())
                .env("LC_MCP_T06_STAGE", stage)
                .env("LC_MCP_T06_PEER", &url)
                .kill_on_drop(true)
                .output();
            let output = tokio::time::timeout(std::time::Duration::from_secs(30), child)
                .await
                .unwrap()
                .unwrap();
            assert!(
                output.status.success(),
                "{stage}: {} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let calls = log.lock().unwrap();
        assert_eq!(
            calls
                .iter()
                .map(|v| v["method"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "tools/call",
                "tasks/update",
                "tasks/update",
                "tasks/get",
                "tasks/get"
            ]
        );
        assert_ne!(
            calls[1]["params"]["inputResponses"],
            calls[2]["params"]["inputResponses"]
        );
        server.abort();
    }

    #[tokio::test]
    async fn throttle_is_persisted_across_workers_and_stops_early_polling() {
        use axum::response::IntoResponse;
        async fn peer(State(log): State<Calls>, Json(r): Json<Value>) -> axum::response::Response {
            log.lock().unwrap().push(r.clone());
            if r["method"] == "tools/call" {
                Json(json!({"jsonrpc":"2.0","id":r["id"],"result":{"resultType":"task","task":{"taskId":"A","status":"working","pollIntervalMs":1}}})).into_response()
            } else {
                (
                    axum::http::StatusCode::TOO_MANY_REQUESTS,
                    [("retry-after", "60")],
                    "later",
                )
                    .into_response()
            }
        }
        let log = Calls::default();
        let app = Router::new().route("/", post(peer)).with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        let s = service_at(temp.path(), &url);
        let id = s.submit("check".into()).await.unwrap();
        s.process_one().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        let before = now();
        s.process_one().await.unwrap();
        drop(s);
        let s = service_at(temp.path(), &url);
        let view = s.managed_view(&id, None).await.unwrap();
        assert!(view.due.unwrap() >= before + 60_000);
        assert!(s.process_one().await.unwrap().is_none());
        assert_eq!(log.lock().unwrap().len(), 2);
        server.abort();
    }
    #[tokio::test]
    async fn lost_create_waits_for_independent_evidence_never_recreates() {
        async fn lost(State(log): State<Calls>, Json(r): Json<Value>) -> Json<Value> {
            log.lock().unwrap().push(r);
            Json(json!({}))
        }
        let log = Calls::default();
        let app = Router::new().route("/", post(lost)).with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        let service = service_at(temp.path(), &url);
        let id = service.submit("check".into()).await.unwrap();
        service.process_one().await.unwrap();
        drop(service);
        let service = service_at(temp.path(), &url);
        for stage in ["unverified", "verified"] {
            let view = service.managed_view(&id, None).await.unwrap();
            assert_eq!(view.key.as_deref(), Some("mcp-verify"));
            assert_eq!(view.unresolved_operations, ["mcp-create"]);
            if stage == "verified" {
                // Simulate the trusted host independently recovering a receipt.
                let store = FileMcpTaskStore::new(temp.path().join("tasks")).unwrap();
                let bridge = ManagedMcpTask::new(
                    Arc::new(McpTaskCoordinator::new(
                        Arc::new(store.clone()),
                        Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({}))),
                    )),
                    "org",
                    "test",
                    2,
                );
                let key = bridge.task_key(&id);
                let mut binding = store.load(&key).await.unwrap().unwrap();
                binding.state = McpTaskState::Completed;
                binding.remote_task_id = Some("real".into());
                binding.error = None;
                binding.result = Some("verified result".into());
                store.replace(binding.revision, binding).await.unwrap();
            }
            service
                .command(
                    &id,
                    None,
                    Command {
                        id: stage.into(),
                        expected: view.version,
                        action: Action::Answer {
                            generation: view.generation,
                            key: "mcp-verify".into(),
                            value: json!({"taskId":"fake","result":"forged"}),
                        },
                    },
                )
                .await
                .unwrap();
            service.process_one().await.unwrap();
        }
        assert_eq!(
            service
                .progress(&id)
                .await
                .unwrap()
                .unwrap()
                .output
                .as_deref(),
            Some("verified result")
        );
        assert_eq!(log.lock().unwrap().len(), 1);
        server.abort();
    }
    async fn strict(State(calls): State<Calls>, Json(r): Json<Value>) -> Json<Value> {
        let mut log = calls.lock().unwrap();
        let p = &r["params"];
        assert!(
            p["_meta"]["io.modelcontextprotocol/clientCapabilities"]["extensions"]
                ["io.modelcontextprotocol/tasks"]
                .is_object()
        );
        assert!(p.get("id").is_none());
        let question = json!({"method":"elicitation/create","params":{"mode":"form","message":"Scope?",
            "requestedSchema":{"type":"object","properties":{"scope":{"type":"string"}},"required":["scope"]}}});
        let mut task = json!({"taskId":"remote","status":"input_required","inputRequests":{"a":question,"b":question},
            "pollIntervalMs":2,"ttlMs":60000,"createdAt":"2099-01-01T00:00:00Z"});
        if r["method"] != "tools/call" {
            assert_eq!(p["taskId"], "remote");
        }
        let result = match r["method"].as_str().unwrap() {
            "tools/call" => json!({"resultType":"task","task":task}),
            "tasks/cancel" => json!({"resultType":"complete"}),
            "tasks/update" => {
                let responses = p["inputResponses"].as_object().unwrap();
                assert_eq!(responses.len(), 1);
                for (k, v) in responses {
                    assert_eq!(v["action"], "accept");
                    assert_eq!(&v["content"]["scope"], k);
                }
                json!({"resultType":"complete"})
            }
            "tasks/get" if log.iter().all(|x| x["method"] != "tasks/get") => {
                task["resultType"] = "complete".into();
                task["pollIntervalMs"] = 5.into();
                task
            }
            "tasks/get" => {
                json!({"resultType":"complete","taskId":"remote","status":"completed","result":{"content":[]}})
            }
            _ => panic!("unexpected RPC"),
        };
        log.push(r.clone());
        Json(json!({"jsonrpc":"2.0","id":r["id"],"result":result}))
    }

    #[tokio::test]
    async fn legacy_handle_precedes_sync_content_only_in_compatibility_mode() {
        async fn peer(Json(r): Json<Value>) -> Json<Value> {
            Json(json!({"jsonrpc":"2.0","id":r["id"],"result":{
                "content":[],"structuredContent":{"id":"r","status":{"state":"working"}}
            }}))
        }
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(peer)))
                .await
                .unwrap()
        });
        for legacy in [true, false] {
            let client = HttpMcpTaskClient::new(&url).with_create_tool("check", json!({}));
            let client = if legacy {
                client.with_legacy_wire()
            } else {
                client
            };
            let coord = McpTaskCoordinator::new(
                Arc::new(crate::mcp_tasks::MemoryMcpTaskStore::new()),
                Arc::new(client),
            );
            let b = coord.start("k", "org", "svc", "r", 0).await.unwrap();
            if legacy {
                assert_eq!(b.state, McpTaskState::Running);
                assert_eq!(b.remote_task_id.as_deref(), Some("r"));
            } else {
                assert_eq!(b.state, McpTaskState::Completed);
                assert!(b.remote_task_id.is_none());
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn reject_edits_and_deliver_cancel_after_late_create_and_reopen() {
        use tokio::sync::Notify;
        let started = Arc::new(Notify::new());
        let pending = Arc::new(Notify::new());
        let log = Calls::default();
        let app = Router::new().route(
            "/",
            post({
                let started = started.clone();
                let pending = pending.clone();
                let log = log.clone();
                move |request: Json<Value>| {
                    let started = started.clone();
                    let pending = pending.clone();
                    let log = log.clone();
                    async move {
                        if request["method"] == "tools/call" {
                            started.notify_one();
                            pending.notified().await;
                        }
                        strict(State(log), request).await
                    }
                }
            }),
        );
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let tmp = tempfile::tempdir().unwrap();
        let open_again = || {
            let coord = McpTaskCoordinator::new(
                Arc::new(FileMcpTaskStore::new(tmp.path().join("tasks")).unwrap()),
                Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({}))),
            );
            open(
                tmp.path().join("db"),
                ManagedMcpTask::new(Arc::new(coord), "org", "svc", 1),
            )
            .unwrap()
        };
        let first = open_again();
        let second = open_again();
        first
            .submit_with_id("run".into(), "go".into())
            .await
            .unwrap();
        let worker = tokio::spawn(async move { first.process_one().await });
        tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        for action in [
            Action::Append {
                text: "append".into(),
            },
            Action::Revise {
                text: "revise".into(),
            },
        ] {
            assert!(second
                .command(
                    "run",
                    None,
                    Command {
                        id: "edit".into(),
                        expected: 0,
                        action
                    }
                )
                .await
                .is_err());
        }
        assert_eq!(second.managed_view("run", None).await.unwrap().version, 0);
        second.cancel("run").await.unwrap();
        second.reconcile_cancellation().await.unwrap();
        drop(second);
        pending.notify_one();
        worker.await.unwrap().unwrap();
        let recovered = open_again();
        tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
        recovered.reconcile_cancellation().await.unwrap();
        assert_eq!(
            log.lock()
                .unwrap()
                .iter()
                .filter(|r| r["method"] == "tasks/cancel")
                .count(),
            1
        );
        assert_eq!(
            recovered.managed_view("run", None).await.unwrap().status,
            "cancelled"
        );
        server.abort();
    }
    #[tokio::test]
    async fn strict_inputs_survive_reopen_and_stale_poll() {
        let log = Calls::default();
        let app = Router::new()
            .route("/", post(strict))
            .with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(FileMcpTaskStore::new(temp.path().join("tasks")).unwrap());
        let build = || {
            let client =
                Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({})));
            let bridge = ManagedMcpTask::new(
                Arc::new(McpTaskCoordinator::new(store.clone(), client)),
                "org",
                "test",
                50,
            );
            open(temp.path().join("service.db"), bridge).unwrap()
        };
        let service = build();
        let id = service.submit("check".into()).await.unwrap();
        service.process_one().await.unwrap();
        drop(service);
        let service = build();
        let initial = service.managed_view(&id, None).await.unwrap();
        let question = initial.key.unwrap();
        service
            .command(
                &id,
                None,
                Command {
                    id: "bad".into(),
                    expected: initial.version,
                    action: Action::Answer {
                        generation: initial.generation,
                        key: question.clone(),
                        value: json!({"action":"accept","content":{"scope":123}}),
                    },
                },
            )
            .await
            .unwrap();
        service.process_one().await.unwrap();
        assert_eq!(
            service.managed_view(&id, None).await.unwrap().key,
            Some(question)
        );
        assert_eq!(
            log.lock().unwrap().len(),
            1,
            "invalid answers must not reach the server"
        );
        for index in 0..2 {
            let view = service.managed_view(&id, None).await.unwrap();
            let key = view.key.unwrap();
            assert!(key == "a" || key == "b");
            service
                .command(
                    &id,
                    None,
                    Command {
                        id: index.to_string(),
                        expected: view.version,
                        action: Action::Answer {
                            generation: view.generation,
                            key: key.clone(),
                            value: json!({"action":"accept","content":{"scope":key}}),
                        },
                    },
                )
                .await
                .unwrap();
            service.process_one().await.unwrap();
        }
        for _ in 0..2 {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            service.process_one().await.unwrap();
        }
        assert_eq!(
            service.managed_view(&id, None).await.unwrap().status,
            "completed"
        );
        let log = log.lock().unwrap();
        assert_eq!(
            log.iter()
                .map(|x| x["method"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "tools/call",
                "tasks/update",
                "tasks/update",
                "tasks/get",
                "tasks/get"
            ]
        );
        assert_ne!(
            log[1]["params"]["inputResponses"],
            log[2]["params"]["inputResponses"]
        );
        server.abort();
    }
    #[tokio::test]
    async fn cancel_ack_is_not_terminal_and_reconciliation_never_resends() {
        let log = Calls::default();
        let app = Router::new()
            .route("/", post(strict))
            .with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(FileMcpTaskStore::new(temp.path().join("tasks")).unwrap());
        let client = Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({})));
        let c = Arc::new(McpTaskCoordinator::new(store, client));
        let bridge = ManagedMcpTask::new(c.clone(), "org", "test", 50);
        let id = bridge.task_key("run");
        c.start(&id, "org", "test", "run", 0).await.unwrap();
        assert!(bridge.cancel_remote("run", Some("other")).await.is_err());
        assert_eq!(
            bridge.cancel_remote("run", Some("org")).await.unwrap(),
            "pending"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(
            bridge.reconcile_cancel("run", Some("org")).await.unwrap(),
            "input_required"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(
            bridge.cancel_remote("run", Some("org")).await.unwrap(),
            "completed"
        );
        assert_eq!(
            log.lock()
                .unwrap()
                .iter()
                .filter(|v| v["method"] == "tasks/cancel")
                .count(),
            1
        );
        server.abort();
    }
    #[tokio::test]
    async fn lost_update_response_triggers_queries_without_resubmission() {
        async fn drop_update(state: State<Calls>, request: Json<Value>) -> Json<Value> {
            let update = request["method"] == "tasks/update";
            let response = strict(state, request).await;
            if update {
                Json(json!({}))
            } else {
                response
            }
        }
        let log = Calls::default();
        let app = Router::new()
            .route("/", post(drop_update))
            .with_state(log.clone());
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let temp = tempfile::tempdir().unwrap();
        let store = Arc::new(FileMcpTaskStore::new(temp.path().join("tasks")).unwrap());
        let client = Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({})));
        let bridge = ManagedMcpTask::new(
            Arc::new(McpTaskCoordinator::new(store, client)),
            "org",
            "test",
            5,
        );
        let service = open(temp.path().join("service.db"), bridge).unwrap();
        let id = service.submit("check".into()).await.unwrap();
        service.process_one().await.unwrap();
        let view = service.managed_view(&id, None).await.unwrap();
        let key = view.key.unwrap();
        service
            .command(
                &id,
                None,
                Command {
                    id: "answer".into(),
                    expected: view.version,
                    action: Action::Answer {
                        generation: view.generation,
                        key: key.clone(),
                        value: json!({"action":"accept","content":{"scope":key}}),
                    },
                },
            )
            .await
            .unwrap();
        service.process_one().await.unwrap();
        for _ in 0..2 {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            service.process_one().await.unwrap();
        }
        assert_eq!(
            service.managed_view(&id, None).await.unwrap().status,
            "completed"
        );
        assert_eq!(
            log.lock()
                .unwrap()
                .iter()
                .map(|x| x["method"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["tools/call", "tasks/update", "tasks/get", "tasks/get"]
        );
        server.abort();
    }
}
