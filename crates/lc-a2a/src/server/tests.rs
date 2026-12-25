use super::*;
use lc_agents::{AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent};
use lc_chains::base::{BaseChain, ChainError, ChainResult};
use tokio::sync::Notify;

use crate::protocol::WorkflowStep;
use crate::store::StoreError;

/// A simple mock chain that echoes the input.
struct EchoChain;

#[async_trait::async_trait]
impl BaseChain for EchoChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        let input = inputs.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let mut result = HashMap::new();
        result.insert("output".to_string(), Value::String(input.to_string()));
        Ok(result)
    }

    fn name(&self) -> &str {
        "echo-chain"
    }
}

/// A chain that always fails.
struct FailChain;

#[async_trait::async_trait]
impl BaseChain for FailChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        Err(ChainError::ExecutionError(
            "intentional failure".to_string(),
        ))
    }

    fn name(&self) -> &str {
        "fail-chain"
    }
}

/// A chain that signals when it starts and blocks until released.
/// Lets tests observe the `working` state and cancel mid-flight.
struct BlockingChain {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait::async_trait]
impl BaseChain for BlockingChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        self.started.notify_one();
        self.release.notified().await;
        let mut result = HashMap::new();
        result.insert("output".to_string(), Value::String("done".to_string()));
        Ok(result)
    }

    fn name(&self) -> &str {
        "blocking-chain"
    }
}

/// A chain that asks for more input until it sees "alice" (P2-3).
struct InputRequiredChain;

#[async_trait::async_trait]
impl BaseChain for InputRequiredChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        let input = inputs.get("input").and_then(|v| v.as_str()).unwrap_or("");
        if !input.contains("alice") {
            return Err(ChainError::MissingInput(
                "please provide your name".to_string(),
            ));
        }
        let mut result = HashMap::new();
        result.insert("output".to_string(), Value::String(input.to_string()));
        Ok(result)
    }

    fn name(&self) -> &str {
        "input-required-chain"
    }
}

/// A chain whose output is a fixed label (for skill-routing observability).
struct NamedChain(String);

#[async_trait::async_trait]
impl BaseChain for NamedChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        let mut out = HashMap::new();
        out.insert("output".to_string(), Value::String(self.0.clone()));
        Ok(out)
    }

    fn name(&self) -> &str {
        &self.0
    }
}

fn echo_server() -> A2AServer {
    A2AServer::new(Arc::new(EchoChain))
}

fn fail_server() -> A2AServer {
    A2AServer::new(Arc::new(FailChain))
}

/// A planner that echoes the input back — drives an `AgentExecutor` for the
/// `from_agent` end-to-end path.
struct EchoAgent;

#[async_trait::async_trait]
impl BaseAgent for EchoAgent {
    async fn plan(
        &self,
        _intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        let input = inputs.get("input").cloned().unwrap_or_default();
        Ok(AgentOutput::Finish(AgentFinish::new(
            format!("agent-said: {}", input),
            String::new(),
        )))
    }
}

/// Poll `tasks/get` until the task reaches `want`, then return the response.
async fn wait_for_status(server: &A2AServer, task_id: &str, want: &str) -> A2AResponse {
    for _ in 0..200 {
        let resp = server
            .handle_a2a_request(A2ARequest::get_task(99, task_id))
            .await;
        let want_v1 = match want {
            "submitted" => "TASK_STATE_SUBMITTED",
            "working" => "TASK_STATE_WORKING",
            "input-required" => "TASK_STATE_INPUT_REQUIRED",
            "completed" => "TASK_STATE_COMPLETED",
            "failed" => "TASK_STATE_FAILED",
            "cancelled" | "canceled" => "TASK_STATE_CANCELED",
            "rejected" => "TASK_STATE_REJECTED",
            "auth-required" => "TASK_STATE_AUTH_REQUIRED",
            other => other,
        };
        if let Some(r) = &resp.result {
            if let Some(state) = r
                .get("task")
                .and_then(|t| t.get("status"))
                .and_then(|s| s.get("state"))
                .and_then(|s| s.as_str())
            {
                if state == want || state == want_v1 {
                    return resp;
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("task {task_id} did not reach status {want} in time");
}

/// Send a task and return the created task id.
async fn send_task_id(server: &A2AServer, content: &str) -> String {
    let resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user(content)))
        .await;
    assert!(!resp.is_error());
    resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn get_agent_card_default() {
    let server = echo_server();
    let card = server.get_agent_card();
    assert_eq!(card.name, "echo-chain");
    assert!(card.description.contains("echo-chain"));
    assert_eq!(card.protocol_version, "0.3.0");
    assert_eq!(card.skills.len(), 1);
    assert_eq!(card.skills[0].id, "default");
    assert_eq!(card.skills[0].name, "echo-chain");
}

#[test]
fn get_agent_card_custom() {
    let card = AgentCard::new("custom", "Custom agent", "http://example.com")
        .with_skill(AgentSkill::new("s1", "text-generation", "Generates text"));
    let server = echo_server().with_card(card);
    let card = server.get_agent_card();
    assert_eq!(card.name, "custom");
    assert_eq!(card.url, "http://example.com");
    assert_eq!(card.skills.len(), 1);
    assert_eq!(card.skills[0].id, "s1");
}

#[tokio::test]
async fn handle_tasks_send_returns_submitted_immediately() {
    let server = echo_server();
    let msg = A2AMessage::user("hello world");
    let req = A2ARequest::send_task(1, &msg);
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error());

    // The request acknowledges immediately with a `submitted` task.
    let result = resp.result.unwrap();
    let task = result.get("task").unwrap();
    assert_eq!(task["status"]["state"], "TASK_STATE_SUBMITTED");
    // No result yet.
    assert!(result.get("result").is_none());
}

#[tokio::test]
async fn from_agent_serves_tasks_end_to_end() {
    // P1-8: an A2AServer backed by an AgentExecutor (adapted to BaseChain).
    let executor = Arc::new(AgentExecutor::new(Arc::new(EchoAgent), Vec::new()));
    let server = A2AServer::from_agent(executor);

    let task_id = send_task_id(&server, "hi").await;
    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    // The agent (not a plain chain) actually ran and produced its answer.
    assert_eq!(output, "agent-said: hi");
}

#[tokio::test]
async fn handle_tasks_get_shows_working_then_completed() {
    let server = echo_server();
    let msg = A2AMessage::user("hello");
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &msg))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let done = wait_for_status(&server, &task_id, "completed").await;
    let result = done.result.unwrap();
    let task = result.get("task").unwrap();
    assert_eq!(task["id"], task_id);
    assert_eq!(task["status"]["state"], "TASK_STATE_COMPLETED");
    let task_result = result.get("result").unwrap();
    assert_eq!(task_result["output"], "hello");
}

#[tokio::test]
async fn handle_tasks_send_failure() {
    let server = fail_server();
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(2, &A2AMessage::user("hello")))
        .await;
    // Submission itself succeeds; the failure is recorded on the task.
    assert!(!send_resp.is_error());

    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let done = wait_for_status(&server, &task_id, "failed").await;
    let result = done.result.unwrap();
    assert_eq!(result["task"]["status"]["state"], "TASK_STATE_FAILED");
    let error = result.get("error").unwrap();
    assert!(error.as_str().unwrap().contains("intentional failure"));
}

#[tokio::test]
async fn handle_tasks_send_missing_params() {
    let server = echo_server();
    let req = A2ARequest::new(3, "tasks/send", None);
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
    let err = resp.error.unwrap();
    assert_eq!(err.code, -32602);
}

#[tokio::test]
async fn handle_tasks_get_not_found() {
    let server = echo_server();
    let req = A2ARequest::get_task(5, "nonexistent-task");
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
    let err = resp.error.unwrap();
    assert!(err.message.contains("Task not found"));
}

#[tokio::test]
async fn handle_tasks_cancel_nonexistent() {
    let server = echo_server();
    let req = A2ARequest::cancel_task(6, "task-123");
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
    let err = resp.error.unwrap();
    assert!(err.message.contains("Task not found"));
}

#[tokio::test]
async fn handle_tasks_cancel_working_task() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let chain = Arc::new(BlockingChain {
        started: started.clone(),
        release: release.clone(),
    });
    let server = A2AServer::new(chain);

    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Wait for the background chain to start -> task is `working`.
    started.notified().await;
    let get_resp = server
        .handle_a2a_request(A2ARequest::get_task(2, &task_id))
        .await;
    assert_eq!(
        get_resp.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_WORKING"
    );

    // Cancel it mid-flight.
    let cancel_resp = server
        .handle_a2a_request(A2ARequest::cancel_task(3, &task_id))
        .await;
    assert!(!cancel_resp.is_error());
    assert_eq!(
        cancel_resp.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_CANCELED"
    );

    // Release the chain; the background worker must NOT clobber the
    // cancelled status back to completed.
    release.notify_one();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let get_resp = server
        .handle_a2a_request(A2ARequest::get_task(4, &task_id))
        .await;
    assert_eq!(
        get_resp.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_CANCELED"
    );
}

#[tokio::test]
async fn handle_tasks_cancel_completed_is_idempotent() {
    let server = echo_server();
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    wait_for_status(&server, &task_id, "completed").await;

    let cancel_resp = server
        .handle_a2a_request(A2ARequest::cancel_task(2, &task_id))
        .await;
    assert!(!cancel_resp.is_error());
    // Already terminal: returned unchanged.
    assert_eq!(
        cancel_resp.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_COMPLETED"
    );
}

#[tokio::test]
async fn handle_tasks_cancel_missing_task_id() {
    let server = echo_server();
    let req = A2ARequest::new(7, "tasks/cancel", Some(json!({})));
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
}

#[tokio::test]
async fn handle_tasks_list_returns_tasks() {
    let server = echo_server();
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let resp = server
        .handle_a2a_request(A2ARequest::new(2, "tasks/list", None))
        .await;
    assert!(!resp.is_error());
    let result = resp.result.unwrap();
    let tasks = result["tasks"].as_array().unwrap();
    assert!(
        tasks
            .iter()
            .any(|t| t["id"].as_str() == Some(task_id.as_str())),
        "expected task {task_id} in list"
    );
}

#[tokio::test]
async fn handle_tasks_list_paginates_with_limit_and_cursor() {
    let server = echo_server();
    // Create several tasks; ids are UUIDs, so id-order is arbitrary-but-stable.
    let mut ids = std::collections::BTreeSet::new();
    for i in 0..3 {
        let resp = server
            .handle_a2a_request(A2ARequest::send_task(
                (i + 1) as u64,
                &A2AMessage::user("hi"),
            ))
            .await;
        let id = resp.result.unwrap()["task"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        ids.insert(id);
    }
    let ids: Vec<String> = ids.into_iter().collect();

    // First page: limit=2 -> 2 tasks, hasMore, and a nextCursor.
    let p1 = server
        .handle_a2a_request(A2ARequest::new(
            10,
            "tasks/list",
            Some(json!({ "limit": 2 })),
        ))
        .await;
    assert!(!p1.is_error());
    let r1 = p1.result.unwrap();
    let tasks1 = r1["tasks"].as_array().unwrap();
    assert_eq!(tasks1.len(), 2);
    assert_eq!(
        r1["hasMore"].as_bool(),
        Some(true),
        "must report another page"
    );
    let next = r1["nextCursor"].as_str().expect("must expose a nextCursor");
    assert!(
        ids[..2].iter().any(|id| id == next),
        "cursor = last page task id"
    );

    // Second page: continue from the cursor -> the final task, hasMore=false.
    let p2 = server
        .handle_a2a_request(A2ARequest::new(
            11,
            "tasks/list",
            Some(json!({ "limit": 2, "cursor": next })),
        ))
        .await;
    assert!(!p2.is_error());
    let r2 = p2.result.unwrap();
    let tasks2 = r2["tasks"].as_array().unwrap();
    assert_eq!(tasks2.len(), 1);
    assert_eq!(r2["hasMore"].as_bool(), Some(false));
    assert_eq!(tasks2[0]["id"].as_str(), Some(ids[2].as_str()));
    assert!(
        r2.get("nextCursor").is_none() || r2["nextCursor"].is_null(),
        "no nextCursor on the final page"
    );

    // Pages tile the full set exactly once, in id order.
    let full: Vec<String> = tasks1
        .iter()
        .chain(tasks2.iter())
        .map(|t| t["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        full, ids,
        "pages must cover all tasks exactly once, in order"
    );
}

/// FA-08: if the cursor task disappeared between pages, pagination must still
/// advance past the cursor key instead of resetting to the first page. Task ids
/// are sorted and unique, so the next page starts at the first id > cursor.
#[tokio::test]
async fn handle_tasks_list_cursor_survives_cursor_task_removal() {
    let server = echo_server();
    for id in ["cursor-a", "cursor-b", "cursor-c"] {
        server
            .store
            .upsert(StoredTask::new(A2ATask::new(
                id.to_string(),
                A2AMessage::user("hi"),
            )))
            .await
            .unwrap();
    }
    // The page-1 cursor task vanishes (expiry / deletion) before page 2.
    server.store.delete("cursor-b").await.unwrap();

    let resp = server
        .handle_a2a_request(A2ARequest::new(
            21,
            "tasks/list",
            Some(json!({ "limit": 10, "cursor": "cursor-b" })),
        ))
        .await;
    assert!(!resp.is_error());
    let result = resp.result.unwrap();
    let ids: Vec<&str> = result["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        vec!["cursor-c"],
        "must continue strictly after the cursor key, not restart at page 0"
    );
    assert_eq!(result["hasMore"].as_bool(), Some(false));
}

/// FA-08: the keyset position respects the active filter — a cursor that is
/// invisible under the current owner filter still positions after its key.
#[tokio::test]
async fn handle_tasks_list_cursor_position_respects_filter() {
    // Owner comes from request metadata in this legacy-trust test.
    let server = echo_server().with_trust_metadata_owner(true);
    let mut tasks = Vec::new();
    for (id, owner) in [("f-a", "alice"), ("f-b", "bob"), ("f-c", "alice")] {
        tasks.push(A2ATask::new(id.to_string(), A2AMessage::user("hi")).with_owner(owner));
    }
    for task in tasks {
        server.store.upsert(StoredTask::new(task)).await.unwrap();
    }

    // Caller alice with a cursor on bob's (invisible) task: page starts at
    // "f-c" (first visible id > "f-b"), not at page 0 ("f-a").
    let resp = server
        .handle_a2a_request(
            A2ARequest::new(
                22,
                "tasks/list",
                Some(json!({ "limit": 10, "cursor": "f-b" })),
            )
            .with_owner("alice"),
        )
        .await;
    assert!(!resp.is_error());
    let result = resp.result.unwrap();
    let ids: Vec<&str> = result["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["f-c"]);
}

#[tokio::test]
async fn handle_unknown_method() {
    let server = echo_server();
    let req = A2ARequest::new(8, "foo/bar", None);
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
    let err = resp.error.unwrap();
    assert_eq!(err.code, -32601);
}

#[tokio::test]
async fn handle_tasks_send_with_raw_params() {
    // When params has no "message" key, the entire params become the content.
    let server = echo_server();
    let req = A2ARequest::new(9, "tasks/send", Some(json!({"query": "test query"})));
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error());
}

#[tokio::test]
async fn handle_tasks_send_chain_with_no_input_keys() {
    /// A chain with no input keys.
    struct NoKeyChain;

    #[async_trait::async_trait]
    impl BaseChain for NoKeyChain {
        fn input_keys(&self) -> Vec<&str> {
            vec![]
        }

        fn output_keys(&self) -> Vec<&str> {
            vec!["output"]
        }

        async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
            let input = inputs
                .get("input")
                .and_then(|v| v.as_str())
                .unwrap_or("default");
            let mut result = HashMap::new();
            result.insert("output".to_string(), Value::String(input.to_string()));
            Ok(result)
        }

        fn name(&self) -> &str {
            "no-key-chain"
        }
    }

    let server = A2AServer::new(Arc::new(NoKeyChain));
    let msg = A2AMessage::user("hello");
    let req = A2ARequest::send_task(10, &msg);
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error());
}

#[tokio::test]
async fn handle_a2a_request_authenticated_requires_token() {
    let server = echo_server().with_auth_token("secret");
    assert_eq!(
        server.get_agent_card().authentication,
        Some(vec!["bearer".to_string()])
    );

    let msg = A2AMessage::user("hi");
    let resp = server
        .handle_a2a_request_authenticated(A2ARequest::send_task(1, &msg), None)
        .await;
    assert!(resp.is_error());
    assert_eq!(resp.error.unwrap().code, 401);
}

#[tokio::test]
async fn handle_a2a_request_authenticated_invalid_token() {
    let server = echo_server().with_auth_token("secret");
    let msg = A2AMessage::user("hi");
    let resp = server
        .handle_a2a_request_authenticated(A2ARequest::send_task(1, &msg), Some("wrong"))
        .await;
    assert!(resp.is_error());
    assert_eq!(resp.error.unwrap().code, 401);
}

#[tokio::test]
async fn handle_a2a_request_authenticated_valid_token() {
    let server = echo_server().with_auth_token("secret");
    let msg = A2AMessage::user("hi");
    let resp = server
        .handle_a2a_request_authenticated(A2ARequest::send_task(1, &msg), Some("secret"))
        .await;
    assert!(!resp.is_error());
}

#[tokio::test]
async fn handle_a2a_request_unauthenticated_passes() {
    // Without an auth token configured, requests pass straight through.
    let server = echo_server();
    let msg = A2AMessage::user("hi");
    let resp = server
        .handle_a2a_request_authenticated(A2ARequest::send_task(1, &msg), None)
        .await;
    assert!(!resp.is_error());
}

// ---- 0.25.0 authz: identity-bound tokens ----

#[tokio::test]
async fn identity_token_overrides_client_supplied_owner() {
    let server = echo_server()
        .with_auth_identity("tok-alice", "alice")
        .with_auth_identity("tok-bob", "bob");

    let msg = A2AMessage::user("hi");
    // alice's token while attempting to impersonate bob: the server stamps
    // the task with the token's principal, not the self-reported owner.
    let send = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task(1, &msg).with_owner("bob"),
            Some("tok-alice"),
        )
        .await;
    assert!(!send.is_error(), "authenticated send must succeed");
    let result = send.result.unwrap();
    let task_id = result["task"]["id"].as_str().unwrap().to_string();
    assert_eq!(
        result["task"]["owner"].as_str(),
        Some("alice"),
        "client-supplied owner must not override the token principal"
    );

    // bob cannot read alice's task even though alice tried to label it bob.
    let denied = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(2, &task_id), Some("tok-bob"))
        .await;
    assert!(denied.is_error());
    assert_eq!(denied.error.unwrap().code, -32003);

    // alice can.
    let ok = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(3, &task_id), Some("tok-alice"))
        .await;
    assert!(!ok.is_error());

    // Missing or unknown bearer is 401 on an identity-authenticated server.
    let anon = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(4, &task_id), None)
        .await;
    assert_eq!(anon.error.unwrap().code, 401);
    let stranger = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(5, &task_id), Some("tok-nobody"))
        .await;
    assert_eq!(stranger.error.unwrap().code, 401);
}

#[tokio::test]
async fn sse_notification_visibility_follows_token_principal() {
    let server = std::sync::Arc::new(
        echo_server()
            .with_streaming(16)
            .with_auth_identity("tok-alice", "alice")
            .with_auth_identity("tok-bob", "bob"),
    );

    let send = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task(1, &A2AMessage::user("hi")),
            Some("tok-alice"),
        )
        .await;
    assert!(!send.is_error());
    let task_id = send.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // The owner sees its task; the other tenant and unknown tasks are hidden.
    // A shared-token (None) connection on an auth-configured server must NOT
    // receive another tenant's notification either (B7 cross-tenant fix): it
    // only sees owner-less tasks, matching the pull side (`tasks/get`/`list`).
    assert!(server.notification_visible(Some("alice"), &task_id).await);
    assert!(!server.notification_visible(Some("bob"), &task_id).await);
    assert!(
        !server
            .notification_visible(Some("alice"), "does-not-exist")
            .await
    );
    assert!(!server.notification_visible(None, &task_id).await);
}

// ---- 0.25.0 C3: protocol-version contract + sandbox payload limit ----

#[tokio::test]
async fn rejects_non_2_0_jsonrpc_envelope() {
    let server = echo_server();
    let mut req = A2ARequest::get_task(1, "anything");
    req.jsonrpc = "1.0".to_string();
    let resp = server.handle_a2a_request(req).await;
    let err = resp
        .error
        .expect("a JSON-RPC 1.0 envelope must be rejected");
    assert_eq!(err.code, -32600);
    assert!(err.message.contains("JSON-RPC"));
}

#[tokio::test]
async fn rejects_unsupported_protocol_version_metadata() {
    let server = echo_server();
    let req =
        A2ARequest::get_task(1, "x").with_metadata(serde_json::json!({"protocolVersion": "9.9.9"}));
    let resp = server.handle_a2a_request(req).await;
    assert_eq!(resp.error.unwrap().code, -32600);

    // The default-supported 0.3.0 passes the contract gate; the subsequent
    // unknown-task error must not be the contract-rejection code.
    let resp = echo_server()
        .handle_a2a_request(
            A2ARequest::get_task(2, "x")
                .with_metadata(serde_json::json!({"protocolVersion": "0.3.0"})),
        )
        .await;
    assert_ne!(resp.error.unwrap().code, -32600);

    // An explicitly registered version is accepted.
    let server = echo_server().with_supported_protocol_version("1.0.1");
    let resp = server
        .handle_a2a_request(
            A2ARequest::get_task(3, "x")
                .with_metadata(serde_json::json!({"protocolVersion": "1.0.1"})),
        )
        .await;
    assert_ne!(resp.error.unwrap().code, -32600);
}

#[tokio::test]
async fn sandbox_payload_limit_rejects_oversized_request() {
    let server = echo_server().with_sandbox(Arc::new(
        crate::security::SandboxConfig::new().with_max_payload(4096),
    ));

    let big = A2ARequest::send_task(1, &A2AMessage::user("x".repeat(10_000)));
    let resp = server.handle_a2a_request(big).await;
    assert_eq!(resp.error.unwrap().code, 413);

    // Small requests are still served.
    let ok = server
        .handle_a2a_request(A2ARequest::send_task(2, &A2AMessage::user("hi")))
        .await;
    assert!(!ok.is_error());
}

#[tokio::test]
async fn handle_a2a_request_rate_limited() {
    let server = echo_server().with_rate_limiter(Arc::new(RateLimiter::new(0, 1)));
    let msg = A2AMessage::user("hi");
    let r1 = server
        .handle_a2a_request(A2ARequest::send_task(1, &msg))
        .await;
    assert!(!r1.is_error());

    let r2 = server
        .handle_a2a_request(A2ARequest::send_task(2, &msg))
        .await;
    assert!(r2.is_error());
    assert_eq!(r2.error.unwrap().code, 429);
}

// ---- P1-6: idempotent tasks/send ----

#[tokio::test]
async fn handle_tasks_send_idempotent_message_id() {
    let server = echo_server();
    let msg = A2AMessage::user("hello");
    let req = A2ARequest::send_task_with_message_id(1, &msg, "idem-1");
    let r1 = server.handle_a2a_request(req.clone()).await;
    assert!(!r1.is_error());
    let task1 = r1.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let r2 = server.handle_a2a_request(req).await;
    assert!(!r2.is_error());
    let task2 = r2.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Same message_id -> same task returned, not a second run.
    assert_eq!(task1, task2);
}

// ---- P1-4: ownership ----

#[tokio::test]
async fn handle_tasks_get_owner_enforced() {
    // Legacy-trust escape hatch: owner comes from request metadata. The
    // secure default (flag off) ignores a self-reported owner; this test
    // exercises the opt-in path.
    let server = echo_server().with_trust_metadata_owner(true);
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")).with_owner("alice"))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Same owner -> allowed.
    let ok = server
        .handle_a2a_request(A2ARequest::get_task(2, &task_id).with_owner("alice"))
        .await;
    assert!(!ok.is_error());

    // Different owner -> 403.
    let denied = server
        .handle_a2a_request(A2ARequest::get_task(3, &task_id).with_owner("bob"))
        .await;
    assert!(denied.is_error());
    assert_eq!(denied.error.unwrap().code, -32003);

    // No owner identity -> 403 (task is protected).
    let anon = server
        .handle_a2a_request(A2ARequest::get_task(4, &task_id))
        .await;
    assert!(anon.is_error());
    assert_eq!(anon.error.unwrap().code, -32003);
}

#[tokio::test]
async fn handle_tasks_cancel_owner_enforced() {
    // Legacy-trust escape hatch (see handle_tasks_get_owner_enforced).
    let server = echo_server().with_trust_metadata_owner(true);
    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")).with_owner("alice"))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let denied = server
        .handle_a2a_request(A2ARequest::cancel_task(2, &task_id).with_owner("bob"))
        .await;
    assert!(denied.is_error());
    assert_eq!(denied.error.unwrap().code, -32003);

    let ok = server
        .handle_a2a_request(A2ARequest::cancel_task(3, &task_id).with_owner("alice"))
        .await;
    assert!(!ok.is_error());
    assert_eq!(
        ok.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_CANCELED"
    );
}

#[tokio::test]
async fn handle_tasks_list_filters_by_owner() {
    // Legacy-trust escape hatch (see handle_tasks_get_owner_enforced).
    let server = echo_server().with_trust_metadata_owner(true);
    let _a = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")).with_owner("alice"))
        .await;
    let _b = server
        .handle_a2a_request(A2ARequest::send_task(2, &A2AMessage::user("hi")).with_owner("bob"))
        .await;

    // Alice's identity lists only her tasks by default.
    let resp = server
        .handle_a2a_request(A2ARequest::new(3, "tasks/list", None).with_owner("alice"))
        .await;
    let tasks = resp.result.unwrap()["tasks"].as_array().unwrap().clone();
    assert_eq!(tasks.len(), 1);
    assert_eq!(tasks[0]["owner"], "alice");

    // Anonymous listing sees only unowned tasks (ownership enforced per task).
    let _c = server
        .handle_a2a_request(A2ARequest::send_task(5, &A2AMessage::user("hi")))
        .await;
    let resp = server
        .handle_a2a_request(A2ARequest::new(6, "tasks/list", None))
        .await;
    let tasks = resp.result.unwrap()["tasks"].as_array().unwrap().clone();
    assert_eq!(tasks.len(), 1);
    assert!(tasks[0].get("owner").is_none() || tasks[0]["owner"].is_null());
}

// ---- P2-2/P2-3: multi-turn continuation ----

#[tokio::test]
async fn handle_tasks_send_continue_terminal_rejected() {
    let server = echo_server();
    let task_id = send_task_id(&server, "hello").await;
    wait_for_status(&server, &task_id, "completed").await;

    // Second continue after completion is rejected.
    let continue_resp = server
        .handle_a2a_request(A2ARequest::continue_task(
            2,
            &task_id,
            &A2AMessage::user("x"),
        ))
        .await;
    assert!(continue_resp.is_error());
    assert_eq!(continue_resp.error.unwrap().code, -32004);
}

// ---- P2-3: input-required flow ----

#[tokio::test]
async fn handle_tasks_send_input_required_then_resume() {
    let server = A2AServer::new(Arc::new(InputRequiredChain));
    let task_id = send_task_id(&server, "hello").await;

    // The chain asks for more input -> task goes input-required.
    let pending = wait_for_status(&server, &task_id, "input-required").await;
    let error = pending.result.unwrap()["error"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(error.contains("please provide your name"));

    // Resume with the missing information via taskId.
    let resume_resp = server
        .handle_a2a_request(A2ARequest::continue_task(
            2,
            &task_id,
            &A2AMessage::user("my name is alice"),
        ))
        .await;
    assert!(!resume_resp.is_error());

    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    // The resumed run sees the full conversation: original turn + answer.
    assert!(
        output.contains("hello"),
        "resumed output missing first turn: {output}"
    );
    assert!(
        output.contains("alice"),
        "resumed output missing answer: {output}"
    );
}

#[tokio::test]
async fn resume_rejected_when_inflight_releases_message_id() {
    // G3 (0.20.0): a resume rejected because another resume is in flight must
    // release its `message_id` reservation — otherwise the key leaks as
    // permanently in-flight and a retry carrying it can never be processed.
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());
    store
        .upsert(StoredTask::new(
            A2ATask::new("t-input".to_string(), A2AMessage::user("init"))
                .with_status(TaskStatus::InputRequired),
        ))
        .await
        .unwrap();

    // Claim the resume slot so the handler sees "already being resumed".
    let inflight = server.begin_resume("t-input").expect("claim resume slot");

    let msg = A2AMessage::user("more");
    let resp = server
        .handle_a2a_request(
            A2ARequest::continue_task(1, "t-input", &msg).with_message_id("resume-idem"),
        )
        .await;
    assert!(resp.is_error());
    assert_eq!(resp.error.unwrap().code, -32000);

    // The rejected resume released its message_id reservation.
    let scoped = server.scoped_message_id(&Caller::anonymous(), "resume-idem");
    assert!(
        server.message_ids.read().await.get(&scoped).is_none(),
        "message_id reservation leaked after rejected resume"
    );

    // Once the in-flight resume finishes, a retry with the same message_id is
    // claimable again and actually resumes the task (not "already processed").
    drop(inflight);
    let retry = server
        .handle_a2a_request(
            A2ARequest::continue_task(2, "t-input", &msg).with_message_id("resume-idem"),
        )
        .await;
    assert!(!retry.is_error());
}

#[tokio::test]
async fn handle_tasks_send_continue_working_rejected() {
    // Only input-required tasks can be resumed. Continuing a task that is
    // still `working` would spawn a second worker racing the first.
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let chain = Arc::new(BlockingChain {
        started: started.clone(),
        release: release.clone(),
    });
    let server = A2AServer::new(chain);

    let send_resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = send_resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Wait until the chain is running -> the task is `working`.
    started.notified().await;

    let continue_resp = server
        .handle_a2a_request(A2ARequest::continue_task(
            2,
            &task_id,
            &A2AMessage::user("more"),
        ))
        .await;
    assert!(continue_resp.is_error());
    assert_eq!(continue_resp.error.unwrap().code, -32004);

    // Let the first worker finish so it does not outlive the test.
    release.notify_one();
}

// ---- P1-1: custom store ----

#[tokio::test]
async fn with_store_custom_backend() {
    let store = InMemoryTaskStore::with_max_tasks(1);
    let server = echo_server().with_store(Arc::new(store));

    let first = send_task_id(&server, "one").await;
    // FA-69: only a terminal task is evictable, so let the first task finish
    // before inserting the second into a capacity-1 store.
    wait_for_status(&server, &first, "completed").await;
    let second = send_task_id(&server, "two").await;

    // Capacity 1: the terminal first task was evicted, the second survives.
    let gone = server
        .handle_a2a_request(A2ARequest::get_task(2, &first))
        .await;
    assert!(gone.is_error());
    assert!(gone.error.unwrap().message.contains("Task not found"));

    let present = server
        .handle_a2a_request(A2ARequest::get_task(3, &second))
        .await;
    assert!(!present.is_error());
}

// ---- P2-4: skill routing ----

#[tokio::test]
async fn handle_tasks_send_routes_by_skill() {
    let router =
        SkillMapRouter::new().with_skill("math", Arc::new(NamedChain("math-chain".to_string())));
    let server = echo_server().with_skill_map(router);

    // A request with skillId=math is handled by the routed chain.
    let params = json!({
        "message": { "role": "user", "content": "hi" },
        "skillId": "math"
    });
    let resp = server
        .handle_a2a_request(A2ARequest::new(1, "tasks/send", Some(params)))
        .await;
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(output, "math-chain");

    // Without a skillId the default echo chain handles it.
    let task_id = send_task_id(&server, "hello").await;
    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(output, "hello");
}

#[tokio::test]
async fn handle_tasks_send_unknown_skill_falls_back() {
    let router =
        SkillMapRouter::new().with_skill("math", Arc::new(NamedChain("math-chain".to_string())));
    let server = echo_server().with_skill_map(router);

    let params = json!({
        "message": { "role": "user", "content": "hi" },
        "skillId": "unknown"
    });
    let resp = server
        .handle_a2a_request(A2ARequest::new(1, "tasks/send", Some(params)))
        .await;
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(output, "hi");
}

// ---- P2-1: streaming events ----

#[tokio::test]
async fn with_streaming_publishes_events_and_advertises_sse() {
    let server = echo_server().with_streaming(16);
    let card = server.get_agent_card();
    assert_eq!(
        card.interfaces,
        Some(json!({ "sse": true })),
        "streaming advertises sse interface"
    );

    let mut rx = server.subscribe().expect("subscribed");
    let task_id = send_task_id(&server, "hello").await;

    // Collect events until the terminal Completed status arrives.
    let mut saw_working = false;
    let mut saw_completed = false;
    let mut saw_artifact = false;
    for _ in 0..8 {
        match rx.recv().await {
            Ok(event) => {
                assert_eq!(event.id(), task_id);
                match event.status_value() {
                    Some(TaskStatus::Working) => saw_working = true,
                    Some(TaskStatus::Completed) => saw_completed = true,
                    // ArtifactUpdate carries no status.
                    None => saw_artifact = true,
                    _ => {}
                }
                if saw_completed && saw_artifact {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    assert!(saw_working, "expected a working event");
    assert!(saw_completed, "expected a completed event");
    assert!(saw_artifact, "expected an artifact event");
}

#[tokio::test]
async fn without_streaming_no_subscriber() {
    let server = echo_server();
    assert!(server.subscribe().is_none());
}

// 0.27.0 T2: the in-process broadcast stream narrows to a single task, so
// back-to-back tasks on the same bus surface independently (no cross-talk).
#[tokio::test]
async fn without_streaming_no_subscriber_or_task_stream() {
    let server = echo_server();
    assert!(server.subscribe().is_none());
    #[cfg(feature = "axum")]
    assert!(server.subscribe_task("t-a").is_none());
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn task_scoped_stream_multiplexes_per_task() {
    use tokio_stream::StreamExt;

    let (tx, _sink) = broadcast::channel(64);
    let mut a = task_scoped_stream(tx.subscribe(), "t-a".to_string());
    let mut b = task_scoped_stream(tx.subscribe(), "t-b".to_string());

    tx.send(TaskPushNotification::status("t-a", TaskStatus::Working))
        .unwrap();
    tx.send(TaskPushNotification::status("t-b", TaskStatus::Working))
        .unwrap();
    tx.send(TaskPushNotification::status("t-a", TaskStatus::Completed))
        .unwrap();
    // Close the channel so both streams terminate once drained.
    drop(tx);

    // Stream "a" sees only its own events (2), never t-b's.
    let a1 = a.next().await.expect("first t-a event").expect("ok");
    let a2 = a.next().await.expect("second t-a event").expect("ok");
    assert_eq!(a1.id(), "t-a");
    assert_eq!(a2.id(), "t-a");
    assert!(
        a.next().await.is_none(),
        "t-a stream must not see t-b events"
    );

    // Stream "b" sees only its t-b event, never t-a's.
    let b1 = b.next().await.expect("t-b event").expect("ok");
    assert_eq!(b1.id(), "t-b");
    assert!(
        b.next().await.is_none(),
        "t-b stream must not see t-a events"
    );
}

/// A lagged broadcast is reported as an explicit item instead of vanishing.
#[cfg(feature = "axum")]
#[tokio::test]
async fn task_scoped_stream_reports_broadcast_lag() {
    use tokio_stream::StreamExt;

    let (tx, _sink) = broadcast::channel(1);
    let mut stream = task_scoped_stream(tx.subscribe(), "t-a".to_string());

    // Two writes into a one-slot buffer before polling: the receiver lags by one.
    tx.send(TaskPushNotification::status("t-a", TaskStatus::Working))
        .unwrap();
    tx.send(TaskPushNotification::status("t-a", TaskStatus::Completed))
        .unwrap();

    let first = stream.next().await.expect("a lag item");
    assert!(
        matches!(first, Err(TaskStreamError::Lagged { skipped: 1 })),
        "expected an explicit Lagged error, got {first:?}"
    );
    // The stream continues with the retained event rather than ending silently.
    let retained = stream.next().await.expect("retained event");
    assert!(retained.is_ok());
}

#[tokio::test]
async fn sweep_expired_tasks_cleans_terminal_and_expires_live() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));

    // Terminal task past TTL -> deleted.
    let mut terminal = StoredTask::new(
        A2ATask::new("t-term", A2AMessage::user("done")).with_status(TaskStatus::Completed),
    );
    terminal.updated_at = std::time::Instant::now() - Duration::from_secs(100);

    // Live task past TTL -> marked expired.
    let mut live = StoredTask::new(
        A2ATask::new("t-live", A2AMessage::user("run")).with_status(TaskStatus::Working),
    );
    live.updated_at = std::time::Instant::now() - Duration::from_secs(100);

    // Fresh task -> untouched.
    let fresh = StoredTask::new(A2ATask::new("t-fresh", A2AMessage::user("new")));

    store.upsert(terminal).await.unwrap();
    store.upsert(live).await.unwrap();
    store.upsert(fresh).await.unwrap();

    sweep_expired_tasks(&store, Duration::from_secs(10)).await;

    assert!(
        store.get("t-term").await.unwrap().is_none(),
        "terminal task past TTL is deleted"
    );
    let live = store.get("t-live").await.unwrap().expect("live task kept");
    assert_eq!(live.task.status, TaskStatus::Expired);
    let fresh = store
        .get("t-fresh")
        .await
        .unwrap()
        .expect("fresh task kept");
    assert_eq!(fresh.task.status, TaskStatus::Submitted);
}

#[tokio::test]
async fn background_cleanup_sweeps_periodically() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let mut expired = StoredTask::new(
        A2ATask::new("t-old", A2AMessage::user("hi")).with_status(TaskStatus::Working),
    );
    expired.updated_at = std::time::Instant::now() - Duration::from_secs(100);
    store.upsert(expired).await.unwrap();

    // The background sweeper ticks every 5ms and expires t-old without any
    // read-path trigger.
    let _server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_task_ttl(Some(Duration::from_secs(10)))
        .with_background_cleanup(Duration::from_millis(5));

    tokio::time::sleep(Duration::from_millis(50)).await;

    let t = store
        .get("t-old")
        .await
        .unwrap()
        .expect("live task still present");
    assert_eq!(t.task.status, TaskStatus::Expired);
}

#[tokio::test]
async fn task_stores_request_trace_id() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());

    let req = A2ARequest::send_task(1, &A2AMessage::user("hello")).with_trace_id("trace-abc");
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error());
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let stored = store.get(&task_id).await.unwrap().expect("task stored");
    assert_eq!(stored.trace_id.as_deref(), Some("trace-abc"));
}

#[tokio::test]
async fn task_without_trace_id_has_none() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());

    let resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    assert!(!resp.is_error());
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let stored = store.get(&task_id).await.unwrap().expect("task stored");
    assert!(stored.trace_id.is_none());
}

#[tokio::test]
async fn run_workflow_executes_steps_in_order_and_aggregates() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());

    let workflow = A2AWorkflow::new(vec![
        WorkflowStep::new("s1", "first"),
        WorkflowStep::new("s2", "second"),
    ]);
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &workflow))
        .await;
    assert!(!resp.is_error());
    // G2 (0.20.0): the handler acknowledges a `working` task and executes in
    // the background; poll `tasks/get` for the completed outcome.
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let done = wait_for_status(&server, &task_id, "completed").await;
    let result = done.result.unwrap();
    assert_eq!(result["task"]["status"]["state"], "TASK_STATE_COMPLETED");
    assert_eq!(result["result"]["output"], "first\nsecond");

    // The backing task was persisted with the aggregated output.
    let stored = store.get(&task_id).await.unwrap().expect("task stored");
    assert_eq!(stored.task.status, TaskStatus::Completed);
    assert_eq!(stored.result.as_ref().unwrap().output, "first\nsecond");
}

#[tokio::test]
async fn run_workflow_respects_supplied_workflow_id_and_owner() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    // Legacy-trust escape hatch: owner comes from request metadata here.
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_trust_metadata_owner(true);

    let workflow = A2AWorkflow::new(vec![WorkflowStep::new("s1", "hi")])
        .with_workflow_id("wf-42")
        .with_name("my workflow");
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &workflow).with_owner("alice"))
        .await;
    assert!(!resp.is_error());
    let result = resp.result.unwrap();
    assert_eq!(result["task"]["id"], "wf-42");

    let stored = store.get("wf-42").await.unwrap().expect("task stored");
    assert_eq!(stored.task.owner.as_deref(), Some("alice"));
}

#[tokio::test]
async fn run_workflow_routes_steps_by_skill() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_skill_map(
            SkillMapRouter::new()
                .with_skill("translate", Arc::new(NamedChain("translated".to_string()))),
        );

    let workflow = A2AWorkflow::new(vec![
        WorkflowStep::new("s1", "hello"),
        WorkflowStep::with_skill("s2", "bonjour", "translate"),
    ]);
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &workflow))
        .await;
    assert!(!resp.is_error());
    // G2 (0.20.0): background execution — poll for the completed outcome.
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let done = wait_for_status(&server, &task_id, "completed").await;
    let result = done.result.unwrap();
    assert_eq!(result["task"]["status"]["state"], "TASK_STATE_COMPLETED");
    // Steps are routed per skill: the default chain echoes "hello", the
    // "translate" skill produces "translated".
    assert_eq!(result["result"]["output"], "hello\ntranslated");
}

#[tokio::test]
async fn run_workflow_step_failure_marks_task_failed_and_stops() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let failing = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_skill_map(SkillMapRouter::new().with_skill("failing", Arc::new(FailChain)));

    let workflow = A2AWorkflow::new(vec![
        WorkflowStep::new("s1", "ok"),
        WorkflowStep::with_skill("s2", "boom", "failing"),
    ]);
    let resp = failing
        .handle_a2a_request(A2ARequest::run_workflow(1, &workflow))
        .await;
    assert!(!resp.is_error()); // submission succeeds; the failure lands on the task
                               // G2 (0.20.0): background execution — poll for the failed outcome.
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let done = wait_for_status(&failing, &task_id, "failed").await;
    let result = done.result.unwrap();
    assert_eq!(result["task"]["status"]["state"], "TASK_STATE_FAILED");
    assert!(result["error"]
        .as_str()
        .unwrap()
        .contains("step `s2` failed"));

    let stored = store.get(&task_id).await.unwrap().unwrap();
    assert_eq!(stored.task.status, TaskStatus::Failed);
    assert!(stored.error.as_deref().unwrap().contains("s2"));
}

#[tokio::test]
async fn run_workflow_missing_params_invalid() {
    let server = A2AServer::new(Arc::new(EchoChain));
    let resp = server
        .handle_a2a_request(A2ARequest::new(1, "tasks/runWorkflow", None))
        .await;
    assert!(resp.is_error());
}

#[tokio::test]
async fn run_workflow_empty_steps_invalid() {
    let server = A2AServer::new(Arc::new(EchoChain));
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &A2AWorkflow::new(vec![])))
        .await;
    assert!(resp.is_error());
}

#[tokio::test]
async fn run_workflow_rejects_more_than_max_steps() {
    // G2 (0.20.0): a client-supplied workflow is unbounded input; the handler
    // rejects workflows beyond MAX_WORKFLOW_STEPS before spawning any work.
    let server = A2AServer::new(Arc::new(EchoChain));
    let steps: Vec<WorkflowStep> = (0..=super::MAX_WORKFLOW_STEPS)
        .map(|i| WorkflowStep::new(format!("s{i}"), "x"))
        .collect();
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &A2AWorkflow::new(steps)))
        .await;
    assert!(resp.is_error());
    let err = resp.error.unwrap();
    assert!(
        err.message
            .contains(&format!("maximum of {} steps", super::MAX_WORKFLOW_STEPS)),
        "unexpected error message: {}",
        err.message
    );
}

#[tokio::test]
async fn run_workflow_carries_trace_id_onto_backing_task() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::with_max_tasks(10));
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());

    let workflow = A2AWorkflow::new(vec![WorkflowStep::new("s1", "hi")]);
    let resp = server
        .handle_a2a_request(A2ARequest::run_workflow(1, &workflow).with_trace_id("trace-wf"))
        .await;
    assert!(!resp.is_error());
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let stored = store.get(&task_id).await.unwrap().unwrap();
    assert_eq!(stored.trace_id.as_deref(), Some("trace-wf"));
}

#[test]
fn message_id_table_is_bounded_and_evicts_oldest() {
    // 0.22.0 audit fix (H-P5): the idempotency table must not grow unboundedly.
    let mut table = MessageIdTable::default();
    for i in 0..MAX_MESSAGE_IDS + 10 {
        table.insert(format!("m{i}"), format!("t{i}"));
    }
    assert_eq!(table.map.len(), MAX_MESSAGE_IDS);
    // The ten extra entries pushed the ten oldest out, in order.
    for i in 0..10 {
        assert!(table.get(&format!("m{i}")).is_none(), "m{i} evicted");
    }
    assert!(table.get("m10").is_some());
    assert!(table.get(&format!("m{}", MAX_MESSAGE_IDS + 9)).is_some());

    // In-place update (finishing an existing claim) must not evict or
    // double-queue the key.
    table.insert("m100".to_string(), "t-updated".to_string());
    assert_eq!(table.map.len(), MAX_MESSAGE_IDS);
    assert_eq!(table.order.len(), MAX_MESSAGE_IDS);
    assert_eq!(table.get("m100").map(|s| s.as_str()), Some("t-updated"));
}

#[test]
fn message_id_table_abort_frees_the_key() {
    let mut table = MessageIdTable::default();
    table.insert("aborted".to_string(), String::new());
    table.remove("aborted");
    assert!(table.get("aborted").is_none());
    for i in 0..MAX_MESSAGE_IDS {
        table.insert(format!("m{i}"), format!("t{i}"));
    }
    assert_eq!(table.map.len(), MAX_MESSAGE_IDS);
    // One more insert forces an eviction; the stale `aborted` order entry is
    // skipped and the oldest live key (`m0`) is evicted.
    table.insert("mx".to_string(), "tx".to_string());
    assert!(table.get("m0").is_none(), "oldest live entry is evicted");
    assert!(table.get("mx").is_some());
    assert_eq!(table.map.len(), MAX_MESSAGE_IDS);
}

/// A store whose `upsert` blocks until released, so a test can observe a
/// dispatch that is still in flight (used to verify the rate-limit permit
/// stays held across the dispatch await — 0.22.0 audit fix H-P3).
struct GatedStore {
    inner: InMemoryTaskStore,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait::async_trait]
impl TaskStore for GatedStore {
    async fn upsert(&self, stored: StoredTask) -> Result<(), StoreError> {
        self.entered.notify_one();
        self.release.notified().await;
        self.inner.upsert(stored).await
    }

    async fn get(&self, task_id: &str) -> Result<Option<StoredTask>, StoreError> {
        self.inner.get(task_id).await
    }

    async fn list(&self, filter: &TaskFilter) -> Result<Vec<StoredTask>, StoreError> {
        self.inner.list(filter).await
    }

    async fn delete(&self, task_id: &str) -> Result<bool, StoreError> {
        self.inner.delete(task_id).await
    }

    async fn compare_and_update(
        &self,
        task_id: &str,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        self.inner.compare_and_update(task_id, update).await
    }
}

#[tokio::test]
async fn rate_limit_permit_is_held_across_dispatch() {
    // 0.22.0 audit fix (H-P3): the permit must survive past the acquire
    // statement, so the concurrency cap is active for the whole dispatch.
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let limiter = Arc::new(RateLimiter::new(1, 0));
    let store: Arc<dyn TaskStore> = Arc::new(GatedStore {
        inner: InMemoryTaskStore::new(),
        entered: entered.clone(),
        release: release.clone(),
    });
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store)
        .with_rate_limiter(limiter.clone());

    let handle = tokio::spawn(async move {
        server
            .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
            .await
    });
    entered.notified().await;
    // The dispatch is still awaiting inside the store write, holding the
    // permit: a second acquire must be rejected.
    assert!(
        limiter.try_acquire().await.is_err(),
        "concurrency cap must apply while the first request is dispatching"
    );
    release.notify_one();
    handle.await.unwrap();
}

// ---- B7 security-default hardening ----

/// A blocking chain that counts how many invocations actually *finish*, so a
/// test can prove `tasks/cancel` terminates the in-flight execution rather
/// than only flipping a status.
struct TrackedBlockingChain {
    started: Arc<Notify>,
    release: Arc<Notify>,
    finishes: Arc<std::sync::atomic::AtomicUsize>,
    dropped: Arc<std::sync::atomic::AtomicUsize>,
}

/// An RAII guard held inside the in-flight invoke future. When `tokio::select!`
/// cancels (drops) that future, the guard drops — so a test can count how many
/// invocations were genuinely aborted versus allowed to run to completion.
struct DropGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for DropGuard {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait::async_trait]
impl BaseChain for TrackedBlockingChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        use std::sync::atomic::Ordering;
        self.started.notify_one();
        // Holding the guard across the await: if the future is dropped by the
        // `select!` in `run_task`, the guard drops and aborts reach 1.
        let _guard = DropGuard(self.dropped.clone());
        self.release.notified().await;
        self.finishes.fetch_add(1, Ordering::SeqCst);
        let mut result = HashMap::new();
        result.insert("output".to_string(), Value::String("done".to_string()));
        Ok(result)
    }

    fn name(&self) -> &str {
        "tracked-blocking"
    }
}

#[tokio::test]
async fn cancel_terminates_in_flight_execution() {
    // B7 point 6: cancelling a `working` task must *terminate* the running
    // chain by dropping its in-flight invoke future — not merely re-label the
    // status and let the chain keep burning. The drop guard proves the future
    // was aborted; `finishes` proves it never ran to completion.
    use std::sync::atomic::Ordering;
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let finishes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let chain = Arc::new(TrackedBlockingChain {
        started: started.clone(),
        release: release.clone(),
        finishes: finishes.clone(),
        dropped: dropped.clone(),
    });
    let server = A2AServer::new(chain);

    let send = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = send.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    started.notified().await; // run_task is invoking the chain (blocked, guard held).
    let cancel = server
        .handle_a2a_request(A2ARequest::cancel_task(2, &task_id))
        .await;
    assert_eq!(
        cancel.result.unwrap()["task"]["status"]["state"],
        "TASK_STATE_CANCELED"
    );

    // The cancel Notify is now the only ready branch of the `select!` in
    // `run_task` (invoke is still blocked on `release`, which is NOT yet fired),
    // so the next poll must deterministically take the cancel arm and drop the
    // invoke future. Wait long enough for that to happen.
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    // Deterministic: the in-flight future was aborted (dropped) exactly once.
    assert_eq!(
        dropped.load(Ordering::SeqCst),
        1,
        "cancellation must drop the in-flight chain invocation future"
    );
    assert_eq!(
        finishes.load(Ordering::SeqCst),
        0,
        "the dropped invoke must not run to completion"
    );

    // Even if the chain is *released* now, the already-dropped future never
    // resumes — proving termination was real, not status-only.
    release.notify_one();
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    assert_eq!(
        finishes.load(Ordering::SeqCst),
        0,
        "a cancelled invocation must never complete after being dropped"
    );
}

/// A chain that records whether it was ever invoked.
struct CountingChain(Arc<std::sync::atomic::AtomicUsize>);

#[async_trait::async_trait]
impl BaseChain for CountingChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }

    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut result = HashMap::new();
        result.insert("output".to_string(), Value::String("ran".to_string()));
        Ok(result)
    }

    fn name(&self) -> &str {
        "counting"
    }
}

/// FA-07: a cancel that lands before the worker starts (task already terminal)
/// must prevent the chain from running at all — cancellation cannot be reduced
/// to a status flip.
#[tokio::test]
async fn run_task_skips_chain_when_task_already_cancelled() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    let mut task = A2ATask::new("already-cancelled".to_string(), A2AMessage::user("hi"));
    task.status = TaskStatus::Cancelled;
    store.upsert(StoredTask::new(task)).await.unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    run_task(
        &store,
        Arc::new(CountingChain(calls.clone())),
        "already-cancelled",
        vec![A2AMessage::user("hi")],
        None,
        Arc::new(CancelSignal::new()),
    )
    .await;

    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "an already-cancelled task must not invoke the chain"
    );
    assert_eq!(
        store
            .get("already-cancelled")
            .await
            .unwrap()
            .unwrap()
            .task
            .status,
        TaskStatus::Cancelled,
        "the terminal status must be preserved"
    );
}

/// FA-07: a cancellation signal that fired before the worker reached its
/// `select!` (possible when the handle is registered early) must also prevent
/// invocation.
#[tokio::test]
async fn run_task_skips_chain_when_cancel_signal_prefired() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    store
        .upsert(StoredTask::new(A2ATask::new(
            "prefired".to_string(),
            A2AMessage::user("hi"),
        )))
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cancel = Arc::new(CancelSignal::new());
    cancel.cancel(); // signal before the worker starts
    run_task(
        &store,
        Arc::new(CountingChain(calls.clone())),
        "prefired",
        vec![A2AMessage::user("hi")],
        None,
        cancel,
    )
    .await;

    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a pre-fired cancellation must not invoke the chain"
    );
}

#[tokio::test]
async fn custom_authenticator_issues_principal_and_owner_is_server_side() {
    // B7 point 3: a pluggable Authenticator resolves the bearer to a principal
    // that becomes the task owner; a client self-reported owner is ignored.
    struct AlwaysAlice;
    impl Authenticator for AlwaysAlice {
        fn authenticate(&self, bearer: Option<&str>) -> Result<Option<Principal>, AuthError> {
            match bearer {
                Some("tok-alice") => Ok(Some(Principal::from_owner("alice"))),
                _ => Err(AuthError::Required),
            }
        }
    }

    let server = echo_server().with_authenticator(Arc::new(AlwaysAlice));
    let send = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task(1, &A2AMessage::user("hi")).with_owner("bob"),
            Some("tok-alice"),
        )
        .await;
    assert!(!send.is_error());
    let result = send.result.clone().unwrap();
    let task_id = result["task"]["id"].as_str().unwrap().to_string();
    assert_eq!(
        result["task"]["owner"].as_str(),
        Some("alice"),
        "the authenticator's principal must be the owner, not the self-reported bob"
    );

    // A missing/mismatched token is 401, so the custom authenticator is enforced.
    let anon = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(2, &task_id), None)
        .await;
    assert_eq!(anon.error.unwrap().code, 401);
}

#[tokio::test]
async fn trust_metadata_owner_off_ignores_client_owner_on_open_server() {
    // B7 escape hatch: a hardened server with `with_trust_metadata_owner(false)`
    // does not let a client self-report an owner on the unauthenticated path.
    let server = echo_server().with_trust_metadata_owner(false);
    let send = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")).with_owner("alice"))
        .await;
    assert!(!send.is_error());
    let task = send.result.unwrap();
    assert!(
        task["task"]["owner"].is_null(),
        "client-supplied owner must be ignored when trust_metadata_owner is off: {task:?}"
    );
}

#[tokio::test]
async fn accepts_a2a_1_0_protocol_version() {
    // B7 point 9: A2A 1.0 is a released, real wire line; a client advertising
    // "1.0" / "1.0.1" in metadata must not be rejected as speaking an unknown
    // version.
    let server = echo_server();
    for v in ["1.0", "1.0.1"] {
        let resp = server
            .handle_a2a_request(
                A2ARequest::get_task(1, "x").with_metadata(json!({"protocolVersion": v})),
            )
            .await;
        assert_ne!(
            resp.error.unwrap().code,
            -32600,
            "protocolVersion {v} must be accepted"
        );
    }
}

#[test]
fn canceled_single_l_spelling_accepted_on_receive() {
    // B7 point 7: receive the American "canceled" spelling; round-trip back out
    // as the spec's "cancelled".
    let task: A2ATask = serde_json::from_str(
        r#"{"id":"t","message":{"role":"user","content":"x"},"status":"canceled"}"#,
    )
    .unwrap();
    assert_eq!(task.status, TaskStatus::Cancelled);
    let json = serde_json::to_value(&task).unwrap();
    assert_eq!(json["status"]["state"], "TASK_STATE_CANCELED");
}

// ---- P2-9: tasks/sendSubscribe consent + push increments ----

#[tokio::test]
async fn send_subscribe_acknowledges_task_and_publishes_increments() {
    let server = echo_server().with_streaming(16);
    let mut rx = server.subscribe().expect("streaming enabled");

    let req = A2ARequest::send_subscribe(1, &A2AMessage::user("hello"));
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error(), "subscription ack must not error");
    let result = resp.result.unwrap();
    let task_id = result["task"]["id"].as_str().unwrap().to_string();
    // The subscription confirmation returns the acknowledged (submitted) task.
    assert_eq!(
        result["task"]["status"]["state"].as_str(),
        Some("TASK_STATE_SUBMITTED"),
        "ack returns the acknowledged task"
    );

    // With the ack in hand, incremental pushes arrive over the SSE/broadcast
    // bus: the background run emits `working` then `completed`.
    let mut saw_working = false;
    let mut saw_completed = false;
    for _ in 0..8 {
        match rx.recv().await {
            Ok(event) => {
                assert_eq!(event.id(), task_id);
                match event.status_value() {
                    Some(TaskStatus::Working) => saw_working = true,
                    Some(TaskStatus::Completed) => saw_completed = true,
                    _ => {}
                }
                if saw_working && saw_completed {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    assert!(saw_working, "expected a working increment");
    assert!(saw_completed, "expected a completed increment");
}

#[tokio::test]
async fn send_subscribe_missing_params_returns_error() {
    let server = echo_server();
    let req = A2ARequest::new(1, "tasks/sendSubscribe", None);
    let resp = server.handle_a2a_request(req).await;
    assert!(resp.is_error());
    assert_eq!(resp.error.unwrap().code, -32602);
}

// ---- F-27: invalid `tasks/list` status filter ----

#[tokio::test]
async fn handle_tasks_list_invalid_status_is_rejected() {
    // F-27: an unparseable `status` filter must not silently degrade to "no
    // filter" (which would hand the caller the full task set). It is rejected
    // with invalid_params instead.
    let server = echo_server();
    let _ = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let resp = server
        .handle_a2a_request(A2ARequest::new(
            2,
            "tasks/list",
            Some(json!({ "status": "bogus" })),
        ))
        .await;
    assert!(resp.is_error());
    assert_eq!(resp.error.unwrap().code, -32602);

    // A *valid* status still filters normally (regression guard against
    // rejecting the whole feature).
    let ok = server
        .handle_a2a_request(A2ARequest::new(
            3,
            "tasks/list",
            Some(json!({ "status": "submitted" })),
        ))
        .await;
    assert!(!ok.is_error());
}

// ---- F-06: bounded in-flight executions ----

#[tokio::test]
async fn rejects_when_in_flight_budget_exhausted() {
    // F-06: when the in-flight execution budget is exhausted, a new tasks/send
    // must be rejected (busy) instead of spawning yet another unbounded worker.
    // A blocking chain holds the single permit of the first task.
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let chain = Arc::new(BlockingChain {
        started: started.clone(),
        release: release.clone(),
    });
    let server = A2AServer::new(chain).with_max_inflight_tasks(1);

    let first = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    assert!(!first.is_error());
    started.notified().await; // the worker is holding the single in-flight permit

    // Budget exhausted -> rejected, not spawned.
    let second = server
        .handle_a2a_request(A2ARequest::send_task(2, &A2AMessage::user("more")))
        .await;
    assert!(second.is_error());
    assert_eq!(
        second.error.unwrap().code,
        429,
        "exhausted in-flight budget must reject, not spawn"
    );

    // Free the permit; once the worker finishes it drops the in-flight slot, so
    // a later send is admitted again. The worker's wrap-up is async, so poll
    // with a bounded retry rather than assuming it releases immediately.
    release.notify_one();
    let mut third = None;
    for _ in 0..100 {
        let r = server
            .handle_a2a_request(A2ARequest::send_task(3, &A2AMessage::user("after")))
            .await;
        if !r.is_error() {
            third = Some(r);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        third.is_some(),
        "a send must succeed once the in-flight budget frees"
    );
}

// ---- F-26: stateful cancellation (early cancel is not lost) ----

#[tokio::test]
async fn cancel_signal_fires_when_cancelled_before_any_waiter() {
    // F-26: a bare `Notify` drops `notify_one()` issued before the worker
    // registered its listener. The signal must remember the cancellation so the
    // worker reacts as soon as it reaches its `select!`.
    let signal = CancelSignal::new();
    assert!(!signal.is_cancelled());
    signal.cancel();
    assert!(signal.is_cancelled());

    // The waiter created *after* the cancel still resolves immediately.
    tokio::time::timeout(Duration::from_millis(1000), signal.cancelled())
        .await
        .expect("cancelled() must resolve even though cancel() ran before any waiter");
}

#[tokio::test]
async fn cancel_signal_wakes_an_already_parked_waiter() {
    let signal = CancelSignal::new();
    let sig = signal.clone();
    let parked = tokio::spawn(async move { sig.cancelled().await });
    // Give the waiter a chance to park in `select!`.
    tokio::time::sleep(Duration::from_millis(10)).await;
    signal.cancel();
    tokio::time::timeout(Duration::from_millis(1000), parked)
        .await
        .expect("a parked waiter is woken by cancel()")
        .expect("waiter resolves cleanly");
}

// ---- F-25: store read failure must not leave a task stuck in `working` ----

/// A store that fails `get` the first `fail_get` calls, then delegates, so a
/// test can inject a transient read failure into the task-execution path.
struct FlakyStore {
    inner: InMemoryTaskStore,
    fail_get: std::sync::atomic::AtomicUsize,
}

#[async_trait::async_trait]
impl TaskStore for FlakyStore {
    async fn get(&self, task_id: &str) -> Result<Option<StoredTask>, StoreError> {
        use std::sync::atomic::Ordering;
        // Check-then-decrement so the counter saturates at 0: a fetch_sub past
        // zero would wrap to a huge value and poison every later read.
        if self.fail_get.load(Ordering::SeqCst) > 0 {
            self.fail_get.fetch_sub(1, Ordering::SeqCst);
            return Err(StoreError::Unavailable("flaky read".to_string()));
        }
        self.inner.get(task_id).await
    }

    async fn upsert(&self, stored: StoredTask) -> Result<(), StoreError> {
        self.inner.upsert(stored).await
    }

    async fn list(&self, filter: &TaskFilter) -> Result<Vec<StoredTask>, StoreError> {
        self.inner.list(filter).await
    }

    async fn delete(&self, task_id: &str) -> Result<bool, StoreError> {
        self.inner.delete(task_id).await
    }

    async fn compare_and_update(
        &self,
        task_id: &str,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        self.inner.compare_and_update(task_id, update).await
    }
}

#[tokio::test]
async fn read_with_retry_recovers_from_transient_failure() {
    // F-25: a transient store read failure must be retried, not swallowed —
    // otherwise the task would sit in `working` forever.
    let store: Arc<dyn TaskStore> = Arc::new(FlakyStore {
        inner: InMemoryTaskStore::new(),
        fail_get: std::sync::atomic::AtomicUsize::new(2),
    });
    store
        .upsert(StoredTask::new(
            A2ATask::new("t2".to_string(), A2AMessage::user("hi")).with_status(TaskStatus::Working),
        ))
        .await
        .unwrap();

    let stored = read_with_retry(&store, "t2").await;
    assert!(
        stored.is_some(),
        "transient read failure is retried to a value"
    );
    assert_eq!(stored.unwrap().task.status, TaskStatus::Working);
}

#[tokio::test]
async fn read_with_retry_is_bounded_on_permanent_failure() {
    // F-25: a permanently-failing store read must not hang forever — it is
    // surfaced (returns None) after a bounded number of attempts.
    let store: Arc<dyn TaskStore> = Arc::new(FlakyStore {
        inner: InMemoryTaskStore::new(),
        fail_get: std::sync::atomic::AtomicUsize::new(1_000_000),
    });
    store
        .upsert(StoredTask::new(
            A2ATask::new("t3".to_string(), A2AMessage::user("hi")).with_status(TaskStatus::Working),
        ))
        .await
        .unwrap();

    let start = std::time::Instant::now();
    let stored = read_with_retry(&store, "t3").await;
    assert!(
        stored.is_none(),
        "permanent failure returns None after bounded attempts"
    );
    assert!(
        start.elapsed() < Duration::from_millis(5_000),
        "bounded attempts must not hang"
    );
}

#[tokio::test]
async fn task_reaches_terminal_despite_transient_store_read_failure() {
    // End-to-end F-25: a transient read hiccup while the worker executes must
    // not leave the task permanently `working`; it finalizes `completed`.
    let store: Arc<dyn TaskStore> = Arc::new(FlakyStore {
        inner: InMemoryTaskStore::with_max_tasks(10),
        fail_get: std::sync::atomic::AtomicUsize::new(3),
    });
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store);

    let task_id = send_task_id(&server, "hello").await;
    let done = wait_for_status(&server, &task_id, "completed").await;
    let output = done.result.unwrap()["result"]["output"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(output, "hello");
}

/// SEP/P0 (official SDK interop): the official A2A method names must route as
/// aliases so a spec-compliant client (a2a-rs uses `message/send`) can reach us —
/// the server must never answer those with `-32601` "method not found".
#[tokio::test]
async fn official_method_aliases_route() {
    let server = A2AServer::new(Arc::new(EchoChain));
    let msg = A2AMessage::user("hello");
    let params = serde_json::json!({ "message": serde_json::to_value(&msg).unwrap() });

    for method in ["message/send", "task/get", "task/cancel"] {
        let resp = server
            .handle_a2a_request(A2ARequest::new(99, method, Some(params.clone())))
            .await;
        if let Some(err) = &resp.error {
            assert_ne!(err.code, -32601, "{method} must not be method_not_found");
        }
    }
}

#[tokio::test]
async fn send_subscribe_persists_and_echoes_context_id_and_subscription() {
    let server = echo_server().with_streaming(16);
    let mut rx = server.subscribe().expect("subscribed");
    let msg = A2AMessage::user("hello");
    let req = A2ARequest::send_subscribe_with_context(
        1,
        &msg,
        Some("sub-1".to_string()),
        Some("ctx-1".to_string()),
    );
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error(), "sendSubscribe failed: {:?}", resp.error);
    let result = resp.result.unwrap();
    let task_id = result["task"]["id"].as_str().unwrap().to_string();
    // The subscription id is echoed explicitly, not overloaded onto contextId.
    assert_eq!(result["subscriptionId"].as_str(), Some("sub-1"));
    assert_eq!(result["task"]["contextId"].as_str(), Some("ctx-1"));
    let fetched = server
        .handle_a2a_request(A2ARequest::get_task(2, &task_id))
        .await;
    let fetched = fetched.result.unwrap();
    assert_eq!(fetched["task"]["contextId"].as_str(), Some("ctx-1"));
    assert_eq!(fetched["subscriptionId"].as_str(), Some("sub-1"));
    let stored = server.store.get(&task_id).await.unwrap().expect("stored");
    assert_eq!(stored.subscription_id.as_deref(), Some("sub-1"));

    let mut saw_context = false;
    let mut saw_subscription = false;
    let mut saw_completed = false;
    for _ in 0..16 {
        match rx.recv().await {
            Ok(event) => {
                assert_eq!(event.id(), task_id);
                if event.context_id() == Some("ctx-1") {
                    saw_context = true;
                }
                if event.subscription_id() == Some("sub-1") {
                    saw_subscription = true;
                }
                if event.status_value() == Some(TaskStatus::Completed) {
                    saw_completed = true;
                }
                if saw_context && saw_subscription && saw_completed {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    assert!(saw_context, "notifications must echo contextId");
    assert!(saw_subscription, "notifications must echo subscription id");
    assert!(saw_completed);
}

struct AuthThenEchoChain {
    failed_once: std::sync::atomic::AtomicBool,
}

#[async_trait::async_trait]
impl BaseChain for AuthThenEchoChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }
    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }
    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        if !self
            .failed_once
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(ChainError::ExecutionError(
                "authentication required: missing bearer token".to_string(),
            ));
        }
        let input = inputs.get("input").and_then(|v| v.as_str()).unwrap_or("");
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String(input.to_string()),
        )]))
    }
    fn name(&self) -> &str {
        "auth-then-echo"
    }
}

#[tokio::test]
async fn auth_required_error_maps_to_auth_required_and_resumes() {
    let server = A2AServer::new(Arc::new(AuthThenEchoChain {
        failed_once: std::sync::atomic::AtomicBool::new(false),
    }));
    let resp = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hello")))
        .await;
    let task_id = resp.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let mut state = String::new();
    for _ in 0..100 {
        let fetched = server
            .handle_a2a_request(A2ARequest::get_task(2, &task_id))
            .await;
        state = fetched.result.unwrap()["task"]["status"]["state"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        if state == "TASK_STATE_AUTH_REQUIRED" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(state, "TASK_STATE_AUTH_REQUIRED");
    let continued = server
        .handle_a2a_request(A2ARequest::continue_task(
            3,
            &task_id,
            &A2AMessage::user("hello with token"),
        ))
        .await;
    assert!(!continued.is_error());
    let mut final_state = String::new();
    for _ in 0..100 {
        let fetched = server
            .handle_a2a_request(A2ARequest::get_task(4, &task_id))
            .await;
        final_state = fetched.result.unwrap()["task"]["status"]["state"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        if final_state == "TASK_STATE_COMPLETED" {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    assert_eq!(final_state, "TASK_STATE_COMPLETED");
}

#[tokio::test]
async fn multi_tenant_blocks_legacy_ownerless_task_until_admin_migration() {
    let store = crate::store::in_memory_store();
    let legacy =
        A2ATask::new("legacy-1", A2AMessage::user("old")).with_status(TaskStatus::Completed);
    store
        .upsert(StoredTask::new(legacy))
        .await
        .expect("seed legacy task");
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store)
        .with_auth_principal("tok", lc_core::Principal::new("tenant-a", "alice"))
        .with_multi_tenant(true);
    let denied = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(1, "legacy-1"), Some("tok"))
        .await;
    assert!(denied.is_error(), "legacy ownerless task must be denied");
    let migrated = server
        .migrate_task_owner("legacy-1", &lc_core::Principal::new("tenant-a", "alice"))
        .await
        .expect("admin migration");
    assert_eq!(migrated.owner.as_deref(), Some("alice"));
    assert_eq!(migrated.tenant_id.as_deref(), Some("tenant-a"));
    let allowed = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(2, "legacy-1"), Some("tok"))
        .await;
    assert!(!allowed.is_error(), "migrated task should be readable");
}

#[tokio::test]
async fn single_tenant_mode_enforces_tenant_isolation_for_same_owner() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_auth_principal("tok-a", lc_core::Principal::new("tenant-a", "alice"))
        .with_auth_principal("tok-b", lc_core::Principal::new("tenant-b", "alice"));

    let sent = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task(1, &A2AMessage::user("hi")),
            Some("tok-a"),
        )
        .await;
    assert!(!sent.is_error(), "send failed: {:?}", sent.error);
    let task_id = sent.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let denied_get = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(2, &task_id), Some("tok-b"))
        .await;
    assert!(denied_get.is_error(), "cross-tenant get must be denied");
    let denied_cancel = server
        .handle_a2a_request_authenticated(A2ARequest::cancel_task(3, &task_id), Some("tok-b"))
        .await;
    assert!(
        denied_cancel.is_error(),
        "cross-tenant cancel must be denied"
    );

    let input_task = A2ATask::new("input-1", A2AMessage::user("init"))
        .with_status(TaskStatus::InputRequired)
        .with_owner("alice")
        .with_tenant_id("tenant-a");
    store
        .upsert(StoredTask::new(input_task))
        .await
        .expect("seed input task");
    let denied_continue = server
        .handle_a2a_request_authenticated(
            A2ARequest::continue_task(4, "input-1", &A2AMessage::user("more")),
            Some("tok-b"),
        )
        .await;
    assert!(
        denied_continue.is_error(),
        "cross-tenant continuation must be denied"
    );
    let allowed = server
        .handle_a2a_request_authenticated(A2ARequest::get_task(5, "input-1"), Some("tok-a"))
        .await;
    assert!(!allowed.is_error(), "owner tenant must still access task");
}

#[tokio::test]
async fn message_id_idempotency_is_namespaced_by_tenant_and_owner() {
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_auth_principal("tok-a", lc_core::Principal::new("tenant-a", "alice"))
        .with_auth_principal("tok-b", lc_core::Principal::new("tenant-b", "alice"));
    let msg = A2AMessage::user("hello");

    let first = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task_with_message_id(1, &msg, "shared-mid"),
            Some("tok-a"),
        )
        .await;
    assert!(!first.is_error(), "tenant A send failed: {:?}", first.error);
    let id_a = first.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Tenant B reusing the same message_id must not be blocked by tenant A.
    let second = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task_with_message_id(2, &msg, "shared-mid"),
            Some("tok-b"),
        )
        .await;
    assert!(
        !second.is_error(),
        "tenant B send failed: {:?}",
        second.error
    );
    let id_b = second.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(id_a, id_b, "tenants must get separate tasks");

    // Retrying within tenant A is still idempotent.
    let retry = server
        .handle_a2a_request_authenticated(
            A2ARequest::send_task_with_message_id(3, &msg, "shared-mid"),
            Some("tok-a"),
        )
        .await;
    assert!(!retry.is_error());
    assert_eq!(
        retry.result.unwrap()["task"]["id"].as_str(),
        Some(id_a.as_str())
    );
}

#[tokio::test]
async fn workflow_cannot_take_over_legacy_or_overwrite_active_task() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    let legacy =
        A2ATask::new("wf-legacy", A2AMessage::user("old")).with_status(TaskStatus::Completed);
    store
        .upsert(StoredTask::new(legacy))
        .await
        .expect("seed legacy");
    let active = A2ATask::new("wf-active", A2AMessage::user("running"))
        .with_status(TaskStatus::Working)
        .with_owner("alice")
        .with_tenant_id("tenant-a");
    store
        .upsert(StoredTask::new(active))
        .await
        .expect("seed active");

    let server = A2AServer::new(Arc::new(EchoChain))
        .with_store(store.clone())
        .with_auth_principal("tok", lc_core::Principal::new("tenant-a", "alice"))
        .with_multi_tenant(true);

    let legacy_wf =
        A2AWorkflow::new(vec![WorkflowStep::new("s1", "hi")]).with_workflow_id("wf-legacy");
    let legacy_resp = server
        .handle_a2a_request_authenticated(A2ARequest::run_workflow(1, &legacy_wf), Some("tok"))
        .await;
    assert!(
        legacy_resp.is_error(),
        "tenant caller must not claim legacy tenant-less workflow task"
    );
    let untouched = store.get("wf-legacy").await.unwrap().expect("legacy");
    assert!(untouched.task.owner.is_none());
    assert!(untouched.task.tenant_id.is_none());

    let active_wf =
        A2AWorkflow::new(vec![WorkflowStep::new("s1", "hi")]).with_workflow_id("wf-active");
    let active_resp = server
        .handle_a2a_request_authenticated(A2ARequest::run_workflow(2, &active_wf), Some("tok"))
        .await;
    assert!(
        active_resp.is_error(),
        "active workflow task must not be overwritten"
    );
    assert_eq!(
        store.get("wf-active").await.unwrap().unwrap().task.status,
        TaskStatus::Working
    );
}

#[tokio::test]
async fn v1_get_task_preserves_input_auth_and_failure_reasons() {
    let v1_get = |id: u64, task_id: &str| {
        A2ARequest::new(
            id,
            "GetTask",
            Some(serde_json::json!({ "taskId": task_id })),
        )
    };

    // input-required
    let server = A2AServer::new(Arc::new(InputRequiredChain));
    let sent = server
        .handle_a2a_request(A2ARequest::send_task(1, &A2AMessage::user("hi")))
        .await;
    let task_id = sent.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for_status(&server, &task_id, "input-required").await;
    let task = server
        .handle_a2a_request(v1_get(10, &task_id))
        .await
        .result
        .unwrap();
    assert_eq!(task["status"]["state"], "TASK_STATE_INPUT_REQUIRED");
    assert!(
        task["status"]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("please provide your name"),
        "v1 GetTask must preserve the input prompt"
    );

    // auth-required
    let server = A2AServer::new(Arc::new(AuthThenEchoChain {
        failed_once: std::sync::atomic::AtomicBool::new(false),
    }));
    let sent = server
        .handle_a2a_request(A2ARequest::send_task(2, &A2AMessage::user("hello")))
        .await;
    let task_id = sent.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for_status(&server, &task_id, "auth-required").await;
    let task = server
        .handle_a2a_request(v1_get(11, &task_id))
        .await
        .result
        .unwrap();
    assert_eq!(task["status"]["state"], "TASK_STATE_AUTH_REQUIRED");
    assert!(
        task["status"]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("authentication required"),
        "v1 GetTask must preserve the auth prompt"
    );

    // failed
    let server = A2AServer::new(Arc::new(FailChain));
    let sent = server
        .handle_a2a_request(A2ARequest::send_task(3, &A2AMessage::user("boom")))
        .await;
    let task_id = sent.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    wait_for_status(&server, &task_id, "failed").await;
    let task = server
        .handle_a2a_request(v1_get(12, &task_id))
        .await
        .result
        .unwrap();
    assert_eq!(task["status"]["state"], "TASK_STATE_FAILED");
    assert!(
        task["status"]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("intentional failure"),
        "v1 GetTask must preserve the failure reason"
    );
}

#[tokio::test]
async fn send_subscribe_without_context_does_not_impersonate_context_id() {
    let server = echo_server().with_streaming(4);
    let req = A2ARequest::send_subscribe_with_context(
        1,
        &A2AMessage::user("hello"),
        Some("sub-only".to_string()),
        None,
    );
    let resp = server.handle_a2a_request(req).await;
    assert!(!resp.is_error(), "sendSubscribe failed: {:?}", resp.error);
    let result = resp.result.unwrap();
    assert_eq!(result["subscriptionId"].as_str(), Some("sub-only"));
    assert!(
        result["task"].get("contextId").is_none(),
        "subscription id must not be written into contextId"
    );
    let task_id = result["task"]["id"].as_str().unwrap().to_string();
    let fetched = server
        .handle_a2a_request(A2ARequest::get_task(2, &task_id))
        .await
        .result
        .unwrap();
    assert!(fetched["task"].get("contextId").is_none());
    assert_eq!(fetched["subscriptionId"].as_str(), Some("sub-only"));
}

#[tokio::test]
async fn migrate_task_owner_requires_valid_principal_and_snapshot_match() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    let legacy =
        A2ATask::new("legacy-1", A2AMessage::user("old")).with_status(TaskStatus::Completed);
    store
        .upsert(StoredTask::new(legacy))
        .await
        .expect("seed legacy");
    let server = A2AServer::new(Arc::new(EchoChain)).with_store(store.clone());

    assert!(server
        .migrate_task_owner("legacy-1", &lc_core::Principal::new("", "alice"))
        .await
        .is_err());
    assert!(server
        .migrate_task_owner("legacy-1", &lc_core::Principal::new("tenant-a", "   "))
        .await
        .is_err());

    // Stale expected ownership does not apply.
    let migrated_task = store
        .get("legacy-1")
        .await
        .unwrap()
        .unwrap()
        .task
        .clone()
        .with_owner("alice")
        .with_tenant_id("tenant-a");
    assert!(!store
        .compare_and_update_ownership(
            "legacy-1",
            Some("wrong"),
            None,
            StoredTask::new(migrated_task.clone()),
        )
        .await
        .unwrap());

    let ok = server
        .migrate_task_owner("legacy-1", &lc_core::Principal::new("tenant-a", "alice"))
        .await
        .expect("migration");
    assert_eq!(ok.owner.as_deref(), Some("alice"));
    assert_eq!(ok.tenant_id.as_deref(), Some("tenant-a"));
    // The previous (ownerless) snapshot is now stale.
    assert!(!store
        .compare_and_update_ownership(
            "legacy-1",
            None,
            None,
            StoredTask::new(migrated_task.with_owner("bob").with_tenant_id("tenant-b")),
        )
        .await
        .unwrap());
}

#[test]
fn auth_required_detection_structurally_prefers_and_avoids_false_positives() {
    use super::message::is_auth_required;
    assert!(!is_auth_required(&ChainError::ExecutionError(
        "downstream returned 401/authentication failed".to_string()
    )));
    assert!(!is_auth_required(&ChainError::ExecutionError(
        "401".to_string()
    )));
    assert!(!is_auth_required(&ChainError::ExecutionError(
        "downstream returned 401 unauthorized".to_string()
    )));
    assert!(is_auth_required(&ChainError::ExecutionError(
        "authentication required: missing bearer token".to_string()
    )));
    let nested = ChainError::Nested {
        context: "model call".to_string(),
        source: Box::new(crate::AuthError::Required),
    };
    assert!(
        is_auth_required(&nested),
        "structured AuthError source must map to auth-required"
    );
}

#[tokio::test]
async fn migrate_owner_atomically_preserves_concurrent_completion_and_artifacts() {
    let store: Arc<dyn TaskStore> = Arc::new(InMemoryTaskStore::new());
    let legacy =
        A2ATask::new("mig-concurrent", A2AMessage::user("old")).with_status(TaskStatus::Working);
    store
        .upsert(StoredTask::new(legacy))
        .await
        .expect("seed legacy");

    // The administrator's initial read sees an ownerless task.
    let snapshot = store.get("mig-concurrent").await.unwrap().unwrap();
    let expected_owner = snapshot.task.owner.clone();
    let expected_tenant = snapshot.task.tenant_id.clone();

    // Another worker completes the task and appends an artifact before the
    // ownership rewrite lands.
    let mut completed = snapshot.clone();
    completed.task.status = TaskStatus::Completed;
    completed
        .task
        .push_artifact(crate::protocol::A2AArtifact::text("a-1", "final report"));
    completed.result = Some(crate::protocol::A2ATaskResult::new("final report"));
    completed.touch();
    store.upsert(completed).await.unwrap();

    let principal = lc_core::Principal::new("tenant-a", "alice");
    let migrated = store
        .migrate_task_owner(
            "mig-concurrent",
            expected_owner.as_deref(),
            expected_tenant.as_deref(),
            &principal,
        )
        .await
        .unwrap()
        .expect("ownership migrated");
    assert_eq!(migrated.task.owner.as_deref(), Some("alice"));
    assert_eq!(migrated.task.tenant_id.as_deref(), Some("tenant-a"));
    assert_eq!(
        migrated.task.status,
        TaskStatus::Completed,
        "migration must not roll back a concurrent completion"
    );
    assert_eq!(migrated.task.artifacts.len(), 1);
    assert_eq!(
        migrated.result.as_ref().map(|r| r.output.as_str()),
        Some("final report")
    );
    let stored = store.get("mig-concurrent").await.unwrap().unwrap();
    assert_eq!(stored.task.status, TaskStatus::Completed);
    assert_eq!(stored.task.artifacts.len(), 1);
}

#[tokio::test]
async fn send_subscribe_subscription_id_survives_replay_and_continue() {
    // Replay with the same message_id returns the subscription id again.
    let server = echo_server().with_streaming(16);
    let msg = A2AMessage::user("hello");
    let req = A2ARequest::send_subscribe_with_context(
        1,
        &msg,
        Some("sub-replay".to_string()),
        Some("ctx-replay".to_string()),
    )
    .with_message_id("mid-sub-replay");
    let first = server.handle_a2a_request(req.clone()).await;
    assert!(!first.is_error(), "sendSubscribe failed: {:?}", first.error);
    let first = first.result.unwrap();
    let task_id = first["task"]["id"].as_str().unwrap().to_string();
    assert_eq!(first["subscriptionId"].as_str(), Some("sub-replay"));
    let replay = server.handle_a2a_request(req).await;
    assert!(!replay.is_error(), "replay failed: {:?}", replay.error);
    let replay = replay.result.unwrap();
    assert_eq!(replay["task"]["id"].as_str(), Some(task_id.as_str()));
    assert_eq!(replay["subscriptionId"].as_str(), Some("sub-replay"));

    // Continuation preserves the original subscription id.
    let flow = A2AServer::new(Arc::new(InputRequiredChain)).with_streaming(16);
    let sub = flow
        .handle_a2a_request(A2ARequest::send_subscribe_with_context(
            10,
            &A2AMessage::user("hi"),
            Some("sub-continue".to_string()),
            Some("ctx-continue".to_string()),
        ))
        .await;
    assert!(!sub.is_error(), "subscribe failed: {:?}", sub.error);
    let sub = sub.result.unwrap();
    let task_id = sub["task"]["id"].as_str().unwrap().to_string();
    assert_eq!(sub["subscriptionId"].as_str(), Some("sub-continue"));
    wait_for_status(&flow, &task_id, "input-required").await;
    let continued = flow
        .handle_a2a_request(
            A2ARequest::continue_task(11, &task_id, &A2AMessage::user("alice"))
                .with_message_id("mid-sub-continue"),
        )
        .await;
    assert!(
        !continued.is_error(),
        "continue failed: {:?}",
        continued.error
    );
    let continued = continued.result.unwrap();
    assert_eq!(continued["task"]["id"].as_str(), Some(task_id.as_str()));
    assert_eq!(continued["subscriptionId"].as_str(), Some("sub-continue"));
}

#[tokio::test]
async fn message_id_namespaces_do_not_collide_on_delimiter_characters() {
    // The old format joined tenant/owner/message_id with \u{1f}; these two
    // tuples produced the exact same old key. Length-prefixed namespaces must
    // keep them distinct.
    let server = echo_server().with_trust_metadata_owner(true);
    let msg = A2AMessage::user("hello");
    let first = server
        .handle_a2a_request(
            A2ARequest::send_task_with_message_id(1, &msg, "b\u{1f}m1").with_owner("a"),
        )
        .await;
    assert!(!first.is_error(), "first failed: {:?}", first.error);
    let task_a = first.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let second = server
        .handle_a2a_request(
            A2ARequest::send_task_with_message_id(2, &msg, "m1").with_owner("a\u{1f}b"),
        )
        .await;
    assert!(!second.is_error(), "second failed: {:?}", second.error);
    let task_b = second.result.unwrap()["task"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(
        task_a, task_b,
        "different principals must not share a message_id namespace"
    );
}
