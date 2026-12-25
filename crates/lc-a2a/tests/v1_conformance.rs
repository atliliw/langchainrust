//! A2A v1 conformance over the real HTTP server (0.37.0 F07).
//!
//! Recorded environment: protocol version 1.0.1, JSON-RPC transport over HTTP,
//! local workspace toolchain (Rust 1.85 MSRV). These tests are offline: they
//! use a stub chain (no model) and an ephemeral local port.
//!
//! Run: `cargo test -p lc-a2a --features axum --test v1_conformance`

#![cfg(feature = "axum")]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use lc_a2a::protocol::{A2ARequest, A2ATransport, AgentInterface, TaskStatus};
use lc_a2a::{
    A2AClient, A2AMessage, A2AProgressView, A2AServer, AgentCard, AgentProgressPhase, AgentSkill,
};
use lc_chains::base::{BaseChain, ChainError, ChainResult};
use serde_json::{json, Value};

/// Stub chain that echoes the input.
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
        let input = inputs.get("input").and_then(Value::as_str).unwrap_or("");
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String(input.to_string()),
        )]))
    }
    fn name(&self) -> &str {
        "echo-chain"
    }
}

/// Stub chain that stays in flight long enough to observe a cancellation.
struct SlowChain;

#[async_trait::async_trait]
impl BaseChain for SlowChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }
    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }
    async fn invoke(&self, _inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        tokio::time::sleep(Duration::from_secs(5)).await;
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String("late".to_string()),
        )]))
    }
    fn name(&self) -> &str {
        "slow-chain"
    }
}

async fn spawn(server: A2AServer) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = server.serve_on(listener).await;
    });
    format!("http://127.0.0.1:{port}")
}

fn v1_card() -> AgentCard {
    AgentCard::new("planner", "plans long-running tasks", "http://127.0.0.1")
        .with_protocol_version("1.0.1")
        .with_supported_interface(AgentInterface::new("1.0.1", A2ATransport::JsonRpc, "/"))
        .with_skill(AgentSkill::new("plan", "Plan", "Plans the task"))
}

#[tokio::test]
async fn v1_discovery_and_async_delegation() {
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_card(v1_card())
        .with_supported_protocol_version("1.0.1");
    let base = spawn(server).await;
    let client = A2AClient::new(base).expect("valid client");

    // Discovery: v1.0.1 card with typed interface and negotiation.
    let card = client.get_agent_card().await.expect("card served");
    assert_eq!(card.protocol_version, "1.0.1");
    assert!(card.is_v101());
    let interface = card
        .negotiate(A2ATransport::JsonRpc, &["1.0.1"])
        .expect("negotiates 1.0.1 JSON-RPC");
    assert_eq!(interface.protocol_version, "1.0.1");
    assert_eq!(card.skills[0].id, "plan");

    // A request that explicitly speaks 1.0.1 is accepted.
    let response = client
        .post_request(
            A2ARequest::get_task(1, "does-not-exist")
                .with_metadata(json!({"protocolVersion": "1.0.1"})),
        )
        .await
        .expect("transport ok");
    if let Some(error) = &response.error {
        assert_ne!(
            error.code, -32600,
            "1.0.1 must not be rejected as a version"
        );
    }

    // Async delegation: send returns immediately, polling reaches completion.
    let sent = client
        .send_task(A2AMessage::user("delegated task"))
        .await
        .expect("task accepted");
    let task_id = sent.id.clone();
    let mut task = sent;
    for _ in 0..200 {
        if task.status.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        task = client.get_task(&task_id).await.expect("poll");
    }
    assert_eq!(task.status, TaskStatus::Completed);
    let view = A2AProgressView::from_task(&task);
    assert_eq!(view.phase, AgentProgressPhase::Succeeded);
    assert_eq!(view.raw_status, "TASK_STATE_COMPLETED");
    assert!(view.terminal);
    let details = client.get_task_details(&task_id).await.expect("details");
    assert_eq!(
        details.result.as_ref().map(|result| result.output.as_str()),
        Some("delegated task")
    );
    // The completed task persists its output artifact for late readers.
    assert_eq!(details.task.artifacts.len(), 1);
    assert_eq!(
        details.task.artifacts[0].text_content().as_deref(),
        Some("delegated task")
    );
    let get_task_v1 = client
        .post_request(A2ARequest::new(
            2,
            "GetTask",
            Some(json!({ "taskId": task_id })),
        ))
        .await
        .expect("GetTask transport ok");
    let v1_task = get_task_v1.result.expect("v1 task");
    assert_eq!(v1_task["id"].as_str(), Some(task_id.as_str()));
    assert_eq!(v1_task["artifacts"].as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn resubscribe_and_poll_do_not_duplicate_artifacts() {
    let server = A2AServer::new(Arc::new(EchoChain)).with_streaming(16);
    let base = spawn(server).await;
    let client = A2AClient::new(base).expect("valid client");
    let mut task = client
        .send_task(A2AMessage::user("stream me"))
        .await
        .expect("task accepted");
    let task_id = task.id.clone();
    for _ in 0..200 {
        if task.status.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        task = client.get_task(&task_id).await.expect("poll");
    }
    assert_eq!(task.status, TaskStatus::Completed);
    let baseline = task.artifacts.len();
    assert_eq!(
        baseline, 1,
        "completed task must persist one output artifact"
    );
    assert_eq!(
        task.artifacts[0].text_content().as_deref(),
        Some("stream me")
    );

    // Reconnecting to the event stream returns the existing task; it never
    // creates a new task or appends duplicate artifacts.
    for request_id in 2..4 {
        let response = client
            .post_request(A2ARequest::new(
                request_id,
                "tasks/resubscribe",
                Some(json!({ "taskId": task_id })),
            ))
            .await
            .expect("resubscribe transport ok");
        assert!(
            response.error.is_none(),
            "resubscribe failed: {:?}",
            response.error
        );
        let current = response.result.expect("task payload");
        assert_eq!(current["task"]["id"].as_str(), Some(task_id.as_str()));
        assert_eq!(
            current["task"]["artifacts"].as_array().map(Vec::len),
            Some(baseline)
        );
        assert_eq!(
            current["result"]["output"].as_str(),
            Some("stream me"),
            "resubscribe must include the persisted task result"
        );
    }
    let after = client.get_task(&task_id).await.expect("get");
    assert_eq!(after.artifacts.len(), baseline);
    let details = client.get_task_details(&task_id).await.expect("details");
    assert_eq!(details.task.artifacts.len(), 1);
    assert_eq!(
        details.result.as_ref().map(|result| result.output.as_str()),
        Some("stream me")
    );
}

#[tokio::test]
async fn multi_tenant_principals_isolate_tenant_and_owner() {
    use lc_core::Principal;
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_auth_principal("tok-a-alice", Principal::new("tenant-a", "alice"))
        .with_auth_principal("tok-a-carol", Principal::new("tenant-a", "carol"))
        .with_auth_principal("tok-b-bob", Principal::new("tenant-b", "alice"))
        .with_multi_tenant(true);
    let base = spawn(server).await;
    let alice_a = A2AClient::builder(base.clone())
        .bearer_token("tok-a-alice")
        .build()
        .unwrap();
    let carol_a = A2AClient::builder(base.clone())
        .bearer_token("tok-a-carol")
        .build()
        .unwrap();
    let bob_b = A2AClient::builder(base)
        .bearer_token("tok-b-bob")
        .build()
        .unwrap();

    let task = alice_a
        .send_task(A2AMessage::user("tenant scoped"))
        .await
        .expect("alice@a sends");
    let task_id = task.id.clone();
    // Same tenant, different owner is denied.
    assert!(carol_a.get_task(&task_id).await.is_err());
    assert!(carol_a.cancel_task(&task_id).await.is_err());
    // Different tenant with the same owner subject is denied.
    assert!(bob_b.get_task(&task_id).await.is_err());
    assert!(bob_b.cancel_task(&task_id).await.is_err());
    let error = bob_b
        .post_request(A2ARequest::continue_task(
            99,
            &task_id,
            &A2AMessage::user("hijack"),
        ))
        .await
        .expect("transport ok")
        .error
        .expect("cross-tenant continue rejected");
    assert_eq!(error.code, -32003);
    // Owner still sees its task.
    let seen = alice_a.get_task(&task_id).await.expect("alice reads");
    assert_eq!(seen.owner.as_deref(), Some("alice"));
    assert_eq!(seen.tenant_id.as_deref(), Some("tenant-a"));
}

#[tokio::test]
async fn shared_token_cannot_access_identity_bound_tasks() {
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_auth_token("shared-token")
        .with_auth_identity("tok-alice", "alice");
    let base = spawn(server).await;
    let shared = A2AClient::builder(base.clone())
        .bearer_token("shared-token")
        .build()
        .unwrap();
    let alice = A2AClient::builder(base)
        .bearer_token("tok-alice")
        .build()
        .unwrap();
    let shared_task = shared
        .send_task(A2AMessage::user("shared task"))
        .await
        .expect("shared sends");
    let alice_task = alice
        .send_task(A2AMessage::user("alice task"))
        .await
        .expect("alice sends");
    // Shared token owns its own task but cannot touch an identity-bound task.
    assert!(shared.get_task(&alice_task.id).await.is_err());
    assert!(shared.cancel_task(&alice_task.id).await.is_err());
    assert!(shared.get_task(&shared_task.id).await.is_ok());
    // Identity token cannot touch a shared-owned task.
    assert!(alice.get_task(&shared_task.id).await.is_err());
}

#[tokio::test]
async fn cross_tenant_query_and_cancel_are_rejected() {
    let server = A2AServer::new(Arc::new(EchoChain))
        .with_auth_identity("tok-alice", "alice")
        .with_auth_identity("tok-bob", "bob");
    let base = spawn(server).await;
    let alice = A2AClient::builder(base.clone())
        .bearer_token("tok-alice")
        .build()
        .expect("alice client");
    let bob = A2AClient::builder(base)
        .bearer_token("tok-bob")
        .build()
        .expect("bob client");

    let task = alice
        .send_task(A2AMessage::user("alice only"))
        .await
        .expect("alice sends");
    let task_id = task.id.clone();
    let error = bob.get_task(&task_id).await.expect_err("bob must not read");
    assert!(
        error.to_string().to_lowercase().contains("own")
            || error.to_string().to_lowercase().contains("forbidden"),
        "unexpected error: {error}"
    );
    let error = bob
        .cancel_task(&task_id)
        .await
        .expect_err("bob must not cancel");
    assert!(
        error.to_string().to_lowercase().contains("own")
            || error.to_string().to_lowercase().contains("forbidden"),
        "unexpected error: {error}"
    );
    // Alice still sees her task.
    let seen = alice.get_task(&task_id).await.expect("alice reads");
    assert_eq!(seen.id, task_id);
}

#[tokio::test]
async fn cancel_moves_task_to_cancelled_phase() {
    let server = A2AServer::new(Arc::new(SlowChain));
    let base = spawn(server).await;
    let client = A2AClient::new(base).expect("valid client");
    let task = client
        .send_task(A2AMessage::user("slow"))
        .await
        .expect("task accepted");
    let cancelled = client.cancel_task(&task.id).await.expect("cancel");
    assert_eq!(cancelled.status, TaskStatus::Cancelled);
    let view = A2AProgressView::from_task(&cancelled);
    assert_eq!(view.phase, AgentProgressPhase::Cancelled);
    assert_eq!(view.raw_status, "TASK_STATE_CANCELED");
    // Cancellation is idempotent.
    let again = client
        .cancel_task(&task.id)
        .await
        .expect("idempotent cancel");
    assert_eq!(again.status, TaskStatus::Cancelled);
}

/// Stub chain that counts invocations so idempotent retries can be asserted.
struct CountingEchoChain {
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl BaseChain for CountingEchoChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }
    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }
    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let input = inputs.get("input").and_then(Value::as_str).unwrap_or("");
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String(input.to_string()),
        )]))
    }
    fn name(&self) -> &str {
        "counting-echo"
    }
}

/// Stub chain that asks for input until the continuation contains "answer".
struct AskFirstChain {
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl BaseChain for AskFirstChain {
    fn input_keys(&self) -> Vec<&str> {
        vec!["input"]
    }
    fn output_keys(&self) -> Vec<&str> {
        vec!["output"]
    }
    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let input = inputs.get("input").and_then(Value::as_str).unwrap_or("");
        if !input.contains("answer") {
            return Err(ChainError::MissingInput("scope".to_string()));
        }
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String(format!("done: {input}")),
        )]))
    }
    fn name(&self) -> &str {
        "ask-first"
    }
}

async fn wait_terminal(client: &A2AClient, task_id: &str) -> lc_a2a::A2ATask {
    let mut task = client.get_task(task_id).await.expect("poll");
    for _ in 0..300 {
        if task.status.is_terminal() {
            return task;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        task = client.get_task(task_id).await.expect("poll");
    }
    panic!(
        "task {task_id} did not reach a terminal state: {:?}",
        task.status
    );
}

#[tokio::test]
async fn v1_nested_message_id_is_idempotent() {
    let calls = Arc::new(AtomicUsize::new(0));
    let server = A2AServer::new(Arc::new(CountingEchoChain {
        calls: Arc::clone(&calls),
    }));
    let base = spawn(server).await;
    let client = A2AClient::new(base).expect("valid client");

    // A2A v1 places messageId inside the message object (not params.metadata).
    let message = A2AMessage::user("nested idempotency").with_message_id("v1-nested-idem");
    let first = client
        .post_request(A2ARequest::send_task(1, &message))
        .await
        .expect("first send");
    assert!(first.error.is_none(), "unexpected error: {:?}", first.error);
    let first_id = first.result.unwrap()["task"]["id"]
        .as_str()
        .expect("task id")
        .to_string();

    let retry = client
        .post_request(A2ARequest::send_task(2, &message))
        .await
        .expect("retry send");
    assert!(retry.error.is_none(), "unexpected error: {:?}", retry.error);
    assert_eq!(
        retry.result.unwrap()["task"]["id"].as_str(),
        Some(first_id.as_str()),
        "nested message.messageId retry must return the existing task"
    );

    let task = wait_terminal(&client, &first_id).await;
    assert_eq!(task.status, TaskStatus::Completed);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "idempotent retry must not invoke the chain twice"
    );
}

#[tokio::test]
async fn v1_nested_task_id_continues_and_nested_context_id_is_persisted() {
    let calls = Arc::new(AtomicUsize::new(0));
    let server = A2AServer::new(Arc::new(AskFirstChain {
        calls: Arc::clone(&calls),
    }));
    let base = spawn(server).await;
    let client = A2AClient::new(base).expect("valid client");

    // contextId is sent inside the message (A2A v1 shape).
    let first = client
        .post_request(A2ARequest::send_task(
            1,
            &A2AMessage::user("start check").with_context_id("ctx-nested"),
        ))
        .await
        .expect("first send");
    assert!(first.error.is_none(), "unexpected error: {:?}", first.error);
    let task_id = first.result.unwrap()["task"]["id"]
        .as_str()
        .expect("task id")
        .to_string();

    let mut waiting = client.get_task(&task_id).await.expect("poll");
    for _ in 0..300 {
        if waiting.status == TaskStatus::InputRequired {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        waiting = client.get_task(&task_id).await.expect("poll");
    }
    assert_eq!(waiting.status, TaskStatus::InputRequired);
    assert_eq!(
        waiting.context_id.as_deref(),
        Some("ctx-nested"),
        "message.contextId must be persisted on the task"
    );

    // A2A v1 continuation carries taskId inside the message object.
    let continuation = A2AMessage::user("answer scope").with_task_id(task_id.clone());
    let resumed = client
        .post_request(A2ARequest::send_task(2, &continuation))
        .await
        .expect("continuation send");
    assert!(
        resumed.error.is_none(),
        "unexpected error: {:?}",
        resumed.error
    );
    assert_eq!(
        resumed.result.unwrap()["task"]["id"].as_str(),
        Some(task_id.as_str()),
        "nested message.taskId must continue the same task"
    );

    let completed = wait_terminal(&client, &task_id).await;
    assert_eq!(completed.status, TaskStatus::Completed);
    assert_eq!(completed.context_id.as_deref(), Some("ctx-nested"));
    let details = client.get_task_details(&task_id).await.expect("details");
    assert!(details
        .result
        .as_ref()
        .is_some_and(|result| result.output.contains("done:")));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "the original task must run once and resume once"
    );
}
