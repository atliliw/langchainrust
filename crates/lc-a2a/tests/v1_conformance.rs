//! A2A v1 conformance over the real HTTP server (0.37.0 F07).
//!
//! Recorded environment: protocol version 1.0.1, JSON-RPC transport over HTTP,
//! local workspace toolchain (Rust 1.85 MSRV). These tests are offline: they
//! use a stub chain (no model) and an ephemeral local port.
//!
//! Run: `cargo test -p lc-a2a --features axum --test v1_conformance`

#![cfg(feature = "axum")]

use std::collections::HashMap;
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
    }
    let after = client.get_task(&task_id).await.expect("get");
    assert_eq!(after.artifacts.len(), baseline);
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
