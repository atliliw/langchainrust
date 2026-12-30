//! Official A2A SDK (`a2a-rs`) interop: a spec-compliant client drives OUR
//! server over its HTTP JSON-RPC endpoint.
//!
//! This test is gated behind the `official-sdk` feature (and a `[[test]]`
//! `required-features`) because `a2a-rs` requires rustc >= 1.96 — above the
//! workspace MSRV 1.85 and the local default toolchain. It runs in CI on a
//! newer toolchain; the default build never compiles it.
//!
//! Run: `cargo test -p lc-a2a --features official-sdk --test official_sdk_interop`
//!
//! The server here uses a stub chain (no model) so the round-trip is fully
//! offline. The point is wire compatibility: a2a-rs sends `message/send`, and
//! our server must route it (not answer `-32601` method_not_found).

#![cfg(feature = "official-sdk")]

use std::collections::HashMap;
use std::sync::Arc;

use a2a_rs::domain::{Message, SendCompletion, TaskStateExt};
use a2a_rs::{JsonRpcClient, Transport};
use lc_a2a::A2AServer;
use lc_chains::base::{BaseChain, ChainError, ChainResult};
use serde_json::Value;

/// A stub chain that echoes the input, so no model/network is needed.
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

/// A slow chain that stays in flight so the official SDK can cancel it.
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
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        Ok(HashMap::from([(
            "output".to_string(),
            Value::String("late".to_string()),
        )]))
    }
    fn name(&self) -> &str {
        "slow-chain"
    }
}

/// Start our `A2AServer` on an ephemeral port and return its base URL.
async fn start_server() -> String {
    start_server_with(Arc::new(EchoChain)).await
}

async fn start_server_with(chain: Arc<dyn BaseChain>) -> String {
    let server = A2AServer::new(chain);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = server.serve_on(listener).await;
    });
    format!("http://127.0.0.1:{port}")
}

/// The official client must be able to send a message to our server and receive
/// a task back — not a `method_not_found` JSON-RPC error.
#[tokio::test]
async fn official_sdk_client_drives_our_server() {
    let url = start_server().await;
    let client = JsonRpcClient::new(url.clone());

    let task = client
        .send_task_message(
            None,
            &Message::user_text("hello".to_string(), "m1".to_string()),
            None,
            None,
            SendCompletion::WhenCreated,
        )
        .await
        .expect("a2a-rs client must reach our server and get a task back");

    assert!(!task.id.is_empty(), "task must carry an id");
    // Recover the result with a fresh official client using only the remote
    // identity returned by the original transport.
    let task_id = task.id.clone();
    let context_id = task.context_id.clone();
    drop(client);
    let client = JsonRpcClient::new(url);
    let mut fetched = client
        .get_task(&task_id, None)
        .await
        .expect("fresh SDK client can recover the task");
    for _ in 0..200 {
        if fetched.status.state.is_terminal() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        fetched = client
            .get_task(&fetched.id, None)
            .await
            .expect("a2a-rs client must be able to get_task from our server");
    }
    assert!(
        fetched.status.state.is_terminal(),
        "task must settle to a terminal state"
    );
    assert_eq!(
        fetched.status.state.as_known(),
        Some(a2a_rs::domain::TaskState::TASK_STATE_COMPLETED)
    );
    assert_eq!(fetched.id, task_id);
    assert_eq!(fetched.context_id, context_id);
    assert_eq!(
        fetched.artifacts.len(),
        1,
        "completed task persists its artifact"
    );
    let artifact_json = serde_json::to_string(&fetched.artifacts).unwrap();
    assert!(
        artifact_json.contains("hello"),
        "artifact must contain the echoed output: {artifact_json}"
    );
}

#[tokio::test]
async fn official_sdk_client_cancels_an_in_flight_task() {
    let url = start_server_with(Arc::new(SlowChain)).await;
    let client = JsonRpcClient::new(url);
    let task = client
        .send_task_message(
            None,
            &Message::user_text("slow".to_string(), "m-cancel".to_string()),
            None,
            None,
            SendCompletion::WhenCreated,
        )
        .await
        .expect("a2a-rs send must return a task handle");
    let cancelled = client
        .cancel_task(&task.id)
        .await
        .expect("a2a-rs cancel_task must be accepted");
    assert!(cancelled.status.state.is_terminal());
    assert_eq!(
        cancelled.status.state.as_known(),
        Some(a2a_rs::domain::TaskState::TASK_STATE_CANCELED)
    );
}
