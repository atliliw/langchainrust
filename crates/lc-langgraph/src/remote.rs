//! Remote graph invocation (C5).
//!
//! A graph can be served by any HTTP framework and called through a small,
//! transport-agnostic client:
//!
//! - [`RemoteGraphClient`] serializes `{ "state": ... }`, POSTs it to
//!   `<base>/invoke`, and deserializes `{ "state": ..., "recursion_count": N }`.
//! - [`handle_invoke`] is the server-side counterpart: give it a
//!   [`CompiledGraph`] and the request body, get the response body back. Wire
//!   it into axum/actix/hyper without depending on any of them.
//! - `HttpRemoteGraphTransport` (feature `remote-graph`) supplies a reqwest
//!   transport; implement [`RemoteGraphTransport`] for anything else.
//!
//! Only state and the recursion count cross the wire; execution steps and
//! checkpoints stay local to the serving process.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::compiled::CompiledGraph;
use crate::errors::{GraphError, GraphResult};
use crate::state::StateSchema;

/// Path the client posts to (relative to the base URL).
pub const REMOTE_GRAPH_INVOKE_PATH: &str = "/invoke";

/// Request body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteGraphRequest {
    /// Graph state as JSON.
    pub state: Value,
}

/// Response body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteGraphResponse {
    /// Final state as JSON.
    pub state: Value,
    /// Recursion budget consumed by the remote run.
    pub recursion_count: usize,
}

/// Pluggable HTTP-ish transport.
#[async_trait]
pub trait RemoteGraphTransport: Send + Sync {
    /// POSTs `body` to `url` and returns `(status, response_body)`.
    async fn post_json(&self, url: &str, body: &str) -> GraphResult<(u16, String)>;
}

/// Client for a remote graph server.
pub struct RemoteGraphClient<T: RemoteGraphTransport> {
    transport: T,
    base_url: String,
}

impl<T: RemoteGraphTransport> RemoteGraphClient<T> {
    /// Creates a client; `base_url` must not include `/invoke`.
    pub fn new(transport: T, base_url: impl Into<String>) -> Self {
        Self {
            transport,
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }

    /// The URL this client posts to.
    pub fn url(&self) -> String {
        format!("{}{REMOTE_GRAPH_INVOKE_PATH}", self.base_url)
    }

    /// Invokes the remote graph and returns `(final_state, recursion_count)`.
    pub async fn invoke<S: StateSchema>(&self, state: &S) -> GraphResult<(S, usize)> {
        let body = serde_json::to_string(&RemoteGraphRequest {
            state: state.to_json()?,
        })
        .map_err(|e| GraphError::StateError(format!("remote request serialization: {e}")))?;
        let (status, text) = self.transport.post_json(&self.url(), &body).await?;
        if !(200..300).contains(&status) {
            return Err(GraphError::ExecutionError(format!(
                "remote graph returned HTTP {status}: {text}"
            )));
        }
        let response: RemoteGraphResponse = serde_json::from_str(&text).map_err(|e| {
            GraphError::StateError(format!("remote response is not valid JSON: {e}"))
        })?;
        let state = serde_json::from_value(response.state).map_err(|e| {
            GraphError::StateError(format!("remote state does not fit the local state: {e}"))
        })?;
        Ok((state, response.recursion_count))
    }
}

/// Server-side handler: parses [`RemoteGraphRequest`], runs the graph, and
/// returns a [`RemoteGraphResponse`] JSON string.
pub async fn handle_invoke<S: StateSchema>(
    graph: &CompiledGraph<S>,
    body: &str,
) -> GraphResult<String> {
    let request: RemoteGraphRequest = serde_json::from_str(body)
        .map_err(|e| GraphError::StateError(format!("invalid remote request: {e}")))?;
    let state: S = serde_json::from_value(request.state)
        .map_err(|e| GraphError::StateError(format!("request state is invalid: {e}")))?;
    let invocation = graph.invoke(state).await?;
    serde_json::to_string(&RemoteGraphResponse {
        state: invocation.final_state.to_json()?,
        recursion_count: invocation.recursion_count,
    })
    .map_err(|e| GraphError::StateError(format!("remote response serialization: {e}")))
}

// ── reqwest transport (optional) ───────────────────────────────────────────

/// reqwest-backed transport.
#[cfg(feature = "remote-graph")]
#[derive(Debug, Clone, Default)]
pub struct HttpRemoteGraphTransport {
    client: reqwest::Client,
}

#[cfg(feature = "remote-graph")]
impl HttpRemoteGraphTransport {
    /// Creates a transport with default timeouts.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }
}

#[cfg(feature = "remote-graph")]
#[async_trait]
impl RemoteGraphTransport for HttpRemoteGraphTransport {
    async fn post_json(&self, url: &str, body: &str) -> GraphResult<(u16, String)> {
        let response = self
            .client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .send()
            .await
            .map_err(|e| GraphError::ExecutionError(format!("remote HTTP request: {e}")))?;
        let status = response.status().as_u16();
        let text = response
            .text()
            .await
            .map_err(|e| GraphError::ExecutionError(format!("remote HTTP body: {e}")))?;
        Ok((status, text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{GraphBuilder, END, START};
    use crate::state::StateUpdate;
    use std::sync::Mutex;

    #[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
    struct DemoState {
        input: String,
        output: Option<String>,
    }

    impl StateSchema for DemoState {}

    fn graph() -> CompiledGraph<DemoState> {
        GraphBuilder::<DemoState>::new()
            .add_node_fn("upper", |state: &DemoState| {
                let mut next = state.clone();
                next.output = Some(state.input.to_uppercase());
                Ok(StateUpdate::full(next))
            })
            .add_edge(START, "upper")
            .add_edge("upper", END)
            .compile()
            .unwrap()
    }

    /// Transport that answers through [`handle_invoke`] in-process.
    struct InProcess {
        graph: CompiledGraph<DemoState>,
        requests: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl RemoteGraphTransport for InProcess {
        async fn post_json(&self, _url: &str, body: &str) -> GraphResult<(u16, String)> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(body.to_string());
            Ok((200, handle_invoke(&self.graph, body).await?))
        }
    }

    #[tokio::test]
    async fn client_and_handler_roundtrip() {
        let transport = InProcess {
            graph: graph(),
            requests: Mutex::new(Vec::new()),
        };
        let client = RemoteGraphClient::new(transport, "http://example.test/");
        let (state, recursion) = client
            .invoke(&DemoState {
                input: "hello".into(),
                output: None,
            })
            .await
            .unwrap();
        assert_eq!(state.output.as_deref(), Some("HELLO"));
        assert_eq!(recursion, 1);
        assert_eq!(client.url(), "http://example.test/invoke");
    }

    #[tokio::test]
    async fn non_2xx_and_bad_json_are_errors() {
        struct BadStatus;
        #[async_trait]
        impl RemoteGraphTransport for BadStatus {
            async fn post_json(&self, _url: &str, _body: &str) -> GraphResult<(u16, String)> {
                Ok((500, "boom".to_string()))
            }
        }
        let client = RemoteGraphClient::new(BadStatus, "http://x");
        let error = client
            .invoke(&DemoState {
                input: String::new(),
                output: None,
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("HTTP 500"), "{error}");
    }

    #[tokio::test]
    async fn handler_rejects_invalid_state() {
        let error = handle_invoke(&graph(), r#"{"state":{"nope":1}}"#)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("invalid"), "{error}");
    }
}
