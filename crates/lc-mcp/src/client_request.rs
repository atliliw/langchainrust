//! Client-side handling of server-initiated MCP requests (PROTO-03).
//!
//! MCP is bidirectional JSON-RPC: a server may send a *request* to the client
//! (`sampling/createMessage`, `roots/list`, `elicitation/create`, `ping`). The
//! transports used to answer only `ping` and reject everything else with
//! `-32601`; this module lets an embedding application register a handler that
//! answers the rest.
//!
//! The trait methods are async and `Send + Sync` because a transport may call
//! them from its reader task. Every method defaults to "not implemented"
//! (`-32601`), so a handler only overrides what it actually supports and keeps
//! the historical default behavior for the rest. The `supports_*` predicates
//! default to `true`; override them to `false` so the client advertises only
//! the capabilities it can actually service during `initialize`.

use async_trait::async_trait;
use serde_json::{json, Value};

use crate::elicitation::{ElicitationRequest, ElicitationResponse};
use crate::protocol::MCPError;
use crate::roots::ListRootsResult;
use crate::sampling::{SamplingRequest, SamplingResult};

/// Handles server-initiated requests on a client connection (PROTO-03).
///
/// Register an implementation on [`crate::StdioTransport`] /
/// [`crate::StreamableHttpTransport`] (or via the `connect_with_handler`
/// constructors on the clients). Without a handler every non-`ping` method is
/// answered with `-32601`, which is the pre-existing behavior.
#[async_trait]
pub trait ClientRequestHandler: Send + Sync {
    /// Whether the client advertises the `sampling` capability.
    fn supports_sampling(&self) -> bool {
        true
    }

    /// Whether the client advertises the `roots` capability.
    fn supports_roots(&self) -> bool {
        true
    }

    /// Whether the client advertises the `elicitation` capability.
    fn supports_elicitation(&self) -> bool {
        true
    }

    /// Answers `sampling/createMessage` by running the host's LLM inference.
    async fn sampling_create_message(
        &self,
        _request: SamplingRequest,
    ) -> Result<SamplingResult, MCPError> {
        Err(MCPError::method_not_found())
    }

    /// Answers `roots/list` with the host's declared filesystem roots.
    async fn list_roots(&self) -> Result<ListRootsResult, MCPError> {
        Err(MCPError::method_not_found())
    }

    /// Answers `elicitation/create` by collecting user input through the host.
    async fn elicit(&self, _request: ElicitationRequest) -> Result<ElicitationResponse, MCPError> {
        Err(MCPError::method_not_found())
    }
}

/// Builds the `initialize` capabilities object for an optional handler.
///
/// No handler advertises nothing (the historical behavior). A handler
/// advertises each capability whose `supports_*` predicate is true.
pub fn capabilities_for_handler(
    handler: Option<&std::sync::Arc<dyn ClientRequestHandler>>,
) -> Value {
    let Some(handler) = handler else {
        return json!({});
    };
    let mut capabilities = serde_json::Map::new();
    if handler.supports_sampling() {
        capabilities.insert("sampling".into(), json!({}));
    }
    if handler.supports_roots() {
        // This client has no root-list change notifications.
        capabilities.insert("roots".into(), json!({ "listChanged": false }));
    }
    if handler.supports_elicitation() {
        capabilities.insert("elicitation".into(), json!({}));
    }
    Value::Object(capabilities)
}

/// Dispatches one server-initiated request to `handler`.
///
/// `ping` is answered with `{}` without consulting the handler (as before).
/// Unknown methods and unimplemented trait methods yield `-32601`; malformed
/// params yield `-32602`.
pub async fn answer_client_request(
    handler: &dyn ClientRequestHandler,
    method: &str,
    params: Option<&Value>,
) -> Result<Value, MCPError> {
    match method {
        "ping" => Ok(json!({})),
        "sampling/createMessage" => {
            let request: SamplingRequest = parse_params(params)?;
            let result = handler.sampling_create_message(request).await?;
            to_value(result)
        }
        "roots/list" => {
            let result = handler.list_roots().await?;
            to_value(result)
        }
        "elicitation/create" => {
            let request: ElicitationRequest = parse_params(params)?;
            let result = handler.elicit(request).await?;
            to_value(result)
        }
        _ => Err(MCPError::method_not_found()),
    }
}

/// Decodes request params (a missing `params` member is treated as `null`).
fn parse_params<T: serde::de::DeserializeOwned>(params: Option<&Value>) -> Result<T, MCPError> {
    let value = params.cloned().unwrap_or(Value::Null);
    serde_json::from_value(value)
        .map_err(|e| MCPError::invalid_params(format!("invalid request params: {e}")))
}

/// Serializes a typed handler result back into a JSON-RPC `result`.
fn to_value<T: serde::Serialize>(value: T) -> Result<Value, MCPError> {
    serde_json::to_value(value)
        .map_err(|e| MCPError::new(-32603, format!("failed to encode handler result: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roots::Root;

    struct PingOnly;

    #[async_trait]
    impl ClientRequestHandler for PingOnly {}

    struct RootsOnly;

    #[async_trait]
    impl ClientRequestHandler for RootsOnly {
        fn supports_sampling(&self) -> bool {
            false
        }

        fn supports_elicitation(&self) -> bool {
            false
        }

        async fn list_roots(&self) -> Result<ListRootsResult, MCPError> {
            Ok(ListRootsResult {
                roots: vec![Root {
                    uri: "file:///workspace".into(),
                    name: Some("workspace".into()),
                }],
            })
        }
    }

    #[tokio::test]
    async fn ping_is_answered_without_a_handler_method() {
        let result = answer_client_request(&PingOnly, "ping", None)
            .await
            .unwrap();
        assert_eq!(result, json!({}));
    }

    #[tokio::test]
    async fn unimplemented_method_returns_method_not_found() {
        let params = json!({
            "messages": [{"role": "user", "content": {"type": "text", "text": "hi"}}],
            "maxTokens": 16
        });
        let err = answer_client_request(&PingOnly, "sampling/createMessage", Some(&params))
            .await
            .unwrap_err();
        assert_eq!(err.code, -32601);
    }

    #[tokio::test]
    async fn roots_are_routed_and_capabilities_reflect_support() {
        let result = answer_client_request(&RootsOnly, "roots/list", None)
            .await
            .unwrap();
        assert_eq!(result["roots"][0]["uri"], "file:///workspace");

        let handler: std::sync::Arc<dyn ClientRequestHandler> = std::sync::Arc::new(RootsOnly);
        let caps = capabilities_for_handler(Some(&handler));
        assert!(caps.get("roots").is_some());
        assert!(caps.get("sampling").is_none());
        assert!(caps.get("elicitation").is_none());
    }

    #[tokio::test]
    async fn malformed_params_return_invalid_params() {
        let err = answer_client_request(
            &PingOnly,
            "sampling/createMessage",
            Some(&json!({ "messages": "nope" })),
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, -32602);
    }
}
