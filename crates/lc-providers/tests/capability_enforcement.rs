//! Phase-2 capability enforcement on the OpenAI-compatible request path.

#[allow(dead_code)]
mod common;

use common::{routes, MockResponse, MockServer, Routes};
use futures_util::StreamExt;
use lc_core::language_models::BaseChatModel;
use lc_core::model_registry::{
    CapabilityActionKind, CapabilityEnforcement, CapabilityEvent, CapabilityObserver,
    CapabilityPolicy, ModelCapabilities, StreamingFallback, StructuredFallback, ToolsFallback,
    VisionFallback,
};
use lc_core::tools::ToolDefinition;
use lc_providers::{OpenAIChat, OpenAIConfig};
use lc_schema::{ImageContent, Message};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

async fn server_with_content(content: &str) -> MockServer {
    let completion = json!({
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
    .to_string();
    let routes: Routes = routes::build(vec![(
        "/v1/chat/completions".to_string(),
        MockResponse::json(200, completion),
    )]);
    common::spawn_mock_server_capture(routes).await
}

async fn server() -> MockServer {
    server_with_content("ok").await
}

fn config(server: &MockServer) -> OpenAIConfig {
    OpenAIConfig::new("test-key")
        .with_base_url(format!("http://{}/v1", server.addr))
        .with_model("m")
}

fn body(server: &MockServer) -> Value {
    let text = server
        .last_body
        .lock()
        .unwrap()
        .clone()
        .expect("request body captured");
    serde_json::from_str(&text).expect("request body is JSON")
}

#[tokio::test]
async fn unsupported_tools_fail_before_any_request() {
    let routes: Routes = routes::build(vec![]);
    let server = common::spawn_mock_server_capture(routes).await;
    let config = config(&server).with_capabilities(ModelCapabilities {
        tools: false,
        ..ModelCapabilities::default()
    });
    let chat = OpenAIChat::new(config).bind_tools(vec![ToolDefinition::new("t", "d")]);

    let error = chat
        .chat(vec![Message::human("hi")], None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("tool calling"), "{error}");
    assert!(
        server.last_body.lock().unwrap().is_none(),
        "capability failure must happen before the HTTP request"
    );
}

#[tokio::test]
async fn json_mode_fallback_omits_tools() {
    let server = server().await;
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            tools: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            tools: ToolsFallback::JsonMode,
            ..CapabilityPolicy::default()
        });
    let chat = OpenAIChat::new(config).bind_tools(vec![ToolDefinition::new("t", "d")]);

    chat.chat(vec![Message::human("hi")], None).await.unwrap();
    let body = body(&server);
    assert!(body.get("tools").is_none(), "{body}");
    assert!(body.get("tool_choice").is_none(), "{body}");
}

#[tokio::test]
async fn streaming_fallback_returns_one_chunk() {
    let server = server().await;
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            streaming: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            streaming: StreamingFallback::NonStreaming,
            ..CapabilityPolicy::default()
        });
    let chat = OpenAIChat::new(config);

    let mut stream = chat
        .stream_chat(vec![Message::human("hi")], None)
        .await
        .unwrap();
    let mut chunks = Vec::new();
    while let Some(item) = stream.next().await {
        chunks.push(item.unwrap());
    }
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].text, "ok");
    assert_eq!(body(&server)["stream"], json!(false));
}

#[tokio::test]
async fn vision_fallback_drops_images() {
    let server = server().await;
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            vision: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            vision: VisionFallback::DropImages,
            ..CapabilityPolicy::default()
        });
    let chat = OpenAIChat::new(config);

    let message = Message::human("describe")
        .with_image(ImageContent::from_url("https://example.test/cat.png"));
    chat.chat(vec![message], None).await.unwrap();
    let body = body(&server);
    assert_eq!(body["messages"][0]["content"], json!("describe"));
    assert!(!body.to_string().contains("image_url"), "{body}");
}

#[tokio::test]
async fn enforcement_off_keeps_legacy_behavior() {
    let server = server().await;
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            tools: false,
            ..ModelCapabilities::default()
        })
        .with_capability_enforcement(CapabilityEnforcement::Off);
    let chat = OpenAIChat::new(config).bind_tools(vec![ToolDefinition::new("t", "d")]);

    chat.chat(vec![Message::human("hi")], None).await.unwrap();
    assert_eq!(body(&server)["tools"][0]["function"]["name"], json!("t"));
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct Answer {
    value: i32,
}

#[tokio::test]
async fn structured_prompt_fallback_parses_content_without_response_format() {
    let server = server_with_content(r#"{"value":42}"#).await;
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            structured_output: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            structured_output: StructuredFallback::PromptAndParse,
            ..CapabilityPolicy::default()
        });
    let chat = OpenAIChat::new(config);

    let answer: Answer = chat
        .with_json_schema_output::<Answer>()
        .invoke(vec![Message::human("give me a value")])
        .await
        .unwrap();
    assert_eq!(answer.value, 42);

    let body = body(&server);
    assert!(body.get("response_format").is_none(), "{body}");
    let system = body["messages"][0]["content"]
        .as_str()
        .expect("schema prompt injected");
    // The fallback prompt embeds the JSON-schema payload; it never mentions the
    // `response_format` field (that field is precisely what the fallback avoids).
    assert!(system.contains("json_schema"), "{system}");
    assert!(system.contains("value"), "{system}");
}

#[tokio::test]
async fn structured_parse_failure_gets_one_repair_round() {
    let server = server_with_content("not json").await;
    let config = config(&server);
    let chat = OpenAIChat::new(config);

    let error = chat
        .with_json_schema_output::<Answer>()
        .invoke(vec![Message::human("give me a value")])
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("after one repair"), "{message}");
}

#[derive(Default)]
struct RecordingObserver {
    events: Mutex<Vec<CapabilityEvent>>,
}

impl CapabilityObserver for RecordingObserver {
    fn on_capability_decision(&self, event: &CapabilityEvent) {
        self.events.lock().unwrap().push(event.clone());
    }
}

impl RecordingObserver {
    fn events(&self) -> Vec<CapabilityEvent> {
        self.events.lock().unwrap().clone()
    }
}

#[tokio::test]
async fn observer_sees_native_and_degraded_actions() {
    let native_server = server().await;
    let observer = Arc::new(RecordingObserver::default());
    let native_config = config(&native_server)
        .with_capabilities(ModelCapabilities {
            tools: true,
            ..ModelCapabilities::default()
        })
        .with_capability_observer(observer.clone());
    let chat = OpenAIChat::new(native_config).bind_tools(vec![ToolDefinition::new("t", "d")]);
    chat.chat(vec![Message::human("hi")], None).await.unwrap();

    let degraded_server = server().await;
    let observer2 = Arc::new(RecordingObserver::default());
    let degraded_config = config(&degraded_server)
        .with_capabilities(ModelCapabilities {
            tools: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            tools: ToolsFallback::JsonMode,
            ..CapabilityPolicy::default()
        })
        .with_capability_observer(observer2.clone());
    let chat2 = OpenAIChat::new(degraded_config).bind_tools(vec![ToolDefinition::new("t", "d")]);
    chat2.chat(vec![Message::human("hi")], None).await.unwrap();

    let native = observer.events();
    assert_eq!(native.len(), 1);
    assert_eq!(native[0].model, "m");
    assert!(native[0]
        .requested
        .contains(&lc_core::model_registry::Capability::Tools));
    assert!(native[0].missing.is_empty());
    assert!(native[0]
        .actions
        .iter()
        .any(|a| a.kind == CapabilityActionKind::Native));

    let degraded = observer2.events();
    assert_eq!(degraded.len(), 1);
    assert!(degraded[0]
        .actions
        .iter()
        .any(|a| a.kind == CapabilityActionKind::DegradedJsonMode));
}

#[tokio::test]
async fn observer_sees_rejected_actions_on_fail_fast() {
    let routes: Routes = routes::build(vec![]);
    let server = common::spawn_mock_server_capture(routes).await;
    let observer = Arc::new(RecordingObserver::default());
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            tools: false,
            ..ModelCapabilities::default()
        })
        .with_capability_observer(observer.clone());
    let chat = OpenAIChat::new(config).bind_tools(vec![ToolDefinition::new("t", "d")]);

    let error = chat
        .chat(vec![Message::human("hi")], None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("tool calling"), "{error}");

    let events = observer.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].model, "m");
    assert!(events[0]
        .missing
        .contains(&lc_core::model_registry::Capability::Tools));
    assert!(events[0]
        .actions
        .iter()
        .any(|a| a.kind == CapabilityActionKind::Rejected));
}

#[tokio::test]
async fn strict_requires_declared_capabilities() {
    let server = server().await;
    let config = config(&server).with_capability_enforcement(CapabilityEnforcement::Strict);
    let chat = OpenAIChat::new(config);

    let error = chat
        .chat(vec![Message::human("hi")], None)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("Strict requires declared"),
        "{error}"
    );
}

#[tokio::test]
async fn when_declared_without_capabilities_keeps_legacy_behavior() {
    let server = server().await;
    let config = config(&server).with_capability_enforcement(CapabilityEnforcement::WhenDeclared);
    let chat = OpenAIChat::new(config).bind_tools(vec![ToolDefinition::new("t", "d")]);

    chat.chat(vec![Message::human("hi")], None).await.unwrap();
    assert_eq!(body(&server)["tools"][0]["function"]["name"], json!("t"));
}

#[tokio::test]
async fn observer_sees_vision_dropped_action() {
    let server = server().await;
    let observer = Arc::new(RecordingObserver::default());
    let config = config(&server)
        .with_capabilities(ModelCapabilities {
            vision: false,
            ..ModelCapabilities::default()
        })
        .with_capability_policy(CapabilityPolicy {
            vision: VisionFallback::DropImages,
            ..CapabilityPolicy::default()
        })
        .with_capability_observer(observer.clone());
    let chat = OpenAIChat::new(config);
    let message = Message::human("describe")
        .with_image(ImageContent::from_url("https://example.test/cat.png"));

    chat.chat(vec![message], None).await.unwrap();

    let events = observer.events();
    assert_eq!(events.len(), 1);
    assert!(events[0].actions.iter().any(|action| {
        action.capability == lc_core::model_registry::Capability::Vision
            && action.kind == CapabilityActionKind::DroppedImages
    }));
}
