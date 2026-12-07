// src/language_models/openai/responses/tests.rs
//! Tests for the Responses API model.

use lc_core::language_models::BaseLanguageModel;
use lc_schema::Message;
use serde_json::json;

use super::model::ResponsesModel;
use super::types::*;

#[test]
fn test_builtin_tool_to_api_value() {
    let web_search = BuiltinTool::WebSearch;
    assert_eq!(web_search.to_api_value(), json!({"type": "web_search"}));

    let file_search = BuiltinTool::FileSearch {
        vector_store_ids: vec!["vs_123".to_string()],
    };
    assert_eq!(
        file_search.to_api_value(),
        json!({"type": "file_search", "vector_store_ids": ["vs_123"]})
    );

    let code_interp = BuiltinTool::CodeInterpreter;
    assert_eq!(
        code_interp.to_api_value(),
        json!({"type": "code_interpreter"})
    );

    let computer = BuiltinTool::ComputerUse {
        display_width: Some(1024),
        display_height: Some(768),
    };
    let cv = computer.to_api_value();
    assert_eq!(cv["type"], "computer_use");
    assert_eq!(cv["display_width"], 1024);
    assert_eq!(cv["display_height"], 768);

    let computer_no_dims = BuiltinTool::ComputerUse {
        display_width: None,
        display_height: None,
    };
    let cv2 = computer_no_dims.to_api_value();
    assert_eq!(cv2["type"], "computer_use");
    assert!(cv2.get("display_width").is_none());
    assert!(cv2.get("display_height").is_none());
}

#[test]
fn test_config_builder() {
    let config = ResponsesConfig::new("sk-test")
        .with_model("gpt-4o")
        .with_base_url("https://api.openai.com/v1")
        .with_temperature(0.7)
        .with_max_tokens(1024)
        .with_builtin_tool(BuiltinTool::WebSearch)
        .with_builtin_tool(BuiltinTool::CodeInterpreter);

    assert_eq!(config.api_key.expose_secret(), "sk-test");
    assert_eq!(config.model, "gpt-4o");
    assert_eq!(config.base_url, "https://api.openai.com/v1");
    assert_eq!(config.temperature, Some(0.7));
    assert_eq!(config.max_tokens, Some(1024));
    assert_eq!(config.builtin_tools.len(), 2);
}

/// M-13: per-invocation `RunnableConfig` sampling overrides must flow into the
/// effective model used for the request (previously ignored for this backend).
#[test]
fn test_invocation_config_applies_sampling_overrides() {
    use lc_core::RunnableConfig;

    let model = ResponsesModel::new(ResponsesConfig::new("sk-test").with_model("gpt-4o"));

    // No invocation config → effective temperature/max_tokens stay unset.
    // §4: consolidated through the shared `with_sampling_overrides` helper.
    let effective = crate::sampling::with_sampling_overrides(&model, &None);
    assert_eq!(effective.config.temperature, None);
    assert_eq!(effective.config.max_tokens, None);

    // Config with overrides → they land on the effective model's request settings.
    let cfg = RunnableConfig {
        temperature: Some(0.3),
        max_tokens: Some(777),
        ..RunnableConfig::default()
    };
    let effective2 = crate::sampling::with_sampling_overrides(&model, &Some(cfg));
    assert_eq!(effective2.config.temperature, Some(0.3));
    assert_eq!(effective2.config.max_tokens, Some(777));

    // The original model is untouched (immutable override).
    assert_eq!(model.config.temperature, None);
    assert_eq!(model.config.max_tokens, None);
}

#[test]
fn test_message_to_input_system() {
    let msg = Message::system("You are helpful.");
    let val = ResponsesModel::message_to_input(&msg);
    assert_eq!(val["role"], "system");
    assert_eq!(val["content"], "You are helpful.");
}

#[test]
fn test_message_to_input_human() {
    let msg = Message::human("Hello!");
    let val = ResponsesModel::message_to_input(&msg);
    assert_eq!(val["role"], "user");
    assert_eq!(val["content"], "Hello!");
}

#[test]
fn test_message_to_input_ai() {
    let msg = Message::ai("Hi there!");
    let val = ResponsesModel::message_to_input(&msg);
    assert_eq!(val["role"], "assistant");
    assert_eq!(val["content"], "Hi there!");
}

#[test]
fn test_message_to_input_tool() {
    let msg = Message::tool("call_123", "result data");
    let val = ResponsesModel::message_to_input(&msg);
    assert_eq!(val["type"], "function_call_output");
    assert_eq!(val["call_id"], "call_123");
    assert_eq!(val["output"], "result data");
}

#[test]
fn test_build_request_body_basic() {
    let config = ResponsesConfig::new("sk-test").with_model("gpt-4o");
    let model = ResponsesModel::new(config);
    let messages = vec![
        Message::system("Be helpful."),
        Message::human("What is 2+2?"),
    ];
    let body = model.build_request_body(messages, false);

    assert_eq!(body["model"], "gpt-4o");
    assert_eq!(body["stream"], false);
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 2);
    assert_eq!(input[0]["role"], "system");
    assert_eq!(input[1]["role"], "user");
}

#[test]
fn test_build_request_body_with_tools() {
    let config = ResponsesConfig::new("sk-test")
        .with_model("gpt-4o")
        .with_builtin_tool(BuiltinTool::WebSearch)
        .with_builtin_tool(BuiltinTool::FileSearch {
            vector_store_ids: vec!["vs_abc".to_string()],
        });
    let model = ResponsesModel::new(config);
    let messages = vec![Message::human("Search the web")];
    let body = model.build_request_body(messages, false);

    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["type"], "web_search");
    assert_eq!(tools[1]["type"], "file_search");
}

#[test]
fn test_build_request_body_with_options() {
    let config = ResponsesConfig::new("sk-test")
        .with_model("gpt-4o")
        .with_temperature(0.5)
        .with_max_tokens(2048);
    let model = ResponsesModel::new(config);
    let messages = vec![Message::human("Hi")];
    let body = model.build_request_body(messages, true);

    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["max_output_tokens"], 2048);
    assert_eq!(body["stream"], true);
}

#[test]
fn test_parse_response_text_only() {
    let api_response = ResponsesApiResponse {
        id: "resp_001".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![ResponsesOutputItem::Message(ResponsesMessage {
            id: Some("msg_001".to_string()),
            role: Some("assistant".to_string()),
            content: vec![ResponsesContentPart::OutputText(ResponsesOutputText {
                text: "Hello, world!".to_string(),
                annotations: vec![],
            })],
            status: Some("completed".to_string()),
        })],
        usage: Some(ResponsesUsage {
            input_tokens: 10,
            output_tokens: 5,
            total_tokens: 15,
        }),
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    assert_eq!(result.content, "Hello, world!");
    assert_eq!(result.model, "gpt-4o");
    assert!(result.tool_calls.is_none());
    let usage = result.token_usage.unwrap();
    assert_eq!(usage.prompt_tokens, 10);
    assert_eq!(usage.completion_tokens, 5);
    assert_eq!(usage.total_tokens, 15);
}

#[test]
fn test_parse_response_with_web_search() {
    let api_response = ResponsesApiResponse {
        id: "resp_002".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![
            ResponsesOutputItem::WebSearchCall(ResponsesWebSearchCall {
                id: "ws_001".to_string(),
                status: "completed".to_string(),
                query: Some("Rust programming".to_string()),
            }),
            ResponsesOutputItem::Message(ResponsesMessage {
                id: Some("msg_002".to_string()),
                role: Some("assistant".to_string()),
                content: vec![ResponsesContentPart::OutputText(ResponsesOutputText {
                    text: "Rust is a systems language.".to_string(),
                    annotations: vec![],
                })],
                status: Some("completed".to_string()),
            }),
        ],
        usage: None,
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    assert_eq!(result.content, "Rust is a systems language.");
    let tc = result.tool_calls.unwrap();
    assert_eq!(tc.len(), 1);
    assert_eq!(tc[0].id, "ws_001");
    assert_eq!(tc[0].function.name, "web_search");
    // 0.26.0 M7: server-side-managed tools are marked server_executed so an
    // agent feeds the embedded result back instead of re-running them locally.
    assert!(
        tc[0].server_executed,
        "web_search is a provider-managed tool"
    );
}

#[test]
fn test_parse_response_with_code_interpreter() {
    let api_response = ResponsesApiResponse {
        id: "resp_003".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![
            ResponsesOutputItem::CodeInterpreterCall(ResponsesCodeInterpreterCall {
                id: "ci_001".to_string(),
                code: Some("print(2+2)".to_string()),
                results: Some(vec![json!({"type": "text", "text": "4"})]),
                status: Some("completed".to_string()),
            }),
            ResponsesOutputItem::Message(ResponsesMessage {
                id: Some("msg_003".to_string()),
                role: Some("assistant".to_string()),
                content: vec![ResponsesContentPart::OutputText(ResponsesOutputText {
                    text: "The answer is 4.".to_string(),
                    annotations: vec![],
                })],
                status: Some("completed".to_string()),
            }),
        ],
        usage: None,
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    assert_eq!(result.content, "The answer is 4.");
    let tc = result.tool_calls.unwrap();
    assert_eq!(tc[0].function.name, "code_interpreter");
    // 0.26.0 M7: the code-interpreter outcome is provider-side-executed.
    assert!(
        tc[0].server_executed,
        "code_interpreter runs on the provider"
    );
}

/// 0.26.0 M7: ALL provider-side-managed tools (web_search / file_search /
/// code_interpreter / computer_use) are extracted as `server_executed`, so an
/// agent can distinguish "already ran on the provider" from a normal local
/// function call and skip re-execution. Ordinary function calls stay `false`.
#[test]
fn server_tools_are_marked_server_executed_but_function_calls_are_not() {
    let api_response = ResponsesApiResponse {
        id: "resp_m7".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![
            ResponsesOutputItem::WebSearchCall(ResponsesWebSearchCall {
                id: "ws_a".to_string(),
                status: "completed".to_string(),
                query: Some("q".to_string()),
            }),
            ResponsesOutputItem::FileSearchCall(ResponsesFileSearchCall {
                id: "fs_b".to_string(),
                status: "completed".to_string(),
                query: Some("q".to_string()),
            }),
            ResponsesOutputItem::CodeInterpreterCall(ResponsesCodeInterpreterCall {
                id: "ci_c".to_string(),
                code: Some("print(1)".to_string()),
                results: Some(vec![json!({"type": "text", "text": "1"})]),
                status: Some("completed".to_string()),
            }),
            ResponsesOutputItem::ComputerCall(ResponsesComputerCall {
                id: "cmp_d".to_string(),
                action: Some(json!({"action": "click", "coordinate": [1, 2]})),
                status: Some("completed".to_string()),
            }),
            ResponsesOutputItem::FunctionCall(ResponsesFunctionCall {
                id: Some("fc_e".to_string()),
                name: "get_weather".to_string(),
                arguments: "{\"city\":\"beijing\"}".to_string(),
                call_id: "call_e".to_string(),
                status: Some("completed".to_string()),
            }),
        ],
        usage: None,
    };

    let tc = ResponsesModel::parse_response(api_response)
        .unwrap()
        .tool_calls
        .unwrap();

    assert_eq!(tc.len(), 5, "all five items become tool calls");
    for server_name in [
        "web_search",
        "file_search",
        "code_interpreter",
        "computer_use",
    ] {
        let call = tc
            .iter()
            .find(|c| c.function.name == server_name)
            .unwrap_or_else(|| panic!("{server_name} missing"));
        assert!(
            call.server_executed,
            "{server_name} must be server_executed (provider-run tool)"
        );
    }
    let fn_call = tc
        .iter()
        .find(|c| c.function.name == "get_weather")
        .unwrap();
    assert!(
        !fn_call.server_executed,
        "an ordinary function call stays locally executable"
    );
}

#[test]
fn test_parse_response_refusal() {
    let api_response = ResponsesApiResponse {
        id: "resp_004".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![ResponsesOutputItem::Message(ResponsesMessage {
            id: Some("msg_004".to_string()),
            role: Some("assistant".to_string()),
            content: vec![ResponsesContentPart::Refusal(ResponsesRefusal {
                refusal: "I cannot do that.".to_string(),
            })],
            status: Some("completed".to_string()),
        })],
        usage: None,
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    assert!(result.content.contains("[Refusal: I cannot do that.]"));
}

#[test]
fn test_parse_response_multiple_content_parts() {
    let api_response = ResponsesApiResponse {
        id: "resp_005".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![ResponsesOutputItem::Message(ResponsesMessage {
            id: Some("msg_005".to_string()),
            role: Some("assistant".to_string()),
            content: vec![
                ResponsesContentPart::OutputText(ResponsesOutputText {
                    text: "Part 1".to_string(),
                    annotations: vec![],
                }),
                ResponsesContentPart::OutputText(ResponsesOutputText {
                    text: "Part 2".to_string(),
                    annotations: vec![],
                }),
            ],
            status: Some("completed".to_string()),
        })],
        usage: None,
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    assert_eq!(result.content, "Part 1\nPart 2");
}

#[test]
fn test_error_display() {
    let http_err = ResponsesError::Http("connection refused".to_string());
    assert_eq!(format!("{}", http_err), "HTTP error: connection refused");

    let api_err = ResponsesError::Api("rate limited".to_string());
    assert_eq!(format!("{}", api_err), "API error: rate limited");

    let parse_err = ResponsesError::Parse("invalid json".to_string());
    assert_eq!(format!("{}", parse_err), "Parse error: invalid json");
}

#[test]
fn test_stream_event_deserialize_text_delta() {
    let data = r#"{"type":"response.output_text.delta","delta":"Hello"}"#;
    let event: ResponsesStreamEvent = serde_json::from_str(data).unwrap();
    match event {
        ResponsesStreamEvent::OutputTextDelta(delta) => {
            assert_eq!(delta.delta, "Hello");
        }
        _ => panic!("Expected OutputTextDelta"),
    }
}

#[test]
fn test_stream_event_deserialize_completed() {
    let data = r#"{
            "type": "response.completed",
            "response": {
                "id": "resp_001",
                "model": "gpt-4o",
                "output": [],
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
            }
        }"#;
    let event: ResponsesStreamEvent = serde_json::from_str(data).unwrap();
    match event {
        ResponsesStreamEvent::Completed(completed) => {
            assert_eq!(completed.response.id, "resp_001");
        }
        _ => panic!("Expected Completed"),
    }
}

#[test]
fn test_with_builtin_tool_returns_new_instance() {
    let config = ResponsesConfig::new("sk-test");
    let model = ResponsesModel::new(config);
    assert_eq!(model.config.builtin_tools.len(), 0);

    let model2 = model.with_builtin_tool(BuiltinTool::WebSearch);
    assert_eq!(model2.config.builtin_tools.len(), 1);

    let model3 = model2.with_builtin_tool(BuiltinTool::CodeInterpreter);
    assert_eq!(model3.config.builtin_tools.len(), 2);
}

#[test]
fn test_base_language_model_trait() {
    let config = ResponsesConfig::new("sk-test")
        .with_model("gpt-4o")
        .with_temperature(0.7)
        .with_max_tokens(512);
    let model = ResponsesModel::new(config);

    assert_eq!(model.model_name(), "gpt-4o");
    assert_eq!(model.temperature(), Some(0.7));
    assert_eq!(model.max_tokens(), Some(512));
    assert!(model.get_num_tokens("hello world") > 0);
}

#[test]
fn test_with_temperature_and_max_tokens() {
    let config = ResponsesConfig::new("sk-test");
    let model = ResponsesModel::new(config);
    assert_eq!(model.temperature(), None);
    assert_eq!(model.max_tokens(), None);

    let model2 = model.with_temperature(0.3);
    assert_eq!(model2.temperature(), Some(0.3));

    let model3 = model2.with_max_tokens(1024);
    assert_eq!(model3.max_tokens(), Some(1024));
}

// 0.25.0 B2: a `function_call` output item previously failed enum
// deserialization (unknown tag rejected the whole `output` array); it now
// maps to a ToolCall whose id is `call_id` (the value a later
// `function_call_output` history item pairs with).
#[test]
fn test_parse_response_function_call_and_reasoning_items() {
    let api_response = ResponsesApiResponse {
        id: "resp_006".to_string(),
        object: Some("response".to_string()),
        model: Some("gpt-4o".to_string()),
        output: vec![
            ResponsesOutputItem::Reasoning(json!({"summary": [{"text": "hmm"}]})),
            ResponsesOutputItem::FunctionCall(ResponsesFunctionCall {
                id: Some("fc_001".to_string()),
                call_id: "call_001".to_string(),
                name: "get_weather".to_string(),
                arguments: "{\"city\":\"SF\"}".to_string(),
                status: Some("completed".to_string()),
            }),
        ],
        usage: None,
    };

    let result = ResponsesModel::parse_response(api_response).unwrap();
    let tc = result.tool_calls.expect("function call extracted");
    assert_eq!(tc.len(), 1);
    assert_eq!(tc[0].id, "call_001");
    assert_eq!(tc[0].function.name, "get_weather");
    assert_eq!(tc[0].function.arguments, "{\"city\":\"SF\"}");
    assert!(result.content.is_empty());
}

#[test]
fn test_stream_event_output_item_done_function_call() {
    let data = r#"{"type":"response.output_item.done","output_index":0,
        "item":{"type":"function_call","id":"fc_1","call_id":"call_1",
        "name":"get_weather","arguments":"{\"city\":\"SF\"}","status":"completed"}}"#;
    let event: ResponsesStreamEvent = serde_json::from_str(data).unwrap();
    match event {
        ResponsesStreamEvent::OutputItemDone(done) => {
            assert_eq!(done.output_index, 0);
            match done.item {
                ResponsesOutputItem::FunctionCall(call) => {
                    assert_eq!(call.call_id, "call_1");
                    assert_eq!(call.name, "get_weather");
                }
                other => panic!("expected function call item, got {other:?}"),
            }
        }
        other => panic!("expected OutputItemDone, got {other:?}"),
    }
}

#[test]
fn test_stream_error_event_message_shapes() {
    let flat: ResponsesStreamEvent =
        serde_json::from_str(r#"{"type":"error","code":"server_error","message":"flat boom"}"#)
            .unwrap();
    match flat {
        ResponsesStreamEvent::Error(e) => assert_eq!(e.message(), "flat boom"),
        other => panic!("expected Error, got {other:?}"),
    }

    let nested: ResponsesStreamEvent =
        serde_json::from_str(r#"{"type":"error","error":{"code":"x","message":"nested boom"}}"#)
            .unwrap();
    match nested {
        ResponsesStreamEvent::Error(e) => assert_eq!(e.message(), "nested boom"),
        other => panic!("expected Error, got {other:?}"),
    }

    let code_only: ResponsesStreamEvent =
        serde_json::from_str(r#"{"type":"error","code":"mystery"}"#).unwrap();
    match code_only {
        ResponsesStreamEvent::Error(e) => assert_eq!(e.message(), "mystery"),
        other => panic!("expected Error, got {other:?}"),
    }
}

/// 0.25.0 B2: real wire contracts against a loopback server — custom
/// function-call output items on both paths, Bearer auth, stream errors that
/// must surface instead of being silently skipped, and the terminal-marker
/// guard against truncated connections.
mod tests_b2_contracts {
    use super::*;
    use futures_util::StreamExt;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// One-shot loopback server: capture the full raw request, reply with the
    /// fixed body and close. The reply carries no Content-Length — the unified
    /// HTTP layer reads until close.
    async fn spawn_server(
        response_body: &'static str,
        content_type: &'static str,
    ) -> (String, Arc<Mutex<Vec<u8>>>) {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = captured.clone();
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut header = Vec::new();
                let mut byte = [0u8; 1];
                while header.len() < 64 * 1024 {
                    if socket.read_exact(&mut byte).await.is_err() {
                        return;
                    }
                    header.push(byte[0]);
                    if header.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
                let head_lower = String::from_utf8_lossy(&header).to_lowercase();
                let content_length: usize = head_lower
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                let mut body = vec![0u8; content_length];
                if content_length > 0 && socket.read_exact(&mut body).await.is_err() {
                    return;
                }
                {
                    // Drop the guard before any await: std MutexGuard is !Send.
                    let mut raw = captured_clone.lock().unwrap_or_else(|e| e.into_inner());
                    raw.extend_from_slice(&header);
                    raw.extend_from_slice(&body);
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n{response_body}"
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            }
        });
        (format!("http://{addr}"), captured)
    }

    fn head_and_body(raw: &[u8]) -> (String, serde_json::Value) {
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("request head terminated");
        let head = String::from_utf8_lossy(&raw[..split]).to_lowercase();
        let body: serde_json::Value =
            serde_json::from_slice(&raw[split + 4..]).expect("request body is json");
        (head, body)
    }

    fn model_at(base_url: String) -> ResponsesModel {
        ResponsesModel::new(
            ResponsesConfig::new("responses-secret")
                .with_model("gpt-4o")
                .with_base_url(base_url),
        )
    }

    #[tokio::test]
    async fn non_stream_sends_bearer_and_parses_function_call_item() {
        let response = "{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o\",\
\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\
\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\",\"status\":\"completed\"}],\
\"usage\":{\"input_tokens\":11,\"output_tokens\":7,\"total_tokens\":18}}";
        let (base_url, captured) = spawn_server(response, "application/json").await;

        let result = model_at(base_url)
            .chat_internal(vec![Message::human("weather?")])
            .await
            .unwrap();

        let calls = result.tool_calls.expect("function call parsed");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"SF\"}");
        assert_eq!(result.token_usage.unwrap().total_tokens, 18);

        let (head, body) = head_and_body(&captured.lock().unwrap());
        assert_eq!(
            head.lines().next().unwrap_or(""),
            "post /responses http/1.1",
            "unexpected request line:\n{head}"
        );
        assert!(
            head.lines()
                .any(|l| l == "authorization: bearer responses-secret"),
            "Responses auth uses Bearer, got:\n{head}"
        );
        assert_eq!(body["stream"], serde_json::json!(false));
        assert_eq!(body["model"], "gpt-4o");
    }

    #[tokio::test]
    async fn stream_forwards_text_function_call_and_completed_usage() {
        let sse = "\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\",\"output\":[],\"usage\":null}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\" world\"}\n\n\
data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\",\"status\":\"completed\"}}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o\",\"output\":[],\"usage\":{\"input_tokens\":11,\"output_tokens\":7,\"total_tokens\":18}}}\n\n";
        let (base_url, captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("weather?")])
            .await
            .unwrap();

        let mut text = String::new();
        let mut calls = None;
        let mut usage = None;
        while let Some(item) = stream.next().await {
            let chunk = item.expect("stream ok");
            text.push_str(&chunk.text);
            if chunk.tool_calls.is_some() {
                calls = chunk.tool_calls;
            }
            if chunk.token_usage.is_some() {
                usage = chunk.token_usage;
            }
        }
        assert_eq!(text, "Hello world");
        let calls = calls.expect("function call forwarded from output_item.done");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"SF\"}");
        assert_eq!(usage.expect("completed usage forwarded").total_tokens, 18);

        let (_head, body) = head_and_body(&captured.lock().unwrap());
        assert_eq!(body["stream"], serde_json::json!(true));
    }

    #[tokio::test]
    async fn stream_failed_event_surfaces_real_message() {
        let sse = "\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n\
data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"upstream down\"}}}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut err = None;
        while let Some(item) = stream.next().await {
            if let Err(e) = item {
                err = Some(e.to_string());
                break;
            }
        }
        let msg = err.expect("response.failed must surface as an error, not silence");
        assert!(msg.contains("upstream down"), "got: {msg}");
    }

    #[tokio::test]
    async fn stream_malformed_known_content_event_surfaces_error() {
        // `response.output_text.delta` without the required `delta` field is a
        // malformed KNOWLEDGE content event: it must fail the stream instead of
        // being skipped and then hidden by a successful `response.completed`.
        let sse = "\
data: {\"type\":\"response.output_text.delta\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut err = None;
        while let Some(item) = stream.next().await {
            if let Err(e) = item {
                err = Some(e.to_string());
                break;
            }
        }
        let msg = err.expect("malformed known content event must surface as an error");
        assert!(
            msg.contains("Malformed Responses SSE event 'response.output_text.delta'"),
            "got: {msg}"
        );
    }

    #[tokio::test]
    async fn stream_unknown_event_type_is_skipped_for_forward_compat() {
        // A future event type this client does not know must not fail the
        // stream; the known delta and the terminal event still flow normally.
        let sse = "\
data: {\"type\":\"response.future_event\",\"payload\":{\"x\":1}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut text = String::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => text.push_str(&chunk.text),
                Err(e) => panic!("unknown event type must not fail the stream: {e}"),
            }
        }
        assert_eq!(text, "ok");
    }

    #[tokio::test]
    async fn stream_error_event_surfaces_message() {
        let sse = "data: {\"type\":\"error\",\"code\":\"server_error\",\"message\":\"boom\"}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut err = None;
        while let Some(item) = stream.next().await {
            if let Err(e) = item {
                err = Some(e.to_string());
                break;
            }
        }
        let msg = err.expect("error event must surface");
        assert!(msg.contains("boom"), "got: {msg}");
    }

    #[tokio::test]
    async fn stream_incomplete_event_surfaces_reason() {
        let sse = "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut err = None;
        while let Some(item) = stream.next().await {
            if let Err(e) = item {
                err = Some(e.to_string());
                break;
            }
        }
        let msg = err.expect("response.incomplete must surface as an error");
        assert!(msg.contains("max_output_tokens"), "got: {msg}");
    }

    #[tokio::test]
    async fn stream_closed_before_terminal_is_stream_interrupted() {
        // Text deltas but no response.completed/failed/incomplete/error and no
        // [DONE]: the connection simply vanishes — a truncated answer.
        let sse = "\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\",\"output\":[],\"usage\":null}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n";
        let (base_url, _captured) = spawn_server(sse, "text/event-stream").await;

        let mut stream = model_at(base_url)
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut err = None;
        while let Some(item) = stream.next().await {
            if let Err(e) = item {
                err = Some(e.to_string());
                break;
            }
        }
        let msg = err.expect("truncated stream must error, not look complete");
        assert!(msg.contains("Stream interrupted"), "got: {msg}");
    }
}
