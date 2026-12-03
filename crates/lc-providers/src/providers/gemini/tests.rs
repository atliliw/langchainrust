// lc-providers/src/providers/gemini/tests.rs

use super::*;
use lc_core::tools::ToolDefinition;
use serde_json::json;

/// 0.26.0 P0-2: Gemini's billed `generateContent` POST is non-idempotent, so it
/// must retry only provably pre-dispatch transport failures — never a
/// post-dispatch timeout / 5xx that would run (and bill) the generation twice.
/// Pins the chat call site to `SAFE_RETRY`'s mode so it cannot silently regress
/// to `DEFAULT_RETRY`'s `AllTransportErrors` (which replays such timeouts).
#[test]
fn assert_billed_chat_uses_predispatch_only_retry() {
    use crate::retry::TransportRetryMode;
    assert_ne!(
        CHAT_RETRY.transport,
        TransportRetryMode::AllTransportErrors,
        "generateContent POST must not replay post-dispatch timeouts (double billing)"
    );
    assert_eq!(
        CHAT_RETRY.transport,
        TransportRetryMode::PreDispatchOnly,
        "generateContent POST should opt into at-most-once (SAFE_RETRY) retries"
    );
}

#[test]
fn configured_schema_and_cache_are_negotiated_as_required_capabilities() {
    let config = GeminiConfig::new("test-key")
        .with_json_schema(lc_core::JsonSchemaOutput::new(
            "out",
            json!({"type": "object", "properties": {"value": {"type": "integer"}}}),
        ))
        .with_cached_content("caches/abc");
    let chat = GeminiChat::new(config);

    let requested = chat.requested_capabilities(&[], false);
    assert!(requested.contains(&Capability::StructuredOutput));
    assert!(requested.contains(&Capability::PromptCache));
}

#[test]
fn test_bind_tools_creates_new_chat_with_tools() {
    let config = GeminiConfig::new("test-key");
    let chat = GeminiChat::new(config);
    let tools = vec![ToolDefinition::new("calculator", "Do math")
        .with_parameters(json!({"type": "object", "properties": {"expr": {"type": "string"}}}))];

    let bound = chat.bind_tools(tools.clone());
    assert!(bound.config.tools.is_some());
    assert_eq!(bound.config.tools.as_ref().unwrap().len(), 1);
    assert_eq!(
        bound.config.tools.as_ref().unwrap()[0].function.name,
        "calculator"
    );
    // Original chat should not have tools
    assert!(chat.config.tools.is_none());
}

#[test]
fn test_with_tool_choice_sets_config() {
    let config = GeminiConfig::new("test-key");
    let chat = GeminiChat::new(config);
    let chat = chat.with_tool_choice("auto");
    assert_eq!(chat.config.tool_choice.as_deref(), Some("auto"));
}

#[test]
fn test_build_request_includes_tools() {
    let config = GeminiConfig::new("test-key");
    let tools = vec![ToolDefinition::new("get_weather", "Get weather")
        .with_parameters(json!({"type": "object", "properties": {"city": {"type": "string"}}}))];
    let chat = GeminiChat::new(config).bind_tools(tools);

    let request = chat.build_request(vec![]);
    assert!(request.tools.is_some());
    let tool_decls = &request.tools.as_ref().unwrap()[0].function_declarations;
    assert_eq!(tool_decls.len(), 1);
    assert_eq!(tool_decls[0].name, "get_weather");
    assert!(tool_decls[0].parameters.is_some());
}

#[test]
fn test_build_request_tool_choice_auto() {
    let config = GeminiConfig::new("test-key");
    let chat = GeminiChat::new(config).with_tool_choice("auto");
    let request = chat.build_request(vec![]);
    assert!(request.tool_config.is_some());
    assert_eq!(
        request
            .tool_config
            .as_ref()
            .unwrap()
            .function_calling_config
            .mode,
        "AUTO"
    );
}

#[test]
fn test_build_request_tool_choice_none() {
    let config = GeminiConfig::new("test-key");
    let chat = GeminiChat::new(config).with_tool_choice("none");
    let request = chat.build_request(vec![]);
    assert_eq!(
        request
            .tool_config
            .as_ref()
            .unwrap()
            .function_calling_config
            .mode,
        "NONE"
    );
}

#[test]
fn test_with_structured_output_binds_tool() {
    let config = GeminiConfig::new("test-key");
    let chat = GeminiChat::new(config);
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[allow(dead_code)]
    struct TestOutput {
        answer: String,
    }
    let _method: GeminiStructuredOutputMethod<TestOutput> = chat.with_structured_output();
    // Just verify it compiles and the method is callable
}

// 0.25.0 B2: the wire JSON sent to the Generative Language API is camelCase.
#[test]
fn test_request_serializes_with_camel_case_wire_keys() {
    let config = GeminiConfig::new("test-key")
        .with_temperature(0.5)
        .with_max_output_tokens(128)
        .with_base_url(GEMINI_BASE_URL);
    let tools = vec![ToolDefinition::new("get_weather", "Get weather")
        .with_parameters(json!({"type": "object", "properties": {"city": {"type": "string"}}}))];
    let chat = GeminiChat::new(config)
        .bind_tools(tools)
        .with_tool_choice("auto");
    let request = chat.build_request(vec![Message::system("be terse"), Message::human("hi")]);
    let value = serde_json::to_value(&request).unwrap();

    assert!(value.get("systemInstruction").is_some(), "got: {value}");
    assert!(value.get("generationConfig").is_some());
    assert_eq!(value["generationConfig"]["maxOutputTokens"], json!(128));
    assert_eq!(
        value["tools"][0]["functionDeclarations"][0]["name"],
        json!("get_weather")
    );
    assert_eq!(
        value["toolConfig"]["functionCallingConfig"]["mode"],
        json!("AUTO")
    );
    // Snake_case wire keys would be silently ignored by the real API.
    assert!(value.get("system_instruction").is_none());
    assert!(value.get("generation_config").is_none());
    assert!(value.get("tool_config").is_none());
}

// B7: unified multimodal request-body mapping (inlineData / fileData parts).
mod b7_multimodal {
    use super::*;
    use lc_schema::{AudioContent, FileContent, ImageContent, Message, VideoContent};

    fn chat() -> GeminiChat {
        GeminiChat::new(GeminiConfig::new("test-key"))
    }

    #[test]
    fn data_uri_media_becomes_inline_data_parts() {
        let msg = Message::human("素材")
            .with_image(ImageContent::from_url("data:image/png;base64,aW1n"))
            .with_audio(AudioContent::from_base64_with_mime("YXVk", "audio/wav"))
            .with_video(VideoContent::from_base64("dmlk"))
            .with_file(FileContent::from_base64("ZG9j", "application/pdf"));

        let request = chat().build_request(vec![msg]);
        let value = serde_json::to_value(&request).unwrap();
        let parts = value["contents"][0]["parts"].as_array().unwrap();

        // 0.25.0: the real Generative Language API wire JSON is camelCase.
        let expected = json!([
            {"text": "素材"},
            {"inlineData": {"mimeType": "image/png", "data": "aW1n"}},
            {"inlineData": {"mimeType": "audio/wav", "data": "YXVk"}},
            {"inlineData": {"mimeType": "video/mp4", "data": "dmlk"}},
            {"inlineData": {"mimeType": "application/pdf", "data": "ZG9j"}},
        ]);
        assert_eq!(json!(parts), expected);
    }

    #[test]
    fn gs_uri_becomes_file_data_with_extension_mime() {
        // The sync mapper accepts gs:// directly; the async resolver is what
        // confines gs:// to Gemini policy and inlines every other scheme.
        let msg = Message::human("图").with_image(ImageContent::from_url("gs://bucket/a.png"));

        let request = chat().build_request(vec![msg]);
        let value = serde_json::to_value(&request).unwrap();
        let parts = value["contents"][0]["parts"].as_array().unwrap();

        assert_eq!(
            json!(&parts[1]),
            json!({
                "fileData": {
                    "fileUri": "gs://bucket/a.png",
                    "mimeType": "image/png"
                }
            })
        );
    }

    #[test]
    fn plain_text_message_is_unchanged() {
        let request = chat().build_request(vec![Message::human("hello")]);
        let value = serde_json::to_value(&request).unwrap();
        let parts = value["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(json!(parts), json!([{"text": "hello"}]));
    }

    #[test]
    fn hosted_url_is_skipped_by_sync_mapper() {
        // Without async resolution a bare http(s) URL cannot map to a Gemini
        // part; it is skipped rather than sent in a shape the API rejects.
        let msg =
            Message::human("x").with_image(ImageContent::from_url("https://example.com/a.png"));
        let request = chat().build_request(vec![msg]);
        let value = serde_json::to_value(&request).unwrap();
        let parts = value["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0]["text"], "x");
    }
}

// 0.25.0 B2: streaming must request the documented `alt=sse` framing.
mod b2_streaming_contract {
    use super::*;
    use futures_util::StreamExt;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn stream_uses_alt_sse_and_parses_chunks() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let request_line = Arc::new(Mutex::new(String::new()));
        let captured = request_line.clone();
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
                if content_length > 0 {
                    let _ = socket.read_exact(&mut body).await;
                }
                {
                    let line = head_lower.lines().next().unwrap_or("").to_string();
                    let mut guard = captured.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = line;
                }
                let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello\"}]}}]}\r\n\r\n\
data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" world\"}]}}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":3,\"totalTokenCount\":5}}\r\n\r\n";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            }
        });

        let chat =
            GeminiChat::new(GeminiConfig::new("test-key").with_base_url(format!("http://{addr}")));
        let mut stream = chat
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut text = String::new();
        let mut usage = None;
        while let Some(item) = stream.next().await {
            let chunk = item.expect("stream ok");
            text.push_str(&chunk.text);
            if chunk.token_usage.is_some() {
                usage = chunk.token_usage;
            }
        }
        assert_eq!(text, "Hello world");
        assert_eq!(usage.expect("usage chunk").total_tokens, 5);

        let line = request_line
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        assert!(
            line.contains(":streamgeneratecontent?alt=sse"),
            "streaming request must use the documented alt=sse framing, got: {line}"
        );
        assert!(!line.contains("event-stream"));
    }

    /// M-9: streaming must forward `functionCall` parts as `tool_calls` and
    /// `thought` parts as `thinking_content` (previously both were dropped, so
    /// streaming agent runs never saw tool calls and reasoning text was lost).
    #[tokio::test]
    async fn stream_forwards_function_call_and_thinking() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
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
                if content_length > 0 {
                    let _ = socket.read_exact(&mut body).await;
                }
                let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Let me check\",\"thought\":true},{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}}]}}]}\r\n\r\n\
data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Done\"}]}}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":3,\"totalTokenCount\":5}}\r\n\r\n";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            }
        });

        let chat =
            GeminiChat::new(GeminiConfig::new("test-key").with_base_url(format!("http://{addr}")));
        let mut stream = chat
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut text = String::new();
        let mut thinking = String::new();
        let mut tool_calls: Vec<lc_core::tools::ToolCall> = Vec::new();
        while let Some(item) = stream.next().await {
            let chunk = item.expect("stream ok");
            text.push_str(&chunk.text);
            if let Some(t) = chunk.thinking_content {
                thinking.push_str(&t);
            }
            if let Some(calls) = chunk.tool_calls {
                tool_calls.extend(calls);
            }
        }
        assert_eq!(
            text, "Done",
            "thought text must not leak into visible content"
        );
        assert_eq!(thinking, "Let me check");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, "{\"city\":\"SF\"}");
        // M5 (0.27.x): synthesized ids now carry a per-call index.
        assert_eq!(tool_calls[0].id, "call_get_weather_0");
    }

    /// M4 (0.27.x): structured output must force a tool call — the request's
    /// `function_calling_config.mode` must be ANY, not AUTO, so the model cannot
    /// return free text and fall back to fragile local JSON parsing.
    #[test]
    fn structured_output_forces_any() {
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Out {
            answer: String,
        }
        let chat = GeminiChat::new(GeminiConfig::new("k"));
        let method = chat.with_structured_output::<Out>();
        let inner = GeminiChat {
            config: method.config.clone(),
            http_api: chat.http_api.clone(),
            http_sse: chat.http_sse.clone(),
        };
        let req = inner.build_request(vec![]);
        let mode = req
            .tool_config
            .expect("structured output sets tool_config")
            .function_calling_config
            .mode;
        assert_eq!(mode, "ANY", "structured output must force the tool");
    }

    /// M5 (0.27.x): `strip_synth_id_into_name` must round-trip the unique
    /// `call_{name}_{index}` ids (and the legacy `call_{name}` form) back to the
    /// bare function name for multi-round replay, and leave foreign ids untouched.
    #[test]
    fn synthesized_tool_call_ids_round_trip_to_function_name() {
        assert_eq!(
            strip_synth_id_into_name("call_get_weather_0"),
            "get_weather"
        );
        assert_eq!(
            strip_synth_id_into_name("call_get_weather_1"),
            "get_weather"
        );
        assert_eq!(strip_synth_id_into_name("call_get_2_0"), "get_2");
        // legacy single-call form
        assert_eq!(strip_synth_id_into_name("call_get_weather"), "get_weather");
        // not synthesized by us — left untouched
        assert_eq!(strip_synth_id_into_name("native-tool-id"), "native-tool-id");
    }
}

/// M5 (0.27.x): a stream that calls the SAME function twice must yield distinct
/// tool-call ids (previously both were `call_{name}`, breaking id-based
/// correlation).
#[tokio::test]
async fn repeated_same_function_calls_get_unique_ids() {
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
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
            if content_length > 0 {
                let _ = socket.read_exact(&mut body).await;
            }
            use tokio::io::AsyncWriteExt;
            let sse = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}},{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"NY\"}}}]}}]}\r\n\r\n\
data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Done\"}]}}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":3,\"totalTokenCount\":5}}\r\n\r\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });

    let chat =
        GeminiChat::new(GeminiConfig::new("test-key").with_base_url(format!("http://{addr}")));
    let mut stream = chat
        .stream_chat_internal(vec![Message::human("weather twice")])
        .await
        .unwrap();

    let mut ids: Vec<String> = Vec::new();
    while let Some(item) = stream.next().await {
        let chunk = item.expect("stream ok");
        if let Some(calls) = chunk.tool_calls {
            for call in calls {
                ids.push(call.id.clone());
            }
        }
    }

    assert_eq!(ids.len(), 2, "two function calls streamed");
    assert_ne!(ids[0], ids[1], "same-function calls must get distinct ids");
    assert_eq!(ids[0], "call_get_weather_0");
    assert_eq!(ids[1], "call_get_weather_1");
}

#[test]
fn capability_fail_fast_names_tool_calling() {
    use lc_core::model_registry::ModelCapabilities;

    let config = GeminiConfig::new("test-key").with_capabilities(ModelCapabilities::default());
    let chat = GeminiChat::new(config).bind_tools(vec![ToolDefinition::new("calc", "math")]);

    let error = chat
        .prepare_request(vec![Message::human("hi")], false)
        .unwrap_err();
    assert!(error.to_string().contains("tool calling"), "{error}");
}

#[test]
fn capability_decision_omits_function_declarations() {
    use lc_core::model_registry::CapabilityDecision;

    let chat = GeminiChat::new(GeminiConfig::new("test-key"))
        .bind_tools(vec![ToolDefinition::new("calc", "math")]);
    let decision = CapabilityDecision {
        native_tools: false,
        ..CapabilityDecision::default()
    };

    let request = chat.build_request_with_decision(vec![], Some(&decision));
    assert!(request.tools.is_none());
    assert!(request.tool_config.is_none());
}

#[test]
fn native_json_schema_lands_in_generation_config() {
    use lc_core::JsonSchemaOutput;
    use serde_json::json;

    let schema = JsonSchemaOutput::new(
        "out",
        json!({"type": "object", "properties": {"value": {"type": "integer"}}}),
    );
    let chat = GeminiChat::new(GeminiConfig::new("test-key").with_json_schema(schema));

    let request = chat.build_request(vec![Message::human("hi")]);
    let generation = request.generation_config.expect("generation config");
    assert_eq!(
        generation.response_mime_type.as_deref(),
        Some("application/json")
    );
    assert!(generation.response_schema.is_some());
}
