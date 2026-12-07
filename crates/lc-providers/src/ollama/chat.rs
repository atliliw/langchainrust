// src/language_models/ollama/chat.rs
//! Ollama chat model implementation for local LLM deployment.
//!
//! Ollama allows running open-source LLMs locally (Llama, Mistral, CodeLlama, etc.)
//! with an OpenAI-compatible API interface.

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::json;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use super::OllamaConfig;
use crate::openai::sse::{SSEParser, SseByteFramer, StreamToolCallAccumulator};
use crate::sampling::SamplingOverride;
use crate::ProviderError;
use lc_callbacks::RunType;
use lc_core::http::HttpClient;
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::model_registry::{Capability, CapabilityDecision};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::tools::{StructuredOutput, ToolCall, ToolDefinition};
use lc_core::RunnableConfig;
use lc_schema::Message;

/// Ollama chat model client for local LLM deployment.
///
/// Provides an OpenAI-compatible interface to interact with Ollama server
/// running local models like Llama, Mistral, etc.
///
/// # Example
/// ```rust,ignore
/// use langchainrust::{OllamaChat, Message};
///
/// let llm = OllamaChat::new("llama3.2");
/// let response = llm.chat(vec![
///     Message::human("What is Rust?"),
/// ], None).await?;
/// ```
#[derive(Clone, Debug)]
pub struct OllamaChat {
    config: OllamaConfig,
    /// Buffered client for non-streaming calls (unified HTTP layer).
    http_api: HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    http_sse: HttpClient,
}

impl SamplingOverride for OllamaChat {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(t) = temperature {
            self.config.temperature = Some(t);
        }
        if let Some(m) = max_tokens {
            self.config.max_tokens = Some(m);
        }
    }
}

impl OllamaChat {
    /// Creates a new OllamaChat client with the specified model.
    ///
    /// Uses default localhost:11434 as the server URL.
    ///
    /// # Arguments
    /// * `model` - The model name (e.g., "llama3.2", "mistral").
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            config: OllamaConfig::new(model),
            http_api: crate::provider_http::provider_api_client(),
            http_sse: crate::provider_http::provider_sse_client(),
        }
    }

    /// Creates a new OllamaChat with a custom configuration.
    ///
    /// # Arguments
    /// * `config` - A pre-configured OllamaConfig instance.
    pub fn with_config(config: OllamaConfig) -> Self {
        Self {
            config,
            http_api: crate::provider_http::provider_api_client(),
            http_sse: crate::provider_http::provider_sse_client(),
        }
    }

    /// Creates an OllamaChat from environment variables, returning a Result.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let config = OllamaConfig::from_env_result()?;
        Ok(Self::with_config(config))
    }

    /// SCHEMA-01: ordered `content_parts` are authoritative when non-empty.
    /// The Ollama OpenAI shim accepts `text` / `image_url` user blocks; other
    /// parts become deterministic text fallbacks (and audio/video/files are
    /// rejected earlier by `resolve_message_media(Ollama)`).
    fn message_to_openai_format(message: &Message) -> serde_json::Value {
        match &message.message_type {
            lc_schema::MessageType::System => json!({
                "role": "system",
                "content": crate::media::message_text_projection(message),
            }),
            lc_schema::MessageType::Human => {
                if !message.content_parts.is_empty() {
                    let blocks = Self::content_parts_to_blocks(&message.content_parts, false);
                    return json!({"role": "user", "content": blocks});
                }
                // B7: shared multimodal block builder. The Ollama shim accepts
                // image blocks; non-image attachments are rejected up front by
                // resolve_message_media(Ollama).
                if let Some(blocks) = crate::media::openai_user_blocks(message) {
                    json!({"role": "user", "content": blocks})
                } else {
                    json!({"role": "user", "content": &message.content})
                }
            }
            lc_schema::MessageType::AI => {
                if !message.content_parts.is_empty() {
                    // ToolUse parts are surfaced natively as `tool_calls`
                    // below; exclude them from the text projection so a call is
                    // not duplicated as visible content.
                    let content: String = message
                        .content_parts
                        .iter()
                        .filter(|part| !matches!(part, lc_schema::ContentPart::ToolUse { .. }))
                        .map(crate::media::content_part_text_fallback)
                        .collect();
                    let mut msg = json!({
                        "role": "assistant",
                        "content": content,
                    });
                    let part_calls: Vec<serde_json::Value> = message
                        .content_parts
                        .iter()
                        .filter_map(|part| match part {
                            lc_schema::ContentPart::ToolUse { id, name, input } => {
                                Some(crate::media::openai_tool_call_value(id, name, input))
                            }
                            _ => None,
                        })
                        .collect();
                    if !part_calls.is_empty() {
                        msg["tool_calls"] = json!(part_calls);
                    } else if let Some(tool_calls) = &message.tool_calls {
                        msg["tool_calls"] = serde_json::to_value(tool_calls)
                            .unwrap_or_else(|_| serde_json::json!([]));
                    }
                    return msg;
                }
                let mut msg = json!({
                    "role": "assistant",
                    "content": message.content,
                });
                if let Some(tool_calls) = &message.tool_calls {
                    msg["tool_calls"] =
                        serde_json::to_value(tool_calls).unwrap_or_else(|_| serde_json::json!([]));
                }
                msg
            }
            lc_schema::MessageType::Tool { tool_call_id } => {
                if !message.content_parts.is_empty() {
                    let results: Vec<(&str, &str)> = message
                        .content_parts
                        .iter()
                        .filter_map(|part| match part {
                            lc_schema::ContentPart::ToolResult {
                                tool_use_id,
                                content,
                            } => Some((tool_use_id.as_str(), content.as_str())),
                            _ => None,
                        })
                        .collect();
                    if !results.is_empty() {
                        let id = results[0].0;
                        let id = if id.is_empty() {
                            tool_call_id.as_str()
                        } else {
                            id
                        };
                        let content = results
                            .iter()
                            .map(|(_, content)| *content)
                            .collect::<Vec<_>>()
                            .join("\n");
                        return json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "content": content,
                        });
                    }
                }
                json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": message.content,
                })
            }
        }
    }

    /// Maps ordered parts to OpenAI-compatible content blocks with a
    /// deterministic text fallback for anything the shim cannot express.
    ///
    /// `skip_tool_use` drops ToolUse parts from the content blocks: assistant
    /// turns surface them natively as `tool_calls`, so a textual fallback would
    /// duplicate the call.
    fn content_parts_to_blocks(
        parts: &[lc_schema::ContentPart],
        skip_tool_use: bool,
    ) -> Vec<serde_json::Value> {
        parts
            .iter()
            .filter(|part| {
                !(skip_tool_use && matches!(part, lc_schema::ContentPart::ToolUse { .. }))
            })
            .map(|part| {
                crate::media::openai_part_block(part).unwrap_or_else(|| {
                    json!({
                        "type": "text",
                        "text": crate::media::content_part_text_fallback(part),
                    })
                })
            })
            .collect()
    }

    #[allow(dead_code)]
    fn build_request_body(&self, messages: Vec<Message>, stream: bool) -> serde_json::Value {
        self.build_request_body_with_decision(messages, stream, None)
    }

    fn build_request_body_with_decision(
        &self,
        messages: Vec<Message>,
        stream: bool,
        decision: Option<&CapabilityDecision>,
    ) -> serde_json::Value {
        let stream = stream && decision.is_none_or(|decision| decision.stream);
        let formatted_messages: Vec<serde_json::Value> = messages
            .iter()
            .map(Self::message_to_openai_format)
            .collect();

        let mut body = json!({
            "model": self.config.model,
            "messages": formatted_messages,
            "stream": stream,
        });

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        if let Some(max) = self.config.max_tokens {
            // T1: mirror the OpenAI/Azure dialect routing (0.26.0) — the o-series
            // reasoning family rejects `max_tokens` and only accepts
            // `max_completion_tokens`. Ollama serves OpenAI-compatible endpoints
            // (incl. via OpenWebUI), so a reasoning-capable model name routes the
            // budget to the newer key instead of 400ing.
            let key = if crate::openai::is_openai_reasoning_model(&self.config.model) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[key] = json!(max);
        }

        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }

        if let Some(penalty) = self.config.repeat_penalty {
            body["repeat_penalty"] = json!(penalty);
        }

        if decision.is_none_or(|decision| decision.native_tools) {
            if let Some(tools) = &self.config.tools {
                body["tools"] = serde_json::to_value(tools).unwrap_or(serde_json::Value::Null);
            }

            if let Some(tool_choice) = &self.config.tool_choice {
                // M4 (0.27.x): a tool_choice that carries full JSON is a forced-tool
                // object (the structured-output path) and must be passed through as
                // such; the reserved literals ("auto"/"none") stay the plain string
                // form. Matches the OpenAI builder.
                match serde_json::from_str::<serde_json::Value>(tool_choice) {
                    Ok(json_value) if json_value.is_object() => body["tool_choice"] = json_value,
                    _ => body["tool_choice"] = json!(tool_choice),
                }
            }
        }

        if decision.is_none_or(|decision| decision.structured_output) {
            if let Some(output) = &self.config.json_schema {
                body["response_format"] = json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": output.name(),
                        "schema": output.schema(),
                        "strict": output.is_strict(),
                    },
                });
            }
        }

        body
    }

    /// Binds tool definitions to the model for function calling.
    ///
    /// # Arguments
    /// * `tools` - List of tool definitions available to the model.
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let config = OllamaConfig {
            tools: Some(tools),
            ..self.config.clone()
        };
        Self {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
        }
    }

    /// Sets the tool choice strategy.
    ///
    /// # Arguments
    /// * `choice` - "auto", "none", or specific tool name.
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.config.tool_choice = Some(choice.into());
        self
    }

    /// Enables structured JSON output with a specific schema.
    ///
    /// # Type Parameters
    /// * `T` - The output type implementing Deserialize and JsonSchema.
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> OllamaStructuredOutput<T> {
        use schemars::schema_for;
        let schema = serde_json::to_value(schema_for!(T)).unwrap_or_else(|_| {
            // H64: Schema generation should not silently produce null
            serde_json::json!({"type": "object", "properties": {}})
        });

        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema);

        let config = OllamaConfig {
            tools: Some(vec![tool]),
            // M4 (0.27.x): force the bound structured-output tool instead of
            // "auto" — otherwise the model may return free text and the local
            // JSON parser is a fragile fallback. Stored as the full forced-tool
            // JSON object; the builder passes it through (see build_request_body).
            tool_choice: Some(
                serde_json::json!({
                    "type": "function",
                    "function": {"name": "structured_output"},
                })
                .to_string(),
            ),
            ..self.config.clone()
        };

        OllamaStructuredOutput {
            config,
            http: self.http_api.clone(),
            _phantom: PhantomData,
        }
    }

    /// Capabilities this request needs.
    fn requested_capabilities(&self, messages: &[Message], stream: bool) -> Vec<Capability> {
        let mut requested = Vec::new();
        if self.config.tools.is_some() || self.config.tool_choice.is_some() {
            requested.push(Capability::Tools);
        }
        if stream {
            requested.push(Capability::Streaming);
        }
        if messages.iter().any(crate::capability::message_has_image) {
            requested.push(Capability::Vision);
        }
        if messages.iter().any(crate::capability::message_has_audio) {
            requested.push(Capability::Audio);
        }
        if self.config.json_schema.is_some() {
            requested.push(Capability::StructuredOutput);
        }
        requested
    }

    /// Resolves capabilities and applies message-level fallbacks.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<crate::capability::Prepared, OllamaError> {
        let requested = self.requested_capabilities(&messages, stream);
        let gate = crate::capability::CapabilityGate {
            provider: "ollama",
            model: &self.config.model,
            capabilities: self.config.capabilities,
            enforcement: self.config.capability_enforcement,
            policy: &self.config.capability_policy,
            observer: self.config.capability_observer.as_ref(),
        };
        let schema = self
            .config
            .json_schema
            .as_ref()
            .map(|output| output.schema());
        crate::capability::prepare(&gate, messages, requested, schema).map_err(OllamaError::Config)
    }

    async fn chat_internal(&self, messages: Vec<Message>) -> Result<LLMResult, OllamaError> {
        let prepared = self.prepare_request(messages, false)?;
        self.chat_prepared(prepared.messages, prepared.decision)
            .await
    }

    async fn chat_prepared(
        &self,
        messages: Vec<Message>,
        decision: Option<CapabilityDecision>,
    ) -> Result<LLMResult, OllamaError> {
        let url = format!("{}/chat/completions", self.config.base_url);
        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Ollama)
            .await
            .map_err(|e| OllamaError::Api(e.to_string()))?;
        let body = self.build_request_body_with_decision(messages, false, decision.as_ref());

        // 0.22.0 audit fix (H-P2): retry transient failures (429/5xx/network).
        // A14: non-idempotent POST — the unified client's default
        // `PreDispatchOnly` mode forbids replaying a possibly-dispatched request.
        let response = self
            .http_api
            .post_json_with(&url, &body, lc_core::http::RequestOptions::new())
            .await
            .map_err(Self::map_http_error)?;

        let chat_response: OllamaChatResponse =
            serde_json::from_str(&response.body).map_err(|e| OllamaError::Parse(e.to_string()))?;

        let choice = chat_response
            .choices
            .first()
            .ok_or_else(|| OllamaError::Api("No choices in response".to_string()))?;
        let message = &choice.message;

        Ok(LLMResult {
            content: message.content.clone().unwrap_or_default(),
            model: chat_response.model,
            token_usage: chat_response.usage.map(|u| TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
                ..TokenUsage::default()
            }),
            tool_calls: message.tool_calls.clone(),
            thinking_content: None,
            finish_reason: choice.finish_reason.clone(),
        })
    }

    /// Maps the unified HTTP error onto the Ollama error enum.
    fn map_http_error(err: lc_core::http::HttpError) -> OllamaError {
        match err {
            lc_core::http::HttpError::Api(e) => {
                OllamaError::Api(format!("HTTP {}: {}", e.status, e.body))
            }
            lc_core::http::HttpError::Status { status, body } => {
                OllamaError::Api(format!("HTTP {status}: {body}"))
            }
            other => OllamaError::Http(other.to_string()),
        }
    }

    #[allow(dead_code)] // in-crate tests still call the no-token variant
    async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, OllamaError>> + Send>>, OllamaError>
    {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, OllamaError>> + Send>>, OllamaError>
    {
        let url = format!("{}/chat/completions", self.config.base_url);
        let prepared = self.prepare_request(messages, true)?;

        if !prepared.streaming(true) {
            let result = self
                .chat_prepared(prepared.messages, prepared.decision.clone())
                .await?;
            return Ok(crate::capability::single_chunk_stream(result));
        }

        let mut messages = prepared.messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Ollama)
            .await
            .map_err(|e| OllamaError::Api(e.to_string()))?;
        let body =
            self.build_request_body_with_decision(messages, true, prepared.decision.as_ref());

        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&body), lc_core::http::RequestOptions::new())
            .await
            .map_err(Self::map_http_error)?;
        let parser = Arc::new(Mutex::new((SSEParser::new(), SseByteFramer::new())));
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk, OllamaError>>(64);

        let parser_clone = parser.clone();
        tokio::spawn(async move {
            use futures_util::StreamExt;

            let mut byte_stream = byte_stream;
            // 0.22.0 C2: accumulate streaming tool_calls deltas (Ollama speaks
            // the OpenAI-compatible delta format but the loop previously only
            // forwarded `delta.content`, silently dropping tool calls).
            let mut tool_acc = StreamToolCallAccumulator::default();
            // 0.22.0 audit fix (Medium): `[DONE]` must break the outer loop
            // (instead of `return`) so the terminal tool-call flush below
            // still runs.
            let mut done = false;
            // A12 parity: track whether a terminal marker was seen before the
            // stream ended. (OpenAI/Azure/Anthropic already guard this; before
            // this fix Ollama silently returned truncated output as if complete.)
            let mut saw_terminal = false;
            // M1 (0.27.x): whether accumulated tool calls were already flushed
            // on a terminal usage chunk — guards the end-of-stream flush so a
            // provider that sends usage (and thus the calls) does not double them.
            let mut tool_calls_emitted = false;
            // CORE-05: race each read with caller cancellation; returning drops
            // the response and closes the connection.
            let mut finish_reason: Option<String> = None;
            loop {
                let next = if let Some(token) = cancel.as_ref() {
                    tokio::select! {
                        _ = token.cancelled() => return,
                        next = byte_stream.next() => next,
                    }
                } else {
                    byte_stream.next().await
                };
                // H2 fix: propagate network errors outside the mutex scope
                let chunk_bytes = match next {
                    Some(cr) => match cr {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            let _ = tx.send(Err(OllamaError::Http(e.to_string()))).await;
                            return;
                        }
                    },
                    None => break,
                };

                let mut overflow: Option<String> = None;
                let events = {
                    // 0.22.0 C1: byte-layer framing; only complete events are decoded
                    let mut guard = parser_clone.lock().unwrap_or_else(|e| e.into_inner());
                    let mut out = Vec::new();
                    match guard.1.push(&chunk_bytes) {
                        Ok(texts) => {
                            for text in texts {
                                out.extend(guard.0.parse(&text));
                            }
                        }
                        // 0.26.0 M5: bounded framer — overflow is malformed/runaway;
                        // fail the stream after the guard drops.
                        Err(e) => overflow = Some(e.to_string()),
                    }
                    out
                };
                // parser_guard is dropped here, before any await
                if let Some(msg) = overflow {
                    let _ = tx.send(Err(OllamaError::Http(msg))).await;
                    return;
                }

                for event in events {
                    if event.is_done() {
                        done = true;
                        saw_terminal = true;
                        break;
                    }
                    // 解析失败的 SSE chunk 不再静默丢弃:记 error 日志,
                    // 避免流式回复因单条坏数据被截断却毫无提示
                    match event.parse_openai_chunk() {
                        Ok(Some(chunk)) => {
                            if let Some(choice) = chunk.choices.first() {
                                // Some OpenAI-compatible servers (incl. Ollama's
                                // /v1/chat/completions) may drop [DONE] and signal
                                // completion only via a non-null finish_reason.
                                if let Some(reason) = choice.finish_reason.clone() {
                                    finish_reason = Some(reason);
                                    saw_terminal = true;
                                }
                                if let Some(content) = &choice.delta.content {
                                    if tx.send(Ok(StreamChunk::new(content))).await.is_err() {
                                        return;
                                    }
                                }
                                // M1 (0.27.x): mirror the OpenAI/Azure streaming path
                                // and forward reasoning/thinking deltas on their own
                                // channel instead of dropping them (DeepSeek-R1, GLM
                                // and other reasoning models expose CoT as
                                // `delta.reasoning_content`).
                                if let Some(reasoning) = choice
                                    .delta
                                    .reasoning_content
                                    .as_deref()
                                    .filter(|s| !s.is_empty())
                                {
                                    if tx
                                        .send(Ok(StreamChunk {
                                            text: String::new(),
                                            thinking_content: Some(reasoning.to_string()),
                                            token_usage: None,
                                            tool_calls: None,
                                            finish_reason: None,
                                        }))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                                // C2: fold tool-call fragments into the accumulator
                                if let Some(deltas) = &choice.delta.tool_calls {
                                    for delta in deltas {
                                        tool_acc.push(delta);
                                    }
                                }
                            }
                            // M1 (0.27.x): some OpenAI-compatible local servers
                            // (incl. Ollama via its /v1 shim) do carry chunk-level
                            // usage on the final chunk — forward it as a standalone
                            // usage chunk (with any accumulated tool calls) instead
                            // of silently dropping it (OpenAI/Azure already do this).
                            if let Some(usage) = chunk.usage {
                                let token_usage = TokenUsage {
                                    prompt_tokens: usage.prompt_tokens,
                                    completion_tokens: usage.completion_tokens,
                                    total_tokens: usage.total_tokens,
                                    ..TokenUsage::default()
                                };
                                let calls = tool_acc.build();
                                if !calls.is_empty() {
                                    tool_calls_emitted = true;
                                }
                                let final_chunk = StreamChunk {
                                    thinking_content: None,
                                    text: String::new(),
                                    token_usage: Some(token_usage),
                                    tool_calls: (!calls.is_empty()).then_some(calls),
                                    finish_reason: finish_reason.clone(),
                                };
                                if tx.send(Ok(final_chunk)).await.is_err() {
                                    return;
                                }
                            }
                            // Ollama 本地服务不保证回传 usage,维持 token_usage: None
                            // (与 wrapper/client 代理路径一致,文档注明)。
                        }
                        Ok(None) => {}
                        Err(e) => {
                            // Never skip an unparseable chunk: the terminal marker
                            // could still arrive, reporting a truncated answer as
                            // successful.
                            let _ = tx
                                .send(Err(OllamaError::StreamInterrupted(format!(
                                    "unparseable streaming SSE chunk: {e}"
                                ))))
                                .await;
                            return;
                        }
                    }
                }
                if done {
                    break;
                }
            }
            // A12 parity: the byte stream ended without any terminal marker —
            // the connection was truncated, so surface the interruption instead
            // of handing the partial reply back as if it were complete.
            if !saw_terminal {
                let _ = tx
                    .send(Err(OllamaError::StreamInterrupted(
                        "connection closed before [DONE] or finish_reason".to_string(),
                    )))
                    .await;
                return;
            }

            // C2: stream exhausted — flush accumulated tool calls as a terminal
            // chunk (M1: only if a terminal usage chunk did not already emit them).
            if !tool_calls_emitted {
                let calls = tool_acc.build();
                if !calls.is_empty() {
                    let _ = tx
                        .send(Ok(StreamChunk {
                            thinking_content: None,
                            text: String::new(),
                            token_usage: None,
                            tool_calls: Some(calls),
                            finish_reason: finish_reason.clone(),
                        }))
                        .await;
                }
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod stream_truncation_tests {
    use super::*;
    use futures_util::StreamExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Body of one `data:` SSE event carrying the given content delta, terminated
    /// with `\r\n\r\n` so `SseByteFramer` completes one event. Built with `json!`
    /// so the chunk is always well-formed (openai/sse.rs requires
    /// id/object/created/model/choices to deserialize).
    fn delta_event(content: &str) -> String {
        let chunk = json!({
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            "choices": [{ "index": 0, "delta": { "content": content } }],
        });
        format!("data: {chunk}\r\n\r\n")
    }

    /// F2 regression: a byte stream that ends *cleanly* (chunked terminator, no
    /// `[DONE]`, no `finish_reason`) must surface `StreamInterrupted` instead of
    /// silently handing the truncated partial output back as if it were complete.
    #[tokio::test]
    async fn truncated_stream_without_terminal_marker_is_reported() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await; // consume the POST + body

            let mut body = String::new();
            for e in [delta_event("Hel"), delta_event("lo")] {
                body.push_str(&format!("{:x}\r\n{}\r\n", e.len(), e));
            }
            body.push_str("0\r\n\r\n"); // clean end-of-body — but no [DONE]

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });

        let chat = OllamaChat::with_config(
            OllamaConfig::new("test").with_base_url(format!("http://{}", addr)),
        );
        let mut stream = chat
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut got: Vec<Result<StreamChunk, OllamaError>> = Vec::new();
        while let Some(item) = stream.next().await {
            got.push(item);
        }

        let last = got
            .pop()
            .expect("truncated stream must yield at least the terminal error");
        assert!(
            matches!(&last, Err(OllamaError::StreamInterrupted(_))),
            "truncated stream must end with StreamInterrupted, got {last:?}"
        );
        // the partial tokens DID stream out first, then the interruption surfaced
        assert!(
            got.iter().any(|i| i.is_ok()),
            "partial tokens should have streamed before the interruption"
        );
        server.await.unwrap();
    }

    /// M2 (0.27.x): a stream that saw a terminal marker (`finish_reason`) and
    /// then ends — however the byte source concludes (idle timeout, clean
    /// close, dropped connection) — is a *clean* end, NOT an interruption. This
    /// shares the `saw_terminal` guard with the idle-timeout branch: once the
    /// terminal marker is observed, a later silence is completion, not truncation.
    #[tokio::test]
    async fn terminal_marker_then_close_is_clean_not_interrupted() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await; // consume the POST + body

            // content delta carrying a non-null finish_reason (a terminal marker),
            // then a clean chunked body end — no [DONE].
            let chunk = json!({
                "id": "1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test",
                "choices": [{ "index": 0, "delta": { "content": "done" }, "finish_reason": "stop" }],
            });
            let event = format!("data: {chunk}\r\n\r\n");
            let body = format!("{:x}\r\n{}\r\n0\r\n\r\n", event.len(), event);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{body}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });

        let chat = OllamaChat::with_config(
            OllamaConfig::new("test").with_base_url(format!("http://{}", addr)),
        );
        let mut stream = chat
            .stream_chat_internal(vec![Message::human("hi")])
            .await
            .unwrap();

        let mut got: Vec<Result<StreamChunk, OllamaError>> = Vec::new();
        while let Some(item) = stream.next().await {
            got.push(item);
        }

        assert!(
            got.iter().all(|i| i.is_ok()),
            "a terminal marker makes the end clean (no StreamInterrupted), got {got:?}"
        );
        assert_eq!(got.len(), 1, "just the content token");
        assert_eq!(got[0].as_ref().unwrap().text, "done");
        server.await.unwrap();
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for OllamaChat {
    type Error = OllamaError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, config).await
    }

    async fn stream(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LLMResult, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;

        let model = self.config.model.clone();
        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let token_stream = effective
            .stream_chat_internal_with_cancel(input, cancel)
            .await?;

        // H4: True streaming — emit one LLMResult per token
        let stream = token_stream.map(move |token_result| match token_result {
            Ok(chunk) => Ok(LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                // 0.22.0 C2: accumulated tool calls surface on the streaming path
                tool_calls: chunk.tool_calls,
                thinking_content: None,
                finish_reason: chunk.finish_reason,
            }),
            Err(e) => Err(e),
        });

        Ok(Box::pin(stream))
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for OllamaChat {
    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        lc_core::token_counter::count_tokens(text).unwrap_or_else(|e| {
            // 编码器加载失败时按字节数高估(宁可略高,不静默按 0 算导致路由/截断误判)
            log::warn!("Token counting failed, falling back to byte-length estimation: {e}");
            text.len()
        })
    }

    fn temperature(&self) -> Option<f32> {
        self.config.temperature
    }

    fn max_tokens(&self) -> Option<usize> {
        self.config.max_tokens
    }

    fn with_temperature(mut self, temp: f32) -> Self {
        self.config.temperature = Some(temp);
        self
    }

    fn with_max_tokens(mut self, max: usize) -> Self {
        self.config.max_tokens = Some(max);
        self
    }
}

/// Aggregates a streamed reply into the single result `chat()` returns.
async fn aggregate_stream(
    mut stream: Pin<Box<dyn Stream<Item = Result<StreamChunk, OllamaError>> + Send>>,
    model: String,
) -> Result<LLMResult, OllamaError> {
    let mut content = String::new();
    let mut thinking = String::new();
    let mut usage: Option<TokenUsage> = None;
    let mut tool_calls: Option<Vec<ToolCall>> = None;
    let mut finish_reason: Option<String> = None;

    while let Some(item) = stream.next().await {
        let chunk = item?;
        content.push_str(&chunk.text);
        if let Some(reasoning) = chunk.thinking_content {
            thinking.push_str(&reasoning);
        }
        if chunk.token_usage.is_some() {
            usage = chunk.token_usage;
        }
        if let Some(calls) = chunk.tool_calls {
            if !calls.is_empty() {
                tool_calls = Some(calls);
            }
        }
        if chunk.finish_reason.is_some() {
            finish_reason = chunk.finish_reason;
        }
    }

    Ok(LLMResult {
        content,
        model,
        token_usage: usage,
        tool_calls,
        thinking_content: if thinking.is_empty() {
            None
        } else {
            Some(thinking)
        },
        finish_reason,
    })
}

#[async_trait]
impl BaseChatModel for OllamaChat {
    fn uses_json_tool_protocol(&self) -> bool {
        crate::capability::uses_json_tool_protocol(
            self.config.capabilities,
            self.config.capability_enforcement,
            &self.config.capability_policy,
        )
    }

    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let run_name = config
            .as_ref()
            .and_then(|c| c.run_name.clone())
            .unwrap_or_else(|| format!("{}:chat", self.config.model));

        let mut run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.iter().map(|m| m.content.clone()).collect::<Vec<_>>(),
                "model": self.config.model,
            }),
            config.as_ref(),
        );

        if let Some(ref cfg) = config {
            if let Some(ref callbacks) = cfg.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        let effective = crate::sampling::with_sampling_overrides(self, &config);
        // `with_streaming(true)` was previously stored but never read: stream
        // the call and aggregate when it is enabled.
        let result = if effective.config.streaming {
            let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
            match effective
                .stream_chat_internal_with_cancel(messages.clone(), cancel)
                .await
            {
                Ok(stream) => aggregate_stream(stream, effective.config.model.clone()).await,
                Err(error) => Err(error),
            }
        } else {
            effective.chat_internal(messages.clone()).await
        };

        match result {
            Ok(response) => {
                run.end(json!({
                    "content": &response.content,
                    "model": &response.model,
                    "token_usage": &response.token_usage,
                }));

                if let Some(ref cfg) = config {
                    if let Some(ref callbacks) = cfg.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_end(&run, &response.content).await;
                        }
                    }
                }

                Ok(response)
            }
            Err(e) => {
                run.end_with_error(e.to_string());

                if let Some(ref cfg) = config {
                    if let Some(ref callbacks) = cfg.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_error(&run, &e.to_string()).await;
                        }
                    }
                }

                Err(e)
            }
        }
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;

        let run_name = config
            .as_ref()
            .and_then(|c| c.run_name.clone())
            .unwrap_or_else(|| format!("{}:stream", self.config.model));

        let run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.len(),
                "model": self.config.model,
            }),
            config.as_ref(),
        );

        if let Some(ref cfg) = config {
            if let Some(ref callbacks) = cfg.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let stream = effective
            .stream_chat_internal_with_cancel(messages, cancel.clone())
            .await?;

        let callbacks = config.and_then(|c| c.callbacks);
        let finalize_callbacks = callbacks.clone();
        let finalize_run = run.clone();
        let stream = stream.then(move |token_result| {
            let cbs = callbacks.clone();
            let run = run.clone();
            async move {
                if let Some(ref cbs) = cbs {
                    if let Ok(ref token) = token_result {
                        for handler in cbs.handlers() {
                            handler.on_llm_new_token(&run, &token.text).await;
                        }
                    }
                }
                token_result
            }
        });

        Ok(crate::stream_finalize::finalize_stream(
            Box::pin(stream),
            finalize_run,
            finalize_callbacks,
            cancel,
        ))
    }

    fn bind_tools(
        &self,
        tools: Vec<ToolDefinition>,
    ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
        // Expose the inherent tool-binding capability at the trait level so it
        // survives being wrapped by `ChatModelWrapper` / `LLMClient` (Q1).
        Some(Box::new(self.bind_tools(tools)))
    }
}

/// Errors that can occur when interacting with the Ollama chat API.
#[derive(Debug)]
#[non_exhaustive]
pub enum OllamaError {
    /// Configuration error (capability negotiation).
    Config(String),
    /// HTTP request error.
    Http(String),
    /// API returned an error.
    Api(String),
    /// Response parsing error.
    Parse(String),
    /// The SSE stream ended before a terminal marker (`[DONE]`, or a chunk
    /// carrying a non-null `finish_reason`) — the connection was truncated.
    StreamInterrupted(String),
}

impl std::fmt::Display for OllamaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OllamaError::Config(msg) => write!(f, "Config error: {}", msg),
            OllamaError::Http(msg) => write!(f, "HTTP error: {}", msg),
            OllamaError::Api(msg) => write!(f, "API error: {}", msg),
            OllamaError::Parse(msg) => write!(f, "Parse error: {}", msg),
            OllamaError::StreamInterrupted(msg) => {
                write!(f, "Stream interrupted: {}", msg)
            }
        }
    }
}

impl std::error::Error for OllamaError {}

// L2 fix: add From<String> for OllamaError, matching OpenAIError pattern
impl From<String> for OllamaError {
    fn from(s: String) -> Self {
        OllamaError::Api(s)
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<OllamaChoice>,
    usage: Option<OllamaUsage>,
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct OllamaChoice {
    index: i32,
    message: OllamaMessage,
    /// OpenAI-compatible shape (`finish_reason`); Ollama's native API calls
    /// the same fact `done_reason`. Optional so a partial gateway payload
    /// still deserializes.
    #[serde(default)]
    finish_reason: Option<String>,
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct OllamaMessage {
    role: String,
    // 0.25.0: Ollama emits `content: null` (or omits it) on a tool-call turn;
    // a required String made every such response fail to deserialize.
    #[serde(default)]
    content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OllamaUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

/// Structured output wrapper for Ollama chat models, parsing chat responses into a typed value.
pub struct OllamaStructuredOutput<T: DeserializeOwned + JsonSchema> {
    config: OllamaConfig,
    http: HttpClient,
    _phantom: PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> OllamaStructuredOutput<T> {
    /// Invokes the chat API and parses the response into the structured type `T`.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, OllamaError> {
        let chat = OllamaChat {
            config: self.config.clone(),
            http_api: self.http.clone(),
            http_sse: crate::provider_http::provider_sse_client(),
        };

        let result = chat.chat_internal(messages).await?;
        let structured = StructuredOutput::<T>::new(result);
        structured
            .parse()
            .map_err(|e| OllamaError::Parse(e.to_string()))
    }
}

#[cfg(test)]
mod tests_env {
    use super::*;

    use std::env;

    fn save_and_set(key: &str, value: &str) -> Option<String> {
        let old = env::var(key).ok();
        env::set_var(key, value);
        old
    }

    fn restore(key: &str, old: Option<String>) {
        match old {
            Some(v) => env::set_var(key, v),
            None => env::remove_var(key),
        }
    }

    #[test]
    fn test_from_env_result_ok_when_vars_set() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old_url = save_and_set("OLLAMA_BASE_URL", "http://custom:11434/v1");
        let old_model = save_and_set("OLLAMA_MODEL", "llama3.2");
        let result = OllamaChat::from_env_result();
        assert!(result.is_ok());
        restore("OLLAMA_BASE_URL", old_url);
        restore("OLLAMA_MODEL", old_model);
    }

    #[test]
    fn test_from_env_result_uses_defaults_when_vars_missing() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old_url = env::var("OLLAMA_BASE_URL").ok();
        let old_model = env::var("OLLAMA_MODEL").ok();
        env::remove_var("OLLAMA_BASE_URL");
        env::remove_var("OLLAMA_MODEL");
        let chat = OllamaChat::from_env_result().unwrap();
        assert_eq!(chat.model_name(), "");
        restore("OLLAMA_BASE_URL", old_url);
        restore("OLLAMA_MODEL", old_model);
    }
}

// 0.25.0 B2: a tool-call turn carries `content: null`; it must deserialize and
// surface as an empty string with the tool call intact.
#[cfg(test)]
mod null_content_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn non_stream_null_content_with_tool_call_parses() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let _ = socket.read(&mut buf).await; // consume the POST + body
            let response = "{\"id\":\"x\",\"object\":\"chat.completion\",\"created\":1,\
\"model\":\"llama3.2\",\"choices\":[{\"index\":0,\"finish_reason\":\"tool_calls\",\
\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\
\"id\":\"call_1\",\"type\":\"function\",\"function\":{\
\"name\":\"get_weather\",\"arguments\":\"{}\"}}]}}],\
\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6}}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{response}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });

        let chat = OllamaChat::with_config(
            OllamaConfig::new("test").with_base_url(format!("http://{addr}")),
        );
        let result = chat
            .chat_internal(vec![Message::human("weather?")])
            .await
            .expect("null content must not fail");

        assert_eq!(result.content, "");
        let calls = result.tool_calls.expect("tool call preserved");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(result.token_usage.unwrap().total_tokens, 6);
    }

    #[test]
    fn missing_content_field_defaults_to_none() {
        let msg: OllamaMessage =
            serde_json::from_str(r#"{"role":"assistant","tool_calls":[]}"#).unwrap();
        assert!(msg.content.is_none());
    }

    /// T1: the o-series reasoning family must route the token budget to
    /// `max_completion_tokens` (it rejects `max_tokens`), mirroring the
    /// OpenAI/Azure dialect routing.
    #[test]
    fn build_request_body_routes_reasoning_model_to_max_completion() {
        let chat = OllamaChat::with_config(OllamaConfig::new("o3-mini").with_max_tokens(500));
        let body = chat.build_request_body(vec![], false);
        assert_eq!(body["max_completion_tokens"], 500);
        assert!(body.get("max_tokens").is_none());

        // A regular (non-reasoning) model keeps the legacy key.
        let plain = OllamaChat::with_config(OllamaConfig::new("llama3.2").with_max_tokens(300));
        let body = plain.build_request_body(vec![], false);
        assert_eq!(body["max_tokens"], 300);
        assert!(body.get("max_completion_tokens").is_none());
    }

    /// M4 (0.27.x): structured output must FORCE the bound tool, not use "auto".
    /// The request body carries the forced-tool object so the model cannot return
    /// free text and fall back to fragile local JSON parsing.
    #[test]
    fn structured_output_forces_tool_choice() {
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Out {
            answer: String,
        }
        let chat = OllamaChat::with_config(OllamaConfig::new("m"));
        let method = chat.with_structured_output::<Out>();
        let inner = OllamaChat {
            config: method.config.clone(),
            http_api: chat.http_api.clone(),
            http_sse: chat.http_sse.clone(),
        };
        let body = inner.build_request_body(vec![], false);
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({"type": "function", "function": {"name": "structured_output"}}),
        );
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;
    use lc_core::JsonSchemaOutput;
    use lc_schema::Message;
    use serde_json::json;

    #[test]
    fn native_json_schema_lands_in_request_body() {
        let schema = JsonSchemaOutput::new(
            "out",
            json!({"type": "object", "properties": {"value": {"type": "integer"}}}),
        );
        let chat = OllamaChat::with_config(OllamaConfig::new("m").with_json_schema(schema));

        let body = chat.build_request_body(vec![Message::human("hi")], false);
        assert_eq!(body["response_format"]["type"], json!("json_schema"));
        assert!(body["response_format"]["json_schema"]["schema"]["properties"].is_object());
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::*;
    use lc_schema::Message;

    #[test]
    fn repeat_penalty_lands_in_the_request_body() {
        let chat = OllamaChat::with_config(OllamaConfig::new("m").with_repeat_penalty(1.2));
        let body = chat.build_request_body(vec![Message::human("hi")], false);
        let value = body["repeat_penalty"]
            .as_f64()
            .expect("repeat_penalty must serialize as a number");
        assert!((value - 1.2).abs() < 1e-6, "got {value}");
    }
}
