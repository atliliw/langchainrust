// lc-providers/src/providers/azure/mod.rs
//! Azure OpenAI API implementation.
//!
//! Azure OpenAI provides the same models as OpenAI but through Azure's infrastructure,
//! with different URL structure and authentication.
//!
//! # URL Format
//!
//! ```text
//! {endpoint}/openai/deployments/{deployment_name}/chat/completions?api-version={api_version}
//! ```
//!
//! # Authentication
//!
//! Uses `api-key` header instead of `Bearer` token.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_providers::providers::{AzureOpenAIChat, AzureOpenAIConfig};
//!
//! let config = AzureOpenAIConfig::new(
//!     "https://myresource.openai.azure.com",
//!     "my-gpt4-deployment",
//!     "your-api-key",
//! );
//! let llm = AzureOpenAIChat::new(config);
//! let result = llm.chat(messages, None).await?;
//! ```

mod config;
mod error;
#[cfg(test)]
mod tests;
mod types;

pub use config::{AzureOpenAIConfig, AZURE_DEFAULT_API_VERSION};
pub use error::AzureOpenAIError;

use async_trait::async_trait;
use futures_util::Stream;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::marker::PhantomData;
use std::pin::Pin;

use self::types::*;
use crate::openai::sse::{SSEParser, SseByteFramer, StreamToolCallAccumulator};
use crate::provider_http::{provider_api_client, provider_sse_client, resolve_provider_api_key};
use crate::sampling::SamplingOverride;
use crate::ProviderError;
use lc_callbacks::RunType;
use lc_core::http::{HttpClient, RequestOptions};
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::model_registry::{Capability, CapabilityDecision};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::tools::{StructuredOutput, ToolDefinition};
use lc_core::RunnableConfig;
use lc_schema::Message;
use reqwest::header::{HeaderName, HeaderValue};

/// Azure OpenAI chat client.
///
/// Unlike Mistral/DeepSeek which wrap `OpenAIChat`, Azure OpenAI requires
/// a separate implementation because:
/// - Different URL format (deployment-based)
/// - Different authentication header (`api-key` instead of `Bearer`)
/// - Model name comes from deployment, not request body
#[derive(Clone)]
pub struct AzureOpenAIChat {
    config: AzureOpenAIConfig,
    /// Buffered client for non-streaming calls (0.25.0: unified HTTP layer).
    http_api: HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    http_sse: HttpClient,
}

impl std::fmt::Debug for AzureOpenAIChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureOpenAIChat")
            .field("deployment", &self.config.deployment_name)
            .finish_non_exhaustive()
    }
}

impl SamplingOverride for AzureOpenAIChat {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(t) = temperature {
            self.config.temperature = Some(t);
        }
        if let Some(m) = max_tokens {
            self.config.max_tokens = Some(m);
        }
    }
}

impl AzureOpenAIChat {
    /// Creates a new AzureOpenAIChat with the given configuration.
    pub fn new(config: AzureOpenAIConfig) -> Self {
        Self {
            config,
            // 0.25.0: unified HTTP layer — bounded body, closed retriable
            // status set, Retry-After support, method-aware POST retries.
            http_api: provider_api_client(),
            http_sse: provider_sse_client(),
        }
    }

    /// Per-request options for Azure: the Azure OpenAI dialect authenticates
    /// with the `api-key` header (not `Authorization: Bearer`). A configured
    /// credential resolver is called at request time; an empty resolved/static
    /// key omits the header rather than sending an invalid empty value.
    pub(crate) async fn request_options(&self) -> Result<RequestOptions, AzureOpenAIError> {
        let key = resolve_provider_api_key(
            self.config.credential_resolver.as_ref(),
            "azure",
            &self.config.api_key,
        )
        .await
        .map_err(AzureOpenAIError::Config)?;
        let mut opts = RequestOptions::new();
        if !key.is_empty() {
            let value = HeaderValue::from_str(key.expose_secret()).map_err(|e| {
                AzureOpenAIError::Config(format!("invalid Azure API key header: {e}"))
            })?;
            opts = opts.header(HeaderName::from_static("api-key"), value);
        }
        Ok(opts)
    }

    /// Maps a unified-layer error onto the Azure error enum while keeping the
    /// `HTTP {status}: {body}` message shape.
    fn map_http_error(err: lc_core::http::HttpError) -> AzureOpenAIError {
        match err {
            lc_core::http::HttpError::Status { status, body }
            | lc_core::http::HttpError::Api(lc_core::http::ApiError { status, body, .. }) => {
                AzureOpenAIError::Api(format!("HTTP {status}: {body}"))
            }
            other => AzureOpenAIError::Http(other.to_string()),
        }
    }

    /// Creates an AzureOpenAIChat from environment variables, returning a Result.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        Ok(Self::new(AzureOpenAIConfig::from_env_result()?))
    }

    /// Converts a Message to OpenAI API format (same as OpenAI).
    ///
    /// SCHEMA-01: when `content_parts` is non-empty it is authoritative, and
    /// the parts are emitted in caller order in the Chat Completions dialect.
    /// ToolUse parts become the native `tool_calls` array on assistant turns;
    /// parts with no content-block form become deterministic text fallbacks
    /// instead of being dropped. With no parts the legacy path is unchanged.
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
                // B7: shared multimodal blocks (Azure chat completions speaks
                // the same dialect as OpenAI).
                if let Some(blocks) = crate::media::openai_user_blocks(message) {
                    json!({"role": "user", "content": blocks})
                } else {
                    json!({"role": "user", "content": &message.content})
                }
            }
            lc_schema::MessageType::AI => {
                if !message.content_parts.is_empty() {
                    // ToolUse parts are represented natively as `tool_calls`
                    // below, so they are excluded from the content blocks to
                    // avoid duplicating the call as visible text.
                    let blocks = Self::content_parts_to_blocks(&message.content_parts, true);
                    let content = if blocks.is_empty() {
                        serde_json::Value::Null
                    } else {
                        json!(blocks)
                    };
                    let mut msg = json!({"role": "assistant", "content": content});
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
                        msg["tool_calls"] = serde_json::to_value(tool_calls).unwrap_or_else(|e| {
                            log::warn!(
                                "Azure OpenAI: failed to serialize tool_calls, omitting them: {e}"
                            );
                            serde_json::Value::Null
                        });
                    }
                    return msg;
                }
                let mut msg = json!({
                    "role": "assistant",
                    "content": message.content,
                });
                if let Some(tool_calls) = &message.tool_calls {
                    msg["tool_calls"] = serde_json::to_value(tool_calls).unwrap_or_else(|e| {
                        log::warn!(
                            "Azure OpenAI: failed to serialize tool_calls, omitting them: {e}"
                        );
                        serde_json::Value::Null
                    });
                }
                msg
            }
            lc_schema::MessageType::Tool { tool_call_id } => {
                // SCHEMA-01: derive the result from ToolResult parts when the
                // tool turn carries them; the part id keeps the pairing exact.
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

    /// Maps ordered parts to OpenAI Chat Completions content blocks, with a
    /// deterministic text fallback for parts the dialect cannot express.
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

    /// Builds the API request body.
    /// Note: Azure OpenAI does not include `model` in the request body
    /// (it's determined by the deployment URL).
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
        let openai_messages: Vec<serde_json::Value> = messages
            .iter()
            .map(Self::message_to_openai_format)
            .collect();

        let mut body = json!({
            "messages": openai_messages,
            "stream": stream,
        });

        // 0.25.0: request the terminal usage chunk explicitly. Without
        // `stream_options.include_usage` the streaming response omits usage,
        // so token accounting was silently missing (same dialect as OpenAI).
        // Non-streaming bodies stay byte-identical.
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        if let Some(max) = self.config.max_tokens {
            // 0.26.0 review (Azure B1): the o-series reasoning family rejects
            // `max_tokens` and only accepts `max_completion_tokens` — same
            // dialect gap OpenAI fixed in 0.26.0 M6. Pick the field by model
            // family so Azure-hosted o1/o3/o4 deployments don't 400.
            let key = if crate::openai::is_openai_reasoning_model(self.config.effective_model()) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[key] = json!(max);
        }

        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }

        // 0.25.0: function calling — previously the body never carried tools.
        if decision.is_none_or(|decision| decision.native_tools) {
            if let Some(tools) = &self.config.tools {
                body["tools"] = serde_json::to_value(tools).unwrap_or(serde_json::Value::Null);
            }

            if let Some(tool_choice) = &self.config.tool_choice {
                body["tool_choice"] = json!(tool_choice);
            }
        }

        body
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
        requested
    }

    /// Resolves capabilities and applies message-level fallbacks.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<crate::capability::Prepared, AzureOpenAIError> {
        let requested = self.requested_capabilities(&messages, stream);
        let gate = crate::capability::CapabilityGate {
            provider: "azure",
            model: self.config.effective_model(),
            capabilities: self.config.capabilities,
            enforcement: self.config.capability_enforcement,
            policy: &self.config.capability_policy,
            observer: self.config.capability_observer.as_ref(),
        };
        crate::capability::prepare(&gate, messages, requested, None)
            .map_err(AzureOpenAIError::Config)
    }

    /// Binds tool definitions for function calling (0.25.0: the Azure
    /// implementation previously had no tool support at all).
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let mut config = self.config.clone();
        config.tools = Some(tools);
        Self {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
        }
    }

    /// Sets the tool choice strategy (`auto`, `required`, `none`, ...).
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.config.tool_choice = Some(choice.into());
        self
    }

    /// Enables structured JSON output with schema validation.
    ///
    /// Uses Azure's OpenAI-compatible function calling: a single tool named
    /// `structured_output` is bound and `tool_choice` is forced to `required`,
    /// so the model must answer through the tool. The JSON is then parsed by
    /// the shared [`StructuredOutput`] parser (content or tool arguments).
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> AzureStructuredOutput<T> {
        use schemars::schema_for;
        let schema = serde_json::to_value(schema_for!(T))
            .unwrap_or_else(|_| serde_json::json!({"type": "object", "properties": {}}));
        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema);

        let mut config = self.config.clone();
        config.tools = Some(vec![tool]);
        config.tool_choice = Some("required".to_string());

        AzureStructuredOutput {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
            _phantom: PhantomData,
        }
    }

    /// Internal chat implementation (no callback overhead).
    async fn chat_internal(&self, messages: Vec<Message>) -> Result<LLMResult, AzureOpenAIError> {
        let prepared = self.prepare_request(messages, false)?;
        self.chat_prepared(prepared.messages, prepared.decision)
            .await
    }

    /// Sends a non-streaming request whose negotiation already ran.
    async fn chat_prepared(
        &self,
        messages: Vec<Message>,
        decision: Option<CapabilityDecision>,
    ) -> Result<LLMResult, AzureOpenAIError> {
        let url = self.config.chat_url();
        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::OpenAi)
            .await
            .map_err(|e| AzureOpenAIError::Api(e.to_string()))?;
        let body = self.build_request_body_with_decision(messages, false, decision.as_ref());

        // 0.25.0: unified HTTP layer — retriable status set, Retry-After and
        // POST pre-dispatch-only retry semantics live in lc_core::http.
        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let chat_response: AzureChatResponse = serde_json::from_str(&response.body)
            .map_err(|e| AzureOpenAIError::Parse(e.to_string()))?;

        let choice = chat_response
            .choices
            .first()
            .ok_or_else(|| AzureOpenAIError::Api("No choices in response".to_string()))?;
        let message = &choice.message;

        let content = message
            .content
            .clone()
            .filter(|c| !c.is_empty())
            .unwrap_or_default();

        Ok(LLMResult {
            content,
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

    /// Internal streaming implementation without a cancellation token.
    #[allow(dead_code)] // in-crate tests still call the no-token variant
    async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<StreamChunk, AzureOpenAIError>> + Send>>,
        AzureOpenAIError,
    > {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    /// Internal streaming implementation.
    async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<StreamChunk, AzureOpenAIError>> + Send>>,
        AzureOpenAIError,
    > {
        use std::sync::{Arc, Mutex};

        let url = self.config.chat_url();
        let prepared = self.prepare_request(messages, true)?;

        // Streaming fallback: the deployment cannot stream, so return the whole
        // answer as a single chunk.
        if !prepared.streaming(true) {
            let result = self
                .chat_prepared(prepared.messages, prepared.decision.clone())
                .await?;
            return Ok(crate::capability::single_chunk_stream(result));
        }

        let mut messages = prepared.messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::OpenAi)
            .await
            .map_err(|e| AzureOpenAIError::Api(e.to_string()))?;
        let body =
            self.build_request_body_with_decision(messages, true, prepared.decision.as_ref());

        // 0.25.0: unified HTTP layer. Retries cover establishment only; once
        // the response head arrives the stream runs without reconnecting.
        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&body), self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;
        let parser = Arc::new(Mutex::new((SSEParser::new(), SseByteFramer::new())));
        let parser_clone = parser.clone();
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk, AzureOpenAIError>>(64);

        tokio::spawn(async move {
            use futures_util::StreamExt;
            let mut byte_stream = byte_stream;
            // CORE-05: honour caller cancellation by racing the read against
            // `token.cancelled()`. Returning drops `byte_stream` (and the HTTP
            // response), which closes the connection.
            // 0.20.0 S3.2: accumulate streaming tool_calls deltas so the terminal
            // chunk carries complete tool calls (mirrors OpenAI's stream loop).
            let mut tool_acc = StreamToolCallAccumulator::default();
            let mut tool_calls_emitted = false;
            let mut finish_reason: Option<String> = None;
            // 0.22.0 audit fix (Medium): `[DONE]` must also exit the outer
            // byte-chunk loop, not just the inner event loop.
            let mut done = false;
            // A12: require a terminal marker (`[DONE]` or `finish_reason`); a
            // connection that closes first delivered a truncated answer.
            let mut saw_terminal = false;
            loop {
                let next = if let Some(token) = cancel.as_ref() {
                    tokio::select! {
                        _ = token.cancelled() => return,
                        next = byte_stream.next() => next,
                    }
                } else {
                    byte_stream.next().await
                };
                let Some(chunk_result) = next else { break };
                let chunk_bytes = match chunk_result {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        let _ = tx.send(Err(AzureOpenAIError::Http(e.to_string()))).await;
                        return;
                    }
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
                if let Some(msg) = overflow {
                    let _ = tx.send(Err(AzureOpenAIError::Http(msg))).await;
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
                                if let Some(content) = &choice.delta.content {
                                    if tx.send(Ok(StreamChunk::new(content))).await.is_err() {
                                        return;
                                    }
                                }
                                // 0.25.0: reasoning-model deployments stream
                                // `delta.reasoning_content`; surface it as
                                // thinking_content instead of dropping it.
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
                                if let Some(deltas) = &choice.delta.tool_calls {
                                    for delta in deltas {
                                        tool_acc.push(delta);
                                    }
                                }
                            }
                            // A12: a non-null `finish_reason` is a terminal marker.
                            if let Some(reason) =
                                chunk.choices.iter().find_map(|c| c.finish_reason.clone())
                            {
                                finish_reason = Some(reason);
                                saw_terminal = true;
                            }
                            // Azure OpenAI 与 OpenAI 同构:末尾 chunk 携带 usage。
                            // 0.20.0 S3.2:同时携带累积的完整 tool_calls。
                            if let Some(usage) = chunk.usage {
                                let token_usage = TokenUsage {
                                    prompt_tokens: usage.prompt_tokens,
                                    completion_tokens: usage.completion_tokens,
                                    total_tokens: usage.total_tokens,
                                    ..TokenUsage::default()
                                };
                                let tool_calls = tool_acc.build();
                                if !tool_calls.is_empty() {
                                    tool_calls_emitted = true;
                                }
                                let final_chunk = StreamChunk {
                                    thinking_content: None,
                                    text: String::new(),
                                    token_usage: Some(token_usage),
                                    tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                                    finish_reason: finish_reason.clone(),
                                };
                                if tx.send(Ok(final_chunk)).await.is_err() {
                                    return;
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            // Never skip an unparseable SSE payload: a later terminal
                            // marker would make a truncated answer look successful.
                            let _ = tx
                                .send(Err(AzureOpenAIError::StreamInterrupted(format!(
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
            // A12: connection closed without `[DONE]`/`finish_reason` — truncated.
            if !saw_terminal {
                let _ = tx
                    .send(Err(AzureOpenAIError::StreamInterrupted(
                        "connection closed before [DONE] or finish_reason".to_string(),
                    )))
                    .await;
                return;
            }
            // 无 usage 结尾时,把累积的 tool_calls 以独立终束 chunk 刷出,
            // 保证流式路径不丢失工具调用(0.20.0 S3.2)。
            if !tool_calls_emitted {
                let tool_calls = tool_acc.build();
                if !tool_calls.is_empty() {
                    let _ = tx
                        .send(Ok(StreamChunk {
                            thinking_content: None,
                            text: String::new(),
                            token_usage: None,
                            tool_calls: Some(tool_calls),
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

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for AzureOpenAIChat {
    fn model_name(&self) -> &str {
        self.config.effective_model()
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

/// Structured-output wrapper for Azure OpenAI, parsing a chat response into a
/// typed value (same forced-tool path as OpenAI).
pub struct AzureStructuredOutput<T: DeserializeOwned + JsonSchema> {
    config: AzureOpenAIConfig,
    http_api: HttpClient,
    http_sse: HttpClient,
    _phantom: PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> AzureStructuredOutput<T> {
    /// Invokes the model and parses the result as the structured type.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, AzureOpenAIError> {
        let chat = AzureOpenAIChat {
            config: self.config.clone(),
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
        };
        let result = chat.chat_internal(messages).await?;
        StructuredOutput::<T>::new(result)
            .parse()
            .map_err(|e| AzureOpenAIError::Parse(e.to_string()))
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for AzureOpenAIChat {
    type Error = AzureOpenAIError;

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

        let model = self.config.effective_model().to_string();
        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let token_stream = effective
            .stream_chat_internal_with_cancel(input, cancel)
            .await?;

        // 0.25.0: pass the accumulated terminal tool_calls, usage and
        // reasoning deltas through instead of collapsing them to None.
        let stream = token_stream.map(move |token_result| match token_result {
            Ok(chunk) => Ok(LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                tool_calls: chunk.tool_calls,
                thinking_content: chunk.thinking_content,
                finish_reason: chunk.finish_reason,
            }),
            Err(e) => Err(e),
        });

        Ok(Box::pin(stream))
    }
}

#[async_trait]
impl BaseChatModel for AzureOpenAIChat {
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
            .unwrap_or_else(|| format!("azure-{}:chat", self.config.deployment_name));

        let mut run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.iter().map(|m| m.content.clone()).collect::<Vec<_>>(),
                "deployment": self.config.deployment_name,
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
        let result = effective.chat_internal(messages.clone()).await;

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
            .unwrap_or_else(|| format!("azure-{}:stream", self.config.deployment_name));

        let run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.len(),
                "deployment": self.config.deployment_name,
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
    ) -> Option<Box<dyn lc_core::language_models::BaseChatModel<Error = Self::Error> + Send + Sync>>
    {
        Some(Box::new(self.bind_tools(tools)))
    }
}
