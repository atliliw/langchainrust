// lc-providers/src/openai/chat/mod.rs
//! OpenAI chat model implementation.

mod error;
mod structured;
#[cfg(test)]
mod tests;

pub use error::OpenAIError;
pub use structured::StructuredOutputMethod;

use async_trait::async_trait;
use futures_util::Stream;
use serde::Deserialize;
use serde_json::json;
use std::marker::PhantomData;
use std::pin::Pin;

use super::OpenAIConfig;
use crate::sampling::SamplingOverride;
use lc_callbacks::RunType;
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::model_registry::{
    resolve_capabilities, Capability, CapabilityAction, CapabilityCheck, CapabilityEnforcement,
    CapabilityEvent,
};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::tools::ToolDefinition;
use lc_core::RunnableConfig;
use lc_schema::Message;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

/// Which request fields capability negotiation allows this call to emit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RequestPlan {
    pub(crate) tools: bool,
    pub(crate) response_format: bool,
    pub(crate) logprobs: bool,
    pub(crate) prompt_cache: bool,
    pub(crate) reasoning: bool,
    pub(crate) stream: bool,
}

impl RequestPlan {
    /// The pre-0.33 shape: every configured field is sent.
    pub(crate) fn unrestricted(stream: bool) -> Self {
        Self {
            tools: true,
            response_format: true,
            logprobs: true,
            prompt_cache: true,
            reasoning: true,
            stream,
        }
    }
}

fn message_has_image(message: &Message) -> bool {
    !message.images.is_empty()
        || message
            .content_parts
            .iter()
            .any(|part| matches!(part, lc_schema::ContentPart::Image { .. }))
}

fn message_has_audio(message: &Message) -> bool {
    !message.audio.is_empty()
        || message
            .content_parts
            .iter()
            .any(|part| matches!(part, lc_schema::ContentPart::Audio { .. }))
}

fn strip_images(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        message.images.clear();
        message
            .content_parts
            .retain(|part| !matches!(part, lc_schema::ContentPart::Image { .. }));
    }
    messages
}

fn strip_audio(mut messages: Vec<Message>) -> Vec<Message> {
    for message in &mut messages {
        message.audio.clear();
        message
            .content_parts
            .retain(|part| !matches!(part, lc_schema::ContentPart::Audio { .. }));
    }
    messages
}

/// Replaces the provider-side `response_format` with a system-prompt
/// constraint for models without structured-output support.
fn inject_structured_prompt(mut messages: Vec<Message>, config: &OpenAIConfig) -> Vec<Message> {
    let schema = config
        .response_format
        .as_ref()
        .and_then(|format| serde_json::to_value(format).ok())
        .unwrap_or(serde_json::Value::Null);
    messages.insert(
        0,
        Message::system(format!(
            "Return ONLY valid JSON matching this response_format JSON Schema, \
             with no markdown fences or explanation:\n{schema}"
        )),
    );
    messages
}

/// OpenAI chat client for GPT models.
#[derive(Clone)]
pub struct OpenAIChat {
    pub(crate) config: OpenAIConfig,
    /// Buffered client for non-streaming calls (0.25.0: unified HTTP layer).
    pub(crate) http_api: lc_core::http::HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    pub(crate) http_sse: lc_core::http::HttpClient,
}

impl SamplingOverride for OpenAIChat {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(t) = temperature {
            self.config.temperature = Some(t);
        }
        if let Some(m) = max_tokens {
            self.config.max_tokens = Some(m);
        }
    }
}

impl OpenAIChat {
    /// Per-request auth/headers assembled from the provider config.
    ///
    /// # Errors
    /// Returns an error when `send_auth` is required but the configured API key
    /// is empty (fail-fast before the wire instead of a silent 401).
    pub(crate) fn request_options(&self) -> Result<lc_core::http::RequestOptions, OpenAIError> {
        crate::provider_http::provider_request_options(
            self.config.send_auth,
            self.config.api_key.expose_secret(),
            &self.config.extra_headers,
        )
        .map_err(OpenAIError::from)
    }

    /// Maps a unified-layer error to the provider error type, preserving the
    /// status code and (bounded) error body in the API variant.
    pub(crate) fn map_http_error(err: lc_core::http::HttpError) -> OpenAIError {
        match err {
            lc_core::http::HttpError::Status { status, body }
            | lc_core::http::HttpError::Api(lc_core::http::ApiError { status, body, .. }) => {
                OpenAIError::Api(format!("HTTP {status}: {body}"))
            }
            other => OpenAIError::Http(other.to_string()),
        }
    }

    /// Creates a new OpenAIChat with the given configuration.
    pub fn new(config: OpenAIConfig) -> Self {
        Self {
            config,
            // 0.25.0: unified HTTP layer — bounded body, closed retriable
            // status set, Retry-After support, method-aware POST retries.
            http_api: crate::provider_http::provider_api_client(),
            http_sse: crate::provider_http::provider_sse_client(),
        }
    }

    /// Creates an OpenAIChat from environment variables, returning a Result.
    pub fn from_env_result() -> Result<Self, OpenAIError> {
        let config = OpenAIConfig::from_env_result()?;
        Ok(Self::new(config))
    }

    /// Converts a Message to OpenAI API format.
    fn message_to_openai_format(message: &Message) -> serde_json::Value {
        match &message.message_type {
            lc_schema::MessageType::System => json!({
                "role": "system",
                "content": message.content,
            }),
            lc_schema::MessageType::Human => {
                // SCHEMA-01: explicit ordered parts are authoritative when they
                // map to at least one content block; otherwise fall back to the
                // legacy path below.
                let ordered = Self::content_parts_to_openai_blocks(&message.content_parts);
                if !ordered.is_empty() {
                    return json!({"role": "user", "content": ordered});
                }
                // B7: one shared multimodal block builder (text + image/audio/
                // video/PDF file); plain text keeps its string form so existing
                // request bodies stay byte-identical.
                if let Some(blocks) = crate::media::openai_user_blocks(message) {
                    json!({"role": "user", "content": blocks})
                } else {
                    json!({"role": "user", "content": &message.content})
                }
            }
            lc_schema::MessageType::AI => {
                // SCHEMA-01: ordered parts (assistant replay). ToolUse parts are
                // surfaced as `tool_calls` (Chat Completions has no tool-use
                // content block); Thinking parts have no request equivalent and
                // are skipped.
                if !message.content_parts.is_empty() {
                    let blocks = Self::content_parts_to_openai_blocks(&message.content_parts);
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
                            lc_schema::ContentPart::ToolUse { id, name, input } => Some(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                },
                            })),
                            _ => None,
                        })
                        .collect();
                    if !part_calls.is_empty() {
                        msg["tool_calls"] = json!(part_calls);
                    } else if let Some(tool_calls) = &message.tool_calls {
                        msg["tool_calls"] = serde_json::to_value(tool_calls).unwrap_or_else(|e| {
                            log::warn!(
                                "OpenAI: failed to serialize tool_calls, omitting them: {e}"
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
                        log::warn!("OpenAI: failed to serialize tool_calls, omitting them: {e}");
                        serde_json::Value::Null
                    });
                }
                msg
            }
            lc_schema::MessageType::Tool { tool_call_id } => json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": message.content,
            }),
        }
    }

    /// Maps ordered [`lc_schema::ContentPart`]s onto OpenAI Chat Completions
    /// content blocks, preserving caller order (SCHEMA-01).
    ///
    /// Text/image/audio/video/file parts use the same wire shapes as
    /// [`crate::media::openai_user_blocks`]. ToolUse / ToolResult / Thinking
    /// have no content-block form and are skipped here (assistant ToolUse parts
    /// are surfaced as `tool_calls` by the AI arm). Returns an empty vector
    /// when nothing maps, letting callers fall back to the legacy fields.
    fn content_parts_to_openai_blocks(parts: &[lc_schema::ContentPart]) -> Vec<serde_json::Value> {
        use lc_schema::ContentPart;

        let mut blocks = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                ContentPart::Text { text } => blocks.push(json!({"type": "text", "text": text})),
                ContentPart::Image { image } => {
                    blocks.push(json!({"type": "image_url", "image_url": {"url": image.url}}))
                }
                ContentPart::Audio { audio } => {
                    let Some((mime, data)) = crate::media::data_uri_parts(&audio.url) else {
                        log::warn!("skipping audio content part with unresolved reference");
                        continue;
                    };
                    let format = crate::media::openai_audio_format(mime).unwrap_or("wav");
                    blocks.push(json!({
                        "type": "input_audio",
                        "input_audio": {"data": data, "format": format},
                    }));
                }
                ContentPart::Video { video } => blocks.push(json!({
                    "type": "input_video",
                    "input_video": {"url": video.url},
                })),
                ContentPart::File { file } => {
                    let filename = file.name.clone().unwrap_or_else(|| {
                        crate::media::filename_from_url(&file.url, "document.pdf")
                    });
                    blocks.push(json!({
                        "type": "file",
                        "file": {"file_data": file.url, "filename": filename},
                    }));
                }
                ContentPart::ToolUse { .. }
                | ContentPart::ToolResult { .. }
                | ContentPart::Thinking { .. } => {}
            }
        }
        blocks
    }

    /// Builds the API request body with every configured field enabled.
    ///
    /// Kept for tests and legacy in-crate callers; production request paths
    /// negotiate first and call [`Self::build_request_body_with_plan`].
    #[allow(dead_code)]
    fn build_request_body(&self, messages: Vec<Message>, stream: bool) -> serde_json::Value {
        self.build_request_body_with_plan(messages, stream, RequestPlan::unrestricted(stream))
    }

    /// Builds the API request body, emitting only fields the plan allows.
    fn build_request_body_with_plan(
        &self,
        messages: Vec<Message>,
        stream: bool,
        plan: RequestPlan,
    ) -> serde_json::Value {
        let stream = stream && plan.stream;
        let openai_messages: Vec<serde_json::Value> = messages
            .iter()
            .map(Self::message_to_openai_format)
            .collect();

        let mut body = json!({
            "model": self.config.model,
            "messages": openai_messages,
            "stream": stream,
        });

        // 0.25.0: request the terminal usage chunk explicitly. Without
        // `stream_options.include_usage` OpenAI omits usage from streaming
        // responses, so token accounting was silently missing on the stream
        // path. Carries `stream` so non-streaming bodies stay byte-identical.
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        // 0.26.0 M6: the reasoning family (o1/o3/o4/o5…) rejects `max_tokens`
        // and only accepts `max_completion_tokens` — sending the former is a
        // hard 400. Pick the field by model family; non-reasoning models keep
        // `max_tokens`.
        if let Some(max) = self.config.max_tokens {
            let key = if super::is_openai_reasoning_model(&self.config.model) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[key] = json!(max);
        }

        // 0.27.0 T2: surface the `reasoning_effort` sampling knob (o-series /
        // gpt-5) when configured; omitted entirely otherwise so providers keep
        // their default behavior.
        if plan.reasoning {
            if let Some(effort) = &self.config.reasoning_effort {
                body["reasoning_effort"] = json!(effort);
            }
        }

        if plan.logprobs {
            if let Some(n) = self.config.top_logprobs {
                body["logprobs"] = json!(true);
                body["top_logprobs"] = json!(n);
            }
        }

        if let Some(top_p) = self.config.top_p {
            body["top_p"] = json!(top_p);
        }

        if plan.tools {
            if let Some(tools) = &self.config.tools {
                body["tools"] = serde_json::to_value(tools).unwrap_or(serde_json::Value::Null);
            }

            if let Some(tool_choice) = &self.config.tool_choice {
                // M4 (0.27.x): a tool_choice that carries full JSON is a forced-tool
                // object (the structured-output path) and must be passed through as
                // such; the reserved literals ("auto"/"none") stay the plain string
                // form.
                match serde_json::from_str::<serde_json::Value>(tool_choice) {
                    Ok(json_value) if json_value.is_object() => body["tool_choice"] = json_value,
                    _ => body["tool_choice"] = json!(tool_choice),
                }
            }
        }

        // 0.21.0 S3.1: engine-side structured output constraint. Providers that
        // do not support `response_format: json_schema` reject the request with
        // a 4xx — the caller should fall back to the local parser path
        // (`PartialJsonParser`) or json_object mode for those.
        if plan.response_format {
            if let Some(format) = &self.config.response_format {
                body["response_format"] =
                    serde_json::to_value(format).unwrap_or(serde_json::Value::Null);
            }
        }

        // Prompt cache: OpenAI's prefix cache is automatic, so the only knob is
        // `prompt_cache_key`, which pins related requests to the same cache
        // bucket. A `PromptCache` with no key adds nothing to the body, so the
        // request stays byte-identical to the un-cached form.
        if plan.prompt_cache {
            if let Some(key) = self
                .config
                .prompt_cache
                .as_ref()
                .and_then(lc_core::PromptCache::key)
            {
                body["prompt_cache_key"] = json!(key);
            }
        }

        body
    }

    /// Negotiates capabilities before any request is sent.
    ///
    /// Returns the (possibly degraded) messages and the shape the request body
    /// may take. With no declared capabilities under the default
    /// [`CapabilityEnforcement::WhenDeclared`], this is the legacy pass-through.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<(Vec<Message>, RequestPlan), OpenAIError> {
        self.prepare_request_with(messages, stream, false)
    }

    /// [`Self::prepare_request`], additionally marking logprobs as required for
    /// the dedicated logprob path (which passes `top_logprobs` by argument
    /// rather than through the config).
    fn prepare_request_with(
        &self,
        messages: Vec<Message>,
        stream: bool,
        wants_logprobs: bool,
    ) -> Result<(Vec<Message>, RequestPlan), OpenAIError> {
        let requested = self.requested_capabilities(&messages, stream, wants_logprobs);

        match self.config.capability_enforcement {
            CapabilityEnforcement::Off => {
                return Ok((messages, RequestPlan::unrestricted(stream)));
            }
            CapabilityEnforcement::WhenDeclared if self.config.capabilities.is_none() => {
                return Ok((messages, RequestPlan::unrestricted(stream)));
            }
            CapabilityEnforcement::Strict if self.config.capabilities.is_none() => {
                return Err(OpenAIError::Config(
                    "capability_enforcement=Strict requires declared capabilities".to_string(),
                ));
            }
            _ => {}
        }

        let capabilities = self
            .config
            .capabilities
            .expect("capabilities present after enforcement checks");
        let check = CapabilityCheck {
            declared: true,
            capabilities,
            missing: requested
                .iter()
                .copied()
                .filter(|capability| !capabilities.supports(*capability))
                .collect(),
        };

        let decision = match resolve_capabilities(
            "openai",
            &self.config.model,
            &check,
            &requested,
            &self.config.capability_policy,
        ) {
            Ok(decision) => decision,
            Err(error) => {
                self.notify_capability(&requested, &check, error.actions());
                return Err(OpenAIError::Config(error.to_string()));
            }
        };

        self.notify_capability(&requested, &check, &decision.actions);
        for note in &decision.notes {
            log::info!(
                target: "lc_providers::capability",
                "{}: {note}", self.config.model
            );
        }

        let messages = if decision.include_vision {
            messages
        } else {
            strip_images(messages)
        };
        let messages = if decision.audio {
            messages
        } else {
            strip_audio(messages)
        };
        let messages = if decision.structured_prompt {
            inject_structured_prompt(messages, &self.config)
        } else {
            messages
        };

        Ok((
            messages,
            RequestPlan {
                tools: decision.native_tools,
                response_format: decision.structured_output,
                logprobs: decision.logprobs,
                prompt_cache: decision.prompt_cache,
                reasoning: decision.reasoning,
                stream: decision.stream,
            },
        ))
    }

    /// Capabilities this call needs, derived from the configured request
    /// fields and the message content.
    fn requested_capabilities(
        &self,
        messages: &[Message],
        stream: bool,
        wants_logprobs: bool,
    ) -> Vec<Capability> {
        let mut requested = Vec::new();
        if self.config.tools.is_some() || self.config.tool_choice.is_some() {
            requested.push(Capability::Tools);
        }
        if self.config.response_format.is_some() {
            requested.push(Capability::StructuredOutput);
        }
        if stream {
            requested.push(Capability::Streaming);
        }
        if messages.iter().any(message_has_image) {
            requested.push(Capability::Vision);
        }
        if messages.iter().any(message_has_audio) {
            requested.push(Capability::Audio);
        }
        if self.config.prompt_cache.is_some() {
            requested.push(Capability::PromptCache);
        }
        if wants_logprobs || self.config.top_logprobs.is_some() {
            requested.push(Capability::Logprobs);
        }
        if self.config.reasoning_effort.is_some() {
            requested.push(Capability::Reasoning);
        }
        requested
    }

    fn notify_capability(
        &self,
        requested: &[Capability],
        check: &CapabilityCheck,
        actions: &[CapabilityAction],
    ) {
        if let Some(observer) = &self.config.capability_observer {
            observer.on_capability_decision(&CapabilityEvent {
                provider: "openai".to_string(),
                model: self.config.model.clone(),
                requested: requested.to_vec(),
                missing: check.missing.clone(),
                actions: actions.to_vec(),
            });
        }
    }

    /// Binds tool definitions for function calling.
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let config = OpenAIConfig {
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
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.config.tool_choice = Some(choice.into());
        self
    }

    /// Enables structured JSON output with schema validation.
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> StructuredOutputMethod<T> {
        use schemars::schema_for;
        let mut schema = serde_json::to_value(schema_for!(T)).unwrap_or_else(|_| {
            // H64: Schema generation should not silently produce null
            serde_json::json!({"type": "object", "properties": {}})
        });
        // Strict tool calling requires `additionalProperties: false` and every
        // property listed in `required`. Without this normalization the request
        // is rejected by OpenAI even though `strict: true` is set (the native
        // `json_schema` path always normalized; the tool path did not).
        crate::openai::make_strict_schema(&mut schema);

        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema)
            .with_strict(true);

        let config = OpenAIConfig {
            tools: Some(vec![tool]),
            // M4 (0.27.x): force the bound structured-output tool instead of
            // "auto" — otherwise the model may return free text and the local
            // JSON parsing fallback is fragile. Stored as the full forced-tool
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

        StructuredOutputMethod {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
            _phantom: PhantomData,
        }
    }

    /// 0.21.0 S3.1: enables engine-constrained structured output via the
    /// `response_format: { type: "json_schema", ... }` request field (OpenAI
    /// strict mode).
    ///
    /// The schema is generated from `T` via `schemars` and normalized for
    /// strict mode (`additionalProperties: false`, all properties required —
    /// see [`crate::openai::response_format::make_strict_schema`]). The engine
    /// guarantees schema-valid JSON, so the returned method parses the message
    /// content directly; no tool-binding round trip is involved.
    ///
    /// Unlike [`Self::with_structured_output`] (tool-based, works on any
    /// OpenAI-compatible backend), this path requires provider-side
    /// `json_schema` support; unsupported providers return a 4xx error.
    pub fn with_json_schema_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> StructuredOutputMethod<T> {
        use schemars::schema_for;
        let mut schema = serde_json::to_value(schema_for!(T)).unwrap_or_else(|_| {
            // H64: Schema generation should not silently produce null
            serde_json::json!({"type": "object", "properties": {}})
        });
        crate::openai::response_format::make_strict_schema(&mut schema);

        let config = OpenAIConfig {
            response_format: Some(crate::openai::response_format::ResponseFormat::json_schema(
                "output", schema,
            )),
            ..self.config.clone()
        };

        StructuredOutputMethod {
            config,
            http_api: self.http_api.clone(),
            http_sse: self.http_sse.clone(),
            _phantom: PhantomData,
        }
    }

    /// Raw-JSON-Schema structured output: constrains the response with a schema
    /// the caller already holds as a [`serde_json::Value`], so no Rust type
    /// implementing `JsonSchema` is needed.
    ///
    /// Equivalent to
    /// `with_response_format(ResponseFormat::from_output(output))` — the
    /// schema is normalized for OpenAI strict mode when
    /// [`JsonSchemaOutput::is_strict`](lc_core::JsonSchemaOutput::is_strict) is
    /// set. The parsed JSON comes back in `LLMResult.content`; use
    /// [`serde_json::from_str`] to decode it.
    pub fn with_json_schema_output_raw(mut self, output: lc_core::JsonSchemaOutput) -> Self {
        self.config = self.config.with_json_schema(output);
        self
    }

    /// Sets the provider-agnostic prompt-cache request.
    ///
    /// OpenAI caches automatically, so only [`lc_core::PromptCache::key`] is
    /// sent (`prompt_cache_key`); the `ttl` and last-message breakpoint have no
    /// OpenAI equivalent and are silently ignored.
    pub fn with_prompt_cache(mut self, cache: lc_core::PromptCache) -> Self {
        self.config = self.config.with_prompt_cache(cache);
        self
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for OpenAIChat {
    type Error = OpenAIError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, _config).await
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

        // H4: True streaming — emit one LLMResult per token instead of
        // collecting all tokens first and emitting a single result.
        // 0.25.0: the terminal aggregated state (tool_calls / token usage) and
        // reasoning deltas pass through instead of being replaced with None.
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
impl BaseLanguageModel<Vec<Message>, LLMResult> for OpenAIChat {
    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        lc_core::token_counter::count_tokens(text).unwrap_or_else(|e| {
            // If the encoder fails to load, overestimate by byte length (better slightly high than silently counting 0, which would mislead routing/truncation)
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

#[async_trait]
impl BaseChatModel for OpenAIChat {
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

        // Q4: honor `config.streaming` — aggregate the streaming token stream
        // into a single LLMResult instead of ignoring the field.
        let result = if effective.config.streaming {
            let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
            let stream = effective
                .stream_chat_internal_with_cancel(messages.clone(), cancel)
                .await?;
            // 0.22.0 audit fix (Medium): the aggregate path must carry
            // tool_calls and token_usage through from the stream's terminal
            // chunks, not just the text. 0.25.0: reasoning deltas
            // (StreamChunk::thinking_content) are concatenated too.
            let (content, thinking_content, token_usage, tool_calls, finish_reason) =
                Self::aggregate_stream(stream).await?;
            Ok(LLMResult {
                content,
                model: effective.config.model.clone(),
                token_usage,
                tool_calls,
                thinking_content,
                finish_reason,
            })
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

#[async_trait]
impl lc_core::language_models::LogprobChatModel for OpenAIChat {
    type Error = OpenAIError;

    async fn chat_with_logprobs(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
        _config: Option<RunnableConfig>,
    ) -> Result<lc_core::language_models::LogprobResult, Self::Error> {
        let url = format!("{}/chat/completions", self.config.base_url);
        let (mut messages, plan) = self.prepare_request_with(messages, false, true)?;
        if !plan.logprobs {
            return Err(OpenAIError::Config(format!(
                "model {} does not support logprobs",
                self.config.model
            )));
        }
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::OpenAi)
            .await
            .map_err(|e| OpenAIError::Api(e.to_string()))?;

        let mut body = self.build_request_body_with_plan(messages, false, plan);
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(top_logprobs);

        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options()?)
            .await
            .map_err(Self::map_http_error)?;

        let chat_response: OpenAIChatResponse =
            serde_json::from_str(&response.body).map_err(|e| OpenAIError::Parse(e.to_string()))?;
        let choice = chat_response
            .choices
            .first()
            .ok_or_else(|| OpenAIError::Api("No choices in response".to_string()))?;

        let token_logprobs: Vec<lc_core::language_models::TokenLogprob> = choice
            .logprobs
            .as_ref()
            .and_then(|l| l.content.as_ref())
            .map(|entries| {
                entries
                    .iter()
                    .map(|e| lc_core::language_models::TokenLogprob {
                        token: e.token.clone(),
                        logprob: e.logprob,
                        top_logprobs: e
                            .top_logprobs
                            .as_ref()
                            .map(|tops| {
                                tops.iter()
                                    .map(|t| lc_core::language_models::TokenAlternative {
                                        token: t.token.clone(),
                                        logprob: t.logprob,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Prefer the token stream (it is the source of the logprobs); fall
        // back to `message.content` when a gateway omits logprob entries.
        let joined: String = token_logprobs.iter().map(|t| t.token.as_str()).collect();
        let content = if joined.is_empty() {
            choice.message.content.clone().unwrap_or_default()
        } else {
            joined
        };

        Ok(lc_core::language_models::LogprobResult {
            content,
            model: chat_response.model.clone(),
            token_usage: chat_response.usage.as_ref().map(|u| TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
                ..TokenUsage::default()
            }),
            tool_calls: choice.message.tool_calls.clone(),
            token_logprobs,
        })
    }
}

impl OpenAIChat {
    pub(crate) async fn chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<LLMResult, OpenAIError> {
        let (messages, plan) = self.prepare_request(messages, false)?;
        self.chat_with_prepared(messages, plan).await
    }

    /// Sends a non-streaming request whose capability negotiation already ran.
    async fn chat_with_prepared(
        &self,
        messages: Vec<Message>,
        plan: RequestPlan,
    ) -> Result<LLMResult, OpenAIError> {
        let url = format!("{}/chat/completions", self.config.base_url);
        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::OpenAi)
            .await
            .map_err(|e| OpenAIError::Api(e.to_string()))?;
        let body = self.build_request_body_with_plan(messages, false, plan);

        // 0.25.0: unified HTTP layer. Retries follow the closed retriable
        // status set (408/429/500/502/503/504 — not 501/505), honor
        // Retry-After, and a non-idempotent POST retries only on provably
        // pre-dispatch (connect) failures unless explicitly opted in.
        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options()?)
            .await
            .map_err(Self::map_http_error)?;

        let chat_response: OpenAIChatResponse =
            serde_json::from_str(&response.body).map_err(|e| OpenAIError::Parse(e.to_string()))?;

        let choice = chat_response
            .choices
            .first()
            .ok_or_else(|| OpenAIError::Api("No choices in response".to_string()))?;
        let message = &choice.message;

        Ok(Self::llm_result_from_message(
            message,
            chat_response.model,
            chat_response.usage,
            choice.finish_reason.clone(),
        ))
    }

    /// Builds the `LLMResult` from a parsed response message (Q3).
    ///
    /// Thinking models (glm-5.2, DeepSeek-R1) may return an empty `content` with
    /// the actual reasoning in `reasoning_content`. `content` stays empty in that
    /// case — it is never filled from `reasoning_content` — and the reasoning only
    /// goes into `thinking_content`.
    fn llm_result_from_message(
        message: &OpenAIMessage,
        model: String,
        usage: Option<OpenAIUsage>,
        finish_reason: Option<String>,
    ) -> LLMResult {
        let content = message
            .content
            .clone()
            .filter(|c| !c.is_empty())
            .unwrap_or_default();

        let thinking_content = message.reasoning_content.clone().filter(|c| !c.is_empty());

        // T5 (v0.23.0): surface otherwise-silent reasoning/refusal fields so a reasoning
        // model's chain-of-thought spend is observable and a model *refusal* (OpenRouter
        // safety filter) is not mistaken for an empty completion.
        if let Some(r) = usage.as_ref().and_then(OpenAIUsage::reasoning_tokens) {
            log::info!(target: "lc_providers::openai::reasoning", "reasoning_tokens={r}");
        }
        if let Some(ref r) = message.refusal {
            log::warn!(
                target: "lc_providers::openai::refusal",
                "model refusal surfaced (content={}): {r}", content
            );
        }

        LLMResult {
            content,
            model,
            token_usage: usage.map(|u| TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
                ..TokenUsage::default()
            }),
            tool_calls: message.tool_calls.clone(),
            thinking_content,
            finish_reason,
        }
    }

    /// Internal streaming implementation without a cancellation token.
    ///
    /// Kept for in-crate callers/tests; the trait paths use
    /// [`Self::stream_chat_internal_with_cancel`] so a caller-supplied
    /// [`lc_core::runnables::CancellationToken`] aborts the read loop and drops
    /// the HTTP response (closing the connection).
    #[allow(dead_code)] // in-crate tests still call the no-token variant
    pub(crate) async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, OpenAIError>> + Send>>, OpenAIError>
    {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    pub(crate) async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, OpenAIError>> + Send>>, OpenAIError>
    {
        use super::sse::{SSEParser, SseByteFramer, StreamToolCallAccumulator};
        use std::sync::{Arc, Mutex};

        let url = format!("{}/chat/completions", self.config.base_url);
        let (messages, plan) = self.prepare_request(messages, true)?;

        // Streaming fallback: the caller asked for a stream the model cannot
        // produce, so return the complete answer as a single chunk.
        if !plan.stream {
            let result = self.chat_with_prepared(messages, plan).await?;
            let chunk = StreamChunk {
                text: result.content,
                thinking_content: result.thinking_content,
                token_usage: result.token_usage,
                tool_calls: result.tool_calls,
                finish_reason: result.finish_reason,
            };
            return Ok(Box::pin(futures_util::stream::once(
                async move { Ok(chunk) },
            )));
        }

        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::OpenAi)
            .await
            .map_err(|e| OpenAIError::Api(e.to_string()))?;
        let body = self.build_request_body_with_plan(messages, true, plan);

        // 0.25.0: unified SSE client. Retries cover stream establishment only
        // (and POST retries stay pre-dispatch-safe); once headers arrive the
        // stream runs without mid-flight reconnect.
        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&body), self.request_options()?)
            .await
            .map_err(Self::map_http_error)?;

        let parser = Arc::new(Mutex::new((SSEParser::new(), SseByteFramer::new())));

        let parser_clone = parser.clone();
        // M18: Use bounded channel to prevent OOM with slow consumers
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk, OpenAIError>>(64);

        tokio::spawn(async move {
            use futures_util::StreamExt;
            let mut byte_stream = byte_stream;
            // CORE-05: a cancellation token supplied by the caller aborts the
            // read loop; dropping `byte_stream` here drops the HTTP response,
            // which closes the connection instead of draining it in background.
            // 0.20.0 S3.2: accumulate streaming tool_calls deltas so the terminal
            // chunk carries complete tool calls (previously dropped, which made
            // tool-call steps fall back to non-streaming plan() in lc-agents).
            let mut tool_acc = StreamToolCallAccumulator::default();
            let mut tool_calls_emitted = false;
            // The provider reports why generation ended on a choice. Hold it so
            // the terminal chunk (usage / flushed tool calls) can carry it too.
            let mut finish_reason: Option<String> = None;
            // 0.22.0 audit fix (Medium): `[DONE]` must also exit the outer
            // byte-chunk loop, not just the inner event loop.
            let mut done = false;
            // A12: a clean stream must carry a terminal signal — either the SSE
            // `[DONE]` sentinel or a chunk whose choice has a non-null
            // `finish_reason`. If the connection closes first (proxy reset, server
            // crash, timeout), the streamed text is truncated and must be reported as
            // an error instead of silently returned as a complete answer. Accepting
            // `finish_reason` alone keeps OpenAI-compatible providers that close the
            // body right after the terminal chunk (no `[DONE]`) working.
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
                // H2 fix: propagate network errors to the consumer
                // Must be done OUTSIDE the mutex scope to avoid Send issue
                let chunk_bytes = match chunk_result {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        let _ = tx.send(Err(OpenAIError::Http(e.to_string()))).await;
                        return;
                    }
                };

                let mut overflow: Option<String> = None;
                let events = {
                    // 0.22.0 C1: frame at the byte layer; only complete events
                    // are decoded, so multi-byte characters split across TCP
                    // chunks never hit from_utf8_lossy mid-character.
                    let mut guard = parser_clone.lock().unwrap_or_else(|e| e.into_inner());
                    let mut out = Vec::new();
                    match guard.1.push(&chunk_bytes) {
                        Ok(texts) => {
                            for text in texts {
                                out.extend(guard.0.parse(&text));
                            }
                        }
                        // 0.26.0 M5: framer is bounded — a buffer-overflow is a
                        // malformed/runaway stream; fail the stream (never a
                        // silent OOM). Sent after the guard drops (Send).
                        Err(e) => overflow = Some(e.to_string()),
                    }
                    out
                };
                // parser_guard is dropped here, before any await
                if let Some(msg) = overflow {
                    let _ = tx.send(Err(OpenAIError::Http(msg))).await;
                    return;
                }

                for event in events {
                    if event.is_done() {
                        done = true;
                        saw_terminal = true;
                        break;
                    }
                    // Failed SSE chunks are no longer silently dropped: log an error,
                    // so a streaming reply truncated by one bad datum is not left unexplained.
                    match event.parse_openai_chunk() {
                        Ok(Some(chunk)) => {
                            if let Some(choice) = chunk.choices.first() {
                                if let Some(content) = &choice.delta.content {
                                    if tx.send(Ok(StreamChunk::new(content))).await.is_err() {
                                        return;
                                    }
                                }
                                // 0.25.0: forward reasoning/thinking deltas on
                                // their own channel instead of dropping them
                                // (DeepSeek-R1, GLM and compatible vendors).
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
                            // A12: a choice with `finish_reason` is a terminal marker —
                            // the model signalled the end of generation (`stop`,
                            // `tool_calls`, `length`, …). This is the fallback signal for
                            // OpenAI-compatible servers that omit `[DONE]`.
                            if let Some(reason) =
                                chunk.choices.iter().find_map(|c| c.finish_reason.clone())
                            {
                                finish_reason = Some(reason);
                                saw_terminal = true;
                            }
                            // OpenAI carries usage at the end of the stream (usually in the
                            // last chunk before `[DONE]`). Emit it as a standalone chunk: empty
                            // text, token_usage filled, so the consumer gets the whole call's
                            // token usage from the streaming path — and, 0.20.0 S3.2, the
                            // complete tool_calls accumulated so far, so tool-call steps
                            // stream natively.
                            //
                            // F-16: a usage-carrying chunk is also a terminal marker. Some
                            // compatible gateways (e.g. Ollama) emit a usage-only frame
                            // (`{"choices":[],"usage":{...}}`) and then close the body
                            // *without* sending `[DONE]` or a `finish_reason` (true OpenAI
                            // appends `[DONE]` after usage). Marking terminal here keeps the
                            // full answer from being misreported as `StreamInterrupted`.
                            if let Some(usage) = chunk.usage {
                                saw_terminal = true;
                                let token_usage = TokenUsage {
                                    prompt_tokens: usage.prompt_tokens,
                                    completion_tokens: usage.completion_tokens,
                                    total_tokens: usage.total_tokens,
                                    ..TokenUsage::default()
                                };
                                // T5 (v0.23.0): surface reasoning-token spend on the
                                // terminal usage chunk too, mirroring the non-stream path.
                                if let Some(r) = usage.reasoning_tokens() {
                                    log::info!(
                                        target: "lc_providers::openai::reasoning",
                                        "reasoning_tokens={r}"
                                    );
                                }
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
                            log::error!(
                                "Failed to parse streaming SSE chunk (skipping this token): {}",
                                e
                            );
                        }
                    }
                }
                if done {
                    break;
                }
            }
            // A12: the byte stream ended (server closed the connection) without any
            // terminal marker (`[DONE]` or `finish_reason`). The text/tool-calls sent
            // so far are a truncated prefix, not a complete answer — report that and
            // stop, rather than flushing partial tool calls and completing normally.
            if !saw_terminal {
                let _ = tx
                    .send(Err(OpenAIError::StreamInterrupted(
                        "connection closed before [DONE] or finish_reason".to_string(),
                    )))
                    .await;
                return;
            }
            // Some compatible providers end the stream without a usage chunk. If tool
            // calls were accumulated but never emitted, flush them as a dedicated
            // terminal chunk so the streaming path never loses them (0.20.0 S3.2).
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

    /// Aggregates a token stream into a single result payload (Q4).
    ///
    /// Returns `(content, thinking_content, token_usage, tool_calls,
    /// finish_reason)`. This is
    /// the piece that makes `config.streaming` observable: the non-streaming
    /// `chat()` path consumes the token stream through here. Terminal chunks
    /// (usage / accumulated tool calls) are merged in so the aggregate path
    /// loses nothing versus a direct non-streaming request.
    async fn aggregate_stream(
        mut stream: Pin<Box<dyn Stream<Item = Result<StreamChunk, OpenAIError>> + Send>>,
    ) -> Result<
        (
            String,
            Option<String>,
            Option<TokenUsage>,
            Option<Vec<lc_core::tools::ToolCall>>,
            Option<String>,
        ),
        OpenAIError,
    > {
        use futures_util::StreamExt;
        let mut content = String::new();
        let mut thinking = String::new();
        let mut token_usage = None;
        let mut tool_calls = None;
        let mut finish_reason = None;
        while let Some(item) = stream.next().await {
            let chunk = item?;
            content.push_str(&chunk.text);
            if let Some(reasoning) = chunk.thinking_content {
                thinking.push_str(&reasoning);
            }
            // Later terminal chunks win: usage arrives last, and the final
            // tool-call chunk is the fully accumulated one.
            if chunk.token_usage.is_some() {
                token_usage = chunk.token_usage;
            }
            if chunk.tool_calls.is_some() {
                tool_calls = chunk.tool_calls;
            }
            if chunk.finish_reason.is_some() {
                finish_reason = chunk.finish_reason;
            }
        }
        Ok((
            content,
            (!thinking.is_empty()).then_some(thinking),
            token_usage,
            tool_calls,
            finish_reason,
        ))
    }
}

/// OpenAI response structure
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAIChatResponse {
    id: String,
    object: String,
    created: i64,
    model: String,
    choices: Vec<OpenAIChoice>,
    usage: Option<OpenAIUsage>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAIChoice {
    index: i32,
    message: OpenAIMessage,
    finish_reason: Option<String>,
    /// Present only when the request asked for `logprobs`.
    #[serde(default)]
    logprobs: Option<OpenAILogprobs>,
}

/// OpenAI's per-choice logprob envelope.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAILogprobs {
    /// Per-token entries (may be absent for empty completions).
    #[serde(default)]
    content: Option<Vec<OpenAITokenLogprob>>,
}

/// One token's logprob plus optional top-k alternatives.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAITokenLogprob {
    token: String,
    logprob: f64,
    #[serde(default)]
    top_logprobs: Option<Vec<OpenAITopLogprob>>,
}

/// One alternative token in `top_logprobs`.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAITopLogprob {
    token: String,
    logprob: f64,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAIMessage {
    role: String,
    content: Option<String>,
    /// Reasoning chain-of-thought content from reasoning models (e.g. glm-5.2, DeepSeek-R1)
    reasoning_content: Option<String>,
    /// T5 (v0.23.0): OpenRouter / OpenAI can return `message.refusal` when the model
    /// declines to answer (safety filter). Previously silently dropped; now surfaced as
    /// a log so a refusal is not mistaken for an empty completion.
    #[serde(default)]
    refusal: Option<String>,
    tool_calls: Option<Vec<lc_core::tools::ToolCall>>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenAIUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    /// T5 (v0.23.0): reasoning-token accounting. Some reasoning providers (OpenAI's
    /// `completion_tokens_details.reasoning_tokens`) report it nested, others
    /// (DeepSeek/GLM) at the usage top level; both are captured. All fields are
    /// `#[serde(default)]` so providers that omit them keep deserializing.
    #[serde(default)]
    reasoning_tokens: Option<usize>,
    #[serde(default)]
    completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct CompletionTokensDetails {
    /// OpenAI-style `completion_tokens_details.reasoning_tokens`.
    #[serde(default)]
    reasoning_tokens: Option<usize>,
}

impl OpenAIUsage {
    /// T5 (v0.23.0): the reasoning-token count across nesting styles, if reported.
    fn reasoning_tokens(&self) -> Option<usize> {
        self.reasoning_tokens.or_else(|| {
            self.completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
        })
    }
}
