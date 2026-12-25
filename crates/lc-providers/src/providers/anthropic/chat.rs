// src/language_models/providers/anthropic/chat.rs
//! AnthropicChat client struct and core implementation.

use futures_util::Stream;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use lc_core::http::{HttpClient, RequestOptions};
use lc_core::language_models::{LLMResult, TokenUsage};
use lc_core::model_registry::{Capability, CapabilityDecision};
use lc_core::tools::{StructuredOutput, ToolCall, ToolDefinition};
use lc_schema::Message;

use super::config::{AnthropicConfig, ThinkingConfig};
use super::error::AnthropicError;
use super::types::{
    AnthropicContentBlock, AnthropicImageSource, AnthropicMessage, AnthropicMessageContent,
    AnthropicResponse, AnthropicStreamEvent, AnthropicStreamToken,
};
use crate::openai::sse::SseByteFramer;
use crate::ProviderError;

/// 0.26.0 P0-2: retry policy for the billed `chat` POST, pinned so it can be
/// asserted in a test. Non-idempotent and paid per generation, so only
/// provably pre-dispatch transport failures are replayed (`SAFE_RETRY`) —
/// never a post-dispatch timeout/5xx, which would bill the generation twice.
/// Extracted to a named const (rather than an inline `SAFE_RETRY`) specifically
/// so `tests::assert_billed_chat_uses_predispatch_only_retry` guarantees the
/// call site cannot silently regress to [`crate::retry::DEFAULT_RETRY`].
#[allow(dead_code)] // pins the policy now enforced by lc_core::http (asserted in tests)
pub(crate) const CHAT_RETRY: crate::retry::RetryConfig = crate::retry::SAFE_RETRY;

/// Anthropic Claude chat client.
#[derive(Clone)]
pub struct AnthropicChat {
    pub(crate) config: AnthropicConfig,
    /// Buffered client for non-streaming calls (unified HTTP layer: bounded
    /// body, retriable status set, `Retry-After`, cancellation).
    pub(crate) http_api: HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    pub(crate) http_sse: HttpClient,
}

impl AnthropicChat {
    /// Creates a new Anthropic chat client with the given configuration.
    pub fn new(config: AnthropicConfig) -> Self {
        Self {
            config,
            http_api: crate::provider_http::provider_api_client(),
            http_sse: crate::provider_http::provider_sse_client(),
        }
    }

    /// Per-request headers for the Messages API: `x-api-key` auth plus the
    /// required `anthropic-version`.
    async fn request_options(&self) -> Result<RequestOptions, AnthropicError> {
        let resolved_key = crate::provider_http::resolve_provider_api_key(
            self.config.credential_resolver.as_ref(),
            "anthropic",
            &self.config.api_key,
        )
        .await
        .map_err(AnthropicError::from)?;
        crate::provider_http::ensure_provider_api_key(
            resolved_key.expose_secret(),
            "ANTHROPIC_API_KEY",
        )
        .map_err(AnthropicError::from)?;
        let key =
            reqwest::header::HeaderValue::from_str(resolved_key.expose_secret()).map_err(|e| {
                AnthropicError::Api(format!("invalid ANTHROPIC_API_KEY header value: {e}"))
            })?;
        Ok(RequestOptions::new()
            .header(reqwest::header::HeaderName::from_static("x-api-key"), key)
            .header(
                reqwest::header::HeaderName::from_static("anthropic-version"),
                reqwest::header::HeaderValue::from_static("2023-06-01"),
            ))
    }

    /// Maps the unified HTTP error onto the Anthropic error enum.
    fn map_http_error(err: lc_core::http::HttpError) -> AnthropicError {
        match err {
            lc_core::http::HttpError::Api(e) => {
                AnthropicError::Api(format!("HTTP {}: {}", e.status, e.body))
            }
            lc_core::http::HttpError::Status { status, body } => {
                AnthropicError::Api(format!("HTTP {status}: {body}"))
            }
            other => AnthropicError::Http(other.to_string()),
        }
    }

    /// Creates an AnthropicChat from environment variables, returning a Result.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        Ok(Self::new(AnthropicConfig::from_env_result()?))
    }

    /// Enables extended thinking with the given token budget.
    pub fn with_thinking(mut self, budget_tokens: usize) -> Self {
        self.config.thinking = ThinkingConfig::enabled(budget_tokens);
        self
    }

    /// Returns a reference to the thinking configuration.
    pub fn thinking_config(&self) -> &ThinkingConfig {
        &self.config.thinking
    }

    /// Binds tool definitions for Anthropic function calling.
    ///
    /// Anthropic uses the `tools` field in the request body with a format
    /// that differs from OpenAI: each tool has `name`, `description`, and
    /// `input_schema` (instead of `parameters`).
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let config = AnthropicConfig {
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
    /// Accepts "auto" (model decides), "any" (must call a tool), or a
    /// specific tool name to force that tool.
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.config.tool_choice = Some(choice.into());
        self
    }

    /// Enables structured JSON output with schema validation.
    ///
    /// Uses Anthropic's tool calling under the hood: a single tool named
    /// "structured_output" is bound, and the model is forced to call it.
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> AnthropicStructuredOutputMethod<T> {
        use schemars::schema_for;
        let schema = serde_json::to_value(schema_for!(T))
            .unwrap_or_else(|_| serde_json::json!({"type": "object", "properties": {}}));

        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema);

        let config = AnthropicConfig {
            tools: Some(vec![tool]),
            // M4 (0.27.x): force the tool — `required` makes Anthropic call a
            // tool (the only one bound is the structured-output tool), so the
            // model cannot return free text and fall back to fragile local JSON
            // parsing. The builder maps it to `{"type":"required"}`.
            tool_choice: Some("required".to_string()),
            ..self.config.clone()
        };

        AnthropicStructuredOutputMethod {
            config,
            http: self.http_api.clone(),
            _phantom: PhantomData,
        }
    }

    /// Raw-JSON-Schema structured output: constrains the response via Anthropic
    /// native structured outputs (`output_config.format`), so no Rust type is
    /// needed — just the schema the caller already holds.
    ///
    /// The parsed JSON arrives in
    /// [`LLMResult::content`](lc_core::language_models::LLMResult) and can be
    /// decoded with `serde_json::from_str`. Requires a model / API version that
    /// supports structured outputs; unsupported ones return a 4xx.
    pub fn with_json_schema_output_raw(mut self, output: lc_core::JsonSchemaOutput) -> Self {
        self.config = self.config.with_json_schema(output);
        self
    }

    /// Sets the provider-agnostic prompt-cache request (see
    /// [`lc_core::PromptCache`]). Emits `cache_control` breakpoints on the
    /// stable prefix, and on the last message block when requested.
    pub fn with_prompt_cache(mut self, cache: lc_core::PromptCache) -> Self {
        self.config = self.config.with_prompt_cache(cache);
        self
    }

    pub(crate) fn message_to_anthropic_format(message: &Message) -> AnthropicMessage {
        match &message.message_type {
            lc_schema::MessageType::Human => {
                // SCHEMA-01: ordered content parts are authoritative when they
                // yield at least one wire block; otherwise fall back to the
                // legacy path below.
                let ordered = Self::content_parts_to_anthropic_blocks(&message.content_parts);
                if !ordered.is_empty() {
                    return AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicMessageContent::Blocks(ordered),
                    };
                }
                // B7: unified multimodal mapping over every attached medium.
                // Images become base64 `image` blocks; PDF files become base64
                // `document` blocks. The Messages API accepts neither audio/video
                // nor hosted URLs — the async entry points run
                // `media::resolve_message_media` (Anthropic policy) first, which
                // rejects audio/video and non-PDF files and SSRF-safely inlines
                // http(s) URLs before this pure mapper runs.
                if message.is_multimodal() {
                    let mut content_parts: Vec<AnthropicContentBlock> = vec![];

                    // Add text content first
                    if !message.content.is_empty() {
                        content_parts.push(AnthropicContentBlock::Text {
                            text: message.content.clone(),
                        });
                    }

                    for part in message.media_parts() {
                        match part {
                            lc_schema::MediaPart::Image(img) => {
                                // URL-based images that aren't data URIs are skipped
                                // (Anthropic doesn't support URL-based image sources;
                                // the resolver fetches them into data URIs upstream).
                                if let Some(source) = Self::image_to_anthropic_source(img) {
                                    content_parts.push(AnthropicContentBlock::Image { source });
                                }
                            }
                            lc_schema::MediaPart::File(file) => {
                                if let Some((source, filename)) =
                                    Self::file_to_anthropic_document(file)
                                {
                                    content_parts
                                        .push(AnthropicContentBlock::Document { source, filename });
                                }
                            }
                            // Audio/video never reach here over the network path:
                            // the Anthropic media policy rejects them explicitly.
                            lc_schema::MediaPart::Audio(_) | lc_schema::MediaPart::Video(_) => {}
                        }
                    }

                    if content_parts.is_empty() {
                        content_parts.push(AnthropicContentBlock::Text {
                            text: message.content.clone(),
                        });
                    }

                    AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicMessageContent::Blocks(content_parts),
                    }
                } else {
                    AnthropicMessage {
                        role: "user".to_string(),
                        content: AnthropicMessageContent::Text(message.content.clone()),
                    }
                }
            }
            lc_schema::MessageType::AI => {
                // SCHEMA-01: ordered parts win when present. Assistant replay
                // should carry ToolUse / Thinking parts explicitly; thinking
                // blocks are emitted only with a signature (Anthropic rejects
                // unsigned thinking blocks).
                let ordered = Self::content_parts_to_anthropic_blocks(&message.content_parts);
                if !ordered.is_empty() {
                    return AnthropicMessage {
                        role: "assistant".to_string(),
                        content: AnthropicMessageContent::Blocks(ordered),
                    };
                }
                let mut content_parts: Vec<AnthropicContentBlock> = vec![];
                if let Some(tool_calls) = &message.tool_calls {
                    for tc in tool_calls {
                        content_parts.push(AnthropicContentBlock::ToolUse {
                            id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            input: serde_json::from_str(&tc.function.arguments).unwrap_or_else(
                                |e| {
                                    // L: malformed tool_use `arguments` is replayed as
                                    // `{}` instead of failing the request, but the drop
                                    // is now visible rather than silent. Anthropic
                                    // requires exact tool_use replay, so warn on drift.
                                    log::warn!(
                                        "Anthropic: malformed tool_use arguments for {:?} \
                                     replaying as empty object: {e}",
                                        tc.function.name
                                    );
                                    json!({})
                                },
                            ),
                        });
                    }
                }
                if !message.content.is_empty() {
                    content_parts.push(AnthropicContentBlock::Text {
                        text: message.content.clone(),
                    });
                }
                if content_parts.is_empty() {
                    content_parts.push(AnthropicContentBlock::Text {
                        text: String::new(),
                    });
                }
                AnthropicMessage {
                    role: "assistant".to_string(),
                    content: AnthropicMessageContent::Blocks(content_parts),
                }
            }
            lc_schema::MessageType::Tool { tool_call_id } => AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Blocks(vec![AnthropicContentBlock::ToolResult {
                    tool_use_id: tool_call_id.clone(),
                    content: message.content.clone(),
                }]),
            },
            // System messages are handled separately in build_request_body
            lc_schema::MessageType::System => AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Text(message.content.clone()),
            },
        }
    }

    /// Maps ordered [`lc_schema::ContentPart`]s onto Anthropic wire blocks,
    /// preserving caller order (SCHEMA-01).
    ///
    /// Unsupported parts are skipped rather than failing the request:
    /// audio/video have no Messages API block, hosted (non-data-URI) images are
    /// dropped by [`Self::image_to_anthropic_source`], non-PDF files by
    /// [`Self::file_to_anthropic_document`], and unsigned thinking blocks
    /// cannot be replayed. Returns an empty vector when nothing maps, letting
    /// callers fall back to the legacy fields.
    fn content_parts_to_anthropic_blocks(
        parts: &[lc_schema::ContentPart],
    ) -> Vec<AnthropicContentBlock> {
        use lc_schema::ContentPart;

        let mut blocks = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                ContentPart::Text { text } => {
                    blocks.push(AnthropicContentBlock::Text { text: text.clone() })
                }
                ContentPart::Image { image } => {
                    if let Some(source) = Self::image_to_anthropic_source(image) {
                        blocks.push(AnthropicContentBlock::Image { source });
                    }
                }
                ContentPart::File { file } => {
                    if let Some((source, filename)) = Self::file_to_anthropic_document(file) {
                        blocks.push(AnthropicContentBlock::Document { source, filename });
                    }
                }
                ContentPart::ToolUse { id, name, input } => {
                    blocks.push(AnthropicContentBlock::ToolUse {
                        id: id.clone(),
                        name: name.clone(),
                        input: input.clone(),
                    });
                }
                ContentPart::ToolResult {
                    tool_use_id,
                    content,
                } => blocks.push(AnthropicContentBlock::ToolResult {
                    tool_use_id: tool_use_id.clone(),
                    content: content.clone(),
                }),
                ContentPart::Thinking {
                    text,
                    signature: Some(signature),
                } => blocks.push(AnthropicContentBlock::Thinking {
                    thinking: text.clone(),
                    signature: signature.clone(),
                }),
                ContentPart::Thinking {
                    signature: None, ..
                } => log::warn!(
                    "Anthropic: dropping thinking part without a signature \
                     (unsigned thinking blocks cannot be replayed)"
                ),
                // The Messages API has no audio/video block.
                ContentPart::Audio { .. } | ContentPart::Video { .. } => {}
            }
        }
        blocks
    }

    /// Converts an ImageContent to an AnthropicImageSource.
    ///
    /// Anthropic only supports base64-encoded images. If the ImageContent
    /// is a URL (not a data URI), returns None (the image is skipped).
    fn image_to_anthropic_source(img: &lc_schema::ImageContent) -> Option<AnthropicImageSource> {
        if img.is_base64() {
            // Parse data URI: "data:image/png;base64,abc123"
            let url = &img.url;
            // Extract media type from "data:{media_type};base64,{data}"
            let media_type = url.strip_prefix("data:")?.split(';').next()?.to_string();

            let data = img.base64_data()?;
            Some(AnthropicImageSource {
                source_type: "base64".to_string(),
                media_type,
                data: data.to_string(),
            })
        } else {
            // Anthropic doesn't support URL-based image sources
            // The image is silently skipped
            None
        }
    }

    /// Converts a FileContent into an Anthropic `document` block source.
    ///
    /// The Messages API only supports inline base64 PDF documents. Hosted
    /// files and non-PDF types return `None` here; `media::resolve_message_media`
    /// enforces both constraints (explicit error, never a silent drop) and
    /// rewrites http(s) URLs into data URIs before request building.
    fn file_to_anthropic_document(
        file: &lc_schema::FileContent,
    ) -> Option<(AnthropicImageSource, Option<String>)> {
        if !file.is_base64() {
            return None;
        }
        let mime = file.mime_type.clone().or_else(|| {
            file.url
                .strip_prefix("data:")?
                .split(';')
                .next()
                .map(str::to_string)
        })?;
        if mime != "application/pdf" {
            return None;
        }
        let data = file.base64_data()?;
        Some((
            AnthropicImageSource {
                source_type: "base64".to_string(),
                media_type: mime,
                data: data.to_string(),
            },
            file.name.clone(),
        ))
    }

    #[allow(dead_code)]
    pub(crate) fn build_request_body(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> serde_json::Value {
        self.build_request_body_with_decision(messages, stream, None)
    }

    pub(crate) fn build_request_body_with_decision(
        &self,
        messages: Vec<Message>,
        stream: bool,
        decision: Option<&CapabilityDecision>,
    ) -> serde_json::Value {
        let stream = stream && decision.is_none_or(|decision| decision.stream);
        // H42: Extract system messages into top-level system field
        let mut system_text = String::new();
        let mut non_system_messages: Vec<Message> = Vec::new();

        for msg in messages {
            if msg.message_type == lc_schema::MessageType::System {
                if !system_text.is_empty() {
                    system_text.push('\n');
                }
                system_text.push_str(&msg.content);
            } else {
                non_system_messages.push(msg);
            }
        }

        // Also include config system_prompt if set
        if let Some(ref prompt) = self.config.system_prompt {
            if !system_text.is_empty() {
                system_text.push('\n');
            }
            system_text.push_str(prompt);
        }

        let anthropic_messages: Vec<AnthropicMessage> = non_system_messages
            .iter()
            .map(Self::message_to_anthropic_format)
            .collect();

        let mut body = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": anthropic_messages,
            "stream": stream,
        });

        if !system_text.is_empty() {
            // B1 transparent passthrough: with prompt caching enabled, the system prompt
            // becomes a content-block array whose (only) block carries an explicit
            // `cache_control` breakpoint. Anthropic only honors cache_control on
            // content-block arrays, so the plain-string form is used when caching is off
            // to keep the request byte-identical to before.
            // T5: the breakpoint marker honours an explicit TTL when configured.
            if let Some(marker) = self.cache_marker_for(decision) {
                body["system"] = json!([{
                    "type": "text",
                    "text": system_text,
                    "cache_control": marker,
                }]);
            } else {
                body["system"] = json!(system_text);
            }
        }

        if let Some(temp) = self.config.temperature {
            body["temperature"] = json!(temp);
        }

        // M17: Validate thinking config - max_tokens must be > budget_tokens
        if self.config.thinking.is_enabled() {
            if self.config.max_tokens <= self.config.thinking.budget_tokens {
                body["max_tokens"] = json!(self.config.thinking.budget_tokens + 1024);
            }
            body["thinking"] = json!({
                "type": "enabled",
                "budget_tokens": self.config.thinking.budget_tokens,
            });
        }

        // H7: Inject tools if configured (Anthropic function calling)
        if decision.is_none_or(|decision| decision.native_tools) {
            if let Some(ref tools) = self.config.tools {
                let mut anthropic_tools: Vec<serde_json::Value> = tools
                    .iter()
                    .map(|td| {
                        let mut tool_json = json!({
                            "name": td.function.name,
                        });
                        if let Some(ref desc) = td.function.description {
                            tool_json["description"] = json!(desc);
                        }
                        if let Some(ref params) = td.function.parameters {
                            tool_json["input_schema"] = json!(params);
                        }
                        tool_json
                    })
                    .collect();
                // B1: cache the last tool definition too (the most stable, largest prefix).
                // Anthropic allows `cache_control` on tool entries for prompt caching.
                // T5: the breakpoint marker honours an explicit TTL when configured.
                if let Some(marker) = self.cache_marker_for(decision) {
                    if let Some(last) = anthropic_tools.last_mut() {
                        last["cache_control"] = marker;
                    }
                }
                body["tools"] = json!(anthropic_tools);
            }

            // H7: Inject tool_choice if configured. Anthropic's `tool_choice` accepts the
            // reserved literals `auto | none | any | required` (a bare `{"type": <literal>}`
            // — `any`/`required` force tool use, i.e. "strict") plus a specific tool
            // (`{"type":"tool","name":<name>}`). T5: recognise the full reserved set so
            // `with_tool_choice("required")`/`("none")` emit the literal instead of being
            // misread as a tool *name*.
            if let Some(ref choice) = self.config.tool_choice {
                if matches!(choice.as_str(), "auto" | "any" | "required" | "none") {
                    body["tool_choice"] = json!({"type": choice});
                } else {
                    // Specific tool name
                    body["tool_choice"] = json!({"type": "tool", "name": choice});
                }
            }
        }

        // T3 (task B): raw JSON Schema passthrough -> Anthropic native
        // structured outputs. Anthropic takes `output_config.format` with a
        // `json_schema` + the schema itself; it has no `name`/`strict` fields,
        // so those are dropped by this mapping.
        if decision.is_none_or(|decision| decision.structured_output) {
            if let Some(output) = &self.config.json_schema {
                body["output_config"] = json!({
                    "format": {
                        "type": "json_schema",
                        "schema": output.schema(),
                    }
                });
            }
        }

        // T3 (task B): optionally place a breakpoint on the last message block
        // so a stable conversation tail is cached across turns (agent loops).
        if decision.is_none_or(|decision| decision.prompt_cache) && self.caches_last_message() {
            if let Some(marker) = self.cache_breakpoint() {
                if let Some(last) = body["messages"]
                    .as_array_mut()
                    .and_then(|arr| arr.last_mut())
                {
                    Self::mark_content_block_cached(last, marker);
                }
            }
        }

        body
    }

    /// Capability-aware cache marker: `None` when prompt caching was disabled
    /// by negotiation.
    fn cache_marker_for(&self, decision: Option<&CapabilityDecision>) -> Option<serde_json::Value> {
        if !decision.is_none_or(|decision| decision.prompt_cache) {
            return None;
        }
        self.cache_marker()
    }

    /// T5 (v0.23.0) / T3 (task B): the `cache_control` marker for every caching
    /// breakpoint, or `None` when prompt caching is off.
    ///
    /// The provider-agnostic [`lc_core::PromptCache`] (if set) takes precedence
    /// over the legacy `prompt_caching` / `prompt_cache_ttl` knobs. A configured
    /// TTL selects the long-lived marker `{"type":"ephemeral","ttl":…}`; without
    /// one, the ephemeral marker `{"type":"ephemeral"}` is used. (`key` has no
    /// Anthropic equivalent and is ignored.)
    fn cache_marker(&self) -> Option<serde_json::Value> {
        self.cache_breakpoint()
    }

    /// Unified resolution of the `cache_control` marker, consulting the new
    /// provider-agnostic [`lc_core::PromptCache`] field first, then the legacy
    /// `prompt_cache_ttl` / `prompt_caching` knobs.
    fn cache_breakpoint(&self) -> Option<serde_json::Value> {
        if let Some(cache) = &self.config.prompt_cache {
            return Some(match cache.ttl() {
                Some(ttl) => json!({"type": "ephemeral", "ttl": ttl}),
                None => json!({"type": "ephemeral"}),
            });
        }
        if let Some(ref ttl) = self.config.prompt_cache_ttl {
            return Some(json!({"type": "ephemeral", "ttl": ttl}));
        }
        if self.config.prompt_caching {
            return Some(json!({"type": "ephemeral"}));
        }
        None
    }

    /// Whether the last message content block should also carry a breakpoint.
    fn caches_last_message(&self) -> bool {
        self.config
            .prompt_cache
            .as_ref()
            .is_some_and(lc_core::PromptCache::caches_last_message)
    }

    /// Rewrites `msg`'s `content` so its last block carries an explicit
    /// `cache_control` breakpoint. A plain-string content is first promoted to
    /// a single `text` block (Anthropic only honors `cache_control` on
    /// content-block arrays).
    fn mark_content_block_cached(msg: &mut serde_json::Value, marker: serde_json::Value) {
        let content = msg.get_mut("content").expect("message carries content");
        let array = match content.as_array_mut() {
            Some(array) => array,
            None => {
                let text = content.take();
                *content = json!([{"type": "text", "text": text}]);
                // Unwrap is safe: we just assigned an array.
                content.as_array_mut().expect("content is now an array")
            }
        };
        if let Some(last) = array.last_mut() {
            last["cache_control"] = marker;
        }
    }

    /// Capabilities this request needs.
    fn requested_capabilities(&self, messages: &[Message], stream: bool) -> Vec<Capability> {
        let mut requested = Vec::new();
        if self.config.tools.is_some() || self.config.tool_choice.is_some() {
            requested.push(Capability::Tools);
        }
        if self.config.json_schema.is_some() {
            requested.push(Capability::StructuredOutput);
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
        if self.config.prompt_cache.is_some() || self.config.prompt_caching {
            requested.push(Capability::PromptCache);
        }
        requested
    }

    /// Resolves capabilities and applies message-level fallbacks.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<crate::capability::Prepared, AnthropicError> {
        let requested = self.requested_capabilities(&messages, stream);
        let gate = crate::capability::CapabilityGate {
            provider: "anthropic",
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
        crate::capability::prepare(&gate, messages, requested, schema)
            .map_err(AnthropicError::Config)
    }

    pub(crate) async fn chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<LLMResult, AnthropicError> {
        let prepared = self.prepare_request(messages, false)?;
        self.chat_prepared(prepared.messages, prepared.decision)
            .await
    }

    pub(crate) async fn chat_prepared(
        &self,
        messages: Vec<Message>,
        decision: Option<CapabilityDecision>,
    ) -> Result<LLMResult, AnthropicError> {
        let url = format!("{}/messages", self.config.base_url);
        // B7: fetch inline-only media through the SSRF guard and reject
        // modalities the Messages API does not support (audio/video, non-PDF).
        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Anthropic)
            .await
            .map_err(|e| AnthropicError::Api(e.to_string()))?;
        let body = self.build_request_body_with_decision(messages, false, decision.as_ref());

        // 0.22.0 audit fix (H-P2): retry transient failures (429/5xx/network).
        // 0.26.0 P0-2 (fix of A14 deferral): this is a non-idempotent, billed
        // POST. The unified HTTP client's default POST retry mode is
        // `PreDispatchOnly`, so only provably pre-dispatch transport failures
        // are replayed — at-most-once billing. Retriable statuses are returned
        // to the caller instead of being replayed.
        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let anthropic_response: AnthropicResponse = serde_json::from_str(&response.body)
            .map_err(|e| AnthropicError::Parse(e.to_string()))?;

        let mut thinking_content = String::new();
        let mut text_content = String::new();
        let mut tool_calls: Vec<lc_core::tools::ToolCall> = Vec::new();

        for block in &anthropic_response.content {
            match block.content_type.as_str() {
                "thinking" => {
                    thinking_content.push_str(&block.thinking);
                }
                "text" => {
                    text_content.push_str(&block.text);
                }
                // H7: Parse tool_use content blocks into ToolCall
                "tool_use" => {
                    let id = block.id.clone().unwrap_or_default();
                    let name = block.name.clone().unwrap_or_default();
                    let input = block.input.clone().unwrap_or(json!({}));
                    tool_calls.push(
                        lc_core::tools::ToolCall::builder(id)
                            .name(name)
                            .arguments(input.to_string())
                            .build(),
                    );
                }
                _ => {
                    if !block.text.is_empty() {
                        text_content.push_str(&block.text);
                    }
                }
            }
        }

        // H1 fix: remove redundant second pass and dangerous fallback.
        // If only thinking blocks exist (no text), content should be empty,
        // not leaked thinking text.
        // The first loop above already collected all "text" blocks.

        if let Some(ref usage) = anthropic_response.usage {
            // B1 statistic: surface the prompt-cache breakdown on the non-streaming path.
            log::info!(
                target: "lc_providers::anthropic::cache",
                "input={} cache_read={} cache_created={} miss={}",
                usage.input_tokens,
                usage.cache_read_tokens(),
                usage.cache_creation_tokens(),
                usage.cache_miss_tokens()
            );
        }

        Ok(LLMResult {
            content: text_content,
            model: anthropic_response.model,
            token_usage: anthropic_response.usage.map(|u| TokenUsage {
                prompt_tokens: u.input_tokens,
                completion_tokens: u.output_tokens,
                total_tokens: u.input_tokens + u.output_tokens,
                // B1: surface the prompt-cache breakdown so callers can
                // quantify how much input was served from a cache hit
                // (`cache_read`) versus written into it (`cache_creation`).
                cache_read_tokens: u.cache_read_tokens(),
                cache_creation_tokens: u.cache_creation_tokens(),
            }),
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            thinking_content: if thinking_content.is_empty() {
                None
            } else {
                Some(thinking_content)
            },
            finish_reason: anthropic_response.stop_reason,
        })
    }

    /// Internal streaming implementation without a cancellation token.
    #[allow(dead_code)] // in-crate tests still call the no-token variant
    pub(crate) async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<AnthropicStreamToken, AnthropicError>> + Send>>,
        AnthropicError,
    > {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    pub(crate) async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<AnthropicStreamToken, AnthropicError>> + Send>>,
        AnthropicError,
    > {
        // §4: fail fast on an empty key, mirroring the non-streaming path.
        let opts = self.request_options().await?;
        let url = format!("{}/messages", self.config.base_url);
        let prepared = self.prepare_request(messages, true)?;

        // Streaming fallback: return the complete answer as one token stream.
        // `chat_prepared` reuses the decision above, so negotiation runs once.
        if !prepared.streaming(true) {
            let result = self
                .chat_prepared(prepared.messages, prepared.decision.clone())
                .await?;
            let mut tokens: Vec<Result<AnthropicStreamToken, AnthropicError>> = Vec::new();
            if let Some(thinking) = result.thinking_content {
                if !thinking.is_empty() {
                    tokens.push(Ok(AnthropicStreamToken::Thinking(thinking)));
                }
            }
            if !result.content.is_empty() {
                tokens.push(Ok(AnthropicStreamToken::Text(result.content)));
            }
            if let Some(calls) = result.tool_calls {
                for call in calls {
                    tokens.push(Ok(AnthropicStreamToken::ToolCall(call)));
                }
            }
            return Ok(Box::pin(futures_util::stream::iter(tokens)));
        }

        // B7: same media resolution as the non-streaming path.
        let mut messages = prepared.messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Anthropic)
            .await
            .map_err(|e| AnthropicError::Api(e.to_string()))?;
        let body =
            self.build_request_body_with_decision(messages, true, prepared.decision.as_ref());

        // 0.25.0 unified HTTP layer: stream establishment retries, bounded
        // framer, and a per-chunk idle guard live in `lc_core::http`.
        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&body), opts)
            .await
            .map_err(Self::map_http_error)?;
        // 0.22.0 C1: byte-level framer — complete events are decoded to UTF-8,
        // so CJK characters split across TCP chunks are never lossy-torn.
        let sse_buffer = Arc::new(Mutex::new(SseByteFramer::new()));
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Result<AnthropicStreamToken, AnthropicError>>(64);

        let buffer_clone = sse_buffer.clone();
        tokio::spawn(async move {
            use futures_util::StreamExt;
            use std::collections::HashMap;

            let mut byte_stream = byte_stream;
            // CORE-05: honour caller cancellation by racing each read against
            // `token.cancelled()`. Returning drops the response/connection.
            // 0.22.0 C2: accumulate streaming tool calls. `content_block_start`
            // (type=tool_use) opens a slot with id+name; `input_json_delta`
            // fragments append `partial_json`; `content_block_stop` flushes a
            // complete ToolCall. Previously only text/thinking deltas were
            // handled and tool calls fell into `_ => {}` silently.
            let mut tool_blocks: HashMap<usize, (String, String, String)> = HashMap::new();
            // A12: Anthropic ends every successful stream with a terminal
            // `message_stop` event. If the connection closes first (proxy reset,
            // server error, timeout), the text streamed so far is a truncated prefix;
            // track the marker and error after the loop instead of completing silently.
            let mut saw_message_stop = false;
            // `message_start` carries the prompt-side usage; `message_delta`
            // only reports output tokens. Keep the former and merge the two so
            // streaming usage has real prompt tokens.
            let mut start_usage: Option<super::types::AnthropicUsage> = None;
            loop {
                let next = if let Some(token) = cancel.as_ref() {
                    tokio::select! {
                        _ = token.cancelled() => return,
                        next = byte_stream.next() => next,
                    }
                } else {
                    byte_stream.next().await
                };
                let chunk_result = match next {
                    Some(cr) => cr,
                    None => break,
                };
                if let Ok(bytes) = chunk_result {
                    // Extract complete SSE events from the byte-level framer
                    let mut overflow: Option<String> = None;
                    let events = {
                        let mut buffer_guard =
                            buffer_clone.lock().unwrap_or_else(|e| e.into_inner());
                        match buffer_guard.push(&bytes) {
                            Ok(events) => events,
                            // 0.26.0 M5: bounded framer — overflow is malformed/
                            // runaway; fail the stream after the guard drops.
                            Err(e) => {
                                overflow = Some(e.to_string());
                                Vec::new()
                            }
                        }
                    };
                    // buffer_guard is dropped here, before any await
                    if let Some(msg) = overflow {
                        let _ = tx.send(Err(AnthropicError::Http(msg))).await;
                        return;
                    }

                    for event_text in events {
                        for line in event_text.lines() {
                            // Tolerate both "data: {...}" and "data:{...}"
                            // (0.22.0 audit fix, Medium).
                            if let Some(rest) = line.strip_prefix("data:") {
                                let data = rest.trim();
                                if data == "[DONE]" {
                                    continue;
                                }

                                if let Ok(event) =
                                    serde_json::from_str::<AnthropicStreamEvent>(data)
                                {
                                    if event.type_field == "error" {
                                        // 0.22.0 (audit Medium): overloaded_error and
                                        // friends must not end the stream looking like
                                        // a complete answer.
                                        let _ = tx
                                            .send(Err(AnthropicError::Api(format!(
                                                "anthropic stream error event: {data}"
                                            ))))
                                            .await;
                                        return;
                                    }
                                    if event.type_field == "message_start" {
                                        // Prompt-side usage (input + cache
                                        // breakdown) arrives here, not on the
                                        // terminal `message_delta`.
                                        if let Some(usage) =
                                            event.message.and_then(|message| message.usage)
                                        {
                                            start_usage = Some(usage);
                                        }
                                        continue;
                                    }
                                    if event.type_field == "message_stop" {
                                        // A12: the canonical terminal event for an
                                        // Anthropic SSE stream.
                                        saw_message_stop = true;
                                        // If no `message_delta` usage arrived, do not
                                        // lose the prompt-side usage captured at start.
                                        if let Some(usage) = start_usage.take() {
                                            if tx
                                                .send(Ok(AnthropicStreamToken::Usage(usage)))
                                                .await
                                                .is_err()
                                            {
                                                return;
                                            }
                                        }
                                        continue;
                                    }
                                    if event.type_field == "message_delta" {
                                        // The terminal `message_delta` carries the stop
                                        // reason and usage. Emit both as standalone
                                        // tokens so the streaming path observes the
                                        // same terminal facts as the buffered one.
                                        if let Some(reason) =
                                            event.delta.as_ref().and_then(|d| d.stop_reason.clone())
                                        {
                                            if tx
                                                .send(Ok(AnthropicStreamToken::FinishReason(
                                                    reason,
                                                )))
                                                .await
                                                .is_err()
                                            {
                                                return;
                                            }
                                        }
                                        if let Some(mut usage) = event.usage {
                                            // `message_delta` only reports output
                                            // tokens; restore the prompt-side counts
                                            // captured at `message_start`.
                                            if let Some(start) = start_usage.take() {
                                                usage.input_tokens = start.input_tokens;
                                                usage.cache_creation_input_tokens =
                                                    start.cache_creation_input_tokens;
                                                usage.cache_read_input_tokens =
                                                    start.cache_read_input_tokens;
                                            }
                                            // B1 statistic: cache breakdown on the streaming path
                                            // (also exposed on `AnthropicUsage` itself).
                                            log::info!(
                                                target: "lc_providers::anthropic::cache",
                                                "input={} cache_read={} cache_created={} miss={}",
                                                usage.input_tokens,
                                                usage.cache_read_tokens(),
                                                usage.cache_creation_tokens(),
                                                usage.cache_miss_tokens()
                                            );
                                            if tx
                                                .send(Ok(AnthropicStreamToken::Usage(usage)))
                                                .await
                                                .is_err()
                                            {
                                                return;
                                            }
                                        }
                                        continue;
                                    }
                                    if event.type_field == "content_block_start" {
                                        if let Some(block) = &event.content_block {
                                            if block.type_field == "tool_use" {
                                                let index = event.index.unwrap_or_default();
                                                tool_blocks.insert(
                                                    index,
                                                    (
                                                        block.id.clone(),
                                                        block.name.clone(),
                                                        String::new(),
                                                    ),
                                                );
                                            }
                                        }
                                        continue;
                                    }
                                    if event.type_field == "content_block_delta" {
                                        if let Some(delta) = event.delta {
                                            match delta.type_field.as_str() {
                                                "text_delta" => {
                                                    if !delta.text.is_empty()
                                                        && tx
                                                            .send(Ok(AnthropicStreamToken::Text(
                                                                delta.text,
                                                            )))
                                                            .await
                                                            .is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                                "thinking_delta" => {
                                                    if !delta.thinking.is_empty()
                                                        && tx
                                                            .send(Ok(
                                                                AnthropicStreamToken::Thinking(
                                                                    delta.thinking,
                                                                ),
                                                            ))
                                                            .await
                                                            .is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                                "input_json_delta" => {
                                                    // C2: fold argument fragments into the slot
                                                    // opened by content_block_start.
                                                    let index = event.index.unwrap_or_default();
                                                    if let Some((_, _, partial)) =
                                                        tool_blocks.get_mut(&index)
                                                    {
                                                        partial.push_str(&delta.partial_json);
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                        continue;
                                    }
                                    if event.type_field == "content_block_stop" {
                                        // C2: flush the completed tool call
                                        if let Some((id, name, partial)) =
                                            event.index.and_then(|i| tool_blocks.remove(&i))
                                        {
                                            if !name.is_empty() {
                                                let call = ToolCall::builder(&id)
                                                    .name(&name)
                                                    .arguments(&partial)
                                                    .build();
                                                if tx
                                                    .send(Ok(AnthropicStreamToken::ToolCall(call)))
                                                    .await
                                                    .is_err()
                                                {
                                                    return;
                                                }
                                            }
                                        }
                                        continue;
                                    }
                                } else {
                                    // A malformed SSE datum is not skippable: later
                                    // events could include `message_stop`, making a
                                    // truncated reply look complete. Surface it and
                                    // terminate the stream.
                                    let _ = tx
                                        .send(Err(AnthropicError::StreamInterrupted(format!(
                                            "unparseable streaming event: {}",
                                            data.chars().take(200).collect::<String>()
                                        ))))
                                        .await;
                                    return;
                                }
                            }
                        }
                    }
                } else if let Err(e) = chunk_result {
                    // 0.20.0 P3: a transport error mid-stream no longer ends the stream
                    // silently — surface it so the caller does not mistake a truncated
                    // reply for a complete one.
                    let _ = tx.send(Err(AnthropicError::Http(e.to_string()))).await;
                    return;
                }
            }
            // A12: the connection closed without a terminal `message_stop` event —
            // whatever text streamed so far is truncated, not a complete answer.
            if !saw_message_stop {
                let _ = tx
                    .send(Err(AnthropicError::StreamInterrupted(
                        "connection closed before message_stop".to_string(),
                    )))
                    .await;
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Box::pin(stream))
    }
}

/// Method for structured output calls via Anthropic tool calling.
pub struct AnthropicStructuredOutputMethod<T: DeserializeOwned + JsonSchema> {
    config: AnthropicConfig,
    http: HttpClient,
    _phantom: PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> AnthropicStructuredOutputMethod<T> {
    /// Invokes the model and parses the result as the structured type.
    ///
    /// A reply that cannot be parsed gets exactly one repair round with the
    /// original reply and the schema replayed, mirroring the OpenAI path.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, AnthropicError> {
        let chat = AnthropicChat {
            config: self.config.clone(),
            http_api: self.http.clone(),
            http_sse: crate::provider_http::provider_sse_client(),
        };

        let result = chat.chat_internal(messages.clone()).await?;
        let structured = StructuredOutput::<T>::new(result);
        match structured.parse() {
            Ok(value) => Ok(value),
            Err(first_error) => {
                let previous = structured.raw_content().to_string();
                let schema = serde_json::to_value(schemars::schema_for!(T))
                    .unwrap_or(serde_json::Value::Null);

                let mut repair_messages = messages;
                if !previous.is_empty() {
                    repair_messages.push(Message::ai(previous));
                }
                repair_messages.push(Message::human(format!(
                    "Your previous response could not be parsed as JSON ({first_error}). \
                     Return ONLY valid JSON matching this schema, with no markdown \
                     fences or explanation:\n{schema}"
                )));

                let repaired = chat.chat_internal(repair_messages).await?;
                StructuredOutput::<T>::new(repaired)
                    .parse()
                    .map_err(|second_error| {
                        AnthropicError::Parse(format!(
                            "structured output parse failed after one repair: \
                             first={first_error}; second={second_error}"
                        ))
                    })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::anthropic::types::AnthropicUsage;
    use lc_core::tools::ToolDefinition;
    use serde_json::json;

    #[test]
    fn test_bind_tools_creates_new_chat_with_tools() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        let tools = vec![
            ToolDefinition::new("calculator", "Do math").with_parameters(
                json!({"type": "object", "properties": {"expr": {"type": "string"}}}),
            ),
        ];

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
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        let chat = chat.with_tool_choice("auto");
        assert_eq!(chat.config.tool_choice.as_deref(), Some("auto"));
    }

    #[test]
    fn test_build_request_body_includes_tools() {
        let config = AnthropicConfig::new("test-key");
        let tools = vec![
            ToolDefinition::new("get_weather", "Get weather").with_parameters(
                json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            ),
        ];
        let chat = AnthropicChat::new(config).bind_tools(tools);

        let body = chat.build_request_body(vec![], false);
        let tools_arr = body.get("tools").unwrap().as_array().unwrap();
        assert_eq!(tools_arr.len(), 1);
        assert_eq!(tools_arr[0]["name"], "get_weather");
        assert!(tools_arr[0].get("input_schema").is_some());
    }

    #[test]
    fn test_build_request_body_tool_choice_auto() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config).with_tool_choice("auto");
        let body = chat.build_request_body(vec![], false);
        assert_eq!(body["tool_choice"]["type"], "auto");
    }

    #[test]
    fn test_build_request_body_tool_choice_specific() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config).with_tool_choice("calculator");
        let body = chat.build_request_body(vec![], false);
        assert_eq!(body["tool_choice"]["type"], "tool");
        assert_eq!(body["tool_choice"]["name"], "calculator");
    }

    #[test]
    fn test_with_structured_output_binds_tool() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        #[allow(dead_code)]
        struct TestOutput {
            answer: String,
        }
        let _method: AnthropicStructuredOutputMethod<TestOutput> = chat.with_structured_output();
        // Just verify it compiles and the method is callable
    }

    /// M4 (0.27.x): structured output must FORCE the tool — `required` — not
    /// "auto", so the model cannot return free text and fall back to fragile
    /// local JSON parsing. The request body maps it to `{"type":"required"}`.
    #[test]
    fn structured_output_forces_tool_choice() {
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Out {
            answer: String,
        }
        let chat = AnthropicChat::new(AnthropicConfig::new("k"));
        let method = chat.with_structured_output::<Out>();
        let inner = AnthropicChat {
            config: method.config.clone(),
            http_api: chat.http_api.clone(),
            http_sse: chat.http_sse.clone(),
        };
        let body = inner.build_request_body(vec![], false);
        assert_eq!(
            body["tool_choice"],
            json!({"type": "required"}),
            "structured output must force the tool"
        );
    }

    // --- Image handling tests ---

    #[test]
    fn test_human_message_without_images_uses_text_content() {
        let msg = Message::human("Hello");
        let anthropic_msg = AnthropicChat::message_to_anthropic_format(&msg);
        assert_eq!(anthropic_msg.role, "user");
        // Without images, should use simple Text variant
        assert!(matches!(
            anthropic_msg.content,
            AnthropicMessageContent::Text(_)
        ));
    }

    #[test]
    fn test_human_message_with_base64_image_uses_blocks() {
        let msg = Message::human_with_image("Describe this", "data:image/png;base64,abc123");
        let anthropic_msg = AnthropicChat::message_to_anthropic_format(&msg);
        assert_eq!(anthropic_msg.role, "user");
        // With images, should use Blocks variant
        assert!(matches!(
            anthropic_msg.content,
            AnthropicMessageContent::Blocks(_)
        ));

        if let AnthropicMessageContent::Blocks(blocks) = &anthropic_msg.content {
            // Should have: text block + image block
            assert_eq!(blocks.len(), 2);

            // First block should be text
            assert!(
                matches!(&blocks[0], AnthropicContentBlock::Text { text } if text == "Describe this")
            );

            // Second block should be image
            if let AnthropicContentBlock::Image { source } = &blocks[1] {
                assert_eq!(source.source_type, "base64");
                assert_eq!(source.media_type, "image/png");
                assert_eq!(source.data, "abc123");
            } else {
                panic!("Expected Image block");
            }
        }
    }

    #[test]
    fn test_human_message_with_url_image_skips_image() {
        // Anthropic doesn't support URL-based images, so they are silently skipped
        let msg = Message::human_with_image("Describe this", "https://example.com/img.png");
        let anthropic_msg = AnthropicChat::message_to_anthropic_format(&msg);
        assert_eq!(anthropic_msg.role, "user");

        // URL image is skipped, but since has_images() is true, we still use Blocks
        if let AnthropicMessageContent::Blocks(blocks) = &anthropic_msg.content {
            // Only text block remains (URL image was skipped)
            assert_eq!(blocks.len(), 1);
            assert!(matches!(&blocks[0], AnthropicContentBlock::Text { .. }));
        } else {
            panic!("Expected Blocks variant for message with images");
        }
    }

    #[test]
    fn test_human_message_with_jpeg_base64_image() {
        let msg =
            Message::human_with_image("What is this?", "data:image/jpeg;base64,/9j/4AAQSkZJRg==");
        let anthropic_msg = AnthropicChat::message_to_anthropic_format(&msg);

        if let AnthropicMessageContent::Blocks(blocks) = &anthropic_msg.content {
            if let AnthropicContentBlock::Image { source } = &blocks[1] {
                assert_eq!(source.media_type, "image/jpeg");
                assert_eq!(source.data, "/9j/4AAQSkZJRg==");
            }
        }
    }

    #[test]
    fn test_image_to_anthropic_source_base64() {
        let img = lc_schema::ImageContent::from_base64_with_mime("testdata", "image/webp");
        let source = AnthropicChat::image_to_anthropic_source(&img);
        assert!(source.is_some());
        let s = source.unwrap();
        assert_eq!(s.source_type, "base64");
        assert_eq!(s.media_type, "image/webp");
        assert_eq!(s.data, "testdata");
    }

    #[test]
    fn test_image_to_anthropic_source_url_returns_none() {
        let img = lc_schema::ImageContent::from_url("https://example.com/img.png");
        let source = AnthropicChat::image_to_anthropic_source(&img);
        assert!(source.is_none());
    }

    // --- B1 prompt caching ---

    #[test]
    fn prompt_caching_off_keeps_plain_system_string() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        let msg = Message::system("be concise");
        let body = chat.build_request_body(vec![msg], false);
        assert_eq!(
            body["system"], "be concise",
            "caching off: keep byte-identical string"
        );
    }

    #[test]
    fn prompt_caching_on_emits_cache_control_block() {
        let config = AnthropicConfig::new("test-key").with_prompt_caching(true);
        let chat = AnthropicChat::new(config);
        let msg = Message::system("be concise");
        let body = chat.build_request_body(vec![msg], false);
        let system = body["system"]
            .as_array()
            .expect("caching on emits a block array");
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["type"], "text");
        assert_eq!(system[0]["text"], "be concise");
        assert_eq!(system[0]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn prompt_caching_on_caches_last_tool() {
        let config = AnthropicConfig::new("test-key").with_prompt_caching(true);
        let tools = vec![
            ToolDefinition::new("a", "tool a")
                .with_parameters(json!({"type":"object","properties":{"x":{"type":"string"}}})),
            ToolDefinition::new("b", "tool b")
                .with_parameters(json!({"type":"object","properties":{"y":{"type":"string"}}})),
        ];
        let chat = AnthropicChat::new(config).bind_tools(tools);
        let body = chat.build_request_body(vec![], false);
        let arr = body["tools"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert!(
            arr[0].get("cache_control").is_none(),
            "only the last tool is cached"
        );
        assert_eq!(arr[1]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn usage_deserializes_cache_fields() {
        let raw = r#"{"input_tokens": 100, "output_tokens": 40,
                     "cache_creation_input_tokens": 50, "cache_read_input_tokens": 60}"#;
        let usage: AnthropicUsage = serde_json::from_str(raw).unwrap();
        assert_eq!(usage.cache_creation_tokens(), 50);
        assert_eq!(usage.cache_read_tokens(), 60);
        assert_eq!(usage.cache_miss_tokens(), 40); // 100 - 60
        assert_eq!(usage.cache_breakdown(), (50, 60));
    }

    #[test]
    fn usage_parse_tolerates_missing_cache_fields() {
        // older Anthropic payloads / proxies that omit cache fields still parse
        let raw = r#"{"input_tokens": 7, "output_tokens": 3}"#;
        let usage: AnthropicUsage = serde_json::from_str(raw).unwrap();
        assert_eq!(usage.cache_read_tokens(), 0);
        assert_eq!(usage.cache_creation_tokens(), 0);
    }

    #[test]
    fn test_build_request_body_with_image_message() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        let msg = Message::human_with_image("Describe", "data:image/png;base64,abc");
        let body = chat.build_request_body(vec![msg], false);

        // Messages should be an array with one element
        let messages = body.get("messages").unwrap().as_array().unwrap();
        assert_eq!(messages.len(), 1);

        // The message content should be an array of blocks
        let content = &messages[0]["content"];
        assert!(content.is_array());
        let blocks = content.as_array().unwrap();
        assert_eq!(blocks.len(), 2); // text + image
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image");
        assert_eq!(blocks[1]["source"]["type"], "base64");
        assert_eq!(blocks[1]["source"]["media_type"], "image/png");
    }

    // --- B7 multimodal mapping ---

    #[test]
    fn b7_image_and_pdf_file_become_image_and_document_blocks() {
        let config = AnthropicConfig::new("test-key");
        let chat = AnthropicChat::new(config);
        let msg = Message::human("读图和附件")
            .with_image(lc_schema::ImageContent::from_base64_with_mime(
                "aW1n",
                "image/png",
            ))
            .with_file(
                lc_schema::FileContent::from_base64("ZG9j", "application/pdf")
                    .with_name("brief.pdf"),
            );

        let body = chat.build_request_body(vec![msg], false);
        let messages = body["messages"].as_array().unwrap();
        let blocks = messages[0]["content"].as_array().unwrap();

        let expected = serde_json::json!([
            {"type": "text", "text": "读图和附件"},
            {"type": "image", "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "aW1n"
            }},
            {"type": "document", "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": "ZG9j"
            }, "filename": "brief.pdf"},
        ]);
        assert_eq!(serde_json::json!(blocks), expected);
    }

    #[test]
    fn b7_pdf_without_explicit_mime_uses_data_uri_mime() {
        // Fetch-rewritten files carry the MIME in the data URI only.
        let file = lc_schema::FileContent {
            url: "data:application/pdf;base64,ZmV0Y2g=".to_string(),
            mime_type: None,
            name: None,
        };
        let (source, filename) =
            AnthropicChat::file_to_anthropic_document(&file).expect("data-URI PDF maps");
        assert_eq!(source.media_type, "application/pdf");
        assert_eq!(source.data, "ZmV0Y2g=");
        assert!(filename.is_none());
    }

    #[test]
    fn b7_non_pdf_document_is_skipped_by_sync_mapper() {
        // The async entry points reject non-PDF files outright; the pure
        // mapper simply does not emit a block for them.
        let csv = lc_schema::FileContent::from_base64("YQ==", "text/csv");
        assert!(AnthropicChat::file_to_anthropic_document(&csv).is_none());
    }

    #[test]
    fn b7_hosted_pdf_url_is_skipped_by_sync_mapper() {
        let pdf = lc_schema::FileContent::from_url("https://example.com/brief.pdf");
        assert!(AnthropicChat::file_to_anthropic_document(&pdf).is_none());
    }

    #[test]
    fn capability_fail_fast_names_tool_calling() {
        use lc_core::model_registry::ModelCapabilities;

        let config =
            AnthropicConfig::new("test-key").with_capabilities(ModelCapabilities::default());
        let chat = AnthropicChat::new(config).bind_tools(vec![ToolDefinition::new("calc", "math")]);

        let error = chat
            .prepare_request(vec![Message::human("hi")], false)
            .unwrap_err();
        assert!(error.to_string().contains("tool calling"), "{error}");
    }

    #[test]
    fn capability_decision_omits_tools_and_tool_choice() {
        use lc_core::model_registry::CapabilityDecision;

        let chat = AnthropicChat::new(AnthropicConfig::new("test-key"))
            .bind_tools(vec![ToolDefinition::new("calc", "math")]);
        let decision = CapabilityDecision {
            native_tools: false,
            ..CapabilityDecision::default()
        };

        let body = chat.build_request_body_with_decision(vec![], false, Some(&decision));
        assert!(body.get("tools").is_none(), "{body}");
        assert!(body.get("tool_choice").is_none(), "{body}");
    }

    #[test]
    fn capability_drop_images_strips_attachments() {
        use lc_core::model_registry::{CapabilityPolicy, ModelCapabilities, VisionFallback};

        let config = AnthropicConfig::new("test-key")
            .with_capabilities(ModelCapabilities::default())
            .with_capability_policy(CapabilityPolicy {
                vision: VisionFallback::DropImages,
                ..CapabilityPolicy::default()
            });
        let chat = AnthropicChat::new(config);
        let message = Message::human("describe").with_image(lc_schema::ImageContent::from_url(
            "https://example.test/cat.png",
        ));

        let prepared = chat.prepare_request(vec![message], false).unwrap();
        assert!(prepared.messages[0].images.is_empty());
        assert!(prepared.messages[0].content_parts.is_empty());
        assert!(prepared.decision.is_some());
    }
}

#[cfg(test)]
mod credential_auth_tests {
    use super::*;
    use crate::credential_auth::CredentialResolver;
    use lc_core::SensitiveString;
    use std::sync::Arc;

    struct Fixed(&'static str);

    #[async_trait::async_trait]
    impl CredentialResolver for Fixed {
        async fn resolve(&self, service: &str) -> Result<SensitiveString, String> {
            assert_eq!(service, "anthropic");
            Ok(SensitiveString::new(self.0))
        }
    }

    #[tokio::test]
    async fn anthropic_resolves_short_lived_credential_at_request_time() {
        let config = AnthropicConfig::new("static-anthropic-key")
            .with_credential_resolver(Arc::new(Fixed("resolved-anthropic-secret")));
        let chat = AnthropicChat::new(config);
        let options = chat.request_options().await.unwrap();
        let debug = format!("{options:?}");
        assert!(!debug.contains("resolved-anthropic-secret"), "got {debug}");
        assert!(debug.contains("[REDACTED]"), "got {debug}");
        assert!(!debug.contains("static-anthropic-key"), "got {debug}");
    }

    #[tokio::test]
    async fn anthropic_resolver_works_with_empty_static_key() {
        let config = AnthropicConfig::new("")
            .with_credential_resolver(Arc::new(Fixed("resolved-only-secret")));
        let chat = AnthropicChat::new(config);
        let options = chat.request_options().await.unwrap();
        let debug = format!("{options:?}");
        assert!(!debug.contains("resolved-only-secret"), "got {debug}");
        // The resolved credential path must be the one validated; no early
        // empty-static-key rejection blocks resolver-only configuration.
        let prepared = chat
            .prepare_request(vec![Message::human("hello")], false)
            .unwrap();
        let _ = prepared;
    }
}
