// lc-providers/src/providers/gemini/mod.rs
//! Google Gemini API implementation (native API format).
//!
//! Implements calling Google's native Gemini API, supporting:
//! - text chat (generateContent)
//! - streaming (streamGenerateContent)
//! - function calling
//! - token usage statistics

mod error;
#[cfg(test)]
mod tests;
mod types;

pub use error::GeminiError;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::env;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use self::types::*;
use crate::openai::sse::SseByteFramer;
use crate::sampling::SamplingOverride;
use crate::ProviderError;
use lc_callbacks::RunType;
use lc_core::http::{HttpClient, RequestOptions};
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::model_registry::{
    Capability, CapabilityDecision, CapabilityEnforcement, CapabilityObserver, CapabilityPolicy,
    ModelCapabilities,
};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::text::truncate_at_char_boundary;
use lc_core::tools::{StructuredOutput, ToolDefinition};
use lc_core::RunnableConfig;
use lc_core::SensitiveString;
use lc_schema::{Message, MessageType};

/// 0.26.0 P0-2: the billed, non-idempotent Gemini `generateContent` POST must
/// retry only provably pre-dispatch transport failures — never a post-dispatch
/// timeout / 5xx that would run (and bill) the generation twice. Pins the chat
/// call site to `SAFE_RETRY`'s mode so it cannot silently regress to
/// `DEFAULT_RETRY`'s `AllTransportErrors` (which replays such timeouts).
#[allow(dead_code)] // pins the policy now enforced by lc_core::http (asserted in tests)
pub(crate) const CHAT_RETRY: crate::retry::RetryConfig = crate::retry::SAFE_RETRY;

/// Gemini API base endpoint
pub const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Gemini model list (B5, v0.22.4 — Gemini 3 / 2.5 generation; non-exhaustive).
pub const GEMINI_MODELS: [&str; 6] = [
    "gemini-3-pro",          // Gemini 3 Pro (2026 flagship)
    "gemini-3-flash",        // Gemini 3 Flash
    "gemini-2.5-pro",        // Gemini 2.5 Pro (strong reasoning)
    "gemini-2.5-flash",      // Gemini 2.5 Flash (fast and balanced)
    "gemini-2.5-flash-lite", // Gemini 2.5 Flash Lite (lightweight)
    "gemini-2.0-flash",      // Gemini 2.0 Flash (stable previous gen)
];

/// Gemini config
#[derive(Clone)]
pub struct GeminiConfig {
    /// Gemini API key.
    pub api_key: SensitiveString,
    /// Base URL of the Gemini API endpoint.
    pub base_url: String,
    /// Model name to use.
    pub model: String,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum number of output tokens.
    pub max_output_tokens: Option<usize>,
    /// Nucleus sampling probability mass.
    pub top_p: Option<f32>,
    /// Number of top tokens to consider for sampling.
    pub top_k: Option<i32>,
    /// Tool definitions for function calling (Gemini functionDeclarations).
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool choice mode: "auto" (AUTO), "none" (NONE), or "any" (ANY).
    pub tool_choice: Option<String>,
    /// Native structured-output constraint (`responseMimeType` + `responseSchema`).
    pub json_schema: Option<lc_core::JsonSchemaOutput>,
    /// Explicit cached-content resource name (`cachedContents/...`), created
    /// through the Gemini API by the caller.
    pub cached_content: Option<String>,
    /// Presence penalty (`presencePenalty`).
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (`frequencyPenalty`).
    pub frequency_penalty: Option<f32>,
    /// Declared model capabilities.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
    /// Request-time credential resolver (0.37.0 F04).
    pub credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
}

impl std::fmt::Debug for GeminiConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13: redact the API key so `{:?}` never leaks the secret.
        f.debug_struct("GeminiConfig")
            .field("api_key", &"***")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("tools", &self.tools)
            .field("tool_choice", &self.tool_choice)
            .field("json_schema", &self.json_schema)
            .field("cached_content", &self.cached_content)
            .field("presence_penalty", &self.presence_penalty)
            .field("frequency_penalty", &self.frequency_penalty)
            .field("capabilities", &self.capabilities)
            .field("capability_policy", &self.capability_policy)
            .field("capability_enforcement", &self.capability_enforcement)
            .field(
                "capability_observer",
                &self.capability_observer.as_ref().map(|_| "<observer>"),
            )
            .field(
                "credential_resolver",
                &self.credential_resolver.as_ref().map(|_| "<resolver>"),
            )
            .finish()
    }
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            api_key: SensitiveString::default(),
            base_url: GEMINI_BASE_URL.to_string(),
            model: "gemini-1.5-flash".to_string(),
            temperature: None,
            max_output_tokens: None,
            top_p: None,
            top_k: None,
            tools: None,
            tool_choice: None,
            json_schema: None,
            cached_content: None,
            presence_penalty: None,
            frequency_penalty: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        }
    }
}

impl GeminiConfig {
    /// Creates a new GeminiConfig with the given API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SensitiveString::new(api_key),
            ..Default::default()
        }
    }

    /// Creates a GeminiConfig from environment variables, returning a Result.
    ///
    /// Environment variables:
    /// - `GEMINI_API_KEY` or `GOOGLE_API_KEY`: API key (required)
    /// - `GEMINI_BASE_URL`: API endpoint (optional)
    /// - `GEMINI_MODEL`: Model name (optional)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let api_key = env::var("GEMINI_API_KEY")
            .or_else(|_| env::var("GOOGLE_API_KEY"))
            .map_err(|_| {
                ProviderError::Config(
                    "GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set".to_string(),
                )
            })?;

        let base_url = env::var("GEMINI_BASE_URL").unwrap_or_else(|_| GEMINI_BASE_URL.to_string());

        let model = env::var("GEMINI_MODEL").unwrap_or_else(|_| "gemini-1.5-flash".to_string());

        Ok(Self {
            api_key: SensitiveString::new(api_key),
            base_url,
            model,
            ..Default::default()
        })
    }

    /// Declares which capabilities this model supports.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Fills `capabilities` from a model registry (exact entry, then provider default).
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        if let Some(capabilities) =
            crate::capability::registry_capabilities(registry, "gemini", &self.model)
        {
            self.capabilities = Some(capabilities);
        }
        self
    }

    /// Attaches a request-time credential resolver (0.37.0 F04).
    pub fn with_credential_resolver(
        mut self,
        resolver: Arc<dyn crate::credential_auth::CredentialResolver>,
    ) -> Self {
        self.credential_resolver = Some(resolver);
        self
    }

    /// Sets the fallback policy for unsupported declared capabilities.
    pub fn with_capability_policy(mut self, policy: CapabilityPolicy) -> Self {
        self.capability_policy = policy;
        self
    }

    /// Selects when capabilities are checked.
    pub fn with_capability_enforcement(mut self, enforcement: CapabilityEnforcement) -> Self {
        self.capability_enforcement = enforcement;
        self
    }

    /// Attaches an observer for capability decisions.
    pub fn with_capability_observer(mut self, observer: Arc<dyn CapabilityObserver>) -> Self {
        self.capability_observer = Some(observer);
        self
    }

    /// Reuses a cached-content resource created through the Gemini API.
    pub fn with_cached_content(mut self, name: impl Into<String>) -> Self {
        self.cached_content = Some(name.into());
        self
    }

    /// Sets `presencePenalty`.
    pub fn with_presence_penalty(mut self, penalty: f32) -> Self {
        self.presence_penalty = Some(penalty);
        self
    }

    /// Sets `frequencyPenalty`.
    pub fn with_frequency_penalty(mut self, penalty: f32) -> Self {
        self.frequency_penalty = Some(penalty);
        self
    }

    /// Sets a native structured-output constraint from a JSON Schema.
    pub fn with_json_schema(mut self, output: lc_core::JsonSchemaOutput) -> Self {
        self.json_schema = Some(output);
        self
    }

    /// Sets the model name.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets a custom API base URL.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Sets the maximum number of output tokens.
    pub fn with_max_output_tokens(mut self, max: usize) -> Self {
        self.max_output_tokens = Some(max);
        self
    }

    /// L5 fix: alias for with_max_output_tokens for cross-provider consistency.
    pub fn with_max_tokens(self, max: usize) -> Self {
        self.with_max_output_tokens(max)
    }
}

/// Gemini chat client
#[derive(Clone, Debug)]
pub struct GeminiChat {
    config: GeminiConfig,
    /// Buffered client for non-streaming calls (unified HTTP layer).
    http_api: HttpClient,
    /// SSE-profile client for streaming calls (establishment retries only).
    http_sse: HttpClient,
}

/// Recover the bare function name from a synthesized Gemini tool-call id.
///
/// `build_contents` replays assistant tool calls as `functionCall` parts, whose
/// `name` must match a real `functionDeclarations` name. The ids we synthesize
/// are now `call_{name}_{index}` (M5 — unique per call) or the legacy
/// `call_{name}`; strip the prefix and any trailing `_<digits>` index to get
/// back `{name}`. Ids that never carried the `call_` prefix are returned as-is.
fn strip_synth_id_into_name(tool_call_id: &str) -> &str {
    let Some(rest) = tool_call_id.strip_prefix("call_") else {
        return tool_call_id;
    };
    match rest.rsplit_once('_') {
        Some((name, idx)) if !idx.is_empty() && idx.chars().all(|c| c.is_ascii_digit()) => name,
        _ => rest,
    }
}

impl SamplingOverride for GeminiChat {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(t) = temperature {
            self.config.temperature = Some(t);
        }
        if let Some(m) = max_tokens {
            // GeminiConfig names this `max_output_tokens`.
            self.config.max_output_tokens = Some(m);
        }
    }
}

impl GeminiChat {
    /// Creates a new Gemini chat client with the given configuration.
    pub fn new(config: GeminiConfig) -> Self {
        Self {
            config,
            http_api: crate::provider_http::provider_api_client(),
            http_sse: crate::provider_http::provider_sse_client(),
        }
    }

    /// Per-request auth header (`x-goog-api-key`). A configured credential
    /// resolver is called at request time; an empty resolved/static key fails
    /// fast before the wire instead of sending a keyless request.
    pub(crate) async fn request_options(&self) -> Result<RequestOptions, GeminiError> {
        let key = crate::provider_http::resolve_provider_api_key(
            self.config.credential_resolver.as_ref(),
            "gemini",
            &self.config.api_key,
        )
        .await
        .map_err(GeminiError::Config)?;
        if key.is_empty() {
            return Err(GeminiError::Config(
                "cannot authenticate: GEMINI_API_KEY is empty; set it or configure a credential resolver"
                    .to_string(),
            ));
        }
        let header = reqwest::header::HeaderValue::from_str(key.expose_secret()).map_err(|e| {
            GeminiError::ApiError(format!("invalid GEMINI_API_KEY header value: {e}"))
        })?;
        Ok(RequestOptions::new().header(
            reqwest::header::HeaderName::from_static("x-goog-api-key"),
            header,
        ))
    }

    /// Maps the unified HTTP error onto the Gemini error enum.
    fn map_http_error(err: lc_core::http::HttpError) -> GeminiError {
        match err {
            lc_core::http::HttpError::Api(e) => {
                GeminiError::ApiError(format!("HTTP {}: {}", e.status, e.body))
            }
            lc_core::http::HttpError::Status { status, body } => {
                GeminiError::ApiError(format!("HTTP {status}: {body}"))
            }
            other => GeminiError::HttpError(other.to_string()),
        }
    }

    /// Creates a Gemini chat client from environment variables.
    pub fn from_env() -> Result<Self, ProviderError> {
        Self::from_env_result()
    }

    /// Creates a GeminiChat from environment variables, returning a Result.
    #[allow(deprecated)]
    pub fn from_env_result() -> Result<Self, ProviderError> {
        Ok(Self::new(GeminiConfig::from_env_result()?))
    }

    /// Binds tool definitions for Gemini function calling.
    ///
    /// Gemini uses `functionDeclarations` inside a `tools` array in the
    /// request body. The conversion from `ToolDefinition` is handled
    /// automatically.
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        let config = GeminiConfig {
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
    /// Accepts "auto" (AUTO), "none" (NONE), or "any" (ANY).
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.config.tool_choice = Some(choice.into());
        self
    }

    /// Enables structured JSON output with schema validation.
    ///
    /// Uses Gemini's function calling under the hood: a single tool named
    /// "structured_output" is bound, and the model is forced to call it.
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> GeminiStructuredOutputMethod<T> {
        use schemars::schema_for;
        let schema = serde_json::to_value(schema_for!(T))
            .unwrap_or_else(|_| serde_json::json!({"type": "object", "properties": {}}));

        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema);

        let config = GeminiConfig {
            tools: Some(vec![tool]),
            // M4 (0.27.x): force the tool call — "any" maps to
            // `function_calling_config.mode = "ANY"`, which makes Gemini return
            // a function call (here the only bound structured-output tool)
            // instead of possibly free text that would fall back to fragile
            // local JSON parsing.
            tool_choice: Some("any".to_string()),
            ..self.config.clone()
        };

        GeminiStructuredOutputMethod {
            config,
            http: self.http_api.clone(),
            _phantom: PhantomData,
        }
    }

    /// Builds the contents array for the Gemini API
    fn build_contents(&self, messages: Vec<Message>) -> (Vec<GeminiContent>, Option<String>) {
        let mut contents = Vec::new();
        let mut system_prompt: Option<String> = None;

        for msg in messages {
            match msg.message_type {
                MessageType::System => {
                    // M9 fix: concatenate system messages instead of overwriting.
                    // SCHEMA-01: system text comes from ordered parts when set
                    // (non-text parts render as a deterministic fallback).
                    let text = crate::media::message_text_projection(&msg);
                    system_prompt = Some(match system_prompt {
                        Some(prev) => format!("{}\n{}", prev, text),
                        None => text,
                    });
                }
                MessageType::Human => {
                    // SCHEMA-01: ordered parts are authoritative when present.
                    // The async entries resolve every reference (fetch-to-inline
                    // for http(s), pass-through for gs://) before this runs.
                    if !msg.content_parts.is_empty() {
                        contents.push(GeminiContent {
                            role: Some("user".to_string()),
                            parts: Self::content_parts_to_gemini_parts(&msg.content_parts),
                        });
                        continue;
                    }
                    // B7: text part first, then one media part per attached medium.
                    let mut parts: Vec<GeminiPart> = Vec::new();
                    if !msg.content.is_empty() {
                        parts.push(GeminiPart {
                            text: Some(msg.content.clone()),
                            function_call: None,
                            function_response: None,
                            inline_data: None,
                            file_data: None,
                            thought: None,
                        });
                    }
                    for media in msg.media_parts() {
                        if let Some(media_part) = Self::media_to_part(&media) {
                            parts.push(media_part);
                        }
                    }
                    if parts.is_empty() {
                        // Preserve prior behaviour: a bare user turn carries its
                        // text (even if empty) as a single text part.
                        parts.push(GeminiPart {
                            text: Some(msg.content),
                            function_call: None,
                            function_response: None,
                            inline_data: None,
                            file_data: None,
                            thought: None,
                        });
                    }
                    contents.push(GeminiContent {
                        role: Some("user".to_string()),
                        parts,
                    });
                }
                MessageType::AI => {
                    // SCHEMA-01: ordered parts win when present. ToolUse parts
                    // replay as `functionCall`; Thinking parts replay as
                    // `thought: true` text. If the parts carry no ToolUse, fall
                    // back to the legacy `tool_calls` metadata so multi-round
                    // dialogs keep working.
                    if !msg.content_parts.is_empty() {
                        let mut parts = Self::content_parts_to_gemini_parts(&msg.content_parts);
                        let has_tool_use = msg
                            .content_parts
                            .iter()
                            .any(|p| matches!(p, lc_schema::ContentPart::ToolUse { .. }));
                        if !has_tool_use {
                            if let Some(tool_calls) = &msg.tool_calls {
                                for tc in tool_calls {
                                    parts.push(Self::function_call_part(
                                        tc.function.name.clone(),
                                        serde_json::from_str(&tc.function.arguments).ok(),
                                    ));
                                }
                            }
                        }
                        contents.push(GeminiContent {
                            role: Some("model".to_string()),
                            parts,
                        });
                        continue;
                    }
                    // A11: replay an assistant turn's tool calls as `functionCall` parts,
                    // aligned with OpenAI/Anthropic/Ollama — otherwise multi-round tool
                    // dialogs break from the second round because the model never sees
                    // its own prior function calls. `call_{name}` ids match what
                    // `parse_response` produces (and what the Tool-arm strips below).
                    let mut parts: Vec<GeminiPart> = Vec::new();
                    if let Some(tool_calls) = &msg.tool_calls {
                        for tc in tool_calls {
                            parts.push(GeminiPart {
                                text: None,
                                function_call: Some(GeminiFunctionCall {
                                    name: tc.function.name.clone(),
                                    args: serde_json::from_str(&tc.function.arguments).ok(),
                                }),
                                function_response: None,
                                inline_data: None,
                                file_data: None,
                                thought: None,
                            });
                        }
                    }
                    if !msg.content.is_empty() || parts.is_empty() {
                        parts.push(GeminiPart {
                            text: Some(msg.content),
                            function_call: None,
                            function_response: None,
                            inline_data: None,
                            file_data: None,
                            thought: None,
                        });
                    }
                    contents.push(GeminiContent {
                        role: Some("model".to_string()),
                        parts,
                    });
                }
                MessageType::Tool { ref tool_call_id } => {
                    // SCHEMA-01: a tool message's ordered ToolResult parts each
                    // carry their own call id; emit one `functionResponse` per
                    // result, preserving the tool_use/tool_result pairing. Fall
                    // back to the legacy single result when no part is present.
                    if !msg.content_parts.is_empty() {
                        let parts: Vec<GeminiPart> = msg
                            .content_parts
                            .iter()
                            .filter_map(|part| match part {
                                lc_schema::ContentPart::ToolResult {
                                    tool_use_id,
                                    content,
                                } => Some(Self::function_response_part(tool_use_id, content)),
                                _ => None,
                            })
                            .collect();
                        if !parts.is_empty() {
                            contents.push(GeminiContent {
                                role: Some("function".to_string()),
                                parts,
                            });
                            continue;
                        }
                    }
                    // Gemini uses functionResponse format for tool results. The
                    // outgoing ToolCall id is built as `call_{name}` (see
                    // parse_response); recover the bare function name here.
                    // Previously `split('_').next()` always returned the literal
                    // "call", so the functionResponse.name never matched a real
                    // declaration and any multi-round tool dialog broke from the
                    // second round (0.22.0 audit H-P7).
                    // M5 (0.27.x): recover the function name from a synthesized id.
                    // The outgoing id is now `call_{name}_{index}` (unique per call) —
                    // strip both prefixes that `parse_response`/the stream append.
                    let function_name = strip_synth_id_into_name(tool_call_id);
                    contents.push(GeminiContent {
                        role: Some("function".to_string()),
                        parts: vec![GeminiPart {
                            text: None,
                            function_call: None,
                            function_response: Some(GeminiFunctionResponse {
                                name: function_name.to_string(),
                                response: json!({"result": msg.content}),
                            }),
                            inline_data: None,
                            file_data: None,
                            thought: None,
                        }],
                    });
                }
            }
        }

        (contents, system_prompt)
    }

    /// B7: maps one unified [`lc_schema::MediaPart`] to a Gemini media part.
    ///
    /// Data URIs become `inline_data` (raw base64 + MIME); `gs://` references
    /// become `file_data`. The async entries run the Gemini media policy via
    /// `media::resolve_message_media` first — http(s) media is fetched
    /// SSRF-safely into data URIs and MIME types are validated — so anything
    /// that is neither a data URI nor a `gs://` reference is skipped
    /// defensively rather than sent to the API.
    fn media_to_part(part: &lc_schema::MediaPart<'_>) -> Option<GeminiPart> {
        let url = part.url();

        let (inline_data, file_data) = if let Some(gs_path) = url.strip_prefix("gs://") {
            let mime = part
                .mime_type()
                .or_else(|| crate::media::mime_from_extension(url))?
                .to_string();
            (
                None,
                Some(GeminiFileData {
                    file_uri: format!("gs://{gs_path}"),
                    mime_type: mime,
                }),
            )
        } else if let Some((uri_mime, data)) = crate::media::data_uri_parts(url) {
            // An explicitly declared file MIME wins over the data-URI header.
            let mime = part.mime_type().unwrap_or(uri_mime).to_string();
            (
                Some(GeminiInlineData {
                    mime_type: mime,
                    data: data.to_string(),
                }),
                None,
            )
        } else {
            return None;
        };

        Some(GeminiPart {
            text: None,
            function_call: None,
            function_response: None,
            inline_data,
            file_data,
            thought: None,
        })
    }

    /// Builds a plain text part.
    fn text_part(text: impl Into<String>) -> GeminiPart {
        GeminiPart {
            text: Some(text.into()),
            function_call: None,
            function_response: None,
            inline_data: None,
            file_data: None,
            thought: None,
        }
    }

    /// Builds a `functionCall` part.
    fn function_call_part(name: String, args: Option<serde_json::Value>) -> GeminiPart {
        GeminiPart {
            text: None,
            function_call: Some(GeminiFunctionCall { name, args }),
            function_response: None,
            inline_data: None,
            file_data: None,
            thought: None,
        }
    }

    /// Builds a `functionResponse` part for one tool result id.
    fn function_response_part(tool_use_id: &str, content: &str) -> GeminiPart {
        GeminiPart {
            text: None,
            function_call: None,
            function_response: Some(GeminiFunctionResponse {
                name: strip_synth_id_into_name(tool_use_id).to_string(),
                response: json!({"result": content}),
            }),
            inline_data: None,
            file_data: None,
            thought: None,
        }
    }

    /// Maps ordered [`lc_schema::ContentPart`]s onto Gemini parts (SCHEMA-01).
    ///
    /// Text / media / tool blocks keep caller order. A media reference that
    /// cannot be expressed (e.g. an unsupported URI scheme) is rendered as a
    /// deterministic text fallback instead of being silently dropped. Thinking
    /// parts replay as `thought: true` text; the opaque signature has no
    /// Gemini wire field and is not sent.
    fn content_parts_to_gemini_parts(parts: &[lc_schema::ContentPart]) -> Vec<GeminiPart> {
        use lc_schema::{ContentPart, MediaPart};

        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                ContentPart::Text { text } => out.push(Self::text_part(text.clone())),
                ContentPart::Image { image } => {
                    out.push(Self::media_or_fallback(&MediaPart::Image(image), part))
                }
                ContentPart::Audio { audio } => {
                    out.push(Self::media_or_fallback(&MediaPart::Audio(audio), part))
                }
                ContentPart::Video { video } => {
                    out.push(Self::media_or_fallback(&MediaPart::Video(video), part))
                }
                ContentPart::File { file } => {
                    out.push(Self::media_or_fallback(&MediaPart::File(file), part))
                }
                ContentPart::ToolUse { name, input, .. } => {
                    out.push(Self::function_call_part(name.clone(), Some(input.clone())));
                }
                ContentPart::ToolResult {
                    tool_use_id,
                    content,
                } => out.push(Self::function_response_part(tool_use_id, content)),
                ContentPart::Thinking { text, .. } => {
                    let mut part = Self::text_part(text.clone());
                    part.thought = Some(true);
                    out.push(part);
                }
            }
        }
        out
    }

    /// Maps one media part, falling back to deterministic text when Gemini
    /// cannot express the reference (unsupported scheme / missing MIME).
    fn media_or_fallback(
        media: &lc_schema::MediaPart<'_>,
        part: &lc_schema::ContentPart,
    ) -> GeminiPart {
        Self::media_to_part(media)
            .unwrap_or_else(|| Self::text_part(crate::media::content_part_text_fallback(part)))
    }

    /// Creates a Gemini `cachedContents` resource and returns its name.
    ///
    /// Pass the returned name to [`GeminiConfig::with_cached_content`] to reuse
    /// the cache on later requests. Gemini expires the resource after `ttl_seconds`.
    pub async fn create_cache(
        &self,
        messages: Vec<Message>,
        ttl_seconds: u64,
    ) -> Result<String, GeminiError> {
        let (contents, system_text) = self.build_contents(messages);
        let mut body = json!({
            "model": format!("models/{}", self.config.model),
            "contents": contents,
            "ttl": format!("{ttl_seconds}s"),
        });
        if let Some(text) = system_text {
            body["systemInstruction"] = json!({"parts": [{"text": text}]});
        }

        let url = format!("{}/cachedContents", self.config.base_url);
        let response = self
            .http_api
            .post_json_with(&url, &body, self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let value: serde_json::Value = serde_json::from_str(&response.body).map_err(|e| {
            GeminiError::ParseError(format!("invalid cachedContents response: {e}"))
        })?;
        value
            .get("name")
            .and_then(|name| name.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                GeminiError::ParseError("cachedContents response is missing `name`".to_string())
            })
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
        if self.config.cached_content.is_some() {
            requested.push(Capability::PromptCache);
        }
        requested
    }

    /// Resolves capabilities and applies message-level fallbacks.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<crate::capability::Prepared, GeminiError> {
        let requested = self.requested_capabilities(&messages, stream);
        let gate = crate::capability::CapabilityGate {
            provider: "gemini",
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
        crate::capability::prepare(&gate, messages, requested, schema).map_err(GeminiError::Config)
    }

    /// Builds the API request body
    #[allow(dead_code)]
    fn build_request(&self, messages: Vec<Message>) -> GeminiRequest {
        self.build_request_with_decision(messages, None)
    }

    fn build_request_with_decision(
        &self,
        messages: Vec<Message>,
        decision: Option<&CapabilityDecision>,
    ) -> GeminiRequest {
        let (contents, system_text) = self.build_contents(messages);

        let system_instruction = system_text.map(|text| GeminiSystemInstruction {
            parts: vec![GeminiPart {
                text: Some(text),
                function_call: None,
                function_response: None,
                inline_data: None,
                file_data: None,
                thought: None,
            }],
        });

        let generation_config = {
            let structured = decision.is_none_or(|decision| decision.structured_output);
            let response_schema = structured
                .then(|| {
                    self.config
                        .json_schema
                        .as_ref()
                        .map(|output| output.schema().clone())
                })
                .flatten();
            let has_config = self.config.temperature.is_some()
                || self.config.max_output_tokens.is_some()
                || self.config.top_p.is_some()
                || self.config.top_k.is_some()
                || self.config.presence_penalty.is_some()
                || self.config.frequency_penalty.is_some()
                || response_schema.is_some();

            if has_config {
                Some(GeminiGenerationConfig {
                    temperature: self.config.temperature,
                    max_output_tokens: self.config.max_output_tokens,
                    top_p: self.config.top_p,
                    top_k: self.config.top_k,
                    response_mime_type: response_schema
                        .as_ref()
                        .map(|_| "application/json".to_string()),
                    response_schema,
                    presence_penalty: self.config.presence_penalty,
                    frequency_penalty: self.config.frequency_penalty,
                })
            } else {
                None
            }
        };

        GeminiRequest {
            contents,
            system_instruction,
            generation_config,
            // H7: Convert ToolDefinition to Gemini functionDeclarations
            tools: if decision.is_none_or(|decision| decision.native_tools) {
                self.config.tools.as_ref().map(|tools| {
                    vec![GeminiToolDeclaration {
                        function_declarations: tools
                            .iter()
                            .map(|td| GeminiFunctionDeclaration {
                                name: td.function.name.clone(),
                                description: td.function.description.clone(),
                                parameters: td.function.parameters.clone(),
                            })
                            .collect(),
                    }]
                })
            } else {
                None
            },
            // H7: Convert tool_choice to Gemini function_calling_config
            cached_content: if decision.is_none_or(|decision| decision.prompt_cache) {
                self.config.cached_content.clone()
            } else {
                None
            },
            tool_config: if decision.is_none_or(|decision| decision.native_tools) {
                self.config.tool_choice.as_ref().map(|choice| {
                    let mode = match choice.as_str() {
                        "none" => "NONE",
                        "any" => "ANY",
                        _ => "AUTO",
                    };
                    GeminiToolConfig {
                        function_calling_config: GeminiFunctionCallingConfig {
                            mode: mode.to_string(),
                        },
                    }
                })
            } else {
                None
            },
        }
    }

    /// Parses a Gemini API response into an LLMResult
    fn parse_response(
        &self,
        response: GeminiResponse,
        model: &str,
    ) -> Result<LLMResult, GeminiError> {
        // Check the safety feedback
        if let Some(feedback) = &response.prompt_feedback {
            if let Some(block_reason) = feedback.get("blockReason").and_then(|v| v.as_str()) {
                return Err(GeminiError::SafetyBlock(block_reason.to_string()));
            }
        }

        let candidates = response.candidates.ok_or(GeminiError::NoResponse)?;
        let candidate = candidates
            .into_iter()
            .next()
            .ok_or(GeminiError::NoResponse)?;

        let content = candidate.content.ok_or(GeminiError::NoResponse)?;
        let finish_reason = candidate.finish_reason;

        let mut text_parts = String::new();
        let mut thinking = String::new();
        let mut tool_calls: Vec<lc_core::tools::ToolCall> = Vec::new();
        // M5 (0.27.x): `call_{name}` alone is not unique — a model that calls the
        // same function twice in one response yields duplicate ids, which breaks
        // downstream id-based correlation. Append an incrementing per-call index.
        let mut call_index = 0usize;

        for part in content.parts {
            // M-9: `thought: true` parts carry chain-of-thought; surface them
            // as `thinking_content` instead of polluting the visible reply.
            if part.thought == Some(true) {
                if let Some(text) = part.text {
                    thinking.push_str(&text);
                }
            } else if let Some(text) = part.text {
                text_parts.push_str(&text);
            }
            // H7: Parse functionCall parts into ToolCall
            if let Some(fc) = part.function_call {
                let args_str = fc.args.unwrap_or(serde_json::json!({})).to_string();
                // M5: unique id per call (`call_{name}_{index}`).
                let id = format!("call_{}_{}", fc.name, call_index);
                call_index += 1;
                tool_calls.push(
                    lc_core::tools::ToolCall::builder(id)
                        .name(fc.name)
                        .arguments(args_str)
                        .build(),
                );
            }
        }

        let token_usage = response.usage_metadata.map(|u| TokenUsage {
            prompt_tokens: u.prompt_token_count.unwrap_or(0) as usize,
            completion_tokens: u.candidates_token_count.unwrap_or(0) as usize,
            total_tokens: u.total_token_count.unwrap_or(0) as usize,
            ..TokenUsage::default()
        });

        Ok(LLMResult {
            content: text_parts,
            model: model.to_string(),
            token_usage,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            thinking_content: if thinking.is_empty() {
                None
            } else {
                Some(thinking)
            },
            finish_reason,
        })
    }

    /// Internal call: sends the request to the Gemini API
    async fn chat_internal(&self, messages: Vec<Message>) -> Result<LLMResult, GeminiError> {
        let prepared = self.prepare_request(messages, false)?;
        self.chat_prepared(prepared.messages, prepared.decision)
            .await
    }

    async fn chat_prepared(
        &self,
        messages: Vec<Message>,
        decision: Option<CapabilityDecision>,
    ) -> Result<LLMResult, GeminiError> {
        let url = format!(
            "{}/models/{}:generateContent",
            self.config.base_url, self.config.model
        );

        // B7: inline http(s) media through the SSRF guard, allow gs:// through,
        // and reject unsupported schemes/types before building the request.
        let mut messages = messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Gemini)
            .await
            .map_err(|e| GeminiError::ApiError(e.to_string()))?;
        // The unified HTTP layer takes a `serde_json::Value`; serialize the
        // typed request at the boundary.
        let request_body =
            serde_json::to_value(self.build_request_with_decision(messages, decision.as_ref()))
                .map_err(|e| {
                    GeminiError::ParseError(format!("failed to serialize Gemini request: {e}"))
                })?;

        // 0.22.0 audit fix (H-P2): retry transient failures (429/5xx/network).
        // A14: non-idempotent POST — the unified client's default
        // `PreDispatchOnly` mode forbids replaying a possibly-dispatched
        // request (at-most-once billing).
        let response = self
            .http_api
            .post_json_with(&url, &request_body, self.request_options().await?)
            .await
            .map_err(Self::map_http_error)?;

        let gemini_response: GeminiResponse =
            serde_json::from_str(&response.body).map_err(|e| {
                // 0.22.0 C6 fix: char-boundary truncation.
                let preview: String = response.body.chars().take(200).collect();
                GeminiError::ParseError(format!("{} - body: {}", e, preview))
            })?;

        self.parse_response(gemini_response, &self.config.model)
    }

    /// Streaming call (no cancellation token; the trait paths use
    /// [`Self::stream_chat_internal_with_cancel`]).
    #[allow(dead_code)] // in-crate tests still call the no-token variant
    async fn stream_chat_internal(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, GeminiError>> + Send>>, GeminiError>
    {
        self.stream_chat_internal_with_cancel(messages, None).await
    }

    /// Streaming call
    async fn stream_chat_internal_with_cancel(
        &self,
        messages: Vec<Message>,
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, GeminiError>> + Send>>, GeminiError>
    {
        // §4: fail fast on an empty key, mirroring the non-streaming path.
        let opts = self.request_options().await?;
        // 0.25.0: the documented SSE media selector is `alt=sse`. The older
        // `alt=event-stream` value is not the public contract and some Gemini
        // endpoints answer it with the non-SSE JSON array framing, which the
        // SSE byte framer cannot parse.
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.config.base_url, self.config.model
        );

        // B7: same media resolution as the non-streaming path.
        let prepared = self.prepare_request(messages, true)?;

        // Streaming fallback: return the complete answer as one chunk.
        if !prepared.streaming(true) {
            let result = self
                .chat_prepared(prepared.messages, prepared.decision.clone())
                .await?;
            return Ok(crate::capability::single_chunk_stream(result));
        }

        let mut messages = prepared.messages;
        crate::media::resolve_message_media(&mut messages, crate::media::MediaPolicy::Gemini)
            .await
            .map_err(|e| GeminiError::ApiError(e.to_string()))?;
        // The unified HTTP layer takes a `serde_json::Value`; serialize the
        // typed request at the boundary.
        let request_body = serde_json::to_value(
            self.build_request_with_decision(messages, prepared.decision.as_ref()),
        )
        .map_err(|e| GeminiError::ParseError(format!("failed to serialize Gemini request: {e}")))?;

        let byte_stream = self
            .http_sse
            .open_sse(&url, Some(&request_body), opts)
            .await
            .map_err(Self::map_http_error)?;
        // 0.22.0 C1: byte-level framer — complete events are decoded to UTF-8,
        // so CJK characters split across TCP chunks are never lossy-torn.
        let sse_buffer = Arc::new(Mutex::new(SseByteFramer::new()));
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<StreamChunk, GeminiError>>(64);

        let buffer_clone = sse_buffer.clone();
        tokio::spawn(async move {
            use futures_util::StreamExt;

            let mut byte_stream = byte_stream;
            // CORE-05: race the read against caller cancellation; returning
            // drops the response and closes the connection.
            // A10: mirror the OpenAI A12 terminal guard. Gemini terminates a
            // stream with a `usageMetadata` chunk (and a candidate `finishReason`).
            // If the connection closes first (proxy reset, server crash, timeout),
            // the streamed text is a truncated prefix — report it as an error
            // rather than silently returning a partial answer as complete.
            let mut saw_terminal = false;
            // M5 (0.27.x): unique synthesized tool-call ids across the stream —
            // `call_{name}` alone collides when the same function is called twice.
            let mut call_index = 0usize;
            // The finish reason arrives on the candidate chunk; hold it so the
            // terminal usage chunk (or a dedicated trailing chunk) carries it.
            let mut finish_reason: Option<String> = None;
            let mut finish_reason_emitted = false;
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
                    // Extract complete events from the byte-level framer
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
                        let _ = tx.send(Err(GeminiError::HttpError(msg))).await;
                        return;
                    }

                    for event_text in events {
                        for line in event_text.lines() {
                            let line = line.trim();
                            if !line.starts_with("data:") {
                                continue;
                            }

                            // Tolerate both "data: {...}" and "data:{...}"
                            let data = line.trim_start_matches("data:").trim();
                            if data == "[DONE]" {
                                continue;
                            }

                            match serde_json::from_str::<GeminiResponse>(data) {
                                Ok(resp) => {
                                    if let Some(candidates) = resp.candidates {
                                        for candidate in candidates {
                                            // A10: a `finishReason` marks the terminal chunk —
                                            // the model signalled the end of generation.
                                            if let Some(reason) = candidate.finish_reason {
                                                finish_reason = Some(reason);
                                                saw_terminal = true;
                                            }
                                            if let Some(content) = candidate.content {
                                                for part in content.parts {
                                                    // M-9: previously only `part.text` was
                                                    // forwarded — functionCall deltas were
                                                    // dropped, so streaming agent runs never saw
                                                    // tool calls. Now emit tool calls and
                                                    // thought (chain-of-thought) parts too.
                                                    if let Some(fc) = part.function_call {
                                                        let args_str = fc
                                                            .args
                                                            .unwrap_or(serde_json::json!({}))
                                                            .to_string();
                                                        // M5: unique id per call.
                                                        let id = format!(
                                                            "call_{}_{}",
                                                            fc.name, call_index
                                                        );
                                                        call_index += 1;
                                                        let call =
                                                            lc_core::tools::ToolCall::builder(id)
                                                                .name(fc.name)
                                                                .arguments(args_str)
                                                                .build();
                                                        if tx
                                                            .send(Ok(StreamChunk {
                                                                text: String::new(),
                                                                thinking_content: None,
                                                                token_usage: None,
                                                                tool_calls: Some(vec![call]),
                                                                finish_reason: None,
                                                            }))
                                                            .await
                                                            .is_err()
                                                        {
                                                            return;
                                                        }
                                                    } else if part.thought == Some(true) {
                                                        if let Some(text) = part.text {
                                                            if tx
                                                                .send(Ok(StreamChunk {
                                                                    text: String::new(),
                                                                    thinking_content: Some(text),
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
                                                    } else if let Some(text) = part.text {
                                                        if tx
                                                            .send(Ok(StreamChunk::new(text)))
                                                            .await
                                                            .is_err()
                                                        {
                                                            return;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // Gemini carries usageMetadata on the last chunk; if present,
                                    // emit a usage chunk so the streaming path gets the whole call's usage
                                    // and treat it as a terminal marker (A10).
                                    if let Some(usage) = resp.usage_metadata {
                                        saw_terminal = true;
                                        let token_usage = TokenUsage {
                                            prompt_tokens: usage.prompt_token_count.unwrap_or(0)
                                                as usize,
                                            completion_tokens: usage
                                                .candidates_token_count
                                                .unwrap_or(0)
                                                as usize,
                                            total_tokens: usage.total_token_count.unwrap_or(0)
                                                as usize,
                                            ..TokenUsage::default()
                                        };
                                        let usage_chunk = StreamChunk {
                                            thinking_content: None,
                                            text: String::new(),
                                            token_usage: Some(token_usage),
                                            tool_calls: None,
                                            finish_reason: finish_reason.clone(),
                                        };
                                        finish_reason_emitted = finish_reason.is_some();
                                        if tx.send(Ok(usage_chunk)).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                Err(e) => {
                                    // A malformed datum is not skippable: a later
                                    // terminal marker would make a truncated reply look
                                    // complete. Surface it and terminate the stream.
                                    let _ = tx
                                        .send(Err(GeminiError::StreamInterrupted(format!(
                                            "unparseable streaming event: {e}; data: {}",
                                            truncate_at_char_boundary(data, 200)
                                        ))))
                                        .await;
                                    return;
                                }
                            }
                        }
                    }
                } else if let Err(e) = chunk_result {
                    // 0.22.0 (audit Medium): transport errors mid-stream no longer
                    // end the stream silently.
                    let _ = tx.send(Err(GeminiError::HttpError(e.to_string()))).await;
                    return;
                }
            }
            // A10: the byte stream ended without any terminal marker (usageMetadata or
            // finishReason). What was sent so far is a truncated prefix, not a complete
            // answer — surface the interruption instead of completing normally.
            if !saw_terminal {
                let _ = tx
                    .send(Err(GeminiError::StreamInterrupted(
                        "connection closed before usageMetadata or finishReason".to_string(),
                    )))
                    .await;
                return;
            }
            // A provider that reported a finish reason but no usage metadata
            // never emitted a terminal chunk — emit the reason on its own so
            // streaming callers see the same terminal fact as buffered ones.
            if !finish_reason_emitted {
                if let Some(reason) = finish_reason {
                    let _ = tx
                        .send(Ok(StreamChunk {
                            text: String::new(),
                            thinking_content: None,
                            token_usage: None,
                            tool_calls: None,
                            finish_reason: Some(reason),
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
impl Runnable<Vec<Message>, LLMResult> for GeminiChat {
    type Error = GeminiError;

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
        let model = self.config.model.clone();
        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config.as_ref().and_then(|c| c.cancellation_token.clone());
        let token_stream = effective
            .stream_chat_internal_with_cancel(input, cancel)
            .await?;

        // C1 fix: true streaming — emit one LLMResult per token,
        // matching OpenAI/Ollama/Anthropic behavior.
        let stream = token_stream.map(move |token_result| match token_result {
            Ok(chunk) => Ok(LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                // M-9: forward tool calls and thinking surfaced by the streaming
                // layer instead of hardcoding them away.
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
impl BaseLanguageModel<Vec<Message>, LLMResult> for GeminiChat {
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
        self.config.max_output_tokens
    }

    fn with_temperature(mut self, temp: f32) -> Self {
        self.config.temperature = Some(temp);
        self
    }

    fn with_max_tokens(mut self, max: usize) -> Self {
        self.config.max_output_tokens = Some(max);
        self
    }
}

#[async_trait]
impl BaseChatModel for GeminiChat {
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

/// Method for structured output calls via Gemini function calling.
pub struct GeminiStructuredOutputMethod<T: DeserializeOwned + JsonSchema> {
    config: GeminiConfig,
    http: HttpClient,
    _phantom: PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> GeminiStructuredOutputMethod<T> {
    /// Invokes the model and parses the result as the structured type.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, GeminiError> {
        let chat = GeminiChat {
            config: self.config.clone(),
            http_api: self.http.clone(),
            http_sse: crate::provider_http::provider_sse_client(),
        };

        let result = chat.chat_internal(messages).await?;
        let structured = StructuredOutput::<T>::new(result);
        structured
            .parse()
            .map_err(|e| GeminiError::ParseError(e.to_string()))
    }
}
