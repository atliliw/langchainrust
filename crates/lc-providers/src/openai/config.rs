// lc-providers/src/openai/config.rs
//! OpenAI configuration types

use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::tools::ToolDefinition;
use lc_core::{PromptCache, SensitiveString};
use std::env;
use std::sync::Arc;

use crate::openai::response_format::ResponseFormat;
use crate::ProviderError;

/// A **non-exhaustive** hint list of current OpenAI model ids (B5, v0.22.4).
///
/// The `model` field accepts any string, so newer ids work without a crate
/// upgrade; this list only documents the 2025–2026 flagship line.
pub const OPENAI_MODELS: [&str; 6] = [
    "gpt-5",       // GPT-5 flagship
    "gpt-5-mini",  // GPT-5 balanced tier
    "gpt-4o",      // GPT-4o
    "gpt-4o-mini", // GPT-4o mini
    "o3",          // reasoning
    "o4-mini",     // small reasoning
];

/// Returns `true` for the OpenAI **reasoning** model family (0.26.0 M6).
///
/// The o-series (`o1`, `o3`, `o4`, `o5` and their previews / fine-tunes such
/// as `o1-preview`, `o3-mini`, `o4-mini`, `o5-2026-xx`) reject `max_tokens`
/// and only accept the newer `max_completion_tokens` sampling knob — sending
/// `max_tokens` to one is a hard 400. Detection is by the shared `o<digit>`
/// id prefix, which is more future-proof than a growing finite list: it covers
/// every current and likely next o-series id, including fine-tunes and dated
/// variants, without needing a crate upgrade. Non-reasoning ids (`gpt-*`,
/// `gpt-4o*`, custom fine-tunes) are untouched and keep `max_tokens`.
pub fn is_openai_reasoning_model(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let mut chars = model.chars();
    // o-series (`o1`, `o3-mini`, `o4-*`, …) and the GPT-5 family are both
    // reasoning families: they reject `max_tokens` and expect
    // `max_completion_tokens`.
    matches!((chars.next(), chars.next()), (Some('o'), Some(c)) if c.is_ascii_digit())
        || model.starts_with("gpt-5")
}

/// OpenAI configuration
#[derive(Clone)]
pub struct OpenAIConfig {
    /// OpenAI API key.
    ///
    /// Held as a [`SensitiveString`] so `Debug`/`Display` can never render it;
    /// read the plaintext only via
    /// [the secret accessor](lc_core::SensitiveString::expose_secret).
    pub api_key: SensitiveString,
    /// Base URL of the OpenAI-compatible API endpoint.
    pub base_url: String,
    /// Model name to use for chat completions.
    pub model: String,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate.
    pub max_tokens: Option<usize>,
    /// Reasoning effort (v0.27.0 T2 `reasoning_effort` 暴露): sends the
    /// `reasoning_effort` request field for the o-series / gpt-5 reasoning
    /// family. Accepted values: `"minimal" | "low" | "medium" | "high"`. `None`
    /// omits the field and lets the provider use its default.
    pub reasoning_effort: Option<String>,
    /// Request Fast processing on supported Chat Completions models. This
    /// tier can incur additional charges. Defaults to omitting `service_tier`.
    pub fast_mode: bool,
    /// Request per-token log-probabilities with this many alternatives
    /// (`logprobs: true` + `top_logprobs: n`). Used by logprob-based verifiers;
    /// `None` keeps the request byte-identical to the non-logprob path.
    pub top_logprobs: Option<usize>,
    /// Nucleus sampling probability mass.
    pub top_p: Option<f32>,
    /// Frequency penalty applied to repeated tokens.
    pub frequency_penalty: Option<f32>,
    /// Presence penalty applied to already-seen tokens.
    pub presence_penalty: Option<f32>,
    /// Whether to stream responses.
    pub streaming: bool,
    /// Organization ID for the API request.
    pub organization: Option<String>,
    /// Tool definitions for function calling.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool choice strategy (e.g. "auto" or a function name).
    pub tool_choice: Option<String>,
    /// Response format constraint (0.21.0 S3.1): engine-side structured output
    /// (`json_object` / `json_schema`). `None` keeps the default text mode.
    pub response_format: Option<ResponseFormat>,
    /// B5: additional HTTP headers attached to every request (e.g. OpenRouter
    /// attribution headers, tenant headers on private gateways).
    pub extra_headers: Vec<(String, String)>,
    /// B5: whether to send the `Authorization: Bearer` header. Keyless local
    /// endpoints (LM Studio, vLLM, Ollama's OpenAI shim) set this to `false`.
    pub send_auth: bool,
    /// Provider-agnostic prompt-cache request (see [`lc_core::PromptCache`]).
    ///
    /// OpenAI caches automatically, so only
    /// [the cache key](lc_core::PromptCache::key) is mapped — it becomes the request's
    /// `prompt_cache_key`, routing related requests to the same cache bucket.
    /// The `ttl` and last-message breakpoint settings have no OpenAI
    /// equivalent and are silently ignored. `None` (default) omits the field
    /// and keeps OpenAI's prefix-keyed default.
    pub prompt_cache: Option<PromptCache>,
    /// Optional request-time credential resolver (0.37.0 F04). When set and
    /// `send_auth` is true, the auth layer resolves a short-lived credential
    /// for `"openai"` instead of using `api_key`.
    pub credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
    /// Declared model capabilities. `None` keeps the legacy behavior under
    /// [`CapabilityEnforcement::WhenDeclared`].
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy applied when a declared capability is missing.
    pub capability_policy: CapabilityPolicy,
    /// When the request path checks capabilities.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer receiving one event per checked request.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
    /// Provider slug used in capability errors and observer events
    /// (`"openai"` for the native client, `"deepseek"` etc. for wrappers).
    pub provider_slug: String,
}

impl std::fmt::Debug for OpenAIConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13: the API key field is a `SensitiveString`, whose own `Debug`
        // renders `***` — the secret cannot reach this output.
        f.debug_struct("OpenAIConfig")
            .field("api_key", &self.api_key)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("fast_mode", &self.fast_mode)
            .field("top_p", &self.top_p)
            .field("frequency_penalty", &self.frequency_penalty)
            .field("presence_penalty", &self.presence_penalty)
            .field("streaming", &self.streaming)
            .field("organization", &self.organization)
            .field("tools", &self.tools)
            .field("tool_choice", &self.tool_choice)
            .field("response_format", &self.response_format)
            .field("extra_headers", &self.extra_headers)
            .field("send_auth", &self.send_auth)
            .field("prompt_cache", &self.prompt_cache)
            .field("capabilities", &self.capabilities)
            .field("capability_policy", &self.capability_policy)
            .field("capability_enforcement", &self.capability_enforcement)
            .field(
                "capability_observer",
                &self.capability_observer.as_ref().map(|_| "<observer>"),
            )
            .field("provider_slug", &self.provider_slug)
            .finish()
    }
}

impl Default for OpenAIConfig {
    fn default() -> Self {
        Self {
            api_key: SensitiveString::default(),
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-3.5-turbo".to_string(),
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            fast_mode: false,
            top_logprobs: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            streaming: false,
            organization: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            extra_headers: Vec::new(),
            send_auth: true,
            prompt_cache: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
            provider_slug: "openai".to_string(),
        }
    }
}

impl OpenAIConfig {
    /// Create new configuration
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SensitiveString::new(api_key),
            ..Default::default()
        }
    }

    /// Create configuration from environment variables, returning Result
    ///
    /// Environment variables:
    /// - `OPENAI_API_KEY`: API key (required)
    /// - `OPENAI_BASE_URL`: API endpoint (optional, default: <https://api.openai.com/v1>)
    /// - `OPENAI_MODEL`: Model name (optional, default: gpt-3.5-turbo)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let api_key = env::var("OPENAI_API_KEY").map_err(|_| {
            ProviderError::Config("OPENAI_API_KEY environment variable not set".to_string())
        })?;

        let base_url =
            env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".to_string());

        let model = env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-3.5-turbo".to_string());

        Ok(Self {
            api_key: SensitiveString::new(api_key),
            base_url,
            model,
            ..Self::default()
        })
    }

    /// Set model
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set base URL
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Requests per-token log-probabilities with `n` alternatives.
    pub fn with_top_logprobs(mut self, n: usize) -> Self {
        self.top_logprobs = Some(n);
        self
    }

    /// Set temperature
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Set max tokens
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Opt into OpenAI Fast processing for chat completions.
    pub fn with_fast_mode(mut self, enabled: bool) -> Self {
        self.fast_mode = enabled;
        self
    }

    /// Set the `reasoning_effort` sampling knob (v0.27.0 T2). Pass one of
    /// `"minimal" | "low" | "medium" | "high"` for the o-series / gpt-5 reasoning
    /// family; the value is forwarded verbatim into the request body.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Enable streaming
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// Set organization ID
    pub fn with_organization(mut self, org: impl Into<String>) -> Self {
        self.organization = Some(org.into());
        self
    }

    /// Set tool definitions for function calling.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Set tool choice strategy.
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.tool_choice = Some(choice.into());
        self
    }

    /// Set the response format constraint (0.21.0 S3.1).
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    /// Sets the provider-agnostic prompt-cache request (see [`PromptCache`]).
    ///
    /// OpenAI caching is automatic; only [`PromptCache::key`] is sent (as
    /// `prompt_cache_key`). `ttl` and the last-message breakpoint are ignored
    /// because OpenAI exposes no equivalent knob.
    pub fn with_prompt_cache(mut self, cache: PromptCache) -> Self {
        self.prompt_cache = Some(cache);
        self
    }

    /// Convenience for the common OpenAI case: route this request to a named
    /// cache bucket via `prompt_cache_key`.
    ///
    /// Equivalent to
    /// `with_prompt_cache(PromptCache::new().with_key(key))`.
    pub fn with_prompt_cache_key(self, key: impl Into<String>) -> Self {
        self.with_prompt_cache(PromptCache::new().with_key(key))
    }

    /// Sets an engine-side structured-output constraint from a raw JSON Schema.
    ///
    /// Unlike [OpenAI's JSON-schema output](crate::OpenAIChat::with_json_schema_output)
    /// this needs no Rust type: the caller passes the schema it already has.
    /// When the schema requests strict mode, it is normalized for OpenAI
    /// (`additionalProperties: false`, every property required) before being
    /// sent.
    pub fn with_json_schema(mut self, output: lc_core::JsonSchemaOutput) -> Self {
        self.response_format = Some(crate::openai::response_format::ResponseFormat::from_output(
            output,
        ));
        self
    }

    /// B5: append an extra HTTP header sent on every request.
    pub fn with_extra_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    /// B5: append multiple extra HTTP headers sent on every request.
    pub fn with_extra_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.extra_headers.extend(headers);
        self
    }

    /// B5: control whether the `Authorization: Bearer` header is sent.
    ///
    /// Set to `false` for keyless local OpenAI-compatible endpoints
    /// (LM Studio, vLLM, Ollama's `/v1` shim).
    pub fn with_send_auth(mut self, send_auth: bool) -> Self {
        self.send_auth = send_auth;
        self
    }

    /// Declares which capabilities this model supports.
    ///
    /// Under the default [`CapabilityEnforcement::WhenDeclared`], a declaration
    /// makes the request path check it before any HTTP call; without one the
    /// pre-0.33 behavior is kept.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Sets the fallback policy applied to unsupported declared capabilities.
    pub fn with_capability_policy(mut self, policy: CapabilityPolicy) -> Self {
        self.capability_policy = policy;
        self
    }

    /// Selects when capabilities are checked.
    pub fn with_capability_enforcement(mut self, enforcement: CapabilityEnforcement) -> Self {
        self.capability_enforcement = enforcement;
        self
    }

    /// Attaches an observer that receives one structured event per checked
    /// request.
    pub fn with_capability_observer(mut self, observer: Arc<dyn CapabilityObserver>) -> Self {
        self.capability_observer = Some(observer);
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

    /// Sets the provider slug used in capability errors and events.
    pub fn with_provider_slug(mut self, slug: impl Into<String>) -> Self {
        self.provider_slug = slug.into();
        self
    }

    /// Fills `capabilities` from a [the model registry](lc_core::ModelRegistry).
    ///
    /// Exact model entries win, then the provider default. An undeclared model
    /// leaves `capabilities` untouched (unknown never means "supports all").
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        let check = registry.check(&self.provider_slug, &self.model, &[]);
        if check.declared {
            self.capabilities = Some(check.capabilities);
        }
        self
    }
}

#[cfg(test)]
mod tests {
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
    fn test_from_env_result_ok_when_key_set() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = save_and_set("OPENAI_API_KEY", "test-key-123");
        let result = OpenAIConfig::from_env_result();
        assert!(result.is_ok());
        assert_eq!(result.unwrap().api_key.expose_secret(), "test-key-123");
        restore("OPENAI_API_KEY", old);
    }

    #[test]
    fn test_from_env_result_err_when_key_missing() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = env::var("OPENAI_API_KEY").ok();
        env::remove_var("OPENAI_API_KEY");
        let result = OpenAIConfig::from_env_result();
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("OPENAI_API_KEY"));
        restore("OPENAI_API_KEY", old);
    }

    #[test]
    fn test_from_env_result_uses_optional_vars() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old_key = save_and_set("OPENAI_API_KEY", "key");
        let old_url = save_and_set("OPENAI_BASE_URL", "https://custom.api.com/v1");
        let old_model = save_and_set("OPENAI_MODEL", "gpt-4");
        let config = OpenAIConfig::from_env_result().unwrap();
        assert_eq!(config.base_url, "https://custom.api.com/v1");
        assert_eq!(config.model, "gpt-4");
        restore("OPENAI_API_KEY", old_key);
        restore("OPENAI_BASE_URL", old_url);
        restore("OPENAI_MODEL", old_model);
    }

    #[test]
    fn test_debug_redacts_api_key() {
        let config = OpenAIConfig::new("sk-my-secret-key-123");
        let debug = format!("{:?}", config);
        assert!(
            !debug.contains("sk-my-secret-key-123"),
            "Debug output must not contain the raw API key"
        );
        assert!(debug.contains("***"));
    }

    #[test]
    fn test_from_env_result_uses_defaults_for_optional_vars() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old_key = save_and_set("OPENAI_API_KEY", "key");
        let old_url = env::var("OPENAI_BASE_URL").ok();
        env::remove_var("OPENAI_BASE_URL");
        let old_model = env::var("OPENAI_MODEL").ok();
        env::remove_var("OPENAI_MODEL");
        let config = OpenAIConfig::from_env_result().unwrap();
        assert_eq!(config.base_url, "https://api.openai.com/v1");
        assert_eq!(config.model, "gpt-3.5-turbo");
        restore("OPENAI_API_KEY", old_key);
        restore("OPENAI_BASE_URL", old_url);
        restore("OPENAI_MODEL", old_model);
    }

    /// 0.27.0 T2: the `with_reasoning_effort` builder stores the knob and the
    /// default omits it.
    #[test]
    fn test_reasoning_effort_builder_and_default() {
        assert!(OpenAIConfig::new("k").reasoning_effort.is_none());
        let config = OpenAIConfig::new("k").with_reasoning_effort("medium");
        assert_eq!(config.reasoning_effort.as_deref(), Some("medium"));
    }

    /// T3: the API key is stored as a `SensitiveString`, so neither `Debug`
    /// nor `Display` on the config can render the plaintext.
    #[test]
    fn api_key_is_held_in_a_sensitive_string() {
        let config = OpenAIConfig::new("sk-live-abcdef");
        assert_eq!(config.api_key.expose_secret(), "sk-live-abcdef");
        assert_eq!(format!("{}", config.api_key), "***");
        let debug = format!("{config:?}");
        assert!(!debug.contains("sk-live-abcdef"), "leaked: {debug}");
        assert!(debug.contains("SensitiveString(***)"), "got: {debug}");
    }

    /// T3 (task B): `with_prompt_cache_key` stores the key for
    /// `prompt_cache_key` emission; the default omits it.
    #[test]
    fn prompt_cache_key_builder_and_default() {
        assert!(OpenAIConfig::new("k").prompt_cache.is_none());
        let config = OpenAIConfig::new("k").with_prompt_cache_key("tenant-42");
        assert_eq!(config.prompt_cache.unwrap().key(), Some("tenant-42"));
    }

    /// T3 (task B): `with_json_schema` accepts a raw schema and wires it into
    /// `response_format`.
    #[test]
    fn with_json_schema_sets_response_format_from_raw_schema() {
        let output = lc_core::JsonSchemaOutput::new(
            "person",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        let config = OpenAIConfig::new("k").with_json_schema(output);
        let format = config.response_format.expect("response_format set");
        let value = serde_json::to_value(format).unwrap();
        assert_eq!(value["type"], "json_schema");
        assert_eq!(value["json_schema"]["name"], "person");
    }
}
