// lc-providers/src/openai_compatible/config.rs
//! Configuration for the generic OpenAI-compatible chat client (B5, v0.22.4).
//!
//! Every endpoint speaking the OpenAI Chat Completions protocol is reached
//! through one config type: hosted routers ([`GROQ_BASE_URL`],
//! [`OPENROUTER_BASE_URL`], [`XAI_BASE_URL`]) as well as self-hosted/private
//! deployments (vLLM, LM Studio, SGLang, Ollama's `/v1` shim, internal
//! gateways). The model string is always free-form — new provider flagship
//! models need no framework upgrade.

use crate::error::ProviderError;
use crate::openai::OpenAIConfig;
use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::{PromptCache, SensitiveString};
use std::env;
use std::sync::Arc;

/// Generic endpoint label used when no preset is selected.
pub(crate) const LABEL_GENERIC: &str = "openai-compatible";
/// Groq endpoint label (surfaced in [the provider error type](crate::ProviderError)).
pub(crate) const LABEL_GROQ: &str = "groq";
/// OpenRouter endpoint label.
pub(crate) const LABEL_OPENROUTER: &str = "openrouter";
/// xAI endpoint label.
pub(crate) const LABEL_XAI: &str = "xai";

/// Groq OpenAI-compatible endpoint.
pub const GROQ_BASE_URL: &str = "https://api.groq.com/openai/v1";
/// OpenRouter OpenAI-compatible endpoint.
pub const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// xAI (Grok) OpenAI-compatible endpoint.
pub const XAI_BASE_URL: &str = "https://api.x.ai/v1";

/// Default model for the Groq preset (their long-lived production ID).
pub const DEFAULT_GROQ_MODEL: &str = "llama-3.3-70b-versatile";
/// Default model for the xAI preset.
pub const DEFAULT_XAI_MODEL: &str = "grok-4";

/// A **non-exhaustive** hint list of Groq production model IDs.
///
/// The `model` field accepts any string the endpoint serves; check the
/// provider's docs for the current list.
pub const GROQ_MODELS: [&str; 6] = [
    "llama-3.3-70b-versatile",                   // general-purpose 70B
    "llama-3.1-8b-instant",                      // fast 8B
    "openai/gpt-oss-120b",                       // open-weight GPT-OSS 120B
    "openai/gpt-oss-20b",                        // open-weight GPT-OSS 20B
    "meta-llama/llama-4-scout-17b-16e-instruct", // Llama 4 Scout
    "moonshotai/kimi-k2-instruct",               // Kimi K2
];

/// A **non-exhaustive** hint list of xAI (Grok) model IDs.
pub const XAI_MODELS: [&str; 4] = [
    "grok-4",      // Grok 4 flagship
    "grok-4-fast", // Grok 4 fast tier
    "grok-3",      // Grok 3
    "grok-3-mini", // Grok 3 mini
];

/// Together AI OpenAI-compatible endpoint.
pub const TOGETHER_BASE_URL: &str = "https://api.together.xyz/v1";
/// Fireworks AI OpenAI-compatible endpoint.
pub const FIREWORKS_BASE_URL: &str = "https://api.fireworks.ai/inference/v1";
/// HuggingFace Inference router (OpenAI-compatible).
pub const HUGGINGFACE_BASE_URL: &str = "https://router.huggingface.co/v1";
/// llama.cpp server default endpoint (keyless).
pub const LLAMA_CPP_BASE_URL: &str = "http://127.0.0.1:8080/v1";
/// Vertex AI OpenAI-compatible endpoint template (project/location placeholders).
pub const VERTEX_DEFAULT_BASE_URL: &str = "https://us-central1-aiplatform.googleapis.com/v1/projects/PROJECT/locations/us-central1/endpoints/openapi";

/// Default Together model.
pub const DEFAULT_TOGETHER_MODEL: &str = "meta-llama/Llama-3.3-70B-Instruct-Turbo";
/// Default Fireworks model.
pub const DEFAULT_FIREWORKS_MODEL: &str = "accounts/fireworks/models/llama-v3p3-70b-instruct";
/// Default HuggingFace router model.
pub const DEFAULT_HUGGINGFACE_MODEL: &str = "meta-llama/Llama-3.3-70B-Instruct";
/// Default llama.cpp model id (the server serves whatever was loaded).
pub const DEFAULT_LLAMA_CPP_MODEL: &str = "local-model";
/// Default Vertex Gemini model.
pub const DEFAULT_VERTEX_MODEL: &str = "google/gemini-2.5-flash";

/// Non-exhaustive Together model hints.
pub const TOGETHER_MODELS: [&str; 3] = [
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "Qwen/Qwen2.5-72B-Instruct-Turbo",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
];
/// Non-exhaustive Fireworks model hints.
pub const FIREWORKS_MODELS: [&str; 3] = [
    "accounts/fireworks/models/llama-v3p3-70b-instruct",
    "accounts/fireworks/models/qwen2p5-72b-instruct",
    "accounts/fireworks/models/deepseek-v3",
];
/// Non-exhaustive HuggingFace router model hints.
pub const HUGGINGFACE_MODELS: [&str; 3] = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "deepseek-ai/DeepSeek-V3",
];
/// Non-exhaustive Vertex Gemini model hints.
pub const VERTEX_MODELS: [&str; 3] = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "google/gemini-2.0-flash",
];

/// Together endpoint label.
pub(crate) const LABEL_TOGETHER: &str = "together";
/// Fireworks endpoint label.
pub(crate) const LABEL_FIREWORKS: &str = "fireworks";
/// HuggingFace endpoint label.
pub(crate) const LABEL_HUGGINGFACE: &str = "huggingface";
/// llama.cpp endpoint label.
pub(crate) const LABEL_LLAMA_CPP: &str = "llama-cpp";
/// Vertex endpoint label.
pub(crate) const LABEL_VERTEX: &str = "vertex";

/// Builds the Vertex AI OpenAI-compatible base URL for a project/location.
pub fn vertex_base_url(project: &str, location: &str) -> String {
    format!(
        "https://{location}-aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/endpoints/openapi"
    )
}

/// Configuration for a generic OpenAI-compatible chat endpoint.
///
/// Construct either explicitly for a private/self-hosted endpoint
/// ([`OpenAICompatibleConfig::new`], keyless by default — opt in with
/// [the API-key builder](Self::with_api_key)), or through a hosted preset
/// ([the Groq preset](Self::groq) / [the OpenRouter preset](Self::openrouter) /
/// [the xAI preset](Self::xai)).
#[derive(Clone)]
pub struct OpenAICompatibleConfig {
    /// Bearer token. `None` sends no `Authorization` header at all
    /// (keyless local servers).
    pub api_key: Option<SensitiveString>,
    /// Base URL ending at the `/v1`-style root; `/chat/completions` is appended.
    pub base_url: String,
    /// Free-form model id served by the endpoint.
    pub model: String,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate.
    pub max_tokens: Option<usize>,
    /// Nucleus sampling probability mass.
    pub top_p: Option<f32>,
    /// Additional HTTP headers on every request (tenant headers, attribution).
    pub extra_headers: Vec<(String, String)>,
    /// Endpoint label surfaced in errors (preset name, generic by default).
    pub(crate) provider: &'static str,
    /// Provider-agnostic prompt-cache request, forwarded to the underlying
    /// [`OpenAIConfig`] (only the cache key is meaningful on an
    /// OpenAI-compatible wire).
    pub(crate) prompt_cache: Option<PromptCache>,
    /// Declared model capabilities, forwarded to the underlying [`OpenAIConfig`].
    pub(crate) capabilities: Option<ModelCapabilities>,
    /// Fallback policy, forwarded to the underlying [`OpenAIConfig`].
    pub(crate) capability_policy: CapabilityPolicy,
    /// Capability check mode, forwarded to the underlying [`OpenAIConfig`].
    pub(crate) capability_enforcement: CapabilityEnforcement,
    /// Optional capability observer, forwarded to the underlying [`OpenAIConfig`].
    pub(crate) capability_observer: Option<Arc<dyn CapabilityObserver>>,
    /// Optional request-time credential resolver (0.37.0 F04).
    pub(crate) credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
}

impl std::fmt::Debug for OpenAICompatibleConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13 parity: never leak the token through `{:?}`.
        f.debug_struct("OpenAICompatibleConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("top_p", &self.top_p)
            .field("extra_headers", &self.extra_headers)
            .field("provider", &self.provider)
            .field("prompt_cache", &self.prompt_cache)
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

impl OpenAICompatibleConfig {
    /// Config for a custom (often self-hosted/private) endpoint.
    ///
    /// Keyless by default — many local servers ignore auth, and no
    /// `Authorization` header is sent until
    /// [the API-key builder](Self::with_api_key) is called.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            api_key: None,
            base_url: normalize_base_url(base_url.into()),
            model: model.into(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            extra_headers: Vec::new(),
            provider: LABEL_GENERIC,
            prompt_cache: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        }
    }

    /// Groq preset: `https://api.groq.com/openai/v1`.
    pub fn groq(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(GROQ_BASE_URL, model)
            .with_provider(LABEL_GROQ)
            .with_api_key(api_key)
    }

    /// OpenRouter preset: `https://openrouter.ai/api/v1`.
    ///
    /// `model` is a vendor-qualified id such as `"anthropic/claude-sonnet-4-5"`
    /// or `"openai/gpt-5"`.
    pub fn openrouter(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(OPENROUTER_BASE_URL, model)
            .with_provider(LABEL_OPENROUTER)
            .with_api_key(api_key)
    }

    /// xAI (Grok) preset: `https://api.x.ai/v1`.
    pub fn xai(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(XAI_BASE_URL, model)
            .with_provider(LABEL_XAI)
            .with_api_key(api_key)
    }

    /// Generic config from environment variables.
    ///
    /// - `OPENAI_COMPATIBLE_BASE_URL` (required)
    /// - `OPENAI_COMPATIBLE_MODEL` (required)
    /// - `OPENAI_COMPATIBLE_API_KEY` (optional; unset ⇒ keyless local endpoint)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let base_url = require_env("OPENAI_COMPATIBLE_BASE_URL")?;
        let model = require_env("OPENAI_COMPATIBLE_MODEL")?;
        let mut config = Self::new(base_url, model);
        if let Ok(key) = env::var("OPENAI_COMPATIBLE_API_KEY") {
            config = config.with_api_key(key);
        }
        Ok(config)
    }

    /// Groq preset from `GROQ_API_KEY` (+ optional `GROQ_MODEL`, `GROQ_BASE_URL`).
    pub fn groq_from_env() -> Result<Self, ProviderError> {
        let key = require_env("GROQ_API_KEY")?;
        let base_url = env::var("GROQ_BASE_URL").unwrap_or_else(|_| GROQ_BASE_URL.to_string());
        let model = env::var("GROQ_MODEL").unwrap_or_else(|_| DEFAULT_GROQ_MODEL.to_string());
        Ok(Self::groq(key, model).with_base_url(base_url))
    }

    /// OpenRouter preset from `OPENROUTER_API_KEY` + `OPENROUTER_MODEL`.
    ///
    /// Optional attribution: `OPENROUTER_SITE_URL`, `OPENROUTER_SITE_NAME`.
    pub fn openrouter_from_env() -> Result<Self, ProviderError> {
        let key = require_env("OPENROUTER_API_KEY")?;
        // OpenRouter has no sane default model — vendor/model is the user's choice.
        let model = require_env("OPENROUTER_MODEL")?;
        let mut config = Self::openrouter(key, model);
        if let Ok(site_url) = env::var("OPENROUTER_SITE_URL") {
            if let Ok(site_name) = env::var("OPENROUTER_SITE_NAME") {
                config = config.with_openrouter_attribution(site_url, site_name);
            }
        }
        Ok(config)
    }

    /// xAI preset from `XAI_API_KEY` (+ optional `XAI_MODEL`, `XAI_BASE_URL`).
    pub fn xai_from_env() -> Result<Self, ProviderError> {
        let key = require_env("XAI_API_KEY")?;
        let base_url = env::var("XAI_BASE_URL").unwrap_or_else(|_| XAI_BASE_URL.to_string());
        let model = env::var("XAI_MODEL").unwrap_or_else(|_| DEFAULT_XAI_MODEL.to_string());
        Ok(Self::xai(key, model).with_base_url(base_url))
    }

    /// Together AI preset: `https://api.together.xyz/v1`.
    pub fn together(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(TOGETHER_BASE_URL, model)
            .with_provider(LABEL_TOGETHER)
            .with_api_key(api_key)
    }

    /// Together preset from `TOGETHER_API_KEY` (+ optional base/model env).
    pub fn together_from_env() -> Result<Self, ProviderError> {
        let key = require_env("TOGETHER_API_KEY")?;
        let base_url =
            env::var("TOGETHER_BASE_URL").unwrap_or_else(|_| TOGETHER_BASE_URL.to_string());
        let model =
            env::var("TOGETHER_MODEL").unwrap_or_else(|_| DEFAULT_TOGETHER_MODEL.to_string());
        Ok(Self::together(key, model).with_base_url(base_url))
    }

    /// Fireworks AI preset: `https://api.fireworks.ai/inference/v1`.
    pub fn fireworks(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(FIREWORKS_BASE_URL, model)
            .with_provider(LABEL_FIREWORKS)
            .with_api_key(api_key)
    }

    /// Fireworks preset from `FIREWORKS_API_KEY` (+ optional base/model env).
    pub fn fireworks_from_env() -> Result<Self, ProviderError> {
        let key = require_env("FIREWORKS_API_KEY")?;
        let base_url =
            env::var("FIREWORKS_BASE_URL").unwrap_or_else(|_| FIREWORKS_BASE_URL.to_string());
        let model =
            env::var("FIREWORKS_MODEL").unwrap_or_else(|_| DEFAULT_FIREWORKS_MODEL.to_string());
        Ok(Self::fireworks(key, model).with_base_url(base_url))
    }

    /// HuggingFace Inference router preset.
    pub fn huggingface(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::new(HUGGINGFACE_BASE_URL, model)
            .with_provider(LABEL_HUGGINGFACE)
            .with_api_key(api_key)
    }

    /// HuggingFace preset from `HF_TOKEN` (+ optional base/model env).
    pub fn huggingface_from_env() -> Result<Self, ProviderError> {
        let key = require_env("HF_TOKEN")?;
        let base_url =
            env::var("HUGGINGFACE_BASE_URL").unwrap_or_else(|_| HUGGINGFACE_BASE_URL.to_string());
        let model =
            env::var("HUGGINGFACE_MODEL").unwrap_or_else(|_| DEFAULT_HUGGINGFACE_MODEL.to_string());
        Ok(Self::huggingface(key, model).with_base_url(base_url))
    }

    /// llama.cpp preset: keyless local server at `http://127.0.0.1:8080/v1`.
    pub fn llama_cpp(model: impl Into<String>) -> Self {
        Self::new(LLAMA_CPP_BASE_URL, model).with_provider(LABEL_LLAMA_CPP)
    }

    /// llama.cpp preset from `LLAMA_CPP_BASE_URL` / `LLAMA_CPP_MODEL`
    /// (`LLAMA_CPP_API_KEY` is optional and sent only when set).
    pub fn llama_cpp_from_env() -> Result<Self, ProviderError> {
        let base_url =
            env::var("LLAMA_CPP_BASE_URL").unwrap_or_else(|_| LLAMA_CPP_BASE_URL.to_string());
        let model =
            env::var("LLAMA_CPP_MODEL").unwrap_or_else(|_| DEFAULT_LLAMA_CPP_MODEL.to_string());
        let mut config = Self::llama_cpp(model).with_base_url(base_url);
        if let Ok(key) = env::var("LLAMA_CPP_API_KEY") {
            config = config.with_api_key(key);
        }
        Ok(config)
    }

    /// Vertex AI preset using the OpenAI-compatible endpoint.
    ///
    /// `access_token` is a short-lived OAuth2 token (not an API key); refresh it
    /// outside this client.
    pub fn vertex(
        access_token: impl Into<String>,
        project: impl AsRef<str>,
        location: impl AsRef<str>,
        model: impl Into<String>,
    ) -> Self {
        Self::new(vertex_base_url(project.as_ref(), location.as_ref()), model)
            .with_provider(LABEL_VERTEX)
            .with_api_key(access_token)
    }

    /// Vertex preset from `VERTEX_ACCESS_TOKEN`, `VERTEX_PROJECT`,
    /// `VERTEX_LOCATION` (+ optional `VERTEX_MODEL`, `VERTEX_BASE_URL`).
    pub fn vertex_from_env() -> Result<Self, ProviderError> {
        let token = require_env("VERTEX_ACCESS_TOKEN")?;
        let project = require_env("VERTEX_PROJECT")?;
        let location = require_env("VERTEX_LOCATION")?;
        let model = env::var("VERTEX_MODEL").unwrap_or_else(|_| DEFAULT_VERTEX_MODEL.to_string());
        let config = Self::vertex(token, &project, &location, model);
        Ok(match env::var("VERTEX_BASE_URL") {
            Ok(base_url) => config.with_base_url(base_url),
            Err(_) => config,
        })
    }

    /// Sets the bearer token (enables the `Authorization` header).
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(SensitiveString::new(api_key));
        self
    }

    /// Overrides the base URL (preset users can point at a mirror/gateway).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = normalize_base_url(base_url.into());
        self
    }

    /// Sets the model id.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the temperature parameter.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Sets the max tokens limit.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Sets the `top_p` parameter.
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Appends one extra HTTP header sent on every request.
    pub fn with_extra_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    /// OpenRouter attribution headers (`HTTP-Referer`, `X-Title`) shown on the
    /// router's analytics/leaderboard for this app.
    pub fn with_openrouter_attribution(
        mut self,
        site_url: impl Into<String>,
        site_name: impl Into<String>,
    ) -> Self {
        self.extra_headers
            .push(("HTTP-Referer".to_string(), site_url.into()));
        self.extra_headers
            .push(("X-Title".to_string(), site_name.into()));
        self
    }

    /// Endpoint label used in error messages.
    pub fn provider(&self) -> &str {
        self.provider
    }

    /// Configured base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Configured model id.
    pub fn model(&self) -> &str {
        &self.model
    }

    fn with_provider(mut self, provider: &'static str) -> Self {
        self.provider = provider;
        self
    }

    /// Sets the provider-agnostic prompt-cache request.
    ///
    /// Forwarded to the underlying [`OpenAIConfig`]: speaking the OpenAI
    /// protocol, only [`PromptCache::key`] is emitted (`prompt_cache_key`);
    /// unknown fields are ignored by compatible endpoints.
    pub fn with_prompt_cache(mut self, cache: PromptCache) -> Self {
        self.prompt_cache = Some(cache);
        self
    }

    /// Declares which capabilities this endpoint/model supports.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Fills `capabilities` from a model registry (exact entry, then provider default).
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        if let Some(capabilities) =
            crate::capability::registry_capabilities(registry, self.provider, &self.model)
        {
            self.capabilities = Some(capabilities);
        }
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

    /// Attaches a request-time credential resolver for this endpoint.
    pub fn with_credential_resolver(
        mut self,
        resolver: Arc<dyn crate::credential_auth::CredentialResolver>,
    ) -> Self {
        self.credential_resolver = Some(resolver);
        self
    }

    pub(crate) fn into_openai_config(self) -> OpenAIConfig {
        // Keyless endpoints must not receive a bare `Bearer ` header, but a
        // resolver-backed endpoint authenticates at request time.
        let send_auth = self.api_key.is_some() || self.credential_resolver.is_some();
        OpenAIConfig {
            api_key: self.api_key.unwrap_or_default(),
            base_url: self.base_url,
            model: self.model,
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            reasoning_effort: None,
            fast_mode: false,
            top_logprobs: None,
            top_p: self.top_p,
            frequency_penalty: None,
            presence_penalty: None,
            streaming: false,
            organization: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            extra_headers: self.extra_headers,
            send_auth,
            prompt_cache: self.prompt_cache,
            capabilities: self.capabilities,
            capability_policy: self.capability_policy,
            capability_enforcement: self.capability_enforcement,
            capability_observer: self.capability_observer,
            credential_resolver: self.credential_resolver,
            provider_slug: self.provider.to_string(),
        }
    }
}

fn require_env(key: &str) -> Result<String, ProviderError> {
    env::var(key).map_err(|_| ProviderError::Config(format!("{key} environment variable not set")))
}

/// Drops trailing `/` separators so the appended `/chat/completions` never
/// doubles them.
///
/// Delegates to the canonical [`lc_core::http::normalize_base_url`], which
/// also validates scheme and host. The infallible constructors keep their
/// old trim-only behavior for invalid input (it fails at request time
/// anyway); valid URLs get the canonical normalization.
fn normalize_base_url(url: String) -> String {
    let trimmed = url.trim_end_matches('/').to_string();
    lc_core::http::normalize_base_url(&trimmed).unwrap_or(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ENV_TEST_LOCK;

    fn save_set_restore<'a>(vars: &'a [(&'a str, &'a str)]) -> Vec<(&'a str, Option<String>)> {
        let saved: Vec<_> = vars
            .iter()
            .map(|(k, v)| {
                let old = env::var(k).ok();
                env::set_var(k, v);
                (*k, old)
            })
            .collect();
        saved
    }

    fn restore(saved: Vec<(&str, Option<String>)>) {
        for (k, old) in saved {
            match old {
                Some(v) => env::set_var(k, v),
                None => env::remove_var(k),
            }
        }
    }

    fn remove_env<'a>(keys: &'a [&'a str]) -> Vec<(&'a str, Option<String>)> {
        keys.iter()
            .map(|k| {
                let old = env::var(k).ok();
                env::remove_var(k);
                (*k, old)
            })
            .collect()
    }

    #[test]
    fn new_is_keyless_and_trims_trailing_slash() {
        let config = OpenAICompatibleConfig::new("http://127.0.0.1:8000/v1/", "local-model");
        assert_eq!(config.base_url(), "http://127.0.0.1:8000/v1");
        assert_eq!(config.model(), "local-model");
        assert_eq!(config.provider(), LABEL_GENERIC);
        let converted = config.into_openai_config();
        assert!(!converted.send_auth, "keyless config sends no auth header");
        assert!(converted.extra_headers.is_empty());
    }

    #[test]
    fn api_key_enables_auth_and_extra_headers_are_carried() {
        let config = OpenAICompatibleConfig::new("https://gw.example/v1", "m")
            .with_api_key("sk-x")
            .with_extra_header("X-Tenant", "acme");
        let converted = config.into_openai_config();
        assert!(converted.send_auth);
        assert_eq!(converted.api_key.expose_secret(), "sk-x");
        assert_eq!(
            converted.extra_headers,
            vec![("X-Tenant".to_string(), "acme".to_string())]
        );
    }

    #[test]
    fn hosted_presets_pin_endpoint_and_label() {
        let groq = OpenAICompatibleConfig::groq("k", "llama-3.3-70b-versatile");
        assert_eq!(groq.base_url(), GROQ_BASE_URL);
        assert_eq!(groq.provider(), LABEL_GROQ);

        let router = OpenAICompatibleConfig::openrouter("k", "anthropic/claude-sonnet-4-5");
        assert_eq!(router.base_url(), OPENROUTER_BASE_URL);
        assert_eq!(router.provider(), LABEL_OPENROUTER);

        let xai = OpenAICompatibleConfig::xai("k", "grok-4");
        assert_eq!(xai.base_url(), XAI_BASE_URL);
        assert_eq!(xai.provider(), LABEL_XAI);
        assert!(xai.into_openai_config().send_auth);
    }

    #[test]
    fn openrouter_attribution_headers() {
        let config = OpenAICompatibleConfig::openrouter("k", "openai/gpt-5")
            .with_openrouter_attribution("https://app.example", "Example App");
        let names: Vec<_> = config
            .extra_headers
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert!(names.contains(&"HTTP-Referer"));
        assert!(names.contains(&"X-Title"));
    }

    #[test]
    fn from_env_generic_requires_base_url_and_model() {
        let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = remove_env(&[
            "OPENAI_COMPATIBLE_BASE_URL",
            "OPENAI_COMPATIBLE_MODEL",
            "OPENAI_COMPATIBLE_API_KEY",
        ]);

        let err = OpenAICompatibleConfig::from_env_result().unwrap_err();
        assert!(err.to_string().contains("OPENAI_COMPATIBLE_BASE_URL"));

        let only_base =
            save_set_restore(&[("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1")]);
        let err = OpenAICompatibleConfig::from_env_result().unwrap_err();
        assert!(err.to_string().contains("OPENAI_COMPATIBLE_MODEL"));
        restore(only_base);

        // Keyless local endpoint: no API key env ⇒ still valid, no auth header.
        let base_and_model = save_set_restore(&[
            ("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1/"),
            ("OPENAI_COMPATIBLE_MODEL", "local"),
        ]);
        let config = OpenAICompatibleConfig::from_env_result().unwrap();
        assert_eq!(config.base_url(), "http://localhost:1234/v1");
        assert!(!config.into_openai_config().send_auth);

        // With a key set on top of base/model, auth is enabled.
        let only_key = save_set_restore(&[("OPENAI_COMPATIBLE_API_KEY", "secret")]);
        let config = OpenAICompatibleConfig::from_env_result().unwrap();
        assert!(config.into_openai_config().send_auth);
        restore(only_key);
        restore(base_and_model);

        restore(saved);
    }

    #[test]
    fn groq_from_env_with_defaults_and_base_override() {
        let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = remove_env(&["GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL"]);

        let err = OpenAICompatibleConfig::groq_from_env().unwrap_err();
        assert!(err.to_string().contains("GROQ_API_KEY"));

        let set = save_set_restore(&[
            ("GROQ_API_KEY", "gsk-x"),
            ("GROQ_BASE_URL", "https://groq.mirror.example/v1/"),
        ]);
        let config = OpenAICompatibleConfig::groq_from_env().unwrap();
        assert_eq!(config.model(), DEFAULT_GROQ_MODEL);
        assert_eq!(config.base_url(), "https://groq.mirror.example/v1");
        assert_eq!(config.provider(), LABEL_GROQ);
        restore(set);
        restore(saved);
    }

    #[test]
    fn openrouter_from_env_requires_model_and_reads_attribution() {
        let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = remove_env(&[
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL",
            "OPENROUTER_SITE_URL",
            "OPENROUTER_SITE_NAME",
        ]);

        let set = save_set_restore(&[
            ("OPENROUTER_API_KEY", "or-x"),
            ("OPENROUTER_MODEL", "x-ai/grok-4"),
            ("OPENROUTER_SITE_URL", "https://app.example"),
            ("OPENROUTER_SITE_NAME", "Example"),
        ]);
        let config = OpenAICompatibleConfig::openrouter_from_env().unwrap();
        assert_eq!(config.model(), "x-ai/grok-4");
        assert_eq!(config.extra_headers.len(), 2);
        restore(set);

        let set = save_set_restore(&[("OPENROUTER_API_KEY", "or-x")]);
        assert!(OpenAICompatibleConfig::openrouter_from_env().is_err());
        restore(set);
        restore(saved);
    }

    #[test]
    fn xai_from_env_defaults_to_grok_4() {
        let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = remove_env(&["XAI_API_KEY", "XAI_MODEL", "XAI_BASE_URL"]);
        let set = save_set_restore(&[("XAI_API_KEY", "xai-x")]);
        let config = OpenAICompatibleConfig::xai_from_env().unwrap();
        assert_eq!(config.model(), DEFAULT_XAI_MODEL);
        assert_eq!(config.base_url(), XAI_BASE_URL);
        assert_eq!(config.provider(), LABEL_XAI);
        restore(set);
        restore(saved);
    }

    #[test]
    fn debug_redacts_api_key() {
        let config = OpenAICompatibleConfig::groq("gsk-secret", "m");
        let debug = format!("{config:?}");
        assert!(!debug.contains("gsk-secret"));
        assert!(debug.contains("***"));

        let keyless = OpenAICompatibleConfig::new("http://localhost/v1", "m");
        assert!(format!("{keyless:?}").contains("api_key: None"));
    }
}
