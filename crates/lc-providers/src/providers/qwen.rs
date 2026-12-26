// src/language_models/providers/qwen.rs
//! Alibaba Qwen API implementation (OpenAI-compatible)

use crate::error::ProviderError;
use crate::openai::{OpenAIChat, OpenAIConfig, OpenAIError, StructuredOutputMethod};
use async_trait::async_trait;
use futures_util::Stream;
use lc_core::language_models::{BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk};
use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::runnables::Runnable;
use lc_core::tools::ToolDefinition;
use lc_core::RunnableConfig;
use lc_core::SensitiveString;
use lc_schema::Message;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::env;
use std::pin::Pin;
use std::sync::Arc;

/// Qwen API endpoint (DashScope)
pub const QWEN_BASE_URL: &str = "https://dashscope.aliyuncs.com/compatible-mode/v1";

/// Qwen model list (B5, v0.22.4 — Qwen3 generation; non-exhaustive).
///
/// `qwen-plus` / `qwen-turbo` / `qwen-max` are commercial aliases that
/// DashScope auto-upgrades to the current generation server-side.
pub const QWEN_MODELS: [&str; 6] = [
    "qwen3-coder-plus",              // Qwen3 code-specialized commercial
    "qwen-max",                      // Max version (auto-upgraded alias)
    "qwen-plus",                     // Plus version (auto-upgraded alias)
    "qwen-turbo",                    // fast tier (auto-upgraded alias)
    "qwen3-235b-a22b-instruct-2507", // Qwen3 235B-A22B open-weight serving id
    "qwen-coder-plus",               // code-specialized (previous gen)
];

/// Qwen config
#[derive(Clone)]
pub struct QwenConfig {
    /// Qwen API key.
    pub api_key: SensitiveString,
    /// Base URL of the Qwen (DashScope) API endpoint.
    pub base_url: String,
    /// Model name to use.
    pub model: String,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate.
    pub max_tokens: Option<usize>,
    /// Declared model capabilities, forwarded to the OpenAI transport.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
    /// Optional request-time credential resolver (0.37.0 F04).
    pub credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
}

impl std::fmt::Debug for QwenConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13: redact the API key so `{:?}` never leaks the secret.
        f.debug_struct("QwenConfig")
            .field("api_key", &"***")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

impl Default for QwenConfig {
    fn default() -> Self {
        Self {
            api_key: SensitiveString::default(),
            base_url: QWEN_BASE_URL.to_string(),
            model: "qwen-plus".to_string(),
            temperature: None,
            max_tokens: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        }
    }
}

impl QwenConfig {
    /// Creates a new QwenConfig with the given API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SensitiveString::new(api_key),
            ..Default::default()
        }
    }

    /// Creates a QwenConfig from environment variables, returning a Result.
    ///
    /// Environment variables:
    /// - `QWEN_API_KEY`: API key (required)
    /// - `QWEN_BASE_URL`: API endpoint (optional)
    /// - `QWEN_MODEL`: Model name (optional)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let api_key = env::var("QWEN_API_KEY").map_err(|_| {
            ProviderError::Config("QWEN_API_KEY environment variable not set".to_string())
        })?;

        let base_url = env::var("QWEN_BASE_URL").unwrap_or_else(|_| QWEN_BASE_URL.to_string());

        let model = env::var("QWEN_MODEL").unwrap_or_else(|_| "qwen-plus".to_string());

        Ok(Self {
            api_key: SensitiveString::new(api_key),
            base_url,
            model,
            ..Default::default()
        })
    }

    /// Sets the model name (e.g., qwen-plus, qwen-max).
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

    /// Sets the maximum number of tokens to generate.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Declares which capabilities this model supports.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Fills `capabilities` from a model registry (exact entry, then provider default).
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        if let Some(capabilities) =
            crate::capability::registry_capabilities(registry, "qwen", &self.model)
        {
            self.capabilities = Some(capabilities);
        }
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

    /// Attaches a request-time credential resolver for this provider.
    pub fn with_credential_resolver(
        mut self,
        resolver: Arc<dyn crate::credential_auth::CredentialResolver>,
    ) -> Self {
        self.credential_resolver = Some(resolver);
        self
    }

    /// Converts into an OpenAI config (reuses the OpenAI implementation)
    pub fn into_openai_config(self) -> OpenAIConfig {
        OpenAIConfig {
            api_key: self.api_key,
            base_url: self.base_url,
            model: self.model,
            temperature: self.temperature,
            max_tokens: self.max_tokens,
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
            prompt_cache: None,
            extra_headers: Vec::new(),
            send_auth: true,
            capabilities: self.capabilities,
            capability_policy: self.capability_policy,
            capability_enforcement: self.capability_enforcement,
            capability_observer: self.capability_observer.clone(),
            credential_resolver: self.credential_resolver,
            provider_slug: "qwen".to_string(),
        }
    }
}

/// Qwen chat client
#[derive(Clone)]
pub struct QwenChat {
    inner: OpenAIChat,
}

impl std::fmt::Debug for QwenChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenChat").finish_non_exhaustive()
    }
}

impl QwenChat {
    /// Creates a QwenChat with the given configuration.
    pub fn new(config: QwenConfig) -> Self {
        Self {
            inner: OpenAIChat::new(config.into_openai_config()),
        }
    }

    /// Creates a QwenChat from environment variables, returning a Result.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        Ok(Self::new(QwenConfig::from_env_result()?))
    }
}

impl QwenChat {
    /// Delegate chat to inner OpenAIChat
    pub async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, OpenAIError> {
        self.inner.chat(messages, config).await
    }

    /// Delegate stream_chat to inner OpenAIChat
    pub async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, OpenAIError>> + Send>>, OpenAIError>
    {
        self.inner.stream_chat(messages, config).await
    }

    /// Delegate bind_tools to inner OpenAIChat
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        Self {
            inner: self.inner.bind_tools(tools),
        }
    }

    /// L3 fix: delegate with_tool_choice to inner OpenAIChat
    pub fn with_tool_choice(self, choice: impl Into<String>) -> Self {
        Self {
            inner: self.inner.with_tool_choice(choice),
        }
    }

    /// Delegate with_structured_output to inner OpenAIChat
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> StructuredOutputMethod<T> {
        self.inner.with_structured_output()
    }
}

// H8: Implement BaseChatModel for QwenChat
#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for QwenChat {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        self.inner.get_num_tokens(text)
    }

    fn temperature(&self) -> Option<f32> {
        self.inner.temperature()
    }

    fn max_tokens(&self) -> Option<usize> {
        self.inner.max_tokens()
    }

    fn with_temperature(self, temp: f32) -> Self {
        Self {
            inner: self.inner.with_temperature(temp),
        }
    }

    fn with_max_tokens(self, max: usize) -> Self {
        Self {
            inner: self.inner.with_max_tokens(max),
        }
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for QwenChat {
    type Error = ProviderError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.inner
            .invoke(input, config)
            .await
            .map_err(ProviderError::Qwen)
    }

    // H6 fix: override stream() to delegate to inner OpenAIChat,
    // enabling true per-token streaming instead of default single-shot.
    async fn stream(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LLMResult, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;
        let stream = self
            .inner
            .stream(input, config)
            .await
            .map_err(ProviderError::Qwen)?;
        Ok(Box::pin(stream.map(|r| r.map_err(ProviderError::Qwen))))
    }
}

#[async_trait]
impl BaseChatModel for QwenChat {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.inner
            .chat(messages, config)
            .await
            .map_err(ProviderError::Qwen)
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;
        let stream = self
            .inner
            .stream_chat(messages, config)
            .await
            .map_err(ProviderError::Qwen)?;
        Ok(Box::pin(stream.map(|r| r.map_err(ProviderError::Qwen))))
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
