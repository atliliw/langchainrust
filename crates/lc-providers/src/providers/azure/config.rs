// lc-providers/src/providers/azure/config.rs
//! Azure OpenAI configuration.

use std::env;
use std::sync::Arc;

use crate::ProviderError;
use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::tools::ToolDefinition;
use lc_core::{PromptCache, SensitiveString};

/// Azure OpenAI API version.
pub const AZURE_DEFAULT_API_VERSION: &str = "2024-02-15-preview";

/// Azure OpenAI configuration.
#[derive(Clone)]
pub struct AzureOpenAIConfig {
    /// Azure OpenAI resource endpoint (e.g., <https://myresource.openai.azure.com>).
    pub endpoint: String,
    /// Deployment name (e.g., "my-gpt4-deployment").
    pub deployment_name: String,
    /// API key for authentication.
    pub api_key: SensitiveString,
    /// API version string (default: 2024-02-15-preview).
    pub api_version: String,
    /// Model name for LLMResult metadata (optional, defaults to deployment_name).
    pub model: Option<String>,
    /// Temperature for generation.
    pub temperature: Option<f32>,
    /// Maximum tokens for generation.
    pub max_tokens: Option<usize>,
    /// Top-p for nucleus sampling.
    pub top_p: Option<f32>,
    /// Bound tool definitions for function calling (0.25.0: previously the
    /// Azure implementation never sent `tools`, so bind_tools was missing).
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool choice strategy (`auto`, `required`, `none`, or a specific tool).
    pub tool_choice: Option<String>,
    /// Declared model capabilities.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
    /// Request-time credential resolver (0.37.0 F04). When set, its
    /// short-lived secret replaces `api_key` at send time.
    pub credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
}

impl std::fmt::Debug for AzureOpenAIConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13: redact the API key so `{:?}` never leaks the secret.
        f.debug_struct("AzureOpenAIConfig")
            .field("endpoint", &self.endpoint)
            .field("deployment_name", &self.deployment_name)
            .field("api_key", &"***")
            .field("api_version", &self.api_version)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("top_p", &self.top_p)
            .field("tools", &self.tools)
            .field("tool_choice", &self.tool_choice)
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

impl AzureOpenAIConfig {
    /// Creates a new AzureOpenAIConfig.
    pub fn new(
        endpoint: impl Into<String>,
        deployment_name: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            deployment_name: deployment_name.into(),
            api_key: SensitiveString::new(api_key),
            api_version: AZURE_DEFAULT_API_VERSION.to_string(),
            model: None,
            temperature: None,
            max_tokens: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        }
    }

    /// Creates an AzureOpenAIConfig from environment variables, returning a Result.
    ///
    /// Environment variables:
    /// - `AZURE_OPENAI_ENDPOINT`: Resource endpoint (required)
    /// - `AZURE_OPENAI_DEPLOYMENT_NAME`: Deployment name (required)
    /// - `AZURE_OPENAI_API_KEY`: API key (required)
    /// - `AZURE_OPENAI_API_VERSION`: API version (optional)
    /// - `AZURE_OPENAI_MODEL`: Model name override (optional)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let endpoint = env::var("AZURE_OPENAI_ENDPOINT").map_err(|_| {
            ProviderError::Config("AZURE_OPENAI_ENDPOINT environment variable not set".to_string())
        })?;

        let deployment_name = env::var("AZURE_OPENAI_DEPLOYMENT_NAME").map_err(|_| {
            ProviderError::Config(
                "AZURE_OPENAI_DEPLOYMENT_NAME environment variable not set".to_string(),
            )
        })?;

        let api_key = env::var("AZURE_OPENAI_API_KEY").map_err(|_| {
            ProviderError::Config("AZURE_OPENAI_API_KEY environment variable not set".to_string())
        })?;

        let api_version = env::var("AZURE_OPENAI_API_VERSION")
            .unwrap_or_else(|_| AZURE_DEFAULT_API_VERSION.to_string());

        let model = env::var("AZURE_OPENAI_MODEL").ok();

        Ok(Self {
            endpoint,
            deployment_name,
            api_key: SensitiveString::new(api_key),
            api_version,
            model,
            temperature: None,
            max_tokens: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        })
    }

    /// Sets the API version.
    pub fn with_api_version(mut self, version: impl Into<String>) -> Self {
        self.api_version = version.into();
        self
    }

    /// Sets the model name for metadata.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the temperature.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Sets the max tokens.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Sets the top-p.
    pub fn with_top_p(mut self, p: f32) -> Self {
        self.top_p = Some(p);
        self
    }

    /// Sets the tool choice strategy (`auto`, `required`, `none`, ...).
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.tool_choice = Some(choice.into());
        self
    }

    /// Provider-agnostic prompt-cache request.
    ///
    /// Azure OpenAI has no native prompt-cache knob equivalent to Anthropic's
    /// `cache_control` breakpoints or OpenAI's `prompt_cache_key`, so this
    /// option is silently ignored.
    pub fn with_prompt_cache(self, _cache: PromptCache) -> Self {
        self
    }

    /// Declares which capabilities this deployment supports.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Fills `capabilities` from a model registry (exact entry, then provider default).
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        if let Some(capabilities) =
            crate::capability::registry_capabilities(registry, "azure", self.effective_model())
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

    /// Builds the chat completions URL.
    pub(crate) fn chat_url(&self) -> String {
        format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            self.endpoint.trim_end_matches('/'),
            self.deployment_name,
            self.api_version,
        )
    }

    /// Returns the effective model name.
    pub(crate) fn effective_model(&self) -> &str {
        self.model.as_deref().unwrap_or(&self.deployment_name)
    }
}
