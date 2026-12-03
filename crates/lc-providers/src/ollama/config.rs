// src/language_models/ollama/config.rs
//! Configuration for Ollama local LLM integration.
//!
//! Ollama provides local deployment of open-source LLMs like Llama, Mistral, etc.
//! This module provides configuration options for connecting to an Ollama server.

use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::tools::ToolDefinition;
use std::env;
use std::sync::Arc;

use crate::ProviderError;

/// Configuration for Ollama chat model.
///
/// This struct holds all configuration options for connecting to an Ollama server
/// and controlling the behavior of the chat model.
///
/// # Example
/// ```rust,ignore
/// use lc_providers::OllamaConfig;
///
/// let config = OllamaConfig::new("llama3.2")
///     .with_base_url("http://localhost:11434/v1")
///     .with_temperature(0.7)
///     .with_streaming(true);
/// ```
#[derive(Clone)]
pub struct OllamaConfig {
    /// The base URL of the Ollama server (default: "http://localhost:11434/v1").
    pub base_url: String,
    /// The model name to use (e.g., "llama3.2", "mistral", "codellama").
    pub model: String,
    /// Sampling temperature (0.0-2.0). Higher values produce more random outputs.
    pub temperature: Option<f32>,
    /// Maximum number of tokens to generate.
    pub max_tokens: Option<usize>,
    /// Top-p sampling parameter for nucleus sampling.
    pub top_p: Option<f32>,
    /// Whether to enable streaming output.
    pub streaming: bool,
    /// Tool definitions for function calling support.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool choice strategy ("auto", "none", or specific tool name).
    pub tool_choice: Option<String>,
    /// Native structured-output constraint (`response_format: json_schema`).
    pub json_schema: Option<lc_core::JsonSchemaOutput>,
    /// Repeat penalty (`repeat_penalty`).
    pub repeat_penalty: Option<f32>,
    /// Declared model capabilities.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
}

impl std::fmt::Debug for OllamaConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OllamaConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("top_p", &self.top_p)
            .field("streaming", &self.streaming)
            .field("tools", &self.tools)
            .field("tool_choice", &self.tool_choice)
            .field("json_schema", &self.json_schema)
            .field("repeat_penalty", &self.repeat_penalty)
            .field("capabilities", &self.capabilities)
            .field("capability_policy", &self.capability_policy)
            .field("capability_enforcement", &self.capability_enforcement)
            .field(
                "capability_observer",
                &self.capability_observer.as_ref().map(|_| "<observer>"),
            )
            .finish()
    }
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:11434/v1".to_string(),
            model: String::new(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            streaming: false,
            tools: None,
            tool_choice: None,
            json_schema: None,
            repeat_penalty: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
        }
    }
}

impl OllamaConfig {
    /// Creates a new OllamaConfig with the specified model name.
    ///
    /// # Arguments
    /// * `model` - The name of the Ollama model to use.
    ///
    /// # Returns
    /// A new OllamaConfig instance with default settings.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Default::default()
        }
    }

    /// Creates an OllamaConfig from environment variables, returning a Result.
    ///
    /// Reads the following environment variables:
    /// - `OLLAMA_BASE_URL`: The Ollama server URL (default: "http://localhost:11434/v1")
    /// - `OLLAMA_MODEL`: The model name (default: empty)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let base_url =
            env::var("OLLAMA_BASE_URL").unwrap_or_else(|_| "http://localhost:11434/v1".to_string());
        let model = env::var("OLLAMA_MODEL").unwrap_or_else(|_| String::new());
        Ok(Self {
            base_url,
            model,
            ..Default::default()
        })
    }

    /// Sets a custom base URL for the Ollama server.
    ///
    /// # Arguments
    /// * `url` - The base URL (e.g., "http://localhost:11434/v1").
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Sets `repeat_penalty`.
    pub fn with_repeat_penalty(mut self, penalty: f32) -> Self {
        self.repeat_penalty = Some(penalty);
        self
    }

    /// Sets a native structured-output constraint from a JSON Schema.
    pub fn with_json_schema(mut self, output: lc_core::JsonSchemaOutput) -> Self {
        self.json_schema = Some(output);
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
            crate::capability::registry_capabilities(registry, "ollama", &self.model)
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

    /// Sets the model name to use.
    ///
    /// # Arguments
    /// * `model` - The model name (e.g., "llama3.2", "mistral").
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets the sampling temperature.
    ///
    /// # Arguments
    /// * `temp` - Temperature value (0.0-2.0). Higher = more random.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Sets the maximum number of tokens to generate.
    ///
    /// # Arguments
    /// * `max` - Maximum token count.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Enables or disables streaming output.
    ///
    /// # Arguments
    /// * `streaming` - Whether to enable streaming.
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// Sets the tool definitions for function calling.
    ///
    /// # Arguments
    /// * `tools` - List of tool definitions to bind to the model.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Sets the tool choice strategy.
    ///
    /// # Arguments
    /// * `choice` - Tool choice ("auto", "none", or tool name).
    pub fn with_tool_choice(mut self, choice: impl Into<String>) -> Self {
        self.tool_choice = Some(choice.into());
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
    fn test_from_env_result_ok_when_vars_set() {
        let _lock = crate::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old_url = save_and_set("OLLAMA_BASE_URL", "http://custom:11434/v1");
        let old_model = save_and_set("OLLAMA_MODEL", "llama3.2");
        let config = OllamaConfig::from_env_result().unwrap();
        assert_eq!(config.base_url, "http://custom:11434/v1");
        assert_eq!(config.model, "llama3.2");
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
        let config = OllamaConfig::from_env_result().unwrap();
        assert_eq!(config.base_url, "http://localhost:11434/v1");
        assert_eq!(config.model, "");
        restore("OLLAMA_BASE_URL", old_url);
        restore("OLLAMA_MODEL", old_model);
    }
}
