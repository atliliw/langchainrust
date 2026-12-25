// src/language_models/providers/anthropic/config.rs
//! Anthropic configuration types and constants.

use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy, ModelCapabilities,
};
use lc_core::tools::ToolDefinition;
use lc_core::{JsonSchemaOutput, PromptCache, SensitiveString};
use serde::{Deserialize, Serialize};
use std::env;
use std::sync::Arc;

use crate::ProviderError;

/// Anthropic API endpoint.
pub const ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";

/// Claude model list (B5, v0.22.4 — refreshed to the Claude 4.x aliases).
///
/// Non-exhaustive: the `model` field accepts any provider string, including
/// dated snapshots such as `claude-sonnet-4-5-20250929`.
pub const CLAUDE_MODELS: [&str; 5] = [
    "claude-opus-4-1",          // Claude Opus 4.1
    "claude-sonnet-4-5",        // Claude Sonnet 4.5
    "claude-haiku-4-5",         // Claude Haiku 4.5
    "claude-3-5-sonnet-latest", // Claude 3.5 Sonnet (legacy alias)
    "claude-3-5-haiku-latest",  // Claude 3.5 Haiku (legacy alias)
];

/// Type of extended thinking mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ThinkingType {
    /// Extended thinking enabled with a token budget.
    Enabled,
    /// Extended thinking disabled (default).
    #[default]
    Disabled,
}

/// Configuration for Anthropic extended thinking.
///
/// When enabled, the model emits a "thinking" content block before the
/// final text answer, allowing callers to observe the reasoning process.
#[derive(Debug, Clone)]
pub struct ThinkingConfig {
    /// Maximum number of tokens the model may spend on thinking.
    pub budget_tokens: usize,
    /// Whether thinking is enabled or disabled.
    pub r#type: ThinkingType,
}

impl ThinkingConfig {
    /// Create a new enabled thinking config with the given budget.
    pub fn enabled(budget_tokens: usize) -> Self {
        Self {
            budget_tokens,
            r#type: ThinkingType::Enabled,
        }
    }

    /// Create a disabled thinking config.
    pub fn disabled() -> Self {
        Self {
            budget_tokens: 0,
            r#type: ThinkingType::Disabled,
        }
    }

    /// Returns true if thinking is enabled.
    pub fn is_enabled(&self) -> bool {
        self.r#type == ThinkingType::Enabled
    }
}

impl Default for ThinkingConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Anthropic Claude configuration.
#[derive(Clone)]
pub struct AnthropicConfig {
    /// Anthropic API key.
    pub api_key: SensitiveString,
    /// Base URL of the Anthropic API endpoint.
    pub base_url: String,
    /// Model name to use.
    pub model: String,
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// Whether `max_tokens` was explicitly set by the host (via
    /// `with_max_tokens`, environment configuration, or a role application)
    /// rather than being the 4096 placeholder default. Role option
    /// application uses this to distinguish an explicit strict host cap from
    /// the default value.
    ///
    /// A struct literal that writes `max_tokens: 4096` directly cannot be
    /// distinguished from the placeholder default and may be raised by a
    /// role; use [`Self::with_max_tokens`] to make an explicit 4096 host cap
    /// binding:
    ///
    /// ```
    /// use lc_providers::providers::AnthropicConfig;
    ///
    /// let mut config = AnthropicConfig::new("test-key").with_max_tokens(4096);
    /// config.apply_role_max_tokens(8192);
    /// assert_eq!(config.max_tokens, 4096);
    /// ```
    pub max_tokens_explicit: bool,
    /// Whether the current `max_tokens` value was written by
    /// [`Self::apply_role_max_tokens`] (so a later role application may still
    /// change it) rather than by the host.
    pub max_tokens_role_applied: bool,
    /// Host-configured upper bound recorded before any role application, so a
    /// later role can replace an earlier role's tighter cap up to the host cap.
    pub max_tokens_host_limit: Option<usize>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Optional system prompt.
    pub system_prompt: Option<String>,
    /// Extended thinking configuration.
    pub thinking: ThinkingConfig,
    /// Tool definitions for function calling.
    pub tools: Option<Vec<ToolDefinition>>,
    /// Tool choice strategy (e.g. "auto", "any", or a specific tool name).
    pub tool_choice: Option<String>,
    /// When true, emit Anthropic `cache_control: {"type":"ephemeral"}` on the system
    /// prompt and the last tool definition, marking the stable prefix for prompt caching
    /// (B1 transparent passthrough). Defaults to off so behavior is unchanged unless opted in.
    pub prompt_caching: bool,
    /// Whether `prompt_caching` was explicitly configured by the host (even
    /// when set to `false`). Role option application will not override an
    /// explicit host choice.
    pub prompt_caching_explicit: bool,
    /// T5 (v0.23.0): an explicit cache TTL for the per-breakpoint `cache_control`
    /// markers. When set (e.g. `"1h"`), every caching breakpoint emits
    /// `{"type":"ttl","ttl":<ttl>}` instead of the ephemeral marker — Anthropic's
    /// long-lived prompt cache, useful for a stable system prefix that outlives the
    /// 5-minute ephemeral window. Applied to the same breakpoints `prompt_caching`
    /// controls (system prompt + last tool definition) so the static prefix is cached
    /// independently of the conversation tail. `None` (default) falls back to
    /// `prompt_caching`'s ephemeral marker.
    pub prompt_cache_ttl: Option<String>,
    /// Provider-agnostic prompt-cache request (see [`lc_core::PromptCache`]).
    ///
    /// Maps onto Anthropic's `cache_control` breakpoints: the stable prefix
    /// (system prompt + last tool definition) is always marked, and the last
    /// message content block is marked when
    /// [`last_message_breakpoint`](lc_core::PromptCache::with_last_message_breakpoint)
    /// is set. [`ttl`](lc_core::PromptCache::with_ttl) selects the long-lived
    /// `{"type":"ephemeral","ttl":…}` marker. `key` has no Anthropic equivalent
    /// and is ignored. `None` (default) keeps the current behavior.
    pub prompt_cache: Option<PromptCache>,
    /// Provider-agnostic raw-JSON-Schema structured-output constraint (see
    /// [`lc_core::JsonSchemaOutput`]).
    ///
    /// Mapped to Anthropic native structured outputs
    /// (`output_config.format: {"type":"json_schema","schema":…}`). Anthropic
    /// has no `name`/`strict` fields, so those are dropped. `None` (default)
    /// sends no constraint.
    pub json_schema: Option<JsonSchemaOutput>,
    /// Optional request-time credential resolver (0.37.0 F04). When set, the
    /// auth layer resolves a short-lived credential for `"anthropic"` instead
    /// of using `api_key`.
    pub credential_resolver: Option<Arc<dyn crate::credential_auth::CredentialResolver>>,
    /// Declared model capabilities.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
}

impl std::fmt::Debug for AnthropicConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A13: redact the API key so `{:?}` never leaks the secret.
        f.debug_struct("AnthropicConfig")
            .field("api_key", &"***")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("system_prompt", &self.system_prompt)
            .field("thinking", &self.thinking)
            .field("tools", &self.tools)
            .field("tool_choice", &self.tool_choice)
            .field("prompt_caching", &self.prompt_caching)
            .field("prompt_cache_ttl", &self.prompt_cache_ttl)
            .field("prompt_cache", &self.prompt_cache)
            .field("json_schema", &self.json_schema)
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

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: SensitiveString::default(),
            base_url: ANTHROPIC_BASE_URL.to_string(),
            model: "claude-3-5-sonnet-20241022".to_string(),
            max_tokens: 4096,
            max_tokens_explicit: false,
            max_tokens_role_applied: false,
            max_tokens_host_limit: None,
            temperature: None,
            system_prompt: None,
            thinking: ThinkingConfig::default(),
            tools: None,
            tool_choice: None,
            prompt_caching: false,
            prompt_caching_explicit: false,
            prompt_cache_ttl: None,
            prompt_cache: None,
            json_schema: None,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
            credential_resolver: None,
        }
    }
}

impl AnthropicConfig {
    /// Creates a new AnthropicConfig with the given API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SensitiveString::new(api_key),
            ..Default::default()
        }
    }

    /// Creates an AnthropicConfig from environment variables, returning a Result.
    ///
    /// Environment variables:
    /// - `ANTHROPIC_API_KEY`: API key (required)
    /// - `ANTHROPIC_BASE_URL`: API endpoint (optional)
    /// - `ANTHROPIC_MODEL`: Model name (optional)
    /// - `ANTHROPIC_MAX_TOKENS`: Max tokens (optional)
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let api_key = env::var("ANTHROPIC_API_KEY").map_err(|_| {
            ProviderError::Config("ANTHROPIC_API_KEY environment variable not set".to_string())
        })?;

        let base_url =
            env::var("ANTHROPIC_BASE_URL").unwrap_or_else(|_| ANTHROPIC_BASE_URL.to_string());

        let model = env::var("ANTHROPIC_MODEL")
            .unwrap_or_else(|_| "claude-3-5-sonnet-20241022".to_string());

        let parsed_max_tokens = env::var("ANTHROPIC_MAX_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let max_tokens_explicit = parsed_max_tokens.is_some();
        let max_tokens = parsed_max_tokens.unwrap_or(4096);

        Ok(Self {
            api_key: SensitiveString::new(api_key),
            base_url,
            model,
            max_tokens,
            max_tokens_explicit,
            max_tokens_host_limit: max_tokens_explicit.then_some(max_tokens),
            ..Default::default()
        })
    }

    /// Sets the Claude model name.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Sets a custom API base URL.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Sets the max tokens limit.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = max;
        self.max_tokens_explicit = true;
        self.max_tokens_role_applied = false;
        self.max_tokens_host_limit = Some(max);
        self
    }

    /// Applies a role-requested output limit while preserving a host cap.
    ///
    /// The 4096 default placeholder is not treated as a host limit, so a role
    /// may raise it. Any other pre-existing `max_tokens` value — including one
    /// written directly through the public struct field rather than through
    /// [`Self::with_max_tokens`] — is preserved as the host cap. A struct
    /// literal that explicitly sets `max_tokens: 4096` is indistinguishable
    /// from the default placeholder and is treated as the placeholder; use
    /// [`Self::with_max_tokens`] (or the environment variable) when an explicit
    /// 4096 host cap must be preserved.
    ///
    /// A later role application can replace an earlier role's tighter cap, but
    /// never exceed the host cap.
    pub fn apply_role_max_tokens(&mut self, requested: usize) {
        if !self.max_tokens_role_applied && (self.max_tokens_explicit || self.max_tokens != 4096) {
            self.max_tokens_host_limit = Some(self.max_tokens);
        }
        let effective = match self.max_tokens_host_limit {
            Some(host_cap) => requested.min(host_cap),
            None => requested,
        };
        self.max_tokens = effective;
        self.max_tokens_role_applied = true;
    }

    /// Sets the temperature parameter.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Sets a custom system prompt.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Enables extended thinking with the given token budget.
    pub fn with_thinking(mut self, thinking: ThinkingConfig) -> Self {
        self.thinking = thinking;
        self
    }

    /// Enables (`true`) or disables (`false`) explicit prompt caching (B1): the system
    /// prompt and last tool carry a `cache_control` breakpoint so the stable prefix is
    /// cached across turns.
    pub fn with_prompt_caching(mut self, on: bool) -> Self {
        self.prompt_caching = on;
        self.prompt_caching_explicit = true;
        self.prompt_cache_ttl = None;
        self
    }

    /// T5 (v0.23.0): enables explicit prompt caching with a long-lived TTL on every
    /// caching breakpoint. Emits `cache_control: {"type":"ttl","ttl":<ttl>}` (Anthropic's
    /// long-lived prompt cache) instead of the ephemeral marker, applied to the same
    /// breakpoints as [`Self::with_prompt_caching`] (system prefix + last tool). Use e.g.
    /// `"1h"` for a stable system prompt that should outlive the 5-minute ephemeral window;
    /// the conversation tail is unaffected, letting the static prefix be cached
    /// independently.
    ///
    /// Setting a TTL also turns `prompt_caching` on; call `with_prompt_caching(false)` after
    /// to clear the TTL and stay un-cached.
    pub fn with_prompt_cache_ttl(mut self, ttl: impl Into<String>) -> Self {
        self.prompt_caching = true;
        self.prompt_caching_explicit = true;
        self.prompt_cache_ttl = Some(ttl.into());
        self
    }

    /// Sets the provider-agnostic prompt-cache request (see [`PromptCache`]).
    ///
    /// Emits `cache_control` breakpoints on the stable prefix (system prompt +
    /// last tool definition), and — when
    /// [`PromptCache::with_last_message_breakpoint`] is on — on the last
    /// message content block too. [`PromptCache::ttl`] yields the long-lived
    /// `{"type":"ephemeral","ttl":…}` marker; [`PromptCache::key`] is ignored
    /// because Anthropic has no `prompt_cache_key`.
    ///
    /// This complements (and takes precedence over) the legacy
    /// [`Self::with_prompt_caching`] / [`Self::with_prompt_cache_ttl`] knobs.
    pub fn with_prompt_cache(mut self, cache: PromptCache) -> Self {
        self.prompt_cache = Some(cache);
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
            crate::capability::registry_capabilities(registry, "anthropic", &self.model)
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

    /// Attaches a request-time credential resolver (0.37.0 F04).
    pub fn with_credential_resolver(
        mut self,
        resolver: Arc<dyn crate::credential_auth::CredentialResolver>,
    ) -> Self {
        self.credential_resolver = Some(resolver);
        self
    }

    /// Sets a raw-JSON-Schema structured-output constraint from a
    /// [`JsonSchemaOutput`].
    ///
    /// Mapped to Anthropic native structured outputs
    /// (`output_config.format: {"type":"json_schema","schema":…}`). The parsed
    /// JSON arrives in [`LLMResult::content`](lc_core::language_models::LLMResult)
    /// and can be decoded with `serde_json::from_str`. Requires a model / API
    /// version that supports structured outputs; unsupported ones return 4xx.
    pub fn with_json_schema(mut self, output: JsonSchemaOutput) -> Self {
        self.json_schema = Some(output);
        self
    }
}

#[cfg(test)]
mod role_apply_tests {
    use super::*;

    #[test]
    fn struct_literal_max_tokens_is_preserved_as_host_cap() {
        let mut literal = AnthropicConfig {
            max_tokens: 500,
            ..Default::default()
        };
        assert!(!literal.max_tokens_explicit);
        literal.apply_role_max_tokens(100_000);
        assert_eq!(
            literal.max_tokens, 500,
            "a directly assigned host max_tokens must not be replaced by a role cap"
        );
        literal.apply_role_max_tokens(256);
        assert_eq!(literal.max_tokens, 256);

        // A struct literal value equal to the 4096 placeholder is
        // indistinguishable from the default and may be raised by a role.
        let mut placeholder_literal = AnthropicConfig {
            max_tokens: 4096,
            ..Default::default()
        };
        placeholder_literal.apply_role_max_tokens(8192);
        assert_eq!(placeholder_literal.max_tokens, 8192);
    }

    #[test]
    fn role_max_tokens_replaces_placeholder_but_preserves_explicit_host_cap() {
        let mut config = AnthropicConfig::new("k");
        assert_eq!(config.max_tokens, 4096);
        assert!(!config.max_tokens_explicit);
        config.apply_role_max_tokens(2048);
        assert_eq!(config.max_tokens, 2048);
        assert!(!config.max_tokens_explicit);
        config.apply_role_max_tokens(8192);
        assert_eq!(config.max_tokens, 8192);

        let mut explicit = AnthropicConfig::new("k").with_max_tokens(4096);
        assert!(explicit.max_tokens_explicit);
        explicit.apply_role_max_tokens(8192);
        assert_eq!(
            explicit.max_tokens, 4096,
            "explicit 4096 host cap must be preserved"
        );
        explicit.apply_role_max_tokens(1024);
        assert_eq!(explicit.max_tokens, 1024, "a stricter role cap is allowed");
    }

    #[test]
    fn explicit_prompt_caching_opt_out_is_tracked() {
        let default = AnthropicConfig::new("k");
        assert!(!default.prompt_caching_explicit);
        let off = AnthropicConfig::new("k").with_prompt_caching(false);
        assert!(off.prompt_caching_explicit);
        assert!(!off.prompt_caching);
    }
}
