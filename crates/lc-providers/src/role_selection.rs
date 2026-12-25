//! Role-based model/option selection and effect reporting (0.37.0 F11).
//!
//! A host configures one [`RolePolicy`] per role (planner, executor, judge,
//! ...). [`select_role_model`] resolves the role's model against the declared
//! provider/model capability matrix and reports exactly which options the
//! provider accepts, which optional options fell back, and on what billing
//! basis the cost will be computed. A required option or capability that the
//! provider does not accept is an error, never a silent downgrade. Optional
//! fallbacks record both the requested and the applied value.

use std::collections::BTreeMap;

use lc_core::model_registry::{Capability, ModelCapabilities, ModelRegistry};
use serde::{Deserialize, Serialize};

use crate::capabilities::{apply_provider_defaults, normalize_provider};

/// Reasoning effort requested for a role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    /// Minimal reasoning budget.
    Minimal,
    /// Low reasoning budget.
    Low,
    /// Medium reasoning budget.
    Medium,
    /// High reasoning budget.
    High,
}

impl ReasoningEffort {
    /// Stable machine label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Request option that can be required or optional for a role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestOption {
    /// Provider reasoning effort.
    ReasoningEffort,
    /// Provider fast / priority serving mode.
    FastMode,
    /// Provider-side prompt caching.
    PromptCache,
    /// Provider per-request output token cap.
    MaxOutputTokens,
}

impl RequestOption {
    /// Stable machine label.
    pub fn label(self) -> &'static str {
        match self {
            Self::ReasoningEffort => "reasoning_effort",
            Self::FastMode => "fast_mode",
            Self::PromptCache => "prompt_cache",
            Self::MaxOutputTokens => "max_output_tokens",
        }
    }
}

/// Per-role model, budget and request policy.
#[derive(Debug, Clone, PartialEq)]
pub struct RolePolicy {
    /// Role name (for example `planner` or `judge`).
    pub role: String,
    /// Provider selector.
    pub provider: String,
    /// Model id.
    pub model: String,
    /// Role spend budget in USD, when the host enforces one.
    pub budget_usd: Option<f64>,
    /// Requested reasoning effort.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Whether fast/priority serving is requested.
    pub fast_mode: bool,
    /// Whether provider prompt caching is requested.
    pub prompt_cache: bool,
    /// Optional prompt-cache key (bucket identifier).
    ///
    /// OpenAI only emits `prompt_cache_key` when a key is configured; requesting
    /// prompt caching for OpenAI without a key is a recorded fallback (or an
    /// error when the option is required).
    pub prompt_cache_key: Option<String>,
    /// Per-request output token cap.
    pub max_output_tokens: Option<u32>,
    /// Options that must be supported; unsupported ones fail the selection.
    pub required_options: Vec<RequestOption>,
    /// Capabilities the model must declare (tools, vision, structured output).
    pub required_capabilities: Vec<Capability>,
    /// Whether unsupported *optional* requested options may degrade to an
    /// explicit recorded fallback. `false` makes every unsupported requested
    /// option an error.
    pub allow_option_fallback: bool,
}

impl RolePolicy {
    /// Creates a policy for one role with no optional settings.
    pub fn new(
        role: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            role: role.into(),
            provider: provider.into(),
            model: model.into(),
            budget_usd: None,
            reasoning_effort: None,
            fast_mode: false,
            prompt_cache: false,
            prompt_cache_key: None,
            max_output_tokens: None,
            required_options: Vec::new(),
            required_capabilities: Vec::new(),
            allow_option_fallback: true,
        }
    }

    /// Sets the role spend budget.
    pub fn with_budget_usd(mut self, budget_usd: f64) -> Self {
        self.budget_usd = Some(budget_usd);
        self
    }

    /// Requests a reasoning effort.
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    /// Requests fast/priority serving.
    pub fn with_fast_mode(mut self, fast_mode: bool) -> Self {
        self.fast_mode = fast_mode;
        self
    }

    /// Requests provider prompt caching.
    pub fn with_prompt_cache(mut self, prompt_cache: bool) -> Self {
        self.prompt_cache = prompt_cache;
        self
    }

    /// Sets the prompt-cache bucket key (required for OpenAI to emit
    /// `prompt_cache_key`).
    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    /// Sets the per-request output token cap.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Marks request options as required.
    ///
    /// A required option must also be requested by the policy (for example
    /// `RequestOption::PromptCache` requires `with_prompt_cache(true)`);
    /// otherwise selection fails instead of silently leaving the option off.
    pub fn require_options(mut self, options: &[RequestOption]) -> Self {
        self.required_options = options.to_vec();
        self
    }

    /// Allows or forbids optional fallback for unsupported requested options.
    /// With `false`, an unsupported requested option is an error.
    pub fn with_option_fallback(mut self, allow: bool) -> Self {
        self.allow_option_fallback = allow;
        self
    }

    /// Marks model capabilities as required.
    pub fn require_capabilities(mut self, capabilities: &[Capability]) -> Self {
        self.required_capabilities = capabilities.to_vec();
        self
    }
}

/// Options the provider actually accepts for this request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedOptions {
    /// Reasoning effort that will be sent, when accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Whether fast/priority serving will be sent.
    pub fast_mode: bool,
    /// Whether provider prompt caching will be sent.
    pub prompt_cache: bool,
    /// Output token cap that will be sent, when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

/// Recorded optional fallback: what was requested and what is actually applied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptionFallback {
    /// Option that fell back.
    pub option: RequestOption,
    /// Value requested by the role policy.
    pub requested: String,
    /// Value that will actually be sent.
    pub applied: String,
    /// Why the fallback happened.
    pub reason: String,
}

/// Where the prices used for billing came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PriceSource {
    /// Versioned catalog entry.
    Catalog {
        /// Catalog/price-table version.
        version: String,
    },
    /// Declared by the provider.
    ProviderDeclared,
    /// No prices are known; cost is reported as unknown.
    Unknown,
}

/// Billing basis recorded with the role selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BillingBasis {
    /// Currency (for example `USD`).
    pub currency: String,
    /// Input price per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_per_million: Option<f64>,
    /// Output price per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_per_million: Option<f64>,
    /// Cached input price per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_per_million: Option<f64>,
    /// Price source.
    pub source: PriceSource,
}

impl BillingBasis {
    /// Builds an explicitly unknown billing basis.
    pub fn unknown(currency: impl Into<String>) -> Self {
        Self {
            currency: currency.into(),
            input_per_million: None,
            output_per_million: None,
            cached_input_per_million: None,
            source: PriceSource::Unknown,
        }
    }

    /// Creates a catalog-backed billing basis.
    pub fn catalog(
        currency: impl Into<String>,
        version: impl Into<String>,
        input_per_million: f64,
        output_per_million: f64,
        cached_input_per_million: Option<f64>,
    ) -> Self {
        Self {
            currency: currency.into(),
            input_per_million: Some(input_per_million),
            output_per_million: Some(output_per_million),
            cached_input_per_million,
            source: PriceSource::Catalog {
                version: version.into(),
            },
        }
    }

    /// Whether enough prices are known to compute a cost.
    pub fn is_known(&self) -> bool {
        let valid =
            |price: Option<f64>| price.is_some_and(|price| price.is_finite() && price >= 0.0);
        valid(self.input_per_million)
            && valid(self.output_per_million)
            && self
                .cached_input_per_million
                .is_none_or(|price| price.is_finite() && price >= 0.0)
            && !matches!(self.source, PriceSource::Unknown)
    }

    /// Estimates the cost for the given token counts, or `None` when unknown.
    pub fn estimate_cost(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        cached_input_tokens: u64,
    ) -> Option<f64> {
        if !self.is_known() {
            return None;
        }
        let input = self.input_per_million?;
        let output = self.output_per_million?;
        let cached_tokens = cached_input_tokens.min(input_tokens);
        let cached = cached_tokens as f64 * self.cached_input_per_million.unwrap_or(input);
        let regular_input = (input_tokens - cached_tokens) as f64 * input;
        let total = (regular_input + cached + output_tokens as f64 * output) / 1_000_000.0;
        total.is_finite().then_some(total)
    }
}

/// Result of resolving one role's policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleSelection {
    /// Role name.
    pub role: String,
    /// Provider selector.
    pub provider: String,
    /// Model id.
    pub model: String,
    /// Role spend budget in USD, when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_usd: Option<f64>,
    /// Options the provider accepts and that will be sent.
    pub applied: AppliedOptions,
    /// Prompt-cache key that will be sent with the accepted prompt cache
    /// option, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Optional options that were requested but could not be applied.
    pub fallbacks: Vec<OptionFallback>,
    /// Billing basis recorded with this selection.
    pub billing: BillingBasis,
}

impl RoleSelection {
    /// Effective configuration map suitable for storing in experiment reports.
    pub fn to_config_map(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        map.insert("role".to_string(), self.role.clone());
        map.insert("provider".to_string(), self.provider.clone());
        map.insert("model".to_string(), self.model.clone());
        if let Some(budget) = self.budget_usd {
            map.insert("budget_usd".to_string(), format!("{budget:.6}"));
        }
        map.insert(
            "reasoning_effort".to_string(),
            self.applied
                .reasoning_effort
                .map_or_else(|| "unset".to_string(), |effort| effort.label().to_string()),
        );
        map.insert("fast_mode".to_string(), self.applied.fast_mode.to_string());
        map.insert(
            "prompt_cache".to_string(),
            self.applied.prompt_cache.to_string(),
        );
        if let Some(key) = &self.prompt_cache_key {
            map.insert("prompt_cache_key".to_string(), key.clone());
        }
        if let Some(max) = self.applied.max_output_tokens {
            map.insert("max_output_tokens".to_string(), max.to_string());
        }
        if !self.billing.is_known() {
            map.insert("billing".to_string(), "unknown".to_string());
        }
        for fallback in &self.fallbacks {
            map.insert(
                format!("fallback.{}", fallback.option.label()),
                format!(
                    "requested={} applied={}",
                    fallback.requested, fallback.applied
                ),
            );
        }
        map
    }
}

/// Role selection errors.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RoleSelectionError {
    /// Role, provider or model is empty.
    #[error("role, provider and model must not be empty")]
    EmptyIdentity,
    /// Role budget is negative or not finite.
    #[error("role budget {0} must be a finite non-negative USD amount")]
    InvalidBudget(f64),
    /// A required model capability is not declared.
    #[error(
        "model '{model}' on provider '{provider}' does not declare required capability '{capability}'"
    )]
    UnsupportedCapability {
        /// Provider selector.
        provider: String,
        /// Model id.
        model: String,
        /// Missing capability label.
        capability: String,
    },
    /// A required request option is not accepted by the provider.
    #[error(
        "provider '{provider}' does not accept required option '{option}' (requested: {requested})"
    )]
    UnsupportedRequiredOption {
        /// Provider selector.
        provider: String,
        /// Option name.
        option: String,
        /// Requested value.
        requested: String,
    },
    /// A required option was not actually requested by the policy.
    #[error("required option '{0}' was not requested by the role policy")]
    RequiredOptionNotRequested(String),
    /// A requested option value is invalid (for example max_output_tokens = 0).
    #[error("invalid value for request option: {0}")]
    InvalidOptionValue(String),
    /// An apply helper was called with a selection resolved for another provider.
    #[error("selection provider '{selection_provider}' does not match target provider '{target_provider}'")]
    ProviderMismatch {
        /// Provider in the selection.
        selection_provider: String,
        /// Provider of the config being modified.
        target_provider: String,
    },
}

/// Providers whose request builder actually sends a reasoning-effort value.
///
/// Only providers with an explicit request contract and message-level tests
/// are listed. Fast mode has no provider mapping yet.
fn provider_supports_reasoning_effort(provider: &str) -> bool {
    matches!(normalize_provider(provider).as_str(), "openai")
}

/// Providers whose request builder actually maps provider-side prompt caching.
fn provider_supports_prompt_cache(provider: &str) -> bool {
    matches!(
        normalize_provider(provider).as_str(),
        "openai" | "anthropic"
    )
}

/// Providers whose framework apply helper actually writes `max_output_tokens`.
fn provider_supports_max_output(provider: &str) -> bool {
    // Only providers with a real framework apply helper and request mapping may
    // report `max_output_tokens` as accepted. Other providers get an explicit
    // fallback instead of claiming an option the framework cannot apply.
    matches!(
        normalize_provider(provider).as_str(),
        "openai" | "anthropic"
    )
}

/// No provider adapter currently sends a fast/priority serving option. A
/// requested fast mode is therefore reported as an explicit fallback (or an
/// error when required), never silently claimed as accepted.
fn provider_supports_fast_mode(_provider: &str) -> bool {
    false
}

/// Resolves a role's model and request options against the built-in provider
/// capability defaults and records the billing basis.
pub fn select_role_model(
    policy: &RolePolicy,
    billing: &BillingBasis,
) -> Result<RoleSelection, RoleSelectionError> {
    let registry = apply_provider_defaults(ModelRegistry::new());
    select_role_model_with_registry(policy, billing, &registry)
}

/// Resolves a role's model and request options against a caller-supplied
/// capability registry (for example a catalog with per-model overrides).
pub fn select_role_model_with_registry(
    policy: &RolePolicy,
    billing: &BillingBasis,
    registry: &ModelRegistry,
) -> Result<RoleSelection, RoleSelectionError> {
    if policy.role.trim().is_empty()
        || policy.provider.trim().is_empty()
        || policy.model.trim().is_empty()
    {
        return Err(RoleSelectionError::EmptyIdentity);
    }
    if policy
        .budget_usd
        .is_some_and(|budget| !budget.is_finite() || budget < 0.0)
    {
        return Err(RoleSelectionError::InvalidBudget(
            policy.budget_usd.unwrap_or_default(),
        ));
    }
    if policy.max_output_tokens == Some(0) {
        return Err(RoleSelectionError::InvalidOptionValue(
            "max_output_tokens must be greater than 0".to_string(),
        ));
    }
    let normalized = normalize_provider(&policy.provider);
    let check = registry.check(&normalized, &policy.model, &policy.required_capabilities);
    if let Some(missing) = check.missing.first() {
        return Err(RoleSelectionError::UnsupportedCapability {
            provider: policy.provider.clone(),
            model: policy.model.clone(),
            capability: missing.label().to_string(),
        });
    }
    let declared = check.declared;
    let capabilities: ModelCapabilities = check.capabilities;

    let requested_flags = |option: RequestOption| -> bool {
        match option {
            RequestOption::ReasoningEffort => policy.reasoning_effort.is_some(),
            RequestOption::FastMode => policy.fast_mode,
            RequestOption::PromptCache => policy.prompt_cache,
            RequestOption::MaxOutputTokens => policy.max_output_tokens.is_some(),
        }
    };
    for option in &policy.required_options {
        if !requested_flags(*option) {
            return Err(RoleSelectionError::RequiredOptionNotRequested(
                option.label().to_string(),
            ));
        }
    }

    let provider_is_openai = normalize_provider(&policy.provider) == "openai";
    let supports_reasoning =
        declared && capabilities.reasoning && provider_supports_reasoning_effort(&policy.provider);
    // OpenAI only sends `prompt_cache_key` when a key is configured; a keyless
    // `PromptCache` is a no-op there, so the option is only accepted with a key.
    let supports_prompt_cache = declared
        && capabilities.prompt_cache
        && provider_supports_prompt_cache(&policy.provider)
        && (!provider_is_openai || policy.prompt_cache_key.is_some());
    let supports_fast_mode = declared && provider_supports_fast_mode(&policy.provider);
    let supports_max_output = declared && provider_supports_max_output(&policy.provider);

    let mut applied = AppliedOptions {
        reasoning_effort: None,
        fast_mode: false,
        prompt_cache: false,
        max_output_tokens: None,
    };
    let mut fallbacks = Vec::new();
    let mut handle = |option: RequestOption,
                      requested: bool,
                      supported: bool,
                      requested_label: String,
                      applied_label: String,
                      reason: String|
     -> Result<(), RoleSelectionError> {
        if !requested {
            return Ok(());
        }
        if supported {
            return Ok(());
        }
        if policy.required_options.contains(&option) || !policy.allow_option_fallback {
            return Err(RoleSelectionError::UnsupportedRequiredOption {
                provider: policy.provider.clone(),
                option: option.label().to_string(),
                requested: requested_label,
            });
        }
        fallbacks.push(OptionFallback {
            option,
            requested: requested_label,
            applied: applied_label,
            reason,
        });
        Ok(())
    };

    let reasoning_requested = policy.reasoning_effort.is_some();
    let reasoning_reason = if !declared {
        format!(
            "provider '{}' has no declared capability contract; reasoning_effort is not supported",
            policy.provider
        )
    } else if !capabilities.reasoning {
        format!(
            "provider '{}' does not declare the reasoning capability; reasoning_effort is not supported",
            policy.provider
        )
    } else {
        format!(
            "provider '{}' has no request mapping implemented for reasoning_effort",
            policy.provider
        )
    };
    handle(
        RequestOption::ReasoningEffort,
        reasoning_requested,
        supports_reasoning,
        policy
            .reasoning_effort
            .map_or_else(String::new, |effort| effort.label().to_string()),
        "unset".to_string(),
        reasoning_reason,
    )?;
    if reasoning_requested && supports_reasoning {
        applied.reasoning_effort = policy.reasoning_effort;
    }

    let fast_reason = if !declared {
        format!(
            "provider '{}' has no declared capability contract; fast mode is not supported",
            policy.provider
        )
    } else {
        format!(
            "provider '{}' has no request mapping implemented for fast_mode",
            policy.provider
        )
    };
    handle(
        RequestOption::FastMode,
        policy.fast_mode,
        supports_fast_mode,
        "on".to_string(),
        "off".to_string(),
        fast_reason,
    )?;
    if policy.fast_mode && supports_fast_mode {
        applied.fast_mode = true;
    }

    let prompt_cache_reason = if !declared {
        format!(
            "provider '{}' has no declared capability contract; prompt_cache is not supported",
            policy.provider
        )
    } else if !capabilities.prompt_cache {
        format!(
            "provider '{}' does not declare the prompt_cache capability; prompt_cache is not supported",
            policy.provider
        )
    } else if !provider_supports_prompt_cache(&policy.provider) {
        format!(
            "provider '{}' has no request mapping implemented for prompt_cache",
            policy.provider
        )
    } else {
        format!(
            "provider '{}' only sends prompt_cache_key when a prompt_cache_key is configured; prompt_cache is a no-op without a key",
            policy.provider
        )
    };
    handle(
        RequestOption::PromptCache,
        policy.prompt_cache,
        supports_prompt_cache,
        "on".to_string(),
        "off".to_string(),
        prompt_cache_reason,
    )?;
    let mut prompt_cache_key = None;
    if policy.prompt_cache && supports_prompt_cache {
        applied.prompt_cache = true;
        prompt_cache_key = policy.prompt_cache_key.clone();
    }

    let max_requested = policy.max_output_tokens.is_some();
    let max_reason = if !declared {
        format!(
            "provider '{}' has no declared capability contract; max_output_tokens is not supported",
            policy.provider
        )
    } else {
        format!(
            "provider '{}' has no framework apply mapping for max_output_tokens",
            policy.provider
        )
    };
    handle(
        RequestOption::MaxOutputTokens,
        max_requested,
        supports_max_output,
        policy
            .max_output_tokens
            .map_or_else(String::new, |max| max.to_string()),
        "unset".to_string(),
        max_reason,
    )?;
    if max_requested && supports_max_output {
        applied.max_output_tokens = policy.max_output_tokens;
    }

    Ok(RoleSelection {
        role: policy.role.clone(),
        provider: policy.provider.clone(),
        model: policy.model.clone(),
        budget_usd: policy.budget_usd,
        applied,
        prompt_cache_key,
        fallbacks,
        billing: billing.clone(),
    })
}

/// Applies the options actually accepted by the provider to an OpenAI config.
///
/// Only `applied` values are applied; fallbacks are not injected. The
/// selection's provider must normalize to `openai`. Existing, stricter host
/// configuration is preserved: an existing `reasoning_effort` is kept,
/// `max_tokens` takes the smaller cap, and an existing `prompt_cache` keeps its
/// TTL/breakpoint settings while receiving the selection's
/// `prompt_cache_key` (a keyless host `PromptCache` would be a no-op for
/// OpenAI even though the selection reports prompt caching as applied).
pub fn apply_to_openai_config(
    selection: &RoleSelection,
    config: &mut crate::openai::OpenAIConfig,
) -> Result<(), RoleSelectionError> {
    if normalize_provider(&selection.provider) != "openai" {
        return Err(RoleSelectionError::ProviderMismatch {
            selection_provider: selection.provider.clone(),
            target_provider: "openai".to_string(),
        });
    }
    if let Some(effort) = selection.applied.reasoning_effort {
        if config.reasoning_effort.is_none() {
            config.reasoning_effort = Some(effort.label().to_string());
        }
    }
    if let Some(max) = selection.applied.max_output_tokens {
        let requested = max as usize;
        config.max_tokens = Some(
            config
                .max_tokens
                .map_or(requested, |existing| existing.min(requested)),
        );
    }
    if selection.applied.prompt_cache {
        if let Some(key) = &selection.prompt_cache_key {
            // Preserve any host-provided PromptCache settings (TTL, last-message
            // breakpoint) while ensuring the applied key is actually present:
            // a keyless host PromptCache would make the OpenAI request a no-op
            // even though the selection reports prompt_cache as applied.
            config.prompt_cache = Some(match config.prompt_cache.take() {
                Some(existing) => existing.with_key(key.clone()),
                None => lc_core::PromptCache::new().with_key(key.clone()),
            });
        }
    }
    Ok(())
}

/// Applies the options actually accepted by the provider to an Anthropic config.
///
/// The selection's provider must normalize to `anthropic`; existing stricter
/// `max_tokens`/prompt-cache configuration is preserved.
pub fn apply_to_anthropic_config(
    selection: &RoleSelection,
    config: &mut crate::providers::AnthropicConfig,
) -> Result<(), RoleSelectionError> {
    if normalize_provider(&selection.provider) != "anthropic" {
        return Err(RoleSelectionError::ProviderMismatch {
            selection_provider: selection.provider.clone(),
            target_provider: "anthropic".to_string(),
        });
    }
    if let Some(max) = selection.applied.max_output_tokens {
        config.apply_role_max_tokens(max as usize);
    }
    if selection.applied.prompt_cache {
        // Preserve any explicit host cache decision (including an explicit
        // disable via `with_prompt_caching(false)`) and existing custom cache.
        if !config.prompt_caching_explicit
            && config.prompt_cache.is_none()
            && config.prompt_cache_ttl.is_none()
        {
            config.prompt_caching = true;
            config.prompt_cache = Some(lc_core::PromptCache::new());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known_billing() -> BillingBasis {
        BillingBasis::catalog("USD", "2026-12", 2.0, 8.0, Some(0.5))
    }

    #[test]
    fn openai_applies_reasoning_and_prompt_cache_and_reports_fast_mode_fallback() {
        let policy = RolePolicy::new("executor", "openai", "gpt-5")
            .with_budget_usd(1.5)
            .with_reasoning_effort(ReasoningEffort::High)
            .with_fast_mode(true)
            .with_prompt_cache(true)
            .with_prompt_cache_key("role-cache-key")
            .with_max_output_tokens(2048)
            .require_options(&[
                RequestOption::ReasoningEffort,
                RequestOption::PromptCache,
                RequestOption::MaxOutputTokens,
            ])
            .require_capabilities(&[Capability::Tools]);
        let selection = select_role_model(&policy, &known_billing()).unwrap();
        assert_eq!(
            selection.applied.reasoning_effort,
            Some(ReasoningEffort::High)
        );
        assert!(!selection.applied.fast_mode);
        assert!(selection.applied.prompt_cache);
        assert_eq!(
            selection.prompt_cache_key.as_deref(),
            Some("role-cache-key")
        );
        assert_eq!(selection.applied.max_output_tokens, Some(2048));
        // Fast mode has no request mapping and is an explicit optional fallback.
        assert_eq!(selection.fallbacks.len(), 1);
        let fast = &selection.fallbacks[0];
        assert_eq!(fast.option, RequestOption::FastMode);
        assert_eq!(fast.requested, "on");
        assert_eq!(fast.applied, "off");
        let map = selection.to_config_map();
        assert_eq!(map.get("model").map(String::as_str), Some("gpt-5"));
        assert_eq!(
            map.get("reasoning_effort").map(String::as_str),
            Some("high")
        );
        assert!(map.contains_key("fallback.fast_mode"));

        // Required fast mode is an explicit error instead of a silent downgrade.
        let required = RolePolicy::new("executor", "openai", "gpt-5")
            .with_fast_mode(true)
            .require_options(&[RequestOption::FastMode]);
        let error = select_role_model(&required, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedRequiredOption { .. }
        ));
    }

    #[test]
    fn apply_helpers_apply_only_accepted_options_to_provider_configs() {
        let openai_policy = RolePolicy::new("executor", "openai", "gpt-5")
            .with_reasoning_effort(ReasoningEffort::Medium)
            .with_fast_mode(true)
            .with_prompt_cache(true)
            .with_prompt_cache_key("openai-key")
            .with_max_output_tokens(1024);
        let selection = select_role_model(&openai_policy, &known_billing()).unwrap();
        let mut openai = crate::openai::OpenAIConfig::new("k");
        apply_to_openai_config(&selection, &mut openai).unwrap();
        assert_eq!(openai.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(openai.max_tokens, Some(1024));
        assert_eq!(
            openai.prompt_cache.as_ref().and_then(|cache| cache.key()),
            Some("openai-key")
        );

        let anthropic_policy = RolePolicy::new("judge", "anthropic", "claude-sonnet")
            .with_reasoning_effort(ReasoningEffort::High)
            .with_prompt_cache(true)
            .with_max_output_tokens(512);
        let selection = select_role_model(&anthropic_policy, &known_billing()).unwrap();
        // Anthropic config does not map a reasoning-effort string: explicit fallback.
        assert!(selection.fallbacks.iter().any(|fallback| {
            fallback.option == RequestOption::ReasoningEffort && fallback.applied == "unset"
        }));
        let mut anthropic = crate::providers::AnthropicConfig::new("k");
        apply_to_anthropic_config(&selection, &mut anthropic).unwrap();
        assert_eq!(anthropic.max_tokens, 512);
        assert!(anthropic.prompt_caching);
        assert!(anthropic.prompt_cache.is_some());
    }

    #[test]
    fn required_unsupported_option_fails_instead_of_silently_downgrading() {
        let policy = RolePolicy::new("executor", "llama-cpp", "local")
            .with_prompt_cache(true)
            .require_options(&[RequestOption::PromptCache]);
        let error = select_role_model(&policy, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedRequiredOption { .. }
        ));
        assert!(error.to_string().contains("prompt_cache"));
    }

    #[test]
    fn optional_unsupported_option_records_requested_and_applied_values() {
        let policy = RolePolicy::new("executor", "llama-cpp", "local")
            .with_fast_mode(true)
            .with_prompt_cache(true);
        let selection = select_role_model(&policy, &known_billing()).unwrap();
        assert!(!selection.applied.fast_mode);
        assert!(!selection.applied.prompt_cache);
        assert_eq!(selection.fallbacks.len(), 2);
        let fast = selection
            .fallbacks
            .iter()
            .find(|fallback| fallback.option == RequestOption::FastMode)
            .unwrap();
        assert_eq!(fast.requested, "on");
        assert_eq!(fast.applied, "off");
        assert!(selection.to_config_map().contains_key("fallback.fast_mode"));
    }

    #[test]
    fn openai_prompt_cache_without_key_is_an_explicit_fallback_or_error() {
        let optional = RolePolicy::new("executor", "openai", "gpt-5").with_prompt_cache(true);
        let selection = select_role_model(&optional, &known_billing()).unwrap();
        assert!(!selection.applied.prompt_cache);
        assert!(selection.prompt_cache_key.is_none());
        let fallback = selection
            .fallbacks
            .iter()
            .find(|fallback| fallback.option == RequestOption::PromptCache)
            .expect("missing-key fallback must be recorded");
        assert_eq!(fallback.requested, "on");
        assert_eq!(fallback.applied, "off");
        assert!(fallback.reason.contains("prompt_cache_key"));

        let mut config = crate::openai::OpenAIConfig::new("k");
        apply_to_openai_config(&selection, &mut config).unwrap();
        assert!(config.prompt_cache.is_none());

        let required = RolePolicy::new("executor", "openai", "gpt-5")
            .with_prompt_cache(true)
            .require_options(&[RequestOption::PromptCache]);
        let error = select_role_model(&required, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedRequiredOption { .. }
        ));
    }

    #[test]
    fn apply_to_openai_config_adds_key_to_existing_keyless_prompt_cache() {
        let policy = RolePolicy::new("executor", "openai", "gpt-5")
            .with_prompt_cache(true)
            .with_prompt_cache_key("role-cache-key");
        let selection = select_role_model(&policy, &known_billing()).unwrap();
        assert!(selection.applied.prompt_cache);
        assert_eq!(
            selection.prompt_cache_key.as_deref(),
            Some("role-cache-key")
        );

        // Host already supplied a keyless PromptCache: the applied selection
        // must not leave OpenAI with a no-op cache request.
        let mut config = crate::openai::OpenAIConfig::new("k");
        config.prompt_cache = Some(
            lc_core::PromptCache::new()
                .with_ttl("1h")
                .with_last_message_breakpoint(true),
        );
        apply_to_openai_config(&selection, &mut config).unwrap();
        let cache = config.prompt_cache.expect("prompt cache must stay set");
        assert_eq!(cache.key(), Some("role-cache-key"));
        assert_eq!(cache.ttl(), Some("1h"), "host settings must be preserved");
        assert!(cache.caches_last_message());

        // An existing host key is replaced by the applied role key.
        let mut config = crate::openai::OpenAIConfig::new("k");
        config.prompt_cache = Some(lc_core::PromptCache::new().with_key("host-key"));
        apply_to_openai_config(&selection, &mut config).unwrap();
        assert_eq!(
            config.prompt_cache.as_ref().and_then(|cache| cache.key()),
            Some("role-cache-key")
        );
    }

    #[test]
    fn missing_required_capability_is_an_error() {
        let policy = RolePolicy::new("executor", "llama-cpp", "local")
            .require_capabilities(&[Capability::Tools]);
        let error = select_role_model(&policy, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedCapability { .. }
        ));
        let unknown = RolePolicy::new("executor", "nope", "m");
        assert!(select_role_model(&unknown, &known_billing()).is_ok());
        assert!(
            select_role_model(&RolePolicy::new("", "openai", "gpt-5"), &known_billing()).is_err()
        );
        assert!(matches!(
            select_role_model(
                &RolePolicy::new("judge", "openai", "gpt-5").with_budget_usd(-1.0),
                &known_billing()
            ),
            Err(RoleSelectionError::InvalidBudget(_))
        ));
    }

    #[test]
    fn unknown_billing_is_reported_and_never_guessed() {
        let policy = RolePolicy::new("judge", "openai", "gpt-5");
        let unknown = BillingBasis::unknown("USD");
        let selection = select_role_model(&policy, &unknown).unwrap();
        assert!(!selection.billing.is_known());
        assert_eq!(
            selection.billing.estimate_cost(1_000_000, 1_000_000, 0),
            None
        );
        assert_eq!(
            selection.to_config_map().get("billing").map(String::as_str),
            Some("unknown")
        );
    }

    #[test]
    fn known_billing_estimates_cost_with_cache_discount() {
        let billing = known_billing();
        // 1M input (half cached) + 1M output = 0.5*2 + 0.5*0.5 + 8 = 9.25
        let cost = billing
            .estimate_cost(1_000_000, 1_000_000, 500_000)
            .unwrap();
        assert!((cost - 9.25).abs() < 1e-9);

        // Cached tokens are a subset of input tokens; an over-reported cached
        // count must not be billed as additional tokens.
        let clamped = billing.estimate_cost(100, 0, 1_000).unwrap();
        assert!((clamped - 0.00005).abs() < 1e-12);
        let invalid = BillingBasis::catalog("USD", "v1", f64::NAN, 8.0, None);
        assert!(!invalid.is_known());
        assert_eq!(invalid.estimate_cost(1_000_000, 1_000_000, 0), None);
    }

    #[test]
    fn provider_aliases_and_case_are_normalized_for_capabilities_and_options() {
        for alias in ["OpenAI", " openai ", "OPENAI"] {
            let policy = RolePolicy::new("executor", alias, "gpt-5")
                .with_reasoning_effort(ReasoningEffort::High)
                .with_prompt_cache(true)
                .with_prompt_cache_key("alias-key")
                .require_capabilities(&[Capability::Tools]);
            let selection = select_role_model(&policy, &known_billing()).unwrap();
            assert_eq!(
                selection.applied.reasoning_effort,
                Some(ReasoningEffort::High)
            );
            assert!(selection.applied.prompt_cache);
            assert!(selection.fallbacks.is_empty());
        }
        for alias in ["Anthropic", " anthropic "] {
            let policy =
                RolePolicy::new("executor", alias, "claude-sonnet").with_max_output_tokens(128);
            let selection = select_role_model(&policy, &known_billing()).unwrap();
            assert_eq!(selection.applied.max_output_tokens, Some(128));
        }
        for alias in [
            "azure-openai",
            "llama.cpp",
            "openai_compatible",
            "openai-compatible",
        ] {
            let policy = RolePolicy::new("executor", alias, "m").with_max_output_tokens(128);
            let selection = select_role_model(&policy, &known_billing()).unwrap();
            assert_eq!(selection.applied.max_output_tokens, None);
            assert!(selection.fallbacks.iter().any(|fallback| {
                fallback.option == RequestOption::MaxOutputTokens
                    && fallback.reason.contains("no framework apply mapping")
            }));
        }
        let llama = RolePolicy::new("executor", "llama.cpp", "local")
            .with_reasoning_effort(ReasoningEffort::Low);
        let selection = select_role_model(&llama, &known_billing()).unwrap();
        assert!(selection
            .fallbacks
            .iter()
            .any(|f| f.option == RequestOption::ReasoningEffort
                && f.reason
                    .contains("does not declare the reasoning capability")));
    }

    #[test]
    fn custom_registry_model_overrides_provider_defaults() {
        use lc_core::model_registry::ModelInfo;
        let mut registry = apply_provider_defaults(ModelRegistry::new());
        registry.register(
            ModelInfo::new("custom", "no-tools", 128_000, lc_core::ModelPrice::free())
                .with_capabilities(ModelCapabilities::default()),
        );
        // Provider defaults would allow tools for "custom"? Not declared, so
        // unknown; an exact model entry with tools=false must be honored.
        let policy = RolePolicy::new("executor", "openai", "gpt-4o")
            .require_capabilities(&[Capability::Tools]);
        assert!(select_role_model_with_registry(&policy, &known_billing(), &registry).is_ok());
        registry.register(
            ModelInfo::new("openai", "gpt-4o", 128_000, lc_core::ModelPrice::free())
                .with_capabilities(ModelCapabilities::default()),
        );
        let error =
            select_role_model_with_registry(&policy, &known_billing(), &registry).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedCapability { .. }
        ));
    }

    #[test]
    fn apply_helpers_reject_wrong_provider_and_preserve_stricter_config() {
        let selection = select_role_model(
            &RolePolicy::new("judge", "anthropic", "claude-sonnet").with_prompt_cache(true),
            &known_billing(),
        )
        .unwrap();
        let mut openai = crate::openai::OpenAIConfig::new("k");
        assert!(matches!(
            apply_to_openai_config(&selection, &mut openai),
            Err(RoleSelectionError::ProviderMismatch { .. })
        ));
        let mut anthropic = crate::providers::AnthropicConfig::new("k");
        anthropic.max_tokens = 100;
        apply_to_anthropic_config(&selection, &mut anthropic).unwrap();
        assert_eq!(
            anthropic.max_tokens, 100,
            "must not loosen a smaller host cap"
        );

        let selection = select_role_model(
            &RolePolicy::new("executor", "openai", "gpt-5")
                .with_max_output_tokens(4096)
                .with_reasoning_effort(ReasoningEffort::Low),
            &known_billing(),
        )
        .unwrap();
        let mut openai = crate::openai::OpenAIConfig::new("k")
            .with_max_tokens(512)
            .with_reasoning_effort("high");
        apply_to_openai_config(&selection, &mut openai).unwrap();
        assert_eq!(openai.max_tokens, Some(512));
        assert_eq!(openai.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn required_unrequested_option_and_strict_fallback_are_rejected() {
        let required_not_requested = RolePolicy::new("executor", "openai", "gpt-5")
            .require_options(&[RequestOption::PromptCache]);
        let error = select_role_model(&required_not_requested, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::RequiredOptionNotRequested(_)
        ));

        let strict = RolePolicy::new("executor", "openai", "gpt-5")
            .with_fast_mode(true)
            .with_option_fallback(false);
        let error = select_role_model(&strict, &known_billing()).unwrap_err();
        assert!(matches!(
            error,
            RoleSelectionError::UnsupportedRequiredOption { .. }
        ));
    }

    #[test]
    fn fallback_reason_distinguishes_missing_capability_from_missing_mapping() {
        let anthropic = RolePolicy::new("judge", "anthropic", "claude-sonnet")
            .with_reasoning_effort(ReasoningEffort::High);
        let selection = select_role_model(&anthropic, &known_billing()).unwrap();
        let reasoning = selection
            .fallbacks
            .iter()
            .find(|fallback| fallback.option == RequestOption::ReasoningEffort)
            .unwrap();
        assert!(
            reasoning.reason.contains("no request mapping implemented"),
            "unexpected reason: {}",
            reasoning.reason
        );

        let llama = RolePolicy::new("executor", "llama-cpp", "local").with_prompt_cache(true);
        let selection = select_role_model(&llama, &known_billing()).unwrap();
        let cache = selection
            .fallbacks
            .iter()
            .find(|fallback| fallback.option == RequestOption::PromptCache)
            .unwrap();
        assert!(
            cache
                .reason
                .contains("does not declare the prompt_cache capability"),
            "unexpected reason: {}",
            cache.reason
        );
    }

    #[test]
    fn billing_estimate_stays_finite_for_extreme_token_counts() {
        let billing = BillingBasis::catalog("USD", "v1", f64::MAX, f64::MAX, None);
        assert!(billing.is_known());
        assert_eq!(billing.estimate_cost(u64::MAX, u64::MAX, u64::MAX), None);
    }

    #[test]
    fn max_output_tokens_zero_is_rejected_and_anthropic_default_cap_is_not_swallowed() {
        let zero = RolePolicy::new("executor", "openai", "gpt-5").with_max_output_tokens(0);
        assert!(matches!(
            select_role_model(&zero, &known_billing()),
            Err(RoleSelectionError::InvalidOptionValue(_))
        ));

        // Anthropic default 1024 is a placeholder: a role asking for 2048 gets 2048.
        let policy =
            RolePolicy::new("executor", "anthropic", "claude-sonnet").with_max_output_tokens(2048);
        let selection = select_role_model(&policy, &known_billing()).unwrap();
        assert_eq!(selection.applied.max_output_tokens, Some(2048));
        let mut config = crate::providers::AnthropicConfig::new("k");
        assert_eq!(config.max_tokens, 4096);
        apply_to_anthropic_config(&selection, &mut config).unwrap();
        assert_eq!(config.max_tokens, 2048);

        // Explicit host cap below the default stays stricter.
        let mut stricter = crate::providers::AnthropicConfig::new("k").with_max_tokens(512);
        apply_to_anthropic_config(&selection, &mut stricter).unwrap();
        assert_eq!(stricter.max_tokens, 512);

        // Existing custom prompt-cache config is preserved.
        let cache_policy =
            RolePolicy::new("executor", "anthropic", "claude-sonnet").with_prompt_cache(true);
        let selection = select_role_model(&cache_policy, &known_billing()).unwrap();
        let mut custom = crate::providers::AnthropicConfig::new("k");
        custom.prompt_cache = Some(lc_core::PromptCache::new().with_key("custom-key"));
        custom.prompt_caching = false;
        apply_to_anthropic_config(&selection, &mut custom).unwrap();
        assert_eq!(
            custom.prompt_cache.as_ref().and_then(|cache| cache.key()),
            Some("custom-key")
        );
        assert!(!custom.prompt_caching);
    }

    #[test]
    fn anthropic_explicit_prompt_cache_disable_and_explicit_4096_cap_are_preserved() {
        let cache_policy =
            RolePolicy::new("executor", "anthropic", "claude-sonnet").with_prompt_cache(true);
        let selection = select_role_model(&cache_policy, &known_billing()).unwrap();
        let mut explicitly_disabled =
            crate::providers::AnthropicConfig::new("k").with_prompt_caching(false);
        apply_to_anthropic_config(&selection, &mut explicitly_disabled).unwrap();
        assert!(!explicitly_disabled.prompt_caching);
        assert!(explicitly_disabled.prompt_cache.is_none());

        let max_policy =
            RolePolicy::new("executor", "anthropic", "claude-sonnet").with_max_output_tokens(8192);
        let selection = select_role_model(&max_policy, &known_billing()).unwrap();
        let mut explicit_cap = crate::providers::AnthropicConfig::new("k").with_max_tokens(4096);
        apply_to_anthropic_config(&selection, &mut explicit_cap).unwrap();
        assert_eq!(
            explicit_cap.max_tokens, 4096,
            "explicit host 4096 cap must not be treated as the placeholder default"
        );
        let mut placeholder = crate::providers::AnthropicConfig::new("k");
        apply_to_anthropic_config(&selection, &mut placeholder).unwrap();
        assert_eq!(placeholder.max_tokens, 8192);
    }

    #[test]
    fn bedrock_prompt_cache_and_unmapped_max_output_report_fallbacks() {
        let bedrock =
            RolePolicy::new("judge", "bedrock", "anthropic.claude").with_prompt_cache(true);
        let selection = select_role_model(&bedrock, &known_billing()).unwrap();
        assert!(selection.fallbacks.iter().any(|fallback| {
            fallback.option == RequestOption::PromptCache
                && fallback
                    .reason
                    .contains("does not declare the prompt_cache capability")
        }));

        let unknown = RolePolicy::new("judge", "unknown-provider", "m").with_max_output_tokens(512);
        let selection = select_role_model(&unknown, &known_billing()).unwrap();
        assert!(selection.applied.max_output_tokens.is_none());
        assert!(selection.fallbacks.iter().any(|fallback| {
            fallback.option == RequestOption::MaxOutputTokens
                && fallback.reason.contains("no declared capability contract")
        }));
    }
    #[test]
    fn anthropic_cross_role_max_tokens_preserves_host_cap_across_reapply() {
        let policy = |role: &str, max: u32| {
            RolePolicy::new(role, "anthropic", "claude-sonnet").with_max_output_tokens(max)
        };
        let mut config = crate::providers::AnthropicConfig::new("k").with_max_tokens(8192);
        let role_a = select_role_model(&policy("a", 2048), &known_billing()).unwrap();
        apply_to_anthropic_config(&role_a, &mut config).unwrap();
        assert_eq!(config.max_tokens, 2048);
        assert!(config.max_tokens_role_applied);

        // Role B may widen beyond role A's tighter cap, up to the host cap.
        let role_b = select_role_model(&policy("b", 4096), &known_billing()).unwrap();
        apply_to_anthropic_config(&role_b, &mut config).unwrap();
        assert_eq!(config.max_tokens, 4096);

        // Role C cannot exceed the explicit host cap.
        let role_c = select_role_model(&policy("c", 20000), &known_billing()).unwrap();
        apply_to_anthropic_config(&role_c, &mut config).unwrap();
        assert_eq!(config.max_tokens, 8192);

        // Default placeholder is not a host cap: roles may adjust freely.
        let mut defaulted = crate::providers::AnthropicConfig::new("k");
        let tight = select_role_model(&policy("a", 1024), &known_billing()).unwrap();
        apply_to_anthropic_config(&tight, &mut defaulted).unwrap();
        assert_eq!(defaulted.max_tokens, 1024);
        let wide = select_role_model(&policy("b", 4096), &known_billing()).unwrap();
        apply_to_anthropic_config(&wide, &mut defaulted).unwrap();
        assert_eq!(defaulted.max_tokens, 4096);
    }
}
