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

use crate::capabilities::apply_provider_defaults;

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
    /// Per-request output token cap.
    pub max_output_tokens: Option<u32>,
    /// Options that must be supported; unsupported ones fail the selection.
    pub required_options: Vec<RequestOption>,
    /// Capabilities the model must declare (tools, vision, structured output).
    pub required_capabilities: Vec<Capability>,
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
            max_output_tokens: None,
            required_options: Vec::new(),
            required_capabilities: Vec::new(),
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

    /// Sets the per-request output token cap.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Marks request options as required.
    pub fn require_options(mut self, options: &[RequestOption]) -> Self {
        self.required_options = options.to_vec();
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
        Some((regular_input + cached + output_tokens as f64 * output) / 1_000_000.0)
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
}

fn normalized_provider(provider: &str) -> String {
    provider.trim().to_ascii_lowercase().replace('_', "-")
}

/// Providers whose request builder actually sends a reasoning-effort value.
fn provider_supports_reasoning_effort(provider: &str) -> bool {
    matches!(normalized_provider(provider).as_str(), "openai")
}

/// Providers whose request builder actually maps provider-side prompt caching.
fn provider_supports_prompt_cache(provider: &str) -> bool {
    matches!(
        normalized_provider(provider).as_str(),
        "openai" | "anthropic"
    )
}

/// No provider adapter currently sends a fast/priority serving option. A
/// requested fast mode is therefore reported as an explicit fallback (or an
/// error when required), never silently claimed as accepted.
fn provider_supports_fast_mode(_provider: &str) -> bool {
    false
}

/// Resolves a role's model and request options against declared provider
/// capabilities and records the billing basis.
pub fn select_role_model(
    policy: &RolePolicy,
    billing: &BillingBasis,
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
    let registry = apply_provider_defaults(ModelRegistry::new());
    let check = registry.check(
        &policy.provider,
        &policy.model,
        &policy.required_capabilities,
    );
    if let Some(missing) = check.missing.first() {
        return Err(RoleSelectionError::UnsupportedCapability {
            provider: policy.provider.clone(),
            model: policy.model.clone(),
            capability: missing.label().to_string(),
        });
    }
    let declared = check.declared;
    let capabilities: ModelCapabilities = check.capabilities;

    // Unknown providers declare nothing except streaming, so requested options
    // are treated as unsupported rather than assumed. Support also requires a
    // request builder that actually maps the option.
    let supports_reasoning =
        declared && capabilities.reasoning && provider_supports_reasoning_effort(&policy.provider);
    let supports_prompt_cache =
        declared && capabilities.prompt_cache && provider_supports_prompt_cache(&policy.provider);
    let supports_fast_mode = declared && provider_supports_fast_mode(&policy.provider);
    let supports_max_output = declared;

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
                      applied_label: String|
     -> Result<(), RoleSelectionError> {
        if !requested {
            return Ok(());
        }
        if supported {
            return Ok(());
        }
        if policy.required_options.contains(&option) {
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
            reason: format!(
                "provider '{}' does not declare support for '{}'",
                policy.provider,
                option.label()
            ),
        });
        Ok(())
    };

    let reasoning_requested = policy.reasoning_effort.is_some();
    handle(
        RequestOption::ReasoningEffort,
        reasoning_requested,
        supports_reasoning,
        policy
            .reasoning_effort
            .map_or_else(String::new, |effort| effort.label().to_string()),
        "unset".to_string(),
    )?;
    if reasoning_requested && supports_reasoning {
        applied.reasoning_effort = policy.reasoning_effort;
    }

    handle(
        RequestOption::FastMode,
        policy.fast_mode,
        supports_fast_mode,
        "on".to_string(),
        "off".to_string(),
    )?;
    if policy.fast_mode && supports_fast_mode {
        applied.fast_mode = true;
    }

    handle(
        RequestOption::PromptCache,
        policy.prompt_cache,
        supports_prompt_cache,
        "on".to_string(),
        "off".to_string(),
    )?;
    if policy.prompt_cache && supports_prompt_cache {
        applied.prompt_cache = true;
    }

    let max_requested = policy.max_output_tokens.is_some();
    handle(
        RequestOption::MaxOutputTokens,
        max_requested,
        supports_max_output,
        policy
            .max_output_tokens
            .map_or_else(String::new, |max| max.to_string()),
        "unset".to_string(),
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
        fallbacks,
        billing: billing.clone(),
    })
}

/// Applies the options actually accepted by the provider to an OpenAI config.
///
/// Only `applied` values are applied; fallbacks are not injected. Fast mode has
/// no mapping on `OpenAIConfig` and is therefore never applied.
pub fn apply_to_openai_config(selection: &RoleSelection, config: &mut crate::openai::OpenAIConfig) {
    if let Some(effort) = selection.applied.reasoning_effort {
        config.reasoning_effort = Some(effort.label().to_string());
    }
    if let Some(max) = selection.applied.max_output_tokens {
        config.max_tokens = Some(max as usize);
    }
    if selection.applied.prompt_cache && config.prompt_cache.is_none() {
        config.prompt_cache = Some(lc_core::PromptCache::new());
    }
}

/// Applies the options actually accepted by the provider to an Anthropic config.
pub fn apply_to_anthropic_config(
    selection: &RoleSelection,
    config: &mut crate::providers::AnthropicConfig,
) {
    if let Some(max) = selection.applied.max_output_tokens {
        config.max_tokens = max as usize;
    }
    if selection.applied.prompt_cache {
        config.prompt_caching = true;
        if config.prompt_cache.is_none() {
            config.prompt_cache = Some(lc_core::PromptCache::new());
        }
    }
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
            .with_max_output_tokens(1024);
        let selection = select_role_model(&openai_policy, &known_billing()).unwrap();
        let mut openai = crate::openai::OpenAIConfig::new("k");
        apply_to_openai_config(&selection, &mut openai);
        assert_eq!(openai.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(openai.max_tokens, Some(1024));
        assert!(openai.prompt_cache.is_some());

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
        apply_to_anthropic_config(&selection, &mut anthropic);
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
}
