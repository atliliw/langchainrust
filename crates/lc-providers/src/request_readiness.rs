//! Fail-closed capability checks and explicit accounting readiness.

use crate::capabilities::normalize_provider;
use lc_core::{
    cost::ModelPrice,
    language_models::TokenUsage,
    model_registry::{Capability, ModelCapabilities, ModelRegistry},
};

/// A provider/model readiness check that failed before dispatch.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReadinessError {
    /// The selected model has no exact declaration in the supplied catalog.
    #[error("model {provider}/{model} has no exact capability declaration")]
    UnknownModel {
        /// Normalized provider key.
        provider: String,
        /// Exact model identifier.
        model: String,
    },
    /// The declared model lacks an explicitly required capability.
    #[error("model lacks required capabilities: {0:?}")]
    MissingCapabilities(Vec<Capability>),
    /// A budgeted call has no usable price.
    #[error("model has an invalid price declaration")]
    InvalidPrice,
}

/// The checked capabilities and the admissible price of an exact model.
#[derive(Debug, Clone, Copy)]
pub struct ModelReadiness {
    /// Declared model-specific capabilities.
    pub capabilities: ModelCapabilities,
    /// Declared price when finite and nonnegative.
    pub price: Option<ModelPrice>,
}

/// Verify an explicit request before allocating a budget or calling the model.
///
/// A provider default is intentionally insufficient for hard requirements.
/// Callers may insert an exact declaration for self-hosted models as needed.
pub fn check_model_readiness(
    registry: &ModelRegistry,
    provider: &str,
    model: &str,
    required: &[Capability],
    require_price: bool,
) -> Result<ModelReadiness, ReadinessError> {
    let provider = normalize_provider(provider);
    let Some(info) = registry.get(&provider, model) else {
        return Err(ReadinessError::UnknownModel {
            provider,
            model: model.into(),
        });
    };
    let missing: Vec<_> = required
        .iter()
        .copied()
        .filter(|item| !info.capabilities.supports(*item))
        .collect();
    if !missing.is_empty() {
        return Err(ReadinessError::MissingCapabilities(missing));
    }
    let rates = [info.price.input_per_1k, info.price.output_per_1k];
    let price = rates
        .into_iter()
        .all(|rate| rate.is_finite() && rate >= 0.0)
        .then_some(info.price);
    if require_price && price.is_none() {
        return Err(ReadinessError::InvalidPrice);
    }
    Ok(ModelReadiness {
        capabilities: info.capabilities,
        price,
    })
}

/// Completeness of a model call's usage needed for billing reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsageStatus {
    /// The provider returned usage and the response completed.
    Reported(TokenUsage),
    /// The call completed without usage.
    Unreported,
    /// The response did not complete. Reconcile any received usage before billing.
    Incomplete(Option<TokenUsage>),
}

impl UsageStatus {
    /// Preserve missing usage and distinguish stream completion from transport EOF.
    pub fn from_response(usage: Option<TokenUsage>, completed: bool) -> Self {
        match (completed, usage) {
            (true, Some(usage)) => Self::Reported(usage),
            (true, None) => Self::Unreported,
            (false, usage) => Self::Incomplete(usage),
        }
    }

    /// Usage eligible for normal settlement, including provider cache counters.
    pub fn settleable(&self) -> Option<&TokenUsage> {
        match self {
            Self::Reported(usage) => Some(usage),
            Self::Unreported | Self::Incomplete(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::apply_provider_defaults;
    use lc_core::model_registry::ModelInfo;

    #[test]
    fn provider_defaults_do_not_admit_a_model_without_exact_declaration() {
        let registry = apply_provider_defaults(ModelRegistry::default());
        assert!(matches!(
            check_model_readiness(&registry, "OpenAI", "unknown", &[Capability::Vision], false),
            Err(ReadinessError::UnknownModel { .. })
        ));
    }

    #[test]
    fn hard_capabilities_and_invalid_rates_fail_closed() {
        let mut registry = ModelRegistry::default();
        registry.register(ModelInfo::new(
            "openai",
            "private-model",
            100,
            ModelPrice::new(f64::NAN, 1.0),
        ));
        assert_eq!(
            check_model_readiness(
                &registry,
                "openai",
                "private-model",
                &[Capability::Vision],
                false
            )
            .unwrap_err(),
            ReadinessError::MissingCapabilities(vec![Capability::Vision])
        );
        assert_eq!(
            check_model_readiness(&registry, "openai", "private-model", &[], true).unwrap_err(),
            ReadinessError::InvalidPrice
        );
    }

    #[test]
    fn unknown_usage_and_interruption_keep_their_distinctions() {
        let cached = TokenUsage {
            prompt_tokens: 15,
            cache_read_tokens: 10,
            ..TokenUsage::default()
        };
        assert_eq!(
            UsageStatus::from_response(None, true),
            UsageStatus::Unreported
        );
        assert_eq!(
            UsageStatus::from_response(Some(cached.clone()), false),
            UsageStatus::Incomplete(Some(cached.clone()))
        );
        assert_eq!(
            UsageStatus::from_response(Some(cached.clone()), true).settleable(),
            Some(&cached)
        );
    }
}
