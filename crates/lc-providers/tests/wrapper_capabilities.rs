//! Wrapper providers must forward capability declarations into the OpenAI
//! transport; otherwise `with_capabilities` is a silent no-op.

use lc_core::model_registry::{
    CapabilityEnforcement, CapabilityEvent, CapabilityObserver, CapabilityPolicy,
    ModelCapabilities, ToolsFallback,
};
use lc_providers::{DeepSeekConfig, MistralConfig, MoonshotConfig, QwenConfig, ZhipuConfig};
use std::sync::Arc;

struct NoopObserver;

impl CapabilityObserver for NoopObserver {
    fn on_capability_decision(&self, _event: &CapabilityEvent) {}
}

fn capabilities() -> ModelCapabilities {
    ModelCapabilities {
        tools: false,
        vision: false,
        ..ModelCapabilities::default()
    }
}

fn policy() -> CapabilityPolicy {
    CapabilityPolicy {
        tools: ToolsFallback::JsonMode,
        ..CapabilityPolicy::default()
    }
}

#[test]
fn wrapper_configs_forward_capability_fields() {
    let deepseek = DeepSeekConfig::new("key")
        .with_capabilities(capabilities())
        .with_capability_policy(policy())
        .with_capability_enforcement(CapabilityEnforcement::Strict)
        .with_capability_observer(Arc::new(NoopObserver))
        .into_openai_config();
    assert_eq!(deepseek.capabilities, Some(capabilities()));
    assert_eq!(deepseek.capability_policy, policy());
    assert_eq!(
        deepseek.capability_enforcement,
        CapabilityEnforcement::Strict
    );
    assert!(deepseek.capability_observer.is_some());
    assert_eq!(deepseek.provider_slug, "deepseek");

    let mistral = MistralConfig::new("key")
        .with_capabilities(capabilities())
        .into_openai_config();
    assert_eq!(mistral.capabilities, Some(capabilities()));
    assert_eq!(mistral.provider_slug, "mistral");

    let moonshot = MoonshotConfig::new("key")
        .with_capabilities(capabilities())
        .into_openai_config();
    assert_eq!(moonshot.capabilities, Some(capabilities()));
    assert_eq!(moonshot.provider_slug, "moonshot");

    let qwen = QwenConfig::new("key")
        .with_capabilities(capabilities())
        .into_openai_config();
    assert_eq!(qwen.capabilities, Some(capabilities()));
    assert_eq!(qwen.provider_slug, "qwen");

    let zhipu = ZhipuConfig::new("key")
        .with_capabilities(capabilities())
        .into_openai_config();
    assert_eq!(zhipu.capabilities, Some(capabilities()));
    assert_eq!(zhipu.provider_slug, "zhipu");
}

#[test]
fn native_openai_defaults_to_openai_slug() {
    let config = lc_providers::OpenAIConfig::new("key");
    assert_eq!(config.provider_slug, "openai");
}

#[test]
fn registry_defaults_fill_capabilities_when_not_declared() {
    use lc_core::model_registry::{ModelCapabilities, ModelRegistry};

    let registry = ModelRegistry::new().with_provider_default(
        "deepseek",
        ModelCapabilities {
            tools: true,
            ..ModelCapabilities::default()
        },
    );

    let config = DeepSeekConfig::new("key").with_registry_capabilities(&registry);
    let openai = config.into_openai_config();
    assert_eq!(
        openai.capabilities,
        Some(ModelCapabilities {
            tools: true,
            ..ModelCapabilities::default()
        })
    );
}
