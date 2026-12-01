//! Capability negotiation examples: fail-fast, JSON-mode fallback, unknown models.

use lc_core::model_registry::{
    resolve_capabilities, Capability, CapabilityPolicy, ModelRegistry, ToolsFallback,
};
use lc_providers::apply_provider_defaults;

fn main() {
    let registry = apply_provider_defaults(ModelRegistry::new());

    // A model that declares tool support.
    let check = registry.check("openai", "gpt-4o", &[Capability::Tools]);
    assert!(check.declared && check.is_supported());

    // llama.cpp is conservative by default: tools are not assumed.
    let check = registry.check("llama.cpp", "local", &[Capability::Tools]);
    let err = resolve_capabilities(
        "llama.cpp",
        "local",
        &check,
        &[Capability::Tools],
        &CapabilityPolicy::default(),
    )
    .unwrap_err();
    println!("fail-fast: {err}");

    // Explicit JSON-mode fallback records the decision.
    let policy = CapabilityPolicy {
        tools: ToolsFallback::JsonMode,
        ..CapabilityPolicy::default()
    };
    let decision =
        resolve_capabilities("llama.cpp", "local", &check, &[Capability::Tools], &policy).unwrap();
    println!(
        "fallback: native_tools={} json_mode={} notes={:?}",
        decision.native_tools, decision.json_mode, decision.notes
    );

    // Unknown providers are never assumed to support anything.
    let check = registry.check("nobody", "nothing", &[Capability::Tools]);
    println!(
        "unknown: declared={} missing={:?}",
        check.declared, check.missing
    );
}
