//! Provider capability defaults and the generated capability matrix.
//!
//! `lc-core::ModelRegistry::check` resolves an exact catalog entry first, then
//! these provider defaults, then reports the model as unknown. The table here
//! is the single source of truth for the defaults;
//! [`capability_matrix_markdown`] renders them as Markdown on demand.

use lc_core::model_registry::{ModelCapabilities, ModelRegistry};

/// Default capabilities declared for one provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderCapabilities {
    /// Provider slug used by `ModelInfo`.
    pub provider: &'static str,
    /// Defaults applied when a model has no exact catalog entry.
    pub defaults: ModelCapabilities,
}

#[allow(clippy::too_many_arguments)]
fn caps(
    streaming: bool,
    tools: bool,
    structured: bool,
    vision: bool,
    prompt_cache: bool,
    logprobs: bool,
    reasoning: bool,
    audio: bool,
    json_mode: bool,
) -> ModelCapabilities {
    ModelCapabilities {
        streaming,
        tools,
        structured_output: structured,
        vision,
        prompt_cache,
        logprobs,
        reasoning,
        audio,
        json_mode,
    }
}

/// All provider defaults, in documentation order.
pub fn all_provider_capabilities() -> Vec<ProviderCapabilities> {
    vec![
        ProviderCapabilities {
            provider: "openai",
            defaults: caps(true, true, true, true, true, true, true, true, true),
        },
        ProviderCapabilities {
            provider: "azure",
            defaults: caps(true, true, true, true, true, true, true, true, true),
        },
        ProviderCapabilities {
            provider: "anthropic",
            defaults: caps(true, true, true, true, true, false, true, false, false),
        },
        ProviderCapabilities {
            provider: "gemini",
            defaults: caps(true, true, true, true, false, false, true, true, true),
        },
        ProviderCapabilities {
            provider: "vertex",
            defaults: caps(true, true, true, true, false, false, true, true, true),
        },
        ProviderCapabilities {
            provider: "deepseek",
            defaults: caps(true, true, true, false, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "qwen",
            defaults: caps(true, true, true, true, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "moonshot",
            defaults: caps(true, true, true, true, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "zhipu",
            defaults: caps(true, true, true, true, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "mistral",
            defaults: caps(true, true, true, true, false, false, false, false, true),
        },
        ProviderCapabilities {
            provider: "cohere",
            defaults: caps(true, true, true, false, false, false, true, false, false),
        },
        ProviderCapabilities {
            provider: "bedrock",
            defaults: caps(true, true, true, true, false, false, true, false, false),
        },
        ProviderCapabilities {
            provider: "ollama",
            defaults: caps(true, true, false, true, false, false, true, false, false),
        },
        ProviderCapabilities {
            provider: "groq",
            defaults: caps(true, true, true, false, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "openrouter",
            defaults: caps(true, true, true, true, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "xai",
            defaults: caps(true, true, true, true, false, false, true, false, true),
        },
        ProviderCapabilities {
            provider: "together",
            defaults: caps(true, true, true, true, false, false, false, false, true),
        },
        ProviderCapabilities {
            provider: "fireworks",
            defaults: caps(true, true, true, true, false, false, false, false, true),
        },
        ProviderCapabilities {
            provider: "huggingface",
            defaults: caps(true, true, false, false, false, false, false, false, false),
        },
        ProviderCapabilities {
            provider: "llama-cpp",
            defaults: caps(true, false, false, false, false, false, false, false, false),
        },
        ProviderCapabilities {
            provider: "openai-compatible",
            defaults: caps(true, true, true, true, false, false, false, false, true),
        },
    ]
}

pub(crate) fn normalize_provider(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase().replace('_', "-");
    match normalized.as_str() {
        "openai-compatible" | "openaicompatible" | "compatible" => "openai-compatible".to_string(),
        "llama.cpp" | "llamacpp" | "llama-cpp" => "llama-cpp".to_string(),
        "vertex-ai" | "vertexai" => "vertex".to_string(),
        "azure-openai" | "azureopenai" => "azure".to_string(),
        "hf" | "hugging-face" => "huggingface".to_string(),
        other => other.to_string(),
    }
}

/// Provider defaults for `provider`, with common aliases normalized.
pub fn provider_defaults(provider: &str) -> Option<ModelCapabilities> {
    let provider = normalize_provider(provider);
    all_provider_capabilities()
        .into_iter()
        .find(|entry| entry.provider == provider)
        .map(|entry| entry.defaults)
}

/// Adds every provider default to `registry`.
pub fn apply_provider_defaults(registry: ModelRegistry) -> ModelRegistry {
    registry.with_provider_defaults(
        all_provider_capabilities()
            .into_iter()
            .map(|entry| (entry.provider.to_string(), entry.defaults)),
    )
}

/// Renders the provider capability matrix as Markdown.
pub fn capability_matrix_markdown() -> String {
    let mut out = String::from(
        "# Provider capability matrix\n\n\
         Generated from `lc-providers::capability_matrix_markdown()`. Do not edit by hand.\n\n\
         | Provider | stream | tools | structured | vision | cache | logprobs | reasoning | audio |\n\
         |---|---|---|---|---|---|---|---|---|\n",
    );
    for entry in all_provider_capabilities() {
        let caps = entry.defaults;
        let mark = |value: bool| if value { "yes" } else { "no" };
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            entry.provider,
            mark(caps.streaming),
            mark(caps.tools),
            mark(caps.structured_output),
            mark(caps.vision),
            mark(caps.prompt_cache),
            mark(caps.logprobs),
            mark(caps.reasoning),
            mark(caps.audio),
        ));
    }
    out.push_str(
        "\nModel entries override provider defaults. Unknown providers are reported as\n\
         undeclared by `ModelRegistry::check` and are never assumed to support a\n\
         capability. `json_mode` is tracked separately on `ModelCapabilities` and is\n\
         not shown here because it is an output-format flag rather than a modality.\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::model_registry::Capability;

    #[test]
    fn aliases_resolve_to_the_same_defaults() {
        assert_eq!(
            provider_defaults("llama.cpp"),
            provider_defaults("llama-cpp")
        );
        assert_eq!(
            provider_defaults("OpenAI_Compatible"),
            provider_defaults("openai-compatible")
        );
        assert!(provider_defaults("nope").is_none());
    }

    #[test]
    fn capability_matrix_lists_every_declared_provider() {
        let markdown = capability_matrix_markdown();
        for entry in all_provider_capabilities() {
            assert!(
                markdown.contains(&format!("| `{}` |", entry.provider)),
                "capability matrix omitted provider '{}'",
                entry.provider
            );
        }
        assert!(markdown.contains("Unknown providers"));
    }

    #[test]
    fn registry_check_uses_provider_defaults() {
        let registry = apply_provider_defaults(ModelRegistry::new());
        let check = registry.check("openai", "unlisted-model", &[Capability::Tools]);
        assert!(check.declared);
        assert!(check.is_supported());

        let check = registry.check("llama-cpp", "local", &[Capability::Tools]);
        assert!(check.declared);
        assert!(!check.is_supported());
    }
}
