#![warn(missing_docs)]
// lc-providers/src/lib.rs
//! LLM provider integrations for langchainrust.
//!
//! This crate provides unified chat model interfaces for:
//! - OpenAI (GPT-5 / GPT-4o / o-series)
//! - Generic OpenAI-compatible endpoints ([`openai_compatible`]): Groq,
//!   OpenRouter, xAI (Grok), and arbitrary self-hosted/private base URLs
//! - Ollama (local LLMs like Llama, Mistral)
//! - DeepSeek (cost-effective Chinese LLM)
//! - Moonshot (long-context Kimi)
//! - Qwen (Alibaba Cloud)
//! - Zhipu (ChatGLM)
//! - Anthropic (Claude)
//! - Gemini (Google)

mod error;
mod media;
mod provider_http;
mod retry;
mod sampling;
mod stream_finalize;
mod wrapper;

pub(crate) mod capability;

/// LLMClient — zero-config unified entry point.
pub mod capabilities;
pub mod client;
/// Provider authentication credential hook (0.37.0 F04).
pub mod credential_auth;
/// Ollama local LLM integration.
pub mod ollama;
/// OpenAI API integration.
pub mod openai;
/// B5: generic OpenAI-compatible endpoint support (Groq, OpenRouter, xAI,
/// vLLM, LM Studio, private gateways) — one transport, named presets.
pub mod openai_compatible;
/// Third-party provider integrations.
pub mod providers;
pub mod request_readiness;
/// Role-based model/option selection and billing basis reporting (0.37.0 F11).
pub mod role_selection;

pub use role_selection::{
    apply_to_anthropic_config, apply_to_openai_config, select_role_model,
    select_role_model_with_registry, AppliedOptions, BillingBasis, OptionFallback, PriceSource,
    ReasoningEffort, RequestOption, RolePolicy, RoleSelection, RoleSelectionError,
};

pub use capabilities::{
    all_provider_capabilities, apply_provider_defaults, capability_matrix_markdown,
    provider_defaults, ProviderCapabilities,
};
pub use client::LLMClient;
pub use credential_auth::CredentialResolver;
pub use error::ProviderError;
pub use ollama::{OllamaChat, OllamaConfig};
pub use openai::{
    AssistantError, BuiltinTool, OpenAIAssistant, OpenAIChat, OpenAIConfig, ResponsesConfig,
    ResponsesError, ResponsesModel, OPENAI_MODELS,
};
pub use openai_compatible::{
    vertex_base_url, FireworksChat, GroqChat, HuggingFaceChat, LlamaCppChat, OpenAICompatibleChat,
    OpenAICompatibleConfig, OpenRouterChat, TogetherChat, VertexChat, XaiChat,
    DEFAULT_FIREWORKS_MODEL, DEFAULT_GROQ_MODEL, DEFAULT_HUGGINGFACE_MODEL,
    DEFAULT_LLAMA_CPP_MODEL, DEFAULT_TOGETHER_MODEL, DEFAULT_VERTEX_MODEL, DEFAULT_XAI_MODEL,
    FIREWORKS_BASE_URL, FIREWORKS_MODELS, GROQ_BASE_URL, GROQ_MODELS, HUGGINGFACE_BASE_URL,
    HUGGINGFACE_MODELS, LLAMA_CPP_BASE_URL, OPENROUTER_BASE_URL, TOGETHER_BASE_URL,
    TOGETHER_MODELS, VERTEX_DEFAULT_BASE_URL, VERTEX_MODELS, XAI_BASE_URL, XAI_MODELS,
};
pub use providers::{
    AnthropicChat, AnthropicConfig, AnthropicError, AnthropicStreamToken,
    AnthropicStructuredOutputMethod, AnthropicUsage, AzureOpenAIChat, AzureOpenAIConfig,
    AzureOpenAIError, AzureStructuredOutput, CohereChat, CohereConfig, CohereError, DeepSeekChat,
    DeepSeekConfig, GeminiChat, GeminiConfig, GeminiError, GeminiStructuredOutputMethod,
    MistralChat, MistralConfig, MoonshotChat, MoonshotConfig, QwenChat, QwenConfig, ThinkingConfig,
    ThinkingType, ZhipuChat, ZhipuConfig,
};
#[cfg(feature = "bedrock")]
pub use providers::{BedrockChat, BedrockConfig, BedrockError, BedrockStructuredOutput};
pub use wrapper::{wrap_chat_model, ChatModelWrapper};

/// Global mutex for serializing env-var tests across the crate.
/// Env vars are process-global, so parallel tests that set/remove them
/// can race. All env-var tests should `lock()` this before touching
/// `std::env::set_var` / `std::env::remove_var`.
#[cfg(test)]
pub(crate) static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
