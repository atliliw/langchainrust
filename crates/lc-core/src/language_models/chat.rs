// src/core/language_models/chat.rs
//! Chat model base trait.

use super::BaseLanguageModel;
use crate::tools::ToolDefinition;
use crate::RunnableConfig;
use async_trait::async_trait;
use futures_util::Stream;
use lc_schema::Message;
use lc_shared::tools::ToolCall;
use serde::{Deserialize, Serialize};
use std::pin::Pin;

/// LLM result containing response content and metadata.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LLMResult {
    /// The generated response content.
    #[serde(default)]
    pub content: String,
    /// The model identifier that produced the result.
    #[serde(default)]
    pub model: String,
    /// Token usage statistics, if reported.
    #[serde(default)]
    pub token_usage: Option<TokenUsage>,
    /// Tool calls requested by the model, if any.
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Model reasoning/thinking content, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_content: Option<String>,
    /// Why the model stopped generating, as reported verbatim by the provider
    /// (`stop`, `length`, `tool_calls`, `end_turn`, `max_tokens`, ...).
    ///
    /// OpenAI/Azure/Ollama expose `finish_reason`, Anthropic/Cohere expose
    /// `stop_reason`, and Gemini exposes `finishReason`; the value is not
    /// normalized so callers can distinguish provider-specific causes.
    /// `None` when the provider did not report one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// Token usage statistics.
///
/// Cache-backed providers (Anthropic, OpenAI) report how many input tokens were
/// served from a prompt-cache hit ([`cache_read_tokens`](TokenUsage::cache_read_tokens))
/// versus written into the cache ([`cache_creation_tokens`](TokenUsage::cache_creation_tokens)).
/// Both are filled from the provider's usage block when available and stay `0`
/// otherwise, so a caller can compute the money saved by a cache hit: the cache
/// is billed at a fraction of the normal input rate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Input token count.
    pub prompt_tokens: usize,

    /// Output token count.
    pub completion_tokens: usize,

    /// Total token count.
    pub total_tokens: usize,

    /// Input tokens served from a prompt-cache hit, if the provider reports it.
    #[serde(default)]
    pub cache_read_tokens: usize,

    /// Input tokens written into the prompt cache, if the provider reports it.
    #[serde(default)]
    pub cache_creation_tokens: usize,
}

/// A single streaming chunk emitted by [`BaseChatModel::stream_chat`].
///
/// Replaces the bare `String` chunk so streaming paths can observe token
/// usage without a separate non-streaming `invoke`. Most providers only
/// populate [`StreamChunk::token_usage`] on the **final** chunk; intermediate
/// chunks carry `text` with `token_usage: None`. Providers that do not report
/// usage (Ollama, local, proxy passthrough) always yield `token_usage: None`.
///
/// 0.20.0 S3.2: [`StreamChunk::tool_calls`] carries the **complete** tool calls
/// requested by the model, accumulated from the provider's streaming
/// `tool_calls` deltas. OpenAI-family providers (OpenAI / Azure / their
/// delegates) attach them to the terminal chunk — the usage chunk, or a
/// dedicated tool-calls chunk when the stream ends without usage; providers
/// without streaming tool-call support always yield `None`. Consumers that only
/// stream text can ignore the field.
#[derive(Debug, Clone, Default)]
pub struct StreamChunk {
    /// The text delta for this chunk.
    pub text: String,
    /// Model's chain-of-thought / reasoning delta for this chunk, when the
    /// provider exposes one on a separate channel (DeepSeek `reasoning_content`,
    /// Anthropic `thinking`, Cohere `thinking`...). 0.25.0: previously the
    /// field existed on some raw provider types but was dropped on the way to
    /// [`BaseChatModel::stream_chat`].
    pub thinking_content: Option<String>,
    /// Token usage for the whole streaming call, typically only on the last
    /// chunk (when the provider reports it).
    pub token_usage: Option<TokenUsage>,
    /// Complete tool calls requested by the model in this streaming call, if
    /// any. 0.20.0 S3.2: filled on the terminal chunk by providers that support
    /// streaming `tool_calls` (OpenAI / Azure and their delegates); `None`
    /// otherwise.
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Why the model stopped generating, when the provider reported it on the
    /// terminal chunk (`finish_reason` / `stop_reason` / `done_reason` /
    /// `finishReason`). Intermediate text chunks carry `None`.
    pub finish_reason: Option<String>,
}

impl StreamChunk {
    /// Creates a text-only chunk with no token usage and no tool calls.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            thinking_content: None,
            token_usage: None,
            tool_calls: None,
            finish_reason: None,
        }
    }
}

/// Base trait for chat models.
///
/// Extends BaseLanguageModel for chat scenarios.
/// Accepts message list as input, returns AI message.
#[async_trait]
pub trait BaseChatModel: BaseLanguageModel<Vec<Message>, LLMResult> {
    /// Cost tracker and provider used by this model, when calls are tracked.
    fn cost_tracking(&self) -> Option<(std::sync::Arc<crate::cost::CostTracker>, Option<String>)> {
        None
    }

    /// Chat with the model.
    ///
    /// # Arguments
    /// * `messages` - Message list.
    /// * `config` - Optional configuration.
    ///
    /// # Returns
    /// LLM result.
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error>;

    /// Stream chat with the model.
    ///
    /// # Arguments
    /// * `messages` - Message list.
    /// * `config` - Optional configuration.
    ///
    /// # Returns
    /// Stream of [`StreamChunk`] items. Chunks carry the text delta; the final
    /// chunk may additionally carry [`StreamChunk::token_usage`] when the
    /// provider reports usage.
    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>;

    /// Chat with system prompt.
    ///
    /// # Arguments
    /// * `system` - System prompt.
    /// * `messages` - Message list.
    ///
    /// # Returns
    /// LLM result.
    async fn chat_with_system(
        &self,
        system: String,
        messages: Vec<Message>,
    ) -> Result<LLMResult, Self::Error> {
        let full_messages = vec![Message::system(system)]
            .into_iter()
            .chain(messages)
            .collect();

        self.chat(full_messages, None).await
    }

    /// Whether this model expects the JSON tool protocol instead of native
    /// `tool_calls`.
    ///
    /// Defaults to `false` (native). A provider whose declared capabilities
    /// say tools are unsupported **and** whose policy is
    /// `ToolsFallback::JsonMode` overrides this to `true`, so an agent can
    /// switch protocols instead of silently losing its tools.
    fn uses_json_tool_protocol(&self) -> bool {
        false
    }

    /// Bind tool definitions for function calling.
    ///
    /// Returns `Some(model)` with the tools attached when the provider
    /// supports tool calling; returns `None` when it does not. **The default
    /// returns `None`, signalling a hard capability limit** — callers MUST
    /// treat `None` as "this model cannot call tools" and branch accordingly
    /// (e.g. fall back to text-only prompting). Providers that support
    /// function calling (OpenAI, Ollama) override this.
    ///
    /// This is an explicit result, not a silent degrade: `None` is the honest
    /// answer that tool-calling is unavailable on this model.
    fn bind_tools(
        &self,
        _tools: Vec<ToolDefinition>,
    ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
        None
    }
}

/// Error from [`predict_tools`].
#[derive(Debug, thiserror::Error)]
pub enum PredictToolsError<E>
where
    E: std::error::Error + Send + Sync + 'static,
{
    /// The model's `bind_tools` returned `None` — the provider cannot call
    /// tools. Surfaced as an explicit error instead of silently degrading to a
    /// plain-text prompt.
    #[error("model does not support tool calling (bind_tools returned None); use a tool-capable model or call `chat` directly without tools")]
    ToolsUnsupported,

    /// Underlying chat model failure.
    #[error("chat model error: {0}")]
    Chat(#[source] E),
}

/// One-shot tool call: `bind_tools` + `chat` in a single entry point.
///
/// Binds `tools` to `llm`, sends `prompt` as a single human message, and returns
/// the model response — including any `tool_calls`. This is a thin convenience
/// for callers that want one turn with tools and plan to execute the tool calls
/// themselves; it does **not** run an agent loop or auto-execute tools (that is
/// `AgentExecutor`'s job).
///
/// # Errors
///
/// Returns [`PredictToolsError::ToolsUnsupported`] when the model's `bind_tools`
/// returns `None`, instead of silently degrading to a tool-less prompt.
pub async fn predict_tools<M>(
    llm: &M,
    prompt: impl Into<String>,
    tools: Vec<ToolDefinition>,
) -> Result<LLMResult, PredictToolsError<M::Error>>
where
    M: BaseChatModel + ?Sized,
{
    let Some(tool_llm) = llm.bind_tools(tools) else {
        return Err(PredictToolsError::ToolsUnsupported);
    };
    let messages = vec![Message::human(prompt.into())];
    tool_llm
        .chat(messages, None)
        .await
        .map_err(PredictToolsError::Chat)
}

/// One alternative token and its log-probability, as reported by a
/// provider's `top_logprobs` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenAlternative {
    /// The candidate token.
    pub token: String,
    /// Natural-log probability the provider assigned to it.
    pub logprob: f64,
}

/// One generated token together with its log-probability and, when requested,
/// the provider's top-k alternatives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// The token actually generated.
    pub token: String,
    /// Natural-log probability of the generated token.
    pub logprob: f64,
    /// Top-k alternatives (`top_logprobs`), empty when not requested.
    #[serde(default)]
    pub top_logprobs: Vec<TokenAlternative>,
}

/// Result of a chat call that requested log-probabilities.
///
/// Deliberately separate from [`LLMResult`] so adding logprobs does not change
/// the ubiquitous result type (and every one of its construction sites).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LogprobResult {
    /// Generated text (concatenated tokens).
    #[serde(default)]
    pub content: String,
    /// Model identifier.
    #[serde(default)]
    pub model: String,
    /// Token usage, when reported.
    #[serde(default)]
    pub token_usage: Option<TokenUsage>,
    /// Tool calls requested by the model, if any.
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Per-token log-probabilities.
    #[serde(default)]
    pub token_logprobs: Vec<TokenLogprob>,
}

/// Chat models that can return token log-probabilities.
///
/// Kept as a separate trait so providers without logprob support (Anthropic,
/// most local servers) are unaffected, and `LLMResult` stays unchanged. A
/// verifier can depend on this trait and fall back to a judge when the model
/// does not implement it.
#[async_trait]
pub trait LogprobChatModel: Send + Sync {
    /// Provider error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Chat with `top_logprobs` alternatives requested for each token.
    async fn chat_with_logprobs(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
        config: Option<RunnableConfig>,
    ) -> Result<LogprobResult, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runnables::Runnable;
    use futures_util::Stream;
    use std::pin::Pin;

    /// Mock model whose `bind_tools` attaches tools and whose `chat` echoes
    /// them back as `tool_calls` (tool-capable path).
    #[derive(Debug, Clone)]
    struct ToolCapableMock {
        tools: Option<Vec<ToolDefinition>>,
    }

    impl ToolCapableMock {
        fn new() -> Self {
            Self { tools: None }
        }
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for ToolCapableMock {
        type Error = MockError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(self.chat(_input, _config).await?)
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for ToolCapableMock {
        fn model_name(&self) -> &str {
            "mock-tool-capable"
        }

        fn get_num_tokens(&self, text: &str) -> usize {
            text.len() / 4
        }

        fn with_temperature(self, _temp: f32) -> Self
        where
            Self: Sized,
        {
            self
        }

        fn with_max_tokens(self, _max: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for ToolCapableMock {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            let tool_calls = self.tools.as_ref().map(|tools| {
                tools
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        ToolCall::builder(format!("call_{i}"))
                            .name(t.function.name.clone())
                            .arguments("{}".to_string())
                            .build()
                    })
                    .collect()
            });
            Ok(LLMResult {
                content: if tool_calls.is_some() {
                    String::new()
                } else {
                    "plain reply".to_string()
                },
                model: "mock-tool-capable".to_string(),
                token_usage: None,
                tool_calls,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            unreachable!("stream_chat not exercised in predict_tools tests")
        }

        fn bind_tools(
            &self,
            tools: Vec<ToolDefinition>,
        ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
            Some(Box::new(Self { tools: Some(tools) }))
        }
    }

    /// Tool-capable model whose `chat` always fails (to exercise the `Chat` variant).
    #[derive(Debug, Clone)]
    struct FailingToolModel;

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for FailingToolModel {
        type Error = MockError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Err(MockError("chat failed".to_string()))
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for FailingToolModel {
        fn model_name(&self) -> &str {
            "mock-failing"
        }

        fn get_num_tokens(&self, text: &str) -> usize {
            text.len() / 4
        }

        fn with_temperature(self, _temp: f32) -> Self
        where
            Self: Sized,
        {
            self
        }

        fn with_max_tokens(self, _max: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for FailingToolModel {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Err(MockError("chat failed".to_string()))
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            unreachable!("stream_chat not exercised in predict_tools tests")
        }

        fn bind_tools(
            &self,
            _tools: Vec<ToolDefinition>,
        ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
            Some(Box::new(Self))
        }
    }

    /// Mock model using the default `bind_tools` (returns `None` — cannot call tools).
    #[derive(Debug)]
    struct ToolIncapableMock;

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for ToolIncapableMock {
        type Error = MockError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: "plain reply".to_string(),
                model: "mock-tool-incapable".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for ToolIncapableMock {
        fn model_name(&self) -> &str {
            "mock-tool-incapable"
        }

        fn get_num_tokens(&self, text: &str) -> usize {
            text.len() / 4
        }

        fn with_temperature(self, _temp: f32) -> Self
        where
            Self: Sized,
        {
            self
        }

        fn with_max_tokens(self, _max: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for ToolIncapableMock {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: "plain reply".to_string(),
                model: "mock-tool-incapable".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            let stream = futures_util::stream::once(async move { Ok(StreamChunk::new("plain")) });
            Ok(Box::pin(stream))
        }
    }

    #[derive(Debug)]
    struct MockError(String);

    impl std::fmt::Display for MockError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "MockError: {}", self.0)
        }
    }

    impl std::error::Error for MockError {}

    #[tokio::test]
    async fn predict_tools_binds_tools_and_returns_tool_calls() {
        let llm = ToolCapableMock::new();
        let tools = vec![ToolDefinition::new("get_weather", "Get current weather")];

        let result = predict_tools(&llm, "weather in beijing?", tools)
            .await
            .unwrap();

        let calls = result.tool_calls.expect("tool_calls should be present");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "get_weather");
    }

    #[tokio::test]
    async fn predict_tools_returns_clear_error_when_model_cannot_bind() {
        let llm = ToolIncapableMock;
        let tools = vec![ToolDefinition::new("get_weather", "Get current weather")];

        let err = predict_tools(&llm, "weather in beijing?", tools)
            .await
            .unwrap_err();

        assert!(
            matches!(err, PredictToolsError::ToolsUnsupported),
            "expected ToolsUnsupported, got {err:?}"
        );
    }

    #[tokio::test]
    async fn predict_tools_propagates_chat_error() {
        // Tool-capable model failing inside chat: the underlying error is
        // surfaced via the `Chat` variant, not swallowed.
        let llm = FailingToolModel;
        let tools = vec![ToolDefinition::new("get_weather", "Get current weather")];

        let err = predict_tools(&llm, "weather in beijing?", tools)
            .await
            .unwrap_err();

        assert!(
            matches!(err, PredictToolsError::Chat(ref e) if e.0 == "chat failed"),
            "expected Chat(chat failed), got {err:?}"
        );
    }

    mod token_usage_prompt_cache {
        use super::*;

        /// Default leaves both cache dimensions at `0` — a non-caching provider
        /// produces a usage that claims no cache benefit.
        #[test]
        fn default_cache_tokens_are_zero() {
            let usage = TokenUsage::default();
            assert_eq!(usage.cache_read_tokens, 0);
            assert_eq!(usage.cache_creation_tokens, 0);
        }

        /// Struct-update over a default keeps the default cache zeros, so the
        /// ~35 construction sites that only fill prompt/completion/total remain
        /// correct without restating the cache fields.
        #[test]
        fn struct_update_preserves_zero_cache_tokens() {
            let usage = TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                ..TokenUsage::default()
            };
            assert_eq!(usage.cache_read_tokens, 0);
            assert_eq!(usage.cache_creation_tokens, 0);
        }

        /// Older payloads / proxies that omit the cache fields still
        /// deserialize, with both cache dimensions defaulting to `0`.
        #[test]
        fn legacy_json_without_cache_fields_deserializes_to_zero() {
            #[derive(serde::Deserialize)]
            struct Wrapper {
                #[serde(default)]
                user_usage: TokenUsage,
            }
            let w: Wrapper =
                serde_json::from_str(r#"{"user_usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}"#)
                    .unwrap();
            assert_eq!(w.user_usage.cache_read_tokens, 0);
            assert_eq!(w.user_usage.cache_creation_tokens, 0);
        }

        /// A provider-reported cache breakdown round-trips through the struct,
        /// so callers can quantify how much input was served from a cache hit.
        #[test]
        fn cache_fields_deserialize_when_present() {
            #[derive(serde::Deserialize)]
            struct Wrapper {
                #[serde(default)]
                user_usage: TokenUsage,
            }
            let w: Wrapper = serde_json::from_str(
                r#"{"user_usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
                                    "cache_read_tokens": 60, "cache_creation_tokens": 50}}"#,
            )
            .unwrap();
            assert_eq!(w.user_usage.cache_read_tokens, 60);
            assert_eq!(w.user_usage.cache_creation_tokens, 50);
        }

        /// `PartialEq` lets the observations/token-tracker compare two usages
        /// for equality; cache dimensions participate so a caching hit isn't
        /// conflated with a clean run.
        #[test]
        fn cache_tokens_participate_in_equality() {
            let a = TokenUsage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
                cache_read_tokens: 5,
                ..TokenUsage::default()
            };
            let b = TokenUsage {
                cache_creation_tokens: 7,
                ..a.clone()
            };
            assert_ne!(a, b, "different cache_creation should differ");

            let same = TokenUsage {
                cache_creation_tokens: 7,
                ..a.clone()
            };
            assert_eq!(b, same);
        }
    }
}
