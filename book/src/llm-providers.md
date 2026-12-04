# LLM Providers

LangChainRust exposes every provider through the same `BaseChatModel` trait:
10 native implementations plus OpenAI-compatible presets (see the table).

## Supported Providers

| Provider | Config | Auth |
|----------|--------|------|
| OpenAI | `OpenAIChat` | `OPENAI_API_KEY` |
| Anthropic | `AnthropicChat` | `ANTHROPIC_API_KEY` |
| Gemini | `GeminiChat` | `GEMINI_API_KEY` |
| Ollama | `OllamaChat` | Local (no key) |
| DeepSeek | `DeepSeekChat` | `DEEPSEEK_API_KEY` |
| Qwen | `QwenChat` | `QWEN_API_KEY` |
| Moonshot | `MoonshotChat` | `MOONSHOT_API_KEY` |
| Zhipu | `ZhipuChat` | `ZHIPU_API_KEY` |
| Mistral | `MistralChat` | `MISTRAL_API_KEY` |
| Azure OpenAI | `AzureOpenAIChat` | `AZURE_OPENAI_API_KEY` |
| Cohere | `CohereChat` | `COHERE_API_KEY` |
| AWS Bedrock | `BedrockChat` | AWS access key + region (feature `bedrock`) |
| Together | `TogetherChat` | `TOGETHER_API_KEY` |
| Fireworks | `FireworksChat` | `FIREWORKS_API_KEY` |
| HuggingFace router | `HuggingFaceChat` | `HF_TOKEN` |
| llama.cpp | `LlamaCppChat` | none (`llama-server --port 8080`) |
| Vertex AI | `VertexChat` | `VERTEX_ACCESS_TOKEN` + project/location |

## Auto-Detection

`LLMClient::from_env()` auto-detects the provider from environment variables:

```rust
use langchainrust::LLMClient;

let llm = LLMClient::from_env().expect("Set an API key");
```

Priority: OpenAI → Anthropic → Mistral → Ollama (local fallback).

## OpenAI-Compatible Wrappers

DeepSeek, Qwen, Moonshot, Zhipu, and Mistral all wrap `OpenAIChat` internally
via `into_openai_config()` — they use the same chat format but with different
base URLs and default models.

The `openai_compatible` presets share one transport (`OpenAICompatibleChat`):

```rust
use langchainrust::{OpenAICompatibleConfig, TogetherChat, VertexChat};

let together = TogetherChat::together_from_env()?; // TOGETHER_API_KEY
let llama = langchainrust::LlamaCppChat::llama_cpp_from_env()?; // keyless local server
let vertex = VertexChat::new(OpenAICompatibleConfig::vertex(
    std::env::var("VERTEX_ACCESS_TOKEN")?, "project-id", "us-central1",
    "google/gemini-2.5-flash",
));
```

Vertex uses a short-lived OAuth2 access token (not an API key) and a
project/location-scoped base URL; refresh the token outside the client.
`llama.cpp` is keyless unless `LLAMA_CPP_API_KEY` is set.

## Native Providers

Azure OpenAI and Cohere have native implementations because their URL/auth
format differs from OpenAI's.

### AWS Bedrock (feature `bedrock`)

Bedrock uses SigV4 request signing and the Converse API, so it is a native
provider rather than an OpenAI-compatible wrapper. Credentials come from the
standard AWS environment variables; no AWS SDK is pulled in.

```rust
use langchainrust::{BedrockChat, BedrockConfig, BaseChatModel, Message};

let llm = BedrockChat::from_env_result()?; // AWS_REGION + AWS_ACCESS_KEY_ID + ...
// or:
let llm = BedrockChat::new(
    BedrockConfig::new("us-east-1", "anthropic.claude-3-5-sonnet-20240620-v1:0")
        .with_credentials("ACCESS_KEY", "SECRET_KEY"),
);

let answer = llm.chat(vec![Message::human("hello".into())], None).await?;
```

Supported: chat, streaming, tool calling (including streamed tool-use
deltas), structured output, multimodal image/document blocks, usage and
`finish_reason`. `stream_chat` talks to `converse-stream` and decodes the AWS
binary event-stream framing natively (no AWS SDK); it also honours the run's
cancellation token.

## OpenAI Assistants API

Stateful assistants with server-side threads and `requires_action` tool
dispatch.

```rust
use std::sync::Arc;
use langchainrust::{BaseTool, Calculator, OpenAIAssistant, OpenAIConfig};

let config = OpenAIConfig::from_env_result()?;
let mut assistant = OpenAIAssistant::create(
    config,
    "gpt-4o-mini",
    "You are a concise assistant.",
).await?;

assistant.register_tool(Arc::new(Calculator::new()) as Arc<dyn BaseTool>);
let answer = assistant.run_once("What is 25 * 37?").await?;
```

- `create_with_tools(config, model, instructions, ToolRegistry)` creates the
  assistant with tools in one call.
- `from_id(config, assistant_id)` re-attaches to an existing assistant.
- `run_once` creates a thread, sends one message, executes the required tool
  calls, submits the outputs, and returns the final answer.
- `with_poll_config` tunes polling for long runs.

Assistants are OpenAI-only and stateful on the provider side; use
`FunctionCallingAgent` for a portable local tool loop.

## OpenAI Responses API

The Responses endpoint is exposed as a normal `BaseChatModel` with built-in
server tools.

```rust
use langchainrust::language_models::{BuiltinTool, ResponsesConfig, ResponsesModel};
use langchainrust::{BaseChatModel, Message};

let model = ResponsesModel::new(ResponsesConfig::new(
    std::env::var("OPENAI_API_KEY")?,
))
.with_builtin_tool(BuiltinTool::WebSearch);

let answer = model
    .chat(vec![Message::human("Summarize today's Rust release notes")], None)
    .await?;
```

Built-in tools:

| Tool | Purpose |
|---|---|
| `BuiltinTool::WebSearch` | Server-side web search |
| `BuiltinTool::FileSearch { vector_store_ids }` | Search OpenAI vector stores |
| `BuiltinTool::CodeInterpreter` | Server-side Python sandbox |
| `BuiltinTool::ComputerUse { .. }` | GUI automation |

`bind_tools` is also available for your own function tools. Chat Completions
remains the portable default; the Responses API is OpenAI-specific.

## Capability Negotiation

Provider feature sets differ. Since 0.33.0 a client can declare what a model
supports and have the request path check it before any HTTP call. The full API,
enforcement modes, fallbacks, and the generated provider × capability matrix are
documented in [Capability Negotiation](./capabilities.md).

```rust
use langchainrust::{CapabilityPolicy, ModelCapabilities, OpenAIConfig, ToolsFallback};

let config = OpenAIConfig::new(api_key)
    .with_model("local-model")
    .with_capabilities(ModelCapabilities {
        tools: false,
        streaming: true,
        ..ModelCapabilities::default()
    })
    .with_capability_policy(CapabilityPolicy {
        tools: ToolsFallback::JsonMode,
        ..CapabilityPolicy::default()
    });
```

The default is fail-fast: an unsupported capability aborts locally with a
message naming it, instead of producing an opaque provider 4xx. Declared
fallbacks are explicit — tools → JSON prompt, structured output →
prompt+parse, streaming → non-streaming, vision → drop images. Optional
features (prompt cache, logprobs, reasoning, audio) are disabled and recorded
rather than fatal. `CapabilityObserver` receives one structured event per
checked request for metrics or tracing. Provider defaults and the full matrix
are rendered by `lc_providers::capability_matrix_markdown()`; see the
[capability negotiation](capabilities.md) chapter.

Enforcement is wired into every provider request path: OpenAI,
OpenAI-compatible presets, DeepSeek / Moonshot / Qwen / Zhipu / Mistral,
Azure, Anthropic, Gemini, Ollama, Cohere, and Bedrock (`bedrock` feature).

## Streaming

All providers support streaming via `stream_chat()`:

```rust
let stream = llm.stream_chat(messages, None).await?;
while let Some(token) = stream.next().await {
    print!("{}", token?.content);
}
```

## Multimodal

OpenAI supports Whisper (STT), TTS, and DALL-E via the `MultimodalModel` trait:

```rust
use langchainrust::MultimodalModel;

let transcript = llm.transcribe(audio).await?;
let speech = llm.generate_speech("Hello!").await?;
let image = llm.generate_image("A cat wearing a hat").await?;
```

## Retry & Fallback

```rust
use langchainrust::core::runnables::{RetryConfig, RunnableExt};

let llm_with_retry = llm.with_retry(RetryConfig::new(3));
```

## See also

- [Full usage guide](https://github.com/atliliw/langchainrust/blob/main/docs/USAGE_EN.md)
