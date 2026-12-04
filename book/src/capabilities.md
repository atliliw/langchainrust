# Capability Negotiation

Providers and models differ: some support native tool calling, some only JSON
mode; some accept images, some do not; prompt caching and logprobs are uneven.
Capability negotiation turns those differences into a **checked, explainable
decision at the request boundary** instead of an opaque provider 4xx.

## The model

`ModelCapabilities` is a set of flags:

```rust
use langchainrust::core::model_registry::ModelCapabilities;

let capabilities = ModelCapabilities {
    streaming: true,
    tools: false,
    structured_output: false,
    vision: true,
    prompt_cache: false,
    logprobs: false,
    reasoning: false,
    audio: false,
    json_mode: true,
};
```

`Capability` is the queryable enum: `Streaming`, `Tools`, `StructuredOutput`,
`Vision`, `PromptCache`, `Logprobs`, `Reasoning`, `Audio`.

Unknown models are **never** assumed to support everything. `ModelRegistry::check`
reports `declared: false` and leaves `missing` populated so the caller can
choose fail-fast or an explicit default.

```rust
use langchainrust::core::model_registry::{Capability, ModelRegistry};

let registry = ModelRegistry::new();
let check = registry.check("openai", "gpt-4o-mini", &[Capability::Tools]);

assert!(check.declared);
if !check.is_supported() {
    eprintln!("missing: {:?}", check.missing);
}
```

Resolution order: exact catalog entry → provider default → undeclared.

```rust
use langchainrust::core::model_registry::{ModelCapabilities, ModelRegistry};

let registry = ModelRegistry::new()
    .with_provider_default("llama.cpp", ModelCapabilities::default());
```

`lc-providers::capabilities` ships the provider defaults and renders them with
`capability_matrix_markdown()`; `cargo run -p lc-providers --example
capability_matrix` prints the full table.

## Declaring capabilities on a client

Every provider config accepts the same four builders:

```rust
use std::sync::Arc;
use langchainrust::{
    CapabilityEnforcement, CapabilityObserver, CapabilityPolicy,
    ModelCapabilities, OpenAIConfig, ToolsFallback,
};

let observer = Arc::new(MetricsObserver);
let config = OpenAIConfig::from_env_result()?
    .with_model("local-model")
    .with_capabilities(ModelCapabilities {
        tools: false,
        streaming: true,
        ..ModelCapabilities::default()
    })
    .with_capability_policy(CapabilityPolicy {
        tools: ToolsFallback::JsonMode,
        ..CapabilityPolicy::default()
    })
    .with_capability_enforcement(CapabilityEnforcement::WhenDeclared)
    .with_capability_observer(observer);
```

The same surface exists on `AnthropicConfig`, `GeminiConfig`, `OllamaConfig`,
`CohereConfig`, `AzureOpenAIConfig`, `BedrockConfig`, `OpenAICompatibleConfig`,
and the DeepSeek / Qwen / Moonshot / Zhipu / Mistral configs.

## Enforcement modes

| Mode | Behaviour |
|---|---|
| `WhenDeclared` (default) | Check only when `capabilities` is set; otherwise legacy pass-through |
| `Off` | Never check |
| `Strict` | Require a declaration; a missing one is a configuration error |

## Fallbacks

Defaults are **fail-fast**; degradation must be opted into.

| Capability | Fallback | Effect |
|---|---|---|
| `Tools` | `ToolsFallback::Error` / `JsonMode` | Omit native tools; agent switches to JSON protocol |
| `StructuredOutput` | `StructuredFallback::Error` / `PromptAndParse` | Inject schema into the prompt |
| `Streaming` | `StreamingFallback::Error` / `NonStreaming` | Return one complete chunk |
| `Vision` | `VisionFallback::Error` / `DropImages` | Strip image parts, keep text |
| `PromptCache` / `Logprobs` / `Reasoning` / `Audio` | — | Disabled and recorded, never fatal |

```rust
use langchainrust::{CapabilityPolicy, StructuredFallback, StreamingFallback};

let policy = CapabilityPolicy {
    structured_output: StructuredFallback::PromptAndParse,
    streaming: StreamingFallback::NonStreaming,
    ..CapabilityPolicy::default()
};
```

### JSON tool mode is wired end to end

When `ToolsFallback::JsonMode` is configured and the model declares no tool
support, `BaseChatModel::uses_json_tool_protocol()` returns true.
`FunctionCallingAgent` (and therefore `AgentBuilder::build_executor`) switches
to `ToolCallingMode::Json` automatically: tool schemas are embedded in the
prompt, replies are parsed as `{"tool":...}` / `{"final":...}`, and one repair
round runs on a malformed reply. An explicit
`with_tool_mode(ToolCallingMode::Native)` still wins.

### Structured-output caveat

`StructuredFallback::PromptAndParse` needs the request to carry a JSON schema.
The OpenAI and Anthropic request paths pass one; providers that currently pass
none reject the fallback with a clear configuration error rather than silently
returning text.

## Observing decisions

`CapabilityObserver` receives one `CapabilityEvent` per checked request:

```rust
use langchainrust::core::model_registry::{
    CapabilityEvent, CapabilityObserver,
};

struct MetricsObserver;

impl CapabilityObserver for MetricsObserver {
    fn on_capability_decision(&self, event: &CapabilityEvent) {
        // event.provider, event.model, event.requested, event.missing, event.actions
    }
}
```

Actions are typed (`CapabilityActionKind::{Native, DegradedJsonMode,
DegradedPromptAndParse, DegradedNonStreaming, DroppedImages, Disabled,
Rejected}`), so dashboards can count how often each degradation fires.

## Provider matrix

The generated matrix is reproduced below for convenience (print the current one
with `cargo run -p lc-providers --example capability_matrix`):

| Provider | stream | tools | structured | vision | cache | logprobs | reasoning | audio |
|---|---|---|---|---|---|---|---|---|
| `openai` | yes | yes | yes | yes | yes | yes | yes | yes |
| `azure` | yes | yes | yes | yes | yes | yes | yes | yes |
| `anthropic` | yes | yes | yes | yes | yes | no | yes | no |
| `gemini` | yes | yes | yes | yes | no | no | yes | yes |
| `vertex` | yes | yes | yes | yes | no | no | yes | yes |
| `deepseek` | yes | yes | yes | no | no | no | yes | no |
| `qwen` | yes | yes | yes | yes | no | no | yes | no |
| `moonshot` | yes | yes | yes | yes | no | no | yes | no |
| `zhipu` | yes | yes | yes | yes | no | no | yes | no |
| `mistral` | yes | yes | yes | yes | no | no | no | no |
| `cohere` | yes | yes | yes | no | no | no | yes | no |
| `bedrock` | yes | yes | yes | yes | no | no | yes | no |
| `ollama` | yes | yes | no | yes | no | no | yes | no |
| `groq` | yes | yes | yes | no | no | no | yes | no |
| `openrouter` | yes | yes | yes | yes | no | no | yes | no |
| `xai` | yes | yes | yes | yes | no | no | yes | no |
| `together` | yes | yes | yes | yes | no | no | no | no |
| `fireworks` | yes | yes | yes | yes | no | no | no | no |
| `huggingface` | yes | yes | no | no | no | no | no | no |
| `llama-cpp` | yes | no | no | no | no | no | no | no |
| `openai-compatible` | yes | yes | yes | yes | no | no | no | no |

The matrix reflects **what this implementation supports**, not every feature
the vendor's API offers. Model entries override provider defaults; unknown
providers are reported undeclared.

## Failure behaviour

- Fail-fast returns `CapabilityError::Unsupported { provider, model,
  capability }` *before* any HTTP call, with a message naming the capability.
- The error carries the decisions taken so far (including `Rejected`), and the
  same actions are sent to the observer.
- Optional features (cache/logprobs/reasoning/audio) are disabled with a note in
  `CapabilityDecision::notes`; they never fail a request.

## Example

See `crates/lc-providers/examples/capability_negotiation.rs` and
`capability_matrix.rs`. The first demonstrates fail-fast, JSON fallback, and an
unknown provider in one program.
