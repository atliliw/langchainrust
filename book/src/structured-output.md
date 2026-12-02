# Structured Output

There are two ways to get typed data out of a model:

1. **Provider-native** — `OpenAIChat::with_structured_output::<T>()` (tool
   calling / JSON schema enforcement), also available on Anthropic, Gemini,
   Ollama, Cohere, Azure, and Bedrock.
2. **Provider-agnostic** — `lc_core::structured_output::with_structured_output`,
   which injects the schema into the prompt and parses the reply.

Both return a typed `T`; both support one repair round.

## Provider-native

```rust
use serde::{Deserialize, Serialize};
use langchainrust::{BaseChatModel, Message, OpenAIChat, OpenAIConfig};

#[derive(Debug, Deserialize, Serialize)]
struct Person {
    name: String,
    age: u32,
    email: Option<String>,
}

let llm = OpenAIChat::new(OpenAIConfig::from_env_result()?);
let structured = llm.with_structured_output::<Person>();

let person: Person = structured
    .invoke(vec![Message::human("Extract: Alice, 30, alice@example.com")])
    .await?;
```

The method builds a tool schema from `schemars::JsonSchema`, forces the model to
call it, and parses `tool_calls[0].function.arguments`. If the reply is not
valid JSON, it replays the conversation once with the schema re-injected before
returning a structured `OpenAIError::Parse`.

`T` must implement `DeserializeOwned + JsonSchema`.

## Provider-agnostic

```rust
use langchainrust::core::structured_output::with_structured_output;

let schema = serde_json::json!({
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age":  {"type": "integer"}
    },
    "required": ["name", "age"]
});

let person: Person = with_structured_output(
    &llm,
    schema,
    "Tell me about Alice, who is 30",
).await?;
```

Variants:

| Function | Behaviour |
|---|---|
| `with_structured_output` | One call, parse, error on failure |
| `with_structured_output_with_repair` | One repair round on parse failure |
| `with_structured_output_with_config` | Carries `RunnableConfig` (tracing/cancel) |
| `StructuredOutputBuilder` | Fluent schema/prompt/repair configuration |

```rust
use langchainrust::core::structured_output::StructuredOutputBuilder;

let person: Person = StructuredOutputBuilder::new(
    &llm,
    schema,
    "Tell me about Alice, who is 30",
)
.with_repair_retries(1)
.run()
.await?;
```

## Streaming

Streaming structured output yields the best partial `T` after every token; the
last item is complete. Design `T` with `Option` fields or
`#[serde(default)]` so partial JSON deserializes.

```rust
use langchainrust::core::structured_output::StreamingStructuredOutputExt;

let mut stream = llm
    .stream_structured_output::<Person>(schema, "Tell me about Alice")
    .await?;

while let Some(partial) = stream.next().await {
    println!("{:?}", partial?);
}
```

Lower-level pieces:

- `PartialJsonParser` — incrementally repairs incomplete JSON.
- `JsonOutputParser::new()` / `::new_partial()` — LCEL-compatible parser;
  `new_partial` is what makes `JsonOutputParser` work inside a stream.
- `JsonSchemaOutput` — reusable schema value for providers that take one in
  their config.

## Repairing malformed JSON

Even with schema prompting, models emit markdown fences, trailing commas,
unescaped quotes, or prose after the object. `lc_core::json_parse` and the
`lc-shared` repair pipeline make this deterministic.

```rust
use langchainrust::core::json_parse::parse_llm_json;

let person: Person = parse_llm_json(&raw_reply)?;
```

`parse_llm_json_with_retry` is the same with a second attempt for transient
shape drift. Both return `LlmJsonParseError` instead of an opaque serde error.

For custom repair ordering, use the pipeline in `lc-shared`
(`lc_shared::json_repair`; add `lc-shared` to your dependencies):

```rust
use lc_shared::json_repair::{
    parse_tolerant_json, repair_json, JsonRepairPipeline, JsonRepairStep,
};

// Default chain:
// Trim → StripCodeFences → ExtractBracketPair → FixUnescapedQuotes
//      → RemoveTrailingCommas → TruncateTrailingGarbage
let text = repair_json(raw)?;
let person: Person = parse_tolerant_json(raw)?;

// Or choose exactly which steps run:
let pipeline = JsonRepairPipeline::with_steps([
    JsonRepairStep::Trim,
    JsonRepairStep::StripCodeFences,
    JsonRepairStep::ExtractBracketPair,
]);
let person: Person = pipeline.parse(raw)?;
```

`repair_partial_json` is the streaming helper: it closes an incomplete object
so a partially generated value can be inspected.

> Repair is a heuristic. It can turn invalid output into plausible but wrong
> data, so prefer native tool calls / JSON-schema decoding first, and log when
> a repair step actually fired.

## Capability fallback

If a model cannot enforce structured output natively, capability negotiation can
degrade it:

```rust
use langchainrust::{CapabilityPolicy, ModelCapabilities, OpenAIConfig, StructuredFallback};

let config = OpenAIConfig::from_env_result()?
    .with_model("local-model")
    .with_capabilities(ModelCapabilities {
        structured_output: false,
        ..ModelCapabilities::default()
    })
    .with_capability_policy(CapabilityPolicy {
        structured_output: StructuredFallback::PromptAndParse,
        ..CapabilityPolicy::default()
    });
```

`PromptAndParse` injects the schema into the prompt; the parse step then runs
in the structured-output path. It requires a schema on the request, so providers
that do not pass one currently reject the fallback with a clear configuration
error instead of silently returning text. See
[Capability Negotiation](./capabilities.md).

## Supported provider matrix

| Provider | Native structured output | Repair round |
|---|---|---|
| OpenAI (and OpenAI-compatible wrappers) | ✅ tool calling | ✅ |
| Anthropic | ✅ tool use | ✅ |
| Gemini | ✅ function calling | ✅ |
| Ollama | ✅ JSON/function mode | ✅ |
| Cohere / Azure / Bedrock | ✅ provider-native | ✅ |
| Any `BaseChatModel` | prompt + parse | ✅ (`with_repair`) |

## Pitfalls

- **Do not parse `content` only.** Tool-capable providers return `content: null`
  and put JSON in `tool_calls[0].function.arguments`; the framework handles this
  fallback, but custom code must too.
- **Strict schemas.** OpenAI strict mode requires `additionalProperties: false`
  and every property in `required`; the helper normalizes schemas for you.
- **Numbers and enums drift.** Models sometimes emit `"30"` for an integer or a
  near-miss enum value. Prefer `Option`, custom deserializers, or a repair round
  over `#[serde(deny_unknown_fields)]` on volatile fields.
- **Streaming partials are not final.** Treat intermediate values as UI hints;
  only the last item is the model's complete answer.
