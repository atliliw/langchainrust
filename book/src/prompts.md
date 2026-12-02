# Prompts

Prompts are first-class values: they parse once, render fast, can be versioned,
diffed, and composed into LCEL pipelines.

```rust
use langchainrust::prompts::PromptTemplate;
```

## `PromptTemplate`

`{variable}` substitution with `{{` / `}}` escaping. The template is parsed at
construction; every render is a linear substitution.

```rust
use std::collections::HashMap;
use langchainrust::prompts::PromptTemplate;

let prompt = PromptTemplate::new("Answer in {language}: {question}");

let mut vars = HashMap::new();
vars.insert("language", "Rust");
vars.insert("question", "What is ownership?");
let rendered = prompt.format(&vars)?;
```

| Method | Purpose |
|---|---|
| `format(&HashMap<&str, &str>)` | Render, leaving unknown variables untouched |
| `format_strict(...)` | Render and fail if any variable is missing |
| `partial(HashMap<String, String>)` | Pre-fill variables; returns a new template |
| `variables()` | Variables declared by the template |
| `unfilled_variables()` | Variables not covered by `partial` |
| `validate()` | Parse/validate the template without rendering |
| `render_count()` | How many times this instance rendered |
| `with_renderer(Renderer::Jinja)` | Jinja2 syntax (`{{ var }}`), requires the `jinja` feature |

`PromptTemplateCache` deduplicates parsed templates by source string:

```rust
use std::sync::Arc;
use langchainrust::prompts::PromptTemplateCache;

let cache = PromptTemplateCache::default().with_max_entries(256);
let prompt: Arc<PromptTemplate> = cache.get_or_insert("Hello, {name}");
```

## `ChatPromptTemplate`

A message list with `{variable}` substitution per message, plus named
placeholders for conversation history.

```rust
use std::collections::HashMap;
use langchainrust::prompts::{ChatPromptTemplate, MessageTemplate};
use langchainrust::schema::Message;

let template = ChatPromptTemplate::new(vec![
    Message::system("You are a {role}."),
    Message::human("{question}"),
]);

let mut vars = HashMap::new();
vars.insert("role", "Rust tutor");
vars.insert("question", "Explain borrow checking");
let messages: Vec<Message> = template.format(&vars)?;
```

Placeholders:

```rust
use langchainrust::prompts::ChatPromptTemplate;

let template = ChatPromptTemplate::new(vec![Message::system("Summarize the chat.")])
    .with_placeholder("history");
```

`ChatPromptInput` carries both scalar variables and pre-built messages:

```rust
use langchainrust::prompts::ChatPromptInput;

let input = ChatPromptInput::new().with_var("role", "assistant");
```

`ChatPromptTemplate` implements `Runnable<HashMap<String, Value>, Vec<Message>>`,
so it composes directly with LCEL (`prompt | llm | parser`).

## Few-shot prompts

```rust
use std::collections::HashMap;
use langchainrust::prompts::{
    FewShotPromptTemplate, LengthBasedExampleSelector, PromptTemplate,
};

let examples = vec![HashMap::from([
    ("input".to_string(), "2+2".to_string()),
    ("output".to_string(), "4".to_string()),
])];

let example_prompt = PromptTemplate::new("Q: {input}\nA: {output}");

let selector = LengthBasedExampleSelector::new(examples.clone())
    .with_max_length(2000);

let few_shot = FewShotPromptTemplate::new(
    examples,
    example_prompt,
    "Solve the arithmetic problem.",
    "Q: {question}\nA:",
    vec!["question".to_string()],
)
.with_example_selector(Box::new(selector));
```

`ExampleSelector` is the extension point: implement it to select examples by
similarity, recency, or a fixed policy.

## Prompt registry

`PromptRegistry` versions templates by namespace. Re-registering identical
consecutive content is idempotent; different content creates a monotonic
version. Versions are immutable, so rollback re-publishes history as a new
version instead of overwriting.

```rust
use langchainrust::prompts::{PromptRegistry, VersionSpec};

let registry = PromptRegistry::new();
registry.register("support/answer", "Answer briefly: {question}")?;
registry.register("support/answer", "Answer with citations: {question}")?;

let latest = registry.get("support/answer")?;                  // version 2
let v1 = registry.resolve("support/answer", &VersionSpec::Number(1))?;
let by_hash = registry.resolve("support/answer", &VersionSpec::Hash("ab12".into()))?;

// Textual references: "ns", "ns@latest", "ns@3", "ns@hash:ab12"
let template = registry.fetch("support/answer@1")?;

registry.rollback("support/answer", 1)?;                       // new version 3 = v1 content
let history = registry.history("support/answer")?;
```

Hash addressing accepts the full SHA-256 hash or a unique prefix of at least
`MIN_HASH_PREFIX` characters; an ambiguous prefix is an error.

## Diff and validation

```rust
use langchainrust::prompts::{dedup_in_order, diff_templates, diff_variables};

let diff = diff_templates("Hello {name}", "Hello {name}, you are {role}");
let vars = diff_variables(&["name", "role"], &["name"]);
let unique = dedup_in_order(&["a", "b", "a"]); // ["a", "b"]
```

`diff_templates` reports added/removed/changed segments; `diff_variables`
reports missing and extra variables before a render fails.

## Common mistakes

- `format` only substitutes variables present in the map; use `format_strict`
  when a missing variable must be an error.
- Jinja rendering is a no-op unless the `jinja` feature is enabled; the
  `Renderer::Jinja` variant exists regardless so call sites stay
  feature-agnostic.
- Prompt text is not escaped. Treat retrieved or user-authored content as data
  and use [Guardrails](./guardrails.md) for prompt-injection defenses.
