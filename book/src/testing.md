# Testing

The framework is designed to be testable without an API key. `lc-testkit` gives
you record/replay, golden datasets, and a loopback HTTP mock; the rest of the
workspace uses ordinary `cargo test`. A compilation check is not evidence that
tests ran, and loopback tests do not verify a live provider's API behavior.

```toml
[dev-dependencies]
lc-testkit = { version = "0.35", features = ["wire"] }
```

## Record once, replay forever

`RecordingProvider` wraps any `BaseChatModel`: it makes the real call, returns
the real response, and appends the request/response pair to a JSONL file.

```rust
use lc_testkit::RecordingProvider;

let recording = RecordingProvider::new(
    OpenAIChat::new(OpenAIConfig::from_env_result()?),
    "fixtures/chat.jsonl",
)?;

// Run your scenario once with a real key:
let _ = agent_executor.invoke("What is 25 * 37?".into()).await?;
recording.flush()?;
```

`ReplayProvider` replays from that file with zero network:

```rust
use lc_testkit::{ReplayProvider, ReplayStrategy};

let replay = ReplayProvider::from_file("fixtures/chat.jsonl")?
    .with_strategy(ReplayStrategy::Fifo);
```

### Replay strategies

| Strategy | Matching | Use for |
|---|---|---|
| `Fifo` | Recording order | Serial, order-stable chains |
| `ByToolName` | Bound tool name (request or response side) | Parallel branches with different tools |
| `Exact` | Element-wise message equality | Deterministic replays; fails loudly on drift |

`Exact` supports a filter for volatile fields:

```rust
let replay = ReplayProvider::from_file("fixtures/chat.jsonl")?
    .with_strategy(ReplayStrategy::Exact)
    .ignore_ids();                 // ignore runtime-assigned Message.id
```

`Exact` never silently falls back to FIFO: an unmatched request returns
`TestkitError::ReplayNoMatch` with a closest-match field diff.

`ReplayProvider::single(response)` is the one-response shortcut;
`from_exchanges(vec)` builds one from in-memory records.

## Golden datasets

Convert recordings into evaluation data, then score offline:

```rust
use lc_testkit::{golden_dataset_filtered, read_exchanges, write_golden_jsonl};

let exchanges = read_exchanges("fixtures/chat.jsonl")?;
let dataset = golden_dataset_filtered(&exchanges)?;   // skips pure tool-call turns
write_golden_jsonl(&dataset, "fixtures/golden.jsonl")?;
```

`golden_dataset` is the strict variant: it errors on any unscorable exchange
instead of skipping.

`ReplayPredictor` adapts a `ReplayProvider` into an evaluation `Predictor`, so
the same recordings drive both regression tests and eval reports:

```rust
use lc_testkit::ReplayPredictor;

let predictor = ReplayPredictor::new(ReplayProvider::from_file("fixtures/chat.jsonl")?);
let report = runner.run(&dataset, &predictor).await?;
```

See [Evaluation](./evaluation.md) for the trace → golden → regression loop.

## Loopback HTTP mock (`wire`)

For provider/transport tests where you need to control the wire format:

```rust
use lc_testkit::wire::{fixed, seq, spawn_server, WireResponse};

let routes = fixed(vec![
    ("/v1/chat/completions".into(), WireResponse::json(200, r#"{
        "id":"x","object":"chat.completion","created":0,"model":"m",
        "choices":[{"index":0,"message":{"role":"assistant","content":"hi"},
                    "finish_reason":"stop"}],
        "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
    }"#)),
]);

let addr = spawn_server(routes).await;
let config = OpenAIConfig::new("test-key")
    .with_base_url(format!("http://{addr}/v1"));
```

- `fixed(pairs)` — same response every request.
- `seq(path, responses)` — pop responses in order (streaming, retries, fallbacks).
- `WireResponse::sse_stream(body)` — `text/event-stream` fixture.
- `WireResponse::with_header(name, value)` — extra response headers (rate-limit,
  request-id tests).

The mock is a plain loopback TCP server: no TLS, no external deps, works in CI.

## Assertion helpers

```rust
use lc_testkit::assert_json_canonical;

assert_json_canonical(&actual, &expected); // order-insensitive object comparison
```

JSON object key order is not stable across `serde_json` feature sets; compare
canonically instead of string-comparing serialized output.

## Test conventions in this repository

- **Offline by default.** Unit and integration tests use mocks/replay. Live
  provider tests are marked `#[ignore = "reason"]` and document why.
- **No network in CI.** CI runs the offline suite; live tests are opt-in.
- **Determinism.** Use `wire`, `ReplayProvider`, or an in-process mock model
  (`ScriptedLLM`) rather than sleeping or hitting a provider.
- **Streaming tests.** Assert the event sequence (delta → finish → usage →
  `[DONE]`), not wall-clock timing.

## Testing agents

Agent loops are the hardest thing to test because they mix planning, tools, and
state. Recommended pattern:

1. `ReplayProvider` (or a small in-test scripted model) returns a fixed sequence
   of tool calls and a final answer.
2. Tools are deterministic fakes that record every call.
3. Assert the recorded tool calls and arguments, not just the final string.
4. Add a golden dataset case for the same input so behavior drift is caught.

```text
// Sketch: implement a tiny BaseTool that pushes its input into a shared Vec.
struct RecordingTool { calls: Arc<Mutex<Vec<String>>> }

let calls = Arc::new(Mutex::new(Vec::new()));
let executor = AgentBuilder::new()
    .llm(replay_model)
    .tool(RecordingTool { calls: calls.clone() })
    .build_executor()?;

let answer = executor.invoke("What is 25 * 37?".into()).await?;
assert_eq!(calls.lock().unwrap()[0], "25*37");
assert!(answer.contains("925"));
```

See [Tools](./tools.md) for the `BaseTool` implementation shape.

## Testing RAG

- Use `InMemoryVectorStore` + deterministic embeddings (or `BM25Retriever`,
  which needs no model at all).
- Assert retrieved document ids and order for a fixed corpus.
- For quality changes, compare nDCG/recall on a golden dataset rather than
  eyeballing one query.

## Pitfalls

- A replay file is a **contract**: changing a prompt invalidates it. Regenerate
  deliberately and review the diff.
- `Fifo` under concurrent execution is non-deterministic by design; assert
  order-independent properties or use `Exact`.
- Do not commit API keys into fixtures. Fixtures contain prompts and outputs;
  scrub secrets before recording.

## Verification boundaries

These limits are deliberate, not silent fallbacks:

- **macOS CI** runs library tests only; the runner cancels the full job at 15
  minutes. Ubuntu and Windows run the full workspace suite.
- **Live backends** (Redis, Postgres, MongoDB, Qdrant, Chroma) run in a
  nightly/manual workflow, not on every push.
- **Security audit** is advisory. Several unmaintained transitive dependencies
  have no fixed upgrade, so the report is visible without blocking the badge.
- **Reliable operation stores**: `FileToolOperationStore` is single-machine;
  `SqliteToolOperationStore` supports multiple local processes but not multiple
  hosts. A Postgres/MySQL backend is future work.
- **Old checkpoints** without `run_id`, and approvals without
  `applied_tool_calls`, cannot be fully reconstructed after context compaction.
  The executor fails closed instead of guessing.
- **Third-party idempotency** cannot be proven offline. Use
  `reliable_external_contract` as the shape and add an integration test against
  the real service.
