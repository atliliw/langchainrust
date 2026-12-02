# Observability

Tracing answers "what happened in this run"; observability answers "how much,
how often, how expensive, and where did it fail". Both share the callback
substrate, so one handler can feed logs, metrics, and cost accounting.

> This page covers metrics sinks, token/cost accounting, and circuit breaking.
> Span-level tracing (OpenTelemetry GenAI semconv, LangSmith, `RunTree`) lives in
> [Tracing & Callbacks](./tracing.md).

## `MetricsSink`

One event type, multiple backends:

```rust
use std::sync::Arc;
use langchainrust::core::observability::{MetricsSink, ObsError, ObsEvent};

#[async_trait::async_trait]
pub trait MetricsSink: Send + Sync {
    async fn export(&self, event: &ObsEvent) -> Result<(), ObsError>;
}
```

`ObsEvent` variants:

| Variant | Emitted when |
|---|---|
| `TokenUsage(TokenUsageEvent)` | After every LLM call that reports usage |
| `AgentMetrics(AgentMetrics)` | Once per agent run |
| `Cost(CostEvent)` | After every call once a `CostTracker` is attached |
| `RunError(RunEvent)` | When a run fails (carries the same `trace_id` join key) |

Every event carries the run `trace_id` (when present), so token, cost, metrics,
and failure records roll up per run across all sinks.

## Built-in sinks

```toml
[dependencies]
langchainrust = { version = "0.33", features = ["observability"] }
```

| Sink | Feature | Destination |
|---|---|---|
| `JsonLinesSink` | `observability` | Append-only JSONL file (tail-able, `jq`-parseable) |
| `MongoSink` | `observability-mongodb` | MongoDB collection (+ optional TTL index) |
| `OtlpSink` | `otlp` | OTLP export pipeline |

```rust
use std::sync::Arc;
use langchainrust::JsonLinesSink;

let sink: Arc<dyn langchainrust::core::observability::MetricsSink> =
    Arc::new(JsonLinesSink::new("runs.jsonl").await?);
```

```rust
# #[cfg(feature = "observability-mongodb")]
# async fn mongo() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::MongoSink;
let sink = MongoSink::new("mongodb://localhost:27017", "app", "llm_events").await?;
# Ok(()) }
```

```rust
# #[cfg(feature = "otlp")]
# fn otlp() -> Result<(), Box<dyn std::error::Error>> {
// The OTLP metric sink lives in the lc-observability crate; the facade does not
// re-export it. Add `lc-observability = { version = "0.33", features = ["otlp"] }`.
use lc_observability::otlp::OtlpConfig;
use lc_observability::OtlpSink;

let sink = OtlpSink::install(OtlpConfig::default())?;
# Ok(()) }
```

`OtlpSink::install` must run inside a Tokio runtime. A down collector is not an
error: the batch exporter logs it and `export` still returns `Ok`, matching the
JSONL/Mongo sinks.

Attach a sink to a model wrapper or an agent executor; the same `Arc` can be
shared by both.

## Token accounting

```rust
use std::sync::Arc;
use langchainrust::core::token_counter::{
    CharRatioCounter, TiktokenCounter, TokenCounter, TokenTrackingLLM,
};
```

| Counter | Behaviour |
|---|---|
| `TiktokenCounter` | Real BPE tokens for the model family; preferred for English |
| `CharRatioCounter` | Cheap `chars / ratio` estimate; the ratio is configurable |
| `TokenTrackingLLM<L>` | Wraps any model, records prompt/completion tokens after each call |

```rust
use std::sync::Arc;
use langchainrust::OpenAIChat;
use langchainrust::core::token_counter::{TiktokenCounter, TokenTrackingLLM};

let counter = Arc::new(TiktokenCounter::for_model("gpt-4o-mini")?);
let tracked = TokenTrackingLLM::new(OpenAIChat::from_env_result()?, counter);
```

`TokenTrackingLLM::for_openai(llm)` is the shorthand when the model name is
known to the OpenAI tokenizer.

> Chinese text is where the `chars/4` heuristic drifts most. Use
> `TiktokenCounter` (or a provider-reported usage count) for budget gates.

## Cost accounting

```rust
use std::sync::Arc;
use langchainrust::{CostTracker, ModelPrice, PricingTable};

let prices = PricingTable::builtin()
    .with("openai", "gpt-4o", ModelPrice::new(2.5, 10.0))
    .with_model_only("my-local-model", ModelPrice::free());

let tracker = Arc::new(CostTracker::new(prices).with_scope("session-42"));

// After a call:
let usd = tracker
    .record(Some("openai"), "gpt-4o", prompt_tokens, completion_tokens)
    .await;

let report = tracker.report().await; // calls, tokens, total_cost_usd, by_model
```

Rules that matter in production:

- **Unknown models price at `0.0`** but still count toward calls/tokens. If a
  budget gate must constrain a model, register its price explicitly.
- Use `record_scoped(Some(scope), ...)` when concurrent runs share one tracker;
  `run_cost_usd(scope)` then returns only that run's spend.
- Attach the tracker to `AgentExecutor::with_cost_tracker` for hard budget
  enforcement, and to a `MetricsSink` for durable accounting.
- `PricingTable::builtin()` is a convenience snapshot, not a price feed. For
  production billing, load a current `ModelRegistry` and use
  `PricingTable::from_registry`.

## Circuit breaking

Wrap flaky downstreams (provider, vector store, MCP server) so failures fail
fast instead of piling up:

```rust
use std::time::Duration;
use langchainrust::callbacks::CircuitBreaker;

let breaker = CircuitBreaker::new(5, Duration::from_secs(30));
if breaker.allow() {
    match call().await {
        Ok(_) => breaker.record_success(),
        Err(_) => breaker.record_failure(),
    }
}
```

After `trip_threshold` consecutive failures the breaker opens for `cooldown`;
`status()` exposes `Closed` / `Open` / `HalfOpen` for dashboards.

## Wiring it together

```rust
use std::sync::Arc;
use langchainrust::{AgentBuilder, CostTracker, JsonLinesSink, PricingTable};

let sink = Arc::new(JsonLinesSink::new("runs.jsonl").await?);
let costs = Arc::new(CostTracker::new(PricingTable::builtin()).with_metrics_sink(sink));

let executor = AgentBuilder::new()
    .llm(model)
    .tool(tool)
    .build_executor()?
    .with_cost_tracker(costs);
```

The sink receives token, cost, agent-metrics, and run-error events for the same
run; `trace_id` is the join key.
