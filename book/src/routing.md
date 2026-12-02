# Routing, Fallback & Budgets

`RouterLLM` is a `BaseChatModel` over a pool of heterogeneous models. It picks
one model per call and falls back to the next on failure, so application code
never needs to know which provider served the request.

```rust
use langchainrust::core::router_llm::{RouterLLM, RoutingStrategy};
```

## Strategies

| Strategy | Picks |
|---|---|
| `Fallback` | Registration order (primary first) |
| `RoundRobin` | Rotates the starting index per call |
| `LeastLatency` | Lowest exponent-moving-average latency |
| `LatencyWeighted(beta)` | Weighted random draw by `(1 / latency_ms)^beta` |
| `LowestCost` | Lowest configured cost |
| `InputDirected(fn)` | Your closure chooses the primary index from the input |

Regardless of strategy, a failure moves to the next candidate until one
succeeds or all fail.

```rust
use std::sync::Arc;
use langchainrust::core::router_llm::{RouterLLM, RoutingStrategy};

let router = RouterLLM::new(RoutingStrategy::Fallback)
    .with_model(primary)          // OpenAIChat, AnthropicChat, ...
    .with_model(backup)
    .with_model(local_ollama);

// Classic primary + backups:
let router = RouterLLM::with_fallbacks(primary, vec![backup_a, backup_b]);
```

Cost-aware slots:

```rust
let router = RouterLLM::new(RoutingStrategy::LowestCost)
    .with_cost(model_a, 0.50)     // relative weight, not USD
    .with_cost(model_b, 2.00);
```

`with_model_as(model, "provider/model")` attaches a registry key so pricing and
the capability matrix can resolve the model; `with_priced_model` attaches an
explicit `ModelPrice`.

## Budgets

A `RouterBudget` is shared by every slot. Calls whose projected spend would
cross the cap skip paid slots and roll over to free fallbacks; a
`BudgetExceeded` surfaces only when every candidate was skipped.

```rust
use langchainrust::core::router_llm::RouterBudget;

let budget = RouterBudget::with_cost_and_token_limits(5.0, 1_000_000);

let router = RouterLLM::new(RoutingStrategy::Fallback)
    .with_model(paid)
    .with_model(free_local)
    .with_budget(budget);
```

| Constructor | Limit |
|---|---|
| `RouterBudget::with_cost_limit(usd)` | Cumulative USD |
| `RouterBudget::with_token_limit(tokens)` | Cumulative tokens |
| `RouterBudget::with_cost_and_token_limits(usd, tokens)` | Both (returns `Arc`) |

Inspect with `spent_usd()`, `tokens()`, `is_tripped()`, `trips()`.

## Per-model rate limits

```rust
use std::time::Duration;
use langchainrust::core::router_llm::ModelRateLimit;

let limit = ModelRateLimit::per_minute(30)
    .with_max_concurrent(4)
    .with_max_queue(100)
    .with_wait_timeout(Duration::from_secs(2));

let router = RouterLLM::new(RoutingStrategy::Fallback)
    .with_model_as(paid, "openai/gpt-4o-mini")
    .with_last_rate_limit(limit);
```

When a slot is saturated, callers queue FIFO up to `max_queue`; a caller that
would wait longer than `wait_timeout` is rejected and the router tries the next
slot. `RateLimitReason` distinguishes full queue from timeout.

## Fallback and retry at the pipeline level

`RouterLLM` handles model-level failover. For arbitrary LCEL steps use
`RunnableExt::with_fallbacks`:

```rust
use langchainrust::core::RunnableExt;

let resilient = primary_chain.with_fallbacks(vec![backup_chain]);
```

For transient failures, use the runnable retry wrapper rather than hand-rolling
backoff:

```rust
use std::time::Duration;
use langchainrust::core::runnables::RetryConfig;
use langchainrust::core::RunnableExt;

let retry = RetryConfig::new(3)
    .with_initial_delay(Duration::from_secs(1))
    .with_max_delay(Duration::from_secs(30));

let resilient = chain.with_retry(retry)?;
```

`RetryConfig` also carries `backoff_multiplier` and `retry_on`
(`RetryOn::TransientErrors` by default). Non-idempotent POSTs are only retried
when the request was never dispatched (see the provider HTTP layer), so a retry
cannot duplicate a side effect that already reached the model.

## Combining with health checks

Wrap each remote provider in a [circuit breaker](./observability.md#circuit-breaking)
and put the router in front:

```text
request → RouterLLM → [breaker: openai] → OpenAIChat
                    → [breaker: anthropic] → AnthropicChat
                    → free local model
```

An open breaker counts as a failure, so the router moves on immediately instead
of waiting for a timeout.

## Errors

`RouterError`:

| Variant | Meaning |
|---|---|
| `Empty` | No models configured |
| `AllFailed { tried, last }` | Every candidate failed |
| `Model { model, source }` | One slot failed while propagating |
| `RateLimited { model, reason }` | Slot could not admit the call |
| `BudgetExceeded(...)` | Every candidate was skipped by the budget |
| `Internal(msg)` | Framework invariant violated |

## Pitfalls

- **Different models, different capabilities.** A fallback model without tool
  support will fail the same request; declare capabilities and use
  [capability negotiation](./capabilities.md) so the router can skip or degrade
  instead of erroring.
- **Fallback can change semantics.** A cheaper backup may answer differently;
  log the model that served each response.
- **Budget is projected, not exact.** The router estimates spend from known
  prices; unknown models price at zero. Register prices if the budget must be a
  hard gate.
- **Rate limits are per process.** Multi-instance deployments need an external
  limiter.
