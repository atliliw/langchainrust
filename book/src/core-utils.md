# Core HTTP & Shared Utilities

Three low-level pieces are worth knowing even if you never call a provider
directly: the bounded HTTP client every provider uses, the structured-judge
helper, and the tolerant JSON parser.

## `HttpClient`

All provider, embedding and vector-store HTTP goes through one client with
built-in bounds: total timeout, bounded response body, structured errors, and
retry classification that refuses to duplicate a non-idempotent request.

```rust
use std::time::Duration;
use langchainrust::core::http::{HttpClient, RequestOptions, RetryPolicy};

let client = HttpClient::api()
    .timeouts(Duration::from_secs(5), Duration::from_secs(60))
    .retry(RetryPolicy::default())
    .build()?;

let response = client
    .post_json_with(
        "https://api.example/v1/chat",
        &body,
        RequestOptions::new().bearer("api-key"),
    )
    .await?
    .error_for_status()?;

let text = response.body;   // already size-bounded
```

### Profiles

| Constructor | Use |
|---|---|
| `HttpClient::api()` | Buffered JSON calls: bounded total time and body |
| `HttpClient::sse()` | Streaming: longer establishment budget, body never buffered |
| `HttpClient::builder(Profile::Api/Sse)` | Explicit profile |

### Bounds and retries

- `BoundedResponse { status, headers, body: String }` — UTF-8, size-capped.
- `BoundedBytesResponse { status, headers, body: Vec<u8> }` — binary payloads
  (audio/images) that must not be corrupted by UTF-8 decoding.
- `RetryPolicy { max_attempts, base_delay, max_delay, transport }`; defaults to
  3 attempts with exponential backoff.
- `TransportRetryMode::PreDispatchOnly` is the default for POST: a request that
  already reached the server cannot be retried into a duplicate side effect.
  Use `AllTransportErrors` only for idempotent calls.
- `RetryPolicy::none()` disables retries.

### Errors

```rust
pub enum HttpError {
    Build(String),
    InvalidUrl { url: String, reason: String },
    Transport(String),
    Timeout(Duration),
    Cancelled,
    BodyTooLarge { limit: usize },
    Status { status: u16, body: String },   // legacy shape
    Api(ApiError),                          // current shape
}
```

`ApiError` carries `status`, a truncated `body`, `retry_after`, and
`request_id` (`x-request-id` and common variants). Helpers:
`status_code()`, `is_retryable()`, `retry_after()`.

### Per-request options

`RequestOptions` can add a bearer token, a header, or override the retry
classification for one call. It never changes client-wide timeouts.

## `structured_call`

Asking a model for a structured verdict (a guardrail decision, an evaluator
score, a self-query filter) should not be a special case in every module.
`structured_call` binds one tool and guarantees **at most one LLM round trip**:

```rust
use langchainrust::core::judge::structured_call;
use langchainrust::core::tools::ToolDefinition;
use langchainrust::Message;

let tool = ToolDefinition::new("verdict", "Return a verdict")
    .with_parameters(serde_json::json!({
        "type": "object",
        "properties": { "pass": { "type": "boolean" } },
        "required": ["pass"]
    }));

let verdict: Verdict = structured_call(
    &judge_model,
    tool,
    vec![Message::human("Is this answer grounded?")],
    |text| parse_text_verdict(text),   // fallback for models without tool binding
).await?;
```

- Tool-capable model → parses `tool_calls` arguments.
- Model without tools or returning text → your `text_fallback`.
- Bound tool but unparseable arguments → `StructuredJudgeError::Parse`; it never
  silently returns a default verdict.
- `structured_call_with_usage` also returns the judge's `TokenUsage`, so
  evaluation reports can account for judge cost.

## `parse_llm_json`

```rust
use langchainrust::core::json_parse::{parse_llm_json, parse_llm_json_with_retry};

let person: Person = parse_llm_json(&reply)?;
```

Strips fences, extracts the outermost object/array, removes trailing commas, and
fixes common quote mistakes. The error is `LlmJsonParseError`, not a raw serde
error, so callers can distinguish "model produced invalid JSON" from "schema
mismatch". For custom repair ordering, see
[Structured Output](./structured-output.md#repairing-malformed-json).

## Related utilities

| Module | Purpose |
|---|---|
| `core::token_counter` | `TiktokenCounter`, `CharRatioCounter`, `TokenTrackingLLM` |
| `core::math::cosine_similarity` | Vector similarity, provider-independent normalization |
| `core::crypto::constant_time_eq` | Secret comparison |
| `core::sensitive::SensitiveString` | Debug-redacted secrets |
| `core::ssrf::guarded_*` | SSRF-guarded outbound fetch |

These are covered in [Observability](./observability.md) and
[Security](./security.md).
