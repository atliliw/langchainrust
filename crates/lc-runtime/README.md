# lc-runtime

A deployable HTTP runtime for langchainrust: stateful sessions,
OpenAI-compatible chat (JSON + SSE), constant-time Bearer auth, and Prometheus
metrics.

`lc-runtime` is separate from `lc-cli serve` by design — the CLI is a local demo;
the runtime owns configuration, sessions, and operational endpoints.

> **Status: batch 1.** Chat, sessions, auth, health, and metrics are
> implemented. Embeddings, `/v1/responses`, quotas, tenancy, rate limiting,
> TLS, and deployment manifests are later batches.

## Run

```bash
cargo run -p lc-runtime

# or, configured:
LC_RUNTIME_BIND=0.0.0.0:8080 \
LC_RUNTIME_API_KEYS=secret-a,secret-b \
cargo run -p lc-runtime
```

The backend is built from the same provider environment variables as the rest of
the framework (`LLMClient::from_env`). A deterministic mock server is available
for local checks:

```bash
cargo run -p lc-runtime --example mock_server
curl -s localhost:8099/healthz
```

## Configuration

Environment overrides a TOML file selected by `LC_RUNTIME_CONFIG`.

```toml
[server]
bind = "0.0.0.0:8080"
request_timeout_secs = 120

[auth]
api_keys = ["secret-a", "secret-b"]

[sessions]
max_messages = 200

[model]
name = "agent-default"
```

| Variable | Purpose |
|---|---|
| `LC_RUNTIME_CONFIG` | Path to the TOML file |
| `LC_RUNTIME_BIND` | Bind address |
| `LC_RUNTIME_API_KEYS` | Comma-separated Bearer tokens |
| `LC_RUNTIME_MODEL` | Model id advertised by `/v1/models` |
| `LC_RUNTIME_MAX_MESSAGES` | Session history cap (rounded down to even) |
| `LC_RUNTIME_REQUEST_TIMEOUT_SECS` | Per-request timeout |

Defaults are loopback-only and unauthenticated. Set `api_keys` before exposing
the service.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | JSON and SSE; final stream chunk carries `usage` |
| `GET /v1/models` | Single configured model |
| `GET /healthz` | Process liveness |
| `GET /readyz` | Readiness |
| `GET /metrics` | Prometheus text format |

`/v1/*` requires `Authorization: Bearer <key>` when keys are configured.
Comparisons use `lc-core::crypto::constant_time_eq` and fold every configured
key. Probe endpoints stay unauthenticated.

## Sessions

Send `session_id` (or `conversation_id`) in the request body:

```json
{
  "session_id": "conversation-42",
  "messages": [{"role": "user", "content": "and then?"}]
}
```

With a session id, the server ignores the earlier request messages and uses the
stored history plus the last user message. The turn is persisted after a
successful completion (streaming included). History is trimmed to
`max_messages` (even), and the store keeps at most `max_sessions` sessions.

## Request fields

Accepted: `messages`, `stream`, `session_id` / `conversation_id`, `model`.
Other OpenAI fields (`tools`, `tool_choice`, `response_format`, `logprobs`, `n`,
`temperature`, `max_tokens`, `top_p`, `stop`, `user`) return `400` instead of
being silently dropped.

## Library use

```rust
use std::sync::Arc;
use lc_runtime::{run, MemorySessionStore, ModelBackend, RuntimeConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = RuntimeConfig::load()?;
    let client = lc_providers::LLMClient::from_env()?;
    let backend = Arc::new(ModelBackend::new(client.into_inner()));
    let sessions = Arc::new(MemorySessionStore::new(config.max_messages));
    run(backend, config, sessions).await
}
```

`ChatBackend` is the extension point: implement it (or use
`lc_agents::ChatBackend`) to serve a chain or agent executor behind the same
wire contract.

## Documentation

The full guide, configuration reference, and boundaries live in
[`book/src/runtime.md`](../../book/src/runtime.md).
