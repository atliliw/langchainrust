# Production Runtime

`lc-runtime` is the deployable HTTP surface for langchainrust. It is separate
from the `lc-cli serve` demo: the runtime owns sessions, authentication,
metrics, and graceful shutdown, and never binds a hard-coded address.

> v0.33.0 batch 1 covers chat, sessions, auth, health, and metrics.
> Embeddings, responses, quotas, and deployment manifests arrive in later
> batches.

## Run

```bash
cargo run -p lc-runtime
# or
LC_RUNTIME_BIND=0.0.0.0:8080 LC_RUNTIME_API_KEYS=secret cargo run -p lc-runtime
```

The backend is built from the same provider environment variables as the rest
of the framework (`LLMClient::from_env`). A deterministic mock server is
available for local checks:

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

| Environment variable | Purpose |
|---|---|
| `LC_RUNTIME_BIND` | Bind address |
| `LC_RUNTIME_API_KEYS` | Comma-separated Bearer tokens |
| `LC_RUNTIME_MODEL` | Model id advertised by `/v1/models` |
| `LC_RUNTIME_MAX_MESSAGES` | Session history cap |
| `LC_RUNTIME_REQUEST_TIMEOUT_SECS` | Per-request timeout |

Defaults are loopback-only and unauthenticated; set `api_keys` before exposing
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
Comparisons use `lc-core::crypto::constant_time_eq`. Probe endpoints stay
unauthenticated.

## Sessions

Send `session_id` (or `conversation_id`) in the request body:

```json
{
  "session_id": "conversation-42",
  "messages": [{"role": "user", "content": "and then?"}]
}
```

With a session id, the server ignores the earlier request messages and uses the
stored history plus the **last** user message. Both the user and assistant
messages are persisted after a successful completion (streaming included), and
history is trimmed to `max_messages`.

Session ids are limited to ASCII letters, digits, `-`, `_`, and 128 characters.
Batch 1 stores sessions in memory only; the store is behind a trait so a
file/Postgres backend can be added without changing the HTTP layer.

## Metrics

`/metrics` exposes counters for requests, streaming requests, errors, prompt
and completion tokens, plus the active session gauge.

## Boundaries

- In-memory sessions only (batch 1).
- `messages[].content` must be a string; multimodal parts are rejected.
- The streaming request timeout covers stream creation, not the full stream.
- No tenancy, quotas, rate limiting, Docker/Helm, or embeddings yet.
