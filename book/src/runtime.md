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
max_sessions = 1024
scope_by_key = true

[model]
name = "agent-default"
```

| Environment variable | Purpose |
|---|---|
| `LC_RUNTIME_BIND` | Bind address |
| `LC_RUNTIME_API_KEYS` | Comma-separated Bearer tokens |
| `LC_RUNTIME_MODEL` | Model id advertised by `/v1/models` |
| `LC_RUNTIME_MAX_MESSAGES` | Session history cap |
| `LC_RUNTIME_MAX_SESSIONS` | Session count cap (oldest evicted first) |
| `LC_RUNTIME_SESSION_SCOPE_BY_KEY` | Scope session ids by the authenticated key (`true` / `false`; default `false`) |
| `LC_RUNTIME_REQUEST_TIMEOUT_SECS` | Per-request timeout |

Defaults are loopback-only and unauthenticated. Binding a non-loopback address
with an empty `api_keys` list is rejected at startup, so the service cannot be
exposed publicly without authentication by accident.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | JSON and SSE; a usage chunk is emitted when the backend reports usage |
| `GET /v1/models` | Single configured model |
| `GET /healthz` | Process liveness |
| `GET /readyz` | Backend readiness (503 when the backend reports not ready) |
| `GET /metrics` | Prometheus text format |
| `POST /v1/runs` | Enqueue a durable run (when a `RunService` is attached) |
| `GET /v1/runs/{id}` | Queue state, run status and output |
| `GET /v1/runs/{id}/events` | Recorded event stream |

`/v1/*` requires `Authorization: Bearer <key>` when keys are configured.
Comparisons use `lc-core::crypto::constant_time_eq`. Probe endpoints stay
unauthenticated.

## Durable runs

Attach a `RunService` when the runtime must accept long-running tasks instead
of one synchronous chat call:

```rust
use std::sync::Arc;
use lc_agents::durable::{FileRunJournal, InProcessScheduler};
use lc_runtime::{BackendRunner, RunService, RuntimeState};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let scheduler = Arc::new(InProcessScheduler::new());
let runner = Arc::new(BackendRunner::new(backend.clone()));
let service = Arc::new(RunService::new(journal, scheduler, runner));
let worker = Arc::clone(&service).spawn_worker();

let state = RuntimeState::new(backend, config, sessions).with_runs(service);
```

`POST /v1/runs` enqueues `{"input": "..."}` and returns `202` with a run id.
The worker claims from the scheduler, records `RunStarted` / `RunFinished` (or
`RunFailed`) in the journal, and marks the queue entry completed. Swap
`InProcessScheduler` for `SqliteRunScheduler` (feature `sqlite-store`) and
`FileRunJournal` for `SqliteRunJournal` to share the queue and journal across
local processes.

`RunRunner` is the extension point: implement it to execute an
`AgentExecutor` (with the run id as its durable run id) instead of a bare
`ChatBackend`. For an agent-backed run, use `AgentExecutorRunner`:

```rust
use std::sync::Arc;
use lc_agents::durable::FileRunJournal;
use lc_runtime::{AgentExecutorRunner, RunService};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let runner = Arc::new(AgentExecutorRunner::new(
    journal.clone(),
    Arc::new(|run_id: &str| {
        Ok(Arc::new(
            AgentExecutor::new(agent.clone(), tools.clone())
                .with_durable_journal(Arc::clone(&journal))
                .with_durable_run_id(run_id),
        ))
    }),
));
let service = Arc::new(RunService::try_new(journal, scheduler, runner)?);
```

The factory must return a fresh executor that uses the **same journal and run
id**; the runner validates both and attaches the scheduler's fencing generation
before the agent starts. `RunService::try_new` also rejects a runner whose
journal store id differs from the service's journal.

`/v1/runs` is opt-in: `RuntimeState::new` starts with no run service. Attach one
with `.with_runs(service)` and start a worker with `spawn_worker()`. Submitting,
cancelling and resuming follow these rules:

- `submit_with_id` rejects an id that is already queued, leased or terminal.
- `cancel` returns `NotFound` when neither the journal nor the queue knows the
  id; it persists `RunCancelled` even before `RunStarted`.
- `resume` only accepts a paused queue entry, writes `RunResumed` while the
  queue is still paused, then flips the queue; a worker can only claim after
  the marker exists. If the queue update fails after the marker is durable, the
  call returns `RunError::ResumePending`; `recover_unfinished` enqueues the run
  on the next worker start.
- Caller-supplied run ids use the same `[A-Za-z0-9_-]+` contract as checkpoint
  recovery, so an id such as `order-42` survives a crash and resume.

Each claim records the scheduler's granted expiry in the journal
(`RunRequest::expires_at_ms`) and the worker heartbeat renews it with the
expiry returned by the scheduler. Writes are rejected once the claim expires or
a newer claim exists. `RunClaimed` renewals do not change lifecycle status, so a paused run stays
paused across heartbeats and is not re-enqueued on restart. A worker that
claims an expired lease for a paused run uses the same status derivation and
re-pauses the queue instead of executing it. The queue is only marked paused
after the journal contains the matching `RunPaused` event; a failed pause write
leaves the queue leased and returns an error. Integrity markers are written
atomically with the event they describe (`append_fenced_pair`), so a stale
worker cannot leave a redaction marker for the next owner. A plain runner's
`RunStarted` is fenced, and the lease is renewed immediately before the runner
is invoked.

A terminal append rejected by the fence is only treated as "already finished"
after reloading the journal and finding the matching terminal event; otherwise
the queue entry is not completed. If a crash happens between `RunClaimed` and
`RunStarted`, recovery takes the original input from the persisted queue and
writes the start event on the next attempt.

SSE streams deliver the first event (`seq = 0`) when no cursor is supplied, and
close when the run reaches a terminal status even if annotations were appended
after it.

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
The in-memory store keeps at most `max_sessions` sessions (default `1024`,
oldest evicted first) and `max_messages` messages per session. `max_messages` is
rounded **down to an even number**, so trimming always removes whole turns and a
history never starts with an assistant message.

When multiple API keys are configured, enable `scope_by_key` (or set
`LC_RUNTIME_SESSION_SCOPE_BY_KEY=true`) to isolate identical session ids by
authenticated key. The default is `false`; authentication alone does not
enable this isolation. It is session scoping, not a quota or tenant management
system.

Batch 1 stores sessions in memory only; the store is behind a trait so a
file/shared backend can be added without changing the HTTP layer.

## Unsupported request fields

The runtime accepts `messages`, `stream`, `session_id` / `conversation_id`, and
`model`. Other OpenAI fields (`tools`, `tool_choice`, `response_format`,
`logprobs`, `n`, `temperature`, `max_tokens`, `top_p`, `stop`, `user`) are
**rejected with `400`** rather than silently dropped — a client that sends
`tools` must not receive a tool-less 200.

## Metrics

`/metrics` exposes:

| Metric | Type |
|---|---|
| `lc_requests_total` | counter |
| `lc_chat_requests_total` | counter |
| `lc_stream_requests_total` | counter |
| `lc_errors_total` | counter |
| `lc_tokens_total{direction="prompt"\|"completion"}` | counter |
| `lc_active_sessions` | gauge |

## Boundaries

- In-memory sessions only (batch 1); session state is lost on restart.
- `messages[].content` must be a string; multimodal parts are rejected.
- The timeout covers stream creation and each subsequent idle interval; it is
  not a deadline for the entire stream.
- `/readyz` calls `ChatBackend::ready()` and returns 503 when it fails; it does
  not probe downstream provider reachability.
- No tenancy, quotas, rate limiting, TLS, Docker/Helm, embeddings, or responses
  yet; those are later batches.
- The binary serves a bare `BaseChatModel`. Chains/agents can be served by
  constructing `ModelBackend` with an adapter, but the default binary does not
  wire an agent executor.
