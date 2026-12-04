# CLI (`lc`)

`langchainrust-cli` installs a single binary named `lc`. It covers the five
things you normally do around a project: scaffold, run, serve, evaluate, and
inspect.

```bash
cargo install langchainrust-cli
lc --help
```

## Commands

| Command | Purpose |
|---|---|
| `lc init <path>` | Scaffold a new project (`chat` / `agent` / `rag`) |
| `lc run [args...]` | Run the current project (`cargo run` passthrough) |
| `lc serve` | Serve an OpenAI-compatible endpoint |
| `lc eval` | Score a JSONL dataset and write a JSON report |
| `lc ledger` | Print the decision ledger recorded for one run |

## `lc init`

```bash
lc init my-agent
lc init my-rag --template rag
lc init my-chat --template chat --provider openai
```

- The target directory must be empty or non-existent.
- Templates: `chat` (direct model call), `agent` (function-calling agent with
  `Calculator`), `rag` (BM25 retrieval + `RAGPipeline`).
- The only supported provider is `openai`; invalid template and provider values are rejected before creating the target directory.
- The generated `.env.example` is pre-filled with the provider's API-key
  variable.

## `lc run`

```bash
lc run                 # runs the nearest Cargo.toml
lc run -- --verbose    # arguments after `--` are forwarded
```

## `lc serve`

Starts an OpenAI-compatible HTTP surface backed by a model, an agent, or a
chain.

```bash
lc serve --port 8080 --model gpt-4o-mini
lc serve --backend agent --auth secret-token
lc serve --backend chain --mcp-port 8090 --a2a-port 8091
```

| Flag | Meaning |
|---|---|
| `--port` | Bind port (the demo binds `127.0.0.1`) |
| `--model` | Model id advertised by `/v1/models` |
| `--backend` | `model` (default) / `agent` / `chain` |
| `--auth` | Optional Bearer token required on every request |
| `--mcp-port` | Optional sidecar MCP stateless HTTP server (`Calculator`) |
| `--a2a-port` | Optional sidecar A2A agent server (`LLMChain` skill) |

Endpoints:

- `GET /v1/models`
- `POST /v1/chat/completions` (JSON and SSE)

Unsupported OpenAI fields (`tools`, `tool_choice`, `response_format`,
`temperature`, `max_tokens`) are rejected with `400` instead of being silently
dropped.

The Agent backend uses the message history supplied with each request, including tool calls and their results. Clients must send the conversation history again on subsequent requests; the backend does not retain it between requests.

With Agent streaming, public model text is emitted incrementally; tool events and separate thinking fields are not sent. A model can emit public text before requesting a tool, and such text is also streamed. If a stream fails, the endpoint emits an error event without a `[DONE]` marker. JSON tool mode buffers its protocol response.

> `lc serve` is a development surface. [`lc-runtime`](./runtime.md) adds
> in-memory sessions, authentication and metrics; it does not yet provide
> tenant quotas, rate limiting or deployment manifests.

## `lc eval`

```bash
lc eval --dataset eval.jsonl --output report.json --scorer exact
lc eval --dataset eval.jsonl --output report.json --scorer distance
```

Each line of the dataset is one JSON object:

```json
{"input": "What is Rust?", "expected": "A systems language"}
{"input": "2+2", "expected": "4", "actual": "4"}
```

- When `actual` is present it is scored directly; otherwise the CLI asks the
  configured model for a prediction first.
- `exact` uses `ExactMatch`; `distance` uses `StringDistance`.
- The report contains `total`, `passed`, `scorer`, and one row per example with
  the computed `score`.

If every record has an `actual` value, evaluation runs offline without model credentials. When a record lacks `actual`, the CLI initializes an OpenAI model and reuses it for subsequent missing predictions.

For programmatic evaluation (RAGAS, faithfulness, pairwise judges, verifier),
see [Evaluation](./evaluation.md).

## `lc ledger`

Inspects the decision chain recorded by an orchestrator or graph for one run.

```bash
lc ledger show run-123
lc ledger show run-123 --dir ./runs

lc ledger explain run-123
```

`show` prints the raw event list (`seq`, orchestrator, kind, `from → to`,
reason, error):

```
run run-123
[   1] Supervisor     route   Supervisor -> Researcher  (needs facts)
[   2] Supervisor     stage   Researcher -> -
[   3] Supervisor     route   Supervisor -> Writer      (facts are enough)
[   4] Supervisor     finish  - -> -
```

`explain` prints the same chain as plain-language sentences and a final
“ended with / without recorded errors” line.

- Files are one JSON line per event under `<dir>/<run_id>.jsonl` (default
  `./runs`).
- Both commands only read the ledger; they never re-run the agent or the model.
- See [Agents → Decision Ledger](./agents.md#decision-ledger) for how to attach a
  ledger, and the `ledger-sqlite` / `ledger-postgres` features for database
  backends.
