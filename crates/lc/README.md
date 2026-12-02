# langchainrust

[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](https://github.com/atliliw/langchainrust#license)
[![Crates.io](https://img.shields.io/crates/v/langchainrust.svg)](https://crates.io/crates/langchainrust)
[![Documentation](https://docs.rs/langchainrust/badge.svg)](https://docs.rs/langchainrust)
[![CI](https://github.com/atliliw/langchainrust/actions/workflows/ci.yml/badge.svg)](https://github.com/atliliw/langchainrust/actions/workflows/ci.yml)
[![Crates.io Downloads](https://img.shields.io/crates/d/langchainrust.svg)](https://crates.io/crates/langchainrust)

A LangChain-inspired Rust framework for production LLM applications: agents,
RAG, memory, MCP, A2A, guardrails, evaluation, LangGraph workflows, and a
deployable HTTP runtime — all in pure Rust.

## Highlights (0.33)

- **Capability negotiation** — declare what a model supports; the request path
  checks tools / structured output / streaming / vision / cache / logprobs before
  any HTTP call and degrades only when you opted in.
- **JSON tool mode** — models without native tool calling get a prompt protocol
  (`{"tool":...}` / `{"final":...}`) with one repair round, selected
  automatically from the capability declaration.
- **`lc-runtime`** — stateful sessions, OpenAI-compatible chat (JSON + SSE with
  usage), constant-time Bearer auth, `/healthz` `/readyz` `/metrics`.
- **Answer confidence** — low-probability token spans from the answer's own
  logprobs (`hallucination-spans` feature), no second scoring call.
- **Five opt-in cache layers** — LLM result, provider prompt cache, semantic
  retrieval cache, agent response cache, embedding cache.

## Core features

| Area | What is included |
|---|---|
| **LLM** | 10 native providers (OpenAI, Ollama, Anthropic, Gemini, Azure, Cohere, DeepSeek, Qwen, Moonshot, Zhipu, Mistral, Bedrock) + OpenAI-compatible presets (Groq, OpenRouter, xAI, Together, Fireworks, HuggingFace, llama.cpp, Vertex, custom `base_url`); chat, streaming, tools, structured output, vision, thinking |
| **Agents** | `FunctionCallingAgent`, ReAct, Plan-Execute, Deep Research, Handoffs, Supervisor, GroupChat, Reflexion, Tree-of-Thoughts, LATS, Swarm, Self-Discover, ReWOO, Subagent; approvals, budgets, hooks, compaction, durable resume |
| **LangGraph** | `StateGraph`, subgraphs, `Send` map-reduce, four streaming modes, in-node interrupt/resume, time travel/fork, Mermaid/Graphviz, remote graphs, SQLite/Postgres/Redis checkpointers |
| **RAG** | Loaders (text/JSON/Markdown/PDF/CSV/HTML/DOCX/XLSX/PPTX/EPUB/EML/MBOX/SQL/Git/S3/GCS/Notion/Confluence), splitters, BM25, hybrid RRF/weighted, MMR, HyDE, Multi-Query, Self-Query, rerankers (Cohere/Jina/ColBERT), RAPTOR, GraphRAG, contextual retrieval, compression, context editing/injection, late chunking, answer confidence |
| **MCP** | stdio / Streamable HTTP / stateless clients; server with tools, resources, prompts, completion, tasks, skills, subscriptions, logging, sampling, elicitation; OAuth 2.1, tenancy, gateway, namespaces, timeouts, health/circuit breaker |
| **A2A** | Agent Card + negotiation + signing, server/client, SSE/WebSocket, push, discovery registry, federation gateway, skill routing, trust registry, rate limiting, resilient client |
| **Quality** | Guardrails (PII, spotlighting, Rule of Two, retrieval rail, audit, disclosure), evaluation (RAGAS, faithfulness, pairwise, verifiers, judge reliability), OTel/OTLP/LangSmith/Langfuse, metrics sinks, cost tracking |
| **Serving** | `lc-runtime` (sessions, auth, metrics), OpenAI-compatible router, CLI (`lc init/run/serve/eval`) |
| **Tooling** | 20+ built-in tools, connectors (S3/GCS/Git/Notion/Confluence/Email/Slack/Discord), browser automation (CDP), computer use, code sandboxes (local/WASM), testing harness (`lc-testkit`) |

## Capability negotiation

```rust
use langchainrust::{
    CapabilityPolicy, ModelCapabilities, OpenAIConfig, ToolsFallback,
};

let config = OpenAIConfig::from_env_result()?
    .with_model("local-model")
    .with_capabilities(ModelCapabilities {
        tools: false,
        streaming: true,
        ..ModelCapabilities::default()
    })
    .with_capability_policy(CapabilityPolicy {
        tools: ToolsFallback::JsonMode,
        ..CapabilityPolicy::default()
    });
```

Defaults are fail-fast. Explicit fallbacks: tools → JSON prompt, structured
output → prompt + parse, streaming → non-streaming, vision → drop images.
Optional features (cache/logprobs/reasoning/audio) are disabled and recorded,
never fatal. `ModelRegistry::check` resolves exact entry → provider default →
undeclared, and never assumes an unknown model supports everything.

## Installation

```toml
[dependencies]
langchainrust = "0.33"
tokio = { version = "1.0", features = ["full"] }
```

The default build enables `graph` (LangGraph + `ApprovalGate`); the five main
paths (agents, RAG, sessions, evaluation, tools) are always available.

| Feature | Enables |
|---|---|
| `graph` *(default)* | LangGraph engine + `ApprovalGate` |
| `graph-postgres` | Postgres-backed GraphRAG snapshots |
| `mcp` | MCP client/server |
| `a2a` | A2A protocol (implies `chains`) |
| `a2a-server` | A2A HTTP server (pulls axum) |
| `guardrails` | Input/output guardrails |
| `chains` | Legacy chains + document chains |
| `full` | `mcp` + `a2a` + `guardrails` + `chains` + `observability` + `elasticsearch` + `weaviate` + `bedrock` |
| `openai-server` | OpenAI-compatible axum router |
| `opentelemetry` / `otlp` | OTel spans / OTLP export |
| `observability` / `observability-mongodb` | Metrics sinks (JSONL / MongoDB) |
| `ledger-sqlite` / `ledger-postgres` | Decision-ledger backends (SQLite / Postgres) |
| `qdrant-integration` / `mongodb-persistence` / `redis-storage` / `sqlite-storage` / `pgvector-storage` / `elasticsearch` / `weaviate` | Vector stores and persistence |
| `checkpoint-sqlite` / `checkpoint-postgres` / `checkpoint-redis` | Durable LangGraph checkpoints |
| `local-embeddings` / `fastembed` / `local-candle` | Local embedding backends |
| `browser-cdp` | CDP browser automation |
| `vectorstore-memory` | `VectorStoreRetrieverMemory` |
| `hallucination-spans` | Logprob-based answer confidence (rustc ≥ 1.88) |

```toml
# Example: a production server with guardrails and OTLP export
langchainrust = { version = "0.33", features = ["openai-server", "guardrails", "otlp"] }
```

### MSRV

- Default features: **Rust 1.85+**.
- `local-embeddings`, `fastembed`, `local-candle`, and `hallucination-spans`
  pull crates that require **Rust 1.88+**; Cargo cannot declare an MSRV per
  feature, so this is documented rather than enforced.

## Quick start

```rust
use langchainrust::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let executor = AgentBuilder::new()
        .llm(OpenAIChat::new(OpenAIConfig::from_env_result()?))
        .system("You are a concise assistant.")
        .tool(Calculator::new())
        .max_iterations(5)
        .build_executor()?;

    println!("{}", executor.invoke("What is 25 * 37?".to_string()).await?);
    Ok(())
}
```

## Production runtime

```bash
cargo run -p lc-runtime
LC_RUNTIME_BIND=0.0.0.0:8080 LC_RUNTIME_API_KEYS=secret cargo run -p lc-runtime
```

Endpoints: `POST /v1/chat/completions` (JSON + SSE with usage),
`GET /v1/models`, `/healthz`, `/readyz`, `/metrics`. Sessions are keyed by
`session_id`; history is trimmed to whole turns and bounded by session count.
Unsupported OpenAI request fields return `400` instead of being silently
dropped. See the [`lc-runtime` README](../lc-runtime/README.md) for scope.

## Examples

77 runnable examples live in `crates/lc/examples/` (plus provider examples in
`crates/lc-providers/examples/`). A few entry points:

```bash
cargo run -p langchainrust --example quickstart_agent
cargo run -p langchainrust --example rag_bm25_search        # no API key
cargo run -p langchainrust --example langgraph_basic_graph  # no API key
cargo run -p lc-providers  --example capability_negotiation
```

## Documentation

| Docs | Content |
|---|---|
| [Book](https://atliliw.github.io/langchainrust/) | Quick start, agents, RAG, runtime, security, testing |
| [Usage guide](https://github.com/atliliw/langchainrust/blob/main/docs/USAGE_EN.md) | Detailed usage for every module |
| [API docs](https://docs.rs/langchainrust) | Rust API reference |
| [Changelog](https://github.com/atliliw/langchainrust/blob/main/CHANGELOG.md) | Releases and breaking changes |

## Testing

```bash
cargo test
```

Offline tests use `lc-testkit` record/replay; live provider tests are
`#[ignore]`d and opt-in.

## Contributing

Contributions welcome! See [CONTRIBUTING.md](https://github.com/atliliw/langchainrust/blob/main/CONTRIBUTING.md).

## License

MIT or Apache-2.0, at your option.
