# Installation

## Cargo

```toml
[dependencies]
langchainrust = "0.35"
```

The default build enables `graph` (LangGraph + `ApprovalGate`) and the five
main paths. For a one-import start:

```rust
use langchainrust::prelude::*;
```

## Feature Flags

LangChainRust uses feature flags to keep the default build lean:

```toml
[dependencies.langchainrust]
version = "0.35"
features = ["qdrant-integration"]  # Optional features
```

### Available Features

| Feature | Description |
|---------|-------------|
| `graph` | LangGraph engine + `ApprovalGate` (default; disable with `--no-default-features`) |
| `graph-postgres` | Postgres-backed GraphRAG snapshot persistence |
| `mcp` | MCP client/server (opt-in since v0.31) |
| `a2a` | A2A protocol (implies `chains`) |
| `a2a-server` | A2A HTTP server (`A2AServer::serve_on`, pulls axum) |
| `guardrails` | Input/output guardrails |
| `chains` | `LLMChain` / `SequentialChain` / `RetrievalQA` |
| `full` | `mcp` + `a2a` + `guardrails` + `chains` + `observability` + `elasticsearch` + `weaviate` + `bedrock` |
| `qdrant-integration` | Qdrant vector store |
| `mongodb-persistence` | MongoDB document store |
| `redis-storage` | Redis document store |
| `sqlite-storage` | SQLite document store |
| `sqlite-operation-store` | SQLite `ToolOperationStore` for multi-process recovery on one host |
| `elasticsearch` | Elasticsearch / OpenSearch vector store |
| `weaviate` | Weaviate vector store |
| `pgvector-storage` | PGVector vector store |
| `local-embeddings` | ONNX Runtime local embeddings |
| `fastembed` | FastEmbed local embeddings (ONNX) |
| `local-candle` | Pure-Rust Candle BERT embeddings |
| `vectorstore-memory` | `VectorStoreRetrieverMemory` |
| `bedrock` | AWS Bedrock provider (SigV4 + Converse API) |
| `openai-server` | OpenAI-compatible HTTP server (`/v1/models`, `/v1/chat/completions`) |
| `checkpoint-sqlite` | Durable LangGraph SQLite checkpointer |
| `checkpoint-postgres` | Durable LangGraph Postgres checkpointer |
| `checkpoint-redis` | Durable LangGraph Redis checkpointer |
| `observability` | `JsonLinesSink` + metrics sink surface |
| `observability-mongodb` | MongoDB metrics sink |
| `ledger-sqlite` | `SqliteLedger` (bundled SQLite decision ledger) |
| `ledger-postgres` | `PostgresLedger` (Postgres decision ledger) |
| `opentelemetry` | OTel spans for chains/LLMs/tools/MCP |
| `otlp` | OTLP HTTP/JSON exporter (implies `opentelemetry`) |
| `browser-cdp` | CDP browser tool (`ws://`, no TLS stack) |
| `hallucination-spans` | Logprob-based answer confidence (`llm-token-visualizer`; rustc ≥ 1.88) |

## Individual Crates

You can also use individual crates directly:

```toml
[dependencies]
lc-core = "0.35"
lc-providers = "0.35"
lc-agents = "0.35"
```

## Environment Variables

Most providers require API keys set as environment variables:

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export MISTRAL_API_KEY=...
export COHERE_API_KEY=...
export DEEPSEEK_API_KEY=...
export QWEN_API_KEY=...
```

## See also

- [Full usage guide](https://github.com/atliliw/langchainrust/blob/main/docs/USAGE_EN.md)
- [Language Clients (Python / TypeScript)](sdks.md)
