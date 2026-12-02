# Tracing & Callbacks

LangChainRust provides a callback system for observability, tracing, and monitoring with handlers for console, file, LangSmith, and OpenTelemetry.

## Callback System

| Component | Description |
|-----------|-------------|
| `CallbackHandler` | Trait with lifecycle hooks (LLM, chain, tool, retriever) |
| `CallbackManager` | Manages multiple handlers, dispatches events |
| `RunTree` | Structured run tracking with parent-child relationships |
| `RunType` | `Llm`, `Chain`, `Tool`, `Retriever`, `Embedding`, `Prompt`, `Parser` |

## Callback Handlers

| Handler | Struct | Output |
|---------|--------|--------|
| Console | `StdOutHandler` | Prints to stdout |
| File | `FileCallbackHandler` | Writes to file (Plain/JSON/JSONLines) |
| LangSmith | `LangSmithHandler` | Sends to LangSmith platform |
| OpenTelemetry | `OtelHandler` | Emits OTel spans with GenAI SemConv |

## Setup

```rust
use langchainrust::{
    CallbackManager, StdOutHandler, FileCallbackHandler,
    LangSmithHandler, LogFormat,
};
use std::sync::Arc;

let manager = CallbackManager::new()
    .add_handler(Arc::new(StdOutHandler::new()))
    .add_handler(Arc::new(FileCallbackHandler::new("./traces.jsonl")?
        .with_format(LogFormat::JsonLines)))
    .add_handler(Arc::new(LangSmithHandler::from_env()?));
```

## LangSmith Configuration

Environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `LANGSMITH_API_KEY` | API key (starts with `ls_`) | Required |
| `LANGSMITH_TRACING` | Enable tracing | `true` |
| `LANGSMITH_PROJECT` | Project name | `default` |
| `LANGSMITH_ENDPOINT` | API endpoint | LangSmith official |
| `LANGSMITH_WORKSPACE_ID` | Workspace ID | For org accounts |

## OpenTelemetry (GenAI SemConv)

```rust
// Feature: opentelemetry
use langchainrust::OtelHandler;

let handler = OtelHandler::from_global("langchainrust");
// Sets GenAI Semantic Convention attributes:
// gen_ai.system, gen_ai.request.model, gen_ai.response.model,
// gen_ai.response.finish_reason, gen_ai.client.token.usage.*,
// gen_ai.request.max_tokens, gen_ai.request.temperature,
// gen_ai.operation.name, gen_ai.tool.name
```

## Tracing Subsystem

```rust
use langchainrust::{Tracer, SpanKind, SpanGuard, InMemoryTracingBackend};

let backend = Arc::new(InMemoryTracingBackend::new());
let tracer = Tracer::new(backend.clone());

let mut span = tracer.start("llm_call", SpanKind::Llm);
span.with_tokens(SpanTokenUsage { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 });
span.end(); // RAII: ends on drop if not called

// Inspect traces
let spans = backend.spans();
```

## RunTree

```rust
use langchainrust::{RunTree, RunType};

let run = RunTree::new("my_chain", RunType::Chain, serde_json::json!({"input": "hello"}))
    .with_tag("production")
    .with_project("my-project");

let child = run.create_child("llm_step", RunType::Llm, serde_json::json!({"prompt": "..."}));
```

## Batched export and disk park

`BatchExporter` batches completed trace events, retries with backoff, and parks
undeliverable batches on disk so a restart can replay them.

```rust
use std::sync::Arc;
use langchainrust::callbacks::{
    BatchExporter, EdgeBuffer, LangfuseConfig, LangfuseSink,
};

let sink = Arc::new(LangfuseSink::new(LangfuseConfig::new(
    "pk-lf-...",
    "sk-lf-...",
    "https://cloud.langfuse.com",   // mandatory; no silent managed-cloud default
)));

let buffer = Arc::new(EdgeBuffer::open("./langfuse-buffer", 10_000)?);
let exporter = BatchExporter::with_defaults(sink, buffer);

exporter.record(event);          // append to the pending batch
exporter.flush().await?;          // deliver what is pending
exporter.replay().await?;         // re-send parked batches, oldest first
```

- `BatchExporter::new(sink, buffer, batch_size, policy)` controls batch size and
  the retry policy; `with_flush_interval(...)` bounds how long a partial batch
  waits.
- `LangfuseConfig::from_env()` reads `LANGFUSE_PUBLIC_KEY` /
  `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL`; all three are required.
- `LangfuseSink` sends `trace-create` / `generation-create` events to the
  Ingestion API with HMAC-SHA256 signing.
- `LangSmithHandler` (`callbacks::LangSmithHandler::from_env()`) is the
  equivalent for LangSmith.

## MCP instrumentation

MCP clients can emit one OTel span per JSON-RPC call:

```rust
# #[cfg(feature = "opentelemetry")]
# {
use std::sync::Arc;
use langchainrust::mcp::instrument::McpInstrumentation;

let instrumentation = Arc::new(McpInstrumentation::from_global());
let client = client.with_instrumentation(instrumentation);
# }
```

`with_instrumentation` exists on the stateless, stdio, and Streamable HTTP
clients. Spans carry the MCP method/name and the same `trace_id` as the parent
run, so MCP calls join the agent trace instead of appearing as a separate tree.
