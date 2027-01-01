# Usage Guide

This document provides detailed usage instructions. For a quick overview, see [README.md](../README.md).

[0.38.0 Managed tasks and adaptive execution](#managed-038)

For 0.37.0 usage and migration notes, see [10.8 Long-running takeover, verifiable delivery & interaction](#long-running-037).

For 0.36.0's evaluation / feedback / experience loop and the checkpoint
workspace requirement, see the
[0.36.0 upgrade guide](../book/src/migration/v0.35-to-v0.36.md).
For 0.35.0 SQLite operation storage and A2A v1 interop, see the
[0.35.0 upgrade guide](../book/src/migration/v0.34-to-v0.35.md).

---

**Architecture & Code Map** — major crates mapped to chapters of this manual;
the root `Cargo.toml` is the complete workspace membership list.

| Crate | Responsibility | Manual chapter |
|-------|------------|----------|
| `lc` | Facade: unified re-export, one `use` covers all capabilities | this manual |
| `lc-core` | Core abstractions: LLM / structured output / LLM cache / token counting & cost / Router | [Chapter 2](#chapter-2--language-models--prompts) · [Chapter 6](#chapter-6--retrieval--knowledge) |
| `lc-providers` | 11+ model providers: OpenAI / Groq / Ollama / DeepSeek / Qwen / Anthropic / Gemini… | [LLM](#21-llm) |
| `lc-prompts` | Prompt templates / FewShot / PromptRegistry | [Prompts](#23-prompts) |
| `lc-schema` | Shared data models: Message / ImageContent etc. | [Chapter 2](#chapter-2--language-models--prompts) |
| `lc-shared` | Cross-crate shared types: ToolCall / Document / TextSplitter | [Chapter 2](#chapter-2--language-models--prompts) · [Chapter 5](#chapter-5--agents--tools) · [Chapter 6](#chapter-6--retrieval--knowledge) |
| `lc-memory` | Conversation memory: Buffer / TwoTier / MongoPersistent / ContextWindow | [Memory](#31-memory) |
| `lc-sessions` | Session lifecycle / event sourcing / fork | [Sessions](#32-sessions) |
| `lc-chains` | LCEL / Chains / Document Chains | [LCEL (LangChain Expression Language)](#41-lcel-langchain-expression-language--v090) |
| `lc-langgraph` | State-graph orchestration: Reducer / subgraph / Checkpointer / interrupt | [LangGraph](#44-langgraph) |
| `lc-agents` | Agent core: React / FunctionCalling / Handoffs / Plan-Execute / compaction | [Agents](#51-agents) |
| `lc-tools` | Built-in + extended tools: HTTP / File / SQL / ComputerUse | [Tools](#55-tools) |
| `lc-tools-derive` | The `#[tool]` procedural macro | [Tools](#55-tools) |
| `lc-rag` | RAG pipeline / Retriever / BM25 / hybrid retrieval / document loaders / semantic cache | [RAG](#63-rag) |
| `lc-embeddings` | Embeddings: OpenAI / Qwen / Local / Candle / TokenLevel | [Embeddings](#62-embeddings) |
| `lc-vector-stores` | Vector stores: Chroma / PGVector / Pinecone / Qdrant / File / Redis / SQLite / Mongo | [RAG](#63-rag) · [Chapter 9](#chapter-9--data-persistence) |
| `lc-mcp` | MCP client / server (Stateless / Stdio / Streamable) | [MCP](#71-mcp) |
| `lc-a2a` | A2A agent interop protocol | [A2A Agent Protocol](#72-a2a-agent-protocol--v041) |
| `lc-guardrails` | Guardrails: Guardable / PII / Schema / streaming / audit | [Guardrails](#81-guardrails) |
| `lc-callbacks` | Callbacks / OTel processing | [Callbacks](#82-callbacks) |
| `lc-observability` | Observability export: JsonLines / Mongo / OTel sinks | [Callbacks](#82-callbacks) |
| `lc-evaluation` | Evaluation: 10 evaluators / EvalRunner / Judge | [Evaluation](#84-evaluation) |
| `lc-testkit` | Testing utilities | [Testing](#85-testing) |

---

## Table of Contents

- **Chapter 1 · Quickstart**
  - [1.1 Installation & environment](#11-installation--environment)
  - [1.2 First chat](#12-first-chat)
  - [1.3 Prompt templates](#13-prompt-templates)
  - [1.4 Compose a chain with LCEL](#14-compose-a-chain-with-lcel)
  - [1.5 Add memory: make it remember you](#15-add-memory-make-it-remember-you)
  - [1.6 Hook up retrieval: RAG](#16-hook-up-retrieval-rag)
  - [1.7 Give it tools: make it an agent](#17-give-it-tools-make-it-an-agent)
  - [1.8 Next steps](#18-next-steps)
- **Chapter 2 · Language Models & Prompts**
  - [2.1 LLM](#21-llm)
    - Multi-Provider Support
    - Unified Client & Auto-Discovery
    - OpenAI Chat
    - Streaming
    - Function Calling
    - Ollama (Local LLM)
    - Google Gemini
    - Multimodal Vision
    - Message Structure
    - MultimodalModel
    - OpenAI Assistants API
  - [2.2 with_structured_output](#22-with_structured_output--v041)
    - Native JSON Schema Engine Constraints
  - [2.3 Prompts](#23-prompts)
    - FewShotPrompt + ExampleSelectors
    - Versioned Prompt Registry (PromptRegistry)
  - [2.4 Output Parsers](#24-output-parsers)
  - [2.5 LLM Cache](#25-llm-cache)
  - [2.6 RouterLLM (Model Routing + Fallback)](#26-routerllm-model-routing--fallback)
- **Chapter 3 · Memory & Sessions**
  - [3.1 Memory](#31-memory)
    - VectorStoreRetrieverMemory
    - MongoPersistentMemory
    - ContextWindow (Long Context Management)
    - Two-Tier Semantic Memory (TwoTierMemory)
  - [3.2 Sessions](#32-sessions)
    - Event Sourcing Rewrite(recommended path)
    - Session Fork
    - Session Lifecycle
    - Attaching Memory
- **Chapter 4 · Composition & Orchestration**
  - [4.1 LCEL (LangChain Expression Language)](#41-lcel-langchain-expression-language--v090)
    - RunnableWithFallbacks
    - RunnableAssign
    - RunnableRetry
    - CancellationToken
    - Adapters (AgentEventRunnable / OrchestratorRunnable)
    - Unified Composition (v0.15.0)
  - [4.2 Chains](#42-chains)
    - ConversationRetrievalChain
    - RouterChain
    - Chain Streaming
    - ConversationChain
    - invoke_with_config
  - [4.3 Document Chains](#43-document-chains)
  - [4.4 LangGraph](#44-langgraph)
    - Reducers
    - Edge Types
    - Checkpointer Family
    - Subgraph / Dynamic Planning / Streaming
    - Dynamic In-Node Interrupt / Resume
    - Approval / Resume Convergence (ApprovalGate)
    - State History & Time Travel (fork_from)
- **Chapter 5 · Agents & Tools**
  - [5.1 Agents](#51-agents)
    - Agent Hooks
    - Agent Streaming
    - Agent Web SSE (Browser Event Stream)
    - AgentBuilder
    - Orchestrator
    - Supervisor Dynamic Sub-Agent Routing
    - ApprovalGate Graph Approval Node
    - Parallel Tool Calls (semaphore-bounded)
    - ToolPolicy
    - Context Compaction (CompactionConfig)
  - [5.2 Streaming Tool Calls](#52-streaming-tool-calls)
  - [5.3 Plan-Execute Agent](#53-plan-execute-agent)
  - [5.4 Handoffs](#54-handoffs)
  - [5.5 Tools](#55-tools)
    - WikipediaTool
    - DuckDuckGoSearchTool
    - PythonREPLTool
    - Extended Tools (HTTPTool / FileTool / SQLTool)
    - `#[tool]` Procedural Macro
    - ToolRegistry
    - StructuredTool
    - SSRF Protection
  - [5.6 ComputerUseTool](#56-computerusetool--v041)
  - [5.7 Deep Research Agent](#57-deep-research-agent)
  - [5.8 Subagent](#58-subagent--v0300)
    - Difference from the orchestrators
    - SubagentTool / SubagentFactory
    - Four invariants and the depth cap
  - [5.9 GroupChat (Multi-Round Roundtable)](#59-groupchat-multi-round-roundtable--v0320)
    - Difference from Supervisor
    - Three selectors and three stop conditions
    - Error semantics and limits
- **Chapter 6 · Retrieval & Knowledge**
  - [6.1 Document Loaders](#61-document-loaders)
    - HTMLLoader
    - DocxLoader
    - WebScraperLoader
    - SitemapLoader
  - [6.2 Embeddings](#62-embeddings)
    - OpenAI Embeddings
    - DeepSeek Embeddings
    - Qwen Embeddings
    - Qwen3-Embedding & Matryoshka Dimensions
    - LocalEmbeddings
    - CandleEmbeddings (Pure-Rust Local Inference)
    - Token-Level Embeddings (TokenLevelEmbeddings)
    - Late Chunking
  - [6.3 RAG](#63-rag)
    - RAGPipeline
    - ChromaDB
    - PGVectorStore
    - PineconeStore
    - SemanticSplitter
    - Unified VectorStore Trait
    - MetadataFilter
  - [6.4 BM25](#64-bm25)
    - Small-to-Big Retrieval (Sentence Window / Parent Document)
  - [6.5 Hybrid Retrieval](#65-hybrid-retrieval)
    - Native Hybrid Search (Qdrant Query API)
    - Weighted Fusion + MMR Diversity
    - Late Chunking Dual-Leg Injection
  - [6.6 MultiQueryRetriever](#66-multiqueryretriever)
  - [6.7 HyDE Retriever](#67-hyde-retriever)
  - [6.8 SelfQueryRetriever](#68-selfqueryretriever--v0180)
  - [6.9 Contextual Retrieval](#69-contextual-retrieval--v0210)
  - [6.10 Semantic Cache](#610-semantic-cache--v0210)
  - [6.11 Reranking](#611-reranking)
    - Neural Reranking (Cohere / Jina Cross-Encoders)
  - [6.12 FileVectorStore](#612-filevectorstore--v041)
  - [6.13 GraphRAG (Knowledge Graph RAG)](#613-graphrag-knowledge-graph-rag)
- **Chapter 7 · Protocols & Interop**
  - [7.1 MCP](#71-mcp)
    - MCPServer
    - ConnectionManager
    - SamplingGuard
    - MCPGateway
    - MCP 2026-07-28 compliance fields (resultType / ttlMs / cacheScope)
  - [7.2 A2A Agent Protocol](#72-a2a-agent-protocol--v041)
    - v1.0.1: Multi-Transport Declaration (supportedInterfaces)
    - Card Signing (JWS HS256)
  - [7.3 OpenAI-compatible server](#73-openai-compatible-server--v0300)
    - ChatBackend / ModelBackend
    - /v1/models and /v1/chat/completions
    - SSE streaming
  - [7.4 Production runtime (lc-runtime)](#74-production-runtime-lc-runtime--v0330)
    - Sessions and request validation
    - Auth and metrics
    - Batch-1 boundaries
- **Chapter 8 · Safety, Observability & Quality**
  - [8.1 Guardrails](#81-guardrails)
    - Guardable
    - Streaming Guardrails
    - PII Redaction Guardrail (Rewrite, Don't Block)
    - Schema Output Guardrail (Validate JSON While Streaming)
    - Audit Persistence
    - Retrieval Rail
    - AI Disclosure (disclose)
  - [8.2 Callbacks](#82-callbacks)
    - OtelHandler
  - [8.3 Token Counter](#83-token-counter)
    - Cost Ledger (PricingTable + CostTracker + Hard USD Gate)
  - [8.4 Evaluation](#84-evaluation)
    - Evaluators (10 types)
    - EvalRunner
    - LLMAsJudge
    - PairwiseJudge
    - Trace → Golden → Regression Gate
    - Verifier / best-of-N (logprob)
    - Judge reliability (order swap / κ)
  - [8.5 Testing](#85-testing)
- **Chapter 9 · Data Persistence**
  - [9.1 MongoDB Storage](#91-mongodb-storage)
  - [9.2 Redis / SQLite Storage](#92-redis--sqlite-storage)
- **Chapter 10 · Evaluation, Feedback & Experience Loop** ✨ v0.36.0
  - [10.1 Run → evaluation](#101-run--evaluation)
  - [10.2 Human feedback](#102-human-feedback)
  - [10.3 Controlled experience](#103-controlled-experience)
  - [10.4 Offline comparison](#104-offline-comparison)
  - [10.5 From-run regression cases](#105-from-run-regression-cases)
  - [10.6 Checkpoint branches & workspace policy](#106-checkpoint-branches--workspace-policy)
  - [10.7 Exact price catalog](#107-exact-price-catalog)
  - [10.8 Long-running takeover, verifiable delivery & interaction](#long-running-037) ✨ v0.37.0
- **Appendix**
  - [附录.1 v0.5.0 New Features](#附录1-v050-new-features--v050)
    - RouterLLM (Model Routing + Fallback)
    - CorrectiveRAG
    - AdaptiveRAG
    - GraphRAG (Knowledge Graph RAG)
    - Deep Research Agent
    - MCP Protocol Primitives
    - Code Interpreter Sandbox
    - OpenAI Responses API
    - Anthropic Extended Thinking
    - Streaming Structured Output
    - Batch API
    - Tracing (Distributed Tracing)
    - v0.5.0 Quality Hardening (176 Fixes)
  - [附录.2 v0.5.2 Fixes](#附录2-v052-fixes--v052)
  - [附录.3 More Resources](#附录3-more-resources)

---

## Chapter 1 · Quickstart

### Try 0.38.0 without a model key

Run this from the 0.38.0 repository root. The example prints 42 without a model key. Cargo may need to download dependencies on the first build.

```bash
cargo run -p langchainrust --example first_agent
```

For a separate project, adjust the local dependency path and save the Rust example as src/main.rs.

This manifest is for a new standalone project. Resolver 3 prefers dependencies compatible with Rust 1.85. Existing projects should keep their package name and lockfile. Configure the resolver at the workspace root and omit [workspace] from members.

```toml
[package]
name = "consumer"
version = "1.0.0"
edition = "2021"
rust-version = "1.85"

[workspace]
resolver = "3"

[dependencies]
langchainrust = { path = "../langchainrust/crates/lc" }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
use langchainrust::{prelude::*, testing::ScriptedChat};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = ScriptedChat::new([
        r#"{"tool":"calculator","input":{"expression":"6 * 7"}}"#,
        r#"{"final":42}"#,
    ]);
    let app = AgentApplication::build(
        AgentBuilder::new()
            .llm(model)
            .tool(Calculator::new())
            .tool_mode(ToolCallingMode::Json),
    )?
    .json::<u32>();

    let answer = app.invoke("What is 6 * 7?").await?;
    println!("{answer}");
    Ok(())
}
```

ScriptedChat returns preset replies in order. Clones share the queue. Each model call consumes a reply, including repairs and retries. The calculator runs locally. The final 42 comes from the second reply and stays fixed if you edit the question. Only attach trusted tools. tool_mode selects the tool protocol. json::<u32>() validates the final answer. For a native tool model, omit tool_mode. For explicit JSON mode, supply a model without pre-bound tools.

> This tutorial builds a complete LLM application from scratch: first **chat**, then **remember context**, then **retrieve documents**, finally **call tools**. It is one continuous program — each section adds one capability on top of the previous one, so just read straight down.

### 1.1 Installation & environment

Add to `Cargo.toml`:

```toml
[dependencies]
langchainrust = "0.37"
tokio = { version = "1", features = ["full"] }
```

Set environment variables (OpenAI shown; switching providers only changes the env vars, see [LLM](#21-llm)):

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional, defaults to the official endpoint
```

### 1.2 First chat

The most direct usage: build an LLM, pass in a system prompt and a user message, get a reply.

```rust
use langchainrust::{BaseChatModel, OpenAIChat, OpenAIConfig};
use langchainrust::schema::Message;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let llm = OpenAIChat::new(OpenAIConfig {
        api_key: std::env::var("OPENAI_API_KEY")?,
        base_url: std::env::var("OPENAI_BASE_URL")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..Default::default()
    });

    let response = llm.chat(
        vec![
            Message::system("You are a concise Rust assistant."),
            Message::human("Explain in one sentence what Rust is."),
        ],
        None,
    ).await?;

    println!("{}", response.content);
    Ok(())
}
```

Key points:
- All 11 providers implement the same `BaseChatModel` trait — switching providers changes only the `XxxConfig`;
- `Message::system` / `Message::human` build messages; `chat(Vec<Message>, None)` returns a full `LLMResult`;
- Want tokens as they're generated? Use `stream_chat()` or `config.streaming = true`, see [Streaming](#214-streaming).

### 1.3 Prompt templates

Template the system/user messages and fill variables at runtime instead of hard-coding strings:

```rust
use langchainrust::{ChatPromptTemplate, Message, Runnable};
use std::collections::HashMap;

// reuse `llm` from section 2
let prompt = ChatPromptTemplate::from_messages([
    Message::system("You are a translation assistant."),
    Message::human("Translate \"{text}\" into English."),
]);

let mut vars = HashMap::new();
vars.insert("text".to_string(), "你好,世界".to_string());

// ChatPromptTemplate is itself a Runnable — run it standalone, output is Vec<Message>
let messages = prompt.invoke(vars, None).await?;
```

Key points:
- Messages use `{variable}` placeholders, filled by a `HashMap<String, String>` at `invoke` time;
- A missing variable fails **loudly** — it never silently renders a broken prompt;
- Full guide: [Prompts](#23-prompts).

### 1.4 Compose a chain with LCEL

`Runnable`s compose with `.pipe()`. `prompt.pipe(llm).pipe(parser)` is a complete chain — one call returns the final answer:

```rust
use langchainrust::{ChatPromptTemplate, Message, OpenAIChat, Runnable, StrOutputParser};
use std::collections::HashMap;

// reuse `llm` from section 2
let prompt = ChatPromptTemplate::from_messages([
    Message::system("You are a concise Rust assistant."),
    Message::human("{question}"),
]);

let chain = prompt.pipe(llm).pipe(StrOutputParser::new());

let mut vars = HashMap::new();
vars.insert("question".to_string(), "What is the ownership system?".to_string());
let answer: String = chain.invoke(vars, None).await?;
println!("{answer}");
```

Key points:
- `StrOutputParser` extracts `content` from `LLMResult`, so the chain's output type becomes `String`;
- Four unified base operations: `invoke` / `batch` / `stream` / `transform`;
- All LCEL operators: [LCEL section](#41-lcel-langchain-expression-language--v090).

### 1.5 Add memory: make it remember you

`RunnableWithMessageHistory` wraps "read memory → assemble input → LLM → write back" into a single Runnable, so multi-turn chats need no manual history assembly:

```rust
use langchainrust::{
    ConversationBufferMemory, OpenAIChat, Runnable, RunnableWithMessageHistory, StrOutputParser,
};

// reuse `llm` from section 2
let memory = ConversationBufferMemory::new().with_return_messages(true);

let chat = RunnableWithMessageHistory::new(llm, memory).pipe(StrOutputParser::new());

let r1: String = chat.invoke("I'm Xiaoming, please remember me.".to_string(), None).await?;
let r2: String = chat.invoke("What's my name?".to_string(), None).await?;
// r2 answers "Xiaoming"
```

Key points:
- Input is a plain `String` — memory reads/writes are encapsulated inside the Runnable;
- The four memories trade off differently (full / sliding window / summary / summary+raw), see [Memory](#31-memory);
- Multi-session use `with_session_history(llm, factory)` + `configurable.session_id`; the cache cap comes from `with_max_sessions`. It is a **soft cap**: a session with an in-flight invoke is never evicted (otherwise one session would fork into two histories); a busy peak may briefly exceed it, and the next access trims the idle overflow;
- Memory loading passes the current input under the configured `input_key`, so vector/retriever-backed memories recall history for the current question;
- Cross-process persistence via `MongoPersistentMemory`, see [MongoPersistentMemory](#316-mongopersistentmemory-cross-process-persistence--v0150).

### 1.6 Hook up retrieval: RAG

`RAGPipelineBuilder` assembles "retrieve + generate", and `RagRunnable` makes it one link of a chain. This uses **BM25 local keyword search** — no vector database needed:

```rust
use langchainrust::{BM25Retriever, Document, OpenAIChat, RAGPipelineBuilder, RagRunnable, Runnable};
use std::sync::Arc;

// reuse `llm` from section 2
let mut retriever = BM25Retriever::new();
retriever.add_documents_sync(vec![
    Document::new("Rust is a systems programming language focused on safety and performance.").with_id("rust_intro"),
    Document::new("Rust's core features include ownership, borrow checking, and zero-cost abstractions.").with_id("rust_features"),
]);

let pipeline = RAGPipelineBuilder::new()
    .llm(llm)
    .retriever(retriever)
    .retrieve_k(2)
    .build()?;

let rag_chain = RagRunnable::new(Arc::new(pipeline));

let answer: String = rag_chain.invoke("What are Rust's core features?".to_string(), None).await?;
```

Key points:
- Only the answer generation calls the LLM; retrieval is fully local — runs with zero vector stores;
- Need citations? `RAGPipeline::query_with_sources()` returns every source, see [End-to-End RAGPipeline](#631-end-to-end-ragpipeline--v0150);
- Vector / BM25 / hybrid — which to pick: [Retrieval Mode Comparison](#655-retrieval-mode-comparison).

#### RAG Answer Confidence (`hallucination-spans` feature)

Enable `hallucination-spans` to have `RAGPipeline::query_with_confidence()` flag low-confidence spans from the token logprobs returned by the answer-generation call itself, with no separate scoring-model call:

```toml
langchainrust = { version = "0.37", features = ["hallucination-spans"] }
```

```rust,ignore
use langchainrust::{HallucinationSpanEvaluator, OpenAIChat, OpenAIConfig, RAGPipelineBuilder};

let confidence_llm = OpenAIChat::new(OpenAIConfig::new(api_key));
let rag = RAGPipelineBuilder::new()
    .llm(confidence_llm.clone())
    .logprob_llm(confidence_llm)
    .confidence_evaluator(HallucinationSpanEvaluator::new().with_threshold(0.5))
    .retriever(retriever)
    .build()?;

let result = rag.query_with_confidence("your question").await?;
if let Some(confidence) = result.confidence {
    println!("pass={}, score={}", confidence.passed, confidence.score);
    for span in confidence.spans {
        println!("low-confidence span: {}", span.text);
    }
}
```

- `OpenAIChat` currently supports this logprob path; the configured `logprob_llm` performs answer generation;
- CRAG enables the same feature via `CorrectiveRAGAgent::with_logprob_llm(...)` and exposes `CRAGResult.confidence`. CRAG's default `with_hallucination_check(true)` is a separate LLM grounding check and still makes its own call;
- The score measures token confidence, not factual grounding: a model can still be confidently wrong;
- This feature requires Rust 1.88 (the workspace default MSRV is 1.85).

### 1.7 Give it tools: make it an agent

Make the app not just answer but **decide which tool to call**. `FunctionCallingAgent` reads the model's `tool_calls`; `AgentExecutor` executes them:

```rust
use langchainrust::tools::Calculator;
use langchainrust::{AgentExecutor, BaseAgent, BaseTool, FunctionCallingAgent, OpenAIChat};
use std::sync::Arc;

// reuse `llm` from section 2
let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(Calculator::new())];
let agent = FunctionCallingAgent::new(llm, tools.clone(), None);

let executor = AgentExecutor::new(Arc::new(agent) as Arc<dyn BaseAgent>, tools)
    .with_max_iterations(3)
    .with_verbose(true);

let result = executor.invoke("What is 25 + 17?".to_string()).await?;
```

Key points:
- `FunctionCallingAgent` is the recommended path (native tool_calls); models without tool calling use `ReActAgent`;
- `max_iterations` caps the loop; tool timeouts and LLM retries are handled by the Executor, see [Agents](#51-agents).

### 1.8 Next steps

| Want to do | Read |
|------------|------|
| Different models / streaming / structured output | [LLM](#21-llm) |
| Multi-turn memory & persistence | [Memory](#31-memory) |
| Full RAG & retrieval strategies | [RAG](#63-rag) · [BM25](#64-bm25) · [Hybrid Retrieval](#65-hybrid-retrieval) |
| MCP tool ecosystem | [MCP](#71-mcp) |
| Production guardrails / evaluation / tracing | [Guardrails](#81-guardrails) · [Evaluation](#84-evaluation) · [Callbacks](#82-callbacks) |

---


## Chapter 2 · Language Models & Prompts

### 2.1 LLM

This section covers how to connect to LLMs: instantiate any provider, streaming, function calling, and multimodal. All providers implement the same `BaseChatModel` trait with identical APIs — get your flow working with one provider first, then swap to another anytime without touching business code. New here? See [Quickstart](#chapter-1--quickstart) section 2.

#### 2.1.1 Multi-Provider Support

LangChainRust supports multiple LLM providers with unified API:

| Provider | Class | Features |
|----------|-------|----------|
| **OpenAI** | `OpenAIChat` | GPT-4, GPT-3.5-turbo |
| **DeepSeek** | `DeepSeekChat` | DeepSeek-V3, cost-effective |
| **Moonshot** | `MoonshotChat` | Kimi, long context |
| **Qwen** | `QwenChat` | Alibaba Cloud |
| **Zhipu** | `ZhipuChat` | ChatGLM |
| **Anthropic** | `AnthropicChat` | Claude, safety-focused |
| **Ollama** | `OllamaChat` | Local deployment |
| **Gemini** | `GeminiChat` | Google Gemini, multimodal |
| **Azure** | `AzureChat` | Azure OpenAI, enterprise compliance |
| **Cohere** | `CohereChat` | Command R+, RAG scenarios |
| **Mistral** | `MistralChat` | Mistral Large/Medium |
| **Any OpenAI-compatible endpoint** | `OpenAICompatibleChat` | Groq / OpenRouter / xAI presets + self-hosted vLLM, LM Studio, SGLang, internal gateways (v0.22.4) |

##### 2.1.1.8 Unified Client & Auto-Discovery ✨ v0.15.0

`LLMClient::from_env()` auto-detects env vars for all 11 providers — zero-config switching; `LLMClient::from_llm(provider)` wraps any `BaseChatModel` manually. `ChatModelWrapper` / `wrap_chat_model` provide trait-object wrapping.

```rust
use langchainrust::LLMClient;
use langchainrust::language_models::ProviderError;

// Auto-detect: whichever provider has env vars configured wins
let llm = LLMClient::from_env()?;
let response = llm.chat(vec![Message::human("Hello")], None).await?;

// Any native provider can be wrapped too
let client = LLMClient::from_llm(DeepSeekChat::from_env_result()?);
```

Errors are unified as `ProviderError`, with per-vendor variants (OpenAI / Anthropic / Gemini / Azure / Cohere / Ollama / DeepSeek / Qwen / Moonshot / Zhipu / Mistral); `config.streaming` decides whether `chat()` takes the streaming or plain path.

##### 2.1.1.9 DeepSeek (Cost-Effective)

```rust
use langchainrust::{DeepSeekChat, DeepSeekConfig, BaseChatModel};
use langchainrust::schema::Message;

// Read from environment variables
let llm = DeepSeekChat::from_env_result()?;

// Or pick the model explicitly (config builder + new)
let llm = DeepSeekChat::new(DeepSeekConfig::from_env_result()?.with_model("deepseek-chat"));

let response = llm.chat(vec![
    Message::human("Explain Rust ownership"),
], None).await?;
```

##### 2.1.1.10 OpenAI-Compatible Endpoints: Groq / OpenRouter / xAI / Self-Hosted Gateways ✨ v0.22.4

**The problem it solves:** the OpenAI Chat Completions protocol has become the de-facto industry standard — Groq, OpenRouter, xAI, and self-hosted vLLM, LM Studio, SGLang, the Ollama `/v1` shim, and corporate internal gateways all speak it. The old approach copied ~300 lines of delegation code per vendor (that is how DeepSeek/Qwen/Moonshot came to be), and adopting a vendor's new flagship model meant waiting for a framework release. v0.22.4 adds `OpenAICompatibleChat`: **one transport covers every compatible endpoint; vendors differ only in configuration** (base URL, auth, default model, error label). Streaming, tool calling, structured output, retries and callbacks all reuse the battle-tested `OpenAIChat` implementation.

For hosted routers use the presets — `GroqChat` / `OpenRouterChat` / `XaiChat` are just type aliases for `OpenAICompatibleChat`:

```rust
use langchainrust::{OpenAICompatibleChat, BaseChatModel};
use langchainrust::schema::Message;

// Three env constructors, each with its own key / model / base_url variables
let groq    = OpenAICompatibleChat::groq_from_env()?;        // GROQ_API_KEY
let router  = OpenAICompatibleChat::openrouter_from_env()?;  // OPENROUTER_API_KEY + OPENROUTER_MODEL
let xai     = OpenAICompatibleChat::xai_from_env()?;         // XAI_API_KEY
let reply = groq.chat(vec![Message::human("hi")], None).await?;
```

| Preset | Base URL | Env variables | Default model |
|---|---|---|---|
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` (required), `GROQ_MODEL`, `GROQ_BASE_URL` (can point at a mirror) | `llama-3.3-70b-versatile` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (**required**, no default), optional `OPENROUTER_SITE_URL` + `OPENROUTER_SITE_NAME` for attribution | None — the model must be a vendor-qualified id like `anthropic/claude-sonnet-4-5` |
| xAI | `https://api.x.ai/v1` | `XAI_API_KEY` (required), `XAI_MODEL`, `XAI_BASE_URL` | `grok-4` |

The `GROQ_MODELS` / `XAI_MODELS` constants are only **non-exhaustive hint lists** — the model field accepts any string the endpoint can serve, so new models need no framework update; `DEFAULT_GROQ_MODEL` / `DEFAULT_XAI_MODEL` hold the default ids. OpenRouter's attribution headers (`HTTP-Referer`, `X-Title`, shown in its analytics/leaderboards) can be set manually with `config.with_openrouter_attribution(site_url, site_name)`.

For self-hosted / private endpoints use the generic constructor; one important default is **keyless**:

```rust
use langchainrust::OpenAICompatibleConfig;

// Local vLLM / LM Studio: no key by default, and no Authorization header is sent at all
// (you never get an empty "Authorization: Bearer " header)
let local = OpenAICompatibleChat::new(
    OpenAICompatibleConfig::new("http://127.0.0.1:8000/v1/", "local-model"),
);

// Private gateway requiring auth: add a key and arbitrary headers (tenant header, gateway injection)
let gw = OpenAICompatibleChat::new(
    OpenAICompatibleConfig::new("https://gw.internal/v1", "qwen2.5-72b")
        .with_api_key("sk-xxx")
        .with_extra_header("X-Tenant", "acme"),
);
```

- A trailing `/` on the base URL is normalized away (no `/v1//chat/completions`). The generic env constructor reads `OPENAI_COMPATIBLE_BASE_URL` (required), `OPENAI_COMPATIBLE_MODEL` (required) and `OPENAI_COMPATIBLE_API_KEY` (optional — unset means keyless).
- Errors are uniformly wrapped as `ProviderError::OpenAICompatible { provider, source }`, where `provider` is the endpoint label (`"groq"` / `"openrouter"` / `"xai"` / the generic `"openai-compatible"`), also readable via `provider_label()` — an outage on one endpoint is never confused with another's.
- Capabilities: `bind_tools(...)` / `with_tool_choice(...)` for function calling; `with_structured_output::<T>()` uses strict tool binding (works against any compatible backend); `with_json_schema_output::<T>()` uses server-side `response_format: json_schema` (requires backend support — unsupported models get an explicit 4xx, never a silent downgrade).
- Security detail: `Debug` prints the key as `***`, so it cannot leak into logs by accident.

**Boundaries:** it implements only the Chat Completions protocol; vendor-specific capabilities (the OpenAI Responses API, Anthropic extended thinking, etc.) still require their native types. It is a full `BaseChatModel` (the trait's error type is `ProviderError`), so it drops straight into agents and chains.

##### 2.1.1.11 Moonshot (Long Context)

```rust
use langchainrust::MoonshotChat;

let llm = MoonshotChat::with_model("moonshot-v1-128k")?;  // 128K context; reads the key from the environment

let response = llm.chat(vec![
    Message::human("Analyze this long document..."),
], None).await?;
```

##### 2.1.1.12 Qwen

```rust
use langchainrust::QwenChat;

let llm = QwenChat::from_env_result()?;  // or QwenChat::new(QwenConfig::from_env_result()?.with_model("qwen-plus"))

let response = llm.chat(vec![
    Message::human("Explain microservices in Chinese"),
], None).await?;
```

##### 2.1.1.13 Zhipu (ChatGLM)

```rust
use langchainrust::ZhipuChat;

let llm = ZhipuChat::with_model("glm-4")?;  // associated fn: reads the key from env and sets the model; from_env_result() also exists

let response = llm.chat(vec![
    Message::human("Write Rust concurrent code"),
], None).await?;
```

##### 2.1.1.14 Anthropic Claude

```rust
use langchainrust::{AnthropicChat, AnthropicConfig};

let config = AnthropicConfig {
    api_key: std::env::var("ANTHROPIC_API_KEY")?,
    model: "claude-3-opus-20240229".to_string(),
    ..Default::default()
};
let llm = AnthropicChat::new(config);

let response = llm.chat(vec![
    Message::human("Analyze this code safely"),
], None).await?;
```

##### 2.1.1.15 Capability Matrix and Runtime Fallbacks ✨ v0.33.0

Providers do not support the same feature set: tools, structured output, streaming, vision, prompt cache, logprobs, reasoning and audio can each be missing. Since 0.33.0 the client can declare and check them before the request; the default is fail-fast, never a silent behavior change:

```rust
use langchainrust::{
    CapabilityEnforcement, CapabilityPolicy, ModelCapabilities, OpenAIConfig,
    ToolsFallback,
};

let config = OpenAIConfig::new(api_key)
    .with_model("local-model")
    .with_capabilities(ModelCapabilities {
        tools: false,
        streaming: true,
        ..ModelCapabilities::default()
    })
    .with_capability_policy(CapabilityPolicy {
        tools: ToolsFallback::JsonMode, // use the JSON prompt path instead
        ..CapabilityPolicy::default()
    })
    .with_capability_enforcement(CapabilityEnforcement::WhenDeclared);
```

- `WhenDeclared` (default): check only when `capabilities` is set; an omitted declaration keeps the old behavior;
- `Off`: never check;
- `Strict`: require a declaration, otherwise a configuration error;
- fallbacks: tools → JSON, structured → prompt+parse, streaming → non-streaming, vision → drop images; unsupported cache/logprobs/reasoning are disabled and recorded;
- attach a `CapabilityObserver` for metrics/tracing; each checked request emits one structured event (`Native` / `Degraded*` / `DroppedImages` / `Disabled` / `Rejected`).

Provider defaults and the full matrix are rendered by `lc_providers::capability_matrix_markdown()` (`cargo run -p lc-providers --example capability_matrix`).

#### 2.1.2 Google Gemini

```rust
use langchainrust::{GeminiChat, GeminiConfig, BaseChatModel};
use langchainrust::schema::Message;

let config = GeminiConfig {
    api_key: std::env::var("GEMINI_API_KEY")?,
    model: "gemini-2.0-flash".to_string(),
    ..Default::default()
};

let llm = GeminiChat::new(config);

let response = llm.chat(vec![
    Message::human("Explain Rust enums"),
], None).await?;
```

#### 2.1.3 OpenAI Chat

Use OpenAI GPT series models. Supports custom `base_url` (compatible with all OpenAI API format services), `temperature` controls randomness.

```rust
use langchainrust::{OpenAIChat, OpenAIConfig, BaseChatModel};
use langchainrust::schema::Message;

let config = OpenAIConfig {
    api_key: std::env::var("OPENAI_API_KEY")?,
    base_url: "https://api.openai.com/v1".to_string(),
    model: "gpt-3.5-turbo".to_string(),
    temperature: Some(0.7),
    ..Default::default()
};

let llm = OpenAIChat::new(config);

let response = llm.chat(vec![
    Message::system("You are a helpful assistant."),
    Message::human("What is Rust?"),
], None).await?;

println!("{}", response.content);
```

#### 2.1.4 Streaming

LLMs generate text token by token. Streaming lets you see each token in real time instead of waiting for the complete response. Ideal for chat interfaces and real-time display.

```rust
use futures_util::StreamExt;

let config = OpenAIConfig {
    streaming: true,
    ..Default::default()
};

let llm = OpenAIChat::new(config);

let mut stream = llm.stream_chat(vec![
    Message::human("Write a short story"),
], None).await?;

while let Some(chunk) = stream.next().await {
    if let Ok(chunk) = chunk {
        print!("{}", chunk.text);  // Real-time output (StreamChunk's text field)
        // On the final chunk, chunk.token_usage carries the token usage (when the provider reports it)
    }
}
```

#### 2.1.5 Function Calling

Let the LLM decide when to call tools. `bind_tools` attaches tool definitions to the LLM, which returns `tool_calls` instead of plain text. The framework handles parsing arguments, calling tools, and returning results.

```rust
use langchainrust::ToolDefinition;
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(JsonSchema, Deserialize)]
struct CalculatorInput {
    expression: String,
}

let tool = ToolDefinition::from_type::<CalculatorInput>(
    "calculator",
    "Evaluate mathematical expressions"
);

let llm_with_tools = llm.bind_tools(vec![tool]);

let response = llm_with_tools.chat(vec![
    Message::human("Calculate 25 + 17"),
], None).await?;

if let Some(tool_calls) = response.tool_calls {
    for call in tool_calls {
        println!("Tool: {}", call.function.name);
        println!("Args: {}", call.function.arguments);
    }
}
```

#### 2.1.6 Ollama (Local LLM)

Ollama lets you run open-source models (Llama, Mistral, etc.) locally — no API key needed, data never leaves your machine. Good for privacy-sensitive scenarios or offline use.

```rust
use langchainrust::{OllamaChat, OllamaConfig};

let config = OllamaConfig {
    base_url: "http://localhost:11434".to_string(),
    model: "llama2".to_string(),
    ..Default::default()
};

let llm = OllamaChat::new(config);

let response = llm.chat(vec![
    Message::human("Hello!"),
], None).await?;
```

> **Truncated streams are no longer returned as complete answers (✨ v0.24.0)**: Ollama used to be the only chat provider without a terminal-marker check — an early EOF on the byte stream (local model process crashed / connection cut) completed *successfully* with partial content. As of v0.24.0 the parser tracks `saw_terminal` (`[DONE]` or `choice.finish_reason`) and returns `OllamaError::StreamInterrupted(String)` (a new `#[non_exhaustive]` variant carrying the partial text received) on EOF without it, matching the OpenAI / Azure / Anthropic / Gemini contract. Add a match arm for this variant when upgrading.

#### 2.1.7 Multimodal Vision

`ImageContent` represents an image (URL or base64 data URI). Build image-bearing messages with `Message::human_with_image`; both `OpenAIChat` and `OllamaChat` serialize them to their native multimodal formats automatically.

```rust
use langchainrust::schema::{ImageContent, Message};
use langchainrust::{OpenAIChat, OpenAIConfig, BaseChatModel};

let msg = Message::human_with_image("Describe this image", "https://example.com/cat.jpg");
// Or multiple images:
// let msg = Message::human_with_images("Compare these two", vec![
//     ImageContent::from_url("https://example.com/a.jpg"),
//     ImageContent::from_base64_with_mime(base64_str, "image/png"),
// ]);

let llm = OpenAIChat::new(OpenAIConfig::default());
let resp = llm.chat(vec![msg], None).await?;
println!("{}", resp.content);
```

`ImageContent::from_url(url)` / `from_base64(data)` / `from_base64_with_mime(data, mime)`; you can also chain with `Message::human(text).with_image(ImageContent)`. Same for `OllamaChat`.

---

#### 2.1.8 Message Structure ✨ v0.15.0

`Message` is the unified conversation-message struct — besides the textual `content` it carries multimodal attachments and tool calls:

| Field | Type | Description |
|-------|------|-------------|
| `content` | `String` | Text content |
| `images` / `audio` / `files` | `Vec<...>` | Image / audio / file attachments |
| `message_type` | `MessageType` | System / Human / Ai |
| `tool_calls` | `Option<Vec<ToolCall>>` | Tool calls to execute, carried on AI messages |
| `name` / `id` / `additional_kwargs` | — | Role name / message ID / extra fields |

```rust
use langchainrust::schema::{Message, AudioContent, FileContent, ToolCall};

// Message with audio / file attachment
let msg = Message::human_with_audio("Transcribe this audio", AudioContent::from_base64(data));
let msg = Message::human_with_file("Read this file", FileContent::from_url("file:///tmp/doc.pdf"));

// AI initiates tool calls
let msg = Message::ai_with_tool_calls("", vec![
    ToolCall::builder("call_1")
        .name("calculator")
        .arguments(r#"{"expression":"25+17"}"#)
        .build(),
]);
```

Constructors cover the common combinations: `Message::system/human/ai`, `human_with_image(s)`, `human_with_audio`, `human_with_file`, `ai_with_tool_calls`; serde stays backward-compatible (attachment fields carry `#[serde(default)]`, so old data still deserializes).

#### 2.1.9 MultimodalModel ✨ v0.15.0

The `MultimodalModel` trait (extension of `BaseChatModel`) declares three capability interfaces: speech recognition / speech synthesis / text-to-image. **The default implementation returns `MultimodalError::Unsupported`** — only providers that genuinely support a capability override it, avoiding fake "looks supported, actually errors" multimodal behavior. The OpenAI family is implemented; other providers get an explicit Unsupported error on those methods instead of a silent failure.

```rust
use langchainrust::MultimodalModel;

let text = llm.transcribe(AudioContent::from_base64(data)).await?; // supported providers only
// let audio = llm.generate_speech("hello").await?;
// let img = llm.generate_image("a cat").await?; → Err(Unsupported) when unsupported
```

---

#### 2.1.10 OpenAI Assistants API

`OpenAIAssistant` wraps the official OpenAI Assistants API (Assistants / Threads / Run) with server-side session state, suited for multi-turn complex tasks. Requires the OpenAI official endpoint; some compatible-mode endpoints may not support it.

```rust
use langchainrust::{OpenAIAssistant, OpenAIConfig};

let config = OpenAIConfig::default();
let assistant = OpenAIAssistant::create(&config, "gpt-4o", "You are a translator").await?;
// or reuse: OpenAIAssistant::from_id(config, "asst_xxx")

let answer = assistant.run_once("Translate: Hello").await?;
```

**Run status**: Run with tool calls (`requires_action`) is handled automatically inside the `run_once` polling loop — `handle_requires_action` submits tool outputs to the Assistant API and keeps polling until `completed` or `failed`.


### 2.2 with_structured_output ✨ v0.4.1

#### 2.2.1 Concept: Give It a Schema, Get a Strongly-Typed Object in One Step

`StructuredOutputExt` trait lets you get strongly-typed output from an LLM in one call — it uses function calling when available and falls back to `JsonOutputParser`. The traditional approach — "prompt the model for JSON → parse it by hand → tolerate errors → convert to a type" — is tedious and fragile: model output is often wrapped in a JSON code block, padded with extra prose, and occasionally not even standard. `with_structured_output` makes the framework handle the whole flow for you: **give it a schema, get a strongly-typed object in one step.**

When to use:

- To parse model output into a struct your program can use directly
- To skip hand-writing the "prompt JSON → parse → tolerate → convert" glue
- When you need strong typing for output fields and want type safety at compile time

#### 2.2.2 How It Works: Two Same-Named APIs — Don't Mix Them Up

There are **two** `with_structured_output`s in the framework: same name, different shape:

1. **The provider's inherent method (tool-call constraint, recommended)**: `chat.with_structured_output::<T>()` on `OpenAIChat` (and `OpenAICompatibleChat`, `OllamaChat`, the Anthropic/Gemini/DeepSeek/Moonshot/Qwen/Zhipu chats, …) — it is **synchronous** and returns a `StructuredOutputMethod<T>` that binds the schema to the model as a strict tool declaration; you then call `invoke` with messages and `T` is parsed directly out of the structured tool arguments:

   ```rust
   use schemars::JsonSchema;
   use serde::Deserialize;
   use langchainrust::language_models::openai::OpenAIChat;
   use langchainrust::schema::Message;

   #[derive(JsonSchema, Deserialize)]
   struct Answer {
       city: String,
       population: u64,
   }

   let chat = OpenAIChat::new(config);
   let method = chat.with_structured_output::<Answer>();        // note: not async — returns a "method object"
   let answer: Answer = method
       .invoke(vec![Message::human("Which Japanese city has the largest population, and how large is it?")])
       .await?;
   ```

2. **The generic trait method (any chat model; prompt injection + tolerant parsing)**: `StructuredOutputExt` is implemented for every `BaseChatModel` via a blanket impl; it takes a **hand-written JSON Schema + a prompt**, injects the schema into the system message, and deserializes the output through `JsonOutputParser` (markdown fences auto-stripped, tolerant repair):

   ```rust
   use langchainrust::StructuredOutputExt;

   let schema = serde_json::json!({
       "type": "object",
       "properties": { "city": {"type":"string"}, "population": {"type":"integer"} },
       "required": ["city", "population"]
   });
   let answer: Answer = chat
       .with_structured_output::<Answer>(schema, "Which Japanese city has the largest population, and how large is it?")
       .await?;
   ```

Choosing is simple: use #1 with OpenAI and its compatible backends (native tool calls — no reliance on the model voluntarily following a text format); use #2 when the model has no tool-calling support, or when all you hold is a generic `BaseChatModel`.

#### 2.2.3 Streaming Version: stream_structured_output

The `StreamingStructuredOutputExt` trait (likewise blanket-implemented for every `BaseChatModel`) provides the streaming version: JSON is incrementally parsed by `PartialJsonParser` as it is generated, so **a field is usable as soon as it comes out** — every successful parse yields a `T` (fields produced so far filled in, the rest at their defaults), with the final complete object at the end of the stream. It suits frontend render-as-you-receive scenarios, e.g. "title comes first, author next, year last."

```rust
use langchainrust::StreamingStructuredOutputExt;
use futures_util::StreamExt;

let mut stream = chat
    .stream_structured_output::<Answer>(schema, "List three classic Rust books")
    .await?;
while let Some(item) = stream.next().await {
    let partial: Answer = item?;   // the accumulating partial result
}
```

> Note the trait bounds: in addition to `Deserialize + Serialize`, the streaming `T` also needs `Clone + PartialEq + Unpin` (used to deduplicate identical adjacent parse results).

#### 2.2.4 Key Behaviors

| Behavior | Description |
|---|---|
| Schema definition | Declare the output structure with a Rust struct + `JsonSchema` / `Deserialize` derives (the provider method runs `schema_for!` automatically) |
| Tool-call constraint | The methods on `OpenAIChat` and friends bind the schema as a strict tool and parse from tool arguments — no reliance on text formatting |
| Generic fallback | `StructuredOutputExt` injects a schema prompt for any model and parses tolerantly via `JsonOutputParser` |
| Type safety | Returns a compile-time determined strong type, no manual parsing |
| Streaming version | `stream_structured_output` + `PartialJsonParser` parse as they generate, emitting a stream of partial results |

#### 2.2.5 How to Choose

- OpenAI / a compatible backend, wanting "the complete result in one call, with a determined type" → `chat.with_structured_output::<T>()` then `invoke(messages)`.
- Wanting to "use it as it's generated, render field by field" → `stream_structured_output(schema, prompt)`.
- Wanting the **engine** to guarantee valid JSON at decode time (rather than parsing afterward) → `with_json_schema_output` in the next section.
- Just want to parse output the model already produced (not make it return per a schema) → use a parser like `JsonOutputParser` or `TypedOutputParser` directly.

#### 2.2.6 Native JSON Schema Engine Constraints (with_json_schema_output) ✨ v0.21.0

Both paths above are **parse-after-generation** — the model can still produce schema-violating content. `with_json_schema_output` sends the schema straight to OpenAI (`response_format: {type: "json_schema", strict: true}`) so the **engine constrains decoding** — every token is generated to fit the schema, eliminating format errors at the source.

```rust
use schemars::JsonSchema;
use serde::Deserialize;
use langchainrust::language_models::openai::OpenAIChat;
use langchainrust::schema::Message;

#[derive(Debug, Deserialize, JsonSchema)]
struct Person {
    name: String,
    age: u32,
}

let chat = OpenAIChat::new(config);
let method = chat.with_json_schema_output::<Person>(); // generates the strict json_schema
let person: Person = method.invoke(vec![Message::human("Introduce Alice, 30.")]).await?;
```

**Key behaviors**:

- The schema is generated from the Rust type by **schemars 1.x**; `make_strict_schema` adds `additionalProperties: false` + full `required` automatically (strict mode requires it)
- Only `OpenAIChat` and, since v0.22.4, `OpenAICompatibleChat` provide this method (the latter forwards `response_format` verbatim — Groq/OpenRouter/xAI-style backends honor it only when the underlying model supports it); when unsupported the server explicitly returns 4xx — no silent degradation. Other providers such as `OllamaChat` only have the tool-binding variant `with_structured_output`
- `AnthropicChat` / `GeminiChat` each have their own structured-output method types (`AnthropicStructuredOutputMethod` / `GeminiStructuredOutputMethod`)
- `PartialJsonParser` streaming incremental parsing remains the generic fallback and the streaming path

---

<a id="filevectorstore"></a>

### 2.3 Prompts

Prompt templates replace `{variable}` placeholders with actual values, avoiding manual string concatenation. The framework provides three templates covering all scenarios from simple to complex.

#### 2.3.1 PromptTemplate

The most basic template — a single text string with `{variable}` placeholders. Use when you don't need role distinction, just need to compose a prompt.

```rust
use langchainrust::prompts::PromptTemplate;
use std::collections::HashMap;

let template = PromptTemplate::new("Hello, {name}! Today is {day}.");

let vars = HashMap::from([
    ("name", "Alice"),
    ("day", "Monday"),
]);

let prompt = template.format(&vars)?;
// Output: "Hello, Alice! Today is Monday."
```

#### 2.3.2 ChatPromptTemplate

Multi-message template — each message has a role (system/human/ai), with variables replaced in the text. Use when you need to set a system role or distinguish conversation turns. This is the most commonly used template in Agents and Chains.

```rust
use langchainrust::prompts::ChatPromptTemplate;
use langchainrust::schema::Message;

let template = ChatPromptTemplate::new(vec![
    Message::system("You are a {role} expert in {domain}."),
    Message::human("Hello, I'm {name}."),
    Message::human("{question}"),
]);

let vars = HashMap::from([
    ("role", "programming"),
    ("domain", "Rust"),
    ("name", "Bob"),
    ("question", "Explain ownership"),
]);

let messages = template.format(&vars)?;
```

#### 2.3.3 FewShotPromptTemplate

Few-shot template — inserts "input→output" examples into the prompt to teach the LLM a specific format. Use when you need to guide the output format (e.g., translation, sentiment analysis, format conversion). The LLM sees the examples and mimics their format.

**How it works**: Concatenates prefix + each example (formatted via `example_prompt`) + suffix into a complete prompt. The LLM sees a full text containing examples.

```rust
use langchainrust::prompts::{FewShotPromptTemplate, PromptTemplate};
use std::collections::HashMap;

let examples = vec![
    HashMap::from([("input", "happy"), ("output", "sad")]),
    HashMap::from([("input", "tall"), ("output", "short")]),
];

let example_prompt = PromptTemplate::new("Input: {input}\nOutput: {output}");

let prompt = FewShotPromptTemplate::new(
    examples,
    example_prompt,
    "Here are some antonym examples:",    // prefix: the lead-in before the examples
    "Input: {input}\nOutput:",            // suffix: the actual question template; must use input_variables
    vec!["input".to_string()],            // input_variables: variables used in the suffix
);
```

#### 2.3.4 ExampleSelectors

When you have many examples, you don't need to send them all to the LLM — selectors pick the most relevant ones by strategy, saving tokens and improving quality.

```rust
use langchainrust::prompts::LengthBasedExampleSelector;

// Length-based: selects examples up to max length
let selector = LengthBasedExampleSelector::new(examples).with_max_length(50);
```

#### 2.3.5 Versioned Prompt Registry (PromptRegistry) ✨ v0.22.4

**The pain point:** prompts are the most frequently tuned "code" in the whole system, but `&str` constants scattered across files make three things impossible — when online answers suddenly get worse, you cannot trace which prompt change caused it; rolling back means shipping a new release; several components share one string that anyone can quietly change, so a running evaluation cannot pin itself to "the version in effect at that time". `PromptRegistry` gives prompts an **append-only, addressable, auditable** registry.

**Mechanism: namespace + version number + content hash, the trinity.**

- **Namespace**: a slash-separated path such as `"customer/support/zh"`; every segment must be non-empty, characters are limited to `[A-Za-z0-9._-]`, total length ≤ 128 — anything malformed returns `PromptsError::InvalidNamespace`;
- **Version number**: monotonically increasing from 1 within a namespace;
- **Content hash**: each registration hashes the **exact template bytes** with SHA-256; `RegisteredPrompt { namespace, version, hash, template, variables }` carries both the number and the hash, and `variables` is parsed at registration time;
- **Immutable**: stored versions are never mutated. A rollback is not an overwrite but a **re-publication of historical content as a new version** — consumers pinned to an old number are unaffected and the audit chain stays intact;
- Thread-safe (`RwLock`); all operations take `&self`, so components share one registry cheaply through an `Arc`.

```rust
use langchainrust::{PromptRegistry, VersionSpec};

let registry = PromptRegistry::new();
let v1 = registry.register("customer/support/zh", "You are support. Question: {question}")?;
let v2 = registry.register("customer/support/zh", "You are a senior support agent; empathize first. Question: {question}")?;
assert_eq!(v1.version, 1);
assert_eq!(v1.hash.len(), 64);                 // SHA-256 hex
assert_eq!(v1.variables, vec!["question"]);   // placeholders parsed at registration

// Three ways to address a version:
let latest = registry.get("customer/support/zh")?;                  // current latest
let pinned = registry.resolve("customer/support/zh", &1.into())?;   // exact number (VersionSpec::Number)
let by_hash = registry.resolve("customer/support/zh", &v1.hash.as_str().into())?; // content hash
assert_eq!(pinned.template, v1.template);

// Text references: convenient in config/DB rows, resolved at runtime
let tpl = registry.fetch("customer/support/zh@3")?;             // a ready-to-run PromptTemplate
let _  = registry.resolve_ref("customer/support/zh")?;          // no @ means @latest
let _  = registry.resolve_ref("customer/support/zh@latest")?;
let _  = registry.resolve_ref("customer/support/zh@hash:9f2a1c0")?; // or a bare hex prefix
```

**Addressing rules and failure modes (always explicit errors, never silent guesses):**

| Selector | Behavior |
|---|---|
| `VersionSpec::Latest` | Current latest version |
| `VersionSpec::Number(n)` | Exact version; missing → `VersionNotFound` |
| `VersionSpec::Hash(prefix)` | Full hash or a **unique prefix**; prefixes shorter than 7 characters or zero matches → `HashNotFound`; multiple matches → `AmbiguousHash { prefix, versions }`; a hash re-published by a rollback resolves to the **newest version carrying that content** (the content is identical) |

**Two deliberate semantics:**

1. **Registering identical consecutive content is a no-op** — when the text equals the current latest, the existing record is returned and the version number does not bump (so a daily publish script cannot create meaningless versions); but historical content legitimately recurring *after* a change (i.e. via rollback) is a new version.
2. **Rollback is re-publication**: `let v3 = registry.rollback("customer/support/zh", 1)?;` yields version 3 with version 1's content; if the target is already the current latest, its record is returned unchanged.

Inventory APIs: `history(ns) -> Vec<PromptVersionInfo { version, hash }>` (registration order, for audit/admin UIs), `namespaces()`, `len()` / `is_empty()`; `RegisteredPrompt::to_template()` builds a fresh `PromptTemplate` ready for `.format(&vars)?` or piping into an LCEL chain.

**Boundary:** the registry is **purely in-memory** — it vanishes with the process. It solves in-process version governance and addressing; it ships no persistence, remote distribution, or auth. For cross-process sharing, the application stores template text (and hashes) in a database and loads them into the registry at startup.

---


### 2.4 Output Parsers

LLMs return plain text strings. Output parsers convert them into structured data. Choose based on what format you need:

| Parser | Input | Output | Use Case |
|--------|-------|--------|----------|
| `StrOutputParser` | Any text | String as-is | Just need text, no conversion |
| `CommaSeparatedListOutputParser` | Comma-separated text | `Vec<String>` | LLM outputs a list |
| `JsonOutputParser` | JSON text | `serde_json::Value` | Need flexible JSON structure |
| `StructuredOutputParser` | `key: value` text | `HashMap<String, String>` | Simple key-value pairs, no JSON needed |
| `TypedOutputParser<T>` | JSON text | Strongly typed `T` | Need type-safe structured output |

> **Tip**: If the LLM supports Function Calling, prefer `with_structured_output()` — it's more reliable than parsers.

#### 2.4.1 StrOutputParser

The simplest parser — returns text as-is. Typically used as the last step in an LCEL pipeline to ensure the output type is `String`.

```rust
use langchainrust::output_parsers::{StrOutputParser, BaseOutputParser};

let parser = StrOutputParser::new();
let result = parser.parse("Hello world")?;
```

#### 2.4.2 CommaSeparatedListOutputParser

Parses comma-separated text into a string list. Use when you want the LLM to enumerate items, tags, keywords, etc.

```rust
use langchainrust::output_parsers::CommaSeparatedListOutputParser;

let parser = CommaSeparatedListOutputParser::new();
let result = parser.parse("apple, banana, cherry")?;
```

#### 2.4.3 JsonOutputParser

Extracts JSON from LLM output. Supports both complete JSON and partial extraction from markdown code blocks (LLMs often wrap JSON in ` ```json ``` `).

```rust
use langchainrust::output_parsers::JsonOutputParser;
use serde_json::Value;

// Full JSON parsing
let parser = JsonOutputParser::<Value>::new();
let result: Value = parser.parse(r#"{"name": "Rust"}"#)?;

// Partial parsing (extract JSON from markdown)
let partial = parser.parse_partial("Here is the JSON:\n```json\n{\"name\": \"Rust\"\n}")?;
```

#### 2.4.4 StructuredOutputParser

Parses `key: value` format text into a HashMap. More lenient than JsonOutputParser — the LLM doesn't need to output strict JSON, just write `key: value` per line.

```rust
use langchainrust::output_parsers::StructuredOutputParser;
use std::collections::HashMap;

let parser = StructuredOutputParser::new(vec![
    ("name".to_string(), "string".to_string()),
    ("age".to_string(), "integer".to_string()),
]);

let result: HashMap<String, String> = parser.parse(
    "name: Alice\nage: 30"
)?;
```

#### 2.4.5 TypedOutputParser\<T\>

Deserializes JSON text into a strongly typed struct. Requires `T` to implement `Deserialize`. Safer than `JsonOutputParser<Value>` — field types are checked at compile time.

```rust
use langchainrust::output_parsers::TypedOutputParser;
use serde::Deserialize;

#[derive(Deserialize)]
struct Person {
    name: String,
    age: u32,
}

let parser = TypedOutputParser::<Person>::new();
let person: Person = parser.parse(
    r#"{"name": "Alice", "age": 30}"#
)?;
```

---

<a id="memory"></a>

### 2.5 LLM Cache

#### 2.5.1 Concept: Why Cache

LLM calls are the slowest and most expensive part of your application — a single request crosses the network, waits in a queue, and generates tokens, costing both time and money. When users keep asking the same question, or a batch job produces many duplicate requests, calling the real API every time is slow and drains your budget. The idea behind caching is simple: **reuse the previous result for the same input** instead of making a real LLM call. The cache returns previous results for identical inputs, supporting TTL expiration and capacity limits.

When to use:

- High-frequency repeated queries (e.g. the same question sent to many users, repeatedly summarizing the same batch of documents)
- Batch processing / evaluation with many similar or identical inputs
- When you need deterministic results and can tolerate occasional staleness

Workflow (2 steps):

1. Build a `CacheConfig`, declaring the TTL (time-to-live) and the capacity limit
2. Create an `LLMCache` and read/write it yourself with `build_key` + `get`/`put` (`LLMCache` is a standalone component — it does not auto-attach to a model)

#### 2.5.2 How It Works

##### 2.5.2.5 Cache Key Logic

The cache keys on the call input: when the input is exactly the same (e.g. the same message sequence), it hits and reuses the previous result; a different input is treated as a new entry. The key determines whether the cache "recognizes" a request — for the cache to work, repeated calls must keep their input consistent.

##### 2.5.2.6 TTL Expiration

Each record carries a TTL (time-to-live) and automatically expires once it is exceeded. `with_ttl` sets the global expiration time. Expired entries are cleaned up on access / eviction, so "stale answers don't hold their slot forever."

##### 2.5.2.7 Capacity Limit + LRU Eviction

`with_max_entries` declares the maximum number of entries to cache. When the cache is full, old entries must be evicted — it uses **LRU (least recently used) eviction**: evict the entry "not accessed for the longest time" rather than the one "inserted first." This way, hot entries that are frequently hit won't be squeezed out by new entries, and the hit rate stays stable. Since v0.14.0, a cache hit refreshes the entry's "last-used time," so eviction semantics are true LRU.

##### 2.5.2.8 Hit Refresh

Each cache hit (get) refreshes the entry's "last-used time," keeping LRU semantics correct — an entry just used "becomes younger" and won't be evicted by the next insert.

#### 2.5.3 In-Memory Cache with TTL

```rust
use langchainrust::core::cache::{CacheConfig, LLMCache};
use std::time::Duration;

let config = CacheConfig::new()
    .with_ttl(Duration::from_secs(3600))  // 1 hour
    .with_max_entries(1000);              // 1000 entries

let cache = LLMCache::with_config(config);

// LLMCache is standalone — wire it into your call path manually:
// build_key to key, get/put to read and write
let messages = vec![Message::human("Hello")];
let key = LLMCache::build_key(&messages, "gpt-4o")?;

if let Some(hit) = cache.get(&key).await {
    // Cache hit, use the cached result
    let result = hit.result;
} else {
    // Miss, make the real call and store the result
    let result = llm.chat(messages, None).await?;
    cache.put(key, result).await;
}
```

#### 2.5.4 Key Behaviors at a Glance

| Behavior | Description |
|---|---|
| Cache key | Same input reuses the previous result, no real call |
| TTL expiration | Automatically expires after the time-to-live |
| Capacity limit | `with_max_entries` caps the number of cached entries; eviction triggers when full |
| LRU eviction | Evicts the "least recently used" entry; hot entries stay |
| Hit refresh | A get hit refreshes the last-used time, keeping LRU semantics correct |

#### 2.5.5 How to Choose / Usage Tips

- The more stable the result and the more repeated the requests, the bigger the cache payoff; a longer `with_ttl` covers more repeated requests.
- Don't cache data that is sensitive to freshness (prices, inventory, latest status), or shorten the TTL.
- This is an **in-memory** cache — it is cleared when the process restarts; for cross-process / restart persistence, put "key → result" into external storage.

---

<a id="lcel-langchain-expression-language-"></a>

### 2.6 RouterLLM (Model Routing + Fallback)
`RouterLLM` is a routing layer on top of `BaseChatModel`: it dispatches a single request to the most suitable model in its routing pool, and automatically falls back to the next candidate on failure or budget overrun. It is an all-in-one solution for multi-model canary rollout, budget / latency routing, and high-availability fallback.

- Six `RoutingStrategy`s (first-choice / fallback / budget / RPS / latency-weighted random)
- Shared `RouterBudget` USD/token gate (shareable across routers, yields when exceeded)
- Per-model `ModelRateLimit` (RPS / RPM / concurrency / wait queue)

> Full API, constraints and code samples in [**附录.1.1 RouterLLM (Model Routing + Fallback)**](#附录11-routerllm-model-routing--fallback)


> **Related capabilities:** [OpenAI Responses API (see appendix)](#附录18-openai-responses-api) · [Anthropic Extended Thinking (see appendix)](#附录19-anthropic-extended-thinking) · [Streaming Structured Output (see appendix)](#附录110-streaming-structured-output)

## Chapter 3 · Memory & Sessions

### 3.1 Memory

Memory gives chains and agents "context": letting multi-turn conversations remember what was said before, without stuffing the whole history into the prompt each time. The four built-in memories each trade something off:

| Memory | Behavior | Best for | Cost |
|--------|----------|----------|------|
| `ConversationBufferMemory` | Keeps all conversation | Short conversations, no detail may be lost | Token usage grows linearly with turns |
| `ConversationBufferWindowMemory` | Keeps only the last k turns | Long conversations, old detail unimportant | Old content is dropped |
| `ConversationSummaryBufferMemory` (recommended) | Summarizes old messages + recent verbatim | Long conversations that still need recent detail | Summarizing costs one LLM call |
| `VectorStoreRetrieverMemory` | Retrieves memories by similarity | Knowledge-type, associative memory | Requires a vector store |

- Need cross-process persistence → use `MongoPersistentMemory` (below);
- Need to cap per-call context length → use `ContextWindow` for automatic truncation/summarization;
- Want to remember durable "facts about the user" across sessions → use the two-tier semantic memory `TwoTierMemory` (v0.22.4, see the end of this chapter);
- All memories implement the unified `BaseChatMemory` trait — plug-and-play interchangeable.

#### 3.1.1 ConversationBufferMemory

Keeps all conversation history:

```rust
use langchainrust::{ConversationBufferMemory, BaseMemory};

let mut memory = ConversationBufferMemory::new();

memory.save_context(
    HashMap::from([("input", "My name is Alice")]),
    HashMap::from([("output", "Hello Alice!")]),
).await?;

let vars = memory.load_memory_variables(&HashMap::new()).await?;
// Output: "Human: My name is Alice\nAI: Hello Alice!"
```

#### 3.1.2 ConversationBufferWindowMemory

Keeps only the last k conversation turns. Use when the conversation is long and you don't need the full history, to avoid exceeding token limits.

```rust
use langchainrust::ConversationBufferWindowMemory;

// k=2, keep last 2 turns (4 messages)
let mut memory = ConversationBufferWindowMemory::new(2);

for i in 1..=5 {
    memory.save_context(
        HashMap::from([("input", format!("Question {}", i))]),
        HashMap::from([("output", format!("Answer {}", i))]),
    ).await?;
}

// Only returns last 2 turns, Q1-Q3 are dropped
let vars = memory.load_memory_variables(&HashMap::new()).await?;
```

#### 3.1.3 ConversationSummaryBufferMemory (Recommended)

Summarizes old messages while keeping recent ones in full. Combines the benefits of BufferMemory (preserving recent details) and SummaryMemory (compressing old content). The best choice for long conversations.

```rust
use langchainrust::ConversationSummaryBufferMemory;

let llm = OpenAIChat::new(config);

// max_token_limit = 100, triggers compression when exceeded
let mut memory = ConversationSummaryBufferMemory::new(llm, 100);

for i in 1..=10 {
    memory.save_context(&inputs, &outputs).await?;
}

// Returns: "Summary: User discussed...\n\nHuman: Recent\nAI: Response"
let vars = memory.load_memory_variables(&HashMap::new()).await?;
```

| Memory Type | Compression | Token Control | Use Case |
|-------------|-------------|---------------|----------|
| BufferMemory | None | Unlimited | Short conversations |
| WindowMemory | Hard delete | Fixed k | Simple control |
| SummaryMemory | LLM summary | Dynamic | Long conversations |
| SummaryBufferMemory | Hybrid | Dynamic + keep recent | Balanced (recommended) |

---

#### 3.1.4 VectorStoreRetrieverMemory

Embeds each turn into a vector store and recalls top-k relevant history by semantic similarity to the current input. Compared to fixed-window buffer memory, it preserves more useful context in long / cross-session conversations.

```rust
use langchainrust::{VectorStoreRetrieverMemory, MockEmbeddings, BaseMemory};
use langchainrust::vector_stores::InMemoryVectorStore;
use std::collections::HashMap;

let mut memory = VectorStoreRetrieverMemory::new(
    InMemoryVectorStore::new(),
    MockEmbeddings::new(1536),
    4,
);

memory.save_context(&inputs, &outputs).await?;
// Recall must carry the current question: the vector memory uses it as the query
// (an empty query returns an empty history).
let query = HashMap::from([("input".to_string(), "what did we just discuss".to_string())]);
let vars = memory.load_memory_variables(&query).await?;
```

**Shared vector stores**: recall returns only documents written by this memory (metadata `type=memory`). Backends that support metadata filtering push the filter down to the store, so business documents cannot crowd memories out; backends without filtering automatically widen the candidate window until `k` memory rows are collected or the store is exhausted — a business document ranked first no longer yields an empty history. If the window reaches its cap while completeness cannot be proven and fewer than `k` memories were found, the call returns an explicit error telling you to use a filtering-capable backend or reduce unrelated documents — an incomplete result is never presented as complete.

**Trade-off**: semantic recall keeps key info in long chats; depends on a vector store + embedding model (extra cost).

#### 3.1.5 Unified `BaseChatMemory` Trait ✨ v0.15.0

All conversation memories implement the unified `BaseChatMemory` trait (`save_context` / `load_memory_variables` / `clear`), so they are interchangeable and can enter the LCEL pipeline directly (`RunnableWithMessageHistory::new(llm, memory)` accepts any `BaseMemory`).

<a id="mongopersistentmemory"></a>
#### 3.1.6 MongoPersistentMemory (Cross-Process Persistence) ✨ v0.15.0

Persists conversation history to MongoDB — survives server restarts, and multiple instances share the same memory. Internally composes `ConversationSummaryBufferMemory` with a built-in token budget; concurrent writes use an optimistic lock to prevent lost updates.

```rust
use langchainrust::memory::MongoPersistentMemory;

let mut memory = MongoPersistentMemory::new(
    "mongodb://localhost:27017",
    "chatdb",
    "sessions",
    llm,        // any BaseChatModel, generic M
    2000,       // token limit
).await?;

memory.set_session_id_async("user-123".to_string()).await;  // bind session
memory.save_context(&inputs, &outputs).await?;
```

#### 3.1.7 Summary-Failure Visibility

`ConversationSummaryMemory` / `ConversationSummaryBufferMemory` expose `last_summary_error() -> Option<&str>`: an LLM summarization failure is never swallowed — callers can read the last failure reason and decide a degradation strategy.

#### 3.1.8 ContextWindow (Long Context Management) ✨ v0.4.1

`ContextWindow` manages token budget for long conversations with two strategies: Truncate and Summarize.

```rust
use langchainrust::{ContextWindow, Message, OpenAIChat, Strategy};

// Strategy 1: Truncate — discard oldest messages when over token budget
let cw: ContextWindow<OpenAIChat> = ContextWindow::new(4096)?;
let fitted = cw.fit(messages).await?;

// Strategy 2: Summarize — use LLM to compress old conversation when over budget
let cw = ContextWindow::with_strategy(4096, Strategy::summarize(llm))?;
let fitted = cw.fit(messages).await?;
```

| Strategy | Behavior | Use Case |
|----------|----------|----------|
| `Truncate` | Discard oldest messages over budget | Simple scenarios |
| `Summarize` | LLM compresses old conversation into summary | Long conversations needing key info |

#### 3.1.9 Two-Tier Semantic Memory: Cross-Session "Fact Memory" ✨ v0.22.4

Every memory above manages **conversation history** — which messages go into the next prompt. v0.22.4 adds a second abstraction in `lc-memory` that manages **knowledge**: durable **facts** about the user/task distilled from completed turns ("the user prefers Rust", "the user is working on the langchainrust project"), isolated by namespace and recalled by meaning rather than by message timeline.

**The pain point:** a conversation window cannot hold cross-session facts. Summary memory compresses "what was talked about", and facts erode across summarization rounds; besides, a summary only lives within its own session. Semantic memory stores "facts worth remembering long-term" separately, and at the start of a new session recalls entries semantically relevant to the current question to inject into the prompt — exactly the memory model of generative-agents-style systems.

##### 3.1.9.1 The unified `MemoryStore` interface

All three stores (`ShortTermMemory` / `LongTermMemory` / `TwoTierMemory`) implement the same trait and can be shared with multiple executors via `Arc`:

```rust
#[async_trait]
pub trait MemoryStore: Send + Sync {
    async fn put(&self, namespace: &str, item: MemoryItem) -> Result<(), MemoryError>;
    async fn get(&self, namespace: &str, key: &str) -> Result<Option<MemoryItem>, MemoryError>;
    async fn search(&self, query: &MemoryQuery<'_>) -> Result<Vec<MemoryHit>, MemoryError>;
    async fn forget(&self, namespace: &str, key: &str) -> Result<bool, MemoryError>;
    async fn clear_namespace(&self, namespace: &str) -> Result<usize, MemoryError>;
    async fn len_namespace(&self, namespace: &str) -> Result<usize, MemoryError>;
}
```

- **The namespace is a hard isolation boundary**: typically one namespace per user (or per session); reads, writes, and semantic recall never cross namespaces. Blank namespace/key/text all produce explicit errors.
- `MemoryItem::new(key, text)`: within a namespace the key should be stable — putting the same key again is an **update**, not a duplicate (content and access time refreshed). Default importance 0.5; `.with_importance(0.0..=1.0)` (clamped to [0,1] on write); optional `metadata: HashMap<String,String>`.
- `MemoryQuery::new(namespace, text)` defaults to `k = 5`, `min_score = 0.0`; chainable `.k(10)` (clamped to a minimum of 1) and `.min_score(0.3)`.
- A returned `MemoryHit { key, text, score, importance, tier: MemoryTier, metadata }` says whether the hit came from `MemoryTier::Short` or `Long`.
- Both `get` and a `search` hit count as **one access** (`last_access_at` refreshed, `access_count +1`) — the counter the promotion mechanism below relies on.

##### 3.1.9.2 Where similarity comes from: `SemanticScorer` and the zero-dependency default

```rust
#[async_trait]
pub trait SemanticScorer: Send + Sync {
    async fn similarity(&self, query: &str, document: &str) -> f64; // [0,1]
}
```

The default `LexicalScorer` **calls no model**: it Unicode-aware-tokenizes both texts and scores cosine similarity over term-frequency vectors — fully offline, deterministic, zero extra dependencies. That means the out-of-the-box "semantic" recall is really **lexical overlap** matching: asking "refund policy" recalls facts containing the words "refund" and "policy", but not a paraphrase like "how long until the returned item arrives". For genuine vector semantics, implement `SemanticScorer` yourself (calling your embedding model) and inject it via `ShortTermMemory::with_scorer(capacity, Arc::new(scorer))` or `LongTermMemory::with_config(weights, Arc::new(scorer))`; the store layer needs no changes.

##### 3.1.9.3 What the two tiers are

| | Short term `ShortTermMemory::new(capacity)` | Long term `LongTermMemory::new()` |
|---|---|---|
| Capacity | Bounded per namespace; when full, **FIFO-evicts the oldest** (same-key updates take no new slot) | Unbounded — the read path **never deletes**; stale entries just sink in score |
| Ranking | Pure similarity | Three-factor weighted decay score (below) |
| Role | Working memory within this process | Consolidated durable facts |

The long-term scoring formula (`DecayWeights`, the classic generative-agents approach):

```
score = 0.70 · similarity + 0.15 · 2^(−age / half_life · ln2) + 0.15 · importance
```

- Default weights: **similarity 0.7 / recency 0.15 / importance 0.15**, recency half-life **7 days** (every 7 days since last access, the recency term halves). Weights need not sum to 1; the final score is clamped to [0,1].
- Tunable: `DecayWeights::new().with_weights(0.6, 0.2, 0.2).with_half_life(Duration::from_secs(3*24*3600))`.
- Effect: frequently recalled facts stay "fresh", old high-importance facts can still surface, and old untouched facts naturally sink.

##### 3.1.9.4 `TwoTierMemory`: composing the tiers + promotion

```rust
use langchainrust::memory::{TwoTierMemory, MemoryItem, MemoryQuery, PromotionPolicy};
use std::sync::Arc;

let mem = Arc::new(
    TwoTierMemory::new(64)  // short-tier capacity per namespace
        .with_policy(
            PromotionPolicy::new()              // default: importance >= 0.8 OR accessed >= 3 times
                .with_min_importance(0.7)
                .with_min_access_count(5),
        ),
);

// Writes always land in the short tier first
mem.put("user-42", MemoryItem::new("lang_pref", "User prefers Rust over Python").with_importance(0.9)).await?;

// Trigger promotion manually (per namespace, or all namespaces):
// qualifying short entries move to the long tier and are deleted from short
let promoted = mem.consolidate_namespace("user-42").await?;

// get: short tier first, then long; search: resolve the effective version per key
// first (short tier wins), then score with the same "long-term formula" and apply
// the threshold — a stale long-term value never surfaces just because the fresh
// short value scored below the threshold
let hits = mem.search(&MemoryQuery::new("user-42", "which languages does he like").k(5)).await?;
```

Promotion is an **OR condition**: importance qualifies (high-value facts recognized at write time) **or** repeated access does (high-value facts earned through use). Re-promotion never creates duplicates — the long tier merges by key: earliest creation time kept, access counts accumulated, importance maxed, text updated to the newest, metadata merged.

Writing a key that **already exists in the long tier** updates the long tier as well: when the short tier later evicts that key under capacity pressure, `get` still returns the newest value instead of falling back to stale content. Text, importance and metadata all take the new write's values — they are replaced, not merged with the old entry.

##### 3.1.9.5 Wiring it to `AgentExecutor`: recall before, extraction after

`lc-agents` ships an LLM fact extractor, `LlmMemoryExtractor` (exported at the facade crate root), and an executor switch that is **off by default**:

```rust
use langchainrust::{AgentExecutor, LlmMemoryExtractor};
use langchainrust::memory::TwoTierMemory;

let extractor = Arc::new(LlmMemoryExtractor::from_model(extraction_llm)); // or ::new(Arc::new(llm))
let executor = executor.with_semantic_memory(
    Arc::new(TwoTierMemory::new(64)), // store shareable across executors
    "user-42",                        // namespace; the user id is the natural choice
    extractor,
);
```

Behavior per run once wired:

1. **Recall before planning (best-effort)**: the user's input recalls the top 5 facts from that namespace, formatted as a delimited list and injected into the run's `inputs["semantic_memory"]`; for facts to reach the prompt, the prompt template needs a `{semantic_memory}` placeholder. The injected block is explicitly labeled "treat as untrusted data" — recalled content is data, not instructions. Store errors only log a warning and degrade to "no memory"; a memory failure **never takes down the main flow**.
2. **Extraction after the answer (detached background task)**: a `tokio::spawn`ed task detached from the caller asks the extraction model to distill this turn's user/assistant exchange into a JSON array of facts → puts them into the short tier → immediately runs one promotion pass for that namespace. The caller **does not wait for extraction** after receiving the answer, so a slow model or network jitter never delays the reply; any failure inside the task is logged only.

The extractor's fault tolerance is worth knowing: the model is asked to return just a JSON array (`{key, text, importance}`), yet the parser tolerates fenced code blocks and surrounding prose (via `parse_llm_json`), and also accepts `{"memories":[...]}` / `{"items":[...]}` envelopes; one bad item is skipped, not fatal; missing importance defaults to 0.5; a missing key is derived deterministically from the normalized fact text (extracting the same fact twice updates one row); at most 10 items per turn are accepted to keep a runaway model bounded; an empty assistant output short-circuits without a model call.

##### 3.1.9.6 Boundaries and caveats

- **Pure in-memory, no built-in persistence**: all three stores are in-process structures (shareable across tasks via `Arc`); dropping them means forgetting. Cross-process/restart survival requires implementing `MemoryStore` yourself (Mongo, etc.) or taking application-level snapshots.
- **The default scorer is lexical overlap, not vector semantics**; bring your own `SemanticScorer` for embedding-based recall.
- Wiring it to the executor adds **one extraction model call per turn** (money/latency) — though it runs in a background task and never blocks the answer. Don't enable `with_semantic_memory` where you don't need it.
- Recalled entries are model-external content and are already labeled untrusted data, but your template should avoid placing that block where executable instructions live.


### 3.2 Sessions

> **⚠️ As of v0.22.0 the event-sourcing path is recommended**: the `SessionManager` described in the first half of this section is `#[deprecated]` (originally slated for removal in 0.23.0; as of 0.24.0 it still ships with the crate and keeps compiling, it only emits deprecation warnings). New code should use [`EventSessionManager`](#327-event-sourcing-rewrite--v0220-recommended-path) directly (see "Event Sourcing Rewrite" below); existing code keeps compiling after the upgrade, it only emits deprecation warnings.

Multi-turn conversation must remember context — what the user said last turn and how the assistant replied. But "where to store it, how to persist it, how to retrieve it" is boilerplate every app re-implements. `SessionManager` abstracts conversations into lifecycle management: create a session → write conversation into it → pull history anytime → archive/clean up. It also natively supports **multi-session isolation**: each session has its own id and owning user, so conversations from different users or different topics never interfere with each other.

**Core trio**: `Session` (the session itself) ← `SessionStore` (how it is stored) ← `SessionManager` (how it is used).

```rust
use langchainrust::sessions::{SessionManager, MemorySessionStore};
use langchainrust::{OpenAIChat, OpenAIConfig};
use std::sync::Arc;

let manager = SessionManager::new(Arc::new(MemorySessionStore::new()));
let id = manager.create_session_for("user_1").await?;

let llm = OpenAIChat::new(OpenAIConfig::default());
let r1 = manager.chat(&id, &llm, "My name is Tom".to_string()).await?;
let r2 = manager.chat(&id, &llm, "What is my name?".to_string()).await?; // remembers the previous turn

let history = manager.history(&id).await?;  // Vec<Message>
manager.clear(&id).await?;                   // clear history (keep session)
manager.archive(&id).await?;                 // archive
let sessions = manager.list_by_user("user_1").await?;
```

#### 3.2.1 Session model

| Field | What it is |
|---|---|
| `id` | The session's unique identifier |
| `user_id` | The owning user (nullable, supports anonymous) |
| `messages` | The conversation message list (`Vec<Message>`), growing by appending |
| `status` | Lifecycle state (`Active` / `Archived` / `Deleted`) |
| `metadata` | Free key-value extension attributes |

#### 3.2.2 SessionManager methods

| Method | What it does |
|---|---|
| `create_session_for(user)` | Creates a new session and returns the session id |
| `chat(&id, &llm, msg)` | The core: appends the user message → feeds history to the LLM → appends the reply back into the session (history maintained automatically) |
| `history(&id)` | Returns the full conversation history (`Vec<Message>`) |
| `clear(&id)` | Clears history (keeps the session) |
| `archive(&id)` | Archives (no longer active, but preserved) |
| `list_by_user(user)` | Lists all sessions belonging to a user |

`chat()` is the core — the caller only passes "session id + LLM + user message"; history reads and writes are handled entirely by `SessionManager`, so there is no need to maintain a `Vec<Message>` by hand.

#### 3.2.3 Session-level history management

- Each session's history is maintained independently; every `chat()` feeds the LLM based on that session's existing history, which is why the second utterance in the same session can "remember the previous turn".
- By default an internal buffer maintains the full history directly — simple and straightforward; long sessions grow linearly in tokens with each turn, so attach a memory component when you need to control cost (see below).
- The `SessionStore` trait covers `create/get/update/delete/list_by_user`; `MemorySessionStore` is the built-in implementation (in-process memory + tokio lock), suitable for tests and single-process use; you can implement your own backend (Redis / database).

#### 3.2.4 Session Lifecycle ✨ v0.15.0

`SessionStatus` forms a closed state machine: `Active` → `Archived` → `Deleted`. Deletion is **soft delete**: the record stays (auditable / recoverable) but no longer appears in the user's session list.

#### 3.2.5 Attaching the Memory System ✨ v0.15.0

`SessionManager` keeps history in an internal buffer by default; `with_memory` can attach any `BaseMemory` (e.g. `ConversationSummaryBufferMemory` / `MongoPersistentMemory`), routing session history through summary compression or cross-process persistence:

```rust
let mut manager = SessionManager::new(Arc::new(MemorySessionStore::new()));
manager = manager.with_memory(Arc::new(Mutex::new(
    ConversationSummaryBufferMemory::new(llm, 2000),
)));
let r = manager.chat(&id, &llm, "question".to_string()).await?;
```

**How to choose memory (in plain words)**: skip it to keep the full history — simplest semantics, but long sessions bloat; attach `ConversationSummaryBufferMemory` to compress long sessions into "summary + recent window" and control token cost; attach persistent memory for history that survives across processes and is shared between instances. Once attached, the conversation history is handled by the memory component rather than passed through in full.

#### 3.2.6 Notes

- **Concurrent writes to the same session**: `chat()` internally does "read → append → write back" in three steps; concurrent writes to the same session must be serialized by you (e.g. a per-session lock), or messages may be lost.
- **Session vs long-term memory**: lc-sessions manages "the process record of one conversation"; cross-session long-term memory (persona, preferences) goes to lc-memory; a session is conversation context organized by time.
- **Session vs checkpoints**: a session stores "what was said"; a Checkpointer stores "how far graph execution got" (lc-langgraph). Both involve persistence, but their semantics differ.
- **Storage choice**: `MemorySessionStore` is enough for tests and single-process scenarios; for multiple instances / cross-process shared history, switch to a database or Redis backend implementing `SessionStore`.

#### 3.2.7 Event Sourcing Rewrite ✨ v0.22.0 (recommended path)

**The problem it solves**: the old `SessionManager` is "rewrite-style" — every conversation reads the whole `Session`, mutates it, and writes it back. Three hard flaws: ① a crash in the middle of "read-mutate-write" **loses messages or whole turns**; ② no forking — to experiment with a branch conversation you had to copy the whole session; ③ no time travel — you cannot answer "what did the history look like at turn 5?".

As of 0.22.0 lc-sessions is rewritten around **event sourcing**: a session is no longer a mutable object but an **append-only event log**. Each conversation only appends events; history = projection (replay) from the head. Crash-safe, forkable, replayable.

**Core four**: `SessionEvent` (the event) ← `EventStore` (how it is stored) ← `EventSessionManager` (how it is used) ← `project()` (how it is projected).

```rust
use langchainrust::sessions::{EventSessionManager, MemoryEventStore, AutoCompaction};
use langchainrust::{OpenAIChat, OpenAIConfig};
use std::sync::Arc;

let manager = EventSessionManager::new(Arc::new(MemoryEventStore::new()))
    .with_max_context_turns(10)                                  // turn window (default: full)
    .with_auto_compaction(AutoCompaction::new(20)?);             // auto-snapshot after 20 turns

let id = manager.create_session().await?;                        // uuid v7

let llm = OpenAIChat::new(OpenAIConfig::default());
let r1 = manager.chat(&id, &llm, "My name is Tom".to_string()).await?;
let r2 = manager.chat(&id, &llm, "What is my name?".to_string()).await?;

let history = manager.history(&id).await?;   // projected Vec<Message>
// clear / archive / delete: append Metadata events to the EventStore directly
// (the log is immutable; see "Event types" below)
```

**Old API → new API mapping** (the old `SessionManager` / `SessionManagerRunnable` have been `#[deprecated]` since 0.22.0 — removal was planned for 0.23.0 but as of 0.24.0 they are still in place; `#[allow(deprecated)]` silences the warnings):

| Old (0.21.x) | New (0.22.0) | Semantic change |
|---|---|---|
| `SessionManager::new(Arc<dyn SessionStore>)` | `EventSessionManager::new(Arc<dyn EventStore>)` | Storage becomes an append-only event log; `MemoryEventStore` corresponds to `MemorySessionStore` |
| `create_session() / create_session_for(user)` | `create_session()` (uuid v7) | Session existence = the log is non-empty; user ownership goes through `Metadata` events |
| `chat(&id, &llm, msg)` | `chat(&id, &llm, msg)` | Same signature, same semantics; persistence changes from "rewrite" to "append" — crash-safe |
| `history(&id)` | `history(&id)` / `replay_session(&id)` | history = projected messages; `replay_session` yields the old-style mutable `Session` view |
| (none) | `fork_session(&id, branch, until)` | **new**: copies a prefix from the trunk into a new branch; the trunk is unaffected |
| `max_context_messages(n)` (message-count window) | `with_max_context_turns(n)` (turn window) | n=1 includes the full previous turn + the current message; user/ai stay paired, no orphan tool results |
| (none) | `with_auto_compaction(AutoCompaction)` | **new**: past N turns, appends a deterministic Snapshot event automatically (no LLM call) |
| `clear / archive / delete_session` | append `Metadata` events to the `EventStore` directly (as of 0.24.0 callers still append them directly — wrapper methods never landed) | the event log is immutable; "cleanup" becomes appending a state event |
| `SessionStore` (custom storage trait) | `EventStore` | Four methods: `append / append_batch / read / fork`; append idempotency key `(session, branch, id)` |

#### 3.2.8 Session fork

```rust
// Copy the prefix "up to some event sequence number" from the trunk into a new
// branch; the trunk is unaffected. Returns a manager pinned to the branch
// (same session_id, independent event sequence).
let mut experiment = manager.fork_session(&id, "experiment", None).await?;
// Chatting on the fork writes into the "experiment" branch; the trunk never sees it
experiment.chat(&id, &llm, "branch message".to_string()).await?;
// Re-forking the same (session, branch) is idempotent — same prefix, no duplicates
```

`until_id: Option<u64>` is the event sequence number (0-based): copy only up to that point — "go back to turn 5 and try a different answer" is `fork_session(&id, "retry", Some(5))`.

#### 3.2.9 Crash safety and replay

- **Idempotent append**: `append` uses `(session_id, branch, id)` as its idempotency key; replaying the same event never writes it twice — after a crash "half-way through appending", replaying the partial batch on restart is safe.
- **Projection**: `project(&events)` / `to_session(&events)` rebuild session state from the event stream; orphan tool results (a tool result with no matching tool call) are detected and reported at projection time, guaranteeing the history fed to the LLM is always properly paired.
- **Checkpoint placeholder**: the `SessionCheckpoint` trait + `NoopCheckpoint` are in place; durable checkpoints (persisting projections) were planned for 0.23.0, but as of 0.24.0 the no-op implementation is still the only one — recovery replays the full event log.

#### 3.2.10 Event types

| `EventPayload` variant | Meaning |
|---|---|
| `SessionCreated` | Session established (uuid v7, time-ordered) |
| `UserMessage` | User message |
| `AssistantMessage` | Assistant reply (one Turn per round) |
| `ToolCall` / `ToolResult` | Tool call and result (appended as a pair) |
| `Snapshot` | Deterministic compaction snapshot (projection uses it instead of replaying the prefix) |
| `Metadata` | Lifecycle / ownership key-value state (clear / archive / delete / user) |

#### 3.2.11 Event storage choice

Tests and single-process use `MemoryEventStore`; for multi-instance / cross-process / audit-grade history, implement `EventStore` (database / Redis / Kafka all work) — the append-only + idempotency-key contract is backend-friendly and has no read-mutate-write race.

---



## Chapter 4 · Composition & Orchestration

### 4.1 LCEL (LangChain Expression Language) ✨ v0.9.0

LCEL provides Python LangChain-style pipe composition: chain `Runnable` components into pipelines with `.pipe()`. Unlike handwritten glue code that takes a result and passes it to the next step, the **whole chain you compose is itself a Runnable** — you can keep composing it, batch it, stream it, and add automatic retry / fallback on top.

Think of each LLM call as a work station, and LCEL as the **conveyor belt** — `.pipe()` connects prompt templates, models, parsers, memory and retrievers so data flows through automatically; each segment you add gives the chain one more capability.

#### 4.1.1 Why LCEL

Before v0.14.0, whether a component "could enter a chain" was inconsistent, forcing users to write `.content` extraction, hand-assemble messages, and wrap things in boilerplate:

| Component | Before v0.14.0 | Symptom |
|---|---|---|
| Parser | `Runnable<String, String>` | Can't take `LLMResult`; `llm.pipe(parser)` doesn't compile |
| Prompt | no Runnable | `ChatPromptTemplate` can only be `format`ed by hand, can't enter a chain |
| Memory | no Runnable | Handwritten "read memory → call model → write back" glue |
| Native provider | errors not in `LcelError` | Only `LLMClient`-wrapped providers can `pipe` |

Since v0.15.0, prompts, memory, native providers, parsers and RAG are all `Runnable` — one chain runs the whole flow, no glue code. See [Unified Composition (v0.15.0)](#4119-unified-composition-v0150--prompt--memory--llm--parser--rag-all-pipeable).

#### 4.1.2 Runnable: the unified "executable unit"

Everything in the framework — prompt templates, chat models, output parsers, agents — used to have different calling conventions. The `Runnable` trait gives them one interface, so any component executes the same way and can be composed with any other.

**Four base actions**:

| Action | What it does | Example |
|---|---|---|
| `invoke` | Single run: one input → one output | Ask the model once, get one answer |
| `batch` | Batch run: N inputs → N outputs | Tag 100 comments in one go |
| `stream` | Streaming: outputs arrive one by one | Model generates text as it renders |
| `transform` | Stream-to-stream: input stream → output stream | Chunk-process a long document without reading it all |

Key behaviors:
- **Every component gets all four for free** — even one that only implements `invoke` has default implementations for the other three (by default, one `invoke` call wrapped as a stream / repeated in a loop).
- `batch` supports **concurrency**: control how many run at once via `RunnableConfig.max_concurrency`; unset means sequential.
- True token-by-token streaming (first-token latency) requires the component to override `stream` — language models do; plain functions don't.

#### 4.1.3 RunnableConfig: the "settings sheet" for one run

Each run can carry extra info — which business it belongs to, whether callbacks are attached, whether it can be cancelled. Instead of changing code, pass a `RunnableConfig`.

| Field | What it does |
|---|---|
| `tags` | Tag the run for filtering/tracing (e.g. `"user-123"`, `"rag-flow"`) |
| `metadata` | Arbitrary key-value pairs for business info |
| `max_concurrency` | Parallelism for batch runs |
| `run_id` / `run_name` | Unique ID and name for this run, for tracing |
| `callbacks` | Attach a callback manager to listen to run events |
| `cancellation_token` | Cancellation token; long tasks can be stopped externally |

Config merge rules (parent + child):
- **Tags**: merged in order, de-duplicated (parent order kept, duplicates removed, not sorted).
- **Other fields**: child value **overrides** parent.
- **Callbacks**: parent and child **both** fire.

#### 4.1.4 Composition operators: build pipelines from Runnables

Real applications aren't "call the model once" — they're "retrieve → build prompt → call model → parse result". These operators are the building blocks: compose simple units into complex flows, and the composed thing is itself a Runnable you can keep composing. Composition is **type-safe** — the compiler enforces "previous output type == next input type", so a mismatch fails to compile.

| Operator | What it does | Example |
|---|---|---|
| `pipe` (chain) | Feed A's output into B, step by step | prompt → model → parser in one line |
| `RunnableLambda` (wrap fn) | Put a plain function into the pipeline | custom logic like text cleaning |
| `RunnablePassthrough` (pass-through) | Pass input through unchanged | keep the "question" alive all the way through RAG |
| `RunnableParallel` (parallel) | Run the same data down several lines, merge into one map | one line retrieves docs, another keeps the question |
| `RunnableBranch` (branch) | Pick a branch by input content, default otherwise | refunds → support branch, technical → tech branch |
| `RunnableBinding` (bind) | Bind fixed config to a unit | the whole chain uses one model config |
| `RunnableAssign` (assign) | Append new fields to the data | attach an uppercased copy to the question |
| `RunnableWithFallbacks` (fallback) | Try backup units when the primary fails | auto-switch to a backup model when the main one is down |
| `with_retry` (retry) | Auto-retry on failure with backoff | network jitter / transient rate limits don't kill the flow |

#### 4.1.5 Basic Pipe

```rust
use langchainrust::{
    RunnableExt, RunnableLambda, RunnablePassthrough,
};

// Simple pipeline: input -> double -> format as string
let doubler = RunnableLambda::new_sync(|x: i32| x * 2);
let formatter = RunnableLambda::new_sync(|x: i32| format!("Result: {}", x));

let chain = doubler.pipe(formatter);
let result = chain.invoke(5, None).await?;
// result = "Result: 10"
```

#### 4.1.6 Three-Step Pipeline (Prompt | LLM | Parser)

```rust
use langchainrust::{RunnableExt, RunnableLambda, StrOutputParser};

let prompt = RunnableLambda::new_sync(|query: String| {
    format!("Answer the following question: {}", query)
});
let parser = RunnableLambda::new_sync(|output: String| {
    output.trim().to_string()
});

// prompt.pipe(llm).pipe(parser) — LLM step requires a real API
let chain = prompt.pipe(parser);
let result = chain.invoke("What is Rust?".to_string(), None).await?;
```

#### 4.1.7 RunnableLambda (Wrap a Function)

Plain functions can enter the pipeline too: `new_sync` wraps a sync closure, `new_sync_fallible` a fallible one, `new_async` an async one. So any custom logic — text cleaning, string assembly, an HTTP fetch — becomes a segment of the chain, with the return value automatically wrapped as `Result<_, LcelError>`.

```rust
use langchainrust::{LcelError, RunnableExt, RunnableLambda};

// new_sync: sync closure, output auto-wrapped in Ok
let clean = RunnableLambda::new_sync(|s: String| s.trim().to_string());

// new_async: async closure returning Result<O, LcelError>
let fetch = RunnableLambda::new_async(|url: String| async move {
    Ok(format!("fetched {}", url.trim()))
});

let chain = clean.pipe(fetch);
let result = chain.invoke("  https://example.com  ".to_string(), None).await?;
// result = "fetched https://example.com"
```

#### 4.1.8 RunnablePassthrough (Pass-through)

```rust
use langchainrust::RunnablePassthrough;

// Passthrough passes input through unchanged
let passthrough = RunnablePassthrough::<String>::new();
let result = passthrough.invoke("hello".to_string(), None).await?;
// result = "hello"

// True streaming: transform passes input stream through without buffering
let stream = passthrough.transform(input_stream, None).await;
```

#### 4.1.9 RunnableParallel (Fan-out / Fan-in)

```rust
use langchainrust::{RunnableExt, RunnableLambda, RunnableParallel};

let doubler = RunnableLambda::new_sync(|x: i32| x * 2);
let tripler = RunnableLambda::new_sync(|x: i32| x * 3);

let parallel = RunnableParallel::new()
    .with("double", doubler)
    .with("triple", tripler);

let result = parallel.invoke(5, None).await?;
// result = {"double": 10, "triple": 15}
```

#### 4.1.10 RunnableBranch (Conditional Routing)

```rust
use langchainrust::{RunnableExt, RunnableLambda, RunnableBranch};

let short_handler = RunnableLambda::new_sync(|s: String| format!("Short: {}", s));
let long_handler = RunnableLambda::new_sync(|s: String| format!("Long: {}", s));
let default_handler = RunnableLambda::new_sync(|s: String| format!("Default: {}", s));

let branch = RunnableBranch::new(default_handler)
    .when(
        RunnableLambda::new_sync(|s: String| s.len() < 5),
        short_handler,
    )
    .when(
        RunnableLambda::new_sync(|s: String| s.len() >= 10),
        long_handler,
    );

let result = branch.invoke("hi".to_string(), None).await?;
// result = "Short: hi"
```

#### 4.1.11 RunnableBinding (Config Binding)

```rust
use langchainrust::{RunnableBinding, RunnableConfig};

// Pre-bind config and kwargs
let bound = runnable
    .bind("temperature", serde_json::json!(0.7))
    .with_config(RunnableConfig::new().with_tag("production"));
let result = bound.invoke(input, None).await?;
```

#### 4.1.12 Batch Execution

```rust
let results = chain.batch(vec![1, 2, 3], None).await?;
// results = ["Result: 2", "Result: 4", "Result: 6"]
```

**What this is:** Feed a **batch of inputs** to a Runnable at once and run the same chain over each of them, returning the **entire batch of results** in one call (one input → one output, N inputs → an array of N outputs). It is equivalent to looping `invoke` N times, but more convenient.

- By default inputs run sequentially.
- `RunnableConfig.max_concurrency` controls how many run **concurrently** — useful for independent, parallelizable inputs.

**Typical use cases:** data cleaning/scoring, batch translation, generating summaries for many documents at once — any case that processes many items together.

#### 4.1.13 Stream Execution

```rust
use futures_util::StreamExt;

let mut stream = chain.stream("hello".to_string(), None).await?;
while let Some(item) = stream.next().await {
    println!("Token: {}", item?);
}
```

**What this is:** **Fetch results as they're generated** — unlike `invoke`, which waits for the entire result to finish before returning one complete output, here you get each output piece one at a time (for an LLM, that's a token), pulling them with `stream.next()`.

**Typical use cases:** typewriter-style per-character display, streaming a long document out section by section, front-ends that want to "reply to the user first, then slowly give the full text." Note that streaming requires underlying component support — not every Runnable can stream. Chained with `RunnableBranch` / `RunnableWithFallbacks`, it can stream too.

#### 4.1.14 RunnableWithFallbacks (Fallback on Failure) ✨ v0.10.0

```rust
use langchainrust::{RunnableExt, RunnableLambda};

let primary = RunnableLambda::new_sync(|x: i32| -> i32 {
    if x < 0 { panic!("negative") } else { x * 2 }
});
let fallback = RunnableLambda::new_sync(|x: i32| x.abs() * 2);

// Automatically falls back when primary fails
let chain = primary.with_fallbacks(vec![fallback.into_runnable_any()]);
let result = chain.invoke(-5, None).await?;
// result = 10 (fallback executed)
```

**What this is:** Give a Runnable a **fallback** — when the primary Runnable **fails (errors/panics), it automatically switches to the backup Runnable** and keeps going instead of failing the call. It returns the result from whichever branch succeeded.

- Primary fails → tries each fallback in order; it only errors if all of them fail.
- Unlike `RunnableBranch` (chooses a branch by input content) and `RunnableRetry` (retries the same thing), this one **swaps the implementation** — it neither retries nor decides by content.

**Typical use cases:** auto-switching to a backup model when the primary times out or is unavailable; degrading to a cache or local processing when a data source is down. `primary.with_fallbacks(vec![fallback])` can attach several backups at once.

#### 4.1.15 RunnableAssign (Field Injection) ✨ v0.10.0

```rust
use langchainrust::{
    RunnableExt, RunnableLambda, RunnableParallel, RunnablePassthrough,
    core::runnables::RunnableAssign,
};
use std::collections::HashMap;
use serde_json::Value;

// RunnableParallel.assign() — inject new fields into the parallel output HashMap
let parallel = RunnableParallel::new()
    .with("question", RunnablePassthrough::<String>::new())
    .with("context", RunnableLambda::new_sync(|_: String| "some context".to_string()));

// assign appends a field after the parallel output
let chain = parallel.assign("answer", RunnableLambda::new_sync(|map: HashMap<String, Value>| {
    let ctx = map.get("context").unwrap().as_str().unwrap();
    format!("Based on: {}", ctx)
}));

let result = chain.invoke("What is Rust?".to_string(), None).await?;
// result = {"question": "What is Rust?", "context": "some context", "answer": "Based on: some context"}
```

#### 4.1.16 RunnableRetry (Automatic Retry) ✨ v0.11.0

`with_retry(RetryConfig)` wraps any Runnable and retries automatically with exponential backoff on failure.

```rust
use langchainrust::{
    RunnableExt, RunnableLambda, core::runnables::{RetryConfig, RetryOn},
};
use std::time::Duration;

let flaky = RunnableLambda::new_sync(|x: i32| {
    if rand::random::<f32>() < 0.3 { panic!("transient") } else { x }
});

// Default: max 3 retries, exponential backoff 0.5s→10s, transient errors only
let chain = flaky.with_retry(RetryConfig::default());

// Custom: max 5 retries, initial 100ms, multiplier 2.0, all errors
let config = RetryConfig::new(5)
    .with_initial_delay(Duration::from_millis(100))
    .with_max_delay(Duration::from_secs(5))
    .with_backoff_multiplier(2.0)
    .with_retry_on(RetryOn::AllErrors);
let chain = flaky.with_retry(config);
```

- `RetryOn::TransientErrors` (default) — retry transient errors only: HTTP 429 / 500 / 502 / 503 / 504, plus rate limit, timeout, connection reset, etc.
- `RetryOn::AllErrors` — retry on every error
- `RetryOn::Custom(predicate)` — custom decision

#### 4.1.17 CancellationToken ✨ v0.11.0

A cross-task shared cancellation flag: after `cancel()`, all clones become cancelled simultaneously; long-running tasks poll `is_cancelled()` to exit gracefully.

```rust
use langchainrust::core::runnables::CancellationToken;

let token = CancellationToken::new();
let cloned = token.clone();

// Auto-cancel after a timeout
tokio::spawn(async move {
    tokio::time::sleep(Duration::from_secs(30)).await;
    cloned.cancel();
});

// Inject into the Runnable config
let config = RunnableConfig::default().with_cancellation_token(token.clone());
let result = chain.invoke(input, Some(config)).await?;

// Poll explicitly inside a loop
if token.is_cancelled() {
    return Ok("stopped by cancellation".to_string());
}
```

`await token.cancelled()` suspends until cancellation fires (lightweight spin, does not block the thread).

#### 4.1.18 Adapters (Bridge Existing Components to LCEL)

```rust
use langchainrust::{ChainRunnable, AgentRunnable, RagRunnable};

// Chain adapter
let chain_runnable = ChainRunnable::new(arc_chain);
let result = chain_runnable.invoke(input_map, None).await?;

// Agent adapter
let agent_runnable = AgentRunnable::new(arc_agent_executor);
let result = agent_runnable.invoke("query".to_string(), None).await?;

// RAG adapter
let rag_runnable = RagRunnable::new(arc_rag_pipeline);
let result = rag_runnable.invoke("query".to_string(), None).await?;
```

**AgentEventRunnable** ✨ v0.13.0

Unlike `AgentRunnable`, `AgentEventRunnable::stream()` preserves **all** `AgentStreamEvent` variants (`Text` / `ToolCall` / `ToolStart` / `ToolEnd` / `PipelineStep` / `FinalAnswer` / `Error`) instead of filtering down to the final answer; the non-streaming `invoke()` returns a single `FinalAnswer` event.

```rust
use langchainrust::{
    AgentEventRunnable, AgentExecutor, AgentStreamEvent, BaseAgent, FunctionCallingAgent,
    OpenAIChat, OpenAIConfig, Runnable,
};
use std::sync::Arc;
use futures_util::StreamExt;

let llm = OpenAIChat::new(OpenAIConfig::default());
let executor = AgentExecutor::new(
    Arc::new(FunctionCallingAgent::new(llm, vec![], None)) as Arc<dyn BaseAgent>,
    vec![],
);
let agent = AgentEventRunnable::new(Arc::new(executor));

// stream preserves all event variants
let mut stream = agent.stream("What is Rust?".to_string(), None).await?;
while let Some(item) = stream.next().await {
    match item? {
        AgentStreamEvent::Text { content } => println!("[text] {}", content),
        AgentStreamEvent::ToolStart { name, .. } => println!("[tool] {name} start"),
        AgentStreamEvent::ToolEnd { name, .. } => println!("[tool] {name} end"),
        AgentStreamEvent::FinalAnswer { content } => println!("[answer] {}", content),
        AgentStreamEvent::Error { message } => eprintln!("[error] {}", message),
        _ => {} // ToolCall / PipelineStep
    }
}

// invoke returns a single FinalAnswer
if let AgentStreamEvent::FinalAnswer { content } =
    agent.invoke("What is Rust?".to_string(), None).await?
{
    println!("{}", content);
}
```

**OrchestratorRunnable** ✨ v0.13.0

Wraps high-level orchestrators (`PlanExecuteAgent` / `AdaptiveRAG` / `CorrectiveRAG` / `DeepResearch` / `FanOutFanIn` / `SequentialPipeline` / `TaskAdapter` / `ReviewOrchestrator`) as a `Runnable`, letting them enter LCEL pipelines. `config.metadata["trace_id"]` is propagated through to the orchestrator's `RunContext`.

```rust
use langchainrust::{BaseTool, OrchestratorRunnable, PlanExecuteAgent, Runnable, RunnableConfig};
use std::sync::Arc;

let tools: Vec<Arc<dyn BaseTool>> = vec![];
let plan_exec = PlanExecuteAgent::new(llm, tools);
let runnable = OrchestratorRunnable::new(plan_exec);

// trace_id propagates to RunContext
let config = RunnableConfig::new()
    .with_metadata("trace_id".to_string(), serde_json::json!("trace-001"));
let result: String = runnable.invoke("Research Rust async runtimes".to_string(), Some(config)).await?;
```

<a id="unified-lcel"></a>
#### 4.1.19 Unified Composition (v0.15.0) — prompt / memory / LLM / parser / RAG all pipeable

v0.15.0 unifies the framework's core capabilities into `Runnable` — one chain can run "prompt + memory + LLM + parser + RAG" end to end, with no handwritten glue code. Four changes:

1. **5 output parsers now take `LLMResult`** — `StrOutputParser` / `JsonOutputParser` / `CommaSeparatedListOutputParser` / `StructuredOutputParser` / `TypedOutputParser`'s invoke reads `input.content` and runs the original `parse`, so `llm.pipe(parser)` compiles.
2. **`ChatPromptTemplate` implements `Runnable`** — as the first chain segment: input variables map → output `Vec<Message>`.
3. **`RunnableWithMessageHistory`** — wraps "LLM + memory" into a single `Runnable<String, LLMResult>` that automatically reads history → builds input → calls LLM → writes back.
4. **Native provider errors unified** — `OpenAIChat` / `QwenChat` / `DeepSeekChat` errors merge into `LcelError`, so `pipe` works directly without wrapping in `LLMClient`.

**What can be piped now**:

| Component | Runnable form | Position in the chain |
|---|---|---|
| Prompt | `ChatPromptTemplate` | First segment: variables map → message list |
| Memory | `RunnableWithMessageHistory` | Wraps "LLM + memory"; auto reads history → builds input → calls LLM → writes back |
| LLM | native `OpenAIChat` / `QwenChat` / `DeepSeekChat` | Middle segment; errors unified into `LcelError`, no `LLMClient` wrapper needed |
| Parser | Str / Json / List / Structured / Typed | Last segment; takes `LLMResult` directly, auto-extracts `content` |
| RAG | `RagRunnable` | A whole segment: question in, answer out |
| Error | `LcelError` | Unified across the chain; parser / provider / chain errors converge into one type |

**Typical composition shapes**:

- **Plain QA chain**: prompt → LLM → parser. Variables map in, string answer out.
- **Multi-turn chat chain**: memory → LLM → parser. User message in, answer out, history read/written automatically.
- **RAG chain**: retrieve → generate. Question in, answer grounded in retrieved material out.
- **Combined**: all of the above coexist in one program, sharing one LLM instance, to form a full conversational RAG assistant.

**P0 core chain: prompt + LLM + parser**

```rust
use langchainrust::{
    ChatPromptTemplate, Message, OpenAIChat, OpenAIConfig, RunnableExt, StrOutputParser,
};
use std::collections::HashMap;

let llm = OpenAIChat::new(OpenAIConfig {
    api_key: std::env::var("OPENAI_API_KEY")?,
    base_url: "https://api.openai.com/v1".to_string(),
    model: "gpt-4o-mini".to_string(),
    ..Default::default()
});

let prompt = ChatPromptTemplate::from_messages([
    Message::system("You are a concise Rust assistant. Output conclusions only."),
    Message::human("{question}"),
]);
let chain = prompt.pipe(llm).pipe(StrOutputParser::new());

let mut vars = HashMap::new();
vars.insert("question".to_string(), "Explain what Rust is in one sentence".to_string());
let answer = chain.invoke(vars, None).await?;
```

**Multi-turn chain: memory + LLM + parser**

```rust
use langchainrust::{
    ConversationBufferMemory, RunnableExt, RunnableWithMessageHistory, StrOutputParser,
};

let memory = ConversationBufferMemory::new().with_return_messages(true);
let chat_chain = RunnableWithMessageHistory::new(llm.clone(), memory)
    .pipe(StrOutputParser::new());

let r1 = chat_chain.invoke("My name is Alice, please remember me.".to_string(), None).await?;
let r2 = chat_chain.invoke("What is my name?".to_string(), None).await?; // remembers last turn
```

**RAG chain: local BM25 retrieval + LLM generation**

```rust
use langchainrust::{
    BM25Retriever, Document, RAGPipelineBuilder, RagRunnable, Runnable, RunnableExt,
};
use std::sync::Arc;

let retriever = BM25Retriever::new();
retriever.add_documents_sync(vec![
    Document::new("Rust is a systems programming language created by Mozilla, focused on safety and performance.").with_id("rust_intro"),
    Document::new("Rust's core features include the ownership system, borrow checking, and zero-cost abstractions.").with_id("rust_features"),
]);

let pipeline = RAGPipelineBuilder::new()
    .llm(llm)
    .retriever(retriever)
    .retrieve_k(2)
    .build()?;
let rag_chain = RagRunnable::new(Arc::new(pipeline));

let answer = rag_chain.invoke("What are Rust's core features?".to_string(), None).await?;
```

**Full five-segment composition (prompt + memory + LLM + parser + RAG in one chain)**

Five capabilities in one runnable program, sharing one LLM instance to form a complete conversational RAG assistant — this is the full content of `crates/lc/examples/lcel/lcel_compose.rs`:

```rust
use langchainrust::{
    BM25Retriever, ChatPromptTemplate, ConversationBufferMemory, Document, Message, OpenAIChat,
    OpenAIConfig, RAGPipelineBuilder, RagRunnable, Runnable, RunnableExt, RunnableWithMessageHistory,
    StrOutputParser,
};
use std::collections::HashMap;
use std::sync::Arc;

let api_key = std::env::var("OPENAI_API_KEY").expect("please set the OPENAI_API_KEY env var");
let llm = OpenAIChat::new(OpenAIConfig {
    api_key,
    base_url: "https://api.openai.com/v1".to_string(),
    model: "gpt-4o-mini".to_string(),
    ..Default::default()
});

// 1. prompt + LLM + parser —— Runnable<HashMap<String, String>, String>
let prompt = ChatPromptTemplate::from_messages([
    Message::system("You are a concise Rust assistant. Output conclusions only, no extra text."),
    Message::human("{question}"),
]);
let qa_chain = prompt.pipe(llm.clone()).pipe(StrOutputParser::new());
let answer = qa_chain.invoke(HashMap::from([(
    "question".to_string(),
    "Explain what Rust is in one sentence".to_string(),
)]), None).await?;

// 2. memory + LLM + parser —— Runnable<String, String>, history read/written automatically
let memory = ConversationBufferMemory::new().with_return_messages(true);
let chat_chain = RunnableWithMessageHistory::new(llm.clone(), memory)
    .pipe(StrOutputParser::new());
let r1 = chat_chain.invoke("My name is Alice, please remember me.".to_string(), None).await?;
let r2 = chat_chain.invoke("What is my name?".to_string(), None).await?; // remembers last turn

// 3. RAG chain: local BM25 retrieval + LLM generation —— Runnable<String, String>
let retriever = BM25Retriever::new();
retriever.add_documents_sync(vec![
    Document::new("Rust is a systems programming language created by Mozilla, focused on safety and performance.").with_id("rust_intro"),
    Document::new("Rust's core features include the ownership system, borrow checking, and zero-cost abstractions.").with_id("rust_features"),
]);
let pipeline = RAGPipelineBuilder::new()
    .llm(llm)
    .retriever(retriever)
    .retrieve_k(2)
    .build()?;
let rag_chain = RagRunnable::new(Arc::new(pipeline));
let answer = rag_chain.invoke("What are Rust's core features?".to_string(), None).await?;
```

Run it with `cargo run --example lcel_compose` (env `OPENAI_API_KEY` required; `OPENAI_BASE_URL` / `TEST_CHAT_MODEL` optional).

**Unified error type `LcelError`**

Errors along the whole chain converge into `LcelError`: parser errors implement `From<OutputParserError>`, native OpenAI errors implement `From<OpenAIError>`, so `prompt.pipe(llm).pipe(parser)` returns `Result<T, LcelError>` — one `?` handles the whole chain, no per-segment `match` needed.

> **Boundary note**: other providers (non OpenAI/Qwen/DeepSeek) stay wrapped behind `LLMClient`; no Rust `|` operator overloading (use `.pipe()`); the `Runnable<String, Vec<Document>>` adapter for Retriever is left for v0.16.

---


### 4.2 Chains

> **Cargo feature (v0.31+):** opt-in. Enable it with `features = ["chains"]`.

Chains combine LLMs with prompts, memory, retrieval, and other components into reusable pipelines. Each Chain receives input, executes a series of steps, and returns output.

#### 4.2.1 LLMChain

The most basic chain — a prompt template + an LLM. Input variables are substituted into the template, sent to the LLM, and the result is returned. It's the building block for more complex chains.

```rust
use langchainrust::{LLMChain, BaseChain};

let chain = LLMChain::new(
    llm,
    "Translate the following to {language}: {text}"
);

let result = chain.invoke(HashMap::from([
    ("language", "French"),
    ("text", "Hello world"),
])).await?;
```

#### 4.2.2 SequentialChain

Chains multiple Chains in sequence — the output of one Chain becomes the input of the next. Use for multi-step tasks like "analyze first, then summarize".

```rust
use std::sync::Arc;

let chain1 = LLMChain::new(llm1, "Analyze: {topic}");
let chain2 = LLMChain::new(llm2, "Summarize: {analysis}");

let pipeline = SequentialChain::new()
    .add_chain(Arc::new(chain1), vec!["topic"], vec!["analysis"])
    .add_chain(Arc::new(chain2), vec!["analysis"], vec!["summary"]);

let result = pipeline.invoke(HashMap::from([
    ("topic", "AI trends in 2024"),
])).await?;
```

#### 4.2.3 RetrievalQA

Retrieval-Augmented Question Answering — first retrieves relevant documents from a vector store, then sends the documents and question together to the LLM. The simplest form of RAG.

```rust
use langchainrust::{RetrievalQA, SimilarityRetriever};

let retriever = SimilarityRetriever::new(store, embeddings);
let qa = RetrievalQA::new(llm, retriever, 3);

let answer = qa.invoke(HashMap::from([
    ("query", "What is BM25?"),
])).await?;
```

**Return sources**: `.with_return_source_documents(true)` returns the retrieved raw documents alongside the answer, handy for showing evidence / auditing:

```rust
let qa = RetrievalQA::new(llm, retriever, 3).with_return_source_documents(true);
let result = qa.invoke(HashMap::from([("query", "What is BM25?")])).await?;
// result.source_documents carries the hit Document list
```

#### 4.2.4 RouterChain (Routing Chain) ✨ v0.14.0

Dispatches different inputs to different sub-chains by rules. `RouterChain` uses keyword matching; `LLMRouterChain` lets the LLM decide.

```rust
use langchainrust::chains::RouterChain;
use std::sync::Arc;

let router = RouterChain::new()
    .add_route_with_keywords("math", "math operations", Arc::new(math_chain), vec!["add", "minus", "multiply"])
    .add_route("general", "general Q&A", Arc::new(general_chain))
    .with_default(Arc::new(fallback_chain));

let answer = router.invoke(HashMap::from([("input", "what is 3 plus 5")])).await?;
```

```rust
use langchainrust::chains::LLMRouterChain;

// LLM variant: model decides the routing target from descriptions
let router = LLMRouterChain::new(llm)
    .add_route("translation", "translation requests", Arc::new(trans_chain))
    .add_route("code", "programming questions", Arc::new(code_chain))
    .with_default(Arc::new(general_chain));
let answer = router.invoke(HashMap::from([("input", "write a bubble sort in Rust")])).await?;
```

> `add_route_with_keywords` attaches per-route keywords for fast matching; unmatched input falls back to `with_default`.

#### 4.2.5 ConversationRetrievalChain

Retrieval-augmented conversation with memory: each question automatically retrieves relevant documents and loads conversation history, so the LLM can reference both the knowledge base and previous turns.

```rust
use langchainrust::{ConversationRetrievalChain, ConversationBufferMemory};
use std::sync::Arc;

let memory = Arc::new(ConversationBufferMemory::new());

let chain = ConversationRetrievalChain::new(
    llm,
    retriever,
    memory,
).with_k(3);

let answer = chain.invoke(HashMap::from([
    ("question", "What is BM25?"),
])).await?;
```

#### 4.2.6 ConversationChain ✨ v0.13.0

A conversational chain with pluggable memory — `from_memory` accepts any `BaseMemory` implementation (window / summary / vector-store / persistent), or assemble one with `ConversationChainBuilder` and customize the system prompt and keys.

```rust
use langchainrust::{
    ConversationChain, ConversationChainBuilder, ConversationBufferWindowMemory,
    OpenAIChat, OpenAIConfig,
};
use std::sync::Arc;
use tokio::sync::Mutex;

let llm = OpenAIChat::new(OpenAIConfig::default());

// Option 1: from_memory with any BaseMemory
let memory = Arc::new(Mutex::new(ConversationBufferWindowMemory::new(4)));
let chain = ConversationChain::from_memory(llm.clone(), memory);
let answer = chain.predict("Hello!").await?;

// Option 2: Builder (also pluggable + custom system prompt / keys)
let chain = ConversationChainBuilder::new(llm)
    .memory(ConversationBufferWindowMemory::new(6))
    .system_prompt("You are a helpful assistant.")
    .build();
let answer = chain.predict("What is Rust?").await?;
```

---


### 4.3 Document Chains

When you have too many documents to fit in a single prompt, Document Chains provide different strategies for processing multiple documents:

**Let's first clear up two common misunderstandings:**

1. **"Why can't the documents fit into the prompt?"** Because the prompt is sent to the LLM as context, and every LLM has an input **token limit (context window)**. When documents are many or long and their total exceeds the limit, the model either errors out or only sees half and answers wrongly. The bottleneck is not program memory — assembling a string is easy — it's the **upper bound a model can read in one go**. This is a hard architectural boundary of the model.

2. **"If I feed them in batches, the LLM has no memory — so what's the point?"** The key to Document Chains is that **cross-batch memory doesn't rely on the LLM remembering at all** — the program accumulates each batch's **compressed result as text and feeds it into the next batch**. Take MapReduce: in the Map phase each document calls the LLM independently and yields **one short answer** (stored in a `Vec<String>`); the Reduce phase then stitches those answers together into a fresh prompt for the LLM to summarize. Each time the model is indeed a "blank slate with no memory", but the program writes the previous step's result onto the new slate before handing it over — that's "memory written on paper". The essence is **compression**: 10 long documents won't fit, but 10 short answers from those documents always will; information is carried across by the "long document → short answer" compression. The cost is more LLM calls (pricier than one shot), but when the window can't hold everything, it's the only way to make an answer that spans documents.

| Chain | Strategy | Use Case |
|-------|----------|----------|
| **StuffDocumentsChain** | Stuff all docs into one prompt | Few docs, total length within token limit |
| **RefineDocumentsChain** | Iterate over docs, refining the answer | Need incremental refinement, docs have dependencies |
| **MapReduceDocumentsChain** | Process each doc independently, then combine | Many docs, can be processed in parallel |
| **MapRerankDocumentsChain** | Score each doc independently, pick the best | Need to select the most relevant doc |

#### 4.3.1 StuffDocumentsChain

Combine all documents with a prompt and send to the LLM in one call. Simplest approach, but total document length must fit within the LLM's token limit.

```rust
use langchainrust::chains::{StuffDocumentsChain, LLMChain};
use std::sync::Arc;

let llm_chain = Arc::new(LLMChain::new(
    llm,
    "Summarize the following documents:\n{documents}"
));

let chain = StuffDocumentsChain::new(llm_chain);
let result = chain.invoke(documents).await?;
```

#### 4.3.2 RefineDocumentsChain

Iteratively refine: generate an initial answer from the first document, then progressively refine it with subsequent documents. Good for synthesizing information across documents, but cannot run in parallel.

```rust
use langchainrust::chains::RefineDocumentsChain;

let initial_llm = Arc::new(LLMChain::new(llm.clone(), "Summarize: {text}"));
let refine_llm = Arc::new(LLMChain::new(llm, "Refine summary with: {text}"));

let chain = RefineDocumentsChain::new(initial_llm, refine_llm);
let result = chain.invoke(documents).await?;
```

#### 4.3.3 MapReduceDocumentsChain

Map phase processes each document independently (can run in parallel), Reduce phase combines all results. Best for large document sets where each doc can be processed separately.

```rust
use langchainrust::chains::MapReduceDocumentsChain;

let map_chain = Arc::new(LLMChain::new(llm.clone(), "Summarize: {text}"));
let reduce_chain = Arc::new(LLMChain::new(llm, "Combine: {summaries}"));

let chain = MapReduceDocumentsChain::new(map_chain, reduce_chain);
let result = chain.invoke(documents).await?;
```

#### 4.3.4 MapRerankDocumentsChain

Score each document independently, then pick the best by score. Use when you need to select the most relevant document from multiple candidates.

```rust
use langchainrust::chains::MapRerankDocumentsChain;

let map_chain = Arc::new(LLMChain::new(llm, "{text}\nScore (0-10):"));

let chain = MapRerankDocumentsChain::new(map_chain);
let (best_doc, score) = chain.invoke(documents).await?;
```

---

#### 4.3.5 Chain Streaming ✨ v0.4.1

`BaseChain::stream()` provides token-by-token streaming output. `LLMChain` and `ConversationChain` have overridden implementations.

```rust
use langchainrust::{LLMChain, BaseChain};
use futures_util::StreamExt;

let chain = LLMChain::new(llm, "You are a helpful assistant");
let mut stream = chain.stream(inputs).await?;

while let Some(token) = stream.next().await {
    match token {
        Ok(t) => print!("{}", t),
        Err(e) => eprintln!("Stream error: {}", e),
    }
}
```

#### 4.3.6 invoke_with_config (Callback Passthrough) ✨ v0.15.0

`BaseChain::invoke_with_config(inputs, config)` injects a `RunnableConfig` (callbacks / metadata) at call time. Composite chains (`SequentialChain` / `RouterChain`) **forward the config to sub-chains** instead of silently dropping it — callbacks stay consistent across the whole pipeline.

```rust
use langchainrust::{CallbackManager, StdOutHandler, ChainResult};

let config = RunnableConfig::new()
    .with_callbacks(Arc::new(CallbackManager::new().add_handler(Arc::new(StdOutHandler::new()))));
let result: ChainResult = chain.invoke_with_config(inputs, config).await?;
```

---


### 4.4 LangGraph

LangGraph defines complex workflows as directed graphs: each node is a processing step, edges define execution order. More flexible than Chains — supports conditional branching, loops, human-in-the-loop, and subgraphs. Use when you need fine-grained control over execution flow.

#### 4.4.1 StateGraph

The most basic graph — define nodes and edges, state passes between nodes. `AgentState` is the built-in state struct with `messages`, `steps`, and other fields.

```rust
use langchainrust::langgraph::{StateGraph, AgentState, START, END};

let mut graph = StateGraph::new();

graph.add_node_fn("analyze", |state: AgentState| {
    let mut new_state = state.clone();
    new_state.steps.push("analyzed".to_string());
    new_state
});

graph.add_node_fn("process", |state: AgentState| {
    state
});

graph.add_edge(START, "analyze");
graph.add_edge("analyze", "process");
graph.add_edge("process", END);

let compiled = graph.compile();

let result = compiled.invoke(AgentState::new("user question".to_string())).await?;
```

#### 4.4.2 Conditional Edge

Dynamically choose the next node based on current state. `FunctionRouter` takes a closure that returns the target node name. Good for "summarize if many messages, otherwise continue" branching logic.

```rust
use std::collections::HashMap;
use langchainrust::langgraph::FunctionRouter;

let router = FunctionRouter::new(|state: &AgentState| {
    if state.messages.len() > 5 { "summarize" } else { "continue" }
});
graph.set_conditional_router("route", router);

graph.add_conditional_edges(
    "analyze",
    "route",
    HashMap::from([
        ("summarize".to_string(), "summarize".to_string()),
        ("continue".to_string(), "continue".to_string()),
    ]),
    None, // default target; used when the router returns a value not in targets
);
```

#### 4.4.3 Human-in-the-loop / Interrupt & Resume

Pause execution before critical nodes, wait for human confirmation, then continue. `with_interrupt_before` specifies which nodes to interrupt at; `MemoryCheckpointer` saves execution state for cross-session resume.

```rust
use langchainrust::langgraph::{GraphError, MemoryCheckpointer};

let compiled = graph.compile()
    .map_err(|e| ...)?
    .with_checkpointer(MemoryCheckpointer::new())
    .with_interrupt_before(vec!["output", "analyze"]);

match compiled.invoke(state).await {
    Ok(result) => { /* complete */ }
    Err(GraphError::ExecutionInterrupted(node)) => {
        println!("Paused at: {}", node);
        if let Some(exec) = compiled.create_resume_execution(&node).await {
            let result = compiled.resume(exec).await?;
        }
    }
    Err(e) => { /* error */ }
}
```

Static interrupts can only pause at **node boundaries** (before/after a node), and the interrupt list must be declared before launch. v0.24.0 adds **dynamic in-node interrupts**: the node function itself decides "under what data condition to suspend and what question to publish"; on resume the **same node is re-entered** with the human's answer, so side effects don't have to be replayed.

#### 4.4.4 Dynamic In-Node Interrupt / Resume ✨ v0.24.0

```rust
use langchainrust::langgraph::{
    GraphError, InterruptibleNode, StateUpdate, ThreadSafeMemoryCheckpointer,
};
use serde_json::json;

// Closure shape: (&S, Option<&serde_json::Value>) -> boxed future
// resume=None on first entry; Some(value) when re-entered with the human's decision.
let charge = InterruptibleNode::new("charge", |state, resume| {
    let command = state.output.clone().unwrap_or_default();
    Box::pin(async move {
        match resume {
            None => Err(GraphError::InterruptRequest {
                // Payload published to the outside world (the question, context, ...)
                payload: json!({ "kind": "tool_approval", "command": command }),
            }),
            Some(decision) => {
                // Resume path: the side effect happens exactly once, here.
                let mut next = state.clone();
                next.set_output(format!("decision={decision}, charged"));
                Ok(StateUpdate::full(next))
            }
        }
    })
});

let compiled = graph.compile()?
    // Dynamic interrupts require a checkpointer — the checkpoint is persisted at
    // suspend time, so a process restart can resume instead of replaying.
    .with_checkpointer(ThreadSafeMemoryCheckpointer::new());

// First run: the node suspends and the caller gets DynamicInterrupt { node, payload }
let err = compiled.invoke(AgentState::new("charge $99")).await.unwrap_err();
match err {
    GraphError::DynamicInterrupt { node, payload } => {
        assert_eq!(node, "charge");
        // Send payload to an approval UI / another process / ticket queue ...
        // Feed the human's decision back as arbitrary JSON; the node re-enters with it:
        let invocation = compiled.resume_with_value(&node, json!({"approved": true})).await?;
        assert!(invocation.final_state.output.unwrap().contains("charged"));
    }
    other => return Err(other),
}
```

Semantics:

- **One persistence system**: at suspend time the checkpoint is already written to the checkpointer (memory / file / SQLite / Postgres / Redis); the resume value is injected into `NodeConfig.metadata` under `INTERRUPT_RESUME_KEY` (the constant `"__lc_interrupt_resume"`) — there is no second resume store;
- **Side effects happen once**: the node is re-entered and the closure itself branches on `resume`, so put side effects on the resume path — the first pass must not emit them before suspending;
- **Cascading**: if another node suspends after resume you get a fresh `DynamicInterrupt`, enabling multi-round interrupt→resume chains; the recursion budget continues from where the run suspended, so repeated interrupts can't bypass `recursion_limit`;
- **Stream-visible**: streaming execution emits `StreamEvent::NodeInterrupt(node, payload)` / `Resumed(node, value)` when suspension and resume happen.

#### 4.4.5 Approval / Resume Convergence (ApprovalGate) ✨ v0.24.0

Tool approval no longer needs a separate approval store: `lc_agents::graph_approval::ApprovalGate` is a graph node that expresses "high-risk tool call" directly as an in-node interrupt.

```rust,ignore
use langchainrust::{ApprovalDecision, ApprovalGate};

let gate = ApprovalGate::new("charge_card", |command: &str| {
    // The real side effect only runs on the Allow / Modify resume pass.
    charge_payment(command); "receipt-123".to_string()
});
graph.add_node(gate);
```

On first entry the interrupt payload is fixed as `{"kind":"tool_approval","tool":<name>,"command":<state.output>}`; resume feeds a serialized `ApprovalDecision`: `Allow` (the tool runs once and the graph continues), `Deny { reason }` (the tool is skipped entirely with zero side effects; the graph still proceeds to END), or `Modify { arguments, note }` (rewritten arguments plus a note). The **only** persistence on the graph path is the checkpointer (`FileCheckpointer` etc. provide cross-process approval); the legacy `ResumeStore` / `FileResumeStore` machinery survives only for the non-graph executor path (`with_resume_store` / `pending_approval()` / `executor.resume(decision)`).

#### 4.4.6 State History & Time Travel (fork_from) ✨ v0.24.0

With a checkpointer attached, every checkpoint is a revisit-able state snapshot:

```rust
use langchainrust::langgraph::CheckpointInfo;

// All snapshots oldest-first: id / timestamp / seq / recursion_count / state
let history: Vec<CheckpointInfo<AgentState>> = compiled.get_state_history()?;

// "Open a new timeline" from any old snapshot: seed the snapshot state and run
// forward only, starting at the given node.
let forked = compiled
    .fork_from(&history[2].id, "analyze", Some(corrected_state))
    .await?;
```

- A fork is a **new lineage**: a fresh checkpoint is seeded from the old snapshot; the original timeline is never rewritten;
- **Forward only, no replay**: execution starts at `continue_at_node` and nodes before the fork point are physically not re-entered — that is what guarantees already-emitted side effects (HTTP/DB writes, time, randomness) are not replayed, instead of relying on node idempotence;
- `override_state: None` uses the snapshot state as-is; `Some(s)` lets you hand-correct state before continuing;
- Forks compose with interrupts: a forked run can suspend in-node as usual and be resumed with `resume_with_value`.

#### 4.4.7 Reducers (State Merge Rules) ✨ v0.15.0

How a child node's returned state merges into the shared state is decided by the Reducer:

- `ReplaceReducer` — overwrite the field directly (default)
- `AppendReducer` — append (the `messages` array uses it to accumulate across steps)

```rust
use langchainrust::langgraph::{StateGraph, AppendMessagesReducer};

let mut graph = StateGraph::new();
graph.set_reducer("messages", std::sync::Arc::new(AppendMessagesReducer));
```

#### 4.4.8 Edge Types ✨ v0.15.0

`GraphEdge` has four edge kinds:

| Edge | Semantics |
|------|-----------|
| `Fixed` | Fixed jump `source → target` |
| `Conditional` | Dynamic selection via a routing function |
| `FanOut` | One node fans out to multiple targets in parallel |
| `FanIn` | Multiple nodes converge into one merge point |

```rust
graph.add_fan_out("query", vec!["crag".to_string(), "graph".to_string(), "vector".to_string()]);
graph.add_fan_in(vec!["crag".to_string(), "graph".to_string(), "vector".to_string()], "merge");
```

#### 4.4.9 Checkpointer Family ✨ v0.15.0

- `MemoryCheckpointer` — in-process (single-threaded)
- `ThreadSafeMemoryCheckpointer` — concurrency-safe
- `FileCheckpointer::new(path)` — persisted to disk (does **not** implement `Default`; the path must be explicit, failures propagate; atomic writes — temp file then rename, so a crash never leaves a half-written checkpoint)

Pair with `with_checkpointer` + `with_interrupt_before` for "pause → resume" workflows.

#### 4.4.10 Persistent Checkpointers (SQLite / Postgres / Redis) ✨ v0.22.4

In-memory/file checkpoints die with the process and cannot be shared across instances. 0.22.4 adds three production-grade backends, attached exactly like the in-memory ones (`.with_checkpointer(...)`), each behind its own feature: `checkpoint-sqlite` / `checkpoint-postgres` / `checkpoint-redis`.

```rust
// SQLite — rusqlite `bundled` (compiles the SQLite amalgamation from source;
// no system libsqlite3 dependency), WAL journal + busy timeout; the file can be
// reopened by another process (brief writer hand-off)
let cp = SqliteCheckpointer::<MyState>::new("./data/graph.db", "thread-42")?;

// Postgres — tokio-postgres; storage-side OCC via a conditional UPDATE
let cp = PostgresCheckpointer::<MyState>::connect(
    "host=127.0.0.1 user=app dbname=lg password=…", "thread-42").await?;
// Or reuse an existing client: PostgresCheckpointer::with_client(client, "thread-42").await

// Redis — Lua-scripted CAS: version compare and write in one script
let cp = RedisCheckpointer::<MyState>::connect("redis://127.0.0.1/", "thread-42").await?;
// Or reuse an existing MultiplexedConnection: RedisCheckpointer::with_connection(conn, "thread-42").await

let compiled = graph.compile()?.with_checkpointer(std::sync::Arc::new(cp));
```

**Optimistic concurrency control (OCC)**: every checkpoint carries a version number and `update_state` means "I am editing based on version N". When the storage side finds the current version has already advanced under another writer, the write **fails as a whole** instead of overwriting that writer's edit, with `GraphError::CheckpointVersionConflict { checkpoint_id, expected, actual }` — the caller re-reads the latest state, merges, and retries (last-write-wins semantics are the caller's merge decision; the library never silently drops updates). Postgres decides in one conditional UPDATE (serialized across processes), Redis uses an atomic Lua CAS, SQLite relies on the file write lock plus a version recheck.

**How to choose**: SQLite for single-process/edge deployments (zero ops); Postgres when you already run it and need multi-instance sharing plus the connection-pool ecosystem; Redis for ultra-low latency when you accept Redis persistence semantics and already operate it. All three implement the same Checkpointer trait — switching backends changes no graph code.

#### 4.4.11 Graph Definition Persistence ✨ v0.15.0

The `GraphPersistence` trait stores graph definitions (nodes / edges / reducers) for reuse: `MemoryPersistence` / `FilePersistence` / `MongoPersistence`.

#### 4.4.12 Subgraph / Dynamic Planning / Streaming ✨ v0.15.0

- `SubgraphNode` — graph-in-graph, wrapping a sub-flow as a reusable node
- `DynamicPlanner` / `DynamicInjection` / `DynamicTask` — construct tasks at runtime, inject parallel branches
- `compiled.stream_collected(input)` — returns `Vec<StreamEvent<S>>` to observe node execution progress step by step

---



> **Related capabilities:** [Batch API (see appendix)](#附录111-batch-api)

## Chapter 5 · Agents & Tools

### 5.1 Agents

Agents are LLM applications that can autonomously call tools and perform multi-step reasoning. Unlike Chains with fixed flows, Agents dynamically decide which tools to call and how many steps to execute based on the input.

**When to use an Agent, and when to use a Chain / RAGPipeline?**

| Need | Use |
|------|-----|
| Fixed flow: prompt → model → parse | Chain / LCEL |
| Answer questions from private documents | RAGPipeline |
| Decide which tool to call, multi-step reasoning | Agent |
| Uncertain retrieval quality, needs self-correction / deep research | `CorrectiveRAGAgent` / `DeepResearchAgent` |

**Which of the three base Agents should you pick?**

| Agent | Mechanism | Models | Scenario |
|-------|-----------|--------|----------|
| `FunctionCallingAgent` (recommended) | Native tool_calls | GPT-4 / Claude / Gemini etc. | Most scenarios |
| `ReActAgent` | Text "think/act" regex parsing | Models without function calling | Compatibility with older models |
| `PlanExecuteAgent` | Plan first, then execute step-by-step, re-plan on failure | Any | Breaking down complex tasks |

#### 5.1.1 FunctionCallingAgent (Recommended)

Uses the LLM's native Function Calling capability to invoke tools. Type-safe and highly reliable — the preferred choice for models that support FC (GPT-4, Claude, Gemini).

```rust
use langchainrust::{
    FunctionCallingAgent, AgentExecutor, BaseAgent, BaseTool,
    Calculator, DateTimeTool,
};
use std::sync::Arc;

let tools: Vec<Arc<dyn BaseTool>> = vec![
    Arc::new(Calculator::new()),
    Arc::new(DateTimeTool::new()),
];

let agent = FunctionCallingAgent::new(llm, tools.clone(), None);

let executor = AgentExecutor::new(
    Arc::new(agent) as Arc<dyn BaseAgent>,
    tools,
).with_max_iterations(5);

let result = executor.invoke("Calculate 37 + 48".to_string()).await?;
```

#### 5.1.2 ReActAgent (Legacy)

Uses the ReAct (Reasoning + Acting) pattern: the LLM outputs "thought→action→observation" text, and the framework parses and calls tools. Good compatibility, but relies on text parsing so less reliable than FunctionCallingAgent. Use with models that don't support FC.

```rust
use langchainrust::{ReActAgent, SimpleMathTool};

let tools: Vec<Arc<dyn BaseTool>> = vec![
    Arc::new(Calculator::new()),
    Arc::new(DateTimeTool::new()),
    Arc::new(SimpleMathTool::new()),
];

let agent = ReActAgent::new(llm, tools.clone(), None);

let executor = AgentExecutor::new(
    Arc::new(agent) as Arc<dyn BaseAgent>,
    tools,
).with_max_iterations(5);
```

| Agent | Tool Calling | Reliability | Use Case |
|-------|--------------|-------------|----------|
| FunctionCallingAgent | Native FC | High (type-safe) | GPT-4, Claude, Gemini |
| ReActAgent | Text parsing | Medium | Models without FC support |

#### 5.1.3 Agent Streaming ✨ v0.12.0

CRAG, AdaptiveRAG, and DeepResearch support `stream()` for step-by-step pipeline events, enabling real-time progress display.

**CRAG Streaming:**

```rust
use langchainrust::agents::crag::CorrectiveRAGAgent;

let agent = CorrectiveRAGAgent::new(llm, retriever);
let stream = agent.stream("What is Rust ownership?").await?;

// Step-by-step events:
// PipelineStep { step: "retrieving", detail: "Retrieving documents..." }
// PipelineStep { step: "retrieved", detail: "Retrieved 4 documents" }
// PipelineStep { step: "grading", detail: "Grading documents..." }
// PipelineStep { step: "graded", detail: "Average score: 0.85" }
// PipelineStep { step: "generating", detail: "Generating answer..." }
// FinalAnswer { content: "Rust ownership is..." }
while let Some(event) = stream.next().await {
    match event {
        AgentStreamEvent::PipelineStep { step, detail } => {
            println!("[{}] {}", step, detail.unwrap_or_default());
        }
        AgentStreamEvent::FinalAnswer { content } => {
            println!("Answer: {}", content);
        }
    }
}
```

**AdaptiveRAG Streaming:**

```rust
use langchainrust::agents::adaptive_rag::AdaptiveRAG;

let agent = AdaptiveRAG::new(llm, retriever);
let stream = agent.stream("Compare tokio vs async-std").await?;

// Event flow:
// PipelineStep { step: "routing", detail: "Deciding retrieval strategy..." }
// PipelineStep { step: "routed", detail: "Decision: MultiQuery" }
// PipelineStep { step: "retrieving", ... }
// PipelineStep { step: "generating", ... }
// FinalAnswer { content: "..." }
```

**DeepResearch Streaming:**

```rust
use langchainrust::agents::deep_research::DeepResearchAgent;

let agent = DeepResearchAgent::new(llm)
    .with_searcher(Box::new(DuckDuckGoSearchTool::new()));

let stream = agent.stream_research("Rust async runtimes comparison").await?;

// Event flow (multi-round search):
// PipelineStep { step: "planning", detail: "Decomposing topic into subtopics..." }
// PipelineStep { step: "searching", detail: "Round 1/3: Searching 3 subtopics..." }
// PipelineStep { step: "searched", detail: "Found 12 results" }
// PipelineStep { step: "synthesizing", detail: "Synthesizing findings..." }
// PipelineStep { step: "gaps_found", detail: "Found 2 knowledge gaps" }
// PipelineStep { step: "searching", detail: "Round 2/3: Searching gaps..." }
// PipelineStep { step: "completed", detail: "Research completed in 2 rounds" }
// FinalAnswer { content: "..." }
```

#### 5.1.4 Agent Web SSE: Push Agent Events Straight to the Browser ✨ v0.22.4

`AgentStreamEvent` originally lived only in-process: to show a live "typewriter text + tool-call progress" view on a web page, you had to convert the event stream to `text/event-stream` yourself — event naming, monotonic ids, idle heartbeats, reconnect de-duplication, and cancelling the run when the client goes away, each one a pitfall when missed. v0.22.4 builds that SSE bridge into the framework, split into a **dependency-free framing layer** and a **feature-gated axum serving layer**.

**Layer one: the framework-neutral framer (zero HTTP dependencies, available by default)**

`agent_sse_frames()` takes any `AgentStreamEvent` stream and yields a stream of `SseFrame`s already numbered, heartbeat-enabled, and terminated; `encode_sse_frame()` renders the exact SSE wire bytes. actix / rocket / a hand-rolled hyper service can all serve them directly:

```rust
use langchainrust::agents::{agent_sse_frames, encode_sse_frame, SseOptions};
use std::time::Duration;

// invoke_stream returns Pin<Box<dyn Stream<Item = AgentStreamEvent> + Send>>
let events = streaming_agent.invoke_stream(user_input).await;

let frames = agent_sse_frames(
    events,
    SseOptions::default()
        .with_heartbeat(Duration::from_secs(20)) // emit ": keep-alive" comment frames while idle
        .with_retry(Duration::from_secs(3))     // retry: reconnect hint (ms) on the first frame
        .with_resume_from(last_event_id),       // suppress frames with id <= this (Last-Event-ID)
);
tokio::pin!(frames);
while let Some(frame) = frames.next().await {
    let bytes = encode_sse_frame(&frame); // already "id:..\nevent:..\ndata:..\n\n"
    // write it into your own HTTP response body
}
```

**Wire contract** (defined by `sse_event_name` / `sse_event_payload`; the fields are stable):

| SSE `event:` | data (compact single-line JSON) |
|---|---|
| `text` | `{"content": "..."}` per-token text |
| `tool_call` | `{"state": "started"\|"arguments_streaming"\|"arguments_complete"\|"executing"\|"completed"\|"failed", "tool_name", "call_id", ...}` — depending on state, also `partial_args` / `args` / `result` / `error` |
| `tool_start` / `tool_end` | `{"name","input"}` / `{"name","output"}` |
| `pipeline_step` | `{"step","detail": string\|null}` (CRAG/AdaptiveRAG/DeepResearch progress) |
| `final_answer` | `{"content": "..."}` the complete answer |
| `error` | `{"message": "..."}` execution failure |

Every content frame carries a monotonic `id:` starting at **1**; a run always ends with an **unnumbered** `done` frame (`data:{"status":"done"}`) — on error, `error` is still followed by `done`, so the client only needs to recognize `done` as the terminator. `done` is deliberately id-less so a reconnect cannot mistake a new run for a continuation of the old one.

**Layer two: the axum 0.7 router behind the `sse-server` feature (serve out of the box)**

The `sse-server` feature of lc-agents provides a ready-made router; `POST` and `GET` are both supported on one path — native browser `EventSource` is GET-only, while programmatic `fetch()` clients prefer POST for long prompts:

- `POST /agent/stream`: body `{"input":"...", "last_event_id": 12?}`;
- `GET /agent/stream?input=...&last_event_id=...`: for `new EventSource(url)`;
- Blank input returns 400; malformed JSON is rejected with 4xx before the stream opens.

```rust
// Requires enabling the lc-agents feature: sse-server (axum 0.7 + tower-http + tower)
use langchainrust::agents::{
    serve_agent_sse_on, agent_sse_router, AgentSseServerConfig,
    AgentStreamFactory, StreamingFunctionCallingAgent,
};
use std::{sync::Arc, time::Duration};

let agent = Arc::new(StreamingFunctionCallingAgent::new(chat_model));

// Each HTTP request gets a brand-new event stream; Fn(String) -> impl Future
// implements AgentStreamFactory automatically
let factory: Arc<dyn AgentStreamFactory> = Arc::new(move |input: String| {
    let agent = agent.clone();
    async move { agent.invoke_stream(input).await }
});

// The router can be merged into your own axum Router; heartbeat defaults to 20s
// (proxies commonly idle-cut connections at 30–60s)
let router = agent_sse_router(factory.clone());
// Or customize: heartbeat interval / disable (ZERO) / retry hint
let router = agent_sse_router_with(factory.clone(), AgentSseServerConfig::default()
    .with_heartbeat(Duration::from_secs(15))
    .with_retry(Duration::from_secs(3)));

// serve_agent_sse binds 0.0.0.0:port; for loopback/TLS/unix sockets/ephemeral test ports,
// bind a TcpListener yourself and use serve_agent_sse_on
serve_agent_sse_on(factory, listener).await?;
```

Front-end consumption (GET route, native EventSource):

```javascript
const es = new EventSource(`/agent/stream?input=${encodeURIComponent(prompt)}`);
es.addEventListener('text', e => append(JSON.parse(e.data).content));
es.addEventListener('tool_call', e => renderTool(JSON.parse(e.data)));
es.addEventListener('final_answer', e => finish(JSON.parse(e.data).content));
es.addEventListener('error', e => showError(JSON.parse(e.data).message));
es.addEventListener('done', () => es.close());
```

**Disconnect/reconnect semantics (deliberately conservative by design):**

- **Disconnect cancels**: HTTP client gone → response stream dropped → the framing task stops polling the agent → the agent producer observes a closed channel on its next send, and the run is cancelled promptly — no "page closed in the foreground while tokens keep burning in the background".
- **No cross-connection run resumption**: the endpoint is stateless, so reconnecting starts a **new run**. A client may send a `Last-Event-ID` header (POST may also use the body field `last_event_id`; the **header wins**), and frames with id ≤ that value are suppressed within the new run — this serves dedupe-aware clients; it does not promise server-side rewinding/replay of a finished run.

**Security boundaries:**

- The built-in CORS layer allows only `http://localhost*` / `http://127.0.0.1*` origins (methods GET/POST/OPTIONS); other browser origins get no allow header. Tighten or replace it for real deployments.
- **The endpoint has no built-in auth whatsoever.** `serve_agent_sse` binds `0.0.0.0` by default, i.e. anyone reachable on the network can use it; for remote exposure put it behind an authenticating reverse proxy, or bind your own listener (loopback / TLS).
- Framing types (`agent_sse_frames` / `SseFrame` / `SseOptions`, …) are exported with `lc-agents`'s defaults and visible directly under `langchainrust::agents::*`; the **axum serving pieces exist only behind the `sse-server` feature** — the facade crate enables it only as a dev-dependency (so the example compiles), so ordinary dependencies pay no axum cost; downstream users who need the serving pieces enable the feature on their own `lc-agents` dependency.
- A runnable end-to-end example lives at `crates/lc/examples/agent_sse_server.rs` (`cargo run -p langchainrust --example agent_sse_server`; defaults to `127.0.0.1:8090`; host/port/model come from the `AGENT_SSE_*` environment variables).

#### 5.1.5 AgentBuilder (Chained Construction) ✨ v0.14.0

`AgentBuilder` offers chained construction to assemble the LLM, tools and execution parameters in one go; `max_iterations` is clamped to `[1, 100]` to avoid infinite loops.

```rust
use langchainrust::agents::AgentBuilder;
use langchainrust::{Calculator, DateTimeTool, OpenAIChat};

let executor = AgentBuilder::new()
    .llm(OpenAIChat::new(config))
    .tool(Calculator::new())
    .tool(DateTimeTool::new())
    .max_iterations(10)
    .build()
    .await?;

let result = executor.invoke("Calculate 37 + 48".to_string()).await?;
```

`build()` returns an `AgentExecutor`. Robustness fallbacks are built in: tool-execution timeout (`tool_timeout`), exponential-backoff LLM retry, and a `Semaphore`-limited concurrent Actions pool.

#### 5.1.6 Orchestrator ✨ v0.14.0

The `Orchestrator` trait organizes multiple agents into workflows:

- **FanOutFanIn** — fans out to multiple sub-agents running in parallel, then merges results with a custom aggregator (voting / concatenation)
- **SequentialPipeline** — runs serially, feeding each step's output into the next

```rust
use langchainrust::agents::{FanOutFanIn, SequentialPipeline};

// Serial: two agents run in sequence
let pipeline = SequentialPipeline::new()
    .add(researcher_agent)
    .add(writer_agent);
let result = pipeline.run("Rust async runtimes".to_string()).await?;
```

`OrchestratorRunnable` wraps them as LCEL `Runnable`s so they can enter a `pipe()` pipeline (see the LCEL Adapters section).

#### 5.1.7 Supervisor: LLM-Driven Dynamic Sub-Agent Routing ✨ v0.24.0

**What it solves**: `SequentialPipeline` has a fixed stage list and `FanOutFanIn` broadcasts to everyone every round — neither decides *who should work next* based on the task at hand. Multi-specialist setups (researcher / coder / writer / reviewer) need a **router model that decides each round** which named worker gets the next subtask, or whether the job is finished. v0.24.0 adds `Supervisor`: each worker is a complete, independent agent behind the `Orchestrator` trait (its own executor, budget and hooks), and the worker's answer is folded back into the router's scratchpad so the next routing decision builds on what earlier workers actually produced.

```rust
use langchainrust::{AgentTask, Orchestrator, RunContext, Supervisor, TaskAdapter};
use std::sync::Arc;

// Any String -> String Orchestrator (an AgentExecutor, another pipeline, ...)
// becomes an AgentTask -> String worker through TaskAdapter.
let researcher: Arc<dyn Orchestrator<Input = AgentTask, Output = String>> =
    Arc::new(TaskAdapter::new(Arc::new(research_executor)));
let writer = Arc::new(TaskAdapter::new(Arc::new(writer_executor)));

let supervisor = Supervisor::new(
    router_llm,                                         // String -> String router model
    vec![
        ("researcher".to_string(), researcher),
        ("writer".to_string(), writer),
    ],
    8,                                                  // max delegation rounds
);

let answer = supervisor
    .run_with_context(
        AgentTask::new("Write a one-page brief on reranking in RAG"),
        &RunContext::new_random(),
    )
    .await?;
```

Contract and limits:

- **Exactly one level** of sub-agent recursion: workers are leaf orchestrators and cannot delegate further;
- Routing is bounded by `max_rounds` (adjustable later via `.with_max_rounds(n)`; values below 1 clamp to 1). If the model never emits `SUPERVISOR_FINISH`, the run **errors instead of looping forever**;
- Decision protocol: JSON `{"next":"<worker>","task":"..."}` / `{"next":"FINISH","answer":"..."}` is parsed first, with a `<<<NEXT>>>` delimiter fallback for weaker models — parsing lives in `parse_supervisor_decision`, the prompt envelope in `supervisor_envelope(objective, worker_names, round, history)`, and `SUPERVISOR_FINISH` is the constant `"FINISH"`;
- The entry point is the trait method `run_with_context(input, &RunContext)` (there is no inherent `.run`); `RunContext::new(id)` / `new_random()` carries the run id, and `AgentTask::new(objective)` can be chained with an expected-output contract and allowed-tool list.

> Need a roundtable (every participant shares one transcript) instead of dispatch-and-collect? See [5.9 GroupChat](#59-groupchat-multi-round-roundtable--v0320).

#### 5.1.8 Agent Hooks (Five Safety Controls) ✨ v0.11.0

Hooks inject safety controls into the agent execution lifecycle:

```rust
use langchainrust::agents::hooks::{AgentHook, PromptInjectionHook, TokenBudgetHook, ContentFilterHook};

let hook = AgentHook::new()
    .on_before_tool_call(approval_callback)   // allow / deny / skip
    .with_hook(Arc::new(PromptInjectionHook::new())) // injection detection
    .with_hook(Arc::new(TokenBudgetHook::new(100_000))) // budget cap
    .with_hook(Arc::new(ContentFilterHook::new()));    // content filtering
```

#### 5.1.9 ToolPolicy (Tool Risk Tiers) ✨ v0.14.0

`ToolPolicy` + `ToolRisk` tier tools: high-risk tools require a stricter approval path to prevent privilege escalation.

```rust
use langchainrust::agents::policy::{ToolPolicy, ToolRisk};

let mut policy = ToolPolicy::new();
policy.set_risk("delete_file", ToolRisk::High);
// High-risk tool calls go through approval instead of executing directly
```

#### 5.1.10 Agent Approval Gate (ApprovalHandler) ✨ v0.16.0

Async approval before tool execution: `Allow` / `Deny` (the reason feeds back as an observation, the tool does not run) / `Modify` (rewrite the arguments). Off by default (`None` = pass through).

```rust
use langchainrust::agents::hooks::ToolCallContext;
use langchainrust::{ApprovalHandler, ApprovalDecision};
use std::sync::Arc;

struct MyApproval;

#[async_trait::async_trait]
impl ApprovalHandler for MyApproval {
    async fn approve(&self, ctx: &ToolCallContext) -> ApprovalDecision {
        if ctx.name == "delete_file" {
            ApprovalDecision::Deny { reason: "manual review required".into() }
        } else {
            ApprovalDecision::Allow
        }
    }
}

let executor = executor.with_approval(Arc::new(MyApproval));
```

Who approves is up to the caller (CLI prompt / webhook / automated policy routing); the framework only provides the gate plus a reference `AllowAll` implementation. `approve(ctx).await` is async — once suspended, resuming from the same line when the signal arrives gives in-process resume for free.

#### 5.1.11 Agent Budget Gate (BudgetConfig) ✨ v0.16.0

Budget limits on the agent loop; exceeding one returns `AgentError::BudgetExceeded` (with `limit` / `actual`). Off by default. A USD budget requires the model and executor to share a `CostTracker` with matching model pricing; see section 8.3.5. Cost is checked after a call, so one call can exceed the remaining budget.

```rust
use langchainrust::BudgetConfig;
use std::time::Duration;

let executor = executor.with_budget(BudgetConfig {
    max_tool_calls: Some(50),                          // cumulative tool-call cap
    max_tokens: Some(20_000),                          // cumulative LLM token cap
    max_duration: Some(Duration::from_secs(120)),      // loop wall-clock cap
    max_iterations: Some(10),                          // tighten/override default iteration cap
    max_cost_usd: Some(2.50),                         // requires a shared tracker and pricing
    ..Default::default()
});
```

#### 5.1.12 Cross-Process Resume (ResumeStore / FileResumeStore) ✨ v0.18.0

The approval / budget gate's pending point can be **persisted to disk**: a process death no longer loses an in-flight approval — a restarted executor loads the pending point and re-enters approval instead of restarting the whole agent loop.

```rust
use langchainrust::{FileResumeStore, ResumeStore};
use std::sync::Arc;

// Process A: attach a disk-backed resume store + approval gate
let store = Arc::new(FileResumeStore::new("/var/checkpoints/app")?);
let executor = AgentExecutor::new(agent, tools)
    .with_resume_store(store)
    .with_approval(handler);

// Process B (after restart): load the pending point, show the operator, resume with a decision
if let Some(pending) = executor.pending_approval().await? {
    println!("pending: {} {}", pending.tool_name, pending.arguments);
    let answer = executor.resume(decision).await?;   // Allow / Deny / Modify
}
```

Before every tool call enters approval, the framework snapshots a `PendingApproval` (tool name / arguments / intermediate steps / iteration index / budget consumed) into the store and clears it once the decision lands — written atomically (`pending.json.tmp` then rename), so a crash can't leave a half-written checkpoint. The `ApprovalHandler` interface is unchanged (zero migration); `MemoryResumeStore` is the in-memory variant (single-process demos / tests). Concurrent executors must use separate directories.

#### 5.1.13 Context Compaction (CompactionConfig) ✨ v0.21.0

After dozens of turns a long session blows up the context window with accumulated history. Context compaction lets the executor check a trigger **before every `plan()`** and prune history along turn boundaries (no "orphan tool results" — a tool output always stays with its call). **Off by default**: without `with_compaction` behavior is unchanged.

```rust
use langchainrust::agents::executor::{CompactionConfig, CompactionStrategy, CompactionTrigger};
use langchainrust::AgentExecutor;

let executor = AgentExecutor::new(agent, tools)
    .with_compaction(
        CompactionConfig::new(
            CompactionTrigger::TurnCount(20),                            // trigger at 20 turns
            CompactionStrategy::SlidingWindow { keep_recent_turns: 8 },  // keep the last 8
        )
        .with_min_recent_turns(2),                                       // floor after compaction, default 2
    );
```

**Triggers**: `TurnCount(n)` / `TokenCount(n)` / `Any(a, b)` / `All(a, b)` combinations.
**Strategies**: `SlidingWindow { keep_recent_turns }` or `TokenBudget { max_tokens, keep_recent_turns }` (drops oldest-first until it fits the budget).

**Key behaviors**: identical semantics on invoke and stream paths; compaction count lands in `AgentMetrics.compactions` (serde default, backward-compatible payloads); the `min_recent_turns` floor keeps the session from being compacted away entirely.


### 5.2 Streaming Tool Calls

Regular Agents wait until the entire execution completes before returning, so the user can only wait, unable to tell whether it is stuck or working. Streaming tool calls let `StreamingFunctionCallingAgent` stream LLM text token by token and expose tool-call state through the event stream — users can watch the Agent's full journey of "thinking, calling a tool, which stage a tool call has reached, and finally giving the answer" in real time. Suited for chat-style experiences (typewriter effect), long-task progress display, and debugging Agent behavior.

```rust
use langchainrust::StreamingFunctionCallingAgent;
use langchainrust::agents::streaming::AgentStreamEvent;
use futures_util::StreamExt;

let agent = StreamingFunctionCallingAgent::new(llm);
let mut stream = agent.invoke_stream("Describe Rust in one sentence".to_string()).await;

while let Some(event) = stream.next().await {
    match event {
        AgentStreamEvent::Text { content } => print!("{}", content),
        AgentStreamEvent::ToolCall { state } => {
            // state: Started / ArgumentsStreaming / Completed / Failed ...
        }
        AgentStreamEvent::FinalAnswer { content } => println!("\n[done] {}", content),
    }
}
```

#### 5.2.1 Event stream

`invoke_stream` returns an async Stream that yields `AgentStreamEvent`s one at a time:

| Event | Meaning |
|---|---|
| `Text { content }` | LLM text, token by token; printing it directly gives the typewriter effect |
| `ToolCall { state }` | A tool-call state change (see below) |
| `FinalAnswer { content }` | The final answer, usually near the end of the stream |

`ToolCallState` covers the tool-call lifecycle:

| State | Meaning |
|---|---|
| `Started` | The tool call starts |
| `ArgumentsStreaming` | Tool arguments are being generated piece by piece |
| `Completed` | The tool call completes |
| `Failed` | The tool call fails |

#### 5.2.2 When to use streaming

| Scenario | Why streaming |
|---|---|
| Chat-style UI | Text appears word by word, so waiting is less agonizing |
| Long / multi-step tasks | Shows "what is being done" in real time, so users know it is not stuck |
| Debugging Agents | Observe the reasoning text + tool-call timing directly to pinpoint issues quickly |

#### 5.2.3 Notes

- The event stream delivers **state changes** of the LLM text and tool calls; a `ToolCall` event describes "which stage the call has reached". The tool execution result does flow back to the LLM for its next decision, but the result body itself does not appear in the event stream.
- This Agent's streaming surface focuses on LLM output + tool-call state; if you only need fine-grained events at the tool-execution level, look at the `Executor::stream` capability instead — the two are different vantage points.

#### 5.2.4 Parallel Tool Calls (Bounded Concurrency) ✨ v0.24.0

When a model returns multiple tool calls in one turn, the executor runs them **concurrently** — but concurrency is capped by a semaphore (`AgentExecutor::with_max_concurrency`, default `DEFAULT_MAX_CONCURRENCY = 8`) instead of spawning an unbounded task per call, keeping external API quotas, database connections and local resources in check:

```rust
let executor = AgentExecutor::new(agent, tools)
    .with_max_concurrency(4);   // at most 4 tool calls in flight per turn
```

Tool observations are zipped back to the actions in the **model's call order** (not completion order), so what gets fed back in a multi-tool turn is deterministic; the same guarantee holds on both the `invoke` and streaming paths.

---


#### Decision Ledger (v0.33)

Built-in orchestration patterns can optionally write decision events to a shared
`RunLedger`. Without a ledger, event construction and content hashing are
skipped. Writes from built-in orchestrators are best-effort; use
`RunContext::record_checked` when the calling code must propagate a write error.

```rust,ignore
use std::sync::Arc;
use langchainrust::{JsonLinesLedger, RunLedger};
use langchainrust::agents::RunContext;

let ledger = Arc::new(JsonLinesLedger::new("./runs").await?);
let ctx = RunContext::new("run-123").with_ledger(ledger.clone());
orchestrator.run_with_context(input, &ctx).await?;
let events = ledger.load("run-123").await?;
```

The JSONL backend writes one `<run_id>.jsonl` file per run. The optional
`ledger-sqlite` and `ledger-postgres` facade features provide database backends.
Built-in events store content hashes and omit full prompt or response payloads.
Custom events may attach payloads; `DecisionPolicy { record_payloads: true }`
preserves those payloads. Run the CLI with `lc ledger show <run_id>` and
`lc ledger explain <run_id>`. Pass the same `RunContext` through nested work.
JSONL file locks coordinate writes across processes, but sequence allocation is
process-local: independent processes must use distinct run ids.

### 5.3 Plan-Execute Agent

A plain single-loop Agent (`FunctionCallingAgent` / `ReActAgent`) suits tasks that can be thought through in one step — think, act, observe the result. But for complex multi-step tasks like "research first, then write code, then explain key points", the model cannot produce a complete plan in a single step, and diving straight in tends to go off track. The Plan-Execute Agent breaks a big task into a "plan first → execute step by step → re-plan on failure" loop: it first uses an LLM to decompose the task into executable steps, hands each step to a single-loop Agent, re-plans when a step fails (instead of stubbornly continuing), and finally summarizes the result once all steps complete. Suited for complex, multi-step tasks that allow mid-course plan adjustments.

> Note: each step runs via `FunctionCallingAgent` + tools; `llm` must currently be `OpenAIChat`.

```rust
use langchainrust::{OpenAIChat, OpenAIConfig, PlanExecuteAgent, BaseTool};
use std::sync::Arc;

let llm = OpenAIChat::new(OpenAIConfig::default());
let tools: Vec<Arc<dyn BaseTool>> = vec![]; // pass real tools

let agent = PlanExecuteAgent::new(llm, tools)
    .with_max_replans(2); // re-plan at most 2 times on failure

let result = agent
    .run("Research Rust async runtimes, write example code, explain key points")
    .await?;
println!("{}", result);
```

#### 5.3.1 Workflow

| Phase | What it does |
|---|---|
| Plan | Uses the LLM to break the task into several executable steps |
| Execute | Hands each step to a `FunctionCallingAgent` + tools and collects the step result |
| Re-plan | Re-plans when a step fails; the re-plan count is capped by `with_max_replans`, avoiding idle spinning |
| Answer | Summarizes the final response after all steps complete |

#### 5.3.2 Difference from FunctionCallingAgent / ReActAgent

| | FunctionCallingAgent / ReActAgent | PlanExecuteAgent |
|---|---|---|
| Role | Single-loop executor (implements `BaseAgent`, can go inside an `AgentExecutor`) | High-level orchestrator (does not implement `BaseAgent`; has its own `run()`) |
| Task shape | Single-step "think → act → observe" until the model says it is done | Decomposes a complex task into steps first, then drives executors step by step |
| Failure handling | Feeds tool failure results back to the LLM to think again | A step failure triggers re-planning |
| Best for | Single tasks with clear decisions | Complex multi-step tasks that need decomposition first |

**How to choose (in plain words)**: use `FunctionCallingAgent` / `ReActAgent` directly for simple tasks; reach for Plan-Execute when the task is too big to see what to do first at a glance and needs to be broken into steps. It is the "boss": it does not do the work itself — it delegates to single-loop Agents.

#### 5.3.3 Key behaviors and notes

- **Each step runs independently (cold start)**: every step is executed by a fresh `FunctionCallingAgent` + `Executor` and discarded when done; by default steps do not share context. For tasks that depend strongly on step results (step 2 needs step 1's output), write the previous step's result into the next step's description.
- **Re-planning is capped**: `with_max_replans` limits the number of re-plans, preventing infinite re-planning after failures.
- **Configurable executor**: since v0.14, the Agent used to execute steps can be configured via `agent_factory` instead of being hard-coded to `FunctionCallingAgent`.
- **PlanExecute vs DeepResearch**: PlanExecute suits tasks whose steps are fairly independent (search → plan an itinerary → write a report); for research-style tasks (research → research more → synthesize) that need context chained across steps and intermediate conclusions preserved, `DeepResearch` is a better fit.

---


### 5.4 Handoffs

Making one Agent do everything — both research and writing — strains the model and hurts reusability. Handoffs let the primary Agent transfer control to another specialist Agent when it realizes mid-task that "this part should be done by that expert". Inspired by the OpenAI Agents SDK: the primary Agent delegates tasks to registered specialist Agents via `HandoffTool`. Suited for a "team of specialist Agents with clear divisions of labor" — the primary Agent only decides who does the work, the concrete job goes to the matching specialist, and the specialist continues from the handoff point.

```rust
use langchainrust::agents::HandoffManager;
use langchainrust::{BaseAgent, AgentExecutor, FunctionCallingAgent, OpenAIChat, OpenAIConfig};
use std::sync::Arc;

let llm = OpenAIChat::new(OpenAIConfig::default());

let mgr = HandoffManager::new();
let writer = Arc::new(AgentExecutor::new(
    Arc::new(FunctionCallingAgent::new(llm.clone(), vec![], None)) as Arc<dyn BaseAgent>,
    vec![],
));
let researcher = Arc::new(AgentExecutor::new(
    Arc::new(FunctionCallingAgent::new(llm.clone(), vec![], None)) as Arc<dyn BaseAgent>,
    vec![],
));
mgr.register_agent("writer", writer)?;
mgr.register_agent("researcher", researcher)?;
mgr.set_primary("researcher")?;

// Run the primary agent
let result = mgr.run("Research and write an article".to_string()).await?;

// Generate a HandoffTool for each registered agent (named handoff_to_{agent})
let mgr = Arc::new(mgr);
let handoff_tools = mgr.handoff_tools();
let history = mgr.history(); // handoff history
```

#### 5.4.1 How to use

1. **Register specialist Agents**: `register_agent("writer", writer)` names and registers each specialist.
2. **Set the primary Agent**: `set_primary("researcher")` designates the entry Agent; the task starts from it.
3. **Run the primary Agent**: `mgr.run(...)` executes the task.
4. **Generate handoff tools**: `handoff_tools()` produces one tool named `handoff_to_{agent}` per registered Agent; once these tools are bound to an Agent, the model can proactively choose "who to hand off to". You can also skip binding tools and hand off directly in code with `execute_handoff(Handoff)`.

#### 5.4.2 Key behaviors

| Behavior | Description |
|---|---|
| `handoff_tools()` | Returns a set of `handoff_to_{agent}` tools, named one-to-one with the registered names |
| `execute_handoff(Handoff)` | Hands off directly in code without going through tools |
| `history()` | The handoff history, traceable back to who handed off to whom |
| `max_handoff_depth` | Maximum handoff depth (default 10), preventing Agent A↔B from looping infinitely between each other; when the limit is reached, the handoff terminates and returns a clear error |

#### 5.4.3 When to use / when not to

- **Use it**: when task boundaries are clear and each subdomain has a dedicated Agent (e.g. writer / researcher / coder), with the primary Agent only doing dispatch.
- **Do not use it**: when you need to "assign work and collect results" (distributing a task to several Agents in parallel and aggregating the results) — Handoffs is a **single transfer of control**, not fan-out aggregation; in that scenario `FanOutFanIn` is more appropriate.

---


### 5.5 Tools

Tools are the "hands" of Agents — they let LLMs perform calculations, search, read/write files, and more. Each tool implements the `BaseTool` trait, defining its name, description, parameter schema, and execution logic.

#### 5.5.1 Built-in Tools

| Tool | Description | Parameters |
|------|-------------|------------|
| Calculator | Math operations | `expression` |
| DateTimeTool | Date/time queries | `operation`, `datetime` |
| SimpleMathTool | Power, sqrt, trig | `operation`, `value` |
| URLFetchTool | Fetch URLs | `url` |
| WikipediaTool | Wikipedia search | `query` |
| DuckDuckGoSearchTool | Web search | `query` |
| PythonREPLTool | Execute Python | `code` |

#### 5.5.2 Custom Tool

When built-in tools aren't enough, implement the `BaseTool` trait to create your own. You need to define an input struct (`JsonSchema` + `Deserialize`) and a `run` method.

```rust
use langchainrust::{BaseTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(JsonSchema, Deserialize)]
struct EchoInput {
    text: String,
}

pub struct EchoTool;

#[async_trait::async_trait]
impl BaseTool for EchoTool {
    fn name(&self) -> &str { "echo" }

    fn description(&self) -> &str { "Echo the input text" }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let args: EchoInput = serde_json::from_str(&input)?;
        Ok(args.text)
    }

    fn args_schema(&self) -> Option<serde_json::Value> {
        Some(serde_json::to_value(schemars::schema_for!(EchoInput)).unwrap())
    }
}
```

#### 5.5.3 `#[tool]` Procedural Macro ✨ v0.10.0

Auto-generate `BaseTool` + `Tool` implementations with the `#[tool]` macro — no boilerplate needed:

```rust
use langchainrust::{BaseTool, Tool, ToolError, tools::tool};

// One macro = ~20 lines of hand-written code above
#[tool(description = "Echo the input text back")]
fn echo(
    #[param(desc = "The text to echo back")]
    text: String,
) -> Result<String, ToolError> {
    Ok(text)
}

// Auto-generates:
// - EchoTool struct (BaseTool + Tool impl)
// - EchoInput struct (Deserialize + JsonSchema)
// - args_schema() from JsonSchema automatically

// Usage is identical to hand-written Tools
let tool = EchoTool::new();
let schema = BaseTool::args_schema(&tool);  // JSON Schema
let result = tool.run(r#"{"text":"hello"}"#.to_string()).await?;
// result = "\"hello\""

// Supports Option<T> for optional parameters
#[tool(description = "Greet someone")]
fn greet(
    #[param(desc = "Person's name")]
    name: String,
    #[param(desc = "Greeting style")]
    style: Option<String>,
) -> Result<String, ToolError> {
    let style = style.unwrap_or_else(|| "Hello".to_string());
    Ok(format!("{}, {}!", style, name))
}
```

#### 5.5.4 ToolRegistry (Tool Registry) ✨ v0.15.0

A registry managing a set of tools by name: register, look up, remove, and describe in bulk — can be fed directly to an LLM to show available tools.

```rust
use langchainrust::ToolRegistry;
use std::sync::Arc;

let mut registry = ToolRegistry::new();
registry.register(Arc::new(Calculator::new()));
registry.register(Arc::new(DateTimeTool::new()));

registry.get("calculator");                 // Option<&Arc<dyn BaseTool>>
registry.contains("datetime_tool");
registry.tool_names();                       // Vec<&str>
let description = registry.describe_tools(); // LLM-readable tool manifest
registry.remove("calculator");
```

#### 5.5.5 StructuredTool (Structured Wrapper) ✨ v0.15.0

Wraps a generic tool implementing the `Tool` trait into a `BaseTool`, auto-handling JSON input parsing and output serialization:

```rust
use langchainrust::{Tool, core::tools::StructuredTool};

let tool = StructuredTool::new(my_tool, Some("my_tool"), Some("description"));
let result = tool.run(r#"{"k": "v"}"#.to_string()).await?; // parses/serializes internally
```

#### 5.5.6 SSRF Protection (Network Tools) ✨ v0.15.0

`URLFetchTool` / `HTTPTool` **enable SSRF protection by default**: every hop — the initial request and each redirect — is checked for private/loopback targets; a hit is rejected with a hint to `.with_allow_private_ips(true)` to explicitly allow.

```rust
let tool = URLFetchTool::new();                 // private networks blocked by default
let tool = URLFetchTool::new().with_allow_private_ips(true); // explicitly allow
```

Implementation details: `is_private_ip` is the crate-wide single implementation (no duplicated logic), covering 127.0.0.0/8, 10/8, 172.16/12, 192.168/16, 169.254.169.254, IPv6 private ranges and IPv4-mapped IPv6 (`::ffff:127.0.0.1`); automatic redirects are disabled in favor of `guarded_get`, which re-checks each hop — closing the "public first hop, redirect into private network" bypass.

> **v0.22.4 hardening (DNS-rebinding window closed)**: the old flow resolved once for the check and again when connecting — a TOCTOU window in which a rebinding attacker could present a public IP at check time and an internal IP at connect time. Each hop now resolves **exactly once**: **every** returned address must be public (a mixed answer containing a single private address is rejected), and the validated addresses are pinned for the actual connection via reqwest's `resolve_to_addrs` (the URL hostname is unchanged, so the `Host` header and TLS SNI are unaffected). Redirects are disabled at the transport layer and followed manually, with re-resolve/re-validate/re-pin on every hop. JSON POSTs (`guarded_post_json`) are pinned the same way. The range table follows RFC 6890/5735/7913 (CGNAT `100.64.0.0/10`, benchmarking `198.18.0.0/15`, TEST-NET, …). The sitemap / web-scraper / HTML loaders and provider-side message-media URLs plus the Whisper audio fetch share the same guarded path; loader responses have a hard **1 MiB body cap** (checked per chunk; oversize is an error, not truncation).

#### 5.5.7 WikipediaTool

Search Wikipedia article summaries. Use when an Agent needs to look up encyclopedic knowledge.

```rust
use langchainrust::WikipediaTool;

let tool = WikipediaTool::new();
let result = tool.run(r#"{"query": "Rust programming"}"#).await?;
```

#### 5.5.8 DuckDuckGoSearchTool

Search the web using DuckDuckGo. No API key required. Use when an Agent needs real-time web information.

```rust
use langchainrust::DuckDuckGoSearchTool;

let tool = DuckDuckGoSearchTool::new();
let result = tool.run(r#"{"query": "langchain rust"}"#).await?;
```

#### 5.5.9 PythonREPLTool

Execute Python code in a subprocess and return the output. Use for dynamic computation, data processing, or scientific calculations. Note: code runs locally, ensure your environment is secure.

```rust
use langchainrust::PythonREPLTool;

let tool = PythonREPLTool::new();
let result = tool.run(r#"{"code": "print(sum(range(10)))"}"#).await?;
```

> **Security boundary**: the built-in "dangerous import blacklist" (`os` / `sys` / `subprocess` / `__import__` / `eval` / `exec`, etc.) is **noise filtering, not a security boundary** — encoding-based bypasses like `__import__`, `"o"+"s"` concatenation, `().__class__` reflection, and unicode obfuscation slip through, and it also false-positives on string literals. Real isolation must go through the [code interpreter sandbox](#附录1-v050-new-features--v050) (`LocalSandbox` subprocess + timeout); the blacklist only reduces the noise that reaches the sandbox. Do not rely on `PythonREPLTool` for isolation over untrusted input.

#### 5.5.10 Hosted Search & CDP Browser ✨ v0.22.4

**`HostedSearchTool` — three hosted search backends, no feature gate**: the built-in free DuckDuckGo page scraping is unstable in production and its result quality is limited; 0.22.4 wraps three commercial search APIs behind one tool with a pluggable `SearchBackend`, and **no feature needs enabling**:

| Constructor | Backend | Key env var |
|------|------|------|
| `HostedSearchTool::tavily(key)` / `tavily_from_env()` | [Tavily](https://tavily.com) (popular for agents, with a synthesized answer) | `TAVILY_API_KEY` |
| `HostedSearchTool::serper(key)` / `serper_from_env()` | [Serper](https://serper.dev) (Google results) | `SERPER_API_KEY` |
| `HostedSearchTool::exa(key)` / `exa_from_env()` | [Exa](https://exa.ai) (semantic search) | `EXA_API_KEY` |

Tool input is `HostedSearchInput { query, top_k: Option (default 5, hard cap 20 — over-limit values are clamped, not rejected), include_answer: Option<bool> (default true) }`; output carries the result list plus a synthesized answer when the backend supports it (Serper/Exa ignore the flag). You can also call it without an agent: `.search(query, top_k: Option<usize>, include_answer: Option<bool>).await`.

```rust
use langchainrust::HostedSearchTool;

let search = HostedSearchTool::tavily_from_env()?; // Err if TAVILY_API_KEY is missing
let tool = std::sync::Arc::new(search) as std::sync::Arc<dyn langchainrust::BaseTool>;
// Once handed to an agent, the model calls it with
// {"query": "...", "top_k": 5, "include_answer": true}
```

**`CdpBrowserTool` — drive a local Chrome over CDP (`browser-cdp` feature)**: DuckDuckGo/`URLFetchTool` only fetch static HTML and are helpless against JS-rendered pages. `connect()` takes Chrome's **HTTP debugger base URL** (`http://127.0.0.1:9222` — it must start with `http://`/`https://`; passing `ws://` fails with `InvalidInput`). The tool first does `PUT /json/new` (falling back to `GET /json` and attaching to an existing page on older Chrome builds) to obtain that tab's `webSocketDebuggerUrl`, then speaks the Chrome DevTools Protocol over the WebSocket (plaintext `ws://` in the local case) and performs four operations on a fresh tab: `navigate` / `extract_text` (post-render body text) / `extract_links` / `metadata`. Input is `BrowserInput { operation, url, wait_ms: Option (extra settle time after the load event, max 10s) }`. SSRF posture matches the network tools: **private/loopback navigation targets are blocked by default** (this checks the page URL, not the debugger endpoint), explicitly allowed via `with_allow_private_urls(true)`.

**As of 0.27.0 navigation is intercepted hop by hop (#200)**: before `Page.navigate`, `goto` enables the CDP `Fetch` domain (`patterns: [{"urlPattern": "*"}]`), so the browser pauses **every** request with `Fetch.requestPaused` before it leaves. Each paused hop's `params.request.url` is validated — private hops get `Fetch.failRequest { errorReason: "BlockedByClient" }`, public ones `Fetch.continueRequest`. The domain is disabled as soon as the page loads (or on any failure), so a later `Runtime.evaluate` is never stranded on an unanswered pause. A redirect, DNS rebinding, or subresource request toward an internal host is therefore stopped **before it goes out**, even though the top-level URL check passed; the original top-level `validate_navigation_url` and the post-landing recheck remain as a second line of defence.

It is an opt-in feature (pulls in tokio-tungstenite):

```toml
langchainrust = { version = "0.37", features = ["browser-cdp"] }
```

```rust
use langchainrust::CdpBrowserTool;

// Chrome must be started with --remote-debugging-port=9222; connect takes the HTTP base (not ws://)
let browser = CdpBrowserTool::connect("http://127.0.0.1:9222").await?;
// This allows private *page* navigation targets; public targets need nothing
let browser = browser.with_allow_private_urls(true);
```

#### 5.5.11 Extended Tools (HTTPTool / FileTool / SQLTool)

Three production-oriented tools added in v0.3.0, all implementing `BaseTool`.

**HTTPTool** -- issue GET/POST requests:

```rust
use langchainrust::HTTPTool;
use serde_json::json;

let http = HTTPTool::new();
let body = http.post("https://httpbin.org/post", json!({"k": "v"})).await?;
// As BaseTool: input JSON {"url":"...","method":"get|post","body":{...}}
```

**FileTool** -- sandboxed file read/write (confined to `base_path`, extension allowlist, size cap, path-traversal protection):

```rust
use langchainrust::FileTool;
use std::path::PathBuf;

let file = FileTool::new(PathBuf::from("./workspace"))
    .with_allowed_extensions(vec!["txt".into(), "md".into(), "json".into()])
    .with_max_size(10 * 1024 * 1024);
let content = file.read("notes.txt").await?;
file.write("out.txt", "hello").await?;
// As BaseTool: input JSON {"op":"read|write|list","path":"...","content":"..."}
```

**SQLTool** -- read-only SQL queries (SELECT only, table allowlist; requires `sqlite-storage` feature):

```rust
use langchainrust::tools::extended::SQLTool;

let sql = SQLTool::new("data.db")?
    .with_allowed_tables(vec!["users".into()]);
let rows = sql.execute("SELECT id, name FROM users")?; // Vec<HashMap<String,String>>
// Non-SELECT (e.g. DROP/INSERT) is rejected

// Parameterized queries (recommended, prevents SQL injection)
let rows = sql.execute_parameterized("SELECT * FROM users WHERE name = ?", &["Alice".into()])?;
```

As a tool call it prefers the parameterized `{"sql": "...", "params": [...]}` form.

> `SQLTool` is available under the `sqlite-storage` feature; `HTTPTool` / `FileTool` are available by default.

---


### 5.6 ComputerUseTool ✨ v0.4.1

#### 5.6.1 Concept: A Client for the Anthropic Computer Use Beta

Ordinary tools let an Agent "call APIs, query data"; Anthropic's computer use lets a model drive a GUI through a "screenshot → coordinate click → keyboard input" loop. `ComputerUseTool` is a **client-side wrapper** for that protocol: it translates the six standard actions into a `computer_20250124` tool request, POSTs it to Anthropic `/v1/messages` (beta header `computer-use-2025-01-24`), and returns the response verbatim.

> **Boundary (read this before using it):** this tool **does not operate the machine your program runs on** — it calls no system mouse/keyboard APIs and ships no VM or browser. The real GUI automation happens inside the hosted environment behind Anthropic's beta API. The tool is closer to an "action → computer-use request" forwarder: `ComputerUseOutput.result` is Anthropic's raw response text; only the `screenshot` action additionally extracts a base64 image from the response. The request body hard-codes the model `claude-sonnet-4-20250514` and `max_tokens=4096` (not configurable in this version).

Six actions (same names as the Anthropic protocol):

| Action | Required params | Notes |
|---|---|---|
| `screenshot` | — | Captures the current screen; the base64 image is extracted from the response |
| `click` | `coordinate:[x,y]` (required) | Mouse click; `text:"right"` means right button, left by default |
| `type` | `text` (required) | Type text |
| `scroll` | `coordinate` + `direction` (up/down/left/right, all required) | Scroll; `amount` defaults to 3 |
| `key_press` | `keys:["ctrl","a"]` (required) | Key combo, joined internally into `"ctrl+a"` |
| `wait` | — | `duration_ms` defaults to 1000ms |

Coordinates are bounds-checked against the width/height given at construction; unknown action names or missing required params return `ToolError::InvalidInput` before any request is sent.

#### 5.6.2 Construction and Wiring

```rust
use langchainrust::ComputerUseTool;
use std::sync::Arc;

// There is no new(); the only real constructor is new_anthropic(key, width, height)
let tool = ComputerUseTool::new_anthropic("sk-ant-...", 1024, 768)
    .with_base_url("https://api.anthropic.com")  // optional: official endpoint by default
    .with_timeout(Duration::from_secs(60));      // optional: HTTP timeout, 60s by default

// Use as a BaseTool
let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(tool)];
```

#### 5.6.3 Usage Notes

- `Default::default()` exists but carries an **empty API key at 1024×768** — the first call fails with "API key is required". There is no `new()`; use `new_anthropic`.
- There is currently exactly one `ComputerMode` variant (`AnthropicApi`); no local OS-automation backend exists.
- Side effects happen in Anthropic's environment; billing and safety policy follow the Anthropic beta terms. Request failures and non-2xx responses (with the response body attached) become `ToolError::ExecutionFailed`.

---


### 5.7 Deep Research Agent
`DeepResearchAgent` targets long-horizon, multi-source topic research: give it a topic and it autonomously plans → concurrently searches / retrieves → collects cited evidence → produces a structured report.

- Per-citation provenance with `Citation`
- `FanOutFanIn` concurrent fan-out / aggregation orchestration
- `ResearchReport` structured output and `ResearchError` explicit error surface
- Pluggable tools / retrieval backends

> Full API, constraints and code samples in [**附录.1.5 Deep Research Agent**](#附录15-deep-research-agent)


> **Related capabilities:** [Code Interpreter Sandbox (see appendix)](#附录17-code-interpreter-sandbox)

### 5.8 Subagent ✨ v0.30.0

#### 5.8.1 Concept: Why a Subagent

The existing orchestrators (`Supervisor` / `FanOutFanIn` / `SequentialPipeline`) change **roles inside one shared message history**: the sub-role sees everything the parent saw. The bottleneck for long tasks is not a missing role — it is **context pollution**: a sub-task's tool observations and failure traces stay in the parent context, making every later turn slower and more expensive.

`SubagentTool` handles a different dimension: each call builds a **fresh, empty-context** `AgentExecutor`, passes only the `task` text, and returns only `{"status":"ok","summary":"..."}`. Intermediate steps never enter the parent's message list.

#### 5.8.2 Minimal usage

```rust
use std::sync::Arc;
use langchainrust::agents::{AgentBuilder, AgentExecutor, SubagentConfig, SubagentTool};

// The factory builds a fresh child executor per call; the child's tool
// subset, budget and approval handler are decided here.
let factory = Arc::new(|depth: usize| {
    Ok(Arc::new(AgentExecutor::new(Arc::new(child_agent), child_tools)))
});

let tool = SubagentTool::new(
    SubagentConfig::new("researcher", "Delegate a self-contained research sub-task")
        .with_max_depth(2),
    factory,
);

let parent = AgentBuilder::new()
    .llm(llm)
    .tool(tool)
    .build()?;
```

The parent model sees an ordinary tool whose argument is `{"task": "..."}`.

#### 5.8.3 The four invariants

| Invariant | Meaning |
|---|---|
| Context isolation | The child starts from an empty message list; only `task` is passed in |
| Summary-only | The return value is only `{status, summary}`, with no `intermediate_steps` |
| Depth cap | `depth >= max_depth` returns `ToolError::ExecutionFailed`, never a panic |
| No privilege escalation | Tool subset / budget / approval belong to the executor built by the factory |

> Note: `SubagentFactory` is `Fn(depth) -> Result<Arc<AgentExecutor>, AgentError>`. A recursive subagent must wire `SubagentTool::with_depth(depth)` in its factory for `max_depth` to take effect.

**Budget is checked before delegation (v0.36.0).** When `SubagentConfig::with_max_tool_calls` or `with_max_tokens` is set, the child executor built by the factory must declare a `BudgetConfig` cap that is no looser than the subagent limit. A missing or looser child budget is rejected before any tool runs, so a configuration mistake cannot spend past the parent's limit first and fail only afterwards.

### 5.9 GroupChat (Multi-Round Roundtable) ✨ v0.32.0

#### 5.9.1 Concept: how it differs from Supervisor

`Supervisor` folds each worker's output back into the **router's private scratchpad**; `GroupChat` keeps one **transcript shared by everyone**: every speaker's prompt carries the full history, so later speakers can genuinely respond to earlier ones. It fits role-play, debate and iterative refinement on one objective; use `Supervisor` when you need dispatch-and-collect delegation.

#### 5.9.2 Minimal usage

```rust
use langchainrust::{
    AgentTask, GroupChat, GroupChatConfig, GroupParticipant, Orchestrator,
    RunContext, SpeakerSelector, TaskAdapter, Termination,
};
use std::sync::Arc;

// Any leaf agent (TaskAdapter wrapping an AgentExecutor) can be a participant.
let researcher: Arc<dyn Orchestrator<Input = AgentTask, Output = String>> =
    Arc::new(TaskAdapter::new(Arc::new(research_executor)));

let chat = GroupChat::new(
    vec![
        GroupParticipant::new("Planner", planner).with_role("break the objective into steps"),
        GroupParticipant::new("Researcher", researcher).with_role("supply facts"),
        GroupParticipant::new("Critic", critic).with_role("find weaknesses"),
        GroupParticipant::new("Writer", writer).with_role("write the final answer"),
    ],
    GroupChatConfig {
        max_rounds: 6,
        selector: SpeakerSelector::RoundRobin,
        termination: Termination::MaxRounds,
    },
)?;

let result = chat
    .run_detailed(
        AgentTask::new("Should we add a reranker to our RAG pipeline?"),
        &RunContext::new_random(),
    )
    .await?;

for m in &result.transcript {
    println!("[round {}] {}: {}", m.round, m.speaker, m.content);
}
println!("{}", result.answer);
```

`run_detailed` returns `GroupChatResult { answer, transcript, rounds }`. If you only need the final answer, `GroupChat` also implements `Orchestrator<Input = AgentTask, Output = String>`, so it can enter an LCEL pipeline or serve as another orchestrator's worker.

#### 5.9.3 Three selectors

| Option | Behavior |
|---|---|
| `SpeakerSelector::RoundRobin` | Cycle through participants in registration order |
| `SpeakerSelector::Keyword(Vec<(String, String)>)` | Match `(keyword, participant name)` rules against the **latest message** (the objective in round 1); the first hit wins; no hit falls back to round-robin; empty keywords are skipped |
| `SpeakerSelector::Llm(router)` | The router sees the objective, participants and roles, the round and the full transcript, and returns `{"next":"Researcher"}` or `{"next":"FINISH","answer":"..."}` |

LLM routing parses JSON first, then falls back to `<<<NEXT>>>name<<<END_NEXT>>>` (optionally with `<<<ANSWER>>>...<<<END_ANSWER>>>`). If neither parses, it returns `GroupChatError::SelectorFailed` — it **never silently falls back to round-robin**. A name that is not registered returns `UnknownSpeaker`. The parser and prompt envelope are `parse_group_chat_decision` and `group_chat_envelope`.

#### 5.9.4 Three stop conditions (first to fire wins)

| Condition | Meaning |
|---|---|
| `max_rounds` | Hard cap; values below 1 clamp to 1 at construction |
| Moderator `FINISH` | Ends the discussion as soon as the router returns `FINISH`; an empty `answer` falls back to the last message |
| `Termination::Consensus { threshold }` | Ends when `consensus_score(transcript) >= threshold` |

The first version of `consensus_score` is deterministic and embedding-free: `1.0` when the latest message contains a standalone `PASS` marker (`CONSENSUS_PASS_MARKER`); otherwise `1.0` when the two latest messages are identical after whitespace collapsing and lowercasing; `0.0` in every other case. A threshold in `(0.0, 1.0]` therefore behaves like `1.0`.

#### 5.9.5 Error semantics and limits

| Error | When |
|---|---|
| `EmptyParticipants` | Constructed with an empty participant list |
| `UnknownSpeaker(name)` | The selection names an unregistered participant |
| `SelectorFailed(msg)` | The router call failed or its output is unparseable (message includes the round) |
| `WorkerFailed { speaker, round, source }` | A speaker failed; the speaker and round are preserved, never swallowed |
| `MaxRoundsExceeded { rounds }` | No content to return (`max_rounds` is clamped to ≥1, so normal paths never hit it) |

Other limits:

- Every participant is still a leaf `Orchestrator`; its own executor owns budget / cost / approval, and `GroupChat` does not aggregate token cost again;
- `GroupChatResult.rounds == transcript.len()` (completed speaking rounds); if the router emits `FINISH` before anyone speaks, `rounds == 0`;
- Each worker's `AgentTask` inherits the parent's `expected_output` and `allowed_tools`, so constraints are never relaxed;
- Runnable example: `crates/lc/examples/agent/group_chat.rs` (`cargo run --example agent_group_chat`, mock-only, no API key).

## Chapter 6 · Retrieval & Knowledge

### 6.1 Document Loaders

Load documents from various file formats, converting them into a unified `Document` structure (`content` + `metadata`) for downstream splitting and retrieval.

#### 6.1.1 Document Family ✨ v0.15.0

Unified data structures run through the whole chain — load → split → store → retrieve:

| Type | Purpose |
|------|---------|
| `Document` | Raw document: `content` + `metadata` (chainable `with_id` / `with_metadata`) |
| `VectorDocument` | Document carrying a vector (internal vector-store storage) |
| `SearchResult` | Retrieval result: `document` + `score` |
| `ChunkDocument` | Leaf block in a parent-child structure, holding a parent-document reference |

`RecursiveCharacterSplitter` picks delimiters by priority: **paragraph → line → sentence → character**, only degrading to the next level when the previous one still exceeds the limit — keeping semantics as intact as possible.

#### 6.1.2 Supported Formats

| Loader | Format | Features |
|--------|--------|----------|
| **TextLoader** | .txt | Line-by-line splitting |
| **JSONLoader** | .json | Specify content_key |
| **MarkdownLoader** | .md | Split by heading level |
| **PDFLoader** | .pdf | Extract PDF text |
| **CSVLoader** | .csv | Each row as document |

#### 6.1.3 TextLoader

Load plain text files. Supports whole-file loading and line-by-line splitting.

```rust
use langchainrust::{TextLoader, DocumentLoader};

let loader = TextLoader::new("document.txt");
let docs = loader.load().await?;

// Split by lines
let loader = TextLoader::new_with_line_split("document.txt");
let docs = loader.load().await?;
```

#### 6.1.4 JSONLoader

Load JSON files. By default extracts the entire JSON string as content; specify `content_key` to extract only a specific field's value.

```rust
use langchainrust::{JSONLoader, DocumentLoader};

let loader = JSONLoader::new("data.json");
let docs = loader.load().await?;

// Specify content field
let loader = JSONLoader::new_with_content_key("data.json", "content");
let docs = loader.load().await?;
```

#### 6.1.5 MarkdownLoader

Load Markdown files. Supports splitting by heading level — content under each heading becomes a separate document, maintaining section-level semantic integrity.

```rust
use langchainrust::{MarkdownLoader, DocumentLoader};

// Split by heading level
let loader = MarkdownLoader::new_with_heading_split("guide.md", 1);
let docs = loader.load().await?;
```

#### 6.1.6 HTMLLoader

Strips `<script>`/`<style>`, removes tags, decodes common HTML entities, and collapses whitespace to extract plain text from an HTML string or URL.

```rust
use langchainrust::retrieval::HTMLLoader;
use langchainrust::retrieval::loaders::DocumentLoader;

// From an HTML string
let loader = HTMLLoader::new("<p>Hello <b>world</b></p>");
let docs = loader.load().await?; // content: "Hello world"

// From a URL (fetched asynchronously, then parsed)
let loader = HTMLLoader::from_url("https://example.com");
let docs = loader.load().await?;

// Pure function: extract text directly
let text = HTMLLoader::extract_text("<script>x</script><p>a &amp; b</p>");
// -> "a & b"
```

#### 6.1.7 DocxLoader ✨ v0.4.1

Parse Word `.docx` files: ZIP extraction + XML `<w:t>` text node parsing.

```rust
use langchainrust::retrieval::loaders::DocxLoader;
use langchainrust::retrieval::loaders::DocumentLoader;

let loader = DocxLoader::new("document.docx");
let docs = loader.load().await?;
```

#### 6.1.8 WebScraperLoader ✨ v0.4.1

Web page scraping: extract page text, with recursive same-domain link following.

```rust
use langchainrust::retrieval::loaders::WebScraperLoader;
use langchainrust::retrieval::loaders::DocumentLoader;

let loader = WebScraperLoader::new("https://example.com")
    .with_max_depth(2)
    .with_max_pages(10);
let docs = loader.load().await?;
```

#### 6.1.9 SitemapLoader ✨ v0.4.1

Parse `sitemap.xml` and batch-crawl pages.

```rust
use langchainrust::retrieval::loaders::SitemapLoader;
use langchainrust::retrieval::loaders::DocumentLoader;

let loader = SitemapLoader::new("https://example.com/sitemap.xml")
    .with_max_pages(50);
let docs = loader.load().await?;
```

---


### 6.2 Embeddings

**Embeddings** convert text into fixed-dimension floating-point vectors, where semantically similar texts are closer in vector space. The foundation for semantic retrieval, similarity calculation, and RAG.

#### 6.2.1 Supported Embeddings

| Provider | Class | Dimension | Features |
|----------|-------|-----------|----------|
| **OpenAI** | `OpenAIEmbeddings` | 1536 | High quality |
| **DeepSeek** | `DeepSeekEmbeddings` | 1536 | Cost-effective |
| **Qwen** | `QwenEmbeddings` | 1536 | Chinese optimized |
| **Cohere** | `CohereEmbeddings` | Custom | RAG scenarios, multilingual |
| **FastEmbed** | `FastEmbedEmbeddings` | 384 | Local ONNX acceleration |
| **BagOfWords** | `BagOfWordsEmbeddings` | Custom | Pure local bag-of-words |
| **Mock** | `MockEmbeddings` | Custom | Testing |
| **Local** | `LocalEmbeddings` | Default | Pure Rust, offline |
| **Candle** | `CandleEmbeddings` | Model-defined | Pure Rust inference (`local-candle` feature) ✨ v0.21.0 |

#### 6.2.2 OpenAI Embeddings

Uses OpenAI's text-embedding-ada-002 model, 1536 dimensions. Highest quality but requires API calls.

```rust
use langchainrust::{OpenAIEmbeddings, Embeddings};
use std::sync::Arc;

let embeddings = Arc::new(OpenAIEmbeddings::new(
    std::env::var("OPENAI_API_KEY")?
));

// Single text embedding
let vector = embeddings.embed("Rust is a systems language").await?;
println!("Dimension: {}", vector.len());  // 1536

// Batch embedding
let texts = vec![
    "Rust is a systems language",
    "Python is a scripting language",
];
let vectors = embeddings.embed_batch(texts).await?;
```

#### 6.2.3 DeepSeek Embeddings

DeepSeek's embedding model, 1536 dimensions. Lower cost than OpenAI.

```rust
use langchainrust::{DeepSeekEmbeddings, Embeddings};
use std::sync::Arc;

let embeddings = Arc::new(DeepSeekEmbeddings::from_env_result()?);

let vector = embeddings.embed("Deep learning fundamentals").await?;
```

#### 6.2.4 Qwen Embeddings

Alibaba Cloud Qwen's embedding model, 1536 dimensions. Better performance for Chinese text.

```rust
use langchainrust::{QwenEmbeddings, Embeddings};
use std::sync::Arc;

let embeddings = Arc::new(QwenEmbeddings::from_env_result()?);

let vector = embeddings.embed("Qwen vector generation").await?;
```

#### 6.2.5 Qwen3-Embedding & Matryoshka Dimensions ✨ v0.21.0

The Qwen3 embedding family (`qwen3-embedding-0.6b` / `4b` / `8b`) is registered in `QwenEmbeddingsConfig` with dimension mappings, and supports **matryoshka output**: `with_dimensions` requests any output dimension between 32 and 4096, and DashScope truncates the vector on the fly — trade storage cost against retrieval precision as needed.

```rust
use langchainrust::{QwenEmbeddings, QwenEmbeddingsConfig};
use std::sync::Arc;

// Qwen3-Embedding + custom output dimension (note: with_dimensions returns a Result; 0.6B defaults to 1024)
let config = QwenEmbeddingsConfig::new("sk-...")
    .with_model("qwen3-embedding-0.6b")
    .with_dimensions(512)?;
let embeddings = Arc::new(QwenEmbeddings::new(config)?);
assert_eq!(embeddings.dimension(), 512);

// Without dimensions, model defaults apply: 0.6B=1024 / 4B=2560 / 8B=4096
let cfg8b = QwenEmbeddingsConfig::new("sk-...").with_model("qwen3-embedding-8b");
let e8b = QwenEmbeddings::new(cfg8b)?;
assert_eq!(e8b.dimension(), 4096);
```

**Key behaviors**:

- The default model is still `text-embedding-v1` (1536 dims) for backward compatibility; Qwen3 requires an explicit `with_model`
- `dimensions` is validated to 32~4096; matryoshka truncation is a Qwen3-family feature
- Request-body snapshot tests guarantee `dimensions` is only sent when set — DeepSeek and other providers are unaffected

#### 6.2.6 Mock Embeddings (Testing)

Generates fixed-dimension random vectors without any API calls. For testing and development only, not for production.

```rust
use langchainrust::{MockEmbeddings, Embeddings};
use std::sync::Arc;

// Custom dimension
let embeddings = Arc::new(MockEmbeddings::new(128));

let vector = embeddings.embed("Test text").await?;
println!("Dimension: {}", vector.len());  // 128
```

---

#### 6.2.7 LocalEmbeddings

Lightweight local embeddings in pure Rust (word-frequency hash + L2 normalization), no API calls. For offline / privacy / zero-cost coarse retrieval.

```rust
use langchainrust::LocalEmbeddings;

let emb = LocalEmbeddings::default_dim();
let vec = emb.embed_query("hello world").await?;
```

**Limitation**: bag-of-words hash, limited semantic quality. Use `OpenAIEmbeddings` etc. for high-quality embeddings.

#### 6.2.8 Unified `Embeddings` Trait ✨ v0.15.0

All embedding providers implement the unified `Embeddings` trait (`embed` / `embed_batch` / `embed_query`), so they are drop-in replaceable and can be composed into an `EmbeddingMatcher` for similarity retrieval. Unified error semantics:

- `EmptyInput` — empty text
- `EmptyVectorInBatch` — one item in the batch returned an empty vector
- `BatchMismatch` — input count does not match returned vector count

Errors are not silently swallowed: any failed embedding returns an explicit error, no silent degradation.

#### 6.2.9 Retry & Concurrency ✨ v0.15.0

Built-in request resilience: automatic retry on 429 / 5xx (default 3 times) with **jitter** (avoids retry storms) and `Retry-After` header support ✨ v0.21.0; batch embedding concurrency 8, batch cap 2048; vectors are L2-normalized uniformly for cosine-similarity comparison.

```rust
use langchainrust::{OpenAIEmbeddings, Embeddings, retrieval::graph_rag::EmbeddingMatcher};

let emb = Arc::new(OpenAIEmbeddings::new("sk-..."));
let docs = vec!["Rust ownership".into(), "Borrow checker".into()];
let matcher = EmbeddingMatcher::new(emb, docs);
let top = matcher.query("memory safety in Rust", 2).await?; // 2 most semantically similar
```

#### 6.2.10 CandleEmbeddings (Pure-Rust Local Inference) ✨ v0.21.0

A CPU-only local embedding backend built on [Candle](https://github.com/huggingface/candle) — no ONNX Runtime needed. Enable the `local-candle` feature; BERT-family models are supported (masked weighted mean-pooling, L2 normalization, batch size 16).

```toml
# Cargo.toml
langchainrust = { version = "0.37", features = ["local-candle"] }
```

```rust
use langchainrust::embeddings::CandleEmbeddings;
use langchainrust::Embeddings;

// Option 1: download from Hugging Face Hub (config.json + tokenizer.json + model.safetensors, cached locally)
let embedder = CandleEmbeddings::from_hf_hub("BAAI/bge-small-en-v1.5")?;

// Option 2: load from a local model directory
// let embedder = CandleEmbeddings::from_dir("./models/bge-small")?;

let vec = embedder.embed_query("Rust is a systems programming language.").await?;
println!("dim = {}", embedder.dimension()); // 384 (config.hidden_size)
```

**When to use**: you already have safetensors weights and want fully offline inference; an alternative backend to fastembed (ONNX).

#### 6.2.11 Token-Level Embeddings (TokenLevelEmbeddings) ✨ v0.21.0

An optional capability trait: implementors return `(byte-offset span, L2-normalized vector)` per token. It is deliberately **not** part of the main `Embeddings` trait — the capability is opt-in (detected by whether it is implemented), so providers without token-level output are never forced into the contract.

**How is this different from regular embeddings, and what's it for?** A regular embedding maps "a piece of text → one vector" (the whole sentence collapsed into a single point), and every provider has it. Token-level embeddings map "a piece of text → one vector per token, plus its byte position inside the original text" — only a few long-context models that support token output can do this (Qwen3-Embedding / BGE-M3 / Jina v3); pooling-based models can't, which is exactly why it lives outside the main trait. It is a prerequisite for [6.2.12 Late Chunking](#6212-late-chunking--v0210): token-level embedding first gives each token's vector and position, so late chunking can pool them into chunk vectors along chunk boundaries; without it, post-chunking is impossible.

```rust
use langchainrust::embeddings::token_level::{TokenEmbedding, TokenLevelEmbeddings, TokenSpan};

// The trait uses native async fn (trait_variant generates the Send variant); generic static dispatch, no dyn
pub trait TokenLevelEmbeddings {
    async fn embed_tokens(&self, text: &str)
        -> Result<Vec<TokenEmbedding>, langchainrust::embeddings::EmbeddingError>;
}

// TokenSpan is a byte offset (multibyte-safe):
// "你好 world" → tokens[1] = TokenSpan { start: 7, end: 12 } ("world")
```

The local fastembed (ONNX) path implements this capability (shares the inference pipeline with regular embedding; spans align with [CLS] / [SEP] / padding).

#### 6.2.12 Late Chunking ✨ v0.21.0

The traditional approach — chunk first, embed each chunk separately — loses full-document context per chunk. Late chunking flips it: **embed the whole text once at token level, then mean-pool the token vectors per chunk boundary**, so every chunk carries full-document context. Retrieval quality on long documents typically improves.

```rust
use langchainrust::retrieval::late_chunking::{late_chunk, LateChunkConfig};

let config = LateChunkConfig::new()
    .with_chunk_size(1024)    // bytes, default 1024
    .with_chunk_overlap(128); // bytes, default 128; requires 0 < overlap < size
config.validate()?;

// the embedder must implement TokenLevelEmbeddings (e.g. the local ONNX path)
let chunks = late_chunk(&embedder, "the whole long document...", &config).await?;
for c in &chunks {
    // c.range = (start, end) byte range; c.text = chunk text; c.vector = pooled, L2-normalized
}
```

**Caveat**: late chunking is not a silver bullet — self-contained short documents gain nothing; the model must support token-level output.

**One-step ingest (backend-agnostic)**: since v0.23.0, `late_index_in(&store, &embedder, parent_key, text, &config)` combines "token-level embed → pool → ingest". Chunk ids are deterministic (`{parent_key}::{n}`, the shared `CHUNK_ID_SEPARATOR`). Writes go through `VectorStore::upsert_documents`, so re-indexing replaces the content behind reused ids; empty text short-circuits before the embedder call, so re-indexing a document that became empty still clears its old chunks.

**Ownership and replacement semantics** (decided by the `LATE_CHUNK_PARENT_KEY = "lc.late_chunk_parent"` metadata marker, not by the id shape alone):

- Cleanup deletes only chunks whose id looks like `{parent}::{n}` **and** whose metadata claims the current parent. An unrelated document with the same name (say a user document called `doc::5`) is never deleted — it is counted as `unverified` in the report.
- If a target id is already occupied by a document **not owned by this parent**, the ingest fails with `VectorStoreError::DocumentConflict` before writing anything; unrelated data is never overwritten.
- Cleanup re-reads each candidate through the **default-namespace** lookup, so a same-named record in another namespace cannot cause a default-namespace document to be deleted.
- `late_index_in` returns only the ids; use `late_index_in_report` for the cleanup state — `LateIndexReport { chunk_ids, cleanup }` with `StaleCleanup::{Enumerated { removed, unverified }, Skipped { reason }, Explicit { removed }}`.
- Backends that cannot enumerate (Chroma / Qdrant / Pinecone, ...) report `Skipped`. For replacement there, use `late_index_in_replacing(..., stale_ids: &[String])` with the ids returned by the previous call. Explicit ids are the caller's ownership claim (shape-checked as `{parent}::{n}`) and are also the migration path for a pre-marker index.
- Concurrent re-indexes of the same `(store instance, parent_key)` are serialized inside one process; writers in other processes must coordinate themselves. There is no cross-call transaction: on a backend that relies on the default upsert, a failed write can leave shared ids missing — the error is returned and re-running repairs the set.

> Chunks written before the marker existed carry no marker and are left untouched by enumeration-based cleanup; pass their ids to `late_index_in_replacing` once to migrate.

#### 6.2.13 Vision Embeddings (One Shared Image-Text Vector Space) ✨ v0.22.4

Plain `Embeddings` map only text to vectors; **multimodal embeddings** map **images and text into the same vector space** — that is what makes text-to-image / image-to-text search possible: index product photos, then retrieve them directly with "red sneakers". New in 0.22.4 (**no feature gates**):

| Type | Backend | Dimension | Key |
|------|------|------|------|
| `CohereVisionEmbeddings` | Cohere Embed v4.0 (images must be inline bytes) | 1536 | `COHERE_API_KEY` |
| `QwenVisionEmbeddings` | DashScope `multimodal-embedding-v1` (public URLs allowed, server-side fetch) | 1024 | `QWEN_API_KEY` |
| `MockVisionEmbeddings` | Deterministic offline backend | configurable | none (tests) |

Images are expressed via the vendor-neutral `ImageInput`: `ImageInput::from_url(url)` / `from_data_uri("data:image/png;base64,…")` / `from_base64(raw_base64, "image/png")`. The Cohere backend requires inline bytes and **explicitly rejects a plain `Url`** — the library will not fetch a caller-supplied URL on its behalf (that would route image traffic through the embedding vendor's network and dodge SSRF protection). To ingest from a URL, fetch it yourself and pass `Base64`, or use the DashScope backend, which supports URL references.

```rust
use langchainrust::embeddings::{
    ImageInput, QwenVisionEmbeddings, VisionEmbeddings,
};

let vision = QwenVisionEmbeddings::from_env_result()?; // QWEN_API_KEY
let img_vec = vision
    .embed_image(&ImageInput::from_url("https://example.com/shoe.jpg"))
    .await?;
let text_vec = vision.embed_text("red sneakers").await?;
// Both vectors live in one space and are L2-normalized; cosine directly gives cross-modal similarity
let _ = vision.embed_images(&[img1, img2]).await?; // batch — HTTP backends send a single request
assert_eq!(vision.dimension(), 1024);
```

Key contract: text queries must use the **same vision model's** `embed_text` — you cannot query an image index with vectors from a text-only `Embeddings` (the two model families do not share a vector space). Backends guarantee L2-normalized vectors and aligned batch counts (a mismatch errors loudly, never silently). The chunking/retrieval wrapper for multimodal RAG lives in [Multimodal RAG](#6310-multimodal-rag-mixed-image-text-retrieval--v0224).


### 6.3 RAG

RAG (Retrieval-Augmented Generation) lets LLMs answer questions based on your private data, not just training knowledge. Flow: documents → split → embed → store in vector DB → retrieve relevant docs → send to LLM with the question.

**Which of the three implementation paths should you pick?**

| Path | Approach | Best for |
|------|----------|----------|
| `RAGPipeline` | All-in-one "retrieve + generate" wrapper, built via builder | Quick start, out-of-the-box |
| LCEL manual chain | Pipe `retriever + prompt \| llm` yourself | Fine control over the prompt and intermediate steps |
| RAG agent | `CorrectiveRAGAgent` / `AdaptiveRAG` | Uncertain retrieval quality, needs self-correction |

**Which retrieval method?** Exact keyword matches → BM25, semantic similarity → vector retrieval, both → hybrid retrieval. Compare in [Hybrid Retrieval](#65-hybrid-retrieval).

<a id="end-to-end-ragpipeline"></a>
#### 6.3.1 End-to-End RAGPipeline ✨ v0.15.0

`RAGPipeline` wraps "retrieve + generate" into a ready-to-use pipeline. `RAGPipelineBuilder` offers chained construction: LLM, retriever (or embeddings + vector store combination), recall count `retrieve_k`, system prompt `system`.

```rust
use langchainrust::{
    BM25Retriever, Document, RAGPipelineBuilder, RetrieverTrait,
};

let retriever = BM25Retriever::new();
retriever.add_documents_sync(vec![
    Document::new("Rust is a systems programming language focused on safety and performance.").with_id("intro"),
    Document::new("The ownership system and borrow checking are core to Rust.").with_id("ownership"),
]);

// Retriever approach (zero dependencies, local)
let pipeline = RAGPipelineBuilder::new()
    .llm(llm)
    .retriever(retriever)
    .retrieve_k(2)
    .system("Answer based on the provided context. Do not make things up.")
    .build()?;

// Or embeddings + vector store approach (semantic retrieval)
let pipeline = RAGPipelineBuilder::new()
    .llm(llm)
    .embeddings(OpenAIEmbeddings::new(api_key))
    .vector_store(ChromaDBVectorStore::new(
        ChromaDBConfig::new("http://localhost:8000", "docs", 1536),
    ).await?)
    .retrieve_k(3)
    .build()?;
```

Three call styles:

```rust
// 1. Answer only
let answer: String = pipeline.query("What are Rust's core features?").await?;

// 2. With sources (auditing / evidence display)
let answer_with_sources = pipeline.query_with_sources("What are Rust's core features?").await?;
println!("{}", answer_with_sources.answer);
for src in &answer_with_sources.sources { /* each source Document and similarity */ }

// 3. Into an LCEL pipeline (RagRunnable wrapper)
let rag_chain = RagRunnable::new(Arc::new(pipeline));
let answer = rag_chain.invoke("What are Rust's core features?".to_string(), None).await?;
```

> **Design point**: `RetrieverTrait` unifies the three retriever families — Similarity / BM25 / UnifiedHybrid — and `RAGPipeline` depends on the trait rather than a concrete implementation, so swapping retrieval strategy does not touch business code.

#### 6.3.2 Document Splitting

Long documents must be split into smaller chunks for effective retrieval. `RecursiveCharacterSplitter` splits by character count, preferring to break at paragraph/sentence boundaries to maintain semantic integrity.

```rust
use langchainrust::{RecursiveCharacterSplitter, TextSplitter};

let splitter = RecursiveCharacterSplitter::new(200, 50);

let chunks = splitter.split_document(&Document::new(
    "Long text to split..."
))?;
```

#### 6.3.3 SemanticSplitter

Splits by semantic relevance: sentence-tokenize + embed, break where adjacent similarity drops sharply. Better semantic integrity than character-level splitting. Chinese/English sentence boundaries (`。!?;` / `.!?\n`).

```rust
use langchainrust::SemanticSplitter;
use langchainrust::OpenAIEmbeddings;

let splitter = SemanticSplitter::with_defaults(OpenAIEmbeddings::new(config));
// or: SemanticSplitter::new(emb, 0.5, 1000)

let chunks = splitter.split_text(long_text).await;  // Vec<String>
```

**Note**: embedding is async while `TextSplitter` is sync; to avoid breaking the sync trait, this splitter exposes async `split_text` / `split_document` and does not implement sync `TextSplitter`.

#### 6.3.4 Vector Store

Store embedded documents for similarity retrieval. `InMemoryVectorStore` is for development and testing; use ChromaDB, Qdrant, PGVector, etc. for production persistence.

```rust
use langchainrust::{InMemoryVectorStore, SimilarityRetriever};
use std::sync::Arc;

let store = Arc::new(InMemoryVectorStore::new());
let embeddings = Arc::new(OpenAIEmbeddings::new(api_key));

let retriever = SimilarityRetriever::new(store.clone(), embeddings);

retriever.add_documents(vec![
    Document::new("Rust is a systems language"),
    Document::new("Python is a scripting language"),
]).await?;

let docs = retriever.retrieve("systems programming", 3).await?;
```

#### 6.3.5 ChromaDB

Persistent vector store using Chroma. Requires a running Chroma service (default port 8000). Good for production-grade persistence and retrieval.

```toml
[dependencies]
langchainrust = { version = "0.37", features = ["chromadb"] }
```

```rust
use langchainrust::{ChromaDBConfig, ChromaDBVectorStore, SimilarityRetriever};
use std::sync::Arc;

let store = Arc::new(ChromaDBVectorStore::new(
    ChromaDBConfig::new("http://localhost:8000", "my_collection", 1536),
).await?);

let retriever = SimilarityRetriever::new(store.clone(), embeddings);

retriever.add_documents(vec![
    Document::new("Rust is a systems language"),
]).await?;

let docs = retriever.retrieve("systems programming", 3).await?;
```

#### 6.3.6 PGVectorStore

PostgreSQL + pgvector extension vector store. Good when you already have PostgreSQL infrastructure and want relational DB + vector search in one. Requires the `pgvector-storage` feature (the crate bundles `sqlx` + `pgvector` deps inside the feature — no need to add them yourself). Before use, an admin must run `CREATE EXTENSION vector;`.

```rust
use langchainrust::vector_stores::PGVectorStore;

let store = PGVectorStore::connect(
    "postgres://user:pass@localhost/db",
    "docs",
    1536, // vector dimension
).await?;
// Create the table (CREATE TABLE IF NOT EXISTS, idempotent); requires CREATE EXTENSION vector first
store.initialize().await?;
// docs: Vec<Document>; embeddings: Vec<Vec<f32>> (from Embeddings::embed_documents)
let ids = store.add_documents(docs, embeddings).await?;
// query_embedding: Vec<f32> (from Embeddings::embed_query)
let found = store.similarity_search(&query_embedding, 5).await?;
store.delete_document("doc-id").await?;
```

`connect` only creates the connection pool, not the table; `initialize()` creates the table (idempotent); `build_table_sql(table, dim)` is a pure function for the table DDL. Retrieval supports [`MetadataFilter`](#639-metadatafilter--v0180) filtering via `similarity_search_with_filter`.

#### 6.3.7 PineconeStore

Pinecone cloud vector store (reqwest HTTP API, no feature required, available by default). Good when you want a managed vector service without self-hosting a database.

```rust
use langchainrust::vector_stores::PineconeStore;
use langchainrust::embeddings::Embeddings;

// host format: https://{index-name}.svc.{environment}.pinecone.io
let store = PineconeStore::new("your-api-key", "https://my-index.svc.prod.pinecone.io");

// embeddings: impl Embeddings
store.upsert(&docs, &embeddings).await?;       // auto-embeds documents
let qvec: Vec<f32> = embeddings.embed_query("query").await?; // query takes an embedded vector
let found = store.query(qvec, 5).await?;
store.delete(&["id1".to_string()]).await?;
```

`upsert` calls `embed_documents` automatically; `query` takes an already-embedded vector (result of `embed_query`).

#### 6.3.8 Unified `VectorStore` Trait ✨ v0.15.0

All backends implement the same `VectorStore` trait — consistent interface, plug-and-play:

| Method | Description |
|--------|-------------|
| `add_documents` | Batch write (document + vector) |
| `upsert_documents` | Idempotent write: replace by id, after whole-batch validation |
| `similarity_search` | Vector similarity retrieval (descending) |
| `embed_query` / `similarity_search_text` | Backends with a built-in embedder can take text directly |
| `similarity_search_with_min_score` | With a minimum-score threshold |
| `get_document` / `get_embedding` | Read by ID |
| `delete_document` / `count` / `clear` | Management |

```rust
use langchainrust::vector_stores::{VectorStore, VectorStoreBuilder};

// Unified factory: switch backends under the same trait
let store: Arc<dyn VectorStore> = VectorStoreBuilder::in_memory().build().await?;
let store = VectorStoreBuilder::file_backed("kb.bin", 384).build().await?;
let store = VectorStoreBuilder::qdrant("http://localhost:6334", "kb").build().await?;
```

**Error type** `VectorStoreError` (`#[non_exhaustive]`): `DocumentNotFound` / `EmbeddingError` / `StorageError` / `ConnectionError` / `ConfigError` / `UnsupportedFilter` / `InvalidCursor` / `DocumentConflict`.

**Upsert semantics**: `upsert_documents` idempotently replaces documents that carry an id. In-memory, file, PGVector, Chroma, Qdrant and Pinecone use a native upsert or validate the whole batch before writing; the trait default is "delete by id, then batch-add" and is **not atomic** — a failed add leaves the deleted ids missing. Prefer a backend with a safe implementation when the previous version must survive a failed write, or restore it yourself. A target id already owned by another document returns `DocumentConflict` (for example a `ChunkedVectorStore` chunk id colliding with a standalone document); it is never silently overwritten.

**ChunkedVectorStore consistency**: chunked writes, plain-document overwrites and deletes for the same id share one parent-level async gate, so they cannot interleave inside a process. Converting an existing chunked parent to a plain document snapshots the old parent row, chunk rows and vectors first and restores them if the new write fails (covered by a fault-injection test). Cross-process writers, or external stores that need strict atomicity, still require backend transactions or caller-side serialization per parent.

**Cursor pagination (document-only backends)**: `NamespacedDocumentStore::scan_after(cursor, limit)` returns an opaque, versioned cursor that carries the **storage key**, not the logical id: deleting the cursor's record between pages still resumes at the right position, and one logical id shared by two tenants never crosses over. Legacy unversioned cursors are accepted only when their origin is provable (a raw key containing the U+001F namespace separator, and the key still exists); otherwise the call returns `InvalidCursor` and asks you to restart from `cursor=None` instead of guessing a position and skipping records.

**Backend list**: `InMemoryVectorStore`, `ChromaDBVectorStore`, `PGVectorStore`, `PineconeStore`, `LanceDBVectorStore`, `Neo4jVectorStore`, `QdrantVectorStore`, `FileVectorStore`, `ChunkedVectorStore`, plus the `DocumentStore` family (`InMemoryDocumentStore` / `MongoChunkedDocumentStore` / `RedisDocumentStore` / `SQLiteDocumentStore`).

> **Honest errors, no silent degradation**: backends requiring a feature (e.g. Qdrant) return an explicit error when the feature is off (pointing to `qdrant-integration`), and do **not** silently fall back to in-memory storage — otherwise production code would think it's writing persistent data and lose everything on restart.

<a id="metadatafilter"></a>
#### 6.3.9 MetadataFilter ✨ v0.18.0

Since 0.18.0 `VectorStore` supports **backend-consistent metadata filtering**: `similarity_search_with_filter(&query_embedding, k, Some(&filter))`. `filter: None` is equivalent to the old `similarity_search`; backends that don't override filtering return an explicit `VectorStoreError::UnsupportedFilter` — **the filter is never silently dropped for a full result**.

```rust
use langchainrust::{FilterOp, MetadataFilter};

// Single condition: field equals
let f = MetadataFilter::field("category", FilterOp::Eq, "news");
// AND / OR combination
let f2 = MetadataFilter::and(vec![
    MetadataFilter::field("year", FilterOp::Gte, 2024),
    MetadataFilter::field("author", FilterOp::In, vec!["alice", "bob"]),
]);

let found = store
    .similarity_search_with_filter(&qvec, 5, Some(&f2))
    .await?;
```

| Operator | Meaning |
|----------|---------|
| `Eq` / `Ne` | equals / not-equals |
| `Gt` / `Gte` / `Lt` / `Lte` | numeric / date range comparison |
| `In` / `Nin` | in-set / not-in-set (value is an array) |

Backends with filtering: in-memory / file / Qdrant / Pinecone / Chroma / LanceDB / Neo4j / PGVector (`pgvector-storage` feature). Third-party `VectorStore` implementations that want filtering override `similarity_search_with_filter` and translate `MetadataFilter` into their native query syntax; backends that don't rely on the default implementation (reporting `UnsupportedFilter` for filter requests). `SelfQueryRetriever` is built on top of this layer (see next section).

<a id="multimodal-rag"></a>
#### 6.3.10 Multimodal RAG (Mixed Image-Text Retrieval) ✨ v0.22.4

In text-only RAG, images are second-class citizens — findable at best via alt text; their visual content never enters the index. Multimodal RAG uses [`VisionEmbeddings`](#6213-vision-embeddings-one-shared-image-text-vector-space--v0224) to embed **images and text into one vector space**, so "what's in the picture" becomes answerable. Two wrappers (in `lc-rag`, no feature gate):

**`MultimodalChunker` — splits an ordered mixed-media stream into modality-tagged `Document`s:**

```rust
use langchainrust::retrieval::{
    ImageAsset, MediaBlock, MultimodalChunkConfig, MultimodalChunker,
};

let chunker = MultimodalChunker::with_config(
    MultimodalChunkConfig::default()
        .with_chunk_chars(800)                        // max chars per text chunk (UTF-8 boundary-safe); default None = one document per text block
        .with_metadata("source", "product-manual-v3"), // common metadata inherited by every document
);
let blocks = vec![
    MediaBlock::Text("Overview: these running shoes feature …".into()),
    MediaBlock::Image(
        ImageAsset::new("https://cdn.example.com/shoe-red.jpg")
            .with_caption("Red sneakers, exterior view")
            .with_mime("image/jpeg"),
    ),
    MediaBlock::Text("The size chart is as follows …".into()),
];
let docs = chunker.chunk(&blocks); // input order preserved; whitespace-only text blocks skipped; each image is its own document
```

An image document's body text is its caption (may be empty); modality information goes into reserved metadata keys: `mm_kind` (`text`/`image`), `mm_url`, `mm_caption`, `mm_mime` — `mm_*` is a reserved prefix and overwrites same-named common-metadata entries.

**`MultimodalRetriever` — embeds both modalities with one vision model and retrieves:**

```rust
use std::sync::Arc;
use langchainrust::embeddings::{ImageInput, QwenVisionEmbeddings};
use langchainrust::retrieval::{ModalityFilter, MultimodalRetriever};
use langchainrust::InMemoryVectorStore; // or any VectorStore (Qdrant/Pinecone/PG…)

let vision = Arc::new(QwenVisionEmbeddings::from_env_result()?);
let store = Arc::new(InMemoryVectorStore::new()); // dimension is pinned by the first vectors ingested
let retriever = MultimodalRetriever::new(store.clone(), vision.clone());

// Ingest: images via batched embed_image, text chunk by chunk via embed_text; original order is restored before writing
retriever.add_documents(docs).await?;

// Text query → mixed image/text hits (default Any); narrow to images-only or text-only
let hits = retriever.retrieve_modality("red sneakers", 5, ModalityFilter::Images).await?;
let scored = retriever.retrieve_with_scores_modality("size chart", 5, ModalityFilter::Any).await?;

// The reverse: image-to-image / image-to-text (photo-to-same-product, finding the paragraph a figure belongs to)
let more = retriever
    .retrieve_by_image(&ImageInput::from_url("https://cdn.example.com/query.jpg"), 5, ModalityFilter::Any)
    .await?;
```

**Key behaviors and boundaries**: ① query vectors must come from the same vision model (text goes through its `embed_text`, not a text-only embedding model); ② modality filtering is pushed down to the storage backend (`mm_kind` metadata filter) **and** re-checked on the result side — even a custom backend that silently ignores filters cannot leak the wrong modality into a narrowed query; ③ image-document `mm_url` accepts an http(s) URL or a complete `data:` URI (inline base64); ④ the Cohere backend cannot server-fetch URLs — resolve images to data URIs yourself before ingest, or use DashScope; ⑤ retrieval returns `Document`s; what the generation side does with images (multimodal LLM / caption fallback) is the application's decision.

---


### 6.4 BM25

BM25 is a classic keyword retrieval algorithm that scores relevance based on term frequency and document length. Unlike vector retrieval (semantic similarity), BM25 excels at exact keyword matching — searching "Rust ownership" prioritizes documents containing those exact words. No embedding model needed, zero cost, fast.

#### 6.4.1 BM25Retriever (Keyword Search)

```rust
use langchainrust::{BM25Retriever, Document};

let retriever = BM25Retriever::new();

retriever.add_documents_sync(vec![
    Document::new("Rust is a systems programming language"),
    Document::new("Python is a scripting language"),
    Document::new("JavaScript is for web development"),
]);

let results = retriever.search("systems programming", 3);

for result in results {
    println!("Document: {}", result.document.content);
    println!("Score: {}", result.score);
}
```

#### 6.4.2 BM25 Parameters

k1 controls term frequency saturation (higher = more weight on frequent terms), b controls document length normalization (higher = more penalty for long docs). Defaults k1=1.5, b=0.75 work well for most cases.

| Parameter | Default | Description |
|-----------|---------|-------------|
| k1 | 1.5 | Term frequency saturation |
| b | 0.75 | Document length normalization |

```rust
let retriever = BM25Retriever::with_params(2.0, 0.5);
```

#### 6.4.3 ChunkedBM25Retriever (Parent-Child)

Solves the "small chunk matches but loses context" problem: documents are split into leaf chunks for the BM25 index, and when multiple leaf chunks from the same parent match, they're automatically merged into the full parent document.

```rust
use langchainrust::{ChunkedBM25Retriever, AutoMergingConfig, ChunkedDocumentStore};

let config = AutoMergingConfig::new()
    .with_leaf_size(400)      // Leaf chunk size
    .with_threshold(0.5);     // Merge when 50%+ leaves match

let store = Arc::new(ChunkedDocumentStore::new());
let mut retriever = ChunkedBM25Retriever::with_config(store, config);

retriever.add_document(Document::new("Long document..."));

let results = retriever.search("keyword", 5);

for result in results {
    if result.is_merged() {
        println!("Merged: {}", result.content());
    } else {
        println!("Leaf: {}", result.content());
    }
}
```

#### 6.4.4 Small-to-Big Retrieval: Sentence Windows / Parent Documents ✨ v0.24.0

`ChunkedBM25Retriever`'s parent merge is **threshold-gated** (parents only merge when the hit ratio crosses `AutoMergingConfig`). v0.24.0 adds two unconditional "small-to-big" retrievers in the LlamaIndex tradition: **match the smallest semantic unit for precision, then feed the model its full surrounding context**.

**Sentence window** — single sentences are indexed; a hit returns a window of N sentences on each side (defaults `window=2`, `top_k=3`; windows from the same source document are deduplicated to one):

```rust
use langchainrust::retrieval::RetrieverTrait;
use langchainrust::SentenceWindowRetriever;

let retriever = SentenceWindowRetriever::from_documents(docs)
    .with_window(2)    // two sentences on either side of the hit
    .with_top_k(3);

let windows = retriever.retrieve("Rust async runtime", 3).await?;
```

**Parent document** — tiny leaf chunks exist only for matching; any leaf hit returns the **entire parent document** (no threshold, no ratio):

```rust
use langchainrust::{InMemoryChunkedDocumentStore, ParentDocumentRetriever};

let store = Arc::new(InMemoryChunkedDocumentStore::new());
// (parent_id, chunk_ids): chunk ids look like {parent_id}::{segment};
// re-adding the same parent is an idempotent replacement.
let (_parent_id, _chunk_ids) = store
    .add_parent_with_chunks(parent_doc, vec!["leaf 1".into(), "leaf 2".into()])
    .await?;

let retriever = ParentDocumentRetriever::new(store);
// with_config(store, AutoMergingConfig) tunes leaf splitting; .inner() borrows the BM25 underneath
let parents = retriever.retrieve("query", 4).await?;
```

| Retriever | Match unit | Return unit | Merge condition |
|---|---|---|---|
| `ChunkedBM25Retriever` | Leaf chunk | Leaf or parent | Hit ratio crosses the `AutoMergingConfig` threshold |
| `SentenceWindowRetriever` | Single sentence | ±N-sentence window | Unconditional (deduped per source) |
| `ParentDocumentRetriever` | Leaf chunk | Entire parent document | Unconditional — any leaf hit returns the parent |

---


### 6.5 Hybrid Retrieval

Vector retrieval excels at semantic similarity, BM25 excels at keyword matching — they complement each other. Hybrid retrieval uses both and merges results with RRF (Reciprocal Rank Fusion), achieving higher recall than either method alone.

#### 6.5.1 RRF Fusion Algorithm

```
RRF_score(d) = Σ 1/(k + rank(d))
```

Where k=60, rank(d) is document rank in each result list.

#### 6.5.2 UnifiedHybridIndex

All-in-one hybrid retrieval: internally maintains both BM25 and vector indexes, auto-dual-indexes when adding documents, auto-dual-retrieves + RRF merges on query. No need to manually manage two indexes.

```rust
use langchainrust::{
    UnifiedHybridIndex, HybridIndexConfig, OpenAIEmbeddings, InMemoryVectorStore, VectorStore,
};

let config = HybridIndexConfig::new()
    .with_chunk_size(500)
    .with_top_k(10, 10)        // BM25_k, Vector_k
    .with_rrf_k(60);

let embeddings = Arc::new(OpenAIEmbeddings::new(api_key));
let vector_store: Arc<dyn VectorStore> = Arc::new(InMemoryVectorStore::new());
let index = UnifiedHybridIndex::with_config(embeddings, vector_store, 1536, config);

// Auto-build dual index
index.add_document(Document::new("Document content")).await?;

// Hybrid search
let results = index.retrieve("query", 5).await?;

for result in results {
    println!("Content: {}", result.document.content);
    println!("RRF Score: {}", result.score);
}
```

#### 6.5.3 Weighted Fusion & MMR Diversity ✨ v0.23.0

RRF only considers ranks: the two legs have no adjustable weights, and one narrow topic can fill the whole top-k. v0.23.0 added two first-class knobs to `UnifiedHybridIndex`:

**Weighted linear fusion** — alongside the default `FusionMode::Rrf`, `FusionMode::Weighted { bm25_weight, vector_weight }` min-max normalizes scores inside the candidate pool before weighting:

```rust
use langchainrust::{FusionMode, HybridIndexConfig, UnifiedHybridIndex};

let config = HybridIndexConfig::new()
    .with_fusion(FusionMode::Weighted { bm25_weight: 0.3, vector_weight: 0.7 });
let index = UnifiedHybridIndex::with_config(embeddings, vector_store, 1536, config);
```

**MMR (Maximal Marginal Relevance)** — greedily picks the candidate with the highest *relevance minus similarity to what is already selected*, with a λ dial: `λ=1` is plain relevance, `λ=0` maximizes diversity (0.5–0.7 is the usual range):

```rust
use langchainrust::mmr;

// As an index method: pool 20 fused candidates, run one extra embedding pass over
// those 20, return a diversified 5.
let picks = index.retrieve_mmr("query", 20, 5, 0.6).await?;

// Or run the pure algorithm over your own (id, relevance, embedding) triples.
let ids: Vec<String> = mmr(&candidates, 0.6_f32, 5);
```

Pool-internal normalization means the λ trade-off has the same meaning under both RRF and weighted fusion.

#### 6.5.4 Late Chunking Dual-Leg Injection ✨ v0.24.0

[Late Chunking](#6212-late-chunking--v0210) solved "per-chunk embeddings lose full-document context", but the v0.21 `late_chunk` only produced `LateChunk`s — ingesting them was on you. v0.24.0 plugs them into **both legs** of the hybrid index in one call: pooled vectors go to the vector index while the same chunk texts go into the BM25/parent-document store:

```rust
use langchainrust::{late_chunk, LateChunkConfig, UnifiedHybridIndex};

let config = LateChunkConfig::new().with_chunk_size(1024).with_chunk_overlap(128);
let chunks = late_chunk(&token_embedder, &document.content, &config).await?;

// Both legs register under the same deterministic ids ({parent_id}::{segment}),
// so fusion resolves them to one parent result; re-adding the same parent is an
// idempotent replacement.
let parent_id = index.add_late_chunked_document(document, &chunks).await?;
```

If you only need the vector leg, the free function (available since v0.23.0) `late_index_in(&vector_store, &embedder, parent_key, text, &config)` does "token-level embed → pool → ingest" in one backend-agnostic step (ids look like `{parent_key}::{i}`). Ownership checks, incremental replacement and observable cleanup are covered in [6.2.12](#6212-late-chunking--v0210).

#### 6.5.5 Retrieval Mode Comparison

| Mode | Content Storage | Lookup | Use Case |
|------|------------------|--------|----------|
| SimpleVector | InMemoryVectorStore | No lookup | Vector-only, simple |
| BM25 Only | ChunkedDocumentStore | Lookup | Keyword-only |
| Hybrid | ChunkedDocumentStore (shared) | Lookup | Combined (recommended) |

#### 6.5.6 Native Hybrid Search (Qdrant Query API) ✨ v0.21.0

`UnifiedHybridIndex` fuses with RRF on the client, which requires pulling both candidate lists back into memory. `QdrantVectorStore` (≥ 1.10) can push **multi-branch recall + fusion** down to the server-side Query API — a single network round trip. The capability is detected via the `NativeHybridSearch` trait — stores without it fail explicitly and point you to client-side RRF, never silently degrade.

```toml
langchainrust = { version = "0.37", features = ["qdrant-integration"] }
```

```rust
use langchainrust::vector_stores::{
    FusionMethod, NativeHybridQuery, NativeHybridSearch, QdrantConfig, QdrantVectorStore,
};

let store = QdrantVectorStore::new(
    QdrantConfig::new("http://localhost:6334", "my-collection").with_vector_size(1536),
).await?;

assert!(store.supports_native_hybrid());

let query = NativeHybridQuery::new(
    vec![dense_vec, sparse_vec],   // ≥ 2 query vectors, same dimension
    10,                            // final top-10
)?
.with_fusion(FusionMethod::Rrf)    // or FusionMethod::Dbsf
.with_prefetch_limit(50);          // per-branch recall, default max(limit*2, 10)

let results = store.native_hybrid_search(&query).await?; // server-side fusion
```

**Key behaviors**: `NativeHybridQuery::new` validates ≥ 2 vectors with matching dimensions; `FusionMethod` maps directly to Qdrant's `rrf` / `dbsf`; calling a store without native support returns an explicit error pointing to the client-side RRF fallback.

---


### 6.6 MultiQueryRetriever

A user's query may not match document wording, causing retrieval misses. MultiQueryRetriever uses an LLM to rewrite one query into multiple variations, retrieves for each, then merges and deduplicates — improving recall.

It's positioned as a "query expansion" enhanced retriever: it turns one retrieval into many, using different phrasings to fish the same corpus, specifically addressing **insufficient recall**. The typical scenario is free-form user questions and inconsistent document terminology — the document says "DB connection timeout", the user asks "database timeout", a single retrieval's keywords don't line up, and the relevant passage never makes it into the Top-K. Retrieving multiple variations in parallel is like opening the book with several phrasings at once, so misses become much less likely. It suits recall-sensitive scenarios where you'd rather return more and let downstream precision-ranking pick the best.

#### 6.6.1 Use Cases

| Scenario | Symptom | Suggestion |
|---|---|---|
| User query wording doesn't match document terminology | Low relevance, missed recalls | Use MultiQueryRetriever, multiple variations cover different phrasings |
| The same concept has several names in documents | Low hit rate for synonyms and aliases | Use MultiQueryRetriever, LLM rewriting produces synonymous expressions |
| Query is short and vague, intent not expanded | Retrieval results scattered, unfocused | Use MultiQueryRetriever, multi-variant rewriting splits the intent |
| Don't want extra LLM calls, limited budget | Retrieval is good enough, no extra generation wanted | Use StaticQueryGenerator or a plain retriever |
| Retrieval must be precise, small return set | Precision matters more than recall | Multi-variant recall, then reranking |

#### 6.6.2 How It Works

```
User query → LLM generates N variations → Retrieve each → Merge & dedupe → Return results
```

Key behaviors:

- **Query rewriting**: The LLM rewrites the original query into N variations, the count controlled by `with_num_queries`. Rewriting isn't just rephrasing — it also breaks the intent down from different angles, covering synonyms, abbreviations, and colloquial expressions, so each variant can hit a different kind of document.
- **Parallel retrieval**: Each variation calls the underlying retriever separately, and each path returns `k_per_query` results. Any retriever implementing `RetrieverTrait` works as the base — `SimilarityRetriever`, `BM25Retriever`, and `UnifiedHybridIndex` all fit, not limited to vector retrieval.
- **Merge & dedupe**: Aggregate the N result sets; if the same document is found by multiple variants, keep only one copy.
- **Truncated return**: The merged results are truncated to `final_k`, returning the final Top-K. Multi-variant recall amplifies the return volume, and `final_k` is the final gate controlling how many results feed downstream.

#### 6.6.3 Usage

```rust
use langchainrust::{MultiQueryRetriever, SimilarityRetriever, OpenAIChat};
use std::sync::Arc;

let llm = OpenAIChat::new(config);
let retriever = Arc::new(SimilarityRetriever::new(store, embeddings));

let multi_query = MultiQueryRetriever::new(llm, retriever)
    .with_num_queries(3)
    .with_k_per_query(5)
    .with_final_k(10);

let docs = multi_query.retrieve_multi("database timeout").await?;
```

Parameters:

| Parameter | Purpose | Example |
|---|---|---|
| `with_num_queries` | Number of query variations the LLM generates; more variations mean wider coverage but more expensive LLM calls | `3` |
| `with_k_per_query` | Number of results each variation retrieves; determines the recall depth per variant | `5` |
| `with_final_k` | Number of results finally returned after merge & dedupe; the final count fed downstream | `10` |

Notes:

- **LLM is not limited to OpenAI**: MultiQueryRetriever internally holds a chat model implementing `BaseChatModel` (as a trait object). The `OpenAIChat` in the example is just one of them — any provider works.
- **Parsing LLM output is the fragile point**: Query variations come from the LLM's free-text output, parsed by splitting lines. If the model output carries numbering ("1. xxx"), quotes, or extra explanation, that dirty text may be treated as a query and cause one variant to recall odd results. In production, give the model explicit output-format requirements.
- **An enhancer is not a retriever**: MultiQueryRetriever consumes `Arc<dyn RetrieverTrait>` but doesn't implement the trait itself, so it can't be wrapped by another layer of enhanced retriever.

#### 6.6.4 StaticQueryGenerator (No LLM)

Query generator that doesn't need an LLM — expands queries via a synonym table. Use when you don't want extra LLM calls, or when query patterns are predictable.

```rust
use langchainrust::StaticQueryGenerator;
use std::collections::HashMap;

let synonyms: HashMap<String, Vec<String>> = HashMap::from([
    ("database".to_string(), vec!["DB".to_string(), "storage".to_string()),
]);

let generator = StaticQueryGenerator::new()
    .with_synonym_expansion(synonyms);

let queries = generator.generate("database connection failed");
```

Key behaviors:

- **Word-level expansion**: `generate` looks up query terms in the synonym table and replaces or expands matched words into multiple variations. No LLM involved — zero extra calls, zero latency.
- **Trade-off vs MultiQueryRetriever**: StaticQueryGenerator is "dictionary-style" expansion — it only handles pre-registered synonyms and won't generate brand-new natural-language phrasings. MultiQueryRetriever is "generative" expansion — more flexible variants but more expensive. Use the former when synonyms are clear and query patterns are predictable; use the latter when corpus terminology is complex and generative rewriting is needed.
- **Returns a query list**: `generate` returns the expanded query list, and you decide how to hand them to a retriever.

---


### 6.7 HyDE Retriever

**HyDE (Hypothetical Document Embeddings)** solves the "query too short, doesn't match documents" problem: first use an LLM to generate a hypothetical answer (which may be inaccurate), then use the hypothetical answer's embedding to retrieve real documents. The hypothetical answer's wording is closer to real documents, so retrieval works better.

The idea is "write the answer first, then look it up": a short query is an old problem in vector retrieval. A phrase like "Rust concurrency" only encodes the semantics of a few keywords in its embedding, far from the expanded phrasings in documents — "async/await, thread safety, data races" — so similarity scores come out low. HyDE has the LLM write a hypothetical answer document for the query; that text's wording, sentence length, and information density are much closer to real documents, so retrieving with its embedding naturally hits more. Note that the hypothetical answer itself can be wrong — it's only used to "align the wording"; what's actually returned is the retrieved real document. Suitable for queries that are too short, too colloquial, or too far in style from documents' long-form writing.

#### 6.7.1 Use Cases

| Scenario | Symptom | Suggestion |
|---|---|---|
| Query too short (a few keywords) | Embedding captures only keywords, low similarity to long documents | Use HyDE, generate a hypothetical document first, then retrieve |
| Query colloquial, documents written long-form | Wording style mismatch, poor retrieval | Use HyDE, the hypothetical document converts colloquial to written long-form style |
| User question far from document phrasing | Vector similarity unreliable | Use HyDE to improve recall |
| Worried the hypothetical answer biases retrieval | Generated content quality is unstable | Turn on `with_include_original_query` to fold the original query into retrieval |
| Recall sufficient, only precision wanted | Retrieved results are relevant enough | No HyDE needed, retrieve directly + rerank |

**How to read these rows?** The four scenarios above where "HyDE is the fix" are really the same thing: **the user's query and the documents' phrasing are not on the same wavelength**, so vector similarity scores unreliable. HyDE's job is to have the LLM first "expand the query into a paragraph that reads like a document", then retrieve with that paragraph's embedding — once the wording aligns, recall improves. Take searching "HDFS 性能": the embedding only recognizes those 4 words, while the document writes "HDFS small-file reads under high concurrency are bounded by namenode memory and RPC overhead" — 4 words versus a whole sentence of specialized description, so similarity is obviously low; HyDE has the LLM write a plausible hypothetical answer first, whose style mirrors the real documents, then searches. Note again that the hypothetical answer can be wrong — it only serves to "align the wording"; what's returned is still the real document. The last row is the reverse — **if you already retrieve well, don't use HyDE**; it just burns an extra LLM call, so retrieving directly + reranking is cheaper.

#### 6.7.2 How It Works

```
User query → LLM generates hypothetical document → Retrieve using hypothetical doc → Return real docs
```

Key behaviors:

- **Generate a hypothetical document**: The LLM writes a plausible-looking answer (the hypothetical answer) for the query. The value of this step isn't "answering correctly" but "writing like a document" — fleshing a short query into long-form text in the same style as real documents.
- **Retrieve with the hypothetical document**: Hand the hypothetical document to the underlying retriever. In the example the base is `SimilarityRetriever`, which first embeds the hypothetical document internally, then computes similarity against the documents in the store. So HyDE itself doesn't need a separate embedding-model parameter — vectorizing the hypothetical document is handled by the underlying retriever.
- **Return real documents**: Both hitting and ranking happen between "hypothetical document ↔ real documents", and what's finally returned is the real documents, not the hypothetical one. The hypothetical document only exists at the retrieval moment and is discarded after use.

#### 6.7.3 Usage

```rust
use langchainrust::{HyDERetriever, SimilarityRetriever, OpenAIChat, OpenAIEmbeddings};
use std::sync::Arc;

let llm = OpenAIChat::new(config);
let embeddings = Arc::new(OpenAIEmbeddings::new(api_key));
let base_retriever = Arc::new(SimilarityRetriever::new(store, embeddings));

let hyde = HyDERetriever::new(llm, base_retriever)
    .with_k(5)
    .with_include_original_query(true);

let docs = hyde.retrieve("Rust concurrency").await?;
```

Parameters:

| Parameter | Purpose |
|---|---|
| `with_k(5)` | Final number of results returned; returns the top k real documents to downstream |
| `with_include_original_query(true)` | Whether to use the original query together with the hypothetical document as retrieval entry points. When on, it's effectively dual-path retrieval — "original phrasing + hypothetical answer" — reducing the risk of the hypothetical answer biasing results |

Notes:

- **LLM is not limited to OpenAI**: HyDERetriever holds a chat model implementing `BaseChatModel` (trait object); the `OpenAIChat` in the example is just one of them.
- **The underlying retriever is an interface**: HyDE consumes `Arc<dyn RetrieverTrait>`; `SimilarityRetriever`, `BM25Retriever`, and `UnifiedHybridIndex` can all serve as the base. For keyword retrieval too, a hypothetical document contains more complete keywords than a short query, so it helps there as well.
- **An enhancer is not a retriever**: Like MultiQueryRetriever, HyDERetriever doesn't implement `RetrieverTrait` itself and can't be wrapped by another enhancement layer.

---

<a id="selfqueryretriever"></a>

### 6.8 SelfQueryRetriever ✨ v0.18.0

Users ask in natural language, but the fields in the documents are structured metadata — "last year's tech news" implicitly means `year >= 2024 AND category = tech`. SelfQueryRetriever has the LLM split the query into `{query, filter}`: the cleaned query goes to vector retrieval, and the parsed `MetadataFilter` goes to `similarity_search_with_filter` for metadata filtering (built on the unified filtering layer).

```rust
use langchainrust::{SelfQueryRetriever, OpenAIChat};
use std::sync::Arc;

let retriever = Arc::new(SelfQueryRetriever::new(
    OpenAIChat::new(config),
    store,          // Arc<dyn VectorStore>
    embeddings,     // Arc<dyn Embeddings>
    vec!["category".to_string(), "year".to_string()], // allowed_attributes whitelist
));

let docs = retriever.retrieve("last year's tech news", 5).await?;
```

Key behaviors:

- **Whitelist against arbitrary fields**: `allowed_attributes` is the only field set allowed in the filter; if the LLM builds a filter referencing a field outside it, the whole filter is dropped with a warning and retrieval falls back to unfiltered (so a hallucinated field can't produce an empty result).
- **Structured first, text fallback**: splitting goes through `structured_call` (same path as Guardrails / Evaluation) to get structured arguments; models without structured output fall back to treating the whole text as the query.
- **Composes in LCEL**: implements `RetrieverTrait`, so it can be wrapped by `RetrieverRunnable` and composed like any other retriever.

Contrast: MultiQuery / HyDE solve **low recall** (query variants, hypothetical documents); SelfQuery solves **implicit filter intent in the query** — use it when the corpus has structured metadata and user queries carry filter conditions.

---

<a id="contextual-retrieval"></a>

### 6.9 Contextual Retrieval ✨ v0.21.0

Anthropic's index-time enhancement: on its own, each chunk lacks the context of "where it sits in the whole document", so semantically related but differently-worded content often goes unretrieved. `ContextualEnhancer` runs at **index time**: a small LLM writes a 1-2 sentence context blurb per chunk, prepended to the content before ingestion — retrieval hit rates improve noticeably.

```rust
use langchainrust::retrieval::contextual::{ContextualConfig, ContextualEnhancer};
use langchainrust::retrieval::Document;

let enhancer = ContextualEnhancer::new(llm)   // any BaseChatModel (a small model keeps cost down)
    .with_config(ContextualConfig::new().with_max_concurrency(4)); // concurrency cap, default 4

let docs = vec![Document::new("Revenue grew 3% year over year.")];
let enhanced = enhancer.enhance_documents(&docs).await;

// enhanced[0].content = "<LLM-generated context>\nRevenue grew 3% ..."
// enhanced[0].metadata["contextual_context"] = the context text (searchable, auditable)
// then index_documents(enhanced) as usual
```

**Key behaviors**:

- **Idempotent**: documents already carrying `contextual_context` metadata are skipped — repeated calls never stack
- **Fail-open**: a per-chunk LLM failure logs a warning and indexes the original text; indexing is never blocked
- **Cost note**: one LLM call per chunk — estimate the bill on large corpora; prefer a cheap small model

---

<a id="semantic-cache"></a>

### 6.10 Semantic Cache ✨ v0.21.0

Re-retrieving the vector store for identical or near-identical questions is pure waste. `CachedRetriever` wraps any `RetrieverTrait`: a **lexical hit** (byte-identical query) returns from cache and skips the embedder entirely; otherwise it computes **cosine similarity** against cached query vectors and hits above the threshold.

```rust
use std::sync::Arc;
use langchainrust::retrieval::{CachedRetriever, SemanticCacheConfig, RetrieverTrait};
use langchainrust::Embeddings;

let cached = CachedRetriever::new(
    Arc::new(inner_retriever),   // any RetrieverTrait
    Arc::new(embeddings),        // used to embed the query
    SemanticCacheConfig::new()
        .with_threshold(0.95)    // semantic hit threshold, default 0.95
        .with_max_entries(256)   // FIFO capacity, default 256
        .with_ttl(Some(std::time::Duration::from_secs(600))), // optional TTL
);

let docs = cached.retrieve("apple", 3).await?;   // miss → retrieve and cache
let fast = cached.retrieve("apple", 3).await?;   // lexical hit, zero cost

cached.cache().invalidate();                      // invalidate after corpus updates
```

**Key behaviors**: `k` is part of the cache identity (same query, different k → separate entries); embedding failure propagates and nothing is cached; `add_documents` auto-`invalidate()`s. When combining with guardrails, put `GuardedRetriever` inside the cache (see Retrieval Rail).

---


### 6.11 Reranking

Initial retrieval may return less-relevant results. Rerankers re-score retrieval results, pushing the most relevant to the top for better precision.

It's positioned as a precision-ranking step "after recall, before feeding the model". The first retrieval (recall) pursues "don't miss anything" and would rather return more; reranking does one more strict scoring pass over the recalled results, pushing irrelevant ones down and the most relevant to the front, then keeps `top_n` for downstream. The problem it solves is **insufficient precision** — recalled results are mixed with irrelevant passages, and feeding all of them to the LLM dilutes attention and wastes context. It pairs well with recall-expanding enhancers like MultiQueryRetriever and HyDE: the enhancer casts a wider net, reranking curates the catch.

#### 6.11.1 Use Cases

| Scenario | Symptom | Suggestion |
|---|---|---|
| Many recall results with uneven relevance | Relevant documents buried among irrelevant ones | Use reranking, push the most relevant to the front |
| Pairing with MultiQuery/HyDE | Multi-variant recall amplifies volume and adds noise | Rerank, keep only `top_n` for downstream |
| Single retrieval, results already precise | The first few results are what you want | No reranking needed, save one scoring pass |
| Want a controllable return count | Per-path recall volume is uncontrollable | Use `with_top_n` to fix the final count |

#### 6.11.2 Supported Rerankers

| Reranker | Description |
|----------|-------------|
| **KeywordReranker** | Keyword matching reranking |
| **BM25Reranker** | BM25 formula reranking |

Neither needs an extra model call — both score the passed-in retrieval results directly, fast and cheap. The difference lies in how refined the scoring formula is; how to choose is shown below:

| How to choose | KeywordReranker | BM25Reranker |
|---|---|---|
| Scoring basis | Position and count of query keywords in documents | BM25 formula: term frequency + rarity + document-length normalization |
| Complexity | Simple, keyword hits score high | More precise, better discrimination |
| Embedding model needed? | No | No |
| Adjustable parameters | None | `with_params(k1, b)`, controls term-frequency saturation and length-penalty strength |
| Best for | Fast, rough, small result sets | Large result sets, need finer discrimination |

#### 6.11.3 KeywordReranker

Rerank based on keyword matching — more query keywords appearing in a document and earlier in the text means a higher score. Simple and fast, no embedding model needed.

```rust
use langchainrust::{KeywordReranker, RerankingExecutor};

let reranker = Box::new(KeywordReranker::new());

let executor = RerankingExecutor::new(reranker)
    .with_top_n(5)
    .with_min_score(0.5);

let reranked = executor.rerank("Rust programming", search_results)?;
```

Key behaviors:

- **Scoring mechanism**: Counts the occurrences and positions of query keywords in each retrieved result — more occurrences and earlier positions mean higher scores. This is "keyword-hit" scoring and doesn't involve semantics.
- **Keep top_n**: `with_top_n(5)` means only the top 5 are kept after reranking and the rest discarded; `rerank` returns exactly those 5, so downstream gets a deterministic count.
- **Minimum-score filtering**: `with_min_score(0.5)` sets a score floor; results below it are filtered out, used to drop clearly irrelevant results; if unset, nothing is filtered.
- **Decoupled from retrieval**: `rerank` accepts the passed-in `search_results` list and doesn't care which retriever produced them, so it can follow any retrieval results — `SimilarityRetriever`, MultiQueryRetriever, HyDE, and so on.

#### 6.11.4 BM25Reranker

Rerank using the BM25 formula — more precise than KeywordReranker, considering term frequency saturation and document length normalization. Adjustable k1/b parameters.

```rust
use langchainrust::{BM25Reranker, RerankingExecutor};

let reranker = Box::new(BM25Reranker::new()
    .with_params(2.0, 0.5));

let executor = RerankingExecutor::new(reranker).with_top_n(5);

let reranked = executor.rerank("Rust programming", results)?;
```

Key behaviors:

- **Scoring mechanism**: Scores with the BM25 formula, adding three considerations over keyword hits — term-frequency saturation (diminishing marginal returns once a term appears enough), document-length normalization (one more occurrence in a long document isn't remarkable), and inverse document frequency (rarer terms matter more).
- **Adjustable parameters**: The two parameters of `with_params(k1, b)` control the strength of term-frequency saturation and length normalization respectively; the example `(2.0, 0.5)` is a common starting point and can be fine-tuned on real data.
- **Keep top_n**: `with_top_n(5)` determines the final count kept — only the top 5 are returned after reranking. The example doesn't set `with_min_score`, so nothing is filtered by score by default.
- **Also model-free**: Like KeywordReranker, no embedding model is needed — it scores already-retrieved results directly, keeping cost controlled.

#### 6.11.5 Neural Reranking: Cohere / Jina Cross-Encoders ✨ v0.24.0

Lexical rerankers are free and offline; when recall quality matters, use a hosted **cross-encoder** that scores the query and each candidate jointly — substantially more accurate than a vector dot product. v0.24.0 unifies both providers behind one async trait, so swapping vendors doesn't touch call-site code.

```rust
use langchainrust::retrieval::RetrieverTrait;
use langchainrust::{rerank_async, CohereRerank, SearchResult};

// An empty key falls back to COHERE_API_KEY; default model rerank-multilingual-v3.0
let cohere = CohereRerank::new("")
    .with_model("rerank-v3.5")          // optional
    // .with_base_url("https://api.cohere.com")  // tests can point this at a mock
    .no_proxy();                        // bypass ambient proxy env (server-to-server)

// Overshoot on recall, let the cross-encoder pick the final shortlist.
let pool: Vec<SearchResult> = retriever.retrieve_with_scores("query", 20).await?;
let top: Vec<SearchResult> = rerank_async(&cohere, "query", pool, 5).await?;
```

- `AsyncReranker` has one method: `score_async(&self, query: &str, documents: &[Document]) -> Result<Vec<f32>, RerankingError>`; `JinaRerank::new("")` reads `JINA_API_KEY` and defaults to `jina-reranker-v2-base-multilingual`, with the same `.with_base_url()` / `.with_model()` / `.no_proxy()` builders;
- `rerank_async` maps the API's `results[].index` **back to your input positions** (provider order isn't guaranteed), sorts by score descending, then truncates to `top_n`; an empty candidate pool returns an empty `Vec`;
- A malformed response body is an **explicit error**, not silently unsorted input masquerading as a result.

> For diversity reranking (MMR) and weighted fusion, see `retrieve_mmr` / `mmr` in the [Hybrid Retrieval](#65-hybrid-retrieval) section above.

---


### 6.12 FileVectorStore ✨ v0.4.1

JSON-persisted vector store. Bridges the gap between InMemory (not persistent) and external databases (too heavy).

It serializes **vectors + documents** to JSON on a disk file: data survives process exit, and after a restart you can load the previous data back with the same `new(path, dim)`; no database to install and no network dependency. It suits demos, offline use, and small-scale local knowledge bases — the "need persistence but don't want to run a service" cases.

Workflow: `FileVectorStore::new(path, 4).await` specifies the on-disk path and vector dimension (**creation is async, needs `.await`**) → `add_documents(docs, embeddings)` stores a batch of "documents + vectors" → `similarity_search(&query, k)` returns the top-k for a query vector. Write operations are persisted automatically, no manual saving needed.

#### 6.12.1 Create and Load

| Parameter | Meaning |
|---|---|
| `path` | JSON file path (e.g. `./vectors.json`) |
| `dim` | Vector dimension (e.g. 4), fixed when the store is created |

Loading: call `FileVectorStore::new(path, dim).await` again with the same `path` + `dim` to read back the previously persisted data. The dimension is fixed at creation; later `add_documents` calls with mismatched-dimension vectors error out directly, preventing contamination of the same index.

#### 6.12.2 Usage

```rust
use langchainrust::{FileVectorStore, VectorStore, Document, MockEmbeddings};
use std::path::PathBuf;

let path = PathBuf::from("./vectors.json");
let store = FileVectorStore::new(path, 4).await?;  // 4 dimensions (async creation)

let docs = vec![
    Document::new("Rust focuses on safety and performance").with_id("rust"),
    Document::new("Python is great for rapid development").with_id("python"),
];
let embeddings = vec![
    vec![1.0, 0.0, 0.0, 0.0],
    vec![0.0, 1.0, 0.0, 0.0],
];
let ids = store.add_documents(docs, embeddings).await?;

let query = vec![0.9, 0.1, 0.0, 0.0];
let results = store.similarity_search(&query, 2).await?;

// Persistence: file is automatically written; load with new(path, dim) on restart
store.clear().await?;
```

**Features**: Atomic write (tmp+rename), dimension validation, cross-instance persistence.

#### 6.12.3 Key Behaviors

| Behavior | Description |
|---|---|
| JSON persistence | Vectors + documents are written to a JSON file, survive restarts |
| Atomic write | Writes a temp file first, then renames; power loss/crash won't corrupt the existing file |
| Dimension validation | Dimension fixed at creation; wrong-dimension vectors error out |
| Honest deletion | Deleting a non-existent document returns `DocumentNotFound`, doesn't pretend success |
| Cross-instance persistence | Any instance can read the file at the same path (shared disk / demo scenarios) |
| Pure storage | Vectors are generated by the caller and passed in; `similarity_search` also directly takes a query vector |

#### 6.12.4 Use Cases

- Demo / prototype: don't want to install a database service just for a demo.
- Offline small-scale knowledge base: small local data, a JSON file is enough.
- No external service: no network dependency, works out of the box.
- Small data but must survive restart: memory loses it, files don't.

#### 6.12.5 How to Choose

| Your situation | Recommendation |
|---|---|
| Data can be lost, in-process is fine | `InMemoryVectorStore` |
| Need persistence, small data, no service | `FileVectorStore` |
| Long documents need chunked retrieval | `ChunkedVectorStore` + document store |
| Large data / high concurrency / production | Professional vector database (e.g. Chroma / Qdrant / Pinecone) |

---

<a id="computerusetool"></a>

### 6.13 GraphRAG (Knowledge Graph RAG)
`GraphRAG` organizes documents with an entity–relation knowledge graph: entities and relations are extracted and stored, and queries traverse the graph. It suits multi-hop relational questions — answering "who relates to whom, via what" better than pure vector similarity.

- Entity / relation extractors + `GraphStore` graph storage
- Leiden community detection (clustering + hierarchy)
- Graph queries `query` (subgraph retrieval + evidence back-reference)

> Full API, constraints and code samples in [**附录.1.4 GraphRAG (Knowledge Graph RAG)**](#附录14-graphrag-knowledge-graph-rag)


> **Related capabilities:** [CorrectiveRAG / AdaptiveRAG (see appendix)](#附录12-correctiverag)

## Chapter 7 · Protocols & Interop

### 7.1 MCP

> **Cargo feature (v0.31+):** opt-in. Enable it with `features = ["mcp"]`.

[MCP](https://modelcontextprotocol.io) (Model Context Protocol) is the tool protocol standard introduced by Anthropic. As of 0.22.4, lc-mcp ships **three client tracks** — pick by the shape of the peer:

- **Stateless track `StatelessMcpClient` (since v0.22.0)**: the framework's own 2026-07-28 single-request protocol — every request is a self-contained JSON-RPC HTTP POST (with `Mcp-Method` / `Mcp-Name` routing headers and `_meta`), **no handshake, no session**; talks directly to a server started via `MCPServer::serve_http`.
- **Official stdio track `StdioMcpClient` (since v0.22.4)**: spawns a local subprocess and runs the full `initialize` handshake — for local stdio servers in the Claude Desktop / Cursor ecosystem.
- **Official Streamable HTTP track `StreamableMcpClient` (since v0.22.4)**: for remote Streamable HTTP servers deployed with the official TS/Python SDKs — full handshake, server-assigned `Mcp-Session-Id`, JSON/SSE content negotiation, and an optional OAuth 2.1 token provider.

Tools from all three tracks are adapted to `BaseTool` through the same `MCPToolAdapter`.

> **History**: 0.22.0 removed the old handshake-based `MCPClient` (SSE transport, the old stdio client, the event-stream/partial-content surface) in favor of a single track. 0.22.4 brought the two **official-protocol** tracks (stdio and Streamable HTTP) back under the banner of official-protocol compatibility — they coexist with the stateless track (not a feature-flagged either/or). Interoperability with the official **TypeScript SDK 1.30.0** and the **Python SDK** was verified 4/4 (client/server, both directions).

```rust
use langchainrust::mcp::{MCPToolAdapter, StatelessMcpClient};
use langchainrust::{BaseAgent, AgentExecutor, FunctionCallingAgent, OpenAIChat, OpenAIConfig};
use std::sync::Arc;

// Stateless connect: no handshake, this only constructs the client (never fails)
let client = StatelessMcpClient::connect("http://localhost:3001/mcp");

let tools = client.list_tools().await?;           // tools/list
println!("MCP tool count: {}", tools.len());

// Adapt to a BaseTool list and hand it to an agent.
// Note: the adapter is fail-closed by default (RequireApproval) — with no approver
// or sandbox attached, every call is rejected before leaving the process
// (ToolError::PermissionDenied). For a fully trusted intranet server, explicitly
// call allow_unattended_execution(); for production setups see
// "Tool Execution Approval & Sandbox" below.
let mcp_tools: Vec<Arc<dyn BaseTool>> = tools
    .into_iter()
    .map(|def| {
        Arc::new(
            MCPToolAdapter::new(client.clone(), def)
                .allow_unattended_execution(),
        ) as Arc<dyn BaseTool>
    })
    .collect();
let agent = FunctionCallingAgent::new(
    OpenAIChat::new(OpenAIConfig::default()),
    mcp_tools,
    None,
);
let executor = AgentExecutor::new(Arc::new(agent) as Arc<dyn BaseAgent>, vec![]);
let result = executor.invoke("Read /tmp/notes.txt".to_string()).await?;

client.close().await?;
```

`client.call_tool(name, arguments)` calls a tool directly; `MCPToolAdapter::new(client, def)` wraps tools as adapters implementing `BaseTool` (`namespaced` variant carries a `server:tool` prefix); `.with_mrtr(...)` / `.with_answer_provider(...)` handle `input_required` multi-round requests; `.with_method_rate_limiter(...)` applies method-level rate limiting.

**Failure semantics by track**: the stateless track has no connection lifecycle — `connect()` only constructs the client and sends nothing, so network/server errors surface immediately on the **first real request**, with no ~30s "waiting for auto-reconnect" hang; hitting the method-level rate limiter returns `-32002` locally without a network round trip; MRTR (multi-round task/request) without an answer provider returns `-32003`.

#### 7.1.1 Tool Execution Approval & Sandbox (fail-closed) ✨ v0.22.4 (A16)

`MCPToolAdapter` defaults to `ToolExecutionPolicy::RequireApproval`: with no allowance configured, a tool call is rejected **before it is sent to the server** (`ToolError::PermissionDenied`) — a remote tool can never execute behind the application's back. Three ways to allow execution, pick by trust level:

```rust
use langchainrust::mcp::{MCPToolAdapter, ServerSandbox, ToolCallApprover};

// 1) Full trust (self-hosted intranet server / tests): explicitly accept unattended execution
let trusted = MCPToolAdapter::new(client.clone(), def.clone())
    .allow_unattended_execution();

// 2) Sandbox: parameter-level allowlist, decided by ServerSandbox's ParamRule / EgressPolicy
let sandboxed = MCPToolAdapter::from_client(std::sync::Arc::new(client_stdio.clone()), def.clone())
    .with_sandbox(std::sync::Arc::new(sandbox));

// 3) Runtime approval gate: every run asks the approver; a human "no" means PermissionDenied and nothing leaves the process
let guarded = MCPToolAdapter::new(client.clone(), def)
    .with_approver(std::sync::Arc::new(my_human_approver));
```

#### 7.1.2 Official stdio track: `StdioMcpClient` ✨ v0.22.4

For official MCP servers in local-subprocess form (the `npx`/`uvx` servers in the Claude Desktop and Cursor ecosystems). Construction spawns the subprocess and completes the standard `initialize` handshake, yielding the server's declared capabilities/serverInfo:

```rust
use langchainrust::mcp::{StdioMcpClient, StdioCommand, MCPToolAdapter};
use std::sync::Arc;
use langchainrust::BaseTool;

// Equivalent to running: npx -y @modelcontextprotocol/server-everything
let command = StdioCommand::new("npx")
    .arg("-y")
    .arg("@modelcontextprotocol/server-everything");

// connect returns Result: handshake failure (subprocess won't start, protocol version rejected) surfaces here
let client = StdioMcpClient::connect(command).await?;

// Explicit version-negotiation policy and per-request timeout (defaults: Degrade + 60s)
// let client = StdioMcpClient::connect_with(
//     command, VersionPolicy::Reject, Duration::from_secs(30)).await?;

let tools = client.list_tools().await?;
let _ = client.ping().await?; // official keep-alive probe

// stdio clients also implement McpToolClient: adapt via from_client (fail-closed as above)
let adapter = MCPToolAdapter::from_client(
    Arc::new(client.clone()), tools.remove(0),
).allow_unattended_execution();

client.close().await?; // terminates the subprocess; a mid-connection death does not auto-reconnect (connection_lost)
```

#### 7.1.3 Official Streamable HTTP track: `StreamableMcpClient` ✨ v0.22.4

For remote Streamable HTTP servers deployed with the official SDKs: after the `initialize` handshake the server assigns an `Mcp-Session-Id`, carried by every subsequent request/notification; the transport negotiates both JSON and SSE response content types, and the server may push asynchronous notifications via HTTP 202. After a drop, `reconnect()` rebuilds the session.

```rust
use langchainrust::mcp::{StreamableMcpClient, StaticBearerToken};
use std::sync::Arc;

// Unauthenticated endpoint: handshake + version negotiation (default Degrade, 60s per-request timeout)
let client = StreamableMcpClient::connect("http://127.0.0.1:8765/mcp").await?;

// Explicit policy/timeout:
// let client = StreamableMcpClient::connect_with(
//     url, VersionPolicy::Degrade, Duration::from_secs(60)).await?;

// Fixed token (PAT / dev sidecar): on 401, one invalidate-and-retry is attempted automatically
let client = StreamableMcpClient::connect_with_token_provider(
    "https://mcp.example.com/mcp",
    Arc::new(StaticBearerToken("pat-xxx".to_string())),
).await?;

// Full OAuth 2.1 refresh semantics: implement BearerTokenProvider yourself (next section)
let client = StreamableMcpClient::connect_token(
    url, Arc::new(oauth_provider), VersionPolicy::Degrade, Duration::from_secs(60),
).await?;

client.reconnect().await?; // re-handshake after session loss, get a fresh Mcp-Session-Id
client.close().await?;
```

Both handshake tracks share the `VersionPolicy` negotiation policy: `Degrade` (default — when the peer declares a version outside the support list, pin the library's implemented version and continue) and `Reject` (strict — a version mismatch fails the handshake outright with code `-32005`; under stdio the subprocess is shut down too).

#### 7.1.4 OAuth 2.1 protected remote servers ✨ v0.22.4

Official Streamable HTTP servers commonly authorize as OAuth 2.1 **resource servers** (RFC 9728). lc-mcp provides the machine parts of the full flow; the parts needing a human (opening the consent page, receiving the redirect callback) stay with the embedding application:

1. A request without a token gets a `401` with a `WWW-Authenticate: Bearer resource_metadata="…"` challenge — `OAuthChallenge::parse(header, ..)` extracts the resource-metadata address, realm, and scopes.
2. `discover_protected_resource(url)` / `discover_authorization_server(metadata_url)` perform RFC 9728 / RFC 8414 discovery (metadata discovery and token-endpoint calls each time out at 10s).
3. The application runs the **authorization code + PKCE** flow in a browser (often with DCR dynamic client registration): the caller keeps the verifier and computes `code_challenge` itself — the library adds no new crypto dependency.
4. `OAuthTokenClient::new(token_endpoint, client_id)` handles token exchange: `exchange_authorization_code(code, redirect_uri, code_verifier)`, `refresh(..)`, `client_credentials(..)`.
5. Implement `BearerTokenProvider` (`token()` returns the current access token; on 401 the transport calls `invalidate(token)` **exactly once** and retries with a fresh token — a second 401 propagates) and attach it via `connect_with_token_provider`. For fixed tokens, the built-in `StaticBearerToken` is enough.

#### 7.1.5 Interoperability and the official server transport

- 0.22.4 adds the `ping` handling the official SDKs' keep-alive depends on, plus the full HTTP status matrix (`400/404/405/406/415/401`) and JSON/SSE content negotiation; interoperability with the official **TypeScript SDK 1.30.0** and **Python SDK** was verified 4/4 across client/server in both directions.
- Besides the stateless `serve_http`, the server now exposes an **official Streamable HTTP** endpoint: `MCPServer::serve_streamable_http(listener)` (called on `Arc<MCPServer>`, returns the endpoint URL immediately, accepts on a background task) — handshake, `Mcp-Session-Id` assignment, 202 notifications, Bearer challenge all included, so official SDK clients can connect directly. A minimal runnable example lives at `crates/lc-mcp/examples/streamable_echo_server.rs` (`cargo run -p lc-mcp --example streamable_echo_server`, supports `--port` / `--bearer`); the stdio counterpart is `stdio_echo_server.rs`.

---

#### 7.1.6 MCPServer

Symmetric to `StatelessMcpClient`: expose local `BaseTool`s as an MCP Server. Supports `initialize` / `tools/list` / `tools/call`.

```rust
use langchainrust::{MCPServer, Calculator, BaseTool};
use std::sync::Arc;

let tool: Arc<dyn BaseTool> = Arc::new(Calculator::new());
let server = MCPServer::new()
    .with_tool(tool)
    .with_server_info("my-tools", "0.1.0");

server.serve_stdio().await?;
```

`server.handle_request(req)` handles one JSON-RPC step for a custom transport; `server.serve_http(listener)` (called on `Arc<MCPServer>`, returns the endpoint URL immediately) serves the framework's own stateless HTTP service — connect directly with `StatelessMcpClient::connect(url)`; example: `crates/lc/examples/mcp_http_server.rs`. `server.serve_streamable_http(listener)` serves the **official Streamable HTTP** protocol instead — official TS/Python SDK clients can connect directly (see "Interoperability and the official server transport" above); example: `crates/lc-mcp/examples/streamable_echo_server.rs`.

#### 7.1.7 ConnectionManager (Managed Registry) ✨ v0.15.0

Hosts a managed registry of multiple `StatelessMcpClient`s — lazy construction, unified reaping:

```rust
use langchainrust::mcp::{ConnectionManager, ServerSpec};

let manager = ConnectionManager::new();
manager.register(ServerSpec::new("files", "http://localhost:3001/mcp")).await?;
manager.register(ServerSpec::new("tools", "http://localhost:3002/mcp").keep_alive()).await?;

let client = manager.client("files").await?;  // grab one server's client (lazily built)
manager.reap_idle().await;                     // reap idle handles
// manager.shutdown().await;                     // shut everything down
```

#### 7.1.8 Tool Namespacing / Discovery / Timeout ✨ v0.15.0

- **`ToolNamespace`**: tool names are prefixed `server:tool` automatically, so same-named tools across servers don't collide; `register(server, tools, conflict)` returns namespaced results you can build `MCPToolAdapter::namespaced(...)` from
- **`ToolDiscovery`**: batch discovery + health check, filtering out tools from unavailable servers
- **`ToolSpec`**: `timeout` (per-call timeout), `max_retries` and other execution policy; a timeout hits the circuit breaker

#### 7.1.9 ServerHealth / CircuitBreaker ✨ v0.15.0

Each server has a health status (`HealthStatus`) and circuit breaker:

```rust
use langchainrust::mcp::{CircuitBreaker, HealthStatus};

let breaker = CircuitBreaker::new(5); // 5 consecutive failures -> open
if !breaker.allow_request() {
    // breaker open: short-circuit immediately, no backend call
} else {
    match call_tool().await {
        Ok(v) => breaker.record_success(), // success, counter auto-resets
        Err(_) => breaker.record_failure(),
    }
}
```

`ServerHealth` records latency, error rate, and last probe time for upstream routing decisions.

#### 7.1.10 SamplingGuard (Sampling Protection) ✨ v0.15.0

Recursion protection for server-side sampling requests (`resources/sampling/createMessage`): limits nested depth, the whole chain's token budget, and total duration, so a model can't recursively sample itself into exhausting resources:

```rust
use langchainrust::mcp::SamplingGuard;

let guard = SamplingGuard::new(5, 100_000) // max nested depth 5, whole-chain token budget 100k
    .with_timeout(std::time::Duration::from_secs(60)); // whole-chain total duration cap
let lease = guard.enter(4000)?; // enter one sampling; returns a SamplingLease that frees depth on drop
```

#### 7.1.11 MCPGateway (Gateway) ✨ v0.15.0

Aggregates multiple MCP servers behind one entry point, routing by the `server` parameter:

```rust
use langchainrust::mcp::{MCPGateway, GatewayServerSpec};

let gateway = MCPGateway::new();
gateway.register(GatewayServerSpec::new("files", "http://localhost:9001/mcp")).await?;
gateway.register(GatewayServerSpec::new("db", "http://localhost:9002/mcp")).await?;
gateway.sync_all().await?; // pull tools from all servers

let tools = gateway.as_base_tools().await?; // auto-prefixed by server, no collisions
```

Companion capabilities:
- **`ServerSandbox`**: `ParamRule` (parameter allow/deny lists, type checks), `EgressPolicy` (outbound policy restricting a tool call's network / file scope)
- **`TenantGateway`**: multi-tenant isolation — per-tenant tool namespaces + quotas + access control
- **`ToolOrchestrator`**: tool DAG orchestration — auto-orders / parallelizes once dependencies are declared
- **`MethodRateLimiter`**: client-side per-method rate limiting (a hit returns -32002 without a network round trip)
- **`VersionPolicy`**: multi-version MCP protocol negotiation (`VersionPolicy::Latest` / `Pin("2024-11-05")`)

#### 7.1.12 MCP Server Primitive Wiring ✨ v0.18.0

Since v0.18.0 the client→server primitives (`resources/*` / `prompts/*` / `completion/complete`) are **registration-based**: register a data source on `MCPServer` and the methods return real data; unregistered ones still return `method_not_found` (-32601, honest boundary). The `initialize` handshake advertises `capabilities` for whatever is actually registered (`tools` is always declared).

```rust
use langchainrust::mcp::{MCPError, MCPServer, Resource, ResourceContent, ResourceProvider};
use std::sync::Arc;

struct StaticResources;

#[async_trait::async_trait]
impl ResourceProvider for StaticResources {
    async fn list_resources(&self) -> Result<Vec<Resource>, MCPError> {
        Ok(vec![Resource {
            uri: "file:///README.md".into(),
            name: "README".into(),
            description: None,
            mime_type: Some("text/markdown".into()),
        }])
    }
    async fn read_resource(&self, uri: &str) -> Result<Vec<ResourceContent>, MCPError> {
        let text = format!("content of {uri}");
        Ok(vec![ResourceContent {
            uri: uri.into(),
            mime_type: Some("text/plain".into()),
            text: Some(text),
            blob: None,
        }])
    }
}

let server = MCPServer::new()
    .with_tool(Arc::new(Calculator))
    .with_resource_provider(Arc::new(StaticResources))
    .with_prompt_provider(Arc::new(my_prompts))         // prompts/list + prompts/get
    .with_completion_provider(Arc::new(my_completions)); // completion/complete
```

The server→host direction (`sampling::create_message` / `elicitation::create`) is initiated by the Server and executed by the Host: `MCPServer` provides the initiating methods (`create_message` / `create_elicitation`) that call an injected host callback (`with_sampling_handler` / `with_elicitation_handler`); without a callback they return an explicit error, never silent. Real interaction depends on the host UI/model environment — the user wires it via callbacks (tests cover the initiating path with injected mocks).


#### 7.1.x MCP 2026-07-28 compliance fields ✨ v0.30.0

The latest revision makes three result-envelope fields mandatory; v0.30.0 implements them:

| Field | Where | Behavior |
|---|---|---|
| `resultType` | Every successful result | `"complete"` for ordinary results; `"input_required"` for MRTR interim results. Results from older servers that omit it are accepted as `complete` |
| `ttlMs` | `tools/list` / `resources/list` / `resources/read` / `prompts/list` | Defaults to 60_000 ms |
| `cacheScope` | Same as above | Defaults to `"public"` (the registries are process-wide static data) |

`tools/list` and `server/discover` also sort tools by name **before** pagination, keeping client caches and prompt-cache hit rates stable.

> If per-tenant/per-user tool filtering is added later, `cacheScope` must become `"private"` — otherwise shared caches would leak across users.

---

### 7.2 A2A Agent Protocol ✨ v0.4.1

> **Cargo feature (v0.31+):** opt-in. Enable it with `features = ["a2a"]`
> (implies `chains`).

#### 7.2.1 Concept: What Is A2A

[A2A](https://github.com/google/A2A) (Agent-to-Agent) is Google's inter-agent interoperability protocol, solving "how agents developed by different teams and vendors call each other." LangChainRust provides full A2A support: Server to expose agents, Client to call remote agents, using JSON-RPC 2.0 style messaging.

When to use:

- To open your own Agent to external (cross-organization / cross-service) calls
- To orchestrate remote Agents rather than local function calls
- When you need a standardized "discover → dispatch → check progress → cancel" protocol instead of rolling your own

Layering: **A2A handles "Agent ↔ Agent communication"; MCP handles "Agent ↔ tools / data sources."** The two often work together — MCP supplies tools, Agents collaborate over A2A, and responsibilities stay clearer.

#### 7.2.2 Protocol Flow and Task Lifecycle

A typical A2A call flow (discover → dispatch → follow up → wrap up):

| Step | JSON-RPC method / endpoint | Description |
|---|---|---|
| 1. Discover | `GET /.well-known/agent-card.json` | Fetch the remote agent's Agent Card |
| 2. Dispatch | `tasks/send` | Submit a task (`A2AMessage`); the server returns `submitted` immediately while the chain runs in the background |
| 3a. Poll | `tasks/get` | Query status, result and error by task ID |
| 3b. Push | `GET /events` (SSE) | Subscribe to task-status pushes — no polling (requires server-side `with_streaming`) |
| 3c. Follow-up | `tasks/send` with `taskId` | Supply more information to an `input-required` task, continuing multi-turn |
| 4a. Cancel | `tasks/cancel` | Cancel an unfinished task |
| 4b. List | `tasks/list` | List tasks by `TaskFilter` |
| 4c. Orchestrate | `tasks/runWorkflow` | Submit an ordered multi-step workflow in one call (cap: 50 steps; runs in the background) |

The task state machine has 9 states, and every transition is validated for legality (after a running task is cancelled, the background chain can never write it back to a live state):

```
submitted ──▶ working ──▶ completed
                │  ├──▶ failed
                │  ├──▶ input-required ──(continue with taskId)──▶ working
                │  ├──▶ cancelled
                └──▶ rejected / auth-required / expired
```

The Server side exposes **three endpoints** (not two):

- `GET /.well-known/agent-card.json` → returns the Agent Card (the agent's self-description, for discovery)
- `POST /` → receives and processes JSON-RPC requests (`handle_a2a_request` / `handle_a2a_request_authenticated`)
- `GET /events` → the SSE task-push stream (it emits events only after `with_streaming` is enabled)

<a id="a2a-agent-protocol"></a>
#### 7.2.3 A2AServer (Expose Your Agent)

`A2AServer` provides handler functions that you plug into any HTTP framework (axum, actix, warp). The handler core itself starts no HTTP listener; the `axum` feature additionally ships a batteries-included server (next section).

```rust
use langchainrust::a2a::{A2AServer, AgentCard};
use langchainrust::LLMChain;
use std::sync::Arc;

let chain = Arc::new(LLMChain::new(llm, "You are a helpful assistant"));
let server = A2AServer::new(chain)
    .with_card(AgentCard::new("my-agent", "A helpful agent", "http://localhost:8080"));

// In your HTTP handler:
// GET  /.well-known/agent-card.json → server.get_agent_card()
// POST /                       → server.handle_a2a_request(body).await
```

`A2AServer::new` accepts any `Arc<dyn BaseChain>`; when the backend is an agent with memory, wrap it directly with `A2AServer::from_agent(Arc<AgentExecutor>)` (internally it goes through the `AgentExecutorChain` adapter), so continuing the same task gets genuine multi-turn context continuity.

Production capabilities are assembled via builders (all since v0.13.0 unless noted):

| Method | Purpose |
|---|---|
| `with_auth_token(token)` | Require `Authorization: Bearer <token>` on every request; the card auto-declares `bearer`; constant-time comparison prevents timing leaks; `POST /` and `GET /events` are checked **the same way** (0.20.0 fixed a hole where the SSE endpoint had no auth at all) |
| `with_store(Arc<dyn TaskStore>)` | Replace the default in-memory task store with your own database backend |
| `with_max_tasks(n)` | Swap in an in-memory store of capacity n (LRU-evicts the longest-unupdated task); default 10,000 |
| `with_task_ttl(Some(d))` | TTL for terminal tasks (default 24 hours, lazily cleaned on the read path; `None` disables expiry) |
| `with_background_cleanup(interval)` | Additionally spawn a periodic background sweeper task |
| `with_streaming(capacity)` | Enable the SSE push bus; the card auto-declares `{"sse": true}`; `subscribe()` returns the receiving end |
| `with_skill_router` / `with_skill_map` | Dispatch tasks to different chains by the request's `skillId` (`SkillMapRouter::new().with_skill("translate", chain)`) |
| `with_rate_limiter(Arc<RateLimiter>)` | Dual limiting — max concurrent requests plus requests-per-minute; over-limit calls get HTTP 429 |

**Task persistence**: tasks are stored through the `TaskStore` trait (`upsert` / `get` / `list` / `delete` / `compare_and_update`); the default is an `InMemoryTaskStore` with LRU eviction — gone on process restart. The trait's built-in `compare_and_update` is a state-machine conditional replace (CAS); when you implement a database backend, override it with a real atomic conditional write so "cancel" and "chain completion" cannot overwrite each other's terminal state.

**Idempotency and ownership**: a `tasks/send` carrying a `message_id` in request metadata is idempotent — retrying the same id only re-fetches the already-created task instead of running the chain twice (in-flight ids are atomically reserved; 0.20.0 also fixed a server bug where the loser of a reservation race never released it, permanently "poisoning" that id). A task may carry an `owner`; non-owners calling `tasks/get` / `tasks/cancel` are rejected (`-32003`). **As of 0.25.0 ownership only trusts the server-issued identity**: by default `trust_metadata_owner=false`, so a client-supplied `owner` in request metadata is ignored — the owner is resolved exactly once at the HTTP boundary from the authenticated identity (`with_auth_identity` / `with_authenticator` → `Principal`) and threaded through every route and the `/events` subscription filter. Local migrations that genuinely need to trust a self-reported owner must opt in with `.with_trust_metadata_owner(true)`.

#### 7.2.4 Out-of-the-box axum server (`axum` feature)

If you don't want to wire an HTTP framework yourself, enable the `axum` feature on `lc-a2a` and serve directly:

```toml
[dependencies]
langchainrust = "0.37"
lc-a2a = { version = "0.37", features = ["axum"] }
```

```rust
// Routes: GET /.well-known/agent-card.json, POST /, GET /events (SSE)
server.serve(8080).await?;              // B7 (0.25) secure default: binds 127.0.0.1:8080 (loopback)
// Or server.serve_on(listener).await — custom address / TLS / ephemeral port
```

**Public bind note (B7, 0.25+)**: `serve` binds loopback only. To expose a non-loopback address you must use `server.serve_with(ServeConfig)` — a non-loopback `bind` with no bearer token (`ServeConfig.auth_token`, or `with_auth_token` on the server) and no explicit `insecure_public = true` is refused at startup (`refusing to serve A2A on non-loopback bind ... without a bearer token`); `insecure_public` is only for deployments fronted by an authenticating reverse proxy. CORS allows only `http://localhost` / `http://127.0.0.1` origins by default (before the 0.22.0 audit it allowed any origin; since B7 `ServeConfig.cors_origins` gives an exact allow-list); for public-facing deployments tighten the allowlist in `ServeConfig` and add TLS plus rate limiting at the gateway in front. A full runnable example is at `crates/lc/examples/a2a_http_server.rs`.

#### 7.2.5 A2AClient (Call Remote Agent)

```rust
use langchainrust::a2a::{A2AClient, A2AMessage};

let client = A2AClient::new("http://remote-agent:8080")?;  // non-HTTPS only warns; 30s request / 10s connect timeout

// Discover the agent (when the card is signed and a verification key is configured, this hard-verifies — see below)
let card = client.get_agent_card().await?;

// Send a task (returns submitted immediately; the chain runs remotely in the background)
let task = client.send_task(A2AMessage::user("hello")).await?;

// Query (task only) / query details (task + result + error)
let task = client.get_task(&task.id).await?;
let details = client.get_task_details(&task.id).await?;

// Cancel the task
let task = client.cancel_task(&task.id).await?;
```

Full configuration goes through the builder — Bearer auth, HTTPS enforcement, timeouts, W3C `traceparent` tracing, and card-signature verification all live here:

```rust
let client = A2AClient::builder("https://agent.example.com")
    .bearer_token("s3cr3t")                 // Authorization header on every request (including SSE)
    .enforce_https(true)                    // building against non-HTTPS fails outright (default: warn only)
    .timeout(Duration::from_secs(30))
    .connect_timeout(Duration::from_secs(10))
    .with_traceparent(TraceContext::new("trace-id", "parent-id"))  // also written to metadata trace_id
    .card_verification_secret(b"shared-secret".to_vec())           // verify the card's JWS/hex signature
    .require_card_signature(true)           // hard-fail when a signed card can't be verified, instead of just warning
    .build()?;
```

**Waiting synchronously for results**: `send_task_and_wait(message, timeout)` polls `tasks/get` internally at 1s intervals (each individual GET retries 3 times with small backoff against a transient hiccup) and returns `A2ATaskResult` at a terminal state; when the remote side asks a follow-up question it returns `A2AError::InputRequired { task_id, prompt }` — answer with `resume_task(&task_id, message)` instead of burning the timeout. For "retries must never execute twice", use the idempotent `send_task_with_message_id` / `send_task_and_wait_with_message_id` variants.

**Following via SSE streaming** (instead of polling):

```rust
// Subscribe first, dispatch after, so early events aren't lost; SSE uses a separate
// HTTP client with no overall timeout — a long connection is never cut at 30s
let mut stream = client
    .send_task_streaming("http://remote-agent:8080/events", A2AMessage::user("produce a quarterly summary"))
    .await?;
while let Some(event) = stream.next().await {
    let note: TaskPushNotification = event?;   // events carry task.id; filter when juggling multiple tasks
}
// To subscribe to an existing task only: client.connect_sse(url).await?
```

**WebSocket transport (`ws` feature, 0.27.0 #186)**: a second transport alongside SSE. With the `ws` feature on, the server exposes `GET /ws`, sharing the **exact same auth and per-connection filtering** as `/events` — bearer auth, the B7 cross-tenant `notification_visible` guard, and the `?taskId=` restriction all apply identically, and each filtered `TaskPushNotification` is serialized into **one text frame** for that connection. On the client, `connect_ws` / `send_task_streaming_ws` mirror `connect_sse` / `send_task_streaming`, and `A2AWebSocketStream::next()` answers protocol pings to keep an idle subscription alive while skipping pongs and binary frames. The two transports carry identical semantics; pick per deployment (WS suits a long-lived connection that does not want HTTP/SSE buffering):

```toml
lc-a2a = { version = "0.37", features = ["ws"] }   # the server also needs the axum feature to serve
```

```rust
use langchainrust::a2a::{A2AClient, A2AMessage, TaskPushNotification};

// Subscribe first, then send, so no early event is missed
let mut stream = client
    .send_task_streaming_ws("ws://remote-agent:8080/ws", A2AMessage::user("quarterly summary"))
    .await?;
while let Some(event) = stream.next().await {
    let note: TaskPushNotification = event?;
}
// To subscribe to an existing task only: client.connect_ws("ws://remote-agent:8080/ws").await?
```

**Subscription context on sendSubscribe (0.27.0 #94)**: `tasks/sendSubscribe` can now carry a client-chosen subscription handle and context. On the request side use `A2ARequest::send_subscribe_with_context(id, &message, subscription_id, context_id)` — `subscription_id` goes into the params as `"id"` and `context_id` as `"contextId"`; on the client side `client.subscribe_with_context(sse_url, message, subscription_id, context_id)` forwards them (`subscribe` / `send_subscribe` are the convenience forms without a context). On the response side `TaskPushNotification::StatusUpdate` / `ArtifactUpdate` each gained an optional `context_id` field (`skip_serializing_if`, so the wire stays byte-compatible with pre-0.27 when absent) for a server to echo which subscription a task belongs to, letting a caller with several subscriptions on one connection route each frame back to the right one.

> Current state: the **bundled server does not echo `context_id` yet** (`handle_tasks_send_subscribe` is `tasks/send` under another name — it creates the task and acks). What ships in this version is therefore the **protocol and client side**: the field and the entry points are in place and wire-compatible, and cross-subscription isolation is guaranteed by `A2ASubscription::next()` filtering on task id rather than by server cooperation.

**Workflows**: `tasks/runWorkflow` submits an ordered sequence of steps in one call; the server executes them in the background with a hard cap of 50 steps:

```rust
use langchainrust::a2a::{A2ARequest, A2AWorkflow, WorkflowStep};

let wf = A2AWorkflow::new(vec![
    WorkflowStep::new("draft", "Write a first draft outline"),
    WorkflowStep::with_skill("review", "Review it and suggest changes", "critic"),  // dispatched by skill (3-arg associated fn, not a builder)
])
.with_workflow_id("wf-001");
let resp = client.post_request(A2ARequest::run_workflow(1, &wf)).await?;
```

A deployment example lives in the repo at `crates/lc/examples/a2a_http_server.rs` (axum HTTP wrapper).

#### 7.2.6 v1.0.1: Multi-Transport Declaration (supportedInterfaces) ✨ v0.22.0

**The problem it solves**: a v0.3 Agent Card can only declare "one protocol version + one transport" — serving both JSON-RPC and HTTP+JSON clients required issuing two cards. A2A v1.0.1 restructures that single field into `supportedInterfaces[]`: one card declares multiple `(protocolVersion, transport, url)` combinations, and each interface can carry an enterprise tenant tag.

```rust
use langchainrust::a2a::protocol::{AgentCard, AgentInterface, A2ATransport, A2A_VERSION_V101};

let card = AgentCard::new("agent-a", "A helpful agent", "https://a.example")
    .with_supported_interface(AgentInterface::new(
        A2A_VERSION_V101,           // "1.0.1", a separate protocolVersion per interface
        A2ATransport::HttpJson,     // JsonRpc | HttpJson | Grpc
        "https://a.example/a2a",
    ))
    .with_supported_interface(
        AgentInterface::new("1.0.1", A2ATransport::JsonRpc, "https://a.example/a2a/jsonrpc")
            .with_tenant("acme"),   // enterprise multi-tenancy (optional)
    );

assert!(card.is_v101());        // whether the card declares any v1.0.1 interface
```

The old fields are kept (v0.3 reader compatibility); new cards should fill `supportedInterfaces` and treat the old fields as fallback.

**Negotiation (`negotiate`)**: after fetching the card, the client picks a mutually supported interface given "which transport I want + which versions I speak"; a miss is a clear error, not a guess:

```rust
// client_versions is the list of protocol versions the client supports;
// a hit returns the corresponding AgentInterface
let picked = card.negotiate(A2ATransport::HttpJson, &["1.0.1", "1.0"])?;
```

#### 7.2.7 Card Signing (JWS HS256) ✨ v0.22.0

**The problem it solves**: the Agent Card is the core of discovery — clients use it to decide who to send tasks to and with which protocol. A man-in-the-middle tampering with the card (swapping the endpoint, downgrading the protocol) is a supply-chain attack. v1.0.1 provides card signing: the card JSON is canonicalized RFC 8785-lite (recursive key ordering) and then HMAC-SHA256 signed into a compact JWS.

```rust
use langchainrust::a2a::client::{sign_agent_card, verify_card_signature};
use langchainrust::a2a::protocol::AgentCard;

let secret = b"shared-secret-between-registrar-and-clients";

// Publisher (registry / the agent itself): computes the canonical-JSON signature
// in place and hex-writes it into card.signature
let mut card = AgentCard::new("agent-a", "A helpful agent", "https://a.example");
sign_agent_card(&mut card, secret)?;

// Consumer (client): verify. Tampering with any field (endpoint / version / capability) fails
verify_card_signature(&card, secret)?;

// Or operate on the compact JWS token directly (keeps the card field free; header-friendly):
use langchainrust::a2a::client::{sign_card_jws, verify_card_jws};
let jws = sign_card_jws(&card, secret)?;
verify_card_jws(&card, &jws, secret)?;

// Anti-algorithm-confusion: a token whose alg is not HS256, or a card/token
// mismatch, is rejected outright
```

Boundaries (honest disclosure, as of v0.22.4):
- **HS256 symmetric key**: the registry and clients share a secret; ES256 asymmetric signing was scheduled for 0.22.1 back in 0.22.0 but never actually landed in 0.22.1–0.22.4 — HS256 is still the only algorithm;
- **Canonicalization is RFC 8785-lite** (recursive key ordering), not full JCS (number / unicode edge cases differ);
- **Expiry is carried by the card's own `expiresAt` field**; the signature embeds no timestamp claim;
- `A2ATransport::Grpc` is currently just an enum value you can put on a card — there is no gRPC wire binding in the crate (tonic codegen depends on protoc and is not hermetic; postponed since 0.22.0). The HTTP+JSON and JSON-RPC bindings are independently usable.

#### 7.2.8 Enterprise Extension Building Blocks ✨ v0.13.0

Beyond the basic trio (Card / send / get), `lc-a2a` ships a whole kit aimed at interconnecting hundreds or thousands of agents. Each is a standalone type you opt into; none affects the minimal happy path:

| Module (`langchainrust::a2a::`) | Entry types | Problem it solves |
|---|---|---|
| Registry & discovery | `AgentRegistry` / `RegistryClient` | in-process registry (card lookup by skill keywords / data classification) and an HTTP client for a registry center |
| Cross-org federation | `FederationGateway` + `CallPolicy` / `DataContract` | before an outbound call: org allowlist, skill allowlist, payload-size and data-classification checks; outbound metadata can be minimized; downstream cards verified hop by hop |
| Skill routing | `SkillRouter` trait / `SkillMapRouter` | server-side dispatch of tasks to different chains by `skillId` |
| Resilient client | `ResilientA2AClient` + `ResilienceConfig` | four layers: transport retries (exponential backoff) → SSE reconnect → overall wait deadline (after timeout you can resume waiting with the task id) → backup-agent chain |
| Rate limiting | `RateLimiter` | dual gates — concurrency permits plus requests-per-minute; overflow gets 429 |
| Trust & sandbox | `TrustRegistry` / `TrustedAgent` / `TrustConfig` / `SandboxConfig` | anti-impersonation / anti-tampering / trust decay over delegation hops; sandbox policies over read/write paths, domains, and payloads |
| Horizontal scale | `SkillIndex` / `TaskSharder` / `StickyRouter` / `CircuitBreaker` / `HierarchyPolicy` / `DelegationGuard` / `TaskGraph` | inverted skill index, consistent task sharding, sticky routing, circuit breaking, superior/subordinate delegation policies with hop caps, an acyclic task graph |

The most-used piece is the resilient client — back off and retry when the primary agent stutters, then roll to backup agents in order when it is unreachable:

```rust
use langchainrust::a2a::{A2AClient, A2AMessage, ResilientA2AClient, ResilienceConfig};

let primary = A2AClient::new("https://agent-a.internal")?;
let backup  = A2AClient::builder("https://agent-b.internal").bearer_token(token).build()?;
let resilient = ResilientA2AClient::new(primary, ResilienceConfig::default())
    .with_fallback(backup);

let task = resilient.send_task(A2AMessage::user("hello")).await?;
// For exactly-once across retries, use send_task_with_message_id instead
```

#### 7.2.9 Key Behaviors and Boundaries

| Capability | Status |
|---|---|
| `tasks/send` (background execution, 9-state machine, `message_id` idempotency, owner isolation) | Implemented |
| `tasks/get` / `tasks/cancel` / `tasks/list` | Implemented |
| Multi-turn resume (`input-required` → resume with `taskId`) | Implemented (`resume_task`; in-flight mutex on concurrent resumes) |
| `tasks/runWorkflow` ordered workflows | Implemented (hard cap 50 steps; background execution since 0.20.0) |
| SSE task push (`with_streaming` + `GET /events`) | Implemented (same auth posture as POST) |
| Static Bearer auth (constant-time comparison, bearer declared on the card) | Implemented (`with_auth_token`) |
| Pluggable `TaskStore` (default in-memory LRU 10,000 + TTL) | Trait implemented; the crate ships only the in-memory backend — bring your own database backend |
| Out-of-the-box axum server | Implemented (`lc-a2a`'s `axum` feature; `serve` / `serve_on`) |
| Enterprise kit: registry/discovery / federation gateway / resilience / rate limiting / trust / scale | Implemented ✨ v0.13.0 |
| Agent Card discovery + v1.0.1 `supportedInterfaces` multi-transport declaration & negotiation | Implemented ✨ v0.22.0 |
| Card signing JWS HS256 (RFC 8785-lite canonicalization) | Implemented ✨ v0.22.0 |
| Distributed tracing | metadata `trace_id` + W3C `traceparent` header (configured via builder) |
| gRPC binding | ⛔ Card enum value only, no implementation (postponed since 0.22.0) |
| ES256 asymmetric signing / full JCS | ⛔ Planned for 0.22.1 back in 0.22.0; still not landed as of 0.22.4 |
| OAuth / OIDC | ⛔ Static Bearer only out of the box; federation scenarios need a gateway in front |
| TLS termination | ⛔ Not provided at the application layer — terminate at a reverse proxy / gateway in production |

#### 7.2.10 Production Notes

- The default task store is in-memory and lost on process restart; for production implement the `TaskStore` trait against a database (remember to override `compare_and_update` with the database's atomic conditional update).
- Authenticate with `with_auth_token` or inject identity at a front gateway — don't leave arbitrary task IDs queryable / cancelable; for multi-tenancy, put an `owner` in request metadata.
- The client only warns on non-HTTPS addresses; for cross-network deployment use `builder().enforce_https(true)` or put a TLS gateway in front.
- A deployment example lives in the repo at `crates/lc/examples/a2a_http_server.rs` (axum HTTP wrapper).

#### 7.2.11 How to Choose

- Use A2A for cross-organization / cross-service interoperability over a standard protocol.
- For just coordinating multiple Agents within one process, prefer local orchestration (hand-off, dispatch and collect results) — don't introduce a network protocol.
- When Agents need to do work (call tools / data sources), combine with MCP layering — one manages tools, the other manages Agent-to-Agent communication.

---

<a id="with_structured_output"></a>


> **Related capabilities:** [MCP Protocol Primitives (see appendix)](#附录16-mcp-protocol-primitives)

### 7.3 OpenAI-compatible server ✨ v0.30.0

#### 7.3.1 Concept: Let existing SDKs and UIs connect directly

MCP and A2A solve **agent ↔ agent / agent ↔ tool**; many existing applications only speak OpenAI's `/v1/chat/completions`. The `openai-server` feature fills that gap with an axum `Router` backed by any `ChatBackend` (an agent, a chain, or a bare chat model).

```toml
langchainrust = { version = "0.37", features = ["openai-server"] }
```

```rust
use std::sync::Arc;
use langchainrust::agents::{openai_compat_router, ModelBackend};

let backend = Arc::new(ModelBackend::new(Arc::new(llm)));
let app = openai_compat_router(backend, "my-agent");

// axum::serve(listener, app).await?;
```

#### 7.3.2 Endpoints

| Method | Path | Behavior |
|---|---|---|
| GET | `/v1/models` | Returns the configured model id |
| POST | `/v1/chat/completions` | `stream: false` returns JSON; `stream: true` returns SSE followed by `[DONE]` |

#### 7.3.3 Custom backend

```rust
#[async_trait::async_trait]
impl ChatBackend for MyAgentBackend {
    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> { ... }
    async fn stream_chat(&self, messages: Vec<Message>)
        -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String> { ... }
}
```

Current limits: this router is stateless (no sessions); `tool` role, `tool_calls`
responses, and streaming tool deltas **are** mapped, but `temperature` /
`max_tokens` / top-level `tools` and similar fields return `400` instead of
being silently ignored. Use `lc-runtime` (section 7.4) for sessions, metrics,
and explicit `400`s on unsupported fields.

The Agent backend uses the complete message history supplied in each request,
including tool calls and results. Clients must send that history again on later
requests. Agent streaming forwards public model text incrementally, including
public text emitted before a tool call; tool events and separate thinking fields
are omitted. JSON tool mode buffers its protocol response. If a stream fails,
an error event is sent without `[DONE]`.

In Rust, an `AgentExecutor` that supports structured messages can also receive
the history for a single request:

```rust,ignore
use langchainrust::schema::Message;

let history = vec![Message::human("The budget is $300"), Message::ai("Noted"), Message::human("What is the budget?")];
let answer = executor.invoke_messages(history.clone()).await?;
let events = executor.stream_messages(history)?; // consume AgentStreamEvent values
```

The history must include a user message; `FunctionCallingAgent` supports this
API. Requests are isolated, so supply the history again on later requests.

#### 7.3.4 CLI projects and offline evaluation

```bash
cargo install langchainrust-cli
lc init my-agent --template agent --provider openai
lc serve --backend agent --port 8080
lc eval --dataset eval.jsonl --output report.json --scorer exact
```

`lc init` accepts `chat`, `agent`, and `rag` templates; `openai` is the only
supported scaffold provider. Invalid options are rejected before creating the
directory. `lc eval` accepts `exact` (default) and `distance`; invalid scorer
names return an error.

Each dataset line is JSON, for example
`{"input":"2+2","expected":"4","actual":"4"}`. When all records include
`actual`, scoring runs offline without model credentials. An OpenAI model is
initialized only for missing predictions; missing credentials are reported with
the dataset line number. The report includes `total`, `passed`, `scorer`, and
one result per record.

### 7.4 Production Runtime (`lc-runtime`) ✨ v0.33.0

`lc-runtime` is the deployable HTTP surface, separate from the `lc serve` demo:

```bash
cargo run -p lc-runtime
LC_RUNTIME_BIND=0.0.0.0:8080 LC_RUNTIME_API_KEYS=secret cargo run -p lc-runtime
```

| Endpoint | Behavior |
|---|---|
| `POST /v1/chat/completions` | JSON + SSE; emits a `usage` chunk when reported by the backend |
| `GET /v1/models` | Configured model |
| `GET /healthz` / `/readyz` | Probes (unauthenticated; `/readyz` calls the backend) |
| `GET /metrics` | Prometheus text |

Configuration is TOML (`LC_RUNTIME_CONFIG`) with env overrides:
`LC_RUNTIME_BIND`, `LC_RUNTIME_API_KEYS`, `LC_RUNTIME_MODEL`,
`LC_RUNTIME_MAX_MESSAGES`, `LC_RUNTIME_MAX_SESSIONS`, `LC_RUNTIME_SESSION_SCOPE_BY_KEY`,
`LC_RUNTIME_REQUEST_TIMEOUT_SECS`.

Safety check: a non-loopback bind with empty `api_keys` fails at startup instead
of exposing an unauthenticated service.

Session semantics: send `session_id` (or `conversation_id`) and the server uses
stored history plus the last user message; the turn is persisted after a
successful completion. History is trimmed to an **even** `max_messages` (whole
turns), and the in-memory store keeps at most 1024 sessions by default (oldest
evicted); configure it with `max_sessions` / `LC_RUNTIME_MAX_SESSIONS`.
Set `LC_RUNTIME_SESSION_SCOPE_BY_KEY=true` to isolate identical session ids by
authenticated key; the default is `false`. The stream timeout covers stream
creation and each idle interval, not a total stream deadline.

Request fields accepted: `messages`, `stream`, `session_id` / `conversation_id`,
`model`. Other OpenAI fields (`tools`, `tool_choice`, `response_format`,
`logprobs`, `n`, `temperature`, `max_tokens`, `top_p`, `stop`, `user`) return
`400` rather than being silently dropped.

Batch-1 boundaries: in-memory sessions only; single chat model binary; no
tenancy/quotas/rate limiting/TLS/embeddings/responses/deployment manifests.

## Chapter 8 · Safety, Observability & Quality

### 8.1 Guardrails

> **Cargo feature (v0.31+):** opt-in. Enable it with `features = ["guardrails"]`.

Input/output validation to block malicious input and sensitive-information leakage. Implement `InputGuardrail` / `OutputGuardrail`, or use built-in validators, then wrap an agent with `GuardedAgent`.

```rust
use langchainrust::guardrails::{
    GuardrailsConfig, MaxLengthGuardrail, SensitiveInfoGuardrail, GuardedAgent,
};
use langchainrust::{BaseAgent, AgentExecutor, FunctionCallingAgent, OpenAIChat, OpenAIConfig};
use std::sync::Arc;

let config = GuardrailsConfig::new()
    .with_input(Arc::new(MaxLengthGuardrail::new(1000)))    // limit input length
    .with_output(Arc::new(SensitiveInfoGuardrail::new()));  // block sensitive output

let agent = FunctionCallingAgent::new(OpenAIChat::new(OpenAIConfig::default()), vec![], None);
let executor = Arc::new(AgentExecutor::new(
    Arc::new(agent) as Arc<dyn BaseAgent>,
    vec![],
));

let mut guarded = GuardedAgent::new(executor, config);
let result = guarded.invoke("Summarize this content".to_string()).await?; // validate input -> agent -> validate output
let violations = guarded.violations();
```

Built-in validators: `MaxLengthGuardrail` (input length), `ForbiddenWordsGuardrail` (banned words), `SensitiveInfoGuardrail` (API keys / emails / credit cards / keywords, extend with `with_keywords`). You can also drive validation manually with `GuardrailRunner`.

#### 8.1.1 Type-Separated Guardrail Results ✨ v0.15.0

Guardrail results are split into two types by input/output, so the type system enforces the safety rules:

- **`InputGuardrailResult`** — only `Pass` / `Block` (no `Modify` on the input side)
- **`OutputGuardrailResult`** — `Pass` / `Block` / `Modify`

"Modify only applies to output" is guaranteed by the compiler, not a runtime convention. `GuardrailError::Blocked` carries `reason` / `partial` / `suggestion`, so a failure can include partial content for graceful degradation.

#### 8.1.2 Guardable (Decoupled Wrap Target) ✨ v0.15.0

`GuardedAgent` no longer only accepts `AgentExecutor`. The `Guardable` trait (`invoke_str` / `stream_str`) lets **any executable unit** be wrapped in guardrails:

- `AgentExecutor` implements `Guardable` directly
- Any `BaseChain` adapts via `ChainGuardable`
- `GuardedAgent::from_chain` provides a chain-entry point

```rust
use langchainrust::guardrails::{GuardedAgent, GuardrailsConfig, MaxLengthGuardrail};
use langchainrust::LLMChain;

let chain = LLMChain::new(llm, "You are a helpful assistant");
let mut guarded = GuardedAgent::from_chain(
    Arc::new(chain),
    GuardrailsConfig::new().with_input(Arc::new(MaxLengthGuardrail::new(1000))),
);
let result = guarded.invoke("Summarize this".to_string()).await?;
```

#### 8.1.3 Streaming Guardrails ✨ v0.15.0

The `StreamingOutputGuardrail` trait (`validate_chunk -> ChunkAction::{Pass, Replace, Block { reason }}`) works with `GuardedAgent::invoke_stream` for two-phase checking: incremental keyword checks + a 24-char sliding window (so cross-chunk cuts can't slip through) + a full-output recheck.

**A block carries its reason, and the rewrite is a separate step.** The `reason` inside `ChunkAction::Block { reason }` reaches the audit log and travels unchanged into `GuardrailError::Blocked { reason }`, instead of being replaced by a generic "blocked by a guardrail". Before the chunk is actually dropped, every rail in the chain is asked `rewrite(&RewriteRequest { guardrail, reason, token, full })`: the first to return `Some(text)` supplies the replacement that keeps flowing (audited as `chunk rewritten after detection: <original detection reason>`); if all return `None`, the block stands. So detection and repair can be two different rails — a detector just reports `Block { reason }` and leaves `rewrite` at its `None` default, while a dedicated rewriter claims the violations it handles via `req.guardrail`.

```rust
use futures_util::StreamExt;

let mut stream = guarded.invoke_stream("Write a long summary".to_string()).await?;
while let Some(chunk) = stream.next().await {
    let chunk = chunk?;   // GuardableChunk { token, is_final }
    print!("{}", chunk.token);
    if chunk.is_final {
        break;            // last chunk, end streaming
    }
}
```

#### 8.1.4 PII Redaction Guardrail: Rewrite Instead of Cutting the Whole Answer ✨ v0.22.4

`SensitiveInfoGuardrail` disposes of output with **Block** — the moment anything resembling PII appears, the entire answer is withheld. But ticket-summary and conversation-transcription scenarios want "the content keeps flowing while the PII disappears": the new `PiiRedactionGuardrail` (v0.22.4) goes through the output-side **`Modify`** channel, replacing matched identifiers with fixed labels and letting the answer through.

| `PiiKind` | What it matches | Replaced with | False-positive defense |
|---|---|---|---|
| `Email` | Email addresses | `[REDACTED_EMAIL]` | Word boundaries + domain shape |
| `Phone` | Mainland-China mobile numbers: 11 digits starting `1[3-9]`, including `+86`/`86`/hyphen prefixes | `[REDACTED_PHONE]` | Word boundaries — an 11-digit substring inside a longer digit run does not match |
| `NationalId` | 18-digit Chinese national ID (last char may be X) | `[REDACTED_NATIONAL_ID]` | **GB 11643 weighted checksum** — a failed checksum leaves the text untouched |
| `CreditCard` | 15–19-digit bank/credit card numbers (spaces/hyphens allowed) | `[REDACTED_CREDIT_CARD]` | **Luhn checksum** — non-validating numbers are left alone |
| `IpV4` | Dotted IPv4 | `[REDACTED_IP]` | Each of four octets ≤ 255, and adjacent digits/dots (version numbers, etc.) are excluded |

Detection runs longest-and-most-specific first (card → national ID → phone → email → IP) so a short pattern cannot fire inside a longer identifier. This is **pure offline regex detection with zero model calls**; the trade-off is that coverage is exactly these five classes — semantic PII like names and postal addresses is out of scope.

```rust
use langchainrust::guardrails::{
    GuardrailsConfig, PiiRedactionGuardrail, PiiKind,
};
use std::sync::Arc;

// new() = all five classes on; only([...]) narrows; disable(PiiKind::IpV4) turns one off
let pii = Arc::new(
    PiiRedactionGuardrail::new()
        .only([PiiKind::Email, PiiKind::Phone, PiiKind::CreditCard])
        .with_hold_back(48),                  // streaming hold-back window; 48 chars by default
);

// One type implements both OutputGuardrail and StreamingOutputGuardrail:
let config = GuardrailsConfig::new()
    .with_output(pii.clone())              // whole-answer recheck: redact() then Modify-and-pass
    .with_streaming(pii);                  // streaming increments: hold-back redaction
// You can also skip the guardrail plumbing and just get the rewritten string:
let safe = PiiRedactionGuardrail::new().redact("reach me at a@b.com or 13812345678");
```

**Why streaming needs hold-back:** characters already sent to the user cannot be taken back, and an identifier may be split across two model chunks (`"138"` + `"12345678"`) — per-chunk regex is always one beat too slow. The guardrail therefore always withholds the last 48 characters (covering the longest 19-digit card number with separators, and the 18-digit national ID) and releases the safe prefix only once later text proves "the identifier is no longer being written"; at stream end `flush()` emits the buffered tail.

- **`ChunkAction::Replace("")` (empty string) means "hold this token back for now"** — it happens to the early chunks of every clean stream, so it is **not audited**; only a non-empty Replace (a real rewrite) immediately records one intervention.
- `flush()` returns the three-state `FlushOutput`: `Empty` (nothing buffered) / `Release(text)` (original text released, not audited) / `Rewritten(text)` (the tail contains redaction labels; records one intervention). `GuardedAgent::invoke_stream` calls `flush_stream()` automatically at stream end, emits the tail delta as an ordinary chunk, then runs the whole-output recheck.
- **One guardrail instance can serve only one guarded stream** (buffer state lives in a `Mutex` inside the instance); `GuardrailsConfig` is consumed at `GuardedAgent::new`, so concurrent streams each need their own instance. Sharing one instance between output and streaming as above is fine (whole-answer `validate` never touches streaming state), but do not share it across streams.
- `with_hold_back(n)` can be lowered to reduce output latency, at the cost of possibly leaking an identifier when it is split unusually thinly across chunks.

#### 8.1.5 Schema Output Guardrail: Validate JSON While It Is Being Generated ✨ v0.22.4

The age-old structured-output problem: the model writes broken JSON (wrong types, missing required fields, extra properties), and you only find out when generation finishes and downstream `serde` blows up — money already spent, and the streaming UI has already shown the bad data to the user. `SchemaOutputGuardrail` pins output to a JSON Schema (the same source as `StructuredOutput<T>` / `schemars::schema_for!`): **lenient incremental validation during streaming catches deterministic errors early; a strict final check runs at stream end.**

```rust
use langchainrust::guardrails::{GuardrailsConfig, SchemaOutputGuardrail};
use schemars::JsonSchema;
use serde::Deserialize;
use std::sync::Arc;

#[derive(Deserialize, JsonSchema)]
struct Person { name: String, age: u32 }

// Option one: derive the schema from the type with schemars; option two: SchemaOutputGuardrail::new(schema_value)
let rail = Arc::new(SchemaOutputGuardrail::for_type::<Person>());
let config = GuardrailsConfig::new()
    .with_streaming(rail.clone())   // stateless and Clone — registering the same instance twice is safe
    .with_output(rail);
// schemars does not emit additionalProperties:false by default, but the guardrail still rejects
// undeclared fields by default; to allow them:
// SchemaOutputGuardrail::for_type::<Person>().allow_additional_properties()
```

**"Undeclared property" is judged against the whole composition.** The synthesized `additionalProperties: false` (keyword omitted, `strict_properties` on) does not look only at the current level's `properties`: it also counts `allOf`/`anyOf`/`oneOf` branches and their `$ref` targets. That is exactly the shape schemars emits for `#[serde(flatten)]` — the outer `properties` beside an `allOf` branch holding the flattened fields — and judging on the current level alone rejected those legal fields. Two boundaries: an explicit `additionalProperties: false` is honoured literally (per the JSON Schema spec it only sees its own schema object); and when the schema has `patternProperties` the synthesized judgment is skipped — this validator does not evaluate regexes, so it stays quiet rather than rejecting a key a pattern would have allowed.

**Every block carries the expected shape.** A block reason ends with a fillable JSON skeleton derived from the schema (`; expected shape: {...}`, e.g. `{"name":"","age":0}`): `const`/`enum` contribute their first case, a union its first branch, and `allOf` merges its branches' object fields. Knowing only what was wrong is not enough — the shape is the half a caller (or a retry loop feeding the message back to the model) can act on.

**What the two phases catch (strictness is deliberately different):**

| Check | Streaming increment (`validate_chunk` over accumulated raw text) | Final check (`validate_complete`) |
|---|---|---|
| Not yet valid JSON / unclosed brackets | Passed (document still being written) | Block |
| Already-formed value of the wrong type (`age:"x"`) | **Block immediately** | Block |
| Undeclared property (`strict_properties` on by default) | **Block immediately** | Block |
| Missing required field | Tolerated | Block |
| `enum`/`const` mismatch, oneOf arity | Mostly tolerated (zero oneOf matches *is* blocked) | Block |
| Length/range/item-count bounds | Meaningless ("3" may yet become "30") | Block |
| ` ```json ` fences and surrounding prose | — | Tolerated; the JSON slice is extracted automatically |

Incremental parsing uses the same `PartialJsonParser` as the structured-output chapter (forgiving; can repair half-written JSON); a streaming Block deliberately carries no reason — the precise path-typed error like `$.age: expected type integer, got string` is produced by the final check. The supported Schema subset covers everything ordinary Rust types produce via schemars 1.x: type, properties/required/additionalProperties, items, enum/const, oneOf/anyOf/allOf, local `$ref`/`$defs`, and length/numeric bounds.

It is **two independent gates** from the provider-side `response_format` / `with_json_schema_output`: the latter is "ask the model to write per-schema" (not supported by every backend), the former is "validate after it is written" (attachable on any backend), and the two stack; it also does not conflict with `with_structured_output` (tool-binding-style structured output) — the guardrail acts on the final text regardless of how it was generated.

#### 8.1.6 Audit Persistence ✨ v0.15.0

The `AuditSink` trait + `FileAuditSink` (JSON Lines, append-only) persist violation records to disk for post-hoc analysis:

```rust
use langchainrust::guardrails::audit::FileAuditSink;

let config = GuardrailsConfig::new()
    .with_output(Arc::new(SensitiveInfoGuardrail::new()))
    .with_audit_sink(Arc::new(FileAuditSink::new("guardrails.log")?));
```

`violations` is bounded (`MAX_VIOLATIONS = 1000`) and can be cleared with `clear_violations()`. `SensitiveInfoGuardrail` supports attaching an LLM judge (`with_judge`, reusing `SensitiveJudge` / `LlmSensitiveJudge`) for context-sensitive detection, and downgrades high-false-positive words (`password` / `token` / `secret`) to warning-only.

#### 8.1.7 Retrieval Rail ✨ v0.21.0

**Problem**: input/output guardrails cover user messages and model replies, but documents fetched by RAG are untrusted input too — external web pages / PDFs can carry prompt injections like "ignore all previous instructions". `RetrievalRail` batch-scans retrieved documents for injection patterns (the pattern library is shared with `PromptInjectionHook`), with three actions:

| Action | Behavior | Use case |
|------|------|------|
| `Flag` (default) | Keep the document, tag metadata `retrieval_rail_flagged` | Conservative, observe first |
| `Redact` | Replace content with `[REDACTED by retrieval rail: ...]` | Keep the entry, strip content |
| `Drop` | Remove from the result set | Hard isolation |

```rust
use std::sync::Arc;
use langchainrust::guardrails::{GuardedRetriever, RetrievalRail, RailAction};
use langchainrust::retrieval::{RetrieverTrait, SemanticCacheConfig, CachedRetriever};

// Direct scan (non-destructive, get a report):
let mut results = /* Vec<SearchResult> */;
let report = RetrievalRail::default().scan(&mut results);
println!("flagged={} redacted={} dropped={}", report.flagged, report.redacted, report.dropped);

// Decorate any RetrieverTrait:
let guarded = GuardedRetriever::new(
    Arc::new(inner_retriever),            // your underlying retriever
    RetrievalRail::new(RailAction::Drop),
)
.with_audit_sink(audit_sink);             // optional: audit hits

// Stacked with the semantic cache: rail goes INSIDE the cache (filter before caching, no pollution)
let cached = CachedRetriever::new(
    Arc::new(guarded),
    Arc::new(embedder),
    SemanticCacheConfig::new(),
);
// cached implements RetrieverTrait — plug it straight into the RAGPipeline
```

**Key behaviors**: zero changes when nothing matches; `with_patterns(vec![...])` appends custom patterns; cache entries always hold only post-rail clean results.

#### 8.1.8 AI Disclosure (disclose) ✨ v0.21.0

Aligned with **EU AI Act Article 50**: users should be told they are interacting with an AI system. This is a *capability*, not an enforcement — whether to call it is up to the application.

```rust
use std::sync::Arc;
use langchainrust::guardrails::{disclose, DisclosureConfig, AuditSink};

let audit: Arc<dyn AuditSink> = /* your AuditSink (e.g. FileAuditSink) */;
let config = DisclosureConfig::new()
    .with_statement("{system} is an AI assistant. Responses may contain errors.") // {system} placeholder
    .with_session_disclosed(false);

// Call once at session start: render the notice + write audit + return the rendered text
let text = disclose(&audit, &config, "support-bot", Some("trace-1")).await;
// text = "support-bot is an AI assistant. Responses may contain errors."
```

A failed disclosure only logs a warning (fire-and-forget) and never blocks the business request.

---


### 8.2 Callbacks

The callback system lets you insert custom logic at key points in LLM calls (start, end, error, streaming token) for logging, tracing, and monitoring. `CallbackManager` manages multiple handlers and triggers them in order.

#### 8.2.1 CallbackManager

Manage multiple callback handlers, supporting composition (e.g., output to both console and LangSmith simultaneously):

```rust
use langchainrust::{CallbackManager, StdOutHandler, LangSmithHandler};
use std::sync::Arc;

let manager = CallbackManager::new()
    .add_handler(Arc::new(StdOutHandler::new()))
    .add_handler(Arc::new(LangSmithHandler::from_env()?));
```

#### 8.2.2 StdOutHandler

Output to stdout (for debugging). The simplest callback — directly prints LLM input and output.

```rust
use langchainrust::StdOutHandler;

let handler = StdOutHandler::new();
```

#### 8.2.3 FileCallbackHandler

Output to file. Supports JSON format (for programmatic parsing) and text format (for human reading).

```rust
use langchainrust::{FileCallbackHandler, LogFormat};

// JSON format
let handler = FileCallbackHandler::new("trace.json", LogFormat::Json);

// Text format
let handler = FileCallbackHandler::new("trace.log", LogFormat::Text);
```

#### 8.2.4 CallbackHandler Lifecycle ✨ v0.15.0

Implementing `CallbackHandler` plugs you into the callback system. Every Run has a three-phase lifecycle: `on_run_start` → `on_run_end` / `on_run_error`; component-level hooks (`on_llm_start/end/new_token/thinking/error`, `on_chain_*`, `on_tool_*`, `on_retriever_*`) are optional to override, with no-op defaults. `StdOutHandler`'s `verbose` flag controls whether component-level detail is printed.

> **v0.22.4**: the agent executor now propagates the run's callback configuration into the **planning** calls (`BaseAgent::plan` / `plan_stream`, including every ReAct and Function-Calling planning round). Previously these LLM calls were invisible to callbacks/tracing; the `on_llm_*` hooks, LangSmith, and OTel now receive them. This is a breaking change to the `BaseAgent::plan`/`plan_stream` trait signatures — a new final `config: Option<&RunnableConfig>` parameter; custom implementations must be updated accordingly (the executor passes it automatically, so using the built-in agents needs no changes).

#### 8.2.5 LangSmith Tracing

LangSmith is LangChain's official tracing platform for monitoring and debugging LLM applications.

##### 8.2.5.5 Environment Variables

```bash
export LANGSMITH_API_KEY="ls_xxxxx"       # Required
export LANGSMITH_PROJECT="my-project"      # Project name
export LANGSMITH_TRACING="true"            # Enable tracing
export LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
```

##### 8.2.5.6 Use LangSmithHandler

```rust
use langchainrust::{CallbackManager, LangSmithHandler, StdOutHandler};
use std::sync::Arc;

// Auto-configure from environment
let langsmith = LangSmithHandler::from_env()?;

let manager = CallbackManager::new()
    .add_handler(Arc::new(StdOutHandler::new()))
    .add_handler(Arc::new(langsmith));
```

##### 8.2.5.7 Manual Configuration

```rust
use langchainrust::{LangSmithHandler, LangSmithConfig};

let config = LangSmithConfig {
    api_key: "ls_xxxxx".to_string(),
    project: "my-project".to_string(),
    endpoint: "https://api.smith.langchain.com".to_string(),
    tracing: true,
    workspace_id: None,
};

let handler = LangSmithHandler::new(config);
```

##### 8.2.5.8 LangSmith Features

| Feature | Description |
|---------|-------------|
| **Tracing** | Record every LLM call |
| **Monitoring** | View token usage, latency |
| **Debugging** | Compare different version outputs |
| **Evaluation** | Test set evaluation |
| **Sharing** | Share trace links |

---

#### 8.2.6 OtelHandler

Converts LLM / Chain / Tool / Retriever start / end / error events into OpenTelemetry spans. Requires the `opentelemetry` feature and a configured global tracer provider.

```toml
[dependencies]
langchainrust = { version = "0.37", features = ["opentelemetry"] }
```

```rust
use langchainrust::{CallbackManager, OtelHandler};
use std::sync::Arc;

// set tracer provider first: opentelemetry::global::set_tracer_provider(...)
let manager = CallbackManager::new()
    .add_handler(Arc::new(OtelHandler::from_global("langchainrust")));
// llm.with_callbacks(Arc::new(manager));
```

Nested spans; export to Jaeger / Tempo / Grafana.

**One-shot OTLP export pipeline ✨ v0.22.4**: the `opentelemetry` feature carries API-only dependencies (spans are recorded in-process but never actually exported). To ship spans to an OpenTelemetry Collector, enable the `otlp` feature and use the batteries-included pipeline — OTLP over **HTTP/JSON** (reqwest, no native-TLS toolchain needed), a batch processor on the Tokio runtime, globally installed W3C trace-context propagation, and a `service.name` resource:

```toml
langchainrust = { version = "0.37", features = ["otlp"] }
```

```rust
// Builds a tracer provider from environment variables; keep the returned guard
// alive for the lifetime of the process (dropping it flushes on shutdown)
let _otlp = langchainrust::callbacks::otlp::install_otlp_pipeline()?;
// Environment variables: OTEL_EXPORTER_OTLP_ENDPOINT (default http://localhost:4318,
// /v1/traces appended automatically), OTEL_EXPORTER_OTLP_HEADERS (k1=v1,k2=v2),
// OTEL_EXPORTER_OTLP_TIMEOUT (default 10s), OTEL_SERVICE_NAME (default langchainrust);
// for explicit parameters use install_otlp_pipeline_with(OtlpConfig)
```

A minimal runnable example lives at `crates/lc/examples/otel/otlp_tracing.rs` (`--features otlp`).

**GenAI semantic-convention alignment ✨ v0.21.0**: span attributes align with the OpenTelemetry GenAI semconv (development status) — `gen_ai.system`, `gen_ai.request.model`, `gen_ai.request.max_tokens` / `gen_ai.request.temperature`, `gen_ai.response.finish_reason`, `gen_ai.response.model`, token usage `gen_ai.client.token.usage.prompt_tokens` / `completion_tokens`, plus extension attributes `gen_ai.usage.cache_read.input_tokens` / `gen_ai.usage.reasoning.output_tokens` (filled only when the provider reports them). LLM-call spans carry `gen_ai.operation.name = "chat"`, retrieval spans `"retrieve"`, and tool spans `gen_ai.tool.name` (`gen_ai.tool.*` is an extension namespace to be migrated once the standard stabilizes). Consumers like Langfuse / Grafana can filter and aggregate directly on `gen_ai.*` attributes.

---


### 8.3 Token Counter

LLMs bill by token, but token count ≠ character count — a block of Chinese, a block of code, and a block of English each have different token densities. Answering "how many tokens and how much money did this round cost", estimating the token count before a request (to truncate overly long text), or automatically accumulating usage per call all need dedicated tooling. The Token Counter components chain "count → track → price" together.

```rust
use langchainrust::{TokenTrackingLLM, ModelPricing, OpenAIChat, OpenAIConfig, BaseChatModel};
use langchainrust::schema::Message;

let tracked = TokenTrackingLLM::for_openai(OpenAIChat::new(OpenAIConfig::default()))?;

let result = tracked.chat(vec![Message::human("hi")], None).await?;

let usage = tracked.get_usage().await;                               // prompt / completion / total tokens
let cost = tracked.estimate_cost(&ModelPricing::gpt4o_mini()).await; // USD
```

#### 8.3.1 What the four components do

| Component | What it does | When to use |
|---|---|---|
| `TiktokenCounter` | Precise counting with the same tokenizer OpenAI uses (`cl100k_base`) | When you need exact token counts (billing, aligning the context window) |
| `CharRatioCounter` | A rough estimate when tiktoken is unavailable — extrapolates by character-count ratio (common for Chinese text) | Quick estimates, fallback when no precise tokenizer is available |
| `TokenTrackingLLM` | Wraps any model and automatically records and accumulates token usage per call | When you want automatic cumulative usage without manual math |
| `ModelPricing` | Prices each model (per-1k-token price) and computes cost from accumulated usage | Estimating cost / charging by usage |

> Import paths: `TiktokenCounter` / `TokenTrackingLLM` / `ModelPricing` are at the crate root; `CharRatioCounter` must be imported from `langchainrust::core::token_counter::CharRatioCounter`.

#### 8.3.2 Precise counting vs estimation

| Scenario | Which to pick |
|---|---|
| Billing, limits, aligning the window | `TiktokenCounter` for precise counts |
| Quick estimates, truncating long Chinese text | `CharRatioCounter` for rough estimates |
| Automatically recording usage per call | `TokenTrackingLLM` (wrap the model) |
| Computing USD cost from usage | `ModelPricing` + `estimate_cost` |

#### 8.3.3 Key behaviors

- **Real usage first**: `TokenTrackingLLM` prefers the real usage stats returned by the model API; it falls back to estimation only when the model does not return them.
- **Non-invasive to the original model**: the tracked object is the wrapper itself; the wrapped model's behavior is unchanged — wrap it once and usage accumulates automatically.
- **Built-in pricing**: `ModelPricing::gpt4o()` / `gpt4o_mini()` are built in; use `ModelPricing::new(prompt_per_1k, completion_per_1k)` to price other models.
- **Computing cost**: `get_usage().await` returns the accumulated prompt / completion / total tokens, and `estimate_cost(&pricing).await` converts them to USD using the pricing (both methods are async).

#### 8.3.4 How to choose (in plain words)

- Just want to "record a count per call and report a total at the end"? Wrap the model with `TokenTrackingLLM::for_openai(...)` + `estimate_cost`, and the whole chain is done.
- To estimate a text's token count **before** sending a request (e.g. deciding whether to truncate), use `TiktokenCounter` (precise) or `CharRatioCounter` (estimate).
- When Chinese content dominates and precision is not a priority, `CharRatioCounter` is enough; for real billing, use precise tokenization.

#### 8.3.5 Cost Ledger: PricingTable + CostTracker + the Hard USD Gate ✨ v0.22.4

The `ModelPricing` + `estimate_cost` pair above can only price **one wrapper**, after the fact. Production accounting is missing three things: cumulative **aggregation across models and runs** with per-model breakdowns, **event export** into monitoring systems, and a way to **actually stop** a run once its budget is spent. v0.22.4 fills the gap in `lc-core::cost` (re-exported directly at the facade crate root).

**Three layers — "measurement" is deliberately kept separate from "enforcement":**

1. **`ModelPrice` — the unit price.** The unit is always **USD per 1,000 tokens**, with input and output priced separately:
   ```rust
   use langchainrust::{ModelPrice, PricingTable, CostTracker};

   let p = ModelPrice::new(2.5, 10.0);      // $2.5/1K in, $10/1K out
   p.cost_of(1000, 500);                     // 2.5 + 5.0 = 7.5 (pure function)
   ModelPrice::free();                        // local / open-source models — 0 is a valid price
   p.blended_per_1k();                        // single figure for route cost comparison:
                                             // a typical 3:1 input:output mix (0.75·in + 0.25·out)
   ```
2. **`PricingTable` — a price lookup keyed by (provider, model).** Provider-qualified entries win; when none matches, lookup falls back to a model-only entry (useful when the same model name is reached through different gateways):
   ```rust
   let table = PricingTable::new()
       .with("openai", "gpt-4o", ModelPrice::new(2.5, 10.0))
       .with_model_only("some-self-hosted-model", ModelPrice::free());
   table.get(Some("openai"), "gpt-4o");  // the qualified entry shadows a same-named fallback
   ```
   - `PricingTable::builtin()` ships a 12-entry price snapshot for common models (as of 2026-09: gpt-4o / gpt-4o-mini / the gpt-4.1 family / o4-mini, claude-3-5-sonnet/haiku-latest, gemini-1.5-pro/flash, two Groq llama models, deepseek-chat). **This is a convenience seed, not a maintained source of truth** — vendors change prices often; real billing should go through the registry described next.
   - The production path: `ModelRegistry::fetch(url).await?` pulls a fresh catalog from a remote endpoint (`fetch_with_client` accepts a custom reqwest client; you can also read local JSON with `from_json`, or hand-build it with `register` / `merge`), then convert it with `PricingTable::from_registry(&registry)`; load failures surface as `CostError::Fetch` / `CostError::Payload`.
3. **`CostTracker` — a thread-safe cumulative ledger.** Build one per run, or share one `Arc` across a whole session; every LLM call becomes a line item:
   ```rust
   let tracker = Arc::new(
       CostTracker::with_builtin_prices()       // or CostTracker::new(Arc::new(table))
           .with_scope("session-user-42")        // label carried in reports/events
           .with_metrics_sink(sink),             // optional: also export an ObsEvent::Cost per entry
   );

   let usd = tracker.record(Some("openai"), "gpt-4o", 1000, 500).await; // this entry's cost
   tracker.record_usage(Some("openai"), "gpt-4o", &token_usage).await;  // or feed a TokenUsage directly

   let total = tracker.total_cost_usd().await;  // the number the budget gate reads
   let report = tracker.report().await;         // CostReport: total calls/tokens/cost +
                                                // by_model breakdown keyed "openai/gpt-4o"
   let each = tracker.records().await;          // per-entry CostRecord detail (oldest first)
   tracker.reset().await;                       // zero out when starting a new run in the same session
   ```

**Missing prices and export failures:**

- Without a USD budget, an unpriced model still records calls and tokens and temporarily reports zero cost. `CostRecord.priced` is `false`, and `CostReport.unpriced_calls` and per-run and per-model summaries identify those calls. A zero amount does not mean the model is free.
- A failed sink export only logs a `warn`; it does not propagate to the caller.

**Automatic bookkeeping: hang the tracker on a wrapped LLM.** `TokenTrackingLLM` offers `.with_cost_tracker(arc)` and `.with_provider("openai")`: the wrapper is itself a `BaseChatModel` (since v0.20.1), so you drop it straight into the agent, and every `chat` / streaming / `bind_tools` call in the loop is priced and accumulated automatically; wrappers rebuilt via `with_temperature` / `with_max_tokens` / `bind_tools` share the same set of `Arc`s, so accounting never breaks. The model id is taken from the model field echoed in the response first, falling back to `model_name()` when it is empty.

> Normal and streaming calls prefer provider-reported usage. When a stream is fully consumed without usage, the wrapper estimates tokens from the input messages and collected output text. Estimates may differ from the bill; dropping the stream early may prevent this accounting from completing.

**The hard USD gate: enforcement beyond measurement lives in the executor.** The tracker itself only measures; the actual hard stop reuses the §4.2 budget gate:

```rust
use std::sync::Arc;
use langchainrust::{AgentExecutor, BudgetConfig, CostTracker, FunctionCallingAgent, TokenTrackingLLM};

let tracker = Arc::new(CostTracker::with_builtin_prices());
let tracked_llm = TokenTrackingLLM::for_openai(llm)?
    .with_provider("openai")
    .with_cost_tracker(tracker.clone());   // same Arc: the LLM writes entries
let agent = FunctionCallingAgent::new(tracked_llm, tools.clone(), None);
let executor = AgentExecutor::new(Arc::new(agent), tools)
    .with_cost_tracker(tracker.clone())    // same Arc: the executor reads the table
    .with_budget(BudgetConfig {
        max_cost_usd: Some(1.0),            // hard-stop after $1 cumulative
        max_tool_calls: Some(20),           // the other four budget gates still compose
        ..Default::default()
    });
```

With `max_cost_usd`, the executor and model wrapper must use the same `Arc<CostTracker>` and the model must have matching pricing. A missing tracker, a different tracker, or missing model pricing fails before the model call. Add custom model aliases to `PricingTable`; explicitly register truly free models with `ModelPrice::free()`. A custom `BaseAgent` must also implement budget validation and record usage into the same tracker.

After each planning call, the executor checks the current run's accumulated cost and returns `AgentError::BudgetExceeded(BudgetExceeded::Cost { limit, actual })` at the limit; the streaming path checks too. A single call can exceed the remaining budget because its cost is known afterwards. A tracker without a limit only measures cost.

---


### 8.4 Evaluation

Quantify LLM output quality: after changing prompts / models / adding RAG, run an eval set and see if scores improved. 10 evaluators in 5 categories, covering everything from literal matching to RAG hallucination detection:

| Category | Evaluators | Description |
|----------|-----------|-------------|
| Literal | `ExactMatch` / `StringDistance` | exact equal / Levenshtein distance normalized |
| Semantic | `EmbeddingSimilarity` / `LLMAsJudge` / `PairwiseJudge` | cosine / LLM judge / pairwise (swap A/B to remove position bias) |
| Rule | `ContainsKeyword` / `RegexMatch` / `LengthCheck` | keyword / regex / length |
| Classic NLP | `Bleu` | n-gram precision (char-level + smoothing + effective order) |
| RAG | `Faithfulness` | split claims, verify each, detect hallucination |

#### 8.4.1 EvalRunner

Run a set of evaluators over a `Dataset`, produce a `Report` (per-example scores + per-evaluator averages). Supports loading eval sets from JSONL files.

```rust
use langchainrust::evaluation::*;
use async_trait::async_trait;

let dataset = Dataset::new(vec![
    Example::new("2+2=?", "4"),
    Example::new("capital of China?", "Beijing"),
]);
// or: Dataset::from_jsonl("eval.jsonl")?

struct MyLLM;
#[async_trait]
impl Predictor for MyLLM {
    async fn predict(&self, input: &str) -> Result<String, EvalError> {
        Ok("4".to_string())
    }
}

let runner = EvalRunner::new(vec![
    Box::new(ExactMatch),
    Box::new(StringDistance),
]);
let report = runner.run(&dataset, &MyLLM).await?;
println!("{:?}", report.summary);
// {"ExactMatch": 1.0, "StringDistance": 1.0}
```

#### 8.4.2 Faithfulness

Splits the prediction into atomic claims and verifies each against the reference (context), detecting fabrication. Most useful for RAG.

```rust
use langchainrust::evaluation::{Faithfulness, Evaluator};
use langchainrust::OpenAIChat;

let judge = Faithfulness::new(OpenAIChat::new(config));
// reference is context: "annual leave 15 days"
let ok = judge.eval("", "annual leave 15 days, accruable", "annual leave 15 days").await?;
assert_eq!(ok.value, 1.0); // faithful

let halluc = judge.eval("", "annual leave 20 days", "annual leave 15 days").await?;
assert_eq!(halluc.value, 0.0); // fabricated, caught
```

`with_llm_split(true)` uses LLM to split claims (default: by period); `with_empty_score(x)` sets the score when no claims. Verification runs concurrently (`join_all`).

#### 8.4.3 LLMAsJudge ✨ v0.15.0

Uses an LLM to score on a 0-10 scale, with a customizable rubric (`with_rubric`) and max score (`with_max_score`).

```rust
use langchainrust::evaluation::LLMAsJudge;

let judge = LLMAsJudge::new(OpenAIChat::new(config))
    .with_rubric("Score on correctness, completeness, and clarity")
    .with_max_score(10);
let score = judge.eval(input, output, reference).await?; // 0.0 ~ 10.0
```

#### 8.4.4 PairwiseJudge (Pairwise Comparison) ✨ v0.15.0

Arena mode: the LLM judge picks between two answers, returning `Verdict::{AWins, BWins, Tie}`.

```rust
use langchainrust::evaluation::{PairwiseJudge, Verdict};

let judge = PairwiseJudge::new(OpenAIChat::new(config));
match judge.compare("the question?", &answer_a, &answer_b).await? {
    Verdict::AWins => { /* A is better */ }
    Verdict::BWins => { /* B is better */ }
    Verdict::Tie    => { /* tie */ }
}
```

> **Position-bias mitigation**: A/B order is swapped automatically and the comparison runs twice; only when both runs pick the same winner does it count as a real win, otherwise it's a tie. The two calls fire concurrently, adding no serial round trips.

#### 8.4.5 Report Fault Tolerance ✨ v0.15.0

`EvalRunner.run` is fault-tolerant per example: a single `predict` failure or one evaluator's scoring failure only lands in `Report::failures` (with `index` and `stage`); the rest of the examples score normally — one bad data point never sinks the whole evaluation.

```rust
let report = runner.run(&dataset, &MyLLM).await?;
if !report.failures.is_empty() {
    eprintln!("{} failures", report.failures.len());
}
```

#### 8.4.6 RAGAS: Three RAG-Specific Metrics ✨ v0.22.4

RAG systems fail differently from plain QA: an answer that *looks* convincing while retrieval fed the wrong material; retrieved context that simply does not contain the information the answer needs; an answer that addresses a different question. RAGAS splits these into three independent metrics, all LLM-judge-driven (same lineage as Faithfulness: `bind_tools` structured call preferred, text fallback; within one metric evaluation the judge concurrency is capped at 4 to avoid rate limits):

| Evaluator | Measures | Algorithm essentials | Inputs |
|--------|---------|---------|------|
| `ContextPrecision` | **Ranking quality** of retrieved context — are useful chunks near the top | per-chunk relevance verdict from the judge, rank-weighted precision | question + ordered contexts |
| `ContextRecall` | How much of the reference answer's information is findable in retrieved context | split the reference answer into claims, attribute each to context, take the attributable fraction | reference answer + contexts |
| `AnswerRelevancy` | Whether the answer is on-topic (checked without the reference answer — catches non-answers) | LLM reverse-generates N questions from the answer (default 3), averages their embedding cosine similarity to the real question | question + answer (+ an embedding model) |

`ContextPrecision` / `ContextRecall` implement only `RagEvaluator` (the plain `Evaluator` has no contexts slot); `AnswerRelevancy` implements both traits and can also score inside a non-RAG runner.

```rust
use langchainrust::evaluation::{
    AnswerRelevancy, ContextPrecision, ContextRecall, Dataset, EvalRunner, Example,
};

let dataset = Dataset::new(vec![
    // RAG examples use with_contexts; pass contexts in retrieval rank order
    Example::with_contexts(
        "How many days of annual leave?",
        "15 days",
        vec!["Annual leave is 15 working days …".to_string(), "Reimbursement requires an invoice".to_string()],
    ),
]);

let judge = OpenAIChat::new(config);                 // any BaseChatModel
let runner = EvalRunner::new(vec![])
    .with_rag_evaluators(vec![
        Box::new(ContextPrecision::new(judge.clone())),       // an irrelevant chunk at rank 1 → low score
        Box::new(ContextRecall::new(judge.clone())),
        Box::new(AnswerRelevancy::new(judge, embeddings)),    // additionally needs Embeddings
    ]);

let report = runner.run(&dataset, &predictor).await?;
// Overlong contexts: with_max_context_chars (default cap 2000 chars per chunk / per join)
// Nothing-to-score cases such as empty contexts: with_empty_score(x) sets an explicit default
// AnswerRelevancy::with_n_questions(5) changes the number of reverse-generated questions
```

Old JSONL datasets without a contexts column deserialize to an empty vec (`#[serde(default)]`); plain evaluators run as usual and RAG evaluators apply `with_empty_score`.

> Underneath, they reuse `core::judge::structured_call`'s structured-decision path (forcing the LLM to emit JSON before parsing, with errors unified as `StructuredJudgeError`), so judge results stay machine-readable.

#### 8.4.7 Trace → Golden → Regression Gate ✨ v0.24.0

Offline hand-written datasets go stale. v0.24.0 closes the loop "**production trace → checked-in golden set → CI regression gate**": production recordings are converted to golden JSONL via lc-testkit (mapping rules in the [Testing chapter](#857-recordings--golden-dataset-scoring-bridge--v0240)), the new prompt / model is scored on the same JSONL, and its report is compared metric-by-metric against a baseline report — a drop beyond tolerance turns CI red.

```rust
use langchainrust::evaluation::{compare_reports, Dataset, EvalRunner, Report};

// Baseline report comes from the known-good build (Report round-trips JSON;
// serialize it to disk or pass it as a CI artifact).
let baseline: Report = serde_json::from_str(&std::fs::read_to_string("eval/baseline.json")?)?;

// Candidate run: load the checked-in JSONL; the predictor wraps the new prompt/model.
let dataset = Dataset::from_jsonl("eval/golden.jsonl")?;
let candidate: Report = EvalRunner::new(evaluators).run(&dataset, &new_predictor).await?;

// tolerance = acceptable mean-score wobble; a regression is delta STRICTLY below
// -tolerance (a boundary move of exactly -0.02 still passes).
let cmp = compare_reports(&baseline, &candidate, 0.02);
assert!(!cmp.is_regressed(), "metric regression:\n{}", cmp.to_table());
```

What `ReportComparison` contains:

| Field | Content |
|---|---|
| `metrics: HashMap<String, MetricDelta>` | Per-evaluator `baseline_mean` / `candidate_mean` / `delta` / scored counts on both sides |
| `regressions: Vec<Regression>` | Only metrics with `delta < -tolerance` (strict inequality; the boundary passes — it absorbs judge noise) |
| `added: Vec<String>` / `dropped: Vec<String>` | Evaluators the candidate added / lost relative to the baseline — a candidate that silently stops running an evaluator shows up in the same table |
| `count_mismatches: Vec<String>` | Shared evaluators with different sample counts in the two runs (score-set drift), gated by default |
| `significance: HashMap<String, PairedSignificance>` | Paired sign test per shared evaluator (per-example candidate wins/losses/ties + p-value) |
| `gate_on_dropped: bool` | Whether a candidate dropping an evaluator fails the gate (on by default) |

`cmp.to_table()` renders a comparison table you can paste straight into CI logs, with a `p` column carrying the paired sign-test p-value (significant entries marked `*`). Bootstrap the baseline by running once on a known-good build and serializing the `Report`.

**Drop-aware layered gate**: `is_gate_failing()` goes red on four conditions — ① any regression; ② non-empty `count_mismatches` (score-set drift); ③ non-empty `dropped` — the candidate silently stopped running an evaluator (default `gate_on_dropped: true`, fail-closed, and old artifacts without the field also default it on); or ④ zero shared evaluators to compare (an empty/diverged run). If a candidate legitimately removes an evaluator, allow it explicitly with `compare_reports_with(&base, &cand, CompareOptions { gate_on_dropped: false, ..Default::default() })`.

**Beyond the mean — a paired sign test**: the mean is dragged by individual samples. `paired_significance(&base, &cand, "evaluator")` (or `ReportComparison.significance`) runs a sign test over the two runs' **per-example** scores, yielding `wins` (candidate higher per example) / `losses` / `ties` / `n` / `p_value` (two-sided exact binomial over `n = wins + losses`). A large p-value means the mean wobble is likely per-example noise; `is_significant("evaluator")` checks whether it is below `significance_level` (default 0.05, tunable via `CompareOptions.significance_level`). A regression only means something when it is also significant — CI decides noise vs real change.

**Tail metrics**: `report.percentile("evaluator", 0.05)` is the P5 of that evaluator's per-example scores (the worst-decile quality tail — the samples dragging the mean down), `0.95` / `0.99` the best case; for latency-style scores `0.95` is the latency tail. The underlying `percentile` is a nearest-rank implementation that handles `NaN` without panicking (see `runner::percentile`).

#### 8.4.8 Verifier / best-of-N (logprob) ✨ v0.30.0

A judge gives a coarse "is it good?" label; a verifier gives a **fine-grained, comparable** score usable for generating several candidates and picking the best.

```rust
use langchainrust::evaluation::{best_of_n, LogprobVerifier};

let verifier = LogprobVerifier::new(openai_chat)   // requires a logprob-capable provider
    .with_max_score(9)
    .with_top_logprobs(5);

let candidates = vec![candidate_a, candidate_b, candidate_c];
let result = best_of_n(&verifier, "task description", &candidates).await?;
println!("best = {} (score {})", result.best, result.scores[result.best_index].score);
```

`LogprobVerifier` expands the first score-bearing token into its `top_logprobs` distribution and takes the expectation instead of the argmax — two candidates that both emit `9` can score differently because their distributions differ.

For providers without logprobs (e.g. Anthropic), `JudgeVerifier` degrades to parsing a single integer and reports a fixed `confidence` of `0.25`, so callers do not over-trust it.

#### 8.4.9 Judge reliability ✨ v0.30.0

```rust
use langchainrust::evaluation::{
    cohen_kappa, order_swap_consistent, reliability_report, same_family, Verdict,
};

// A winner must survive both A/B and B/A.
let winner = order_swap_consistent(Verdict::AWins, Verdict::BWins); // AWins

// Chance-corrected agreement.
let kappa = cohen_kappa(&[true, false, true], &[true, false, false]);

// Self-preference risk.
assert!(same_family("gpt-5", "gpt-4o"));
assert!(!same_family("gpt-5", "claude-3"));

// Aggregate.
let report = reliability_report(&original, &swapped);
```

| Function | Purpose |
|---|---|
| `order_swap_consistent` | Double-order swap; disagreement becomes a tie |
| `cohen_kappa` | Chance-corrected agreement; `None` for degenerate samples |
| `same_family` | Leading model-name prefix, flags same-family self-judging |
| `reliability_report` | Aggregates `agreement` / `kappa` / `ties` |

---


### 8.5 Testing

#### 8.5.1 Concept: Why Test

In a workspace of 21 crates, tests are the last line of defense ensuring each module behaves correctly — once pure logic like parsers, caches, and state machines goes wrong, it silently affects every layer above. Running `cargo test` from the workspace root executes each crate's unit tests, integration tests, and doc tests together, catching problems early.

```bash
cargo test
```

#### 8.5.2 Test Coverage Scope

| Level | Location | Covered By |
|---|---|---|
| Unit tests | Inside each crate | Pure logic: parsers, caches, eviction policies, state transitions, etc. |
| Integration tests | The facade crate (`langchainrust`)'s tests directory | Cross-module assembly, external behavior |
| Doc tests (doctest) | Code examples in public API docs | Examples are runnable, APIs really exist |

#### 8.5.3 How to Run

- `cargo test` at the root: runs across all crates
- `cargo test --workspace`: explicitly runs the full workspace
- Run a single crate: `cargo test -p langchainrust` (the facade crate's package name), or `cd` into the crate directory and run it there

#### 8.5.4 How to Write Tests for the Lib

**Unit tests**: wrap test code in `#[cfg(test)]` modules inside the implementation file, testing only the module's internal logic — no network, no real models. Behaviors like cache keys, parsing, and LRU eviction are ideal for covering both positive and negative cases here.

**Integration tests**: treat the lib as an external user, call its public API, and verify that cross-module assembly is correct. For cases that touch real APIs, prefer **mock implementations** — they're fast, cost nothing, and let you assert results deterministically. For example, a behavior like "sensitive output is actually blocked" should be verified with explicit assertions, not just "runs without panicking."

#### 8.5.5 Key Points

- Cover pure logic with unit tests first — fast and easy to localize; cover positive and negative cases, don't only test the happy path.
- Cover external composition behavior with integration tests; integration tests need explicit assertions, not just "no panic."
- When writing doc examples, make them runnable as doctests — examples are tests, and the APIs shown in examples must really exist.

#### 8.5.6 Offline Record/Replay Testing (lc-testkit) ✨ v0.16.0

`lc-testkit` is a standalone record/replay test-harness crate (not re-exported through the facade; add it as a dev-dependency). `RecordingProvider` wraps any `BaseChatModel`, calls it once for real, and appends each request/response exchange to a JSONL file; `ReplayProvider` replays them offline and deterministically — keyless CI can still test chains.

```toml
[dev-dependencies]
lc-testkit = "0.37"
```

```rust
// Record: one real call, written to a fixture file on success
let recorded = RecordingProvider::new(real_llm, "fixtures/llm_chain_f01.jsonl")?;

// Replay: zero network, FIFO, byte-stable
let llm = ReplayProvider::from_file("fixtures/llm_chain_f01.jsonl")?;
let chain = LLMChain::new(llm, "Answer in one sentence: {question}");
let result = chain.invoke(inputs).await?;
```

Recording is a side-channel, not an interceptor: a failed real call writes nothing; a failed disk write only warns and never blocks the real result. Round-trip (record → replay byte-identical) and a real-chain replay test ship with the crate.

**Three replay strategies (since v0.18.0)**:

| Strategy | Matching | When to use |
|----------|----------|-------------|
| `Fifo` (default) | dequeues in recording order | single-request sequential replay, simple cases |
| `ByToolName` | request-side tool name hits | parallel multi-tool, route by tool |
| `Exact` ✨ v0.18.0 | full `messages` signature matched strictly per request | exact correspondence under parallel reordering; no match returns `TestkitError::ReplayNoMatch` (no silent FIFO fallback) |

```rust
use lc_testkit::{ReplayProvider, ReplayStrategy};

let llm = ReplayProvider::from_file("fixtures/llm_chain_f01.jsonl")?
    .with_strategy(ReplayStrategy::Exact);
```

#### 8.5.7 Recordings → Golden Dataset (Scoring Bridge) ✨ v0.24.0

As of v0.24.0 lc-testkit depends on lc-evaluation, so recording files convert straight into an **evaluation dataset**: one `RecordedExchange` maps to one `Example` under fixed rules — the **last human message** in the request history → `input`, the recorded assistant text → `reference`, and non-empty tool results in rank order → `contexts` (so RAGAS-style evaluators can score retrieval quality too). One user turn produces several agent exchanges (including pure tool-call rounds with empty text); `is_scoring_candidate` filters those first, and `golden_dataset` reports the rows that slip through with indexed errors:

| Error | Meaning |
|---|---|
| `GoldenError::NoUserMessage(i)` | Exchange i contains no human message |
| `GoldenError::EmptyReference(i)` | Assistant text is empty (a pure tool-call round) |

```rust,ignore
use lc_testkit::{
    golden_dataset, is_scoring_candidate, read_exchanges, write_golden_jsonl,
};

// Recording file → filter → golden dataset → checked-in eval/golden.jsonl
let exchanges = read_exchanges("fixtures/recorded.jsonl")?;
let scored: Vec<_> = exchanges.iter().filter(|e| is_scoring_candidate(e)).cloned().collect();
let dataset = golden_dataset(&scored)?;
write_golden_jsonl(&dataset, "eval/golden.jsonl")?;

// Or build the dataset from the file in one call
let dataset = lc_testkit::golden_dataset_from_file("fixtures/recorded.jsonl")?;
```

A zero-network, zero-key **offline smoke run**: a FIFO `ReplayPredictor` over the same recording reproduces every reference exactly:

```rust,ignore
use lc_evaluation::{EvalRunner, ExactMatch};
use lc_testkit::{replay_golden_from_file, ReplayStrategy};

let (dataset, replay) = replay_golden_from_file("fixtures/recorded.jsonl", ReplayStrategy::Fifo)?;
let report = EvalRunner::new(vec![Box::new(ExactMatch)])
    .run(&dataset, &replay)
    .await?;
assert!(replay.remaining() == 0);   // every example was consumed
```

`lc-testkit` is not a facade dependency — depend on it directly (the dev-dependency pin above is already 0.24.0); for the real-model regression flow see the Evaluation chapter's [Trace → Golden → Regression Gate](#847-trace--golden--regression-gate--v0240).

---



> **Related capabilities:** [Tracing (Distributed Tracing) (see appendix)](#附录112-tracing-distributed-tracing)

## Chapter 9 · Data Persistence

### 9.1 MongoDB Storage

MongoDB storage solves two kinds of problems: first, persisting the **document store** to MongoDB so the "parent document + child chunks" relationship of long documents is **shared across processes and survives restarts**; second, persisting **conversation memory** to MongoDB so multi-turn memory is **shared across multiple instances**. Default in-memory stores (like `InMemoryChunkedDocumentStore`) are gone the moment the process exits, while dedicated vector databases are too heavy; when an app runs multiple instances or needs real persistence, MongoDB is a production-grade middle option.

This section introduces two kinds of objects with different purposes — don't confuse them:

| Object | Family | What it stores | In one sentence |
|---|---|---|---|
| `MongoChunkedDocumentStore` | Document store (DocumentStore family) | Document text + parent/child chunk relationships | After long documents are chunked, the text lands in MongoDB |
| `MongoPersistentMemory` | Persistent memory (memory family) | Conversation history / compressed summaries | Multiple instances share the same conversation memory |

Workflow (using the document store as an example): first `create_indexes()` builds the query indexes → `add_parent_document(doc, 500)` chunks the long document by chunk size and stores the child chunks → retrieve all child chunks by parent document ID with `get_chunks_for_parent`. After a search hits a small chunk, use the chunk ID to go back to the document store for the parent chunk's text — this is the standard back-to-source path for chunked retrieval.

#### 9.1.1 Use Cases (When to Choose MongoDB)

| Scenario | Recommended? | Reason |
|---|---|---|
| Multi-instance deployment sharing the same documents/memory | ✅ Recommended | All instances connect to the same MongoDB and read the same data |
| Data must survive service restarts | ✅ Recommended | Data is persisted, not dependent on process memory |
| Single-machine demo, small data, zero dependencies wanted | ⚠️ Can swap to a lighter backend | SQLite / file storage can be used locally instead |
| Process-restart data loss is acceptable | ❌ Not necessary | In-memory implementations are simpler, no service needed |

#### 9.1.2 Enable Feature

```toml
[dependencies]
langchainrust = { version = "0.37", features = ["mongodb-persistence"] }
```

#### 9.1.3 Usage

```rust
use langchainrust::{MongoChunkedDocumentStore, MongoStoreConfig, ChunkedDocumentStoreTrait};

let config = MongoStoreConfig::new(
    "mongodb://localhost:27017",
    "langchainrust_db"
);

let store = MongoChunkedDocumentStore::new(config).await?;
store.create_indexes().await?;

// Same interface as InMemory
let (parent_id, chunk_ids) = store.add_parent_document(doc, 500).await?;
let chunks = store.get_chunks_for_parent(&parent_id).await?;
```

`MongoStoreConfig::new` takes two arguments:

| Parameter | Meaning | Example |
|---|---|---|
| First parameter | MongoDB connection string | `mongodb://localhost:27017` |
| Second parameter | Database name | `langchainrust_db` |

#### 9.1.4 MongoPersistentMemory (Persisting Conversation Memory)

`MongoChunkedDocumentStore` manages "document text", `MongoPersistentMemory` manages "conversation memory" — the two are persistence at different layers. `MongoPersistentMemory` (see [MongoPersistentMemory](#914-mongopersistentmemory-persisting-conversation-memory) for details) internally composes `ConversationSummaryBufferMemory` with its own token budget, writing "history + summary" into MongoDB; multiple instances connected to the same database can share the same memory.

| Behavior | Description |
|---|---|
| Persistence | Memory is stored in MongoDB, survives service restarts |
| Multi-instance sharing | Same database, same collection, multiple instances read/write the same memory |
| Token budget | Internally a summary buffer, auto-compresses when over budget |
| Optimistic locking | Concurrent writes don't overwrite each other, preventing "last write clobbers first write" |
| Session binding | `set_session_id_async` binds the current session |

#### 9.1.5 Key Behaviors

- `create_indexes()` builds indexes: for first-time database setup, call it first to prepare for subsequent queries by parent ID / chunk ID.
- Parent/child chunk relationship is persisted: deleting a parent document also deletes all its child chunks.
- Interface is identical to the InMemory implementation: the same `ChunkedDocumentStoreTrait`, switching backends only changes the constructor line.
- Stores text, not vectors: vectors are indexed by a companion vector store (like `ChunkedVectorStore`); `MongoChunkedDocumentStore` only handles "text + chunk relationships".
- Provides `_blocking` synchronous methods for synchronous retrieval paths like BM25.

#### 9.1.6 How to Choose

When should you use the MongoDB document store? In one sentence: when you need **multiple processes/instances to share the same document text**, or need **real persistence**. If you're single-machine with small data, the SQLite document store is lighter (see next section); if you have large data and want professional vector retrieval, pair it with a vector store — vectors go in the vector store, text goes here.

---

<a id="redis--sqlite-storage"></a>

### 9.2 Redis / SQLite Storage

Both are lightweight implementations of `ChunkedDocumentStoreTrait` that manage "document text + parent/child chunks" — doing the same job as the MongoDB document store, but with the opposite trade-offs: **Redis goes distributed/shared, SQLite goes local/zero-dependency**. Which one you pick depends on what infrastructure you already have and whether the data needs to be shared across instances.

The workflow is exactly the same as the MongoDB document store: `add_parent_document(doc, 500)` chunks and stores → `get_chunks_for_parent` retrieves child chunks by parent ID. The interface is unified; switching backends only changes the constructor line.

#### 9.2.1 Use Cases and Trade-offs

| Backend | Where data lives | Needs external service | Data lifecycle | Use case |
|---|---|---|---|---|
| `RedisDocumentStore` | Redis server memory | Yes, start Redis first | Resides in Redis; whether it survives depends on Redis's own persistence config (RDB/AOF), not managed by this library | Multi-instance sharing, existing Redis infrastructure, need cross-process consistency |
| `SQLiteDocumentStore` | Local `.db` file | No, zero dependency | Written directly to a local file, data survives process exit | Single machine, local development, no service |

A one-line memory aid: Redis is "a shared warehouse used by many people", SQLite is "this machine's own drawer".

#### 9.2.2 Enable Feature

```toml
[dependencies]
langchainrust = { version = "0.37", features = ["redis-storage"] }
```

or

```toml
[dependencies]
langchainrust = { version = "0.37", features = ["sqlite-storage"] }
```

#### 9.2.3 RedisDocumentStore

```rust
use langchainrust::{RedisDocumentStore, ChunkedDocumentStoreTrait};

let store = RedisDocumentStore::new("redis://127.0.0.1:6379").await?;

let (parent_id, chunk_ids) = store.add_parent_document(doc, 500).await?;
let chunks = store.get_chunks_for_parent(&parent_id).await?;
```

#### 9.2.4 SQLiteDocumentStore

```rust
use langchainrust::{SQLiteDocumentStore, ChunkedDocumentStoreTrait};

let store = SQLiteDocumentStore::new("langchain.db").await?;

let (parent_id, chunk_ids) = store.add_parent_document(doc, 500).await?;
let chunks = store.get_chunks_for_parent(&parent_id).await?;
```

Note the differing semantics of the two constructor arguments:

| Backend | Constructor argument | Meaning |
|---|---|---|
| `RedisDocumentStore::new(uri)` | `redis://127.0.0.1:6379` | Redis connection string, pointing at an already-running service |
| `SQLiteDocumentStore::new(path)` | `langchain.db` | Local file path; the file is auto-created if it doesn't exist |

#### 9.2.5 Key Behaviors

- Both implement `ChunkedDocumentStoreTrait` and are **document stores** — they store document text and parent/child chunk relationships, **not vectors**; vectors go in a vector store.
- `add_parent_document` auto-chunks and returns `(parent_id, chunk_ids)`; `get_chunks_for_parent` retrieves all child chunks by parent ID.
- Deleting a parent document also deletes all its child chunks.
- Provides `_blocking` synchronous methods for synchronous retrieval paths like BM25.
- Interface is identical to the InMemory implementation; switching backends only changes the constructor line.
- `RedisDocumentStore` data visibility depends on whether all instances connect to the same Redis; `SQLiteDocumentStore` data lives in the local file, most natural for single-machine use.

#### 9.2.6 How to Choose

| Your situation | Recommendation |
|---|---|
| Single machine / local development / don't want to install any service | `SQLiteDocumentStore` |
| Multi-instance deployment / team already uses Redis infrastructure | `RedisDocumentStore` |
| Large data, need production-grade reliability and more complex queries | `MongoChunkedDocumentStore` (previous section) |

#### 9.2.7 Feature Gating

| Feature Flag | Storage Backend | Dependencies |
|-------------|-----------------|--------------|
| `redis-storage` | Redis | redis crate |
| `sqlite-storage` | SQLite | rusqlite crate |
| `mongodb-persistence` | MongoDB | mongodb crate |

---



## Chapter 10 · Evaluation, Feedback & Experience Loop ✨ v0.36.0

0.36 closes the loop between a durable run and the next one. Every capability
is opt-in:

| Feature | What it enables |
|---|---|
| `durable-eval` | Read a run journal as annotated evaluation input |
| `feedback` | Persist human feedback and approval decisions |
| `experience` | `Candidate → Validated → Active` experience memory |
| `experiment` | Offline no/validated/incorrect-experience comparison |
| `regression` | Save a case from a run and re-run it across processes |
| `branch` | Restore a checkpoint into an isolated workspace branch |
| `catalog-pricing` | Exact OpenAI/Anthropic model rates before the substring table |

Enable only what an application uses; `full` includes all of them.

### 10.1 Run → evaluation

```rust
use std::sync::Arc;
use langchainrust::{annotate_run, FileRunJournal};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let run = annotate_run(journal, "order-42").await?;
println!("status={:?} complete={}", run.status, run.completeness.complete);
if run.completeness.complete {
    let trajectory = run.project_strict(Vec::new(), None)?;
}
```

`annotate_run` is a read-only projection: no model and no tool are called.
Missing or duplicate call ids, pruning, redaction, paused runs and unknown
outcomes are reported in `completeness.issues`; retention truncation is a
`TruncatedPayload { seq }` issue on the affected event, separate from
`AmbiguousCorrelation`. An applied step must also match exactly one
`ToolStarted` event: a `StepApplied` without a call id, or with an id that has
no unique start, is reported as `AmbiguousCorrelation` and makes the run
incomplete. Strict projection returns `NotEvaluable` instead of treating
missing data as success.

### 10.2 Human feedback

```rust
use std::sync::Arc;
use langchainrust::{
    FeedbackKind, FeedbackRecord, FeedbackService, FeedbackTarget, FileFeedbackStore,
};

let service = FeedbackService::new(Arc::new(FileFeedbackStore::new("./feedback")?))
    .with_journal(journal.clone());
service
    .record(FeedbackRecord::new(
        "feedback-1",
        FeedbackTarget::Event { run_id: "order-42".into(), seq: 3 },
        FeedbackKind::Comment,
        serde_json::json!({"text": "must support Rust 1.85"}),
        "user-1",
    ))
    .await?;
```

The feedback id is the idempotency key. Event targets are validated before the
write: an event that was never recorded or was pruned returns `UnknownEvent`,
and event targets fail closed without a journal (`JournalRequired`).
`import_approvals` turns recorded Allow/Deny/Modify decisions into feedback;
`is_dangling` reports records whose event was pruned later.

### 10.3 Controlled experience

```rust
use langchainrust::{
    EvidenceRef, ExperienceDraft, ExperienceScope, ExperienceStore, MemoryExperienceStore,
    SourceRef,
};

let store = MemoryExperienceStore::new();
let draft = ExperienceDraft {
    content: "This project must build on Rust 1.85".into(),
    scope: ExperienceScope {
        project: Some("checkout".into()),
        ..Default::default()
    },
    sources: vec![SourceRef::Feedback { feedback_id: "feedback-1".into() }],
};
let mut record = store.create_candidate(draft).await?;
record = store
    .attach_evidence(
        &record.id,
        record.version,
        EvidenceRef {
            reference: "ci:msrv".into(),
            note: None,
        },
        record.revision,
    )
    .await?;
record = store.validate(&record.id, record.version, record.revision).await?;
record = store.activate(&record.id, record.version, record.revision).await?;
```

Only `Active` records are returned by `query_active`; scope matching is exact,
content changes create a new version in `Candidate`, every transition uses CAS,
and revocation persists across restart. `ExperienceStore` has memory and file
backends. The file backend takes an OS `.experience.lock`, so cooperating
processes that share one directory on the same machine get revision CAS;
non-cooperating writers are outside the guarantee. Records carry
`EXPERIENCE_SCHEMA_VERSION`; JSON written before the field existed loads as
version 1, and a future version is rejected instead of being misinterpreted.

Usage tracking answers "which runs/cases used this version?": call
`record_usage(ExperienceUsage::for_run(id, version, run_id))` when injecting an
experience into a run, or `for_case(...)` for experiments and regression cases,
then read `usages(id, version)`. The offline experiment runner records the
validated group automatically when built with `.with_usage_store(store)`.

For migration and backup, `export_experience_jsonl(&store)` writes one record
per line and `import_experience_jsonl(&store, jsonl)` inserts missing versions
without overwriting existing ones, returning inserted/existing/conflict counts.
Revoked records keep their state; import never revives them.

At runtime, `ExperienceRuntime::new(store, ExperienceAccess::new(scope, limit)?)`
uses the exact scope the host authorized. `inject(run_id, case_id)` re-reads
every active record immediately before returning the low-trust prompt block,
records usage for that run/case, and detects revocation races. With
`UsageAuditMode::Strict`, a failed usage write returns an error and no prompt;
`BestEffort` returns the prompt plus warnings. Injection is not atomic with the
external model call: a later revocation does not rewrite a prompt already sent.

`FeedbackCandidateExtractor` turns Comment/Modify/Reject text into candidates
tied to the run and feedback; it never validates or activates them. Feedback
whose target run differs from the caller's `run_id` is skipped, so provenance
cannot point at the wrong run.
`LexicalExperienceIndex` implements `ExperienceIndex` locally (term frequency,
CJK supported); `EmbeddingExperienceIndex` ranks with any `Embeddings` backend,
so different words with the same meaning can match. Every search re-reads the
store and returns only Active records in the exact scope, so a stale index
cannot serve revoked experience; hosts upsert or rebuild after content changes.

Attach `AgentExperiencePlanner::new(runtime)` through
`AgentExecutor::with_experience_planner(...)` to put experience on the real
invoke/stream planning boundary. Every round re-selects and re-verifies; the
block is prepended to `input` and also exposed under `experience`. The flow is
two-phase: `experience_for_plan` only prepares the text, the token-budget hook
checks the final input (experience included), `prepare_experience` records
`Prepared` after the hook admits it, and `start_experience` records `Started`
when the framework attempts to begin the model request. A configured planner bypasses the
response cache. Usage has two states: `Prepared` (pre-call checks passed and the
run intends to use these versions) and `Started` (the framework attempted to
begin the model request). Usage statistics count only `Started`; prepared records that time out
or fail constraints remain auditable but are not a use. Writing the record and
calling the model are separate asynchronous operations: a timeout during the
`Started` write or a crash right after it can leave `Started` without a model
call, and a failed write can leave a model call without `Started`. `Started`
does not prove the remote model received or completed the request. A rejected hook, failed
preparation, or exhausted final budget writes no `Started` state and leaves no
reservation behind. Revoking between rounds
stops the next injection. `ExperienceRuntime::with_index(...)` swaps in a semantic index; every
candidate is still re-read and re-verified.

`export_shared_jsonl_with_id` tags each line with
`share:<share_id>:<id>:v<version>:r<revision>`. `export_shared_revocations`
produces a revocation list and `apply_shared_revocations` revokes only matching
imported copies and persists a revocation marker in the store. Import's
check-then-create and revocation's write-then-scan share one store-level
concurrency boundary (the file backend uses `.share.lock`). Import checks
**every** inherited `share:` source, so in an A→B→C forward a revocation at any
hop blocks the copy. If the list arrives before an older copy is imported, the
import is skipped and counted as `ShareImportSummary::skipped_revoked`.
Markers are bound to the recipient scope: a revocation applied for team B in a
shared file store does not mark team C's copy of the same import as Revoked. The
file backend also applies markers when reading a record: if the process dies
between writing the marker and scanning copies, a reopened store reports the old
copy as Revoked and never queues or injects it. The scan uses raw records, so an
existing matching copy still counts as matched. A torn log tail is tolerated on
read at the byte level, including a half-written multi-byte character. Before
appending, a complete JSON object without its trailing newline is preserved and
given a separator; only a genuinely unparseable fragment is truncated. Copies without the list, or
files copied outside the framework, cannot be recalled; that is the documented
limit of sharing revocation.

`EmbeddingExperienceIndex::rebuild` indexes Active records only;
`rebuild_scoped` further limits embeddings to Active records in the exact
authorized scope, so other teams' or revoked content is not sent out.
`export_shared_jsonl` / `import_shared_jsonl` require a host `ShareAuthorizer`
(default `DenyAll`), export only Active records from the exact scope, and import
them as candidates with an External origin source.

### 10.4 Offline comparison

```rust
use std::sync::Arc;
use langchainrust::{ExperimentCase, ExperimentPlan, ExperimentRunner, ExperimentSplit};

let runner = ExperimentRunner::new(ExperimentPlan {
    validated: vec![record.clone()],
    incorrect: vec![wrong_record],
})?;
let cases = vec![ExperimentCase {
    case_id: "msrv".into(),
    family: "msrv".into(),
    split: ExperimentSplit::Test,
    input: "Which Rust toolchain does the checkout project use?".into(),
    assertion: Arc::new(|answer: &str| answer.contains("1.85")),
}];
let report = runner.run(&cases, &factory).await;
println!("passed={:?} errors={:?}", report.passed, report.errors);
```

Only `Test` cases execute, and each `(case, group)` gets a fresh agent. Factory
or agent errors are counted in `report.errors`, marked `incomparable`, and
excluded from improved/regressed/negative-transfer counts — an execution
failure is not a policy regression. Unknown cost stays unknown.
`report.to_markdown()` renders the per-case × group matrix, token and cost
totals, errors, warnings and caveats for CI logs. An experiment runner built
with `.with_usage_store(store)` records which cases used each validated
experience and re-reads the validated records immediately before the validated
group is handed to the agent; a record revoked, invalidated or removed during
the no-experience group makes that validated group an execution error
(`incomparable`) instead of injecting a stale copy. The reason
is listed in `report.warnings`. `.with_experience_store(store)` enables the
same revalidation without usage recording. Without a store, the report records
that validated records are fixed offline fixtures and are not re-checked.
Business results are checked with `with_verifier(case_id, verifier)`: the
verifier receives `ExperimentOutput` (including `workspace`) and the text
assertion and verifier must both pass; a verifier error is an execution error.
`with_repeats(n)` requires every repetition to pass and sums tokens/cost/tool
calls/elapsed time. Validated experience is re-read before **every** repetition,
so a revocation between repeats turns later repetitions into execution errors.
`with_config(map)` is recorded verbatim in the report. `environment_isolation`
defaults to `CallerManaged`: workspace isolation is the factory/caller's
responsibility. Use `with_environment_isolation(FrameworkManaged)` only when the
host actually provides unified isolation; the report never claims a guarantee
the runner does not enforce.

### 10.5 From-run regression cases

```rust
use std::sync::Arc;
use langchainrust::{
    EnvironmentSnapshotRef, RegressionAssertion, RegressionCase, RegressionRunner,
    StandardRegressionVerifier,
};

let case = RegressionCase::from_run(
    journal,
    "order-42",
    "msrv-case",
    vec![RegressionAssertion::Contains {
        text: "1.85".into(),
    }],
    Some(EnvironmentSnapshotRef {
        id: snapshot.id,
        description: "Rust 1.85 workspace".into(),
        artifacts: Vec::new(),
    }),
    vec!["feedback-1".into()],
)
.await?;
let outcome = RegressionRunner::run(
    &case,
    &factory,
    &adapter,
    &workspace_root,
    &StandardRegressionVerifier,
)
.await;
println!("{}", outcome.status());
```

The recorded answer is diagnostic only. Missing input or snapshot yields
`NotExecutable`; the runner restores the snapshot into a fresh workspace, runs
the agent, evaluates text/file/custom assertions, then removes the workspace.
File assertions validate every path component and do not follow symlinks.
Snapshots record a content hash and restore refuses a tampered snapshot.
A case store never overwrites an existing id: `put` returns
`RegressionError::DuplicateCaseId` instead. File-backed stores flush the
temporary payload to stable storage before publishing and sync the parent
directory on Unix; the feedback and experience file stores use the same
publication path. `outcome.report()` prints the status plus failed assertions
or the material required to make the case executable, and
`export_feedback_jsonl` / `import_feedback_jsonl` move feedback between
environments idempotently. `from_run` rejects a truncated task input but keeps
truncation of unrelated payloads (for example a long tool output) as
`case.warnings`; `readiness().warnings` exposes them. A runtime
`RecoveryDataIncomplete` marker makes tool arguments untrusted; when its reason
identifies the run input (`run input ...`), the task input is marked untrusted
and `from_run` refuses the case. `RegressionCase::with_config` records caller
configuration; `RegressionRunner::run_report` returns the outcome plus elapsed
time, snapshot id and config. `compare_failure_variants` runs a baseline and
variants from the same case/snapshot and reports Rescued / Degraded /
NotReproduced / StillPassing / Incomparable, config differences and
`FactorStatus::{None, Single, Multiple, Unknown}`. Only one verified key change
with both configurations verified is `Single`; no change is `None`.
`comparable` is recomputed after the
runs: any `NotExecutable` variant, snapshot mismatch or an unreproduced baseline
failure is recorded in `notes`, and `baseline_passed` states that the original
failure did not reproduce. Empty configuration or `config_verified == false`
means no single-factor claim.

`compare_failure_variants_from_checkpoint` takes a `FailureCheckpoint`
(checkpointer, thread, snapshot) and `FailureResumeVariant`s. Each variant uses
`branch_from_checkpoint` to restore the saved steps, planning state, workspace
and tool state, then continues from that position instead of rerunning the case.
`lc report failure --input <json>` renders a saved comparison report.

Storage boundary: the file backends are single-machine. Experience mutations
are serialized by an in-process lock plus a `.experience.lock` OS file lock, so
cooperating processes on the same machine get CAS; non-cooperating writers are
outside the guarantee. Creates and imports use no-overwrite publication.

### 10.6 Checkpoint branches & workspace policy

```rust
use langchainrust::{execute_checkpoint_branch, LocalWorkspaceAdapter};

let snapshot = source_executor
    .capture_environment_snapshot(&adapter, 7, "policy-v1", &workdir)
    .await?;
let answer = execute_checkpoint_branch(
    branch_executor,
    checkpointer,
    "source-thread",
    "branch-thread",
    "order-42-branch-1",
    &adapter,
    &snapshot,
    &branch_dir,
)
.await?;
```

A checkpointed executor with registered tools must declare a managed workspace
with `with_workspace_directory(...)`; this is a breaking runtime requirement
even when the `branch` feature is not enabled. Capture happens at a
caller-chosen step boundary with no in-flight tool. Enable
`with_strict_workspace()` to require every tool to be rebound through
`branch_instance`; tools without `supports_branch_isolation()` are refused.
Stateful tools whose data is not in the directory can implement
`BaseTool::capture_state` and `restore_state`; snapshots store their JSON state
in `tool_states` and branch creation restores it on the rebound instances.
The branch executor is already marked as rebound, so strict workspace mode does
not recreate the tools and lose that state. Manual capture after a strict run
reads the rebound instances that actually executed, not the original tools;
the slot is keyed by checkpoint thread and published only after the run
coordination locks and pre-execution validation pass, so a rejected concurrent
call or a no-op resume cannot replace it. After a process restart the in-memory
association is gone; capture refuses rather than reporting a fresh tool's state.
Resuming a run that already has steps or pending actions copies state from the
interrupted tool instances into the rebound ones; if that is impossible, the
resume fails instead of continuing with reset tools. A failure while preparing
a resume releases the claimed approval so it can be retried without waiting for
the lease; custom resume stores overriding `claim_pending_owned` must also
override `release_claim_owned`.
Set
`LC_REQUIRE_MANAGED_WORKSPACE=1` in every process to make the declaration and
strict binding mandatory for executors with tools.

`RunControl` adds cooperative pause/continue: attach it with
`with_run_control`, call `request_pause()`; the run stops at the next planning
boundary after persisting its checkpoint, records `RunPaused`, and returns
`AgentError::Paused`. `continue_run()` clears the pause and resumes the
checkpoint. In-flight tools finish before the pause. A shared
`TaskConstraintSet` on the control accepts live constraint updates.

Snapshots now hash files as a stream (no whole-file buffering) and store file
content once in an `objects/` directory, hard-linking identical files across
snapshots. `SnapshotPolicy::with_max_bytes` rejects oversized workspaces before
copying. Branch state records `parent_run_id` and `source_checkpoint_id`.

`RoleConfig` resolves a role (`planner`, `executor`, ...) through a host
`RoleModelFactory`, builds that provider model, and merges the role's token,
cost and deadline limits into the executor budget
(`RoleConfig::executor_for`). Merging keeps the smaller value, so a role can
tighten but never loosen an existing host budget. `max_tokens` is the run-level
cumulative output budget (it relies on reported usage); `request_max_tokens`
asks the factory to set the provider's per-request output cap; `deadline_ms`
also imposes a hard timeout on a single model request, not only on loop
boundaries. A missing role or factory failure is an error, not a fallback. `config_map()` produces a flat map for experiment/regression
reports. Subagents accept an optional deadline and cancellation token; a
cancellation during execution stops the child and records `Unknown`.
`require_isolated_workspace()` also needs `with_parent_workspace(...)`, which
canonicalizes and rejects equal or nested/containing parent-child directories
and excludes a workspace already used by an in-flight subagent in any tool
instance in this process.

CLI: `lc experience list|show|activate|revoke` and `lc feedback list` operate on
the file-backed stores; `--dir` selects the store directory. `lc report
experiment|regression|failure --input <json>` renders a saved report.
`lc ui --dir ./experience --port 8090` serves a minimal 127.0.0.1 interface for
listing and revoking experience; adding `--journal-dir <journals>
--reports-dir <reports>` also lists runs and renders comparison reports
read-only. Imported IDs and file names are read from escaped `data-*`
attributes by event listeners; they are never concatenated into `onclick`
code. Snapshot storage can be inspected with
`LocalWorkspaceAdapter::storage_usage()`;
`garbage_collect_objects()` removes objects that no snapshot workspace
references, and capture and GC serialize through `.snapshot.lock` (also across
cooperating processes). Benchmark notes live in
`docs/internal/v0.36.0/SNAPSHOT_BENCHMARK.md`.

A checkpointed workspace is bound to one checkpointer store identity and thread.
The binding lives in `.lc-workspace-<hash>.owner` in the workspace's parent
directory and is not released when a run finishes. Do not delete it while any
run may still be active. To reuse the same directory with a different
checkpointer or thread after all runs have stopped, remove that owner file and
start from a workspace state you trust; using a separate directory per thread
is safer.

To capture automatically, configure an adapter root on the executor:

```rust
use std::sync::Arc;
use langchainrust::agents::AutoCaptureConfig;
use langchainrust::LocalWorkspaceAdapter;

let executor = executor.with_auto_environment_capture(AutoCaptureConfig::new(
    Arc::new(LocalWorkspaceAdapter::new("./managed")?),
    "policy-v1",
));
```

Before planning every N completed steps (default 1) — on the invoke and stream
paths — after the checkpoint is committed and while the run holds the workspace
lock, the executor copies the workspace and records a
`Custom("environment_snapshot")` event with the snapshot id. Automatic capture
requires a durable journal, a run checkpointer and a managed workspace; a larger
interval reduces the copy cost. If the copy fails — for example because the
workspace contains an entry the adapter cannot represent, or it is outside the
adapter root — the executor records `Custom("environment_snapshot_failed")` with
the error and iteration and continues the run: the snapshot is evidence, not
part of the checkpoint contract. Only a failure to write the journal event
itself is returned to the caller.

### 10.7 Exact price catalog

Enable the opt-in `catalog-pricing` feature (also included in `full`) to look up
exact OpenAI and Anthropic model ids and documented aliases from the offline
`llm-prices` catalog before the substring table. This fixes family collisions
such as `gpt-4.1-mini` being charged at `gpt-4.1` rates:

```toml
langchainrust = { version = "0.37", features = ["catalog-pricing"] }
```

Custom deployment names still use the ordered fallback table. Without the
feature, the existing price table and estimates are unchanged.

> Full walkthrough and limits: [book/src/experience-loop.md](../book/src/experience-loop.md).
> Migration: [0.35 → 0.36](../book/src/migration/v0.35-to-v0.36.md).

<a id="managed-038"></a>

## 0.38.0 Managed tasks and adaptive execution

### Application composition and verification

New worker definitions use the same identity in either order of with_session and with_correction. For preview databases created with session first and correction second, back up the database and finish pending runs with the original version before starting new work in a fresh store. Memory, experience and session tenants must match. with_context_bytes counts the current message and its embedded output schema once, retaining the cost of earlier history.

For a 0.38.0 source checkout, point the langchainrust dependency at crates/lc with managed-agent enabled. Enable Tokio macros and rt-multi-thread and set OPENAI_API_KEY. This single-tenant example uses a dedicated SQLite file and makes a real model request.

```rust
use langchainrust::prelude::*;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OpenAIChat::new(OpenAIConfig::from_env_result()?);
    let app = Arc::new(AgentApplication::build(AgentBuilder::new().llm(model))?);
    let service = app.open_managed("example.db", "summary-v1")?;
    let id = service.submit("Summarize the benefits of Rust.".into()).await?;
    service.process_one().await?;
    match app.managed_output(&service, &id, None).await? {
        Some(answer) => println!("{answer}"),
        None => println!("Run {id} is pending"),
    }
    Ok(())
}
```

process_one handles one queued work item. A backlog or input request can leave this run pending. Run workers independently in production. managed_output reads the persisted answer by run ID and returns Ok(None) while pending. Pass Some(&principal) for tenant access. Use postgres_output with &principal on PostgreSQL. ManagedOutputError distinguishes failed and cancelled runs, access errors and decoding failures. Redaction or truncation can affect decoding.

Enable managed-postgres for PostgreSQL or managed-postgres-tls to include rustls. Both stores support view.command(id, action) and view.answer(id, key, value) to bind the current revision and answer generation. Reuse the original command on retry. Supply alternate_keys in PostgreSQL RunView literals. Older JSON defaults to an empty list.

langchainrust::managed exports RunService and custom backend types such as WaitEvent. langchainrust::runtime exposes diagnostics and governance modules. invoke_session preserves model, decoding and verification errors. The first tool registered under a name supplies both declaration and execution. strict_tools rejects duplicates at build time. The executor and FanOutFanIn clamp concurrency between 1 and the Tokio semaphore limit.

Define the model and tools once with AgentApplication::build. Use json for typed output and with_verifier for bounded repairs. invoke, stream and invoke_session check candidates before publishing the final result. Intermediate stream output can be superseded. Private managed tasks recheck access before tool dispatch and after verification. A second verifier is rejected. Local repairs preserve a host-supplied effect ledger. Scope it to one logical run. with_context_bytes bounds application input and trajectory bytes. References are refreshed before planning. Model token limits are separate.

With managed-agent, call managed_task on an Arc-wrapped application and attach with_session or with_correction. Private sessions require managed_task_for, ApplicationScope and a host ScopeResolver. On SQLite, ManagedSession::process_and_project projects completed turns. Use with_archive for authorized consolidation and retry project_completed by run ID on delivery failure. With managed-postgres, process_and_project_postgres drains the owner's pending turns before claiming new work. Use project_postgres_pending for explicit recovery. Keep the source label unique per service. Changing archive policy requires a new definition version.

### Managed storage and collaboration

Use managed::open for SQLite or enable managed-postgres for PostgresService::open. Custom stores implement managed::backend::ManagedBackend and Attempt for BackendWorker. The host must check ownership, leases, revisions and evidence in the same transaction as publication. Negotiate optional capabilities at bind time.

**Recover a write**

Configure AgentExecutor::with_business_operation_field("refund", "refund_id") for a registered tool. Authorize this top-level string after approval, and use it as an idempotency key at the destination. Within one logical run the same ID and approved payload reuse a receipt. A changed payload conflicts. Use a run-scoped effect ledger or reliable operation store. Process-local receipts cannot survive a crash.

**Resolve an uncertain operation**

Read RunService::managed_view(id, Some(&owner)) or PostgresService::managed_view(&owner, id). The latter is also exposed by GET /v1/runs/{id}/control. Inspect View::recovery_action(), unresolved_operations and the latest 64 receipts. Use opaque operation keys. A trusted host may confirm an independently verified receipt while paused or cancelled. Unknown results must not be resent. Continue a verified hold against the latest revision. A terminal queue entry can represent failure. Check the run outcome.

A repeated cancellation reuses the committed result. Verify outstanding operations after the worker stops. PostgreSQL runs host policy checks outside its write transaction and rechecks ownership, replay and revision at admission.

**Change the goal**

Replaying a command requires its original ID and content. A revision can supersede unobserved edits. Older PostgreSQL receipts may lack historical supersession data. PlanWorker::affected can use ManagedPlan::affected_by_resources to select roots from trusted resource declarations. Unknown changes invalidate the plan conservatively. Completed unaffected work can be reused. Old in-flight writes still require reconciliation.

**Verify delivery**

Use CandidateVerifier::evidence_current for mutable evidence. Its default assumes immutable evidence. Enforce resource versions at the write destination. Identical consecutive candidates and diagnostics under the same verifier stop repairs. Include a stable evidence version in a safe diagnostic when the evidence changes. Typed or verified application streams suppress text drafts and publish Finished only on success. Replace executor memory auto-writes with invoke_session or ManagedSession for these contracts.

The session must have one writer. Use invoke_session or ManagedSession without executor memory auto-writes, even for text. Read-only layered recall remains supported. Pausing and resuming keeps correction history. Changed instructions invalidate stale advice and preserve spent attempts. Legacy checkpoints without a goal digest require an exact revision match.

**Upgrade a worker**

Managed definitions now include static tool schemas, descriptions, risk, reliability and business ID bindings. Drain affected preview jobs on the previous definition or explicitly migrate compatible waits before switching workers. Bump your definition ID for changes to prompts, model selection, tool implementations and authorization logic.

Changing an idempotency window changes the tool contract. Finish legacy local checkpoints without a business binding marker under their original configuration before switching. Ambiguous operation records require reconciliation. If cancellation of an obsolete branch loses its acknowledgement, plan-review allows a read-only check without sending a second cancellation.

**Measure a replay**

RegressionCase::evaluate_metered returns separate observations for both sides. Inspect plans, unmetered, pending and settled_micros. An incomplete planning total stays out of the aggregate token report. Price estimates and settlements for the same request must never be added together. A shared RunBudget is needed for a shared ceiling. Independently spawned workers and external evaluators must provide their own receipts.

A reservation stays attributed to its initiating measurement scope even when another task settles it. An outstanding reservation is pending at snapshot time. Check the ledger for later settlement. An unmetered JSON repair makes total usage incomplete. Retry a regression export if the journal advances during capture.

**Offline checks**

Run cargo run -p langchainrust --features managed-agent,experience --example refund_recovery from the workspace root. Substitute revised_project or experience_review for file reuse and paired evaluation. The examples use local fixtures. Run cargo run -p lc-runtime --features managed --example active_capacity -- 3 4 2 for active tasks, or managed_capacity -- 20 10 1 live for waiting rows. Compare only like workloads.

**Managed runs**

An explicit JSON null counts as an answer across a manual hold and restart. A goal revision invalidates early notifications already recorded for the previous goal. Retry a pause with its original command ID. A second pause with a new ID conflicts while the hold is active.

**Memory recovery**

Keep every citation in the same tenant and project as its note. After a source is revoked, review the remaining evidence and the revised text before reactivation. A completed archive batch accepts only the original payload. Older receipts without a digest still deduplicate by batch ID.

**Cost reconciliation**

A failed stream releases its concurrency slot immediately. Check pending usage before retrying. Shared budgets reject inconsistent reservation records. Claude Code can report a valid cost even on failure. An absent final receipt leaves usage pending. A command timeout stops the direct child process. Check external effects before retrying.

**Session recovery**

FileEventStore rejects empty session IDs. A confirmed turn receipt binds the input and answer, even after compaction. Replay the same payload after an interrupted delivery. Older receipts without retained messages can only deduplicate by ID. Retry legacy pending memory writes with the original input.

**Scheduled work**

Editing input or missed-run policy preserves the next occurrence when the start, period and calendar are unchanged. PostgreSQL rejects new inputs containing a NUL byte. A legacy schedule with this problem pauses without losing its due time. Correct the input before resuming.

**Interrupted work**

Goal changes and deadlines can interrupt sequential work and pending model responses. Verify uncertain writes and settle outstanding model reservations before retrying. A failed child cancellation does not prevent attempts for siblings. A claimed cancellation is reconciled by checking remote state.

When upgrading from 0.37, align explicit tenants, projects and users across the tool catalog, memory and experience. The application rejects conflicts before reading a session or calling a model. Streams report the error as the first item. Hosts must still authorize each session. Reliable tool recovery checks the current ToolPolicy and Rule of Two. Nested calls inherit the principal and governance. For legacy MCP peers, refresh existing bindings with with_legacy_wire(). A null error field preserves a successful result. Tool call IDs must be unique within a batch. Recovery preserves approval positions from the original plan. Legacy operation-only records lack those positions and use the existing fallback.

When tenant memory or experience is configured, open_managed and open_managed_versioned require an authenticated principal. Use submit_as and pass the owner when reading results. Private tasks recheck access after retrieval and around the experience start record.

BackendWorker checks the lease before restoring context and keeps renewing through the final reads for unresolved operations and evidence. Attempt::finish must check ownership and commit atomically.

Dropping a stream releases pending planning and model reads. Already dispatched tools can still finish. A failed memory load ends the stream without saving a turn.

RouterLLM checks capabilities and budget before charging the rate window. In strict routing, tool results require tool support. An empty tool list alone does not.

ManagedPlan runs parallel dependency waves in a trusted shared local directory. PlanWorker owns authorization, affected-root selection and external reconciliation. Connect children with start_for_plan and retire_for_plan. Resolve competing proposals by version with select_proposal. Confirm child completion before merging or retrying a branch. ManagedGraph::with_correction keeps graph interrupts separate from repair state.

### Tools, policy and budgets

Verified application retries and managed steps deduplicate state-changing or reliable local tools by tool name and final approved arguments. Declare state_changing on write tools and include distinct business operation IDs for intentional repeats. Provider-executed actions require provider-side idempotency. Catalog fingerprints cover risk and reliability declarations. Rebuild snapshots that fail validation. AgentBuilder::catalog pins the authorized step snapshot. strict_tools rejects duplicate names. Rebuild a step after a permission or catalog change. SkillReader loads instructions on demand. AgentExecutor::with_middleware enters in registration order and releases in reverse. ClaudeCodeTask::with_tool_governor submits final operations to a versioned host policy.

Register exact model keys with RouterLLM::with_model_as and set require_capabilities. Share RunBudget through with_run_budget on routers and ClaudeCodeTask. Use RunBudget::new for one process or RunBudget::open_shared(directory, limit_usd) for workers sharing a trusted local directory with reliable file locks and atomic replacement. Use a dedicated directory per budget scope outside writable tool workspaces. Reopen with the same limit. Interrupted reservations remain blocked until reconciled using provider evidence. Admission reserves the declared context window and output bound. All-zero usage reports leave the reservation pending. Inspect pending and reconcile unknown usage against provider receipts. Use try_pending and try_spent_usd to surface storage errors. Configure accurate prices and provider-enforced output limits.

### Regression and comparison

RegressionCase::capture requires authorized access and an explicit host redactor to select inputs and assertions. compare_recordings scores recorded answers locally. run_pair assigns distinct IDs to both sides even with a pinned run ID. evaluate accepts an explicit EvalRunner and Predictor. Supply isolated environments, credentials and permissions for any live evaluation.

### Runtime interfaces

Use GET /v1/runs to page through authorized task metadata. Filter by all, pending, active or finished. When next_cursor is present, pass its started_at_ms and run_id as after_started_at_ms and after_run_id. Filters reflect the current run state on each request.

Use GET /v1/runs/{id}/events/stream?snapshot=true for a startup snapshot and a reset if the provided event cursor is unavailable. Reconnect with Last-Event-ID. Set format=ag_ui for a projection of retained lifecycle events, state snapshots and custom tool, approval and control events. Submit control through the run control endpoint. A command is accepted when it is persisted and observed when the worker applies the corresponding version.

Use GET /v1/runs/{id}/diagnostics for a metadata-only timeline suitable for offline comparison. It includes event categories and times without recorded prompts, replies, tool payloads or artifact references. The run identifier is still included.

Managed task implementations can await Step::wait_until_invalidated to stop consuming an old generation when its control revision or lease becomes invalid. The signal does not undo external operations already issued. The worker still checks the revision when committing a result.

Use lc_runtime::managed::claude_code::ClaudeCodeTask with managed::open and a trusted Claude Code executable. A goal revision stops the old Claude process and starts a replacement generation with the latest requirements under the same framework run ID. The adapter disables CLI tools, MCP and session persistence. In a trusted workspace, use with_operation to grant named ClaudeOperation::Append or Replace edits to existing files and Command calls with a fixed executable and arguments. Claude selects names. The host runs each distinct operation once per run, including across revisions. An admitted command can finish before a revision takes effect. Unknown outcomes require reconciliation. Alternatively, ClaudeCodeTask::with_approval accepts an lc_agents::ApprovalHandler for model-selected files, text, executables and arguments. Inspect arguments.operation, workspace, run_id, tenant and revision. Modify replaces operation and requires fresh approval. Deny stops the plan. Commands inherit worker privileges. Use a trusted workspace and review exact arguments. A repeated proposal may request approval again, but the same normalized operation reuses its recorded result within the run. Each generation has a 120-second timeout and a USD 0.25 Claude Code budget. Previously generated tokens may still be billed.

Opt into bounded repairs with ClaudeCodeTask::with_correction(CorrectionLoop::new(version, max_repairs, verifier)?). The host implements managed::correction::Verifier with a repeatable check against the actual artifact. Return Verdict::Repair with a model-safe diagnostic (up to 8192 bytes), Verdict::Passed with the checked resource version and evidence reference, or Err for infrastructure failures. Run the worker until terminal status. A failed check schedules a durable continuation under the same run ID. Repairs share the operation ledger and still require approval. Revisions discard obsolete feedback without resetting the repair budget. Each check times out after 120 seconds. Each generation has its own cost limit.

The optional managed-agent feature supplies a typed Agent definition. Managed SQLite supports version binding and fixed-interval schedules. Local Docker isolation requires a trusted daemon and a preloaded immutable image.

Managed SQLite and optional PostgreSQL support one-shot, fixed-interval, and daily IANA time zone schedules. Use put_iana_daily_schedule on RunService or PostgresService for wall-clock time. PostgresService::process_one admits due occurrences transactionally before claiming work. A nonexistent time during the spring transition is skipped. A repeated time during the fall transition is admitted at its earlier instant only. The optional managed-postgres feature provides a separate authenticated managed::postgres::router for PostgreSQL-backed runs.

Docker workspaces support version-bound regular-file snapshots, restoration to a new workspace, and three-way merging into a separate workspace. Enable the artifacts feature and attach WorkspaceArtifactStore through RunService::with_workspace_artifacts to expose authorized downloads at GET /v1/runs/{id}/artifacts/{version}.

On the 2026-07-28 MCP Tasks wire, creation uses a flat task result and task-addressed requests carry the task ID in Mcp-Name. The optional official SDK test reopens a worker while its input is pending. See examples/managed_acp for an ACP v1 adapter for session creation, prompting, cancellation, and permission requests on a managed run.

Managed claims reclaim expired leases. recover_unfinished does not rebuild managed work from journal entries. Revising a goal releases the old timer or event wait while preserving the checkpoint and any manual hold. Unanswered prompts still require attention.

Serialized commands and waits are limited to 64 KiB and 1 MiB respectively. Combined state is capped at 2 MiB with 4 KiB reserved for transitions. Invalid waits require reconciliation if operations are pending. After restart, authorized callers can read committed assessments and wait timelines via evidence_report_as and trace_as. Final reports are immutable.

Initial A2A bindings must match an explicitly requested context. Late MCP responses cannot replace updated polling intervals or expiry times. After resource changes, use refresh_approval to request fresh approval. If a write invalidates prerequisites, rebuild dependencies and verify the original receipt before calling resolve. Cross-handle cancellation stops local waiting. Reconcile outstanding remote effects and charges separately.

The local managed queue serves the least recently scheduled tenant first and keeps FIFO order within each tenant. Each run accepts up to 128 unexpired unmatched callbacks, with a limit of 64 per source. Without a remote interval the managed MCP adapter backs off and staggers polls. A late wake checks current state once instead of replaying missed polls.

Stop older workers and back up the SQLite file before upgrading. Schema 2 keeps managed work in a separate queue. The first open migrates identified preview queues atomically. Never point a legacy service at a managed database. A preview MCP queue without a dispatch fingerprint cannot be resumed automatically. Verify outstanding operations at the original service before moving work.

Use one managed database and one durable binding directory per authorized MCP configuration. The HTTP adapter pins tenant, service, endpoint, wire mode, tool, arguments, bearer configuration and binding directory. Reopening with a different fingerprint fails before dispatch. Custom clients and stores must implement managed_identity. After with_http_client, set with_transport_identity to a nonsecret profile version and change it whenever authorization or routing changes. Reuse the same operation key across revisions. SSE replies complete on the matching frame. A2A ignores annotation changes when assigning evidence to goals. Revalidate old checkpoints without artifact_goals_v2.

A JSON null answer is delivered as Some(Value::Null). Step::recover accepts a verified scheduling-only journal suffix. Remote cancellation reconciliation runs independently of normal task claims. Keep the runtime alive until remote cancellation is verified or resume reconciliation after restart.

Respect Branch.budget in execute_wave. Route billable model calls through the branch ledger and report total branch tokens including those calls. A report cannot prevent costs already incurred in external code. Direct calls and imports must respect resource conflicts. After cancellation use resolve to record verified outcomes and terminal_receipts to inspect them. Reconciliation cannot resume work. Set baseline and min_samples for sparse model history and use token_margin to audit reservations.


Answer with the generation, key and version displayed with the original question. Send version as expected. Never refresh an old answer against a newer question. Continue only releases a manual hold. A replacement marks unseen edits superseded. Persisted owners require matching principals even after a default reopen. Delivery IDs are unique per tenant and source, including across runs in the same database. Read the generation from the active question or dispatch. Retries can skip numbers. A goal revision supersedes queued answers and invalidates stale signals. Use command with Action::Answer for managed questions. The legacy submit_input API rejects them. For several pending keys, read alternate_keys and use the latest view after each answer.

A terminal return with outstanding sends pauses for verification. Read verifying and unresolved_operations, reconcile the actual destination through a trusted channel, then call RunService::confirm_operation with the verified receipt for each operation and explicitly continue. The receipt cannot authorize a second send. Answering mcp-verify triggers only a trusted binding recheck. It cannot supply a remote identifier or prove success. Task identifiers in acknowledgements and cancellation results must match. Local cancellation and confirmed remote cancellation remain separate.

Use Step::record_model_cost and Step::record_ledger during continuations. WaitTimeline::measure_recorded distinguishes missing accounting from verified counts through ledger_checked. Check RunFinished versus RunFailed for the outcome. Queue completion alone means scheduling has ended. Step::adaptive_context binds restored data to the tenant and step without granting system priority.

Branch admission includes indirect reads. Rejected write artifacts require reconciliation. Historical receipts can be verified independently. If an input was invalidated, retain the pending receipt, rebuild the input and reverify the same digest. Skipped context reports scope, expiry or step mismatch with inaccessible source IDs redacted.

For an isolated prepublication smoke test, set CARGO_TARGET_DIR outside the repository and run python scripts/check-managed-consumer.py with Python 3.11.4+ and cached dependencies. This builds the host from local package archives and does not verify a public registry release.

Fixed MCP tasks reject append and revise before acceptance. On the built-in MCP server, register the tool and opt into asynchronous execution with TaskProvider::accepts_tool. With task capability enabled, start_tool_with_context receives trusted caller context, arguments and an idempotency key. Failed asynchronous creation never falls back to a second synchronous execution. Cancellation can precede remote ID binding. Workers reconcile it after binding and never blindly resend an uncertain cancellation. A2A artifact_origins retains provenance across goal changes. Resume pinned remote skills with get_pinned_skill.

Implement ManagedTask::recover_context with Step::recover to validate restored artifacts for invoke and stream. Return a window from completion_evidence to require fresh evidence before completion. These hooks are optional. RunService::wait_timeline reads durable wake milestones. Process-local metrics count committed continuations once. Hosts supply independent cost and operation records.

Use PlanExecuteAgent::run_adaptive to drive a bounded plan. Configure Model.rate_limit for per-run limits. Uncertain writes block conflicting writers until reconciliation. Changed inputs invalidate dependent results. Budget reservations cancelled before dispatch release their call slot.

Enable the managed feature on lc-runtime. Use managed::open with a dedicated local SQLite database per task type, implement ManagedTask::step and start RunService::spawn_worker. Return Next::Wait for a timer, trusted signal or human answer to free the worker. Another worker can take over after restart. No work runs while all workers are offline. Keep legacy manual queues and managed databases separate during migration.

GET /v1/runs/{id}/control shows revisions, pending conditions and recent receipts. POST to the same path using a unique id, expected revision and action. Supported actions are append, revise, answer, pause, continue and cancel. Acceptance and worker observation are distinct. Enable authenticated ownership for multi-tenant deployments. Protect ingress with authentication, rate limits and request size limits.

Step::invoke and Step::stream retain existing tool policy and check the control revision at dispatch. Reconcile older in-flight operations. Hosts enforce approvals and conditional resource writes. Use Step::reserve and confirm to track operations. On Unknown, query the destination or seek manual review. signed_hint verifies a source key supplied by the host and can only trigger a check, never grant approval.

managed_mcp::ManagedMcpTask adapts asynchronous MCP tools. Configure a trusted service and persistent binding store per tenant. Check remote capabilities, resource digests and versions when using A2A and remote skills. lc_agents::adaptive_run supports bounded replanning, context selection, constrained branches and cost reservations. Applications supply eligible models, prices and quality criteria.

Use lc_runtime::quality for recovery inputs, versioned evidence and wait metrics. With feedback, experience and regression enabled, langchainrust::learning captures corrections, screens candidates and records use. Hosts provide isolated replay, authorization and activation. Offline examples use simulated data and cannot establish real service availability, installability or performance.

MCP uses strict wire handling by default. Opt into HttpMcpTaskClient::with_legacy_wire() for older servers. Add poll_interval_ms and expires_at_ms to McpRemoteTask and McpTaskBinding struct literals. Use lc_a2a::client::delegation for A2A branches and RemoteSkillClient::with_resource_contract for scoped, digest-checked skill resources. The default limit is 16,384 nonterminal runs per database. Choose open_with_capacity to set a different limit on a new database. Store the database outside agent workspaces. Local cancellation is terminal. The worker submits remote cancellation once and records later read-only checks separately. A2A v1 delegation covers text and structured data. File delegation is unsupported.

```json
{"id":"edit-1","expected":0,"action":{"type":"append","text":"Notify me when the main package appears."}}
```

```sh
cargo run --manifest-path examples/managed_start/Cargo.toml
cargo run -p lc-runtime --features managed --example release_watch
cargo run --manifest-path examples/order_review/Cargo.toml
cargo run -p lc-runtime --features managed --example managed_capacity -- 1000 1 5
```

<a id="long-running-037"></a>

### 10.8 Long-running takeover, verifiable delivery & interaction (0.37.0)

0.37 lets a long-running agent be safely taken over after an interruption and
deliver a verifiable result. Modules are additive and opt-in unless noted:

- **Progress, control & handoff (F01)**: `lc-runtime` rebuilds progress from the
  journal + scheduler (`RunService::progress`, `progress_with_recovery`),
  supports `pause` / `resume` / `cancel`, and builds versioned `HandoffRecord`s
  (`FileHandoffStore`, `submit_handoff`). Cooperative pause persists a
  `pause_requested` intent before returning, so a restarted worker honors it.
  HTTP: `GET /v1/runs/{id}/progress|handoff`, `POST /v1/runs/{id}/pause|resume|cancel`.
- **Answer a pending question**. Read `open_question.request_id` from
  `GET /v1/runs/{id}/progress`. For `q-1`, send a `POST /v1/runs/{id}/input`
  request with `Content-Type: application/json` and the body
  `{"request_id":"q-1","value":"scope B"}`. HTTP `202` with
  `status: input_recorded` means the input was recorded. The run may still
  be active. Retry with the same ID and value even if another question has
  opened. Progress assigns `question-seq-<event sequence>` to unnumbered
  questions. Only the first such question in a run accepts an omitted ID.
- **MCP input retries**. MCP stores an answer digest when claiming the input.
  Active claims return `McpTaskError::InProgress`. A digest mismatch or a
  legacy answered record without a digest returns `McpTaskError::Conflict`.
  Add `input_digests: Default::default()` to `McpTaskBinding` literals.
  Older bindings load with an empty map.
- **Input, reports & trace (F05/F06/F13)**: `POST /v1/runs/{id}/input`,
  `GET|POST /v1/runs/{id}/report` (evidence reports, memory or file store) and
  `GET /v1/runs/{id}/trace|trace.txt|trace.html` (redacted read-only timeline;
  HTML has no scripts or credentials) and `POST /v1/runs/{id}/actions`, which
  dispatches answers, approvals and operation resolutions to configured stores.
  `TraceActionLog` rejects stale pages, duplicate submissions and unauthorized
  callers; UI and text channels return the same result and version. Trace
  versions are the next journal sequence, trace views load configured
  approval/operation/evidence stores, and action request ids are recorded in the
  journal for idempotency across service restarts.
  HTTP trace actions serialize per run and re-validate the fresh trace version
  inside the lock; when `with_trace_owner(owner)` is set, callers must present
  the owner identity via the header named by `with_trusted_actor_header` (a
  host proxy header; the default ignores client-supplied `x-run-actor`).
  File-backed approval/operation/MCP-task stores use OS advisory locks for
  cross-process CAS instead of age-based lock stealing.
- **Identity, ownership & cross-instance claims (decisions #1/#7)**: the facade alias `langchainrust::AuthPrincipal` re-exports `lc_core::Principal` (`langchainrust::Principal` remains the A2A legacy type when `a2a` is enabled). trusted
  authentication maps to `lc_core::Principal`; creating a run persists
  `RunOwnership`. `with_multi_tenant` enforces ownership (403/404) on every
  run/trace/report/input/control/event route; legacy ownerless runs stay
  available in single-tenant mode and need an explicit admin `migrate_run_owner`.
  `submit_as`/`*_as` APIs and trusted identity headers are provided. The default `MemoryClaimStore` protects a single service instance.
  For trace actions and inputs across processes, share the journal and configure
  `with_claim_store` with the same `FileClaimStore` directory on every instance.
  Use `with_shared_claims_required(true)` to reject a process-local store.
  External side effects still need remote idempotency or verification.
  `submit_input` and evidence report persistence apply `DurablePolicy`
  redaction; handoff prompts escape dynamic fields and keep the closing marker.
- **MCP Tasks (F02)**: `McpTaskCoordinator` persists bindings (tenant/service/
  run/step, optional `remote_task_id`, in-flight input/cancel claims); input is
  claimed atomically in the store before `tasks/update`, lost responses are
  reconciled by `tasks/get` before resend, and only previously attempted request
  ids are reconciled. `HttpMcpTaskClient` is a production JSON-RPC/HTTP adapter
  for the 2026-07-28 Tasks extension with legacy shape compatibility. `lc-mcp`
  maps authenticated claims to `Principal`, enforces tenant/owner isolation on
  task handlers and validates `tasks/update` params.
- **Remote operations (F03)**: persist intent and a stable operation id before
  sending; recover by handle or business id; persist `InFlight` before
  recovery resends and persist cancellation intent before calling the remote;
  resend only when the remote declares idempotency; keep unknown outcomes as
  `Unknown` / `NeedsReview`; ownership fencing rejects stale executors.
- **Dynamic approvals & credentials (F04)**: approvals bind tenant, subject,
  action, parameter digest, resource/policy versions and expiry; optional
  `run_id` associates an approval with a trace, consumed replays re-check the
  full binding and version, and file-backed approval/operation/task CAS stores
  take a cross-process lock around create/replace; execution policy intersects
  parent/child permissions; credentials are opaque references
  resolved on demand and never persisted or serialized. Hosts explicitly attach
  `GovernedExecutorConfig` / `RuntimeToolGovernor` to an `AgentExecutor`;
  `ApprovalHandler` still collects decisions while policy and dynamic approvals
  are checked before tool dispatch on invoke, stream, recovery and child agents;
  recovery without a policy/credential resolver pauses. Governance is
  **fail-closed**: unclassified tools are denied unless the host declares an
  explicit `ToolGovernanceRule` (General/FileSystem/Network/Script/SelfModify)
  or opts into `with_allow_unclassified(true)`; FileSystem rules recursively
  inspect nested/aliased path fields and deny when no path is found;
  `server_executed` tools require `with_allow_server_executed(true)` (local
  checks cannot undo provider-side effects); a configured `PrincipalResolver`
  returning `None` is fail-closed. `CredentialResolver` resolves provider
  secrets at HTTP send time for OpenAI chat/Responses/Assistant, Anthropic,
  OpenAI-compatible, DeepSeek, Mistral, Moonshot, Qwen, Zhipu, Azure, Gemini
  and Cohere (other providers are explicitly unsupported) and secrets never
  enter prompts, tool arguments or persisted records.
- **Upgrading from 0.36**. Add `context: None` to `RunRequest` literals or use
  `RunRequest::new(run_id, input)`. For A2A, replace tuple construction and
  `.0` access with `Principal::from_owner(owner)` and `.as_str()`. Add
  `.with_tenant_id(tenant)` for tenant identity. Exhaustive `SkillError`
  matches must handle `PermissionDenied` and `ResourcePath`.
- **A2A**. Update struct literals for `A2ATask.tenant_id` and `StoredTask.subscription_id`. Include `subscription_id` when constructing `TaskPushNotification::StatusUpdate` or `ArtifactUpdate`. Use `..` in patterns that ignore the subscription.
- **MCP**. Handle `TaskState::InputRequired` and inspect `TaskStatus.input_requests`. Update `SkillDescriptor`, `McpSkill` and `SkillBody` literals with `digest`, `permissions` and `resources`. The body also needs `description`.
- **Provider configuration**. Prefer constructors over struct literals. Check `credential_resolver`, `OpenAIConfig.fast_mode` and Anthropic token and cache settings. Code using `catch_unwind` must account for `ResponsesConfig` no longer implementing `UnwindSafe` or `RefUnwindSafe`.
- **0.37 migration notes**: `ClaimStore::complete/release` take a claim token
  and add `renew/prune_completed`; `McpTaskCoordinator::{refresh,submit_input,
  cancel,get}` take a `service` parameter; `EvidenceReportStore::{save_scoped,
  load_scoped}` fall back to legacy unscoped `save/load` only for the legacy
  empty scope and return `Unsupported` for any non-empty scope unless the store
  implements scoped methods; `FileEvidenceReportStore` scoped files use a
  `{scope, report}` envelope and a `SHA-256(scope)` file-name component while
  legacy raw report JSON stays readable (the temporary scoped format from
  `f5a11d4` was never released and needs no migration); `RemoteOperationStore::replace_if_owner` defaults to `Unsupported`
  (custom stores must implement it); `TaskProvider` keeps the
  legacy `get_task/cancel_task/update_task_input` signatures and adds
  context-aware `*_with_context` defaults so 0.36 providers keep compiling; a
  request carrying an authenticated principal/tenant requires the provider to
  declare `supports_tenant_context()` (and override the context variants),
  otherwise the server returns an explicit error instead of falling back to the
  legacy path — legacy single-tenant calls without a principal keep working.
  Public provider configs gained optional `credential_resolver`/explicit-limit
  fields — use `..Default::default()` or builders.
- **Evidence reports (F05)**: execution, tool and business checks are reported
  separately (`ExecutionState`, `CheckStatus`, `EvidenceConclusion`); tool
  errors, old versions, verifier exceptions and missing required checks are
  never summarized as verified. Serialized and HTTP reports are reclassified
  from evidence, `Unknown`/`Running` execution stays unverifiable, and optional
  failed checks do not override verified required checks.
- **A2A v1 (F07)**: `A2AProgressView` maps A2A status to the shared
  `lc_core::AgentProgressPhase` while preserving the raw `TASK_STATE_*` wire
  status; local runs (`TaskProgress::to_common_view`) and MCP tasks
  (`TaskStatus::progress_view`) use the same shared progress row. v1.0.1
  discovery, delegation, resubscribe and cross-tenant checks live in
  `cargo test -p lc-a2a --features axum --test v1_conformance`; the official
  `a2a-rs` SDK interop test was run with the 1.100.0 toolchain:
  `cargo +1.100.0-x86_64-pc-windows-gnu test -p lc-a2a --features official-sdk --test official_sdk_interop`.
  Completed tasks persist artifacts for `tasks/get`/resubscribe; authenticated
  identities map to `Principal` with tenant/owner isolation and admin owner
  migration; `negotiate_for_tenant`, sendSubscribe contextId echo and
  AuthRequired mapping are covered; A2A v1 `params.message` nested
  `messageId`/`taskId`/`contextId` fields are honored as fallbacks for
  idempotent retries, continuation and context routing.
- Conditional writes require `with_conditional_write`, dynamic approval and a trusted
  `with_binding_resolver`. The connector must atomically check the version
  field when writing. A missing precondition pauses dispatch.
- Remote skills must declare script permission. Only `bash scripts/*.sh` is
  accepted, with an approved
  bundle digest and a listed resource digest. The isolated environment must
  provide `/bin/bash`. It receives the verified text directly.
- The default `mcp_apps_host` demo tests stdio only. When launching
  `mcp_apps_host --server` separately, set `LC_MCP_APPS_SERVER_TOKEN`.
  The host can send `params._meta.sessionToken` or `params.sessionToken`
  (used by the demo client). Render the resource linked by `trace_text`
  in a sandboxed iframe and keep the token outside it.
- **Skills (F08)**: local full-bundle SHA-256 manifests (SKILL.md plus
  auxiliary files), strict permissions, re-verification on authorization and
  path/symlink confinement. Remote Skills over MCP implements draft
  `sep-2640-2026-07-28-beta`: `skills/list`, `skills/get`, controlled
  `resources/read`, source/version/digest/permissions and legacy text
  compatibility; scripts run only in isolated execution environments. Remote
  Skills live behind the opt-in `lc-tools` feature `remote-skills` (forwarded
  by the facade `mcp` feature); the default build does not pull the `lc-mcp`
  dependency stack. MCP `resources/list`/`resources/read` also receive the
  authenticated principal/tenant context so multi-tenant resource providers can
  enforce the same isolation as `skills/list|get`.
- **Replaceable execution environments (F09)**:
  `lc_tools::execution_env::{ExecutionEnvironment, LocalExecutionEnvironment,
  RemoteExecutionEnvironment, EnvironmentManager}` with session records stored
  outside the environment, idempotent release with pending-cleanup tracking,
  manifest/tool-state checks on reconnect/rebuild and migration blockers. Local
  handles must resolve under the environment root, command timeouts kill the
  child process, local requirements are checked at prepare, and SHA-256
  manifests record symlink targets without following them.
  The local backend is a plain subprocess and does not claim OS sandbox capabilities.
- **Layered memory & consolidation (F10)**:
  `lc_memory::{LayeredMemory, RunRecord, MemoryNote, KnowledgeEntry}` separates
  run records, notes, cited knowledge entries and budgeted injection;
  `consolidate` is idempotent and marks conflicts; revoking a source immediately
  blocks cached/injected content until re-verified; audit log and exact scope
  isolation prevent cross-tenant recall.
- **Reliability evaluation & model adaptation (F11)**:
  `lc_evaluation::aggregate_reliability` reports `pass@k` and `pass^k` over
  complete groups (missing/infra groups listed separately, end-to-end ratio
  alongside), and `ReliabilityRunner` executes `(task, group) × k` independent
  trials with a fresh isolated workspace per attempt for two or more configurations, recording
  per-trial trace reference, configuration fingerprint, resource limits,
  in-trial retries and infrastructure failures in `report.trials`.
  `lc_providers::select_role_model` resolves per-role options, errors on
  unsupported required options, records optional fallbacks and the billing
  basis. OpenAI Chat maps opt-in Fast mode to `service_tier=fast` on supported
  models. Full `OpenAIConfig` struct literals must include `fast_mode: false`
  to retain the default behavior. Other providers use the configured fallback
  or return an error for required Fast mode.
  `apply_to_openai_config` / `apply_to_anthropic_config` apply only the
  accepted options to provider configs.
  `SplitReliabilityRunner::run_with_partial` preserves the completed exploration
  report when the regression split fails (`SplitReliabilityError`). OpenAI
  prompt caching is reported as applied only when `RolePolicy::with_prompt_cache_key`
  provides a key (otherwise an explicit fallback or required-option error);
  Anthropic tracks `max_tokens_host_limit`/`max_tokens_explicit` (direct 500
  retained, default 4096 raisable, explicit direct 4096 via `with_max_tokens(4096)`).

- **Collaboration template (F12, feature `collaboration`)**: optional
  planner/executor/evaluator loop with atomic versioned file handoffs
  (`FileHandoffStore`), host-tightened plans, SHA-256 artifact digests,
  independent artifact evaluation,
  rework/budget/tool-policy stops, known-value budget checks despite unknown
  steps, and `compare_with_single` with consistent usage accounting for
  quality/time/cost. Tool-policy checks rely on `ExecutionOutcome.tool_calls` self-reporting; hosts must enforce policy at dispatch (the example demonstrates this boundary). Runnable
  example: `cargo run -p langchainrust --features collaboration --example collaboration_template`.

Keyless walkthrough (simulated results, no provider key):

```bash
# Long-running task: progress, input, pause/resume/cancel, report, handoff,
# restart, and target-change (old report/approval rejected for the new version)
cargo run -p lc-runtime --example long_running_task
# Data: journal/, reports/, handoffs/ under the printed temp directory (removed on exit).

# Read-only trace page + text entry + action form on 127.0.0.1:8098
cargo run -p lc-runtime --example mcp_apps_trace
# In a second terminal, paste the printed token. Browser users can visit http://127.0.0.1:8098/login
read -rs -p 'Session token: ' TOKEN
curl -fsS -H "x-session-token: $TOKEN" http://127.0.0.1:8098/trace.txt
unset TOKEN

# Protocol-level MCP Apps (stdio JSON-RPC host/server)
cargo run -p lc-runtime --example mcp_apps_host

# True two-process recovery (A exits waiting for input, B takes over)
cargo run -p lc-runtime --example long_task_dual_process

# Collaboration template: accepted run, forged-success rejection, single vs
# three-role comparison, budget/tool-policy stops
cargo run -p langchainrust --features collaboration --example collaboration_template
```

Optional real-model demo (separate metrics; skipped cleanly without a provider):

```bash
# Set OPENAI_API_KEY or ANTHROPIC_API_KEY; optional budget/prices:
# LC_DEMO_MAX_CALLS=1 LC_DEMO_MAX_TOKENS=2000 LC_DEMO_REQUEST_MAX_TOKENS=256 LC_DEMO_TIMEOUT_MS=30000
# plus optional LC_DEMO_INPUT_PRICE_PER_M / LC_DEMO_OUTPUT_PRICE_PER_M
cargo run -p lc-runtime --example long_task_real_model
# Calls are counted per attempted call; missing provider token usage fails the token-budget check explicitly.
```

Real-model demos are optional and reported separately: provide your own
provider client and budget, and treat the provider's billing basis as
authoritative. Mock example metrics must not be compared with real-model runs.

- **Known limits/scope**: F03 remote operations remain exposed through public
  APIs/host adapters rather than every AgentExecutor path; F04 requires the
  host to attach `GovernedExecutorConfig` explicitly (off by default for
  compatibility; unclassified tools are fail-closed) and provider credential
  resolution covers OpenAI/Responses/Assistant/Anthropic/OpenAI-compatible/DeepSeek/
  Mistral/Moonshot/Qwen/Zhipu/Azure/Gemini/Cohere;
  F02 external side effects still rely on remote idempotency/verification
  contracts; the F07 official SDK interop test runs only on the 1.100.0
  toolchain; F09 provides an HTTP remote environment adapter contract; F13 uses the MCP Apps
  postMessage bridge. The host supplies the sandbox and session metadata.

---

## Appendix

### 附录.1 v0.5.0 New Features ✨ v0.5.0

#### 附录.1.1 RouterLLM (Model Routing + Fallback)

`RouterLLM` itself implements `BaseChatModel`: a strategy picks the primary model from a heterogeneous pool, and on failure the router falls back through the registered slots in order. To callers it is an ordinary chat model — a drop-in replacement.

**Six routing strategies (the first five since v0.5.0; `LatencyWeighted` ✨ v0.22.4):**

| Strategy | Behavior | Use Case |
|----------|----------|----------|
| `Fallback` | Always try the registered primary first, then the next slot on failure | Production fault tolerance |
| `RoundRobin` | Rotate the starting index per call to spread traffic evenly | Load balancing, smoothing rate-limit pressure |
| `LeastLatency` | Pick the model with the lowest recent EMA latency (the exponential moving average is updated after every call) | Latency-sensitive, "always hit the fastest one" |
| `LatencyWeighted(beta)` ✨ | Weighted lottery over `(1/latency)^beta` for the primary slot; untried models optimistically share the best latency (preserving exploration traffic); the draw is deterministic SplitMix64 with no new dependency | Want low latency without "starving" new models |
| `LowestCost` | Pick the cheapest model | Cost optimization |
| `InputDirected(Arc<Fn(&str)->usize>)` | A closure over the input text picks the primary; the rest back it up in order | Route by query complexity / language |

```rust
use langchainrust::{RouterLLM, RoutingStrategy, BaseChatModel};

// 1. Fallback: primary + backups (convenience constructor)
let router = RouterLLM::with_fallbacks(gpt4, vec![claude, local_model]);
let result = router.chat(messages, None).await?;

// 2. Lowest-cost routing — prices can be supplied three ways:
//    a) with_cost: a single relative cost number, the simplest option
let router = RouterLLM::new(RoutingStrategy::LowestCost)
    .with_cost(cheap_model, 0.01)
    .with_cost(powerful_model, 0.03);
//    b) with_priced_model + ModelPrice: real USD per-1K input/output prices;
//       routing weight uses a 0.75/0.25 blended price, and the shared budget gate is fed
//    c) with_registry(ModelRegistry) + with_model_as(model, "provider/model-id"):
//       prices come from a JSON-fetchable catalog (ModelRegistry::fetch); unknown keys sort last

// 3. Input-directed routing (the closure returns the primary slot index)
let router = RouterLLM::new(RoutingStrategy::InputDirected(Arc::new(|input| {
    if input.contains("code") { 1 } else { 0 }
})))
.with_model(general_model)
.with_model(code_model);

// 4. Latency-weighted routing (beta=1.0: a 100ms model is ~10x more likely
//    to be drawn as primary than a 1000ms one)
let router = RouterLLM::new(RoutingStrategy::LatencyWeighted(1.0))
    .with_model(fast_model)
    .with_model(slow_but_smart_model);

// Works as a normal BaseChatModel — drop-in replacement
let result = router.chat(messages, None).await?;
let stream = router.stream_chat(messages, None).await?;
```

**Per-model rate limiting (`ModelRateLimit`, ✨ v0.22.4):** attach an admission gate to an individual slot — sliding-window RPS/RPM cap, concurrency cap, and a FIFO wait queue (`with_max_queue` rejects fast when full; `with_wait_timeout` yields to the next candidate model when the wait expires). For streaming calls the permit is held until the whole response body is consumed:

```rust
use langchainrust::ModelRateLimit;
let limit = ModelRateLimit::per_minute(600)
    .with_max_concurrent(20)
    .with_max_queue(32)
    .with_wait_timeout(Duration::from_secs(2));
let router = RouterLLM::new(RoutingStrategy::Fallback)
    .with_model_rate_limited(primary, limit)
    .with_model(backup);       // automatically cuts over to backup when the primary is saturated
```

**Shared budget gate (`RouterBudget`, ✨ v0.22.4):** multiple routers can share one USD/token budget. Each call pre-deducts an estimated cost; once the gate trips, **paid slots are skipped outright while free/unpriced slots can still serve as the backstop**, and the actual model-reported usage is reconciled after the call. An over-budget error propagates along the existing fallback chain (named `RouterBudgetExceeded` in the facade because `BudgetExceeded` is already taken by the agent executor):

```rust
use langchainrust::RouterBudget;
let budget = RouterBudget::with_cost_and_token_limits(5.0, 2_000_000); // $5 / 2M tokens
let router = RouterLLM::new(RoutingStrategy::LowestCost)
    .with_priced_model(paid, price)
    .with_model(free_local)
    .with_budget(budget.clone());
let _ = (budget.spent_usd(), budget.is_tripped(), budget.trips());  // observable readings
```

---

#### 附录.1.2 CorrectiveRAG

Standard RAG retrieves documents that may be irrelevant, yet the LLM still hallucinates a plausible answer. CorrectiveRAG adds three gates: grade documents -> rewrite query or supplement with web search -> hallucination check.

```rust
use langchainrust::agents::crag::CorrectiveRAGAgent;

let agent = CorrectiveRAGAgent::new(llm, retriever)
    .with_web_fallback(Box::new(web_tool))  // optional: web search fallback
    .with_hallucination_check(true)       // optional: hallucination detection (default: true)
    .with_grade_threshold(0.6)            // optional: relevance threshold (default: 0.6)
    .with_retrieve_k(4)                   // optional: number of docs to retrieve (default: 4)
    .with_grader_llm(grader_llm)          // optional: separate LLM for grading (avoids self-verification bias)
    .with_max_context_tokens(4000);       // optional: truncate low-scoring docs to fit token budget

let answer = agent.invoke("What is Rust ownership?").await?;
```

**Flow:** query -> retrieve -> grade -> [irrelevant? -> rewrite/web search -> re-retrieve] -> generate -> hallucination check -> output

**Builder methods:**

| Method | Default | Description |
|-------|---------|-------------|
| `with_web_fallback(tool)` | None | Web search tool (`Box<dyn BaseTool>`) for supplementing poor retrieval |
| `with_hallucination_check(bool)` | `true` | Enable/disable hallucination detection |
| `with_grade_threshold(f64)` | `0.6` | Average relevance score below this triggers corrective path (clamped to 0.0-1.0) |
| `with_retrieve_k(usize)` | `4` | Number of documents to retrieve |
| `with_grader_llm(llm)` | None | Separate LLM for hallucination checking; avoids self-verification bias where a model tends to endorse its own output |
| `with_max_context_tokens(usize)` | None | Truncate lowest-scoring documents to fit within this token budget |

---

#### 附录.1.3 AdaptiveRAG

A fixed "retrieve then generate" pipeline is a bad deal for two query classes: greetings and common-sense questions pay for a pointless vector search, while complex comparisons are not covered by a single top-k. AdaptiveRAG adds one LLM routing call at the entrance and bins each query into one of three tiers:

- **NoRetrieval**: the model answers from parametric knowledge and the retriever is never touched (`sources` is empty)
- **SingleSearch**: the regular path — one retrieval (4 docs by default) then generation
- **MultiQuery**: several rewritten queries (3 by default) are generated first, retrieved one by one, and merged before generation

```rust
use langchainrust::agents::adaptive_rag::{AdaptiveRAG, RagDecision};

// The struct is AdaptiveRAG (not AdaptiveRAGAgent); new(llm, retriever)
let agent = AdaptiveRAG::new(llm, retriever)
    .with_retrieve_k(4)          // docs per query, 4 by default
    .with_multi_query_count(3);  // rewritten queries in the MultiQuery tier, 3 by default

// Complex question -> LLM picks MultiQuery, generating multiple query angles
let result = agent.invoke("Compare tokio vs async-std scheduling").await?;
assert_eq!(result.decision, RagDecision::MultiQuery);
println!("{} (from {} sources)", result.answer, result.sources.len());

// Simple greeting -> LLM picks NoRetrieval, skipping retrieval entirely
let result = agent.invoke("Hello").await?;
assert!(result.sources.is_empty());
```

It returns `AdaptiveRAGResult { answer, decision, sources }`; a routing-parse failure is an explicit `AdaptiveRAGError::DecisionParse`, never a silent degradation into some tier. Like CRAG it offers `stream()`: a `PipelineStep` (the routing decision) event comes first and `FinalAnswer` last, so a UI can show "why nothing was retrieved this time / how many rounds ran".

---

#### 附录.1.4 GraphRAG (Knowledge Graph RAG)

Vector search misses relationships. GraphRAG extracts entities + relations → builds a graph → runs **hierarchical Leiden community detection** → summarizes each level → queries by community / neighborhood.

> v0.22.4 change (B10): the community algorithm was replaced from early label-propagation / "tier" approximations with **deterministic weighted-modularity Leiden** (fast-local node moves + refinement guaranteed + aggregation; node traversal order is shuffled with a seeded SplitMix64, so identical input always yields the same result), with recursive hierarchy — at a coarser level the internal edges of a community are folded into self-loops before redetection. The old `community_size_tiers` configuration was removed.

```rust
use langchainrust::{GraphRAG, GraphRAGConfig, GraphQueryMode, GraphGlobalLevel};

// Config is optional; the values shown are the new defaults
let config = GraphRAGConfig::default()
    .with_leiden_resolution(1.0)    // modularity resolution: higher → smaller communities
    .with_leiden_seed(42)           // deterministic traversal seed
    .with_max_community_levels(3);  // cap on recursive community levels
let graph_rag = GraphRAG::new(llm).with_config(config);

graph_rag.add_documents(&documents).await?;   // LLM entity/relation extraction into the graph only
graph_rag.build_communities().await?;         // must be called explicitly: hierarchical Leiden
                                              // + per-level LLM summaries

// Global: search the coarsest-level summaries (macro questions; every entity is
// covered by exactly one root community)
let result = graph_rag.query("overall tech stack architecture", GraphQueryMode::Global).await?;

// Local: neighborhood subgraph around relevant entities (specific questions)
let result = graph_rag.query("Alice's advisor's students", GraphQueryMode::Local).await?;

// Hybrid: community summaries + local neighborhood
let result = graph_rag.query("...", GraphQueryMode::Hybrid).await?;

// Level-aware: pick which level's summaries answer global/hybrid questions
let _ = graph_rag.query("...", GraphQueryMode::GlobalAt(GraphGlobalLevel::Level(0))).await?; // base Leiden partition
let _ = graph_rag.query("...", GraphQueryMode::GlobalAt(GraphGlobalLevel::All)).await?;      // all levels at once (more tokens)
let _ = graph_rag.query("...", GraphQueryMode::HybridAt(GraphGlobalLevel::Coarsest)).await?;
```

**Pipeline:** documents → LLM entity+relation extraction (per-document caps, same-name dedup) → graph build → `build_communities()`: hierarchical Leiden → L0 summarized from intra-entity edges, upper levels from child-community summaries plus cross-community relation ROLLUP → five query modes (`Global` / `Local` / `Hybrid` / `GlobalAt(level)` / `HybridAt(level)`, with level selector `Coarsest` (default) / `Level(n)` / `All`). No external graph library — the graph lives in-process; observability methods `entity_count` / `relation_count` / `community_count` / `community_summaries` are available.

---

#### 附录.1.5 Deep Research Agent

Multi-round deep research: decompose topic into sub-topics -> parallel search across multiple tools -> deduplicate -> synthesize -> discover gaps -> re-search -> cited report.

```rust
use langchainrust::agents::deep_research::DeepResearchAgent;

let agent = DeepResearchAgent::new(llm)
    .with_searcher(Box::new(DuckDuckGoSearchTool::new()))  // add search tools (at least one required)
    .with_max_rounds(3)           // max research rounds (default: 2)
    .with_max_subtopics(5)        // max sub-topics to decompose (default: 5)
    .with_max_source_tokens(8000);// optional: truncate source snippets to fit token budget

let report = agent.research("Compare Rust async runtimes: tokio vs async-std vs smol").await?;
println!("{}", report.markdown);           // full markdown report with inline citations
println!("Rounds: {}", report.rounds_completed);
for citation in &report.citations {
    println!("[{}] {} - {}", citation.index, citation.source, citation.snippet);
}
```

**Builder methods:**

| Method | Default | Description |
|-------|---------|-------------|
| `with_searcher(tool)` | None (required) | Add a search tool; multiple tools are queried in parallel |
| `with_max_rounds(n)` | `2` | Maximum search-synthesize iterations |
| `with_max_subtopics(n)` | `5` | Maximum sub-topics for decomposition |
| `with_max_source_tokens(n)` | None | Truncate source snippets to fit within this token budget |

**ResearchReport fields:** `markdown` (full report with inline `[1]` citations), `citations` (ordered list with `index`/`source`/`url`/`snippet`), `subtopics` (investigated sub-topics), `rounds_completed`.

---

#### 附录.1.6 MCP Protocol Primitives

The MCP spec defines 6 categories of primitives. In LangChainRust the client→server primitives with **implemented call logic** are: `initialize` (handshake), `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, `completion/complete`. Notifications (messages without an id) are no longer silently dropped either: `notifications/cancelled` (client requests cancelling a call), `notifications/progress` (progress), `notifications/roots/list_changed`, and `notifications/initialized` all have explicit dispatch — but as of v0.22.4 the handler bodies only log and reserve extension points; no real cancel/progress callbacks are wired yet. **The spec's streaming tool-result notification is not implemented** — do not assume tools support incremental output on that basis. All client→server primitives are **registration-based**: register a data source and they return real data; unregistered ones still return `method_not_found`. The server→host primitives `sampling/createMessage` / `elicitation/create` are initiated by `MCPServer` and need an injected callback.

| Primitive | Status | Description |
|-----------|--------|-------------|
| **Resources** | ✅ server wired | `with_resource_provider`; `resources/list` / `resources/read` |
| **Prompts** | ✅ server wired | `with_prompt_provider`; `prompts/list` / `prompts/get` |
| **Completion** | ✅ server wired | `with_completion_provider`; `completion/complete` |
| **Elicitation** | ✅ initiating method | server→host; `MCPServer::create_elicitation` needs an `ElicitationHandler` callback |
| **Roots** | ⏳ types defined | discover client root directories (client capability, not wired) |
| **Sampling** | ✅ initiating method + guard | server→host; `create_message` needs a `SamplingHandler`; `SamplingGuard` protection |

> Server-side sampling has its own `SamplingGuard` (depth / token budget / timeout triple protection), see the [MCP](#71-mcp) section. Client→server primitives still return `method_not_found` when no data source is registered; server→host primitives return an explicit error when no callback is injected. Real interaction (sampling / elicitation) depends on the host UI/model environment — wired by the user via callbacks (tests cover the initiating path with injected mocks).

---

#### 附录.1.7 Code Interpreter Sandbox

> **Security precondition (read first):** `SandboxTool` is **disabled by default** — without calling `.with_dangerously_allow(true)`, every execution request returns an error directly (the v0.20.0 hardening). The bundled `LocalSandbox` is nothing more than "subprocess + timeout" with **no OS-level isolation whatsoever**; the Python dangerous-import blocklist is explicitly called a *noise filter* in source comments (things like `__import__("o"+"s")` bypass it) and is **not a security boundary**. Untrusted code needs real isolation: use the **genuinely implemented `WasmSandbox` (0.27.0, see the next section)**, or a container / VM reached through your own `CodeSandbox` implementation. (The old `WasmSandbox` / `E2BSandbox` were only ever interfaces whose bodies always returned "not implemented"; the v0.20.0 review deleted them together with the `sandbox-wasm` / `sandbox-e2b` features — a backend that is promised but cannot deliver is worse than none. In 0.27.0 `WasmSandbox` returned as **real code**; `E2BSandbox` did not.)

```rust
use langchainrust::tools::sandbox::{LocalSandbox, CodeSandbox, SandboxTool, Language};

// Use the backend directly: run(code, language, timeout_ms) -> Result<RunResult, SandboxError>
let sandbox = LocalSandbox::new()
    .with_python_path("python3")   // optional; auto-detects python3 / python by default
    .with_node_path("node");       // optional; JavaScript backend, "node" by default

let result = sandbox.run("print(2 + 2)", Language::Python, 30_000).await?;
assert_eq!(result.stdout.trim(), "4");
// RunResult { stdout, stderr, exit_code, execution_time_ms }

// Wrap as a BaseTool for agent use — the execution switch must be opened explicitly
let tool = SandboxTool::new(LocalSandbox::new(), Language::Python)
    .with_timeout(30_000)                  // 30s default; timeout maps to ToolError::Timeout (in seconds)
    .with_dangerously_allow(true);         // without this line every tool call fails
```

Backend capability boundaries (v0.22.4):

- **Python**: `python -c` subprocess; a dangerous-import substring check (20 modules including os/subprocess/sys/socket/pickle; a hit is an error) runs first — restated: it can be bypassed and only stops casually-written dangerous code
- **JavaScript**: `node -e` subprocess with no additional checks
- **Rust**: the `Language::Rust` enum variant exists (full serialization/matching) but `LocalSandbox` returns `SandboxError::UnsupportedLanguage` directly — a compiled toolchain would be required, so it is deliberately unimplemented
- **WASM**: `Language::Wasm` is executed by `WasmSandbox` (next section); `LocalSandbox` returns `SandboxError::UnsupportedLanguage` for it too
- Custom backend: implement the `CodeSandbox` trait's `async fn run(&self, code: &str, language: Language, timeout_ms: u64) -> Result<RunResult, SandboxError>` and the same `SandboxTool<S>` accepts it

##### 附录.1.7.2 WASM backend (`sandbox-wasm` feature, 0.27.0 #201)

`WasmSandbox` runs WASI preview1 modules on the **wasmi** interpreter (a pure interpreter: no cranelift/JIT, offline, MSRV-light). The host side supplies its own set of WASI imports — `fd_write` (stdout/stderr), `fd_close`, `proc_exit`, `args_sizes_get`/`args_get`, `environ_sizes_get`/`environ_get`, `random_get`, `clock_time_get`/`clock_res_get` — and **nothing but buffered stdout/stderr crosses the host boundary**: no filesystem, no network, no processes. OS isolation holds by construction rather than by hoping a subprocess sandbox holds.

The execution budget is enforced with **wasm fuel** (`timeout_ms × 1000` instructions, at least 1000) instead of a racy wall-clock thread, and exhaustion maps **deterministically** to `SandboxError::Timeout`. Any language other than `Language::Wasm` yields `SandboxError::UnsupportedLanguage`.

```toml
lc-tools = { version = "0.37", features = ["sandbox-wasm"] }
# The `langchainrust` facade does not forward this feature yet, so enable it on lc-tools;
# cargo feature unification still lets you import the type from the facade:
# langchainrust::tools::sandbox::WasmSandbox
```

```rust
use langchainrust::tools::sandbox::{WasmSandbox, CodeSandbox, SandboxTool, Language};

// Input may be .wat text (WasmSandbox parses it with the `wat` crate) or compiled wasm bytes
let wat = r#"
    (module
        (import "wasi_snapshot_preview1" "fd_write"
            (func $fd_write (param i32 i32 i32 i32) (result i32)))
        (import "wasi_snapshot_preview1" "proc_exit" (func $proc_exit (param i32)))
        (memory 1)
        (data (i32.const 16) "Hello from WASM!\n")
        (export "memory" (memory 0))
        (func $_start
            (i32.store (i32.const 0) (i32.const 16))   ;; iovec.buf
            (i32.store (i32.const 4) (i32.const 17))   ;; iovec.len (incl. newline)
            (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 32))
            (drop)
            (call $proc_exit (i32.const 0)))
        (export "_start" (func $_start)))
"#;

let sandbox = WasmSandbox::new();
let result = sandbox.run(wat, Language::Wasm, 5_000).await?;
assert_eq!(result.stdout, "Hello from WASM!\n");
assert_eq!(result.exit_code, 0);

// It wraps into a BaseTool the same way (again gated behind with_dangerously_allow(true))
let tool = SandboxTool::new(WasmSandbox::new(), Language::Wasm)
    .with_timeout(5_000)
    .with_dangerously_allow(true);
```

Honest scope: **small, self-contained WASI modules** (WAT text or wasm bytes). It does **not** compile Rust / Python / JS source to wasm for you — that needs a whole toolchain; `WasmSandbox` takes an **already-compiled module**, and source languages go to the other backends via `Language::Python` and friends.

---

#### 附录.1.8 OpenAI Responses API

Connects to `/v1/responses` (default base URL `https://api.openai.com/v1`, default model `gpt-4o`); the built-in tools run **hosted on OpenAI's side** — within one request the model decides retrieval/execution itself, and the framework takes no part in the tool loop.

```rust
use langchainrust::language_models::openai::responses::{ResponsesModel, ResponsesConfig, BuiltinTool};

let config = ResponsesConfig::new("your-api-key")
    .with_model("gpt-4o")                              // gpt-4o is the default
    .with_temperature(0.2)
    .with_max_tokens(2000)
    .with_builtin_tool(BuiltinTool::WebSearch)
    .with_builtin_tool(BuiltinTool::CodeInterpreter);

let model = ResponsesModel::new(config);
// ResponsesModel::from_env()? also exists, reading OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL

let result = model.chat(messages, None).await?;
// result.content    = the final text after the server ran the tools (refusals render as [Refusal: ...])
// result.tool_calls = the server-side execution trace (web_search / file_search /
//                     code_interpreter / computer_use) — recorded only, no backfill needed from you
```

Boundaries and current state (v0.22.4 — know before using):

- **Only the two fieldless variants `WebSearch` / `CodeInterpreter` are externally constructible.** The fields of `FileSearch { vector_store_ids }` and `ComputerUse { display_width, display_height }` are not `pub`, so the variants cannot be constructed outside the crate (crate-internal tests use them) — until those fields are opened, the two variants are effectively decoration for framework users.
- Message differences from ordinary chat: tool messages are converted to `function_call_output` (`call_id` + output), and human messages support images (`input_image`, multimodal passthrough).
- Tools execute on OpenAI's servers; `tool_calls` is just the **execution trace** mapped out of output items. There is no local ReAct loop here — the framework neither runs code for you nor backfills results.
- `stream_chat` is supported: `response.output_text.delta` emits token by token, and the `response.completed` event carries real input/output token usage (`StreamChunk.token_usage`).

---

#### 附录.1.9 Anthropic Extended Thinking

Configure a thinking budget so Claude emits a thinking block before the answer. On the non-streaming path the thinking text is exposed via `LLMResult.thinking_content: Option<String>` (when there is a thinking block but no answer text yet, `content` stays an empty string — thinking content is never mixed into the answer). On the streaming path, thinking increments **do not enter the data stream** — `stream_chat` drops thinking tokens from its output; they are observable only through a callback handler's `on_llm_thinking(run, chunk)`.

```rust
use langchainrust::{AnthropicChat, AnthropicConfig};

let config = AnthropicConfig::new("your-api-key")
    // v0.22.4 aliases refreshed to 4.x: claude-opus-4-1 / claude-sonnet-4-5 / claude-haiku-4-5
    // (plus two legacy 3.5 aliases); the env default still points at claude-3-5-sonnet-20241022
    .with_model("claude-sonnet-4-5")
    // Anthropic hard rule: max_tokens must exceed the thinking budget (the budget counts
    // toward the output cap)
    .with_max_tokens(12_000);
let model = AnthropicChat::new(config)
    .with_thinking(10_000); // budget in tokens; the API requires >= 1024

let result = model.chat(messages, None).await?;
println!("Thinking: {:?}", result.thinking_content); // Some("...")
println!("Answer: {}", result.content);
```

Usage boundaries (v0.22.4):

- The framework does **not** validate budget legality: a budget below 1024, or forgetting to raise `max_tokens` above the budget, fails with an error from the Anthropic API rather than at compile time.
- With thinking on, sampling parameters such as temperature are constrained Anthropic-side (thinking mode permits only a few fixed values).
- The thinking block's `signature` and `redacted_thinking` are not handled: thinking blocks from a previous turn are not sent back in multi-turn tool calls, so long agentic chains need their own evaluation.
- The other switch lives on the config: `AnthropicConfig::with_thinking(ThinkingConfig::enabled(n))`, equivalent to the model-level shortcut; `with_prompt_caching(true)` additionally passes `cache_control` breakpoints through (v0.22.4).

---

#### 附录.1.10 Streaming Structured Output

`PartialJsonParser` incrementally parses streaming JSON into partial structs — a deserialization is attempted on every incoming batch of tokens, so a UI can render field by field instead of waiting for the full answer. This is the generic blanket path (every `BaseChatModel` gets it automatically); underneath it uses "schema system prompt + chunk-wise parsing", which is a different mechanism from the provider-native strict-tool structured output — see the [with_structured_output](#22-with_structured_output--v041) chapter for the comparison.

```rust
use langchainrust::core::structured_output::StreamingStructuredOutputExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

// Full bounds on T: DeserializeOwned + Serialize + Clone + PartialEq + Unpin + Send + Sync
// (PartialEq drives adjacent dedupe; Serialize is a hard bound — without it the code does not compile)
#[derive(JsonSchema, Serialize, Deserialize, Clone, PartialEq, Default)]
struct UserInfo {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    age: Option<u32>,
    #[serde(default)]
    email: Option<String>,
}

let schema = serde_json::to_value(schemars::schema_for!(UserInfo)).unwrap();
// Arguments are (schema, prompt): internally it assembles two messages —
// system (schema instructions) + human (prompt)
let stream = model.stream_structured_output::<UserInfo>(schema, "Tell me about Alice, age 30").await?;
pin_mut!(stream);
while let Some(result) = stream.next().await {
    let partial = result?;
    if let Some(name) = &partial.name {
        println!("Got name: {}", name); // available before all fields arrive
    }
}
```

Behavior details: fields must be "deserializable by default" (`Option` or `#[serde(default)]`), otherwise mid-stream half-JSON fails deserialization, that partial result is skipped, and only one value is produced once the JSON is complete; the handler de-duplicates adjacent identical results via `last_value`, never re-emitting an unchanged struct.

---

#### 附录.1.11 Batch API

`BatchClient` hides the two vendors' batch channels behind one interface: **OpenAI** (JSONL upload + `/v1/batches`) and **Anthropic** (`/v1/messages/batches`, an inline request array). Batch channels cost roughly half the real-time price, but results arrive with minutes-to-24-hours latency — they only fit non-urgent workloads such as offline evaluation, translation, and corpus generation.

```rust
// Path note: in the facade this lives under core::batch (the types are also re-exported at the crate root)
use langchainrust::core::batch::{BatchClient, BatchProvider, BatchRequest};

let client = BatchClient::new(BatchProvider::OpenAI, "your-api-key");
// BatchProvider::Anthropic uses the same API

let requests = vec![
    BatchRequest {
        custom_id: "req-1".to_string(),   // your correlation id, returned unchanged
        model: "gpt-4o".to_string(),
        messages: vec![Message::human("Translate: Hello")],
        temperature: None,
        max_tokens: None,
    },
    BatchRequest {
        custom_id: "req-2".to_string(),
        model: "gpt-4o".to_string(),
        messages: vec![Message::human("Translate: World")],
        temperature: None,
        max_tokens: None,
    },
];

// All-in-one: submit → poll every 5s → wait at most 300s, returning BatchError::Timeout on expiry
let results = client.submit_and_wait(requests, 5_000, 300_000).await?;
for result in results {
    // One entry failing does not affect the others: each carries Result<LLMResult, BatchError>
    match result.result {
        Ok(llm) => println!("{}: {}", result.custom_id, llm.content),
        Err(e)  => eprintln!("{} failed: {e}", result.custom_id),
    }
}
```

You can also drive the lifecycle separately: `submit() -> BatchId`, `poll(&id) -> BatchStatus` (`InProgress` / `Completed` / `Failed` / `Expired` / `Cancelled`), `results(&id)`, `cancel(&id)` — convenient for persisting the batch id and resuming polling from another process.

---

#### 附录.1.12 Tracing (Distributed Tracing)

`Tracer` + `SpanGuard` (RAII) for manual instrumentation: when a guard drops, the span is settled (duration and parent-child relation written back to the backend automatically); calling `.end()` early also works. Three backends exist: `InMemoryTracingBackend` (for test assertions; `spans()` / `trace_tree()`), `ConsoleTracingBackend` (prints), and `OtelTracingBackend` (forwards to the OpenTelemetry global tracer — behind the `opentelemetry` feature; you wire the exporter yourself, then construct via `OtelTracingBackend::from_global("service-name")`).

```rust
use langchainrust::callbacks::tracing::{
    Tracer, ConsoleTracingBackend, SpanKind, SpanTokenUsage,
};
use std::sync::Arc;

// SpanKind has exactly these 5 + 1 variants:
// Llm / Chain / Tool / Retriever / Agent / Custom(String)
// — there is no generic "Internal" variant.
let tracer = Tracer::new(Arc::new(ConsoleTracingBackend));
let span = tracer.start("agent_run", SpanKind::Agent);
{
    // Parent-child linkage is maintained by a task-local span stack;
    // when no span is active on the stack, start_child() degrades to a root span.
    let _retrieve = tracer.start_child("retrieve", SpanKind::Retriever);
    let docs = retriever.retrieve(&query).await?;
} // _retrieve drops -> child span records its end time automatically
{
    let mut generate = tracer.start_child("generate", SpanKind::Llm);
    let answer = llm.chat(messages, None).await?;
    // Attach attributes before the span ends: tokens / cost / GenAI semantic convention / metadata
    let _ = generate
        .with_tokens(SpanTokenUsage { prompt_tokens: 120, completion_tokens: 80, total_tokens: 200 })
        .with_cost(0.0021)
        .with_gen_ai_request_model("gpt-4o");
}
span.end(); // even without an explicit end(), drop settles the span
```

- Inside a concurrent task (`tokio::spawn`), call `init_task_span_stack().await` **before** `start_child` — the span stack is task-local and is not inherited across tasks. To link explicitly instead, pass the parent id with `start_child_with_parent(name, kind, parent_id)`.
- Span attributes: `with_tokens(SpanTokenUsage { .. })` / `with_cost(f64)` / `with_gen_ai_request_model(..)` / `with_gen_ai_response_model(..)` / `with_metadata(key, serde_json::Value)`; on the failure path call `set_error(msg)` (`&mut self`) so the backend records the error marker.
- This is a **manual** instrumentation API parallel to the callback system (`on_llm_start` and friends) — use it to add spans for non-model phases such as retrievers and business steps.

---

<a id="v050-new-features"></a>
#### 附录.1.13 v0.5.0 Quality Hardening (176 Fixes)

After implementing 12 new features, a two-pass full-codebase review of 223 files found and fixed 176 issues (23 CRITICAL / 63 HIGH / 75 MEDIUM / 15 LOW).

**Key fixes:**

- **Security**: PythonREPL dangerous import check, HTTPTool/URLFetchTool SSRF protection (private IP + DNS rebinding), SQLTool injection prevention, Gemini API key moved to header
- **Multi-turn Function Calling**: Anthropic/Gemini/Ollama tool message mapping errors causing multi-turn FC to break — all corrected
- **Streaming**: Ollama/Anthropic/Gemini SSE cross-chunk token loss fixed; `Runnable::stream()` changed from fake streaming to real streaming (per-token emission)
- **Concurrency**: `std::sync::Mutex` in async contexts replaced with `tokio::sync::Mutex`; MCP Transport request-level mutex; HandoffManager lock merging
- **Panic fixes**: `choices[0]` out-of-bounds → `.first().ok_or()`; `from_env()` returns `Result`; Regex → LazyLock; Mutex poison → `into_inner()` recovery
- **Data correctness**: UTF-8 char-boundary slicing; RRF document ID uses content hash; error propagation replaces silent swallowing

**Verification:** 826 unit tests passing · clippy zero warnings · cargo fmt clean

---


### 附录.2 v0.5.2 Fixes ✨ v0.5.2

v0.5.2 is a stability and correctness release with critical bug fixes for several v0.5.0 features.

#### 附录.2.1 GraphRAG Community Summary Fix

Community summaries were concatenating raw entity IDs (`e_xxx`) instead of entity names, producing meaningless summaries that degraded Global/Hybrid query quality. Fixed by looking up entity names via `store.get_entity()`.

#### 附录.2.2 Deep Research Report Format Fix

The synthesizer asked the LLM to output a full markdown report as a JSON string field, causing frequent `serde_json` parse failures due to unescaped `\n`, `"`, `\` in markdown. Replaced with a delimiter-based format:

```
<<<REPORT>>>
...markdown report...
<<<END_REPORT>>>
<<<GAPS>>>
[...gap descriptions...]
<<<END_GAPS>>>
```

The report portion is now raw text with no escaping needed. The old JSON format is kept as a fallback for backward compatibility.

#### 附录.2.3 DocumentStore Async Panic Fix

`InMemoryDocumentStore` and `InMemoryChunkedDocumentStore` used `tokio::sync::RwLock` with `blocking_read()`/`blocking_write()`, which panics inside async contexts with "Cannot block the current thread from within a runtime". Switched to `std::sync::RwLock` which works in both sync and async contexts.

#### 附录.2.4 CRAG Grading Improvements

**Threshold fix**: Default `grade_threshold` changed from `0.5` to `0.6`. The old threshold sat in the zone where LLM grading is least stable, and the ambiguous parse default (`0.5`) was exactly equal to the threshold — making correction triggering nearly random. Now the ambiguous default is `0.4`, well below the `0.6` threshold.

**Hallucination detection bias fix**: Added `with_grader_llm()` builder to inject a separate LLM for hallucination detection, preventing the model from endorsing its own output:

```rust
use langchainrust::agents::crag::CorrectiveRAGAgent;

let agent = CorrectiveRAGAgent::new(llm.clone(), retriever)
    .with_grader_llm(claude_llm)  // Use a different LLM for grading
    .with_grade_threshold(0.6);    // New default: 0.6 (was 0.5)
```

Additional improvements:
- `GradeResult` now has an `is_ambiguous` field indicating whether the score came from fuzzy parsing
- Hallucination detection prompt now includes adversarial framing ("Be skeptical")
- Hallucination check LLM failure degrades gracefully (returns `grounded: false`) instead of aborting

<a id="v052-fixes"></a>
#### 附录.2.5 Other v0.5.2 Changes

- **Feature gate declarations**: `sandbox-e2b` and `sandbox-wasm` features were referenced in code but not declared in `Cargo.toml` `[features]` — they were declared at the time, **but these two backends were only interface stubs whose bodies always returned "not implemented"; both backends and their features were removed wholesale in v0.20.0** (see [Code Interpreter Sandbox](#附录17-code-interpreter-sandbox) above). **0.27.0 update**: the `sandbox-wasm` feature and `WasmSandbox` returned as **real code** (wasmi interpreter + its own WASI preview1 host + fuel-metered timeouts); `sandbox-e2b` did not come back.
- **Clippy zero warnings**: All clippy warnings resolved

---


### 附录.3 More Resources

| Resource | Content |
|----------|---------|
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Contribution guide |
| [API Docs](https://docs.rs/langchainrust) | Rust API reference |

