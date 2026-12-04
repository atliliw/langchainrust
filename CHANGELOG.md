# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.33.0]

This release includes the 0.32 development work after the `v0.31.0` tag,
alongside the 0.33 capability, deployment, decision-recording, and evaluation
changes. See the [upgrade guide](https://github.com/atliliw/langchainrust/blob/v0.33.0/book/src/migration/v0.32-to-v0.33.md) for
source compatibility and operational limits.

### Changed

- **Migration:** Rust `ModelCapabilities` and provider configuration struct
  literals need the new fields or a default spread; construct `RunContext`
  using `RunContext::new` and builders. With `hallucination-spans`, account for
  the optional `CRAGResult.confidence` field. Public error enums are
  non-exhaustive; custom `EventStore` implementations should provide shared
  session-wide locking for cross-branch deletion and concurrent turns.
- **Storage and session behavior:** document-store scan cursors are opaque and
  versioned; invalid or ambiguous legacy cursors require restarting the scan.
  Late chunking exposes cleanup status and accepts explicit previous chunk ids
  for stores that cannot enumerate. The generic vector-store upsert fallback
  is not transactional. The deprecated `SessionManager::clear` rejects a
  manager-level shared memory; use per-session memory or clear it explicitly.
- **CLI package:** the package providing the `lc` executable is now named
  `langchainrust-cli` (previously `lc-cli`).
- USD-budgeted agents now require a shared cost tracker and a configured price
  before model calls. Check pricing for custom model aliases and configure an
  explicit zero price for free models. Unpriced usage is identified in cost
  reports when no USD budget is enabled. Spending is measured after each call;
  a single call can exceed its remaining budget.

### Added

- **Decision ledger (`lc-core`, `lc-agents`, `lc-observability`)**:
  `DecisionEvent` / `DecisionKind` / `RunLedger` record orchestration decisions
  (route, handoff, select/speak, stage, finish, error, interrupt) under a run id.
  `RunContext` gains `run_id`, `parent_step_id`, and an opt-in `ledger`;
  Supervisor, Swarm, GroupChat, HandoffManager, Subagent, FanOut/Sequential,
  Plan-Execute, Reflexion, ReWOO, SelfDiscover, DeepResearch, ToT, LATS,
  AdaptiveRAG, and CorrectiveRAG record summary decisions automatically when one
  is attached; LangGraph nodes record through
  `CompiledGraph::with_decision_ledger`. Nothing is built or hashed when no
  ledger is present. `MemoryLedger` ships in `lc-shared`; `JsonLinesLedger`,
  `SqliteLedger` (`ledger-sqlite`), and `PostgresLedger` (`ledger-postgres`)
  implement the same contract, with `(run_id, seq)` idempotency. AdaptiveRAG
  and CorrectiveRAG internal stages are not recorded. `DecisionPolicy` controls
  whether payloads explicitly attached to custom events are preserved; built-in
  events record hashes only. `lc ledger show|explain
  <run_id>` prints the raw chain or a plain-language summary.
- **Capability negotiation (`lc-core`, `lc-providers`)**: `ModelCapabilities`
  gains `streaming` / `structured_output` / `prompt_cache` / `logprobs`;
  `ModelRegistry::check` resolves exact entries, then provider defaults, and
  reports unknown models as undeclared. `resolve_capabilities` applies an
  explicit `CapabilityPolicy` (fail-fast by default; tools → JSON, structured →
  prompt+parse, streaming → non-streaming, vision → drop images).
  `CapabilityDecision` / `CapabilityAction` / `CapabilityEvent` expose what was
  decided, and `CapabilityObserver` receives one event per checked request.
- **Provider request enforcement**: `OpenAIConfig`, `OpenAICompatibleConfig`,
  `AnthropicConfig`, `GeminiConfig`, `OllamaConfig`, `CohereConfig`,
  `AzureOpenAIConfig`, `BedrockConfig`, and the DeepSeek / Moonshot / Qwen /
  Zhipu / Mistral configs accept `capabilities`, `capability_policy`,
  `capability_enforcement` (`WhenDeclared` / `Off` / `Strict`) and a
  `CapabilityObserver`. Every request path negotiates before any HTTP call,
  strips unsupported image/audio parts, gates provider-native tool/schema
  fields, and returns one chunk when streaming degrades.
- **Provider capability matrix**: `lc-providers::capability_matrix_markdown()`
  renders the full provider defaults table (also printed by the
  `capability_matrix` example).
- **JSON tool mode (`lc-agents`)**: `ToolCallingMode::Json` embeds tool schemas
  in the prompt and parses `{"tool":...}` / `{"final":...}`, with one repair
  round and buffered streaming, for models without native tool calling.
  `FunctionCallingAgent` selects it automatically when the provider declares
  tools unsupported and uses `ToolsFallback::JsonMode`; an explicit
  `with_tool_mode(...)` still wins.
- **Structured-output repair (`lc-providers`)**: a non-JSON reply is replayed
  once with the schema re-injected before failing.
- **RAG answer confidence (`lc-rag`, `lc-agents`, `lc-evaluation`)**: the
  `hallucination-spans` feature adds
  `RAGPipeline::query_with_confidence` and
  `CRAGResult.confidence`, flagging low-confidence spans from the answer's own
  token logprobs without a second scoring call. Optional because
  `llm-token-visualizer` requires Rust 1.88 (workspace MSRV is 1.85).

### Fixed

- Memory, vector-store and session updates preserve newer values and guard
  retry, cancellation, replacement and per-session concurrency paths. Chunked
  stores reject conflicting document and generated chunk ids in sequential
  writes; concurrent writers still require coordination.
- Recursive and ensemble retrieval distinguish explicit document ids from
  content-derived keys, enforce the requested result limit, and avoid counting
  a duplicate document twice from the same ensemble member.
- `HallucinationSpanEvaluator` now errors when every token logprob is unknown,
  instead of reporting a false pass.
- `lc-runtime` session history trims whole turns (an odd message cap can no
  longer leave an assistant-first history), and `MemorySessionStore` gains a
  `max_sessions` cap with oldest-first eviction.
- `lc-runtime` rejects unsupported OpenAI fields (`tools`, `tool_choice`,
  `temperature`, …) with a 400 instead of silently dropping them, and streaming
  responses preserve the model's `finish_reason`.
- Anthropic structured output gets the same one-round JSON repair as OpenAI.

### Additional capabilities

- **ReflexionAgent (`lc-agents`)**: act → evaluate → self-reflect → retry loop.
  Keeps every attempt (answer, verdict, score, feedback, reflection) and feeds
  accumulated reflections into later attempts. `ReflexionConfig::new(n)` bounds
  the loop; `Orchestrator` returns the final answer.
- **`agent_reflexion` example**: runnable offline with mock actor/evaluator/reflector.
- **`TreeOfThoughts` (`lc-agents`)**: breadth-first thought search. A generator
  proposes `breadth` candidates per expansion, an evaluator scores them, and only
  the `beam_width` best states are expanded at each depth (`max_nodes` caps the
  tree). `TotResult` returns the best leaf, its root-to-leaf path, and every
  explored state. `TotConfig` / `ThoughtState` / `TotResult`; JSON and
  `<<<THOUGHT>>>` parsing (`parse_thoughts`, `parse_tot_score`).
- **`Swarm` (`lc-agents`)**: decentralized handoff. Each `SwarmAgent` answers or
  hands control to an allowed peer via `{"handoff":"...","context":{...}}`
  (delimiter fallback), with context variables carried across hops.
  Construction validates duplicate names, the entry agent, and every target;
  `max_handoffs` bounds loops, and failures keep the agent name and round.
- **`SelfDiscoverAgent` (`lc-agents`)**: a composer adapts reasoning modules into
  task-specific `DiscoveredStructure`s, then a solver executes the first one.
  `SelfDiscoverConfig` caps structures; unparseable composer output is an error.
- **`ReWooAgent` (`lc-agents`)**: planner emits a `ReWooPlan` of `ReWooStep`s once,
  the executor runs independent steps in parallel with `#E1` substitution through
  the `ReWooToolExecutor` trait, and a solver sees every observation once.
  Plans reject empty/duplicate/unknown/cyclic dependencies; `ReWooConfig`
  bounds per-step retries.
- **`LatsAgent` (`lc-agents`)**: MCTS over actions (select by UCT / expand /
  simulate / backpropagate) against a `LatsEnvironment` whose state is a pure
  function of the action path. Returns the best terminal-success path, or the
  highest-average node when nothing succeeded. `LatsConfig` bounds iterations,
  depth, children, and exploration; action parsing accepts JSON and
  `<<<ACTION>>>` delimiters.
- **`RaptorIndex` / `RaptorRetriever` (`lc-rag`)**: RAPTOR recursive summary tree.
  Leaves are clustered by token-set Jaccard (`cluster_size`) and summarized level
  by level through `RaptorSummarizer` (`levels`, failures propagate). Retrieval
  supports `RaptorSearchMode::Collapsed` (leaves + summaries scored together) and
  `TreeTraversal { beam }` (descend best summaries, return matched leaves plus
  ancestor summaries). Scoring reuses crate BM25 — no embeddings or network.
  Results carry `raptor_level` / `raptor_summary` / `raptor_node_id` metadata.
- **Contextual Retrieval example + recall assertion (`lc-rag`)**: an offline mock
  model demonstrates that the index-time context prefix moves an ambiguous chunk
  from a retrieval miss to the top hit; the same comparison is a unit test.
- **Preset agent graphs (`lc-langgraph`)**: `create_react_agent`,
  `create_supervisor`, and `create_swarm` assemble ordinary `StateGraph`s (tool
  loop, named-worker routing, peer handoff) behind `ReactDecider` / `ReactTool`,
  `SupervisorDecider` / `SupervisorWorker`, and `SwarmPresetAgent` traits.
  ReAct feeds tool errors back as observations; unknown routes and reserved names
  are rejected; iteration / round / handoff budgets bound each preset.
- **Streaming modes (`lc-langgraph`)**: `stream_with_modes` / `stream_mode`
  expose `StreamMode::{Values, Updates, Messages, Custom}` with `ModeStreamEvent`.
  Node writers queued at completion are drained, so message/custom events are not
  lost to the `select!` race.
- **`Send` map-reduce (`lc-langgraph`)**: `Send` + `SendRouter` fan out a
  runtime-decided branch count, merge per-branch JSON input patches onto the
  state, honor `with_max_concurrency`, and reduce in send declaration order.
  `declared_targets` lets validation see dynamic targets.
- **Extended loaders (`lc-rag`)**: `XlsxLoader` (shared/inline strings, one doc
  per row), `PptxLoader` (paragraph-aware, one doc per slide), `EpubLoader`
  (container → OPF spine order, HTML stripped), `EmailLoader` (EML/MBOX,
  quoted-printable/base64, multipart preferring text/plain), `SqlDumpLoader`
  (comment-aware statement splitting, keyword filter), `GitRepoLoader`
  (working-tree walk with skip dirs and file caps). No new default dependencies.
- **Connectors (`lc-rag`)**: `S3ObjectLoader` (public/presigned URL),
  `GcsObjectLoader` (optional bearer token), `NotionLoader`,
  `ConfluenceLoader`; pure `parse_notion_blocks` / `parse_confluence_content`
  parsers; all HTTP routed through `lc_core::ssrf` (new
  `guarded_get_with_headers` preserves checks while allowing auth headers).
- **Visualization (`lc-langgraph`)**: `GraphFormat::Graphviz` +
  `visualize_graphviz`, Mermaid IDs sanitized, conditional router/route labels,
  dashed default edges, and subgraph clusters via `GraphNode::subgraph_nodes`.
- **Graph-as-Tool (`lc-agents`)**: `GraphTool` implements `BaseTool` over any
  `CompiledGraph`, with `for_agent_state` convenience and JSON→state/state→text
  mappers.
- **HITL/time travel (`lc-langgraph`)**: `interrupt(payload)` helper and unified
  `Command::{resume, with_checkpoint, fork, with_state}` +
  `CompiledGraph::invoke_command` (exactly one action per command).
- **Providers (D1)**: `TogetherChat`, `FireworksChat`, `HuggingFaceChat` (router),
  `LlamaCppChat` (keyless local), and `VertexChat` (OAuth access token,
  project/location base URL) as presets over the shared
  `OpenAICompatibleChat` transport, with env loaders and offline cassette tests.
- **Browser automation (D2)**: `CdpBrowser` gains `click`, `type_into`,
  `press_key`, `screenshot`, `wait_for`, and `close`; `ChromeLauncher` /
  `ChromeSession` start and stop a local headless Chrome with a temporary
  profile. Loopback CDP clients bypass system proxies (`.no_proxy()`), fixing
  HTTP 502 responses from proxies intercepting the debugger.
- **Connector tools (D4)**: `S3GetTool`, `GcsGetTool`, and `GitFilesTool`
  (offline working-tree reader) over the shared SSRF guard.
- **Vector stores (D5)**: `PineconeStore::with_namespace` scopes upsert / query /
  delete / stats to a Pinecone namespace. `MilvusVectorStore` implements the
  Milvus v2 REST API (lazy collection creation, insert/search/query/delete,
  count/clear) with distance-to-score semantics documented per metric.
- **Write & SaaS tools (D4)**: `S3PutTool` (SigV4, verified against the AWS
  published signature vector), `GcsPutTool` (media upload), Slack/Discord
  webhook tools, and `NotionPageTool` / `ConfluencePageTool` with pure
  JSON→text parsers. All HTTP goes through the SSRF guard.
- **GraphRAG persistence (B4)**: `GraphPersistence` trait with
  `FileGraphPersistence`, `MemoryGraphPersistence`, `Neo4jGraphPersistence`
  (HTTP transactional Cypher), and `PostgresGraphPersistence` (feature
  `graph-postgres`); `GraphRAG::{persist, restore}` plus JSON snapshot
  helpers (atomic replace, adjacency rebuilt). Multi-round gleaning extraction
  (`GraphRAGConfig::with_gleaning_rounds`) merges missed entities/relations
  without duplicates.
- **Index structures (B5)**: `SummaryIndex`, `KeywordTableIndex`, and
  `HierarchicalNodeIndex` with matching `RetrieverTrait` implementations and
  offline lexical tests.
- **Chunk preprocessing (B6)**: `ContextualHeaderTransformer` (deterministic
  title/section/source prefixes) and `PropositionChunker` (LLM rewrite into
  atomic propositions, JSON/delimiter parsing).
- **Retrievers (B7)**: `RecursiveRetriever` (depth-bounded `DocumentResolver`
  expansion) and `EnsembleRetriever` (weighted RRF across retrievers).
- **Email tool (D4)**: `EmailTool` reads `.eml`/`.mbox` with header unfolding,
  quoted-printable/base64, and multipart text extraction.
- **Computer-use mock backend (D3)**: `ScreenBackend` is injectable via
  `ComputerUseTool::new_with_backend`; the native executor is the default
  backend, and tests drive a recording mock through a full action sequence.
- **Remote graph (C5)**: `RemoteGraphClient` + `RemoteGraphTransport` +
  `handle_invoke` (transport-agnostic), with an optional reqwest transport
  behind `remote-graph`.
- **Examples**: `agent_tree_of_thoughts`, `agent_swarm`, `agent_self_discover`,
  `agent_rewoo`, `agent_lats`, `rag_raptor`, `rag_contextual_retrieval`,
  `rag_new_loaders`, `langgraph_presets`, `langgraph_modes_and_send`,
  `langgraph_hitl_command`, `langgraph_graph_as_tool` — all runnable offline with
  mocks.

### GroupChat

- **GroupChat (`lc-agents`)**: multi-round roundtable orchestration with a shared
  transcript that every participant sees. Speaker selection via
  `SpeakerSelector::{RoundRobin, Keyword, Llm}`; termination via
  `Termination::{MaxRounds, ModeratorFinish, Consensus}` (first to fire wins).
  LLM decisions parse as JSON (`{"next":"..."}` / `{"next":"FINISH","answer":"..."}`)
  with a `<<<NEXT>>>` delimiter fallback. Workers stay leaf orchestrators behind
  the `Orchestrator` trait; failures keep the `speaker` and `round`.
  `GroupChatResult` exposes both the final answer and the transcript.
- **`agent_group_chat` example**: a runnable offline roundtable using mock agents,
  wired through the `langchainrust` facade.

## [0.31.0]

### Changed (breaking)

- **Extended surfaces are now opt-in on the `langchainrust` facade.** `mcp`,
  `a2a`, `guardrails` and `chains` are no longer compiled by default. Enable
  them explicitly, or use `features = ["full"]`:

  ```toml
  langchainrust = { version = "0.31", features = ["mcp"] }
  # or
  langchainrust = { version = "0.31", features = ["full"] }
  ```

  `a2a` implies `chains` (lc-a2a depends on lc-chains, and the A2A server
  examples use `LLMChain`). Migration notes: `docs/internal/v0.31.0/MIGRATION.md`.

### Added

- **`langchainrust::prelude`**: one import for the five main paths —
  `AgentBuilder` / `AgentExecutor` / `FunctionCallingAgent`, `RAGPipeline`,
  `EventSessionManager`, `EvalRunner`, `Calculator`, plus the provider and
  message types needed to start.
- **`AgentBuilder::build_executor()`**: returns a ready-to-invoke
  `AgentExecutor` with the builder's tools, system prompt and iteration cap.
  The tool handles are `Arc`-shared, so the agent and the executor no longer
  need two separate tool constructions.

- **`lc` CLI (new crate `lc-cli`)**: one entry point for the main path —
  `lc init` (chat/agent/rag templates), `lc run` (cargo passthrough),
  `lc serve` (OpenAI-compatible endpoint), `lc eval` (JSONL datasets).
- **`lc serve` backends & sidecars**: `--backend model | agent | chain`;
  `--auth <token>` (Bearer gate, 401 without it); `--mcp-port` (sidecar MCP
  stateless HTTP server); `--a2a-port` (sidecar A2A agent server).
- **Facade `a2a-server` feature**: forwards `lc-a2a/axum` so `A2AServer::serve_on`
  is reachable through `langchainrust` (opt-in; keeps axum out of the default
  `a2a` surface).
- **MCP Skills (SEP-2640, `lc-mcp`)**: server-side `McpSkill` with
  `skills/list` / `skills/get` (gated on registration; declared in
  `capabilities.skills` on `initialize` / `server/discover`), plus a client
  side (`list_skills` / `get_skill`).
- **A2A official method names accepted by the server (`lc-a2a`)**: the server
  now also routes the official `message/send`, `message/stream`, `task/get`,
  `task/cancel` alongside the legacy `tasks/*`, so a spec-compliant client
  (the official `a2a-rs` SDK) can drive it. An interop test
  (`official_sdk_interop`, `--features official-sdk`) runs on toolchains
  with rustc >= 1.96 (a2a-rs requirement) — gated because the workspace MSRV
  is 1.85.

## [0.30.0] - 2026-11-14

"Harness × verification × interop" release: closes the MCP 2026-07-28
compliance gap, clears two known defects, and adds the three capabilities the
2026 agent stack expects — context-isolated subagents, logprob-based verifiers
with judge-reliability accounting, and an OpenAI-compatible HTTP server.

### Added

- **Subagent (`lc-agents`)**: `SubagentTool` runs a child `AgentExecutor` in a fresh context and returns only `{"status":"ok","summary":"..."}` — no intermediate steps cross the boundary. `max_depth` (default 2) caps recursion; the factory owns the child's tool subset, budget and approval handler. Distinct from the orchestrators, which share one history and change roles.
- **Verifier / logprob (`lc-core` / `lc-providers` / `lc-evaluation`)**: new `LogprobChatModel` trait plus `TokenLogprob` / `LogprobResult` (kept separate from `LLMResult` so its 100+ construction sites stay untouched). `OpenAIConfig::with_top_logprobs(n)` sends `logprobs` / `top_logprobs`; `OpenAIChat` implements the trait. `lc-evaluation::verifier` provides `Verifier`, `LogprobVerifier` (expectation over the score-token distribution), `JudgeVerifier` (degradation path, confidence 0.25) and `best_of_n` (deterministic tie-breaking).
- **Judge reliability (`lc-evaluation`)**: `order_swap_consistent` (a winner must survive A/B and B/A), `cohen_kappa`, `same_family` (self-preference flag) and `reliability_report`.
- **OpenAI-compatible server (`lc-agents`, `openai-server` feature)**: axum router for `GET /v1/models` and `POST /v1/chat/completions` (JSON and SSE with `[DONE]`), with `ChatBackend` / `ModelBackend` so an agent, chain or bare model can be served unchanged.
- **MCP 2026-07-28 compliance (`lc-mcp`)**: successful results carry the required `resultType` (`complete` / `input_required`); list/read results carry `ttlMs` + `cacheScope`; `tools/list` and `server/discover` sort tools by name before pagination. Older peers that omit the fields are treated as `complete`.

### Fixed

- **`lc-rag` `late_chunked_document_wires_both_legs`**: the test mixed a 2-dim token embedder with a 32-dim store; F-28 made that a hard error. The mock is now dimension-configurable and matches the store.
- **`lc-langgraph` resume signature drift**: `examples/durable_checkpoint.rs` and `tests/checkpoint_durable_resume.rs` called `create_resume_execution` with one argument after the signature gained `checkpoint_id: Option<&str>`.
- **`lc-mcp` response assertions**: the `logging/setLevel` test asserted an empty result; it now asserts `resultType == "complete"` and that it is the only field.

### Changed

- **`#[ignore]` audit**: 18 ignored tests across 7 crates classified (17 external-dependency, 1 platform); the single bare `#[ignore]` gained a reason string. No test was deleted.
- **`lc-evaluation::pairwise::Verdict` is now `Copy`** (non-breaking).

## [0.28.0] - 2026-10-26

"Three-angle health close-out" release: examined against the source line-by-line through three lenses — **soundness × convenience × pragmatism** — polishing existing capabilities from "runs" to "usable, reliable, easy to integrate". There are no big new capabilities this release — it is all **close-out and fixing**: it fills the one remaining pool gap in the umbrella's unified `LcError`, fixes `ContextManager::clear()`'s no-op semantics, embeds when-to-use guidance into the default `AgentBuilder` path, and locks down a facade "3-line main path" smoke test. Baseline is the already-released v0.27.0; this is an incremental fix + API-surface convergence. Details: `docs/internal/v0.28.0/EXECUTION_PLAN.md`.

### Fixed

- **`LcError` unified error close-out completed (`lc` facade)**: the `lc_core::ObsError` raised by the observability chain (metrics / JSONLines / Mongo sink) was previously not folded into the facade's unified error — the audit confirmed it was the single remaining gap. `LcError` now adds an `Observability(#[from] ObsError)` variant (MCP / Prompts / Guardrails were already folded in), so `?` propagates across modules painlessly and callers no longer have to `match` a separate set of `lc_core` errors.
- **`ContextManager::clear()` no-op → actually clears (`lc-memory`)**: the original implementation was a silent no-op — callers cleared it and still got the old history back, violating the `BaseMemory::clear` contract. It now delegates to the read/write strategies to really clear, and errors are no longer swallowed.

### Changed

- **Default-path guidance (`lc-agents`)**: `AgentBuilder::build()`'s module docs embed the full when-to-use map (default → FunctionCallingAgent; planning → PlanExecute; multi-role → Orchestrator; sub-task → Handoff; reflection → react/executor hooks), and `max_iterations` defaults to 10 — 80% of users go through with a one-line `.build()`, with advanced entry points reachable on demand nearby, instead of a flat list of a dozen agent shapes that leaves newcomers lost.
- **Facade "3-line main path" smoke test (`lc` facade)**: constructs the default agent in 3 lines from the umbrella crate, locking down the main-path assembly (LLM / system / tool / `max_iterations=10`) and that a missing LLM must error — pinning a regression anchor on the main path.

## [0.27.0] - 2026-10-09

"Protocol catch-up + local execution + retrieval evolution" release: completes the **protocol-level big-ticket items** (the new MCP spec's full stateless track, A2A parts / TaskStatus / push) that 0.26 only laid the groundwork for and explicitly deferred — while landing a real local execution loop for computer use and closing out the two remaining RAG modernization pieces plus a batch of T3 gaps. Baseline is the already-released v0.26.0; this is **incremental fixes + capability completion**. Details: `docs/internal/v0.27.0/EXECUTION_PLAN.md`.

### Added

- **MCP stateless track completed in full (`lc-mcp` Track 1)**: `server/discover` (exposes capabilities + tool listing without `initialize`), sessionless self-contained requests (`RequestMeta._meta`), and the MRTR state machine wired into the real `send()` loop (`required_input → resend → resolve`, `max_round_trips` default 3); client side `StatelessMcpClient::discover()`. Both the A track (stateless new) and B track (stateful old) are in place and tested.
- **MCP `subscriptions` / `listen` push (`lc-mcp`)**: `ResourcePushSink` trait + `with_push_sink`; `notify_resource_changed` / `notify_resource_updated` really push `list_changed` / `resources/updated` to each subscriber (distinguishing "resource list changed" from "resource content changed"); `RESOURCES_SUBSCRIBE/UNSUBSCRIBE` server-side dispatch.
- **MCP Tasks extension (`lc-mcp`)**: `tasks.rs` upgraded from a placeholder to a full extension — `TaskState` (queued/running/completed/failed/cancelled), `TaskStatus`, `TaskResponse` (with `shipping_label`/`restorable`), and the `TaskProvider` trait (after the server registers `with_task_provider`, `tasks/get`/`tasks/cancel` work; unregistered keeps the honest `method_not_found` boundary); `server/discover` capabilities explicitly declare `tasks:{}`; client side `McpCapabilityClient::get_task`/`cancel_task`.
- **MCP streamable HTTP resource-push loop (`lc-mcp`)**: `StreamableHttpTransport::open_push_stream` opens a long-lived GET (with SSE Accept + `Mcp-Session-Id` + Bearer; 401 → parses the OAuth challenge), returning a `PushFrameStream` that parses SSE blocks one-by-one and emits only notifications; `StreamableMcpClient::push_resource_changes(handler)` feeds each `notifications/resources/list_changed`.
- **MCP pagination `nextCursor` (`lc-mcp`)**: `tools/list`/`resources/list`/`prompts/list` get cursor pagination end-to-end — `*Params` carry a `cursor`, `*Provider::list_*_page` returns a full envelope with `nextCursor`, and all three clients and three capability methods actually send the cursor.
- **MCP fine-grained ACL (`lc-mcp`)**: `ServerSandbox::ToolAcl` (`with_tool_acl` / `with_allowed_tools` / `with_denied_tools` — deny-first, fail-closed once an allow list is present, unchanged behavior with empty ACL), enforced at both `check_call` and `check_egress` (defense in depth).
- **MCP `logging` capability (`lc-mcp`)**: `LogLevel` (0..8, syslog-style), the `LogSink` trait, `logging/setLevel` client + server (`notifications/message` frame-filtered by threshold via `MCPServer::emit_log`); `initialize`/`server/discover` declare `logging`.
- **A2A push delivery closed loop (`lc-a2a` Track 2)**: framework bus → HTTP `/events` SSE → client `subscribe()` (`sendSubscribe`) real push loop; a live `serve_on` + `sendSubscribe` e2e test asserts the on-the-wire stream push (working→completed); `/events` SSE filters subscriptions by authenticated principal + `?taskId=`.
- **A2A client SSE self-healing (`lc-a2a`)**: `A2ASseStream` opt-in reconnection (`A2AClientBuilder::sse_reconnect_max_attempts`, default 0 = unchanged behavior); on transport break / idle timeout it reconnects to the same URL with exponential backoff (250ms→5s); `send_task_streaming`/`subscribe` covered too.
- **A2A event replay (`lc-a2a`)**: `A2ASseParser` records the latest SSE `id:`; `try_reconnect` resumes with a `Last-Event-ID` (alongside bearer/traceparent) and seeds a new parser preserving the offset; the honest boundary is documented in the docs (self-healing restores liveness; when replay is unavailable `tasks/get` is the fallback).
- **computer use local execution loop (`lc-tools` Track 3, `computer-native` feature)**: `enigo` (keyboard/mouse) + `xcap` (screenshot) + `image` (png) actually drive the desktop — screenshot/click/type/scroll/wait with double safety gates + explicit opt-in; after each action a fresh screenshot is automatically captured and attached in the same output (observe-act-observe, `close_feedback` unit-testable offline, graceful degradation on refresh failure). A real-desktop `#[ignore]` smoke test passes; it does not run by default and does not pollute CI.
- **ColBERT training loop (`lc-rag`/`lc-embeddings` Track 4)**: `train_epoch` real training loop — iterates a `TripletDataset`, embeds each batch through real `TokenLevelEmbeddings`, computes margin loss, per-order callbacks + `EpochResult`; the `token_level` trait stays read-only, gradient updates are taken by the external `on_batch` callback (documented).
- **Context compaction and self-query (`lc-rag` Track 5)**: agentic retrieval / `self_query` / context editing (dedup, cross-source redundancy removal, relevance-based trimming, dynamic token budget) / late-chunking promoted to files and wired into the pipeline.
- **Batch export + local edge buffering + LangSmith/Langfuse (`lc-callbacks`)**: `src/export/` (batch.rs + edge_buffer.rs) fully wired up (previously dead code not linked to lib.rs) — `InMemoryTracingBackend` gains `add_trace_flush_callback`, `TraceNode::flatten()` is completed, and `BatchExporter` gets bounded retry/backoff/disk parking; a new `LangfuseSink` (Ingestion API + HMAC-SHA256 signing, secret never in the URL or a plain header — 4xx→Fatal, 5xx/429→Retryable; `base_url` has no default and must be passed explicitly, and `from_env()` likewise forces `LANGFUSE_BASE_URL`, preventing silent mis-sends to the cloud). LangSmith reuses the existing handler+client.
- **SensitiveString zeroization (`lc-core` T3)**: `SensitiveString` (`Drop` zeroizes, `Debug`/`Display` show only `***`, no `Serialize`); `batch/client.rs`'s `api_key` now uses it.
- **prompt cache / JSON-Schema passthrough (`lc-core` T3)**: `PromptCache` (OpenAI `prompt_cache_key` passthrough + Anthropic cache breakpoint) + `JsonSchemaOutput` (`response_format:json_schema` / Anthropic `output_config.format`).
- **map_reduce two-phase reduce + LCEL combinators + schema-free structured chain (`lc-chains` T3)**: `with_reduce_batch_size`/`with_max_reduce_levels`/`with_combine_prompt` hierarchical down-scaling; `combinators.rs` `Map`/`Batch`/`Parallel` + free functions; `StructuredOutputChain` derives itself without a schema.
- **Multi-provider failover (`lc-core`)**: `RouterLLM::with_fallbacks` (primary-then-fallback ordered retry) + circuit breaker (once tripped, only the fallback remains reachable).
- **Persistent model catalog + zero-copy/FP8 (`lc-embeddings` T3)**: `ModelCatalog`/`ModelFetcher` + `prefetch`, `CandleEmbeddings::from_catalog` (checksum-verified); `cached.rs` zero-copy batches (`Arc<Vec<f32>>`) + `Quantization::{Fp8,F16,Int8}`.
- **Spotlight active detection and escape detection (`lc-guardrails` T3)**: `SpotScanner` + `SpotlightVerdict` (Clean/EscapeAttempt/Injection, reusing the `PromptInjectionHook` default mode); `is_airtight`/`has_unescaped_marker`/`has_breakout_marker` escape criteria + the odd/even backslash rule.
- **Territorial subgraph + interrupt/time-travel verification (`lc-langgraph` T3)**: `TerritoryCheckpointer` decorator + `CompiledGraph::with_territory(ns)` (subgraph checkpoints write to the `"<ns>::"` namespace thread, isolated from the parent graph); verification confirms real usability — `interrupt_before`/`interrupt_after` + `resume_from_interrupt`, `resume_with_value`/`resume_from_interrupt`, and `get_state_history(_page)` time travel.
- **Template diff / impact analysis (`lc-prompts` T3)**: `diff_templates(old,new)` → `TemplateDiff{added,removed,reordered}` + `is_breaking()`/`is_empty()` (the release impact surface between two template versions, distinct from the single-caller `diff_variables`).
- **Engine-native hybrid fusion verified (`lc-vector-stores` T3)**: `NativeHybridSearch` does server-side fusion via the Qdrant Query API (default `FusionMethod::Rrf`, switchable to `Dbsf`); one round trip, no client-side merge.
- **A2A WebSocket transport (`lc-a2a`, T3 gap #186, `ws` feature)**: the server adds `GET /ws`, sharing **the same auth and per-connection filtering as `/events`** (bearer auth, B7 cross-tenant `notification_visible`, `?taskId=` scoping); each filtered `TaskPushNotification` is serialized as **one text frame**; client `A2AClient::connect_ws` / `send_task_streaming_ws` map 1:1 to the two SSE methods, and `A2AWebSocketStream::next()` auto-answers protocol pings for keep-alive and skips pong/binary frames. SSE and WS are semantically equivalent — choose per deployment.
- **A2A sendSubscribe subscription context (`lc-a2a`, T3 gap #94)**: `A2ARequest::send_subscribe_with_context(id, &message, subscription_id, context_id)` writes the client-chosen `id` / `contextId` into the `tasks/sendSubscribe` params (client side `A2AClient::subscribe_with_context`); `TaskPushNotification::StatusUpdate` / `ArtifactUpdate` each gain an optional `context_id` (`skip_serializing_if`; on-the-wire format unchanged from pre-0.27 when absent) so the server can echo subscription ownership and multiple subscriptions on one connection can be dispatched by context. **Honest boundary**: the built-in server does not yet echo this field this release (`handle_tasks_send_subscribe` shares a body with `tasks/send`); what landed is the protocol + client side; no cross-subscription stream bleed is guaranteed by `A2ASubscription::next()` filtering on task id.
- **Per-hop browser SSRF interception (`lc-tools`, T3 gap #200, `browser-cdp` feature)**: `CdpBrowserTool::goto` opens the CDP `Fetch` domain before `Page.navigate` (`patterns:[{"urlPattern":"*"}]`), so the browser pauses **every** request via `Fetch.requestPaused` before it leaves the network; the tool judges each hop — private ranges get `Fetch.failRequest { errorReason:"BlockedByClient" }`, public `Fetch.continueRequest`; `Fetch.disable` on page load or any failure. After top-level URL validation passes, redirects / DNS rebinding / subresources pointing back to an internal network are still blocked **before being sent**; the top-level check and on-landing re-check remain as a second line of defense.
- **Real WASM sandbox backend (`lc-tools`, T3 gap #201, `sandbox-wasm` feature)**: `WasmSandbox` implements the existing `CodeSandbox` trait — a **wasmi pure interpreter** (no JIT, offline, MSRV-light) executes WASI preview1 modules, with the host providing stdio / exit / args / environ / random / clock imports; **only buffered stdout/stderr cross the host boundary**, and OS isolation is guaranteed by construction; execution budgeting uses deterministic **wasm fuel metering** (`timeout_ms × 1000` instructions, floor 1000) rather than a wall-clock thread, and exceeding it maps to `SandboxError::Timeout`; `Language` gains a `Wasm` variant and `LocalSandbox` returns `UnsupportedLanguage` for `Language::Wasm`. Accepts WAT text (parsed via the `wat` crate) or precompiled wasm bytes; it does not compile source languages. It was removed in 0.20.0 because it was "interface only, body always not implemented" — this release brings it back as a **real implementation**.

### Changed

- **MCP structured-content and search full-track semantics verified (`lc-mcp`)**: the close-out work confirms track A (sessionless/discover) and track B (subscriptions/listen, MRTR) are both in place and tested, not "unstarted"; all 299 `lc-mcp` tests pass.

### Fixed

- **`BatchExporter::flush` semantics corrected (`lc-callbacks`)**: an under-filled batch stays pending and only ships once full (the original force-delivered, contradicting its own test; implementation and that test were both rewritten).
- **MCP client prompts/resources/completion/roots entry points completed (`lc-mcp`)**: wired through together with `logging`/`discover`.

Source of record for the five tracks and the T3 close-out: `docs/internal/v0.27.0/EXECUTION_PLAN.md`. L4 engineering debt (edition 2024 + `async_trait` removal, cargo-deny, moka, secrecy sweep) and A2A hub orchestration remain deferred per prior decision.

## [0.26.0] - 2026-09-27

"Debt closure + modernization" release: the last BLOCK/HIGH defects from the 2026-09 full-framework audit are closed at the source (MCP server hangs and storage DoS, Anthropic double-billing on retried POSTs, LangGraph checkpoint gaps on the non-main paths, parallel fan-in field loss, per-run cost pollution), and five capability tracks land to keep the year's trends in reachable shape — durable execution with time travel, MCP scaling, reasoning/Responses/structured alignment, OTel `gen_ai.*` observability, and retrieval modernization. **Additive minor** — the one behavior flip gates behind its own opt-out (see `Changed`); no breaking API mapping required. Stock covers, L4 engineering debt and the MCP/A2A 0.27 rewrites are explicitly deferred per `docs/internal/v0.26.0/EXECUTION_PLAN.md`.

### Added

- **MCP `tools/call` timeout** (`lc-mcp`, P0-1): a wait-until-finished `tools/call` now races against a configurable timeout (default 60s) instead of parking forever on a hung user tool; the semaphore is held only while a tool executes, so one wedged tool can no longer exhaust all 256 in-flight permits and take the whole server down. Stress-tested.
- **Bounded MCP session table** (`lc-mcp`, P0-6): the streamable-HTTP session registry now caps total entries (evicts oldest / refuses beyond cap) on top of the age-based TTL, so a client that initializes at request rate no longer grows memory without bound. Stress-tested for boundedness.
- **Per-run cost isolation (`lc-core`/`lc-agents`, P0-5): `CostTracker` gains `record_scoped`/`run_cost_usd` so parallel agent runs each see their own incremental cost instead of polluting each other's deltas through a shared tracker; unpriced models are named at `debug!` and billed $0 explicitly. Isolated-run regression test covers the gate.
- **Durable checkpoint retention + time travel (`lc-langgraph` T1)**: `Checkpointer::prune(thread, max_count, max_age_secs, now)` default implementation + cheap `FileCheckpointer` override; a `RetainingCheckpointer` decorator trims on save under `CheckpointRetention{max_checkpoints, max_age_secs}` (auto-wrapped via `with_checkpoint_retention`, order-independent of `with_checkpointer`); cursor paging via `snapshots_page/_threaded(after_id, limit)` + `get_state_history_page()` lets `GraphExecution` rebuild from any checkpoint point. Crash-interruption integration tests prove a folded node is not re-run after resume.
- **OpenTelemetry `gen_ai.*` export (`lc-observability` T5)**: `OtlpConfig` (reads `OTEL_EXPORTER_OTLP_*`/`OTEL_SERVICE_NAME`, percent-decodes headers) + an `OtlpSink` implementing `MetricsSink`, mapping token usage → `gen_ai.usage.input_tokens/output_tokens`, cost → `gen_ai.provider.name`+`langchainrust.cost_usd`, and agent metrics → `gen_ai.operation.name=invoke_agent`. Feature-gated behind `otlp`.
- **OpenAI reasoning-model parameter adaptation (`lc-providers` M6)**: `max_tokens` is issued only to non-o-series models; o-series requests send `max_completion_tokens` instead, so reasoning models no longer return 400.
- **Responses server-tool is no longer double-executed (`lc-providers` M7)**: a Responses server-hosted tool is marked executed server-side, and the agent skips the local re-run (previously it re-ran the call or reported tool-not-found).
- **Agentic retrieval (`lc-rag` T6)**: `IterativeRetriever` / `IterativeRetrieval` — multi-step retrieval that reformulates its query (`refine_query`) when the first pass comes back thin and merges deduplicated hits across rounds (`merge_dedup`). MMR diversity seed corrected (see `Fixed`). Offline-runnable `rag_pipeline_main` example ties "local embeddings + cloud LLM + hybrid retrieval" end to end.
- **Local late-interaction reranking (`lc-rag` ColBERT, inference side)**: `ColbertRerank<E>` is a token-level **MaxSim** re-ranker generic over any `TokenLevelEmbeddings` embedder (e.g. local ONNX `LocalEmbeddings`): each query token is cosine-matched against every document token and the maxima summed, so partial matches on different tokens are rewarded independently — unlike a pooled whole-document dot product. Implements the object-safe `AsyncReranker` trait, so it composes with `rerank_async`; per-side token budgets via `with_max_query_tokens`/`with_max_doc_tokens`. Also a free `colbert_score(&embedder, query, &[Document])` returns index-aligned scores. Blank docs sink to `NEG_INFINITY` rather than erroring a batch; a length-mismatched token vector degrades to 0 similarity for that pair instead of failing the run.
- **Candle local quantization (`lc-embeddings` T8)**: `CandleEmbeddingsBuilder::with_quantization(F16 | Int8)` plus one-shot `from_dir_with`/`from_hf_hub_with`; the F16/Int8 paths quantize→dequantize to the F32 kernel so CPU inference stays correct (candle 0.11 dropped the quantized BERT forward).
- **Guardrail spotlight round-trip fidelity (`lc-guardrails` T7)**: `spotlighting::unescape` (exact inverse of `escape`) + a `roundtrip` transform, with lossless regression tests over hostile corpora — wrapped output survives LLM round-trips intact.

### Changed

- **AI Spotlight wraps tool output by default (`lc-guardrails` T7)**: with-tool-spotlight is on unless opted out (`with_tool_spotlight(false)`). Consumers that parse raw tool output must opt out; the escape/unescape round-trip is byte-lossless.
- **Composably-bounded context (`lc-agents` T2 & M13/M14)**: context building is capped by token/segment budgets with decayed, pointer-linked summary chunks (no more unbounded `pending_lines` accumulation); semantic-memory extraction feeds retrieval. Mongo optimistic-merge now decrements occurrences correctly (neither discards a whole message nor retires counts too early), and summary buffer serialization propagates errors instead of silently writing `null`.
- **Anthropic POSTs retry only where safe (`lc-providers` P0-2)**: non-idempotent chat POSTs use the `SAFE_RETRY` policy (connect / explicit idempotent points only) instead of `DEFAULT_RETRY` — real charged calls no longer run twice and bill twice. Regression test asserts no post-send timeout retry.
- **LangGraph interruption is checkpointed on every exit path (`lc-langgraph` P0-3)**: `invoke_with_execution` (`interrupt_after`), `from_node`, `fork` and `parallel` all persist the checkpoint *before* returning `ExecutionInterrupted`, matching the main `invoke` path — a crash-then-resume no longer re-runs already-folded nodes.
- **LangGraph parallel fan-in is field-level union (`lc-langgraph` P0-4)**: merging parallel branch results no longer keeps only the last branch's full state; unique fields written by each branch are preserved, while fields with an explicit reducer still merge through that reducer (replacing a last-writer-wins loss).
- **Parallel runtime robustness (`lc-core` M10/M11)**: `RunnableParallel::invoke` no longer unconditionally `tokio::spawn` (graceful fallback outside a runtime) and batch execution honors `max_concurrency` instead of silently running sequentially.

### Fixed

- **MCP JSON-RPC stateless id / notifications (`lc-mcp` M2)**: an id-less inbound message dispatches as a notification instead of being rejected with `-32700`; client redirects no longer carry `Mcp-Session-Id` across origins (`M3`).
- **OpenAI SSE bounded buffer + deadlines (`lc-providers` M5)**: the SSE `buf` is capped and scanned via an advancing index (no more O(n²) rescans per event); idle and total run deadlines replace a permanent hang when the peer stops sending bytes.
- **`CancellationToken` lost-wakeup (`lc-core` M4)**: `cancel()` and `cancelled().await` no longer race — a cancel landing between the re-check and the first poll registration still wakes the waiter.
- **Local sandbox escalation surface (`lc-tools` H4)**: dangerous-Python detection is AST-based (covers `__import__`/`importlib`/`exec`-style bypasses, not just the literal string) and dangerous operations now require an explicit `with_dangerously_allow(true)` instead of running `python -c` unconditionally.
- **Budget boundary semantics unified (`lc-agents` M12)**: hitting the limit exactly now stops (cost/token/tool all agree on `== limit`).
- **docx/zip loader bomb guard (`lc-rag` M9)**: `.docx` decompression is size- and entry-count-capped.
- **MMR fold seed (`lc-rag` M8)**: diversity gain uses the true `max_by` (may be negative) instead of a `fold(0.0, max)` that clamped per-candidate cosine to 0 when all candidates were mutually negative — the docstring example now matches the code.
- **Responses result shape on terminal markers (`lc-providers`)**: `[DONE]`/`failed` markers surface as `StreamInterrupted` rather than being folded into a success pseudo-stream.

Source of record for the eight tracks and the remaining MEDIUM surface: `docs/internal/v0.26.0/EXECUTION_PLAN.md`. L4 engineering debt (edition 2024 + `async_trait` removal, workspace lint convergence, `cargo-deny`, moka, secrecy sweep) and the full MCP/A2A stateful rewrites are deferred to 0.27.

## [0.25.0] - 2026-09-19

"Production hardening" release: the 0.24 static audit (5 CRITICAL / 30 HIGH) is closed over nine batches — real API contracts, multi-tenant isolation and fail-closed behavior are fixed at the mesh level instead of patched at the test fixture level. A2A defaults flip inward (loopback bind, owner derived only from authenticated identity), provider clients adopt a unified bounded/retryable HTTP base, and pricing/language-model/checkpointer surfaces that shipped with wrong units or missing fields are corrected. **This is a breaking minor** — see `docs/internal/v0.25.0/MIGRATION.md` for the code-level mapping; the ~70 MEDIUM items stay untouched.

### Added

- **Unified bounded HTTP / retry base** (`lc-core` B1): a new `core::http` module (re-exported at the umbrella as `langchainrust::core::http`) gives two profiles — `Api` (10s connect / 60s total / 10 MiB cap) and `Sse` (10s connect / 300s total) — each with bounded body reads (`read_body_bounded`), a unified retry policy, and cancellation support. Retry is scoped to `408/429/500/502/503/504` plus connect/timeout errors and IO errors after the body was sent; **`501/505` return immediately** (they were previously retried under a `>=500` rule). `Retry-After` parses delta-seconds first, then IMF-fixdate via a new `httpdate` dependency (the old 8s clamp is gone); sleep is `select!`-cancellable with full jitter. `normalize_base_url` is now a single shared `pub` implementation (the private copy in openai_compatible delegates). Cohere, Azure, Cohere-rerank, Pinecone and Chroma cut over to this client this release; Anthropic/Gemini/Ollama are unchanged.
- **`StreamChunk.thinking_content`** (`lc-core` B2): the streaming chunk gains an optional, `#[serde(default)]` reasoning field so provider thinking/chain-of-thought tokens surface on the stream instead of being dropped.
- **LangGraph thread-scoped checkpointers + parent lineage** (`lc-langgraph` B4): the `Checkpointer` trait gains `*_threaded` methods (defaults delegate to the legacy single-stream semantics, so external implementations keep compiling); `CheckpointData` gains `#[serde(default)] thread_id` / `parent_id`. Memory/File checkpointers become `HashMap<thread, …>` with `/<thread>/<seq>-<uuid>.json` layouts (old flat files lazily fold into the default thread, read-only); `fork_from`/`resume` gain (thread, checkpoint_id)-targeted variants and interrupt payloads carry a `__checkpoint_id` key. Redis `ZADD` argument order is corrected (`(id, seq as f64)` — the previous order failed every save), durable backends gain a `parent_id` column, and `update_state` no longer rewrites the `ts` (so `ORDER BY ts DESC` `last()` stays stable).
- **Agent tool-execution gate** (`lc-agents` B5): tool calls from multiple model turns in one agent run — fix the Modify path that ran the *old* tool object with new arguments, thread a real `tool_call_id` (was always empty) into actions and persisted steps, and give `stream` the approval/hooks/tool-level RunTree/`on_stream_chunk` treatment `invoke` already had (so the content-filter hook actually fires on streamed tokens).
- **A2A identity/security surface** (`lc-a2a` B7): new `Authenticator` trait + server-issued `Principal` newtype + `StaticBearer` (opaque bearer, constant-time), lifted to the umbrella top level; `with_auth_identity`/`with_authenticator` configure identity. `ServeConfig { bind, port, auth_token, cors_origins, insecure_public }` + `A2AServer::serve_with` gate public binding; `/.well-known/agent.json` is accepted as a discovery alias; `/events` SSE filters subscribers by authenticated principal + `?taskId=`; task→`CancellationToken` cancellation propagation; `message_id` is pre-generated per logical send so idempotent retries reuse it; `canceled` is accepted as an alias on input (output still `cancelled`).

### Changed

- **Breaking — A2A ownership only from authenticated identity** (`lc-a2a`, C-A2A-1): `trust_metadata_owner` now **defaults to `false`**. A client-supplied `owner` in request metadata is ignored; the trusted owner is resolved **exactly once** at the HTTP boundary from the authenticated `Principal`, then threaded through every route and the `/events` filter. Local setups that genuinely trust a self-reported owner must opt in with `.with_trust_metadata_owner(true)`. `FederationGateway::forward()` now always enforces the caller→`verify_downstream` contract→minimize pipeline before posting (regression-tested); the gateway is a deployment-time library component, and the hub wiring that would call it from a server loop is a documented residual (see MIGRATION §7.2) — it is not built, per decision.
- **Breaking — `A2AServer::serve` binds loopback** (`lc-a2a`, C-A2A-5): `serve(port)` binds `127.0.0.1` by default; a non-loopback bind without a bearer token and without explicit `insecure_public = true` is **refused at startup**. CORS moves to an exact `ServeConfig.cors_origins` allow-list (plus always-allowed loopback dev origins). Existing open deployments must pass a token; the in-network 192.168.10.100:18080 already does.
- **Breaking — `Price` units** (`lc-evaluation` B6): `Price { input_per_1m, output_per_1m }` are now `f64` **USD per 1M** (they were cents with a hidden `/100` in `estimate`); `Eq` is dropped. The default `PriceBook` is refilled in USD (sonnet 3/15 → 3.00/15.00, haiku 0.8/4, gpt-4o-mini 0.15/0.6, gpt-4o 2.5/10, deepseek 0.27/1.1).
- **Breaking — `ReportComparison` gate** (`lc-evaluation` B6): a new `count_mismatches` field + `is_gate_failing()` (true on a regression, a sample-count mismatch, or zero samples); golden-eval gating now uses it.
- **Breaking — `SensitiveInfoGuardrail` judge failure closes** (`lc-guardrails` B6): the validator judge `Err` now **Blocks** by default; the previous warn-and-pass is an opt-in escape hatch, `with_judge_fail_open(true)`.
- **Breaking — MCP JSON-RPC id and JWT claims** (`lc-mcp` B8): the `id` field becomes a `JsonRpcId` enum (`Number(u64)` / `String(String)`), wire-named `isError`/`mimeType` are honored (an inbound error is no longer fed to the LLM as a successful tool result; an image with a bad mime is caught, not a whole-message parse failure); JWT `exp` is **required** and `aud`/`nbf`/`sub` are validated (`expected_aud` config); `StaticBearer` no longer synthesizes fake JWT claims (opaque bearer vs JWT are distinct types); OAuth discovery enforces `https`+host+`issuer` match (loopback `http` only in an explicit dev mode) and redirects converge to same-host single-hop.
- **Breaking — media/session surfaces** (`lc-langgraph` B4): `MergeReducer::new` now takes field-named `Vec<(String, Arc<dyn Reducer>)>` and merges **per-field** (previously every reducer ran on every merge, so multiple reducers last-writer-overwrote each other with nondeterministic key order); fan-out is intercepted on the residual partial paths it previously bypassed.
- **Breaking — Cohere embed / rerank correctness** (`lc-embeddings`/`lc-rag` B3): `embed_documents` splits into 96-per-request batches (provider cap) and honors `config.input_type`; the response is parsed as the real `{embeddings:{float:[[..]]}}` shape (the old OpenAI-style `{data:[{embedding}]}` parse made every 200 fail); `CohereRerank` sends an explicit `top_n`, and the shared rerank parser maps out-of-order/out-of-range indices into a scoring **error** instead of silently sinking them to 0.0.
- **Pinecone / Chroma data correctness** (`lc-vector-stores` B3): Pinecone upsert preserves the doc's content into `metadata.content` (it was dropped, so read-back `content` was always empty) and refuses payloads > 40 KiB with a loud storage error; Chroma `clear` pages through `{limit:500}` first-page deletes until empty (no offset — deletes would drift the cursor).
- **CRAG web fallback now reachable** (`lc-agents` B6): an empty retrieval no longer hard-errors, so the web fallback path actually runs and web results are stitched into `sources`/`build_context` instead of being ignored.

### Fixed

- **A2A `/events` no longer broadcasts across tenants** (`lc-a2a`, C-A2A-3): the single push channel is filtered inside the trust boundary by authenticated principal + task id; another tenant's bytes never reach a subscriber on an identity-bound server.
- **Cohere chat function-calling was non-functional** (`lc-providers` B2): the request body never sent `tools`/`tool_choice`; streaming dropped tool-plan/call-start/partial/end deltas. Both are wired (Azure FC delta accumulation also correctly lands in `Runnable::stream` now, with `include_usage` requested).
- **Gemini stream `alt=event-stream` → `alt=sse`** (`lc-providers` B2): the SSE media type is `text/event-stream`, not `event-stream`; changing `alt` corrects the real invoke/stream path.
- **Ollama/Responses terminal-state handling** (`lc-providers` B2): Ollama's content part is optional and defaults to empty; Responses saw a terminal `[DONE]`/`failed` marker (missing it raises `StreamInterrupted` instead of treating an error as success), and streaming propagates real chunks instead of a folded pseudo-stream.
- **Agent parallel siblings fail fast** (`lc-agents` B5): a guard rejection (framing error) aborts sibling tool calls immediately via `JoinSet`; per-tool execution errors still soften to observations.
- **Agent memory save no longer fails a successful turn** (`lc-agents` B6): the non-stream success path's `save_context` `?` is now a warn, aligning all three paths (memory is best-effort once an answer is produced).

Breaks are itemized 1–21 in `docs/internal/v0.25.0/MIGRATION.md` §8; CRITICAL/audit evidence per batch in `docs/internal/v0.25.0/AUDIT-0.24.0.md`.

## [0.24.0] - 2026-09-16

"Runtime + Retrieval depth" release: agents can now suspend mid-run to wait for a human, resume with the human's decision, and rewind/fork their own execution history; RAG gains hosted model reranking and small-to-big retrieval; and the review-track CRITICAL panics / SSRF gaps are closed before they reach crates.io. All 23 crates are uniformly bumped to 0.24.0; MSRV stays 1.85. Evidence per item: `docs/internal/v0.24.0/EXECUTION_PLAN.md`.

### Added

- **Dynamic human-in-the-loop — in-node `interrupt()` + resume** (`lc-langgraph`, `lc-agents`): suspension is no longer limited to a static `with_interrupt_before/after` list fixed before launch. A node written with `InterruptibleNode::new(name, |state, resume| ..)` receives `resume: Option<&Value>` — `None` on the first pass, where it suspends by returning `Err(GraphError::InterruptRequest { payload })`, and `Some(decision)` when re-entered after a human answers. The payload is persisted into the existing graph checkpoint (no second persistence system), so a restarted process resumes instead of replaying; the recursion budget continues across the suspend/resume boundary. `CompiledGraph::resume_with_value(node, value)` is the resume entry, `GraphInvocation.pending_interrupt` surfaces the suspended node plus payload, and streaming emits new `StreamEvent::NodeInterrupt(name, payload)` / `Resumed(name, decision)` events without replaying pre-interrupt events. The same suspend/resume suite runs against every checkpointer backend (memory / file / SQLite / Postgres / Redis), including a persisted-format snapshot.
- **State history, forking and time travel** (`lc-langgraph`): `Checkpointer::snapshots()` is a new trait seam with per-backend implementations (memory/file/SQLite/Postgres/Redis fill in real timestamp/seq/recursion count rather than fallback zeros), producing public `CheckpointInfo { id, timestamp, seq, recursion_count, state }`. `CompiledGraph::get_state_history()` lists every step checkpoint oldest-first with its state and consumed budget (the "why did the agent decide that" primitive); `CompiledGraph::fork_from(checkpoint_id, continue_at_node, override_state)` branches from any old snapshot into a **new** checkpoint lineage (the original history is never rewritten), inherits that snapshot's budget and runs forward only — nodes before the fork point are physically not re-entered, which is what guarantees already-emitted side effects (HTTP/DB writes/time/randomness) are not replayed, rather than relying on node idempotence (a per-node atomic-counter regression proves pre-fork node counts do not increase).
- **Neural cross-encoder rerankers** (`lc-rag`): an `AsyncReranker` trait plus hosted `CohereRerank` (default `rerank-multilingual-v3.0`) and `JinaRerank` (default `jina-reranker-v2-base-multilingual`) clients — empty-key constructors fall back to `COHERE_API_KEY` / `JINA_API_KEY`, `with_base_url`/`with_model` configure them, and the HTTP clients are proxy-bypassing like the loopback-safe provider clients. `rerank_async(reranker, query, results, top_n)` scores each candidate, reorders by score and truncates; the shared response parser places each provider result back at its original index (provider order is not guaranteed), ignores out-of-range indices instead of panicking, and turns a malformed body into a scoring error. Verified fully offline with a fake reranker and response-body fixtures (no network).
- **Parent-document and sentence-window retrieval** (`lc-rag`): `ParentDocumentRetriever` (match small chunks, return the parent block to the model) is promoted from prototype to the public API, joined by the new `SentenceWindowRetriever` (match on a single sentence, then return its surrounding sentence window) — the two classic "match small, feed big" RAG strategies, both re-exported from the crate root.
- **First-class late-chunking injection** (`lc-rag`): the 0.23 late-chunking glue was a side path the main index could not ingest. `UnifiedHybridIndex::add_late_chunked_document(document, &[LateChunk])` plus `InMemoryChunkedDocumentStore::add_parent_with_chunks` register pooled token-level chunks under deterministic `{parent_id}::{segment}` ids on **both** the BM25 and vector legs, so fusion still merges them into one parent. A regression runs the real `late_chunk` → inject → `retrieve` path.
- **Supervisor — one-level sub-agent recursion** (`lc-agents`): alongside Sequential / fan-out-fan-in / review, the new `orchestrator::supervisor` (`Supervisor`, `SupervisorNext`, `SUPERVISOR_FINISH`, `parse_supervisor_decision`, `supervisor_envelope`) routes dynamically: each round hands a routing LLM the envelope `{objective, workers, round, all prior worker results}`; it delegates with `{"next":"<worker>","task":"..."}` or closes with `{"next":"FINISH","answer":"..."}` (JSON preferred, a `<<<NEXT>>>` delimiter fallback mirrors the review-verdict parser). The single chosen worker runs as a fresh `AgentTask` with its own executor, budget, cost tracker, interrupts and checkpoint; only its text output folds back into the scratchpad, so routing is genuinely data-driven. `max_rounds` is bounded (0 clamped to 1) and unknown workers, round exhaustion, an empty worker table and worker failures are explicit errors carrying the worker name and round; the parent task's expected-output/allowed-tools contract and `trace_id` propagate through delegation. 13 hermetic tests (mock router/workers, no network).
- **Eval regression loop: trace → golden → one-command scoring** (`lc-testkit` + `lc-evaluation`, N2): the record/replay harness and the scoring framework were previously disconnected. `golden_dataset(&[RecordedExchange])` / `golden_dataset_from_file(path)` strictly convert recorded traces into eval `Example`s — input is the **last** human message in the request history, reference is the recorded response text (empty after trim is an indexed error; pure tool-call responses do not score), and contexts are the non-empty tool observations in occurrence order, so RAG traces feed the RAGAS evaluators directly; `write_golden_jsonl` exports a JSONL consumable without testkit. `ReplayPredictor` implements `lc_evaluation::Predictor` over a FIFO `ReplayProvider`, and `replay_golden_from_file(path, strategy)` returns `(Dataset, ReplayPredictor)` for a zero-network, zero-key scoring run that reproduces recorded references exactly. On the gate side, `compare_reports(baseline, candidate, tolerance) -> ReportComparison` (pure, no I/O, so reports serialized on different machines still compare) emits per-evaluator `MetricDelta`s, flags `delta < -tolerance` regressions (tolerance clamped to ≥ 0, boundary inclusive to absorb judge noise), does not silently hide evaluators present on only one side (`added`/`dropped`), and renders a CI table with `REGRESSION` markers; one comparison path covers pointwise, RAG and pairwise win-rate evaluators since all means land in `Report.summary`. 6 compare unit tests + 6 end-to-end hermetic tests including a wrong-candidate run that turns the gate red.

### Changed

- **The two "resume" mechanisms converge onto one** (`lc-agents`, #2): agent approval on the graph path is now a graph interrupt — `lc_agents::graph_approval::ApprovalGate` suspends with an `InterruptRequest` payload `{kind:"tool_approval", tool, command}`, and a serializable `ApprovalDecision` (`Allow` / `Deny { reason }` / `Modify { arguments, note }`) is fed back through `resume_with_value` into the same node: Allow/Modify execute the tool **exactly once**, Deny skips it with no side effect, and sequential multi-tool approval cascades from one tool's interrupt to the next's. The graph checkpointer is the only persistence on this path (the separate `ResumeStore` is not used there; `FileCheckpointer` provides cross-process resume), collapsing the old diverging `approval`/`resume` vs checkpoint concepts. The `ResumeStore`/`FileResumeStore` machinery remains for the non-graph executor path.
- **Parallel tool-call semantics made explicit and regression-locked** (`lc-agents`, N3): one model response carrying N native tool calls already executed concurrently on both paths — invoke (`join_all` bounded by the executor-wide semaphore, default 8) and stream (local semaphore; `ToolStart` emitted in action order) — with results zipped back into `intermediate_steps` in action request order regardless of completion order, per-tool errors softened to observations while guard rejections still hard-fail. `AgentExecutorBuilder::with_max_concurrency` now documents all of this, and a new `tests/parallel_tool_calls.rs` uses two tools sharing `Barrier(2)` (a serial execution deadlocks, caught by a 15s timeout) to prove true concurrency and strict A-before-B observation ordering on both invoke and stream.
- **Release hygiene**: all 23 crates and their 107 internal path-dependency requirements bumped to 0.24.0 in one audited pass (third-party requirements untouched); whole-workspace `cargo doc` under `RUSTDOCFLAGS=-D warnings` surfaced and fixed four broken intra-doc links in new v0.24 modules (`lc-rag` neural rerank, `lc-agents` graph approval/resume) that per-crate doc checks had missed.

### Fixed

- **UTF-8 byte-slice panics on CJK/emoji responses (three sites)** (`lc-core`, `lc-providers`, F1): the structured-output `PartialJsonParser::finalize` (runs at the end of every streamed structured response), the non-streaming deserialize-failure branch in `structured_output/extract.rs`, and the Gemini SSE parse-failure log all truncated with `&s[..min(200, len)]`, which panics ("not on a char boundary") when the cut lands inside a multibyte character — the Gemini one ran inside a spawned stream task and silently killed the producer. A new MSRV-safe shared helper `lc_core::text::truncate_at_char_boundary(&str, max_bytes)` replaces all three (`str::floor_char_boundary` is only stable at 1.91, while CI lints on 1.85), with 4 boundary unit tests, a doctest, and non-ASCII regressions through all three paths.
- **Ollama truncated streams returned partial output as a full answer** (`lc-providers`, F2): Ollama was the only chat provider without a terminal-marker check; early EOF on the byte stream completed successfully with partial content. `OllamaError` gains a `#[non_exhaustive] StreamInterrupted(String)` variant and the parser now tracks `saw_terminal` (`[DONE]` / `choice.finish_reason`), erroring before EOF without it — the same contract OpenAI/Azure/Anthropic/Gemini already had.
- **SSRF IPv6 table missed NAT64 and IPv4-compatible ranges** (`lc-core`, F3): `is_private_ipv6` did not cover `64:ff9b::/96` (standard NAT64) or `::/96` (IPv4-compatible), so a privately-embedded v4 such as `64:ff9b::7f00:1` (127.0.0.1) or `::7f00:1` bypassed the "complete private-range table" claim — behind a NAT64 gateway that reached internal services and cloud metadata endpoints. The low 32 bits are now decoded via `embedded_v4()` and revalidated through the IPv4 private-range table (`64:ff9b::808:808` = 8.8.8.8 stays public).
- **Unbounded response body → memory DoS** (`lc-tools`, `lc-core`, S1): the URL-fetch tool buffered the entire response with `response.text()` before truncating to 50 KB, with only a 30 s wall timeout — an attacker-controlled URL could stream unlimited data inside the window. Fetching now goes through a shared `read_body_bounded` helper that reads `bytes_stream()` against a `content_length()` pre-budget and aborts **mid-read** at the hard `MAX_FETCH_BYTES` cap; the guarded fetch/loader paths share it.
- **SQL tool denylist gaps** (`lc-tools`, S2): the regex heuristic blocked multiple statements and comments but not `load_extension` (arbitrary local file read / code-loading RCE), `readfile`/`writefile`, or `pragma`, and had no special case for `sqlite_master` introspection. All three function families are now explicitly refused, single-statement execution is enforced, and the schema-introspection table is special-cased.
- **Rule-of-two gate never armed for tools that ingest untrusted content** (`lc-tools`, `lc-guardrails`, S3): `URLFetchTool`, `HTTPTool` and the web scraper carried the default all-false `ToolRiskProfile`, so even with two other risk factors armed the approval gate could not fire for web-ingest tools. They now report `untrusted_input = true`.
- **`submit_task` silently dropped tasks under lock contention** (`lc-langgraph`, R1): the dynamic task inbox used `try_lock()` and threw the task away on contention with no signal. It still never blocks, but contention now returns a named `GraphError::ExecutionError` refusal ("task refused, not silently dropped") so callers can retry.
- **Near-zero guards that could never fire** (`lc-core`, `lc-rag`, R2): the vector-normalization guards in `math.rs` and `mmr.rs` compared against `f64::EPSILON` (~2.2e-16) — a scale real vectors never reach, making the "near-zero protection" cosmetic. The threshold is rescaled to a meaningful 1e-8.

## [0.23.0] - 2026-09-14

"Trust" release: make "it installs, it compiles, the docs build, the providers are truthful" machine-guaranteed rather than manual. All 23 crates uniformly bumped to 0.23.0; MSRV stays 1.85 (default features) with local-model features documented as needing rustc ≥ 1.88. Evidence per item: `docs/internal/v0.23.0/EXECUTION_PLAN.md`; release steps: `docs/internal/v0.23.0/RELEASE_CHECKLIST.md`.

### Added

- **Release discipline gates** — `scripts/publish-crates.sh` hard-refuses any non-CI, non-dry-run local publish (exit 2), and the CD pipeline gained a `verify-docs-rs` job that watches docs.rs until the first build line reports succeeded before the release is declared green. MCP caching: Anthropic per-breakpoint cache TTL (`AnthropicConfig::with_prompt_cache_ttl`) and strict `tool_choice` literals (`auto|any|required|none`) now hit the correct wire shape; OpenAI/Compatible layer maps `reasoning` usage tokens end-to-end (top-level and nested), parses `refusal`, and keeps reasoning out of `content`.
- **Offline provider test cassettes** (`lc-providers`): 13 recorded loopback fixtures covering Anthropic/OpenAI non-stream, stream, thinking+tool_call, cache usage, and error/truncated-stream paths — no API key, no network. The retry default client now `.no_proxy()`, closing the Clash/127.0.0.1 proxy-hijack flakiness on loopback.
- **OTel GenAI semconv aligned to the 2026 registry** (`lc-callbacks`, `lc-agents`, `lc-mcp`): `cache_creation` → `cache_write` (both provider spellings accepted); agent root runs classified `gen_ai.operation.name="invoke_agent"`; tool child runs carry `gen_ai.tool.description` and — when a provider tool-call id exists — `gen_ai.tool.call.id`; opt-in `gen_ai.tool.call.arguments/result` payloads and the new `gen_ai.client.inference.operation.details` event (`OtelHandler::with_tool_payloads(true)` / `with_operation_details_event(true)`), both truncated at 2048 chars. Legacy per-message events stay on by default. lc-mcp gained feature-gated `tools/call` client spans (`McpInstrumentation`; `opentelemetry` cargo feature): CLIENT-kind spans named `tools/call {tool}` with `mcp.method.name`, `gen_ai.operation.name="execute_tool"`, `mcp.protocol.version`, `mcp.session.id` (streamable only), `network.transport`, and `error.type` (`-32603`-style JSON-RPC codes / `tool_error`) on failure.
- **MMR diversity reranking + weighted hybrid fusion** (`lc-rag`): a pure `mmr(candidates, λ, k)` greedy selector and `UnifiedHybridIndex::retrieve_mmr(query, cand_k, k, λ)` post-processor (pool-internal relevance min-max normalization keeps λ comparable to the cosine term), plus `FusionMode::Weighted { bm25_weight, vector_weight }` linear fusion (per-leg min-max normalized) alongside RRF (still the default).
- **Late-chunking end-to-end glue** (`lc-rag`): `late_index_in(&vector_store, &embedder, parent_key, text, &config)` closes "one token-level pass → pooled chunks → into any `VectorStore`", with a runnable offline `late_chunking` example.

### Changed

- **CI feature matrix** (`cargo-hack`): every gate-controlled crate is covered per-feature and the facade by a depth-2 feature powerset; docs are built workspace-wide (default and all-features) under `RUSTDOCFLAGS=-D warnings`. This fixes a long-standing `--each-features` typo that meant the feature-matrix job had never actually run.
- **MSRV declared per-package** via `[workspace.package] rust-version = "1.85"` (the old `[workspace] rust-version` key was a no-op warning); local-model features' higher floor is documented in the facade README and CONTRIBUTING.
- **Dependency double-stack collapsed** (`lc-vector-stores`): `qdrant-client` pinned `~1.18` drops the whole second HTTP/gRPC stack — reqwest is now single-version 0.12.28, tonic 0.12.3, prost 0.13.5; `Cargo.lock` shrank ~197 lines. The remaining duplicates are upstream transitive clusters gated by MSRV 1.85 and explicitly accepted.
- **`AgentExecutor` split for maintainability** (`lc-agents`): the 1729-line `engine.rs` slimmed to 1050 by moving the streaming executor into `executor/stream.rs` (705 lines, byte-identical move, public API unchanged; a compile-time interrupt list — not dynamic `interrupt()` — is still the mechanism, with dynamic interrupt/state-history on the 0.24 roadmap).
- **Code style policy hardened in CONTRIBUTING**: new error types must use `thiserror`; new async traits use native RPITIT / `trait_variant` (`#[async_trait]` only for `dyn`-safety) — the 0.22.4 `local-embeddings` dual-style compile failure is the cited precedent.

### Fixed

- **Zero production `.unwrap()`** (audited across tracked `src/`): external-input paths use `?` or graceful fallback, poisoned locks recover, invariant panics carry an `// INVARIANT` comment and descriptive `expect`. Two real bugs were caught and fixed along the way: session-id nibble decoding in the MCP streamable HTTP server and the longest-keyword-match condition in router chains (`is_none_or`).
- **`plan(.., None)` traces lost in nine workflows** (`lc-agents`): CRAG, AdaptiveRAG, DeepResearch, PlanExecute planner/replan, and the streaming agent invoked their planning LLM calls with no `RunnableConfig`, so the most token-expensive calls emitted no `on_llm_start`/`on_llm_end` and joined no OTel trace. Each now routes through a per-run config (new `*_with_config` entry points, old ones delegate to `None` — zero behavior change).
- **axum 0.8 SSE retry frame**: the `retry: 3000` (no space) assertion no longer matched axum 0.8's `retry: 3000`; the test accepts both legal spellings.

## [0.22.4] - 2026-09-13

Security, correctness and breadth release closing an audited defect track (A1–A18) and a 13-item capability track (B1–B13). All 23 crates are uniformly bumped to 0.22.4; MSRV stays 1.85. Remote sandbox execution was explicitly excluded from this release. Full evidence per item: `docs/internal/v0.22.4/EXECUTION_PLAN.md`; publish topology: `docs/internal/v0.22.4/RELEASE_PROPOSAL.md`.

### Security

- **SSRF hardening with DNS-rebinding closure** (`lc-core`, `lc-rag`, `lc-tools`, `lc-providers`): the private-range table is completed per RFC 6890/5735/7913 (CGNAT 100.64.0.0/10, benchmarking 198.18.0.0/15, IPv6 special ranges), and **every** resolved address must be public. `guarded_get` resolves the hostname once, validates all answers, then pins the validated addresses for the actual connection via reqwest's per-client `resolve_to_addrs` (the URL host is unchanged, so `Host` and TLS SNI are preserved) — the previous resolve-check-then-resolve-again TOCTOU window is closed. Redirects are disabled at the transport layer and followed manually: each hop is re-resolved, re-validated and re-pinned, so a redirect to an internal address is rejected. A new `guarded_post_json` applies the same single-hop treatment to JSON POSTs (previously the HTTP tool posted over an unpinned client). The sitemap, web-scraper and HTML loaders previously used bare `reqwest::get` with no private-IP check, no redirect policy and no size cap — they now route through `guarded_get` with a timeout and stream the response body through a hard 1 MiB cap checked after every chunk (oversize is an error, not silent truncation). Provider-side media URL normalization and the Whisper audio fetch route through the same guarded entry point (A3, A5).
- **API-key redaction** (`lc-providers`): nine provider configs (`openai`, `deepseek`, `moonshot`, `qwen`, `zhipu`, `mistral`, `gemini`, `cohere`, `azure`) no longer derive `Debug`; hand-written impls render `api_key` as `****`, matching the chat-layer masking (A13).
- **MCP authentication is fail-closed** (`lc-mcp`): the built-in `JwtIssValidator` accepted self-forged tokens because the signature segment was ignored — validation now requires a real verifier (JWKS/introspection callback); the assertion-only use is explicitly named and `doc(hidden)` with a strong warning. Tool execution defaults to deny unless a sandbox/authorization policy is declared per server, `connect_with_auth` is wired through the connection manager/gateway, and a per-call authorization hook gates execution. Bearer comparison is constant-time, and circuit-breaker success counts only come from real request successes, not local connect actions (A15, A16, A17).

### Fixed

- **Splitter stack overflow** (`lc-shared`): `RecursiveCharacterSplitter::new(0, ..)` recursed forever because a single character is always larger than the limit. The chunk size is floored at 1 and an exhausted separator list hard-splits on characters instead of recursing (A1).
- **`RunnableParallel` orphaned tasks** (`lc-core`): concurrency was unbounded (`tokio::spawn` ignored `max_concurrency`) and the first error returned while the remaining tasks detached and kept running (a dropped `JoinHandle` only detaches). Results are now collected through a semaphore-bounded spawn set joined in full: the first error is returned only after every in-flight step has finished, so no background work is orphaned (A2).
- **BM25 ranking formula** (`lc-rag`): reranking applied the length-normalized denominator twice and had no IDF term, so common words dominated. It now computes the standard `Σ idf(q)·tf·(k1+1)/(tf + k1·(1−b+b·|d|/avgdl))` with `idf=ln((N−n+0.5)/(n+0.5))`; hand-computed corpus fixtures pin the scores (A4).
- **Document embeddings used the query encoder** (`lc-rag`): the unified hybrid index called `embed_query` for document chunks, putting asymmetric dual-encoder backends in mismatched semantic spaces. Indexing uniformly uses `embed_documents`; only retrieval uses `embed_query` (A6).
- **`parent_id` reverse-parsing** (`lc-rag`): parent lookups reconstructed the parent by splitting chunk ids on `"::"` by convention, corrupting links whenever an id itself contained the separator (e.g. `"ns::parent::id::3"` collapsed to `"ns"`). The hybrid retrieval path authoritatively reads `document_store.get_chunk(chunk_id).parent_id`, and the chunked-BM25 parent grouping now groups matched chunk slots through the index's authoritative `parent_to_leaves` map (leaf chunks emitted in document order) — no workspace code splits chunk ids to recover parents anymore (A7).
- **Dynamic FanOut branches silently dropped** (`lc-langgraph`): `invoke_dynamic` executed only `targets[0]`; it now finds fan-out targets, executes all branches and merges parallel states, matching `invoke` semantics (A8).
- **Dual-form streaming errors** (`lc-agents`): the same stream channel previously emitted both `Ok(StreamEvent::Error)` and terminal `Err(AgentError)` depending on error source; termination semantics are now unified so consumers handle one error signature (A9).
- **Non-reproducible LLM cache keys** (`lc-agents`): random `HashMap` iteration order in the cache-key serialization made cross-run cache hits effectively impossible; inputs are now deterministically ordered before hashing (A10).
- **Tool lookup and ToolStart ordering** (`lc-agents`): tool resolution is a precomputed `HashMap` instead of O(n) scans, and streaming emits `ToolStart` only after the budget gate admits the call (no orphan start events) (A11).
- **Truncated streams accepted as full answers** (`lc-providers`): OpenAI and Anthropic streams that closed before the terminal marker (`[DONE]` / `message_stop`) silently completed with partial output. Missing terminal events now surface a "connection closed before terminal event" error (A12).
- **Non-idempotent retry boundary documented** (`lc-providers`): the chat retry policy documents and narrows the distinction between connection-establishment failures (safe to retry) and post-delivery disconnects (no retry; possible double billing) (A14).
- **Agent planning rounds were invisible to callbacks and traces** (`lc-agents`, A18): the LLM call made inside every `plan`/`plan_stream` round was invoked with `config = None`, so the most token-expensive calls of an agent run fired no `on_llm_start`/`on_llm_end`, joined no RunTree, and appeared nowhere in the OTel trace tree (tool callbacks and token-usage metrics still worked — the latter through a separate channel). The executor now builds a per-run config carrying its callback manager and trace-linkage metadata and passes it into planning; ReAct and function-calling agents forward it verbatim to `chat`/`stream_chat`. A run configured without observers passes `None`, preserving the previous behavior exactly.

### Added

- **Official MCP transport interoperability** (`lc-mcp`, B1): official-track **stdio** (`StdioMcpClient`) and **Streamable HTTP** client/server (`StreamableMcpClient`, `MCPServer::serve_streamable_http`) — session lifecycle (`Mcp-Session-Id`, 202 notifications, 400/404/405/406/415/401 status matrix), JSON/SSE content negotiation, one-shot invalidate/retry and the OAuth 2.1 challenge flow (RFC 9110 parser, RFC 9728/8414 metadata discovery). The missing `ping` handler (which broke official-SDK keep-alive) is implemented. Verified 4/4 against the official TypeScript 1.30.0 and Python SDKs.
- **Durable LangGraph checkpointers** (`lc-langgraph` + `lc-sessions`, B2): SQLite (`rusqlite` bundled, WAL), Postgres (`tokio-postgres`, parameterized) and Redis (atomic CAS Lua script) backends behind opt-in `checkpoint-sqlite/-postgres/-redis` features, with optimistic-concurrency `update_state(id, state, expected_version)` (`CheckpointVersionConflict`), cross-process resume and time-travel replay; Memory/File checkpointers gained the same CAS semantics.
- **Unified cost / budget / usage tracking and dynamic model catalog** (`lc-core` + `lc-agents`, B3): `ModelPrice`/`PricingTable` (provider+model keys, blended 0.75-input/0.25-output routing price), shared `CostTracker` with run/session scopes and optional metrics sink, JSON-fetchable `ModelRegistry` of `ModelInfo` capabilities/prices driving `RouterLLM::LowestCost`, and agent-level USD budget gates (`BudgetConfig.max_cost_usd`, `BudgetExceeded::Cost`) on both invoke and stream paths.
- **Two-tier semantic memory** (`lc-memory` + `lc-agents`, B4): a `MemoryStore` trait with namespace isolation, `ShortTermMemory` FIFO plus importance/access/age-decayed `LongTermMemory` (`0.7·sim + 0.15·recency + 0.15·importance`), promotion policy with upsert merging, injectable clock and scorer, plus an LLM fact extractor that runs in a detached task after the final answer (default off).
- **Provider expansion and 2026 model catalog** (`lc-providers`, B5): one generic `OpenAICompatibleChat` covers any base_url endpoint (keyless vLLM/LM Studio/SGLang/Ollama/internal gateways included — no `Authorization` header is sent without a key), with `GroqChat` / `OpenRouterChat` / `XaiChat` presets, env constructors and attribution headers. Catalogs refreshed for GPT-5 / Claude 4.x / Gemini 3 / Grok 4 / Qwen3 / Kimi K2 class models. Bedrock/Vertex deferred (escape hatch documented: their OpenAI-compatible endpoints).
- **Hosted tools** (`lc-tools`, B6): `HostedSearchTool` with pluggable Tavily / Serper / Exa backends (redacted-key Debug, score normalization, canonical-URL dedup), and an opt-in `browser-cdp` feature exposing a CDP browser tool (navigate / extract_text / extract_links / metadata over raw WebSocket, SSRF-gated targets, no TLS stack added).
- **Multimodal inputs, vision embeddings, image-text RAG** (`lc-schema` / `lc-providers` / `lc-embeddings` / `lc-rag`, B7): `VideoContent` and a unified `MediaPart`/`Modality` borrowed view; per-provider request mapping for OpenAI/Azure (image/audio/video/file blocks), Anthropic (image + inline PDF; unsupported modalities explicitly dropped), Gemini (inline/fileData) and Ollama; a `VisionEmbeddings` trait (`ImageInput`) with Cohere Embed v4 and DashScope multimodal backends plus a mock; `MultimodalChunker` and `MultimodalRetriever` store image and text documents in one vector space with modality filters and image-to-image retrieval.
- **SSE for web clients** (`lc-agents`, B8): HTTP-framework-free SSE frame/event core (stable named events, monotonic ids, keep-alives, resume-Id frame suppression, drop-cancels-the-run) plus an opt-in `sse-server` axum implementation (`GET`/`POST /agent/stream`, loopback-scoped CORS) and a deployable example.
- **Eval→trace loop, RAGAS, OTel GenAI semconv** (`lc-evaluation` / `lc-callbacks` / `lc-observability`, B9): RAGAS `ContextPrecision` / `ContextRecall` / `AnswerRelevancy` evaluators with per-item failure isolation; `Report.run_id` propagation into `RunnableConfig` trace metadata; JSONL/table batch export; an OTel handler rewritten to GenAI semantic conventions with an opt-in `otlp` feature (HTTP/JSON exporter pipeline, no native TLS).
- **Hierarchical GraphRAG via Leiden** (`lc-rag`, B10): deterministic weighted modularity Leiden (fast-local / guaranteed refinement / aggregation, seeded SplitMix64 ordering) replaces the label-propagation/"tier" approximation, with recursive hierarchy detection (intra-community edges become self-loops at coarser levels), BASE/ROLLUP community summaries, and level-aware global/hybrid query modes (`GlobalLevel::Coarsest/Level/All`, `GlobalAt(k)`/`HybridAt(k)`).
- **Guardrails: output schema rail, PII redaction, streaming enforcement** (`lc-guardrails`, B11): `SchemaOutputGuardrail` (dependency-free JSON Schema subset covering schemars 1.x output — refs, types, items, enum/const, oneOf/anyOf/allOf, bounds; partial-JSON-aware streaming that blocks only on settled contradictions) and `PiiRedactionGuardrail` (email/phone/national ID/Luhn-checked card/IPv4 with ordered scanning and a streaming hold-back buffer so identifiers split across chunks never appear).
- **Prompt version registry** (`lc-prompts`, B12): `PromptRegistry` with namespace/version/SHA-256 content hashing, append-only immutable versions, `VersionSpec` (latest/number/hash-prefix) addressing, text-ref parsing (`ns@3`, `ns@hash:…`), ambiguity/missing errors, and rollback that republishes historical content as a new version.
- **Latency-aware routing, per-model rate limiting, budget circuit breaker** (`lc-core` RouterLLM, B13): `RoutingStrategy::LatencyWeighted(beta)` weights candidates by measured EMA latency (untried slots optimistically share the best observed latency; deterministic SplitMix64 draw, no new dependency); per-slot `ModelRateLimit` admission gates (sliding-window semaphore replenished by per-acquisition timers, FIFO waiter queue, `max_queue` fast rejection, bounded wait timeout, concurrency permit held across the whole streamed body); and a shared `RouterBudget` with atomic USD/token accounting that skips paid projections once tripped while leaving free/unpriced fallbacks reachable. New `RouterError::RateLimited` / `BudgetExceeded` variants walk the existing fallback chain.

### Changed

- **`BaseAgent` trait signature — breaking for implementors** (`lc-agents`, A18): `plan` and `plan_stream` take a new final parameter `config: Option<&RunnableConfig>`. Downstream `BaseAgent` implementations must add the parameter and forward it to the model call; the default `plan_stream` forwards it to `plan`. Callers using `AgentExecutor` are unaffected (the executor supplies the config itself).
- **SSRF helper API reshaped** (`lc-core`, `lc-tools`, `lc-providers`, A3/A5): `lc_core::ssrf::guarded_get(url, check_ssrf, timeout)` replaces the previous client-bearing signature (resolve-once, all-answers validation, IP pinning, manual per-hop redirects) and `guarded_post_json(url, body, check_ssrf, timeout)` is new. `URLFetchTool` and the extended `HTTPTool` no longer cache a `reqwest::Client` — their (private) field sets shrink to the allow-private flag and timeout — and the URL-fetch tool's custom `LangChainRust/0.1 (URL Fetch Tool)` User-Agent is dropped in favor of reqwest's default. Provider-side chat media (image/audio/file URLs in messages) and the Whisper audio fetch now also resolve and connect through the same guarded entry point. `url_points_to_private_ip` (resolve-and-check, no pin) remains for the CDP browser tool's WebSocket pre-flight check.
- **GraphRAG configuration** (`lc-rag`, B10): the pseudo `community_size_tiers` settings are replaced by `leiden_resolution` (default 1.0), `leiden_seed` (default 42) and `max_community_levels` (default 3).
- **Streaming guardrail trait** (`lc-guardrails`, B11): `StreamingOutputGuardrail::validate_chunk` now takes a `ChunkContext { token, window, full }` (raw token, sliding probe window, full raw accumulation) and a terminal `flush()` hook distinguishes clean hold-back release from real rewrites; downstream rails observe the previous rail's rewritten token while detection always runs on raw context. This is a trait-level signature change for implementors (the workspace contained the only implementations).
- **Facade naming** (`langchainrust`): the new router budget error is exported as `RouterBudgetExceeded` because `BudgetExceeded` is already occupied by the agent executor's enum; the in-crate type name in `lc-core` is unchanged.

### Notes

- **MSRV remains 1.85** (verified with a clean minimal toolchain for the new checkpoint drivers); resolver "3" keeps transitive dependencies at 1.85-compatible versions.
- Online-only tests stay `#[ignore]`d behind environment variables; offline suites are fully green.
- The known 8-RUSTSEC audit red status (advisories whose fixes require rustc beyond 1.85) and the historical hardcoded test keys remain accepted per project decision; remote sandbox execution is not part of this release.

## [0.22.1] - 2026-09-10

Non-breaking feature release adding nine agent-safety / durability / observability capabilities from the §S8 plan. Everything new defaults **off** (zero behavior change for existing callers). Planned as **0.22.1** to avoid a semver-breaking re-vendor of the 0.22 line. Implementation notes in `docs/internal/v0.22.1/EXECUTION_PLAN.md`.

### Added

- **A1 — Spotlighting delimiting** (`lc-agents` + `lc-guardrails`): the agent loop wraps untrusted tool output in `<untrusted_data>…</untrusted_data>` before it enters the intermediate steps, so the model reads tool results as delimited data. Opt in via `AgentExecutor::with_tool_spotlight(true)`; markers mirrored in `lc-agents` (the dependency points the other way), parseable with `lc_guardrails::spotlighting::unwrap`.
- **A2 — Rule of Two** (`lc-core` + `lc-agents` + `lc-guardrails`): `lc_core::tools::ToolRiskProfile` carries three risk properties (**u**ntrusted-input / **s**ensitive-access / **s**tate-changing); when all three are armed, `execute_tool_inner` blocks the tool before execution and feeds the loop a rejection observation. Opt in via `AgentExecutor::with_rule_of_two(true)`; the triage logic is exported from `lc-guardrails` (`rule_of_two::triage`) for external reuse.
- **B1 — Prompt caching passthrough** (`lc-providers`): cache hits/statistics are surfaced and propagated on supported providers.
- **C1 — File-backed memory** (`lc-memory`): deterministic, path-sandboxed `FileMemoryStore` where each memory is a real inspectable `NAME.md` file (view/create/write/append/str_replace/rename/delete/list), rejecting traversal/reserved-name escapes. `lc-agents` mounts the same store as a `BaseTool` via `AgentExecutor::with_memory_tool(root)`.
- **C2 — Context editing** (`lc-agents`): `CompactionStrategy::ClearToolUses` clears the observations of old tool-steps to a placeholder while keeping every step (no history is dropped, no action is orphaned; idempotent).
- **C3 — Memory decay / forgetting** (`lc-memory`): TTL + importance-aware decay layered on the file store.

### Added (observability / cost)

- **E1 — Eval cost meter** (`lc-evaluation`): `PriceBook` (configurable USD per-1M-token rates, exact-match model keys) + `TokenUsage` / `OverallCost` ledger; `Predictor::report_token_usage()` (default `None`, additive). The eval `Report` carries `.cost`.
- **E3 — cost.usd + agent spans** (`lc-callbacks`): `TraceSpan` auto-estimates `cost` from tokens + gen-ai model on end when not set; `aggregate_cost(spans)` rolls up a chain/agent run's USD cost. TLS install snippets updated to `0.22.1`.

## [0.22.0] - 2026-09-09

2026-alignment release across three protocol surfaces: **MCP goes stateless single-track** (breaking), **Sessions are rewritten around event sourcing** (old manager deprecated), and **A2A upgrades to spec v1.0.1** (multi-transport cards + signing). All 23 crates are uniformly bumped to 0.22.0. See the migration guide (`docs/internal/v0.22.0/MIGRATION.md`) for code-level mappings.

### Removed (breaking — MCP)

- **Legacy handshake MCP track** (`lc-mcp`): `MCPClient`, `MCPConfig` (stdio + SSE), the `SseTransport` / `StdioTransport` / `InMemoryTransport` transports, the `MCPTransport` trait, `MCPEvent` / `subscribe_events`, and the streaming push surface (`ToolStream` / `PartialContent` / `stream_tool_call` / `subscribe_tool_stream`, `MCPServer::publish_partial` / `subscribe_partials` / `serve_sse`) are **removed in this version** (user directive: single-track, not dual-track + feature gate). The 2026-07-28 model makes every request a self-contained JSON-RPC HTTP POST. `serve_stdio` remains (protocol-agnostic line framing for external hosts like Claude Desktop / Cursor). See *Added* for the stateless replacements and the migration path.

### Added

- **MCP stateless track** (`lc-mcp`):
  - `StatelessTransport` — pure HTTP POST per request, tagged with `Mcp-Method` / `Mcp-Name` routing headers (gateways can route and throttle without parsing the body), 401 → `-32001`.
  - `StatelessMcpClient` — no handshake, infallible construction, self-contained `_meta` (`RequestMeta` carries protocol version `2026-07-28` + client identity + optional `requestState`). `list_tools` / `call_tool` / `discover` / `send`.
  - **MRTR** (multi-round tool request): on `input_required { requestState, questions }` the client collects answers via a `MrtrAnswerProvider` and resends the original request with the continuation token (answers travel as `params.mrtr_answers`); bounded by `MrtrConfig { max_round_trips }` (default 3, `-32003` on exceed).
  - **OAuth 2.1-style auth**: `TokenValidator` trait + `StaticBearerValidator` + `JwtIssValidator` (iss + exp claims; signature verification wired to your IdP/JWKS); client side `connect_with_auth(url, AuthScheme::Bearer(..))`.
  - **Per-method client rate limiting**: `MethodRateLimiter` keyed by the `Mcp-Method` header; a hit returns `-32002` with zero network round trips.
  - **`MCPServer::serve_http(listener)`** — deploys the server as a stateless HTTP service (replaces the removed SSE server); `server/discover` handler for capability queries without `initialize`.
  - New example `mcp_http_server` (replaces `mcp_sse_server`).
- **Sessions event sourcing** (`lc-sessions`): the session is an append-only event log; history is a projection.
  - `SessionEvent` / `EventPayload` (`SessionCreated` / `UserMessage` / `AssistantMessage` / `ToolCall` / `ToolResult` / `Snapshot` / `Metadata`), turns as first-class `Turn` units.
  - `EventStore` trait + `MemoryEventStore` — `append / append_batch / read / fork`, with `(session, branch, id)` idempotency keys (crash-safe: replaying a half-written batch never duplicates).
  - `EventSessionManager` — `chat` / `history` / `replay_session` / `fork_session` / turn-window context (`with_max_context_turns`, user/ai always paired, no orphan tool results) / deterministic auto-compaction (`with_auto_compaction(AutoCompaction)`, snapshot past N turns, no LLM call).
  - `project()` / `to_session()` projections with orphan-tool-result detection; `SessionCheckpoint` trait + `NoopCheckpoint` placeholder for durable checkpoints (0.23.0).
  - The legacy `SessionManager` / `SessionManagerRunnable` are `#[deprecated]` (removed in 0.23.0); existing code keeps compiling with warnings.
- **A2A v1.0.1** (`lc-a2a`):
  - `supportedInterfaces[]` — one card declares multiple `(protocolVersion, transport, url)` bindings (`AgentInterface`, `A2ATransport::JsonRpc | HttpJson | Grpc`), each optionally tenant-tagged (`with_tenant`); `is_v101()` / `negotiate(transport, client_versions)` for client-side negotiation. Old v0.3 fields retained for reader compatibility.
  - **Card signing**: `canonical_json` (RFC 8785-lite recursive key ordering) + `sign_agent_card` / `verify_card_signature` (hex signature in `card.signature`) and `sign_card_jws` / `verify_card_jws` (compact JWS HS256); alg-confusion and card/token mismatch are rejected.
- **User-facing docs**: USAGE (EN/Chinese) gains MCP-stateless / sessions-event-sourcing / A2A-v1.0.1 sections; the book gains an A2A chapter and an event-sourcing sessions chapter; `docs/USAGE*` and install snippets updated to 0.22.0; `docs/internal/deployment/mcp-http-server-deployment.md` replaces the SSE guide.

### Notes

- **gRPC A2A binding deferred to 0.22.1**: tonic 0.14.6 compiles under MSRV 1.85 but its codegen needs protoc (not hermetic); HTTP+JSON and JSON-RPC bindings are independently usable.
- **Server-side idempotency window deferred to 0.22.1**: M5 verifies requestState round-tripping; a full server-side dedup cache (no side-effect replay) needs persistence semantics.
- **ES256 / full JCS canonicalization deferred to 0.22.1** (A2A signing is HS256 + RFC 8785-lite for now).
- **MSRV stays 1.85**; all 23 crates share the 0.22.0 version.
- **13 environment-gated tests** (`#[ignore]`) cover live DashScope-key flows; the hardcoded key expired (401) — un-ignore after supplying a valid key.

## [0.21.0] - 2026-09-08

Full-capability release: 2 bug fixes, 2026-tech alignment (structured output / native async trait / retry / error derive), and 8 new capabilities across RAG, agents, guardrails, embeddings and observability. All 22 crates are uniformly bumped to 0.21.0. Additive by design — existing user code upgrades without changes (one documented exception below).

### Fixed
- **`repair_partial_json` LIFO closing** (`lc-core`): the repair now closes unclosed structures with a stack (last opened, first closed) instead of "all braces then all brackets". A stream truncated at the end of an array (`{"a": [1, 2`) previously produced illegal JSON (`{"a": [1, 2}]`), failing the whole streaming structured-output path in that scenario. Regression tests cover array-at-end, object-in-array, alternating and deep mixed nesting, stray closers, and the end-to-end `push_and_parse` case.
- **fastembed batch alignment** (`lc-embeddings`): `embed_documents` now enforces the P0-1 contract — a provider row count differing from the requested batch reports `EmbeddingError::BatchMismatch` instead of silently returning mis-aligned vectors (all other providers already enforced this; fastembed was the gap).

### Changed
- **Facade `Error` derives** (`lc`): `Display` / `source()` / 40+ `From` impls are now generated by `thiserror` (`#[error]` / `#[from]`), removing ~300 lines of hand-written boilerplate. Behaviorally equivalent — the existing From/Display/source tests lock the rendering.
- **Retry hardening** (`lc-embeddings`): 429/5xx backoff now adds bounded jitter (0-25%), honors a server `Retry-After` header (seconds form, when larger, capped at `max_delay`); delay computation is a pure function (`next_backoff`) with unit tests.
- **schemars 0.8 → 1.0** across `lc-core` / `lc-providers` / `lc-tools` / `lc-agents` / `langchainrust` — zero code changes needed (usage was `schema_for!` + derive only); all schema tests pass unchanged.

### Added
- **`response_format: json_schema`** (`lc-providers`): OpenAI chat requests support engine-side constrained decoding. New `ResponseFormat` / `JsonSchemaSpec` types, `OpenAIConfig::with_response_format`, and `OpenAIChat::with_json_schema_output::<T>()` which generates the schema via schemars and normalizes it for strict mode (`make_strict_schema`: `additionalProperties: false`, all properties required). The tool-based `with_structured_output` path is unchanged; the local `PartialJsonParser` remains the fallback for providers without json_schema support.
- **Contextual Retrieval** (`lc-rag`): `ContextualEnhancer` — index-time LLM-generated context per chunk (Anthropic-style, ~49% fewer retrieval failures). Bounded concurrency, idempotent re-runs, fail-open on LLM errors (indexing never blocks). Context stored in metadata (`contextual_context`) for auditability.
- **Semantic cache** (`lc-rag`): `CachedRetriever` + `SemanticCacheCore` — lexical (exact) hits preferred, semantic hits via cosine threshold (default 0.95), FIFO eviction, optional TTL, `k`-aware result sets, explicit invalidation on `add_documents`.
- **Late chunking** (`lc-embeddings` + `lc-rag`): new optional `TokenLevelEmbeddings` capability trait (one vector per token + byte spans) and `late_chunk` / `pool_tokens` tooling — embed the whole document token by token, pool along chunk boundaries, preserving cross-chunk references. The local ONNX path (`local-embeddings`) implements it: per-token rows from the 3D output tensor, [CLS]/[SEP]/padding excluded via the shared keep-sequence (rows and spans aligned by construction), char offsets converted to byte spans (`char_spans_to_byte_spans`).
- **Candle backend** (`lc-embeddings`, feature `local-candle`): `CandleEmbeddings` — pure-Rust BERT-family inference (bge / Qwen3-Embedding-Mini / ...) via candle 0.11, mask-weighted mean pooling, pad-aligned batching, L2-normalized output. Local-file (`from_dir`) and hf-hub (`from_hf_hub`, cache-aware) loading; an `#[ignore]`d real-model test covers the full path where HuggingFace is reachable. Facade feature `local-candle` forwards it.
- **Engine-native hybrid fusion** (`lc-vector-stores`, feature `qdrant-integration`): `NativeHybridSearch` capability trait + Qdrant Query API implementation — multiple dense prefetch branches fused server-side (RRF or DBSF), one round trip. `scored_point_to_result` extracted as a pure mapping shared with plain search; an `#[ignore]`d integration test covers a live Qdrant. Stores without the capability report it explicitly and point to the client-side RRF fallback (`UnifiedHybridIndex`), never silently degrading.
- **Context compaction** (`lc-agents`): `AgentExecutor::with_compaction(CompactionConfig)` — trigger (`TurnCount` / `TokenCount` / `Any` / `All`) + strategy (`SlidingWindow` / `TokenBudget`), dropping the oldest whole steps (action+observation pairs never split). Off by default; same semantics on the invoke and stream paths; compactions reported in `AgentMetrics.compactions`.
- **Retrieval Rail** (`lc-guardrails`): `RetrievalRail` + `GuardedRetriever` — scan retrieved documents for prompt injection (shared pattern library with `PromptInjectionHook`), with `Flag` / `Redact` / `Drop` actions (default `Flag`), audit-sink integration, and the rail-inside-cache composition contract.
- **AI-interaction disclosure** (`lc-guardrails`): `disclose()` + `DisclosureConfig` — EU AI Act Art. 50 transparency capability routed through the audit surface; fire-and-forget.
- **Qwen3-Embedding + matryoshka** (`lc-embeddings`): the Qwen3 series (`qwen3-embedding-0.6b/4b/8b`) is registered (1024/2560/4096 default dims) and `QwenEmbeddingsConfig::with_dimensions` (32-4096) transparently carries the `dimensions` request field (validated: Qwen3 models only; other compat providers' request bodies are byte-identical).
- **OTel GenAI extensions** (`lc-callbacks`): cache / reasoning token usage attributes (`gen_ai.usage.cache_read.input_tokens`, `cache_creation.input_tokens`, `reasoning.output_tokens`) emitted when the provider reports them; retrieval spans carry `gen_ai.operation.name = "retrieve"`; `OTEL_SEMCONV_STABILITY_OPT_IN` locking documented.

### Notes
- **Async-trait pilot (S3.2)**: `TokenLevelEmbeddings` is the first trait using native `async fn` (RPITIT) with `trait_variant` for the `Send` bound — static (generic) dispatch, no boxing. Existing `#[async_trait]` traits are intentionally not migrated.
- **Progressive tool disclosure (S6.2)**: verified already delivered by lc-mcp P2-2 (namespace isolation, `tool_namespace.rs`) and P2-3 (static + dynamic layered discovery with relevance-scored JIT injection, `tool_discovery.rs`) — the 2026 context-footprint practices; no duplicate abstraction added.
- **`#[ignore]`d integration tests** (need live services / model downloads): Qdrant native fusion (`QDRANT_URL`), Candle real model (HuggingFace reachable). Unit-level contracts are covered without external services.
- **Only breaking surface** (0.x, documented): `QwenEmbeddingsConfig` gains a `dimensions` field — struct-literal constructors need `..Default::default()` or the new field.

## [0.20.3] - 2026-08-31

Fix for the v0.20.2 observability chain: custom metrics were being sent to LangSmith on the run's top-level `metadata`, which the LangSmith v2 API ignores — the keys never landed. This release moves them into `extra.metadata`, the location LangSmith actually reads.

### Changed
- **`RunCreate.metadata` → `RunCreate.extra.metadata`** (`lc-callbacks`): a new `RunExtra` payload (`#[derive(Debug, Default, Serialize)]`, `skip_serializing_if` empty) now carries custom metadata under `extra.metadata`, matching the LangSmith v2 run schema. `RunTree::with_metadata(...)` is unchanged, and `RunCreate` is a pure internal conversion type (not re-exported from the facade, no external users), so the field change is a zero-impact patch. `RunUpdate` (PATCH) is untouched. Locked in by `run_create_puts_metadata_into_extra` — serializes a `RunTree` with `with_metadata("obs", …)`, asserts the top-level `metadata` key is gone and `extra.metadata.obs` round-trips

### Notes
- **Verification (business side)**: lc-support (the only service using the LangSmith sink) upgrades to `langchainrust 0.20.3`; after deploy, a live run's metadata should read `{"ls_run_depth":0,"obs":{...}}` instead of `{"ls_run_depth":0}`. lc-mcp-server / lc-a2a-server do not use LangSmith and are unaffected

## [0.20.2] - 2026-08-31

Framework-wide, pluggable observability export. The framework previously kept metrics in-process only (`last_metrics()`, audit logs); this release adds a single export path so token usage and per-agent-run metrics can flow to any sink without coupling the core to a concrete backend.

### Added
- **`observability` module** (`lc-core`): the unified export interface — the `MetricsSink` trait (`async fn export(&self, event: &ObsEvent) -> Result<(), ObsError>`, `Send + Sync`), the `ObsEvent` payload (serde-tagged enum, `kind: token_usage` / `kind: agent_metrics`), and the `ObsError` type. `AgentMetrics` moves here from `lc-agents` (gaining `Serialize`/`Deserialize`); `lc-agents::metrics` keeps a one-line re-export, so existing paths compile unchanged. Sinks are plug-in only — the framework binds no concrete backend and stays sink-optional (`None` by default, zero behavior change)
- **`AgentExecutor` exports one `AgentMetrics` event per run** (`lc-agents`): wire a sink via `AgentExecutor::with_metrics_sink(Arc<dyn MetricsSink>)`; every terminal path (invoke, resume, stream) publishes the run's metrics through it after writing `last_metrics()`. A failing sink only `warn`s — it never interrupts the agent flow
- **`TokenTrackingLLM` exports a `TokenUsage` event per counted call** (`lc-core`): opt-in via `TokenTrackingLLM::with_metrics_sink(Arc<dyn MetricsSink>)`; exports the real usage when the provider reports it, otherwise the estimate, and stays attached across `bind_tools`/`with_temperature`/`with_max_tokens` wrappers (the sink `Arc` is shared, like `usage`)
- **New crate `lc-observability`**: concrete sinks implementing `MetricsSink`. `JsonLinesSink` (default `jsonl` feature) appends each event as one JSON line to a file; `MongoSink` (`mongodb` feature) inserts each event as a document (records keep the `kind` tag). Both surface failures as `ObsError`
- **Facade features** (`langchainrust`): `observability` exposes `MetricsSink`/`ObsEvent`/`ObsError`/`AgentMetrics` and pulls in `lc-observability`; `observability-mongodb` additionally enables the Mongo sink

### Notes
- **Known boundary — streaming token usage has no estimate fallback**: `TokenTrackingLLM` exports a `TokenUsage` event per provider-reported stream chunk; as with the internal counter, streaming still records only what the provider reports (no tiktoken fallback), while the non-streaming `chat` path falls back to the estimate
- **Mongo integration test is `#[ignore]`d**: `mongo_inserts_document` requires a running MongoDB (set `MONGODB_URI`); the JsonLines sink is fully unit-tested without external services

## [0.20.1] - 2026-08-31

### Added
- **`TokenTrackingLLM` now implements the full chat-model stack** (`lc-core`): `Runnable`, `BaseLanguageModel` and `BaseChatModel` for `TokenTrackingLLM<L>`. The token-accounting wrapper is no longer a bare wrapper you have to call `.chat()` on manually — it can be handed directly to a framework agent. Wrap a provider (`TokenTrackingLLM::new(model, counter)` or `TokenTrackingLLM::for_openai(model)`), pass it to `FunctionCallingAgent::new(...)`, and every chat the agent loop makes accumulates into the same usage `Arc`; read cumulative usage via `get_usage()` and price it with `estimate_cost(&pricing)` afterwards. `bind_tools` re-wraps the bound model into a new `TokenTrackingLLM` sharing the same `counter`/`usage` (counting survives tool-binding); `with_temperature`/`with_max_tokens` return a new tracked wrapper sharing usage. The glue `impl ... for Box<dyn BaseChatModel<Error = E> + Send + Sync>` (also `lc-core`) lets the boxed bound model satisfy the `L: BaseChatModel` bound again. Locked in by 12 unit tests in `token_counter::tracker` plus the end-to-end `crates/lc-agents/tests/token_tracking_agent.rs` (tracked LLM → `FunctionCallingAgent` → `get_usage` / `estimate_cost` / agent `last_token_usage` all populated)

### Notes
- **Known boundary — streaming counts real usage only**: `stream_chat` records only the `token_usage` the provider actually reports (typically the terminal usage chunk); there is no estimation fallback for streaming, unlike the non-streaming `chat` path

## [0.20.0] - 2026-08-28

Engineering-quality release: gate reinforcement (security static scan, scripted release gate, doc↔API reference verification) plus two feature-limit fixes. See `docs/internal/v0.20.0/EXECUTION_PLAN.md`.

### Changed
- **Tool-execution errors unified across all four execution paths** (`lc-agents`, behavior change): the sequential `invoke` single-tool path now converts a **tool execution failure** (the tool ran and returned an error) into a `[Tool execution error: …]` observation fed back to the loop — exactly as the parallel `invoke` path and both streaming paths already did — instead of hard-stopping with `Err(AgentError::ToolExecutionError)`. All four paths (invoke/stream × single/parallel) now soft-fail identically and the agent can recover on the next plan. Locked in by `crates/lc-agents/tests/tool_error_behavior.rs`: `sequential_tool_error_stays_hard` inverted to `sequential_tool_error_becomes_observation`, new `invoke_parallel_tool_error_becomes_observation`, and a four-path consistency test. **Framework guardrails remain hard:** tool permission-policy rejections, hook `Reject`, `ToolNotFound`, and the new `ToolError::ControlAbort` still propagate as `Err` from `invoke` — the agent cannot recover from them by re-planning, and softening them would defeat the guard
- **New `ToolError::ControlAbort` variant** (`lc-core`): a framework-level "refuse to perform this call" signal, distinct from `ExecutionFailed`. The handoff cycle / depth guard in `lc-agents` now returns it, so a cyclic or too-deep handoff aborts the run with `Err` instead of being softened into a recoverable observation
- **Streaming tool calls no longer dropped — `plan_stream` root-caused to the provider layer** (`lc-core` + `lc-providers` + `lc-agents`, feature fix): `StreamChunk` gains a `tool_calls: Option<Vec<ToolCall>>` field; the OpenAI and Azure SSE loops now accumulate the streaming `delta.tool_calls` fragments (id/name on the first fragment, `arguments` concatenated across fragments, keyed by `index`) and attach the **complete** tool calls to the terminal chunk (the usage chunk, or a dedicated tool-calls chunk when the stream ends without usage). The FunctionCalling agent's `plan_stream` reads them and returns `Action` / `Actions` natively — a tool-call step no longer falls back to non-streaming `plan()`, and a **mixed step** (model emits text *and* a tool call in one stream) now keeps both: the text streams out token by token, the tool call is preserved instead of being silently lost and terminating the loop early. OpenAI-compatible delegates (Zhipu / Qwen / Moonshot / DeepSeek / Mistral) pass the chunks through unchanged and inherit the fix. Providers without streaming tool-call support (Anthropic / Gemini / Cohere / Ollama / Responses) still yield `tool_calls: None`, so their tool-call steps keep the non-streaming fallback — that fallback now only triggers on `stream_chat` failure or a stream that yields neither text nor tool calls. Locked in by SSE accumulator unit tests, OpenAI SSE end-to-end tests, and `plan_stream` tests for native tool-call streaming and mixed steps

### Fixed
- **`SandboxTool` no longer pretends to be a security boundary** (`lc-tools`): the bundled `LocalSandbox` backend is a plain subprocess + timeout with no OS-level isolation, but it used to be documented as "secure / isolated code execution" with no opt-in gate. Code no longer runs until `SandboxTool::with_dangerously_allow(true)` is called (default-disabled, matching `PythonREPLTool`), and the module docs now say "convenience, not a security boundary" — untrusted code must run in a real sandbox (container / VM / WASM)
- **`whisper_transcribe` no longer SSRF-able** (`lc-providers`): `AudioContent.url` in `whisper_transcribe` used to be fetched with a plain `client.get(url)` that followed redirects and forwarded the body to OpenAI; it now goes through the shared `guarded_get` (per-hop private-IP check, redirects disabled)
- **Cohere v2 streaming actually yields text** (`lc-providers`): the stream reused the OpenAI SSE parser, whose required `id/object/created/model/choices` fields are absent from Cohere's own event format — every event failed to deserialize and the stream silently produced nothing. A dedicated Cohere parser now reads text from `content-delta` events and usage from `message-end`
- **Anthropic streaming no longer swallows mid-stream errors** (`lc-providers`): byte-read and event-parse failures were `if let Ok` (dropped silently, truncating replies); they now `log::error!` and propagate `Err`, matching the OpenAI/Azure paths
- **`remove_trailing_commas` no longer corrupts string literals** (`lc-core` + `lc-shared`): the trailing-comma remover had no string-state tracking, so a comma inside a string value followed by `}`/`]` was deleted (`{"a": "text, }"}` → `{"a": "text }"}`), silently corrupting streamed structured output and parsed tool arguments. Both copies now track in-string/escape state, with regression tests
- **Streaming agent loop stops when the consumer drops the stream** (`lc-agents`): dropping the stream used to leave the background agent task running the full loop — including executing further side-effecting tools. The stream now signals cancellation on drop and the loop observes it at iteration / tool boundaries
- **Parallel `invoke` no longer discards successful results on one guard error** (`lc-agents`): in a parallel batch, a `ToolNotFound` (or other guard-rail error) in one tool returned `Err` and threw away the results of the tools that had already succeeded; guard errors now become observations like execution errors
- **Streaming `ControlAbort` (handoff cycle / depth) hard-fails like `invoke`** (`lc-agents`): the streaming path softened every error — including the framework-level handoff-cycle guard — into a recoverable observation, so a cyclic handoff could loop forever burning quota; it now propagates `Err` as `invoke` does
- **MCP stdio transport: request timeouts and JSON-RPC id correlation** (`lc-mcp`): `request()` had no timeout (a non-responsive child hung the whole client, since the request lock was held) and accepted any response line without checking its JSON-RPC `id` (a progress notification could be consumed as the response, leaving the real response to be mis-attributed to the next request — wrong results flowing into the agent). Requests are now wrapped in the same 30s timeout as the SSE transport and `read_response_for` loops until the line whose `id` matches arrives; non-matching lines are broadcast as events
- **MCP SSE transport lock poison no longer kills the reader** (`lc-mcp`): the `pending` registry used `std::sync::Mutex::lock().unwrap()` — a panic in the lock's critical section poisoned the mutex and permanently killed the read loop; all lock sites now recover via `into_inner()`
- **A2A `GET /events` SSE stream no longer bypasses auth** (`lc-a2a`): the streaming endpoint never read the `Authorization` header, so with `with_auth_token` configured any anonymous caller could subscribe and read every task's status and output; it now validates the token like `POST /`
- **A2A `runWorkflow` is bounded** (`lc-a2a`): `workflow.steps` had no size limit and ran synchronously inside the request handler (a large request could trigger tens of thousands of serial LLM calls and pin an axum worker); steps are now capped by a hard limit and execution moves to the background
- **A2A resume no longer poisons a message id on contention** (`lc-a2a`): when a concurrent resume won the race, the loser returned `-32000` without releasing its reserved `message_id`, permanently poisoning that id (every retry failed with "already being processed") and growing the map without bound; the loser now releases the reservation before returning

### Migration
- **Sequential `invoke` callers** (`lc-agents`): a tool *execution* failure no longer surfaces as `Err(ToolExecutionError)` from `invoke`; it becomes an observation in the intermediate steps and the loop continues (bounded by `max_iterations`). If you relied on `invoke` erroring on the first tool failure, inspect the intermediate steps / final answer instead. Errors from framework guardrails (policy, hooks, handoff cycle/depth) still hard-fail as before
- **`SandboxTool` users** (`lc-tools`): constructing a `SandboxTool` no longer allows code execution until `with_dangerously_allow(true)` is called; callers that trusted `LocalSandbox` to isolate untrusted code must now either opt in explicitly (accepting host-level execution) or run untrusted code in a real sandbox
- **MCP stdio clients** (`lc-mcp`): `request()` now times out by default (30s, configurable via `with_request_timeout`) and only returns responses whose JSON-RPC `id` matches the request; notifications previously consumed as responses are now broadcast on the event channel
- **`ToolError` matchers** (`lc-core`): the enum is `#[non_exhaustive]`; external exhaustive matches already carry a wildcard arm, so the new `ControlAbort` variant needs no source change
- **`StreamChunk` constructors** (`lc-core`, breaking 0.x): the public struct gains a `tool_calls` field, so struct-literal constructions outside this workspace must add `tool_calls: None` (or a `..StreamChunk::new("")` spread). `StreamChunk::new(text)` is unchanged and already yields `tool_calls: None`

## [0.19.0] - 2026-08-27

Version alignment release: all 22 workspace crates are bumped to a single `0.19.0` (previously 16 at `0.18.0` and 6 at `0.18.1`) so the facade and every `lc-*` crate resolve on crates.io with one consistent version. No public API changes beyond what shipped in 0.18.1 / 0.18.2; the streaming-path fixes from 0.18.2 (`lc-agents`: budget gates wired into `stream()`, streaming `AgentMetrics` publication, streaming single-tool errors converted to observations) are included.

## [0.18.2] - 2026-08-27

Patch release fixing the streaming-path gaps found by a focused review of the 0.18.0 streaming feature. **Correction: the 0.18.0 Added note "the budget gate receives real cumulative usage on the streaming path" was not true in 0.18.0 / 0.18.1 — `AgentExecutor::stream()` never captured `BudgetConfig`, so all four budget gates were wired to the non-streaming `invoke` loop only. This release wires them into the streaming loop and adds path-level tests.**

### Fixed
- **Streaming budget gates actually enforced** (`lc-agents`): `stream()` now captures `BudgetConfig`, starts the loop clock, accumulates `AgentMetrics`, and checks all four gates — `max_iterations` / `max_duration` at loop entry, `max_tokens` after each LLM plan, `max_tool_calls` (+ `max_duration`) before each tool call (single and parallel). An exceeded limit terminates the stream by sending `Err(AgentError::BudgetExceeded)` on the channel, matching the `invoke` semantics, so callers can still distinguish "budget stop" from "model did not converge". The three gate checks were refactored from `AgentExecutor` methods into shared free functions used by both paths, so the two paths cannot drift again
- **Streaming now publishes `AgentMetrics`** (`lc-agents`): `stream()` accumulates `llm_calls` / `tool_calls` / `total_tokens` and writes them to `last_metrics()` on every terminal path (final answer, iteration-limit placeholder, budget exceeded, plan/policy error). Metrics are published **before** the terminal event is sent, so a consumer that has received the final event can read `last_metrics()` without a race
- **Streaming single-tool errors no longer abort the stream** (`lc-agents`): a failing tool execution is converted to the same `[Tool execution error: …]` observation as the parallel path and fed back into the loop, and the agent may recover on the next plan — previously the stream terminated with an `Error` event on the first tool failure

### Changed
- **Streaming tool-error semantics differed from sequential at 0.18.2** (`lc-agents`): streaming (single and parallel) converted the error to an observation while sequential `invoke` still hard-failed with `Err(AgentError::ToolExecutionError)`. **Unified in 0.20.0: all four paths now soft-fail to an observation — see the 0.20.0 entry**

### Migration
- **Streaming consumers**: a stream where a tool fails now receives `ToolEnd` with an error observation and continues (possibly to `FinalAnswer`), instead of an `Error` event and stream termination. Handle the observation text if you surfaced tool failures as stream errors

## [0.18.1] - 2026-08-27

Patch release fixing the 7 review findings from the 0.18.0 gate.

### Fixed
- **Sandbox path traversal in `A2AServer`** (`lc-a2a`): file reads/writes are now checked against a normalized (canonicalized) sandbox root and any path containing `..` is rejected outright. Previously a request could escape the sandbox via lexical `..` components or a symlinked ancestor and read/write files outside the root (S1)
- **`SelfQueryRetriever` refuses to degrade silently** (`lc-rag`): a generated filter referencing a field outside `allowed_attributes` now returns `RetrieverError::InvalidFilter` instead of dropping the filter and running an unfiltered search; an empty whitelist (filtering disabled) still logs a warning and ignores the filter (S2)
- **`FileCheckpointer` writes atomically** (`lc-langgraph`): `save` writes to a `.tmp` sibling then renames, so a crash mid-write can no longer leave a truncated checkpoint visible to `list` (S3)
- **Docs corrected** (`langchainrust`): USAGE.md / USAGE_EN.md now state that `run_once` resolves `requires_action` inside its own polling loop (it does not abandon the run); the CHANGELOG wording about `crates/lc/tests/` now correctly says the directory stays gitignored by design (S4, S5)
- **Breaking — `corpus_bleu` returns `Result`** (`lc-evaluation`): a predictions/references length mismatch returns `Err(EvalError::LengthMismatch { predictions, references })` instead of silently returning a meaningless score; every exit path is now `Ok` (S6)
- **ReAct streaming drops empty chunks** (`lc-agents`): the final-answer stream no longer emits empty-string tokens, matching the FunctionCalling agent (S7)

### Migration
- **`corpus_bleu` callers** (`lc-evaluation`): the return type is now `Result<f64, EvalError>`; callers must `?` / `.unwrap()` / match on `EvalError::LengthMismatch`

## [0.18.0] - 2026-08-26

### Added
- **`StreamChunk` with `TokenUsage`** (`lc-core`, breaking): `stream_chat` now yields `Result<StreamChunk, _>` where `StreamChunk { text, token_usage: Option<TokenUsage> }` — providers that report usage fill `token_usage` on the final chunk, so the streaming path no longer loses token accounting (S1)
- **Function-calling per-token streaming** (`lc-agents`): `FunctionCallingAgent` overrides `plan_stream` to stream final-answer tokens (reusing the ReAct pattern), and the budget gate receives real cumulative usage on the streaming path (S2)
- **`MetadataFilter`** (`lc-vector-stores`, breaking): `VectorStore` gains `similarity_search_with_filter`; `MetadataFilter::{Field, And, Or}` over `FilterOp::{Eq, Ne, Gt, Gte, Lt, Lte, In, Nin}`; backends that cannot filter return an explicit `UnsupportedFilter` instead of silently ignoring (S3)
- **`SelfQueryRetriever`** (`lc-rag`): an LLM splits a natural-language query into `{query, filter}` via structured call, with an `allowed_attributes` whitelist guarding filter fields; composes into LCEL as a `RetrieverRunnable` (S4)
- **`PGVectorStore`** (`lc-vector-stores`, `pgvector-storage` feature): typed `VectorStore` implementation on sqlx + pgvector, feature-gated to keep the libsqlite3-sys linkage conflict out of default builds; table-name whitelist + parameterized SQL preserved (S5)
- **Cross-process resume** (`lc-agents`): `FileResumeStore` persists the pending human-approval / budget-gate state to disk (atomic write + recovery), so a restarted executor loads the pending point and re-enters approval instead of restarting the agent loop (S6)
- **`ReplayStrategy::Exact`** (`lc-testkit`): strict signature-matched replay — each request is matched to its recorded exchange by the full messages signature; no match returns an explicit `TestkitError` (Fifo / ByToolName unchanged, non-breaking) (S7)
- **MCP server primitives wired** (`lc-mcp`): `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, `completion/complete` are handled via provider registration (unregistered → `method_not_found`); `sampling/createMessage` and `elicitation/create` ship as server→host initiation methods behind injected callbacks (no callback → explicit error); `initialize` advertises only the registered capabilities (S10)

### Changed
- **Breaking — `stream_chat` chunk type** (workspace): the chunk is `StreamChunk` instead of `String`; consumers destructure `text`, and streaming token usage is now available directly instead of relying on non-streaming `invoke` (S1)
- **Breaking — `VectorStore` trait** (`lc-vector-stores`): third-party implementations must add `similarity_search_with_filter` (the default delegates to `similarity_search` when `filter: None` and errors on unsupported filters) (S3)
- **11 known-failing online tests marked `#[ignore]` with reasons** (`langchainrust`): `crates/lc/tests/` remains gitignored by design (functional-test directory stays out of git/CI, run locally only); the failing cases (chains 7× model-permission `AccessDenied.Unpurchased`, core f04 / evaluation f06 output drift, mcp f10/f11 remote unreachable) are explicit `#[ignore]` with the cause noted (S8)

### Migration
- **`docs/internal/v0.18.0/MIGRATION_0.17_to_0.18.md`**: covers the `StreamChunk` destructure and the `VectorStore` trait addition (S9)

## [0.17.0] - 2026-08-26

### Added
- **lc-testkit phase 2 — tool recording & out-of-order replay**: `RecordedExchange` gains an optional `tools` field (`#[serde(default)]`, old fixtures deserialize unchanged); `RecordingProvider::bind_tools` records bound tool definitions into exchanges, `ReplayProvider::bind_tools` returns itself so tool-calling agent loops run fully offline; new `ReplayStrategy::{Fifo, ByToolName}` covers concurrent/out-of-order replay (`ByToolName` routes each request to the exchange whose tools / `tool_calls` match). Ships agent-level offline replay (`tests/agent_offline.rs`) and six chain scenarios transcribed from online tests (`tests/chains_offline.rs`)
- **`predict_tools`** (`lc-core`): one-shot tool call — `bind_tools` + `chat` in a single entry point; returns an explicit `PredictToolsError::ToolsUnsupported` instead of silently degrading when the model cannot bind tools
- **`RetrieverRunnable`** (`lc-rag`): wraps any `RetrieverTrait` as `Runnable<String, Vec<Document>>`, so retrieval becomes an LCEL chain step
- **`SessionManagerRunnable`** (`lc-sessions`): wraps persistent sessions as `Runnable<(session_id, message), reply>` — repeated invokes with the same session id accumulate history automatically
- **`ParentDocumentRetriever`** (`lc-rag`): parent-child retrieval — small chunks are indexed, a hit on any chunk returns the full parent document; `ParentDocument → prompt → LLM` composes as one LCEL chain

### Changed
- **Breaking — `ToolCall::new` removed**: the deprecated 3-positional-arg constructor is gone; use `ToolCall::builder(id).name(..).arguments(..)`
- **Breaking — `LocalEmbeddings` fallback alias removed** (no `local-embeddings` feature): the name is no longer available without the feature; use `BagOfWordsEmbeddings` explicitly or enable the feature

## [0.16.0] - 2026-08-25

### Added
- **Configurable runtime selection** (`lc-core`): `RunnableConfigurable` routes a chain between a default runnable and named alternatives at invoke time, driven by `config.configurable["key"]` (the Rust counterpart of Python LCEL's `configurable_alternatives`); `RunnableConfigurableFields` applies per-field overrides (`configurable_fields`). `RunnableConfig` gains builder methods `with_configurable` / `with_tag` / `with_metadata` / `with_max_concurrency` / `with_run_id` / `with_run_name` / `with_callbacks`
- **`RunnablePick` / `pluck`** (`lc-core`): keep selected keys — or pull one value — out of any runnable whose output is `HashMap<String, Value>` (Python `pick` / `pluck` counterpart). The composition is checked at compile time: a chain that does not produce a map simply won't compile
- **LangGraph checkpoint improvements** (`lc-langgraph`): the checkpoint lifecycle is reworked and its documentation unified across `USAGE.md` / `USAGE_EN.md`
- **3 new runnable examples + deployment guides** (`langchainrust`): `a2a_http_server`, `mcp_sse_server`, `mcp_stdio_server`, each with a matching `*-deployment.md` walkthrough
- **`lc-testkit` — record/replay test harness** (new crate, #22): `RecordingProvider` wraps any `BaseChatModel`, records real request/response exchanges to JSONL; `ReplayProvider` replays them offline with zero network, so framework tests run without API keys. Ships a round-trip test and a real `LLMChain` replay test (`fixtures/llm_chain_f01.jsonl`)
- **Agent human-approval gate** (`lc-agents`): `AgentExecutor::with_approval(Arc<dyn ApprovalHandler>)` pauses before tool execution; `ApprovalDecision::{Allow, Deny, Modify}` — `Deny` feeds the reason back as an observation (mirrors the `Skip` hook path), `Modify` rewrites the arguments before execution. Async (`approve(&self, ctx).await`), default off
- **Agent budget gate** (`lc-agents`): `AgentExecutor::with_budget(BudgetConfig)` enforces hard limits on cumulative tool calls, LLM tokens, wall-clock duration and iterations; exceeding returns `AgentError::BudgetExceeded` with the precise `limit`/`actual`. Default off — zero behavior change when unset

### Changed
- **Breaking — typed errors across the API surface**: ~78 public signatures switch from `Result<_, String>` to crate-specific `thiserror` errors (lc-providers / lc-embeddings / lc-callbacks / lc-core / lc-vector-stores / lc-agents / lc-prompts / lc-tools / lc-mcp / lc-rag), with `From` conversions bridging them into `LcelError`
- **Breaking — `Document` metadata carries structured values** (`lc-shared`): `metadata` is now `HashMap<String, serde_json::Value>`; `with_metadata` accepts `impl Into<Value>`, so non-string metadata (numbers, nested objects) survives serialization
- **Breaking — chains accept `Arc<dyn BaseChatModel>`** (`lc-chains`): the nine chain constructors drop the `<M: BaseChatModel>` type parameter for `Arc<dyn BaseChatModel<Error = ProviderError>>`, letting one chain instance swap model implementations without re-monomorphizing
- **Production error/log strings unified to English** (workspace): log / panic / `expect` text in non-test code is English; LLM judge prompts, tool-result strings, and test code intentionally keep Chinese
- **Public error enums marked `#[non_exhaustive]`** (workspace): 60+ `*Error` enums gain `#[non_exhaustive]`, so future minor versions can add variants without breaking consumers
- **Constructors take `impl Into<String>`** (`lc-langgraph` / `lc-memory` / `lc-agents` / `lc-a2a` / `lc-rag` / `lc-shared`): string parameters accept `&str` / `String` directly, no `String::from` ceremony at call sites
- **`ChunkedDocumentStoreTrait` no longer ships fake `save` / `load`** (`lc-vector-stores`): the trait-level defaults that always errored are removed; each backend exposes its own inherent `save` / `load`
- **Core error-handling & logging cleanup** (`lc-core`): runnable error propagation, fallback behavior, and provider error mapping hardened
- **CI**: a semver gate (`cargo-semver-checks`) and a wasm32 check (`lc-schema` / `lc-shared`) are added; the docs job enforces `RUSTDOCFLAGS: -D warnings`

### Deprecated
- **`ToolCall::new(id, name, args)`** (`lc-tools`): replaced by `ToolCallBuilder` — build with `.with_id()` / `.with_name()` / `.with_arguments()`; the positional constructor stays until 1.0

### Fixed
- **Production `unwrap` hardened** (workspace): a2a server, runnable binding / configurable paths, `json_parser`, and the docx loader no longer panic on unexpected data
- **428 undocumented public items documented** (workspace): every crate builds clean under `missing_docs`
- **LCEL default `transform` streams element-wise** (`lc-core`): the fallback `transform` no longer buffers the whole upstream stream before emitting — each input item runs its `stream` and is pushed downstream as it arrives, so `llm.pipe(parser)` emits progressively instead of waiting for the full answer (F1)
- **MCP requests are timeout-bounded** (`lc-mcp`): every POST send and response-body read is wrapped in a 30s timeout; a server that accepts the connection but never replies now returns a clear error (then reconnect-and-retry) instead of hanging forever (F2)
- **`AgentExecutor::stream` doc is honest about text granularity** (`lc-agents`): documents that `Text` events arrive per token only when the agent streams internally; otherwise the whole final answer arrives as a single `Text` event (F3)
- **MCP SSE client accepts 202 + SSE-push servers** (`lc-mcp`): when a server answers POST with `202 Accepted` and pushes the JSON-RPC response over SSE, the client correlates it by request `id` and returns it; direct-response servers still work unchanged (F4)
- **`#[tool]` no longer swallows serialization failures** (`lc-tools-derive`): `run()` returns `ExecutionFailed` instead of silently falling back to `Debug` text; and `invoke()` passes through `ToolError` unchanged instead of flattening it into `ExecutionFailed` (breaking) (F5)
- **ReAct parser prefers Action, Final Answer takes last occurrence** (`lc-agents`): an Action wins even when "Final Answer:" appears in the thought text; the final answer is read from the last occurrence (F6)
- **Errored rounds are still saved to agent memory** (`lc-agents`): when `invoke` fails, the user input + an error marker are written to memory, so the next round keeps context instead of losing the previous input (F7)

## [0.15.0] - 2026-08-20

### Added
- **Parsers accept `LLMResult`** (`lc-core`): `StrOutputParser` / `JsonOutputParser` / `CommaSeparatedListOutputParser` / `StructuredOutputParser` / `TypedOutputParser` are now `Runnable<LLMResult, _>` — `invoke` reads `input.content` and delegates to the existing `parse(&str)` (unchanged), so any parser chains directly after any LLM with no `.content` glue
- **`From<OutputParserError> for LcelError`** (`lc-core`): output-parser errors flow into the unified pipeline error, letting parsers sit at any non-first position in a `pipe()` chain
- **`ChatPromptTemplate` is `Runnable<HashMap<String, String>, Vec<Message>>`** (`lc-prompts`): prompt templates enter LCEL chains as the first step (`prompt.pipe(llm)`); lc-prompts gains an lc-core dependency (cycle-checked)
- **`RunnableWithMessageHistory`** (`lc-memory`): wraps "LLM + memory" as a single `Runnable<String, LLMResult>` — reads history → appends the user message → `llm.chat` → writes the exchange back, so multi-turn memory composes in one pipe
- **`From<OpenAIError> for LcelError`** (`lc-providers`): native `OpenAIChat` pipes directly without wrapping in `LLMClient` (Qwen / DeepSeek already bridged via `ProviderError`)
- **`lcel_compose` example** (`langchainrust`): one runnable program composing prompt + memory + LLM + parser + RAG in a single chain (`cargo run --example lcel_compose`)

## [0.14.0] - 2026-08-14

### Added
- **True streaming in `RunnableSequence`** (`lc-core`): `stream` / `transform` now send a single input through the first step via `stream_any` and each later step via a real `transform` forward-path — LLM-backed chains emit tokens incrementally instead of degrading to `invoke`; LLM steps implement streaming `transform` (prompt-in → token-stream-out)
- **True concurrency in `Runnable::batch`** (`lc-core`): default `batch` maps inputs with `buffered(limit)`, honoring `config.max_concurrency` (order-preserving, bounded concurrency) instead of serial `for` loops
- **Shared SSRF guard** (`lc-tools`): a single `ssrf` module (private-IP detection + URL check) is now used by both `url_fetch` and `extended::http` — one implementation, no duplication
- **`URLFetchInput::include_headers` implemented**: response headers are merged into the fetch output when enabled (previously a dead field)
- **`select_examples_by_length` on a trait** (`lc-prompts`): FewShot example-length selection exposed as a trait method with a default implementation
- **Multi-provider `from_env`** (`lc-providers`): Azure / DeepSeek / Qwen / Moonshot / Zhipu / Cohere / Gemini environment-variable detection
- **`VectorStore::embed_query`** (`lc-vector-stores`): default returns `None` (no auto-embedding); similarity search falls back to embedding the query when a value is provided
- **`json_repair` module** (`lc-shared`): tolerant-JSON repair moved down from `lc-core` and reused by `ToolCall::parse_arguments` and `parse_llm_json`, adding an unescaped-quote repair step
- **`RunnableConfig` `temperature` / `max_tokens` fields**: per-client overrides flow into provider request bodies

### Changed
- **Workspace version**: All 21 crates bumped from 0.13.0 to 0.14.0
- **`MessageType::type_str` returns `String`** and includes the tool_call_id (`tool:{id}`) for tool messages
- **`count_tokens` returns `Result<usize, _>`** instead of panicking (`expect`) when the global encoder is missing
- **LLM cache is a true LRU**: hits refresh `cached_at`, eviction keeps `min_by_key(cached_at)` (no more FIFO-impersonating-LRU)
- **`RunnableConfig::merge` semantics**: `tags` deduplicated preserving insertion order; `callbacks` merged (handlers appended) rather than wholesale-overwritten
- **`bind_tools` honored** through `ChatModelWrapper` / `LLMClient` (no longer silently swallowed); `with_temperature` / `with_max_tokens` take effect via per-client overrides
- **Callback dispatch unified**: providers route through `CallbackManager::dispatch_*` instead of touching handlers directly; a generic combo handler keeps default delegation
- **OpenTelemetry span parenting**: child spans derive from the parent span context; backend `end_span` removes by run_id
- **Qdrant without the `qdrant-integration` feature errors** instead of silently degrading
- **FewShot format validates variables**: undeclared `{var}` placeholders in the suffix error out instead of staying as literal text
- **`extract_unique_links` truly deduplicates** (insertion order preserved); content length now reports the actual body length
- **SQLTool executes parameterized statements** (positional `?N` bindings) instead of raw string interpolation
- **PythonREPL blacklist hardened**: detects `__import__` / `eval` / `exec` / `execfile` / `compile` builtin calls; error text clarifies the blacklist is a noise filter, not a security boundary
- **Shared `MediaContent` struct** (`lc-schema`): Image / Audio / File multimodal types reuse a common url+mime_type structure
- **PromptTemplate placeholder caching**: placeholders parsed once at construction into `(Range, name)`; `format` no longer re-scans the template
- **`CharacterTextSplitter` dead code removed**; `chunk_size` is now a hard cap (overlap counts toward the quota); the auto `chunk` metadata key no longer overwrites an existing user key
- **`SearchResult` is serializable** (`Serialize` / `Deserialize`)
- **StdOutHandler respects `verbose`** on `on_run_error`; LangSmith dead state and unused batch-ingest methods removed

### Fixed
- **Recursion limit off-by-one** (`lc-langgraph`): a graph that uses exactly `limit` steps no longer misreports `RecursionLimitReached`; `FanOut` branches share the main-path step budget
- **Session concurrency** (`lc-sessions`): per-session striped locks around `chat` / `clear` / `archive` (no more get→modify→llm→update races); `Deleted` dead status removed; LLM errors mapped to a dedicated `SessionError::Llm`
- **`has_tool_calls`** no longer panics on a `None` tool_calls list
- **Reasoning content** (`lc-providers`): empty `content` no longer silently falls back to `reasoning_content` (thinking stays in `thinking_content`)
- **`stream_chat` request** now actually sends `stream=true` instead of carrying a dead config field
- **Vector-store `delete_by_metadata` / `count`** return real values instead of hard-coded placeholders; `std::sync::RwLock` + `unwrap` replaced with `tokio::sync::RwLock` + `?`
- **`parse_with_retry` actually retries** instead of discarding the retry parameters
- **Vector-store score filtering** uses a configurable threshold instead of a hard `score > 0`
- **Wasm / E2B sandbox shells removed** (`lc-tools`): the feature-gated backends always returned `NotImplemented` and are deleted (with their feature flags) rather than promising unsupported backends
- **`fetch_url` header test** accounts for reqwest lowercase-normalizing response header names

## [0.13.0] - 2026-08-13

### Added
- **LCEL adapters**: `AgentEventRunnable` (`Runnable<String, AgentStreamEvent>`) exposes the full agent event stream (`Text` / `ToolCall` / `ToolStart` / `ToolEnd` / `PipelineStep` / `FinalAnswer` / `Error`) instead of filtering to the final answer; `OrchestratorRunnable<O: Orchestrator>` wraps high-level orchestrators (PlanExecute / AdaptiveRAG / CorrectiveRAG / DeepResearch / FanOutFanIn / SequentialPipeline / TaskAdapter / ReviewOrchestrator) as `Runnable` — `config.metadata["trace_id"]` propagates into `RunContext`
- **Unified `Orchestrator` trait**: `PlanExecuteAgent` / `DeepResearchAgent` / `CorrectiveRAGAgent` / `AdaptiveRAG` previously had incompatible `run()` signatures; they now converge on a single trait with `Input` / `Output` associated types and a shared `RunContext`
- **ConversationChain pluggable memory**: `ConversationChain::from_memory(llm, Arc<Mutex<dyn BaseMemory>>)` accepts any `BaseMemory` implementation (window / summary / vector-store / persistent); new `ConversationChainBuilder` adds system-prompt and input/output-key customization
- **AdaptiveRAG structured routing**: tool-call routing decisions now use structured output
- **Per-call token tracking**: `last_token_usage()` on `FunctionCallingAgent` and `ReActAgent`
- **PlanExecuteAgent execution factory**: custom execution-agent factory with `FunctionCallingAgent` fallback
- **Agent hardening**: per-execution metrics (LLM/tool call counts, token usage, duration); LLM result cache keyed on input + intermediate steps + executor namespace; `PromptInjectionHook` (detect / sanitize prompt injection in tool-returned content); `TokenBudgetHook` (token-budget / call-quota limiting); `ToolPolicy` (risk-graded tool permissions + sandbox gating); exponential-backoff retry for LLM provider calls; structured tool-call output helper for planner / router / grader; `AgentTask` type (objective / expected_output / allowed_tools) for multi-agent dispatch
- **A2A enterprise scaling**: `FederationGateway` (cross-org federation), `AgentRegistry` (skill-aware discovery), `SkillRouter` (skill-based dispatch), `ResilientA2AClient` (layered fault tolerance), `RateLimiter` (concurrency + rate limiting), security module (anti-impersonation / tamper / hostile-agent defense), ~1000-agent scale building blocks, pluggable `TaskStore` persistence, axum HTTP serving (`A2AServer::serve`, feature-gated), and an `AgentExecutor` ↔ `BaseChain` adapter for stateful multi-turn tasks
- **MCP at 100+ Server scale**: `ConnectionManager` (lazy start + idle reclamation + pooling), `MCPGateway` (single entry, `server:tool` routing), `TenantGateway` (per-tenant isolation), health-check circuit breaker, static + dynamic tool discovery, `server:tool` namespace with conflict policy, per-tool timeout with progress reset, streaming tool output (`notifications/tool_partial`), `ToolOrchestrator` (DAG tool execution), per-Server process sandbox isolation
- **Embeddings**: Cohere provider; FastEmbed embeddings (feature-gated `fastembed`); shared OpenAI-compatible base for DeepSeek / Qwen; exponential-backoff HTTP retry
- **Guardrails**: audit sink (persist violations); LLM judge to reduce sensitive-info false positives
- **Shared LLM judge** (`lc-core`): structured `bind_tools` judge reused by evaluation + guardrails, with text-parsing fallback
- **RAG structured output**: structured helper for GraphRAG entity extraction and MultiQuery query generation

### Changed
- **Workspace version**: All 21 crates bumped from 0.12.0 to 0.13.0
- **Orchestrators unified**: PlanExecute / DeepResearch / CorrectiveRAG / AdaptiveRAG migrated onto the shared `Orchestrator` trait
- **Dependency docs corrected**: `docs/internal/CRATE_DEPENDENCIES.md` dependency lists and publish order updated for `lc-sessions` (adds `lc-memory`), `lc-chains` (adds `lc-callbacks`), `lc-guardrails` (adds `lc-chains` / `lc-schema` / `lc-providers`), and `lc-a2a` (adds `lc-agents`)

### Fixed
- **lc-vector-stores doc IDs**: `lancedb.rs` / `neo4j.rs` now generate a UUID fallback when a document has no ID
- **lc-vector-stores Neo4j auth**: basic auth header now base64-encodes `username:password`
- **Adapters polish**: error handling and code formatting cleanup across lc-agents / lc-chains / lc-rag / lc-core adapters

## [0.12.0] - 2026-08-06

### Added
- **Agent streaming — CRAG**: Step-by-step streaming with granular `PipelineStep` events (retrieving → retrieved → grading → graded → correcting → corrected → generating → hallucination_check → FinalAnswer)
- **Agent streaming — AdaptiveRAG**: Route-first-then-branch streaming (routing → routed → retrieving/generating → FinalAnswer) with `RagDecision` visibility
- **Agent streaming — DeepResearch**: Multi-round research streaming (planning → searching → synthesizing → gaps_found → completed → FinalAnswer) with gap detection between rounds
- **Chain tests**: 13 new unit tests for lc-chains (5 in base.rs, 8 in sequential_chain.rs)
- **Agent stream tests**: 4 new streaming tests for CRAG and AdaptiveRAG

### Changed
- **CRAG internal visibility**: `CRAGState`, `retrieve()`, `grade_documents()`, `correct()`, `generate()`, `hallucination_check()`, `format_reasoning()` made `pub(crate)` for streaming access
- **DeepResearch internal visibility**: `build_citations()` made `pub(crate)` for streaming access
- **Clippy compliance**: Fixed `map_or(false, ...)` → `is_some_and()`, removed needless borrows/returns, collapsed identical branches, added `#[allow(dead_code)]` for serde-only structs

### Fixed
- **6 doctest failures**: Changed `use langchainrust::` to `use lc_core::` with `no_run`/`ignore` markers — doctests now pass cleanly
- **16 test code warnings**: Removed unused imports/variables, added `#[allow(dead_code)]` for test-only structs — `cargo test --workspace --lib` now produces 0 warnings
- **lc-embeddings Cohere dimension**: Collapsed identical if/else branches to `let dimension = 1024`
- **lc-vector-stores naming**: `HashMap_is_empty` → `hash_map_is_empty` (snake_case), removed needless `.into_iter()`
- **lc-chains formatting**: `&format!(...)` → `format!(...)` (3 places)

## [0.11.0] - 2026-08-06

### Added
- **Callback propagation**: Callbacks now propagate through the full execution pipeline — LLMChain, AgentExecutor, and all chain/agent layers dispatch `on_llm_start/end`, `on_tool_start/end`, `on_chain_start/end` events. `CallbackPropagatable` trait for uniform callback propagation
- **RunnableRetry**: Retry mechanism for LCEL pipelines with configurable max retries, exponential backoff, jitter, and retryable error filtering. `RunnableExt::with_retry()` for fluent API
- **CancellationToken**: Cooperative cancellation for LCEL pipelines. `RunnableConfig` now carries an optional `CancellationToken`; long-running operations (retry loops, streaming) check `is_cancelled()` before each step
- **Agent hook system**: Composable lifecycle interception for agents — `AgentHook` trait with `on_before_completion`, `on_after_completion`, `on_before_tool_call`, `on_after_tool_call`, `on_stream_chunk`, `on_agent_start/end`, `on_error` callbacks. Built-in hooks: `ApprovalHook` (human-in-the-loop), `ContentFilterHook` (stream filtering), `LoggingHook` (structured logging)
- **Anthropic Extended Thinking**: `with_thinking()` on AnthropicChat enables extended thinking with configurable budget tokens. Thinking content returned in `LLMResult.thinking_content`
- **OTel GenAI SemConv**: TraceSpan now includes 8 GenAI semantic convention fields (gen_ai_system, gen_ai_request_model, gen_ai_response_model, gen_ai_finish_reason, gen_ai_request_max_tokens, gen_ai_request_temperature, gen_ai_operation_name, gen_ai_tool_name) for OpenTelemetry observability
- **Message extensions**: `Message::human_with_images()`, `Message::merge_tool_results()`, and `Message::has_tool_calls()` helper methods on lc-schema

### Changed
- **Workspace version**: All 21 crates bumped from 0.9.0 to 0.11.0
- **Tool input serialization**: Fixed double-encoding bug where `ToolInput::String` containing JSON was wrapped in `Value::String()` then double-encoded by `serde_json::to_string()`. Now attempts `serde_json::from_str()` first to parse as proper `Value`
- **LangGraph stream API**: `stream()` returns `Pin<Box<dyn Stream>>` (not awaitable); use `stream_collected()` for `await`-able `Vec<StreamEvent>` result
- **Clippy compliance**: All workspace crates now pass `cargo clippy --workspace -- -D warnings` with 0 warnings

### Fixed
- Tool input double-serialization causing 8 integration test failures (calculator, search, etc.)
- TraceSpan missing gen_ai fields causing 6 unit test compilation errors
- LangGraph `stream()` compilation error (dyn Stream is not Future)
- Cargo cache corruption (E0786) requiring `cargo clean`

## [0.10.0] - 2026-08-05

### Added
- **LCEL completion — RunnableWithFallbacks**: Fallback composition for LCEL pipelines. If the primary Runnable fails, each fallback is tried in order. `RunnableExt::with_fallbacks()` method for fluent API
- **LCEL completion — RunnableAssign**: Inject new key-value pairs into `HashMap<String, Value>` mid-pipeline. Critical for RAG pipelines where context is injected alongside the question
- **LCEL completion — RunnableParallel.assign()**: Convenience method that pipes parallel output through RunnableAssign
- **`#[tool]` procedural macro**: New `lc-tools-derive` crate that auto-generates `BaseTool` + `Tool` impl from a simple function annotated with `#[tool(description = "...")]` and `#[param(desc = "...")]`. Reduces ~50 lines of boilerplate to 3 lines
- **Document Chain streaming — StuffDocumentsChain**: Override `stream()` to emit LLM tokens as `StreamToken` stream
- **Document Chain streaming — RefineDocumentsChain**: Initial + intermediate refine steps use invoke, final refine step streams via `stream_chat`
- **Document Chain streaming — MapReduceDocumentsChain**: Map phase runs parallel invoke, reduce phase streams via `stream_chat`
- **Document Chain streaming — SequentialChain**: All preceding chains use invoke, last chain's `stream()` is forwarded
- **Document Chain streaming — RouterChain**: After routing, delegates to selected chain's `stream()` method
- **Document Chain streaming — LLMRouterChain**: LLM routing call completes first, then delegates to selected chain's `stream()`

### Changed
- `lc-tools` now depends on `lc-tools-derive` and re-exports the `#[tool]` macro
- Workspace root `Cargo.toml` now includes `lc-tools-derive` as a member
- `CRATE_DEPENDENCIES.md` updated with `lc-tools-derive` in the dependency graph and publish order

### Deprecated
- Hand-written `BaseTool` + `Tool` implementations are still supported but `#[tool]` macro is preferred for new tools

## [0.9.0] - 2026-08-05

### Added
- **LCEL (LangChain Expression Language)**: Pipe composition for `Runnable` components, inspired by Python LangChain's `prompt | llm | parser` syntax
  - `RunnableExt::pipe()`: Chain any `Runnable<I, O>` into a pipeline via `.pipe(other)`
  - `RunnableSequence<I, O>`: Ordered pipeline of type-erased steps, supports `invoke` / `batch` / `stream` / `transform`
  - `RunnableLambda<I, O>`: Wrap sync/async closures as `Runnable` steps (`new_sync` / `new_sync_fallible` / `new_async`)
  - `RunnablePassthrough<I>`: Identity pass-through with true streaming (passes input stream through without buffering)
  - `RunnableParallel<I>`: Fan-out/fan-in — run multiple steps concurrently, collect results into `HashMap<String, Value>`
  - `RunnableBranch<I, O>`: Conditional routing — evaluate conditions in order, first match wins
  - `RunnableBinding<I, O>`: Bind config/kwargs to a `Runnable` for pre-configured invocation
  - `LcelError`: Unified error type for LCEL pipelines (9 variants, all String-based to avoid circular deps)
  - `LcelStreamEvent`: Fine-grained pipeline events (OnLlmStart/Stream/End, OnToolEnd, OnChainEnd)
  - `RunnableAny` trait + `RunnableAnyWrapper`: Type erasure for heterogeneous pipeline composition
  - `into_runnable_any()`: Helper to wrap any `Runnable` into `Box<dyn RunnableAny>`
- **`Runnable::transform()` method**: Core LCEL streaming primitive — takes input `Stream`, returns output `Stream`. Default implementation buffers input and invokes on last item; `RunnablePassthrough` overrides for true pass-through streaming
- **True streaming for `CompiledGraph`**: `stream()` now returns `Pin<Box<dyn Stream>>` (real async stream via tokio::sync::mpsc) instead of collecting all events into `Vec`. Added `stream_collected()` for backward compatibility
- **`CompiledGraph` Clone**: Added `#[derive(Clone)]` (all fields use Arc, so Clone is cheap) — required for true streaming (spawned tokio task needs owned graph)
- **`AgentExecutor::stream()`**: New method returning `Pin<Box<dyn Stream<Item = Result<AgentStreamEvent, AgentError>>>>` with ToolStart/ToolEnd events
- **`AgentStreamEvent` new variants**: `ToolStart { name, input }` and `ToolEnd { name, output }` for fine-grained tool execution observability
- **Adapter pattern**: `ChainRunnable`, `AgentRunnable`, `RagRunnable` — bridge existing types to `Runnable` trait for LCEL pipeline participation
- **Error conversions**: `From<CoreError> for LcelError`, `From<ProviderError> for LcelError` — seamless `?` operator across module boundaries
- **`lcel_pipe` example**: Demonstrates pipe, three-step pipeline, passthrough, async lambda, branch, parallel, batch, config binding

### Changed
- **Workspace version**: All 20 crates bumped from 0.8.0 to 0.9.0
- **`lc-core` dependencies**: Added `futures-util`, `tokio`, `tokio-stream`, `serde_json`, `uuid`
- **`lc-langgraph` dependencies**: Added `tokio-stream`
- **Facade crate re-exports**: All LCEL types (`RunnableSequence`, `RunnableLambda`, `RunnablePassthrough`, `RunnableParallel`, `RunnableBranch`, `RunnableBinding`, `LcelError`, `LcelStreamEvent`, `into_runnable_any`, etc.) re-exported from `langchainrust`

## [0.8.0] - 2026-08-04

### Changed
- **Workspace restructure**: Migrated from single-crate to multi-crate workspace architecture
  - `langchainrust` → facade crate (`lc`) re-exporting all sub-crates
  - `lc-core`: Runnable, BaseTool, BaseLanguageModel, output parsers, structured output, token counter, batch, cache
  - `lc-schema`: Message types (Human, AI, System, Tool)
  - `lc-shared`: Shared utilities
  - `lc-providers`: OpenAI / Ollama / DeepSeek / Moonshot / Zhipu / Qwen / Anthropic / Gemini
  - `lc-agents`: ReActAgent / FunctionCallingAgent / PlanExecute / Handoffs / CRAG / AdaptiveRAG / DeepResearch
  - `lc-chains`: LLMChain / SequentialChain / ConversationChain / RouterChain / RetrievalQA / Document chains
  - `lc-memory`: Buffer / Window / Summary / SummaryBuffer / Persistent / ContextWindow
  - `lc-embeddings`: OpenAI / DeepSeek / Qwen / Local / Mock
  - `lc-vector-stores`: InMemory / Qdrant / MongoDB / ChromaDB / Redis / SQLite / PGVector / Pinecone / File
  - `lc-retrieval`: RAG / BM25 / Hybrid / HyDE / MultiQuery / Reranking / GraphRAG / Loaders
  - `lc-prompts`: PromptTemplate / ChatPromptTemplate / FewShot
  - `lc-callbacks`: StdOut / LangSmith / File / OTel + Tracing
  - `lc-tools`: Calculator / DateTime / Math / URLFetch / Wikipedia / PythonREPL / HTTP / File / SQL / ComputerUse / Sandbox
  - `lc-evaluation`: 10 evaluators
  - `lc-guardrails`: Input/Output guardrails
  - `lc-sessions`: Session management
  - `lc-mcp`: MCP Client + Server
  - `lc-a2a`: A2A protocol
  - `lc-langgraph`: StateGraph / CompiledGraph / Checkpointer / Subgraph / Parallel

## [0.7.2] - 2026-08-03

### Fixed
- **docs.rs build**: pgvector.rs compilation with `--all-features`
- **LocalEmbeddings thread safety**: RefCell → RwLock for Send + Sync
- **Qdrant feature gate**: Parameter naming fix

### Fixed
- **docs.rs build failure**: pgvector.rs `use pgvector`/`use sqlx` imports caused compilation errors when building with `--all-features` without actual pgvector/sqlx crates. Refactored pgvector.rs to only expose pure helper functions (`validate_table_name`, `build_table_sql`); the full `PGVectorStore` implementation requires user-configured dependencies
- **LocalEmbeddings thread safety**: Replaced `RefCell<Session>` with `RwLock<Session>` in `LocalEmbeddings` to satisfy `Send + Sync` trait bounds required by the `Embeddings` trait
- **Qdrant provider feature gate**: Fixed `provider.rs` parameter naming (`_url`/`_collection` → `url`/`collection`) that caused E0423/E0425 errors when `qdrant-integration` feature was enabled

## [0.7.0] - 2026-08-01

### Changed
- **Version upgrade**: 0.6.0 → 0.7.0
- **Test fixes**: Updated MultiQuery, Anthropic Thinking, and VectorStore tests to support the new version and fix assertion logic

### Added
- **Documentation navigation**: Added page navigation menu to features.html / features_en.html

## [0.6.0] - 2026-07-30

### Added
- **CorrectiveRAG (Self-Correcting RAG)**: `CorrectiveRAGAgent` LangGraph state machine — retrieve → grade → [rewrite+web | keep] → generate, with hallucination detection
- **AdaptiveRAG (Adaptive Retrieval)**: LLM routing to `NoRetrieval` / `SingleSearch` / `MultiQuery`, reusing existing Retrievers
- **GraphRAG (Knowledge Graph RAG)**: LLM extracts entities + relationships → build graph → Label Propagation community detection + summarization → Global/Local/Hybrid queries
- **Deep Research Agent**: Multi-round search (query generation → parallel retrieval → deduplication → sub-topic aggregation → comprehensive report + citations)
- **RouterLLM**: 5 routing strategies (Fallback / RoundRobin / LeastLatency / LowestCost / InputDirected) + failover
- **MCP Full Protocol**: Added resources / prompts / completion / elicitation / roots / sampling primitives, with corresponding Client/Server handlers
- **Code Interpreter Sandbox**: `CodeSandbox` trait + `LocalSandbox` (subprocess) + E2B/WASM backends (feature gate)
- **OpenAI Responses API**: `ResponsesModel` implementing `BaseChatModel`, using `/v1/responses`, with built-in web_search/file_search/code_interpreter/computer_use
- **Anthropic Extended Thinking**: `ThinkingConfig` + `with_thinking(budget_tokens)`, thinking block parsing, streaming thinking
- **Streaming Structured Output**: `PartialJsonParser` incremental JSON parsing + `stream_structured_output<T>` streaming partial structures
- **Batch API**: `BatchClient` submit/poll/results/cancel, OpenAI + Anthropic batch endpoints
- **Agent Observability / Tracing**: `Tracer` + `SpanGuard` (RAII) + `TracingBackend` trait + InMemory/Console/OTel backends

### Changed
- **Large-scale code refactoring**: Split multiple large files into modular subdirectories
  - `tracing.rs` → `tracing/` (backend, span, tracer, tests)
  - `document_chains.rs` → `document_chains/` (stuff, refine, map_reduce, map_rerank, tests)
  - `batch.rs` → `batch/` (client, types, tests)
  - `structured_output.rs` → `structured_output/` (extract, parser, streaming, tests)
  - `compiled.rs` → `compiled/` (graph, invoke, parallel, stream, types, validate, visualize, tests)
  - `anthropic.rs` → `anthropic/` (chat, config, error, impls, types, tests)
  - `responses.rs` → `responses/` (model, types, tests)
  - `context_window.rs` → `context_window/` (manager, trimmer, tests)
  - `document_store.rs` → `document_store/` (store, chunked, types, tests)
  - `computer.rs` → `computer/` (actions, screen)
- **thiserror 1.0 → 2.0** (breaking): Full migration of error types
- **Unified error module**: Added `src/error.rs`, centralizing all error type definitions
- **Document deduplication optimization**: AdaptiveRAG document deduplication changed from first-80-characters to full-content hash
- **Community summarization refactoring**: GraphRAG community summaries now use a unified prompt template system
- **Provider environment variable error handling**: Added error handling to `from_env()` for Ollama and OpenAI
- **Streaming error propagation**: Fixed network error propagation mechanism in streaming
- **Gemini enhancements**: Extended Gemini provider functionality
- **LLMResult**: Added `thinking_content: Option<String>` field (`#[serde(default)]` for backward compatibility)
- **CallbackHandler**: Added `on_llm_thinking` default method
- **AnthropicChat**: Added `with_thinking(budget_tokens)` builder
- **Cargo.toml**: Added feature gates `sandbox-e2b`, `sandbox-wasm`

### Fixed
- **Security**: PythonREPLTool added dangerous import checks; HTTPTool SSRF switched to async DNS; URLFetchTool added private IP filtering; SQLTool blocks semicolon/comment/subquery bypasses; Gemini API key moved from URL to header
- **Panic fixes**: `choices[0]` changed to `.first().ok_or()`; `from_env()` returns Result instead of expect panic; Regex changed to LazyLock; Mutex poison changed to `into_inner()`
- **SSE streaming**: Ollama/Anthropic/Gemini added cross-chunk buffer, no longer losing tokens
- **Multi-round Function Calling**: Anthropic system messages placed in top-level `system` field; Ollama AI messages include tool_calls; Gemini tool_result uses functionResponse
- **Concurrency safety**: langgraph/compiled switched to tokio::sync::RwLock; sessions/memory_store switched to tokio::sync::Mutex; HandoffManager merged into single Mutex; MCP Transport added request-level mutex
- **Data correctness**: parent_id separator changed from `_` to `::`; error propagation replaces `.ok()` silent swallowing; UTF-8 splitting at character boundaries; negative-score document filtering; RRF document IDs use content hash
- **Runnable::stream() pseudo-streaming**: OpenAI/Anthropic/Ollama changed to emit LLMResult per token
- **Batch API**: Anthropic message mapping corrected — system messages extracted to top-level `system` field
- **RouterLLM**: Mutex poison changed to into_inner; RoundRobin index zero-check; stream_chat updates latency statistics
- **JSON fixes**: repair_partial_json correctly tracks braces inside strings; handles escaped quotes; UTF-8 character boundary checks
- **Other**: cosine_similarity uses epsilon floating-point zero check; different-length vectors return error; cache expired entry cleanup; structured_output parse supports markdown wrapping; score range validation 0-1

## [0.5.2] - 2026-07-28

### Fixed
- **GraphRAG community summaries using entity IDs instead of names** (`retrieval::graph_rag::community`): `summarize_community` directly concatenated `r.source`/`r.target` (entity IDs in `e_xxx` format), causing LLM to receive meaningless IDs and severely degrading community summary quality, which dragged down Global/Hybrid queries. Changed to look up entity names via `store.get_entity()`, consistent with `format_relation` logic in `query.rs`
- **Deep Research comprehensive report embedded as JSON string causing escape failures** (`agents::deep_research::synthesizer`): Requiring LLM to output the full markdown report as a JSON string field `"report"` meant markdown containing `\n`, `"`, `\` needed JSON escaping, and LLM escape error rates were high, causing `serde_json` parse failures that broke the entire synthesis step. Changed to delimiter format `<<<REPORT>>>...<<<END_REPORT>>><<<GAPS>>>[...]<<<END_GAPS>>>`, where the report portion takes raw text without escaping; old JSON format retained as fallback for compatibility
- **document_store panic inside tokio runtime** (`vector_stores::document_store`): `InMemoryDocumentStore` and `InMemoryChunkedDocumentStore` internally used `tokio::sync::RwLock`, but `_blocking` methods called `blocking_read()`/`blocking_write()`, which triggered `Cannot block the current thread from within a runtime` panic in `#[tokio::test]` async contexts. Changed to `std::sync::RwLock`, with all lock operations using `.read().unwrap()`/`.write().unwrap()`, working in both sync and async contexts; lock hold times are short (no cross-await locking), so no deadlock risk
- **CRAG scoring threshold stuck in subjective range** (`agents::crag`): Default `grade_threshold = 0.5` was exactly in the range where LLM scoring is most unstable, and `parse_grade_response` ambiguous responses also defaulted to 0.5, which exactly equaled the threshold, making corrective action nearly random. Default threshold changed to 0.6, ambiguous response score changed to 0.4, so they no longer overlap; `GradeResult` gained `is_ambiguous` field to mark whether the score came from ambiguous parsing
- **CRAG hallucination detection self-check bias** (`agents::crag`): Generation and hallucination detection used the same LLM, and the model tends to agree with its own output. Added `with_grader_llm()` builder to inject an independent LLM for hallucination detection (falls back to main LLM when not set, backward compatible); hallucination detection prompt adds adversarial perspective ("Be skeptical"); hallucination detection LLM call failure degrades to returning `grounded: false` instead of aborting the entire flow

### Changed
- **Sandbox feature declarations added** (`Cargo.toml`): Code referencing `#[cfg(feature = "sandbox-e2b")]` / `#[cfg(feature = "sandbox-wasm")]` had features not previously declared in `[features]`, causing clippy `unexpected cfg condition value` warnings. Added `sandbox-e2b` / `sandbox-wasm` feature declarations
- **clippy zero warnings**: Fixed `or_insert_with(Vec::new)` -> `or_default()`, `#[allow(deprecated)]` on internal `OpenAIConfig::from_env()` calls, and other warnings

## [0.5.0] - 2026-07-23

### Added
- **Model Routing + Fallback + Load Balancing (`core::router_llm`)** (#2): `RouterLLM` implements `BaseChatModel`, selecting models by strategy across a heterogeneous provider pool and falling back on failure
  - `RoutingStrategy`: `Fallback` (primary-first) / `RoundRobin` / `LeastLatency` (EMA latency statistics) / `LowestCost` / `InputDirected` (closure selects model by input)
  - `RouterError` unified error, via internal `ModelAdapter` converging heterogeneous provider errors into a single type
  - `with_fallbacks(primary, fallbacks)` / `with_model` / `with_named_model` / `with_cost` builder
- **Agentic / Corrective RAG (`agents::crag`)** (#1): `CorrectiveRAGAgent` LangGraph state machine: retrieve -> grade -> [rewrite+web|keep] -> generate, with hallucination detection
- **MCP Full Protocol (`mcp`)** (#3): Added resources / prompts / completion / elicitation / roots / sampling primitives, with corresponding Client/Server handlers, 39 unit tests
- **Code Interpreter Sandbox (`tools::sandbox`)** (#4): `CodeSandbox` trait + `SandboxTool<BaseTool>` + `LocalSandbox` (subprocess) + E2B/WASM backends (feature gate)
- **OpenAI Responses API (`language_models::openai::responses`)** (#5): `ResponsesModel` implements `BaseChatModel`, using `/v1/responses`, with built-in web_search/file_search/code_interpreter/computer_use, streaming event parsing
- **GraphRAG Knowledge Graph RAG (`retrieval::graph_rag`)** (#6): LLM extracts entities + relationships -> build graph -> Label Propagation community detection + summarization -> Global/Local/Hybrid queries, no petgraph dependency
- **Anthropic Extended Thinking (`language_models::providers::anthropic`)** (#7): `ThinkingConfig` + `with_thinking(budget_tokens)`, thinking block parsing, `on_llm_thinking` callback, `LLMResult.thinking_content`, streaming thinking
- **Deep Research Agent (`agents::deep_research`)** (#8): Multi-round search (query generation -> parallel retrieval -> deduplication -> sub-topic aggregation -> comprehensive report + citations), `ResearchReport` + `Citation`
- **Streaming Structured Output (`core::structured_output`)** (#9): `PartialJsonParser` incremental JSON parsing + `stream_structured_output<T>` streaming partial structures + `StreamingStructuredOutputExt` trait
- **Adaptive RAG (`agents::adaptive_rag`)** (#10): LLM routing to `NoRetrieval`/`SingleSearch`/`MultiQuery`, reusing existing Retrievers
- **Batch API (`core::batch`)** (#11): `BatchClient` submit/poll/results/cancel, OpenAI + Anthropic batch endpoints, `submit_and_wait` convenience method
- **Agent Observability / Deep Tracing (`callbacks::tracing`)** (#12): `Tracer` + `SpanGuard` (RAII) + `TracingBackend` trait + `InMemoryTracingBackend`/`ConsoleTracingBackend`/`OtelTracingBackend`, parent-child span tree

### Changed
- `LLMResult` added `thinking_content: Option<String>` field (#[serde(default)] for backward compatibility)
- `CallbackHandler` trait added `on_llm_thinking` default method
- `AnthropicChat` added `with_thinking(budget_tokens)` builder
- Cargo.toml added feature gates: `sandbox-e2b`, `sandbox-wasm`

### Fixed
- **Security**: PythonREPLTool added dangerous import checks (os/subprocess/socket and 17 other modules); HTTPTool SSRF switched to async DNS to prevent rebinding; URLFetchTool added private IP filtering; SQLTool blocks semicolon/comment/subquery bypasses; Gemini API key moved from URL to header (C1-C5)
- **Panic fixes**: choices[0] changed to `.first().ok_or()` (OpenAI+Ollama); from_env() returns Result instead of expect panic (ResponsesConfig); Regex changed to LazyLock for one-time compilation; Mutex poison changed to `into_inner()` recovery (C7-C11)
- **SSE streaming**: Ollama/Anthropic/Gemini providers added cross-chunk buffer, no longer losing tokens; callbacks changed from `drop()` to `.then()` async execution; Gemini stream_chat added callbacks; activated dead module in responses.rs (H1-H7)
- **Multi-round Function Calling**: Anthropic system messages placed in top-level `system` field; Ollama AI messages include tool_calls; Gemini tool_result uses functionResponse; Anthropic tool_result uses content block format (H42-H45)
- **Concurrency safety**: langgraph/compiled switched to tokio::sync::RwLock; sessions/memory_store switched to tokio::sync::Mutex; mongo_memory avoids blocking_write deadlock; HandoffManager merged into single Mutex; MCP Transport added request-level mutex (C17-C19,C23,H9-H13)
- **Data correctness**: parent_id separator changed from `_` to `::`; error propagation replaces `.ok()` silent swallowing; stream finalizer rewritten as reliable mechanism; UTF-8 splitting at character boundaries (not bytes); negative-score document filtering; RRF document IDs use content hash (C12-C16,H23-H27,H46)
- **Runnable::stream() pseudo-streaming**: OpenAI/Anthropic/Ollama changed to emit LLMResult per token (H4)
- **Batch API**: Anthropic message mapping corrected — system messages extracted to top-level `system` field, tool messages use tool_result format (H40)
- **RouterLLM**: Mutex poison changed to into_inner; RoundRobin index zero-check; stream_chat updates latency statistics; Arc shared messages reduce clone (H33-H38)
- **JSON fixes**: repair_partial_json correctly tracks braces inside strings; handles escaped quotes; UTF-8 character boundary checks (C20-C21,M37)
- **Other**: cosine_similarity uses epsilon floating-point zero check; different-length vectors return error; cache expired structured_output parse supports markdown wrapping; score range validation 0-1; A2A error response corrected; thiserror replaces manual Error implementations; multiple Regex changed to LazyLock; vector store operations optimized (C22,M21-M23,M30-M34,M7-M8)

## [0.4.2] - 2026-07-22

### Added
- **Shared math utilities `core::math`**: Added `src/core/math.rs`, extracting `cosine_similarity` shared implementation (with doctest + unit tests), reused by vector_stores / retrieval / embeddings / evaluation and 12 other locations, removing inline duplicate implementations across modules
- **Calculator safe expression evaluation**: `Calculator` tool integrated `meval` crate (`meval::eval_str`), supporting arithmetic / powers / functions (sin/cos/tan/sqrt/log/exp/abs) / constants (pi/e), replacing hand-written parsing
- **HTTP tool URL parsing**: `HTTPTool` integrated `url` crate, using `url::Url::parse` for URL normalization

### Changed
- **reqwest 0.11 -> 0.12** (breaking): Full migration of HTTP client code, affecting providers / embeddings / tools / mcp / a2a / vector_stores and other modules
- **Internal refactoring and deduplication**: Code cleanup in chains (document_chains / conversation_chain / retrieval_qa / llm_chain / router_chain), tools (calculator / http / url_fetch / python_repl), embeddings (deepseek / qwen), vector_stores (memory / file_store / chunked), mcp/transport, a2a/server, pinecone and other modules, unified reuse of `core::math::cosine_similarity`

### Fixed
- `MapRerankDocumentsChain::extract_score` integration test generic `M` type inference failure (`tests/unit/conversation_retrieval_chains.rs`), aligned with source code style by explicitly specifying types

## [0.4.1] - 2026-07-20

### Added
- **Assistants requires_action tool dispatch**: `OpenAIAssistant` polling encounters `requires_action` → parse `tool_calls` → execute via `ToolRegistry` → `submit_tool_outputs` → continue polling until `completed`/`failed`/`cancelled`
- **A2A Agent Protocol**: Added `src/a2a/` module
  - `AgentCard` / `A2ATask` / `A2AMessage` / `TaskStatus` / `A2ARequest` / `A2AResponse` / `A2AErrorData` protocol types
  - `A2AServer`: handler functions (`tasks/send`/`tasks/get`/`tasks/cancel`), pluggable into any HTTP framework (axum/actix/warp), includes `RwLock<HashMap>` in-memory task persistence
  - `A2AClient`: reqwest HTTP client, `get_agent_card()`/`send_task()`/`get_task()`/`cancel_task()`
- **with_structured_output**: `StructuredOutputExt` trait + standalone function, routing by provider to function calling or `JsonOutputParser` fallback, 11 tests
- **Chain streaming**: `BaseChain::stream()` default implementation + `LLMChain`/`ConversationChain` overrides, per-token callback `on_llm_new_token`
- **ContextWindow long context management**: `ContextWindow<M: BaseChatModel>`, two strategies:
  - `Strategy::Truncate`: Truncate old messages by token count
  - `Strategy::Summarize`: Compress old conversations via LLM summary when exceeding limit
  - `TiktokenCounter` integration, 18 tests
- **FileVectorStore**: JSON-persisted vector store, atomic writes (tmp+rename), cross-instance persistence, dimension validation, full `VectorStore` trait implementation
- **ComputerUseTool**: Anthropic computer use API integration + Native screenshot/keyboard/mouse (feature gate `computer-use-native`)
- **DocxLoader**: ZIP extraction + XML parsing of `<w:t>` text nodes
- **WebScraperLoader**: Web scraping, recursive link tracking, same-domain filtering, configurable max depth/page count
- **SitemapLoader**: Parse sitemap.xml, batch crawl pages
- **LocalEmbeddings ort**: ONNX Runtime neural network embeddings (feature gate `local-embeddings`, depends on `ort` + `ndarray`), replacing original bag-of-words placeholder implementation
- **wiremock test infrastructure**: `wiremock` as dev-dependency, mock helper functions, example tests, default tests do not hit real network
- **MSRV declaration**: `rust-version = "1.82"`, CI matrix includes 1.82
- **criterion benchmark**: `benches/` with retrieval(6)/splitter(4)/embedding(4) benchmark groups
- **12+ new examples**: evaluation / mcp_server / guardrails / sessions / context_window / vectorstore_memory / semantic_splitter / file_vectorstore / otel / assistants / handoffs / plan_execute / token_counter

### Changed
- **Unused import fix**: `async_trait` in `evaluation/pairwise.rs` moved into `#[cfg(test)]`
- **LocalEmbeddings**: Original bag-of-words implementation retained as default, ort implementation under `local-embeddings` feature
- **VectorStoreProvider**: `provider.rs` added `FileVectorStore` factory method
- **lib.rs**: Exported A2A module, `ContextWindow`, `FileVectorStore`, `StructuredOutputExt`, new loaders and other public APIs

### Fixed
- **Examples compilation fix**: All 25 examples compile successfully (fixed API name mismatches / type inference / unused imports / missing async etc.)
- **A2A server task persistence**: `tasks/get` and `tasks/cancel` previously always returned "not found", now implemented with in-memory storage and state query/transitions

## [0.4.0] - 2026-07-14

### Added
- **Evaluation module**: 10 evaluators (5 categories), framework includes `Score` / `Example` / `Dataset` / `Evaluator` / `Predictor` / `EvalRunner` / `Report`
  - Literal: `ExactMatch` / `StringDistance` (Levenshtein edit distance normalized)
  - Semantic: `EmbeddingSimilarity` / `LLMAsJudge` / `PairwiseJudge` (swaps A/B positions to reduce position bias)
  - Rule-based: `ContainsKeyword` / `RegexMatch` / `LengthCheck`
  - Classic NLP: `Bleu` (character-level tokenization + smoothing)
  - RAG: `Faithfulness` (splits claims for per-item verification to catch hallucinations, `join_all` concurrency, configurable `llm_split` / `empty_score`)
- **MCP Server**: `MCPServer` exposes local `BaseTool` as MCP Server (`initialize` / `tools/list` / `tools/call`), callable by Claude Desktop / Cursor and other hosts, symmetric with `MCPClient`
- **VectorStoreRetrieverMemory**: Vector retrieval memory, embeds each conversation turn into vector store, semantically recalls top-k history by current input
- **OpenAIAssistant**: Wraps OpenAI Assistants API (`Assistants` / `Threads` / `Run`, server-side session state)
- **SemanticSplitter**: Semantic chunker, splits at points where adjacent sentence similarity drops sharply, supports Chinese and English sentence splitting
- **LocalEmbeddings**: Lightweight local embeddings (word frequency hash + L2 normalization, pure Rust with no external dependencies)
- **OtelHandler**: OpenTelemetry callback handler, execution events converted to OTel spans (feature `opentelemetry`)

### Changed
- **Dependencies**: Added optional dependency `opentelemetry` + feature flag `opentelemetry` (disabled by default, does not affect default compilation)
- **Exports**: `lib.rs` exports evaluation module, `MCPServer`, `OpenAIAssistant`, `VectorStoreRetrieverMemory`, `LocalEmbeddings`, `SemanticSplitter`, `OtelHandler`

## [0.3.0] - 2026-07-12

### Added
- **examples directory**: 12 runnable examples (basic / agent / rag / langgraph / memory / chains)
- **MCP protocol support**: `MCPClient` (Stdio + SSE transport, `tools/list` + `tools/call`, MCPTool -> BaseTool adapter)
- **Multimodal vision**: `ImageContent` + `Message::human_with_image` (OpenAI / Ollama Vision serialization)
- **Sessions session management**: `SessionManager` + `SessionStore` (Memory) + multi-turn conversation memory
- **Token counter**: `TiktokenCounter` + `TokenTrackingLLM` + `ModelPricing` (cost estimation)
- **Guardrails safety guardrails**: `InputGuardrail` / `OutputGuardrail` + `SensitiveInfoGuardrail` + `GuardedAgent`
- **Plan-Execute Agent**: `Planner` + `PlanExecuteAgent` (plan - execute - replan)
- **Handoffs multi-agent handoff**: `HandoffManager` + `HandoffTool`
- **Streaming Tool Calls**: `StreamingFunctionCallingAgent` (`invoke_stream`)
- **Tool extensions**: `SQLTool` (read-only + table whitelist) + `HTTPTool` + `FileTool` (sandbox + extension whitelist)
- **PGVector vector store**: `PGVectorStore` (feature `pgvector-storage`, requires user to configure sqlx/pgvector dependencies)
- **Pinecone vector store**: `PineconeStore` (reqwest HTTP API)
- **HTML Loader**: `HTMLLoader` (regex text extraction, removes script/style)

### Changed
- **OpenAIChat**: Added `Clone` derive (supports PlanExecuteAgent / Streaming reuse)
- **Message**: Added `images` field (multimodal) + `additional_kwargs` with `serde(default)` for backward compatibility
- **Cleanup**: `compiled.rs` clippy fixes (type_complexity / collapsible_match / unnecessary_lazy_evaluations)

## [0.2.20] - 2026-05-05

### Fixed
- **create_resume_execution**: Fixed stripping `after_` prefix issue

### Changed
- **Documentation**: Updated HTML interrupt/checkpointer API

## [0.2.19] - 2026-05-05

### Added
- **Interrupt/Resume support**: LangGraph interrupt/resume execution
  - `last_checkpoint_state` state saving
  - `create_resume_execution` resume execution from interrupt point

### Changed
- **Documentation**: Updated interrupt/resume API documentation (Chinese and English)

## [0.2.18] - 2026-04-30

### Added
- **Output Parsers**: StrOutputParser + CommaSeparatedListOutputParser + JsonOutputParser + StructuredOutputParser + TypedOutputParser
- **Document Chains**: StuffDocumentsChain + RefineDocumentsChain + MapReduceDocumentsChain + MapRerankDocumentsChain
- **ConversationRetrievalChain**: Retrieval-augmented conversation with memory
- **Google Gemini**: GeminiChat (native API)
- **ChromaDB**: Lightweight vector database HTTP API
- **LLM Cache**: In-memory cache + TTL
- **Redis/SQLite storage**: RedisDocumentStore + SQLiteDocumentStore
- **Tools extensions**: Wikipedia + DuckDuckGo + PythonREPL
- **FewShotPrompt + ExampleSelectors**: Few-shot prompt templates + example selectors
- **LCEL composition operators**: RunnableSequence + RunnableParallel + RunnablePassthrough + RunnableLambda + BitOr trait
- **Qdrant**: `delete_by_metadata` method
- **MongoPersistentMemory**: Conditional compilation (only available when `mongodb-persistence` feature is enabled)

## [0.2.17] - 2025-04-24

### Added
- **Memory persistence**: Added PersistentMemory trait and MongoPersistentMemory implementation
  - `PersistentMemory` trait: Framework-level persistence interface, supports load_from_store/save_to_store/delete_session
  - `MongoPersistentMemory`: MongoDB storage, composes ConversationSummaryBufferMemory compression logic
  - `PersistenceConfig`: Configures auto_save/auto_load/token_limit
  - `MemoryData`: Memory data serialization structure
  - Framework handles compression algorithm, business layer handles storage implementation
- **ConversationSummaryBufferMemory**: Added `chat_memory_mut()` method for mutable access

## [0.2.16] - 2025-04-24

### Fixed
- **BM25 splitting algorithm**: Fixed Parent-Child splitting using simple character slicing that broke semantic boundaries
  - `InMemoryChunkedDocumentStore`: Uses `RecursiveCharacterSplitter` instead of `chars[start..end]`
  - `MongoChunkedDocumentStore`: Same change, MongoDB storage also uses semantic splitting
  - Separator priority: paragraph > line > period > space > character
  - Added chunk_overlap (default chunk_size / 10) to prevent boundary information loss

### Added
- **Documentation**: `docs/bm25_split_fix.md` with detailed explanation of splitting algorithm fix

## [0.2.15] - 2025-04-23

### Fixed
- **MongoChunkedDocumentStore**: Fixed compatibility issue of blocking methods inside tokio runtime
  - Uses `tokio::task::block_in_place` + `Handle::current().block_on` instead of creating a new runtime
  - Resolves "Cannot block the current thread from within a runtime" error

## [0.2.14] - 2025-04-23

### Changed
- **ChunkedDocumentStoreTrait**: Added blocking method support
  - `add_parent_document_blocking`: Synchronous add parent document
  - `get_parent_document_blocking`: Synchronous get parent document
  - `get_chunk_blocking`: Synchronous get chunk
  - `blocking_get_chunks_for_parent`: Synchronous get all chunks for a parent document
- **MongoChunkedDocumentStore**: Implemented blocking methods (using tokio runtime bridge)
- **ChunkedBM25Retriever/ChunkedBM25Index**: Changed to generic structs, supporting multiple DocumentStore backends
  - Default type parameter: `ChunkedBM25Retriever<S: ChunkedDocumentStoreTrait = ChunkedDocumentStore>`
  - Backward compatible: existing code continues to work without modification

### Fixed
- BM25 MongoDB persistence support: `MongoChunkedDocumentStore` can now be used as BM25 retriever storage backend

## [0.2.13] - 2025-04-22

### Added
- **LLM Providers**: Unified third-party LLM provider support
  - `DeepSeekChat`: DeepSeek API support
  - `MoonshotChat`: Moonshot (Kimi) API support
  - `QwenChat`: Alibaba Cloud Tongyi Qwen API support
  - `ZhipuChat`: Zhipu ChatGLM API support
  - `AnthropicChat`: Anthropic Claude API support
  - All providers use OpenAI-compatible interface or native API
- **Embeddings extensions**: New embedding generation services
  - `DeepSeekEmbeddings`: DeepSeek embedding generation
  - `QwenEmbeddings`: Tongyi Qwen embedding generation
- **Ollama enhancements**: Multimodal and tool calling improvements
  - Vision parameter support: `with_image()`, `with_images()`
  - Tool calling improvements: Better function calling support
  - Configuration enhancements: New `OllamaConfig` configuration options

### Changed
- **LangSmith Client**: `request_id` tracing enhancements
  - Optimized request tracing chain
  - Supports multi-level run tracing
- **Qdrant Vector Store**: Refactoring and optimization
  - Better error handling
  - Improved connection management
- **LangGraph Compiled**: State management improvements
- **MultiQuery Retriever**: Error handling optimization

### Configuration
- **Cargo.toml**: demo directory excluded (not uploaded to crates.io)

## [0.2.12] - 2025-04-19

### Documentation
- **Callbacks documentation**: Complete LangSmith tracing description
- **README**: Updated multi-Provider support list

## [0.2.11] - 2025-04-17

### Added
- **Document Loaders**: Document loader series
  - `TextLoader`: Plain text loading
  - `JSONLoader`: JSON document loading
  - `MarkdownLoader`: Markdown document loading
  - `PDFLoader`: PDF document extraction
  - `CSVLoader`: CSV data loading
- **MultiQuery Retriever**: Multi-query expanded retrieval
  - Automatically generates multiple related queries
  - Merges multi-query results
  - Improves retrieval recall rate
- **HyDE (Hypothetical Document Embeddings)**: Hypothetical document embeddings
  - Generates hypothetical answers based on questions
  - Uses hypothetical answers to retrieve relevant documents
- **Reranking**: Re-ranking module
  - Supports multiple re-ranking strategies
  - Improves retrieval precision

## [0.2.6] - 2025-04-18

### Added
- **LangGraph**: Graph workflow framework
  - `StateGraph`: State graph builder
  - `CompiledGraph`: Compiled executable graph
  - `GraphNode` trait + `SyncNode` + `AsyncNode`: Node abstractions
  - `GraphEdge` + `ConditionalEdge`: Edges and conditional routing
  - `StateSchema` trait + `AgentState`: State management
  - `Reducer` trait + `AppendReducer`: State update strategies
- **LangGraph Checkpointer**: Execution state persistence
  - `MemoryCheckpointer`: In-memory persistence
  - `ThreadSafeMemoryCheckpointer`: Thread-safe version
  - `FileCheckpointer`: File persistence
- **LangGraph Visualization**: Graph structure visualization output
  - `visualize_ascii()`: ASCII graphics
  - `visualize_mermaid()`: Mermaid diagram format
  - `visualize_json()`: JSON structure output
- **LangGraph Human-in-the-loop**: Human intervention mechanism
  - `interrupt_before`: Interrupt before execution
  - `interrupt_after`: Interrupt after execution
  - `resume()`: Resume execution from interrupt point
- **LangGraph Graph Validation**: Graph integrity validation
  - `validate_cycles()`: Infinite loop detection
  - `validate_unreachable_nodes()`: Orphan node detection
  - `validate_duplicate_edges()`: Duplicate edge detection
- **LangGraph Subgraph**: Subgraph nesting support
  - `SubgraphNode`: Subgraph node wrapper
  - State mappers: Parent-child graph state conversion
- **LangGraph Parallel**: Parallel node execution
  - `invoke_parallel()`: Execute multiple nodes in parallel
  - FanOut/FanIn pattern support
- **LangGraph Persistence**: Graph definition persistence
  - `GraphDefinition`: Graph definition structure
  - `NodeRegistry`: Node registry
  - `save_to_file()` / `load_from_file()`: Serialization/deserialization

### Tests
- Added `tests/langgraph/` directory (10+ test files)
- LangGraph basic tests, conditional edges, state management
- Async nodes, Checkpointer, visualization tests
- Human-in-the-loop, Subgraph, Parallel tests

### Documentation
- README.md updated core features list
- ROADMAP.md added LangGraph module details

## [0.2.5] - 2025-04-15

### Added
- **RetrievalQA**: One-stop retrieval QA Chain
  - Automatically retrieves relevant documents (RAG core)
  - Assembles Prompt (context + question)
  - LLM generates answer based on context
  - `query()` interface, one-line QA
  - `with_return_source_documents(true)` returns source documents
  - `with_prompt_template()` custom Prompt
  - `with_k()` configure retrieval count
- **RouterChain**: Conditional routing Chain
  - Automatically routes to different Chains based on input keywords
  - `LLMRouterChain` uses LLM for intelligent routing decisions
  - Supports default Chain (used when no match)
- **ConversationChain**: Conversation Chain with memory
  - Automatically saves and loads conversation history
  - Supports multi-turn conversation memory
  - `predict()` simplified interface
- **Memory system completion**: Complete conversation memory management
  - `ConversationBufferMemory`: No compression, saves all conversation history
  - `ConversationBufferWindowMemory`: Window truncation, keeps only the most recent k turns
  - `ConversationSummaryMemory`: LLM intelligent summarization, compresses old conversations
  - `ConversationSummaryBufferMemory`: Hybrid strategy, summary + recent conversations
  - `ChatMessageHistory`: Underlying message storage container
- **Streaming output enhancement**: Complete LLM stream_chat implementation
  - `stream_chat()`: Real-time per-token output
  - Typewriter effect, lower perceived latency for users
  - Supports streaming partial collection, mid-stream stop

### Tests
- Added `tests/unit/memory.rs` (Memory basic tests)
- Added `tests/unit/summary_buffer_memory.rs` (Compression trigger tests)
- Added `tests/unit/llm_stream.rs` (Streaming output tests)
- Added `tests/unit/retrieval_qa.rs` (RetrievalQA tests)
- Added `tests/unit/router_chain.rs` (RouterChain tests)

### Documentation
- USAGE.md added Memory detailed description
- USAGE.md added streaming output usage examples
- README.md updated Memory features list

## [0.2.4] - 2025-04-13

### Added
- **FunctionCallingAgent**: Agent using native Function Calling
  - Does not depend on text parsing, directly handles `tool_calls`
  - Type-safe: Tool parameters defined via JSON Schema
  - More reliable: Leverages model's native support, no dependency on Prompt Engineering
  - More efficient: Lower token consumption
- **to_tool_definition()**: Conversion function from BaseTool to ToolDefinition
  - Automatically generates JSON Schema from `args_schema()`
  - Simplifies tool binding workflow
- **Test directory**: Added `tests/function_calling/` dedicated to Function Calling tests
  - 5 test cases covering single-tool, multi-tool, system prompt and other scenarios
  - Comparison tests: ReActAgent vs FunctionCallingAgent

### Changed
- **OpenAI response parsing**: Fixed parsing error when `content` is null during Function Calling
  - `OpenAIMessage.content` changed to `Option<String>`
  - `OpenAIMessage.finish_reason` changed to `Option<String>`
- **Project structure**: Added `function_calling/` submodule under `agents/` directory
- **Exports**: Added `FunctionCallingAgent` and `to_tool_definition` public exports

### Documentation
- README added FunctionCallingAgent usage examples
- Added internal documentation explaining the differences and applicable scenarios of the two Agent types

## [0.2.3] - 2025-04-11

### Changed
- Removed Python reference comments from source code to keep codebase clean

## [0.2.2] - 2025-04-11

### Added
- **Callback System**: Complete execution tracing and monitoring framework
  - `CallbackHandler` trait: Defines LLM/Chain/Tool/Retriever callback interfaces
  - `CallbackManager`: Multi-handler management and dispatch
  - `StdOutHandler`: Console log output
  - `LangSmithHandler`: LangSmith platform tracing integration
  - `RunTree`: Run hierarchy and trace ID management
  - `RunType`: LLM/Chain/Tool/Retriever type enum
- **Tool Callbacks**: Full lifecycle tracing of tool execution
  - `on_tool_start`: Log input when tool starts
  - `on_tool_end`: Log output when tool completes
  - `on_tool_error`: Log error when tool fails
- **Tool Calling enhancements**: Complete OpenAI function calling support
  - `bind_tools()`: LLM binds tool definitions
  - `ToolDefinition`: Tool definition structure (name, description, parameters)
  - `ToolCall` / `ToolCallResult`: Tool call parsing
  - `with_structured_output<T>()`: Structured output method
  - `StructuredOutput<T>`: Generic structured output wrapper
  - `StructuredTool<T>`: Generic structured tool wrapper
- **Runnable interface**: LCEL base trait
  - `Runnable<Input, Output>`: Unified execution interface
  - `RunnableConfig`: Configuration supporting callbacks, tags, metadata
  - `invoke()` / `batch()` methods

### Changed
- `OpenAIChat` implements `Runnable<Vec<Message>, String>` trait
- `RunnableConfig` supports callback system integration (`with_callbacks()`)
- AgentExecutor automatically triggers tool callbacks

### Documentation
- Added `docs/internal/ROADMAP.md`: Feature development roadmap
- Added `docs/internal/FEATURE_PLAN.md`: Detailed implementation plan
- README updated with callback system usage examples

## [0.2.1] - 2025-04-09

### Changed
- **Project Structure Cleanup**: Reorganized documentation and tests
  - Moved internal docs to `docs/internal/` (not published)
  - Moved test files from root to `tests/` directory
  - Removed `examples/` directory (examples now in tests)
- **Git Configuration**: Updated `.gitignore` to exclude AI tool directories
  - Added `.sisyphus/` to gitignore
  - Added `docs/internal/` to gitignore
- **Documentation**: Updated README with complete RAG + LLM examples

### Removed
- Removed `examples/` directory and Cargo.toml example configurations
- Removed internal documentation from git tracking

## [0.2.0] - 2025-04-07

### Added
- **Complete RAG + LLM Integration**: Full retrieval-augmented generation pipeline
  - `OpenAIEmbeddings`: Real AI-powered vector generation
  - Automatic vector generation in `add_documents()`
  - Batch embedding API calls for efficiency
- **Qdrant Vector Database Support**: Production-ready vector storage
  - `QdrantVectorStore`: Full integration with Qdrant
  - `QdrantConfig`: Configurable vector size, distance metrics
  - Feature-gated: `qdrant-integration` feature
- **Comprehensive RAG Test Suite**: 6 complete tests with real API calls
  - `test_inmemory_embeddings_real`
  - `test_rag_inmemory_full_pipeline`
  - `test_rag_with_document_splitting`
  - `test_rag_qdrant_full_pipeline`
  - `test_compare_memory_vs_qdrant`
  - `test_rag_multi_turn_conversation`

### Changed
- **Vector Generation**: Now automatic via `retriever.add_documents(docs)`
- **README**: Added complete RAG + LLM examples with real embeddings

## [0.1.2] - 2024-04-07

### Added
- **Prompts Module**: New `PromptTemplate` and `ChatPromptTemplate` for flexible prompt engineering
  - `PromptTemplate`: String template with `{variable}` placeholders
  - `ChatPromptTemplate`: Multi-message template for chat scenarios
- **OpenAIError Export**: `OpenAIError` is now publicly accessible from `langchainrust::language_models::openai`
- **Example Configuration**: All examples configured in `Cargo.toml` for easy running
- **LICENSE File**: MIT License for open source distribution

### Changed
- **Refactored Examples**: All examples updated to match current API
  - Fixed `chain_pipeline.rs` to use proper LLMChain API
  - Fixed `memory_conversation.rs` to use `ChatMessageHistory`
  - Fixed `full_pipeline.rs` to work with current components
  - Removed unused imports in `multi_tool_agent.rs` and `rag_demo.rs`
- **Removed Reference Comments**: Cleaned up "reference Python version" comments from all source files
- **Improved Documentation**: 
  - Rewritten README with bilingual support (English/Chinese)
  - Updated examples/README with clearer structure
  - Added comprehensive API usage examples

### Fixed
- All examples now compile and run successfully
- Proper trait imports (`BaseChain`, `BaseMemory`) in examples
- Type annotation issues resolved in chain examples

### Documentation
- Bilingual README (English + Chinese)
- Improved code examples with error handling
- Added configuration tables and feature descriptions
- Cleaner project structure documentation

## [0.1.1] - 2024-03-XX

### Added
- Initial release with core features
- LLM support (OpenAI compatible)
- ReActAgent with tool calling
- Memory management
- Chains (LLMChain, SequentialChain)
- RAG components
- Built-in tools (Calculator, DateTime, Math, URLFetch)

[0.16.0]: https://github.com/atliliw/langchainrust/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/atliliw/langchainrust/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/atliliw/langchainrust/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/atliliw/langchainrust/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/atliliw/langchainrust/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/atliliw/langchainrust/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/atliliw/langchainrust/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/atliliw/langchainrust/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/atliliw/langchainrust/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/atliliw/langchainrust/compare/v0.7.1...v0.7.2
[0.7.0]: https://github.com/atliliw/langchainrust/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/atliliw/langchainrust/compare/v0.5.2...v0.6.0
[0.5.0]: https://github.com/atliliw/langchainrust/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/atliliw/langchainrust/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/atliliw/langchainrust/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/atliliw/langchainrust/compare/v0.3.0...v0.4.0
[0.2.14]: https://github.com/atliliw/langchainrust/compare/v0.2.13...v0.2.14
[0.2.13]: https://github.com/atliliw/langchainrust/compare/v0.2.12...v0.2.13
[0.2.12]: https://github.com/atliliw/langchainrust/compare/v0.2.11...v0.2.12
[0.2.11]: https://github.com/atliliw/langchainrust/compare/v0.2.6...v0.2.11
[0.2.6]: https://github.com/atliliw/langchainrust/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/atliliw/langchainrust/compare/v0.2.4...v0.2.5
[0.2.3]: https://github.com/atliliw/langchainrust/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/atliliw/langchainrust/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/atliliw/langchainrust/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/atliliw/langchainrust/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/atliliw/langchainrust/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/atliliw/langchainrust/releases/tag/v0.1.1
