# 0.34.0 Functional Audit

Baseline: commit `767af55` plus the existing uncommitted working-tree changes as
of the start of this audit. This is a source review, not a clean-commit audit.
The runtime crate and release process are excluded by request. No functional
source is changed by this audit. Findings are distinguished from hypotheses;
absence of findings does not prove an area is bug-free.

The working tree changed while this audit was in progress. Source now contains
fixes or tests tagged FA-118 through FA-142 for several findings; their original
descriptions below are historical until individually rechecked. A source tag or
test presence alone is not proof that a fix works, and tests have not been run
in this audit.

## Coverage tracker

| Area | Status | Scope / remaining work |
| --- | --- | --- |
| Agent execution, tools, approvals, streaming | Partial | Approval claim failure/reclaim and stream backpressure reviewed; remaining execution paths and tools not comprehensively reviewed |
| Model providers, router, embeddings | Partial | OpenAI chat/Responses stream handling and SSE framing, router budget admission and streaming usage, embedding cache reviewed; other providers, integrations and embedding implementations remain |
| RAG and vector/document stores | Partial | Sentence-window results, hybrid replacement, in-memory and file vector write/search/scan paths inspected; other retrievers and store implementations remain |
| Sessions, memory, persistence | Partial | Event and legacy session chat, fork, compaction/replay and checkpoint paths plus file memory inspected; other stores and crash recovery remain |
| LangGraph execution and checkpoints | Partial | Configured invoke fan-out, reducer merge, SQLite migration and Redis checkpoint paths inspected; other scheduling and checkpoint recovery remain |
| Chains, prompts, LCEL | Partial | Sequential and conversation memory, document-chain streaming, structured-output parsing and type-erased LCEL transform inspected; other chains, prompts and LCEL paths remain |
| MCP and A2A | Partial | Gateway synchronization, namespace registration and A2A task send, cancel, list and execution inspected; other paths remain |
| Evaluation, guardrails, observability | Partial | Verifier and trajectory scoring, judge reliability, retrieval and PII rails, ledger read/append inspected; other evaluation, guardrail and ledger paths remain |
| CLI and public facade | Partial | Ledger show/explain inspected; other commands and public facade remain |
| External services and real model integration | Not checked | Requires running services / credentials |
| Runtime and release | Excluded | Explicitly outside scope |

## Crate-level coverage inventory

`Targeted` means only the named paths have been inspected; it does not mean the
crate has been reviewed completely. `Not checked` means no audit credit is
claimed for this pass, even if a prior conversation inspected the crate.

| Crate / area | Status | Inspected in this pass | Remaining work |
| --- | --- | --- | --- |
| `lc-agents` | Targeted | Approval failure/heartbeat, stream send/receive and SSE framing, function-calling stream, ReAct parsing, budget hook, plan-execute, adaptive RAG/CRAG, deep-research gap handling, parallel tool gate, sequential/fan-out/supervisor/group orchestration and transcript reading; inspected Reflexion/ReWOO/ToT/LATS entry paths | Remaining orchestrator execution, tools, hooks and resume stores |
| `lc-core` | Targeted | Router admission/usage, erased transform, runnable retry/fallback/parallel/assign, structured streaming, SSRF address classification | Other runnable composition, parsers, HTTP/retries and tool APIs |
| `lc-providers` | Targeted | OpenAI chat/Responses, Gemini, Anthropic, Ollama and Bedrock stream loops; SSE and Bedrock event framing | Non-stream requests, remaining providers, tools/media, real service behavior |
| `lc-embeddings` | Targeted | Cache lookup/invalidation, OpenAI/Cohere/compatible and multimodal request paths, local token offsets, retry policy and token-bucket limiter | Other local inference and embedding implementations |
| `lc-rag` | Targeted | Sentence window, hybrid replacement, recursive/ensemble/parent/multi-query, HyDE, RAPTOR and compression retrieval, contextual enhancement, semantic cache, late/semantic chunking, graph persistence; text/CSV/JSON/Markdown, sitemap, SQL, email, XLSX, EPUB, PPTX, DOCX and git loaders | Other retrieval, loaders, rerankers and indexes |
| `lc-vector-stores` | Targeted | Memory/file add, upsert, search and scan; Chroma initialization/write/search; Pinecone serialization/retrieval; Qdrant write/filter/get; Elasticsearch search/get; Weaviate CRUD paths | Other deletion/recovery and remote backend paths |
| `lc-sessions` | Targeted | Event manager chat, tool event, compaction, checkpoint; memory/file event append and fork; legacy manager chat and clear | Further store failure modes, cross-process recovery and other legacy APIs |
| `lc-memory` | Targeted | File operations, two-tier put/consolidate/forget, vector memory, buffer/window/summary, context manager and trimming | Remaining retrieval and persistence |
| `lc-langgraph` | Targeted | Configured/static fan-out, Send execution, stream scheduling, reducer merge, territory checkpoint lookup and editing, SQLite migration and Redis insertion paths | Remaining checkpoint backend operations and graph execution |
| `lc-chains` | Targeted | Sequential stream finalization; conversation and conversation-retrieval memory and stream paths; map-reduce map and hierarchy paths | Other chains, errors, memory and streaming |
| `lc-mcp` | Targeted | Gateway sync/calls, namespace, stateless MRTR, pagination, connection manager, stdio ownership, Streamable HTTP session setup, subscriptions, tenant wrapper and sampling wire types | Remaining transport lifecycle, server and gateway paths |
| `lc-a2a` | Targeted | Task send/continue/cancel/list, worker, resilience fallback/wait, SSE decoding, push configuration and bearer authentication | Other routes, store semantics, streaming and authentication |
| `lc-evaluation` | Targeted | Judge verifier scoring, LLM judge and pairwise verdict parsing; runner aggregation, report comparison, BLEU, trajectory matching, rule and faithfulness evaluators | Other metrics, evaluators and datasets |
| `lc-guardrails` | Targeted | Retrieval rail, runner validation, guarded streaming lifecycle and PII streaming hold-back | Remaining guardrails, configuration and hooks |
| `lc-observability` | Targeted | JSONL, SQLite and PostgreSQL ledger read/append/sequence paths; standalone JSONL metrics sink writes | Backend failure injection, live database integration and tracing/exporters |
| `lc-cli` | Targeted | Command dispatch, init/run, eval, ledger show/explain and serve backend setup | Serving request behavior and scaffold compilation |
| `lc-prompts` | Targeted | Template parser, string/chat formatting, few-shot selection and formatting, registry registration | Other renderers and selector behaviors |
| `lc-schema` | Targeted | Message ordered-parts contract, text projection and media helpers | Other message operations and media formats |
| `lc-shared` | Targeted | Recursive splitter, memory decision ledger and tolerant JSON repair pipeline | Other decision behavior and shared utilities |
| `lc` | Targeted | Chat model wrapper invocation, streaming and tool binding | Remaining public facade and feature combinations |
| `lc-callbacks` | Targeted | Batch exporter flush lifecycle, edge buffer and handler circuit breaker | Remaining callbacks, tracing and exporters |
| `lc-tools` | Targeted | File tool path handling, SQL whitelist, arithmetic parser, URL fetch, HTTP tool, SSRF delegation, hosted search, Wikipedia, DuckDuckGo, date arithmetic, and local sandbox/REPL execution | Other network tools, sandbox backends, connectors and remaining tools |
| `lc-tools-derive` | Targeted | Attribute parsing, generated invocation and return handling | Other signatures, generated schema and edge cases |
| `lc-testkit` | Targeted | Exact replay matching, model recording and tool binding; wire fixture server | Golden fixtures, streaming edge cases and other helpers |
| `lc-runtime` | Excluded | None | Excluded at user's request |
| Release process and live integrations | Excluded / not checked | None | Release excluded; real services and model calls not run |

## Findings

### FA-01: Sequential stream can commit a failed partial turn

- Area: `lc-chains/src/sequential_chain.rs` (stream finalization).
- Evidence: source path confirmed; no execution test yet.
- Trigger: a child stream yields `Err` and then an `Ok` token marked `is_final`.
- Effect: the error branch sets `failed = true`, but the final-token branch saves
  the accumulated text and forwards success without checking `failed`. A caller
  that continues polling can therefore persist a failed partial conversation.
- Scope: only the sequential chain wrapper with memory; the two conversation
  chains have separate implementations.

### FA-02: Failed approval recovery can replay side effects after claim expiry

- Area: `lc-agents/src/executor/engine.rs` (failed resume),
  `lc-agents/src/resume.rs` (`FileResumeStore::claim_with_path`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a resumed run executes a side-effecting tool, subsequently fails, and
  durable progress cannot be loaded or saved to the claim. The claim is retained,
  but its heartbeat stops when the resume call exits.
- Effect: after the claim TTL, the file store reclaims the old claim containing
  the original progress. A later resume can execute the same tool again. The
  logged fail-closed intent is therefore only temporary for this backend.

### FA-03: Slow agent stream can terminate silently after losing an event

- Area: `lc-agents/src/executor/stream.rs` (`StreamTx::send` and
  `AgentEventStream::poll_next`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a consumer keeps the stream alive without polling for over 30 seconds
  while its bounded channel is full, then resumes reading.
- Effect: the pending send is discarded and cancellation is signaled, but the
  receiver only forwards channel items and no timeout error is enqueued. After
  draining buffered items it can observe EOF without a final answer or error.

### FA-04: MCP namespace registration can leave a server permanently unsyncable

- Area: `lc-mcp/src/tool_namespace.rs` (`register`),
  `lc-mcp/src/gateway/mod.rs` (`sync`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a server returns multiple tools and a later tool conflicts under
  `ToolConflict::Reject`, or repeats an earlier fully qualified name.
- Effect: earlier tools are inserted into the namespace before the error, while
  gateway definitions and the synced marker are not installed. Retrying sync
  fails on the already inserted first tool, even if the original conflict was
  resolved. The method documents partial registration, but the resulting
  gateway state cannot be recovered by an ordinary sync retry.

### FA-05: Equal cumulative streaming usage reports are counted twice

- Area: `lc-core/src/router_llm/mod.rs` (`usage_delta`).
- Evidence: source-confirmed arithmetic; actual occurrence depends on provider
  or gateway reporting behavior and has not been integration-tested.
- Trigger: the same cumulative token usage is reported on two stream chunks.
- Effect: the equal-value branch treats the second cumulative report as a fresh
  delta, inflating token and cost budgets and potentially tripping the breaker.
  Equal deltas and repeated cumulative totals are indistinguishable from the
  numeric values alone, so preserving both requires an explicit usage mode.

### FA-06: Session retry protection does not cross manager instances

- Area: `lc-sessions/src/events/manager.rs` (`new` and `chat`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: two independently constructed managers share an event store and a
  persistent or shared memory. One manager saves a turn to memory but its event
  batch append fails; a retry is sent to the other manager.
- Effect: the pending response and memory-write marker belong to the first
  manager, not the shared store. The second manager calls the model and saves
  another memory turn, potentially duplicating the user input and diverging
  from the event log. The marker is also lost on process restart.

### FA-07: A2A cancellation can miss the worker's cancellation signal

- Area: `lc-a2a/src/server/routes.rs` (`handle_tasks_send`,
  `handle_tasks_send_continue`, `handle_tasks_cancel`),
  `lc-a2a/src/server/execution.rs` (`run_task`).
- Evidence: source-confirmed interleaving; no execution test yet.
- Trigger: cancel arrives after task persistence but before its cancellation
  handle is inserted. The task ID can be known from an existing task or a
  concurrent idempotent request.
- Effect: cancel marks the task cancelled but finds no handle to signal. The
  subsequent worker still invokes the chain even if it reads the cancelled
  state, because the state transition guard does not return early. Side effects
  can therefore occur after a successful cancellation.

### FA-08: A2A task pagination restarts after cursor task disappears

- Area: `lc-a2a/src/server/routes.rs` (`handle_tasks_list`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a task used as `nextCursor` is removed or expires before the next
  page is requested, or becomes invisible under the current filter.
- Effect: the position lookup falls back to zero and returns the first page
  again, causing duplicates and potentially a non-terminating pagination loop.
  Task IDs are sorted, so positioning after the cursor key can avoid the reset.

### FA-09: Tool-use event pair can be partially persisted

- Area: `lc-sessions/src/events/manager.rs` (`record_tool_use`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: the first event append succeeds and the second append fails or the
  task is cancelled between them.
- Effect: the event log contains a tool call without its result. A retry writes
  a second tool call before the result, so replay can expose duplicated or
  incomplete tool activity. The store already exposes `append_batch`, used by
  chat turns to commit their pair together.

### FA-10: Judge verifier truncates multi-digit scores

- Area: `lc-evaluation/src/verifier.rs` (`JudgeVerifier::verify`).
- Evidence: source-confirmed parsing; no execution test yet.
- Trigger: `with_max_score(10)` or higher is used and the model returns `10`.
- Effect: the parser takes only the first ASCII digit, returning score `1`
  instead of `10`; candidate ranking and normalized scores can be wrong. It
  also accepts the digit of a negative value instead of rejecting it.

### FA-11: LangGraph configured fan-out drops caller configuration and limit

- Area: `lc-langgraph/src/compiled/invoke.rs` (`invoke_with_config`),
  `compiled/stream.rs` (`execute_parallel_branches`), and `compiled/invoke.rs`
  (`invoke_from_node_with_count`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: `invoke_with_config` reaches a static fan-out, with caller metadata,
  debug enabled, or a recursion limit lower than the graph's configured limit.
- Effect: static branches are executed without the supplied config and use the
  graph's own recursion limit. Branch nodes cannot see caller metadata and can
  execute beyond the requested bound, including side effects, before control
  returns to the caller-bounded main path. Runtime Send branches use a separate
  path that does receive the config and limit.

### FA-12: Structured streaming can treat truncated output as complete

- Area: `lc-core/src/structured_output/streaming.rs`
  (`StructuredStreamProcessor::poll_next`) and
  `lc-core/src/structured_output/parser.rs` (`finalize`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a model stream closes normally after only part of a JSON object has
  been emitted, or the final buffer is invalid after a partial value was yielded.
- Effect: `finalize` attempts to repair incomplete JSON, and finalization errors
  are suppressed if an earlier partial value existed. Consumers can receive a
  partial/default-filled value followed by clean EOF even though the documented
  final item is supposed to be complete.

### FA-13: JSONL ledger repair overwrites the beginning of a valid final record

- Area: `lc-observability/src/ledger.rs` (`JsonLinesLedger::append`).
- Evidence: source-confirmed file positioning; no execution test yet.
- Trigger: an existing ledger ends with a complete JSON event lacking its final
  newline, then another event is appended.
- Effect: the file is opened read/write with its cursor at offset zero. The
  repair branch writes a newline before seeking to EOF, overwriting the first
  byte rather than appending a terminator. The following record is then appended
  to the unterminated record and subsequent loads fail with corruption. Seek to
  the end before writing the missing newline.

### FA-14: OpenAI Responses stream silently skips malformed content events

- Area: `lc-providers/src/openai/responses/model.rs`
  (`stream_chat_internal_with_cancel`).
- Evidence: source-confirmed control flow; no provider integration test yet.
- Trigger: a known text-delta or output-item event has malformed data or a
  shape the tagged enum cannot deserialize, followed by a valid completed event.
- Effect: the parse error is logged at debug level and skipped; the completed
  event ends the stream successfully, so text or tool calls can silently be
  missing. Forward compatibility for unknown event types needs to be separated
  from failures to parse known content-bearing events.

### FA-15: Chat prompt substitution does not reach ordered content parts

- Area: `lc-prompts/src/chat_prompt_template.rs` (`format_with`,
  `format_with_messages`), `lc-providers/src/openai/chat/mod.rs`
  (`message_to_openai_format`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a chat template contains a human message with ordered text content
  parts and a variable in those parts, then is formatted for an OpenAI call.
- Effect: variable discovery and substitution only inspect `Message::content`;
  ordered text blocks remain unchanged. OpenAI treats those blocks as
  authoritative, so the model receives the literal placeholder or stale text
  instead of the formatted prompt. Media ordering must be preserved when fixing.

### FA-16: Length-based few-shot selection can exceed its configured cap

- Area: `lc-prompts/src/few_shot.rs` (`LengthBasedExampleSelector`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: the first example is longer than the available budget, including a
  zero maximum; or a custom separator is longer than the fixed 10-character
  allowance used by the selector.
- Effect: `selected.is_empty()` forces the oversized first example to be
  selected, and the actual separator length is never passed to the selector.
  The resulting prompt can exceed the advertised character limit, leading to
  oversized model input. Prefix/suffix rendering and joining also need to be
  considered when defining an exact full-prompt cap.

### FA-17: Batch export interval does not flush an idle partial batch

- Area: `lc-callbacks/src/export/batch.rs` (`record`, `enqueue`, `flush`,
  `trace_flush_callback`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: fewer than `batch_size` events arrive before the flush interval,
  then the exporter stays alive without further events or explicit flush calls.
- Effect: no timer is scheduled; elapsed time is checked only during a later
  record or flush. The events remain in memory indefinitely despite the
  documented interval guarantee, and can be lost if the process terminates.

### FA-18: File tool cannot create missing parent directories

- Area: `lc-tools/src/extended/file.rs` (`safe_path`, `write`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: `write("new_dir/file.txt", ...)` when `new_dir` does not exist.
- Effect: `safe_path` requires the parent to canonicalize before `write` reaches
  `create_dir_all`, so the operation fails although the write API promises to
  create parent directories. Any fix must preserve the sandbox path boundary.

### FA-19: CLI serve advertises a model without configuring the actual model

- Area: `lc-cli/src/serve.rs` (`run`), `lc-providers/src/openai/config.rs`
  (`OpenAIConfig::from_env_result`).
- Evidence: source-confirmed configuration flow; no live-model test yet.
- Trigger: `serve` receives a model argument different from `OPENAI_MODEL`, or
  neither is set (the serve label defaults to `gpt-4o-mini`, the provider to
  `gpt-3.5-turbo`).
- Effect: `model_id` is passed to the compatibility router, but the OpenAI
  client is independently built from environment defaults. Requests can run on
  a different model than the requested or advertised one, affecting behavior
  and cost. This applies to the model, chain, and agent backends.

### FA-20: Failed export-buffer write loses the pending batch

- Area: `lc-callbacks/src/export/batch.rs` (`BatchExporter::flush`).
- Evidence: source-confirmed control flow; no failure-injection test yet.
- Trigger: sink delivery fails and the subsequent disk buffer write also fails,
  for example because the buffer directory becomes unwritable.
- Effect: `take_pending` has already removed the events from memory and
  `buffer.push(&batch)?` returns the disk error without restoring them. A later
  flush cannot retry the batch, even though the exporter still exists.

### FA-21: Independently opened export buffers can overwrite each other

- Area: `lc-callbacks/src/export/edge_buffer.rs` (`open`, `push`).
- Evidence: source-confirmed control flow; no concurrency test yet.
- Trigger: two `EdgeBuffer` instances open the same directory before either
  writes, then each pushes a batch.
- Effect: each instance initializes an independent `next_seq` from the same
  directory scan. Both use the same filename and `std::fs::write` truncates the
  first batch, silently losing it. The instance-local mutex does not coordinate
  other instances or processes.

### FA-22: File event batches can persist only the first half of a turn

- Area: `lc-sessions/src/events/file_store.rs` (`write_events_append`,
  `append_locked`), `events/manager.rs` (`chat`).
- Evidence: source-confirmed failure path; no fault-injection test yet.
- Trigger: an append of the user/assistant batch suffers a partial write or a
  crash after the first complete JSON line has reached the file.
- Effect: `write_all` and a single `sync_data` do not make a multi-line append
  atomic. Tail repair keeps the complete first line, leaving an orphan user
  event although the manager relies on all-or-nothing batch persistence. A
  retry may derive a new event id from that partial log.

### FA-23: Concurrent memory promotion and write can resurrect stale content

- Area: `lc-memory/src/semantic.rs` (`TwoTierMemory::put`,
  `consolidate_namespace`).
- Evidence: source-confirmed interleaving; no concurrency test yet.
- Trigger: a put observes that a key is absent from the long tier; concurrently
  consolidation removes its old short-tier value and promotes it to long; then
  the put inserts the new short-tier value without writing through to long.
- Effect: after short-tier eviction, a read falls back to the older promoted
  value. The long-tier presence check and promotion/write are not one atomic
  operation, so the write-through fix does not cover this interleaving.

### FA-24: LangGraph may resume an interrupt from an unrelated latest checkpoint

- Area: `lc-langgraph/src/compiled/graph.rs` (`resolve_checkpoint_by_id`,
  `create_resume_execution`, `resume_from_interrupt`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: the interrupt's stamped checkpoint is missing, belongs to a refused
  territory, or lookup encounters a backend error, and a newer checkpoint
  exists for another execution.
- Effect: lookup errors are converted to `None` and the code resumes from the
  latest checkpoint. The human decision can be applied to the wrong state and
  node, potentially causing wrong output or side effects. The fallback is
  documented for pruning, but the implementation also treats lookup failures
  as pruning and cannot establish that the latest state belongs to that run.

### FA-25: SSRF IPv6 link-local filter misses most of the /10 range

- Area: `lc-core/src/ssrf.rs` (`is_private_ipv6`).
- Evidence: source-confirmed address classification; no network test yet.
- Trigger: a guarded URL resolves to a link-local address from `fe81::/16`
  through `febf::/16` (the documented link-local block is `fe80::/10`).
- Effect: the code checks whether the first segment equals `0xfe80`, instead of
  masking the first 10 bits, so the rest of the link-local range passes the
  private-address test. Reachability depends on the host's network setup, but
  classification itself is incorrect for the SSRF boundary.

### FA-26: SSRF IPv4 filter rejects public addresses outside intended ranges

- Area: `lc-core/src/ssrf.rs` (`is_private_ipv4`).
- Evidence: source-confirmed address classification; no network test yet.
- Trigger: a public address falls within `192.0.0.0/16`, `192.88.0.0/16`, or
  `198.51.0.0/16` but outside the specific /24 ranges named in comments.
- Effect: classification only checks the first two octets, so valid public
  destinations in those /16s are blocked by guarded URL fetches.

### FA-27: HTTP tool reports failed HTTP responses as successful tool output

- Area: `lc-tools/src/extended/http.rs` (`HTTPTool::get`, `post`).
- Evidence: source-confirmed control flow; no HTTP integration test yet.
- Trigger: the server returns a 4xx, 5xx, or a non-followed POST redirect.
- Effect: the methods never inspect the response status and return the body as
  `Ok`, so callers can treat an error page or rejected write as success. They
  also discard the bounded-body truncation flag, making truncated responses
  indistinguishable from complete responses.

### FA-28: URL text extraction retains multiline scripts and styles

- Area: `lc-tools/src/url_fetch.rs` (`SCRIPT_REGEX`, `STYLE_REGEX`,
  `extract_text`).
- Evidence: source-confirmed regex semantics; no execution test yet.
- Trigger: a script or style element contains a newline, as is common in HTML.
- Effect: Rust regex `.` does not match newlines by default, so the removal
  patterns do not match the whole element. Subsequent tag removal leaves script
  or style source in the returned text, polluting the content sent downstream.

### FA-29: Pairwise judge text fallback cannot parse requested A/B verdicts

- Area: `lc-evaluation/src/pairwise.rs` (`PairwiseJudge::ask`, `parse_pick`).
- Evidence: source-confirmed control flow; no model test yet.
- Trigger: a model without tool binding answers the requested `a` or `b` as
  plain text in the fallback path.
- Effect: `parse_pick` recognizes ties and words such as `first` or `second`,
  but does not recognize a standalone `a` or `b`, so a valid requested verdict
  returns a parse error and the pairwise comparison fails.

### FA-30: Stateless MCP MRTR resends bypass the configured method rate limit

- Area: `lc-mcp/src/client_stateless.rs` (`send`, `check_rate_limit`).
- Evidence: source-confirmed control flow; no transport test yet.
- Trigger: a method returns `input_required` and the client resends the request
  one or more times as part of the MRTR exchange.
- Effect: the limiter is checked once before entering the resend loop, even
  though its API documents a check before every send. One admitted logical
  request can therefore produce multiple network requests beyond the configured
  per-method limit.

### FA-31: Parallel tool budget is checked after launching the batch

- Area: `lc-agents/src/executor/tool_gate.rs` (`execute_many`),
  `executor/budget.rs` (`budget_tool_gate`).
- Evidence: source-confirmed control flow; no concurrency test yet.
- Trigger: several parallel tool actions are submitted with fewer remaining
  tool-call slots than actions, and they begin executing before a result joins.
- Effect: all tasks are launched before completed executions are counted, so
  more side-effecting tools can start than the configured cap. The post-result
  check also uses `>=`, returning a budget error when the final completed tool
  exactly reaches the cap even if no additional tool remains to start.

### FA-32: Pinecone round-trip loses document content when metadata uses `content`

- Area: `lc-vector-stores/src/pinecone.rs` (`build_upsert_body`, `query_impl`,
  `get_document`).
- Evidence: source-confirmed serialization; no Pinecone integration test yet.
- Trigger: a document has body `A` and caller metadata containing a `content`
  key with value `B` (or a non-string value).
- Effect: the write keeps the caller's metadata value and never stores `A` in
  the reserved read-back field; search/get returns `B` (or an empty body).
  The metadata collision is accepted silently even though retrieval needs the
  original document text.

### FA-33: CSV loader accepts a missing content column when there are no rows

- Area: `lc-rag/src/loaders/csv.rs` (`CSVLoader::load`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a header-only CSV does not contain the configured content column.
- Effect: the missing-column check is inside the record loop, which never runs,
  so loading returns an empty successful result instead of the documented error.
  A misspelled column can silently produce an empty index.

### FA-34: Markdown heading split treats fenced code as document headings

- Area: `lc-rag/src/loaders/markdown.rs` (`split_by_headings`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a fenced code block contains a line such as `# comment` matching the
  configured heading level.
- Effect: the loader splits the code block into unrelated documents and assigns
  the comment as a heading. Blank lines are also discarded, changing code and
  paragraph boundaries in the indexed content.

### FA-35: Multi-query scored and unscored retrieval can return different documents

- Area: `lc-rag/src/multi_query.rs` (`retrieve_multi`,
  `retrieve_multi_with_scores`).
- Evidence: source-confirmed ranking arithmetic; no execution test yet.
- Trigger: one document has sum score 1.0 across three query results, while
  another has score 1.1 from one result, and final `k` is 1.
- Effect: unscored retrieval ranks by the sum and returns the second; scored
  retrieval applies an additional count multiplier and returns the first.
  Asking for scores changes which documents are retrieved rather than only
  attaching the score.

### FA-36: Semantic splitter does not honor its character size setting

- Area: `lc-rag/src/semantic_splitter.rs` (`split_text`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: input contains multibyte characters or one sentence longer than
  `max_chunk_size`.
- Effect: length comparison uses UTF-8 bytes rather than the documented
  characters; an oversized single sentence is returned whole without any size
  check. Chunks can therefore be cut too early or exceed the configured bound.

### FA-37: Text loader reports incorrect line numbers after blank lines

- Area: `lc-rag/src/loaders/text.rs` (`TextLoader::load`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: line-split loading processes a file with blank lines before content.
- Effect: blank lines are filtered before enumeration, so `line_number` counts
  only nonempty lines rather than the source line. Streaming loading counts
  physical lines, making the two APIs disagree and producing wrong citations.

### FA-38: Dynamic fan-in lookup ignores later runtime fan-in edges

- Area: `lc-langgraph/src/compiled/stream.rs` (`find_fan_in_target`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: two or more runtime-injected fan-in edges exist, and the first does
  not match the current fan-out sources while a later one does.
- Effect: the runtime lookup calls `find` for the first fan-in before testing
  its sources, then moves on to static edges instead of examining later runtime
  fan-ins. The graph can miss the join and terminate that branch early.

### FA-39: Structured multi-query output ignores the configured query count

- Area: `lc-rag/src/multi_query.rs` (`generate_queries`, `parse_queries`).
- Evidence: source-confirmed control flow; no model test yet.
- Trigger: a model returns more structured query strings than `num_queries`.
- Effect: unlike the text fallback, the structured path returns the entire
  array without applying the configured limit. Each extra query triggers a
  retriever call, increasing backend work and changing ranking.

### FA-40: Concurrent guarded streams share stateful redaction buffers

- Area: `lc-guardrails/src/guarded_agent.rs` (`invoke_stream`),
  `lc-guardrails/src/pii.rs` (`PiiRedactionGuardrail`).
- Evidence: source-confirmed ownership and interleaving; no concurrency test yet.
- Trigger: start a second stream on the same guarded agent (or using the same
  shared rail) before consuming the first stream to completion.
- Effect: runner clones share the same rail `Arc`; starting the second stream
  resets its buffer while the first remains active, and both then append/flush
  the same state. Output can be lost, mixed between callers, or redacted against
  the wrong stream. Each invocation requires isolated state or serialization.

### FA-41: Guarded stream may finalize successfully after an error

- Area: `lc-guardrails/src/guarded_agent.rs` (`invoke_stream`).
- Evidence: source-confirmed stream composition; no execution test yet.
- Trigger: an inner-stream error or a blocked chunk is returned and the caller
  continues polling.
- Effect: the phase-one stream is chained to an unconditional finalizer. Once
  the inner stream ends, buffered state can be flushed and a final success
  marker emitted despite the earlier failure, making the result ambiguous and
  potentially releasing buffered output after a guardrail block.

### FA-42: Message media helpers ignore ordered content parts

- Area: `lc-schema/src/messages/message.rs` (`clear_media`, `has_images`,
  `is_multimodal`, `media_parts`).
- Evidence: source-confirmed control flow; no provider test yet.
- Trigger: a message contains an image or another attachment only in
  `content_parts`, rather than the legacy parallel vectors.
- Effect: `is_multimodal` and the attachment helpers report no media, while
  `clear_media` leaves the ordered attachment intact. Providers that consume
  ordered parts can still transmit it after the caller cleared media; code that
  branches on capability helpers can also choose an incorrect path.

### FA-43: Web scraper resolves protocol-relative links incorrectly

- Area: `lc-rag/src/loaders/web_scraper.rs` (`resolve_url`).
- Evidence: source-confirmed string construction; no network test yet.
- Trigger: a page contains a protocol-relative link such as
  `//example.com/path`.
- Effect: the root-relative branch appends the link to the current origin,
  producing `https://current-host//example.com/path` instead of resolving to
  `https://example.com/path`. The crawler fetches the wrong URL or misses the
  linked page. A URL parser/join operation also handles `..` and query-only
  references more reliably than manual concatenation.

### FA-44: Gateway unhealthy-server reaping leaves stale tool registrations

- Area: `lc-mcp/src/gateway/mod.rs` (`reap_unhealthy`, `sync`, `call`),
  `lc-mcp/src/connection_manager.rs` (`reap_unhealthy`).
- Evidence: source-confirmed control flow; no integration test yet.
- Trigger: a synced server trips its breaker and the gateway reaps unhealthy
  servers, then the server is registered again under the same name.
- Effect: reaping removes only the connection-manager entry; gateway policies,
  synced marker, namespace and definitions remain. Before re-registration calls
  fail looking up the removed server; after re-registration `sync` returns the
  stale tool list without fetching the new server's tools, so changed tools stay
  hidden or incorrectly routed.

### FA-45: Qdrant silently removes user metadata with reserved names

- Area: `lc-vector-stores/src/qdrant.rs` (`add_documents_with_namespace`,
  `scored_point_to_result`).
- Evidence: source-confirmed serialization; no Qdrant integration test yet.
- Trigger: document metadata contains `content`, `doc_id`, or `namespace`.
- Effect: writing silently skips those caller fields and reading excludes the
  internal fields, so metadata does not survive ingestion. In contrast to an
  explicit validation error or separate metadata envelope, the caller receives
  success while losing its values and cannot filter by them.

### FA-46: Unknown CLI serve backend silently starts the model backend

- Area: `lc-cli/src/main.rs` (`Serve.backend`), `lc-cli/src/serve.rs` (`run`).
- Evidence: source-confirmed control flow; no CLI test yet.
- Trigger: a misspelled value such as `--backend agnet` is supplied.
- Effect: clap accepts any string and the wildcard match starts the model
  backend. The process appears to start normally, but requested agent tools and
  behavior are absent; reject unknown values at argument parsing instead.

### FA-47: Gateway tool adapters bypass connection-manager health breaker

- Area: `lc-mcp/src/gateway/mod.rs` (`as_base_tools`, `call`),
  `lc-mcp/src/tool_adapter.rs`.
- Evidence: source-confirmed wiring; no integration test yet.
- Trigger: tools from `as_base_tools` are invoked repeatedly while the remote
  server fails, or after that server's gateway breaker has opened.
- Effect: adapters hold a previously acquired client directly; unlike
  `Gateway::call`, their calls do not re-enter `manager.client` or report their
  outcome to `manager.report`. Failures on this common agent-facing path do not
  trip the gateway breaker, and an already-created adapter can continue calling
  a server after the gateway opens the breaker.

### FA-48: Graph store replacement can delete the previous saved graph

- Area: `lc-rag/src/graph_rag/graph_store.rs` (`save_to_file`).
- Evidence: source-confirmed error path; no filesystem failure test yet.
- Trigger: the initial temp-file rename fails, followed by a failure of the
  retry after removal of the destination (for example a permissions or sharing
  failure); a crash between removal and rename has the same consequence.
- Effect: the function removes the existing graph on any initial rename error,
  even if the error was unrelated to destination replacement, and the old data
  is gone when the retry fails. This violates its atomic-save contract.

### FA-49: Neo4j graph persistence ignores transactional errors in HTTP 200

- Area: `lc-rag/src/graph_rag/persistence.rs` (`Neo4jGraphPersistence::post`,
  `save`, `load`).
- Evidence: source-confirmed response handling; no Neo4j integration test yet.
- Trigger: Neo4j returns an HTTP-success transactional response containing a
  nonempty `errors` array, such as a failed Cypher statement.
- Effect: `post` checks only HTTP status and JSON syntax. `save` returns success
  without persisting the graph; `load` can report `None` as if no snapshot
  existed. The response's transactional error array must be checked.

### FA-50: RAG runnable drops LCEL configuration

- Area: `lc-rag/src/adapter.rs` (`RagRunnable::invoke`),
  `lc-rag/src/pipeline.rs` (`query_with_sources`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a RAG runnable is invoked as part of an LCEL sequence with a
  cancellation token, callbacks, or model sampling overrides in its config.
- Effect: the adapter ignores the config and the pipeline invokes the LLM with
  `None`. Those settings do not reach the model, unlike configured surrounding
  runnable steps, so cancellation/tracing/overrides can be lost.

### FA-51: SQL tool table whitelist can be bypassed with quoted names

- Area: `lc-tools/src/extended/sql.rs` (`extract_table_names`,
  `execute_parameterized`).
- Evidence: source-confirmed SQL and regex handling; no SQLite test yet.
- Trigger: an allowed table is named normally and an unapproved table is
  quoted, for example `SELECT * FROM allowed JOIN "secret" ON 1=1`.
- Effect: the regex captures `allowed` but does not recognize the quoted table;
  the whitelist check succeeds and SQLite executes the join, exposing rows
  from `secret`. Table authorization should be enforced by SQLite's authorizer
  or a complete SQL parser, not by the current partial regex.

### FA-52: GraphRAG gleaning prompts omit the document being extracted

- Area: `lc-rag/src/graph_rag/extractor.rs` (`extract_with_gleaning`,
  `extract_with_retry`).
- Evidence: source-confirmed prompt construction; no model test yet.
- Trigger: a nonzero gleaning round follows the initial extraction.
- Effect: the follow-up prompt interpolates the raw `EXTRACTION_PROMPT` string,
  leaving `{text}`, `{max_entities}` and `{max_relations}` as literal markers.
  The actual text is supplied only if a response is invalid and a retry occurs;
  a valid first response to the incomplete prompt is accepted, so gleaning can
  omit relevant entities or invent additions without seeing the source.

### FA-53: Default vector scan loses position when a cursor row is removed

- Area: `lc-vector-stores/src/lib.rs` (`VectorStore::scan_after` default).
- Evidence: source-confirmed control flow; applies to third-party enumerable
  backends using this default; no in-tree VectorStore backend was found using
  both default scan and enumeration. No backend test yet.
- Trigger: an enumerable backend uses the trait default, a page is returned,
  and the cursor document is deleted before the next call.
- Effect: the exact-position lookup fails and selects `documents.len()`,
  returning an empty final page even if later document IDs remain. Native
  memory/file scans use a different keyset path and are not implicated here.

### FA-54: Group chat transcript silently discards corrupt complete messages

- Area: `lc-agents/src/orchestrator/group_chat_store.rs` (`read_content`,
  `parse_messages`, `FileGroupChatTranscriptStore::load`).
- Evidence: source-confirmed parsing; no filesystem test yet.
- Trigger: a transcript contains a malformed newline-terminated record or
  invalid UTF-8 inside an otherwise complete record.
- Effect: lossy UTF-8 conversion and `filter_map(... .ok())` skip or alter
  records anywhere in the file, not only a torn trailing record. Resume can
  continue from an incomplete or altered conversation without an error. Only
  an unterminated torn tail should be treated as recoverable.

### FA-55: Group chat resume treats failed-worker placeholders as real output

- Area: `lc-agents/src/orchestrator/group_chat.rs` (`run_detailed`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a stored transcript contains only worker-failure placeholders and a
  new invocation resumes that run.
- Effect: `produced` is initialized from `!transcript.is_empty()` rather than
  actual successful messages. If later workers also fail, the all-workers-down
  guard can no longer fire; when the round budget is exhausted the placeholder
  can be returned as a successful answer.

### FA-56: Completed GroupChat router answer is not persisted for resume

- Area: `lc-agents/src/orchestrator/group_chat.rs` (`run_detailed`, transcript
  persistence interface).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a router chooses `FINISH` with an explicit answer before the maximum
  round, and the same stored run is resumed after a restart or retry.
- Effect: the answer and termination decision are returned but only speaker
  messages are persisted. The next invocation resumes speaking from the last
  recorded round and may return a different answer or execute more workers.

### FA-57: ReWOO reference substitution corrupts overlapping identifiers

- Area: `lc-agents/src/orchestrator/rewoo.rs` (`substitute_references`).
- Evidence: source-confirmed string replacement; no execution test yet.
- Trigger: prior outputs include `E1` and `E10`, and an input references
  `#E10`; alternatively, an output contains another reference token.
- Effect: unordered `HashMap` iteration can replace `#E1` inside `#E10`,
  corrupting the argument, or replace tokens inside previously inserted output.
  Tool inputs can therefore vary with iteration order and contain wrong data.

### FA-58: LATS discards successful rollout paths

- Area: `lc-agents/src/orchestrator/lats.rs` (`rollout`, `best_result`).
- Evidence: source-confirmed control flow; no execution test yet.
- Trigger: a simulation reaches a successful terminal state beyond its
  expanded starting node, without subsequently expanding that same path.
- Effect: the successful action and observation exist only in a local path;
  rollout returns a score and `best_result` considers stored nodes only. The
  returned answer omits the successful path and can report `success: false`.

### FA-59: Tree of Thoughts does not enforce configured breadth

- Area: `lc-agents/src/orchestrator/tree_of_thoughts.rs` (`run_detailed`).
- Evidence: source-confirmed iteration; no model test yet.
- Trigger: the generator returns more thoughts than the configured breadth.
- Effect: every returned thought is evaluated until the global node cap is
  reached. This exceeds the requested per-node branching limit, potentially
  exhausting the global cap on one node and increasing model calls and cost.

### FA-60: Context editing at threshold zero drops unrelated documents

- Area: `lc-rag/src/context_editing.rs` (`ContextEditor` deduplication,
  `dedup_hits_with_threshold`).
- Evidence: source-confirmed threshold comparison; no execution test yet.
- Trigger: a caller configures deduplication threshold `0.0`, documented as
  disabling deduplication, and supplies at least two documents.
- Effect: Jaccard similarity is nonnegative, so `>= 0.0` marks every document
  after the first as a duplicate, including completely unrelated content. The
  `1.0` documentation also says byte-identical, but token-set Jaccard can be
  one for different text with the same tokens.

### FA-61: Duplicate of FA-16

Removed after cross-checking the existing findings; see FA-16. The identifier
is retained to avoid renumbering later findings.

### FA-62: Duplicate evaluator names make report summaries disagree with rows

- Area: `lc-evaluation/src/runner.rs` (`EvalRunner::run`).
- Evidence: source-confirmed aggregation; no execution test yet.
- Trigger: two configured evaluators share the same name and both score an
  example. A warning is emitted but the run continues.
- Effect: both scores are appended to the same summary sample list while the
  second overwrites the first in the per-example score map. Summary count and
  mean then describe a different set of values than the individual rows and
  percentile calculations, potentially invalidating comparison gates.

### FA-63: Evaluation gate accepts different examples with equal counts

- Area: `lc-evaluation/src/compare.rs` (`compare_reports_with`,
  `ReportComparison::is_gate_failing`).
- Evidence: source-confirmed comparison; no execution test yet.
- Trigger: baseline and candidate score the same number of examples but fail
  on different dataset rows, or the underlying dataset changes at equal size.
- Effect: only total score counts are compared; unmatched row indices or
  changed input/reference are not gated. Means from different examples can
  yield a passing CI result even when comparable coverage was lost. Paired
  significance is calculated only for overlapping indices and is not a gate.

### FA-64: A2A fallback task is polled on the primary endpoint

- Area: `lc-a2a/src/resilient.rs` (`send_task_and_wait`, `wait_for_task`).
- Evidence: source-confirmed endpoint selection; no service test yet.
- Trigger: the primary cannot create a task, a fallback creates it, and the
  caller uses either send-and-wait method.
- Effect: the returned task does not retain its originating client and
  `wait_for_task` always polls the primary. The operation fails or polls an
  unrelated task instead of retrieving the fallback task's outcome.

### FA-65: A2A fallback can execute the same side effect on two servers

- Area: `lc-a2a/src/resilient.rs` (`send_task`, `with_fallbacks`),
  `lc-a2a/src/server/mod.rs` (`message_ids`).
- Evidence: source-confirmed control flow and per-server idempotency table;
  no service test yet.
- Trigger: the primary accepts a task but its response is lost, retries fail,
  and a separate fallback server accepts the same message ID.
- Effect: the default fallback path may execute both tasks. Reusing the same
  ID only deduplicates when endpoints share a durable idempotency authority;
  the in-tree servers' tables are per server. The documented exactly-once
  behavior across fallback hops does not hold for independent agents.

### FA-66: Dropping an MCP stdio client can leave its child process alive

- Area: `lc-mcp/src/transport/stdio.rs` (`spawn_inner`, `stdin_writer`,
  `shutdown`), `lc-mcp/src/client_stdio.rs`.
- Evidence: source-confirmed ownership and task lifecycle; no process test yet.
- Trigger: a client or transport is dropped without explicitly calling its
  async shutdown while the child remains running and waits for stdin.
- Effect: the writer task holds `Arc<Inner>`, which owns the sender for that
  writer's receiver. Dropping the public handle therefore does not close the
  channel or drop the child, so `kill_on_drop` does not fire and the process
  and tasks can remain alive until the runtime exits.

### FA-67: A2A SSE corrupts UTF-8 split between network chunks

- Area: `lc-a2a/src/client/sse.rs` (`A2ASseStream::next`).
- Evidence: source-confirmed per-chunk lossy decoding; no network test yet.
- Trigger: the transport splits a multibyte UTF-8 character in an SSE event
  across two response chunks, as TCP/HTTP streaming may do.
- Effect: each partial byte sequence is separately replaced with U+FFFD
  before being buffered. A valid event can thus deliver corrupted task text
  or fail JSON parsing and be silently skipped.

### FA-68: A2A SSE parser does not recognize CRLF event boundaries

- Area: `lc-a2a/src/client/sse.rs` (`A2aSseParser::feed`).
- Evidence: source-confirmed delimiter search; no service test yet.
- Trigger: a compliant SSE server uses CRLF line endings (`\r\n\r\n`).
- Effect: the parser searches only for adjacent `\n\n`, so it never emits
  the event. Data accumulates until the size cap or connection close, leaving
  the caller without task updates.

### FA-69: A2A in-memory capacity eviction can discard running tasks

- Area: `lc-a2a/src/store.rs` (`InMemoryTaskStore::insert_locked`),
  `lc-a2a/src/server/execution.rs` (`run_task`).
- Evidence: source-confirmed eviction and worker read paths; no concurrency
  test yet.
- Trigger: the task store reaches capacity while its least recently updated
  task is still running, and another new task is inserted.
- Effect: eviction does not distinguish live from terminal tasks. The running
  task disappears from reads and the worker cannot persist its eventual result,
  even though its chain may already have performed side effects.

### FA-70: Cancelled stdio request leaves its pending entry registered

- Area: `lc-mcp/src/transport/stdio.rs` (`StdioTransport::request`).
- Evidence: source-confirmed cancellation path; no async test yet.
- Trigger: a caller drops the request future after sending it but before the
  response or timeout, and the server never responds.
- Effect: cleanup runs only in the awaited result branches; dropping the
  future skips them. The pending map retains its sender until session closure,
  and no cancellation notification is sent to stop remote work.

### FA-71: Cancelled half-open A2A probe can permanently block an agent

- Area: `lc-a2a/src/scale.rs` (`CircuitBreaker::allow_request`,
  `AgentFleet::route` and result recording).
- Evidence: source-confirmed lifecycle; no cancellation test yet.
- Trigger: a half-open probe is admitted and its routed operation is cancelled
  before `record_success` or `record_failure` executes, or a caller obtains a
  route but does not execute it.
- Effect: `probe_in_flight` remains true indefinitely. Subsequent requests are
  rejected even after the backend recovers because no guard releases the probe
  and no timeout resets the half-open state.

### FA-72: Tool macro accepts unit-returning functions but generates invalid code

- Area: `lc-tools-derive/src/lib.rs` (`tool_impl`).
- Evidence: source-confirmed generated expressions; no compile test yet.
- Trigger: a `#[tool(description = "...")]` function has no explicit return
  type, which the macro expressly accepts as `()`.
- Effect: generated code calls `.map_err(...)` on that function's unit return
  value. The generated tool does not compile, despite the documented diagnostic
  saying a function with no return type is supported.

### FA-73: Exact replay ignores ordered message content parts

- Area: `lc-testkit/src/replay.rs` (`message_diff_fields`).
- Evidence: source-confirmed field comparison; no replay test yet.
- Trigger: two messages have identical legacy fields but different ordered
  `content_parts`, such as distinct images or differently ordered text/media.
- Effect: exact matching treats them as equal and may return another request's
  recorded response, hiding multimodal request regressions in tests.

### FA-74: Recording provider does not bind tools to its inner model

- Area: `lc-testkit/src/recording.rs` (`RecordingProvider::bind_tools`).
- Evidence: source-confirmed delegation; no model test yet.
- Trigger: an agent binds tools on a recording wrapper around a model that
  requires `BaseChatModel::bind_tools` to include definitions in its request.
- Effect: the wrapper records the requested definitions but merely clones the
  original inner model, so the actual model call lacks those tools. The model
  cannot use them and the recording can falsely suggest they were sent.

### FA-75: Streaming recordings and replay discard finish reasons

- Area: `lc-testkit/src/recording.rs` (`RecordingProvider::stream_chat`),
  `lc-testkit/src/replay.rs` (`ReplayProvider::stream_chat`).
- Evidence: source-confirmed response construction; no streaming test yet.
- Trigger: a model stream reports a terminal reason such as `length`, or a
  replayed non-streaming recording already contains a finish reason.
- Effect: the streaming recorder constructs its response with `finish_reason`
  set to `None`, and replay streaming also emits `None`. Consumers cannot
  reproduce truncation or termination-dependent behavior from the recording.

### FA-76: Window memory mutates history when saving a turn fails

- Area: `lc-memory/src/window.rs` (`save_context`).
- Evidence: source-confirmed mutation order; no execution test yet.
- Trigger: input exists but the configured output key is absent.
- Effect: the user message is appended before output validation fails. A
  retry duplicates it and subsequent loads expose an incomplete turn.

### FA-77: Zero-sized conversation window still exposes the last turn

- Area: `lc-memory/src/window.rs` (`get_window_messages`).
- Evidence: source-confirmed boundary selection; no execution test yet.
- Trigger: `ConversationBufferWindowMemory::new(0)` contains a human turn.
- Effect: the backward search selects the last human message even though the
  configured window has zero rounds, returning that turn to the caller.

### FA-78: Failed summary turns disappear from loaded conversation context

- Area: `lc-memory/src/summary.rs` (`save_context`, `load_memory_variables`).
- Evidence: source-confirmed failure and load paths; no model test yet.
- Trigger: the summarizer fails for one or more turns and a subsequent call
  loads memory before another successful summarization.
- Effect: failed turns are retained in `pending_lines` for a future retry but
  the load path returns only the old summary. The model sees none of those
  turns even though `save_context` returned success.

### FA-79: Summary buffer hides unsummarized history during transient failures

- Area: `lc-memory/src/summary_buffer.rs` (`save_context`,
  `load_memory_variables`).
- Evidence: source-confirmed failure and load paths; no model test yet.
- Trigger: the token limit is exceeded and summarization fails fewer times
  than the configured forced-prune threshold.
- Effect: raw old messages are kept for a later summarization retry, but load
  independently prunes them to the window and returns the stale summary.
  Those turns are absent from the active context until summarization succeeds.

### FA-80: Context-window summary can drop turns without summarizing them

- Area: `lc-memory/src/context_window/manager.rs` (`summarize`).
- Evidence: source-confirmed split and rebuild; no model test yet.
- Trigger: a generated summary is larger than the reserved token allowance,
  requiring the retained recent window to start later than initially planned.
- Effect: the summary was generated from the initial discarded prefix only;
  the newly discarded messages between the two boundaries are neither included
  in that summary nor retained in the output. Their context is silently lost.

### FA-81: Local token embeddings reinterpret byte offsets as character offsets

- Area: `lc-embeddings/src/local/nn/mod.rs` (`tokenize`,
  `token_level_rows`), `lc-embeddings/src/token_level.rs`.
- Evidence: source-confirmed against the installed `tokenizers` 0.22.2 source:
  `encode_batch` calls `encode`, which returns byte offsets. No ONNX test yet.
- Trigger: local token-level embedding of text containing multibyte UTF-8.
- Effect: byte offsets are passed to `char_spans_to_byte_spans` as if they were
  character indices, shifting or discarding spans. Skipped spans are then
  zipped with unfiltered vector rows, potentially pairing later text with the
  wrong token vector. Late chunking receives incorrect embeddings.

### FA-82: Summary-buffer pruning drops unsummarized retained tool messages

- Area: `lc-memory/src/summary_buffer.rs` (`retain_to_window`, `save_context`).
- Evidence: source-confirmed retention path; no execution test yet.
- Trigger: a successful summary removes an old prefix while the retained
  suffix contains an assistant tool call and its result.
- Effect: the summary covers only the removed prefix, but `retain_to_window`
  also discards the tool call and result in the retained suffix. The tool
  observation is absent from both the summary and the remaining history.

### FA-83: Context manager clear leaves its default conversation intact

- Area: `lc-memory/src/context_manager.rs` (`BufferReadStrategy`,
  `BufferWriteStrategy`, `ContextManager::clear`).
- Evidence: source-confirmed trait implementations; no execution test yet.
- Trigger: save a turn using the default builder, call `clear`, then load.
- Effect: `clear` delegates to read and write strategies, but neither buffer
  strategy implements the trait's default no-op `clear`. The shared backing
  buffer remains populated and previously cleared history is returned. The
  built-in semantic writer also inherits the no-op clear, so its indexed turns
  remain retrievable after clearing a manager configured with that strategy.

### FA-84: Token-budget context compression can leave orphan tool results

- Area: `lc-memory/src/context_manager.rs`
  (`TokenBudgetCompressStrategy::compress`).
- Evidence: source-confirmed truncation; no provider test yet.
- Trigger: the token budget removes an assistant tool-call message while
  retaining its following tool-result message.
- Effect: the returned history begins with a tool result without its matching
  call. Model providers that require a valid call/result sequence can reject
  the next request instead of continuing the conversation.

### FA-85: Vector-backed memories retrieve one another's conversation turns

- Area: `lc-memory/src/vectorstore_memory.rs` (`memory_filter`,
  `save_context`, `load_memory_variables`).
- Evidence: source-confirmed metadata selection; no backend test yet.
- Trigger: two `VectorStoreRetrieverMemory` instances share a store and save
  turns for separate users or conversations.
- Effect: all writes use only `type=memory` and all reads filter on that same
  value; `owned_ids` is used only by clear. Either instance can retrieve the
  other's turns. Isolation requires separate stores or a per-memory namespace.

### FA-86: Two-tier memory can resurrect a forgotten entry during promotion

- Area: `lc-memory/src/semantic.rs` (`consolidate_namespace`, `forget`).
- Evidence: source-confirmed interleaving; no concurrency test yet.
- Trigger: consolidation removes a qualifying short-term entry for promotion;
  concurrently, `forget` deletes that key from both tiers before the long-tier
  insertion occurs.
- Effect: `forget` can return with the key absent, then consolidation inserts
  the previously removed entry into long-term memory. The key becomes visible
  again because `forget` does not participate in the promotion write lock.

### FA-87: HyDE returns more results than its configured limit

- Area: `lc-rag/src/hyde.rs` (`HyDERetriever::retrieve_with_scores`).
- Evidence: source-confirmed merge; no retriever test yet.
- Trigger: original-query inclusion is enabled and both searches return
  disjoint sets of `k` results.
- Effect: the merged list is sorted but never truncated to `k`, so callers can
  receive up to `2k` documents despite `HyDEConfig::k` being documented as the
  number to retrieve. This can exceed downstream context budgets.

### FA-88: Contextual enhancement can wait forever with a zero concurrency config

- Area: `lc-rag/src/contextual.rs` (`ContextualEnhancer::with_config`,
  `enhance_documents`).
- Evidence: source-confirmed public config and semaphore use; no async test yet.
- Trigger: construct the public `ContextualConfig` directly with
  `max_concurrency: 0` and pass it to `with_config`.
- Effect: the enhancer constructs a zero-permit semaphore and waits for a
  permit that no task can ever release. Every non-empty batch hangs.

### FA-89: Contextual enhancement replaces a panicked chunk with empty content

- Area: `lc-rag/src/contextual.rs` (`enhance_documents`).
- Evidence: source-confirmed join-error fallback; no panic test yet.
- Trigger: an enhancement task panics, for example inside an injected model.
- Effect: the join error is converted to `Document::new("")` rather than the
  original document. The fail-open indexing flow loses that chunk's text, ID and
  metadata while appearing to complete successfully.

### FA-90: Compression retriever assigns the wrong score to duplicate content

- Area: `lc-rag/src/compression.rs`
  (`CompressionRetriever::retrieve_with_scores`).
- Evidence: source-confirmed score lookup; no retriever test yet.
- Trigger: two ID-less retrieved documents have identical content but
  different scores, even with the built-in no-op compressor.
- Effect: the content map retains the maximum score and is consulted before
  positional alignment, so both documents receive that maximum. Scored
  output no longer preserves the inner retriever's per-document scores.

### FA-91: Runnable retry could start another operation after cancellation (fixed in current source)

- Area: `lc-core/src/runnables/retry.rs` (`RunnableRetry::invoke`, `stream`).
- Evidence: source-confirmed cancellation and backoff order; no async test yet.
- Trigger: cancellation occurs during the backoff sleep between attempts; for
  streaming, the token can also already be cancelled at the first attempt.
- Effect: the retry invokes the wrapped runnable without checking again after
  the sleep, and the sleep is not cancellation-aware. A non-cooperating inner
  runnable can perform another request or side effect after cancellation.

### FA-92: Cancelling LCEL parallel execution detached running branches (fixed in current source)

- Area: `lc-core/src/runnables/parallel.rs` (`RunnableParallel::invoke`).
- Evidence: source-confirmed spawned-task ownership; no cancellation test yet.
- Trigger: the caller drops or times out an in-flight parallel invocation on
  a Tokio runtime after its branches have been spawned.
- Effect: dropping the future drops the `JoinHandle`s, which detaches rather
  than aborts their tasks. Branches can continue network calls or side effects
  after the caller believes the operation was cancelled.

### FA-93: Territory checkpoint lookup prefixes its thread twice

- Area: `lc-langgraph/src/checkpointer.rs` (`TerritoryCheckpointer`),
  `lc-langgraph/src/compiled/graph.rs` (`resolve_checkpoint_by_id`).
- Evidence: source-confirmed decorator and lookup composition; no graph test yet.
- Trigger: resolve a stamped checkpoint through a graph using a territory
  decorator backed by a checkpointer that reports checkpoint lineage.
- Effect: `checkpoint_lineage` exposes the underlying already-prefixed thread;
  `snapshots_threaded` prefixes that thread again, so it searches a different
  namespace and cannot find the checkpoint. Interrupt resume can fail even
  though the checkpoint is present.

### FA-94: File checkpointer cannot edit a non-default thread checkpoint

- Area: `lc-langgraph/src/checkpointer.rs` (`FileCheckpointer::update_state`,
  `TerritoryCheckpointer::update_state`).
- Evidence: source-confirmed lookup; no filesystem test yet.
- Trigger: update a checkpoint saved in a named thread or file-backed
  territory through the public checkpoint editing API.
- Effect: the file backend resolves and writes only `DEFAULT_THREAD`; the
  territory wrapper delegates without supplying its namespace. The edit fails
  as not found even when the target checkpoint exists.

### FA-95: LangGraph from-node execution ignores dynamic Send routes

- Area: `lc-langgraph/src/compiled/invoke.rs`
  (`invoke_from_node_with_count`).
- Evidence: source-confirmed dispatch paths; no graph test yet.
- Trigger: a graph resumes/forks through the from-node path, or executes a
  static parallel branch, and reaches a node configured with a `Send` router.
- Effect: this loop checks static fan-out and ordinary next edges but never
  calls `send_route` / `execute_sends`. Dynamic branches and their join are
  skipped or ordinary edge resolution fails, unlike the main invoke path.

### FA-96: Concurrent graph runs overwrite each other's pending-node records

- Area: `lc-langgraph/src/compiled/invoke.rs` (`save_pending_task_record`,
  `clear_pending_task_record`), Redis and PostgreSQL checkpointers.
- Evidence: source-confirmed per-thread storage and unconditional clear in
  Redis/PostgreSQL; no concurrent graph test yet. The current SQLite source
  has since changed to a `(thread_id, run_id)` key and is not included in
  this finding without a fresh regression check.
- Trigger: two graph invocations use the same checkpointer thread concurrently.
- Effect: the later pending node replaces the earlier record; either run's
  completion can then clear the other run's record because clearing ignores
  `run_id`. A crash can leave no warning for a node whose side effect may be
  replayed on resume.

### FA-97: Qdrant embedding lookup did not request vectors (fixed in current source)

- Area: `lc-vector-stores/src/qdrant.rs` (`get_embedding`).
- Evidence: source-confirmed request builder and response parsing; live Qdrant
  behavior not tested.
- Trigger: call `get_embedding` for an existing document in the default
  namespace.
- Effect: the query requests payload but does not enable vector return, then
  reads `point.vectors`. Under Qdrant's default no-vectors response, the
  method returns `None` for an existing embedding.

### FA-98: Elasticsearch embedding lookup ignores a configured vector field

- Area: `lc-vector-stores/src/elasticsearch.rs` (`get_embedding`, `EsSource`).
- Evidence: source-confirmed serialization and response fields; no service test yet.
- Trigger: configure a vector field other than `embedding`, write a document,
  then retrieve its vector by ID.
- Effect: writes use the configured field, but the response deserializer reads
  only the literal `embedding` field. `get_embedding` returns `None` despite
  the vector being present in the returned source.

### FA-99: Sitemap loader fetched escaped XML URLs literally (fixed in current source)

- Area: `lc-rag/src/loaders/sitemap.rs` (`parse_urls`, `load`).
- Evidence: source-confirmed regex extraction; no HTTP test yet.
- Trigger: a valid sitemap uses XML escaping in a location, such as
  `https://example.com/?a=1&amp;b=2`.
- Effect: the raw capture is sent to the HTTP fetcher without XML entity
  decoding, so the crawler requests the wrong URL and can miss the page.

### FA-100: Documents from different source files shared loader IDs (fixed in current source)

- Area: `lc-rag/src/loaders/sql_dump.rs` (`parse_dump`), `xlsx.rs`
  (`parse_workbook`), `epub.rs` (`parse_epub`), `pptx.rs` (`parse_deck`),
  `email.rs` (mbox), and `git_repo.rs` (`walk`).
- Evidence: source-confirmed ID construction; no ingestion test yet.
- Trigger: ingest multiple files or repositories of the same format into an
  ID-keyed vector store, such as two SQL dumps or two workbooks with sheet1.
- Effect: generated IDs contain a position/path within the source but no
  source identifier. Upsert-based stores overwrite earlier sources' documents,
  causing indexed content to disappear.

### FA-101: DOCX loader returned escaped XML instead of document text (fixed in current source)

- Area: `lc-rag/src/loaders/docx.rs` (`extract_text_from_xml`).
- Evidence: source-confirmed extraction; no DOCX test yet.
- Trigger: a text run contains XML entities such as `&amp;` or `&lt;`.
- Effect: captured XML is appended without entity decoding, so the returned
  document contains `&amp;` rather than `&`, changing indexed text and search
  results for ordinary documents.

### FA-102: Notion loader omitted later block pages (fixed in current source)

- Area: `lc-rag/src/loaders/connectors.rs` (`NotionLoader::load`).
- Evidence: the current loader follows `has_more` and `next_cursor`; no live
  Notion test was run. It still returns accumulated text with a warning if
  pagination is interrupted by a missing or repeated cursor or page cap.
- Trigger: a page has more than one page of top-level blocks and the response
  reports `has_more` with `next_cursor`.
- Effect: only the first response is parsed and no next cursor is followed,
  so the loaded document silently omits later blocks.

### FA-103: Authenticated loader redirects exposed credentials (fixed in current source)

- Area: `lc-core/src/ssrf.rs` (`guarded_get_with_headers`),
  `lc-rag/src/loaders/connectors.rs` (`fetch_text`).
- Evidence: current source filters credential headers on cross-origin redirects;
  the in-source tests were not run during this audit.
- Trigger: an authenticated Notion, Confluence, or GCS request receives a
  redirect to a different public origin.
- Effect: all caller headers, including `Authorization`, are reapplied to
  every redirect hop. The other origin receives the bearer or Basic credential;
  public-IP SSRF checks do not restrict the destination to the original origin.

### FA-104: File-backed graph territories use invalid Windows directory names

- Area: `lc-langgraph/src/checkpointer.rs` (`TerritoryCheckpointer`,
  `FileCheckpointer::thread_dir`), `lc-langgraph/src/subgraph.rs`.
- Evidence: source-confirmed path construction and Windows filename rules;
  no filesystem test yet.
- Trigger: use a file checkpointer with `with_territory` or a territorial
  subgraph on Windows.
- Effect: thread names contain `::` and are used directly as directory names.
  Windows rejects colons in these names, so checkpoint directory creation
  fails and the graph cannot persist or resume through that territory.

### FA-105: LCEL event streaming can deadlock during stream setup

- Area: `lc-core/src/runnables/runnable_trait.rs` (`astream_events`,
  `EventCollector::send`).
- Evidence: source-confirmed bounded channel and await order; no async test yet.
- Trigger: the wrapped runnable emits more than 128 callback events while its
  `stream` future is being created, before returning the stream.
- Effect: callback delivery waits for channel capacity, but the outer event
  stream does not poll its receiver until `self.stream(...).await` returns.
  Both sides wait indefinitely and the caller receives no further events.

### FA-106: Concurrent agent calls can exceed the token hook's call quota

- Area: `lc-agents/src/hooks/rate_limit.rs`
  (`TokenBudgetHook::on_before_completion`).
- Evidence: source-confirmed check/increment sequence; no concurrency test yet.
- Trigger: concurrent completions share a hook and both read `calls` below
  `max_calls` before either increments it.
- Effect: both calls are admitted, exceeding the configured quota. Token
  estimates are likewise not reserved while calls are in flight, so concurrent
  calls can all pass against the same remaining token budget.

### FA-107: ReAct parser truncates multiline tool input

- Area: `lc-agents/src/react/parser.rs` (`ReActOutputParser::parse_action`).
- Evidence: source-confirmed regular expression; no parser test yet.
- Trigger: an action input contains a newline, such as a pretty-printed JSON
  object or multiline code.
- Effect: the regex captures only the first line. The tool receives incomplete
  input, often as a string instead of the intended JSON object.

### FA-108: Streaming function-calling agent reports success after an error

- Area: `lc-agents/src/streaming/tool_call_stream.rs` (`invoke_stream_with_config`).
- Evidence: source-confirmed event flow; no stream test yet.
- Trigger: the model stream emits an error after producing any amount of text.
- Effect: the agent emits `Error`, exits the loop, then unconditionally emits
  `FinalAnswer` containing the partial text. Consumers can interpret a failed
  model call as a successful completed answer.

### FA-109: Streaming function-calling agent discards model tool calls

- Area: `lc-agents/src/streaming/tool_call_stream.rs` (`invoke_stream_with_config`).
- Evidence: source-confirmed chunk handling; no model test yet.
- Trigger: a model stream emits a `StreamChunk` containing `tool_calls`.
- Effect: the loop reads only `chunk.text`; no `ToolCall` event is emitted,
  despite the public API documenting that tool-call state is exposed. A
  caller cannot execute or observe those requested tools.

### FA-110: Plan-execute steps do not receive earlier step results

- Area: `lc-agents/src/plan_execute/agent.rs` (`run_with_config_ctx`,
  `execute_step`).
- Evidence: source-confirmed per-step input; no agent test yet.
- Trigger: a planned step depends on information produced by a previous step,
  such as “search for a document” followed by “summarize the document”.
- Effect: each step runs in a fresh executor with only its description; the
  objective and prior results are never passed in. Later steps cannot use the
  data that earlier steps produced and can return an unrelated answer.

### FA-111: Zero heartbeat interval panics the SSE framing task

- Area: `lc-agents/src/streaming/sse.rs` (`SseOptions::with_heartbeat`,
  `agent_sse_frames`).
- Evidence: source-confirmed unchecked interval; no async test yet.
- Trigger: a caller sets `SseOptions::with_heartbeat(Duration::ZERO)` or sets
  its public `heartbeat` field to zero.
- Effect: `tokio::time::interval` panics in the spawned task, dropping the
  stream without its events or terminal `done` frame.

### FA-112: Adaptive RAG and CRAG drop run configuration on final generation

- Area: `lc-agents/src/adaptive_rag/mod.rs` (`invoke_with_config`),
  `lc-agents/src/crag/graph.rs` (`run_with_config`).
- Evidence: source-confirmed call paths; no model test yet.
- Trigger: invoke either pipeline with callbacks, sampling overrides, or a
  cancellation token in `RunnableConfig`.
- Effect: routing/grading receives the config, but final generation (and CRAG
  hallucination checking) is called without it. The final model request can
  ignore the caller's settings and disappear from the expected trace.

### FA-113: CRAG verifies and reports sources excluded from generation

- Area: `lc-agents/src/crag/graph.rs` (`generate`, `hallucination_check`,
  `run_with_config`).
- Evidence: source-confirmed source selection; no model test yet.
- Trigger: `max_context_tokens` excludes one or more source documents.
- Effect: generation receives the truncated list, but grounding verification
  and the returned `sources` use the full list. The verifier can find support
  in a document the generating model never saw, and citations can imply that
  omitted documents were used.

### FA-114: Deep Research drops follow-ups for mapped gaps with no queries

- Area: `lc-agents/src/deep_research/types.rs` (`parse_gap_queries`).
- Evidence: source-confirmed coverage accounting; no model test yet.
- Trigger: the model returns a mapping for an identified gap with an empty or
  all-empty `queries` array.
- Effect: the gap is marked covered before usable queries are checked, so the
  promised fallback query is not generated. That research gap is skipped.

### FA-115: Built-in agents ignore recalled semantic memory

- Area: `lc-agents/src/executor/engine.rs` (`with_semantic_memory`),
  `lc-agents/src/function_calling/agent.rs` (`build_messages`),
  `lc-agents/src/react/agent.rs` (`plan_with_usage`).
- Evidence: source-confirmed input injection and prompt construction; no
  end-to-end agent test yet.
- Trigger: configure semantic memory on an executor using either built-in
  function-calling or ReAct agent and recall matching facts.
- Effect: the executor inserts `semantic_memory` into the input map, but these
  agents read only input/history and never include that value in their prompts.
  Recall succeeds internally yet the model cannot use the remembered facts.

### FA-116: Agent stream filter missed sensitive words split across chunks

- Area: `lc-agents/src/hooks/content_filter.rs` (`on_stream_chunk`).
- Evidence: current source buffers cross-chunk prefixes and has regression
  tests in source, not run in this audit. See FA-142 for a new end-of-stream
  and reuse problem in that implementation.
- Resolution: the withheld suffix is now keyed by a per-run `StreamId`, so one
  hook instance can serve concurrent streams without mixing buffers. The
  unscoped `on_stream_*` methods keep the legacy single-stream slot for direct
  callers, and the executor releases abandoned stream slots from a task guard.
- Trigger: a configured sensitive word is split between model chunks, such as
  `sec` followed by `ret` for the word `secret`.
- Effect: neither chunk independently matches the pattern, so the full word is
  forwarded unredacted when the consumer concatenates the stream.

### FA-117: Webhook tool debug output exposed secret URLs (fixed in current source)

- Area: `lc-tools/src/webhooks.rs` (`SlackWebhookTool`,
  `DiscordWebhookTool`).
- Evidence: the earlier review found derived `Debug`. On recheck, both tools use
  custom formatting through `redacted_webhook_url`; regression tests are
  present in source but were not run during this audit.
- Trigger: a configured webhook tool is formatted with `Debug` in logs,
  diagnostics, or an enclosing debug structure.
- Effect: the derived implementation includes the complete webhook URL,
  including its bearer-like secret path. Anyone reading the logs can reuse it
  to post to the configured endpoint.

### FA-118: Bedrock accepted a truncated event stream as a completed response (fixed in current source)

- Area: `crates/lc-providers/src/providers/bedrock.rs`, `run_event_stream`, `EventStreamFramer`, and `BedrockStreamState::finish`.
- Trigger: the HTTP body ends cleanly before `messageStop`, including in the middle of an event frame or tool-use block.
- Effect: EOF exits the read loop without checking for buffered partial frames or a terminal message. The code then flushes pending tool uses, substituting `{}` when no input arrived, and closes the stream without reporting an error. Callers can therefore accept incomplete text or a tool call with incomplete/default arguments as successful output.
- Evidence: current source checks pending frame bytes and terminal state and
  rejects premature EOF; source tests were not run and no live Bedrock call was made.

### FA-119: Legacy session memory advances when session persistence fails

- Area: `crates/lc-sessions/src/manager.rs`, `SessionManager::chat`.
- Trigger: a configured memory successfully saves a turn, but the subsequent session-store `update` fails.
- Effect: the call returns an error and the session history does not contain the turn, while memory already does. A retry or subsequent chat sees the failed turn in model context, potentially duplicating it and leaving history inconsistent with context.
- Evidence: source inspection of the ordering; no injected store-failure test was run. This concerns the deprecated but still exported legacy manager.

### FA-120: Streaming PII redaction can release the start of a long email address

- Area: `crates/lc-guardrails/src/pii.rs`, `validate_chunk` and `pending_hold`.
- Trigger: a streamed email address has a local part longer than the 48-character default hold-back, and its `@` has not arrived yet.
- Effect: the email-tail hold-back applies only after seeing `@`, so the local-part prefix is already emitted. When the remainder arrives, rewriting the buffered text cannot retract that prefix; it can also misalign the released-character cursor after redaction shrinks the string. Email local parts up to 64 characters are valid.
- Evidence: source inspection; no streaming regression test was run. Protect possible email prefixes before `@` or adopt a streaming design that cannot release an identifier before recognizing it.

### FA-121: Legacy session runnable discards invocation configuration

- Area: `crates/lc-sessions/src/session_runnable.rs`, `SessionManagerRunnable::invoke`, and `manager.rs`, `SessionManager::chat`.
- Trigger: an LCEL caller supplies `RunnableConfig`, for example a cancellation token, sampling overrides, or callbacks, when invoking this adapter.
- Effect: the adapter ignores the config and the manager calls the model with `None`; those settings never reach the model. This affects the deprecated legacy session API.
- Evidence: source inspection; no execution test was run.

### FA-122: Conversation chain key setters break the default memory

- Area: `crates/lc-chains/src/conversation_chain.rs` and `conversation_retrieval.rs`, `with_input_key`, `with_output_key`, and `save_context`.
- Trigger: construct either chain with its normal `ConversationBufferMemory` and change the chain input or output key through its public setter.
- Effect: the setter changes the maps passed to memory but not the memory's configured keys. The model call completes, then saving the turn fails with a missing-key error; the streaming path likewise fails during finalization. `ConversationRetrievalChain::new` specifically fixes its memory keys to `query`/`result`, so its setters create this mismatch too.
- Evidence: source inspection of both chains and `lc-memory/src/buffer.rs`; no execution test was run. The builder path that aligns default `ConversationChain` memory keys does not repair the direct setter path.

### FA-123: Adding months resets the time of day

- Area: `crates/lc-tools/src/datetime.rs`, `DateTimeTool::add_time`.
- Trigger: add or subtract months from a datetime with a non-midnight time, for example `2024-01-15 12:34:56` plus one month.
- Effect: the month branch constructs the new date with `and_hms_opt(0, 0, 0)`, yielding midnight and losing the original hours, minutes and seconds. Other date units preserve the time of day.
- Evidence: source inspection; no execution test was run.

### FA-124: DuckDuckGo fallback ignores a zero result limit

- Area: `crates/lc-tools/src/search.rs`, `DuckDuckGoSearchTool::invoke`.
- Trigger: set `top_k` to zero and receive a nonempty instant-answer abstract.
- Effect: the topic loop respects zero but the abstract fallback unconditionally pushes one result, violating the caller's requested maximum.
- Evidence: source inspection; live DuckDuckGo response behavior was not tested.

### FA-125: Wikipedia full-content option requests only the introduction

- Area: `crates/lc-tools/src/wikipedia.rs`, `get_full_content`.
- Trigger: invoke the tool with `full_content: true` for an article with content beyond its introduction.
- Effect: the API request includes `exintro`, so the extract is restricted to the introduction even though the option promises full content; the implementation also truncates returned text to 5,000 characters.
- Evidence: source inspection of request and documented option; no live Wikipedia request was run.

### FA-126: S3 PUT signs an already encoded path a second time

- Area: `crates/lc-tools/src/s3_write.rs`, `S3PutTool::object_url`, `invoke`, and `sign_v4`.
- Trigger: upload a key containing a space, non-ASCII character, or another character requiring percent encoding.
- Effect: `object_url` encodes the key, `Url::path` retains that encoding, and `sign_v4` encodes the path again (for example `%20` becomes `%2520` in the canonical request). The signature is computed for a different canonical path than the request, so a conforming S3 service can reject the upload. `encode_path` also trims leading and trailing slashes from keys, changing those object names.
- Evidence: source inspection; no live S3-compatible service or signature-vector test was run.

### FA-127: Judge reliability kappa treats ties as a winner

- Area: `crates/lc-evaluation/src/judge_reliability.rs`, `reliability_report`.
- Trigger: either judgment round contains `Verdict::Tie`.
- Effect: the boolean conversion maps an original tie to the same value as `BWins`, and a swapped tie to the same value as original `BWins`. The computed binary kappa therefore treats ties as an actual winner and can report agreement that was not present in the judgments.
- Evidence: source inspection; no numerical regression test was run. Ties require explicit handling or exclusion when computing a binary winner kappa.

### FA-128: Notion and Confluence tool debug output exposes credentials

- Area: `crates/lc-tools/src/saas.rs`, `NotionPageTool` and `ConfluencePageTool`.
- Trigger: an application logs either tool with derived `Debug` formatting.
- Effect: the Notion integration token or the complete Confluence authorization header is included in the output, leaking credentials into logs or diagnostics.
- Evidence: source inspection of the derived implementations and credential fields; no live service was used.

### FA-129: Notion page tool silently ignored additional pages of blocks (fixed in current source)

- Area: `crates/lc-tools/src/saas.rs`, `NotionPageTool::invoke`.
- Trigger: a page has more top-level blocks than one Notion API response contains.
- Effect: the tool makes one `page_size=100` request and returns its `results` without checking `has_more` or following `next_cursor`; subsequent blocks are silently omitted. This is a separate tool path from the loader covered by FA-102.
- Evidence: current source follows cursors and returns errors for incomplete
  pagination; no live-service test was run.

### FA-130: Tolerant JSON parser changes valid string values containing brackets

- Area: `crates/lc-shared/src/json_repair.rs`, `parse_tolerant_json` and `extract_bracket_pair`.
- Trigger: parse an already-valid top-level JSON string containing bracket characters, for example `"{}"`.
- Effect: the default pipeline searches for an opening bracket without considering that it is inside a top-level string, extracts `{}`, and then parses it as an object. Parsing into `String` fails; parsing into `serde_json::Value` silently changes the value from a string to an object. This parser is also used for tool-call arguments.
- Evidence: source inspection; no regression test was run. Attempting ordinary JSON deserialization before applying repair would preserve valid inputs.

### FA-131: WASM sandbox `fd_write` can amplify one guest call into unbounded host work

- Area: `crates/lc-tools/src/sandbox/wasm.rs`, `register_wasi` implementation of `fd_write`.
- Trigger: a guest supplies many valid iovecs, potentially pointing repeatedly at the same memory, or repeatedly writes data within its instruction budget.
- Effect: the 1 MiB limit applies to each iovec only. The host loops over the guest-supplied count and appends all data to an uncapped temporary buffer and captured stdout/stderr; this host-side allocation and copying is not charged as guest instructions. A small guest can consume excessive host memory and CPU despite the advertised fuel limit.
- Evidence: source inspection; no hostile WASM module was executed. Bound total iovec count, total bytes per call and cumulative output per run.

### FA-132: WASI `proc_exit` does not terminate the guest

- Area: `crates/lc-tools/src/sandbox/wasm.rs`, `register_wasi` and `WasmSandbox::run`.
- Trigger: a WASM guest calls the WASI `proc_exit` import and has instructions after that call.
- Effect: the host implementation only stores the exit code and returns to the guest. Execution continues, allowing extra output or side effects within the provided host interfaces; a later loop can turn an intended successful exit into a timeout. WASI `proc_exit` is a non-returning operation.
- Evidence: source inspection; no WASM regression test was run. Trap with a recognizable exit status and stop guest execution when handling the trap.

### FA-133: Interrupted SQLite pending-task migration can lose recovery records

- Area: `crates/lc-langgraph/src/checkpointer_sqlite.rs`, `migrate_pending_key`.
- Trigger: upgrading an old database and the process stops after renaming the old pending-task table but before all rows have been copied and the migration completes.
- Effect: the migration statements are not enclosed in a transaction. On reopening, initialization can create an empty new table or detect its new primary key and skip migration, leaving the old records stranded; a later migration attempt can drop the legacy table. Pending graph work can no longer be recovered normally.
- Evidence: source inspection of SQLite migration ordering; no process-crash or concurrent-open test was run. Execute and verify the migration atomically.

### FA-134: Vector-store configuration debug output exposes service tokens

- Area: public configuration structs in `crates/lc-vector-stores/src/{lancedb,milvus,elasticsearch,weaviate,neo4j}.rs`.
- Trigger: an application logs one of these public configurations using `Debug`.
- Effect: derived formatting includes the LanceDB, Elasticsearch or Weaviate API key, Milvus token, or Elasticsearch / Neo4j password in plaintext. Some corresponding store types use custom debug formatting, but the public configs remain directly loggable.
- Evidence: source inspection; no live service was used.

### FA-135: Redis checkpoint clear races with concurrent saves

- Area: `crates/lc-langgraph/src/checkpointer_redis.rs`, `clear_for_thread` and `insert_internal`.
- Trigger: a save commits after `clear_for_thread` reads the checkpoint IDs but before its deletion transaction executes.
- Effect: the deletion transaction removes the index and sequence keys but only deletes checkpoint hashes from the earlier snapshot. The newly saved checkpoint becomes unreachable and orphaned; resetting the sequence can also disturb ordering of subsequent saves.
- Evidence: source inspection of the two Redis command sequences; no live Redis concurrency test was run. The transaction protects only the later deletion commands, not the preceding read.

### FA-136: Several chain streams emitted a success marker after an upstream error (fixed in current source)

- Area: `crates/lc-chains/src/llm_chain.rs`, `retrieval_qa.rs`, and `document_chains/{stuff,refine,map_reduce}.rs`.
- Trigger: the underlying model stream yields an error and later ends, while the caller continues polling.
- Effect: each affected path maps the error into the output stream but unconditionally chains an `is_final: true` token afterwards. A consumer treating the terminal token as success can accept a failed partial answer as complete. This is distinct from FA-01's sequential-memory persistence issue.
- Evidence: all five current paths now track an upstream failure and suppress the
  terminal success marker; a regression test exists in source but was not run.

### FA-137: Neo4j vector writes assign a map to a node property

- Area: `crates/lc-vector-stores/src/neo4j.rs`, `add_documents` and metadata filter construction.
- Trigger: insert a document through `Neo4jVectorStore` with its metadata map.
- Effect: the Cypher writes `row.metadata` as a single node property and filtering later indexes that property as a map. Neo4j node properties cannot store arbitrary maps, so the write is rejected rather than persisting documents as intended.
- Evidence: source inspection and Neo4j property-type contract; no live Neo4j test was run. The representation and corresponding filtering need to use supported property types.

### FA-138: WASM module start function runs before fuel is allocated

- Area: `crates/lc-tools/src/sandbox/wasm.rs`, `WasmSandbox::run`.
- Trigger: a supported guest module has a WebAssembly start section with executable instructions.
- Effect: instantiation invokes `.start(&mut store)` before `store.add_fuel`, while fuel consumption is enabled. The guest start function has no execution budget and can fail before `_start` is reached, regardless of the configured timeout.
- Evidence: source inspection of initialization ordering; no module with a start section was executed.

### FA-139: In-memory document store loses generated IDs in returned documents

- Area: `crates/lc-vector-stores/src/document_store/store.rs`, `InMemoryDocumentStore::{add_document,add_documents}`.
- Trigger: add a `Document` whose `id` is `None`, then retrieve it using the returned ID.
- Effect: insertion generates an ID for the map key but stores the original document unchanged. The retrieved document still has `id: None`, so downstream code cannot identify or update it from the returned object. The chunked document-store parent insertion follows the same pattern.
- Evidence: source inspection; no store regression test was run.

### FA-140: Forked event sessions shared mutable conversation memory (fixed with residual)

- Area: `crates/lc-sessions/src/events/manager.rs`, `fork_session`, `session_memory`, and `chat`.
- Trigger: attach a memory or per-session memory factory, fork a session, and continue the original and fork independently.
- Effect: the fork shares the same memory instance/map indexed by session ID, although its event log is branch-specific. A turn saved on either branch enters the other branch's model context, including turns beyond an `until_id` fork point. Branch histories and generated answers can therefore leak across branches.
- Evidence: current source keys factory memory by branch and rejects shared-memory
  forks. Source tests were not run. Seeding still omits compacted summaries; see
  FA-161.

### FA-141: Compacted session summary was replayed after the turns it precedes (fixed with residual)

- Area: `crates/lc-sessions/src/events/manager.rs`, `compact_and_prune`; `events/replay.rs`, `project`.
- Trigger: compaction summarizes older turns and keeps recent turns.
- Effect: the snapshot is appended at the end of the event log, and projection emits messages in event order. The retained recent dialogue therefore comes before the system summary of older dialogue, reversing their chronological relationship in the model context. Providers may also impose restrictions on system messages appearing mid-conversation.
- Evidence: current full projection and turn-window paths put snapshots first;
  source tests were not run. Checkpoint-tail merging still differs (FA-163).

### FA-142: Stream content filter dropped a withheld suffix and carried it into the next run (partially fixed)

- Area: `crates/lc-agents/src/hooks/content_filter.rs`, `on_stream_chunk`; `hooks/mod.rs` and `executor/stream.rs`.
- Trigger: the final output ends in a proper prefix of a configured sensitive word, for example `sec` when filtering `secret`.
- Effect: the suffix is stored in `pending` and forwarded as an empty chunk; there is no end-of-stream hook to flush or reset it. The current response loses legitimate text, and a later run reusing the hook prepends that stale suffix to its first chunk. Concurrent reuse also shares this buffer (documented as unsupported).
- Evidence: current source adds start reset and end flush hooks, addressing the
  normal sequential-run case; no end-to-end streaming test was run. The buffer
  remains per hook instance, so concurrent stream state is not isolated.

### FA-143: HTML loader retains uppercase script and style contents

- Area: `crates/lc-rag/src/loaders/html.rs`, `HTMLLoader::extract_text`.
- Trigger: valid HTML uses uppercase or mixed-case `<SCRIPT>` / `<STYLE>` tags.
- Effect: the removal regexes are case-sensitive; the generic tag stripper removes the tags but leaves JavaScript or CSS as document text, contaminating indexed content. FA-28 concerns a separate URL tool and its multiline handling.
- Evidence: source inspection; no HTML extraction regression test was run.

### FA-144: GCS media upload uses the wrong HTTP method

- Area: `crates/lc-tools/src/s3_write.rs`, `GcsPutTool::invoke`.
- Trigger: upload an object through the default Google Cloud Storage JSON media-upload endpoint.
- Effect: the URL is the JSON API `uploadType=media` endpoint, which requires `POST`, but the tool calls `guarded_put_bytes_with_headers` and sends `PUT`. A conforming GCS endpoint rejects the upload.
- Evidence: source inspection and GCS JSON media-upload API contract; no live GCS request was run.

### FA-145: S3 loader stores presigned credentials in document metadata

- Area: `crates/lc-rag/src/loaders/connectors.rs`, `S3ObjectLoader::load` and `fetch_text`.
- Trigger: load an object using a presigned URL, as explicitly supported by the loader.
- Effect: the complete original and final URLs, including signed query parameters, are written into document metadata. Indexing, returning, or logging that document can expose a reusable bearer URL until it expires; request errors also include the original URL.
- Evidence: source inspection; no live S3 request was made. Store a sanitized source identifier and redact secret query values in diagnostics.

### FA-146: Tool-supplied endpoint overrides can send bound credentials to another host

- Area: `crates/lc-tools/src/saas.rs`, `NotionPageTool` / `ConfluencePageTool`; `crates/lc-tools/src/s3_write.rs`, `GcsPutTool`.
- Trigger: a model or other untrusted tool caller supplies a public attacker-controlled `base_url` / `endpoint` in tool input.
- Effect: the Notion token, Confluence authorization header, or GCS bearer token is sent to that endpoint. The SSRF guard only excludes private addresses; a public host passes. These overrides are described for proxies/tests but are exposed to tool callers alongside ordinary page or object parameters.
- Evidence: source inspection; no network requests were made. Bind trusted endpoints during tool construction or require an explicit origin allowlist before attaching credentials.

### FA-147: Agent streaming exposes unfiltered text in the final-answer event

- Area: `crates/lc-agents/src/executor/stream.rs`, `apply_stream_hooks` and the `AgentOutput::Finish` branch.
- Trigger: configure `ContentFilterHook` (or another stream replacement hook) and stream a final answer containing a filtered string.
- Effect: `Text` events pass through the hooks, but `FinalAnswer { content }` is built directly from the original `finish.output()` and sent to the same consumer. Sensitive text removed from chunks therefore still appears in the terminal event; callbacks and memory also receive the original text.
- Evidence: source inspection; no end-to-end streaming test was run. The public event examples explicitly consume the final-answer content.

### FA-148: Embedding token bucket does not enforce its documented concurrency cap

- Area: `crates/lc-embeddings/src/limiter.rs`, `TokenBucket::acquire`.
- Trigger: requests run longer than the refill interval while a bucket has a positive refill rate.
- Effect: tokens replenish based only on elapsed time, with no permit held until a request finishes. More than `capacity` requests can be in flight simultaneously, contrary to the documented concurrency bound. The limiter controls request start rate and burst size only.
- Evidence: source inspection; no concurrent slow-request test was run. Enforce concurrency separately with permits held through each request, or correct the advertised contract.

### FA-149: Independent JSONL metrics sinks can interleave records

- Area: `crates/lc-observability/src/jsonl.rs`, `JsonLinesSink::export`.
- Trigger: two sink instances or processes append concurrently to the same file.
- Effect: each sink has only its own mutex, and writes the JSON payload and newline as separate operations. Another writer can insert its payload between those writes, concatenating records on one line and making the output invalid JSONL.
- Evidence: source inspection; no concurrent file-write test was run. Coordinate writers and emit each complete record together.

### FA-150: Browser network interception ends while the page remains active

- Area: `crates/lc-tools/src/browser/mod.rs`, `CdpBrowser::goto`.
- Trigger: an untrusted public page schedules a request to a private address after the optional settle window, or makes one during a later interaction.
- Effect: `goto` disables the CDP Fetch interception after load/settle while the browser tab and page scripts remain active. Later requests are no longer checked by `resolve_hop`, so the private-address policy can be bypassed after navigation completes.
- Evidence: source inspection; no browser or network test was run. Enforce the network policy for the full lifetime of the tab, including interactions and background requests.

### FA-151: OTLP configuration debug output can expose exporter credentials

- Area: `crates/lc-observability/src/otlp.rs`, `OtlpConfig`.
- Trigger: an application logs an OTLP config containing authorization headers with `Debug`.
- Effect: derived formatting prints the full header map, including bearer/API credentials from `OTEL_EXPORTER_OTLP_HEADERS`; the sink's redacted debug implementation does not protect the public config itself.
- Evidence: source inspection; no exporter was started.

### FA-152: Cancelling FastEmbed inference releases its pool permit too early

- Area: `crates/lc-embeddings/src/fastembed_emb.rs`, `embed_query` and `embed_documents`.
- Trigger: drop or cancel the async caller while its `spawn_blocking` inference is still running.
- Effect: the semaphore permit belongs to the cancelled async future and is released, but the blocking task continues holding its model worker. A new caller acquires the released permit and `take_worker` can fail with `pool exhausted (invariant broken)`; the advertised in-flight bound is also no longer coordinated with actual worker lifetime.
- Evidence: source inspection of permit and blocking-task ownership; no ONNX model was run. Move the owned permit into the blocking closure so it survives until inference exits.

### FA-153: Browser request validation does not pin the resolved address

- Area: `crates/lc-tools/src/browser/mod.rs`, `block_request_hop`, `resolve_hop`, and `validate_navigation_url`.
- Trigger: a hostname resolves to a public address during the Rust-side check but resolves to an internal address when Chrome connects.
- Effect: the guard resolves and checks the URL, then tells Chrome to continue the original hostname request without binding it to the checked addresses. DNS rebinding can therefore bypass the private-address check even while interception is enabled.
- Evidence: source inspection; no live DNS-rebinding or browser test was run. Enforce address-level policy in the browser's actual network path.

### FA-154: Mongo observability connection errors expose URI credentials

- Area: `crates/lc-observability/src/mongo.rs`, `MongoSink::new`.
- Trigger: constructing the sink fails to parse or initialize a MongoDB URI containing username/password credentials.
- Effect: the error message interpolates the complete original URI, so ordinary error logging can disclose the credentials.
- Evidence: source inspection; no database connection was made. Redact URI userinfo and sensitive query parameters in diagnostics.

### FA-155: EPUB manifest fallback assigns unstable chapter IDs

- Area: `crates/lc-rag/src/loaders/epub.rs`, `parse_epub`.
- Trigger: an EPUB has a usable manifest but no usable spine.
- Effect: fallback chapters are collected from `HashMap::into_values`, whose iteration order is not stable, and IDs are based on each chapter's enumeration index. Re-ingesting the same book can assign different IDs to chapters, causing ID-keyed upserts to overwrite the wrong content or leave stale records.
- Evidence: source inspection; no EPUB ingestion test was run. Preserve manifest order or derive chapter IDs from stable chapter paths.

### FA-156: Saving a stale model catalog overwrites another writer's registrations

- Area: `crates/lc-embeddings/src/catalog.rs`, `ModelCatalog::save`.
- Trigger: open the same catalog in two instances, register a model through one, then call `save` on the older instance.
- Effect: `save` takes the file lock but writes its stale in-memory map without re-reading or merging the current file. The newer registration disappears despite the catalog's concurrent-writer durability contract. `register` and `unregister` do reload under the lock, but `save` does not.
- Evidence: source inspection; no multi-instance file test was run.

### FA-157: First model catalog registration fails when its directory is absent

- Area: `crates/lc-embeddings/src/catalog.rs`, `register`, `prefetch`, `FileLock::acquire`, and `write_atomically`.
- Trigger: open a new catalog under a directory that does not yet exist, including the default `~/.lc/models` path on a fresh installation, then register or prefetch a model.
- Effect: the operation tries to create the sibling lock file before `write_atomically` creates the parent directory, so lock creation fails with a filesystem error and the catalog is never created.
- Evidence: source inspection; no filesystem regression test was run.

### FA-158: A crashed catalog writer leaves a permanent lock file

- Area: `crates/lc-embeddings/src/catalog.rs`, `FileLock`.
- Trigger: a process is terminated while holding the catalog's `create_new` lock file.
- Effect: cleanup relies on `Drop`, which does not run after process termination. Later writers repeatedly time out on the leftover file until it is manually removed, even though no writer is active.
- Evidence: source inspection; no process-termination test was run. Use an OS-held lock or a safe stale-lock recovery protocol.

### FA-159: SQL dump splitter mishandles backslash-escaped quotes

- Area: `crates/lc-rag/src/loaders/sql_dump.rs`, `split_statements`.
- Trigger: a MySQL-style dump contains a backslash-escaped quote in a string, such as an inserted value containing `\'`, followed by a semicolon within that string.
- Effect: the splitter recognizes doubled quotes but not backslash escapes, so it closes the quoted region early and treats the embedded semicolon as a statement boundary. The loader emits truncated or malformed SQL documents and may discard the remainder under its statement filter.
- Evidence: source inspection; no real dump or regression test was run. Handle dialect-specific escaping explicitly.

### FA-160: Anthropic computer-use mode reports actions without executing them

- Area: `crates/lc-tools/src/extended/computer/actions.rs`, `build_anthropic_request` and `execute_anthropic`.
- Trigger: invoke `ComputerUseTool::new_anthropic` for a screenshot, click, typing, or another action.
- Effect: the implementation sends a prompt requesting an Anthropic computer tool call, then returns the model's response as the action result. It has no backend that performs the requested local/remote computer action or returns a screenshot to the model; the API itself only emits a tool-use request. A successful model response can therefore be mistaken for an executed action, and the requested screenshot is generally absent.
- Evidence: source inspection and Anthropic client-side computer-use contract; no live Anthropic request was run. Execute the returned tool call through an actual computer backend and report its result.

### FA-161: Memory-backed session forks lose compacted history during seeding

- Area: `crates/lc-sessions/src/events/manager.rs`, `seed_forked_memory`.
- Trigger: fork a session with a memory factory after event-log compaction replaced old turns with a `Snapshot`.
- Effect: seeding replays only user/assistant pairs and skips snapshots. The forked event log retains the summary, but the fork's model uses its new memory rather than the event projection, so it cannot see the compacted history.
- Evidence: current source seeds summaries as user/empty-assistant entries before
  replaying turns. This addresses unbounded buffer memories, but bounded/window
  memories can evict the summary during subsequent seeding; generic memory also
  receives it as a user turn rather than a system message. No fork test was run.

### FA-162: Failed fork memory seeding leaves the destination branch behind

- Area: `crates/lc-sessions/src/events/manager.rs`, `fork_session`.
- Trigger: the destination event branch is copied successfully, then factory memory seeding fails.
- Effect: `fork_session` returns an error after creating the destination branch. A retry can fail because the destination already exists, and the caller has no returned fork manager despite the persisted side effect.
- Evidence: current source attempts to clear a newly created destination when
  seeding fails; rollback itself can fail and only produces a warning. No
  injected memory/store-failure test was run.

### FA-163: Direct projection merge places compacted summaries differently from full replay

- Area: `crates/lc-sessions/src/events/replay.rs`, `project` and `merge_projections`.
- Trigger: a checkpoint holds a projection of earlier turns and the event tail contains a compaction snapshot.
- Effect: full `project` now places snapshot summaries before retained dialogue, but the public `merge_projections` function appends tail messages after the base. Direct callers can therefore obtain a different ordering from full replay, contrary to its documented equivalence.
- Evidence: source inspection of the current FA-141 change; no regression test was run. The built-in `recover_session` detects a post-checkpoint snapshot and falls back to full replay, so this finding does not claim that path is affected.

### FA-164: Neo4j metadata mirrors accept mixed-type lists that Neo4j cannot store

- Area: `crates/lc-vector-stores/src/neo4j.rs`, `filterable_metadata_value` and `add_documents`.
- Trigger: write a document whose metadata contains a mixed primitive list such as `[1, "x"]`.
- Effect: the new metadata mirror accepts the list because each element is individually primitive, then assigns it as a node property. Neo4j properties require homogeneous lists, so the insert fails even though the original metadata is valid JSON.
- Evidence: source inspection of the current FA-137 change and Neo4j property-type contract; no live database test was run. Keep non-homogeneous lists only in the JSON metadata representation.

### FA-165: Neo4j document replacement deletes unrelated node properties

- Area: `crates/lc-vector-stores/src/neo4j.rs`, `Neo4jVectorStore::add_documents`.
- Trigger: a node with the configured label and document ID already has properties owned by another part of the application, then the document is inserted or updated.
- Effect: the current write uses `SET n = row.props`, replacing the node's entire property map with the vector-store fields and metadata mirrors. Existing unrelated properties are deleted.
- Evidence: source inspection of the current FA-137 change and Cypher `SET n = map` semantics; no live Neo4j test was run. Preserve unrelated properties while explicitly removing obsolete vector-store mirror fields.

### FA-166: MCP sampling JSON uses incorrect field names

- Area: `crates/lc-mcp/src/sampling.rs`, `SamplingContent::Image` and `SamplingRequest`.
- Trigger: exchange a sampling request with an MCP implementation using image content or stop sequences.
- Effect: serde uses `mime_type` and `stop_sequences`, while the MCP wire fields are `mimeType` and `stopSequences`. An interoperable peer can reject an image request or ignore the requested stop sequences; incoming correctly named fields are not mapped as intended.
- Evidence: source inspection against the MCP wire-field names; no live MCP interoperability test was run.

### FA-167: MCP sampling token-budget counter can overflow

- Area: `crates/lc-mcp/src/sampling.rs`, `SamplingGuard::enter`.
- Trigger: accumulated tokens plus an incoming `max_tokens` exceeds `usize::MAX`.
- Effect: `fetch_add` wraps and the following ordinary addition can panic in overflow-checked builds; in unchecked builds the wrapped value can pass the configured token-budget check. A malformed or hostile request can thus bypass the intended bound or terminate the task.
- Evidence: source inspection; no large-value regression test was run. Use checked arithmetic in an atomic compare-and-update loop.

### FA-168: MCP completion endpoint uses incompatible request and result shapes

- Area: `crates/lc-mcp/src/completion.rs` and `server.rs`, `handle_completion_complete`.
- Trigger: a standard MCP client calls `completion/complete` for a prompt or resource template.
- Effect: the server deserializes a `reference` field with mandatory `uri`, whereas the protocol uses `ref` and prompt references use `name`; it serializes a flat result with object-valued suggestions instead of a `completion` object containing string values. Standard requests fail validation and standard clients cannot consume the response.
- Evidence: source inspection against MCP completion wire shapes; no live interoperability test was run.

### FA-169: MCP sandbox egress policy is not enforced on server tool calls

- Area: `crates/lc-mcp/src/sandbox.rs`, `ServerSandbox::check_call`; `tool_adapter.rs`, `with_sandbox`.
- Trigger: attach a `ServerSandbox` with an empty or restricted egress allowlist and invoke a permitted tool on a server that performs its own outbound network requests.
- Effect: the adapter's authorization path checks the tool ACL and parameter rules only. `check_egress` is a separate helper, and the sandbox does not mediate the server process's network traffic, so attaching the sandbox does not enforce the advertised network-layer egress restriction.
- Evidence: source inspection; no external server was run. Enforce egress at the process/network boundary or clearly expose this policy as advisory rather than an active isolation guarantee.

### FA-170: A2A server chooses an arbitrary chain output

- Area: `crates/lc-a2a/src/server/message.rs`, `extract_output`; `server/execution.rs`.
- Trigger: an A2A-backed chain returns multiple output keys, such as a textual answer and source-document array.
- Effect: `extract_output` uses the first `HashMap` value rather than the chain's declared output key. Hash iteration order is not stable; it can return a different string field or an empty answer when the selected value is non-string even though a valid answer exists.
- Evidence: source inspection; no A2A integration test was run. Select a declared output key deterministically and report unsupported output shapes explicitly.

### FA-171: MCP elicitation form schema uses the wrong wire field

- Area: `crates/lc-mcp/src/elicitation.rs`, `ElicitationRequest`; `client_request.rs`.
- Trigger: exchange a standard form-mode `elicitation/create` request containing `requestedSchema`.
- Effect: the request type uses `schema` without a serde rename. The client handler drops an incoming `requestedSchema` and outgoing requests serialize `schema`, so peers cannot reliably render or validate the requested form.
- Evidence: source inspection against the MCP elicitation wire shape; no live MCP host was used.

### FA-172: Windows group-chat store cannot repair a torn trailing record

- Area: `crates/lc-agents/src/orchestrator/group_chat_store.rs`, `FileGroupChatTranscriptStore::append`.
- Trigger: a JSONL transcript ends with a partial record (no trailing newline), then the next message is appended on Windows.
- Effect: the file was opened with `append(true)`, which maps to `FILE_APPEND_DATA` on Windows. `set_len` requires `FILE_WRITE_DATA`, so repair fails with access denied; the same handle then cannot append either, and the run's transcript stays unreadable for future rounds.
- Evidence: reproduced by `file_store_round_trip_is_idempotent_and_torn_line_tolerant` on Windows. Open read/write, truncate the torn tail, seek to end and append under the existing transcript lock.

### FA-173: Session turn numbering counts the creation metadata event

- Area: `crates/lc-sessions/src/events/manager.rs`, `turn_count`.
- Trigger: create a session and send the first chat turn.
- Effect: `create_session` writes a `Metadata` event at `turn_index = 0`, and `turn_count` counted it when computing the next turn, so the first user/assistant pair landed at index 1 despite the documented 0-based turn contract. Both messages shared the index, so this was not a torn write, but public numbering disagreed with the contract.
- Evidence: `chat_appends_the_turn_as_one_atomic_batch` expected `(0, 0)`. `turn_count` now excludes `Metadata` (bookkeeping, not a turn), preserving monotonicity after compaction.

### FA-174: Bedrock event-stream test fixture omits the header it asserts

- Area: `crates/lc-providers/src/providers/bedrock.rs`, `decodes_frame_with_string_bool_and_integer_headers`.
- Trigger: run the frame-decoder test.
- Effect: the fixture encoded `:event-type` and value headers but not `:message-type`, then asserted `message_type() == Some("event")`. The failure was in the test, not the framer.
- Evidence: test construction; the fixture now encodes `:message-type`, matching real event frames.

### FA-175: Agent resume tests contradicted the fail-closed approval contract

- Area: `crates/lc-agents/src/executor/tests.rs`, `test_resume_budget_continues_from_consumed` and `test_resume_deny_does_not_consume_tool_calls`.
- Trigger: a resumed run executes at least one tool and then fails without a run checkpoint that records that progress.
- Effect: the tests expected the pending approval to be deleted. The implementation deliberately keeps and blocks the claim in this case, because releasing it would let a retry replay an already-executed tool. The implementation is the intended contract; the assertions were stale.
- Evidence: both tests now assert that the blocked approval remains, and document that an operator must clear it explicitly.

## Rechecked, not reported as current bugs

- FA-91: current invoke and stream setup check cancellation before each
  attempt and use cancellation-aware backoff; source tests were not run.
- FA-92: the Tokio parallel path now owns tasks in a `JoinSet` and aborts them
  when dropped; source tests were not run.
- FA-97: the current Qdrant lookup requests vectors and retries by point ID
  when the response has none; no live Qdrant test was run.
- FA-99 / FA-101: current sitemap and DOCX paths call the shared XML entity
  decoder; source tests were not run.
- FA-100: current listed loaders include source identity in document IDs;
  source tests were not run.

- Parallel LangGraph registered reducers are called for array suffixes in the
  current working tree; the prior bypass candidate is no longer present.
- MCP gateway sync now takes a synchronization lock; the previous concurrent
  duplicate-registration candidate is no longer present.
- Router budget checks run again after queue admission in both chat paths; the
  previous stale precheck candidate is no longer present.
- Sentence-window results retain source metadata and actual relevance scores.

## Verification and limits

This pass used source inspection only. No tests, services, or model calls were
run, and current uncommitted changes have not been independently validated by a
full test suite. The coverage table lists targeted paths, not whole-crate review.


## Remediation status (2026-12-07)

Historical remediation notes below have not all been revalidated in this audit
against the current working tree. The tree changed during the audit: FA-16 was
rechecked and its oversized-first-example and separator paths are now fixed.
Recheck each other entry against the current code before treating it as fixed.

All findings FA-01 through FA-175 were implemented in the working tree (FA-61
is a duplicate of FA-16 and required no change; the gates below were rerun
after every batch, through FA-175). FA-172 through FA-175 were reported by the
core functional test run recorded in `CORE_FUNCTIONAL_TEST_RESULTS.md`.
Verification:
`cargo check --workspace` passes; every changed crate was run through
`cargo clippy --all-targets -- -D warnings` with the relevant feature sets:
`--features axum` (lc-a2a), `--all-features` (lc-observability,
lc-vector-stores, lc-rag, lc-langgraph, lc-mcp), `--features bedrock`
(lc-providers), `--features sqlite-storage,sandbox-wasm,browser-cdp`
(lc-tools), and default features for lc-embeddings (its `local-embeddings` /
`fastembed` features pull `ort-sys`, which has no prebuilt binary for the
local windows-gnu target; the affected offset/limiter logic is unit-tested
but those feature builds could not be compiled here). `cargo fmt --all` was
run, and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passes.
No `cargo test` / `nextest` was executed (project rule: tests only when
explicitly requested). New regression tests compile but have not been run.

| FA | Status | Fix / residual |
| --- | --- | --- |
| FA-01 | Fixed | `is_final` branch checks `failed`; failed partial turn is not saved and surfaces an error. |
| FA-02 | Fixed | Durable `.blocked` sidecar; `claim_with_path` never reclaims blocked claims, `load_pending` still shows them; clear removes the marker. Residual: a failed marker write is logged and leaves the claim TTL-reclaimable; custom stores inherit the no-op default. |
| FA-03 | Fixed | Send-timeout latches a shared flag; `AgentEventStream` emits one terminal error after draining instead of clean EOF. |
| FA-04 | Fixed | Namespace `register` validates the whole batch (duplicates/reject conflicts) before committing; a failed sync leaves no partial registration. |
| FA-05 | Fixed | Per-stream `UsageMode` state machine: increase latches cumulative (increments only, repeats zero), equal-repeat/decrease while unknown latches delta. Cumulative-mode decrease is treated as a reset baseline. |
| FA-06 | Fixed | Pending-memory marker moved onto `EventStore` (default no-op; in-memory shared map; file store persisted sidecar). Residual: crash after log commit but before marker clear can duplicate on explicit retry; third-party stores using defaults get no cross-manager dedupe. |
| FA-07 | Fixed | Cancellation handles registered before a task is observable; worker checks status/pre-fired signal before invoking the chain; continue uses compare-and-update. |
| FA-08 | Fixed | `tasks/list` uses exclusive keyset positioning (`id > cursor`) over the filtered sorted set, so a removed cursor does not reset to page one. |
| FA-09 | Fixed | Tool call + result committed with one `append_batch`. |
| FA-10 | Fixed | Full digit runs parsed; negative scores rejected; clamp to max. |
| FA-11 | Fixed | Caller `NodeConfig`/recursion limit threaded into static fan-out branches. Other entry points keep default semantics. |
| FA-12 | Fixed | `finalize` never repairs; incomplete/invalid final buffers always yield a terminal `StreamIncomplete` error. |
| FA-13 | Fixed | Ledger repair seeks to EOF before writing the missing newline, preserving an unterminated complete record. |
| FA-14 | Fixed | Unknown event types still skipped; malformed known content-bearing events/terminal failures surface a stream error. |
| FA-15 | Fixed | Chat prompt formatting discovers/substitutes ordered `content_parts` while preserving part order. |
| FA-16 | Fixed | Oversized first example is no longer forced; exact separator/prefix/suffix lengths counted. Residual: `ExampleSelector` trait gained a separator parameter (breaking for external implementors). |
| FA-17 | Fixed | Background interval task flushes idle partial batches; stopped on drop; no double flush. |
| FA-18 | Fixed | Missing parents created inside the sandbox: canonicalize deepest existing ancestor, verify boundary, create, re-check. Residual: symlink TOCTOU remains without dirfd-relative ops. |
| FA-19 | Fixed | CLI `openai_config(model_id)` applies `with_model` for model/chain/agent/A2A backends; env remains fallback when `--model` is absent. |
| FA-20 | Fixed | Failed disk-buffer write restores the pending batch to the front of the queue. |
| FA-21 | Fixed | Edge-buffer filenames include pid+counter; legacy `parse_seq` retained. Cross-instance ordering is deterministic but not wall-clock. |
| FA-22 | Fixed | Multi-event batches are one JSON-array line; readers accept both formats; a torn array line is discarded whole. Residual: older readers cannot parse the new line form. |
| FA-23 | Fixed | Shared write lock held across long-tier check/write-through and consolidate take/promote. |
| FA-24 | Fixed | Missing/refused stamped checkpoint no longer falls back to the latest; resume returns an error. Residual: backend lookup errors still collapse to `None` (fail-closed). |
| FA-25 | Fixed | IPv6 link-local masked as `fe80::/10`. |
| FA-26 | Fixed | IPv4 special blocks use exact /24s (plus TEST-NET-1); other private ranges retained. |
| FA-27 | Fixed | Non-2xx/unfollowed redirects return errors; truncation marked in the returned string (public type remains `String`). |
| FA-28 | Fixed | Script/style regexes use `(?s)`; multiline elements removed. |
| FA-29 | Fixed | Standalone `a`/`b` verdicts recognized with word boundaries. |
| FA-30 | Fixed | Method rate limit checked immediately before every MRTR network send. |
| FA-31 | Fixed | Batch truncated to remaining tool budget before spawning; exact-cap completion no longer spuriously aborts. Residual: non-executing members still consume a spawn slot; deferred members yield `BatchAborted` rather than observations. |
| FA-32 | Fixed | Body stored in reserved `_lc_content`; caller `content` metadata preserved; reads prefer reserved field, fall back to legacy `content`. |
| FA-33 | Fixed | Content-column validation runs before the record loop (header-only files error). |
| FA-34 | Fixed | Fenced code suppresses heading detection; blank lines preserved. |
| FA-35 | Fixed | Scored and unscored multi-query paths share the same sum-based ranking; scored only attaches the score. |
| FA-36 | Fixed | Semantic splitter counts characters and pre-splits oversized sentences. |
| FA-37 | Fixed | Text loader line numbers count physical lines (blank lines included); both APIs agree. |
| FA-38 | Fixed | Dynamic fan-in lookup scans all runtime fan-in edges before static ones. |
| FA-39 | Fixed | Structured query generation applies `num_queries`. |
| FA-40 | Fixed | Guarded streams fork per-invocation rail state (`fork_stream_state`); concurrent streams no longer share redaction buffers. Manually driven rails still need one instance per stream. |
| FA-41 | Fixed | Shared failure/blocked flag suppresses finalizer flush/validation/success marker. Residual: chunks after an inner `Err` in phase one may still be processed; only the finalizer is suppressed. |
| FA-42 | Fixed | Media capability helpers and `clear_media` inspect ordered `content_parts`; `clear_images` remains legacy-only. |
| FA-43 | Fixed | URL resolution uses `Url::join`, handling protocol-relative, `..` and query-only references (http/https only). |
| FA-44 | Fixed | Reaping calls `forget_server` under the sync lock, clearing namespace/definitions/discovery/synced/policy/rate limiter. Pre-existing adapters fail until re-registration. |
| FA-45 | Fixed | Colliding caller metadata (`content`/`doc_id`/`namespace`) stored under `_lc_user_metadata` and merged on read; reserved fields are not server-filterable. |
| FA-46 | Fixed | `--backend` restricted by clap value parser and a defensive runtime check. |
| FA-47 | Fixed | `ManagedToolClient` re-enters the connection manager per operation and reports `call_tool` **and** `list_tools`/`list_tools_page` outcomes to the breaker. |
| FA-48 | Fixed | Only replace-related rename errors trigger the retry; destination moved to a unique `.bak` (restored on failure, removed on success) instead of deleted. Temp/backup names include pid+counter, so concurrent saves do not collide. |
| FA-49 | Fixed | Neo4j responses with a nonempty transactional `errors` array return an error on save/load. |
| FA-50 | Fixed | RAG runnable forwards caller config into the pipeline/LLM; cancellation short-circuits. |
| FA-51 | Fixed | SQLite authorizer enforces the table whitelist for every resolved read (covers quoted/bracketed/backticked names). Residual: stricter for views (underlying tables must also be whitelisted). |
| FA-52 | Fixed | Gleaning/retry prompts interpolate the actual text and limits; no literal placeholders. |
| FA-53 | Fixed | Default `scan_after` on a missing cursor resumes by id keyset (`first id > cursor`) instead of returning an empty final page. Applies to third-party enumerable backends. |
| FA-54 | Fixed | Transcript reads raw bytes: complete records must be strict UTF-8/valid JSON or the load errors; only the unterminated tail is dropped. Append truncates a torn tail. Residual: files written by the old code with a malformed complete record now surface an error. |
| FA-55 | Fixed | Typed `GroupMessageKind`; `produced` counts only real `Speak` messages, and legacy failure placeholders are inferred on deserialize. Residual: legacy inference is content-shape based when `kind` is absent. |
| FA-56 | Fixed | Router `FINISH` persists a terminal record with the answer; resume returns it immediately without running the router/workers. Residual: consensus/max-round termination unchanged. |
| FA-57 | Fixed | Single deterministic left-to-right pass over the original text, longest matching `#id` first; inserted outputs are never rescanned. |
| FA-58 | Fixed | Rollout returns its successful path; `best_result` prefers a stored successful node, then a successful rollout path, then the best dead end. Residual: rollout nodes are not added to the report's expanded-node list; first success kept. |
| FA-59 | Fixed | At most `breadth` generated thoughts per node are evaluated. |
| FA-60 | Fixed | Threshold 0 disables deduplication; threshold 1.0 requires byte-identical content; intermediate values use Jaccard. |
| FA-61 | No action | Duplicate of FA-16 (retained for numbering). |
| FA-62 | Fixed | Duplicate evaluator names are rejected up front with `EvalError::DuplicateEvaluatorName`, so summary and rows cannot diverge. Behavior change: previously a warning. |
| FA-63 | Fixed | Gate compares the `(index, input, reference)` row multiset; different examples at equal counts fail. Old artifacts without rows fail closed. |
| FA-64 | Fixed | Send-and-wait variants retain and poll the endpoint that accepted the task. Bare `send_task` + `wait_for_task` still polls the primary by contract. |
| FA-65 | Fixed | Default fallback mints a distinct `message_id` per endpoint and does not fall back after an ambiguous timeout; opt-in `with_shared_idempotency_authority(true)` reuses one id. Residual: explicit caller ids/5xx-after-accept across independent servers cannot dedupe (documented). |
| FA-66 | Fixed | `Drop` for the stdio transport closes the frame sender and takes/drops the child, so `kill_on_drop` fires and writer tasks exit. Residual: abrupt (no grace period); `shutdown` remains graceful. |
| FA-67 | Fixed | Incremental UTF-8 decoder buffers split multibyte sequences; only genuinely invalid bytes are replaced. |
| FA-68 | Fixed | SSE parser recognizes LF, CRLF and mixed blank-line boundaries, including boundaries split across chunks; CRLF/bare CR normalized in data lines. Residual: a CR-only boundary whose second CR is the last buffered byte waits one more byte. |
| FA-69 | Fixed | In-memory capacity evicts only the least-recently-updated terminal task; if every task is live it allows temporary overflow. `max_tasks` is a soft cap. |
| FA-70 | Fixed | RAII `PendingGuard` removes the pending entry and best-effort sends `notifications/cancelled` when the request future is dropped. |
| FA-71 | Fixed | Half-open probes older than `open_duration` are treated as abandoned and released, so a cancelled probe cannot block an agent forever. Residual: a legitimately slow probe may overlap a new one. |
| FA-72 | Fixed | A tool function without an explicit return type (unit) is rejected at macro expansion with an actionable `Result<T,E>` message; no invalid `().map_err` code is generated. |
| FA-73 | Fixed | Exact replay compares ordered `content_parts` (values and media/text order) in addition to legacy fields. |
| FA-74 | Fixed | Recording provider binds tools on the inner model and records the result; model calls use the bound model. Residual: the inherent `bind_tools` records but cannot rebind when the inner model cannot bind; trait/agent flows return None. |
| FA-75 | Fixed | Streaming recordings keep the last non-`None` finish reason in the assembled result, and replay streaming emits it on the terminal chunk. |
| FA-76 | Fixed | Window memory validates both input and output keys before mutating history; a failed save leaves the buffer unchanged for retry. |
| FA-77 | Fixed | A zero-sized conversation window returns no turns. |
| FA-78 | Fixed | Turns whose summarization failed remain visible on load (raw), in both string and `return_messages` paths, while still queued for retry. |
| FA-79 | Fixed | While summary failures are pending, load skips window pruning so retained unsummarized turns stay visible; normal pruning resumes after success. |
| FA-80 | Fixed | If the summary shifts the retained-window boundary later, the summary is regenerated over the extended prefix (bounded rebuilds, final whole-conversation fold); no turns are dropped unsummarized. Residual: extreme over-budget fallback still truncates. |
| FA-81 | Fixed | Tokenizer offsets are treated as byte offsets; a keep-mask drives both token rows and spans so skipped spans cannot misalign vectors. Residual: the `local-embeddings` feature cannot be compiled on windows-gnu here (no ort prebuilt), so only the pure offset logic is unit-tested. |
| FA-82 | Fixed | Summary-buffer pruning retains the complete contiguous suffix, keeping assistant tool calls and results together; only a defensive leading orphan tool is dropped. |
| FA-83 | Fixed | Default buffer read/write strategies and the semantic writer implement `clear`, so `ContextManager::clear` empties the real backing history/index. |
| FA-84 | Fixed | Token-budget compression drops leading orphan tool results and keeps the matching call with the newest result. |
| FA-85 | Fixed | Each `VectorStoreRetrieverMemory` writes/reads a `memory_instance` tag (opt-in `with_instance_id` for restart adoption). Untagged legacy records are not recalled. Residual: `clear` only removes in-process `owned_ids` (store has no delete-by-filter). |
| FA-86 | Fixed | `forget` takes the same write lock as `put`/`consolidate_namespace`, so a concurrent promotion cannot resurrect a forgotten key. |
| FA-87 | Fixed | HyDE merges then truncates to the configured `k`. |
| FA-88 | Fixed | `max_concurrency = 0` is clamped to 1, avoiding a zero-permit semaphore hang. |
| FA-89 | Fixed | A panicked enhancement task falls back to the original document (content/id/metadata preserved), logging the failure. |
| FA-90 | Fixed | Positionally aligned compressor output keeps each document's own score, so duplicate content no longer collapses to the maximum. Residual: unequal-length ID-less duplicate content still uses the content lookup. |
| FA-91 | Fixed | Retry backoff is cancellation-aware and the token is re-checked after every sleep and at the top of every attempt (including the first stream attempt). Residual: cancellation inside the inner runnable still needs inner cooperation. |
| FA-92 | Fixed | Parallel invoke uses `JoinSet`; dropping the future aborts branch tasks instead of detaching them. Off-Tokio `join_all` fallback unchanged. |
| FA-93 | Fixed | Territory `ns_thread` is idempotent for an already-namespaced lineage thread, so stamped-checkpoint lookup finds it. |
| FA-94 | Fixed | Added `update_state_threaded`; file/territory backends edit the checkpoint's own (namespaced) thread; retaining checkpointer forwards edits. |
| FA-95 | Fixed | `invoke_from_node_with_count` now dispatches dynamic `Send` routes (execute_sends + join merge) like the main invoke path. |
| FA-96 | Fixed | Memory/file/SQLite/PostgreSQL/Redis pending-node records are keyed by `(thread, run_id)` and clear only the caller's run. Postgres migrates the old thread-only primary key; Redis reads the newest still-present record via one Lua script (no clear-between-reads gap) backed by a per-thread ZSET index. SQLite's interrupted migration has a separate recovery risk (FA-133). |
| FA-97 | Fixed | Qdrant `get_embedding` requests vectors (`with_vectors(true)`), reads unnamed or single named dense vectors, and re-fetches payload-only points. Residual: multiple named vectors are ambiguous. |
| FA-98 | Fixed | Elasticsearch reads the configured `config.vector_field` (with a flattened extra-field map) instead of the literal `embedding`; default/legacy behavior retained. |
| FA-99 | Fixed | Sitemap `<loc>` URLs are XML-entity-decoded before fetching. |
| FA-100 | Fixed | Loader IDs now include a stable source identity (`{prefix}:{source}:{position}`) for SQL/XLSX/EPUB/PPTX/mbox/git, preventing cross-source overwrite in ID-keyed stores. Residual: old-format IDs are not migrated until re-ingest. |
| FA-101 | Fixed | DOCX text runs XML-unescape named/decimal/hex entities before returning text. |
| FA-102 | Fixed | Notion loader follows `has_more`/`next_cursor`, merges pages in order, with repeated-cursor and 1000-page guards. |
| FA-103 | Fixed | Cross-origin redirect hops drop credential headers (`Authorization`, `Cookie`, `X-Api-Key`, etc.); same-origin keeps them. Residual: the sensitive list is name-based. |
| FA-104 | Fixed | File-backed thread names are mapped to portable directory names (`__lc_thread_` + injective percent-encoding); lineage decodes them. Residual: old raw `::` dirs on Linux are not auto-migrated. |
| FA-105 | Fixed | `astream_events` uses an unbounded callback channel, so >128 setup events cannot deadlock stream creation. Residual: no callback backpressure during setup. |
| FA-106 | Fixed | Token hook state is one mutex; quota check+increment and budget check+reservation are atomic, with refunds on completion. Residual: temporary over-reservation; a planning failure before completion leaves its reservation counted. |
| FA-107 | Fixed | ReAct parser captures multiline action input and parses JSON via bracket matching (strings/escapes aware), falling back to the full text. |
| FA-108 | Fixed | After a model-stream error the streaming agent emits `Error` and returns; it no longer emits a successful `FinalAnswer` with partial text. |
| FA-109 | Fixed | `StreamChunk.tool_calls` are surfaced as `ToolCall` started/arguments events (parsed or streaming raw). |
| FA-110 | Fixed | Plan-execute steps receive the objective plus all completed step results. Residual: history is not truncated/summarized. |
| FA-111 | Fixed | Heartbeat intervals are clamped (min 10 ms) in the builder and framer; zero cannot panic the task. |
| FA-112 | Fixed | Adaptive RAG and CRAG forward the caller config to final generation and hallucination checking (new defaulted logprob-config method). Residual: streaming entry points still take no config. |
| FA-113 | Fixed | CRAG computes the truncated context once and uses the same list for generation, verification, and returned `sources`. |
| FA-114 | Fixed | Gap mappings with empty/all-blank queries are not marked covered; the fallback query is generated. |
| FA-115 | Fixed | Recalled semantic memory is included as a delimited `<remembered_context>` block in function-calling and ReAct prompts (including JSON-tool mode). |
| FA-116 | Fixed | Cross-chunk matching buffers prefixes, and the withheld suffix is keyed by `StreamId`: one hook instance can serve concurrent streams, the executor releases abandoned stream slots from a task guard, and unscoped calls keep a legacy single-stream slot. |
| FA-117 | Fixed | Webhook tools use manual `Debug` impls that print only scheme/host with a redacted path and drop userinfo. Residual: reqwest transport error text from the shared SSRF layer may still embed the request URL. |
| FA-118 | Fixed | Bedrock tracks `messageStop` and buffered frame bytes; premature EOF (including mid-frame or mid-tool-use) is a truncated-stream error instead of a successful close. Residual: an explicit `messageStop` with an abnormally open block still flushes it (protocol anomaly). |
| FA-119 | Fixed | Legacy `SessionManager::chat` persists the session before saving memory; a failed memory save rolls the session turn back (best effort) so history is never ahead/behind in a way that duplicates on retry. |
| FA-120 | Fixed | PII streaming holds the entire trailing email-charset run before `@`, so a local part longer than the hold-back window cannot leak; redaction cursor stays aligned after shrinking. Residual: abnormally long unbroken tokens are held in full (safer). |
| FA-121 | Fixed | Added `SessionManager::chat_with_config`; the legacy session runnable forwards the caller's `RunnableConfig` to the model. `chat` keeps its signature. |
| FA-122 | Fixed | `BaseMemory` exposes `input_key`/`output_key`; both conversation chains address memory with the memory's own keys, so `with_input_key`/`with_output_key` no longer break the default memory (invoke and stream). Third-party memories should override the accessors. |
| FA-123 | Fixed | Month add/subtract rebuilds the date with the original time of day. Residual: a result landing in a local DST gap still fails as before. |
| FA-124 | Fixed | DuckDuckGo's abstract fallback requires `top_k > 0`; a zero limit returns no results. |
| FA-125 | Fixed | `full_content=true` omits `exintro` and is not truncated to the intro 5000-char cap; intro mode retains `exintro` and the cap. |
| FA-126 | Fixed | S3 signs the exact already-encoded path (no double encoding, no slash trimming); added an independent SigV4 vector. Residual: `SigV4Request::path` is now documented as pre-encoded. |
| FA-127 | Fixed | Judge reliability excludes pairs with a tie from the binary kappa and reports an additive `exclusions` count; ties remain in n/ties/agreement. Residual: kappa is still binary (no weighted/Krippendorff variant). |
| FA-128 | Fixed | Notion and Confluence tools use manual `Debug` impls that redact the integration token / authorization header and show only the host. |
| FA-129 | Fixed | Notion page tool follows `has_more`/`next_cursor` (page_size=100), merges blocks in order, guards repeated/missing cursors and caps at 100 pages with an explicit error. |
| FA-130 | Fixed | Tolerant JSON parsing/repair tries strict `serde_json` first and leaves valid input unchanged, so a top-level string like `"{}"` stays a string (tool arguments included). Residual: custom repair pipelines now bypass steps for valid JSON. |
| FA-131 | Fixed | WASM `fd_write` bounds iovec count (1024/call), total bytes (1 MiB/call) and cumulative captured output (4 MiB/run) before copying; host amplification is rejected with defined errno values. |
| FA-132 | Fixed | `proc_exit` traps with the exit code; both `_start` and start-section paths treat it as normal termination, so no instruction after it runs. |
| FA-133 | Fixed | SQLite pending-task migration runs in one transaction with rollback; reopen completes a legacy table copy or rebuilds a missing live table, using `INSERT OR IGNORE`. |
| FA-134 | Fixed | Public configs for LanceDB/Milvus/Elasticsearch/Weaviate/Neo4j use redacting `Debug` impls (`<set>`/`<unset>`, header values redacted). |
| FA-135 | Fixed | Redis checkpoint clear and insert are single Lua scripts (atomic read+delete / INCR+HSET+ZADD), so a concurrent save is either deleted with the clear or remains reachable with a fresh sequence. |
| FA-136 | Fixed | LLM/retrieval/document chain streams track upstream failure and end with an error instead of an unconditional `is_final: true` success marker. |
| FA-137 | Fixed | Neo4j metadata is stored as JSON text plus deterministic scalar mirror properties for filterable primitives; filters use the mirrors and reads accept legacy maps. Residual: nested/object values are JSON-only (not server-filterable); old map-written nodes need a rewrite to match mirrors. |
| FA-138 | Fixed | WASM fuel is allocated before the module start section; start and `_start` share one budget and out-of-fuel maps to Timeout. |
| FA-139 | Fixed | In-memory (and chunked parent) document stores stamp generated ids onto the stored document, so retrieval by the returned id includes `id: Some(..)`. |
| FA-140 | Fixed | Event-session memories are keyed by `(session, branch)`; forks get branch-scoped memory seeded from the copied prefix (until_id honored), and shared legacy memory forks are explicitly rejected. Compacted summaries go into a persistent slot on buffer/window/summary/summary-buffer memories (see FA-161); a memory without the slot fails the fork closed instead of starting without its inherited context. |
| FA-141 | Fixed | Projection hoists Snapshot summaries before retained dialogue in both full replay and the windowed chat path. Residual: checkpoints written by older builds keep the old order when merged (addressed further by FA-163). |
| FA-142 | Fixed | Stream hooks gained per-run start reset and end-of-stream flush; a withheld legitimate suffix is emitted/redacted before `FinalAnswer` and cleared, so it cannot leak into the next run. Stream state is per `StreamId`, so one hook instance can serve interleaved streams. |
| FA-143 | Fixed | HTML script/style removal regexes are case-insensitive and multiline (`(?is)`), so uppercase/mixed-case tags cannot leak code into text. Residual: malformed/unclosed tags remain regex limitations (pre-existing). |
| FA-144 | Fixed | GCS JSON media upload now sends POST via a new guarded POST-with-bytes helper (same resolve/pin/SSRF guard); auth and content-type headers preserved. |
| FA-145 | Fixed | S3 presigned URLs are sanitized in metadata (`scheme://host/path` only) and diagnostics redact `X-Amz-*`/`X-Goog-*`/token/secret/signature values; the fetch still uses the full URL. Residual: diagnostic redaction is key-name heuristic. |
| FA-146 | Fixed | Tool endpoints are bound per instance; a model-supplied `base_url`/`endpoint` is accepted only for the same scheme/host/port, otherwise rejected before credentials are read/attached. Residual: `S3PutTool`'s model-supplied endpoint with SigV4 credentials was outside the stated scope and is unchanged. |
| FA-147 | Fixed | The terminal `FinalAnswer`, memory save, callbacks and semantic extraction now use the same stream-hook-filtered final text (including flushed withheld suffixes); max-iterations terminal answers follow the same path. Residual: a custom boundary-dependent hook may filter whole text slightly differently than concatenated chunks; `drop_token` fails closed. |
| FA-148 | Fixed | `TokenBucket::acquire` returns a `#[must_use] TokenPermit` (owned semaphore permit) held for the whole request, enforcing the documented concurrency cap; OpenAI query/batch call sites hold it across the round-trip. Residual: callers may still discard the permit with a warning. |
| FA-149 | Fixed | JSONL sink writes payload+newline in one buffer and takes a cross-process advisory sibling lock, so independent sinks cannot interleave records. Residual: lock timeout is an error; the lock file remains. |
| FA-150 | Fixed | CDP `Fetch` interception is enabled once and never disabled; paused requests are drained during every command, so navigation and later interactions/background requests remain checked. |
| FA-151 | Fixed | `OtlpConfig` uses a manual `Debug` impl that prints header names with `<redacted>` values. |
| FA-152 | Fixed | FastEmbed's semaphore permit is moved into the `spawn_blocking` closure, so cancelling the async caller no longer releases it while inference still holds a worker. Residual: no model-free regression test (requires a real ONNX model). |
| FA-153 | Fixed (launched) / best effort (attached) | Chrome launched by `ChromeLauncher` is forced through a loopback resolving proxy: every host is resolved, checked and pinned before the proxy connects by IP (`--proxy-server`, `--proxy-bypass-list=<-loopback>`, QUIC and non-proxied WebRTC UDP disabled). `ChromeSession::connect` marks the browser as proxied so the loopback peer reported by Chrome is not mistaken for an SSRF violation. Attaching to an externally-managed Chrome keeps the per-hop re-check and response-peer verification; that mode has no pre-connect pinning. |
| FA-154 | Fixed | MongoDB sink errors redact URI userinfo and credential query params (password/token/TLS key password/etc.) before interpolation. Residual: vendor-specific credential params outside the allowlist would survive. |
| FA-155 | Fixed | EPUB's no-spine fallback iterates manifest document order rather than `HashMap` order, so chapter IDs are stable across re-ingestion. Residual: IDs remain positional (now deterministic). |
| FA-156 | Fixed | Catalog `save` re-reads and merges the current file under the lock (in-memory wins on collision), so another instance's registration is not lost. Residual: a stale save can resurrect an entry another instance unregistered (merge cannot represent deletions). |
| FA-157 | Fixed | The catalog directory is created before acquiring the sibling lock, so first registration under a missing `~/.lc/models` works. |
| FA-158 | Fixed | Catalog locking uses an OS advisory lock (`fs4`), released by the OS on process death; a crashed writer cannot leave a permanently blocking lock. Writes carry a monotonic revision plus per-entry revisions and deletion tombstones, so a stale `save` cannot resurrect a deleted entry or roll back a newer registration — including same-second delete/re-register sequences. Residual: the empty `.lock` file remains (harmless). |
| FA-159 | Fixed | SQL dump splitting honors backslash-escaped quotes/backslashes, so embedded semicolons do not split statements. Residual: MySQL-style escaping is applied to all quoted literals (no dialect detection). |
| FA-160 | Fixed | Anthropic computer-use mode no longer reports the model's tool-use reply as an executed action; it returns an explicit `executed: false` result with the requested action and tool call (no fabricated screenshot). Residual: `AnthropicApi` has no screen backend; Native/`new_with_backend` executes. |
| FA-161 | Fixed | Fork memory seeding includes compacted `[context summary]` snapshots before the retained dialogue. Buffer, window, summary and summary-buffer memories store the summary in a persistent slot (new `BaseMemory::set_compacted_summary`), so later turns or window trimming cannot evict it. A memory that does not implement the slot makes the fork fail closed (and the destination branch roll back) instead of starting without its inherited context. |
| FA-162 | Fixed | If fork memory seeding fails, the destination event branch is cleared (new `EventStore::clear_branch`) before returning the error, so retries are not blocked by an orphan branch. Pre-existing destination branches are left intact. |
| FA-163 | Fixed | `merge_projections` hoists tail summaries after base summaries and before base dialogue, and no longer merges a tail User/Snapshot turn into a same-index predecessor, matching full `project` ordering. |
| FA-164 | Fixed | Neo4j metadata mirrors only homogeneous scalar lists (all string/bool/int/float); mixed-type and nested lists stay only in the JSON metadata blob. Residual: out-of-range integers are not separately rejected. |
| FA-165 | Fixed | Document upsert uses `SET n += props` and removes only obsolete `{metadata_property}_*` mirror keys, preserving unrelated node properties. Residual: unrelated properties inside that prefix are treated as mirrors. |
| FA-166 | Fixed | MCP sampling serializes `mimeType` and `stopSequences` (legacy aliases accepted on input), matching the protocol wire fields. |
| FA-167 | Fixed | Sampling token accumulation uses a checked CAS loop; overflow or over-budget returns `TokenBudgetExceeded` and rolls back depth instead of wrapping/panicking. |
| FA-168 | Fixed | MCP completion uses the protocol shapes: request field `ref` (prompt refs use `name`; resource refs `uri`), and the response wraps string `values` in a `completion` object with `total`/`hasMore` (manual serde; legacy flat/object forms still accepted). |
| FA-169 | Fixed (contract) | Sandbox egress is now explicitly documented as **advisory** for remote MCP servers: tool ACL + parameter rules are enforced on adapter calls, while egress is enforced only by callers that mediate the hop (`check_egress`); real isolation requires a network sandbox/firewall. |
| FA-170 | Fixed | A2A `extract_output` selects the chain's declared output key deterministically (then lexicographically first string value), instead of `HashMap::values().next()`. |
| FA-171 | Fixed | MCP elicitation serializes the form schema as `requestedSchema` (legacy `schema` accepted on input). |
| FA-172 | Fixed | The group-chat transcript opens read/write (not append-only) so a torn trailing record can be truncated with `set_len` on Windows; the explicit seek-to-end restores append semantics under the transcript lock. |
| FA-173 | Fixed | Session turn numbering excludes the creation `Metadata` event, so the first chat turn is index 0 as documented; user and assistant still share the index, and indices remain monotonic after compaction. |
| FA-174 | Fixed | The Bedrock frame-decoder fixture now encodes the `:message-type` header it asserts, matching real event frames. |
| FA-175 | Fixed (contract) | The two resume-budget tests now assert the fail-closed behavior: when a failed resumed run has no durable post-approval progress, the approval claim is kept and blocked, and an operator must clear it. |
