# langchainrust

[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)
[![Crates.io](https://img.shields.io/crates/v/langchainrust.svg)](https://crates.io/crates/langchainrust)
[![Documentation](https://img.shields.io/badge/docs.rs-langchainrust-blue)](https://docs.rs/langchainrust)
[![CI](https://github.com/atliliw/langchainrust/actions/workflows/ci.yml/badge.svg)](https://github.com/atliliw/langchainrust/actions/workflows/ci.yml)

**Production-grade Rust agents with crash-safe tool execution.**

A 25-crate pure-Rust workspace with one public facade: agents, tools, RAG / BM25 / hybrid
retrieval, LangGraph, MCP, A2A, guardrails, and evaluation. The mental model is
familiar if you have used LangChain; the difference is what happens when a tool
call is interrupted.

[Quick start](#quick-start) · [Upgrade from 0.37 to 0.38](book/src/migration/v0.37-to-v0.38.md) · [Crash safety](#crash-safe-tool-execution) · [Docs](https://atliliw.github.io/langchainrust/) · [Examples](https://atliliw.github.io/langchainrust/examples.html) · [中文使用指南](docs/USAGE.md)

---

## First agent from the 0.38.0 checkout

Run `cargo run -p langchainrust --example first_agent` from the repository root. The [offline example](crates/lc/examples/first_agent.rs) executes Calculator and prints a scripted, typed answer of `42`. No model key is needed. ScriptedChat consumes one reply per model call, including retries. Configured tools still run.

For Rust 1.85, use Cargo resolver 3 at the workspace root when generating a new lockfile. For an independent project, follow the [local dependency setup](docs/USAGE_EN.md#try-0380-without-a-model-key). Use `AgentBuilder::tool_mode(ToolCallingMode::Json)` with an unbound text model for JSON tool calls. Use `AgentApplication::json` to validate the final answer. Session and correction configuration now compose in either order. See the [preview database upgrade note](docs/USAGE_EN.md#managed-038) before reopening existing workers.

## Managed execution (0.38.0 release candidate)

For the 0.38.0 checkout, use a path dependency on `crates/lc` with `managed-agent` enabled. The stable 0.37 quick start below uses the older executor API. The [managed example](docs/USAGE_EN.md#managed-038) shows how to read typed answers with `managed_output` or `postgres_output`. Enable `managed-postgres-tls` for PostgreSQL with rustls. Build revision-bound commands with `view.command` or `view.answer`.

Start with AgentApplication and attach verification, session scope and managed storage as needed. The same task can run with SQLite, optional PostgreSQL or a host-provided backend. Managed steps reuse confirmed local write receipts across repairs. Private managed tasks recheck access before tool dispatch and after verification. Confirm outstanding child operations before retrying a branch. RunBudget::open_shared coordinates workers on a shared local filesystem, and PostgreSQL sessions can resume pending turn delivery. See the [composition guide](docs/USAGE_EN.md#managed-038).

For tenant memory or experience, submit managed tasks with submit_as. Dropping a stream releases pending model reads. Tools already in progress can finish. Tool call IDs must be unique within a batch, including on recovery. See the [worker and routing notes](docs/USAGE_EN.md#managed-038) for lease renewal and rate limits.

Repeated session deliveries must carry the original input and answer. Schedule edits preserve progress when timing is unchanged. Verify uncertain writes before retrying interrupted work.

### Verify recovery and goal changes locally

Run `cargo run -p langchainrust --features managed-agent,experience --example refund_recovery` to interrupt a worker after a simulated payment commits and verify the independent ledger on takeover. Try [revised_project](crates/lc/examples/revised_project.rs) for selective file reuse and [experience_review](crates/lc/examples/experience_review.rs) for the baseline, activation and revocation checks. These offline fixtures use no paid models.

Bind approved business IDs with `with_business_operation_field`. Verify unknown operations through `managed_view` and `recovery_action` before continuing. Typed and verified applications publish only accepted text. See the [upgrade notes](book/src/migration/v0.37-to-v0.38.md) for changed worker fingerprints, memory write policies and receipts.

Use a single session writer, including for plain text. Finish older local checkpoints under their original business ID and tool retry settings. Reconcile outstanding writes before resuming a revised plan.

When recovering a workload, reuse command IDs and archive payloads. Check pending usage before retrying interrupted model calls. A failed Claude Code invocation may still incur a charge.

The managed run API includes authorized inbox pages and metadata-only diagnostics. Event subscribers can request a state snapshot and resume from a retained event cursor.

Managed task implementations can await Step::wait_until_invalidated to stop consuming an old generation when its control revision or lease becomes invalid. The signal does not undo external operations already issued. The worker still checks the revision when committing a result.

Use langchainrust::managed::claude_code::ClaudeCodeTask with managed::open and a trusted Claude Code executable. A goal revision stops the old Claude process and starts a replacement generation with the latest requirements under the same framework run ID. The adapter disables CLI tools, MCP and session persistence. In a trusted workspace, use with_operation to grant named ClaudeOperation::Append or Replace edits to existing files and Command calls with a fixed executable and arguments. Claude selects names. The host runs each distinct operation once per run, including across revisions. An admitted command can finish before a revision takes effect. Unknown outcomes require reconciliation. Alternatively, ClaudeCodeTask::with_approval accepts an lc_agents::ApprovalHandler for model-selected files, text, executables and arguments. Inspect arguments.operation, workspace, run_id, tenant and revision. Modify replaces operation and requires fresh approval. Deny stops the plan. Commands inherit worker privileges. Use a trusted workspace and review exact arguments. A repeated proposal may request approval again, but the same normalized operation reuses its recorded result within the run. Each generation has a 120-second timeout and a USD 0.25 Claude Code budget. Previously generated tokens may still be billed.

Opt into bounded repairs with ClaudeCodeTask::with_correction(CorrectionLoop::new(version, max_repairs, verifier)?). The host implements managed::correction::Verifier with a repeatable check against the actual artifact. Return Verdict::Repair with a model-safe diagnostic (up to 8192 bytes), Verdict::Passed with the checked resource version and evidence reference, or Err for infrastructure failures. Run the worker until terminal status. A failed check schedules a durable continuation under the same run ID. Repairs share the operation ledger and still require approval. Revisions discard obsolete feedback without resetting the repair budget. Each check times out after 120 seconds. Each generation has its own cost limit.

The optional managed-agent feature supplies a typed Agent definition. Managed SQLite supports version binding and fixed-interval schedules. Local Docker isolation requires a trusted daemon and a preloaded immutable image.

Managed SQLite and optional PostgreSQL workers support one-shot, fixed-interval and daily IANA schedules. Enable managed-postgres for the PostgreSQL service and its authenticated router. Docker snapshots restore and merge to new, version-checked workspaces. The optional artifacts feature adds authorized immutable downloads. See [the ACP v1 example](examples/managed_acp/README.md) and [official MCP Tasks interoperability test](crates/lc-runtime/tests/official_sdk/README.md).

Managed completion evidence and waiting timelines survive restarts. Goal revisions release obsolete timers while preserving manual holds. Reconcile outstanding operations and receipts before resuming dependent work.

[Migration and execution limits](docs/USAGE_EN.md#managed-038) · [中文指南](docs/USAGE.md#managed-038)

Stop legacy workers and back up the database before upgrading. Managed queues
are isolated in schema 2. A managed MCP database pins the authorized dispatch
configuration. Unbound preview MCP tasks require manual verification. Custom
transports need an explicit profile. A2A evidence must be revalidated for old
checkpoints. Honor branch allocations and send paid calls through the ledger.
Cancellation permits recording verified outcomes without restarting execution.

The managed queue rotates tenants and bounds early callbacks per source.
Bind answers to the original question generation and revision. Managed tasks
can validate recovery context and completion evidence. Inspect committed wakes
with `RunService::wait_timeline`. Adaptive execution blocks conflicting writes
until uncertain outcomes are reconciled.

Use tenant-scoped callback IDs and refresh the control view after answering a
question. Unconfirmed writes require independent verification before completion.
Run `python scripts/check-managed-consumer.py` with a separate CARGO_TARGET_DIR
for a local archive smoke test.

Start with the [minimal host](examples/managed_start) or run
`bash scripts/test-managed.sh` for targeted offline scenarios.

Try the [offline release observer](crates/lc-runtime/examples/release_watch.rs) with
`cargo run -p lc-runtime --features managed --example release_watch`. It uses a dedicated
SQLite database and three processes to demonstrate waiting, a revised instruction,
a lost delivery receipt and a verified recovery. It does not publish anything.

See the [migration guide](docs/USAGE_EN.md#managed-038) for the control API, strict
MCP wire format, optional A2A and skill adapters, adaptive budgets, experience checks
and the [order review example](examples/order_review). The host must still enforce
permissions and reconcile external effects. Local SQLite support assumes a single host.

## Quick start

```toml
# Cargo.toml
[dependencies]
langchainrust = "0.37"
tokio = { version = "1", features = ["full"] }
```

```rust
use langchainrust::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let executor = AgentBuilder::new()
        .llm(OpenAIChat::new(OpenAIConfig::from_env_result()?))
        .system("You are a concise assistant. Use tools when needed.")
        .tool(Calculator::new())
        .max_iterations(5)
        .build_executor()?;

    let answer = executor.invoke("What is 25 * 37?".to_string()).await?;
    println!("{answer}");
    Ok(())
}
```

```bash
export OPENAI_API_KEY=sk-...
cargo run
```

That is a real function-calling agent: one tool, a hard iteration cap, and the
framework's normal retry/timeout behavior. No proc macro is required for this
path, and it runs on the application's own Tokio runtime.

---

## Crash-safe tool execution

A tool call is not atomic. The model decides to charge a card, the process
dies, and the next run has no idea whether the charge reached the provider.
Retrying can charge twice; not retrying can lose the order. Prompt engineering
cannot fix this.

0.34.0 introduced an opt-in reliable path for tools with external side effects:

```rust
use std::sync::Arc;
use langchainrust::agents::reliable::FileToolOperationStore;
use langchainrust::agents::{AgentExecutor, FileRunCheckpointer};
use langchainrust::{
    BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability,
};

let operations = FileToolOperationStore::new("./tool-operations")?;
std::fs::create_dir_all("./workspace")?;
let executor = AgentExecutor::new(agent, tools)
    .with_run_checkpointer(Arc::new(FileRunCheckpointer::new("./runs")?), "order-42")
    .with_workspace_directory("./workspace")?
    .with_operation_store(Arc::new(operations));
```

In 0.36, an executor with a run checkpointer and registered tools must bind an
existing managed workspace before `invoke`, `resume`, or `stream`. This is a
breaking runtime requirement even when checkpoint branching is not enabled;
see the [0.35 → 0.36 migration guide](book/src/migration/v0.35-to-v0.36.md).

For a single machine, `FileToolOperationStore` is enough. When several local
processes share the same journal, enable `sqlite-operation-store` and use
`SqliteToolOperationStore`; it keeps the same lease/CAS semantics. Neither
backend makes an external service exactly-once on its own.

A tool declares its contract and, when possible, implements a recovery query
(`self.provider` below is your own client, shown for illustration):

```rust
impl BaseTool for ChargeCard {
    fn reliability(&self) -> ToolReliability {
        ToolReliability::Recoverable
    }

    async fn run_with_operation(
        &self,
        ctx: &ToolOperationContext,
        input: String,
    ) -> Result<String, ToolError> {
        // The provider sees the same operation id on every attempt.
        self.provider.charge(&ctx.operation_id, input).await
    }

    async fn recover_operation(
        &self,
        ctx: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        match self.provider.lookup(&ctx.operation_id).await? {
            Some(receipt) => Ok(RecoveryResult::Succeeded(receipt)),
            None => Ok(RecoveryResult::ConfirmedNotExecuted),
        }
    }
}
```

What the executor guarantees:

- The operation id is derived from `run_id`, tool name, and tool-call id, so it
  survives message reordering, context compaction, and process restarts.
- State is persisted as `Prepared → InFlight → Succeeded / Failed / Unknown`
  before and after the side effect.
- `invoke` and `stream` share the same run checkpoint. A restarted stream
  reconciles operation records by `run_id` instead of asking the model to plan
  the same call again.
- An unconfirmed outcome stays `Unknown` or moves to `NeedsReview`; it is not
  retried automatically. An operator can resolve it with `resolve_operation`.
- If the store or checkpoint cannot be written, the call fails **before** the
  side effect. Ordinary tools keep their previous behavior.

The framework cannot make an arbitrary external service exactly-once. The
service must implement idempotency or a lookup contract. See the
[0.35.0 upgrade and operations guide](book/src/migration/v0.34-to-v0.35.md) for
the full state machine, streaming semantics, claim leases, and migration notes.

---

## Durable runs

0.35.0 makes the whole run a durable object, not only the tool call. Attach a
`RunJournal` and every planning decision, tool event, applied step, approval
and child run is recorded under one stable `run_id`:

```rust
use std::sync::Arc;
use langchainrust::{AgentExecutor, DurablePolicy, FileRunJournal};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let executor = AgentExecutor::new(agent, tools)
    .with_durable_journal(journal.clone())
    .with_durable_run_id("order-42")
    .with_durable_policy(DurablePolicy::default());
```

`RunHandle` can rebuild, branch and compare runs without calling a model or a
tool:

```rust
let run = langchainrust::RunHandle::new(journal.clone(), "order-42");
let replayed = run.replay().await?;   // rebuild from events
let forked = run.fork(8).await?;      // branch at step 8
let diff = run.diff(&other).await?;   // first divergence
```

Policies are caller-selected: which event categories to record
(`RecordPolicy`), what to do on an unknown outcome (`UnknownPolicy`), payload
redaction (`Redactor`), and truncation/pruning (`RetentionPolicy`). The
write-before-side-effect order and the "never guess an unknown" default remain
fixed guarantees. Multi-agent runs are trees: `SubagentTool` and
`RunContext::with_durable_parent` record child runs and their results;
Supervisor, FanOutFanIn, GroupChat, Swarm, PlanExecute, ReWOO, TreeOfThoughts,
LATS and SelfDiscover are wired to the same model.

For local multi-process durability, enable `sqlite-operation-store` and use
`SqliteRunJournal` + `SqliteRunScheduler`. `lc-runtime` can mount
`POST/GET /v1/runs` with a background worker (`RunService` + `RunRunner`), and
`JournaledCheckpointer` records LangGraph checkpoint saves/deletes in the run
journal.

Multi-host backends are intentionally not bundled. Implement `RunJournal`,
`RunScheduler` and `ToolOperationStore` against the shared store you already
run; the framework ships only memory, file and single-machine SQLite
implementations, so the default build stays free of database dependencies.

---

## Evaluation, feedback & experience (0.36.0)

0.36 closes the loop between a durable run and the next one. Every capability
is opt-in:

- **Run → evaluation** (`durable-eval`): `annotate_run` projects a journal into
  evaluation input with field-level completeness. An applied step must match
  exactly one recorded tool start, otherwise the run is incomplete. Strict
  projection returns `NotEvaluable` for unknown data instead of scoring it.
- **Feedback** (`feedback`): idempotent records attached to a run or a specific
  event. Allow/Deny/Modify approval decisions are recorded and can be imported
  as feedback; event references are validated against the journal.
- **Experience** (`experience`): `Candidate → Validated → Active →
  Invalidated/Revoked` with evidence, CAS revisions, exact scope, usage
  tracking per run/case, JSONL import/export and a schema version.
  Host-authorized runtime injection is wired into the `AgentExecutor` planning
  boundary (`AgentExperiencePlanner`): it is prepared without recording usage,
  the budget hooks inspect the final input, and usage moves from `Prepared` to
  `Started` when the framework attempts to start the model request. `Started`
  is an attempted start, not proof of remote receipt; the write/call boundary
  is documented. A revocation stops the next round. Automatic feedback
  candidate extraction (targeting the same run), a
  pluggable retrieval index with lexical and embedding implementations
  (`rebuild_scoped` keeps external embeddings inside the authorized scope), and
  explicitly authorized cross-scope sharing with persisted revocation markers
  (import checks every inherited share source under the same lock as
  revocation; markers are recipient-scoped and read-side applied after a crash)
  are included.
- **Experiment** (`experiment`): offline no/validated/incorrect comparison with
  per-case deltas, negative-transfer reporting and a markdown report. Execution
  errors are incomparable, not regressions. A runner re-reads validated
  records before every run and repetition, so a revoked experience becomes an
  execution error instead of a stale prompt injection. Business verifiers,
  repeated runs, recorded configuration and elapsed time are supported, and the
  report states whether environment isolation is caller- or framework-managed.
- **Regression** (`regression`): freeze a run into a saved case with assertions
  and a workspace snapshot; rerun across processes and report
  Passed / Failed / NotExecutable, with a report of failed assertions or
  missing material. Case ids are never overwritten, file-backed stores flush
  records before acknowledging a write, and `run_report` adds timing/config.
  `compare_failure_variants` compares baseline and variant policies from the
  same case/snapshot; `compare_failure_variants_from_checkpoint` continues each
  variant from the saved steps and tool state. Reports recompute comparability
  from actual outcomes, treat model/network/configuration failures as
  not-executable (never a rescue), and mark single-factor claims unknown unless
  both configurations were verified.
- **Branches** (`branch`): capture checkpoint state plus a managed workspace and
  continue in an isolated directory with a new run id. Stateful tools can
  capture/restore external state alongside the workspace; branch state records
  its parent run and source checkpoint.
- **Run control**: `RunControl` pauses at a planning boundary (checkpointed),
  `continue_run()` resumes, and a shared constraint set accepts live updates.
- **Roles & subagents**: `RoleConfig` resolves a role through a host
  `RoleModelFactory`, builds the executor around that model, and merges the
  role's token/cost/deadline limits into the executor budget, keeping the
  stricter value so a role cannot loosen a host limit. `request_max_tokens`
  carries the provider-side request cap, and the run deadline also bounds a
  single model call. Subagents support
  deadlines, cancellation during execution, and workspace isolation that
  rejects equal/nested parent-child paths and concurrent reuse across tool
  instances.
- **CLI/UI**: `lc experience | feedback | report | ui`; the UI can list
  experience, runs and comparison reports (read-only for runs/reports).
- **Automatic snapshots**: `with_auto_environment_capture` captures the managed
  workspace at committed, tool-idle step boundaries on the invoke and stream
  paths and records the snapshot id in the journal (requires a journal, a
  checkpointer and a workspace). A failed copy is recorded as an
  `environment_snapshot_failed` event and does not abort the committed run.
- **Price catalog** (`catalog-pricing`): exact OpenAI/Anthropic rates before
  the substring table, fixing family collisions such as `gpt-4.1-mini`.

```rust
let annotated = langchainrust::annotate_run(journal, "order-42").await?;
if annotated.completeness.complete {
    let trajectory = annotated.project_strict(Vec::new(), None)?;
}
```

Checkpointed executors with registered tools must declare a managed workspace
(`with_workspace_directory`); enable `with_strict_workspace` to require every
tool to be rebound to it. Full walkthrough:
[Feedback, Experience & Regression](book/src/experience-loop.md); migration:
[0.35 → 0.36](book/src/migration/v0.35-to-v0.36.md).

---

## Long-running tasks, verification & interaction (0.37.0)

0.37 lets a long-running agent be safely taken over after an interruption and
deliver a verifiable result. The modules are additive and opt-in unless noted:

- **Progress, control & handoff (F01)**: `lc-runtime` rebuilds progress from
  the journal + scheduler (`RunService::progress`,
  `progress_with_recovery`), supports `pause` / `resume` / `cancel`, and builds
  versioned `HandoffRecord`s (`FileHandoffStore`, `submit_handoff`). A
  cooperative pause persists a `pause_requested` intent before returning, so a
  restarted worker honors it instead of continuing. HTTP:
  `GET /v1/runs/{id}/progress|handoff`, `POST /v1/runs/{id}/pause|resume|cancel`.
- **Input, reports & trace (F05/F06/F13)**: `POST /v1/runs/{id}/input`,
  `GET|POST /v1/runs/{id}/report` (evidence reports, memory or file store) and
  `GET /v1/runs/{id}/trace|trace.txt|trace.html` (redacted, read-only timeline;
  HTML has no scripts or credentials) and `POST /v1/runs/{id}/actions`, which
  dispatches answers, approvals and operation resolutions to configured stores.
  `TraceActionLog` rejects stale pages, duplicate submissions and unauthorized
  callers; UI and text channels return the same result and version. Trace
  versions are the next journal sequence, trace views load configured
  approval/operation/evidence stores, and action request ids are recorded in the
  journal so retries remain idempotent after a process restart. HTTP trace
  actions serialize per run and re-validate the fresh trace version inside the
  lock; when `with_trace_owner(owner)` is set, callers must present the owner
  identity via the header named by `with_trusted_actor_header` (a host proxy
  header; the default ignores client-supplied `x-run-actor`). The keyless
  example also demonstrates the target-change path: an old-version report
  becomes `Unverifiable` for the new version and the old approval is rejected
  until re-checked and re-approved. File-backed approval, operation and
  MCP-task stores use OS advisory locks for cross-process CAS. Multi-tenant mode
  (`with_multi_tenant`, `with_principal`, trusted identity headers, `_as`
  APIs, `migrate_run_owner`) persists run ownership and enforces it on every
  run/trace/report/input/control/event route; single-tenant ownerless runs stay
  compatible. The default `MemoryClaimStore` protects a single service instance.
  For trace actions and inputs across processes, share the journal and configure
  `with_claim_store` with the same `FileClaimStore` directory on every instance.
  Use `with_shared_claims_required(true)` to reject a process-local store.
  External side effects still need remote idempotency or verification.
- **Answer retries**: read `open_question.request_id` from `GET /v1/runs/{id}/progress`.
  For example, send `{"request_id":"q-1","value":"scope B"}` to
  `POST /v1/runs/{id}/input` for question `q-1`. Keep the ID and value on retry.
  Progress generates `question-seq-<event sequence>` for unnumbered questions.
  Only the first unnumbered question in a run accepts an omitted ID.
  MCP returns `McpTaskError::InProgress` for an active claim and
  `McpTaskError::Conflict` for a digest mismatch or a legacy answered record
  without a digest. Add `input_digests: Default::default()` to `McpTaskBinding`
  literals. Older bindings load with an empty map.
- **MCP Tasks (F02)**: `McpTaskCoordinator` persists task bindings bound to
  tenant/service/run/step, optional `remote_task_id` and in-flight input/cancel
  claims; input is claimed atomically in the store before the remote
  `tasks/update`, lost responses are reconciled by `tasks/get` before resend,
  and `HttpMcpTaskClient` is a production JSON-RPC/HTTP adapter for the
  2026-07-28 Tasks extension (legacy result shapes stay compatible).
  `lc-mcp` validates `tasks/update` params, maps authenticated claims to
  `lc_core::Principal`, and enforces tenant/owner isolation in task handlers.
- **Remote operations (F03)**: persist intent with a stable operation id
  before sending; recover by handle or business id; resend only when the
  remote declares idempotency; persist `InFlight` before recovery resends and
  persist cancellation intent before calling the remote service; keep unknown
  outcomes as `Unknown` / `NeedsReview`; ownership fencing is checked in the
  store CAS (`replace_if_owner`), so a stale executor's late write is rejected;
  terminal resolutions cannot be overwritten, and cancellation is idempotent.
  Tenant-aware reads (`get_for_tenant`, `for_run_in_tenant`) are available.
- **Dynamic approvals & credentials (F04)**: approvals bind tenant, subject,
  action, parameter digest, resource/policy versions and expiry; optional
  `run_id` associates an approval with a trace, consumed replays re-check the
  full binding and version, and file-backed approval/operation/task CAS stores
  take a cross-process lock around create/replace; execution policy intersects
  parent/child permissions; credentials are opaque references
  resolved on demand and never persisted or serialized. Hosts explicitly enable
  execution-time governance by attaching `GovernedExecutorConfig` /
  `RuntimeToolGovernor` to an `AgentExecutor`; `ApprovalHandler` still collects
  decisions, while policy and dynamic approvals are checked before actual tool
  dispatch on invoke, stream, recovery and child agents. Governance is
  **fail-closed**: an unclassified tool is denied unless the host declares an
  explicit `ToolGovernanceRule` (`General`/`FileSystem`/`Network`/`Script`/
  `SelfModify`) or opts into `with_allow_unclassified(true)`; `FileSystem`
  rules recursively inspect nested/aliased path fields and deny when no path is
  found; `server_executed` provider tools require explicit
  `with_allow_server_executed(true)` (local governance cannot undo provider-side
  effects, so disable provider builtins when governance is enabled); a configured
  `PrincipalResolver` returning `None` is fail-closed (it never falls back to a
  static principal). `CredentialResolver` resolves provider secrets at HTTP
  send time for OpenAI chat/Responses/Assistant, Anthropic, OpenAI-compatible, DeepSeek,
  Mistral, Moonshot, Qwen, Zhipu, Azure, Gemini and Cohere; other providers
  reject configuration or remain explicitly unsupported. Secrets never enter
  prompts, tool arguments or persisted records.
- **Upgrading from 0.36**. Add `context: None` to `RunRequest` literals or use
  `RunRequest::new(run_id, input)`. For A2A, replace tuple construction and
  `.0` access with `Principal::from_owner(owner)` and `.as_str()`. Add
  `.with_tenant_id(tenant)` for tenant identity. Exhaustive `SkillError`
  matches must handle `PermissionDenied` and `ResourcePath`.
- **A2A**. Update struct literals for `A2ATask.tenant_id` and `StoredTask.subscription_id`. Include `subscription_id` when constructing `TaskPushNotification::StatusUpdate` or `ArtifactUpdate`. Use `..` in patterns that ignore the subscription.
- **MCP**. Handle `TaskState::InputRequired` and inspect `TaskStatus.input_requests`. Update `SkillDescriptor`, `McpSkill` and `SkillBody` literals with `digest`, `permissions` and `resources`. The body also needs `description`.
- **Provider configuration**. Prefer constructors over struct literals. Check `credential_resolver`, `OpenAIConfig.fast_mode` and Anthropic token and cache settings. Code using `catch_unwind` must account for `ResponsesConfig` no longer implementing `UnwindSafe` or `RefUnwindSafe`.
- **0.37 migration notes**: `ClaimStore::complete/release` now take a claim
  token and add `renew/prune_completed`; `McpTaskCoordinator::{refresh,
  submit_input, cancel, get}` take a `service` parameter;
  `EvidenceReportStore::{save_scoped,load_scoped}` fall back to the legacy
  unscoped `save/load` only for the legacy empty scope; any non-empty scope
  returns `Unsupported` unless the custom store implements scoped methods, and
  `RemoteOperationStore::replace_if_owner` defaults to `Unsupported` (custom
  stores must implement it instead of silently losing fence checks).
  `FileEvidenceReportStore` scoped files use a `{scope, report}` envelope and a
  `SHA-256(scope)` file-name component; legacy raw report JSON remains readable,
  and the temporary scoped format from `f5a11d4` was never released,
  so no migration is required;
  `TaskProvider` keeps the legacy `get_task/cancel_task/update_task_input`
  signatures and adds context-aware `*_with_context` defaults, so 0.36
  providers keep compiling; a request carrying an authenticated
  principal/tenant requires the provider to declare `supports_tenant_context()`
  (and override the context variants), otherwise the server returns an explicit
  error instead of silently using the legacy path — legacy single-tenant calls
  without a principal keep working. Public provider configs gained optional
  `credential_resolver`/explicit-limit fields; use `..Default::default()` or
  builder methods when constructing them as struct literals.
- **Evidence reports (F05)**: execution, tool and business checks are reported
  separately (`ExecutionState`, `CheckStatus`, `EvidenceConclusion`); tool
  errors, old versions, verifier exceptions and missing required checks are
  never summarized as verified. Serialized and HTTP reports are reclassified
  from their evidence, `Unknown`/`Running` execution stays unverifiable, and an
  optional failed check does not override a verified required check.
- **A2A v1 (F07)**: `A2AProgressView` maps A2A task status to the shared
  `lc_core::AgentProgressPhase` while preserving the raw `TASK_STATE_*` wire
  status; local runs (`TaskProgress::to_common_view`) and MCP tasks
  (`TaskStatus::progress_view`) use the same shared progress row. v1.0.1
  discovery, delegation, resubscribe and cross-tenant checks are covered by
  `cargo test -p lc-a2a --features axum --test v1_conformance`; completed tasks
  persist artifacts for `tasks/get`/resubscribe, and authenticated identities
  map to `lc_core::Principal` with tenant/owner isolation and admin owner
  migration. A2A v1 `params.message` nested `messageId`/`taskId`/`contextId`
  fields are honored as fallbacks for idempotent retries, task continuation and
  context routing. The official
  `a2a-rs` SDK interop test was run with the 1.100.0 toolchain:
  `cargo +1.100.0-x86_64-pc-windows-gnu test -p lc-a2a --features official-sdk --test official_sdk_interop`.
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
- **Skills (F08)**: local `SKILL.md` SHA-256 bundle manifests (SKILL.md plus
  auxiliary files), strict permission parsing, execution approval that re-reads
  and verifies the bundle on disk/resources, and path/symlink confinement.
  Remote Skills over MCP is implemented for draft `sep-2640-2026-07-28-beta`:
  `skills/list`, `skills/get`, controlled `resources/read`, source/version/
  digest/permissions recording, legacy text-only compatibility, and script
  execution only through an environment with isolation capabilities. Remote
  Skills live behind the opt-in `lc-tools` feature `remote-skills` (forwarded by
  the facade `mcp` feature); the default build does not pull the `lc-mcp`
  dependency stack. MCP `resources/list`/`resources/read` also receive the
  authenticated principal/tenant context so multi-tenant resource providers can
  enforce the same isolation as `skills/list|get`.
- **Replaceable execution environments (F09)**:
  `lc_tools::execution_env::{ExecutionEnvironment, LocalExecutionEnvironment,
  RemoteExecutionEnvironment, EnvironmentManager}` with session records stored
  outside the environment, idempotent release with pending-cleanup tracking,
  manifest/tool-state checks on reconnect/rebuild, and migration blockers.
  Local handles must resolve under the environment root, command timeouts kill
  the child process, local requirements are checked at prepare, and SHA-256
  manifests record symlink targets without following them. The local backend is a plain subprocess and does not claim OS sandbox
  capabilities.
- **Layered memory & consolidation (F10)**:
  `lc_memory::{LayeredMemory, RunRecord, MemoryNote, KnowledgeEntry}` keeps
  run records, notes, cited knowledge entries and budgeted injection separate;
  offline `consolidate` is idempotent, marks conflicts; revoking a source
  immediately blocks cached/injected content until re-verified; audit log and
  exact scope isolation prevent cross-tenant recall.
- **Reliability evaluation & model adaptation (F11)**:
  `lc_evaluation::aggregate_reliability` reports `pass@k` and `pass^k` over
  complete groups (missing/infra groups listed separately, end-to-end ratio
  alongside), and `ReliabilityRunner` executes `(task, group) × k` independent
  trials with a fresh isolated workspace per attempt for two or more configurations, recording
  per-trial trace reference, configuration fingerprint, resource limits,
  in-trial retries and infrastructure failures in `report.trials`.
  The facade exports `langchainrust::AuthPrincipal` for `lc_core::Principal`
  (the existing `langchainrust::Principal` is the legacy A2A type).
  `lc_providers::select_role_model` resolves per-role options, errors on
  unsupported required options, records optional fallbacks and the billing
  basis. OpenAI Chat maps opt-in Fast mode to `service_tier=fast` on supported
  models. Full `OpenAIConfig` struct literals must include `fast_mode: false`
  to retain the default behavior. Other providers use the configured fallback
  or return an error for required Fast mode.
  `select_role_model_with_registry` supports model-level capability
  overrides; `apply_to_openai_config` / `apply_to_anthropic_config` validate the
  provider and apply only accepted options. `EvaluationSplit` /
  `SplitReliabilityRunner` keep exploration and regression sets separate
  (`run_with_partial` preserves the completed exploration report when the
  regression split fails, returning `SplitReliabilityError`), model
  judges can be wired via `ReliabilityModelJudge`, and `calibrate_judge` /
  `calibrate_judge_from_file` produce human-calibration reports. Fast mode and
  reasoning/effort are mapped only where an explicit request contract exists.
  OpenAI prompt caching requires `RolePolicy::with_prompt_cache_key` to be
  reported as applied (otherwise an explicit fallback/error); Anthropic tracks
  `max_tokens_host_limit`/`max_tokens_explicit` (direct 500 retained, default
  4096 raisable, explicit direct 4096 via `with_max_tokens(4096)`).

- **Collaboration template (F12, feature `collaboration`)**: optional
  planner/executor/evaluator loop with versioned file handoffs
  (`FileHandoffStore`, atomic concurrent version publication), host-tightened
  plans, deterministic SHA-256 artifact digests, independent artifact
  evaluation, rework/budget stops, and `compare_with_single` with the same
  effective constraints for quality/time/cost. Runnable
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

# Protocol-level MCP Apps (stdio JSON-RPC host/server): trace UI, input, approval
cargo run -p lc-runtime --example mcp_apps_host

# True two-process recovery (process A exits while waiting for input, B takes over)
cargo run -p lc-runtime --example long_task_dual_process

# Collaboration template: accepted run, forged-success rejection, single vs
# three-role comparison, budget/tool-policy stops
cargo run -p langchainrust --features collaboration --example collaboration_template
```

Optional real-model demo (separate metrics; skipped cleanly without a provider):

```bash
# Set OPENAI_API_KEY or ANTHROPIC_API_KEY; framework-enforced budgets:
# LC_DEMO_MAX_CALLS, LC_DEMO_MAX_TOKENS, LC_DEMO_REQUEST_MAX_TOKENS,
# LC_DEMO_TIMEOUT_MS, plus optional price estimate variables
# LC_DEMO_INPUT_PRICE_PER_M / LC_DEMO_OUTPUT_PRICE_PER_M. Calls count attempted
# calls; missing provider token usage fails the token-budget check explicitly.
cargo run -p lc-runtime --example long_task_real_model
```

Real-model demos are optional and separate: provide your own provider client
and budget, and treat the provider's billing basis as authoritative. Mock
example metrics must not be compared with real-model runs.

---

## Agent-task evaluation

Final-answer accuracy is not enough for an agent. 0.34.0 introduced
`AgentTask` / `AgentTaskRunner` for evaluating the trajectory itself: expected
tool calls and arguments, expected sources, result assertions, and per-`case_id`
reports. `lc-testkit` provides `ScriptedAgent` (handcrafted events),
`ReplayAgent` (recorded answers, offline), and `ExecutorAgent` + `ToolRecorder`
(real tool events on the invoke path).

Reports are comparable only when dataset version, environment, and task
acceptance identity match; unknown token/cost values stay unknown instead of
being reported as zero.

---

## What is in the box

| Area | Highlights |
|---|---|
| **Agents** | Function calling, ReAct, Plan-Execute, DeepResearch, Supervisor, GroupChat, subagents, handoffs, reflexion / ToT / LATS / ReWOO, parallel tool calls, approval gate, budget gate, context compaction |
| **Reliability** | Stable operation ids, memory/file operation stores, claim leases + heartbeat, invoke/stream checkpoints, unknown-result handling, operator resolution, crash-recovery integration test |
| **Retrieval** | BM25 with Chinese/English tokenization, hybrid retrieval (RRF / weighted), MMR, neural and local ColBERT reranking, GraphRAG, RAPTOR, contextual retrieval, late chunking, 15+ vector-store backends |
| **Protocols** | MCP (stdio, Streamable HTTP, stateless HTTP, OAuth 2.1), A2A v1.0.1 (SSE/WebSocket, push, replay), OpenAI-compatible server and runtime |
| **Quality** | Input/output guardrails, PII redaction, SSRF-guarded tools with DNS/IP pinning, trace → golden dataset → regression gate |
| **Learning loop** | Run → evaluation projection, human feedback, validated experience, offline comparison, regression cases, checkpoint branches, exact price catalog |
| **Providers** | 20+ chat providers behind one trait, including OpenAI, Anthropic, Gemini, DeepSeek, Qwen, Ollama, Bedrock, and any OpenAI-compatible `base_url` |

Full feature map: [English](docs/features_en.html) · [中文](docs/features.html).

---

## Documentation

| Document | What it covers |
|---|---|
| [Docs site](https://atliliw.github.io/langchainrust/) | Searchable mdBook: quick start, agents, RAG, MCP, A2A, runtime, security, evaluation |
| [Usage guide](docs/USAGE_EN.md) | Detailed English usage for every component |
| [中文使用指南](docs/USAGE.md) | Detailed Chinese usage for every component |
| [API reference](https://docs.rs/langchainrust) | Rust API documentation |
| [0.38.0 upgrade guide](book/src/migration/v0.37-to-v0.38.md) | Manual and managed queues, MCP authorization, branch budgets and rollback |
| [0.36.0 upgrade guide](book/src/migration/v0.35-to-v0.36.md) | Evaluation/feedback/experience loop, checkpoint workspace requirement |
| [0.35.0 upgrade guide](book/src/migration/v0.34-to-v0.35.md) | SQLite operation store, A2A v1 interop, recovery verification |
| [Examples catalog](book/src/examples.md) | All 77 runnable examples by capability |

---

## Examples

`crates/lc/examples/` contains 77 runnable programs. A few useful entry points:

```bash
# A complete function-calling agent
cargo run -p langchainrust --example quickstart_agent

# Offline, no API key: BM25 retrieval
cargo run -p langchainrust --example rag_bm25_search

# Offline, no API key: a LangGraph state machine
cargo run -p langchainrust --example langgraph_basic_graph
```

Examples that need a model read their key from the environment:

```bash
export OPENAI_API_KEY=sk-...
cargo run -p langchainrust --example agent_function_calling
```

The [examples catalog](book/src/examples.md) marks which examples are fully
offline.

---

## Workspace

25 crates, one public facade. `langchainrust` re-exports the main API so an
application normally depends on one crate; the `lc-*` crates remain usable
directly when you want a smaller dependency surface.

| Layer | Crates |
|---|---|
| Core | `lc-core`, `lc-schema`, `lc-shared`, `lc-prompts`, `lc-callbacks` |
| Models & tools | `lc-providers`, `lc-embeddings`, `lc-tools`, `lc-tools-derive` |
| Agents & graphs | `lc-agents`, `lc-langgraph`, `lc-chains`, `lc-memory`, `lc-sessions` |
| Retrieval | `lc-rag`, `lc-vector-stores` |
| Protocols & runtime | `lc-mcp`, `lc-a2a`, `lc-runtime` |
| Quality & testing | `lc-guardrails`, `lc-evaluation`, `lc-observability`, `lc-testkit` |
| Entry points | `langchainrust` (facade), `langchainrust-cli` |

---

## Who it is for

- Rust services that call **real tools with side effects** and need recovery,
  auditability, and a clear unknown-result path.
- Teams that want agents, RAG, MCP/A2A, and evaluation behind **one dependency**
  instead of assembling five ecosystems.
- People who prefer explicit errors, hard budgets, and typed safety over silent
  fallbacks.

It is probably **not** for you if you want the Python ecosystem, a hosted agent
platform, or the smallest possible binary — the default build pulls the graph
engine, `reqwest`, and a full-featured `tokio`.

---

## Installation notes

The default feature set enables `graph` (LangGraph + `ApprovalGate`). Agents,
RAG, sessions, evaluation, tools, providers, embeddings, vector stores, memory,
and chains are always available. Extended surfaces are opt-in:

```toml
# Production server with guardrails and OTLP export
langchainrust = { version = "0.37", features = ["openai-server", "guardrails", "otlp"] }
```

Rust **1.85+** works for the default feature set. Features that pull `ort`,
Candle, or `llm-token-visualizer` require Rust 1.88+. See the
[installation guide](book/src/installation.md) for the full feature table.

---

## Production notes

- **Unknown is not success.** Reliable operations that cannot be confirmed stay
  blocked instead of being retried. Resolve them explicitly.
- **Persist what you need to recover.** Memory stores do not survive a process
  restart; use the file-backed stores for real recovery.
- **Do not rely on silent keyword embedding fallbacks.** Enable
  `local-embeddings` or use an API provider for semantic retrieval.
- **Cost gates need real prices.** Unknown models bill `$0`; register prices if
  a USD budget must actually constrain spending.
- **Checkpoint writes are optimistic.** Concurrent stale writes return a
  conflict error instead of silently overwriting.

More hard-won guidance is in the [usage guide](docs/USAGE_EN.md).

---

## Contributing

Issues and pull requests are welcome. If you are trying the framework for the
first time, the offline BM25, LangGraph, memory, and loader examples are the
fastest way in.

## License

MIT or Apache-2.0, at your option.
