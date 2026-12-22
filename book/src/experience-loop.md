# Feedback, Experience & Regression

0.36.0 closes the loop between a durable run, human correction, validated
experience, and a fresh evaluation. Every capability is **opt-in**; the 0.35
execution path is unchanged when the features are off.

| Feature | What it enables |
|---|---|
| `durable-eval` | Read a run journal as annotated evaluation input |
| `feedback` | Persist human feedback and approval decisions |
| `experience` | Candidate → Validated → Active experience memory |
| `experiment` | Offline no/validated/incorrect-experience comparison |
| `regression` | Save a case from a run and re-run it across processes |
| `branch` | Restore a checkpoint into an isolated workspace branch |

Enable only what an application uses. `full` includes all of them, but the
default build keeps the previous behavior.

## Run → evaluation

```rust
use std::sync::Arc;
use langchainrust::{annotate_run, FileRunJournal};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let run = annotate_run(journal, "order-42").await?;
if run.completeness.complete {
    let trajectory = run.project_strict(expected, reference_answer)?;
}
```

The projection never calls a model or a tool. Missing call ids, duplicate ids,
redaction markers, pruning, paused runs and unknown outcomes are reported in
`completeness.issues`. Retention truncation is a `TruncatedPayload { seq }`
issue on the affected event, distinct from a correlation ambiguity. An applied
step must match exactly one recorded tool start; a `StepApplied` without a call
id, or with an id that has no unique start, is also a correlation ambiguity and
makes the run incomplete. Strict projection refuses to score an incomplete run
instead of treating missing data as success. Expectations and reference answers come from the dataset, never
from the recorded answer.

## Human feedback

```rust
use std::sync::Arc;
use langchainrust::{
    FeedbackKind, FeedbackRecord, FeedbackService, FeedbackTarget,
    FileFeedbackStore, MemoryFeedbackStore,
};

let service = FeedbackService::new(Arc::new(FileFeedbackStore::new("./feedback")?));
service.record(FeedbackRecord::new(
    "feedback-1",
    FeedbackTarget::Run { run_id: "order-42".into() },
    FeedbackKind::Comment,
    serde_json::json!({"text": "must support Rust 1.85"}),
    "user-1",
)).await?;
```

`put_if_absent` is idempotent per feedback id: identical content returns the
existing record, different content is a conflict. Feedback is stored separately
from the journal, so it can be attached after the run finishes. It never
automatically becomes a global rule or an active experience.

Event-targeted feedback is validated before it is stored:

```rust
let service = FeedbackService::new(Arc::new(FileFeedbackStore::new("./feedback")?))
    .with_journal(journal);
// A seq that was never recorded (or was pruned) is rejected:
let error = service.record(FeedbackRecord::new(
    "feedback-2",
    FeedbackTarget::Event { run_id: "order-42".into(), seq: 99 },
    FeedbackKind::Comment,
    serde_json::json!({"text": "this step was wrong"}),
    "user-1",
)).await;
assert!(error.is_err());
```

Without a journal, `record` refuses event targets (`JournalRequired`) instead
of guessing; run-level feedback still works. If retention prunes the referenced
event later, the record is kept and `is_dangling(&record)` reports that the
reference no longer resolves.

Approval decisions are recorded in the journal as `ApprovalDecided` with the
full `Allow` / `Deny { reason }` / `Modify { arguments, note }`. A live `Modify`
is re-asked with the rewritten arguments, so the handler approves the final
call; more than two consecutive rewrites are refused. A decision replayed from
a checkpoint is applied as recorded without a second approval. Older
`approved`-only events map to Accept/Reject with `legacy: true`; reasons and
modified arguments remain unknown.

## Controlled experience

```rust
use std::sync::Arc;
use langchainrust::{
    EvidenceRef, ExperienceDraft, ExperienceScope, ExperienceState,
    MemoryExperienceStore, SourceRef,
};

let store = MemoryExperienceStore::new();
let draft = ExperienceDraft {
    content: "This project must build on Rust 1.85".into(),
    scope: ExperienceScope { project: Some("checkout".into()), ..Default::default() },
    sources: vec![SourceRef::Feedback { feedback_id: "feedback-1".into() }],
};
let mut record = store.create_candidate(draft).await?;
store.attach_evidence(record.id.as_str(), record.version,
    EvidenceRef { reference: "ci:msrv".into(), note: None },
    record.revision).await?;
record = store.validate(&record.id, record.version, record.revision).await?;
record = store.activate(&record.id, record.version, record.revision).await?;
```

Rules:

- only `Active` records are returned by `query_active`;
- scope matching is exact (tenant/user/project/task); missing context never
  widens it;
- evidence is required before validation; one success does not automatically
  validate;
- content changes create a new version in `Candidate` state;
- every transition uses CAS on `revision`;
- invalidation/revocation is logical and persists across restart;
- records carry `EXPERIENCE_SCHEMA_VERSION`; missing versions load as 1 and
  future versions are rejected;
- `record_usage` tracks which run or case used a version, and
  `export_experience_jsonl` / `import_experience_jsonl` move records without
  overwriting or reviving them;
- experience content is untrusted data, not a system instruction or permission
  grant.

At runtime, `ExperienceRuntime` receives the exact host-authorized scope, re-reads
active records immediately before injection, records run/case usage, and reports
or fails (strict audit) when usage cannot be recorded. A revocation race is
detected by `verify`; a prompt already sent to a model is not retroactively
changed. Attach `AgentExperiencePlanner::new(runtime)` with
`AgentExecutor::with_experience_planner(...)` to put this on the real invoke and
stream planning boundaries: every round re-selects and re-verifies, the block is
prepended to `input`, and the response cache is bypassed. Preparation records no
usage; the budget hooks inspect the final input, and usage is committed only
after they admit the request. A rejected or failed request does not strand a
token reservation. `FeedbackCandidateExtractor` only creates
candidates, which still need evidence, validation and activation.
`LexicalExperienceIndex` re-checks the store on every search;
`EmbeddingExperienceIndex` does the same after ranking with any `Embeddings`
backend, so similar meaning with different words can match. A stale index
cannot serve revoked or out-of-scope records. `rebuild` indexes Active records
only, and `rebuild_scoped` keeps external embedding calls inside the
host-authorized scope. Sharing requires a host `ShareAuthorizer`, denies by
default, exports only active records in the exact scope, and imports them as
candidates with an external origin source. Exports carry a share id;
`apply_shared_revocations` persists a marker and revokes matching imported
copies in one store-level operation; import's check-and-create runs under the
same boundary and checks every inherited `share:` source, so an A→B→C forward
is blocked if any hop was revoked. A revocation that arrives before the import
still blocks it, while files copied outside the framework cannot be recalled.

The experience file backend uses an in-process lock plus a `.experience.lock`
OS file lock, so cooperating processes on one machine share revision CAS.
Non-cooperating writers are outside the guarantee; use a database backend for
multi-machine coordination.

## Offline comparison

```rust
use langchainrust::{ExperimentCase, ExperimentRunner, ExperimentSplit, ExperimentPlan};
```

The runner executes only `Test` cases and creates a fresh agent for every
`(case, group)`. It reports pass counts, per-case improvement/regression and
negative transfer from the explicitly incorrect fixture. Unknown cost stays
unknown. A small scripted run is a demonstration, not proof of real model gain.

A factory or agent **execution error** is not a policy outcome: it is counted
per condition in `report.errors`, the case is marked `incomparable`, and it is
excluded from improved/regressed/negative-transfer counts. A baseline that
passes while the new condition times out is therefore not reported as a
regression.

`compare_variants(cases, variants)` compares arbitrary named factories — for
example one factory per checkpoint branch or compaction strategy — and reports
per-case improved/regressed changes plus unknown-cost counts. Cases with
execution errors carry `incomparable = true` and are excluded from the change
counts. `report.to_markdown()` renders the per-case matrix, token/cost totals,
errors, warnings and caveats; a runner built with `.with_usage_store(store)`
records which cases used each validated experience and re-reads it immediately
before every actual run, including every repetition. A revocation between runs
or repetitions makes the next one an execution error (`incomparable`) instead
of injecting a stale copy; the reason is in `report.warnings`. Without a store,
the report marks the records as fixed offline fixtures. Business results can be
checked with `with_verifier(case_id, verifier)`: the verifier receives the
output and its workspace, and both the text assertion and verifier must pass.
`with_repeats` requires every repetition to pass (tokens/cost/tool calls/elapsed
are summed), and `with_config` is reported verbatim. The runner does not own a
workspace; `environment_isolation` defaults to `CallerManaged` and the report
states that the factory must isolate each run. Declare
`FrameworkManaged` only when the host actually provides that guarantee.

## From-run regression cases

```rust
use std::sync::Arc;
use langchainrust::{
    EnvironmentSnapshotRef, RegressionAssertion, RegressionCase,
    RegressionRunner, StandardRegressionVerifier,
};

let case = RegressionCase::from_run(
    journal,
    "order-42",
    "msrv-case",
    vec![RegressionAssertion::Contains { text: "1.85" }],
    Some(EnvironmentSnapshotRef {
        id: "snap-1".into(),
        description: "Rust 1.85 workspace".into(),
        artifacts: vec!["repo.tar".into()],
    }),
    vec!["feedback-1".into()],
).await?;
let outcome = RegressionRunner::run(
    &case, &factory, &workspace_adapter, &ci_workspace_root,
    &StandardRegressionVerifier,
).await;
```

The recorded answer is diagnostic only. Missing input or an environment
snapshot yields `NotExecutable` with the missing material. The runner loads and
restores the snapshot into a fresh workspace, passes that workspace to the
agent, evaluates text and file assertions, then removes the workspace. Add
`Custom { key, config }` assertions and implement `RegressionVerifier` for
business checks such as build/test exit status. File storage survives restart;
the same case can be run by CI in a fresh process. A case store never
overwrites an existing id — `put` returns `DuplicateCaseId` — and file-backed
stores flush the payload (and, on Unix, the parent directory) before reporting
success. `outcome.report()` lists failed assertions or the material needed to
make the case executable. `from_run` rejects a truncated task input but keeps
truncation of unrelated payloads as `case.warnings`; a `RecoveryDataIncomplete`
marker redacts tool arguments, but a marker whose reason identifies the run
input makes `from_run` refuse the case.

## Checkpoint branches

```rust
use std::sync::Arc;
use langchainrust::{execute_checkpoint_branch, LocalWorkspaceAdapter};

let adapter = LocalWorkspaceAdapter::new("./managed")?;
// The source executor must have its checkpointer and managed workspace set.
let snapshot = source_executor.capture_environment_snapshot(
    &adapter, 7, "policy-v1", &workdir,
).await?;
let answer = execute_checkpoint_branch(
    branch_executor,
    checkpointer,
    "source-thread",
    "branch-thread",
    "order-42-branch-1",
    &adapter,
    &snapshot,
    &branch_dir,
).await?;
```

Configure `with_workspace_directory(...)` on every executor that combines a
run checkpointer with registered tools, even if the `branch` feature is not
enabled. Each checkpoint thread needs a separate existing workspace. The
binding is kept in `.lc-workspace-<hash>.owner` next to the workspace and is
not released when a run finishes; remove it only after every run has stopped
when you intentionally reuse the directory with another thread or checkpointer.
Capture at a step boundary with no in-flight tool. Branch execution validates
the supplied executor's tools, verifies that the snapshot run id and checkpoint
iteration match the source checkpoint, refuses to overwrite an existing target
checkpoint, restores to a new directory, and invokes using the target checkpoint
thread. Tools must declare `supports_branch_isolation()`. The local adapter
rejects paths outside its root and symbolic links, but it is **not** a process
sandbox. Stateful tools can implement `capture_state`/`restore_state`; their
JSON state is stored in the snapshot and restored on the branch-bound tool;
the branch executor is marked as already rebound, so strict workspace mode does
not recreate tools and drop that state. Manual capture after a strict run reads
the rebound instances that actually executed, published only after the run
coordination locks and pre-execution validation pass. A no-op resume keeps the
previous instances; after a restart, capture refuses instead of fabricating
initial state. Resuming a run with prior steps copies state into the rebound
instances and refuses if that is impossible; a preparation failure releases the
claimed approval for immediate retry. `RegressionCase::with_config` records
configuration, and `RegressionRunner::run_report` adds elapsed time, snapshot id
and config. `compare_failure_variants` runs a baseline and variants from the same
case/snapshot, classifying Rescued / Degraded / NotReproduced / StillPassing /
Incomparable. `compare_failure_variants_from_checkpoint` instead resumes each
variant through `branch_from_checkpoint`, so saved steps, planning state, the
workspace and tool state continue from the same position. It refuses a case
without assertions and a snapshot that does not match the checkpoint, and each
attempt gets a unique target thread. Reports recompute `comparable` from actual
outcomes, record an unreproduced baseline, and use `FactorStatus::{None, Single,
Multiple, Unknown}`. `Single` needs both configurations verified and exactly
one changed key; an unverified configuration cannot claim a single factor. Branch state records its `parent_run_id` and
`source_checkpoint_id`; snapshots hash files as a stream, deduplicate identical
content in an object directory and accept a `max_bytes` policy.
`RunControl` pauses at planning boundaries and `continue_run()` resumes the
checkpoint. `RoleConfig` resolves a role through a host `RoleModelFactory`,
builds that model, and merges the role's token/cost/deadline limits into the
executor budget with `min`, so a role can tighten but never loosen a host cap.
`request_max_tokens` carries the provider-side per-request cap, and the run
deadline also bounds a single model request.
Subagents accept deadlines and cancellation tokens; a cancel during execution
stops the child. Isolated workspaces reject equal or nested parent/child paths,
and the in-flight reservation is shared across all tool instances in the
process. Each snapshot records a content hash of the captured workspace; restore
recomputes it and refuses a snapshot whose files changed after capture. Manifests
without a hash are refused as well (snapshots are new in 0.36, so there is no
pre-hash format).

For ordinary runs, `with_strict_workspace()` turns the same tool contract into
an enforced one: every `invoke` / `resume` / `stream` entry rebinds the tools to
the declared workspace through `branch_instance`, and tools that do not declare
`supports_branch_isolation()` are refused before execution. It is opt-in
because it requires every tool to provide a workspace-bound instance. A
non-checkpointed executor may also declare a workspace (coordination only) so
its writes join the same cross-process lock.

To capture automatically, configure
`with_auto_environment_capture(AutoCaptureConfig::new(adapter, "policy-v1"))`.
Before planning every N completed steps (default 1) — on both the invoke and
stream paths — the executor captures after the checkpoint is committed and while
it holds the workspace lock, so no tool is in flight, and appends a
`Custom("environment_snapshot")` event with the snapshot id. It requires a
durable journal, a run checkpointer and a managed workspace, and it copies the
workspace each time, so large directories benefit from a larger interval. If
the copy fails, the executor records
`Custom("environment_snapshot_failed")` with the error and iteration and keeps
running; only a journal write failure is returned to the caller.

Applications that need the policy for every executor can set
`LC_REQUIRE_MANAGED_WORKSPACE=1` in **every process** that participates. With
the variable set, any executor with registered tools must declare a workspace,
and strict binding is implied; otherwise execution fails before the first tool
call. Processes that do not set it remain cooperative and are outside the
guarantee.

## In-run task constraints

```rust
use langchainrust::TaskConstraint;

let executor = AgentExecutor::new(agent, tools).with_compaction(compaction);
let answer = executor.invoke_with_task_constraints(
    task,
    vec![TaskConstraint::new("rust", 2, "checkout", "feedback-2",
        "must build and test on Rust 1.85")],
).await?;
```

Constraints are passed per invocation and copied into a private executor, so
reused or concurrent runs cannot see each other's constraints. Re-supply them
when resuming after a process restart. They are prepended outside compacted
history, so compaction never drops them. Duplicate keys or empty constraints
are rejected. If constraints alone exceed a `TokenBudget` compaction budget,
planning fails explicitly. Cross-run promotion goes through experience
validation.

## Runnable demo

`crates/lc/examples/agent/experience_loop.rs` runs the whole loop offline and
prints every stage:

```bash
cargo run -p langchainrust --example experience_loop \
  --features "durable-eval,feedback,experience,experiment,regression,branch"
```

It scripts one durable run, projects it into evaluation input, imports an
approval decision as feedback, rejects an event reference that does not exist,
validates and activates an experience, compares no-experience / validated /
incorrect experience (including negative transfer), saves and reopens a
regression case, branches a checkpoint into an isolated workspace, and finally
revokes the experience. No model, network, or real side effect is used.

## Real-model acceptance tests (opt-in)

The offline suite proves framework behaviour. To measure real-model behaviour —
whether experience changes the pass rate, whether the model follows a task
constraint, whether a regression case still passes, and real token usage — run
the ignored tests against an OpenAI-compatible endpoint:

```bash
LANGCHAINRUST_REAL_MODEL_API_KEY=... \
LANGCHAINRUST_REAL_MODEL_BASE_URL=https://api.deepseek.com/v1 \
LANGCHAINRUST_REAL_MODEL=deepseek-chat \
cargo test -p langchainrust \
  --features "experience,experiment,regression,branch" \
  --lib real_model -- --ignored --nocapture
```

Optional: `LANGCHAINRUST_REAL_PRICE_INPUT_PER_M` and
`LANGCHAINRUST_REAL_PRICE_OUTPUT_PER_M` (USD per million tokens) fill
`cost_usd`; without them cost stays unknown. Without an API key the tests print
a skip message and return. They report per-case results and token usage; they do
not assert a quality threshold, because small samples are not statistical
evidence.

## Safety boundaries

- Feedback and experience carry provenance, but never grant tool permission or
  approval.
- Tools still pass the existing policy, approval, reliable-operation and
  unknown-outcome paths.
- An `Unknown` side effect is never retried just because experience suggests it.
- Experiments and regression examples should use simulated tools; the framework
  does not execute real side effects on its own.
- Redaction/retention applies to feedback and projections; the caller controls
  access to the underlying stores.
- Workspace coordination covers executors that declare the same workspace. A
  non-checkpointed executor may declare it too (coordination only, no checkpoint
  thread binding); an executor that never declares it still bypasses the lock
  and is outside the snapshot guarantee. Capture verifies the workspace hash
  before copying, but it cannot detect a writer that changes a file and restores
  it during the copy.
- Ordinary execution does not rebind tools by default. Enable
  `with_strict_workspace()` to require every tool to be rebound via
  `branch_instance`; tools without `supports_branch_isolation()` are refused
  before anything executes. Without strict mode, tools must keep their writes
  inside the declared directory — the framework does not verify it.
- These modules do not provide authentication, multi-tenancy, distributed
  storage, or exactly-once effects for external services.
