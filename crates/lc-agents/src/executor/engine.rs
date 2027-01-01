// lc-agents/src/executor/engine.rs
//! `AgentExecutor` — the execution loop (plan -> act -> observe).

use super::budget::BudgetConfig;
use super::compaction::CompactionConfig;
use super::hooks::{run_after_completion_hooks, run_before_completion_hooks};
use super::semantic_memory::{SemanticMemoryHook, SEMANTIC_MEMORY_INPUT_KEY};
use super::tools::index_tools;
use super::{
    AgentError, BaseAgent, CACHE_NS, DEFAULT_MAX_CONCURRENCY, MAX_MAX_ITERATIONS,
    MIN_MAX_ITERATIONS,
};
use crate::approval::{ApprovalDecision, ApprovalHandler};
use crate::cache::ResponseCache;
use crate::governance::ToolGovernor;
use crate::hooks::{AgentHook, HookError};
use crate::metrics::AgentMetrics;
use crate::policy::ToolPolicy;
use crate::resume::{scoped_journal_key, JournalObservation, PendingApproval, ResumeStore};
use crate::types::{AgentAction, AgentOutput, AgentStep, ToolInput};
use lc_callbacks::{semconv::GEN_AI_OPERATION_NAME, CallbackManager, RunTree, RunType};
use lc_core::cost::{CostTracker, CostType};
use lc_core::identity::Principal;
use lc_core::observability::{MetricsSink, ObsEvent, RunEvent};
use lc_core::runnables::{
    RunnableConfig, RUN_META_COST_SCOPE, RUN_META_PARENT_RUN_ID, RUN_META_TRACE_ID,
};
use lc_core::tools::BaseTool;
use lc_memory::{BaseMemory, MemoryExtractor, TwoTierMemory};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Semaphore;

// Executors using the same checkpointer object or stable storage identity and
// thread share in-process coordination. Other processes require coordination.
struct CheckpointCoordination {
    boundary: Arc<tokio::sync::RwLock<()>>,
    run_locks: Arc<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,
    invalid: Arc<std::sync::atomic::AtomicBool>,
    completed: Arc<Mutex<HashSet<String>>>,
}
static CHECKPOINT_COORDINATION: std::sync::OnceLock<
    Mutex<HashMap<(String, String), CheckpointCoordination>>,
> = std::sync::OnceLock::new();

/// Application-level workspace policy. When `LC_REQUIRE_MANAGED_WORKSPACE=1`,
/// every executor with registered tools must declare a managed workspace and
/// strict tool binding is implied. The variable must be set in every process
/// that participates in the guarantee.
fn managed_workspace_required() -> bool {
    static REQUIRED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUIRED.get_or_init(|| {
        matches!(
            std::env::var("LC_REQUIRE_MANAGED_WORKSPACE").as_deref(),
            Ok("1")
        )
    })
}

fn workspace_lock_path(workspace: &std::path::Path) -> Result<PathBuf, AgentError> {
    let parent = workspace.parent().ok_or_else(|| {
        AgentError::Other(format!("workspace has no parent: {}", workspace.display()))
    })?;
    let digest = lc_shared::decision::content_hash(workspace.to_string_lossy().as_ref());
    let safe_digest: String = digest.chars().filter(char::is_ascii_hexdigit).collect();
    Ok(parent.join(format!(".lc-workspace-{safe_digest}.lock")))
}

fn bind_workspace_owner(
    lock_path: &std::path::Path,
    checkpointer_identity: &str,
    thread_id: &str,
) -> Result<(), AgentError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .map_err(|error| AgentError::Resume(format!("open workspace lock: {error}")))?;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match fs4::FileExt::try_lock(&file) {
            Ok(()) => break,
            Err(fs4::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(fs4::TryLockError::WouldBlock) => {
                return Err(AgentError::Resume(
                    "timed out binding workspace to checkpoint thread".into(),
                ));
            }
            Err(fs4::TryLockError::Error(error)) => {
                return Err(AgentError::Resume(format!(
                    "lock workspace while binding owner: {error}"
                )));
            }
        }
    }
    let owner_path = lock_path.with_extension("owner");
    let owner = format!("{checkpointer_identity}\n{thread_id}");
    match std::fs::read_to_string(&owner_path) {
        Ok(existing) if existing == owner => return Ok(()),
        Ok(_) => {
            return Err(AgentError::Resume(
                "workspace is already bound to a different checkpointer thread".to_string(),
            ));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(AgentError::Resume(format!("read workspace owner: {error}")));
        }
    }
    let mut owner_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&owner_path)
        .map_err(|error| AgentError::Resume(format!("create workspace owner: {error}")))?;
    std::io::Write::write_all(&mut owner_file, owner.as_bytes())
        .map_err(|error| AgentError::Resume(format!("write workspace owner: {error}")))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct WorkspaceBoundaryRecord {
    checkpointer_identity: String,
    thread_id: String,
    clean: bool,
    checkpoint_id: Option<String>,
    workspace_hash: Option<String>,
}

fn workspace_boundary_path(lock_path: &std::path::Path) -> PathBuf {
    lock_path.with_extension("boundary.json")
}

fn checkpointer_identity(checkpointer: &Arc<dyn super::run_checkpoint::RunCheckpointer>) -> String {
    checkpointer
        .coordination_identity()
        .unwrap_or_else(|| format!("object:{:p}", Arc::as_ptr(checkpointer) as *const ()))
}

/// Metadata key carrying the root run id of a durable run tree.
pub(crate) const DURABLE_ROOT_RUN_METADATA_KEY: &str = "lc_root_run_id";
/// Metadata key carrying the direct parent run id of a nested run.
pub(crate) const DURABLE_PARENT_RUN_METADATA_KEY: &str = "lc_parent_run_id";

/// Keeps a claimed approval's lease fresh for as long as the resumed run is in
/// flight. Aborted automatically on drop (normal return, error return, panic).
///
/// When the claim is reclaimed by another process (or can no longer be
/// renewed), the shared [`CancellationToken`] is cancelled so the resumed loop
/// stops before starting more side effects instead of running alongside the
/// new owner.
struct ClaimHeartbeat(Option<tokio::task::JoinHandle<()>>);

impl ClaimHeartbeat {
    fn start(
        store: Arc<dyn ResumeStore>,
        token: Option<String>,
        lease: lc_core::runnables::CancellationToken,
    ) -> Self {
        let (Some(interval), Some(token)) = (store.claim_renew_interval(), token) else {
            return Self(None);
        };
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                match store.renew_claim(Some(&token)).await {
                    Ok(true) => {}
                    Ok(false) => {
                        log::warn!(
                            target: "lc_agents::resume",
                            "approval claim was reclaimed by another process; cancelling the resumed run"
                        );
                        lease.cancel();
                        break;
                    }
                    Err(error) => {
                        // Fail closed: a lease we cannot renew may be reclaimed
                        // by another process, so continuing risks two executors.
                        log::warn!(
                            target: "lc_agents::resume",
                            "failed to renew the approval claim: {error}; cancelling the resumed run"
                        );
                        lease.cancel();
                        break;
                    }
                }
            }
        });
        Self(Some(handle))
    }
}

impl Drop for ClaimHeartbeat {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// A18: builds the per-round [`RunnableConfig`] handed to
/// [`BaseAgent::plan`]/[`BaseAgent::plan_stream`] for one agent run.
///
/// The config carries the effective callback manager plus reserved trace-linkage
/// metadata (parent = this run's chain root, trace = root trace id), so the
/// provider-built LLM [`RunTree`] is dispatched under the agent chain tree
/// instead of becoming a trace root. Callbacks are attached only when present;
/// the returned value is always `Some` so the P0-5 per-run cost scope
/// ([`RUN_META_COST_SCOPE`]) reaches the tracking LLM even for observers-less
/// executors — otherwise its budget gate would read `run_cost_usd(scope)` as 0
/// and silently skip (not enforce) the cost limit.
pub(super) fn build_plan_config(
    callbacks: &Option<Arc<CallbackManager>>,
    root_run: &RunTree,
) -> Option<RunnableConfig> {
    let trace_id = root_run.trace_id.unwrap_or(root_run.id);
    let mut cfg = RunnableConfig::new()
        .with_metadata(RUN_META_PARENT_RUN_ID, json!(root_run.id.to_string()))
        .with_metadata(RUN_META_TRACE_ID, json!(trace_id.to_string()))
        .with_metadata(RUN_META_COST_SCOPE, json!(root_run.id.to_string()));
    if let Some(manager) = callbacks {
        cfg = cfg.with_callbacks(manager.clone());
    }
    Some(cfg)
}

/// Tool instances used by the most recent strict-mode rebinding.
pub(crate) type ActiveToolInstances =
    Arc<std::sync::Mutex<HashMap<String, Vec<Arc<dyn BaseTool>>>>>;

/// Agent executor.
///
/// Responsible for executing the agent's decision loop: Plan -> Act -> Observe.
pub struct AgentExecutor {
    /// Agent instance.
    pub(crate) agent: Arc<dyn BaseAgent>,

    /// Available tools.
    pub(crate) tools: Vec<Arc<dyn BaseTool>>,

    /// A11: prebuilt name → tool index for O(1) lookups. Kept in sync with `tools`
    /// (built in `new`, extended in `with_memory_tool`, cloned in the merged-executor
    /// copy); `index_tools` preserves first-match-wins on name collisions.
    pub(crate) tools_by_name: HashMap<String, Arc<dyn BaseTool>>,

    /// Tool instances used by the most recent strict-mode rebinding. Capture
    /// reads these instead of the original tools so external state modified by
    /// the run is not lost.
    pub(crate) active_tool_instances: ActiveToolInstances,

    /// Max iterations.
    pub(crate) max_iterations: usize,

    /// Verbose output.
    pub(crate) verbose: bool,

    /// Memory (optional).
    pub(crate) memory: Option<Arc<tokio::sync::Mutex<dyn BaseMemory>>>,

    /// Callback manager (optional).
    pub(crate) callbacks: Option<Arc<CallbackManager>>,

    /// Agent hooks (optional).
    pub(crate) hooks: Vec<Arc<dyn AgentHook>>,
    pub(super) middleware: Vec<Arc<dyn super::AgentMiddleware>>,
    pub(crate) catalog: Option<Arc<crate::builder::ToolSnapshot>>,
    pub(crate) effect_ledger: Option<Arc<dyn super::EffectLedger>>,
    pub(crate) business_fields: Arc<std::collections::BTreeMap<String, String>>,

    /// Tool execution timeout (None = no timeout).
    pub(crate) tool_timeout: Option<Duration>,

    /// Maximum number of tools executed concurrently.
    pub(crate) max_concurrency: usize,

    /// Semaphore guarding concurrent tool execution.
    pub(crate) concurrency_sem: Arc<Semaphore>,

    /// Most recent execution metrics (P1-5). Arc-shared so merged executors
    /// created by `invoke_with_config` write back to the original executor.
    pub(crate) metrics_store: Arc<Mutex<Option<AgentMetrics>>>,

    /// LLM result cache (P2-1): `plan()` results hit on `(namespace, inputs, steps)`;
    /// deterministic prompts are reused directly, skipping the LLM round-trip.
    /// `None` = no caching.
    pub(crate) response_cache: Option<Arc<dyn ResponseCache>>,
    /// This instance's cache namespace (isolates executors sharing the same cache).
    pub(crate) cache_namespace: String,

    /// Tool permission policy (permission tiering + sandbox gate, P2-9).
    /// `None` = no checks.
    pub(crate) tool_policy: Option<ToolPolicy>,

    /// Approval gate (§4.2): async approval before each tool execution. `None` = no
    /// interception (default off).
    pub(crate) approval: Option<Arc<dyn ApprovalHandler>>,
    /// Optional tool-dispatch governance check (0.37.0 F04). `None` = disabled
    /// (legacy behavior). When set, every actual tool dispatch is authorized
    /// after hooks/approval and before execution.
    pub(crate) tool_governor: Option<Arc<dyn ToolGovernor>>,
    /// Authenticated principal forwarded to [`ToolGovernor`] requests.
    pub(crate) governance_principal: Option<Principal>,
    /// Maximum time to wait for an approval decision. `None` = wait forever
    /// (pre-existing behavior). A timeout surfaces as a hard
    /// [`AgentError::Other`] instead of parking the run indefinitely.
    pub(crate) approval_timeout: Option<Duration>,
    /// Optional cancellation token observed while waiting for approval.
    pub(crate) cancellation_token: Option<lc_core::runnables::CancellationToken>,
    /// Budget gate (§4.2): hard limits. `None` = unlimited (default off).
    pub(crate) budget: Option<BudgetConfig>,

    /// Context compaction (0.21.0 S6.1): drops the oldest intermediate steps at
    /// whole-step boundaries when the trigger fires. `None` = off (default).
    pub(crate) compaction: Option<CompactionConfig>,

    /// 0.36.0: in-run task constraints, injected outside the compacted history.
    pub(crate) task_constraints: crate::executor::TaskConstraintSet,
    /// Optional cooperative pause/continue control.
    pub(crate) run_control: Option<crate::executor::RunControl>,

    /// AGENT-02: per-step run checkpoint. When `Some` together with
    /// [`thread_id`](Self::thread_id), the loop saves `{inputs, steps,
    /// iteration, budget}` after every planning round and a re-invocation with
    /// the same thread resumes from the saved state instead of replaying.
    pub(crate) run_checkpointer: Option<Arc<dyn super::run_checkpoint::RunCheckpointer>>,
    /// Logical conversation thread key for [`run_checkpointer`](Self::run_checkpointer).
    pub(crate) thread_id: Option<String>,
    /// Threads whose last run in THIS process completed successfully. Even when
    /// both the persisted completion marker and the checkpoint clear fail, a
    /// later invocation on the same executor must not resume the stale run.
    pub(crate) completed_threads: Arc<Mutex<HashSet<String>>>,

    /// Coordinates invocations with managed workspace capture. Runs hold a
    /// shared guard; checkpoint snapshots take the exclusive guard.
    pub(crate) execution_boundary: Arc<tokio::sync::RwLock<()>>,

    /// A failed checkpoint write makes subsequent workspace captures unsafe.
    pub(crate) checkpoint_capture_invalid: Arc<std::sync::atomic::AtomicBool>,

    /// Per-thread guards shared by this executor and its clones.
    pub(crate) checkpoint_run_lock: Arc<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,

    /// Workspace protected by the cross-process run/capture lock.
    pub(crate) workspace_directory: Option<PathBuf>,
    pub(crate) workspace_lock_path: Option<PathBuf>,
    /// 0.36.0: every tool must be rebound to the workspace before execution.
    pub(crate) strict_workspace: bool,
    /// Set on the scoped clone created by strict rebinding (prevents recursion).
    pub(crate) workspace_bound: bool,
    /// Deferred owner-binding failure when the workspace was declared before the
    /// checkpointer. Reported at the next execution entry.
    pub(crate) workspace_bind_error: Option<String>,
    /// 0.36.0: automatic environment snapshots at safe step boundaries.
    pub(crate) auto_capture: Option<AutoCaptureConfig>,

    /// Maximum messages accepted by `invoke_messages` / `stream_messages`.
    pub(crate) max_chat_messages: usize,

    /// Cost of the most recent run, read from the shared tracker by run scope.
    pub(crate) last_cost_usd: Arc<std::sync::Mutex<Option<f64>>>,

    /// Cross-process resume (§4.2): checkpoint store. When `Some`, `execute_tool`
    /// persists the pending approval before awaiting approval and clears it once the
    /// decision lands; a new process can inspect it via `pending_approval()` and
    /// continue via `resume(decision)`. `None` = off (default).
    pub(crate) resume_store: Option<Arc<dyn ResumeStore>>,

    /// Reliable tool execution (0.34.0): operation state store. A tool that
    /// declares `Idempotent` or `Recoverable` requires this store; without it
    /// the executor fails closed rather than executing an unprotected side
    /// effect. `None` = off (default); ordinary tools are unaffected.
    pub(crate) operation_store: Option<Arc<dyn crate::reliable::ToolOperationStore>>,

    /// Durable runs (0.35.0): append-only event journal. When set, the executor
    /// records run lifecycle, planning decisions, tool outcomes and applied
    /// steps so the run can be resumed, replayed, forked and compared.
    /// `None` = off (default); behavior is unchanged.
    pub(crate) durable_journal: Option<Arc<dyn crate::durable::RunJournal>>,
    /// Explicit durable run id. `None` derives it from the run tree so existing
    /// callers keep their identity.
    pub(crate) durable_run_id: Option<String>,
    /// Lease fencing generation for this run (0 = unfenced/library use).
    pub(crate) durable_fence: u64,
    /// User-selectable recording/unknown/redaction/retention policy.
    pub(crate) durable_policy: crate::durable::DurablePolicy,
    /// Root run id for a nested executor (child runs).
    pub(crate) durable_root_run_id: Option<String>,
    /// Direct parent run id for a nested executor.
    pub(crate) durable_parent_run_id: Option<String>,

    /// Observability sink (v0.20.2): exports one `AgentMetrics` event per run
    /// (invoke / stream / resume). `None` = off (default). Failures are `warn` only.
    pub(crate) metrics_sink: Option<Arc<dyn MetricsSink>>,

    /// B3 (0.22.4): shared USD spend tracker. Attach the same `Arc<CostTracker>`
    /// that the tracking LLM (`TokenTrackingLLM::with_cost_tracker`) records into
    /// and the `max_cost_usd` budget gate reads cumulative spend after each LLM
    /// call. `None` = off (default); a cost limit without a tracker never trips.
    pub(crate) cost_tracker: Option<Arc<CostTracker>>,

    /// B4 (0.22.4): two-tier semantic memory hook. When present, each run recalls
    /// relevant facts into `inputs["semantic_memory"]` before planning, and after a
    /// successful answer spawns a **detached** extraction task (never blocking the
    /// answer). `None` = off (default). Distinct from conversation `memory`
    /// (history injected into the next prompt).
    pub(crate) semantic_memory: Option<SemanticMemoryHook>,

    /// 0.36.0: planning-boundary experience provider. When present, the
    /// response cache is bypassed and the provider is asked once per round,
    /// immediately before the model request.
    pub(crate) experience_planner: Option<Arc<dyn super::experience_planner::ExperiencePlanner>>,

    /// 0.22.0 C4 fix: what to do when the loop exhausts `max_iterations`
    /// without a final answer. Default **`Error`** — the previous placeholder
    /// string was indistinguishable from a real answer and downstream
    /// consumers (PlanExecute) recorded failed steps as completed.
    pub(crate) on_max_iterations: MaxIterationsPolicy,

    /// A2 Rule-of-Two (v0.22.1 §S8): when enabled, a tool whose declared risk profile
    /// arms all three properties (`count_armed() >= 3`) is **blocked before execution**
    /// and the loop gets a rejection observation. Default `false` (off, zero change) —
    /// an undeclared tool has an all-false profile and is never intercepted.
    pub(crate) rule_of_two: bool,

    /// A1 Spotlighting (v0.22.1 §S8; T7-2 default in 0.26.0): tool output observations
    /// are wrapped in `<untrusted_data>…</untrusted_data>` before entering the
    /// intermediate steps, so the model reads untrusted tool results as delimited data
    /// rather than as instructions. Indirect-injection payloads travel *through tool
    /// output*, so isolating them as data literals on the way to the model is the
    /// safe default. Default `true`; flip off with [`Self::with_tool_spotlight`] for
    /// trusted/internal-only tool sets.
    pub(crate) spotlight_tool_output: bool,
}

/// 0.22.0 C4 fix: behavior when the agent loop exhausts its iteration budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaxIterationsPolicy {
    /// Fail the run with [`AgentError::MaxIterationsReached`] (default —
    /// "failure disguised as success" is no longer possible).
    #[default]
    Error,
    /// Legacy behavior (≤ 0.21.x): return the stopped-response placeholder
    /// string. Opt in explicitly when a caller cannot handle errors.
    Placeholder,
}

/// Truncates a request history to `cap` messages, keeping the newest ones and
/// dropping any leading non-user message so the prompt starts with a user turn.
pub(crate) fn truncate_chat_messages(
    mut messages: Vec<lc_schema::Message>,
    cap: usize,
) -> Vec<lc_schema::Message> {
    if messages.len() <= cap {
        return messages;
    }

    // System instructions are part of every request and are never truncated;
    // only conversation turns count against the cap.
    let system_prefix = messages
        .iter()
        .take_while(|message| message.message_type == lc_schema::MessageType::System)
        .count();
    let mut turns = messages.split_off(system_prefix);

    // A turn starts at a Human message. Drop a leading partial turn (assistant
    // or tool output whose prompt is gone) rather than starting mid-turn.
    if let Some(first_human) = turns
        .iter()
        .position(|message| message.message_type == lc_schema::MessageType::Human)
    {
        turns.drain(0..first_human);
    } else {
        turns.clear();
    }

    // Drop the oldest complete turn until the rest fits. If a single turn is
    // itself larger than the cap, keep it whole: cutting inside a turn would
    // leave the model with an orphaned tool result or assistant message.
    let max_turns = cap.saturating_sub(system_prefix);
    while turns.len() > max_turns {
        let next_human = turns
            .iter()
            .skip(1)
            .position(|message| message.message_type == lc_schema::MessageType::Human)
            .map(|index| index + 1);
        match next_human {
            Some(start) => turns.drain(0..start),
            None => break,
        };
    }

    messages.extend(turns);
    messages
}

/// Result of one measured executor call.
pub(crate) struct MeasuredInvocation {
    /// The run's output, or the run's error after usage was already recorded.
    pub(crate) output: Result<String, AgentError>,
    /// Exact token usage of this call, when the agent reports tokens.
    pub(crate) total_tokens: Option<usize>,
    /// Exact USD cost of this call, when a `CostTracker` is attached.
    pub(crate) cost_usd: Option<f64>,
}

/// Automatic environment snapshots at safe step boundaries (0.36.0).
///
/// Configure with [`AgentExecutor::with_auto_environment_capture`]. A snapshot
/// is taken before planning when the completed step count is a multiple of
/// [`every_steps`](AutoCaptureConfig::every_steps), after the run checkpoint is
/// committed and while the run holds the workspace lock. The adapter writes the
/// manifest and the executor records a `Custom("environment_snapshot")` event.
///
/// Requires a durable journal, a run checkpointer and a managed workspace; the
/// workspace must be inside the adapter root. Capturing copies the workspace,
/// so large directories or `every_steps = 1` can be expensive.
#[derive(Clone)]
pub struct AutoCaptureConfig {
    /// Adapter root that stores the snapshots.
    pub adapter: Arc<crate::durable::LocalWorkspaceAdapter>,
    /// Policy/version label recorded in the manifest.
    pub policy_version: String,
    /// Capture before planning every N completed steps (default 1).
    pub every_steps: usize,
}

impl AutoCaptureConfig {
    /// Creates a config that captures after every completed step.
    pub fn new(
        adapter: Arc<crate::durable::LocalWorkspaceAdapter>,
        policy_version: impl Into<String>,
    ) -> Self {
        Self {
            adapter,
            policy_version: policy_version.into(),
            every_steps: 1,
        }
    }

    /// Sets the step interval; values below 1 are clamped to 1.
    pub fn every_steps(mut self, every_steps: usize) -> Self {
        self.every_steps = every_steps.max(1);
        self
    }
}

impl AgentExecutor {
    /// Creates a new AgentExecutor.
    pub fn new(agent: Arc<dyn BaseAgent>, tools: Vec<Arc<dyn BaseTool>>) -> Self {
        // A11: build the name index before `tools` is moved into the struct.
        let tools_by_name = index_tools(&tools);
        // §8.2.2: default from the agent when it declares one, else 10. Read
        // before `agent` is moved into the struct.
        let max_iterations = agent.max_iterations().unwrap_or(10);
        Self {
            agent,
            tools,
            tools_by_name,
            max_iterations,
            verbose: false,
            memory: None,
            callbacks: None,
            hooks: Vec::new(),
            middleware: Vec::new(),
            catalog: None,
            effect_ledger: None,
            business_fields: Arc::default(),
            tool_timeout: None,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            concurrency_sem: Arc::new(Semaphore::new(DEFAULT_MAX_CONCURRENCY)),
            metrics_store: Arc::new(Mutex::new(None)),
            response_cache: None,
            cache_namespace: format!("exec-{}", CACHE_NS.fetch_add(1, Ordering::SeqCst)),
            tool_policy: None,
            approval: None,
            tool_governor: None,
            governance_principal: None,
            approval_timeout: None,
            cancellation_token: None,
            budget: None,
            compaction: None,
            task_constraints: crate::executor::TaskConstraintSet::default(),
            run_control: None,
            run_checkpointer: None,
            thread_id: None,
            completed_threads: Arc::new(Mutex::new(HashSet::new())),
            execution_boundary: Arc::new(tokio::sync::RwLock::new(())),
            checkpoint_capture_invalid: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            checkpoint_run_lock: Arc::new(Mutex::new(HashMap::new())),
            workspace_directory: None,
            workspace_lock_path: None,
            strict_workspace: false,
            workspace_bound: false,
            workspace_bind_error: None,
            active_tool_instances: Arc::new(std::sync::Mutex::new(HashMap::new())),
            auto_capture: None,
            resume_store: None,
            operation_store: None,
            durable_journal: None,
            durable_run_id: None,
            durable_fence: 0,
            durable_policy: crate::durable::DurablePolicy::default(),
            durable_root_run_id: None,
            durable_parent_run_id: None,
            metrics_sink: None,
            cost_tracker: None,
            semantic_memory: None,
            experience_planner: None,
            max_chat_messages: 200,
            last_cost_usd: Arc::new(std::sync::Mutex::new(None)),
            on_max_iterations: MaxIterationsPolicy::default(),
            rule_of_two: false,
            // T7-2 (0.26.0): tool-output isolation is the default — indirect injection
            // arrives via tool output, so delimit it as data before the model reads it.
            spotlight_tool_output: true,
        }
    }

    /// Clones the executor for ownership by the detached streaming task.
    ///
    /// Shared runtime state — the tool semaphore, metrics store, completed-thread
    /// set, callbacks and stores — is cloned by `Arc`, so the clone observes the
    /// same budget/metrics state as the original. The tool index is cloned because
    /// the stream loop needs an owned lookup table; its entries are `Arc`s.
    pub(crate) fn clone_for_task(&self) -> Self {
        Self {
            agent: Arc::clone(&self.agent),
            tools: self.tools.clone(),
            tools_by_name: self.tools_by_name.clone(),
            max_iterations: self.max_iterations,
            verbose: self.verbose,
            memory: self.memory.clone(),
            callbacks: self.callbacks.clone(),
            hooks: self.hooks.clone(),
            middleware: self.middleware.clone(),
            catalog: self.catalog.clone(),
            effect_ledger: self.effect_ledger.clone(),
            business_fields: self.business_fields.clone(),
            tool_timeout: self.tool_timeout,
            max_concurrency: self.max_concurrency,
            concurrency_sem: Arc::clone(&self.concurrency_sem),
            metrics_store: Arc::clone(&self.metrics_store),
            response_cache: self.response_cache.clone(),
            cache_namespace: self.cache_namespace.clone(),
            tool_policy: self.tool_policy.clone(),
            approval: self.approval.clone(),
            tool_governor: self.tool_governor.clone(),
            governance_principal: self.governance_principal.clone(),
            approval_timeout: self.approval_timeout,
            cancellation_token: self.cancellation_token.clone(),
            budget: self.budget.clone(),
            compaction: self.compaction.clone(),
            task_constraints: crate::executor::TaskConstraintSet::new(
                self.task_constraints.snapshot(),
            )
            .unwrap_or_default(),
            run_control: self.run_control.clone(),
            run_checkpointer: self.run_checkpointer.clone(),
            thread_id: self.thread_id.clone(),
            completed_threads: Arc::clone(&self.completed_threads),
            execution_boundary: Arc::clone(&self.execution_boundary),
            checkpoint_capture_invalid: Arc::clone(&self.checkpoint_capture_invalid),
            checkpoint_run_lock: Arc::clone(&self.checkpoint_run_lock),
            workspace_directory: self.workspace_directory.clone(),
            workspace_lock_path: self.workspace_lock_path.clone(),
            strict_workspace: self.strict_workspace,
            workspace_bound: self.workspace_bound,
            workspace_bind_error: self.workspace_bind_error.clone(),
            active_tool_instances: Arc::clone(&self.active_tool_instances),
            auto_capture: self.auto_capture.clone(),
            max_chat_messages: self.max_chat_messages,
            last_cost_usd: Arc::clone(&self.last_cost_usd),
            resume_store: self.resume_store.clone(),
            operation_store: self.operation_store.clone(),
            durable_journal: self.durable_journal.clone(),
            durable_run_id: self.durable_run_id.clone(),
            durable_fence: self.durable_fence,
            durable_policy: self.durable_policy.clone(),
            durable_root_run_id: self.durable_root_run_id.clone(),
            durable_parent_run_id: self.durable_parent_run_id.clone(),
            metrics_sink: self.metrics_sink.clone(),
            cost_tracker: self.cost_tracker.clone(),
            semantic_memory: self.semantic_memory.clone(),
            experience_planner: self.experience_planner.clone(),
            on_max_iterations: self.on_max_iterations,
            rule_of_two: self.rule_of_two,
            spotlight_tool_output: self.spotlight_tool_output,
        }
    }

    /// Cost of the most recent run, when a shared `CostTracker` is attached.
    pub fn last_cost_usd(&self) -> Option<f64> {
        self.last_cost_usd.lock().ok().and_then(|guard| *guard)
    }

    /// Sets the maximum request-history messages accepted by
    /// `invoke_messages` / `stream_messages` (clamped to at least 1).
    ///
    /// Longer histories are truncated from the front, then any leading
    /// non-user messages are dropped so the prompt starts with a user turn.
    pub fn with_max_chat_messages(mut self, max_messages: usize) -> Self {
        self.max_chat_messages = max_messages.max(1);
        self
    }

    /// Sets max iterations, clamped to `[1, 100]`.
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations.clamp(MIN_MAX_ITERATIONS, MAX_MAX_ITERATIONS);
        if max_iterations > MAX_MAX_ITERATIONS {
            log::warn!(
                "max_iterations {} clamped to {}",
                max_iterations,
                MAX_MAX_ITERATIONS
            );
        }
        self
    }

    /// 0.22.0 C4 fix: chooses what happens when the loop exhausts
    /// `max_iterations` without a final answer.
    ///
    /// - `MaxIterationsPolicy::Error` (default): the run fails with
    ///   [`AgentError::MaxIterationsReached`] — the caller can distinguish
    ///   "did not converge" from a real answer, and PlanExecute treats the
    ///   step as failed instead of completed-with-garbage.
    /// - `MaxIterationsPolicy::Placeholder`: legacy ≤ 0.21.x behavior —
    ///   return the stopped-response placeholder string.
    pub fn with_on_max_iterations(mut self, policy: MaxIterationsPolicy) -> Self {
        self.on_max_iterations = policy;
        self
    }

    /// Returns the effective iteration cap (agent-declared, else executor default 10).
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// A2 Rule of Two (v0.22.1 §S8): when enabled, a tool whose declared risk profile arms
    /// all three properties (untrusted-input + sensitive-access + state-changing) is blocked
    /// before execution and the loop receives a rejection observation. Default off — an
    /// undeclared tool has an all-false profile and is never intercepted (zero behavior change).
    pub fn with_rule_of_two(mut self, on: bool) -> Self {
        self.rule_of_two = on;
        self
    }

    /// A1 tool-output spotlighting (v0.22.1 §S8; T7-2 default in 0.26.0): tool
    /// observations are wrapped in `<untrusted_data>…</untrusted_data>` before entering
    /// intermediate steps, isolating tool-delivered indirect injection as data. Default
    /// **on** since 0.26.0; pass `false` to restore verbatim pass-through (e.g. for a
    /// trusted, internal-only tool set). Provider-side-executed (`server_executed`)
    /// results are always reported verbatim and are never wrapped regardless of this flag.
    pub fn with_tool_spotlight(mut self, on: bool) -> Self {
        self.spotlight_tool_output = on;
        self
    }

    /// C1: mounts a file-memory tool (v0.22.1 §S8).
    ///
    /// Pushes the [`crate::executor::FileMemoryTool`] adapter over a fresh [`lc_memory::file_memory::FileMemoryStore`]
    /// rooted at `root` into the executor's tool set, letting the agent explicitly `view` /
    /// `create` / `write` / `append` / `delete` / `list` named memories during a run. Default
    /// off — this is explicit opt-in; the tools are only registered when this builder is used.
    /// Err is returned when the root directory cannot be set up.
    pub fn with_memory_tool(
        mut self,
        root: impl Into<PathBuf>,
    ) -> Result<Self, lc_memory::file_memory::FileMemoryError> {
        let tool: Arc<dyn BaseTool> = crate::executor::mount(root)?;
        // A11: keep the name index consistent with the pushed tool (first-wins).
        self.tools_by_name
            .entry(tool.name().to_string())
            .or_insert_with(|| tool.clone());
        self.tools.push(tool);
        Ok(self)
    }

    /// Sets the tool execution timeout.
    ///
    /// A tool that exceeds the timeout returns an error instead of hanging the
    /// whole agent loop. `None` (the default) disables the timeout.
    pub fn with_tool_timeout(mut self, timeout: Duration) -> Self {
        self.tool_timeout = Some(timeout);
        self
    }

    /// Sets the maximum number of tools executed concurrently.
    ///
    /// When a single model response carries multiple native `tool_calls`, they
    /// become one `AgentOutput::Actions` batch and every call in the batch runs
    /// **concurrently** (both `invoke` and `stream`); this semaphore caps how
    /// many execute at once. Observations are re-attached in the same order as
    /// the actions the model emitted, regardless of which tool finishes first.
    /// A tool that ran and failed (or a hallucinated, unregistered tool name)
    /// becomes an observation so its sibling results survive; framework
    /// guardrail rejections still abort the batch. Clamped to 1 through
    /// the Tokio semaphore limit, including for `usize::MAX`. The
    /// default is 8.
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        let max_concurrency = max_concurrency.clamp(1, Semaphore::MAX_PERMITS);
        self.max_concurrency = max_concurrency;
        self.concurrency_sem = Arc::new(Semaphore::new(max_concurrency));
        self
    }

    /// Enables the LLM result cache (P2-1).
    ///
    /// For deterministic prompts, `plan()` results with the same `(inputs,
    /// intermediate_steps)` are reused directly, skipping the LLM round-trip — suited to
    /// cost-sensitive / repeatedly-evaluated deterministic tasks. Tool execution results
    /// enter the cache key; tools themselves are not cached; the cache applies to the
    /// non-streaming `invoke` path.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let cache = Arc::new(MemoryCache::with_capacity(256));
    /// let executor = AgentExecutor::new(agent, tools).with_response_cache(cache);
    /// ```
    pub fn with_response_cache(mut self, cache: Arc<dyn ResponseCache>) -> Self {
        self.response_cache = Some(cache);
        self
    }

    /// Tool permission policy (permission tiering + sandbox gate, P2-9).
    ///
    /// Checked before every tool execution: tools whose risk exceeds `max_permitted`
    /// are rejected; high-risk tools that are not declared sandboxed
    /// ([`ToolPolicy::sandboxed`]) are also rejected. Unconfigured = everything allowed.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let policy = ToolPolicy::new()
    ///     .risk("code_interpreter", ToolRisk::Dangerous)
    ///     .sandboxed("code_interpreter"); // moved into a restricted environment, allowed to run
    /// let executor = AgentExecutor::new(agent, tools).with_tool_policy(policy);
    /// ```
    pub fn with_tool_policy(mut self, policy: ToolPolicy) -> Self {
        self.tool_policy = Some(policy);
        self
    }

    /// Approval gate (§4.2): async approval before each tool execution.
    ///
    /// Default `None` = no interception; existing behavior unchanged. Approval
    /// decisions (implemented by the caller via [`ApprovalHandler`]):
    /// - [`ApprovalDecision::Allow`](crate::approval::ApprovalDecision::Allow): run as-is;
    /// - [`ApprovalDecision::Deny`](crate::approval::ApprovalDecision::Deny): skip the tool,
    ///   feed the reason back as an observation, and re-plan next round;
    /// - [`ApprovalDecision::Modify`](crate::approval::ApprovalDecision::Modify): substitute the
    ///   new arguments and call the handler again for the rewritten call (at most two
    ///   consecutive rewrites) before executing.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let executor = AgentExecutor::new(agent, tools)
    ///     .with_approval(Arc::new(AllowAll));
    /// ```
    pub fn with_approval(mut self, handler: Arc<dyn ApprovalHandler>) -> Self {
        self.approval = Some(handler);
        self
    }

    /// Enables host tool-dispatch governance (0.37.0 F04).
    ///
    /// The existing [`ApprovalHandler`] still collects human decisions; the
    /// governor additionally validates the final tool name/arguments (dynamic
    /// approval, policy, resource version and credentials) immediately before
    /// execution on invoke, stream, recovery, parallel and child paths.
    /// `None` (default) keeps legacy behavior unchanged.
    pub fn with_tool_governor(mut self, governor: Arc<dyn ToolGovernor>) -> Self {
        self.tool_governor = Some(governor);
        self
    }

    /// Forks an isolated executor with one additional dispatch check. Any
    /// existing governor and configured constraints remain in force.
    pub fn guarded_for_task(
        &self,
        guard: Arc<dyn ToolGovernor>,
        constraint: Option<crate::executor::TaskConstraint>,
    ) -> Result<Self, String> {
        let mut scoped = self.clone_for_task();
        scoped.tool_governor = Some(match scoped.tool_governor.take() {
            Some(prior) => crate::governance::combine_tool_governors(prior, guard),
            None => guard,
        });
        if let Some(constraint) = constraint {
            if scoped
                .task_constraints
                .snapshot()
                .iter()
                .any(|c| c.key == constraint.key)
            {
                return Err("managed constraint key already in use".into());
            }
            scoped.task_constraints.update(constraint)?;
        }
        Ok(scoped)
    }

    /// Sets the authenticated principal forwarded to the tool governor.
    pub fn with_governance_principal(mut self, principal: Principal) -> Self {
        self.governance_principal = Some(principal);
        self
    }

    /// Bounds how long the approval gate may wait for a decision.
    ///
    /// Without this, an [`ApprovalHandler`] whose future never resolves parks
    /// the run forever (budget clocks are only checked at loop boundaries).
    /// A timeout is a hard [`AgentError::Other`]; the pending checkpoint is
    /// left in place so a later process can still `resume()`.
    pub fn with_approval_timeout(mut self, timeout: Duration) -> Self {
        self.approval_timeout = Some(timeout);
        self
    }

    /// Cancels the run (including an in-flight approval wait) when `token`
    /// fires.
    pub fn with_cancellation(mut self, token: lc_core::runnables::CancellationToken) -> Self {
        self.cancellation_token = Some(token);
        self
    }

    /// Attaches cooperative pause/continue and live constraint control.
    pub fn with_run_control(mut self, control: crate::executor::RunControl) -> Self {
        if let Some(constraints) = control.constraints.clone() {
            self.task_constraints = constraints;
        }
        self.run_control = Some(control);
        self
    }

    /// Returns the managed workspace declared on this executor, if any.
    pub fn workspace_directory(&self) -> Option<&std::path::Path> {
        self.workspace_directory.as_deref()
    }

    /// Returns the configured cancellation token, if any.
    pub fn cancellation_token(&self) -> Option<&lc_core::runnables::CancellationToken> {
        self.cancellation_token.as_ref()
    }

    /// Returns the configured budget, if any.
    pub fn budget(&self) -> Option<&super::budget::BudgetConfig> {
        self.budget.as_ref()
    }

    /// Requests a pause at the next planning boundary.
    pub fn request_pause(&self) {
        if let Some(control) = &self.run_control {
            control.request_pause();
        }
    }

    /// Clears a pause request and resumes from the persisted checkpoint.
    ///
    /// The checkpoint supplies the original inputs; a pause without a
    /// checkpointer cannot be resumed and must be treated as a terminal error.
    pub async fn continue_run(&self) -> Result<String, AgentError> {
        if let Some(control) = &self.run_control {
            control.clear_pause();
        }
        self.invoke(String::new()).await
    }

    /// Cancels the run's cancellation token, when one is configured.
    pub fn cancel(&self) -> bool {
        if let Some(token) = &self.cancellation_token {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Enables per-step run checkpointing for `thread_id`.
    ///
    /// The loop saves the completed steps, iteration and budget counters before
    /// each planning round; invoking an executor with the same `thread_id`
    /// resumes from the saved state. A successful run clears the checkpoint.
    /// Executors in this process coordinate when they share the same
    /// checkpointer `Arc` or stable storage identity and thread. File-backed
    /// executors also coordinate that thread across processes. Writers that
    /// bypass this executor require a configured shared workspace directory
    /// (see `with_workspace_directory`) or external coordination. When this
    /// executor has registered tools, configure `with_workspace_directory`
    /// before `invoke`, `resume`, or `stream`; otherwise those execution paths
    /// fail closed so tool writes cannot bypass workspace coordination.
    pub fn with_run_checkpointer(
        mut self,
        checkpointer: Arc<dyn super::run_checkpoint::RunCheckpointer>,
        thread_id: impl Into<String>,
    ) -> Self {
        let thread_id = thread_id.into();
        let identity = checkpointer_identity(&checkpointer);
        let previous_identity = self.run_checkpointer.as_ref().map(checkpointer_identity);
        // A workspace declared before the checkpointer is still unbound; only a
        // reconfiguration to a different store/thread drops the declaration.
        if self.run_checkpointer.is_some()
            && self.workspace_directory.is_some()
            && (self.thread_id.as_deref() != Some(thread_id.as_str())
                || previous_identity.as_deref() != Some(identity.as_str()))
        {
            self.workspace_directory = None;
            self.workspace_lock_path = None;
            self.workspace_bind_error = None;
        }
        let key = (identity.clone(), thread_id.clone());
        let registry = CHECKPOINT_COORDINATION.get_or_init(|| Mutex::new(HashMap::new()));
        let mut registry = registry.lock().unwrap_or_else(|error| error.into_inner());
        registry.retain(|_, entry| Arc::strong_count(&entry.boundary) > 1);
        let entry = registry
            .entry(key)
            .or_insert_with(|| CheckpointCoordination {
                boundary: Arc::new(tokio::sync::RwLock::new(())),
                run_locks: Arc::new(Mutex::new(HashMap::new())),
                invalid: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                completed: Arc::new(Mutex::new(HashSet::new())),
            });
        self.execution_boundary = Arc::clone(&entry.boundary);
        self.checkpoint_run_lock = Arc::clone(&entry.run_locks);
        self.checkpoint_capture_invalid = Arc::clone(&entry.invalid);
        self.completed_threads = Arc::clone(&entry.completed);
        self.run_checkpointer = Some(checkpointer);
        self.thread_id = Some(thread_id.clone());
        // A workspace declared before the checkpointer still needs its owner
        // binding; a binding failure is reported at the next execution entry.
        if let Some(lock_path) = self.workspace_lock_path.as_deref() {
            match bind_workspace_owner(lock_path, &identity, &thread_id) {
                Ok(()) => self.workspace_bind_error = None,
                Err(error) => self.workspace_bind_error = Some(error.to_string()),
            }
        }
        self
    }

    /// Declares the managed workspace that this executor's tools may modify.
    ///
    /// Required before `invoke`, `resume`, or `stream` when run checkpointing
    /// is enabled and the executor has registered tools. Runs and snapshots
    /// coordinate through an OS file lock shared by independent executors and
    /// processes. When a run checkpointer is configured, the directory is bound
    /// to one checkpoint store identity and thread; a different thread must use
    /// a separate workspace. Without a checkpointer the directory may still be
    /// declared so a non-checkpointed executor can participate in the same
    /// cross-process write lock (there is no checkpoint thread to bind).
    ///
    /// Tools must keep their writes within this directory. Ordinary execution
    /// does not rebind tools; enable [`Self::with_strict_workspace`] to require
    /// every tool to be rebound to this directory before execution.
    pub fn with_workspace_directory(
        mut self,
        workspace: impl AsRef<std::path::Path>,
    ) -> Result<Self, AgentError> {
        let canonical = workspace
            .as_ref()
            .canonicalize()
            .map_err(|error| AgentError::Other(format!("workspace path: {error}")))?;
        if !canonical.is_dir() {
            return Err(AgentError::Other(format!(
                "workspace is not a directory: {}",
                canonical.display()
            )));
        }
        let lock_path = workspace_lock_path(&canonical)?;
        match (self.run_checkpointer.as_ref(), self.thread_id.as_deref()) {
            (Some(checkpointer), Some(thread)) => {
                let identity = checkpointer_identity(checkpointer);
                bind_workspace_owner(&lock_path, &identity, thread)?;
            }
            (Some(_), None) => {
                return Err(AgentError::Resume(
                    "configure with_run_checkpointer with a thread id before with_workspace_directory"
                        .to_string(),
                ));
            }
            // Coordination-only: no checkpoint thread exists to bind. The fs4
            // lock below still coordinates this executor's writes with captures.
            (None, _) => {}
        }
        self.workspace_lock_path = Some(lock_path);
        self.workspace_directory = Some(canonical);
        self.workspace_bind_error = None;
        Ok(self)
    }

    /// Requires every tool to be rebound to the configured workspace.
    ///
    /// With strict workspace mode each `invoke` / `resume` / `stream` entry
    /// creates a private executor whose tools are produced by
    /// [`BaseTool::branch_instance`](lc_core::tools::BaseTool::branch_instance).
    /// Tools that do not declare `supports_branch_isolation()` are refused
    /// before anything executes. This turns "tools write only inside the managed
    /// workspace" from a caller convention into an enforced contract for this
    /// executor. Requires `with_workspace_directory`; enable it after, or before,
    /// declaring the workspace. Setting `LC_REQUIRE_MANAGED_WORKSPACE=1` in the
    /// process implies this mode for every executor with registered tools.
    pub fn with_strict_workspace(mut self) -> Self {
        self.strict_workspace = true;
        self
    }

    /// Captures a managed-workspace snapshot automatically at step boundaries.
    ///
    /// Requires `with_durable_journal`, `with_run_checkpointer` and
    /// `with_workspace_directory`. The snapshot is taken before planning when
    /// the completed step count matches [`AutoCaptureConfig::every_steps`],
    /// after the checkpoint is committed and while the run holds the workspace
    /// lock, so no tool is in flight. A `Custom("environment_snapshot")` event
    /// records the snapshot id for later lookup.
    pub fn with_auto_environment_capture(mut self, config: AutoCaptureConfig) -> Self {
        self.auto_capture = Some(config);
        self
    }

    /// Budget gate (§4.2): hard limits, effective on both the `invoke` and `stream`
    /// paths.
    ///
    /// - `invoke`: any limit hit returns [`AgentError::BudgetExceeded`] and stops
    ///   immediately;
    /// - `stream`: any limit hit sends `Err(AgentError::BudgetExceeded)` on the channel
    ///   and stops.
    ///
    /// The caller can catch this error to distinguish a "budget stop" from "the model did
    /// not converge". Default `None` = unlimited.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let budget = BudgetConfig {
    ///     max_tool_calls: Some(3),
    ///     max_tokens: Some(10_000),
    ///     max_duration: Some(Duration::from_secs(60)),
    ///     max_iterations: Some(5),
    ///     max_cost_usd: Some(1.0),
    /// };
    /// let executor = AgentExecutor::new(agent, tools).with_budget(budget);
    /// ```
    pub fn with_budget(mut self, budget: BudgetConfig) -> Self {
        self.budget = Some(budget);
        self
    }

    /// B3 (0.22.4): attaches a shared `CostTracker` used by the
    /// `max_cost_usd` budget gate.
    ///
    /// Pass the **same `Arc`** that records the agent's LLM calls — typically
    /// via `TokenTrackingLLM::with_cost_tracker` (or the equivalent tracked
    /// model wrapper). After every planning call the executor reads
    /// [`CostTracker::total_cost_usd`] and hard-stops with
    /// [`AgentError::BudgetExceeded`] /
    /// [`super::budget::BudgetExceeded::Cost`] once the configured spend is
    /// reached. Attaching a tracker without a `max_cost_usd` limit only
    /// measures; setting a limit without a tracker never trips.
    pub fn with_cost_tracker(mut self, tracker: Arc<CostTracker>) -> Self {
        self.cost_tracker = Some(tracker);
        self
    }

    /// Records caller-priced **tool-invocation** spend into the executor's shared
    /// cost tracker under `scope`, so it joins the LLM spend the `max_cost_usd`
    /// budget gate reads for that run (成本门纳入工具成本). No-op when the
    /// executor carries no cost tracker; a failure is never propagated
    /// (measurement must not break the agent flow).
    ///
    /// The caller prices the call (`cost_usd` is taken as-given, no pricing-table
    /// lookup) and supplies the run's scope label — typically `root_run.id` from
    /// the enclosing `invoke`/`resume` — so the record lands in the same bucket
    /// `run_cost_usd`/`budget_cost_gate` read.
    pub async fn record_tool_cost(
        &self,
        scope: &str,
        provider: Option<&str>,
        model: &str,
        cost_usd: f64,
    ) {
        if let Some(tracker) = &self.cost_tracker {
            tracker
                .record_cost_scoped(None, Some(scope), CostType::Tool, provider, model, cost_usd)
                .await;
        }
    }

    /// Records caller-priced **embedding** spend into the executor's shared cost
    /// tracker under `scope` (成本门纳入嵌入成本). Same semantics as
    /// [`Self::record_tool_cost`], bucketed as `CostType::Embedding` so layered
    /// aggregation (`run_cost_usd_by_type`) can separate it from LLM/tool spend.
    pub async fn record_embedding_cost(
        &self,
        scope: &str,
        provider: Option<&str>,
        model: &str,
        cost_usd: f64,
    ) {
        if let Some(tracker) = &self.cost_tracker {
            tracker
                .record_cost_scoped(
                    None,
                    Some(scope),
                    CostType::Embedding,
                    provider,
                    model,
                    cost_usd,
                )
                .await;
        }
    }

    /// Context compaction (0.21.0 S6.1): drop the oldest intermediate steps
    /// (whole steps — action + observation stay paired) when the trigger fires.
    ///
    /// Checked before every `plan()` round in both the invoke and stream paths.
    /// Off by default (`None` = unlimited history, zero behavior change).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let config = CompactionConfig::new(
    ///     CompactionTrigger::TurnCount(20),
    ///     CompactionStrategy::SlidingWindow { keep_recent_turns: 8 },
    /// );
    /// let executor = AgentExecutor::new(agent, tools).with_compaction(config);
    /// ```
    pub fn with_compaction(mut self, compaction: CompactionConfig) -> Self {
        self.compaction = Some(compaction);
        self
    }

    /// Executes one invocation with constraints scoped to this run only.
    ///
    /// The list is copied into a private executor clone, so concurrent calls
    /// cannot observe each other's constraints. Supply the same constraints
    /// again when resuming a checkpoint after restart.
    pub async fn invoke_with_task_constraints(
        &self,
        input: String,
        constraints: Vec<crate::executor::TaskConstraint>,
    ) -> Result<String, AgentError> {
        let set =
            crate::executor::TaskConstraintSet::new(constraints).map_err(AgentError::Other)?;
        self.invoke_with_constraint_set(input, set).await
    }

    /// Invokes with a run-scoped, versioned constraint registry. Keep a clone
    /// and call `update` to apply requirements before the next planning round.
    pub async fn invoke_with_constraint_set(
        &self,
        input: String,
        constraints: crate::executor::TaskConstraintSet,
    ) -> Result<String, AgentError> {
        let mut scoped = self.clone_for_task();
        scoped.task_constraints = constraints;
        scoped.invoke_inner(input, None, None).await?.output
    }

    /// Captures the latest persisted checkpoint and managed workspace at an
    /// executor boundary. Active invokes and streams sharing this executor
    /// finish before the directory is copied, and new runs wait until capture
    /// completes. Requires `with_run_checkpointer` to be configured.
    /// A failed checkpoint write invalidates capture for executors sharing the
    /// same checkpoint coordination identity and thread. Configure
    /// `with_workspace_directory` on every executor that can write this
    /// directory; writers that bypass the executor still need external coordination.
    pub async fn capture_environment_snapshot(
        &self,
        adapter: &crate::durable::LocalWorkspaceAdapter,
        seq: u64,
        policy_version: &str,
        workdir: &std::path::Path,
    ) -> Result<crate::durable::EnvironmentSnapshot, AgentError> {
        let _boundary = Arc::clone(&self.execution_boundary).write_owned().await;
        let _file_lock = self.lock_checkpoint_process().await?;
        let canonical_workdir = workdir.canonicalize().map_err(|error| {
            AgentError::Other(format!("workspace path {}: {error}", workdir.display()))
        })?;
        if self.workspace_directory.as_deref() != Some(canonical_workdir.as_path()) {
            return Err(AgentError::Resume(
                "snapshot workspace must match with_workspace_directory".to_string(),
            ));
        }
        let _workspace_lock = self.lock_workspace_process().await?;
        if self
            .checkpoint_capture_invalid
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(AgentError::Resume(
                "environment capture refused after a checkpoint write failure".to_string(),
            ));
        }
        let checkpointer = self.run_checkpointer.as_ref().ok_or_else(|| {
            AgentError::Resume("environment capture requires a run checkpointer".to_string())
        })?;
        let thread = self.thread_id.as_deref().ok_or_else(|| {
            AgentError::Resume("environment capture requires a checkpoint thread id".to_string())
        })?;
        if self
            .completed_threads
            .lock()
            .map_err(|_| {
                AgentError::Resume("cannot verify completed checkpoint state".to_string())
            })?
            .contains(thread)
        {
            return Err(AgentError::Resume(
                "cannot capture a completed run checkpoint".to_string(),
            ));
        }
        let checkpoint = checkpointer
            .load(thread)
            .await
            .map_err(|error| AgentError::Resume(error.to_string()))?
            .ok_or_else(|| AgentError::Resume("no run checkpoint to capture".to_string()))?;
        let boundary: WorkspaceBoundaryRecord = serde_json::from_slice(
            &std::fs::read(workspace_boundary_path(
                self.workspace_lock_path
                    .as_deref()
                    .expect("workspace path validated above"),
            ))
            .map_err(|error| {
                AgentError::Resume(format!("workspace boundary record unavailable: {error}"))
            })?,
        )
        .map_err(|error| {
            AgentError::Resume(format!("workspace boundary record is invalid: {error}"))
        })?;
        let expected_checkpoint_id = checkpoint
            .stable_checkpoint_id()
            .map_err(|error| AgentError::Resume(error.to_string()))?;
        let expected_workspace_hash =
            crate::durable::environment::workspace_content_hash(&canonical_workdir)
                .map_err(|error| AgentError::Other(error.to_string()))?;
        if !boundary.clean
            || boundary.thread_id != thread
            || boundary.checkpointer_identity != checkpointer_identity(checkpointer)
            || boundary.checkpoint_id.as_deref() != Some(expected_checkpoint_id.as_str())
            || boundary.workspace_hash.as_deref() != Some(expected_workspace_hash.as_str())
        {
            return Err(AgentError::Resume(
                "workspace and checkpoint are not from the same committed boundary".to_string(),
            ));
        }
        if checkpoint.completed {
            return Err(AgentError::Resume(
                "cannot capture a completed run checkpoint".to_string(),
            ));
        }
        let tool_states = self.capture_tool_states(&canonical_workdir)?;
        let snapshot = adapter
            .capture_for_checkpoint(&checkpoint, seq, policy_version, workdir, tool_states)
            .map_err(|error| AgentError::Other(error.to_string()))?;
        // Detect writers that do not participate in the workspace file lock
        // but changed the tree while it was being copied. Such writers must
        // still coordinate externally; this check prevents publishing a
        // snapshot whose source tree changed during capture.
        let final_workspace_hash =
            crate::durable::environment::workspace_content_hash(&canonical_workdir)
                .map_err(|error| AgentError::Other(error.to_string()))?;
        if final_workspace_hash != expected_workspace_hash {
            return Err(AgentError::Resume(
                "workspace changed while the environment snapshot was being captured".to_string(),
            ));
        }
        Ok(snapshot)
    }

    pub(crate) fn capture_tool_states(
        &self,
        workspace: &std::path::Path,
    ) -> Result<Vec<crate::durable::ToolStateEntry>, AgentError> {
        let mut states = Vec::new();
        let tools = if self.requires_workspace_binding() {
            let key = self.thread_id.clone().unwrap_or_default();
            let rebound = self
                .active_tool_instances
                .lock()
                .ok()
                .and_then(|slot| slot.get(&key).cloned());
            rebound.ok_or_else(|| {
                AgentError::Resume(format!(
                    "no rebound tool instances recorded for checkpoint thread '{}'; refusing to capture after a restart",
                    if key.is_empty() { "<default>" } else { &key }
                ))
            })?
        } else {
            self.tools.clone()
        };
        for tool in &tools {
            if let Some(state) = tool.capture_state(workspace).map_err(|error| {
                AgentError::Other(format!("tool '{}' state capture: {error}", tool.name()))
            })? {
                states.push(crate::durable::ToolStateEntry {
                    tool: tool.name().to_string(),
                    state,
                });
            }
        }
        Ok(states)
    }

    /// Restores external tool state captured in a branch snapshot. Every
    /// recorded entry must have a matching bound tool; missing state is an
    /// error rather than a silently non-reproducible branch.
    pub fn restore_tool_states(
        &self,
        workspace: &std::path::Path,
        states: &[crate::durable::ToolStateEntry],
    ) -> Result<(), AgentError> {
        for entry in states {
            let tool = self.tools_by_name.get(&entry.tool).ok_or_else(|| {
                AgentError::Other(format!(
                    "snapshot has external state for unknown tool '{}'",
                    entry.tool
                ))
            })?;
            tool.restore_state(workspace, &entry.state)
                .map_err(|error| {
                    AgentError::Other(format!("tool '{}' state restore: {error}", entry.tool))
                })?;
        }
        Ok(())
    }

    /// Carries external tool state from the instances of an interrupted run into
    /// the newly rebound instances before continuing from a checkpoint.
    ///
    /// Returns an error when the checkpoint shows prior work but the state
    /// cannot be recovered (no previous instances, or a tool now reports
    /// external state that has no source). Continuing with reset tools would
    /// silently change the run's semantics.
    pub(crate) async fn inherit_previous_tool_state_for_resume(&self) -> Result<(), AgentError> {
        if !self.workspace_bound || !self.requires_workspace_binding() {
            return Ok(());
        }
        let (Some(checkpointer), Some(thread)) = (&self.run_checkpointer, &self.thread_id) else {
            return Ok(());
        };
        let Some(state) = checkpointer.load(thread).await.map_err(|error| {
            AgentError::Resume(format!("load checkpoint for tool state: {error}"))
        })?
        else {
            return Ok(());
        };
        // `iteration` alone is not evidence of prior tool work: a caller-supplied
        // starting checkpoint may begin at a later iteration with no steps. Only
        // applied steps or pending actions require carrying state forward.
        if state.steps.is_empty() && state.pending_actions.is_empty() {
            return Ok(());
        }
        let Some(workspace) = self.workspace_directory.as_deref() else {
            return Ok(());
        };
        let previous = self
            .active_tool_instances
            .lock()
            .ok()
            .and_then(|slot| slot.get(thread).cloned());
        for tool in &self.tools {
            match &previous {
                Some(previous_tools) => {
                    if let Some(old) = previous_tools
                        .iter()
                        .find(|candidate| candidate.name() == tool.name())
                    {
                        if let Some(state) = old.capture_state(workspace).map_err(|error| {
                            AgentError::Resume(format!(
                                "capture previous state for tool '{}': {error}",
                                tool.name()
                            ))
                        })? {
                            tool.restore_state(workspace, &state).map_err(|error| {
                                AgentError::Resume(format!(
                                    "restore state for tool '{}': {error}",
                                    tool.name()
                                ))
                            })?;
                        }
                    } else if tool
                        .capture_state(workspace)
                        .map_err(|error| {
                            AgentError::Resume(format!(
                                "inspect state for tool '{}': {error}",
                                tool.name()
                            ))
                        })?
                        .is_some()
                    {
                        return Err(AgentError::Resume(format!(
                            "cannot resume: tool '{}' has external state but the interrupted run has no instance for it",
                            tool.name()
                        )));
                    }
                }
                None => {
                    if tool
                        .capture_state(workspace)
                        .map_err(|error| {
                            AgentError::Resume(format!(
                                "inspect state for tool '{}': {error}",
                                tool.name()
                            ))
                        })?
                        .is_some()
                    {
                        return Err(AgentError::Resume(format!(
                            "cannot resume: external state for tool '{}' was only held in memory before the restart",
                            tool.name()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Publishes the rebinding that is about to run, after the run coordination
    /// locks have been acquired. A call rejected by those locks never publishes.
    pub(crate) fn publish_active_tool_instances(&self) {
        if self.workspace_bound {
            let key = self.thread_id.clone().unwrap_or_default();
            if let Ok(mut slot) = self.active_tool_instances.lock() {
                slot.insert(key, self.tools.clone());
            }
        }
    }

    fn task_constraints(&self) -> Vec<crate::executor::TaskConstraint> {
        self.task_constraints.snapshot()
    }

    /// Holds a cooperative file-store lock for the full run or capture.
    pub(crate) async fn lock_checkpoint_process(
        &self,
    ) -> Result<Option<std::fs::File>, AgentError> {
        let Some((checkpointer, thread)) = self
            .run_checkpointer
            .as_ref()
            .zip(self.thread_id.as_deref())
        else {
            return Ok(None);
        };
        let Some(path) = checkpointer.coordination_lock_path(thread) else {
            return Ok(None);
        };
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| AgentError::Resume(format!("open checkpoint coordination lock: {e}")))?;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(Some(file)),
                Err(fs4::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(5)).await
                }
                Err(fs4::TryLockError::WouldBlock) => {
                    return Err(AgentError::Resume(
                        "timed out waiting for checkpoint coordination lock".into(),
                    ))
                }
                Err(fs4::TryLockError::Error(e)) => {
                    return Err(AgentError::Resume(format!(
                        "checkpoint coordination lock: {e}"
                    )))
                }
            }
        }
    }

    /// Holds the workspace lock across all tool writes in one execution or
    /// snapshot. The sidecar path is derived from the canonical workspace, so
    /// independent executors and processes coordinate on the same directory.
    pub(crate) async fn lock_workspace_process(&self) -> Result<Option<std::fs::File>, AgentError> {
        let Some(path) = &self.workspace_lock_path else {
            return Ok(None);
        };
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|e| AgentError::Resume(format!("open workspace coordination lock: {e}")))?;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(Some(file)),
                Err(fs4::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(5)).await
                }
                Err(fs4::TryLockError::WouldBlock) => {
                    return Err(AgentError::Resume(
                        "timed out waiting for workspace coordination lock".into(),
                    ))
                }
                Err(fs4::TryLockError::Error(e)) => {
                    return Err(AgentError::Resume(format!(
                        "workspace coordination lock: {e}"
                    )))
                }
            }
        }
    }

    pub(crate) fn ensure_workspace_for_checkpointed_execution(&self) -> Result<(), AgentError> {
        if self.auto_capture.is_some()
            && (self.durable_journal.is_none()
                || self.run_checkpointer.is_none()
                || self.workspace_directory.is_none())
        {
            return Err(AgentError::Other(
                "auto environment capture requires with_durable_journal, with_run_checkpointer and with_workspace_directory"
                    .to_string(),
            ));
        }
        if let Some(error) = &self.workspace_bind_error {
            return Err(AgentError::Resume(format!(
                "workspace owner binding failed: {error}"
            )));
        }
        if self.workspace_directory.is_none() {
            if managed_workspace_required() && !self.tools.is_empty() {
                return Err(AgentError::Other(
                    "LC_REQUIRE_MANAGED_WORKSPACE=1 requires with_workspace_directory on every executor with tools"
                        .to_string(),
                ));
            }
            if self.strict_workspace {
                return Err(AgentError::Other(
                    "strict workspace mode requires with_workspace_directory".to_string(),
                ));
            }
            if self.run_checkpointer.is_some() && !self.tools.is_empty() {
                return Err(AgentError::Resume(
                    "checkpointed tools require with_workspace_directory so workspace writes can be coordinated"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Creates the scoped executor used by strict workspace mode. Every tool is
    /// rebound to the managed directory; tools without an isolation contract
    /// are refused before anything executes.
    pub(crate) fn requires_workspace_binding(&self) -> bool {
        self.strict_workspace || (managed_workspace_required() && !self.tools.is_empty())
    }

    pub(crate) fn for_strict_workspace(&self) -> Result<Self, AgentError> {
        let workspace = self.workspace_directory.as_deref().ok_or_else(|| {
            AgentError::Other(if managed_workspace_required() {
                "LC_REQUIRE_MANAGED_WORKSPACE=1 requires with_workspace_directory on every executor with tools".to_string()
            } else {
                "strict workspace mode requires with_workspace_directory".to_string()
            })
        })?;
        let mut scoped = self.for_branch_workspace(workspace)?;
        scoped.workspace_bound = true;
        Ok(scoped)
    }

    pub(crate) fn mark_workspace_dirty(&self) -> Result<(), AgentError> {
        self.write_workspace_boundary(false, None)
    }

    pub(crate) fn mark_workspace_checkpoint_clean(
        &self,
        state: &super::run_checkpoint::AgentRunState,
    ) -> Result<(), AgentError> {
        if !state.pending_actions.is_empty() {
            return self.mark_workspace_dirty();
        }
        let checkpoint_id = state
            .stable_checkpoint_id()
            .map_err(|error| AgentError::Resume(error.to_string()))?;
        self.write_workspace_boundary(true, Some(checkpoint_id))
    }

    fn write_workspace_boundary(
        &self,
        clean: bool,
        checkpoint_id: Option<String>,
    ) -> Result<(), AgentError> {
        let (Some(lock_path), Some(thread), Some(checkpointer)) = (
            self.workspace_lock_path.as_deref(),
            self.thread_id.as_deref(),
            self.run_checkpointer.as_ref(),
        ) else {
            return Ok(());
        };
        let record = WorkspaceBoundaryRecord {
            checkpointer_identity: checkpointer_identity(checkpointer),
            thread_id: thread.to_string(),
            clean,
            checkpoint_id,
            workspace_hash: if clean {
                Some(
                    crate::durable::environment::workspace_content_hash(
                        self.workspace_directory
                            .as_deref()
                            .expect("workspace configured"),
                    )
                    .map_err(|error| AgentError::Resume(error.to_string()))?,
                )
            } else {
                None
            },
        };
        let bytes =
            serde_json::to_vec(&record).map_err(|error| AgentError::Resume(error.to_string()))?;
        let path = workspace_boundary_path(lock_path);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|error| {
                AgentError::Resume(format!("open workspace boundary record: {error}"))
            })?;
        std::io::Write::write_all(&mut file, &bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| {
                AgentError::Resume(format!("write workspace boundary record: {error}"))
            })
    }

    pub(crate) fn try_checkpoint_run(
        &self,
    ) -> Result<Option<tokio::sync::OwnedMutexGuard<()>>, AgentError> {
        let Some(thread) = self
            .thread_id
            .as_ref()
            .filter(|_| self.run_checkpointer.is_some())
        else {
            return Ok(None);
        };
        let lock = {
            let mut locks = self
                .checkpoint_run_lock
                .lock()
                .map_err(|_| AgentError::Resume("checkpoint run lock unavailable".to_string()))?;
            Arc::clone(
                locks
                    .entry(thread.clone())
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            )
        };
        lock.try_lock_owned().map(Some).map_err(|_| {
            AgentError::Resume(
                "another checkpointed run is already active on this executor".to_string(),
            )
        })
    }

    /// Refuses tools that have not declared checkpoint-branch isolation.
    pub fn validate_branch_tools(&self) -> Result<(), AgentError> {
        let mut unsupported: Vec<&str> = self
            .tools_by_name
            .values()
            .filter(|tool| !tool.supports_branch_isolation())
            .map(|tool| tool.name())
            .collect();
        unsupported.sort_unstable();
        if unsupported.is_empty() {
            Ok(())
        } else {
            Err(AgentError::Other(format!(
                "tools do not support branch isolation: {}",
                unsupported.join(", ")
            )))
        }
    }

    /// Creates a private executor whose tools are bound to `workspace`.
    /// Each tool must explicitly provide a branch instance; capability flags
    /// alone do not qualify a tool for branch execution.
    ///
    /// The returned executor also treats `workspace` as its managed directory,
    /// so checkpoint hashing, snapshot path checks and automatic capture target
    /// the branch instead of the source workspace. Owner binding is deferred to
    /// a later [`Self::with_run_checkpointer`] / [`Self::with_workspace_directory`]
    /// call, because the branch thread is usually chosen after preparation.
    pub fn for_branch_workspace(&self, workspace: &std::path::Path) -> Result<Self, AgentError> {
        self.validate_branch_tools()?;
        let canonical = workspace.canonicalize().map_err(|error| {
            AgentError::Other(format!(
                "branch workspace path {}: {error}",
                workspace.display()
            ))
        })?;
        if !canonical.is_dir() {
            return Err(AgentError::Other(format!(
                "branch workspace is not a directory: {}",
                canonical.display()
            )));
        }
        let lock_path = workspace_lock_path(&canonical)?;
        let mut branch = self.clone_for_task();
        let mut tools = Vec::with_capacity(self.tools.len());
        for tool in &self.tools {
            tools.push(tool.branch_instance(workspace).map_err(|error| {
                AgentError::Other(format!(
                    "tool '{}' failed to bind to branch workspace {}: {error}",
                    tool.name(),
                    workspace.display()
                ))
            })?);
        }
        for (original, bound) in self.tools.iter().zip(&tools) {
            if original.name() != bound.name() {
                return Err(AgentError::Resume("branch tool changed its name".into()));
            }
        }
        let by_name = super::tools::index_tools(&tools);
        if let Some(snapshot) = &mut branch.catalog {
            Arc::make_mut(snapshot).rebind(&by_name)?;
        }
        branch.tools = tools;
        branch.tools_by_name = by_name;
        branch.workspace_directory = Some(canonical);
        branch.workspace_lock_path = Some(lock_path);
        branch.workspace_bind_error = None;
        // Tools are already bound to this directory. Mark the clone as bound
        // so strict-mode entries do not rebind them and discard restored
        // external tool state.
        branch.workspace_bound = true;
        Ok(branch)
    }

    /// Prepends constraint steps to the planning context. The returned history
    /// is sent to the agent; it is not appended to the executed step list.
    pub(crate) fn steps_with_constraints(
        &self,
        steps: &[AgentStep],
    ) -> Result<Vec<AgentStep>, AgentError> {
        let constraints = self.task_constraints();
        if constraints.is_empty() {
            return Ok(steps.to_vec());
        }
        let constraint_steps: Vec<AgentStep> = constraints
            .iter()
            .map(crate::executor::TaskConstraint::as_step)
            .collect();
        if let Some(CompactionConfig {
            strategy: super::compaction::CompactionStrategy::TokenBudget { max_tokens, .. },
            ..
        }) = &self.compaction
        {
            let used: usize = constraint_steps
                .iter()
                .map(super::compaction::estimate_step_tokens)
                .sum();
            if used > *max_tokens {
                return Err(AgentError::Other(format!(
                    "task constraints need {used} tokens, above the compaction budget of {max_tokens}"
                )));
            }
        }
        let mut context = constraint_steps;
        context.extend_from_slice(steps);
        Ok(context)
    }

    /// Cross-process resume (§4.2): checkpoint store.
    ///
    /// When enabled, before each tool call enters the approval gate to await approval,
    /// the framework writes the pending tool + the context needed to resume the agent
    /// loop ([`PendingApproval`]) into the store; it is cleared once the approval
    /// decision **lands**. If the process crashes, the checkpoint stays on disk; a new
    /// process rebuilding an executor with the same configuration calls
    /// [`pending_approval`](Self::pending_approval) / [`resume`](Self::resume) to
    /// continue instead of replaying the whole conversation from scratch.
    ///
    /// Applies only to the non-streaming `invoke` path (the streaming path has no
    /// approval gate); only meaningful together with
    /// [`with_approval`](Self::with_approval). Parallel tool execution (multiple tools
    /// approved concurrently) does not participate in cross-process persistence — the
    /// in-process approval still works.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let store = Arc::new(FileResumeStore::new("/var/checkpoints/app")?);
    /// let executor = AgentExecutor::new(agent, tools)
    ///     .with_resume_store(store)
    ///     .with_approval(Arc::new(MyHandler));
    /// ```
    pub fn with_resume_store(mut self, store: Arc<dyn ResumeStore>) -> Self {
        self.resume_store = Some(store);
        self
    }

    /// Attaches the store used by tools that opt into reliable execution
    /// (0.34.0).
    ///
    /// A tool declaring [`lc_core::tools::ToolReliability::Idempotent`] or
    /// [`lc_core::tools::ToolReliability::Recoverable`] is refused when this
    /// store is absent: the executor cannot persist the operation intent before
    /// the side effect. Ordinary tools are unaffected.
    ///
    /// Reliable tools also require a durable run checkpoint + thread id
    /// ([`Self::with_run_checkpointer`]) so a restarted process can find the
    /// operation by `run_id`. Both the `invoke` and `stream` paths persist the
    /// same run checkpoints; without one, reliable tools fail closed before the
    /// side effect.
    pub fn with_operation_store(
        mut self,
        store: Arc<dyn crate::reliable::ToolOperationStore>,
    ) -> Self {
        self.operation_store = Some(store);
        self
    }

    /// Attaches an append-only run journal (0.35.0).
    ///
    /// When configured, the executor records `RunStarted`, every planning
    /// decision, tool outcome and applied step, plus the terminal
    /// `RunFinished` / `RunFailed`. The run can then be replayed, forked and
    /// compared with [`crate::durable::RunHandle`].
    ///
    /// The journal is *not* a replacement for [`Self::with_operation_store`]:
    /// tool de-duplication and side-effect recovery remain owned by the
    /// operation store. Without a journal the executor behaves exactly as in
    /// 0.34.
    pub fn with_durable_journal(mut self, journal: Arc<dyn crate::durable::RunJournal>) -> Self {
        self.durable_journal = Some(journal);
        self
    }

    /// Sets the stable id used by the durable journal.
    ///
    /// Without an explicit id the executor uses the logical run id already
    /// stamped by the checkpoint / reliable-execution path, so a run keeps one
    /// identity across recovery. Reuse an id only to resume an unfinished run;
    /// a terminal run id is rejected instead of being replayed.
    ///
    /// The library does not fence two concurrent executors that drive the same
    /// run id. Serialize them externally (for example with the runtime queue's
    /// claim lease); otherwise both may write events for the same run.
    pub fn with_durable_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.durable_run_id = Some(run_id.into());
        self
    }

    /// Sets the lease fencing generation for journal writes.
    pub fn with_durable_fence(mut self, fence: u64) -> Self {
        self.durable_fence = fence;
        self
    }

    /// Sets the lease fencing generation in place.
    pub fn set_durable_fence(&mut self, fence: u64) {
        self.durable_fence = fence;
    }

    /// Sets the durable-run policy (0.35.0).
    ///
    /// The policy selects which event categories are recorded, how unknown tool
    /// outcomes are handled, how payloads are redacted/truncated, and whether
    /// old events are pruned. The write-ahead order and "never guess an
    /// unknown outcome" default remain fixed guarantees.
    pub fn with_durable_policy(mut self, policy: crate::durable::DurablePolicy) -> Self {
        if !policy.record.steps {
            log::warn!(
                target: "lc_agents::durable",
                "RecordPolicy.steps=false disables step reuse during recovery; \
                 planned tool calls may be replayed"
            );
        }
        self.durable_policy = policy;
        self
    }

    /// Marks this executor as a nested run (0.35.0).
    ///
    /// Child executors built by an orchestrator use this so their events keep
    /// the parent's root/parent ids instead of looking like a new root run.
    pub fn with_durable_run_tree(
        mut self,
        root_run_id: impl Into<String>,
        parent_run_id: Option<String>,
    ) -> Self {
        self.durable_root_run_id = Some(root_run_id.into());
        self.durable_parent_run_id = parent_run_id;
        self
    }

    /// Returns `(run_id, root_run_id, parent_run_id)` when a journal is attached.
    pub(crate) fn durable_identity(
        &self,
        root_run: &RunTree,
    ) -> Option<(String, String, Option<String>)> {
        self.durable_journal.as_ref()?;
        let run_id = self
            .durable_run_id
            .clone()
            .or_else(|| {
                root_run
                    .metadata
                    .get(super::agent_loop::RUN_ID_METADATA_KEY)
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| root_run.id.to_string());
        let root = root_run
            .metadata
            .get(DURABLE_ROOT_RUN_METADATA_KEY)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| run_id.clone());
        let parent = root_run
            .metadata
            .get(DURABLE_PARENT_RUN_METADATA_KEY)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        Some((run_id, root, parent))
    }

    /// Returns the explicit durable run id, if configured.
    pub fn durable_run_id(&self) -> Option<&str> {
        self.durable_run_id.as_deref()
    }

    /// Returns whether a durable journal is attached.
    pub fn has_durable_journal(&self) -> bool {
        self.durable_journal.is_some()
    }

    /// Returns the store id of the attached journal, if any.
    pub fn durable_journal_store_id(&self) -> Option<String> {
        self.durable_journal
            .as_ref()
            .map(|journal| journal.store_id())
    }

    /// Starts the durable record for this run, if a journal is attached.
    ///
    /// Returns `true` when this call created the run (the journal was empty);
    /// `false` when it opened an existing journal for recovery.
    pub(crate) async fn durable_begin(
        &self,
        root_run: &mut RunTree,
        input: &str,
    ) -> Result<bool, AgentError> {
        let Some(journal) = &self.durable_journal else {
            return Ok(false);
        };
        if let Some(root) = &self.durable_root_run_id {
            root_run
                .metadata
                .insert(DURABLE_ROOT_RUN_METADATA_KEY.to_string(), json!(root));
        }
        if let Some(parent) = &self.durable_parent_run_id {
            root_run
                .metadata
                .insert(DURABLE_PARENT_RUN_METADATA_KEY.to_string(), json!(parent));
        }
        let (run_id, root, parent) = self
            .durable_identity(root_run)
            .expect("journal is attached");
        root_run.metadata.insert(
            DURABLE_ROOT_RUN_METADATA_KEY.to_string(),
            json!(root.clone()),
        );
        if let Some(parent) = &parent {
            root_run.metadata.insert(
                DURABLE_PARENT_RUN_METADATA_KEY.to_string(),
                json!(parent.clone()),
            );
        }
        let existing = journal
            .events(&run_id)
            .await
            .map_err(|error| AgentError::Resume(format!("durable journal read failed: {error}")))?;
        let finished = existing.iter().any(|event| {
            matches!(
                &event.event,
                crate::durable::RunEventKind::RunFinished { .. }
                    | crate::durable::RunEventKind::RunFailed { .. }
                    | crate::durable::RunEventKind::RunCancelled { .. }
            )
        });
        if finished {
            // Not `Resume`: a terminal run id is a caller error, so the run
            // must fail rather than be recorded as paused and later resumed.
            return Err(AgentError::DurableRunFinished(format!(
                "durable run '{run_id}' already finished; use a new run id to start again"
            )));
        }
        if self.durable_fence > 0
            && crate::durable::latest_claim_fence(&existing) != Some(self.durable_fence)
        {
            return Err(AgentError::DurableRunFinished(
                "lease was lost before the run started".to_string(),
            ));
        }
        let has_started = existing
            .iter()
            .any(|event| matches!(event.event, crate::durable::RunEventKind::RunStarted { .. }));
        let catalog_marker = self.tool_snapshot_id().map(|id| format!("lc-catalog:{id}"));
        if has_started {
            let stored = existing.iter().find_map(|entry| match &entry.event {
                crate::durable::RunEventKind::RunStarted {
                    agent: Some(agent), ..
                } if agent.starts_with("lc-catalog:") => Some(agent),
                _ => None,
            });
            if stored != catalog_marker.as_ref() {
                return Err(AgentError::Resume(
                    "tool catalog differs from durable run".into(),
                ));
            }
        }
        if !has_started {
            // If the record policy omits events recovery needs, this journal
            // cannot rebuild the run on its own. Mark it before the run starts
            // so a crash cannot leave an unmarked, unrecoverable journal.
            let recovery_events_disabled = !self.durable_policy.record.plans
                || !self.durable_policy.record.tool_events
                || !self.durable_policy.record.steps;
            if recovery_events_disabled {
                let draft = crate::durable::RunEventDraft::new(
                    run_id.clone(),
                    root.clone(),
                    parent.clone(),
                    crate::durable::RunEventKind::RecoveryDataIncomplete {
                        reason: "recovery-required events are disabled by RecordPolicy".to_string(),
                    },
                );
                if self.durable_fence > 0 {
                    journal
                        .append_fenced(draft, self.durable_fence)
                        .await
                        .map_err(|error| {
                            AgentError::Resume(format!("durable journal write failed: {error}"))
                        })?
                        .ok_or_else(|| {
                            AgentError::DurableRunFinished(
                                "lease was lost before the run started".to_string(),
                            )
                        })?;
                } else {
                    journal.append(draft).await.map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?;
                }
            }
            let started = crate::durable::RunEventKind::RunStarted {
                input: input.to_string(),
                agent: catalog_marker,
                fork_of: None,
            };
            let original = serde_json::to_string(&started).ok();
            let started = self.durable_policy.sanitize(started);
            let changed = original.is_some() && serde_json::to_string(&started).ok() != original;
            let draft = crate::durable::RunEventDraft::new(
                run_id.clone(),
                root.clone(),
                parent.clone(),
                started,
            );
            let appended = if self.durable_fence > 0 {
                if changed {
                    journal
                        .append_fenced_pair(
                            crate::durable::RunEventDraft::new(
                                run_id,
                                root,
                                parent,
                                crate::durable::RunEventKind::RecoveryDataIncomplete {
                                    reason: "run input redacted or truncated".to_string(),
                                },
                            ),
                            draft,
                            self.durable_fence,
                        )
                        .await
                        .map_err(|error| {
                            AgentError::Resume(format!("durable journal write failed: {error}"))
                        })?
                } else {
                    journal
                        .append_fenced(draft, self.durable_fence)
                        .await
                        .map_err(|error| {
                            AgentError::Resume(format!("durable journal write failed: {error}"))
                        })?
                }
            } else {
                if changed {
                    journal
                        .append(crate::durable::RunEventDraft::new(
                            run_id.clone(),
                            root.clone(),
                            parent.clone(),
                            crate::durable::RunEventKind::RecoveryDataIncomplete {
                                reason: "run input redacted or truncated".to_string(),
                            },
                        ))
                        .await
                        .map_err(|error| {
                            AgentError::Resume(format!("durable journal write failed: {error}"))
                        })?;
                }
                journal
                    .append_if_no_terminal(draft)
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?
            };
            appended.ok_or_else(|| {
                AgentError::DurableRunFinished(
                    "run was cancelled or finished before its start event could be written"
                        .to_string(),
                )
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Applies the record policy, sanitizes the payload, and appends.
    async fn append_durable_kind(
        &self,
        root_run: &RunTree,
        event: crate::durable::RunEventKind,
    ) -> Result<(), AgentError> {
        let Some(journal) = &self.durable_journal else {
            return Ok(());
        };
        if !self.durable_policy.should_record(&event) {
            return Ok(());
        }
        let original = serde_json::to_string(&event).ok();
        let event = self.durable_policy.sanitize(event);
        let changed = original.is_some()
            && serde_json::to_string(&event).ok() != original
            && !matches!(
                event,
                crate::durable::RunEventKind::Custom { .. }
                    | crate::durable::RunEventKind::RecoveryDataIncomplete { .. }
            );
        let (run_id, root, parent) = self
            .durable_identity(root_run)
            .expect("journal is attached");
        if self.durable_fence > 0 {
            let draft = crate::durable::RunEventDraft::new(run_id, root, parent, event);
            let appended = if changed {
                journal
                    .append_fenced_pair(
                        crate::durable::RunEventDraft::new(
                            draft.run_id.clone(),
                            draft.root_run_id.clone(),
                            draft.parent_run_id.clone(),
                            crate::durable::RunEventKind::RecoveryDataIncomplete {
                                reason: "payload redacted or truncated".to_string(),
                            },
                        ),
                        draft,
                        self.durable_fence,
                    )
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?
            } else {
                journal
                    .append_fenced(draft, self.durable_fence)
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?
            };
            appended.ok_or_else(|| {
                AgentError::DurableRunFinished(
                    "lease was lost while recording a run event".to_string(),
                )
            })?;
        } else {
            if changed {
                journal
                    .append(crate::durable::RunEventDraft::new(
                        run_id.clone(),
                        root.clone(),
                        parent.clone(),
                        crate::durable::RunEventKind::RecoveryDataIncomplete {
                            reason: "payload redacted or truncated".to_string(),
                        },
                    ))
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?;
            }
            journal
                .append(crate::durable::RunEventDraft::new(
                    run_id, root, parent, event,
                ))
                .await
                .map_err(|error| {
                    AgentError::Resume(format!("durable journal write failed: {error}"))
                })?;
        }
        Ok(())
    }

    /// Appends one durable event. A write failure aborts the run: continuing
    /// would execute work that recovery cannot find.
    pub(crate) async fn record_durable_event(
        &self,
        root_run: &RunTree,
        event: crate::durable::RunEventKind,
    ) -> Result<(), AgentError> {
        self.append_durable_kind(root_run, event).await
    }

    /// Appends a `StepApplied` event for the last recovered step, when a journal
    /// is attached. Recovery replays must be visible to a later replay/diff.
    ///
    /// Idempotent by tool-call id: a step the live run already journaled is not
    /// appended twice.
    pub(crate) async fn record_replayed_step(
        &self,
        root_run: &RunTree,
        steps: &[AgentStep],
        executed: bool,
    ) -> Result<(), AgentError> {
        let Some(journal) = &self.durable_journal else {
            return Ok(());
        };
        let Some(step) = steps.last() else {
            return Ok(());
        };
        let (run_id, _, _) = self
            .durable_identity(root_run)
            .expect("journal is attached");
        if let Some(tool_call_id) = step.action.tool_call_id.as_deref() {
            let existing = journal.events(&run_id).await.map_err(|error| {
                AgentError::Resume(format!("durable journal read failed: {error}"))
            })?;
            if existing.iter().any(|event| {
                matches!(
                    &event.event,
                    crate::durable::RunEventKind::StepApplied { action, .. }
                        if action.tool_call_id.as_deref() == Some(tool_call_id)
                )
            }) {
                return Ok(());
            }
        }
        self.append_durable_kind(
            root_run,
            crate::durable::RunEventKind::StepApplied {
                action: step.action.clone(),
                observation: step.observation.clone(),
                executed,
            },
        )
        .await
    }

    /// Appends a terminal event, logging (not propagating) a write failure:
    /// the answer or error already happened, so it must not be masked.
    pub(crate) async fn record_durable_terminal(
        &self,
        root_run: &RunTree,
        event: crate::durable::RunEventKind,
    ) {
        let terminal = crate::durable::is_terminal_kind(&event);
        let prune = matches!(
            event,
            crate::durable::RunEventKind::RunFinished { .. }
                | crate::durable::RunEventKind::RunFailed { .. }
        );
        let result = if terminal {
            self.append_durable_terminal_conditional(root_run, event)
                .await
                .map(|won| {
                    if !won {
                        log::info!(
                            target: "lc_agents::durable",
                            "run already has a terminal event; skipping duplicate"
                        );
                    }
                })
        } else {
            self.record_durable_event(root_run, event).await
        };
        match result {
            Ok(()) => {
                // Never prune on `RunPaused`: recovery may still need the steps.
                if prune {
                    if let Some(limit) = self.durable_policy.retention.max_events_per_run {
                        if let Some(journal) = &self.durable_journal {
                            let (run_id, _, _) = self
                                .durable_identity(root_run)
                                .expect("journal is attached");
                            if let Err(error) = journal.prune(&run_id, limit).await {
                                log::warn!(
                                    target: "lc_agents::durable",
                                    "failed to prune run journal: {error}"
                                );
                            }
                        }
                    }
                }
            }
            Err(error) => {
                log::warn!(target: "lc_agents::durable", "failed to record run terminal event: {error}");
            }
        }
    }

    /// Appends a terminal event only when the run has none. Returns whether
    /// this caller won the terminal transition.
    async fn append_durable_terminal_conditional(
        &self,
        root_run: &RunTree,
        event: crate::durable::RunEventKind,
    ) -> Result<bool, AgentError> {
        let Some(journal) = &self.durable_journal else {
            return Ok(true);
        };
        if !self.durable_policy.should_record(&event) {
            return Ok(true);
        }
        let original = serde_json::to_string(&event).ok();
        let event = self.durable_policy.sanitize(event);
        let changed = original.is_some() && serde_json::to_string(&event).ok() != original;
        let (run_id, root, parent) = self
            .durable_identity(root_run)
            .expect("journal is attached");
        let draft =
            crate::durable::RunEventDraft::new(run_id.clone(), root.clone(), parent.clone(), event);
        let appended = if self.durable_fence > 0 {
            if changed {
                journal
                    .append_fenced_pair(
                        crate::durable::RunEventDraft::new(
                            run_id,
                            root,
                            parent,
                            crate::durable::RunEventKind::RecoveryDataIncomplete {
                                reason: "terminal payload redacted or truncated".to_string(),
                            },
                        ),
                        draft,
                        self.durable_fence,
                    )
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?
            } else {
                journal
                    .append_fenced(draft, self.durable_fence)
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?
            }
        } else {
            if changed {
                journal
                    .append(crate::durable::RunEventDraft::new(
                        run_id.clone(),
                        root.clone(),
                        parent.clone(),
                        crate::durable::RunEventKind::RecoveryDataIncomplete {
                            reason: "terminal payload redacted or truncated".to_string(),
                        },
                    ))
                    .await
                    .map_err(|error| {
                        AgentError::Resume(format!("durable journal write failed: {error}"))
                    })?;
            }
            journal
                .append_if_no_terminal(draft)
                .await
                .map_err(|error| {
                    AgentError::Resume(format!("durable journal write failed: {error}"))
                })?
        };
        Ok(appended.is_some())
    }

    /// Tool registration validation (P2-2).
    ///
    /// The Agent declares the tool names it may call via `get_allowed_tools()`; when it
    /// declares some, every one must be present in this executor's `tools`, otherwise an
    /// error is returned listing all missing tools. When the Agent declares nothing
    /// (returns `None`, e.g. a base Agent with no tools), validation is skipped.
    ///
    /// Called before each `invoke` / `stream`: startup fail-fast, turning a mid-loop
    /// `ToolNotFound` into a one-shot, all-configuration-errors-at-once report before
    /// first execution.
    pub fn validate_tool_registration(&self) -> Result<(), AgentError> {
        let Some(allowed) = self.agent.get_allowed_tools() else {
            return Ok(());
        };
        let registered: HashSet<&str> = self.tools.iter().map(|t| t.name()).collect();
        let missing: Vec<&str> = allowed
            .into_iter()
            .filter(|name| !registered.contains(name))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(AgentError::ToolNotFound(format!(
            "tools not registered on executor: {}",
            missing.join(", ")
        )))
    }

    /// Sets verbose output.
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Whether the executor automatically persists conversation turns or
    /// extracts semantic facts before an outer application can verify them.
    pub fn has_automatic_memory_writeback(&self) -> bool {
        self.memory.is_some() || self.semantic_memory.is_some()
    }

    /// Sets memory.
    pub fn with_memory(mut self, memory: Arc<tokio::sync::Mutex<dyn BaseMemory>>) -> Self {
        self.memory = Some(memory);
        self
    }

    /// B4 (v0.22.4): mounts two-tier semantic memory.
    ///
    /// - `store` — the shared [`TwoTierMemory`] (safe to share across executors;
    ///   the `namespace` isolates this executor's facts).
    /// - `namespace` — e.g. a user/session id; recall and extraction never cross it.
    /// - `extractor` — turn-to-facts extractor, typically
    ///   [`crate::LlmMemoryExtractor`].
    ///
    /// On every run the executor recalls relevant facts and injects them into the
    /// prompt inputs under `semantic_memory`; after a successful answer it extracts
    /// durable facts in a **detached background task** and promotes hot/important
    /// facts from the short tier to the weighted-decay long tier. Off by default.
    pub fn with_semantic_memory(
        mut self,
        store: Arc<TwoTierMemory>,
        namespace: impl Into<String>,
        extractor: Arc<dyn MemoryExtractor + Send + Sync>,
    ) -> Self {
        self.semantic_memory = Some(SemanticMemoryHook::new(store, namespace, extractor));
        self
    }

    /// Attaches a planning-boundary experience provider (0.36.0).
    ///
    /// The provider is asked once per planning round, after the response cache
    /// is bypassed and immediately before the model request. Its block is
    /// prepended to `input` (and also stored under `experience`), so the
    /// built-in ReAct and function-calling agents see it without template
    /// changes. Because the provider is re-asked every round, a revocation or
    /// revision between rounds takes effect on the next request.
    pub fn with_experience_planner(
        mut self,
        planner: Arc<dyn super::experience_planner::ExperiencePlanner>,
    ) -> Self {
        self.experience_planner = Some(planner);
        self
    }

    /// Sets callback manager.
    pub fn with_callbacks(mut self, callbacks: Arc<CallbackManager>) -> Self {
        self.callbacks = Some(callbacks);
        self
    }

    /// Sets an observability sink: each run (invoke / stream / resume) exports one
    /// [`AgentMetrics`] event at the end (v0.20.2). Failures are logged, never
    /// propagated.
    pub fn with_metrics_sink(mut self, sink: Arc<dyn MetricsSink>) -> Self {
        self.metrics_sink = Some(sink);
        self
    }

    /// Adds an agent hook.
    pub fn hook(mut self, hook: impl AgentHook + 'static) -> Self {
        self.hooks.push(Arc::new(hook));
        self
    }

    /// Returns metrics from the most recent invocation, if any.
    pub fn last_metrics(&self) -> Option<AgentMetrics> {
        self.metrics_store.lock().ok().and_then(|g| g.clone())
    }

    /// Exports one run's metrics to the attached sink (v0.20.2). Called at every
    /// run tail (invoke, resume, stream). Failures are logged as `warn` and never
    /// propagate into the agent flow.
    async fn export_metrics(&self, metrics: &AgentMetrics) {
        if let Some(sink) = &self.metrics_sink {
            let evt = ObsEvent::AgentMetrics(metrics.clone());
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_agents::metrics", "agent metrics export failed: {e}");
            }
        }
    }

    /// Exports a failed run as an error event (v0.27). Carries the same run
    /// `trace_id` join key as the metrics/cost events so the failure rolls up
    /// with the run's other observability records. Fire-and-forget: failures are
    /// only `warn`ed, never propagated into the agent flow.
    async fn export_run_error(&self, run: &RunTree, error: &str) {
        if let Some(sink) = &self.metrics_sink {
            let evt = ObsEvent::RunError(RunEvent {
                trace_id: run.trace_id.map(|u| u.to_string()),
                provider: None,
                model: None,
                error: error.to_string(),
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_agents::metrics", "run error export failed: {e}");
            }
        }
    }

    /// Clears the persisted run checkpoint for this executor's thread.
    ///
    /// A checkpoint that cannot be loaded makes [`invoke`](Self::invoke) fail
    /// closed: replaying steps that already ran side-effecting tools is worse
    /// than refusing to run. This is the explicit recovery path — call it when
    /// the operator accepts restarting the thread from scratch (for example
    /// after a schema change or a corrupt checkpoint file).
    ///
    /// Returns `Ok(false)` when no checkpointer/thread is configured.
    pub async fn clear_run_checkpoint(&self) -> Result<bool, AgentError> {
        let _boundary = Arc::clone(&self.execution_boundary).read_owned().await;
        let _checkpoint_run = self.try_checkpoint_run()?;
        let _file_lock = self.lock_checkpoint_process().await?;
        match (&self.run_checkpointer, &self.thread_id) {
            (Some(checkpointer), Some(thread)) => {
                checkpointer.clear(thread).await.map_err(|error| {
                    AgentError::Resume(format!(
                        "failed to clear run checkpoint for thread '{thread}': {error}"
                    ))
                })?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Reads the currently pending approval checkpoint (cross-process resume).
    ///
    /// Returns `Ok(None)` when no [`ResumeStore`] is configured or the store is empty.
    /// After getting a [`PendingApproval`], the caller shows `tool_name` / `arguments`
    /// to an operator, collects the approval decision, then calls
    /// [`resume`](Self::resume) to continue.
    pub async fn pending_approval(&self) -> Result<Option<PendingApproval>, AgentError> {
        let Some(store) = &self.resume_store else {
            return Ok(None);
        };
        store
            .load_pending()
            .await
            .map_err(|e| AgentError::Resume(e.to_string()))
    }

    /// Resumes from a checkpoint (cross-process resume): processes the pending tool with
    /// the given decision, then continues the agent loop from the suspended iteration and
    /// returns the final answer.
    ///
    /// - No [`ResumeStore`] configured or no checkpoint → `Ok(None)` (no-op).
    /// - A checkpoint exists → first **claims** it (clears it) to prevent duplicate
    ///   approval, executes the pending tool, then continues the loop from
    ///   `iteration + 1`; budgets (tool / token / iteration) keep counting from the
    ///   checkpoint's accumulated amounts, and `max_duration` restarts its timer at the
    ///   resume moment (a cross-process monotonic clock is not portable — an honest
    ///   approximation).
    ///
    /// The resuming executor must be constructed identically to the one before the crash
    /// (same agent / tools / store directory) to resume correctly; the approval decision
    /// is injected by the caller and [`ApprovalHandler`] is not re-run.
    pub async fn resume(&self, decision: ApprovalDecision) -> Result<Option<String>, AgentError> {
        if self.requires_workspace_binding() && !self.workspace_bound {
            let scoped = self.for_strict_workspace()?;
            return Box::pin(scoped.resume(decision)).await;
        }
        let _boundary = Arc::clone(&self.execution_boundary).read_owned().await;
        let _checkpoint_run = self.try_checkpoint_run()?;
        let _file_lock = self.lock_checkpoint_process().await?;
        let _workspace_lock = self.lock_workspace_process().await?;
        self.ensure_workspace_for_checkpointed_execution()?;
        let Some(store) = &self.resume_store else {
            return Ok(None);
        };
        self.validate_budget_pricing()?;
        // Atomically claim the checkpoint. `FileResumeStore` renames it to a
        // unique `claimed.<uuid>.json` (only one resumer wins; a fresh claim
        // owned by another process yields `None`) and keeps it until the
        // decision is finalized, so a crash after the claim does not lose the
        // approval. A stale claim (older than the store's `claim_ttl`) may be
        // reclaimed by a later process. Stores without an atomic implementation
        // fall back to load-then-clear.
        let Some((mut pending, claim_token)) = store
            .claim_pending_owned()
            .await
            .map_err(|e| AgentError::Resume(e.to_string()))?
        else {
            return Ok(None);
        };
        // The claim's mtime is the cross-process lease. Without a heartbeat a
        // resumed run longer than `claim_ttl` looks abandoned and a second
        // process can reclaim and execute it again.
        //
        // The lease-loss token is cancelled by the heartbeat if another process
        // reclaims this approval, and the loop checks it between iterations.
        let lease = lc_core::runnables::CancellationToken::new();
        let _claim_heartbeat =
            ClaimHeartbeat::start(Arc::clone(store), claim_token.clone(), lease.clone());
        // Carry external state into the rebound instances before executing the
        // pending operation, then publish only when it will actually run. If
        // preparation fails, release the claim so the same approval can be
        // retried without waiting for the lease to expire.
        let mut active = super::middleware::ActiveMiddleware::default();
        let prepared = async {
            self.bind_catalog(&mut pending.inputs, true)?;
            let input = pending
                .inputs
                .get("input")
                .map(String::as_str)
                .unwrap_or_default();
            active = self.enter_middleware(input, false).await?;
            self.check_catalog().await?;
            self.inherit_previous_tool_state_for_resume().await?;
            self.mark_workspace_dirty()?;
            self.publish_active_tool_instances();
            Ok::<_, AgentError>(())
        }
        .await;
        let result = match prepared {
            Ok(()) => {
                self.resume_claimed(pending, decision, store.as_ref(), claim_token, lease)
                    .await
            }
            Err(error) => match store.release_claim_owned(claim_token.as_deref()).await {
                Ok(()) => Err(error),
                Err(release_error) => Err(AgentError::Resume(format!(
                    "{error}; failed to release claimed approval: {release_error}"
                ))),
            },
        };
        active.finish(if result.is_ok() {
            super::MiddlewareExit::Completed
        } else {
            super::MiddlewareExit::Failed
        });
        result.map(Some)
    }

    // Keep all early error returns inside the middleware lifetime. Only
    // cancellation should reach ActiveMiddleware::drop without a final status.
    async fn resume_claimed(
        &self,
        pending: PendingApproval,
        decision: ApprovalDecision,
        store: &dyn ResumeStore,
        claim_token: Option<String>,
        lease: lc_core::runnables::CancellationToken,
    ) -> Result<String, AgentError> {
        let pending_snapshot = pending.clone();

        // B5: a resumed tool keeps the id it was approved with (uuid or provider id),
        // so the observability / pairing stays consistent across the crash. When the
        // checkpoint carries no id, the executor stamps a fresh one on execution.
        let mut root_run = RunTree::new(
            "AgentExecutor",
            RunType::Chain,
            json!({"input": pending.inputs.get("input").cloned().unwrap_or_default()}),
        );
        // Reuse the original trace_id so the resumed tool child runs keep trace
        // continuity.
        if let Some(tid) = &pending.trace_id {
            if let Ok(id) = uuid::Uuid::parse_str(tid) {
                root_run.trace_id = Some(id);
                root_run = root_run.with_metadata("trace_id", json!(tid));
            }
        }
        // Reliable-operation identity is separate from the trace. New approvals
        // carry `run_id`; old approvals fall back to their trace id.
        if let Some(run_id) = pending.run_id.as_deref().or(pending.trace_id.as_deref()) {
            root_run.metadata.insert(
                crate::executor::agent_loop::RUN_ID_METADATA_KEY.to_string(),
                json!(run_id),
            );
        }
        // T10: root run is a GenAI agent invocation, not a generic chain.
        root_run = root_run.with_metadata(GEN_AI_OPERATION_NAME, json!("invoke_agent"));

        let started = std::time::Instant::now();
        // Preserve the run's tree identity across an approval resume; without
        // this the resumed events would look like a new root run.
        if let Some(journal) = &self.durable_journal {
            if let Some(run_id) = pending.run_id.as_deref().or(pending.trace_id.as_deref()) {
                if let Ok(events) = journal.events(run_id).await {
                    if let Some(first) = events.first() {
                        root_run.metadata.insert(
                            DURABLE_ROOT_RUN_METADATA_KEY.to_string(),
                            json!(first.root_run_id.clone()),
                        );
                        if let Some(parent) = &first.parent_run_id {
                            root_run.metadata.insert(
                                DURABLE_PARENT_RUN_METADATA_KEY.to_string(),
                                json!(parent.clone()),
                            );
                        }
                    }
                }
            }
        }
        let resume_input = pending.inputs.get("input").cloned().unwrap_or_default();
        let _ = self.durable_begin(&mut root_run, &resume_input).await?;
        let mut metrics = AgentMetrics {
            trace_id: root_run.trace_id.map(|id| id.to_string()),
            // H2 / §4.2: the checkpoint carries the executed-only count. The
            // resumed tool's consumption is decided below against its actual
            // outcome, so a `Deny` (or not-found / skip / rule-of-two block) no
            // longer reserves a blind `+1` that would over-count `max_tool_calls`.
            tool_calls: pending.tool_calls_consumed,
            total_tokens: pending.tokens_consumed,
            ..Default::default()
        };

        let (loop_inputs, loop_steps, loop_iteration) = if pending.skip_tool {
            // The approval already executed in an earlier attempt; `steps`
            // contains it (plus every tool completed before the failure), so a
            // retry continues straight from the recorded progress.
            (
                pending.inputs.clone(),
                pending.steps.clone(),
                pending.iteration,
            )
        } else {
            let action = AgentAction {
                tool: pending.tool_name.clone(),
                tool_input: ToolInput::Object {
                    value: pending.arguments.clone(),
                },
                log: String::new(),
                tool_call_id: Some(pending.tool_id.clone()),
                server_executed: false,
            };

            // Execute the pending tool (inject the given decision; do not re-run the
            // approval handler). If the journal already recorded this tool id as
            // completed, reuse its observation instead of executing twice.
            let journal_key = scoped_journal_key(
                pending.run_id.as_deref().or(pending.trace_id.as_deref()),
                &pending.tool_id,
            );
            let completed = if let Some(key) = &journal_key {
                store
                    .completed_observation(key)
                    .await
                    .map_err(|e| AgentError::Resume(e.to_string()))?
            } else {
                None
            };
            let (observation, executed) = if let Some(encoded) = completed {
                let recorded: JournalObservation = serde_json::from_str(&encoded)
                    .map_err(|e| AgentError::Resume(format!("invalid completion journal: {e}")))?;
                (recorded.observation, recorded.executed)
            } else {
                if let Some(key) = &journal_key {
                    store
                        .mark_started(key)
                        .await
                        .map_err(|e| AgentError::Resume(e.to_string()))?;
                }
                let (observation, executed) = match self
                    .execute_tool_inner(
                        &action,
                        &root_run,
                        None,
                        Some(decision),
                        pending.iteration,
                        0,
                    )
                    .await
                {
                    Ok(result) => result,
                    Err(error) => {
                        // The approved tool itself failed before the loop started;
                        // no later tool ran, so releasing the claim is safe and
                        // lets the caller retry (at-least-once for this tool).
                        store
                            .release_claim_owned(claim_token.as_deref())
                            .await
                            .map_err(|e| AgentError::Resume(e.to_string()))?;
                        return Err(error);
                    }
                };
                if let Some(key) = &journal_key {
                    let recorded = JournalObservation {
                        observation: observation.clone(),
                        executed,
                    };
                    let encoded = serde_json::to_string(&recorded)
                        .map_err(|e| AgentError::Resume(e.to_string()))?;
                    store
                        .mark_completed(key, &encoded)
                        .await
                        .map_err(|e| AgentError::Resume(e.to_string()))?;
                }
                (observation, executed)
            };

            // Align the resumed tool against actual execution, mirroring the loop's
            // `is_non_execution_observation` check (agent_loop.rs): a request that was
            // never run (Deny / ToolNotFound / hook skip / rule-of-two) must not consume
            // `max_tool_calls`, so the count stays at the checkpoint's executed-only
            // value; a tool that *did* run counts as one more.
            if executed {
                metrics.tool_calls += 1;
            }

            let mut steps = pending.steps.clone();
            steps.push(AgentStep::new(action, observation));
            (pending.inputs.clone(), steps, pending.iteration + 1)
        };

        // A18: resumed rounds observe the same callbacks / trace linkage.
        let plan_config = build_plan_config(&self.callbacks, &root_run);
        // The approval carries the full applied set; compaction may have removed
        // those steps from `loop_steps`, so union instead of rebuilding only
        // from the retained steps.
        let mut applied_tool_calls = pending.applied_tool_calls.clone();
        for step in &loop_steps {
            if let Some(id) = step
                .action
                .tool_call_id
                .as_deref()
                .filter(|id| !id.is_empty())
            {
                if !applied_tool_calls.iter().any(|existing| existing == id) {
                    applied_tool_calls.push(id.to_string());
                }
            }
        }

        let result = self
            .run_agent_loop_from(
                loop_inputs,
                loop_steps,
                applied_tool_calls,
                loop_iteration,
                &mut root_run,
                &mut metrics,
                plan_config.as_ref(),
                Some(&lease),
            )
            .await;

        match &result {
            Ok(output) => {
                self.record_durable_terminal(
                    &root_run,
                    crate::durable::RunEventKind::RunFinished {
                        output: output.clone(),
                        tool_calls: metrics.tool_calls,
                        tokens: metrics.total_tokens,
                    },
                )
                .await;
            }
            Err(error) => {
                // A terminal run id was never executed by this call; do not
                // append a failure event to the original successful ledger.
                if !matches!(error, AgentError::DurableRunFinished(_)) {
                    let event = if error.is_resume() {
                        crate::durable::RunEventKind::RunPaused {
                            reason: error.to_string(),
                        }
                    } else {
                        crate::durable::RunEventKind::RunFailed {
                            error: error.to_string(),
                        }
                    };
                    self.record_durable_terminal(&root_run, event).await;
                }
            }
        }

        // Retire the approval claim only on success. On failure, fold any
        // durable post-approval progress back into the approval before
        // releasing it: otherwise a retry re-enters the loop from the original
        // steps and replays tools that already ran.
        if lease.is_cancelled() {
            // Another process owns the approval now. Do not finish, release,
            // update, or recreate any claim file: touching the store here could
            // delete the new owner's claim or publish a duplicate pending entry.
            log::warn!(
                target: "lc_agents::resume",
                "approval lease was lost; leaving the resume store untouched"
            );
        } else if result.is_ok() {
            if let Err(error) = store.finish_pending_owned(claim_token.as_deref()).await {
                log::warn!(
                    target: "lc_agents::resume",
                    "failed to finish the approval claim after a successful resume: {error}"
                );
            }
        } else {
            let progress = match (&self.run_checkpointer, &self.thread_id) {
                (Some(checkpointer), Some(thread)) => match checkpointer.load(thread).await {
                    Ok(state) => state,
                    Err(error) => {
                        log::warn!(
                            target: "lc_agents::resume",
                            "failed to read post-approval progress from thread '{thread}': {error}"
                        );
                        None
                    }
                },
                _ => None,
            };
            let advance = progress.filter(|state| {
                !state.completed
                    && (state.iteration > pending_snapshot.iteration
                        || (pending_snapshot.skip_tool
                            && state.iteration == pending_snapshot.iteration))
            });
            match advance {
                Some(state) => {
                    let updated = PendingApproval {
                        steps: state.steps,
                        iteration: state.iteration,
                        tool_calls_consumed: state.tool_calls,
                        tokens_consumed: state.tokens,
                        applied_tool_calls: state.applied_tool_calls,
                        skip_tool: true,
                        ..pending_snapshot.clone()
                    };
                    match store.update_claim(claim_token.as_deref(), &updated).await {
                        Ok(()) => {
                            if let Err(error) =
                                store.release_claim_owned(claim_token.as_deref()).await
                            {
                                log::warn!(
                                    target: "lc_agents::resume",
                                    "failed to release the approval claim after a failed resume: {error}"
                                );
                            }
                        }
                        Err(error) => {
                            // Without a durable progress record, releasing would
                            // let a retry replay already-executed tools. Keep the
                            // claim *and* make the fail-closed state durable:
                            // the claim TTL alone would let a later process
                            // reclaim it and replay the tool.
                            log::warn!(
                                target: "lc_agents::resume",
                                "keeping the approval claim: post-approval progress could not be recorded: {error}"
                            );
                            let reason =
                                format!("post-approval progress could not be recorded: {error}");
                            if let Err(block_error) =
                                store.block_claim(claim_token.as_deref(), &reason).await
                            {
                                log::warn!(
                                    target: "lc_agents::resume",
                                    "could not persist the fail-closed claim marker: {block_error}"
                                );
                            }
                        }
                    }
                }
                None => {
                    log::warn!(
                        target: "lc_agents::resume",
                        "resumed run failed without durable post-approval progress; keeping the \
                         approval claim to avoid replaying already-executed tools"
                    );
                    // Block the claim so TTL expiry cannot turn the temporary
                    // retention into a silent replay. `clear_pending` (or
                    // `finish_pending_owned`) is the operator path that lifts it.
                    if let Err(block_error) = store
                        .block_claim(
                            claim_token.as_deref(),
                            "resumed run failed without durable post-approval progress",
                        )
                        .await
                    {
                        log::warn!(
                            target: "lc_agents::resume",
                            "could not persist the fail-closed claim marker: {block_error}"
                        );
                    }
                }
            }
        }

        metrics.duration = started.elapsed();
        metrics.log_summary();
        if let Ok(mut guard) = self.metrics_store.lock() {
            *guard = Some(metrics.clone());
        }
        self.export_metrics(&metrics).await;
        if result.is_ok() && !lease.is_cancelled() {
            let _ = self.mark_workspace_dirty();
            if let (Some(checkpointer), Some(thread)) = (&self.run_checkpointer, &self.thread_id) {
                // In-process completion record: valid even when the two disk
                // operations below both fail.
                if let Ok(mut threads) = self.completed_threads.lock() {
                    threads.insert(thread.clone());
                }
                // Same completion marker as the invoke path: if the clear fails,
                // the next run must not resume this finished run's state.
                let finished = super::run_checkpoint::AgentRunState {
                    run_id: None,
                    parent_run_id: None,
                    source_checkpoint_id: None,
                    inputs: HashMap::new(),
                    steps: Vec::new(),
                    iteration: 0,
                    tool_calls: metrics.tool_calls,
                    tokens: metrics.total_tokens,
                    completed: true,
                    pending_actions: Vec::new(),
                    applied_tool_calls: Vec::new(),
                    task_constraints: self.task_constraints.snapshot(),
                };
                if let Err(error) = checkpointer.save(thread, &finished).await {
                    log::warn!(
                        target: "lc_agents::checkpoint",
                        "failed to mark run checkpoint completed for thread '{thread}': {error}"
                    );
                }
                // A failed clear no longer risks replaying the run: the marker
                // above is authoritative. Keep the answer.
                if let Err(error) = checkpointer.clear(thread).await {
                    log::warn!(
                        target: "lc_agents::checkpoint",
                        "failed to clear run checkpoint for thread '{thread}': {error}"
                    );
                }
            }
        }
        result
    }

    /// Builds the `plan()` cache key: namespace + inputs + intermediate steps (including
    /// tool observations).
    ///
    /// A deterministic Agent always produces the same `AgentOutput` for the same
    /// `(inputs, steps)`, so this hash is the "LLM result" fingerprint; observations are
    /// part of the key, so the cache cannot wrongly hit across different tool results.
    ///
    /// The key must be reproducible across runs. `HashMap` iterates in an order seeded
    /// per-instance (RandomState), so a bare hash of the map's JSON serialization differs
    /// between two `invoke`s even with identical content — breaking cross-run hits. We
    /// serialize inputs as *sorted* key/value pairs to make it canonical. (A10)
    fn cache_key(namespace: &str, inputs: &HashMap<String, String>, steps: &[AgentStep]) -> String {
        use std::hash::{Hash, Hasher};

        let mut input_keys: Vec<&String> = inputs.keys().collect();
        input_keys.sort_unstable();
        let inputs_repr: Vec<(&str, &str)> = input_keys
            .iter()
            .map(|key| (key.as_str(), inputs[*key].as_str()))
            .collect();

        let payload = json!({ "ns": namespace, "inputs": inputs_repr, "steps": steps });
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        payload.to_string().hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }

    /// One-stop lookup / `plan()` / write-back.
    ///
    /// On a hit, returns the previous `AgentOutput` directly and records
    /// `metrics.cache_hits`, without calling the LLM; on a miss, calls `plan()` and
    /// serializes the result back. Corrupt cache content degrades to re-planning.
    #[allow(clippy::too_many_arguments)] // run/iteration/steps/inputs/metrics/config/deadline are distinct planning inputs.
    pub(crate) async fn plan_cached(
        &self,
        run_id: &str,
        iteration: usize,
        intermediate_steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        metrics: &mut AgentMetrics,
        config: Option<&RunnableConfig>,
        loop_start: std::time::Instant,
    ) -> Result<AgentOutput, AgentError> {
        self.check_catalog().await?;
        // An experience planner makes each round's prompt time-dependent:
        // the same steps can carry a different (or revoked) experience set.
        // Bypass the response cache so every round is a real model request and
        // recorded usage corresponds to a request that was actually sent.
        let cache = if self.experience_planner.is_some() {
            None
        } else {
            self.response_cache.as_ref()
        };
        let key = cache.map(|_| Self::cache_key(&self.cache_namespace, inputs, intermediate_steps));

        if let (Some(cache), Some(key)) = (cache, &key) {
            if let Some(cached) = cache.get(key) {
                match serde_json::from_str::<AgentOutput>(&cached) {
                    Ok(output) => {
                        metrics.cache_hits += 1;
                        log::debug!(target: "lc_agents::cache", "plan cache hit: {}", key);
                        return Ok(output);
                    }
                    Err(_) => {
                        log::warn!(target: "lc_agents::cache", "plan cache corrupt, re-plan");
                    }
                }
            }
        }

        // 0.36.0: prepare experience first, without recording usage. It must be
        // part of the final input that the budget hooks estimate.
        let prepared = if let Some(planner) = &self.experience_planner {
            let context = super::experience_planner::PlanExperienceContext {
                run_id,
                iteration,
                steps: intermediate_steps,
                inputs,
            };
            planner.experience_for_plan(&context).await?
        } else {
            None
        };
        // The block is prepended to `input` so the built-in agents use it, and
        // also exposed under `experience` for custom agents.
        let experience_inputs;
        let plan_inputs = match &prepared {
            Some(experience) if !experience.prompt.trim().is_empty() => {
                experience_inputs = {
                    let mut augmented = inputs.clone();
                    let original = augmented.get("input").cloned().unwrap_or_default();
                    augmented.insert(
                        "input".to_string(),
                        format!("{}\n{original}", experience.prompt),
                    );
                    augmented.insert(
                        super::experience_planner::EXPERIENCE_INPUT_KEY.to_string(),
                        experience.prompt.clone(),
                    );
                    augmented
                };
                &experience_inputs
            }
            _ => inputs,
        };
        // P2-9: rate-limit / quota check on the final input (experience
        // included). A rejection releases any earlier reservations.
        let request_id = run_before_completion_hooks(&self.hooks, plan_inputs)?;
        // Final deadline check before committing usage: experience preparation
        // and hooks may have consumed the remaining budget, in which case the
        // model request is never sent.
        if let Some(limit) = self.budget.as_ref().and_then(|budget| budget.max_duration) {
            if loop_start.elapsed() >= limit {
                super::hooks::cancel_completion_hooks(&self.hooks, request_id);
                return Err(AgentError::BudgetExceeded(
                    crate::executor::BudgetExceeded::Duration {
                        limit,
                        elapsed: loop_start.elapsed(),
                    },
                ));
            }
        }
        // Prepared state: audit what this request intends to use. A strict
        // audit failure stops the model call; the reservation is released.
        if let (Some(planner), Some(experience)) = (&self.experience_planner, &prepared) {
            if let Err(error) = planner.prepare_experience(run_id, &experience.uses).await {
                super::hooks::cancel_completion_hooks(&self.hooks, request_id);
                return Err(error);
            }
        }
        // The prepare write may itself consume the remaining budget. Check
        // again so a request that will not run never reaches Started.
        if let Some(limit) = self.budget.as_ref().and_then(|budget| budget.max_duration) {
            if loop_start.elapsed() >= limit {
                super::hooks::cancel_completion_hooks(&self.hooks, request_id);
                return Err(AgentError::BudgetExceeded(
                    crate::executor::BudgetExceeded::Duration {
                        limit,
                        elapsed: loop_start.elapsed(),
                    },
                ));
            }
        }
        metrics.llm_calls += 1;
        let duration_limit = self.budget.as_ref().and_then(|budget| budget.max_duration);
        let plan_future = async {
            // Started is recorded when this future is first polled, i.e. when
            // the framework actually begins the model request.
            if let (Some(planner), Some(experience)) = (&self.experience_planner, &prepared) {
                planner.start_experience(run_id, &experience.uses).await?;
            }
            lc_core::observability::measurement::start_plan();
            Ok::<_, AgentError>(
                self.agent
                    .plan_measured(intermediate_steps, plan_inputs, config)
                    .await,
            )
        };
        let (plan_result, usage) = match duration_limit {
            Some(limit) => {
                let remaining = limit.saturating_sub(loop_start.elapsed());
                if remaining.is_zero() {
                    (
                        Err(AgentError::BudgetExceeded(
                            crate::executor::BudgetExceeded::Duration {
                                limit,
                                elapsed: loop_start.elapsed(),
                            },
                        )),
                        None,
                    )
                } else {
                    match tokio::time::timeout(remaining, plan_future).await {
                        Ok(Ok(result)) => result,
                        Ok(Err(error)) => (Err(error), None),
                        Err(_) => (
                            Err(AgentError::BudgetExceeded(
                                crate::executor::BudgetExceeded::Duration {
                                    limit,
                                    elapsed: loop_start.elapsed(),
                                },
                            )),
                            None,
                        ),
                    }
                }
            }
            None => match plan_future.await {
                Ok(result) => result,
                Err(error) => (Err(error), None),
            },
        };
        // Record usage before propagating an error: the model may have consumed
        // tokens and then failed in JSON repair/parsing.
        lc_core::observability::measurement::observe_plan(usage.as_ref());
        if let Some(usage) = &usage {
            metrics.add_token_usage(usage);
        }
        let output = match plan_result {
            Ok(output) => output,
            Err(error) => {
                if let Some(usage) = usage.as_ref() {
                    // The request was sent (or at least consumed tokens): settle
                    // the reservation against the real usage.
                    let empty =
                        crate::types::AgentOutput::Finish(crate::types::AgentFinish::new("", ""));
                    run_after_completion_hooks(&self.hooks, request_id, &empty, Some(usage));
                } else {
                    super::hooks::cancel_completion_hooks(&self.hooks, request_id);
                }
                return Err(error);
            }
        };
        // P2-9: accumulate the real token usage after the LLM call (for the rate-limit
        // hook's accounting).
        run_after_completion_hooks(&self.hooks, request_id, &output, usage.as_ref());

        if let (Some(cache), Some(key)) = (cache, &key) {
            if let Ok(serialized) = serde_json::to_string(&output) {
                cache.put(key.clone(), serialized);
            }
        }
        Ok(output)
    }

    pub(crate) fn validate_budget_pricing(&self) -> Result<(), AgentError> {
        if self.budget.as_ref().and_then(|b| b.max_cost_usd).is_some() {
            let tracker = self.cost_tracker.as_ref().ok_or_else(|| {
                AgentError::Other("USD budget requires a shared CostTracker".into())
            })?;
            self.agent.validate_cost_budget(tracker)?;
        }
        Ok(())
    }

    /// Executes the agent.
    pub async fn invoke(&self, input: String) -> Result<String, AgentError> {
        let scoped = self.clone_for_task();
        scoped.invoke_inner(input, None, None).await?.output
    }

    /// Executes a request with structured conversation history, without storing it across requests.
    pub async fn invoke_messages(
        &self,
        messages: Vec<lc_schema::Message>,
    ) -> Result<String, AgentError> {
        let messages = truncate_chat_messages(messages, self.max_chat_messages);
        self.validate_messages(&messages)?;
        let input = messages
            .iter()
            .rev()
            .find(|m| m.message_type == lc_schema::MessageType::Human)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let history =
            serde_json::to_string(&messages).map_err(|e| AgentError::Other(e.to_string()))?;
        let scoped = self.clone_for_task();
        scoped
            .invoke_inner(input, None, Some(history))
            .await?
            .output
    }

    /// Executes one request and returns the exact usage of **this** call.
    ///
    /// Unlike [`last_metrics`](Self::last_metrics), the usage is not stored on
    /// the executor, so concurrent callers cannot overwrite each other's
    /// numbers. The returned `MeasuredInvocation::output` may itself be an
    /// error: tokens spent before the failure are still reported.
    pub(crate) async fn invoke_measured(
        &self,
        input: String,
    ) -> Result<MeasuredInvocation, AgentError> {
        self.invoke_inner(input, None, None).await
    }

    /// Validates whether this executor can consume the supplied request history.
    pub fn validate_messages(&self, messages: &[lc_schema::Message]) -> Result<(), AgentError> {
        if !self.agent.supports_chat_messages() {
            return Err(AgentError::Other(
                "agent does not support structured chat messages".into(),
            ));
        }
        if !messages
            .iter()
            .any(|m| m.message_type == lc_schema::MessageType::Human)
        {
            return Err(AgentError::Other(
                "messages must include a user message".into(),
            ));
        }
        self.agent.validate_chat_messages(messages)
    }

    /// Internal execution with optional trace propagation (P1-4).
    ///
    /// `trace_id` comes from `RunnableConfig.metadata["trace_id"]` when present;
    /// `None` for plain `invoke`. The trace_id is stamped onto the root
    /// `RunTree` so every tool child run inherits it via `create_child`.
    async fn invoke_inner(
        &self,
        input: String,
        trace_id: Option<String>,
        chat_messages: Option<String>,
    ) -> Result<MeasuredInvocation, AgentError> {
        if self.requires_workspace_binding() && !self.workspace_bound {
            let scoped = self.for_strict_workspace()?;
            return Box::pin(scoped.invoke_inner(input, trace_id, chat_messages)).await;
        }
        let mut active = self.enter_middleware(&input, false).await?;
        let result = self.invoke_accepted(input, trace_id, chat_messages).await;
        active.finish(match &result {
            Ok(call) if call.output.is_ok() => super::MiddlewareExit::Completed,
            _ => super::MiddlewareExit::Failed,
        });
        result
    }

    async fn invoke_accepted(
        &self,
        input: String,
        trace_id: Option<String>,
        chat_messages: Option<String>,
    ) -> Result<MeasuredInvocation, AgentError> {
        let _boundary = Arc::clone(&self.execution_boundary).read_owned().await;
        let _checkpoint_run = self.try_checkpoint_run()?;
        let _file_lock = self.lock_checkpoint_process().await?;
        let _workspace_lock = self.lock_workspace_process().await?;
        self.ensure_workspace_for_checkpointed_execution()?;
        self.inherit_previous_tool_state_for_resume().await?;
        // P2-2: startup fail-fast — error out on unregistered tools before any LLM call.
        self.validate_tool_registration()?;
        self.validate_budget_pricing()?;
        self.mark_workspace_dirty()?;
        // Publish only after every pre-execution check passed.
        self.publish_active_tool_instances();

        let started = std::time::Instant::now();

        // Hooks: on_agent_start (P1-6)
        for hook in &self.hooks {
            if let Err(e) = hook.on_agent_start(&input) {
                log::warn!("Hook on_agent_start error: {}", e);
            }
        }

        let mut root_run = RunTree::new(
            "AgentExecutor",
            RunType::Chain,
            json!({"input": input.clone()}),
        );

        // P1-4: stamp trace_id onto the root run so tool child runs inherit it.
        if let Some(tid) = trace_id {
            match uuid::Uuid::parse_str(&tid) {
                Ok(id) => {
                    root_run.trace_id = Some(id);
                    root_run = root_run.with_metadata("trace_id", json!(tid));
                }
                Err(_) => log::warn!(target: "lc_agents", "invalid trace_id '{}' ignored", tid),
            }
        }
        // T10: classify the root run as the 2026 `invoke_agent` GenAI operation
        // before any handler sees on_chain_start, so OtelHandler names the span
        // `invoke_agent` (unstamped chain runs still produce "chain").
        root_run = root_run.with_metadata(GEN_AI_OPERATION_NAME, json!("invoke_agent"));

        if let Some(ref callbacks) = self.callbacks {
            for handler in callbacks.handlers() {
                handler.on_chain_start(&root_run, &root_run.inputs).await;
            }
        }

        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), input.clone());
        if let Some(messages) = chat_messages {
            inputs.insert(super::CHAT_MESSAGES_KEY.to_string(), messages);
        }

        if let Some(memory) = &self.memory {
            let memory_guard = memory.lock().await;
            // P1-7: inject every key from memory_variables() into the prompt rather than
            // hardcoding "history" — so the Agent can also read it when the memory
            // component uses a different key (e.g. VectorStore's "memory").
            let variable_keys: Vec<String> = memory_guard
                .memory_variables()
                .into_iter()
                .map(|k| k.to_string())
                .collect();
            let memory_vars = memory_guard
                .load_memory_variables(&inputs)
                .await
                .map_err(|e| AgentError::Other(format!("Failed to load memory: {}", e)))?;
            drop(memory_guard);

            for key in variable_keys {
                if let Some(value) = memory_vars.get(&key) {
                    if let Some(s) = value.as_str() {
                        inputs.insert(key, s.to_string());
                    }
                }
            }
        }

        // B4: semantic recall — best-effort, isolated by namespace. Injected as a
        // delimited facts block under `semantic_memory`; prompt templates surface
        // it with a {semantic_memory} placeholder.
        if let Some(hook) = &self.semantic_memory {
            if let Some(block) = hook.recall(&input).await {
                inputs.insert(SEMANTIC_MEMORY_INPUT_KEY.to_string(), block);
            }
        }

        let intermediate_steps: Vec<AgentStep> = Vec::new();

        let mut metrics = AgentMetrics {
            trace_id: root_run.trace_id.map(|id| id.to_string()),
            ..Default::default()
        };

        // A18: build after trace stamping so the LLM runs inherit the stamped
        // trace id and become children of this chain root.
        let plan_config = build_plan_config(&self.callbacks, &root_run);

        let result = self
            .run_agent_loop(
                inputs.clone(),
                intermediate_steps,
                &mut root_run,
                &mut metrics,
                plan_config.as_ref(),
            )
            .await;

        // 0.35.0: close the durable record. Terminal-write failures are logged,
        // never propagated: the answer/error already happened and must not be
        // masked by a journal problem.
        match &result {
            Ok(output) => {
                self.record_durable_terminal(
                    &root_run,
                    crate::durable::RunEventKind::RunFinished {
                        output: output.clone(),
                        tool_calls: metrics.tool_calls,
                        tokens: metrics.total_tokens,
                    },
                )
                .await;
            }
            Err(error) => {
                // A terminal run id was never executed by this call; do not
                // append a failure event to the original successful ledger.
                if !matches!(error, AgentError::DurableRunFinished(_)) {
                    let event = if error.is_resume() {
                        crate::durable::RunEventKind::RunPaused {
                            reason: error.to_string(),
                        }
                    } else {
                        crate::durable::RunEventKind::RunFailed {
                            error: error.to_string(),
                        }
                    };
                    self.record_durable_terminal(&root_run, event).await;
                }
            }
        }

        // 0.22.0 audit fix (H-A9) reconciled with the F7 error-save contract:
        // the errored round is still part of the conversation — write the user's
        // input back to memory so the next round does not lose it. But the raw
        // error text is never stored as assistant output (H-A9): the assistant
        // slot is left empty, so framework noise can never be mistaken for
        // assistant reasoning. A save failure only warns; it never masks the
        // original agent error.
        if let Some(memory) = &self.memory {
            match &result {
                // B5: answer-save is best-effort (like the errored-round branch and the
                // stream path) — a memory persistence failure must never mask an already
                // produced final answer.
                Ok(output) => {
                    let mut outputs = HashMap::new();
                    outputs.insert("output".to_string(), output.clone());

                    if let Err(save_err) = memory.lock().await.save_context(&inputs, &outputs).await
                    {
                        log::warn!(
                            "failed to save final answer to memory: {}, original answer preserved",
                            save_err
                        );
                    }
                }
                Err(e) => {
                    let mut outputs = HashMap::new();
                    outputs.insert("output".to_string(), String::new());
                    if let Err(save_err) = memory.lock().await.save_context(&inputs, &outputs).await
                    {
                        log::warn!(
                            "failed to save errored round to memory: {}, original error: {}",
                            save_err,
                            e
                        );
                    }
                }
            }
        }

        // B4: successful answer only — detached extraction + consolidation. The
        // JoinHandle is deliberately dropped: semantic memory never blocks or
        // fails the run, and errored rounds produce no facts (matching the
        // conversation-memory contract of leaving the assistant slot empty).
        if let Some(hook) = &self.semantic_memory {
            if let Ok(output) = &result {
                hook.spawn_extraction(input.clone(), output.clone());
            }
        }

        let cost_usd = if let Some(tracker) = &self.cost_tracker {
            let cost = tracker.run_cost_usd(&root_run.id.to_string()).await;
            if let Ok(mut guard) = self.last_cost_usd.lock() {
                *guard = Some(cost);
            }
            Some(cost)
        } else {
            None
        };

        match &result {
            Ok(output) => {
                root_run.end(json!({"output": output}));
                if let Some(ref callbacks) = self.callbacks {
                    if let Some(ref outputs) = root_run.outputs {
                        for handler in callbacks.handlers() {
                            handler.on_chain_end(&root_run, outputs).await;
                        }
                    }
                }

                // Hooks: on_agent_end (P1-6)
                for hook in &self.hooks {
                    if let Err(e) = hook.on_agent_end(output) {
                        log::warn!("Hook on_agent_end error: {}", e);
                    }
                }
            }
            Err(e) => {
                root_run.end_with_error(e.to_string());
                if let Some(ref callbacks) = self.callbacks {
                    for handler in callbacks.handlers() {
                        handler.on_chain_error(&root_run, &e.to_string()).await;
                    }
                }
                // P0-6: surface the failed run as an error event so it joins the
                // run's other observability records (never interrupts the flow).
                self.export_run_error(&root_run, &e.to_string()).await;

                // Hooks: on_error (P1-6)
                for hook in &self.hooks {
                    hook.on_error(&HookError::Other(e.to_string()));
                }
            }
        }

        // P1-5: finalize and publish metrics.
        metrics.duration = started.elapsed();
        metrics.log_summary();
        if let Ok(mut store) = self.metrics_store.lock() {
            *store = Some(metrics.clone());
        }
        self.export_metrics(&metrics).await;

        Ok(MeasuredInvocation {
            output: result,
            total_tokens: metrics.total_tokens,
            cost_usd,
        })
    }

    /// Execute the agent with a RunnableConfig, merging config callbacks
    /// with the executor's own callbacks.
    ///
    /// This is the entry point used by `AgentRunnable` (LCEL adapter).
    /// Config callbacks take precedence over the executor's callbacks.
    pub async fn invoke_with_config(
        &self,
        input: String,
        config: Option<RunnableConfig>,
    ) -> Result<String, AgentError> {
        // If config has callbacks, temporarily use them; otherwise use executor's own
        let effective_callbacks = config
            .as_ref()
            .and_then(|c| c.callbacks.clone())
            .or_else(|| self.callbacks.clone());

        // P1-4: thread trace_id from config metadata so child runs inherit it.
        let trace_id = config
            .as_ref()
            .and_then(|c| c.metadata.get("trace_id"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // Create a temporary executor with merged callbacks; metrics_store is
        // Arc-shared so metrics written here propagate back to this executor.
        let merged_executor = AgentExecutor {
            agent: self.agent.clone(),
            tools_by_name: self.tools_by_name.clone(),
            tools: self.tools.clone(),
            max_iterations: self.max_iterations,
            verbose: self.verbose,
            memory: self.memory.clone(),
            callbacks: effective_callbacks,
            hooks: self.hooks.clone(),
            middleware: self.middleware.clone(),
            catalog: self.catalog.clone(),
            effect_ledger: self.effect_ledger.clone(),
            business_fields: self.business_fields.clone(),
            tool_timeout: self.tool_timeout,
            max_concurrency: self.max_concurrency,
            concurrency_sem: self.concurrency_sem.clone(),
            metrics_store: self.metrics_store.clone(),
            response_cache: self.response_cache.clone(),
            cache_namespace: self.cache_namespace.clone(),
            tool_policy: self.tool_policy.clone(),
            approval: self.approval.clone(),
            tool_governor: self.tool_governor.clone(),
            governance_principal: self.governance_principal.clone(),
            approval_timeout: self.approval_timeout,
            cancellation_token: self.cancellation_token.clone(),
            budget: self.budget.clone(),
            compaction: self.compaction.clone(),
            task_constraints: crate::executor::TaskConstraintSet::new(
                self.task_constraints.snapshot(),
            )
            .unwrap_or_default(),
            run_control: self.run_control.clone(),
            run_checkpointer: self.run_checkpointer.clone(),
            thread_id: self.thread_id.clone(),
            completed_threads: self.completed_threads.clone(),
            execution_boundary: Arc::clone(&self.execution_boundary),
            checkpoint_capture_invalid: Arc::clone(&self.checkpoint_capture_invalid),
            checkpoint_run_lock: Arc::clone(&self.checkpoint_run_lock),
            workspace_directory: self.workspace_directory.clone(),
            workspace_lock_path: self.workspace_lock_path.clone(),
            strict_workspace: self.strict_workspace,
            workspace_bound: self.workspace_bound,
            workspace_bind_error: self.workspace_bind_error.clone(),
            active_tool_instances: Arc::clone(&self.active_tool_instances),
            auto_capture: self.auto_capture.clone(),
            resume_store: self.resume_store.clone(),
            operation_store: self.operation_store.clone(),
            durable_journal: self.durable_journal.clone(),
            durable_run_id: self.durable_run_id.clone(),
            durable_fence: self.durable_fence,
            durable_policy: self.durable_policy.clone(),
            durable_root_run_id: self.durable_root_run_id.clone(),
            durable_parent_run_id: self.durable_parent_run_id.clone(),
            metrics_sink: self.metrics_sink.clone(),
            cost_tracker: self.cost_tracker.clone(),
            semantic_memory: self.semantic_memory.clone(),
            experience_planner: self.experience_planner.clone(),
            max_chat_messages: self.max_chat_messages,
            last_cost_usd: self.last_cost_usd.clone(),
            on_max_iterations: self.on_max_iterations,
            rule_of_two: self.rule_of_two,
            spotlight_tool_output: self.spotlight_tool_output,
        };

        merged_executor
            .invoke_inner(input, trace_id, None)
            .await?
            .output
    }
}

impl std::fmt::Debug for AgentExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentExecutor")
            .field("max_iterations", &self.max_iterations)
            .field("verbose", &self.verbose)
            .field("tools_count", &self.tools.len())
            .field("has_memory", &self.memory.is_some())
            .field("tool_timeout", &self.tool_timeout)
            .field("max_concurrency", &self.max_concurrency)
            .field("has_response_cache", &self.response_cache.is_some())
            .field("has_tool_policy", &self.tool_policy.is_some())
            .field("has_resume_store", &self.resume_store.is_some())
            .field("has_metrics_sink", &self.metrics_sink.is_some())
            .field("has_cost_tracker", &self.cost_tracker.is_some())
            .field("has_semantic_memory", &self.semantic_memory.is_some())
            .field(
                "has_metrics",
                &self
                    .metrics_store
                    .lock()
                    .ok()
                    .map(|guard| guard.is_some())
                    .unwrap_or(false),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_is_deterministic_across_runs() {
        // Two runs with identical content must produce the same key, even
        // though a freshly allocated HashMap may iterate in a different order.
        let a: HashMap<String, String> = HashMap::from([
            ("question".into(), "what is rust".into()),
            ("user_id".into(), "42".into()),
            ("session".into(), "abc".into()),
        ]);
        let b: HashMap<String, String> = HashMap::from([
            ("session".into(), "abc".into()),
            ("question".into(), "what is rust".into()),
            ("user_id".into(), "42".into()),
        ]);

        let key_a = AgentExecutor::cache_key("ns", &a, &[]);
        let key_b = AgentExecutor::cache_key("ns", &b, &[]);

        assert_eq!(key_a, key_b, "identical inputs must hash to the same key");
    }

    #[test]
    fn cache_key_distinguishes_control_characters_in_keys_and_values() {
        let first = HashMap::from([("a".to_string(), "b\u{1f}c".to_string())]);
        let second = HashMap::from([("a\u{1f}b".to_string(), "c".to_string())]);
        assert_ne!(
            AgentExecutor::cache_key("ns", &first, &[]),
            AgentExecutor::cache_key("ns", &second, &[])
        );
    }

    #[test]
    fn cache_key_differs_when_inputs_differ() {
        let base: HashMap<String, String> = HashMap::from([("k".into(), "v".into())]);
        let changed: HashMap<String, String> = HashMap::from([("k".into(), "other".into())]);

        let key_base = AgentExecutor::cache_key("ns", &base, &[]);
        let key_changed = AgentExecutor::cache_key("ns", &changed, &[]);

        assert_ne!(key_base, key_changed);
    }

    #[test]
    fn truncates_history_and_drops_leading_non_user_messages() {
        let messages = vec![
            lc_schema::Message::ai("a1"),
            lc_schema::Message::human("u2"),
            lc_schema::Message::ai("a2"),
            lc_schema::Message::human("u3"),
        ];
        let truncated = truncate_chat_messages(messages, 2);
        assert_eq!(truncated.len(), 1);
        assert_eq!(truncated[0].content, "u3");
    }
}
