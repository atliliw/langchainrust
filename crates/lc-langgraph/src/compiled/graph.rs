// crates/lc-langgraph/src/compiled/graph.rs
//! CompiledGraph struct definition, constructors, getters, and runtime injection

use super::types::{DynamicTask, GraphExecution, GraphInvocation, PendingInterrupt};
use crate::checkpointer::{
    CheckpointInfo, CheckpointRetention, Checkpointer, RetainingCheckpointer,
    TerritoryCheckpointer, DEFAULT_THREAD,
};
use crate::edge::{ConditionalEdge, GraphEdge};
use crate::errors::{GraphError, GraphResult};
use crate::node::GraphNode;
use crate::send::SendRouter;
use crate::state::{Reducer, StateSchema};
use crate::subgraph::SubgraphNode;
use lc_shared::decision::RunLedger;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::sync::RwLock;

/// CompiledGraph - Ready-to-execute graph
///
/// Created from StateGraph.compile(). Handles:
/// - State management and updates
/// - Edge routing (fixed and conditional)
/// - Execution with recursion limits
/// - Checkpointing for persistence
#[allow(clippy::type_complexity)]
#[derive(Clone)]
pub struct CompiledGraph<S: StateSchema> {
    pub(super) nodes: HashMap<String, Arc<dyn GraphNode<S>>>,
    pub(super) edges: Vec<GraphEdge>,
    pub(super) entry_point: String,
    pub(super) default_reducer: Arc<dyn Reducer<S>>,
    // 0.26.0 P0-4: per-field reducers kept separate from `default_reducer` so
    // `merge_parallel_states` can do a field-level union (base + each branch's
    // unique fields) and only reducer-merge fields that have a registered
    // reducer. Previously the parallel fold used the whole-state
    // `default_reducer` directly, and the default `ReplaceReducer` let the LAST
    // branch overwrite the fields only earlier branches wrote. Registration
    // order preserved (mirrors `StateGraph::reducers`).
    pub(super) field_reducers: Vec<(String, Arc<dyn Reducer<S>>)>,
    pub(super) conditional_routers: HashMap<String, Arc<dyn ConditionalEdge<S>>>,
    pub(super) checkpointer: Option<Arc<Mutex<dyn Checkpointer<S> + Send>>>,
    // 0.27.0 T3 (territorial subgraph): when set, any attached checkpointer is
    // wrapped in a `TerritoryCheckpointer` namespaced by this key, so this
    // graph's checkpoints never collide with / advance a parent or sibling graph
    // sharing the same back-end. Kept as a field (not a one-shot re-wrap) so
    // `with_territory` and `with_checkpointer` compose regardless of call order.
    territory: Option<String>,
    pub(super) retention: CheckpointRetention,
    pub(super) recursion_limit: usize,
    /// Upper bound on how many FanOut branches run concurrently. `None` (the
    /// default) means unbounded — every branch is polled at once, the previous
    /// behaviour. `Some(n)` keeps at most `n` branch futures in flight; the
    /// results are still folded in branch declaration order, so the merge stays
    /// deterministic regardless of completion order.
    pub(super) max_concurrency: Option<usize>,
    pub(super) interrupt_before: Vec<String>,
    pub(super) interrupt_after: Vec<String>,
    /// Optional decision ledger: one `Stage` event per node execution.
    pub(super) decision_ledger: Option<Arc<dyn RunLedger>>,
    pub(super) decision_run_id: String,
    pub(super) decision_trace_id: String,
    pub(super) decision_seq: Arc<AtomicU64>,
    pub(super) decision_seq_initialized: Arc<tokio::sync::OnceCell<()>>,

    pub(super) runtime_nodes: Arc<RwLock<HashMap<String, Arc<dyn GraphNode<S>>>>>,
    pub(super) runtime_edges: Arc<RwLock<Vec<GraphEdge>>>,
    pub(super) runtime_conditional_routers:
        Arc<RwLock<HashMap<String, Arc<dyn ConditionalEdge<S>>>>>,
    /// C3 `Send` routes: source node → (runtime router, join node).
    pub(super) send_routes: HashMap<String, (Arc<dyn SendRouter<S>>, String)>,
    pub(super) task_inbox: Arc<Mutex<Vec<DynamicTask>>>,
}

impl<S: StateSchema> std::fmt::Debug for CompiledGraph<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledGraph")
            .field("nodes", &self.nodes.keys().collect::<Vec<_>>())
            .field("edges", &self.edges)
            .field("entry_point", &self.entry_point)
            .field("recursion_limit", &self.recursion_limit)
            .field("max_concurrency", &self.max_concurrency)
            .field("territory", &self.territory)
            .field("interrupt_before", &self.interrupt_before)
            .field("interrupt_after", &self.interrupt_after)
            .finish()
    }
}

impl<S: StateSchema> CompiledGraph<S> {
    pub(crate) fn new(
        nodes: HashMap<String, Arc<dyn GraphNode<S>>>,
        edges: Vec<GraphEdge>,
        entry_point: String,
        default_reducer: Arc<dyn Reducer<S>>,
        field_reducers: Vec<(String, Arc<dyn Reducer<S>>)>,
    ) -> Self {
        Self {
            nodes,
            edges,
            entry_point,
            default_reducer,
            field_reducers,
            conditional_routers: HashMap::new(),
            checkpointer: None,
            territory: None,
            retention: CheckpointRetention::default(),
            recursion_limit: 25,
            max_concurrency: None,
            interrupt_before: Vec::new(),
            interrupt_after: Vec::new(),
            decision_ledger: None,
            decision_run_id: String::new(),
            decision_trace_id: String::new(),
            decision_seq: Arc::new(AtomicU64::new(0)),
            decision_seq_initialized: Arc::new(tokio::sync::OnceCell::new()),
            runtime_nodes: Arc::new(RwLock::new(HashMap::new())),
            runtime_edges: Arc::new(RwLock::new(Vec::new())),
            runtime_conditional_routers: Arc::new(RwLock::new(HashMap::new())),
            send_routes: HashMap::new(),
            task_inbox: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub(crate) fn add_router(&mut self, name: String, router: Arc<dyn ConditionalEdge<S>>) {
        self.conditional_routers.insert(name, router);
    }

    pub(crate) fn add_send_route(
        &mut self,
        source: String,
        router: Arc<dyn SendRouter<S>>,
        join: String,
    ) {
        self.send_routes.insert(source, (router, join));
    }

    /// Returns the `Send` router and join node registered for `current`.
    pub(super) fn send_route(&self, current: &str) -> Option<(Arc<dyn SendRouter<S>>, String)> {
        self.send_routes.get(current).cloned()
    }

    /// Attach a checkpointer to this graph for state persistence.
    ///
    /// If a retention policy is set (via [`with_checkpoint_retention`](Self::with_checkpoint_retention),
    /// before or after this call), the checkpointer is transparently wrapped in a
    /// [`RetainingCheckpointer`] so each save keeps its history within the policy.
    ///
    /// If a territory was set (via [`with_territory`](Self::with_territory) before
    /// this call), the checkpointer is additionally wrapped in a
    /// [`TerritoryCheckpointer`] so this graph's checkpoints live in an isolated
    /// namespaced thread.
    pub fn with_checkpointer<C: Checkpointer<S> + 'static>(mut self, checkpointer: C) -> Self {
        let retention = self.retention;
        let inner: Arc<Mutex<dyn Checkpointer<S> + Send>> = Arc::new(Mutex::new(checkpointer));
        let mut wrapped: Arc<Mutex<dyn Checkpointer<S> + Send>> =
            Arc::new(Mutex::new(RetainingCheckpointer::new(inner, retention)));
        // Territorial isolation composes regardless of whether `with_territory` was
        // called before or after this: a previously-set namespace is re-applied here
        // so `.with_territory(ns).with_checkpointer(cp)` does not silently drop it.
        if let Some(ns) = self.territory.clone() {
            wrapped = Arc::new(Mutex::new(TerritoryCheckpointer::new(wrapped, ns)));
        }
        self.checkpointer = Some(wrapped);
        self
    }

    /// Isolate this graph's checkpoints into a named namespace ("territory") so
    /// they never collide with — or advance — the checkpoint key space of a
    /// parent or sibling graph sharing the same checkpointer back-end.
    ///
    /// This is the "territorial subgraph" isolation primitive: it works whether
    /// called before or after [`with_checkpointer`](Self::with_checkpointer).
    /// With no checkpointer attached it is a no-op (territory only matters once
    /// there is a shared back-end to isolate against). Internally it wraps the
    /// attached checkpointer in a [`TerritoryCheckpointer`] namespaced by
    /// `namespace`; see that type for the exact thread mapping.
    pub fn with_territory(mut self, namespace: impl Into<String>) -> Self {
        let namespace = namespace.into();
        self.territory = Some(namespace.clone());
        if let Some(cp) = self.checkpointer.take() {
            self.checkpointer = Some(Arc::new(Mutex::new(TerritoryCheckpointer::new(
                cp, namespace,
            ))));
        }
        self
    }

    /// Records one `Stage` decision per node execution in `ledger`, under
    /// `run_id`. A failing node records an `Error` instead.
    ///
    /// The ledger is the same [`RunLedger`] used
    /// by `lc-agents` orchestrators. Use one shared run context/sequence source
    /// when combining their events; independent contexts should use distinct
    /// run ids because each owns a separate sequence counter.
    pub fn with_decision_ledger(
        mut self,
        ledger: Arc<dyn RunLedger>,
        run_id: impl Into<String>,
    ) -> Self {
        self.decision_run_id = run_id.into();
        self.decision_trace_id = self.decision_run_id.clone();
        self.decision_ledger = Some(ledger);
        self
    }

    /// Enforce a retention policy on the attached checkpointer: keep at most
    /// [`CheckpointRetention::max_checkpoints`] per thread and/or drop checkpoints
    /// older than [`CheckpointRetention::max_age_secs`], pruning after each save.
    /// Prevents a long-lived graph from accumulating checkpoints without bound.
    ///
    /// Order-independent with [`with_checkpointer`](Self::with_checkpointer): when
    /// a checkpointer is already attached it is re-wrapped with the new policy,
    /// and when this is called first the policy is applied when the checkpointer
    /// is attached.
    pub fn with_checkpoint_retention(mut self, retention: CheckpointRetention) -> Self {
        self.retention = retention;
        if let Some(cp) = self.checkpointer.take() {
            self.checkpointer = Some(Arc::new(Mutex::new(RetainingCheckpointer::new(
                cp, retention,
            ))));
        }
        self
    }

    /// Set the maximum recursion depth before execution aborts.
    pub fn with_recursion_limit(mut self, limit: usize) -> Self {
        self.recursion_limit = limit;
        self
    }

    /// Bound how many FanOut branches execute concurrently.
    ///
    /// Without this, a fan-out polls every branch future at once: a wide fan-out
    /// over rate-limited backends (LLM providers, HTTP APIs) issues all of its
    /// requests simultaneously and gets throttled. `Some(n)` keeps at most `n`
    /// branches in flight and starts the next as soon as one finishes.
    ///
    /// Results are still collected in branch declaration order, so the merge and
    /// the recorded steps do not depend on completion order.
    ///
    /// `0` is treated as "unbounded" and clears any previously set bound.
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = (max_concurrency > 0).then_some(max_concurrency);
        self
    }

    /// Return the configured fan-out concurrency bound, or `None` when branches
    /// are unbounded (the default).
    pub fn max_concurrency(&self) -> Option<usize> {
        self.max_concurrency
    }

    /// Set the node names before which execution should be interrupted.
    pub fn with_interrupt_before(mut self, nodes: Vec<String>) -> Self {
        self.interrupt_before = nodes;
        self
    }

    /// Set the node names after which execution should be interrupted.
    pub fn with_interrupt_after(mut self, nodes: Vec<String>) -> Self {
        self.interrupt_after = nodes;
        self
    }

    /// Return the names of all static nodes, sorted for stable visualization.
    pub fn node_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.nodes.keys().cloned().collect();
        names.sort();
        names
    }

    /// Return the graph's fixed edges.
    pub fn get_edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Return the entry point node name.
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// Return the configured recursion limit.
    pub fn recursion_limit(&self) -> usize {
        self.recursion_limit
    }

    /// Return the nodes that interrupt execution before running.
    pub fn interrupt_before(&self) -> &[String] {
        &self.interrupt_before
    }

    /// Return the nodes that interrupt execution after running.
    pub fn interrupt_after(&self) -> &[String] {
        &self.interrupt_after
    }

    /// Crate-internal: the checkpointer handle currently attached (if any).
    ///
    /// [`crate::subgraph::SubgraphNode`] uses this to wrap a nested graph's
    /// checkpointer in a [`TerritoryCheckpointer`] so the subgraph's checkpoints
    /// live in their own namespaced thread and can never advance (or be confused
    /// with) the parent's checkpoint history.
    pub(crate) fn checkpointer_handle(&self) -> Option<Arc<Mutex<dyn Checkpointer<S> + Send>>> {
        self.checkpointer.clone()
    }

    /// Crate-internal: replace the attached checkpointer handle.
    ///
    /// Used by [`crate::subgraph::SubgraphNode`] to install the territorial
    /// wrapper around the nested graph's checkpointer at construction time
    /// (without wrapping the caller's original graph).
    pub(crate) fn set_checkpointer_handle(
        &mut self,
        checkpointer: Option<Arc<Mutex<dyn Checkpointer<S> + Send>>>,
    ) {
        self.checkpointer = checkpointer;
    }

    /// Crate-internal: record the territory this graph's checkpointer was
    /// wrapped under (used when [`crate::subgraph::SubgraphNode`] installs the
    /// territory wrapper), so checkpoint lookups can recognize their own
    /// namespaced thread.
    pub(crate) fn set_territory(&mut self, namespace: impl Into<String>) {
        self.territory = Some(namespace.into());
    }

    /// Get the last checkpoint state (for interrupt recovery), together with the
    /// recursion budget consumed up to that checkpoint.
    ///
    /// H5: no longer guesses "most recent" from `list()`'s HashMap order + `ids.last()`;
    /// instead the checkpointer's `last()` returns the truly newest checkpoint by
    /// (timestamp, seq).
    pub async fn last_checkpoint_state(&self) -> Option<(S, usize)> {
        if let Some(ref cp) = self.checkpointer {
            let guard = cp.lock().await;
            guard.last().await.ok()?
        } else {
            None
        }
    }

    /// Return a locked handle to the attached checkpointer, or an error when none
    /// is attached (state history / time-travel need one) or it is contended.
    async fn checkpointer_locked(
        &self,
    ) -> GraphResult<tokio::sync::MutexGuard<'_, dyn Checkpointer<S> + Send>> {
        let Some(cp) = &self.checkpointer else {
            return Err(GraphError::CheckpointError(
                "state history / time-travel require a checkpointer (attach one with with_checkpointer)"
                    .to_string(),
            ));
        };
        Ok(cp.lock().await)
    }

    /// State history: every step's checkpoint snapshot, oldest first. This is the
    /// "agent 当时为什么这么决策" inspection primitive — each snapshot exposes the
    /// state, ordering keys, and recursion budget at that point in the run.
    pub async fn get_state_history(&self) -> GraphResult<Vec<CheckpointInfo<S>>> {
        let guard = self.checkpointer_locked().await?;
        guard.snapshots().await
    }

    /// Cursor-paginated [`get_state_history`](Self::get_state_history): up to
    /// `limit` snapshots, oldest-first, starting strictly after `after` (the id
    /// of the last snapshot of the previous page; `None` starts at the oldest).
    /// Use the last returned snapshot's `id` as the next page's cursor. This
    /// bounds memory when a graph has accumulated many checkpoints.
    pub async fn get_state_history_page(
        &self,
        after: Option<&str>,
        limit: usize,
    ) -> GraphResult<Vec<CheckpointInfo<S>>> {
        let guard = self.checkpointer_locked().await?;
        guard.snapshots_page(after, limit).await
    }

    /// Time-travel: fork a fresh execution timeline from an old checkpoint.
    ///
    /// - `checkpoint_id`: the snapshot to branch from (see [`get_state_history`](Self::get_state_history)).
    /// - `continue_at_node`: the node the forked run resumes at — normally the
    ///   `next_node` recorded in the history step immediately after that snapshot.
    /// - `override_state`: optionally replace the snapshot state with new input
    ///   ("改输入、从那条线分叉重跑") before running forward.
    ///
    /// The fork is seeded as a NEW checkpoint so the original history is untouched
    /// (its own lineage), continues counting against the snapshot's recursion
    /// budget, and — because it starts at `continue_at_node` and only runs
    /// FORWARD via `invoke_from_node` — never replays side effects emitted before
    /// the fork point.
    pub async fn fork_from(
        &self,
        checkpoint_id: &str,
        continue_at_node: impl Into<String>,
        override_state: Option<S>,
    ) -> GraphResult<GraphInvocation<S>> {
        let snapshot = {
            let guard = self.checkpointer_locked().await?;
            guard
                .snapshots()
                .await?
                .into_iter()
                .find(|s| s.id == checkpoint_id)
                .ok_or_else(|| {
                    GraphError::CheckpointError(format!("Checkpoint '{checkpoint_id}' not found"))
                })?
        };
        let base_state = override_state.unwrap_or(snapshot.state);

        // Seed a fresh checkpoint so the fork lives in its own lineage, stamped
        // with the snapshot it was forked from (B4: parent_id lineage). Resolve
        // the snapshot's own thread and fork into it: hardcoding DEFAULT_THREAD
        // broke time-travel on thread-bound durable backends (sqlite/postgres/
        // redis), whose `*_threaded` methods assert the bound thread id and
        // would reject a `"default"` fork outright.
        let guard = self.checkpointer_locked().await?;
        let fork_thread = guard
            .checkpoint_lineage(&snapshot.id)
            .await?
            .map(|(thread, _)| thread)
            .unwrap_or_else(|| DEFAULT_THREAD.to_string());
        guard
            .save_fork_threaded(
                Some(&snapshot.id),
                &fork_thread,
                &base_state,
                snapshot.recursion_count,
            )
            .await?;
        drop(guard);

        self.invoke_from_node_with_count(
            continue_at_node.into(),
            base_state,
            snapshot.recursion_count,
            &crate::node::NodeConfig::default(),
            self.recursion_limit,
        )
        .await
    }

    /// Create a resume execution context, resolving the state from either a
    /// specific checkpoint (preferred, see H7) or the last checkpoint when no id
    /// is supplied. interrupted_node may be "node_name" or "after_node_name".
    ///
    /// H7: resume prefers the exact checkpoint that was stamped in the interrupt
    /// payload (`__checkpoint_id`) over `last()`, so a newer save written on some
    /// other path since the interrupt cannot silently drive the resume.
    ///
    /// FA-24: when a stamped `checkpoint_id` is supplied but cannot be resolved
    /// (pruned, refused as another graph's territory, or a backend lookup error),
    /// this returns `None` instead of degrading to the latest checkpoint. The
    /// latest save may belong to a different run/state; applying the human's
    /// decision to it would be wrong. Only the explicit `None` argument — the
    /// documented legacy/subgraph path — reads `last()`.
    pub async fn create_resume_execution(
        &self,
        interrupted_node: &str,
        checkpoint_id: Option<&str>,
    ) -> Option<GraphExecution<S>> {
        let (state, recursion_count) = match checkpoint_id {
            Some(id) => self.resolve_checkpoint_by_id(id).await?,
            None => self.last_checkpoint_state().await?,
        };
        let current = interrupted_node
            .strip_prefix("after_")
            .unwrap_or(interrupted_node);
        Some(GraphExecution {
            state,
            current_node: current.to_string(),
            steps: Vec::new(),
            // M6: resume carries over the recursion budget already consumed before the
            // interrupt, instead of restarting from zero — otherwise repeated
            // interrupt→resume could bypass recursion_limit indefinitely.
            recursion_count,
            interrupted_at: interrupted_node.to_string(),
            pending_interrupt: None,
        })
    }

    /// Resolve the `(state, recursion_count)` of a checkpoint `checkpoint_id`.
    /// The checkpoint is looked up inside its own thread (resolved via
    /// [`Checkpointer::checkpoint_lineage`]); hardcoding [`DEFAULT_THREAD`]
    /// here (H-8, 0.28 audit) returned the wrong thread's checkpoint for
    /// thread-bound durable backends (sqlite/postgres/redis), silently
    /// corrupting the resume. Falls back to the default thread for records
    /// with no lineage. Returns `None` when the id is unknown/pruned or when the
    /// backend lookup fails; callers must NOT substitute the latest checkpoint
    /// for a stamped id (see [`create_resume_execution`](Self::create_resume_execution)).
    async fn resolve_checkpoint_by_id(&self, checkpoint_id: &str) -> Option<(S, usize)> {
        let guard = self.checkpointer_locked().await.ok()?;
        let thread = guard
            .checkpoint_lineage(checkpoint_id)
            .await
            .ok()?
            .map(|(thread, _)| thread)
            .unwrap_or_else(|| crate::checkpointer::DEFAULT_THREAD.to_string());
        // A subgraph's checkpoints live in their own `lc-subgraph::<node>`
        // territory. Unless this graph IS that territory (i.e. we are resolving
        // the nested graph's own checkpoint), refuse it: the state belongs to
        // the nested graph, so a parent must resume from its own checkpoint and
        // let the `SubgraphNode` continue the nested run from this one.
        let own_territory_thread = self
            .territory
            .as_ref()
            .map(|ns| format!("{}::{}", ns, crate::checkpointer::DEFAULT_THREAD));
        if crate::subgraph::is_subgraph_territory(&thread)
            && own_territory_thread.as_deref() != Some(thread.as_str())
        {
            return None;
        }
        guard
            .snapshots_threaded(&thread)
            .await
            .ok()?
            .into_iter()
            .find(|s| s.id == checkpoint_id)
            .map(|s| (s.state, s.recursion_count))
    }

    /// Resume from a runtime interrupt at `interrupted_node`, feeding the
    /// human's `value` back into that node.
    ///
    /// The interrupted node is re-entered (LangGraph-style) and the value is
    /// injected into its `NodeConfig.metadata` under
    /// [`crate::node::INTERRUPT_RESUME_KEY`], so an [`crate::node::InterruptibleNode`]
    /// closure can branch on `Some(decision)` to continue past the suspension
    /// without re-running side effects. Requires a checkpointer with the
    /// checkpoint that was persisted when the interrupt fired.
    ///
    /// NOTE (H7): this legacy form resumes from the *last* checkpoint, because it
    /// receives no interrupt payload. Prefer [`resume_from_interrupt`](Self::resume_from_interrupt),
    /// which takes the payload and resumes the exact checkpoint stamped in it
    /// (`__checkpoint_id`) instead of `last()`.
    pub async fn resume_with_value(
        &self,
        interrupted_node: &str,
        value: serde_json::Value,
    ) -> GraphResult<GraphInvocation<S>> {
        let mut execution = self
            .create_resume_execution(interrupted_node, None)
            .await
            .ok_or_else(|| {
                GraphError::ResumeError(format!(
                    "cannot resume '{}': no checkpoint to resume from (attach a checkpointer)",
                    interrupted_node
                ))
            })?;
        execution.pending_interrupt = Some(PendingInterrupt {
            id: interrupted_node.to_string(),
            value,
            payload: None,
        });
        self.invoke_with_execution(execution).await
    }

    /// Resume from a runtime interrupt, resolving the checkpoint by the id that
    /// was stamped in `payload` as `__checkpoint_id` when the interrupt fired.
    ///
    /// H7: unlike [`resume_with_value`](Self::resume_with_value) — which always
    /// falls back to the *last* checkpoint — this prefers the exact save the
    /// interrupt targeted (`__checkpoint_id`), so a newer checkpoint written by
    /// some other path since the interrupt cannot drive the wrong resume.
    ///
    /// FA-24: if the stamped checkpoint cannot be resolved (pruned, refused, or
    /// a backend lookup error) the resume fails with [`GraphError::ResumeError`]
    /// rather than silently using the latest snapshot, which may belong to an
    /// unrelated run. `payload` is the payload of the
    /// [`GraphError::DynamicInterrupt`] the caller caught; `value` is the human's
    /// decision fed back into the node.
    pub async fn resume_from_interrupt(
        &self,
        interrupted_node: &str,
        payload: &serde_json::Value,
        value: serde_json::Value,
    ) -> GraphResult<GraphInvocation<S>> {
        // A subgraph interrupt carries the SUBGRAPH's checkpoint id under
        // `__checkpoint_id` (see `SubgraphNode`). That id lives in the
        // subgraph's own checkpoint territory and its state is the subgraph's
        // state, not this graph's — resolving it here would resume the parent
        // from the wrong (possibly differently-typed) state. The parent's own
        // checkpoint for this node is the last one it saved before entering the
        // subgraph, so resume from that instead and let the `SubgraphNode`
        // resume the nested run from the stamped subgraph checkpoint.
        let is_subgraph_interrupt = payload
            .get(crate::subgraph::SUBGRAPH_TERRITORY_KEY)
            .is_some();
        if let Some(enclosing) = payload
            .get(crate::subgraph::SUBGRAPH_PARENT_NODE_KEY)
            .and_then(serde_json::Value::as_str)
        {
            if is_subgraph_interrupt && enclosing != interrupted_node {
                return Err(GraphError::ResumeError(
                    "interrupt does not belong to the requested enclosing node".into(),
                ));
            }
        }
        let checkpoint_id = if is_subgraph_interrupt {
            payload
                .get(crate::subgraph::SUBGRAPH_PARENT_CHECKPOINT_KEY)
                .and_then(serde_json::Value::as_str)
        } else {
            payload.get("__checkpoint_id").and_then(|v| v.as_str())
        };
        let mut execution = self
            .create_resume_execution(interrupted_node, checkpoint_id)
            .await
            .ok_or_else(|| {
                let detail = match checkpoint_id {
                    Some(id) => format!(
                        "stamped checkpoint '{id}' could not be resolved (pruned, refused, or lookup failed); refusing to resume from an unrelated latest checkpoint"
                    ),
                    None => "no checkpoint to resume from (attach a checkpointer)".to_string(),
                };
                GraphError::ResumeError(format!("cannot resume '{interrupted_node}': {detail}"))
            })?;
        execution.pending_interrupt = Some(PendingInterrupt {
            id: interrupted_node.to_string(),
            value,
            // Forwarded to the resumed node's config so a `SubgraphNode` can
            // continue the nested run at the exact checkpoint it suspended on
            // (`resume_with_value`, which carries no payload, relies on the
            // node's in-process bookkeeping instead). Only nested-graph
            // interrupts need it; a plain node-resume keeps its metadata
            // unchanged.
            payload: is_subgraph_interrupt.then(|| payload.clone()),
        });
        self.invoke_with_execution(execution).await
    }

    /// Read the exact enclosing state captured for an interrupt.
    ///
    /// A missing or pruned checkpoint is an error; this never falls back to
    /// the latest state. A caller may transform the result before starting a
    /// separate execution for a revised goal.
    pub async fn interrupt_state(
        &self,
        interrupted_node: &str,
        payload: &serde_json::Value,
    ) -> GraphResult<S> {
        let key = if payload
            .get(crate::subgraph::SUBGRAPH_TERRITORY_KEY)
            .is_some()
        {
            crate::subgraph::SUBGRAPH_PARENT_CHECKPOINT_KEY
        } else {
            "__checkpoint_id"
        };
        let checkpoint = payload
            .get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| GraphError::ResumeError("interrupt lacks an exact checkpoint".into()))?;
        self.create_resume_execution(interrupted_node, Some(checkpoint))
            .await
            .map(|execution| execution.state)
            .ok_or_else(|| GraphError::ResumeError("cannot load exact interrupt checkpoint".into()))
    }

    /// Resume a run from a specific checkpoint in a thread, re-entering
    /// `interrupted_node` with the human's `value`.
    ///
    /// This is the thread-aware analogue of [`resume_with_value`](Self::resume_with_value):
    /// instead of always resuming from the *last* checkpoint of the default
    /// thread, it looks up an arbitrary checkpoint by `checkpoint_id` inside
    /// `thread` (via [`Checkpointer::snapshots_threaded`]) and forks a resume
    /// from there. The node is re-entered with `value` injected under
    /// [`crate::node::INTERRUPT_RESUME_KEY`], exactly like
    /// [`resume_with_value`](Self::resume_with_value).
    pub async fn resume_from_checkpoint(
        &self,
        thread: &str,
        checkpoint_id: &str,
        interrupted_node: &str,
        value: serde_json::Value,
    ) -> GraphResult<GraphInvocation<S>> {
        self.resume_from_checkpoint_with_payload(
            thread,
            checkpoint_id,
            interrupted_node,
            value,
            None,
        )
        .await
    }

    pub(crate) async fn resume_from_checkpoint_with_payload(
        &self,
        thread: &str,
        checkpoint_id: &str,
        interrupted_node: &str,
        value: serde_json::Value,
        payload: Option<serde_json::Value>,
    ) -> GraphResult<GraphInvocation<S>> {
        let snapshot = {
            let guard = self.checkpointer_locked().await?;
            guard
                .snapshots_threaded(thread)
                .await?
                .into_iter()
                .find(|s| s.id == checkpoint_id)
                .ok_or_else(|| {
                    GraphError::CheckpointError(format!("Checkpoint '{checkpoint_id}' not found"))
                })?
        };
        let current = interrupted_node
            .strip_prefix("after_")
            .unwrap_or(interrupted_node);
        let execution = GraphExecution {
            state: snapshot.state,
            current_node: current.to_string(),
            steps: Vec::new(),
            recursion_count: snapshot.recursion_count,
            interrupted_at: interrupted_node.to_string(),
            pending_interrupt: Some(PendingInterrupt {
                id: interrupted_node.to_string(),
                value,
                payload,
            }),
        };
        self.invoke_with_execution(execution).await
    }

    pub(super) async fn get_node(&self, name: &str) -> GraphResult<Arc<dyn GraphNode<S>>> {
        if let Some(node) = self.nodes.get(name) {
            return Ok(node.clone());
        }
        if let Some(node) = self.runtime_nodes.read().await.get(name) {
            return Ok(node.clone());
        }
        Err(GraphError::ExecutionError(format!(
            "Node '{}' not found",
            name
        )))
    }

    /// Submit a new task for dynamic planning mid-execution.
    ///
    /// Returns an error instead of silently dropping the task when the inbox
    /// lock is contended (previously a failed `try_lock` swallowed it, so a task
    /// could vanish without any signal).
    pub fn submit_task(&self, description: impl Into<String>) -> Result<(), GraphError> {
        let mut inbox = self.task_inbox.try_lock().map_err(|_| {
            GraphError::ExecutionError(
                "dynamic task inbox is busy; task refused (not silently dropped)".to_string(),
            )
        })?;
        inbox.push(DynamicTask {
            id: uuid::Uuid::new_v4().to_string(),
            description: description.into(),
        });
        Ok(())
    }

    /// Inject a runtime node directly
    pub async fn inject_node(&self, name: &str, node: Arc<dyn GraphNode<S>>) -> GraphResult<()> {
        self.runtime_nodes
            .write()
            .await
            .insert(name.to_string(), node);
        Ok(())
    }

    /// Inject a runtime edge directly
    pub async fn inject_edge(&self, source: &str, target: &str) -> GraphResult<()> {
        self.runtime_edges
            .write()
            .await
            .push(GraphEdge::fixed(source, target));
        Ok(())
    }

    /// Inject a subgraph as a runtime node
    pub async fn inject_subgraph<SubS: StateSchema + 'static>(
        &self,
        name: &str,
        subgraph: CompiledGraph<SubS>,
        input_mapper: impl Fn(&S) -> SubS + Send + Sync + 'static,
        output_mapper: impl Fn(&SubS, &mut S) + Send + Sync + 'static,
    ) -> GraphResult<()> {
        let node = SubgraphNode::new(name, subgraph, input_mapper, output_mapper);
        self.runtime_nodes
            .write()
            .await
            .insert(name.to_string(), Arc::new(node));
        Ok(())
    }
}
