// crates/lc-langgraph/src/compiled/stream.rs
//! CompiledGraph stream, find_next_node, find_fan_out_targets,
//! find_fan_in_target, and execute_parallel_branches methods

use super::graph::CompiledGraph;
use super::types::{GraphInvocation, ModeStreamEvent, ParallelBranch, StreamEvent, StreamMode};
use crate::edge::GraphEdge;
use crate::errors::{GraphError, GraphResult};
use crate::graph::END;
use crate::node::NodeConfig;
use crate::state::StateSchema;
use futures_util::future::join_all;
use futures_util::Stream;
use futures_util::StreamExt;
use lc_shared::decision::{now_ms, DecisionEvent, DecisionKind};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use tokio_stream::wrappers::ReceiverStream;

/// Records the streaming node outcome in the graph's decision ledger, matching
/// the events `invoke` writes for the same node.
async fn record_stream_decision<S, T>(
    graph: &CompiledGraph<S>,
    node: &str,
    round: usize,
    result: &Result<T, GraphError>,
) where
    S: StateSchema,
{
    let Some(ledger) = &graph.decision_ledger else {
        return;
    };

    let initialized = graph
        .decision_seq_initialized
        .get_or_try_init(|| async {
            let events = ledger.load(&graph.decision_run_id).await?;
            let max_seq = events.iter().map(|event| event.seq).max().unwrap_or(0);
            graph.decision_seq.fetch_max(max_seq, Ordering::Relaxed);
            Ok::<(), lc_shared::decision::LedgerError>(())
        })
        .await;
    if let Err(error) = initialized {
        log::warn!(
            target: "lc_langgraph::decision",
            "could not initialize decision sequence: {error}"
        );
        return;
    }

    let seq = match ledger
        .next_sequence(
            &graph.decision_run_id,
            graph.decision_seq.load(Ordering::Relaxed),
        )
        .await
    {
        Ok(seq) => seq,
        Err(error) => {
            log::warn!(
                target: "lc_langgraph::decision",
                "could not allocate decision sequence: {error}"
            );
            return;
        }
    };
    graph.decision_seq.store(seq, Ordering::Relaxed);
    let kind = match result {
        Ok(_) => DecisionKind::Stage,
        Err(GraphError::DynamicInterrupt { .. }) | Err(GraphError::InterruptRequest { .. }) => {
            DecisionKind::Interrupt
        }
        Err(_) => DecisionKind::Error,
    };
    let mut event = DecisionEvent::new(kind)
        .orchestrator("LangGraph")
        .run_id(graph.decision_run_id.clone())
        .trace_id(graph.decision_trace_id.clone())
        .seq(seq)
        .round(round)
        .to(node.to_string());
    event.step_id = format!("{}#{}", graph.decision_run_id, seq);
    event.timestamp_ms = now_ms();
    match result {
        Err(GraphError::DynamicInterrupt { .. }) | Err(GraphError::InterruptRequest { .. }) => {
            event = event.reason("node suspended for external input");
        }
        Err(error) => event = event.error(error.to_string()),
        Ok(_) => {}
    }
    if let Err(error) = ledger.append(&event).await {
        log::warn!(
            target: "lc_langgraph::decision",
            "decision ledger append failed: {error}"
        );
    }
}

impl<S: StateSchema + Send + Sync + 'static> CompiledGraph<S> {
    /// Stream graph execution as a true async stream.
    ///
    /// Each `StreamEvent` is emitted as soon as it occurs (node entry,
    /// node completion, state update), enabling real-time consumption.
    ///
    /// This is the preferred streaming API. For the old all-at-once
    /// behavior, use `stream_collected()`.
    pub fn stream(
        &self,
        input: S,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent<S>, GraphError>> + Send>> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);

        let graph = self.clone();
        let body = async move {
            let mut state = input;
            let mut current_node = graph.entry_point.clone();
            let mut recursion_count = 0;
            // AGENT-08: correlates the pending-task records written during this run.
            let run_id = uuid::Uuid::new_v4().to_string();

            if tx
                .send(Ok(StreamEvent::start(state.clone())))
                .await
                .is_err()
            {
                return;
            }

            if let Some(ref checkpointer) = graph.checkpointer {
                match checkpointer.lock().await.save(&state, 0).await {
                    Ok(_) => {}
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                }
            }

            while current_node != END && recursion_count < graph.recursion_limit {
                if graph.interrupt_before.contains(&current_node) {
                    let _ = tx
                        .send(Err(GraphError::ExecutionInterrupted(current_node.clone())))
                        .await;
                    return;
                }

                // 0.22.0 C3 fix: the fan-out source node executes BEFORE
                // branching (previously the stream loop never checked fan-out,
                // so `find_next_node` ran only the first branch and silently
                // dropped the rest). START is virtual — never executed.
                if current_node != crate::START {
                    recursion_count += 1;

                    if tx
                        .send(Ok(StreamEvent::enter_node(
                            current_node.clone(),
                            state.clone(),
                        )))
                        .await
                        .is_err()
                    {
                        return;
                    }

                    let node = match graph.get_node(&current_node).await {
                        Ok(n) => n,
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    };

                    // AGENT-06: nodes receive a writer so an LLM call inside the
                    // node can forward tokens to the graph stream.
                    let (custom_tx, mut custom_rx) =
                        tokio::sync::mpsc::unbounded_channel::<crate::node::CustomStreamItem>();
                    let config = NodeConfig {
                        recursion_limit: graph.recursion_limit,
                        debug: false,
                        metadata: HashMap::new(),
                        stream_writer: Some(crate::node::StreamWriter::new(
                            current_node.clone(),
                            custom_tx,
                        )),
                    };

                    // AGENT-08: record the node as pending before its body runs.
                    // Left in place on error / interrupt; cleared once the
                    // following checkpoint is saved.
                    if let Err(e) = graph
                        .save_pending_task_record(&current_node, &run_id, recursion_count)
                        .await
                    {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }

                    // Scope the node future so its `&state` borrow ends before
                    // the reducer reassigns `state`.
                    let executed = {
                        let mut node_fut = std::pin::pin!(node.execute(&state, Some(config)));
                        let mut custom_open = true;
                        let result = loop {
                            tokio::select! {
                                maybe = custom_rx.recv(), if custom_open => {
                                    match maybe {
                                        Some(crate::node::CustomStreamItem::Token { node, delta }) => {
                                            if tx.send(Ok(StreamEvent::token(node, delta))).await.is_err() {
                                                return;
                                            }
                                        }
                                        Some(crate::node::CustomStreamItem::Custom { node, payload }) => {
                                            if tx.send(Ok(StreamEvent::custom(node, payload))).await.is_err() {
                                                return;
                                            }
                                        }
                                        None => custom_open = false,
                                    }
                                }
                                result = &mut node_fut => break result,
                            }
                        };
                        // C2 fix: a node that emits tokens and then returns can
                        // have those events queued when the future becomes ready;
                        // `select!` may pick the future first. Drain the queue
                        // before leaving so messages/custom events are not lost.
                        while let Ok(item) = custom_rx.try_recv() {
                            match item {
                                crate::node::CustomStreamItem::Token { node, delta } => {
                                    if tx.send(Ok(StreamEvent::token(node, delta))).await.is_err() {
                                        return;
                                    }
                                }
                                crate::node::CustomStreamItem::Custom { node, payload } => {
                                    if tx
                                        .send(Ok(StreamEvent::custom(node, payload)))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                            }
                        }
                        result
                    };

                    record_stream_decision(&graph, &current_node, recursion_count, &executed).await;

                    let update = match executed {
                        Ok(u) => u,
                        // Surface a node-requested interrupt as the caller-facing
                        // error (matching the `invoke` path) instead of leaking the
                        // internal control-flow signal.
                        Err(crate::errors::GraphError::InterruptRequest { ref payload }) => {
                            // M-14: persist the checkpoint and stamp `__checkpoint_id`
                            // before surfacing the interrupt, mirroring the invoke path
                            // (invoke.rs run_node). Streaming interrupts previously
                            // returned without a saved/annotated snapshot, so a crash
                            // between interrupt and `resume_from_interrupt` lost the run
                            // and the resume resolver had no exact checkpoint to target.
                            let payload = if let Some(ref cp) = graph.checkpointer {
                                let checkpoint_id = match cp
                                    .lock()
                                    .await
                                    .save(&state, recursion_count.saturating_sub(1))
                                    .await
                                {
                                    Ok(id) => id,
                                    Err(e) => {
                                        let _ = tx.send(Err(e)).await;
                                        return;
                                    }
                                };
                                let mut enriched = payload.clone();
                                if let Some(map) = enriched.as_object_mut() {
                                    map.insert(
                                        "__checkpoint_id".to_string(),
                                        serde_json::Value::String(checkpoint_id),
                                    );
                                }
                                enriched
                            } else {
                                payload.clone()
                            };
                            let _ = tx
                                .send(Err(crate::errors::GraphError::DynamicInterrupt {
                                    node: current_node.clone(),
                                    payload,
                                }))
                                .await;
                            return;
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    };

                    if tx
                        .send(Ok(StreamEvent::node_complete(
                            current_node.clone(),
                            update.clone(),
                        )))
                        .await
                        .is_err()
                    {
                        return;
                    }

                    if let Some(new_state) = update.update {
                        state = graph.default_reducer.reduce(&state, &new_state);
                        if tx
                            .send(Ok(StreamEvent::state_update(state.clone())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }

                    if graph.interrupt_after.contains(&current_node) {
                        // H2: persist the checkpoint before interrupting (matching the
                        // invoke path) and PROPAGATE the error if the write fails — a
                        // run that cannot checkpoint must not proceed to interrupt as if
                        // it could be resumed.
                        if let Some(ref checkpointer) = graph.checkpointer {
                            if let Err(e) = checkpointer
                                .lock()
                                .await
                                .save(&state, recursion_count)
                                .await
                            {
                                let _ = tx.send(Err(e)).await;
                                return;
                            }
                        }
                        // AGENT-08: the node's effect is checkpointed.
                        if let Err(e) = graph.clear_pending_task_record(&run_id).await {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                        let _ = tx
                            .send(Err(GraphError::ExecutionInterrupted(format!(
                                "after_{}",
                                current_node
                            ))))
                            .await;
                        return;
                    }
                }

                // C3 Send: runtime-decided fan-out. Branch completions and the
                // merged state are emitted; execution then joins.
                if let Some((router, join)) = graph.send_route(&current_node) {
                    recursion_count += 1;
                    let sends = match router.routes(&state).await {
                        Ok(sends) => sends,
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    };
                    if !sends.is_empty() {
                        let results = match graph
                            .execute_sends(
                                &sends,
                                &state,
                                recursion_count,
                                graph.recursion_limit,
                                &NodeConfig::default(),
                            )
                            .await
                        {
                            Ok(results) => results,
                            Err(e) => {
                                let _ = tx.send(Err(e)).await;
                                return;
                            }
                        };
                        for (index, (_send, branch)) in results.iter().enumerate() {
                            let mut metadata = HashMap::new();
                            metadata.insert("send_index".to_string(), serde_json::json!(index));
                            let _ = tx
                                .send(Ok(StreamEvent::node_complete(
                                    branch.name.clone(),
                                    crate::state::StateUpdate {
                                        update: Some(branch.final_state.clone()),
                                        metadata,
                                    },
                                )))
                                .await;
                        }
                        let base = state.clone();
                        let branches: Vec<ParallelBranch<S>> =
                            results.into_iter().map(|(_send, branch)| branch).collect();
                        state = match graph.merge_parallel_states(&branches, &base) {
                            Ok(state) => state,
                            Err(e) => {
                                let _ = tx.send(Err(e)).await;
                                return;
                            }
                        };
                        if tx
                            .send(Ok(StreamEvent::state_update(state.clone())))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    if let Some(ref checkpointer) = graph.checkpointer {
                        if let Err(e) = checkpointer
                            .lock()
                            .await
                            .save(&state, recursion_count)
                            .await
                        {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    }
                    if let Err(e) = graph.clear_pending_task_record(&run_id).await {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                    current_node = join;
                    continue;
                }

                // C3: FanOut interception — same semantics as the invoke path:
                // execute all branches, merge on top of the pre-fan-out state,
                // then continue at the FanIn target (or END).
                let fan_out_targets = graph.find_fan_out_targets(&current_node).await;
                if let Some(targets) = fan_out_targets {
                    recursion_count += 1;
                    let branch_results = match graph
                        .execute_parallel_branches(
                            &targets,
                            &state,
                            recursion_count,
                            &NodeConfig::default(),
                            graph.recursion_limit,
                        )
                        .await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    };
                    let mut parallel_branches: Vec<ParallelBranch<S>> = Vec::new();
                    for (name, inv) in branch_results {
                        parallel_branches.push(ParallelBranch {
                            name: name.clone(),
                            final_state: inv.final_state.clone(),
                            steps: inv.steps.clone(),
                        });
                        let _ = tx
                            .send(Ok(StreamEvent::node_complete(
                                name.clone(),
                                crate::state::StateUpdate {
                                    update: Some(inv.final_state.clone()),
                                    metadata: HashMap::new(),
                                },
                            )))
                            .await;
                    }
                    let base = state.clone();
                    state = match graph.merge_parallel_states(&parallel_branches, &base) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    };
                    if tx
                        .send(Ok(StreamEvent::state_update(state.clone())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    current_node = match graph.find_fan_in_target(&targets).await {
                        Some(merge_node) => merge_node,
                        None => END.to_string(),
                    };
                    if let Some(ref checkpointer) = graph.checkpointer {
                        if let Err(e) = checkpointer
                            .lock()
                            .await
                            .save(&state, recursion_count)
                            .await
                        {
                            let _ = tx.send(Err(e)).await;
                            return;
                        }
                    }
                    // AGENT-08: fan-out result is checkpointed.
                    if let Err(e) = graph.clear_pending_task_record(&run_id).await {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                    continue;
                }

                let next_node = match graph.find_next_node(&current_node, &state).await {
                    Ok(n) => n,
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                };

                if let Some(ref checkpointer) = graph.checkpointer {
                    if let Err(e) = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await
                    {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                }

                // AGENT-08: node effect is checkpointed; the pending slot is free.
                if let Err(e) = graph.clear_pending_task_record(&run_id).await {
                    let _ = tx.send(Err(e)).await;
                    return;
                }
                current_node = next_node;
            }

            // Q3: the loop only exits without reaching END when the recursion
            // limit was hit — report it instead of silently emitting `end`.
            if current_node != END {
                let _ = tx
                    .send(Err(GraphError::RecursionLimitReached(
                        graph.recursion_limit,
                    )))
                    .await;
                return;
            }

            let _ = tx.send(Ok(StreamEvent::end(state))).await;
        };
        spawn_stream_producer(body);

        Box::pin(ReceiverStream::new(rx))
    }

    /// Collect all stream events into a Vec (backward-compatible API).
    ///
    /// This is the old `stream()` behavior. Prefer `stream()` for
    /// real-time consumption.
    pub async fn stream_collected(&self, input: S) -> GraphResult<Vec<StreamEvent<S>>> {
        let mut events = Vec::new();
        let mut stream = self.stream(input);
        while let Some(event) = stream.next().await {
            events.push(event?);
        }
        Ok(events)
    }

    /// Stream only the event kinds selected by `modes` (C2 streaming modes).
    ///
    /// This wraps [`stream`](Self::stream) and tags every kept event with its
    /// [`StreamMode`]:
    ///
    /// - `Values` ← `Start`, `StateUpdate`, `End`;
    /// - `Updates` ← `NodeComplete`;
    /// - `Messages` ← `Token`;
    /// - `Custom` ← `Custom`.
    ///
    /// Errors pass through unchanged and are not filtered by mode. Asking for
    /// the same mode twice does not duplicate events.
    pub fn stream_with_modes(
        &self,
        input: S,
        modes: &[StreamMode],
    ) -> Pin<Box<dyn Stream<Item = Result<ModeStreamEvent<S>, GraphError>> + Send>> {
        let modes = modes.to_vec();
        let stream = self.stream(input);
        Box::pin(stream.filter_map(move |item| {
            let modes = modes.clone();
            async move {
                match item {
                    Err(error) => Some(Err(error)),
                    Ok(event) => {
                        let mapped = match event {
                            StreamEvent::Start(state)
                            | StreamEvent::StateUpdate(state)
                            | StreamEvent::End(state)
                                if modes.contains(&StreamMode::Values) =>
                            {
                                Some(ModeStreamEvent::Values(state))
                            }
                            StreamEvent::NodeComplete(node, update)
                                if modes.contains(&StreamMode::Updates) =>
                            {
                                Some(ModeStreamEvent::Updates { node, update })
                            }
                            StreamEvent::Token(node, delta)
                                if modes.contains(&StreamMode::Messages) =>
                            {
                                Some(ModeStreamEvent::Messages { node, delta })
                            }
                            StreamEvent::Custom(node, payload)
                                if modes.contains(&StreamMode::Custom) =>
                            {
                                Some(ModeStreamEvent::Custom { node, payload })
                            }
                            _ => None,
                        };
                        mapped.map(Ok)
                    }
                }
            }
        }))
    }

    /// Stream a single [`StreamMode`].
    pub fn stream_mode(
        &self,
        input: S,
        mode: StreamMode,
    ) -> Pin<Box<dyn Stream<Item = Result<ModeStreamEvent<S>, GraphError>> + Send>> {
        self.stream_with_modes(input, &[mode])
    }

    /// Collect the selected modes' events (test / batch helper).
    pub async fn stream_modes_collected(
        &self,
        input: S,
        modes: &[StreamMode],
    ) -> GraphResult<Vec<ModeStreamEvent<S>>> {
        let mut events = Vec::new();
        let mut stream = self.stream_with_modes(input, modes);
        while let Some(event) = stream.next().await {
            events.push(event?);
        }
        Ok(events)
    }

    pub(super) async fn find_next_node(&self, current: &str, state: &S) -> GraphResult<String> {
        // 1. Check runtime edges — edge is cloned out of the guard before any .await
        'rt: {
            let edge = {
                let re = self.runtime_edges.read().await;
                match re.iter().find(|e| e.source() == current) {
                    Some(e) => e.clone(),
                    None => break 'rt,
                }
            }; // re dropped here
            match edge {
                GraphEdge::Fixed { target, .. } => return Ok(target),
                GraphEdge::Conditional {
                    router_name,
                    targets,
                    default_target,
                    ..
                } => {
                    let router = self
                        .conditional_routers
                        .get(&router_name)
                        .cloned()
                        .or_else(|| {
                            self.runtime_conditional_routers
                                .try_read()
                                .ok()
                                .and_then(|guard| guard.get(&router_name).cloned())
                        })
                        .ok_or_else(|| {
                            GraphError::ExecutionError(format!(
                                "Router '{}' not found (runtime)",
                                router_name
                            ))
                        })?;
                    let route_key = router.route(state).await?;
                    let target = targets
                        .get(&route_key)
                        .or(default_target.as_ref())
                        .ok_or_else(|| {
                            GraphError::RoutingError(format!(
                                "No target for route '{}' (runtime)",
                                route_key
                            ))
                        })?;
                    return Ok(target.clone());
                }
                GraphEdge::FanOut { targets, .. } => {
                    if targets.is_empty() {
                        return Err(GraphError::RoutingError(
                            "FanOut has no targets (runtime)".to_string(),
                        ));
                    }
                    // B4: never silently collapse a FanOut to its first branch.
                    // Every execution loop (invoke / invoke_with_execution /
                    // invoke_from_node_with_count / stream / parallel)
                    // intercepts FanOut via `find_fan_out_targets` and runs the
                    // branches through `execute_parallel_branches` before this
                    // method is reached, so landing here is a bug — fail loudly.
                    return Err(GraphError::RoutingError(format!(
                        "FanOut edge from '{current}' reached find_next_node; fan-out must be handled by the caller"
                    )));
                }
                GraphEdge::FanIn { .. } => {}
            }
        }

        // 2. Check static edges
        for edge in &self.edges {
            if edge.source() == current {
                match edge {
                    GraphEdge::Fixed { target, .. } => {
                        return Ok(target.clone());
                    }
                    GraphEdge::Conditional {
                        router_name,
                        targets,
                        default_target,
                        ..
                    } => {
                        let router = self
                            .conditional_routers
                            .get(router_name)
                            .cloned()
                            .or_else(|| {
                                self.runtime_conditional_routers
                                    .try_read()
                                    .ok()
                                    .and_then(|guard| guard.get(router_name).cloned())
                            })
                            .ok_or_else(|| {
                                GraphError::ExecutionError(format!(
                                    "Router '{}' not found",
                                    router_name
                                ))
                            })?;

                        let route_key = router.route(state).await?;

                        let target = targets
                            .get(&route_key)
                            .or(default_target.as_ref())
                            .ok_or_else(|| {
                                GraphError::RoutingError(format!(
                                    "No target for route '{}'",
                                    route_key
                                ))
                            })?;

                        return Ok(target.clone());
                    }
                    GraphEdge::FanOut { targets, .. } => {
                        if targets.is_empty() {
                            return Err(GraphError::RoutingError(
                                "FanOut has no targets".to_string(),
                            ));
                        }
                        // B4: never silently collapse a FanOut (see the identical
                        // guard in the runtime-edges branch above).
                        return Err(GraphError::RoutingError(format!(
                            "FanOut edge from '{current}' reached find_next_node; fan-out must be handled by the caller"
                        )));
                    }
                    GraphEdge::FanIn { .. } => {
                        continue;
                    }
                }
            }
        }

        if current == self.entry_point && self.nodes.len() == 1 {
            return Ok(END.to_string());
        }

        // 0.22.0 C3: a FanIn source with no outgoing edge terminates its
        // branch — the parent fan-out loop merges at the FanIn target.
        if self.is_fan_in_source(current).await {
            return Ok(END.to_string());
        }

        Err(GraphError::RoutingError(format!(
            "No outgoing edge from node '{}'",
            current
        )))
    }

    /// Whether `node` is a source of any FanIn edge (runtime or static).
    pub(super) async fn is_fan_in_source(&self, node: &str) -> bool {
        {
            let re = self.runtime_edges.read().await;
            if re.iter().any(|e| {
                matches!(e, GraphEdge::FanIn { sources, .. } if sources.iter().any(|s| s == node))
            }) {
                return true;
            }
        }
        self.edges.iter().any(
            |e| matches!(e, GraphEdge::FanIn { sources, .. } if sources.iter().any(|s| s == node)),
        )
    }

    pub(super) async fn find_fan_out_targets(&self, current: &str) -> Option<Vec<String>> {
        {
            let re = self.runtime_edges.read().await;
            if let Some(GraphEdge::FanOut { targets, .. }) =
                re.iter().find(|e| e.source() == current)
            {
                return Some(targets.clone());
            }
        }
        for edge in &self.edges {
            if edge.source() == current {
                if let GraphEdge::FanOut { targets, .. } = edge {
                    return Some(targets.clone());
                }
            }
        }
        None
    }

    pub(super) async fn find_fan_in_target(&self, sources: &[String]) -> Option<String> {
        {
            let re = self.runtime_edges.read().await;
            // FA-38: inspect EVERY runtime-injected FanIn edge and match its
            // sources. The previous `find` only looked at the first FanIn edge;
            // if that one did not match it fell through to the static edges and
            // missed a later runtime join, terminating the branch early.
            for edge in re.iter() {
                if let GraphEdge::FanIn {
                    sources: edge_sources,
                    target,
                } = edge
                {
                    if edge_sources.iter().all(|s| sources.contains(s)) {
                        return Some(target.clone());
                    }
                }
            }
        }
        for edge in &self.edges {
            if let GraphEdge::FanIn {
                sources: edge_sources,
                target,
            } = edge
            {
                if edge_sources.iter().all(|s| sources.contains(s)) {
                    return Some(target.clone());
                }
            }
        }
        None
    }

    pub(super) async fn execute_parallel_branches(
        &self,
        targets: &[String],
        state: &S,
        recursion_count: usize,
        config: &NodeConfig,
        limit: usize,
    ) -> GraphResult<Vec<(String, GraphInvocation<S>)>> {
        // Q6: branches inherit the main path's recursion count so their depth is
        // charged against the same shared `recursion_limit` budget. A branch that
        // would exceed the limit returns `RecursionLimitReached` and aborts the
        // whole fan-out instead of running unbounded.
        //
        // FA-11: static fan-out branches also inherit the caller's config
        // (metadata/debug) and the caller-bounded limit — the same context the
        // runtime `Send` path passes through `execute_sends` — instead of
        // silently running with `NodeConfig::default()` and the graph's own
        // (possibly looser) limit.
        let futures: Vec<_> = targets
            .iter()
            .filter(|t| *t != END)
            .map(|target| {
                let target = target.clone();
                let state_clone = state.clone();
                let config = config.clone();
                async move {
                    let result = self
                        .invoke_from_node_with_count(
                            target.clone(),
                            state_clone,
                            recursion_count,
                            &config,
                            limit,
                        )
                        .await;
                    result.map(|inv| (target, inv))
                }
            })
            .collect();

        // T2: honour the configured fan-out concurrency bound.
        //
        // `join_all` polls every branch future at once, so a wide fan-out over a
        // rate-limited backend issues all of its requests simultaneously.
        // `buffered(n)` keeps at most `n` in flight and starts the next as one
        // finishes. It yields in INPUT order (unlike `buffer_unordered`), so the
        // branch results — and therefore the field-union merge and the recorded
        // steps — stay identical to the unbounded run.
        let results = match self.max_concurrency {
            Some(limit) => {
                futures_util::stream::iter(futures)
                    .buffered(limit)
                    .collect()
                    .await
            }
            None => join_all(futures).await,
        };

        let mut successful = Vec::new();
        for result in results {
            match result {
                Ok((name, inv)) => successful.push((name, inv)),
                Err(e) => return Err(e),
            }
        }

        Ok(successful)
    }
}

/// Drives `body` using the ambient Tokio runtime when present, otherwise builds
/// a dedicated current-thread runtime and runs it on a background thread.
///
/// `tokio::spawn` panics when called outside a Tokio runtime (e.g. when
/// [`CompiledGraph::stream`] is pumped by a non-Tokio async executor). This
/// helper avoids that crash while keeping the stream honest — events still flow
/// through the shared mpsc channel either way.
fn spawn_stream_producer<F>(body: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        // Inside a Tokio runtime: drive on the runtime's own threads.
        tokio::spawn(body);
    } else {
        // No ambient runtime: run on a fresh current-thread runtime + thread.
        // A failed runtime build is effectively impossible with the `rt`
        // feature (which `tokio::spawn` above already requires), so a dropped
        // producer would leave only an empty stream in that unreachable case.
        let _ = std::thread::Builder::new()
            .name("lc-langgraph-stream".into())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                rt.block_on(body);
            });
    }
}
