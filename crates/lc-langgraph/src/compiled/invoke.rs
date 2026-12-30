// crates/lc-langgraph/src/compiled/invoke.rs
//! CompiledGraph invoke, invoke_with_execution, resume, and invoke_from_node methods

use super::graph::CompiledGraph;
use super::types::{ExecutionStep, GraphExecution, GraphInvocation, ParallelBranch};
use crate::errors::{GraphError, GraphResult};
use crate::node::{NodeConfig, INTERRUPT_PAYLOAD_KEY, INTERRUPT_RESUME_KEY};
use crate::state::{StateSchema, StateUpdate};
use crate::END;
use lc_shared::decision::{now_ms, DecisionEvent, DecisionKind};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use uuid::Uuid;

impl<S: StateSchema> CompiledGraph<S> {
    /// Resolve the recursion budget a run should use from an optional caller
    /// [`NodeConfig`].
    ///
    /// `0` (what [`NodeConfig::default`] carries) means "the caller imposes no
    /// bound", so the graph's own [`with_recursion_limit`](Self::with_recursion_limit)
    /// applies. A non-zero caller limit is honoured but never *loosens* this
    /// graph's own limit — the tighter of the two wins. This is what makes a
    /// subgraph inherit its parent's budget instead of silently running with its
    /// own, larger one.
    pub(super) fn effective_limit(&self, config: &NodeConfig) -> usize {
        match config.recursion_limit {
            0 => self.recursion_limit,
            caller => caller.min(self.recursion_limit),
        }
    }

    /// Build the [`NodeConfig`] handed to a single node: the caller's `debug`
    /// flag and metadata are forwarded, the resume decision (when resuming) is
    /// layered on top under [`INTERRUPT_RESUME_KEY`], and `limit` is the
    /// effective recursion budget for this run.
    pub(super) fn node_config(
        &self,
        limit: usize,
        base: &NodeConfig,
        resume: Option<&serde_json::Value>,
    ) -> NodeConfig {
        let mut metadata = base.metadata.clone();
        if let Some(value) = resume {
            metadata.insert(INTERRUPT_RESUME_KEY.to_string(), value.clone());
        }
        NodeConfig {
            recursion_limit: limit,
            debug: base.debug,
            metadata,
            stream_writer: None,
        }
    }

    /// AGENT-08: persist a pending-task record immediately before `node` runs.
    ///
    /// This is best-effort crash visibility, not a lock: backends that do not
    /// implement [`Checkpointer::save_pending_task`](crate::checkpointer::Checkpointer::save_pending_task)
    /// (the trait default) simply
    /// no-op. The record is cleared by
    /// [`clear_pending_task_record`](Self::clear_pending_task_record) once the
    /// checkpoint capturing the node's effect is persisted.
    pub(super) async fn save_pending_task_record(
        &self,
        node: &str,
        run_id: &str,
        seq: usize,
    ) -> GraphResult<()> {
        if let Some(ref cp) = self.checkpointer {
            let guard = cp.lock().await;
            let thread = guard.legacy_thread().await;
            guard.save_pending_task(&thread, node, run_id, seq).await?;
        }
        Ok(())
    }

    /// AGENT-08: clear the pending-task record after the checkpoint capturing
    /// the node's effect has been persisted.
    pub(super) async fn clear_pending_task_record(&self, run_id: &str) -> GraphResult<()> {
        if let Some(ref cp) = self.checkpointer {
            let guard = cp.lock().await;
            let thread = guard.legacy_thread().await;
            guard.clear_pending_task(&thread, run_id).await?;
        }
        Ok(())
    }

    /// AGENT-08: at resume time, read any leftover pending-task record and warn
    /// that the recorded node may execute again.
    ///
    /// A record is left behind only when the process died between "node
    /// started" and "checkpoint saved" (or the node requested an interrupt,
    /// which re-enters it on resume). The engine therefore gives an
    /// **at-least-once** guarantee for node bodies, never exactly-once; node
    /// authors should make side effects idempotent when that matters.
    pub(super) async fn warn_pending_task_on_resume(&self, resume_node: &str) -> GraphResult<()> {
        let Some(ref cp) = self.checkpointer else {
            return Ok(());
        };
        let guard = cp.lock().await;
        let thread = guard.legacy_thread().await;
        if let Some(pending) = guard.pending_task(&thread).await? {
            eprintln!(
                "[lc-langgraph] WARNING: pending node '{}' (run {}, seq {}) had not been \
                 checkpointed when resuming '{}' on thread '{}'. It may have partially executed \
                 before the interruption and will execute again: resume is at-least-once, not \
                 exactly-once. Make node side effects idempotent or key them by run id.",
                pending.node, pending.run_id, pending.seq, resume_node, thread
            );
            guard.clear_pending_task(&thread, &pending.run_id).await?;
        }
        Ok(())
    }

    /// Run a single node, translating a runtime [`GraphError::InterruptRequest`]
    /// into a producer-facing [`GraphError::DynamicInterrupt`]. Before surfacing
    /// the interrupt the current state is persisted (when a checkpointer is
    /// attached) so a crash between interrupt and resume cannot lose the run.
    ///
    /// Every execution entry point (`invoke`, `invoke_with_execution`,
    /// `invoke_from_node_with_count`, `invoke_parallel`, `invoke_dynamic`) runs
    /// its nodes through here, so the interrupt contract documented on
    /// [`GraphError::InterruptRequest`] — "the compiled graph converts it into a
    /// `DynamicInterrupt` after persisting a checkpoint" — holds on all of them,
    /// not just the main path.
    pub(super) async fn run_node(
        &self,
        state: &S,
        current_node: &str,
        recursion_count: usize,
        config: NodeConfig,
    ) -> GraphResult<StateUpdate<S>> {
        let node = self.get_node(current_node).await?;
        let result = match node.execute(state, Some(config)).await {
            Err(GraphError::InterruptRequest { ref payload }) => {
                if let Some(ref cp) = self.checkpointer {
                    // H1: a runtime interrupt suspends the CURRENT node before it
                    // completes, so the checkpoint's recursion budget must record the
                    // count of nodes FULLY completed before this suspend — not include
                    // the suspending node (the caller already incremented it). During
                    // `invoke_with_execution` the resume loop increments once more when
                    // re-entering this node, so billing it here too would double-count
                    // (M6: an interrupt→resume cycle must consume the node's budget
                    // exactly once, never twice).
                    let checkpoint_id = cp
                        .lock()
                        .await
                        .save(state, recursion_count.saturating_sub(1))
                        .await?;
                    // B4: stamp the checkpoint the human's decision must resume
                    // from, so a late resume can target this exact save even if
                    // other checkpoints have been written in between.
                    let mut enriched = payload.clone();
                    if let Some(map) = enriched.as_object_mut() {
                        map.insert(
                            "__checkpoint_id".to_string(),
                            serde_json::Value::String(checkpoint_id),
                        );
                    }
                    Err(GraphError::DynamicInterrupt {
                        node: current_node.to_string(),
                        payload: enriched,
                    })
                } else {
                    Err(GraphError::DynamicInterrupt {
                        node: current_node.to_string(),
                        payload: payload.clone(),
                    })
                }
            }
            Err(GraphError::DynamicInterrupt { node, mut payload }) => {
                // A subgraph carries its own exact checkpoint. Save the enclosing
                // node's pre-interrupt state in this graph's namespace as well.
                if payload
                    .get(crate::subgraph::SUBGRAPH_TERRITORY_KEY)
                    .is_some()
                {
                    if let (Some(cp), Some(fields)) = (&self.checkpointer, payload.as_object_mut())
                    {
                        let enclosing = cp
                            .lock()
                            .await
                            .save(state, recursion_count.saturating_sub(1))
                            .await?;
                        fields.insert(
                            crate::subgraph::SUBGRAPH_PARENT_CHECKPOINT_KEY.into(),
                            enclosing.into(),
                        );
                        fields.insert(
                            crate::subgraph::SUBGRAPH_PARENT_NODE_KEY.into(),
                            current_node.into(),
                        );
                    }
                }
                Err(GraphError::DynamicInterrupt { node, payload })
            }
            other => other,
        };

        if let Some(ledger) = &self.decision_ledger {
            let initialized = self
                .decision_seq_initialized
                .get_or_try_init(|| async {
                    let events = ledger.load(&self.decision_run_id).await?;
                    let max_seq = events.iter().map(|event| event.seq).max().unwrap_or(0);
                    self.decision_seq.fetch_max(max_seq, Ordering::Relaxed);
                    Ok::<(), lc_shared::decision::LedgerError>(())
                })
                .await;
            if let Err(error) = initialized {
                log::warn!(
                    target: "lc_langgraph::decision",
                    "could not initialize decision sequence: {error}"
                );
                return result;
            }
            let seq = match ledger
                .next_sequence(
                    &self.decision_run_id,
                    self.decision_seq.load(Ordering::Relaxed),
                )
                .await
            {
                Ok(seq) => seq,
                Err(error) => {
                    log::warn!(
                        target: "lc_langgraph::decision",
                        "could not allocate decision sequence: {error}"
                    );
                    return result;
                }
            };
            self.decision_seq.store(seq, Ordering::Relaxed);
            let kind = match &result {
                Ok(_) => DecisionKind::Stage,
                Err(GraphError::DynamicInterrupt { .. }) => DecisionKind::Interrupt,
                Err(_) => DecisionKind::Error,
            };
            let mut event = DecisionEvent::new(kind)
                .orchestrator("LangGraph")
                .run_id(self.decision_run_id.clone())
                .trace_id(self.decision_trace_id.clone())
                .seq(seq)
                .round(recursion_count)
                .to(current_node.to_string());
            event.step_id = format!("{}#{}", self.decision_run_id, seq);
            event.timestamp_ms = now_ms();
            match &result {
                Err(GraphError::DynamicInterrupt { .. }) => {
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
        result
    }

    /// Run the graph from its entry point with the given input state.
    pub async fn invoke(&self, input: S) -> GraphResult<GraphInvocation<S>> {
        self.invoke_with_config(input, NodeConfig::default()).await
    }

    /// Run the graph from its entry point, seeding every node's [`NodeConfig`]
    /// from `config`.
    ///
    /// This is [`invoke`](Self::invoke) with a caller-supplied context:
    /// `config.metadata` and `config.debug` are forwarded to every node, and a
    /// non-zero `config.recursion_limit` bounds the run — never above this
    /// graph's own limit (see `effective_limit`).
    ///
    /// It is the entry point [`SubgraphNode`](crate::subgraph::SubgraphNode)
    /// uses to hand its parent's context down, so a nested graph sees the same
    /// metadata (including an injected interrupt-resume decision) and cannot
    /// outrun the caller's depth budget.
    pub async fn invoke_with_config(
        &self,
        input: S,
        config: NodeConfig,
    ) -> GraphResult<GraphInvocation<S>> {
        let limit = self.effective_limit(&config);
        let mut state = input;
        let mut current_node = self.entry_point.clone();
        let mut steps: Vec<ExecutionStep> = Vec::new();
        let mut recursion_count = 0;
        // AGENT-08: correlates the pending-task records written during this run.
        let run_id = Uuid::new_v4().to_string();

        if let Some(ref checkpointer) = self.checkpointer {
            let checkpoint_id = checkpointer.lock().await.save(&state, 0).await?;
            steps.push(ExecutionStep::checkpoint(
                checkpoint_id,
                current_node.clone(),
            ));
        }

        loop {
            if current_node == END {
                break;
            }

            // Q3: check the limit BEFORE executing a step. A `loop` with this
            // guard means a graph that legitimately uses exactly `limit` steps
            // and then reaches END is NOT misreported as exceeding the limit
            // (the old `count >= limit` post-check fired at `count == limit`).
            if recursion_count >= limit {
                return Err(GraphError::RecursionLimitReached(limit));
            }

            if self.interrupt_before.contains(&current_node) {
                return Err(GraphError::ExecutionInterrupted(current_node.clone()));
            }

            // 0.22.0 C3 fix: the fan-out source node executes BEFORE branching
            // (previously the fan-out check ran first and the source node was
            // silently skipped). START is a virtual entry — never executed.
            if current_node != crate::START {
                recursion_count += 1;

                // AGENT-08: record the node as pending before its body runs.
                // Left in place if the node errors or requests an interrupt;
                // cleared once the following checkpoint is saved.
                self.save_pending_task_record(&current_node, &run_id, recursion_count)
                    .await?;

                let update = self
                    .run_node(
                        &state,
                        &current_node,
                        recursion_count,
                        self.node_config(limit, &config, None),
                    )
                    .await?;

                if let Some(new_state) = update.update {
                    state = self.default_reducer.reduce(&state, &new_state);
                }

                steps.push(ExecutionStep::node(
                    current_node.clone(),
                    update.metadata.clone(),
                ));

                if self.interrupt_after.contains(&current_node) {
                    // M-15: persist the node's post-run state before interrupting.
                    // Previously the interrupt returned immediately and the next
                    // checkpoint was only written in the next loop iteration, so the
                    // interrupting node's updates (already folded into `state` above)
                    // never reached a checkpoint. A crash-then-rebuild resume ran the
                    // interrupted node a second time (double side effect). This matches
                    // the streaming path (stream.rs), which already persists here.
                    if let Some(ref checkpointer) = self.checkpointer {
                        let checkpoint_id = checkpointer
                            .lock()
                            .await
                            .save(&state, recursion_count)
                            .await?;
                        steps.push(ExecutionStep::checkpoint(
                            checkpoint_id,
                            format!("after_{}", current_node),
                        ));
                    }
                    // AGENT-08: the node's effect is checkpointed, so the
                    // pending record can be cleared.
                    self.clear_pending_task_record(&run_id).await?;
                    return Err(GraphError::ExecutionInterrupted(format!(
                        "after_{}",
                        current_node
                    )));
                }
            }

            // C3 Send: runtime-decided fan-out. The branch count comes from the
            // router's view of the post-node state; branch states are reduced in
            // send declaration order, so the merge is deterministic.
            if let Some((router, join)) = self.send_route(&current_node) {
                recursion_count += 1;
                let sends = router.routes(&state).await?;
                if !sends.is_empty() {
                    let results = self
                        .execute_sends(&sends, &state, recursion_count, limit, &config)
                        .await?;
                    for (index, (send, _)) in results.iter().enumerate() {
                        let mut metadata = HashMap::new();
                        metadata.insert("send_index".to_string(), serde_json::json!(index));
                        metadata.insert("send_node".to_string(), serde_json::json!(send.node));
                        steps.push(ExecutionStep::ParallelNode {
                            branch: send.node.clone(),
                            metadata,
                        });
                    }
                    let base = state.clone();
                    let branches: Vec<ParallelBranch<S>> =
                        results.into_iter().map(|(_send, branch)| branch).collect();
                    state = self.merge_parallel_states(&branches, &base)?;
                }
                if let Some(ref checkpointer) = self.checkpointer {
                    let checkpoint_id = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await?;
                    steps.push(ExecutionStep::checkpoint(checkpoint_id, join.clone()));
                }
                self.clear_pending_task_record(&run_id).await?;
                current_node = join;
                continue;
            }

            // FanOut: after the source node has run, execute all branches in
            // parallel and merge (on top of the pre-fan-out state).
            let fan_out_targets = self.find_fan_out_targets(&current_node).await;
            if let Some(targets) = fan_out_targets {
                recursion_count += 1;
                let mut parallel_branches: Vec<ParallelBranch<S>> = Vec::new();

                // Q6: branches share the main-path recursion budget so the limit
                // cannot be bypassed by fanning out into deep sub-executions.
                // FA-11: they also receive this run's caller config and its
                // effective (caller-bounded) limit.
                let branch_results = self
                    .execute_parallel_branches(&targets, &state, recursion_count, &config, limit)
                    .await?;
                for (name, inv) in branch_results {
                    parallel_branches.push(ParallelBranch {
                        name: name.clone(),
                        final_state: inv.final_state.clone(),
                        steps: inv.steps.clone(),
                    });
                    steps.push(ExecutionStep::ParallelNode {
                        branch: name,
                        metadata: HashMap::new(),
                    });
                }

                let merge_target = self.find_fan_in_target(&targets).await;
                // C3: fold on top of the pre-fan-out main-path state.
                let base = state.clone();
                if let Some(merge_node) = merge_target {
                    state = self.merge_parallel_states(&parallel_branches, &base)?;
                    current_node = merge_node;
                } else {
                    state = self.merge_parallel_states(&parallel_branches, &base)?;
                    current_node = END.to_string();
                }

                if let Some(ref checkpointer) = self.checkpointer {
                    let checkpoint_id = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await?;
                    steps.push(ExecutionStep::checkpoint(
                        checkpoint_id,
                        current_node.clone(),
                    ));
                }
                // AGENT-08: fan-out result is checkpointed.
                self.clear_pending_task_record(&run_id).await?;
                continue;
            }

            let next_node = self.find_next_node(&current_node, &state).await?;

            if let Some(ref checkpointer) = self.checkpointer {
                let checkpoint_id = checkpointer
                    .lock()
                    .await
                    .save(&state, recursion_count)
                    .await?;
                steps.push(ExecutionStep::checkpoint(checkpoint_id, next_node.clone()));
            }

            // AGENT-08: node effect is checkpointed; the pending slot is free.
            self.clear_pending_task_record(&run_id).await?;
            current_node = next_node;
        }

        Ok(GraphInvocation {
            final_state: state,
            steps,
            recursion_count,
        })
    }

    /// Continue execution from a saved [`GraphExecution`] (e.g. after an interrupt).
    ///
    /// # At-least-once resume
    ///
    /// Resuming is **at-least-once**, not exactly-once: if the process died (or
    /// the node requested an interrupt) after a node started but before its
    /// checkpoint was persisted, that node runs again. Checkpointers that
    /// persist a [`PendingTask`](crate::checkpointer::PendingTask) record make
    /// this observable — a warning is logged — but it cannot be undone. Make
    /// node side effects idempotent (or key them by a stable run id) when
    /// duplicate execution would be harmful.
    pub async fn invoke_with_execution(
        &self,
        execution: GraphExecution<S>,
    ) -> GraphResult<GraphInvocation<S>> {
        let mut state = execution.state;
        // A node-requested (runtime) interrupt always re-enters the interrupted
        // node with the human's decision. A compile-time `after_` interrupt skips
        // the node (it already ran) and continues at its successor.
        let rerun_interrupted = execution.pending_interrupt.is_some()
            || !execution.interrupted_at.starts_with("after_");
        let mut steps = execution.steps;
        let mut recursion_count = execution.recursion_count;
        // AGENT-08: correlates the pending-task records written during this run.
        let run_id = Uuid::new_v4().to_string();
        let (mut resume_value, mut resume_payload) = match execution.pending_interrupt {
            Some(pending) => (Some(pending.value), pending.payload),
            None => (None, None),
        };

        let mut current_node = if rerun_interrupted {
            execution.current_node
        } else if let Some(targets) = self.find_fan_out_targets(&execution.current_node).await {
            // after_-interrupt of a fan-out source (B4): the source has already
            // run, so honor the fan-out now — run the branches in parallel,
            // merge, and continue at the fan-in (or END), instead of silently
            // collapsing to the first branch via `find_next_node`.
            recursion_count += 1;
            let branch_results = self
                .execute_parallel_branches(
                    &targets,
                    &state,
                    recursion_count,
                    &NodeConfig::default(),
                    self.recursion_limit,
                )
                .await?;
            let mut parallel_branches: Vec<ParallelBranch<S>> = Vec::new();
            for (name, inv) in branch_results {
                parallel_branches.push(ParallelBranch {
                    name: name.clone(),
                    final_state: inv.final_state.clone(),
                    steps: inv.steps.clone(),
                });
                steps.push(ExecutionStep::ParallelNode {
                    branch: name,
                    metadata: HashMap::new(),
                });
            }
            let base = state.clone();
            state = self.merge_parallel_states(&parallel_branches, &base)?;
            self.find_fan_in_target(&targets)
                .await
                .unwrap_or_else(|| END.to_string())
        } else {
            self.find_next_node(&execution.current_node, &state).await?
        };
        let first_node = current_node.clone();

        // AGENT-08: a pending record still on disk means the previous process
        // died between node start and checkpoint save. Warn that the node may be
        // re-executed (at-least-once) and clear the stale record so later
        // resumes are not warned about it forever.
        self.warn_pending_task_on_resume(&first_node).await?;

        loop {
            if current_node == END {
                break;
            }

            // Q3: check the limit before executing a step (same guard as `invoke`).
            if recursion_count >= self.recursion_limit {
                return Err(GraphError::RecursionLimitReached(self.recursion_limit));
            }

            // H8: `interrupt_before` is re-checked on the SUCCESSOR of an `after_`
            // interrupt — that node has never run, so it must honor a configured
            // before-interrupt exactly like `invoke` does at its loop top. The
            // `first_node` exemption applies ONLY when re-entering a runtime
            // (pending_interrupt) interrupted node, which already passed its
            // before-check once — never for an `after_` continuation into a fresh
            // successor (rerun_interrupted == false).
            if (current_node != first_node || !rerun_interrupted)
                && self.interrupt_before.contains(&current_node)
            {
                return Err(GraphError::ExecutionInterrupted(current_node.clone()));
            }

            recursion_count += 1;

            // Only the resume target node receives the injected decision (and,
            // when the resume carried one, the original interrupt payload — a
            // `SubgraphNode` needs it to resume the nested run at the exact
            // checkpoint that suspended).
            // AGENT-08: record the node as pending before its body runs.
            self.save_pending_task_record(&current_node, &run_id, recursion_count)
                .await?;

            let inject = resume_value.take();
            let mut resume_base = NodeConfig::default();
            if let Some(payload) = resume_payload.take() {
                resume_base
                    .metadata
                    .insert(INTERRUPT_PAYLOAD_KEY.to_string(), payload);
            }
            let update = self
                .run_node(
                    &state,
                    &current_node,
                    recursion_count,
                    self.node_config(self.recursion_limit, &resume_base, inject.as_ref()),
                )
                .await?;

            if let Some(new_state) = update.update {
                state = self.default_reducer.reduce(&state, &new_state);
            }

            steps.push(ExecutionStep::node(
                current_node.clone(),
                update.metadata.clone(),
            ));

            if self.interrupt_after.contains(&current_node) {
                // 0.26.0 P0-3 (H2): persist the node's post-run state before
                // interrupting on the resume / from-node / time-travel paths. The
                // main `invoke` loop (M-15) and streaming already do this; these
                // non-main shared loops previously returned immediately, so the
                // node's folded update never reached a checkpoint and a
                // crash-then-rebuild resume re-ran the interrupted node (double
                // side effect). Mirrors the M-15 pattern.
                if let Some(ref checkpointer) = self.checkpointer {
                    let checkpoint_id = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await?;
                    steps.push(ExecutionStep::checkpoint(
                        checkpoint_id,
                        format!("after_{}", current_node),
                    ));
                }
                // AGENT-08: the node's effect is checkpointed.
                self.clear_pending_task_record(&run_id).await?;
                return Err(GraphError::ExecutionInterrupted(format!(
                    "after_{}",
                    current_node
                )));
            }

            // B4: honor FanOut during a resumed run. The source node has run;
            // execute all branches in parallel, merge, and continue at the
            // fan-in (or END) — same handling as `invoke`.
            let fan_out_targets = self.find_fan_out_targets(&current_node).await;
            if let Some(targets) = fan_out_targets {
                recursion_count += 1;
                let mut parallel_branches: Vec<ParallelBranch<S>> = Vec::new();
                let branch_results = self
                    .execute_parallel_branches(
                        &targets,
                        &state,
                        recursion_count,
                        &NodeConfig::default(),
                        self.recursion_limit,
                    )
                    .await?;
                for (name, inv) in branch_results {
                    parallel_branches.push(ParallelBranch {
                        name: name.clone(),
                        final_state: inv.final_state.clone(),
                        steps: inv.steps.clone(),
                    });
                    steps.push(ExecutionStep::ParallelNode {
                        branch: name,
                        metadata: HashMap::new(),
                    });
                }
                let base = state.clone();
                state = self.merge_parallel_states(&parallel_branches, &base)?;
                let merge_node = self.find_fan_in_target(&targets).await;
                current_node = merge_node.unwrap_or_else(|| END.to_string());

                if let Some(ref checkpointer) = self.checkpointer {
                    let checkpoint_id = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await?;
                    steps.push(ExecutionStep::checkpoint(
                        checkpoint_id,
                        current_node.clone(),
                    ));
                }
                // AGENT-08: fan-out result is checkpointed.
                self.clear_pending_task_record(&run_id).await?;
                continue;
            }

            let next_node = self.find_next_node(&current_node, &state).await?;

            if let Some(ref checkpointer) = self.checkpointer {
                let checkpoint_id = checkpointer
                    .lock()
                    .await
                    .save(&state, recursion_count)
                    .await?;
                steps.push(ExecutionStep::checkpoint(checkpoint_id, next_node.clone()));
            }

            // AGENT-08: node effect is checkpointed; the pending slot is free.
            self.clear_pending_task_record(&run_id).await?;
            current_node = next_node;
        }

        Ok(GraphInvocation {
            final_state: state,
            steps,
            recursion_count,
        })
    }

    /// Resume execution from the given execution context.
    pub async fn resume(&self, execution: GraphExecution<S>) -> GraphResult<GraphInvocation<S>> {
        self.invoke_with_execution(execution).await
    }

    /// Run the graph starting from the given node with the given input state.
    pub async fn invoke_from_node(
        &self,
        start_node: String,
        input: S,
    ) -> GraphResult<GraphInvocation<S>> {
        self.invoke_from_node_with_count(
            start_node,
            input,
            0,
            &NodeConfig::default(),
            self.recursion_limit,
        )
        .await
    }

    /// Like [`invoke_from_node`](Self::invoke_from_node), but continues from an
    /// existing recursion count.
    ///
    /// Q3/Q6: this is the single enforcement point for the recursion limit on
    /// the "start from an arbitrary node" path. Parallel FanOut branches call
    /// this with the main path's current count so their depth stays visible to
    /// the shared `recursion_limit` budget instead of restarting from zero.
    ///
    /// FA-11: `config` (the caller's metadata/debug context) and `limit` (the
    /// caller-bounded effective limit) are threaded through from the invoking
    /// entry point, so static fan-out branches see the same context and budget
    /// as runtime `Send` branches instead of silently falling back to defaults
    /// and the graph's own looser limit.
    ///
    /// AGENT-08 note: this path deliberately does **not** write pending-task
    /// records. It runs inside fan-out branches/forks without an invocation
    /// `run_id` of its own; the top-level `invoke` / `invoke_with_execution` /
    /// `stream` loops (which own a `run_id` and are sequential per thread) do
    /// record them. (Pending records are keyed by `(thread, run_id)` since
    /// FA-96, so concurrent runs no longer overwrite each other's slot.)
    pub(super) async fn invoke_from_node_with_count(
        &self,
        start_node: String,
        input: S,
        mut recursion_count: usize,
        config: &NodeConfig,
        limit: usize,
    ) -> GraphResult<GraphInvocation<S>> {
        let mut state = input;
        let mut current_node = start_node;
        let mut steps: Vec<ExecutionStep> = Vec::new();

        loop {
            if current_node == END {
                break;
            }

            if recursion_count >= limit {
                return Err(GraphError::RecursionLimitReached(limit));
            }

            if self.interrupt_before.contains(&current_node) {
                return Err(GraphError::ExecutionInterrupted(current_node.clone()));
            }

            recursion_count += 1;

            let update = self
                .run_node(
                    &state,
                    &current_node,
                    recursion_count,
                    self.node_config(limit, config, None),
                )
                .await?;

            if let Some(new_state) = update.update {
                state = self.default_reducer.reduce(&state, &new_state);
            }

            steps.push(ExecutionStep::node(
                current_node.clone(),
                update.metadata.clone(),
            ));

            if self.interrupt_after.contains(&current_node) {
                // 0.26.0 P0-3 (H2): persist the node's post-run state before
                // interrupting on the resume / from-node / time-travel paths. The
                // main `invoke` loop (M-15) and streaming already do this; these
                // non-main shared loops previously returned immediately, so the
                // node's folded update never reached a checkpoint and a
                // crash-then-rebuild resume re-ran the interrupted node (double
                // side effect). Mirrors the M-15 pattern.
                if let Some(ref checkpointer) = self.checkpointer {
                    let checkpoint_id = checkpointer
                        .lock()
                        .await
                        .save(&state, recursion_count)
                        .await?;
                    steps.push(ExecutionStep::checkpoint(
                        checkpoint_id,
                        format!("after_{}", current_node),
                    ));
                }
                return Err(GraphError::ExecutionInterrupted(format!(
                    "after_{}",
                    current_node
                )));
            }

            // FA-95: honor runtime `Send` routes on the from-node path too.
            // Previously this loop only knew about static FanOut and ordinary
            // edges, so a resumed/from-node/parallel-branch execution that
            // reached a Send source skipped its dynamic branches (or fell
            // through to ordinary edge resolution). Mirror the main `invoke`
            // dispatch: route, execute every send, merge in declaration order,
            // then continue at the join node.
            if let Some((router, join)) = self.send_route(&current_node) {
                recursion_count += 1;
                let sends = router.routes(&state).await?;
                if !sends.is_empty() {
                    let results = self
                        .execute_sends(&sends, &state, recursion_count, limit, config)
                        .await?;
                    for (index, (send, _)) in results.iter().enumerate() {
                        let mut metadata = HashMap::new();
                        metadata.insert("send_index".to_string(), serde_json::json!(index));
                        metadata.insert("send_node".to_string(), serde_json::json!(send.node));
                        steps.push(ExecutionStep::ParallelNode {
                            branch: send.node.clone(),
                            metadata,
                        });
                    }
                    let base = state.clone();
                    let branches: Vec<ParallelBranch<S>> =
                        results.into_iter().map(|(_send, branch)| branch).collect();
                    state = self.merge_parallel_states(&branches, &base)?;
                }
                current_node = join;
                continue;
            }

            // B4: honor FanOut on the from-node path (used by forks and parallel
            // branches), instead of collapsing to the first branch. Same handling
            // as `invoke`.
            let fan_out_targets = self.find_fan_out_targets(&current_node).await;
            if let Some(targets) = fan_out_targets {
                recursion_count += 1;
                let mut parallel_branches: Vec<ParallelBranch<S>> = Vec::new();
                let branch_results = self
                    .execute_parallel_branches(&targets, &state, recursion_count, config, limit)
                    .await?;
                for (name, inv) in branch_results {
                    parallel_branches.push(ParallelBranch {
                        name: name.clone(),
                        final_state: inv.final_state.clone(),
                        steps: inv.steps.clone(),
                    });
                    steps.push(ExecutionStep::ParallelNode {
                        branch: name,
                        metadata: HashMap::new(),
                    });
                }
                let base = state.clone();
                state = self.merge_parallel_states(&parallel_branches, &base)?;
                let merge_node = self.find_fan_in_target(&targets).await;
                current_node = merge_node.unwrap_or_else(|| END.to_string());
                continue;
            }

            current_node = self.find_next_node(&current_node, &state).await?;
        }

        Ok(GraphInvocation {
            final_state: state,
            steps,
            recursion_count,
        })
    }
}
