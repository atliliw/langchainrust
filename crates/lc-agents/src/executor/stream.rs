// lc-agents/src/executor/stream.rs
//! Streaming execution for [`AgentExecutor`](super::engine::AgentExecutor) — the
//! background event loop behind [`AgentExecutor::stream`].
//!
//! Extracted verbatim from `engine.rs` in v0.23 (T9, zero behavior change): the
//! streaming path runs in a detached `tokio::spawn` task and pushes
//! [`AgentStreamEvent`]s over an mpsc channel; [`AgentEventStream`] cancels the loop
//! cooperatively when the consumer drops the stream. The non-streaming `invoke` path
//! stays in `engine.rs`. **Do not let the two paths diverge** — the gates, hooks and
//! terminal handling here intentionally mirror `run_agent_loop`.

use super::agent_loop::{ensure_tool_call_ids, mark_applied_tool_call, RUN_ID_METADATA_KEY};
use super::budget::{budget_cost_gate, budget_iteration_gate, budget_token_gate, budget_tool_gate};
use super::engine::{build_plan_config, AgentExecutor, MaxIterationsPolicy};
use super::hooks::{run_after_completion_hooks, run_before_completion_hooks};
use super::run_checkpoint::AgentRunState;
use super::semantic_memory::SEMANTIC_MEMORY_INPUT_KEY;
use super::tool_gate::ToolGate;
use super::tools::tool_error_observation;
use super::AgentError;
use crate::hooks::{HookError, StreamAction, StreamId};
use crate::metrics::AgentMetrics;
use crate::streaming::state::AgentStreamEvent;
use crate::types::{AgentAction, AgentFinish, AgentOutput, AgentStep, ToolInput};
use futures_util::Stream;
use lc_callbacks::{semconv::GEN_AI_OPERATION_NAME, CallbackManager, RunTree, RunType};
use lc_core::observability::{MetricsSink, ObsEvent};
use lc_memory::BaseMemory;
use serde_json::json;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Boxed stream of fallible agent events returned by the message-history stream path.
pub type AgentEventResultStream =
    Pin<Box<dyn Stream<Item = Result<AgentStreamEvent, AgentError>> + Send>>;

/// B5: applies each stream hook's `on_stream_chunk` to a token in order.
///
/// Hooks run left-to-right; each sees the token as it stands after the previous
/// hook's `Forward`/`Replace`, or the empty string once a hook has `Filter`ed.
/// Returns `Some(text)` to forward (Forward/Replace content) or `None` when the
/// token was filtered to nothing and must be dropped from the stream.
/// Sends events to the stream consumer with **backpressure**.
///
/// A bounded mpsc sender is used, but an event is never dropped on a slow
/// consumer: `send` waits for capacity instead. Silently discarding events lost
/// text, tool results, or the final answer while the run still reported success.
/// Dropping the stream drops the receiver, which makes `send` return immediately,
/// so an abandoned stream still cannot wedge the producer.
///
/// A consumer that keeps the receiver alive but never polls it used to block
/// the producer forever. Sends are now bounded by [`STREAM_SEND_TIMEOUT`];
/// after it elapses the stream latches closed, signals cancellation, and
/// further sends return immediately. The dropped event also latches
/// [`StreamTx::stalled`], so the receiver ends with one terminal
/// "consumer stalled" error instead of a clean EOF that looks like success.
#[derive(Clone)]
struct StreamTx {
    middleware: Option<Arc<std::sync::Mutex<super::middleware::ActiveMiddleware>>>,
    inner: tokio::sync::mpsc::Sender<Result<AgentStreamEvent, AgentError>>,
    cancel: tokio::sync::watch::Sender<bool>,
    closed: Arc<std::sync::atomic::AtomicBool>,
    /// Set when a send timed out and its event was dropped. Shared with
    /// `AgentEventStream`, which turns the resulting EOF into a terminal error
    /// instead of a clean end of stream.
    stalled: Arc<std::sync::atomic::AtomicBool>,
}

/// How long one event send may wait for a non-polling consumer.
const STREAM_SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

impl StreamTx {
    /// Delivers the event, waiting for capacity when the consumer is slow.
    async fn send(&self, event: Result<AgentStreamEvent, AgentError>) {
        let outcome = match &event {
            Ok(AgentStreamEvent::FinalAnswer { .. }) => Some(super::MiddlewareExit::Completed),
            Ok(AgentStreamEvent::Error { .. }) | Err(_) => Some(super::MiddlewareExit::Failed),
            _ => None,
        };
        if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        match tokio::time::timeout(STREAM_SEND_TIMEOUT, self.inner.send(event)).await {
            Ok(Ok(())) => {
                if let (Some(active), Some(status)) = (&self.middleware, outcome) {
                    active
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .finish(status);
                }
            }
            // Abandoned streams release middleware as Cancelled on drop.
            Ok(Err(_)) => (),
            Err(_) => {
                // The consumer holds the receiver without polling. Stop the agent
                // loop at the next boundary instead of blocking this task forever.
                // The dropped event must not look like a clean end of stream: the
                // receiver latches this flag and emits one terminal error after
                // draining whatever was already buffered.
                self.closed
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.stalled
                    .store(true, std::sync::atomic::Ordering::Release);
                let _ = self.cancel.send(true);
            }
        }
    }
}

fn apply_stream_hooks(
    hooks: &[Arc<dyn crate::hooks::AgentHook>],
    stream: StreamId,
    token: &str,
) -> Option<String> {
    let mut current = token.to_string();
    for hook in hooks {
        match hook.on_stream_chunk_scoped(stream, &current) {
            StreamAction::Forward(text) => current = text,
            StreamAction::Filter => current = String::new(),
            StreamAction::Replace(text) => current = text,
        }
    }
    if current.is_empty() {
        None
    } else {
        Some(current)
    }
}

/// FA-147: filters a complete final answer through the configured stream hooks.
///
/// The per-token `Text` events already run through the hooks, but the terminal
/// `FinalAnswer`, the memory write and the chain/agent callbacks were fed the
/// raw `AgentOutput::Finish` text — so a word a hook had redacted or dropped
/// still leaked through those paths. Re-running the same hook chain over the
/// whole answer produces the filtered text the terminal event must carry.
///
/// `on_stream_end` is drained afterwards: a hook may withhold a trailing
/// sensitive-word prefix (e.g. `sec` for `secret`), and that legitimate text
/// must be appended instead of lost. The hook state is left clean for the next
/// run.
fn filter_final_answer(
    hooks: &[Arc<dyn crate::hooks::AgentHook>],
    stream: StreamId,
    raw: &str,
) -> String {
    let mut content = apply_stream_hooks(hooks, stream, raw).unwrap_or_default();
    if let Some(tail) = finish_stream_hooks(hooks, stream) {
        content.push_str(&tail);
    }
    content
}

/// FA-142: drains each hook's end-of-stream state and clears it.
///
/// A hook may withhold a suffix while it still looks like the start of a
/// sensitive word; at end of stream that suffix must be released instead of
/// being dropped. Each hook's flushed text is passed through the following
/// hooks' `on_stream_chunk_scoped` so multi-hook chains see it exactly as they
/// would have during the run.
fn finish_stream_hooks(
    hooks: &[Arc<dyn crate::hooks::AgentHook>],
    stream: StreamId,
) -> Option<String> {
    let mut pending: Option<String> = None;
    for hook in hooks {
        let current = match pending.take() {
            Some(text) => {
                let forwarded = match hook.on_stream_chunk_scoped(stream, &text) {
                    StreamAction::Forward(t) | StreamAction::Replace(t) => t,
                    StreamAction::Filter => String::new(),
                };
                match hook.on_stream_end_scoped(stream) {
                    Some(tail) => format!("{forwarded}{tail}"),
                    None => forwarded,
                }
            }
            None => hook.on_stream_end_scoped(stream).unwrap_or_default(),
        };
        if !current.is_empty() {
            pending = Some(current);
        }
    }
    pending
}

impl AgentExecutor {
    /// Stream agent execution as a true async stream of events.
    ///
    /// Each step of the agent loop (tool calls, observations, final answer)
    /// is emitted as an `AgentStreamEvent` as soon as it occurs.
    ///
    /// # Error semantics (A9, unified)
    /// The stream item is `Result<AgentStreamEvent, AgentError>`. A terminal
    /// failure — a permission-policy rejection, a tool timeout, a guarded-tool
    /// abort, or budget exhaustion (A-S2 / A-H1) — is delivered as an
    /// `Err(AgentError)`, which terminates the stream. There is no successful
    /// `Ok(AgentStreamEvent::Error { .. })`; that variant exists for infallible
    /// streams (e.g. [`crate::StreamingFunctionCallingAgent`]) and in-band errors.
    ///
    /// # `Text` event granularity (F3, honest)
    ///
    /// `Text` events carry model text, but their granularity depends on the
    /// agent's [`crate::executor::BaseAgent::plan_stream`] implementation:
    ///
    /// * **ReAct and FunctionCalling agents** stream from the model's chat API,
    ///   so `Text` events arrive **per token** — concat them as they come for a
    ///   live word-stream. A function-calling step that calls a tool streams
    ///   back empty model text (tool calls aren't carried in stream chunks);
    ///   such steps fall back to the non-streaming path internally, so no
    ///   phantom empty `Text` is emitted.
    /// * **Other agents** (plan-and-execute without a streaming inner agent, …)
    ///   use the non-streaming default, so the whole final answer arrives as a
    ///   single `Text` event immediately before `FinalAnswer`.
    ///
    /// `ToolStart`/`ToolEnd` events are always emitted per tool call.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let mut stream = executor.stream("What is Rust?".to_string());
    /// while let Some(event) = stream.next().await {
    ///     match event {
    ///         Ok(AgentStreamEvent::ToolStart { name, input }) => { /* show tool call */ }
    ///         Ok(AgentStreamEvent::ToolEnd { name, output }) => { /* show result */ }
    ///         Ok(AgentStreamEvent::Text { content }) => { print!("{}", content); } /* model text */
    ///         Ok(AgentStreamEvent::FinalAnswer { content }) => { /* show answer */ }
    ///         Err(e) => { /* terminal failure — the loop has ended */ }
    ///         _ => {}
    ///     }
    /// }
    /// ```
    pub fn stream(
        &self,
        input: String,
    ) -> Pin<Box<dyn Stream<Item = Result<AgentStreamEvent, AgentError>> + Send>> {
        let scoped = self.clone_for_task();
        scoped.stream_inner(input, None)
    }

    /// Streams one invocation with constraints scoped to that run. Checkpoints
    /// persist the active versions and restore them when this list is omitted.
    pub fn stream_with_task_constraints(
        &self,
        input: String,
        constraints: Vec<crate::executor::TaskConstraint>,
    ) -> Result<AgentEventResultStream, AgentError> {
        let set =
            crate::executor::TaskConstraintSet::new(constraints).map_err(AgentError::Other)?;
        self.stream_with_constraint_set(input, set)
    }

    /// Streams with a run-scoped versioned constraint registry.
    pub fn stream_with_constraint_set(
        &self,
        input: String,
        constraints: crate::executor::TaskConstraintSet,
    ) -> Result<AgentEventResultStream, AgentError> {
        let mut scoped = self.clone_for_task();
        scoped.task_constraints = constraints;
        Ok(scoped.stream_inner(input, None))
    }

    /// Stream an isolated, structured request history through the same agent loop.
    pub fn stream_messages(
        &self,
        messages: Vec<lc_schema::Message>,
    ) -> Result<AgentEventResultStream, AgentError> {
        // Apply the same history cap as the non-streaming path so toggling
        // `stream` does not change which turns reach the model.
        let messages = super::engine::truncate_chat_messages(messages, self.max_chat_messages);
        self.validate_messages(&messages)?;
        let input = messages
            .iter()
            .rev()
            .find(|m| m.message_type == lc_schema::MessageType::Human)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let history =
            serde_json::to_string(&messages).map_err(|e| AgentError::Other(e.to_string()))?;
        Ok(self.stream_inner(input, Some(history)))
    }

    fn stream_inner(
        &self,
        input: String,
        chat_messages: Option<String>,
    ) -> Pin<Box<dyn Stream<Item = Result<AgentStreamEvent, AgentError>> + Send>> {
        if self.requires_workspace_binding() && !self.workspace_bound {
            return match self.for_strict_workspace() {
                Ok(scoped) => scoped.stream_inner(input, chat_messages),
                Err(error) => {
                    let stream: Pin<
                        Box<dyn Stream<Item = Result<AgentStreamEvent, AgentError>> + Send>,
                    > = Box::pin(futures_util::stream::once(async move { Err(error) }));
                    stream
                }
            };
        }
        // 0.20.0 A-H2: dropping the returned stream must stop the background agent
        // loop. Without this, a consumer that stops reading (a client disconnect, an
        // early UI cancel) left the loop running — consuming tool calls and LLM tokens
        // for a listener that is gone. The watch channel is the cancel signal: the loop
        // checks it at iteration / tool boundaries, and the wrapper (`AgentEventStream`)
        // sends `true` on drop.
        let (cancel_tx, mut cancel_rx) = tokio::sync::watch::channel(false);
        let (tx, rx) = tokio::sync::mpsc::channel(32);
        // Sends apply backpressure instead of dropping events; dropping the stream
        // (below) closes the receiver and unblocks the producer immediately.
        let tx = StreamTx {
            middleware: None,
            inner: tx,
            cancel: cancel_tx.clone(),
            closed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            stalled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };

        // P2-2: the streaming path also fails fast — unregistered tools emit one error
        // event before ending.
        if let Err(e) = self
            .validate_tool_registration()
            .and_then(|_| self.validate_budget_pricing())
        {
            let stalled = tx.stalled.clone();
            tokio::spawn(async move {
                let _ = tx.send(Err(e)).await;
            });
            return Box::pin(AgentEventStream {
                inner: tokio_stream::wrappers::ReceiverStream::new(rx),
                cancel: cancel_tx,
                stalled,
                stalled_reported: false,
            });
        }

        // FA-142/FA-116: every run gets a unique id and starts with clean
        // per-stream hook state. A run that ended in an error (or whose stream
        // was dropped) must never leak its withheld suffix into this run, and
        // concurrent runs sharing this executor must not mix their buffers.
        let stream_id = StreamId::next();
        for hook in &self.hooks {
            hook.on_stream_start_scoped(stream_id);
        }

        let agent = self.agent.clone();
        // A11: the stream loop looks tools up by name via the prebuilt index.
        let tools_by_name = self.tools_by_name.clone();
        let max_iterations = self.max_iterations;
        let verbose = self.verbose;
        let tool_timeout = self.tool_timeout;
        let max_concurrency = self.max_concurrency;
        let hooks = self.hooks.clone();
        // B5: the stream path now runs the shared tool gate (hooks + approval +
        // callbacks + tool-level RunTree), so it needs the pieces the gate holds.
        let approval = self.approval.clone();
        let approval_timeout = self.approval_timeout;
        let cancellation_token = self.cancellation_token.clone();
        let tool_policy = self.tool_policy.clone();
        let operation_store = self.operation_store.clone();
        let budget = self.budget.clone();
        let compaction = self.compaction.clone();
        let metrics_store = self.metrics_store.clone();
        let metrics_sink = self.metrics_sink.clone();
        let cost_tracker = self.cost_tracker.clone();
        let on_max_iterations = self.on_max_iterations;
        // 0.22.0 audit fix (H-A1): the stream path previously dropped the
        // cross-cutting capabilities invoke has. Clone callbacks + memory into
        // the spawned task so chain-level callbacks are dispatched, memory
        // history is loaded before the loop and the final answer is saved.
        let callbacks = self.callbacks.clone();
        let memory = self.memory.clone();
        // B4: cloned into the 'static stream task like `memory`; recall runs
        // before the loop, extraction spawns detached from the final answer.
        let semantic_memory = self.semantic_memory.clone();
        // v0.22.1 §S8: copy the A1/A2 toggles so the spawned stream loop reads locals,
        // not `&self` (disjoint capture holds here; referencing `self.` would borrow the
        // whole executor into the `'static` task because `Mutex<dyn BaseMemory>` is invariant).
        let rule_of_two = self.rule_of_two;
        let spotlight_tool_output = self.spotlight_tool_output;

        // B5: converge the stream path onto the shared gate — the same
        // hooks → approval → final-name resolution → execution → callback chain the
        // invoke path uses. Per-stream semaphore caps parallel tools at max_concurrency.
        // 0.34.0: the stream path now persists the same run checkpoints as invoke,
        // so a reliable tool is allowed only when a durable run identity exists.
        let durable_run_identity = self.run_checkpointer.is_some() && self.thread_id.is_some();
        let gate = ToolGate::from_parts(
            tools_by_name,
            hooks.clone(),
            approval,
            approval_timeout,
            cancellation_token,
            tool_policy.clone(),
            callbacks.clone(),
            rule_of_two,
            spotlight_tool_output,
            tool_timeout,
            Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
            operation_store,
            durable_run_identity,
            self.durable_policy.unknown.clone(),
        )
        .with_durable(
            self.durable_journal.clone(),
            self.durable_run_id.clone(),
            self.durable_policy.clone(),
            self.durable_fence,
        )
        .with_governance(self.dispatch_governor(), self.governance_principal.clone())
        .with_effect_ledger(self.effect_ledger.clone(), self.business_fields.clone());

        // 0.34.0: the detached task owns a lightweight clone so it can reuse the
        // invoke loop's checkpoint/recovery methods without borrowing `self`.
        let mut task_executor = self.clone_for_task();
        // This clone belongs to the active stream run. Keep the caller's update
        // handle attached to the same run-scoped registry.
        task_executor.task_constraints = self.task_constraints.clone();

        // The receiver shares the stall latch with the producer: when a send
        // times out, the stream ends with a terminal error, not clean EOF.
        let stalled = tx.stalled.clone();
        // FA-116: constructed before `spawn` so even a task that is dropped
        // before its first poll releases this stream's hook state.
        let hook_guard = StreamHookGuard {
            hooks: hooks.clone(),
            stream: stream_id,
        };
        let producer = async move {
            let mut tx = tx;
            if !task_executor.middleware.is_empty() {
                let admitted = tokio::select! {
                    biased;
                    _ = tx.inner.closed() => return,
                    result = task_executor.enter_middleware(&input, true) => result,
                };
                match admitted {
                    Ok(active) => tx.middleware = Some(Arc::new(std::sync::Mutex::new(active))),
                    Err(err) => {
                        tx.send(Err(err)).await;
                        return;
                    }
                }
            }
            let _boundary = tokio::select! {
                biased;
                _ = cancel_rx.changed() => return,
                guard = Arc::clone(&task_executor.execution_boundary).read_owned() => guard,
            };
            // Normal end, error, cancellation and consumer drop all reach this
            // guard. `on_stream_end_scoped` already removes the slot on the
            // normal path; release is idempotent.
            let _hook_guard = hook_guard;
            let _checkpoint_run = match task_executor.try_checkpoint_run() {
                Ok(guard) => guard,
                Err(error) => {
                    let _ = tx.send(Err(error)).await;
                    return;
                }
            };
            let _file_lock = match task_executor.lock_checkpoint_process().await {
                Ok(guard) => guard,
                Err(error) => {
                    let _ = tx.send(Err(error)).await;
                    return;
                }
            };
            let _workspace_lock = match task_executor.lock_workspace_process().await {
                Ok(guard) => guard,
                Err(error) => {
                    let _ = tx.send(Err(error)).await;
                    return;
                }
            };
            if let Err(error) = task_executor.ensure_workspace_for_checkpointed_execution() {
                let _ = tx.send(Err(error)).await;
                return;
            }
            if let Err(error) = task_executor.inherit_previous_tool_state_for_resume().await {
                let _ = tx.send(Err(error)).await;
                return;
            }
            if let Err(error) = task_executor.mark_workspace_dirty() {
                let _ = tx.send(Err(error)).await;
                return;
            }
            task_executor.publish_active_tool_instances();
            let mut intermediate_steps: Vec<AgentStep> = Vec::new();
            let mut inputs = HashMap::new();
            inputs.insert("input".to_string(), input.clone());
            if let Some(messages) = chat_messages {
                inputs.insert(super::CHAT_MESSAGES_KEY.to_string(), messages);
            }

            // H-A1: chain callbacks / trace parity with invoke — build the root
            // RunTree, dispatch on_chain_start and on_agent_start hooks, and load
            // memory variables into the inputs before the loop.
            //
            // A18: planning-round `on_llm_*` callbacks are now dispatched on this
            // path too — `plan_config` carries the same callbacks + trace linkage
            // (`__lc_parent_run_id` / `__lc_trace_id`) the invoke path stamps, so
            // the provider-built LLM runs are children of this chain root.
            //
            // B5: tool execution on this path goes through the shared `ToolGate`,
            // which creates tool-level RunTree children and dispatches `on_tool_*`
            // callbacks exactly like invoke — the two paths no longer diverge.
            // (RunnableConfig-based trace_id stamping from metadata still does not
            // apply; stream() takes no config.)
            let mut root_run = RunTree::new(
                "AgentExecutor",
                RunType::Chain,
                json!({"input": inputs.get("input").cloned().unwrap_or_default()}),
            );
            // T10: same `invoke_agent` classification as the non-streaming path.
            root_run = root_run.with_metadata(GEN_AI_OPERATION_NAME, json!("invoke_agent"));
            if let Some(ref callbacks) = callbacks {
                for handler in callbacks.handlers() {
                    handler.on_chain_start(&root_run, &root_run.inputs).await;
                }
            }
            let plan_config = build_plan_config(&callbacks, &root_run);
            for hook in &hooks {
                if let Err(e) = hook.on_agent_start(&input) {
                    log::warn!("Hook on_agent_start error: {}", e);
                }
            }

            if let Some(mem) = &memory {
                let memory_guard = tokio::select! {
                    biased;
                    _ = cancel_rx.changed() => return,
                    guard = mem.lock() => guard,
                };
                let variable_keys: Vec<String> = memory_guard
                    .memory_variables()
                    .into_iter()
                    .map(|k| k.to_string())
                    .collect();
                let loaded = tokio::select! {
                    biased;
                    _ = cancel_rx.changed() => return,
                    vars = memory_guard.load_memory_variables(&inputs) => vars,
                };
                drop(memory_guard);
                let loaded = match loaded {
                    Ok(vars) => vars,
                    Err(e) => {
                        // A failed load never started a round. As in invoke,
                        // don't save to a memory we couldn't load.
                        let msg = format!("Failed to load memory: {e}");
                        emit_stream_failure(&callbacks, &mut root_run, &None, &inputs, &msg).await;
                        for hook in &hooks {
                            hook.on_error(&HookError::Other(msg.clone()));
                        }
                        let _ = tx.send(Err(AgentError::Other(msg))).await;
                        return;
                    }
                };
                for key in variable_keys {
                    if let Some(value) = loaded.get(&key) {
                        if let Some(s) = value.as_str() {
                            inputs.insert(key, s.to_string());
                        }
                    }
                }
            }

            // B4: semantic recall, same best-effort semantics as invoke.
            if let Some(hook) = &semantic_memory {
                let recalled = tokio::select! {
                    biased;
                    _ = cancel_rx.changed() => return,
                    block = hook.recall(&input) => block,
                };
                if let Some(block) = recalled {
                    inputs.insert(SEMANTIC_MEMORY_INPUT_KEY.to_string(), block);
                }
            }

            // Budget gate (§4.2): start the stream timer + accumulate metrics (same
            // semantics as the invoke path).
            let loop_start = Instant::now();
            let mut metrics = AgentMetrics::default();

            // 0.34.0: resume the same per-step checkpoint the invoke path uses.
            // Without this a process restart could not correlate reliable
            // operation records by `run_id`, so the gate refuses reliable tools
            // unless a durable run identity is configured.
            let mut start_iteration = 0usize;
            let mut pending_actions: Vec<AgentAction> = Vec::new();
            let mut applied_tool_calls: Vec<String> = Vec::new();
            let mut resumed_run_id: Option<String> = None;
            let mut resumed = false;
            if let (Some(checkpointer), Some(thread)) =
                (&task_executor.run_checkpointer, &task_executor.thread_id)
            {
                // Same-process fallback: a successful run whose checkpoint clear
                // failed must not be resumed from stale state.
                let completed_in_memory = task_executor
                    .completed_threads
                    .lock()
                    .map(|mut threads| threads.remove(thread))
                    .unwrap_or(false);
                if completed_in_memory {
                    if let Err(error) = checkpointer.clear(thread).await {
                        log::warn!(
                            target: "lc_agents::checkpoint",
                            "failed to clear a completed run checkpoint for thread '{thread}': {error}"
                        );
                    }
                } else {
                    match checkpointer.load(thread).await {
                        Ok(Some(state)) if state.completed => {
                            if let Err(error) = checkpointer.clear(thread).await {
                                log::warn!(
                                    target: "lc_agents::checkpoint",
                                    "failed to clear completed run checkpoint for thread '{thread}': {error}"
                                );
                            }
                        }
                        Ok(Some(state)) => {
                            if let Err(error) = task_executor
                                .task_constraints
                                .restore_or_validate(&state.task_constraints)
                            {
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    AgentError::Resume(error),
                                )
                                .await;
                                return;
                            }
                            if state.run_id.is_none() && task_executor.operation_store.is_some() {
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    AgentError::Resume(format!(
                                        "run checkpoint for thread '{thread}' has no run_id; \
                                         reliable execution cannot match its operation records"
                                    )),
                                )
                                .await;
                                return;
                            }
                            if let Some(run_id) = &state.run_id {
                                if !crate::durable::is_valid_run_id(run_id) {
                                    emit_stream_resume_error(
                                        &tx,
                                        &callbacks,
                                        &mut root_run,
                                        &memory,
                                        &inputs,
                                        &hooks,
                                        AgentError::Resume(format!(
                                            "run checkpoint for thread '{thread}' has an invalid \
                                             run_id '{run_id}'; refusing to resume"
                                        )),
                                    )
                                    .await;
                                    return;
                                }
                                resumed_run_id = Some(run_id.clone());
                            }
                            metrics.tool_calls = state.tool_calls;
                            metrics.total_tokens = state.tokens;
                            inputs = state.inputs;
                            intermediate_steps = state.steps;
                            start_iteration = state.iteration;
                            pending_actions = state.pending_actions;
                            applied_tool_calls = state.applied_tool_calls;
                            resumed = true;
                        }
                        Ok(None) => {}
                        // Never restart from scratch on a load failure: the
                        // completed steps may contain side effects.
                        Err(error) => {
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                AgentError::Resume(format!(
                                    "failed to load run checkpoint for thread '{thread}': {error}"
                                )),
                            )
                            .await;
                            return;
                        }
                    }
                }
            }

            if let Err(error) = task_executor.bind_catalog(&mut inputs, resumed) {
                emit_stream_resume_error(
                    &tx,
                    &callbacks,
                    &mut root_run,
                    &memory,
                    &inputs,
                    &hooks,
                    error,
                )
                .await;
                return;
            }
            // The logical run id is the correlation key for reliable operation
            // records. A resumed run keeps the id saved by the original process;
            // a fresh run adopts the root RunTree id.
            if root_run.trace_id.is_none() {
                root_run.trace_id = Some(root_run.id);
            }
            let run_id = task_executor
                .durable_run_id
                .clone()
                .unwrap_or_else(|| resumed_run_id.unwrap_or_else(|| root_run.id.to_string()));
            root_run
                .metadata
                .insert(RUN_ID_METADATA_KEY.to_string(), json!(run_id.clone()));

            // 0.35.0: open the durable record before planning or any side effect.
            let journal_input = inputs.get("input").cloned().unwrap_or_default();
            let created_run = match task_executor
                .durable_begin(&mut root_run, &journal_input)
                .await
            {
                Ok(created) => created,
                Err(error) => {
                    emit_stream_resume_error(
                        &tx,
                        &callbacks,
                        &mut root_run,
                        &memory,
                        &inputs,
                        &hooks,
                        error,
                    )
                    .await;
                    return;
                }
            };

            // 0.35.0: without a checkpoint, the journal is the recovery source.
            // Only a non-terminal run is resumed; a finished run must not replay.
            let mut recovered_output: Option<String> = None;
            if !resumed {
                if let Some(journal) = &task_executor.durable_journal {
                    let events = match journal.events(&run_id).await {
                        Ok(events) => events,
                        Err(error) => {
                            let error =
                                AgentError::Resume(format!("durable journal read failed: {error}"));
                            record_stream_paused(&task_executor, &root_run, &error.to_string())
                                .await;
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }
                    };
                    let readiness = crate::durable::readiness_from_events(&events);
                    if !created_run && !readiness.complete {
                        let error = AgentError::Resume(format!(
                            "durable journal for run '{run_id}' is not recovery-complete: {}",
                            readiness.warnings.join("; ")
                        ));
                        record_stream_paused(&task_executor, &root_run, &error.to_string()).await;
                        emit_stream_resume_error(
                            &tx,
                            &callbacks,
                            &mut root_run,
                            &memory,
                            &inputs,
                            &hooks,
                            error,
                        )
                        .await;
                        return;
                    }
                    let terminal = events.last().is_some_and(|event| {
                        matches!(
                            event.event,
                            crate::durable::RunEventKind::RunFinished { .. }
                                | crate::durable::RunEventKind::RunFailed { .. }
                        )
                    });
                    if !terminal {
                        let mut journal_steps = Vec::new();
                        let mut last_iteration = 0usize;
                        let mut last_plan_actions: Vec<AgentAction> = Vec::new();
                        for event in &events {
                            match &event.event {
                                crate::durable::RunEventKind::StepApplied {
                                    action,
                                    observation,
                                    ..
                                } => {
                                    journal_steps
                                        .push(AgentStep::new(action.clone(), observation.clone()));
                                    mark_applied_tool_call(
                                        &mut applied_tool_calls,
                                        action.tool_call_id.as_deref(),
                                    );
                                }
                                crate::durable::RunEventKind::Plan {
                                    iteration,
                                    actions,
                                    output,
                                } => {
                                    last_iteration = last_iteration.max(*iteration);
                                    last_plan_actions = actions.clone();
                                    if let Some(answer) = output {
                                        recovered_output = Some(answer.clone());
                                    }
                                }
                                _ => {}
                            }
                        }
                        if !journal_steps.is_empty() {
                            intermediate_steps = journal_steps;
                            start_iteration = last_iteration.saturating_add(1);
                        }
                        if !last_plan_actions.is_empty() {
                            match task_executor
                                .resume_pending_actions(
                                    &last_plan_actions,
                                    &root_run,
                                    last_iteration,
                                    &mut intermediate_steps,
                                    &mut metrics,
                                    &mut applied_tool_calls,
                                )
                                .await
                            {
                                Ok(processed) => {
                                    if processed {
                                        start_iteration = last_iteration.saturating_add(1);
                                    }
                                }
                                Err(error) => {
                                    record_stream_paused(
                                        &task_executor,
                                        &root_run,
                                        &error.to_string(),
                                    )
                                    .await;
                                    emit_stream_resume_error(
                                        &tx,
                                        &callbacks,
                                        &mut root_run,
                                        &memory,
                                        &inputs,
                                        &hooks,
                                        error,
                                    )
                                    .await;
                                    return;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(output) = recovered_output {
                task_executor
                    .record_durable_terminal(
                        &root_run,
                        crate::durable::RunEventKind::RunFinished {
                            output: output.clone(),
                            tool_calls: metrics.tool_calls,
                            tokens: metrics.total_tokens,
                        },
                    )
                    .await;
                let _ = tx
                    .send(Ok(AgentStreamEvent::FinalAnswer { content: output }))
                    .await;
                return;
            }

            if resumed {
                // A consumer that already dropped the stream must not start
                // recovery tool calls it will never observe.
                if *cancel_rx.borrow() {
                    record_stream_paused(&task_executor, &root_run, "consumer cancelled").await;
                    return;
                }
                let processed_pending = if pending_actions.is_empty() {
                    false
                } else {
                    match task_executor
                        .resume_pending_actions(
                            &pending_actions,
                            &root_run,
                            start_iteration,
                            &mut intermediate_steps,
                            &mut metrics,
                            &mut applied_tool_calls,
                        )
                        .await
                    {
                        Ok(processed) => processed,
                        Err(error) => {
                            record_stream_paused(&task_executor, &root_run, &error.to_string())
                                .await;
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }
                    }
                };
                let processed_operations = if task_executor.operation_store.is_some() {
                    match task_executor
                        .reconcile_pending_operations(
                            &run_id,
                            &root_run,
                            &mut intermediate_steps,
                            &mut metrics,
                            &mut applied_tool_calls,
                        )
                        .await
                    {
                        Ok(processed) => processed,
                        Err(error) => {
                            record_stream_paused(&task_executor, &root_run, &error.to_string())
                                .await;
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }
                    }
                } else {
                    false
                };
                if processed_pending || processed_operations {
                    // The recovered work belonged to the checkpointed iteration.
                    start_iteration = start_iteration.saturating_add(1);
                }
            }

            // P0-5: the cost gate below reads THIS run's scoped spend keyed by its
            // root run id (the label `build_plan_config` stamps into the planning
            // config). The planning LLM is `Arc`-shared across concurrent runs, so a
            // global baseline delta would fold another run's interleaved spend in.

            for iteration in start_iteration..max_iterations {
                if verbose {
                    log::info!("=== Stream Iteration {} ===", iteration + 1);
                }

                // 0.20.0 A-H2: the consumer dropped the stream → stop before the next
                // plan. Any tool already in flight is allowed to finish (cooperative
                // cancellation), but no new plan / tool starts.
                if *cancel_rx.borrow() {
                    record_stream_paused(&task_executor, &root_run, "consumer cancelled").await;
                    return;
                }

                // AGENT-02 / 0.34.0: persist the completed steps before planning.
                // A crash during the next round then replays only the in-flight
                // step, and a reliable operation can be found by `run_id`.
                if task_executor.run_checkpointer.is_some() && task_executor.thread_id.is_some() {
                    let state = AgentRunState {
                        run_id: Some(run_id.clone()),
                        parent_run_id: None,
                        source_checkpoint_id: None,
                        inputs: inputs.clone(),
                        steps: intermediate_steps.clone(),
                        iteration,
                        tool_calls: metrics.tool_calls,
                        tokens: metrics.total_tokens,
                        completed: false,
                        pending_actions: Vec::new(),
                        applied_tool_calls: applied_tool_calls.clone(),
                        task_constraints: task_executor.task_constraints.snapshot(),
                    };
                    if let Err(error) = task_executor.persist_run_state(&state).await {
                        record_stream_paused(&task_executor, &root_run, &error.to_string()).await;
                        emit_stream_resume_error(
                            &tx,
                            &callbacks,
                            &mut root_run,
                            &memory,
                            &inputs,
                            &hooks,
                            error,
                        )
                        .await;
                        return;
                    }
                    if let Some(capture) = &task_executor.auto_capture {
                        if iteration > 0 && iteration % capture.every_steps.max(1) == 0 {
                            if let Err(error) = task_executor
                                .capture_auto_snapshot(&state, capture, &root_run)
                                .await
                            {
                                record_stream_paused(&task_executor, &root_run, &error.to_string())
                                    .await;
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }
                        }
                    }
                }

                if task_executor
                    .run_control
                    .as_ref()
                    .is_some_and(|control| control.is_pause_requested())
                {
                    if task_executor.run_checkpointer.is_none() {
                        let _ = tx
                            .send(Err(AgentError::Other(
                                "pause requires a run checkpointer so the run can continue"
                                    .to_string(),
                            )))
                            .await;
                        return;
                    }
                    record_stream_paused(
                        &task_executor,
                        &root_run,
                        "pause requested at planning boundary",
                    )
                    .await;
                    let _ = tx
                        .send(Err(AgentError::Paused(
                            "run paused at a planning boundary; call continue_run".to_string(),
                        )))
                        .await;
                    return;
                }

                // Budget gate: iteration-level (iteration count + wall-clock). Over the
                // limit → send Err and stop.
                if let Some(err) =
                    budget_iteration_gate(budget.as_ref(), max_iterations, iteration, loop_start)
                {
                    record_stream_failed(&task_executor, &root_run, &err.to_string()).await;
                    emit_stream_failure(
                        &callbacks,
                        &mut root_run,
                        &memory,
                        &inputs,
                        &err.to_string(),
                    )
                    .await;
                    publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                    let _ = tx.send(Err(err)).await;
                    return;
                }

                // 0.21.0 S6.1: context compaction before planning — same
                // semantics as the invoke path, so the two paths cannot diverge.
                if let Some(config) = &compaction {
                    let tokens = metrics.total_tokens.unwrap_or(0);
                    let (kept, dropped) = config.compact(&intermediate_steps, tokens);
                    if dropped > 0 {
                        log::info!(
                            target: "lc_agents::compaction",
                            "compacted {} of {} steps ({} remain) [stream]",
                            dropped,
                            dropped + kept.len(),
                            kept.len()
                        );
                        intermediate_steps = kept;
                        metrics.compactions += 1;
                    }
                }
                // Constraint validation must happen before any usage record is
                // written; a failure here means no model request.
                let plan_steps = match task_executor.steps_with_constraints(&intermediate_steps) {
                    Ok(steps) => steps,
                    Err(error) => {
                        let msg = error.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(error)).await;
                        return;
                    }
                };
                // 0.36.0: prepare experience first (without usage), so the
                // budget hooks below estimate the final input.
                let planning_run_id = super::agent_loop::current_run_id(&root_run);
                let prepared = if let Some(planner) = task_executor.experience_planner.as_ref() {
                    let context = super::experience_planner::PlanExperienceContext {
                        run_id: &planning_run_id,
                        iteration,
                        steps: &intermediate_steps,
                        inputs: &inputs,
                    };
                    match planner.experience_for_plan(&context).await {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            let msg = error.to_string();
                            record_stream_failed(&task_executor, &root_run, &msg).await;
                            emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                                .await;
                            publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start)
                                .await;
                            let _ = tx.send(Err(AgentError::Other(msg))).await;
                            return;
                        }
                    }
                } else {
                    None
                };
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
                    _ => &inputs,
                };
                // P2-9: rate-limit / quota check before the LLM call, on the
                // final input (experience included).
                let request_id = match run_before_completion_hooks(&hooks, plan_inputs) {
                    Ok(request_id) => request_id,
                    Err(e) => {
                        let msg = e.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(AgentError::Other(msg))).await;
                        return;
                    }
                };
                // Final deadline check before committing usage: preparation and
                // hooks may have consumed the remaining budget, so the request
                // is never sent.
                if let Some(limit) = budget.as_ref().and_then(|config| config.max_duration) {
                    if loop_start.elapsed() >= limit {
                        super::hooks::cancel_completion_hooks(&hooks, request_id);
                        let error =
                            AgentError::BudgetExceeded(crate::executor::BudgetExceeded::Duration {
                                limit,
                                elapsed: loop_start.elapsed(),
                            });
                        let msg = error.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(error)).await;
                        return;
                    }
                }
                // Prepared state: audit what this request intends to use.
                if let (Some(planner), Some(experience)) =
                    (task_executor.experience_planner.as_ref(), &prepared)
                {
                    if let Err(error) = planner
                        .prepare_experience(&planning_run_id, &experience.uses)
                        .await
                    {
                        super::hooks::cancel_completion_hooks(&hooks, request_id);
                        let msg = error.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(AgentError::Other(msg))).await;
                        return;
                    }
                }
                // The prepare write may itself consume the remaining budget.
                if let Some(limit) = budget.as_ref().and_then(|config| config.max_duration) {
                    if loop_start.elapsed() >= limit {
                        super::hooks::cancel_completion_hooks(&hooks, request_id);
                        let error =
                            AgentError::BudgetExceeded(crate::executor::BudgetExceeded::Duration {
                                limit,
                                elapsed: loop_start.elapsed(),
                            });
                        let msg = error.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(error)).await;
                        return;
                    }
                }
                // F3: streaming planning — the agent forwards model text token by token
                // through on_token as Text events. ReAct / FunctionCalling override
                // plan_stream to go through `stream_chat` for a real word-by-word stream;
                // other agents use the default implementation (the whole answer as a
                // single Text event), matching the old path's behavior.
                // Must not shadow the outer tx: the closure's `move` would carry it
                // away, and the ToolStart/FinalAnswer below would no longer be able
                // to use the outer tx.
                let send_tx = tx.clone();
                // B5: stream hooks inspect every token via `on_stream_chunk` and
                // can Forward / Filter / Replace it (the token loop previously
                // skipped these hooks entirely). The closure captures the hooks by
                // Arc clone so it stays 'static.
                let stream_hooks = hooks.clone();
                // The callback receives its own String (F3): the async block owns
                // the token directly instead of borrowing the argument, so the future
                // is 'static and can be cast to a trait object with `as`.
                let mut on_token = move |token: String| {
                    let tx = send_tx.clone();
                    let hooks = stream_hooks.clone();
                    Box::pin(async move {
                        // Filtered tokens are dropped; Forward / Replace are emitted.
                        if let Some(content) = apply_stream_hooks(&hooks, stream_id, &token) {
                            let _ = tx.send(Ok(AgentStreamEvent::Text { content })).await;
                        }
                    }) as Pin<Box<dyn Future<Output = ()> + Send>>
                };
                let plan_future = async {
                    task_executor.check_catalog().await?;
                    // Started is recorded when this future is first polled, i.e.
                    // when the framework actually begins the model request.
                    if let (Some(planner), Some(experience)) =
                        (task_executor.experience_planner.as_ref(), &prepared)
                    {
                        planner
                            .start_experience(&planning_run_id, &experience.uses)
                            .await?;
                    }
                    lc_core::observability::measurement::start_plan();
                    Ok::<_, AgentError>(
                        agent
                            .plan_stream_measured(
                                &plan_steps,
                                plan_inputs,
                                &mut on_token,
                                plan_config.as_ref(),
                            )
                            .await,
                    )
                };
                let bounded_plan = async {
                    if let Some(limit) = budget.as_ref().and_then(|config| config.max_duration) {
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
                    } else {
                        match plan_future.await {
                            Ok(result) => result,
                            Err(error) => (Err(error), None),
                        }
                    }
                };
                // Planning can stall without sending a token, pinning the
                // checkpoint guard and middleware indefinitely. Cancel the
                // future here, leaving in-flight tool execution cooperative.
                let (plan_result, usage) = tokio::select! {
                    biased;
                    _ = cancel_rx.changed() => {
                        super::hooks::cancel_completion_hooks(&hooks, request_id);
                        record_stream_paused(&task_executor, &root_run, "consumer cancelled").await;
                        return;
                    }
                    result = bounded_plan => result,
                };
                // P2-9: accumulate the real token usage after the LLM call (same semantics
                // as plan_cached on the invoke path), including a failed planning round.
                metrics.llm_calls += 1;
                lc_core::observability::measurement::observe_plan(usage.as_ref());
                if let Some(u) = &usage {
                    metrics.add_token_usage(u);
                }
                let mut output = match plan_result {
                    Ok(output) => output,
                    Err(error) => {
                        if let Some(usage) = usage.as_ref() {
                            // The request reached the model; settle the
                            // reservation against the measured usage.
                            let empty = AgentOutput::Finish(AgentFinish::new("", ""));
                            run_after_completion_hooks(&hooks, request_id, &empty, Some(usage));
                        } else {
                            super::hooks::cancel_completion_hooks(&hooks, request_id);
                        }
                        let msg = error.to_string();
                        record_stream_failed(&task_executor, &root_run, &msg).await;
                        emit_stream_failure(&callbacks, &mut root_run, &memory, &inputs, &msg)
                            .await;
                        for hook in &hooks {
                            hook.on_error(&HookError::Other(msg.clone()));
                        }
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(AgentError::Other(msg))).await;
                        return;
                    }
                };
                ensure_tool_call_ids(&mut output, &run_id, iteration);
                run_after_completion_hooks(&hooks, request_id, &output, usage.as_ref());
                if let AgentOutput::Actions(batch) = &output {
                    if let Err(error) = super::agent_loop::validate_batch_ids(batch) {
                        record_stream_failed(&task_executor, &root_run, &error.to_string()).await;
                        emit_stream_failure(
                            &callbacks,
                            &mut root_run,
                            &memory,
                            &inputs,
                            &error.to_string(),
                        )
                        .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        tx.send(Err(error)).await;
                        return;
                    }
                }

                // 0.35.0: record the planning decision before tools run.
                if let Err(error) = task_executor
                    .record_durable_event(
                        &root_run,
                        match &output {
                            AgentOutput::Finish(finish) => crate::durable::RunEventKind::Plan {
                                iteration,
                                actions: Vec::new(),
                                output: Some(finish.output().unwrap_or("").to_string()),
                            },
                            AgentOutput::Action(action) => crate::durable::RunEventKind::Plan {
                                iteration,
                                actions: vec![action.clone()],
                                output: None,
                            },
                            AgentOutput::Actions(actions) => crate::durable::RunEventKind::Plan {
                                iteration,
                                actions: actions.clone(),
                                output: None,
                            },
                        },
                    )
                    .await
                {
                    emit_stream_resume_error(
                        &tx,
                        &callbacks,
                        &mut root_run,
                        &memory,
                        &inputs,
                        &hooks,
                        error,
                    )
                    .await;
                    return;
                }
                // Budget gate: cumulative tokens after the LLM call. Over the limit →
                // send Err and stop.
                if let Some(err) = budget_token_gate(budget.as_ref(), &metrics) {
                    record_stream_failed(&task_executor, &root_run, &err.to_string()).await;
                    emit_stream_failure(
                        &callbacks,
                        &mut root_run,
                        &memory,
                        &inputs,
                        &err.to_string(),
                    )
                    .await;
                    publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                    let _ = tx.send(Err(err)).await;
                    return;
                }
                // B3 (0.22.4): cumulative USD spend gate, same semantics as invoke.
                // P0-5: gated on THIS run's scoped spend (root run id), so concurrent
                // runs sharing the tracker never bleed spend into each other's budget.
                if let Some(tracker) = &cost_tracker {
                    let scope = root_run.id.to_string();
                    if let Some(err) =
                        budget_cost_gate(budget.as_ref(), tracker.run_cost_usd(&scope).await)
                    {
                        record_stream_failed(&task_executor, &root_run, &err.to_string()).await;
                        emit_stream_failure(
                            &callbacks,
                            &mut root_run,
                            &memory,
                            &inputs,
                            &err.to_string(),
                        )
                        .await;
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Err(err)).await;
                        return;
                    }
                }

                match output {
                    AgentOutput::Finish(finish) => {
                        let raw = finish.output().unwrap_or("").to_string();
                        // FA-142: release any suffix the stream hooks had to withhold
                        // (it is only a potential word prefix) before the terminal event.
                        let streamed_tail = finish_stream_hooks(&hooks, stream_id);
                        // FA-147: the terminal answer, memory and callbacks must see the
                        // same hook-filtered text the `Text` events carried; building them
                        // from the raw `finish.output()` leaked filtered content.
                        let content = filter_final_answer(&hooks, stream_id, &raw);
                        // H-A1: memory save on the final answer, same as invoke's
                        // post-answer save_context. A save failure only warns — it
                        // must not mask a successfully finished stream.
                        if let Some(memory) = &memory {
                            let mut outputs = HashMap::new();
                            outputs.insert("output".to_string(), content.clone());
                            if let Err(e) =
                                memory.lock().await.save_context(&inputs, &outputs).await
                            {
                                log::warn!("failed to save final answer to memory [stream]: {e}");
                            }
                        }
                        // B4: detached fact extraction, same as invoke.
                        if let Some(hook) = &semantic_memory {
                            hook.spawn_extraction(input.clone(), content.clone());
                        }

                        root_run.end(json!({"output": content.clone()}));
                        if let Some(ref callbacks) = callbacks {
                            if let Some(ref outputs) = root_run.outputs {
                                for handler in callbacks.handlers() {
                                    handler.on_chain_end(&root_run, outputs).await;
                                }
                            }
                        }
                        for hook in &hooks {
                            if let Err(e) = hook.on_agent_end(&content) {
                                log::warn!("Hook on_agent_end error: {}", e);
                            }
                        }
                        task_executor
                            .record_durable_terminal(
                                &root_run,
                                crate::durable::RunEventKind::RunFinished {
                                    output: content.clone(),
                                    tool_calls: metrics.tool_calls,
                                    tokens: metrics.total_tokens,
                                },
                            )
                            .await;
                        complete_stream_run_checkpoint(&task_executor, &metrics).await;
                        // P1-8 streaming fusion: the model text was already emitted piece
                        // by piece by plan_stream through on_token (Text events); here
                        // only the FinalAnswer terminal event is sent — the full answer is
                        // not repeated.
                        // FA-142: emit the suffix withheld during streaming (it is
                        // only a potential word prefix) before the terminal event.
                        if let Some(flushed) = streamed_tail {
                            let _ = tx
                                .send(Ok(AgentStreamEvent::Text { content: flushed }))
                                .await;
                        }
                        publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                        let _ = tx.send(Ok(AgentStreamEvent::FinalAnswer { content })).await;
                        return;
                    }

                    AgentOutput::Action(action) => {
                        // 0.22.0 audit fix (H-A5): the ReAct parse-repair pseudo-tool
                        // is not a real tool — feed its message back as the
                        // observation so the model can retry (standard ReAct repair
                        // loop), matching the invoke path.
                        if action.tool == crate::react::agent::PARSE_ERROR_TOOL {
                            let observation = match &action.tool_input {
                                ToolInput::String { value } => value.clone(),
                                ToolInput::Object { value } => value.to_string(),
                            };
                            if verbose {
                                log::info!("Parse repair observation: {}", observation);
                            }
                            let applied_id = action.tool_call_id.clone();
                            intermediate_steps.push(AgentStep::new(action, observation));
                            mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                            continue;
                        }
                        // P2-9: the streaming path also enforces the tool permission
                        // policy.
                        if let Some(policy) = &tool_policy {
                            if let Err(e) = policy.check(&action.tool) {
                                let msg = e.to_string();
                                if e.is_resume() {
                                    record_stream_paused(&task_executor, &root_run, &msg).await;
                                } else {
                                    record_stream_failed(&task_executor, &root_run, &msg).await;
                                }
                                emit_stream_failure(
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &msg,
                                )
                                .await;
                                publish_metrics(
                                    &metrics,
                                    &metrics_store,
                                    &metrics_sink,
                                    loop_start,
                                )
                                .await;
                                let _ = tx.send(Err(AgentError::Other(msg))).await;
                                return;
                            }
                        }
                        let tool_name = action.tool.clone();
                        let tool_input_str = match &action.tool_input {
                            ToolInput::String { value: s } => s.clone(),
                            ToolInput::Object { value: v } => {
                                serde_json::to_string(v).unwrap_or_default()
                            }
                        };

                        // A11: the budget gate runs **before** `ToolStart` is emitted.
                        // Previously the gate ran after, so a rejection left an orphan
                        // `ToolStart` with no matching `ToolEnd`/error. Order now mirrors
                        // the invoke path: reject first, emit the start event only when
                        // the call is actually allowed. H2: `metrics.tool_calls` is
                        // executed-only (no pre-increment), so a denied / not-found call
                        // never trips the gate prematurely.
                        if let Some(err) = budget_tool_gate(budget.as_ref(), &metrics, loop_start) {
                            record_stream_failed(&task_executor, &root_run, &err.to_string()).await;
                            emit_stream_failure(
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &err.to_string(),
                            )
                            .await;
                            publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start)
                                .await;
                            let _ = tx.send(Err(err)).await;
                            return;
                        }

                        // Persist the planned action before it can create an
                        // external effect. Recovery replays this exact batch
                        // instead of asking the model for a new tool-call id.
                        if task_executor.run_checkpointer.is_some()
                            && task_executor.thread_id.is_some()
                        {
                            let state = AgentRunState {
                                run_id: Some(run_id.clone()),
                                parent_run_id: None,
                                source_checkpoint_id: None,
                                inputs: inputs.clone(),
                                steps: intermediate_steps.clone(),
                                iteration,
                                tool_calls: metrics.tool_calls,
                                tokens: metrics.total_tokens,
                                completed: false,
                                pending_actions: vec![action.clone()],
                                applied_tool_calls: applied_tool_calls.clone(),
                                task_constraints: task_executor.task_constraints.snapshot(),
                            };
                            if let Err(error) = task_executor.persist_run_state(&state).await {
                                record_stream_paused(&task_executor, &root_run, &error.to_string())
                                    .await;
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }
                        }

                        if let Err(error) = task_executor
                            .record_durable_event(
                                &root_run,
                                crate::durable::RunEventKind::ToolStarted {
                                    tool_call_id: action.tool_call_id.clone(),
                                    tool: tool_name.clone(),
                                    input: tool_input_str.clone(),
                                },
                            )
                            .await
                        {
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }

                        let _ = tx
                            .send(Ok(AgentStreamEvent::ToolStart {
                                name: tool_name.clone(),
                                input: tool_input_str.clone(),
                            }))
                            .await;

                        // 0.20.0 A-H2: dropped mid-iteration → do not start a new tool.
                        if *cancel_rx.borrow() {
                            record_stream_paused(&task_executor, &root_run, "consumer cancelled")
                                .await;
                            return;
                        }

                        // Execute the tool. A tool **execution** failure becomes a soft observation fed
                        // back to the loop (S3.1) so the agent can recover; so, since
                        // stage-G G1, does a hallucinated / unregistered name
                        // (`ToolNotFound`) — a `[Tool not found: …]` observation,
                        // matching the parallel path (0.20.0 A-H3) so the two cannot
                        // diverge. Framework guardrails that reject the call *before*
                        // execution (`ControlAbort` handoff/depth guard, permission
                        // policy, hook `Reject`, input serialization) end the stream
                        // hard, matching the non-streaming invoke path.
                        // B5: single tool goes through the shared gate (hooks → approval ·
                        // final-name resolution → execution → callbacks). On the single
                        // path an approval **Deny** is a soft observation the model can
                        // re-plan around (same as invoke); only a framework guardrail
                        // error ends the stream hard.
                        let (observation, executed) = match gate
                            .clone()
                            .with_iteration(iteration)
                            .execute_one(&action, &root_run, None, None)
                            .await
                        {
                            Ok(outcome) => {
                                let executed = outcome.executed();
                                (outcome.into_observation(), executed)
                            }
                            Err(e @ AgentError::ToolExecutionError(_)) => {
                                // The tool ran and failed: it consumes a
                                // max_tool_calls slot (parallel path parity).
                                (tool_error_observation(&e), true)
                            }
                            Err(AgentError::ToolNotFound(name)) => {
                                (format!("[Tool not found: {name}]"), false)
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                if e.is_resume() {
                                    record_stream_paused(&task_executor, &root_run, &msg).await;
                                } else {
                                    record_stream_failed(&task_executor, &root_run, &msg).await;
                                }
                                emit_stream_failure(
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &msg,
                                )
                                .await;
                                publish_metrics(
                                    &metrics,
                                    &metrics_store,
                                    &metrics_sink,
                                    loop_start,
                                )
                                .await;
                                let _ = tx.send(Err(AgentError::Other(msg))).await;
                                return;
                            }
                        };

                        if let Err(error) = task_executor
                            .record_durable_event(
                                &root_run,
                                crate::durable::RunEventKind::ToolFinished {
                                    tool_call_id: action.tool_call_id.clone(),
                                    tool: tool_name.clone(),
                                    outcome: super::agent_loop::classify_tool_observation(
                                        &observation,
                                    ),
                                    observation: Some(observation.clone()),
                                    error: None,
                                },
                            )
                            .await
                        {
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }

                        // stage-G G6 / H2: count only a real execution (typed outcome;
                        // tool output cannot spoof it).
                        if executed {
                            metrics.tool_calls += 1;
                        }

                        let _ = tx
                            .send(Ok(AgentStreamEvent::ToolEnd {
                                name: tool_name,
                                output: observation.clone(),
                            }))
                            .await;

                        if let Err(error) = task_executor
                            .record_durable_event(
                                &root_run,
                                crate::durable::RunEventKind::StepApplied {
                                    action: action.clone(),
                                    observation: observation.clone(),
                                    executed,
                                },
                            )
                            .await
                        {
                            emit_stream_resume_error(
                                &tx,
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &hooks,
                                error,
                            )
                            .await;
                            return;
                        }

                        let applied_id = action.tool_call_id.clone();
                        intermediate_steps.push(AgentStep::new(action, observation));
                        mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                    }

                    AgentOutput::Actions(actions) => {
                        // P2-9: parallel tools also pass the permission policy first.
                        if let Some(policy) = &tool_policy {
                            for action in &actions {
                                if let Err(e) = policy.check(&action.tool) {
                                    let msg = e.to_string();
                                    record_stream_failed(&task_executor, &root_run, &msg).await;
                                    emit_stream_failure(
                                        &callbacks,
                                        &mut root_run,
                                        &memory,
                                        &inputs,
                                        &msg,
                                    )
                                    .await;
                                    publish_metrics(
                                        &metrics,
                                        &metrics_store,
                                        &metrics_sink,
                                        loop_start,
                                    )
                                    .await;
                                    let _ = tx.send(Err(AgentError::Other(msg))).await;
                                    return;
                                }
                            }
                        }
                        // A11: budget gate runs **before** any `ToolStart` is emitted for the
                        // batch, so a rejection leaves no orphan start events. H2:
                        // `metrics.tool_calls` is executed-only (no pre-increment), so a
                        // batch whose denied / not-found members would be refunded does
                        // not trip the gate before anything runs.
                        if let Some(err) = budget_tool_gate(budget.as_ref(), &metrics, loop_start) {
                            record_stream_failed(&task_executor, &root_run, &err.to_string()).await;
                            emit_stream_failure(
                                &callbacks,
                                &mut root_run,
                                &memory,
                                &inputs,
                                &err.to_string(),
                            )
                            .await;
                            publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start)
                                .await;
                            let _ = tx.send(Err(err)).await;
                            return;
                        }

                        // Persist the whole batch before any member starts, so a
                        // crash after only some operation records exist still
                        // resumes every planned action.
                        if task_executor.run_checkpointer.is_some()
                            && task_executor.thread_id.is_some()
                        {
                            let state = AgentRunState {
                                run_id: Some(run_id.clone()),
                                parent_run_id: None,
                                source_checkpoint_id: None,
                                inputs: inputs.clone(),
                                steps: intermediate_steps.clone(),
                                iteration,
                                tool_calls: metrics.tool_calls,
                                tokens: metrics.total_tokens,
                                completed: false,
                                pending_actions: actions.clone(),
                                applied_tool_calls: applied_tool_calls.clone(),
                                task_constraints: task_executor.task_constraints.snapshot(),
                            };
                            if let Err(error) = task_executor.persist_run_state(&state).await {
                                record_stream_paused(&task_executor, &root_run, &error.to_string())
                                    .await;
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }
                        }

                        for action in &actions {
                            let tool_name = action.tool.clone();
                            let tool_input_str = match &action.tool_input {
                                ToolInput::String { value: s } => s.clone(),
                                ToolInput::Object { value: v } => {
                                    serde_json::to_string(v).unwrap_or_default()
                                }
                            };

                            if let Err(error) = task_executor
                                .record_durable_event(
                                    &root_run,
                                    crate::durable::RunEventKind::ToolStarted {
                                        tool_call_id: action.tool_call_id.clone(),
                                        tool: tool_name.clone(),
                                        input: tool_input_str.clone(),
                                    },
                                )
                                .await
                            {
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }

                            let _ = tx
                                .send(Ok(AgentStreamEvent::ToolStart {
                                    name: tool_name.clone(),
                                    input: tool_input_str,
                                }))
                                .await;
                        }

                        // 0.20.0 A-H2: dropped mid-iteration → do not start a new batch.
                        if *cancel_rx.borrow() {
                            record_stream_paused(&task_executor, &root_run, "consumer cancelled")
                                .await;
                            return;
                        }

                        let (observations, executed) = match gate
                            .clone()
                            .with_iteration(iteration)
                            .execute_many(
                                &actions,
                                &root_run,
                                budget.as_ref(),
                                loop_start,
                                metrics.tool_calls,
                            )
                            .await
                        {
                            Ok(pair) => pair,
                            // A-H1 (0.20.0) / B5: a framework guardrail in any one tool
                            // of the batch ends the stream hard (batch aborted, matching
                            // invoke-parallel). Tool-execution failures / unknown names
                            // were already converted to ordered observations inside the
                            // helper.
                            // stage-G G4: the batch has already emitted a `ToolStart` for
                            // every action — close each with a `ToolEnd` (marked aborted)
                            // so consumers never see an orphaned Start before the hard
                            // error.
                            Err(e) => {
                                let msg = e.to_string();
                                for action in &actions {
                                    let _ = tx
                                        .send(Ok(AgentStreamEvent::ToolEnd {
                                            name: action.tool.clone(),
                                            output: format!("[batch aborted: {msg}]"),
                                        }))
                                        .await;
                                }
                                if e.is_resume() {
                                    record_stream_paused(&task_executor, &root_run, &msg).await;
                                } else {
                                    record_stream_failed(&task_executor, &root_run, &msg).await;
                                }
                                emit_stream_failure(
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &msg,
                                )
                                .await;
                                publish_metrics(
                                    &metrics,
                                    &metrics_store,
                                    &metrics_sink,
                                    loop_start,
                                )
                                .await;
                                let _ = tx.send(Err(AgentError::Other(msg))).await;
                                return;
                            }
                        };

                        // Typed executed count from the gate; no string sniffing.
                        metrics.tool_calls += executed;

                        // zip 第二参数收 IntoIterator,去掉多余 .into_iter()
                        // (stable clippy::useless_conversion)。
                        for (action, observation) in actions.into_iter().zip(observations) {
                            let _ = tx
                                .send(Ok(AgentStreamEvent::ToolEnd {
                                    name: action.tool.clone(),
                                    output: observation.clone(),
                                }))
                                .await;

                            let outcome =
                                super::agent_loop::classify_tool_observation(&observation);
                            if let Err(error) = task_executor
                                .record_durable_event(
                                    &root_run,
                                    crate::durable::RunEventKind::ToolFinished {
                                        tool_call_id: action.tool_call_id.clone(),
                                        tool: action.tool.clone(),
                                        outcome,
                                        observation: Some(observation.clone()),
                                        error: None,
                                    },
                                )
                                .await
                            {
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }
                            if let Err(error) = task_executor
                                .record_durable_event(
                                    &root_run,
                                    crate::durable::RunEventKind::StepApplied {
                                        action: action.clone(),
                                        observation: observation.clone(),
                                        executed: outcome == crate::durable::ToolOutcome::Ok,
                                    },
                                )
                                .await
                            {
                                emit_stream_resume_error(
                                    &tx,
                                    &callbacks,
                                    &mut root_run,
                                    &memory,
                                    &inputs,
                                    &hooks,
                                    error,
                                )
                                .await;
                                return;
                            }

                            let applied_id = action.tool_call_id.clone();
                            intermediate_steps.push(AgentStep::new(action, observation));
                            mark_applied_tool_call(&mut applied_tool_calls, applied_id.as_deref());
                        }
                    }
                }
            }
            // 0.22.0 C4 fix: the iteration cap is a failure by default —
            // surface `MaxIterationsReached` on the stream instead of streaming
            // a placeholder that looks like a real answer.
            log::warn!(
                "agent reached max iterations; policy: {:?}",
                on_max_iterations
            );
            if on_max_iterations == MaxIterationsPolicy::Error {
                task_executor
                    .record_durable_terminal(
                        &root_run,
                        crate::durable::RunEventKind::RunFailed {
                            error: "max iterations reached".to_string(),
                        },
                    )
                    .await;
                emit_stream_failure(
                    &callbacks,
                    &mut root_run,
                    &memory,
                    &inputs,
                    "max iterations reached",
                )
                .await;
                publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
                let _ = tx.send(Err(AgentError::MaxIterationsReached)).await;
                return;
            }
            // Legacy placeholder policy: the stopped response is treated as a final
            // answer — run the H-A1 terminal path (memory save + chain end) too.
            let finish = agent.return_stopped_response(&intermediate_steps);
            let raw = finish.output().unwrap_or("").to_string();
            // FA-142: release the end-of-stream suffix of any withholding hook.
            let streamed_tail = finish_stream_hooks(&hooks, stream_id);
            // FA-147: the placeholder answer is a terminal `FinalAnswer` too, so it
            // must not bypass the stream hooks either.
            let content = filter_final_answer(&hooks, stream_id, &raw);
            if let Some(memory) = &memory {
                let mut outputs = HashMap::new();
                outputs.insert("output".to_string(), content.clone());
                if let Err(e) = memory.lock().await.save_context(&inputs, &outputs).await {
                    log::warn!("failed to save final answer to memory [stream]: {e}");
                }
            }
            // B4: detached fact extraction, same as invoke.
            if let Some(hook) = &semantic_memory {
                hook.spawn_extraction(input.clone(), content.clone());
            }
            root_run.end(json!({"output": content.clone()}));
            if let Some(ref callbacks) = callbacks {
                if let Some(ref outputs) = root_run.outputs {
                    for handler in callbacks.handlers() {
                        handler.on_chain_end(&root_run, outputs).await;
                    }
                }
            }
            for hook in &hooks {
                if let Err(e) = hook.on_agent_end(&content) {
                    log::warn!("Hook on_agent_end error: {}", e);
                }
            }
            // FA-142: release the end-of-stream suffix of any withholding hook.
            if let Some(flushed) = streamed_tail {
                let _ = tx
                    .send(Ok(AgentStreamEvent::Text { content: flushed }))
                    .await;
            }
            task_executor
                .record_durable_terminal(
                    &root_run,
                    crate::durable::RunEventKind::RunFinished {
                        output: content.clone(),
                        tool_calls: metrics.tool_calls,
                        tokens: metrics.total_tokens,
                    },
                )
                .await;
            complete_stream_run_checkpoint(&task_executor, &metrics).await;
            publish_metrics(&metrics, &metrics_store, &metrics_sink, loop_start).await;
            let _ = tx.send(Ok(AgentStreamEvent::FinalAnswer { content })).await;
        };
        tokio::spawn(lc_core::observability::measurement::inherit_measurement(
            producer,
        ));

        Box::pin(AgentEventStream {
            inner: tokio_stream::wrappers::ReceiverStream::new(rx),
            cancel: cancel_tx,
            stalled,
            stalled_reported: false,
        })
    }
}

/// FA-116: releases a streaming run's hook state when the background task
/// exits, regardless of whether it finished, errored, was cancelled or the
/// consumer dropped the stream. On the normal path `on_stream_end_scoped`
/// has already removed the slot, so this is idempotent.
struct StreamHookGuard {
    hooks: Vec<Arc<dyn crate::hooks::AgentHook>>,
    stream: StreamId,
}

impl Drop for StreamHookGuard {
    fn drop(&mut self) {
        for hook in &self.hooks {
            hook.on_stream_abandoned_scoped(self.stream);
        }
    }
}

/// Stream wrapper returned by [`AgentExecutor::stream`]: cancels the background agent
/// loop when the consumer drops the stream (0.20.0 A-H2). A dropped stream means the
/// listener is gone — the loop must stop burning tool calls and LLM tokens instead of
/// running the remaining iterations invisibly.
struct AgentEventStream {
    /// The live event channel.
    inner: tokio_stream::wrappers::ReceiverStream<Result<AgentStreamEvent, AgentError>>,
    /// Set to `true` on drop; the loop observes it via `cancel_rx` at iteration / tool
    /// boundaries and stops cooperatively (letting any in-flight tool finish).
    cancel: tokio::sync::watch::Sender<bool>,
    /// Latched by the producer when a send timed out and dropped its event.
    stalled: Arc<std::sync::atomic::AtomicBool>,
    /// Whether the terminal stall error has already been emitted (once).
    stalled_reported: bool,
}

impl Stream for AgentEventStream {
    type Item = Result<AgentStreamEvent, AgentError>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            std::task::Poll::Ready(Some(item)) => std::task::Poll::Ready(Some(item)),
            std::task::Poll::Ready(None) => {
                // A producer that timed out dropped an event: after draining the
                // buffered items the consumer must see one terminal error, never
                // a clean EOF without a final answer.
                if !self.stalled_reported && self.stalled.load(std::sync::atomic::Ordering::Acquire)
                {
                    self.stalled_reported = true;
                    return std::task::Poll::Ready(Some(Err(AgentError::Other(
                        "stream consumer stalled; event dropped".to_string(),
                    ))));
                }
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl Drop for AgentEventStream {
    fn drop(&mut self) {
        let _ = self.cancel.send(true);
    }
}

/// Reports a resume/recovery failure on the stream and ends it with the original
/// error. Used before the loop starts, when there are no tool events to close.
async fn emit_stream_resume_error(
    tx: &StreamTx,
    callbacks: &Option<Arc<CallbackManager>>,
    root_run: &mut RunTree,
    memory: &Option<Arc<tokio::sync::Mutex<dyn BaseMemory>>>,
    inputs: &HashMap<String, String>,
    hooks: &[Arc<dyn crate::hooks::AgentHook>],
    error: AgentError,
) {
    let message = error.to_string();
    emit_stream_failure(callbacks, root_run, memory, inputs, &message).await;
    for hook in hooks {
        hook.on_error(&HookError::Other(message.clone()));
    }
    let _ = tx.send(Err(error)).await;
}

/// Records a terminal failure on the durable journal, best-effort.
async fn record_stream_failed(executor: &AgentExecutor, root_run: &RunTree, message: &str) {
    executor
        .record_durable_terminal(
            root_run,
            crate::durable::RunEventKind::RunFailed {
                error: message.to_string(),
            },
        )
        .await;
}

/// Records a terminal pause on the durable journal, best-effort.
async fn record_stream_paused(executor: &AgentExecutor, root_run: &RunTree, reason: &str) {
    executor
        .record_durable_terminal(
            root_run,
            crate::durable::RunEventKind::RunPaused {
                reason: reason.to_string(),
            },
        )
        .await;
}

/// 0.22.0 audit fix (H-A1): dispatches the chain-error callbacks on the stream
/// path, mirroring invoke's `on_chain_error` handling. Best-effort — never
/// fails, only marks the root run as errored first.
///
/// 0.26.0 §1.8 (F7 / H-A9): **every** terminal error return on the stream path
/// funnels through here, so this is the single choke point that also persists
/// the errored round to memory — aligning the stream path with invoke's
/// `engine.rs` error-save contract. The user's input is written back (empty
/// assistant slot) so a crashed round is not lost to the next round; the raw
/// error text is never stored as assistant output (H-A9). A save failure only
/// warns and never masks the original error.
async fn emit_stream_failure(
    callbacks: &Option<Arc<CallbackManager>>,
    root_run: &mut RunTree,
    memory: &Option<Arc<tokio::sync::Mutex<dyn BaseMemory>>>,
    inputs: &HashMap<String, String>,
    message: &str,
) {
    root_run.end_with_error(message.to_string());
    if let Some(callbacks) = callbacks {
        for handler in callbacks.handlers() {
            handler.on_chain_error(root_run, message).await;
        }
    }
    save_errored_round_to_memory(memory, inputs).await;
}

/// F7 / H-A9 (0.26.0 §1.8): persists the errored round to memory — the user's
/// input is saved with an **empty assistant slot**, matching the invoke path
/// (`engine.rs` errored-round branch). Assistant text is left out deliberately
/// so framework error noise can never be mistaken for real assistant reasoning.
/// Best-effort: a save failure only warns, never masks the original error.
async fn save_errored_round_to_memory(
    memory: &Option<Arc<tokio::sync::Mutex<dyn BaseMemory>>>,
    inputs: &HashMap<String, String>,
) {
    if let Some(memory) = memory {
        let mut outputs = HashMap::new();
        outputs.insert("output".to_string(), String::new());
        if let Err(e) = memory.lock().await.save_context(inputs, &outputs).await {
            log::warn!("failed to save errored round to memory [stream]: {e}");
        }
    }
}

/// Marks a successfully finished stream run as completed in the run checkpoint.
///
/// Mirrors the invoke path: insert the in-process completion marker first, then
/// write a persisted `completed` marker, then clear. A crash between these
/// steps can therefore never make the next run replay a finished conversation.
async fn complete_stream_run_checkpoint(executor: &AgentExecutor, metrics: &AgentMetrics) {
    let _ = executor.mark_workspace_dirty();
    let (Some(checkpointer), Some(thread)) = (&executor.run_checkpointer, &executor.thread_id)
    else {
        return;
    };
    if let Ok(mut threads) = executor.completed_threads.lock() {
        threads.insert(thread.clone());
    }
    let finished = AgentRunState {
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
        task_constraints: Vec::new(),
    };
    if let Err(error) = checkpointer.save(thread, &finished).await {
        log::warn!(
            target: "lc_agents::checkpoint",
            "failed to mark stream run checkpoint completed for thread '{thread}': {error}"
        );
    }
    if let Err(error) = checkpointer.clear(thread).await {
        log::warn!(
            target: "lc_agents::checkpoint",
            "failed to clear stream run checkpoint for thread '{thread}': {error}"
        );
    }
}

/// Publishes `AgentMetrics` at the end of a stream (aligned with the invoke path):
/// clone → fill duration → audit log → write `metrics_store`.
///
/// **Ordering constraint (race)**: the stream closure runs in `tokio::spawn`, so every
/// termination path must **`publish_metrics` before `tx.send(terminal event)`** —
/// otherwise a consumer that checks `last_metrics()` immediately after draining the
/// stream may read `None` (the event arrived but the write has not happened yet).
async fn publish_metrics(
    metrics: &AgentMetrics,
    metrics_store: &Arc<Mutex<Option<AgentMetrics>>>,
    metrics_sink: &Option<Arc<dyn MetricsSink>>,
    started: Instant,
) {
    let mut m = metrics.clone();
    m.duration = started.elapsed();
    m.log_summary();
    if let Ok(mut guard) = metrics_store.lock() {
        *guard = Some(m.clone());
    }
    if let Some(sink) = metrics_sink {
        let evt = ObsEvent::AgentMetrics(m);
        if let Err(e) = sink.export(&evt).await {
            log::warn!(target: "lc_agents::metrics", "agent metrics export failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use std::time::Duration;

    /// FA-142: the executor's end-of-stream path must return a hook's withheld
    /// suffix (so the caller can emit it) and leave no state for the next run.
    #[test]
    fn finish_stream_hooks_flushes_withheld_suffix() {
        let hook: Arc<dyn crate::hooks::AgentHook> =
            Arc::new(crate::hooks::ContentFilterHook::new(vec![
                "secret".to_string()
            ]));
        let hooks = vec![hook];
        let stream = StreamId::next();
        // "my sec" forwards "my " and withholds "sec".
        assert_eq!(
            apply_stream_hooks(&hooks, stream, "my sec").as_deref(),
            Some("my ")
        );
        assert_eq!(finish_stream_hooks(&hooks, stream).as_deref(), Some("sec"));
        // A second completion is empty: the buffer was cleared.
        assert_eq!(finish_stream_hooks(&hooks, stream), None);
    }

    /// FA-147: the terminal answer is filtered by the configured stream hooks,
    /// so the redacted text — not the raw model output — reaches the consumer.
    #[test]
    fn final_answer_is_filtered_by_stream_hooks() {
        let hook: Arc<dyn crate::hooks::AgentHook> =
            Arc::new(crate::hooks::ContentFilterHook::new(vec![
                "secret".to_string()
            ]));
        let hooks = vec![hook];
        let stream = StreamId::next();
        assert_eq!(
            filter_final_answer(&hooks, stream, "my secret value"),
            "my [REDACTED] value"
        );
    }

    /// FA-147: a final answer ending in a sensitive-word prefix is withheld by
    /// the hook and then flushed, so legitimate trailing text is not lost.
    #[test]
    fn final_answer_flushes_a_withheld_suffix() {
        let hook: Arc<dyn crate::hooks::AgentHook> =
            Arc::new(crate::hooks::ContentFilterHook::new(vec![
                "secret".to_string()
            ]));
        let hooks = vec![hook];
        let stream = StreamId::next();
        assert_eq!(filter_final_answer(&hooks, stream, "sec"), "sec");
        // The filter state is clean afterwards (the next run starts fresh).
        assert_eq!(finish_stream_hooks(&hooks, stream), None);
    }

    /// FA-147: in drop-token mode the whole terminal answer is suppressed when
    /// it contains sensitive content — fail closed rather than leak.
    #[test]
    fn final_answer_in_drop_mode_fails_closed() {
        let hook: Arc<dyn crate::hooks::AgentHook> = Arc::new(
            crate::hooks::ContentFilterHook::new(vec!["secret".to_string()]).with_drop_token(true),
        );
        let hooks = vec![hook];
        let stream = StreamId::next();
        assert_eq!(filter_final_answer(&hooks, stream, "my secret"), "");
    }

    #[tokio::test]
    async fn framework_extension_disconnected_final_does_not_report_success() {
        use super::super::{middleware::ActiveMiddleware, MiddlewareExit};
        let (inner, rx) = tokio::sync::mpsc::channel(1);
        let (cancel, _) = tokio::sync::watch::channel(false);
        let (report, outcome) = tokio::sync::oneshot::channel();
        let guard =
            ActiveMiddleware::for_test(Box::new(move |status| report.send(status).unwrap()));
        let tx = StreamTx {
            middleware: Some(Arc::new(std::sync::Mutex::new(guard))),
            inner,
            cancel,
            closed: Arc::new(false.into()),
            stalled: Arc::new(false.into()),
        };
        drop(rx);
        tx.send(Ok(AgentStreamEvent::FinalAnswer {
            content: "done".into(),
        }))
        .await;
        drop(tx);
        assert_eq!(outcome.await.unwrap(), MiddlewareExit::Cancelled);
    }

    /// A dropped consumer must not wedge the producer: `send` fails immediately
    /// once the receiver is gone (the no-drop guarantee does not reintroduce the
    /// old hang).
    #[tokio::test]
    async fn stream_send_returns_when_consumer_drops() {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<AgentStreamEvent, AgentError>>(8);
        let (cancel, _cancel_rx) = tokio::sync::watch::channel(false);
        let tx = StreamTx {
            middleware: None,
            inner: tx,
            cancel,
            closed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            stalled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        drop(rx);

        let producer = tokio::spawn(async move {
            for _ in 0..100 {
                tx.send(Ok(AgentStreamEvent::Text {
                    content: "x".to_string(),
                }))
                .await;
            }
        });

        let done = tokio::time::timeout(Duration::from_secs(3), producer).await;
        assert!(
            done.is_ok(),
            "producer blocked after the consumer dropped the stream"
        );
    }

    /// FA-03: once a send times out and drops its event, draining the buffered
    /// channel must end with one terminal error — not a clean EOF that looks
    /// like a finished run without a final answer.
    #[tokio::test]
    async fn stalled_stream_ends_with_terminal_error_not_clean_eof() {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<AgentStreamEvent, AgentError>>(8);
        let (cancel, _cancel_rx) = tokio::sync::watch::channel(false);
        let stalled = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut stream = AgentEventStream {
            inner: tokio_stream::wrappers::ReceiverStream::new(rx),
            cancel,
            stalled,
            stalled_reported: false,
        };
        // Close the producer side: the receiver drains to EOF.
        tx.send(Ok(AgentStreamEvent::Text {
            content: "buffered".to_string(),
        }))
        .await
        .unwrap();
        drop(tx);

        // The buffered item is delivered first.
        match stream.next().await.unwrap().unwrap() {
            AgentStreamEvent::Text { content } => assert_eq!(content, "buffered"),
            other => panic!("expected buffered Text event, got {other:?}"),
        }
        // Then exactly one terminal error instead of `None`.
        let terminal = stream.next().await.expect("terminal error, not EOF");
        let error = terminal.expect_err("stalled stream must surface an error");
        assert!(
            error.to_string().contains("stalled"),
            "unexpected terminal error: {error}"
        );
        // The error is emitted once; the next poll is a clean EOF.
        assert!(stream.next().await.is_none());
    }

    /// A stream that ends normally (no dropped event) still ends with EOF.
    #[tokio::test]
    async fn healthy_stream_ends_with_clean_eof() {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<AgentStreamEvent, AgentError>>(8);
        let (cancel, _cancel_rx) = tokio::sync::watch::channel(false);
        let mut stream = AgentEventStream {
            inner: tokio_stream::wrappers::ReceiverStream::new(rx),
            cancel,
            stalled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            stalled_reported: false,
        };
        tx.send(Ok(AgentStreamEvent::FinalAnswer {
            content: "done".to_string(),
        }))
        .await
        .unwrap();
        drop(tx);

        assert!(stream.next().await.unwrap().is_ok());
        assert!(stream.next().await.is_none());
    }
}
