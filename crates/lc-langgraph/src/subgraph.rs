// crates/lc-langgraph/src/subgraph.rs
//! Subgraph Support for LangGraph
//!
//! Subgraphs allow nesting compiled graphs within nodes of a parent graph.
//! This enables composition of complex workflows from simpler components.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_langgraph::{StateGraph, CompiledGraph, SubgraphNode, START, END};
//!
//! // Create subgraph
//! let subgraph = GraphBuilder::<AgentState>::new()
//!     .add_node_fn("process", |state| Ok(StateUpdate::full(state.clone())))
//!     .add_node_fn("output", |state| {
//!         let mut s = state.clone();
//!         s.set_output("done");
//!         Ok(StateUpdate::full(s))
//!     })
//!     .add_edge(START, "process")
//!     .add_edge("process", "output")
//!     .add_edge("output", END)
//!     .compile()?;
//!
//! // Add as subgraph node in parent graph
//! let parent = GraphBuilder::<AgentState>::new()
//!     .add_subgraph("subworkflow", subgraph,
//!         |parent_state| parent_state.clone(),  // input mapper
//!         |sub_state, parent_state| *parent_state = sub_state.clone()  // output mapper
//!     )
//!     .add_edge(START, "subworkflow")
//!     .add_edge("subworkflow", END)
//!     .compile()?;
//! ```

use crate::checkpointer::{Checkpointer, TerritoryCheckpointer, DEFAULT_THREAD};
use crate::compiled::CompiledGraph;
use crate::errors::{GraphError, GraphResult};
use crate::node::{GraphNode, NodeConfig, NodeResult, INTERRUPT_PAYLOAD_KEY, INTERRUPT_RESUME_KEY};
use crate::state::{StateSchema, StateUpdate};
use async_trait::async_trait;
use serde_json::Value;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use tokio::sync::Mutex as AsyncMutex;

/// Key stamped into a subgraph interrupt payload with the checkpoint
/// "territory" (namespace) the subgraph's checkpoints live in.
///
/// The territory is derived deterministically from the parent node name, so a
/// resumed parent can tell a subgraph checkpoint apart from its own and the
/// subgraph can be resumed at the exact point it suspended.
pub const SUBGRAPH_TERRITORY_KEY: &str = "__lc_subgraph_territory";

/// Key stamped into a subgraph interrupt payload with the subgraph checkpoint
/// id to resume from (the same id the nested graph stamped as
/// `__checkpoint_id`).
pub const SUBGRAPH_CHECKPOINT_KEY: &str = "__lc_subgraph_checkpoint_id";

/// Key stamped into a subgraph interrupt payload with the name of the nested
/// node that requested the interrupt (the node to re-enter on resume).
pub const SUBGRAPH_INTERRUPT_NODE_KEY: &str = "__lc_subgraph_interrupt_node";

/// Exact checkpoint of the graph enclosing a suspended subgraph.
pub const SUBGRAPH_PARENT_CHECKPOINT_KEY: &str = "__lc_subgraph_parent_checkpoint";

/// Node in the enclosing graph that owns the suspended subgraph.
pub const SUBGRAPH_PARENT_NODE_KEY: &str = "__lc_subgraph_parent_node";

const SUBGRAPH_RESUME_PAYLOAD_KEY: &str = "__lc_subgraph_resume_payload";

/// Deterministic checkpoint territory for a subgraph node, derived from the
/// parent node name. The same node therefore maps to the same namespace in
/// every process, which is what makes a payload-driven resume work across
/// restarts.
fn subgraph_territory(node_name: &str) -> String {
    format!("lc-subgraph::{node_name}")
}

/// True when `thread` is a nested-graph checkpoint territory
/// (`"lc-subgraph::<node>::<thread>"`).
///
/// Used by `CompiledGraph::resolve_checkpoint_by_id` to refuse a parent's
/// lookup of a checkpoint that belongs to a subgraph — the parent must resume
/// from its own checkpoint and let the subgraph resume its own.
pub(crate) fn is_subgraph_territory(thread: &str) -> bool {
    thread.starts_with("lc-subgraph::")
}

/// The nested interrupt a subgraph node remembers so it can continue the
/// nested run instead of replaying it from the entry point.
#[derive(Clone, Debug)]
struct PendingResume {
    checkpoint_id: String,
    node: String,
    payload: Option<Value>,
}

/// Give a nested graph its own checkpoint territory, when its back-end supports
/// it.
///
/// Thread-agnostic backends (the in-memory and file ones) write every graph
/// into the same default checkpoint thread, so a subgraph over a shared
/// back-end would otherwise save into — and advance — the parent's history.
/// Wrapping the nested checkpointer in a [`TerritoryCheckpointer`] pins it to
/// `"lc-subgraph::<node>::<thread>"`, which also keeps the subgraph's ids out
/// of the parent's own checkpoint lookups.
///
/// Thread-*bound* durable backends (SQLite/Postgres/Redis) reject any thread
/// other than their configured one (`assert_thread`), so they cannot be
/// namespaced this way; they are left unwrapped and the run continues in their
/// bound thread. Those back-ends are already isolated by their thread id.
///
/// Returns the graph to execute together with the thread to use when resuming
/// one of its checkpoints.
async fn prepare_subgraph<SubS: StateSchema>(
    subgraph: &CompiledGraph<SubS>,
    territory: &str,
) -> (CompiledGraph<SubS>, String) {
    let mut subgraph = subgraph.clone();
    let Some(checkpointer) = subgraph.checkpointer_handle() else {
        return (subgraph, DEFAULT_THREAD.to_string());
    };
    // `legacy_thread` is the thread the checkpointer's thread-agnostic API
    // (the one the engine uses) writes into.
    let thread = checkpointer.lock().await.legacy_thread().await;
    if thread != DEFAULT_THREAD {
        return (subgraph, thread);
    }
    let wrapped: Arc<AsyncMutex<dyn Checkpointer<SubS> + Send>> = Arc::new(AsyncMutex::new(
        TerritoryCheckpointer::new(checkpointer, territory.to_string()),
    ));
    subgraph.set_checkpointer_handle(Some(wrapped));
    // Record the territory too, so the nested graph's own checkpoint lookups
    // recognize their namespaced thread as their own.
    subgraph.set_territory(territory.to_string());
    (subgraph, DEFAULT_THREAD.to_string())
}

/// Subgraph Node - A node that executes a nested compiled graph
///
/// This allows composition of graphs by embedding one graph inside another.
/// The subgraph receives mapped input state and returns mapped output state.
#[allow(clippy::type_complexity)]
pub struct SubgraphNode<S: StateSchema, SubS: StateSchema> {
    name: String,
    subgraph: CompiledGraph<SubS>,
    input_mapper: Arc<dyn Fn(&S) -> SubS + Send + Sync>,
    output_mapper: Arc<dyn Fn(&SubS, &mut S) + Send + Sync>,
    /// Checkpoint territory the nested graph writes into. Deterministic from
    /// the parent node name (see `subgraph_territory`).
    territory: String,
    /// Last nested interrupt that can still be resumed. This is the in-process
    /// fallback for resume paths that carry no interrupt payload
    /// (`resume_with_value`); the payload-driven path reads the checkpoint id
    /// from the payload and survives a process restart.
    pending_resume: Mutex<Option<PendingResume>>,
    _parent_marker: PhantomData<S>,
    _sub_marker: PhantomData<SubS>,
}

impl<S: StateSchema, SubS: StateSchema> SubgraphNode<S, SubS> {
    /// Create a new subgraph node with the given name, subgraph, and mappers.
    pub fn new(
        name: impl Into<String>,
        subgraph: CompiledGraph<SubS>,
        input_mapper: impl Fn(&S) -> SubS + Send + Sync + 'static,
        output_mapper: impl Fn(&SubS, &mut S) + Send + Sync + 'static,
    ) -> Self {
        let name = name.into();
        let territory = subgraph_territory(&name);
        Self {
            name,
            subgraph,
            input_mapper: Arc::new(input_mapper),
            output_mapper: Arc::new(output_mapper),
            territory,
            pending_resume: Mutex::new(None),
            _parent_marker: PhantomData,
            _sub_marker: PhantomData,
        }
    }

    /// The checkpoint territory this node's nested graph writes into
    /// (`"lc-subgraph::<node name>"`) when its back-end is thread-agnostic.
    ///
    /// Useful for inspecting or cleaning up the nested graph's checkpoints in
    /// the shared back-end: they live under the `"<territory>::default"` thread.
    /// Thread-bound durable back-ends cannot be namespaced and keep writing
    /// into their bound thread.
    pub fn territory(&self) -> &str {
        &self.territory
    }

    /// Resolve the nested checkpoint a parent resume should continue from.
    ///
    /// Preference order:
    /// 1. the checkpoint stamped in the forwarded interrupt payload — exact,
    ///    and valid across process restarts because the caller retains the
    ///    payload;
    /// 2. this node's in-process memory of the last interrupt (legacy
    ///    `resume_with_value`, which carries no payload).
    fn checkpoint_resume_target(&self, config: &NodeConfig) -> Option<PendingResume> {
        if let Some(payload) = config.metadata.get(INTERRUPT_PAYLOAD_KEY) {
            if payload.get(SUBGRAPH_TERRITORY_KEY).and_then(Value::as_str)
                != Some(self.territory.as_str())
            {
                return None;
            }
            return Some(PendingResume {
                checkpoint_id: payload.get(SUBGRAPH_CHECKPOINT_KEY)?.as_str()?.to_string(),
                node: payload
                    .get(SUBGRAPH_INTERRUPT_NODE_KEY)?
                    .as_str()?
                    .to_string(),
                payload: payload.get(SUBGRAPH_RESUME_PAYLOAD_KEY).cloned(),
            });
        }
        self.take_pending_resume()
    }

    fn take_pending_resume(&self) -> Option<PendingResume> {
        match self.pending_resume.lock() {
            Ok(mut guard) => guard.take(),
            // A panic while the lock was held cannot corrupt the `Option`; the
            // remembered interrupt is still a valid resume target.
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    fn remember_interrupt(&self, node: &str, checkpoint_id: &str, payload: Option<Value>) {
        let mut guard = match self.pending_resume.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(PendingResume {
            checkpoint_id: checkpoint_id.to_string(),
            node: node.to_string(),
            payload,
        });
    }

    /// Add the subgraph checkpoint identity to the interrupt payload so the
    /// parent (and its caller) can resume the nested run at the exact
    /// checkpoint that suspended. Non-object payloads are left untouched — the
    /// subgraph node then falls back to its in-process bookkeeping on resume.
    fn stamp_interrupt(
        &self,
        node: &str,
        mut payload: Value,
        checkpoint_id: Option<&str>,
    ) -> Value {
        let nested = payload
            .get(SUBGRAPH_TERRITORY_KEY)
            .is_some()
            .then(|| payload.clone());
        if let Some(map) = payload.as_object_mut() {
            map.remove(SUBGRAPH_PARENT_CHECKPOINT_KEY);
            map.remove(SUBGRAPH_PARENT_NODE_KEY);
            map.remove(SUBGRAPH_RESUME_PAYLOAD_KEY);
            map.remove(SUBGRAPH_CHECKPOINT_KEY);
            if let Some(nested) = nested {
                map.insert(SUBGRAPH_RESUME_PAYLOAD_KEY.to_string(), nested);
            }
            map.insert(
                SUBGRAPH_TERRITORY_KEY.to_string(),
                Value::String(self.territory.clone()),
            );
            map.insert(
                SUBGRAPH_INTERRUPT_NODE_KEY.to_string(),
                Value::String(node.to_string()),
            );
            if let Some(checkpoint_id) = checkpoint_id {
                map.insert(
                    SUBGRAPH_CHECKPOINT_KEY.to_string(),
                    Value::String(checkpoint_id.to_string()),
                );
            }
        }
        payload
    }
}

impl<S: StateSchema + Clone> SubgraphNode<S, S> {
    /// Create a subgraph node sharing the same state type, using clone-based mappers.
    pub fn same_state(name: impl Into<String>, subgraph: CompiledGraph<S>) -> Self {
        Self::new(
            name,
            subgraph,
            |s| s.clone(),
            |sub_s, parent_s| *parent_s = sub_s.clone(),
        )
    }
}

#[async_trait]
impl<S: StateSchema + 'static, SubS: StateSchema + 'static> GraphNode<S> for SubgraphNode<S, SubS> {
    async fn execute(&self, state: &S, config: Option<NodeConfig>) -> NodeResult<S> {
        // Map parent state to subgraph input
        let sub_input = (self.input_mapper)(state);

        // T2: hand the parent's node config DOWN into the subgraph instead of
        // dropping it on the floor. Two things cross the boundary as a result:
        //
        // * `recursion_limit` — the parent's budget bounds the nested run, so a
        //   subgraph cannot escape the caller's depth limit by carrying a larger
        //   limit of its own (the tighter of the two wins; see
        //   `CompiledGraph::effective_limit`).
        // * `metadata` / `debug` — user context, and above all the interrupt-resume
        //   decision the parent injected under `INTERRUPT_RESUME_KEY`. Without it
        //   the subgraph's `InterruptibleNode` re-suspends on every parent resume
        //   instead of continuing past its own suspension (the H3 pass-through
        //   only carried the decision in one direction).
        let sub_config = config.unwrap_or_default();

        // Resume path: when the parent re-enters this node with a human
        // decision, continue the nested run from the checkpoint it suspended
        // on. Replaying the nested graph from its entry point would re-run
        // every node that already executed (side effects included) before the
        // suspension. The target is resolved from the interrupt payload the
        // parent forwards, falling back to the in-process memory of the last
        // interrupt for payload-less resumes.
        let resume_decision = sub_config.metadata.get(INTERRUPT_RESUME_KEY).cloned();
        let resume_target = match resume_decision {
            Some(_) => self.checkpoint_resume_target(&sub_config),
            None => {
                // A fresh nested run invalidates any interrupt remembered from
                // a previous invocation; it must not be used by a later
                // payload-less resume.
                let _ = self.take_pending_resume();
                None
            }
        };

        // The nested graph's checkpointer is wrapped in its territory at run
        // time: thread-bound durable back-ends reject a namespaced thread, so
        // the decision can only be made here (where the trait's async
        // `legacy_thread` is callable). No checkpointer means no clone and no
        // wrapping at all.
        let prepared = if self.subgraph.checkpointer_handle().is_some() {
            Some(prepare_subgraph(&self.subgraph, &self.territory).await)
        } else {
            None
        };
        let (subgraph, resume_thread): (&CompiledGraph<SubS>, &str) = match &prepared {
            Some((graph, thread)) => (graph, thread.as_str()),
            None => (&self.subgraph, DEFAULT_THREAD),
        };

        // Execute subgraph (from its entry point, or from the saved checkpoint
        // when resuming).
        let sub_result = match (resume_decision, resume_target) {
            (Some(decision), Some(target)) => {
                subgraph
                    .resume_from_checkpoint_with_payload(
                        resume_thread,
                        &target.checkpoint_id,
                        &target.node,
                        decision,
                        target.payload,
                    )
                    .await
            }
            (Some(_), None) if sub_config.metadata.contains_key(INTERRUPT_PAYLOAD_KEY) => Err(
                GraphError::ResumeError("nested interrupt target missing or mismatched".into()),
            ),
            _ => subgraph.invoke_with_config(sub_input, sub_config).await,
        };

        let sub_result = match sub_result {
            Ok(r) => r,
            // H3: a runtime interrupt inside the subgraph is a *control-flow signal*,
            // not a failure — pass it through so the parent graph (and its caller) can
            // resume the subgraph node with the human's decision. Wrapping it in
            // `ExecutionError` would mask the suspension as an ordinary error and make
            // `resume_with_value` across the subgraph boundary impossible.
            //
            // AGENT-05: also stamp the payload with the subgraph's checkpoint identity
            // (territory + checkpoint id + interrupted node) so the parent knows the
            // `__checkpoint_id` belongs to the nested graph, not to itself, and can
            // resume the nested run at exactly this point instead of its entry.
            Err(GraphError::DynamicInterrupt { node, payload }) => {
                let nested = payload.get(SUBGRAPH_TERRITORY_KEY).is_some();
                let (checkpoint_key, resume_node) = if nested {
                    (
                        SUBGRAPH_PARENT_CHECKPOINT_KEY,
                        payload
                            .get(SUBGRAPH_PARENT_NODE_KEY)
                            .and_then(Value::as_str)
                            .unwrap_or(&node),
                    )
                } else {
                    ("__checkpoint_id", node.as_str())
                };
                let resume_node = resume_node.to_string();
                let checkpoint_id = payload
                    .get(checkpoint_key)
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let payload = self.stamp_interrupt(&resume_node, payload, checkpoint_id.as_deref());
                if let Some(checkpoint_id) = checkpoint_id {
                    let nested_payload = payload.get(SUBGRAPH_RESUME_PAYLOAD_KEY).cloned();
                    self.remember_interrupt(&resume_node, &checkpoint_id, nested_payload);
                }
                return Err(GraphError::DynamicInterrupt { node, payload });
            }
            Err(e) => {
                return Err(GraphError::ExecutionError(format!(
                    "Subgraph '{}' execution failed: {}",
                    self.name, e
                )))
            }
        };

        // Map subgraph output back to parent state
        let mut parent_output = state.clone();
        (self.output_mapper)(&sub_result.final_state, &mut parent_output);

        // Include subgraph steps in metadata
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            "subgraph_steps".to_string(),
            serde_json::json!(sub_result.steps.len()),
        );
        metadata.insert(
            "subgraph_recursion".to_string(),
            serde_json::json!(sub_result.recursion_count),
        );

        Ok(StateUpdate::with_metadata(parent_output, metadata))
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn subgraph_nodes(&self) -> Option<Vec<String>> {
        Some(self.subgraph.node_names())
    }
}

/// Builder for creating subgraph nodes with fluent API
#[allow(clippy::type_complexity)]
pub struct SubgraphBuilder<S: StateSchema, SubS: StateSchema> {
    name: String,
    subgraph: Option<CompiledGraph<SubS>>,
    input_mapper: Option<Arc<dyn Fn(&S) -> SubS + Send + Sync>>,
    output_mapper: Option<Arc<dyn Fn(&SubS, &mut S) + Send + Sync>>,
    _parent_marker: PhantomData<S>,
    _sub_marker: PhantomData<SubS>,
}

impl<S: StateSchema, SubS: StateSchema> SubgraphBuilder<S, SubS> {
    /// Create a new subgraph builder with the given node name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            subgraph: None,
            input_mapper: None,
            output_mapper: None,
            _parent_marker: PhantomData,
            _sub_marker: PhantomData,
        }
    }

    /// Set the compiled subgraph to execute.
    pub fn subgraph(mut self, graph: CompiledGraph<SubS>) -> Self {
        self.subgraph = Some(graph);
        self
    }

    /// Set the mapper from parent state to subgraph input.
    pub fn input_mapper(mut self, mapper: impl Fn(&S) -> SubS + Send + Sync + 'static) -> Self {
        self.input_mapper = Some(Arc::new(mapper));
        self
    }

    /// Set the mapper from subgraph output back to parent state.
    pub fn output_mapper(mut self, mapper: impl Fn(&SubS, &mut S) + Send + Sync + 'static) -> Self {
        self.output_mapper = Some(Arc::new(mapper));
        self
    }

    /// Build the `SubgraphNode`, failing if any required component is missing.
    pub fn build(self) -> GraphResult<SubgraphNode<S, SubS>> {
        let subgraph = self
            .subgraph
            .ok_or_else(|| GraphError::ValidationError("Subgraph not set".to_string()))?;
        let input_mapper = self
            .input_mapper
            .ok_or_else(|| GraphError::ValidationError("Input mapper not set".to_string()))?;
        let output_mapper = self
            .output_mapper
            .ok_or_else(|| GraphError::ValidationError("Output mapper not set".to_string()))?;

        let name = self.name;
        let territory = subgraph_territory(&name);
        Ok(SubgraphNode {
            name,
            subgraph,
            input_mapper,
            output_mapper,
            territory,
            pending_resume: Mutex::new(None),
            _parent_marker: PhantomData,
            _sub_marker: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use crate::node::INTERRUPT_RESUME_KEY;
    use crate::state::AgentState;
    use crate::{END, START};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Records every `NodeConfig` a node was executed with, so the tests can
    /// assert exactly what the parent handed down across the subgraph boundary.
    struct ConfigSpy {
        seen: Arc<Mutex<Vec<NodeConfig>>>,
    }

    #[async_trait]
    impl GraphNode<AgentState> for ConfigSpy {
        async fn execute(
            &self,
            _state: &AgentState,
            config: Option<NodeConfig>,
        ) -> NodeResult<AgentState> {
            self.seen.lock().unwrap().push(config.unwrap_or_default());
            Ok(StateUpdate::unchanged())
        }

        fn name(&self) -> &str {
            "spy"
        }
    }

    #[tokio::test]
    async fn test_subgraph_same_state() {
        // Create simple subgraph
        let subgraph = GraphBuilder::<AgentState>::new()
            .add_node_fn("sub_process", |state| {
                let mut s = state.clone();
                s.set_output("subgraph_output".to_string());
                Ok(StateUpdate::full(s))
            })
            .add_edge(START, "sub_process")
            .add_edge("sub_process", END)
            .compile()
            .unwrap();

        // Create parent graph with subgraph
        let parent = GraphBuilder::<AgentState>::new()
            .add_subgraph_same_state("subworkflow", subgraph)
            .add_edge(START, "subworkflow")
            .add_edge("subworkflow", END)
            .compile()
            .unwrap();

        let input = AgentState::new("test".to_string());
        let result = parent.invoke(input).await.unwrap();

        assert!(result.final_state.output.is_some());
        assert_eq!(result.final_state.output.unwrap(), "subgraph_output");
    }

    #[tokio::test]
    async fn test_nested_subgraphs() {
        // Create innermost subgraph
        let inner = GraphBuilder::<AgentState>::new()
            .add_node_fn("inner_node", |state| {
                let mut s = state.clone();
                s.input = format!("inner:{}", s.input);
                Ok(StateUpdate::full(s))
            })
            .add_edge(START, "inner_node")
            .add_edge("inner_node", END)
            .compile()
            .unwrap();

        // Create middle subgraph containing inner
        let middle = GraphBuilder::<AgentState>::new()
            .add_subgraph_same_state("inner_workflow", inner)
            .add_node_fn("middle_node", |state| {
                let mut s = state.clone();
                s.input = format!("middle:{}", s.input);
                Ok(StateUpdate::full(s))
            })
            .add_edge(START, "inner_workflow")
            .add_edge("inner_workflow", "middle_node")
            .add_edge("middle_node", END)
            .compile()
            .unwrap();

        // Create outer graph with middle subgraph
        let outer = GraphBuilder::<AgentState>::new()
            .add_node_fn("outer_node", |state| {
                let mut s = state.clone();
                s.input = format!("outer:{}", s.input);
                Ok(StateUpdate::full(s))
            })
            .add_subgraph_same_state("middle_workflow", middle)
            .add_edge(START, "outer_node")
            .add_edge("outer_node", "middle_workflow")
            .add_edge("middle_workflow", END)
            .compile()
            .unwrap();

        let input = AgentState::new("test".to_string());
        let result = outer.invoke(input).await.unwrap();

        // Verify nested execution: outer:middle:inner:test
        assert!(result.final_state.input.contains("outer"));
        assert!(result.final_state.input.contains("middle"));
        assert!(result.final_state.input.contains("inner"));
    }

    /// T2: the parent's recursion budget must bound the nested run.
    ///
    /// The subgraph is compiled with the default limit (25) and its four nodes
    /// would run happily under it; the parent's limit of 2 has to cut the nested
    /// run short. Before the config was forwarded the subgraph always ran under
    /// its own limit, so a small parent budget could be escaped by nesting.
    #[tokio::test]
    async fn test_subgraph_inherits_parent_recursion_limit() {
        let subgraph = GraphBuilder::<AgentState>::new()
            .add_node_fn("s1", |s| Ok(StateUpdate::full(s.clone())))
            .add_node_fn("s2", |s| Ok(StateUpdate::full(s.clone())))
            .add_node_fn("s3", |s| Ok(StateUpdate::full(s.clone())))
            .add_node_fn("s4", |s| Ok(StateUpdate::full(s.clone())))
            .add_edge(START, "s1")
            .add_edge("s1", "s2")
            .add_edge("s2", "s3")
            .add_edge("s3", "s4")
            .add_edge("s4", END)
            .compile()
            .unwrap();

        let parent = GraphBuilder::<AgentState>::new()
            .add_subgraph_same_state("sub", subgraph)
            .add_edge(START, "sub")
            .add_edge("sub", END)
            .compile()
            .unwrap()
            .with_recursion_limit(2);

        let err = parent
            .invoke(AgentState::new("x".to_string()))
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Recursion limit reached: 2"),
            "the nested run must be bounded by the parent's limit, got: {msg}"
        );
    }

    /// T2: the parent's `NodeConfig` must reach the subgraph's nodes instead of
    /// being dropped at the boundary. Covers metadata, debug and the
    /// tighter-of-the-two recursion limit.
    #[tokio::test]
    async fn test_subgraph_forwards_config_metadata() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let subgraph = GraphBuilder::<AgentState>::new()
            .add_node(ConfigSpy { seen: seen.clone() })
            .add_edge(START, "spy")
            .add_edge("spy", END)
            .compile()
            .unwrap();

        let node = SubgraphNode::same_state("sub", subgraph);
        let mut metadata = HashMap::new();
        metadata.insert("trace_id".to_string(), serde_json::json!("abc"));
        node.execute(
            &AgentState::new("x".to_string()),
            Some(NodeConfig {
                recursion_limit: 7,
                debug: true,
                metadata,
                stream_writer: None,
            }),
        )
        .await
        .unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "the spy node must run exactly once");
        assert_eq!(
            seen[0].metadata.get("trace_id"),
            Some(&serde_json::json!("abc")),
            "user metadata must cross the subgraph boundary"
        );
        assert!(seen[0].debug, "the debug flag must cross the boundary");
        assert_eq!(
            seen[0].recursion_limit, 7,
            "the subgraph must run under the parent's tighter limit"
        );
    }

    /// T2: the resume decision the parent injects under `INTERRUPT_RESUME_KEY`
    /// must cross into the subgraph. Without it the subgraph's interruptible
    /// node re-suspends on every parent resume instead of continuing past its
    /// own suspension — the H3 pass-through only carried the decision one way.
    #[tokio::test]
    async fn test_subgraph_forwards_interrupt_resume_value() {
        use crate::node::InterruptibleNode;
        use std::future::Future;
        use std::pin::Pin;

        let subgraph = GraphBuilder::<AgentState>::new()
            .add_node(InterruptibleNode::new(
                "ask",
                |_state: &AgentState, resume: Option<&serde_json::Value>| {
                    let decision = resume.cloned();
                    Box::pin(async move {
                        match decision {
                            Some(d) => {
                                let mut s = AgentState::new("resumed".to_string());
                                s.set_output(format!("approved={d}"));
                                Ok(StateUpdate::full(s))
                            }
                            None => Err(GraphError::InterruptRequest {
                                payload: serde_json::json!({ "q": "go?" }),
                            }),
                        }
                    })
                        as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
                },
            ))
            .add_edge(START, "ask")
            .add_edge("ask", END)
            .compile()
            .unwrap();

        let node = SubgraphNode::same_state("sub", subgraph);

        // Control: with no forwarded decision the subgraph suspends and the
        // suspension passes through unchanged (H3).
        let err = node
            .execute(&AgentState::new("x".to_string()), None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, GraphError::DynamicInterrupt { .. }),
            "expected the subgraph's suspension to pass through, got {err:?}"
        );

        // With the parent's resume decision in the config, the inner node sees it
        // and completes instead of suspending again.
        let mut metadata = HashMap::new();
        metadata.insert(INTERRUPT_RESUME_KEY.to_string(), serde_json::json!("yes"));
        let update = node
            .execute(
                &AgentState::new("x".to_string()),
                Some(NodeConfig {
                    recursion_limit: 0,
                    debug: false,
                    metadata,
                    stream_writer: None,
                }),
            )
            .await
            .unwrap();
        assert_eq!(
            update.update.unwrap().output.as_deref(),
            Some("approved=\"yes\""),
            "the resume decision must reach the nested node"
        );
    }

    // ------------------------------------------------------------------
    // AGENT-05: resuming a subgraph after a human-in-the-loop interrupt must
    // continue the nested run from its checkpoint, not replay it from entry.
    // ------------------------------------------------------------------

    /// Nested graph with one node that records a side effect before the
    /// interrupt, then an `ask` node that suspends on the first pass.
    ///
    /// Returns the parent graph wrapping it. The parent and the subgraph each
    /// attach their OWN checkpointer, so a nested checkpoint id can only be
    /// resolved by the subgraph.
    fn interrupting_subgraph_parent() -> CompiledGraph<AgentState> {
        use crate::checkpointer::ThreadSafeMemoryCheckpointer;
        use crate::node::InterruptibleNode;
        use std::future::Future;
        use std::pin::Pin;

        let subgraph = GraphBuilder::<AgentState>::new()
            .add_node_fn("side_effect", |state| {
                let mut s = state.clone();
                // The "side effect": every execution appends a step. A replay
                // from the entry point makes this two.
                s.add_step(crate::state::StepEntry::new("side_effect", "ran"));
                Ok(StateUpdate::full(s))
            })
            .add_node(InterruptibleNode::new(
                "ask",
                |state: &AgentState, resume: Option<&serde_json::Value>| {
                    let decision = resume.cloned();
                    let state = state.clone();
                    Box::pin(async move {
                        match decision {
                            Some(d) => {
                                let mut s = state;
                                s.set_output(format!("approved={d}"));
                                Ok(StateUpdate::full(s))
                            }
                            None => Err(GraphError::InterruptRequest {
                                payload: serde_json::json!({ "q": "go?" }),
                            }),
                        }
                    })
                        as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
                },
            ))
            .add_edge(START, "side_effect")
            .add_edge("side_effect", "ask")
            .add_edge("ask", END)
            .compile()
            .unwrap()
            .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

        GraphBuilder::<AgentState>::new()
            .add_subgraph_same_state("sub", subgraph)
            .add_edge(START, "sub")
            .add_edge("sub", END)
            .compile()
            .unwrap()
            .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new())
    }

    #[tokio::test]
    async fn test_subgraph_interrupt_resume_does_not_replay_executed_nodes() {
        let parent = interrupting_subgraph_parent();

        let err = parent
            .invoke(AgentState::new("x".to_string()))
            .await
            .unwrap_err();
        let (node, payload) = match err {
            GraphError::DynamicInterrupt { node, payload } => (node, payload),
            other => panic!("expected DynamicInterrupt, got {other:?}"),
        };

        // The nested suspension passes through with its identity stamped.
        assert_eq!(node, "ask", "the inner node's interrupt passes through");
        assert_eq!(payload["q"], "go?");
        let checkpoint_id = payload["__checkpoint_id"]
            .as_str()
            .expect("the subgraph must stamp its own checkpoint id");
        assert_eq!(
            payload[SUBGRAPH_TERRITORY_KEY].as_str(),
            Some("lc-subgraph::sub"),
            "the payload must carry the deterministic subgraph territory"
        );
        assert_eq!(
            payload[SUBGRAPH_CHECKPOINT_KEY].as_str(),
            Some(checkpoint_id),
            "the stamped subgraph checkpoint must match __checkpoint_id"
        );
        assert_eq!(
            payload[SUBGRAPH_INTERRUPT_NODE_KEY].as_str(),
            Some("ask"),
            "the payload must name the nested node to re-enter"
        );

        let inv = parent
            .resume_from_interrupt("sub", &payload, serde_json::json!("yes"))
            .await
            .unwrap();

        assert_eq!(inv.final_state.output.as_deref(), Some("approved=\"yes\""));
        assert_eq!(
            inv.final_state.steps.len(),
            1,
            "the node before the interruption must not run again on resume"
        );
    }

    /// `resume_with_value` carries no interrupt payload. The subgraph node's
    /// in-process memory of the last interrupt must still resume the nested run
    /// from its checkpoint instead of replaying it.
    #[tokio::test]
    async fn test_subgraph_resume_with_value_uses_nested_checkpoint() {
        let parent = interrupting_subgraph_parent();

        let err = parent
            .invoke(AgentState::new("x".to_string()))
            .await
            .unwrap_err();
        assert!(
            matches!(err, GraphError::DynamicInterrupt { .. }),
            "expected a runtime interrupt, got {err:?}"
        );

        let inv = parent
            .resume_with_value("sub", serde_json::json!("yes"))
            .await
            .unwrap();

        assert_eq!(inv.final_state.output.as_deref(), Some("approved=\"yes\""));
        assert_eq!(
            inv.final_state.steps.len(),
            1,
            "a payload-less resume must still continue from the nested checkpoint"
        );
    }

    /// The nested checkpoints must live in their own territory: the parent's
    /// history (its own checkpointer) must not contain the subgraph's saves.
    #[tokio::test]
    async fn test_subgraph_checkpoints_are_territorially_isolated() {
        let parent = interrupting_subgraph_parent();

        let _ = parent
            .invoke(AgentState::new("x".to_string()))
            .await
            .unwrap_err();

        // The parent saved only its entry checkpoint; the subgraph's entry /
        // side-effect / suspension saves live in "lc-subgraph::sub::default"
        // and are invisible here. (Without territorial wrapping, the nested
        // saves would advance this same thread.)
        let history = parent.get_state_history().await.unwrap();
        assert_eq!(
            history.len(),
            1,
            "the parent history must contain only its own checkpoint"
        );
    }
}
