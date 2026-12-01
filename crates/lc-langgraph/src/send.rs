//! `Send` (C3): runtime-defined fan-out with deterministic map-reduce.
//!
//! A [`SendRouter`] runs after its source node and returns one [`Send`] per
//! branch. The branch count is therefore decided by the *state at runtime*, not
//! by a static edge list. Each branch runs on a copy of the current state with
//! the `Send` input merged on top; branch results are folded back in **send
//! declaration order**, so the reduce is deterministic regardless of which
//! branch finishes first.
//!
//! ```rust,ignore
//! graph.add_send("dispatch", "reduce", MyRouter);
//! ```
//!
//! Nodes can read their branch metadata from [`SEND_INDEX_KEY`] /
//! [`SEND_NODE_KEY`] in `NodeConfig.metadata` when they are built as
//! config-aware nodes (see [`InterruptibleNode`](crate::InterruptibleNode)).

use async_trait::async_trait;
use serde_json::Value;

use crate::errors::{GraphError, GraphResult};
use crate::state::StateSchema;

/// `NodeConfig.metadata` key carrying the branch index (0-based).
pub const SEND_INDEX_KEY: &str = "__lc_send_index";
/// `NodeConfig.metadata` key carrying the target node name.
pub const SEND_NODE_KEY: &str = "__lc_send_node";

/// One runtime dispatch: run `node` on a branch state derived from the current
/// state.
#[derive(Debug, Clone, PartialEq)]
pub struct Send {
    /// Target node for this branch.
    pub node: String,
    /// Optional JSON object merged onto the serialized branch state before the
    /// node runs. `None` means "same state as the source".
    pub input: Option<Value>,
}

impl Send {
    /// Dispatches to `node` with the source state unchanged.
    pub fn new(node: impl Into<String>) -> Self {
        Self {
            node: node.into(),
            input: None,
        }
    }

    /// Overrides branch fields: `input` must be a JSON object whose keys are
    /// merged onto the source state before the branch node runs.
    pub fn with_input(mut self, input: Value) -> Self {
        self.input = Some(input);
        self
    }
}

/// Decides the branches after a source node.
#[async_trait]
pub trait SendRouter<S: StateSchema>: std::marker::Send + Sync {
    /// Returns the branches for this run; an empty list skips the reduce.
    async fn routes(&self, state: &S) -> GraphResult<Vec<Send>>;

    /// Nodes this router may dispatch to, used only by static validation.
    ///
    /// Dynamic routers may return an empty list; runtime execution still
    /// validates each actual target through the node registry.
    fn declared_targets(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Applies a [`Send`] input patch to the branch state.
pub(crate) fn apply_send_input<S: StateSchema>(base: &S, input: &Option<Value>) -> GraphResult<S> {
    let patch = match input {
        None | Some(Value::Null) => return Ok(base.clone()),
        Some(Value::Object(patch)) => patch,
        Some(_) => {
            return Err(GraphError::StateError(
                "Send input must be a JSON object".to_string(),
            ))
        }
    };

    let mut value = base.to_json()?;
    match &mut value {
        Value::Object(state) => {
            for (key, field) in patch {
                state.insert(key.clone(), field.clone());
            }
        }
        _ => {
            return Err(GraphError::StateError(
                "Send requires a JSON object state".to_string(),
            ))
        }
    }
    serde_json::from_value(value).map_err(|error| {
        GraphError::StateError(format!("Send input does not fit the state type: {error}"))
    })
}
