//! Unified run command (C6): one entry point for resume and time-travel.
//!
//! LangGraph exposes `interrupt()` inside a node and `Command(resume=…, goto=…)`
//! outside it. This module supplies the same two conveniences on top of the
//! existing resume/fork primitives:
//!
//! - [`interrupt`] builds the [`GraphError::InterruptRequest`] a node returns to
//!   suspend itself (the graph persists a checkpoint before surfacing it);
//! - [`Command`] is handed to [`CompiledGraph::invoke_command`] and selects
//!   exactly one action:
//!   - [`Command::resume`] re-enters an interrupted node with the human value
//!     (optionally pinned to the checkpoint stamped in the interrupt payload);
//!   - [`Command::fork`] branches a new timeline from an old checkpoint with an
//!     optional override state.

use serde_json::Value;

use crate::compiled::types::{GraphInvocation, PendingInterrupt};
use crate::compiled::CompiledGraph;
use crate::errors::{GraphError, GraphResult};
use crate::state::StateSchema;

/// Builds a node-requested interrupt.
///
/// A node suspends by returning `Err(interrupt(json!({...})))`; the engine saves
/// a checkpoint before surfacing [`GraphError::DynamicInterrupt`] to the caller.
pub fn interrupt(payload: impl Into<Value>) -> GraphError {
    GraphError::InterruptRequest {
        payload: payload.into(),
    }
}

/// Resume instruction: re-enter `node` with `value`.
#[derive(Debug, Clone)]
pub struct ResumeCommand {
    /// Node that suspended.
    pub node: String,
    /// Human decision injected under
    /// [`INTERRUPT_RESUME_KEY`](crate::node::INTERRUPT_RESUME_KEY).
    pub value: Value,
    /// Optional exact checkpoint (from `__checkpoint_id` in the interrupt
    /// payload). `None` resumes from the latest snapshot.
    pub checkpoint_id: Option<String>,
}

/// Time-travel instruction: fork a new timeline from `checkpoint_id`, continue
/// at `node`, optionally replacing the snapshot state.
#[derive(Debug, Clone)]
pub struct ForkCommand {
    /// Snapshot to branch from (see [`CompiledGraph::get_state_history`]).
    pub checkpoint_id: String,
    /// Node the forked run continues at.
    pub node: String,
    /// Full replacement state, when the caller wants to "change the input and
    /// re-run from that line".
    pub state: Option<Value>,
}

/// Unified control command. Exactly one of `resume` / `fork` must be set.
#[derive(Debug, Clone, Default)]
pub struct Command {
    resume: Option<ResumeCommand>,
    fork: Option<ForkCommand>,
}

impl Command {
    /// Resumes an interrupted node with `value`.
    pub fn resume(node: impl Into<String>, value: Value) -> Self {
        Self {
            resume: Some(ResumeCommand {
                node: node.into(),
                value,
                checkpoint_id: None,
            }),
            fork: None,
        }
    }

    /// Pins the resume to an exact checkpoint (the interrupt payload's
    /// `__checkpoint_id`). Only meaningful after [`Command::resume`].
    pub fn with_checkpoint(mut self, checkpoint_id: impl Into<String>) -> Self {
        if let Some(resume) = &mut self.resume {
            resume.checkpoint_id = Some(checkpoint_id.into());
        }
        self
    }

    /// Branches from `checkpoint_id` and continues at `node`.
    pub fn fork(checkpoint_id: impl Into<String>, node: impl Into<String>) -> Self {
        Self {
            resume: None,
            fork: Some(ForkCommand {
                checkpoint_id: checkpoint_id.into(),
                node: node.into(),
                state: None,
            }),
        }
    }

    /// Replaces the fork's base state with a full state JSON object. Only
    /// meaningful after [`Command::fork`].
    pub fn with_state(mut self, state: Value) -> Self {
        if let Some(fork) = &mut self.fork {
            fork.state = Some(state);
        }
        self
    }
}

impl<S: StateSchema> CompiledGraph<S> {
    /// Executes a unified [`Command`] (resume or fork).
    pub async fn invoke_command(&self, command: Command) -> GraphResult<GraphInvocation<S>> {
        match (command.resume, command.fork) {
            (Some(resume), None) => {
                let mut execution = self
                    .create_resume_execution(&resume.node, resume.checkpoint_id.as_deref())
                    .await
                    .ok_or_else(|| {
                        GraphError::ResumeError(format!(
                            "cannot resume '{}': no checkpoint to resume from (attach a checkpointer)",
                            resume.node
                        ))
                    })?;
                execution.pending_interrupt = Some(PendingInterrupt {
                    id: resume.node,
                    value: resume.value,
                    payload: None,
                });
                self.invoke_with_execution(execution).await
            }
            (None, Some(fork)) => {
                let state = match fork.state {
                    Some(value) => Some(serde_json::from_value(value).map_err(|error| {
                        GraphError::StateError(format!(
                            "Command fork state does not fit the graph state: {error}"
                        ))
                    })?),
                    None => None,
                };
                self.fork_from(&fork.checkpoint_id, fork.node, state).await
            }
            (None, None) => Err(GraphError::ExecutionError(
                "Command requires exactly one of resume/fork; none was set".to_string(),
            )),
            (Some(_), Some(_)) => Err(GraphError::ExecutionError(
                "Command requires exactly one of resume/fork; both were set".to_string(),
            )),
        }
    }
}
