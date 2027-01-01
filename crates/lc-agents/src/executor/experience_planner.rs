//! Planning-boundary experience injection (0.36.0).
//!
//! The executor does not know how experiences are stored. A host implements
//! [`ExperiencePlanner`] (for example over `lc-memory`'s experience store) and
//! attaches it with
//! [`AgentExecutor::with_experience_planner`](crate::executor::AgentExecutor::with_experience_planner).
//! The planner is called once per planning round, immediately before the model
//! call and after the response cache is bypassed, so returning a prompt
//! corresponds to an actual request.

use std::collections::HashMap;

use async_trait::async_trait;

use crate::executor::AgentError;
use crate::types::AgentStep;

/// Input key carrying the rendered experience block for this round.
pub const EXPERIENCE_INPUT_KEY: &str = "experience";

/// Context passed to an [`ExperiencePlanner`].
pub struct PlanExperienceContext<'a> {
    /// Durable run id (stable across resume).
    pub run_id: &'a str,
    /// Planning iteration.
    pub iteration: usize,
    /// Steps already applied before this planning round.
    pub steps: &'a [AgentStep],
    /// Original run inputs.
    pub inputs: &'a HashMap<String, String>,
}

/// One experience version about to be used by a planning request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperienceUse {
    /// Experience id.
    pub experience_id: String,
    /// Experience version.
    pub version: u64,
}

/// An experience block prepared for one planning round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanExperience {
    /// Rendered low-trust block.
    pub prompt: String,
    /// Versions that will be used if the request is sent.
    pub uses: Vec<ExperienceUse>,
}

/// Supplies the experience block for one planning round.
#[async_trait]
pub trait ExperiencePlanner: Send + Sync {
    /// Prepares the block to prepend to the model input, or `None` when there
    /// is nothing authorized, active and in scope for this round.
    ///
    /// This call **must not** record usage yet: a budget hook may still reject
    /// the request. Implementations re-read the store every round so a
    /// revocation or revision between rounds takes effect immediately.
    async fn experience_for_plan(
        &self,
        context: &PlanExperienceContext<'_>,
    ) -> Result<Option<PlanExperience>, AgentError>;

    /// Records that this run **prepared** to use these experience versions.
    ///
    /// Called after the pre-call checks (hooks and remaining budget) pass. A
    /// strict audit failure stops the model request; the reservation is
    /// released by the executor.
    async fn prepare_experience(
        &self,
        _run_id: &str,
        _uses: &[ExperienceUse],
    ) -> Result<(), AgentError> {
        Ok(())
    }

    /// Records that the framework is **attempting to start** the model request.
    ///
    /// The executor calls this inside the request future, immediately before
    /// invoking the agent. The record and the actual call are separate
    /// asynchronous operations: a timeout while this write is in flight, or a
    /// crash between the write and the call, may leave an attempt record for a
    /// request that never ran. This state is not proof of remote receipt.
    async fn start_experience(
        &self,
        _run_id: &str,
        _uses: &[ExperienceUse],
    ) -> Result<(), AgentError> {
        Ok(())
    }
}

impl super::AgentExecutor {
    /// Attach a per-call planning layer while retaining the underlying usage audit.
    /// The returned executor shares the same tool, budget and checkpoint state.
    pub fn scoped_planner(
        &self,
        wrap: impl FnOnce(
            Option<std::sync::Arc<dyn ExperiencePlanner>>,
        ) -> Option<std::sync::Arc<dyn ExperiencePlanner>>,
    ) -> Self {
        let mut scoped = self.clone_for_task();
        scoped.experience_planner = wrap(scoped.experience_planner.take());
        scoped
    }
}
