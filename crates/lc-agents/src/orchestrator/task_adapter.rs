//! `TaskAdapter`: bridges an `Input=String` orchestrator into a child agent consuming [`AgentTask`] (P2-5).

use async_trait::async_trait;
use std::sync::Arc;

use super::{Orchestrator, OrchestratorOutcome, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

/// Adapts an `Input=String` orchestrator into a child agent consuming [`AgentTask`] (P2-5).
///
/// Bridges two orchestrator kinds: a real agent (PlanExecuteAgent /
/// DeepResearchAgent, etc., `Input=String`) wrapped this way can be placed in a
/// `FanOutFanIn` / `SequentialPipeline` that dispatches [`AgentTask`]. Takes the
/// objective and feeds it to the inner orchestrator; when the task declares
/// `allowed_tools`, the consumer (AgentExecutor, etc.) assembles the tool list
/// from that allowlist — this adapter does not filter on its behalf.
pub struct TaskAdapter {
    inner: Arc<dyn Orchestrator<Input = String, Output = String>>,
}

impl TaskAdapter {
    /// Wrap an `Input=String` orchestrator.
    pub fn new(inner: Arc<dyn Orchestrator<Input = String, Output = String>>) -> Self {
        Self { inner }
    }

    /// Wraps an [`AgentExecutor`](crate::executor::AgentExecutor) directly,
    /// preserving its exact token usage for aggregate budget accounting.
    pub fn from_executor(executor: Arc<crate::executor::AgentExecutor>) -> Self {
        Self::new(Arc::new(super::ExecutorOrchestrator::new(executor)))
    }
}

#[async_trait]
impl Orchestrator for TaskAdapter {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        self.run_with_context_measured(task, ctx).await?.output
    }

    async fn run_with_context_measured(
        &self,
        task: Self::Input,
        ctx: &RunContext,
    ) -> Result<OrchestratorOutcome<Self::Output>, AgentError> {
        log::debug!(
            target: "lc_agents::orchestrator",
            "TaskAdapter dispatch objective='{}' trace_id = {}",
            task.objective,
            ctx.trace_id
        );
        if let Some(governor) = &ctx.governor {
            governor.check()?;
        }
        let objective_chars = task.objective.chars().count();
        // The inner measured entry point returns this run's usage together
        // with its output, so parallel branches sharing one context cannot
        // overwrite or consume each other's records.
        let mut outcome = self
            .inner
            .run_with_context_measured(task.objective, ctx)
            .await?;
        if !outcome.usage_recorded {
            if let Some(governor) = &ctx.governor {
                match outcome.usage {
                    Some(usage) => {
                        if let Some(tokens) = usage.tokens {
                            governor.record_tokens(tokens);
                        } else {
                            // The worker ran but did not report tokens.
                            let output_chars = outcome
                                .output
                                .as_ref()
                                .map(|output| output.chars().count())
                                .unwrap_or(0);
                            governor.record_estimated_tokens(objective_chars + output_chars);
                        }
                        if let Some(cost) = usage.cost_usd {
                            governor.record_cost_usd(cost);
                        }
                    }
                    None => {
                        // No usage reporting: keep the documented chars/4
                        // estimate so the aggregate cap still bounds a
                        // multi-worker run.
                        let output_chars = outcome
                            .output
                            .as_ref()
                            .map(|output| output.chars().count())
                            .unwrap_or(0);
                        governor.record_estimated_tokens(objective_chars + output_chars);
                    }
                }
            }
            // Whether or not a governor is attached, mark the usage as handled
            // so an outer adapter does not record it again.
            outcome.usage_recorded = true;
        }
        Ok(outcome)
    }
}

/// Convenience wrapper: converts an `Input=String` orchestrator into a trait object that accepts [`AgentTask`] dispatch.
pub fn task_adapter(
    inner: Arc<dyn Orchestrator<Input = String, Output = String>>,
) -> Arc<dyn Orchestrator<Input = AgentTask, Output = String>> {
    Arc::new(TaskAdapter::new(inner))
}
