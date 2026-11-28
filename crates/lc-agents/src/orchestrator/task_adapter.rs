//! `TaskAdapter`: bridges an `Input=String` orchestrator into a child agent consuming [`AgentTask`] (P2-5).

use async_trait::async_trait;
use std::sync::Arc;

use super::{Orchestrator, RunContext};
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
        let output = self.inner.run_with_context(task.objective, ctx).await?;
        if let Some(governor) = &ctx.governor {
            match self.inner.last_usage() {
                Some(usage) => {
                    if let Some(tokens) = usage.tokens {
                        governor.record_tokens(tokens);
                    } else {
                        // The worker ran but did not report tokens.
                        governor.record_estimated_tokens(objective_chars + output.chars().count());
                    }
                    if let Some(cost) = usage.cost_usd {
                        governor.record_cost_usd(cost);
                    }
                }
                None => {
                    // No usage reporting: keep the documented chars/4 estimate
                    // so the aggregate cap still bounds a multi-worker run.
                    governor.record_estimated_tokens(objective_chars + output.chars().count());
                }
            }
        }
        Ok(output)
    }
}

/// Convenience wrapper: converts an `Input=String` orchestrator into a trait object that accepts [`AgentTask`] dispatch.
pub fn task_adapter(
    inner: Arc<dyn Orchestrator<Input = String, Output = String>>,
) -> Arc<dyn Orchestrator<Input = AgentTask, Output = String>> {
    Arc::new(TaskAdapter::new(inner))
}
