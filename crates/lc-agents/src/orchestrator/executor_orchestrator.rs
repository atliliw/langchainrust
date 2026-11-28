//! Bridges an [`AgentExecutor`] into an `Input=String` [`Orchestrator`] while
//! preserving its per-run metrics for aggregate budget accounting.

use async_trait::async_trait;
use std::sync::Arc;

use super::{Orchestrator, RunContext, RunUsage};
use crate::executor::AgentExecutor;
use crate::AgentError;

/// Wraps an [`AgentExecutor`] so it can be used as a worker in `Supervisor`,
/// `GroupChat`, `FanOutFanIn`, etc.
///
/// Unlike a plain `TaskAdapter` over an opaque orchestrator, the wrapper exposes
/// [`AgentExecutor::last_metrics`] through [`Orchestrator::last_usage`], so the
/// shared [`RunGovernor`](super::RunGovernor) records exact token usage instead
/// of a `chars/4` estimate.
pub struct ExecutorOrchestrator {
    executor: Arc<AgentExecutor>,
}

impl ExecutorOrchestrator {
    /// Wraps the executor.
    pub fn new(executor: Arc<AgentExecutor>) -> Self {
        Self { executor }
    }

    /// The wrapped executor.
    pub fn executor(&self) -> &Arc<AgentExecutor> {
        &self.executor
    }
}

#[async_trait]
impl Orchestrator for ExecutorOrchestrator {
    type Input = String;
    type Output = String;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        if let Some(governor) = &ctx.governor {
            governor.check()?;
        }
        self.executor.invoke(input).await
    }

    fn last_usage(&self) -> Option<RunUsage> {
        self.executor.last_metrics().map(|metrics| RunUsage {
            tokens: metrics.total_tokens,
            // AgentMetrics does not carry cost; a CostTracker owner can add it
            // through `RunGovernor::record_cost_usd`.
            cost_usd: None,
        })
    }
}
