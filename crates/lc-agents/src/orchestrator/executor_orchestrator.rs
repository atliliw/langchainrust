//! Bridges an [`AgentExecutor`] into an `Input=String` [`Orchestrator`] while
//! preserving its per-run metrics for aggregate budget accounting.

use async_trait::async_trait;
use std::sync::Arc;

use super::{Orchestrator, OrchestratorOutcome, RunContext, RunUsage};
use crate::executor::AgentExecutor;
use crate::AgentError;

/// Wraps an [`AgentExecutor`] so it can be used as a worker in `Supervisor`,
/// `GroupChat`, `FanOutFanIn`, etc.
///
/// Unlike a plain `TaskAdapter` over an opaque orchestrator, the wrapper exposes
/// [`AgentExecutor::last_metrics`] through [`Orchestrator::last_usage`], and its
/// measured entry point returns this call's usage directly, so the shared
/// [`RunGovernor`](super::RunGovernor) records exact token usage instead of a
/// `chars/4` estimate even when workers run concurrently.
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
        self.run_with_context_measured(input, ctx).await?.output
    }

    async fn run_with_context_measured(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<OrchestratorOutcome<Self::Output>, AgentError> {
        if let Some(governor) = &ctx.governor {
            governor.check()?;
        }
        let input_chars = input.chars().count();
        let measured = self.executor.invoke_measured(input).await?;
        let usage = RunUsage {
            tokens: measured.total_tokens,
            cost_usd: measured.cost_usd,
        };
        if let Some(governor) = &ctx.governor {
            // Direct users of this orchestrator must see the aggregate budget
            // advance too; `TaskAdapter` skips already-recorded usage.
            match usage.tokens {
                Some(tokens) => governor.record_tokens(tokens),
                None => {
                    let output_chars = measured
                        .output
                        .as_ref()
                        .map(|output| output.chars().count())
                        .unwrap_or(0);
                    governor.record_estimated_tokens(input_chars + output_chars);
                }
            }
            if let Some(cost) = usage.cost_usd {
                governor.record_cost_usd(cost);
            }
        }
        Ok(OrchestratorOutcome {
            output: measured.output,
            usage: Some(usage),
            usage_recorded: true,
        })
    }

    fn last_usage(&self) -> Option<RunUsage> {
        self.executor.last_metrics().map(|metrics| RunUsage {
            tokens: metrics.total_tokens,
            cost_usd: self.executor.last_cost_usd(),
        })
    }
}
