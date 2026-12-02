//! `Orchestrator` trait implementations on four concrete agents.
//!
//! Each of `PlanExecuteAgent` / `AdaptiveRAG` / `CorrectiveRAGAgent` /
//! `DeepResearchAgent` bridges its existing `run()` / `invoke()` / `research()`
//! into [`Orchestrator::run_with_context`].

use async_trait::async_trait;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use lc_core::language_models::BaseChatModel;
use lc_rag::RetrieverTrait;

use super::{Orchestrator, RunContext};
use crate::{
    AdaptiveRAG, AdaptiveRAGResult, AgentError, CRAGResult, CorrectiveRAGAgent, DeepResearchAgent,
    PlanExecuteAgent, ResearchReport,
};

#[async_trait]
impl Orchestrator for PlanExecuteAgent {
    type Input = String;
    type Output = String;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        log::debug!(
            target: "lc_agents::orchestrator",
            "PlanExecuteAgent start, trace_id = {}",
            ctx.trace_id
        );
        self.run_with_context_ledger(&input, ctx)
            .await
            .map_err(|e| AgentError::Other(format!("PlanExecute: {e}")))
    }
}

#[async_trait]
impl<M, R> Orchestrator for AdaptiveRAG<M, R>
where
    M: BaseChatModel + Send + Sync,
    M::Error: Send + Sync,
    R: RetrieverTrait + Send + Sync,
{
    type Input = String;
    type Output = AdaptiveRAGResult;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        log::debug!(
            target: "lc_agents::orchestrator",
            "AdaptiveRAG start, trace_id = {}",
            ctx.trace_id
        );
        let result = match self.invoke(&input).await {
            Ok(result) => result,
            Err(error) => {
                let message = format!("AdaptiveRAG: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("AdaptiveRAG")
                        .error(message.clone())
                })
                .await;
                return Err(AgentError::Other(message));
            }
        };
        let reason = result.decision.to_string();
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Plan)
                .orchestrator("AdaptiveRAG")
                .reason(reason)
                .output_hash(content_hash(&result.answer))
        })
        .await;
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Finish)
                .orchestrator("AdaptiveRAG")
                .output_hash(content_hash(&result.answer))
        })
        .await;
        Ok(result)
    }
}

#[async_trait]
impl<M, R> Orchestrator for CorrectiveRAGAgent<M, R>
where
    M: BaseChatModel + Send + Sync,
    M::Error: Send + Sync,
    R: RetrieverTrait + Send + Sync,
{
    type Input = String;
    type Output = CRAGResult;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        log::debug!(
            target: "lc_agents::orchestrator",
            "CorrectiveRAGAgent start, trace_id = {}",
            ctx.trace_id
        );
        let result = match self.invoke(&input).await {
            Ok(result) => result,
            Err(error) => {
                let message = format!("CorrectiveRAG: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("CorrectiveRAG")
                        .error(message.clone())
                })
                .await;
                return Err(AgentError::Other(message));
            }
        };
        let reason = format!(
            "grounded={} sources={}",
            result.grounded,
            result.sources.len()
        );
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Plan)
                .orchestrator("CorrectiveRAG")
                .reason(reason)
                .output_hash(content_hash(&result.answer))
        })
        .await;
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Finish)
                .orchestrator("CorrectiveRAG")
                .output_hash(content_hash(&result.answer))
        })
        .await;
        Ok(result)
    }
}

#[async_trait]
impl<M> Orchestrator for DeepResearchAgent<M>
where
    M: BaseChatModel + Send + Sync,
    M::Error: Send + Sync,
{
    type Input = String;
    type Output = ResearchReport;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        log::debug!(
            target: "lc_agents::orchestrator",
            "DeepResearchAgent start, trace_id = {}",
            ctx.trace_id
        );
        match self.research_with_context(&input, ctx).await {
            Ok(report) => Ok(report),
            Err(error) => {
                let message = error.to_string();
                ctx.record_with(|| {
                    lc_core::decision::DecisionEvent::new(lc_core::decision::DecisionKind::Error)
                        .orchestrator("DeepResearch")
                        .error(message.clone())
                })
                .await;
                Err(AgentError::Other(format!("DeepResearch: {message}")))
            }
        }
    }
}
