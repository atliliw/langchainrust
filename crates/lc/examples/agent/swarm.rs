//! Swarm example — decentralized handoff with shared context variables.
//!
//! Triage receives the request. It carries no answer of its own: it hands the
//! request to Billing with a filled-in context, and Billing answers. The mock
//! agents are offline; swap them for executors behind `TaskAdapter` to go live.
//!
//! # Run
//! ```bash
//! cargo run --example agent_swarm
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, Orchestrator, RunContext, Swarm, SwarmAgent, SwarmConfig,
};
use std::sync::Arc;

struct Triage;

#[async_trait]
impl Orchestrator for Triage {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        _task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        println!("  Triage: classifying request");
        // Hand off with the facts Billing needs, without replaying the prompt.
        Ok(
            r#"{"handoff":"Billing","reason":"payment question","context":{"currency":"EUR","amount":42}}"#
                .to_string(),
        )
    }
}

struct Billing;

#[async_trait]
impl Orchestrator for Billing {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        // The envelope includes the merged context variables.
        assert!(task.objective.contains("\"currency\":\"EUR\""));
        assert!(task.objective.contains("\"amount\":42"));
        println!("  Billing: found the context variables, answering");
        Ok("Charged 42 EUR and sent the receipt.".to_string())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Swarm example ===\n");

    let swarm = Swarm::new(
        vec![
            SwarmAgent::new("Triage", Arc::new(Triage))
                .with_instructions("classify the user request")
                .handoff_to("Billing"),
            SwarmAgent::new("Billing", Arc::new(Billing))
                .with_instructions("handle payments and receipts"),
        ],
        SwarmConfig::new("Triage").with_max_handoffs(4),
    )?;

    let result = swarm
        .run_detailed(
            "I was charged twice for the same order.",
            &RunContext::new("example-swarm"),
        )
        .await?;

    println!("\nhandoffs:");
    for handoff in &result.handoffs {
        println!(
            "  round {}: {} -> {} ({})",
            handoff.round,
            handoff.from,
            handoff.to,
            handoff.reason.as_deref().unwrap_or("no reason")
        );
    }
    println!("\ncontext variables: {:?}", result.context_variables);
    println!(
        "final agent={} rounds={} answer={}",
        result.agent, result.rounds, result.answer
    );
    Ok(())
}
