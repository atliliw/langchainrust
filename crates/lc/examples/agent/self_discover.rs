//! Self-Discover example — compose a reasoning structure, then solve with it.
//!
//! The composer picks and adapts atomic reasoning modules into task-specific
//! structures; the solver executes the first one. Both are mocks, so the
//! example runs offline.
//!
//! # Run
//! ```bash
//! cargo run --example agent_self_discover
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, Orchestrator, RunContext, SelfDiscoverAgent, SelfDiscoverConfig,
};
use std::sync::{Arc, Mutex};

struct Composer;

#[async_trait]
impl Orchestrator for Composer {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        _task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        println!("  composer: selecting reasoning modules");
        Ok(r#"{"structures":[
                 {"name":"cost_breakdown","steps":[
                    "list every cost component",
                    "sum them",
                    "check the total against the constraints"
                 ]},
                 {"name":"comparison","steps":["compare options"]}
               ]}"#
        .to_string())
    }
}

struct Solver {
    seen: Mutex<Vec<String>>,
}

#[async_trait]
impl Orchestrator for Solver {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        self.seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(task.objective.clone());
        println!("  solver: executing the cost_breakdown structure");
        Ok("Total: 1200 EUR (flight 700 + hotel 450 + local transport 50).".to_string())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Self-Discover example ===\n");

    let solver = Arc::new(Solver {
        seen: Mutex::new(Vec::new()),
    });
    let discover = SelfDiscoverAgent::new(
        Arc::new(Composer),
        solver.clone(),
        SelfDiscoverConfig::new(3),
    );

    let result = discover
        .run_detailed(
            "Plan a two-day trip to Paris under 1500 EUR and break down the cost.",
            &RunContext::new("example-self-discover"),
        )
        .await?;

    println!("\nstructures proposed:");
    for structure in &result.structures {
        println!("  {} -> {:?}", structure.name, structure.steps);
    }
    println!(
        "\nused={} answer={}",
        result.used_structure.name, result.answer
    );
    Ok(())
}
