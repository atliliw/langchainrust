//! ReWOO example — plan a tool DAG once, execute it, then solve.
//!
//! The planner emits both tool calls in one shot, with `#E1` referencing the
//! first output. The executor runs them in dependency order and the solver sees
//! every observation once. Tools and models are mocks, so this runs offline.
//!
//! # Run
//! ```bash
//! cargo run --example agent_rewoo
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, Orchestrator, ReWooAgent, ReWooConfig, ReWooToolExecutor, RunContext,
};
use std::sync::Arc;

struct Planner;

#[async_trait]
impl Orchestrator for Planner {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        _task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        println!("  planner: emitting the whole tool DAG");
        Ok(r##"{"steps":[
                 {"id":"E1","tool":"population","input":"Paris","depends_on":[]},
                 {"id":"E2","tool":"double","input":"#E1","depends_on":["E1"]}
               ]}"##
            .to_string())
    }
}

struct Solver;

#[async_trait]
impl Orchestrator for Solver {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        assert!(task.objective.contains("\"tool\":\"population\""));
        assert!(task.objective.contains("\"output\":\"4200000\""));
        println!("  solver: reading the observations once");
        Ok("Twice the population of Paris is 4,200,000.".to_string())
    }
}

struct MockTools;

#[async_trait]
impl ReWooToolExecutor for MockTools {
    async fn execute(
        &self,
        tool: &str,
        input: &str,
        _ctx: &RunContext,
    ) -> Result<String, AgentError> {
        println!("  tool {tool}({input})");
        match tool {
            "population" => Ok("2100000".to_string()),
            "double" => input
                .trim()
                .parse::<u64>()
                .map(|value| (value * 2).to_string())
                .map_err(|error| AgentError::Other(format!("not a number: {error}"))),
            other => Err(AgentError::ToolNotFound(format!("unknown tool {other}"))),
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== ReWOO example ===\n");

    let rewoo = ReWooAgent::new(
        Arc::new(Planner),
        Arc::new(Solver),
        Arc::new(MockTools),
        ReWooConfig::default().with_tools(["population", "double"]),
    );

    let result = rewoo
        .run_detailed(
            "What is twice the population of Paris?",
            &RunContext::new("example-rewoo"),
        )
        .await?;

    println!("\nobservations:");
    for observation in &result.observations {
        println!(
            "  {} {} -> {} (attempts={})",
            observation.step, observation.tool, observation.output, observation.attempts
        );
    }
    println!("\nanswer={}", result.answer);
    Ok(())
}
