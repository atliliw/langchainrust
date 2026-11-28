//! LATS example — MCTS over actions in a mock environment.
//!
//! The expander proposes actions, the environment executes them, and search
//! backtracks from the deliberate dead end (`wrong`) to the successful
//! `add1` sequence. Everything is offline.
//!
//! # Run
//! ```bash
//! cargo run --example agent_lats
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, LatsAgent, LatsConfig, LatsEnvironment, LatsStep, LatsStepResult,
    Orchestrator, RunContext,
};
use std::sync::Arc;

struct Expander;

#[async_trait]
impl Orchestrator for Expander {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        // At the root offer a tempting but bad branch next to the good one.
        if task.objective.contains("\"path\":[]") {
            println!("  expander: offering [wrong, add1] at the root");
            Ok(r#"{"actions":["wrong","add1"]}"#.to_string())
        } else {
            Ok(r#"{"actions":["add1"]}"#.to_string())
        }
    }
}

struct Evaluator;

#[async_trait]
impl Orchestrator for Evaluator {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        let count = task
            .objective
            .split("count=")
            .skip(1)
            .filter_map(|rest| rest.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        Ok(format!(r#"{{"score":{}}}"#, count as f32 / 3.0))
    }
}

/// A tiny counter environment: three `add1` actions succeed, `wrong` is fatal.
///
/// `CounterEnv` is stateless: the count is derived from the action path, so
/// sibling branches and rollouts never observe each other's side effects.
struct CounterEnv;

#[async_trait]
impl LatsEnvironment for CounterEnv {
    async fn step(
        &self,
        path: &[LatsStep],
        action: &str,
        _ctx: &RunContext,
    ) -> Result<LatsStepResult, AgentError> {
        match action {
            "add1" => {
                let count = path.iter().filter(|step| step.action == "add1").count() + 1;
                println!("  env: add1 -> count={count}");
                Ok(LatsStepResult {
                    observation: format!("count={count}"),
                    done: count >= 3,
                    success: count >= 3,
                })
            }
            "wrong" => {
                println!("  env: wrong -> dead end");
                Ok(LatsStepResult {
                    observation: "dead end".to_string(),
                    done: true,
                    success: false,
                })
            }
            other => Err(AgentError::Other(format!("unknown action {other}"))),
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== LATS example ===\n");

    let lats = LatsAgent::new(
        Arc::new(Expander),
        Arc::new(Evaluator),
        Arc::new(CounterEnv),
        LatsConfig::new(6, 4, 2),
    );

    let result = lats
        .run_detailed("Reach count 3", &RunContext::new("example-lats"))
        .await?;

    println!("\nbest path:");
    for (index, step) in result.best_path.iter().enumerate() {
        println!("  {}. {} -> {}", index + 1, step.action, step.observation);
    }
    println!(
        "\nsuccess={} answer={} nodes={}",
        result.success,
        result.answer,
        result.nodes.len() - 1
    );
    Ok(())
}
