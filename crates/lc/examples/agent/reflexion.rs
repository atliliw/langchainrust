//! Reflexion example — act → evaluate → self-reflect → retry.
//!
//! Runs fully offline with mock agents. Replace them with real executors
//! (wrapped in `TaskAdapter`) to go live.
//!
//! # Run
//! ```bash
//! cargo run --example agent_reflexion
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentError, AgentTask, Orchestrator, ReflexionAgent, ReflexionConfig, RunContext,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct Actor {
    calls: AtomicUsize,
}

#[async_trait]
impl Orchestrator for Actor {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        let attempt = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        println!("  actor attempt {attempt}");
        if task.objective.contains("add the missing fact") {
            Ok("The capital of France is Paris.".to_string())
        } else {
            Ok("Paris.".to_string())
        }
    }
}

struct Evaluator {
    calls: AtomicUsize,
}

#[async_trait]
impl Orchestrator for Evaluator {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        _task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        let attempt = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt == 1 {
            Ok(
                r#"{"passed":false,"score":0.4,"feedback":"The answer is too terse; state the full fact."}"#
                    .to_string(),
            )
        } else {
            Ok(r#"{"passed":true,"score":0.95}"#.to_string())
        }
    }
}

struct Reflector;

#[async_trait]
impl Orchestrator for Reflector {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        _task: AgentTask,
        _ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        Ok("add the missing fact in a complete sentence".to_string())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Reflexion example ===\n");

    let actor = Arc::new(Actor {
        calls: AtomicUsize::new(0),
    });
    let evaluator = Arc::new(Evaluator {
        calls: AtomicUsize::new(0),
    });
    let reflector: Arc<dyn Orchestrator<Input = AgentTask, Output = String>> = Arc::new(Reflector);

    let reflexion = ReflexionAgent::new(actor, evaluator, reflector, ReflexionConfig::new(3));

    let result = reflexion
        .run_detailed(
            "What is the capital of France?",
            &RunContext::new("example-trace"),
        )
        .await?;

    println!();
    for attempt in &result.attempts {
        println!(
            "attempt {}: passed={} score={:?} answer={:?}",
            attempt.attempt, attempt.passed, attempt.score, attempt.answer
        );
        if let Some(reflection) = &attempt.reflection {
            println!("  reflection: {reflection}");
        }
    }
    println!(
        "\nsuccess={} rounds={} answer={}",
        result.success,
        result.rounds(),
        result.answer
    );
    Ok(())
}
