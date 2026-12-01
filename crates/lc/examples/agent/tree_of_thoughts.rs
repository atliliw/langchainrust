//! Tree of Thoughts example — breadth-first thought search with beam pruning.
//!
//! Runs fully offline with mock agents. The generator proposes candidate next
//! thoughts, the evaluator scores each one, and the search keeps only the best
//! states at every depth before expanding further.
//!
//! # Run
//! ```bash
//! cargo run --example agent_tree_of_thoughts
//! ```

use async_trait::async_trait;
use langchainrust::{AgentError, AgentTask, Orchestrator, RunContext, TotConfig, TreeOfThoughts};
use std::sync::{Arc, Mutex};

/// Proposes candidate next thoughts for the current path.
struct Generator {
    seen: Mutex<Vec<String>>,
}

#[async_trait]
impl Orchestrator for Generator {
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

        // First expansion: two competing opening moves.
        // Second expansion: only the beam-surviving state gets expanded.
        let thoughts = if task.objective.contains("Book the flight") {
            r#"{"thoughts":["Reserve the hotel near the venue","Book a red-eye flight"]}"#
        } else {
            r#"{"thoughts":["Book the flight to Paris","Take the train to Lyon"]}"#
        };
        Ok(thoughts.to_string())
    }
}

/// Scores a partial plan from 0.0 to 1.0.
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
        let score = if task.objective.contains("Book a red-eye flight") {
            0.95
        } else if task.objective.contains("Reserve the hotel") {
            0.8
        } else if task.objective.contains("Book the flight to Paris") {
            0.7
        } else {
            0.2
        };
        Ok(format!(r#"{{"score":{score}}}"#))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Tree of Thoughts example ===\n");

    let generator = Arc::new(Generator {
        seen: Mutex::new(Vec::new()),
    });
    let tot = TreeOfThoughts::new(
        generator.clone(),
        Arc::new(Evaluator),
        TotConfig::new(2, 2, 1),
    );

    let result = tot
        .run_detailed(
            "Plan a two-step trip to Paris under a budget",
            &RunContext::new("example-tot"),
        )
        .await?;

    println!("explored states:");
    for state in result.states.iter().skip(1) {
        println!(
            "  #{} parent={:?} score={:?} {:?}",
            state.id, state.parent, state.score, state.content
        );
    }

    println!("\nbest path:");
    for (index, thought) in result.best_path.iter().enumerate() {
        println!("  {}. {thought}", index + 1);
    }
    println!(
        "\nanswer={:?} nodes={} expansions={}",
        result.answer,
        result.nodes,
        generator
            .seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    );
    Ok(())
}
