//! HITL + time travel with one command entry (C6), plus C4 visualizations.
//!
//! The graph suspends inside a node with `interrupt(...)`, resumes with a human
//! decision through `Command::resume`, then forks a new timeline from an old
//! checkpoint with `Command::fork` and an override state.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_hitl_command
//! ```

use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use langchainrust::{
    interrupt, AgentState, Command, GraphError, GraphFormat, GraphResult, InterruptibleNode,
    NodeResult, StateUpdate, ThreadSafeMemoryCheckpointer, END, START,
};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== HITL + Command + time travel ===\n");

    let side_effects = Arc::new(AtomicUsize::new(0));
    let counted = side_effects.clone();

    let compiled = langchainrust::GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new(
            "approval",
            move |_state: &AgentState, resume| {
                let resume = resume.cloned();
                let effects = counted.clone();
                Box::pin(async move {
                    match resume {
                        // Second pass: the human answered — do the side effect once.
                        Some(value) => {
                            let mut next = AgentState::new("approved run");
                            next.set_output(format!("approved:{}", value["answer"]));
                            Ok(StateUpdate::full(next))
                        }
                        // First pass: suspend with a question.
                        None => {
                            effects.fetch_add(1, Ordering::SeqCst);
                            Err(interrupt(json!({
                                "kind": "tool_approval",
                                "question": "run the payment tool?",
                            })))
                        }
                    }
                })
                    as Pin<Box<dyn std::future::Future<Output = NodeResult<AgentState>> + Send>>
            },
        ))
        .add_node_fn("finish", |state| {
            let mut next = state.clone();
            next.set_output(format!(
                "final:{}",
                state.output.clone().unwrap_or_default()
            ));
            Ok(StateUpdate::full(next))
        })
        .add_edge(START, "approval")
        .add_edge("approval", "finish")
        .add_edge("finish", END)
        .compile()?
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    println!("graphviz:\n{}", compiled.visualize(GraphFormat::Graphviz));

    // 1. First run suspends.
    let error = compiled
        .invoke(AgentState::new("pay 42"))
        .await
        .unwrap_err();
    let node = match &error {
        GraphError::DynamicInterrupt { node, payload } => {
            println!("interrupted at {node}: {payload}");
            node.clone()
        }
        other => return Err(format!("expected an interrupt, got {other:?}").into()),
    };
    assert_eq!(side_effects.load(Ordering::SeqCst), 1);

    // 2. Resume through the unified command.
    let resumed: GraphResult<_> = compiled
        .invoke_command(Command::resume(node.clone(), json!({"answer": "yes"})))
        .await;
    let resumed = resumed?;
    println!("resumed output: {:?}", resumed.final_state.output);
    assert_eq!(
        side_effects.load(Ordering::SeqCst),
        1,
        "no re-run on resume"
    );

    // 3. Time travel: fork from the first checkpoint with a replacement state.
    let history = compiled.get_state_history().await?;
    let first = history
        .first()
        .ok_or("no checkpoint history (checkpointer missing?)")?;
    let forked_state = AgentState::new("forked input");
    let forked = compiled
        .invoke_command(
            Command::fork(first.id.clone(), "finish")
                .with_state(serde_json::to_value(forked_state)?),
        )
        .await?;
    println!("\nhistory checkpoints: {}", history.len());
    println!("forked at {} -> {:?}", first.id, forked.final_state.output);

    println!("\nmermaid:\n{}", compiled.visualize(GraphFormat::Mermaid));
    Ok(())
}
