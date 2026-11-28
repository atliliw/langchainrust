//! Streaming modes (C2) and the `Send` map-reduce primitive (C3).
//!
//! The first half subscribes to all four LangGraph streaming modes; the second
//! half fans out one branch per state item at runtime and reduces the results
//! in send order. Fully offline.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_modes_and_send
//! ```

use async_trait::async_trait;
use langchainrust::{
    AgentState, AppendReducer, ExecutionStep, GraphBuilder, GraphNode, GraphResult,
    ModeStreamEvent, NodeConfig, NodeResult, Send, SendRouter, StateGraph, StateSchema,
    StateUpdate, StreamMode, END, START,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Emits two tokens and one custom event while completing.
struct EmittingNode;

#[async_trait]
impl GraphNode<AgentState> for EmittingNode {
    async fn execute(
        &self,
        state: &AgentState,
        config: Option<NodeConfig>,
    ) -> NodeResult<AgentState> {
        if let Some(writer) = config.as_ref().and_then(|c| c.stream_writer.as_ref()) {
            writer.token("stream ");
            writer.token("me");
            writer.custom(serde_json::json!({"progress": 100}));
        }
        let mut next = state.clone();
        next.set_output("done".to_string());
        Ok(StateUpdate::full(next))
    }

    fn name(&self) -> &str {
        "emitter"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MapReduceState {
    items: Vec<i64>,
    seed: i64,
    results: Vec<i64>,
    total: i64,
}

impl StateSchema for MapReduceState {}

/// One branch per item, with the item injected through `Send::with_input`.
struct FanOut;

#[async_trait]
impl SendRouter<MapReduceState> for FanOut {
    async fn routes(&self, state: &MapReduceState) -> GraphResult<Vec<Send>> {
        Ok(state
            .items
            .iter()
            .map(|item| Send::new("double").with_input(serde_json::json!({"seed": item})))
            .collect())
    }

    fn declared_targets(&self) -> Vec<String> {
        vec!["double".to_string()]
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== C2: streaming modes ===\n");

    let modes_graph = GraphBuilder::<AgentState>::new()
        .add_node(EmittingNode)
        .add_edge(START, "emitter")
        .add_edge("emitter", END)
        .compile()?;

    let events = modes_graph
        .stream_modes_collected(
            AgentState::new("stream demo".to_string()),
            &[
                StreamMode::Values,
                StreamMode::Updates,
                StreamMode::Messages,
                StreamMode::Custom,
            ],
        )
        .await?;

    for event in &events {
        match event {
            ModeStreamEvent::Values(state) => println!("[values]  {:?}", state.output),
            ModeStreamEvent::Updates { node, update } => {
                println!(
                    "[updates] {node} -> {:?}",
                    update.update.as_ref().and_then(|s| s.output.clone())
                )
            }
            ModeStreamEvent::Messages { node, delta } => {
                println!("[messages] {node} token {delta:?}")
            }
            ModeStreamEvent::Custom { node, payload } => {
                println!("[custom]  {node} {payload}")
            }
        }
    }

    println!("\n=== C3: Send / map-reduce ===\n");

    let mut graph = StateGraph::<MapReduceState>::new();
    graph.add_node_fn("dispatch", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_node_fn("double", |state| {
        let mut next = state.clone();
        next.results = vec![state.seed * 2];
        Ok(StateUpdate::full(next))
    });
    graph.add_node_fn("reduce", |state| {
        let mut next = state.clone();
        next.total = state.results.iter().sum();
        // Append-style reducers expect deltas: return the already-merged
        // `results` untouched by clearing this node's own delta.
        next.results = Vec::new();
        Ok(StateUpdate::full(next))
    });
    graph.add_send("dispatch", "reduce", FanOut);
    graph.add_edge("reduce", END);
    graph.set_reducer(
        "results",
        Arc::new(AppendReducer::<MapReduceState, i64> {
            field_accessor: |state| &state.results,
            field_mutator: |state, values| state.results = values,
        }),
    );
    graph.set_entry_point("dispatch");

    let result = graph
        .compile()?
        .invoke(MapReduceState {
            items: vec![1, 2, 3, 4],
            seed: 0,
            results: vec![],
            total: 0,
        })
        .await?;

    let branches = result
        .steps
        .iter()
        .filter(|step| matches!(step, ExecutionStep::ParallelNode { .. }))
        .count();
    println!("items        : [1, 2, 3, 4]");
    println!("branch count : {branches} (decided at runtime)");
    println!("results      : {:?}", result.final_state.results);
    println!("total        : {}", result.final_state.total);

    Ok(())
}
