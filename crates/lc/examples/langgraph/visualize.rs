//! Graph visualization (C4): Mermaid + Graphviz with conditional edges and a
//! nested subgraph.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_visualize
//! ```

use langchainrust::{
    AgentState, FunctionRouter, GraphBuilder, GraphFormat, StateGraph, StateUpdate, END, START,
};
use std::collections::HashMap;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let subgraph = GraphBuilder::<AgentState>::new()
        .add_node_fn("child", |state| Ok(StateUpdate::full(state.clone())))
        .add_edge(START, "child")
        .add_edge("child", END)
        .compile()?;

    let mut graph = StateGraph::<AgentState>::new();
    graph.add_node_fn("decide", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_node_fn("agent:one", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_subgraph_same_state("nested", subgraph);
    graph.set_conditional_router(
        "route",
        FunctionRouter::new(|_state: &AgentState| "agent:one".to_string()),
    );
    graph.add_conditional_edges(
        "decide",
        "route",
        HashMap::from([("agent:one".to_string(), "agent:one".to_string())]),
        Some(END.to_string()),
    );
    graph.add_edge("agent:one", "nested");
    graph.add_edge("nested", END);
    graph.set_entry_point("decide");

    let compiled = graph.compile()?;

    let mermaid = compiled.visualize(GraphFormat::Mermaid);
    println!("{mermaid}");
    // Node id is sanitized; labels keep the original punctuation.
    assert!(mermaid.contains("agent_one[\"agent:one\"]"));
    assert!(mermaid.contains("-->|route/agent:one| agent_one"));
    assert!(mermaid.contains("subgraph nested"));
    assert!(mermaid.contains("nested_child[\"child\"]"));
    assert!(mermaid.contains("-.->|default| END"));

    let dot = compiled.visualize(GraphFormat::Graphviz);
    println!("{dot}");
    assert!(dot.contains("subgraph cluster_nested"));
    assert!(dot.contains("\"decide\" -> \"agent:one\" [label=\"route/agent:one\"]"));
    assert!(dot.contains("style=dashed"));

    println!("C4 visualization checks passed.");
    Ok(())
}
