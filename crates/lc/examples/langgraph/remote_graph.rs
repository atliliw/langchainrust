//! Remote graph (C5): client + server handler over a pluggable transport.
//!
//! The "transport" here is in-process so the example runs offline; swap in
//! `HttpRemoteGraphTransport` (feature `remote-graph`) for real HTTP.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_remote_graph
//! ```

use async_trait::async_trait;
use langchainrust::{
    handle_invoke, AgentState, GraphBuilder, GraphResult, RemoteGraphClient, RemoteGraphTransport,
    StateUpdate, END, START,
};

struct Loopback {
    graph: langchainrust::CompiledGraph<AgentState>,
}

#[async_trait]
impl RemoteGraphTransport for Loopback {
    async fn post_json(&self, _url: &str, body: &str) -> GraphResult<(u16, String)> {
        Ok((200, handle_invoke(&self.graph, body).await?))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let graph = GraphBuilder::<AgentState>::new()
        .add_node_fn("work", |state: &AgentState| {
            let mut next = state.clone();
            next.set_output(format!("remote saw: {}", state.input));
            Ok(StateUpdate::full(next))
        })
        .add_edge(START, "work")
        .add_edge("work", END)
        .compile()?;

    let client = RemoteGraphClient::new(Loopback { graph }, "http://graph.local");
    println!("client posts to {}", client.url());

    let (state, recursion) = client.invoke(&AgentState::new("hello")).await?;
    println!("state.output={:?} recursion={recursion}", state.output);
    Ok(())
}
