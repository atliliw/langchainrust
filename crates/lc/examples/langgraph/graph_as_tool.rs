//! Graph-as-Tool (C5): a compiled graph called by a ReAct agent.
//!
//! The mock model asks for the `research_graph` tool on its first turn and
//! finishes on the second. The graph is a normal `CompiledGraph<AgentState>`
//! wrapped by `GraphTool`, so the agent invokes it like any other function.
//! Fully offline.
//!
//! # Run
//! ```bash
//! cargo run --example langgraph_graph_as_tool
//! ```

use async_trait::async_trait;
use futures_util::Stream;
use langchainrust::language_models::ProviderError;
use langchainrust::{
    AgentExecutor, AgentState, BaseChatModel, BaseLanguageModel, BaseTool, GraphBuilder, GraphTool,
    LLMResult, Message, ReActAgent, Runnable, RunnableConfig, StateUpdate, StreamChunk, END, START,
};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Clone)]
struct MockReActModel {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for MockReActModel {
    type Error = ProviderError;

    async fn invoke(
        &self,
        _input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let content = if call == 0 {
            "Thought: I should call the research graph.\n\
             Action: research_graph\n\
             Action Input: rust ownership"
        } else {
            "Thought: the graph returned an observation.\n\
             Final Answer: research_graph executed successfully"
        };
        Ok(LLMResult {
            content: content.to_string(),
            model: "mock-react".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for MockReActModel {
    fn model_name(&self) -> &str {
        "mock-react"
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }

    fn with_temperature(self, _: f32) -> Self {
        self
    }

    fn with_max_tokens(self, _: usize) -> Self {
        self
    }
}

#[async_trait]
impl BaseChatModel for MockReActModel {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        <Self as Runnable<Vec<Message>, LLMResult>>::invoke(self, messages, config).await
    }

    async fn stream_chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        Err(ProviderError::Config("streaming not supported".to_string()))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Graph as Tool ===\n");

    // Counter proving the wrapped graph actually ran inside the agent loop.
    let graph_runs = Arc::new(AtomicUsize::new(0));
    let counted = graph_runs.clone();

    let graph = GraphBuilder::<AgentState>::new()
        .add_node_fn("research", move |state| {
            counted.fetch_add(1, Ordering::SeqCst);
            let mut next = state.clone();
            next.set_output(format!("graph result for: {}", state.input));
            Ok(StateUpdate::full(next))
        })
        .add_edge(START, "research")
        .add_edge("research", END)
        .compile()?;

    let tool: Arc<dyn BaseTool> = Arc::new(GraphTool::for_agent_state(
        "research_graph",
        "Run the research graph. Input: a string objective.",
        graph,
    ));

    let model = MockReActModel {
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let agent = ReActAgent::new(model, vec![tool.clone()], None);
    let executor = AgentExecutor::new(Arc::new(agent), vec![tool]);

    let answer = executor
        .invoke("research rust ownership".to_string())
        .await?;
    println!("agent answer : {answer}");
    println!(
        "graph runs   : {} (invoked through BaseTool inside the agent)",
        graph_runs.load(Ordering::SeqCst)
    );
    assert_eq!(graph_runs.load(Ordering::SeqCst), 1);

    Ok(())
}
