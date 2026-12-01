//! Graph-as-Tool (C5): expose a compiled graph as a [`BaseTool`].
//!
//! A graph is often the right unit for a sub-task (a research graph, a document
//! pipeline, a state machine with retries). Wrapping it as a tool lets a normal
//! ReAct / function-calling agent call it like any other function while the
//! graph keeps its own state, checkpoints, and streaming.
//!
//! Input/output are mapped explicitly: the tool receives a JSON value (parsed
//! from the model's argument string) and the graph state is turned back into a
//! string observation. The graph runs through `invoke`, so interrupt semantics
//! surface as a tool execution error unless a resume path is driven separately.

use std::sync::Arc;

use async_trait::async_trait;
use lc_core::tools::{BaseTool, ToolError};
use lc_langgraph::{AgentState, CompiledGraph, StateSchema};
use serde_json::Value;

/// A compiled graph exposed as a tool.
pub struct GraphTool<S: StateSchema> {
    name: String,
    description: String,
    graph: CompiledGraph<S>,
    input_mapper: Arc<dyn Fn(Value) -> Result<S, String> + Send + Sync>,
    output_mapper: Arc<dyn Fn(&S) -> String + Send + Sync>,
}

impl<S: StateSchema> GraphTool<S> {
    /// Builds a tool from a graph plus the JSON→state and state→text mappers.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        graph: CompiledGraph<S>,
        input_mapper: impl Fn(Value) -> Result<S, String> + Send + Sync + 'static,
        output_mapper: impl Fn(&S) -> String + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            graph,
            input_mapper: Arc::new(input_mapper),
            output_mapper: Arc::new(output_mapper),
        }
    }

    /// The wrapped graph.
    pub fn graph(&self) -> &CompiledGraph<S> {
        &self.graph
    }
}

impl GraphTool<AgentState> {
    /// Convenience adapter for `AgentState` graphs.
    ///
    /// Accepts either a JSON string (`"research rust"`) or an object
    /// `{"input": "research rust"}`; returns the graph's `output`, falling back
    /// to the rendered `messages` when no output was set.
    pub fn for_agent_state(
        name: impl Into<String>,
        description: impl Into<String>,
        graph: CompiledGraph<AgentState>,
    ) -> Self {
        Self::new(
            name,
            description,
            graph,
            |value| match value {
                Value::String(text) => Ok(AgentState::new(text)),
                Value::Object(mut map) => {
                    let input = map
                        .remove("input")
                        .and_then(|value| value.as_str().map(str::to_string))
                        .ok_or_else(|| "expected a string or {\"input\": \"...\"}".to_string())?;
                    Ok(AgentState::new(input))
                }
                other => Err(format!(
                    "expected a string or {{\"input\": \"...\"}}, got {other}"
                )),
            },
            |state| match &state.output {
                Some(output) => output.clone(),
                None => state
                    .messages
                    .iter()
                    .map(|message| message.content.clone())
                    .collect::<Vec<_>>()
                    .join("\n"),
            },
        )
    }
}

#[async_trait]
impl<S: StateSchema> BaseTool for GraphTool<S> {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        // Models usually send JSON arguments, but a plain-text argument should
        // still work; prefer JSON, fall back to a string value.
        let value = serde_json::from_str::<Value>(&input).unwrap_or(Value::String(input));
        let graph_input = (self.input_mapper)(value).map_err(ToolError::InvalidInput)?;
        let invocation = self
            .graph
            .invoke(graph_input)
            .await
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        Ok((self.output_mapper)(&invocation.final_state))
    }

    fn args_schema(&self) -> Option<Value> {
        Some(serde_json::json!({
            "type": "object",
            "properties": {
                "input": {"type": "string", "description": "Objective passed to the graph"}
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_langgraph::{StateUpdate, END, START};

    fn echo_graph() -> CompiledGraph<AgentState> {
        lc_langgraph::GraphBuilder::<AgentState>::new()
            .add_node_fn("echo", |state| {
                let mut next = state.clone();
                next.set_output(format!("graph saw: {}", state.input));
                Ok(StateUpdate::full(next))
            })
            .add_edge(START, "echo")
            .add_edge("echo", END)
            .compile()
            .unwrap()
    }

    #[tokio::test]
    async fn graph_tool_runs_the_graph() {
        let tool = GraphTool::for_agent_state("echo_graph", "echoes input", echo_graph());
        assert_eq!(tool.name(), "echo_graph");
        let output = tool.run(r#""hello""#.to_string()).await.unwrap();
        assert_eq!(output, "graph saw: hello");
    }

    #[tokio::test]
    async fn graph_tool_accepts_an_input_object() {
        let tool = GraphTool::for_agent_state("echo_graph", "echoes input", echo_graph());
        let output = tool
            .run(r#"{"input":"object form"}"#.to_string())
            .await
            .unwrap();
        assert_eq!(output, "graph saw: object form");
    }

    #[tokio::test]
    async fn graph_tool_rejects_bad_input() {
        let tool = GraphTool::for_agent_state("echo_graph", "echoes input", echo_graph());
        let error = tool.run(r#"{"nope":1}"#.to_string()).await.unwrap_err();
        assert!(matches!(error, ToolError::InvalidInput(_)), "{error}");
    }
}
