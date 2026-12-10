use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use lc_agents::{
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent,
    ToolInput,
};
use lc_core::{
    runnables::RunnableConfig,
    tools::{BaseTool, ToolError},
};
use lc_evaluation::{
    AgentAssertion, AgentRunResult, AgentTask, AgentTaskAgent, AgentTaskDataset, AgentTaskRunner,
    EvalError, ToolExpectation,
};
use lc_rag::{bm25::ChunkedBM25Retriever, ChunkedDocumentStore};
use lc_testkit::{ExecutorAgent, ToolRecorder};
use lc_vector_stores::Document;
use serde_json::json;

struct OfflineAgent;

#[async_trait]
impl BaseAgent for OfflineAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        _: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if let Some(step) = steps.last() {
            return Ok(AgentOutput::Finish(AgentFinish::new(
                step.observation.clone(),
                "",
            )));
        }
        let input = inputs.values().next().unwrap();
        let (tool, args) = match input.as_str() {
            "lookup" => ("lookup", json!({"query":"capital"})),
            "calculate" => ("calculator", json!({"expression":"2+2"})),
            _ => ("retrieve", json!({"query":"refund policy"})),
        };
        Ok(AgentOutput::Action(AgentAction {
            tool: tool.into(),
            tool_input: ToolInput::Object { value: args },
            log: String::new(),
            tool_call_id: Some("call-1".into()),
            server_executed: false,
        }))
    }
}

struct OfflineTool(&'static str);

#[async_trait]
impl BaseTool for OfflineTool {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "Offline evaluation tool"
    }
    async fn run(&self, input: String) -> Result<String, ToolError> {
        let args: serde_json::Value =
            serde_json::from_str(&input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        match self.0 {
            "lookup" if args["query"] == "capital" => Ok("Paris".into()),
            "calculator" if args["expression"] == "2+2" => Ok("4".into()),
            "retrieve" => {
                let mut retriever =
                    ChunkedBM25Retriever::new(Arc::new(ChunkedDocumentStore::new()));
                retriever
                    .add_documents(vec![Document::new(
                        "The refund policy allows returns within 30 days.",
                    )
                    .with_id("refund-doc")])
                    .unwrap();
                let results = retriever.search(args["query"].as_str().unwrap_or_default(), 1);
                let hit = results
                    .first()
                    .ok_or_else(|| ToolError::ExecutionFailed("no matching document".into()))?;
                Ok(json!({"source": hit.parent_id, "answer": hit.content()}).to_string())
            }
            _ => Err(ToolError::InvalidInput("unexpected input".into())),
        }
    }
}

// Application-specific mapping: the executor adapter does not extract sources itself.
struct SourceAdapter(ExecutorAgent);

#[async_trait]
impl AgentTaskAgent for SourceAdapter {
    async fn run_task(&self, task: &AgentTask) -> Result<AgentRunResult, EvalError> {
        let mut run = self.0.run_task(task).await?;
        for event in &run.tool_events {
            if event.tool == "retrieve" {
                if let Some(source) = event
                    .result
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
                    .and_then(|v| v["source"].as_str().map(str::to_owned))
                {
                    run.sources.push(source);
                }
            }
        }
        Ok(run)
    }
}

#[tokio::test]
async fn evaluates_real_executor_tool_calls_and_retrieval_sources() {
    let recorder = ToolRecorder::new();
    let tools: Vec<Arc<dyn BaseTool>> = vec![
        Arc::new(OfflineTool("lookup")),
        Arc::new(OfflineTool("calculator")),
        Arc::new(OfflineTool("retrieve")),
    ];
    let executor =
        Arc::new(AgentExecutor::new(Arc::new(OfflineAgent), tools).hook(recorder.clone()));
    let agent = SourceAdapter(ExecutorAgent::new(executor, recorder));
    let dataset = AgentTaskDataset::new(vec![
        AgentTask::new("lookup", "lookup")
            .with_assertion(AgentAssertion::Contains {
                text: "Paris".into(),
            })
            .with_expected_tool(
                ToolExpectation::new("lookup").with_argument("query", json!("capital")),
            ),
        AgentTask::new("calculate", "calculate")
            .with_assertion(AgentAssertion::Contains { text: "4".into() })
            .with_expected_tool(
                ToolExpectation::new("calculator").with_argument("expression", json!("2+2")),
            ),
        AgentTask::new("rag", "rag")
            .with_expected_tool(
                ToolExpectation::new("retrieve").with_argument("query", json!("refund policy")),
            )
            .with_expected_source("refund-doc"),
    ]);
    let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();
    assert_eq!(report.summary.passed, 3, "{:?}", report.failures);
    assert!(report
        .results
        .iter()
        .all(|result| result.duration_ms.is_some()));
    assert_eq!(report.results[2].sources, vec!["refund-doc"]);
}
