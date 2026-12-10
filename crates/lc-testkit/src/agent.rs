//! Offline Agent adapter over [`ReplayProvider`](crate::ReplayProvider).
//!
//! The first Agent-task evaluation version is answer-only: one recorded chat
//! response becomes one [`AgentRunResult`] with no tool events. This keeps the
//! evaluator decoupled from the executor while Agent A is still changing the
//! execution path.
//!
//! A real adapter must populate [`AgentToolEvent`] from call-level executor
//! events. Until that event stream exists, do not infer tools from the final
//! answer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use lc_agents::hooks::{
    AgentHook, HookError, ToolCallContext, ToolErrorContext, ToolResultContext,
};
use lc_agents::AgentExecutor;
use lc_core::language_models::BaseChatModel;
use lc_evaluation::{
    AgentRunResult, AgentTask, AgentTaskAgent, AgentToolEvent, AgentToolStatus, EvalError,
    TokenUsage,
};
use lc_schema::Message;

use crate::ReplayProvider;

/// Answer-only offline Agent backed by a replay queue.
///
/// Each task sends one human message to the next recorded response. Tool calls
/// are deliberately not synthesized: `tool_events` stays empty, so tool
/// expectations are reported as unmet rather than guessed.
#[derive(Clone)]
pub struct ReplayAgent {
    provider: ReplayProvider,
}

impl ReplayAgent {
    /// Wraps a replay provider as an Agent under test.
    pub fn new(provider: ReplayProvider) -> Self {
        Self { provider }
    }

    /// Number of recordings left in the shared queue.
    pub fn remaining(&self) -> usize {
        self.provider.len()
    }
}

#[async_trait]
impl AgentTaskAgent for ReplayAgent {
    async fn run_task(&self, task: &AgentTask) -> Result<AgentRunResult, EvalError> {
        let messages = vec![Message::human(task.input.clone())];
        let result = self
            .provider
            .chat(messages, None)
            .await
            .map_err(|error| EvalError::PredictorError(error.to_string()))?;

        let model = result.model.clone();
        let token_usage = result.token_usage.map(|usage| TokenUsage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            model: Some(model),
        });
        let mut run = AgentRunResult::completed(result.content);
        if let Some(usage) = token_usage {
            run = run.with_token_usage(usage);
        }
        Ok(run)
    }
}

/// Records tool calls made by an [`AgentExecutor`] into evaluation events.
///
/// Build the executor with `.hook(recorder.clone())`, then wrap it with
/// [`ExecutorAgent`]. The recorder is single-run-at-a-time: call
/// [`ToolRecorder::begin_run`] (or use one `ExecutorAgent` per task) before each
/// run. [`ExecutorAgent`] serializes runs that share a recorder.
///
/// Events are created by [`AgentHook::on_tool_resolved`], i.e. after the final
/// hook/approval rewrite and immediately before execution. Rejected, skipped
/// and denied calls do not produce an event.
#[derive(Clone, Default)]
pub struct ToolRecorder {
    state: Arc<Mutex<RecorderState>>,
    /// Serializes runs that share this recorder. Held by `ExecutorAgent` for
    /// the whole task, so separate adapters wrapping the same recorder cannot
    /// clear each other's events either.
    run_lock: Arc<futures_util::lock::Mutex<()>>,
}

#[derive(Default)]
struct RecorderState {
    events: Vec<AgentToolEvent>,
    starts: HashMap<String, Instant>,
}

impl ToolRecorder {
    /// Creates an empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears events and timers before a new task.
    pub fn begin_run(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.events.clear();
        state.starts.clear();
    }

    /// Takes the events recorded since [`begin_run`](Self::begin_run).
    pub fn take_events(&self) -> Vec<AgentToolEvent> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut state.events)
    }
}

impl AgentHook for ToolRecorder {
    fn on_tool_resolved(&self, ctx: &ToolCallContext) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let call_id = if ctx.tool_id.is_empty() {
            format!("{}#{}", ctx.name, state.events.len() + 1)
        } else {
            ctx.tool_id.clone()
        };
        state.starts.insert(call_id.clone(), Instant::now());
        state.events.push(AgentToolEvent::new(
            call_id,
            ctx.name.clone(),
            ctx.arguments.clone(),
            // Until on_after_tool_call proves success, the call is unknown.
            AgentToolStatus::Unknown,
        ));
    }

    fn on_tool_error(&self, ctx: &ToolErrorContext) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = if ctx.tool_id.is_empty() {
            state.events.iter().rposition(|event| {
                event.tool == ctx.name && event.status == AgentToolStatus::Unknown
            })
        } else {
            state
                .events
                .iter()
                .rposition(|event| event.call_id == ctx.tool_id)
        };
        if let Some(index) = index {
            let call_id = state.events[index].call_id.clone();
            let duration_ms = state
                .starts
                .remove(&call_id)
                .map(|started| started.elapsed().as_millis() as u64);
            let event = &mut state.events[index];
            event.status = if ctx.definitely_not_executed {
                AgentToolStatus::Error
            } else {
                AgentToolStatus::Unknown
            };
            event.error = Some(ctx.error.clone());
            event.duration_ms = duration_ms;
        }
    }

    fn on_after_tool_call(&self, ctx: &mut ToolResultContext) -> Result<(), HookError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = if ctx.tool_id.is_empty() {
            state.events.iter().rposition(|event| {
                event.tool == ctx.name && event.status == AgentToolStatus::Unknown
            })
        } else {
            state
                .events
                .iter()
                .rposition(|event| event.call_id == ctx.tool_id)
        };
        if let Some(index) = index {
            let call_id = state.events[index].call_id.clone();
            let duration_ms = state
                .starts
                .remove(&call_id)
                .map(|started| started.elapsed().as_millis() as u64);
            let event = &mut state.events[index];
            event.status = AgentToolStatus::Ok;
            event.result = Some(ctx.result.clone());
            event.duration_ms = duration_ms;
        }
        Ok(())
    }
}

/// [`AgentTaskAgent`] adapter over a real [`AgentExecutor`].
///
/// The executor must be built with a [`ToolRecorder`] hook so call-level tool
/// events are captured from execution, not inferred from the final answer.
/// Token/cost usage is not synthesized here; it stays `None` unless the
/// executor exposes it through a later adapter.
///
/// [`ToolRecorder`] holds one run's events at a time, so this adapter serializes
/// `run_task` calls that share the recorder (clones and separate adapters
/// wrapping the same recorder). Concurrent evaluation tasks wait rather than
/// clearing each other's recorder.
#[derive(Clone)]
pub struct ExecutorAgent {
    executor: Arc<AgentExecutor>,
    recorder: ToolRecorder,
}

impl ExecutorAgent {
    /// Wraps an executor that was built with `recorder` as a hook.
    pub fn new(executor: Arc<AgentExecutor>, recorder: ToolRecorder) -> Self {
        Self { executor, recorder }
    }
}

#[async_trait]
impl AgentTaskAgent for ExecutorAgent {
    async fn run_task(&self, task: &AgentTask) -> Result<AgentRunResult, EvalError> {
        // The recorder is single-run; serialize calls that share it.
        let _run_guard = self.recorder.run_lock.lock().await;
        self.recorder.begin_run();
        let started = Instant::now();
        match self.executor.invoke(task.input.clone()).await {
            Ok(answer) => {
                let events = self.recorder.take_events();
                Ok(AgentRunResult::completed(answer)
                    .with_tool_events(events)
                    .with_duration_ms(started.elapsed().as_millis() as u64))
            }
            Err(error) => {
                let events = self.recorder.take_events();
                Ok(AgentRunResult::failed("run", error.to_string())
                    .with_tool_events(events)
                    .with_duration_ms(started.elapsed().as_millis() as u64))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use lc_agents::approval::{ApprovalDecision, ApprovalHandler};
    use lc_agents::hooks::ToolCallAction;
    use lc_agents::{AgentAction, AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent};
    use lc_core::language_models::LLMResult;
    use lc_core::tools::{BaseTool, ToolError};
    use lc_evaluation::{AgentTaskDataset, AgentTaskRunner};
    use std::time::Duration;

    struct OneToolAgent;

    #[async_trait]
    impl BaseAgent for OneToolAgent {
        async fn plan(
            &self,
            steps: &[AgentStep],
            _inputs: &HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            if steps.is_empty() {
                return Ok(AgentOutput::Action(AgentAction {
                    tool: "echo".to_string(),
                    tool_input: lc_agents::ToolInput::Object {
                        value: serde_json::json!({"text": "hi"}),
                    },
                    log: String::new(),
                    tool_call_id: Some("call-1".to_string()),
                    server_executed: false,
                }));
            }
            Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
        }
    }

    struct EchoTool;

    #[async_trait]
    impl BaseTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            "echoes"
        }

        async fn run(&self, input: String) -> Result<String, ToolError> {
            Ok(input)
        }
    }

    #[tokio::test]
    async fn replay_agent_returns_recorded_answer() {
        let provider = ReplayProvider::single(LLMResult {
            content: "4".to_string(),
            model: "replay".to_string(),
            ..Default::default()
        });
        let agent = ReplayAgent::new(provider);
        let task = AgentTask::new("case-1", "2+2?");
        let result = agent.run_task(&task).await.unwrap();
        assert_eq!(result.answer.as_deref(), Some("4"));
        assert!(result.tool_events.is_empty());
    }

    #[tokio::test]
    async fn executor_agent_records_real_tool_events() {
        let recorder = ToolRecorder::new();
        let executor = std::sync::Arc::new(
            AgentExecutor::new(
                std::sync::Arc::new(OneToolAgent),
                vec![std::sync::Arc::new(EchoTool)],
            )
            .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let task = AgentTask::new("case-1", "hi");

        let result = agent.run_task(&task).await.unwrap();
        assert_eq!(result.status, lc_evaluation::AgentRunStatus::Completed);
        assert_eq!(result.answer.as_deref(), Some("done"));
        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].tool, "echo");
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Ok);
        assert!(result.tool_events[0].result.is_some());
    }

    #[tokio::test]
    async fn replay_agent_scores_offline_answer_task() {
        let provider = ReplayProvider::single(LLMResult {
            content: "4".to_string(),
            model: "replay".to_string(),
            ..Default::default()
        });
        let agent = ReplayAgent::new(provider);
        let dataset = AgentTaskDataset::new(vec![
            AgentTask::new("case-1", "2+2?").with_expected_answer("4")
        ]);

        let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();
        assert!(report.results[0].passed);
        assert_eq!(report.summary.pass_rate, 1.0);
    }

    struct Echo2Tool;

    #[async_trait]
    impl BaseTool for Echo2Tool {
        fn name(&self) -> &str {
            "echo2"
        }

        fn description(&self) -> &str {
            "echoes after a hook rename"
        }

        async fn run(&self, input: String) -> Result<String, ToolError> {
            Ok(input)
        }
    }

    struct RewriteHook;

    impl AgentHook for RewriteHook {
        fn on_before_tool_call(&self, _ctx: &mut ToolCallContext) -> ToolCallAction {
            ToolCallAction::Modify {
                name: "echo2".to_string(),
                arguments: serde_json::json!({"text": "changed"}),
            }
        }
    }

    struct ModifyApproval;

    #[async_trait]
    impl ApprovalHandler for ModifyApproval {
        async fn approve(&self, _ctx: &ToolCallContext) -> ApprovalDecision {
            ApprovalDecision::Modify {
                arguments: serde_json::json!({"text": "approved"}),
                note: "operator edit".to_string(),
            }
        }
    }

    struct SlowEchoTool;

    #[async_trait]
    impl BaseTool for SlowEchoTool {
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            "echoes after a short delay"
        }

        async fn run(&self, input: String) -> Result<String, ToolError> {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok(input)
        }
    }

    #[tokio::test]
    async fn recorder_uses_the_hook_modified_final_call() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(Echo2Tool)])
                .hook(RewriteHook)
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let result = agent
            .run_task(&AgentTask::new("case-1", "hi"))
            .await
            .unwrap();

        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].tool, "echo2");
        assert_eq!(
            result.tool_events[0].arguments,
            serde_json::json!({"text": "changed"})
        );
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Ok);
    }

    #[tokio::test]
    async fn recorder_uses_the_approval_modified_final_call() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(EchoTool)])
                .with_approval(Arc::new(ModifyApproval))
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let result = agent
            .run_task(&AgentTask::new("case-1", "hi"))
            .await
            .unwrap();

        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].tool, "echo");
        assert_eq!(
            result.tool_events[0].arguments,
            serde_json::json!({"text": "approved"})
        );
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Ok);
    }

    #[tokio::test]
    async fn concurrent_executor_agent_runs_do_not_mix_recordings() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(SlowEchoTool)])
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let first = agent.clone();
        let second = agent.clone();

        let first_task = AgentTask::new("a", "hi");
        let second_task = AgentTask::new("b", "hi");
        let (first, second) =
            tokio::join!(first.run_task(&first_task), second.run_task(&second_task));
        let first = first.unwrap();
        let second = second.unwrap();

        assert_eq!(first.tool_events.len(), 1);
        assert_eq!(second.tool_events.len(), 1);
    }
    struct ErrorTool;

    #[async_trait]
    impl BaseTool for ErrorTool {
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            "fails after execution"
        }

        async fn run(&self, _input: String) -> Result<String, ToolError> {
            Err(ToolError::ExecutionFailed(
                "lost after dispatch".to_string(),
            ))
        }
    }

    struct DefiniteFailureTool;

    #[async_trait]
    impl BaseTool for DefiniteFailureTool {
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            "rejects invalid input before execution"
        }

        async fn run(&self, _input: String) -> Result<String, ToolError> {
            Err(ToolError::InvalidInput("missing field".to_string()))
        }

        fn error_means_not_executed(&self, error: &ToolError) -> bool {
            matches!(error, ToolError::InvalidInput(_))
        }
    }

    #[tokio::test]
    async fn recorder_marks_an_ambiguous_failure_unknown() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(ErrorTool)])
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let result = agent
            .run_task(&AgentTask::new("case-1", "hi"))
            .await
            .unwrap();

        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Unknown);
        assert!(result.tool_events[0].error.is_some());
    }

    #[tokio::test]
    async fn recorder_marks_a_definite_pre_execution_failure_error() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(DefiniteFailureTool)])
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let result = agent
            .run_task(&AgentTask::new("case-1", "hi"))
            .await
            .unwrap();

        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Error);
        assert!(result.tool_events[0].error.is_some());
    }

    #[tokio::test]
    async fn recorder_marks_a_timeout_unknown() {
        let recorder = ToolRecorder::new();
        let executor = Arc::new(
            AgentExecutor::new(Arc::new(OneToolAgent), vec![Arc::new(SlowEchoTool)])
                .with_tool_timeout(Duration::from_millis(5))
                .hook(recorder.clone()),
        );
        let agent = ExecutorAgent::new(executor, recorder);
        let result = agent
            .run_task(&AgentTask::new("case-1", "hi"))
            .await
            .unwrap();

        assert_eq!(result.tool_events.len(), 1);
        assert_eq!(result.tool_events[0].status, AgentToolStatus::Unknown);
        assert!(result.tool_events[0].error.is_some());
    }
}
