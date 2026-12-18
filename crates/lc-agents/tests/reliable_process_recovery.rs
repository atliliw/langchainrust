//! Process-level recovery of an external effect with a lost response.

use std::{collections::HashMap, path::PathBuf, process::Command, sync::Arc, time::Duration};

use async_trait::async_trait;
use lc_agents::{
    executor::FileRunCheckpointer, reliable::FileToolOperationStore, AgentAction, AgentError,
    AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent, ToolInput,
};
use lc_core::{
    runnables::RunnableConfig,
    tools::{BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability},
};

const CHILD_DIR: &str = "LC_RELIABLE_RECOVERY_CHILD_DIR";

struct OneAction;

#[async_trait]
impl BaseAgent for OneAction {
    async fn plan(
        &self,
        steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps.is_empty() {
            Ok(AgentOutput::Action(AgentAction {
                tool: "effect".into(),
                tool_input: ToolInput::Object {
                    value: serde_json::json!({"value": 1}),
                },
                log: String::new(),
                tool_call_id: Some("call-1".into()),
                server_executed: false,
            }))
        } else {
            Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
        }
    }
}

struct EffectTool(PathBuf);

#[async_trait]
impl BaseTool for EffectTool {
    fn name(&self) -> &str {
        "effect"
    }
    fn description(&self) -> &str {
        "writes one simulated external effect"
    }
    fn reliability(&self) -> ToolReliability {
        ToolReliability::Recoverable
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        Err(ToolError::ExecutionFailed(
            "operation context required".into(),
        ))
    }

    async fn run_with_operation(
        &self,
        context: &ToolOperationContext,
        _input: String,
    ) -> Result<String, ToolError> {
        // A second execution is a test failure rather than a hidden duplicate.
        std::fs::write(
            self.0.join("effect_count"),
            if self.0.join("effect_count").exists() {
                "2"
            } else {
                "1"
            },
        )
        .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        std::fs::write(self.0.join("effect_id"), &context.operation_id)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        std::future::pending::<()>().await;
        unreachable!()
    }

    async fn recover_operation(
        &self,
        context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        let original = std::fs::read_to_string(self.0.join("effect_id"))
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        if original != context.operation_id {
            return Err(ToolError::ExecutionFailed("operation id changed".into()));
        }
        Ok(RecoveryResult::Succeeded("effect confirmed".into()))
    }
}

fn executor(dir: &std::path::Path) -> AgentExecutor {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let checkpointer = FileRunCheckpointer::new(dir.join("checkpoints")).unwrap();
    let operations = FileToolOperationStore::new(dir.join("operations"))
        .unwrap()
        .with_claim_ttl(Duration::from_millis(100));
    AgentExecutor::new(
        Arc::new(OneAction),
        vec![Arc::new(EffectTool(workspace.clone()))],
    )
    .with_run_checkpointer(Arc::new(checkpointer), "thread")
    .with_workspace_directory(&workspace)
    .unwrap()
    .with_operation_store(Arc::new(operations))
    .with_tool_timeout(Duration::from_secs(5))
}

#[tokio::test]
async fn recovery_child() {
    let Some(dir) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let result = executor(&PathBuf::from(dir)).invoke("task".into()).await;
    panic!("child returned before parent terminated it: {result:?}");
}

#[tokio::test]
async fn process_restart_reconciles_effect_without_reexecution() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "recovery_child", "--nocapture"])
        .env(CHILD_DIR, dir.path())
        .spawn()
        .unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    while !dir.path().join("workspace/effect_id").exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("child exited before the external effect: {status}");
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child did not reach the external effect");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    child.kill().unwrap();
    child.wait().unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    let answer = executor(dir.path()).invoke("task".into()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("workspace/effect_count")).unwrap(),
        "1"
    );
}
