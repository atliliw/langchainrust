//! Offline crash-recovery demo: one external effect, one process killed, one
//! recovery, and no duplicate charge.
//!
//! Run:
//! ```bash
//! cargo run -p langchainrust --example agent_reliable_recovery
//! ```
//!
//! The example spawns itself in child mode, waits until the fake payment has
//! been written, kills that process, then invokes the same thread again. The
//! operation journal plus run checkpoint must recover the tool result without
//! executing the payment a second time.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use langchainrust::agents::{
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep,
    FileRunCheckpointer,
};
use langchainrust::core::runnables::RunnableConfig;
use langchainrust::{
    BaseAgent, BaseTool, RecoveryResult, ToolError, ToolInput, ToolOperationContext,
    ToolReliability,
};

const CHILD_DIR: &str = "LC_RELIABLE_DEMO_DIR";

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
                tool: "charge_card".into(),
                tool_input: ToolInput::Object {
                    value: serde_json::json!({"amount": 10}),
                },
                log: String::new(),
                tool_call_id: Some("call-1".into()),
                server_executed: false,
            }))
        } else {
            Ok(AgentOutput::Finish(AgentFinish::new("order completed", "")))
        }
    }
}

struct ChargeCard(PathBuf);

#[async_trait]
impl BaseTool for ChargeCard {
    fn name(&self) -> &str {
        "charge_card"
    }

    fn description(&self) -> &str {
        "charges a fake card once per operation id"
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
        let count = if self.0.join("effect_count").exists() {
            2
        } else {
            1
        };
        std::fs::write(self.0.join("effect_count"), count.to_string())
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        std::fs::write(self.0.join("effect_id"), &context.operation_id)
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        // Simulate a provider call whose response never returns. The parent
        // process kills this process while this future is pending.
        std::future::pending::<()>().await;
        unreachable!()
    }

    async fn recover_operation(
        &self,
        context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        let id = std::fs::read_to_string(self.0.join("effect_id"))
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        if id == context.operation_id {
            Ok(RecoveryResult::Succeeded("receipt confirmed".into()))
        } else {
            Ok(RecoveryResult::ConfirmedNotExecuted)
        }
    }
}

fn executor(dir: &Path) -> AgentExecutor {
    let workspace = dir.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let checkpointer = FileRunCheckpointer::new(dir.join("checkpoints")).unwrap();
    let operations =
        langchainrust::agents::reliable::FileToolOperationStore::new(dir.join("operations"))
            .unwrap()
            .with_claim_ttl(Duration::from_millis(100));
    AgentExecutor::new(
        Arc::new(OneAction),
        vec![Arc::new(ChargeCard(workspace.clone()))],
    )
    .with_run_checkpointer(Arc::new(checkpointer), "demo-thread")
    .with_workspace_directory(&workspace)
    .unwrap()
    .with_operation_store(Arc::new(operations))
}

fn temp_dir() -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    std::env::temp_dir().join(format!("langchainrust-recovery-{nonce}"))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let _ = executor(Path::new(&dir)).invoke("buy".into()).await;
        return Ok(());
    }

    let dir = temp_dir();
    std::fs::create_dir_all(&dir)?;
    let mut child = std::process::Command::new(std::env::current_exe()?)
        .env(CHILD_DIR, &dir)
        .spawn()?;

    let deadline = Instant::now() + Duration::from_secs(15);
    while !dir.join("workspace/effect_id").exists() {
        if let Some(status) = child.try_wait()? {
            return Err(format!("child exited before the effect: {status}").into());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            return Err("child never reached the effect".into());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    println!("killing the child after the external effect...");
    child.kill()?;
    child.wait()?;
    // Let the claim lease expire before the recovery worker starts.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let answer = executor(&dir).invoke("buy".into()).await?;
    let count = std::fs::read_to_string(dir.join("workspace/effect_count"))?;
    println!("recovered answer: {answer}");
    println!("external effect count: {count}");
    println!("demo directory: {}", dir.display());
    assert_eq!(count, "1", "the effect must not run twice");
    Ok(())
}
