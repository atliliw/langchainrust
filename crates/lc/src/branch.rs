//! Checkpoint branches with managed local workspaces (0.36.0, opt-in).
//!
//! A branch copies a checkpoint's agent state under a new run id and restores a
//! captured workspace into a new directory. The source checkpoint and workspace
//! are left unchanged. Branch preparation rebinds supported tools to the
//! restored workspace before the executor runs.
//!
//! External-effect tools must declare [`lc_core::tools::BaseTool::supports_branch_isolation`]
//! and support rebinding to the restored workspace. Branch preparation checks
//! these requirements. This is not an OS-level sandbox.
//!
//! Capture coordinates runs sharing the executor. Callers must also prevent
//! independent executors and processes from changing the workspace or its
//! checkpoint between the relevant execution boundary and capture.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use lc_agents::durable::{
    branch_state, EnvironmentError, EnvironmentSnapshot, LocalWorkspaceAdapter,
};
use lc_agents::{AgentExecutor, AgentRunState, RunCheckpointer};

/// Branch preparation failure.
#[derive(Debug, thiserror::Error)]
pub enum BranchError {
    /// The source checkpoint does not exist.
    #[error("source checkpoint not found: {0}")]
    NotFound(String),
    /// A completed checkpoint cannot be branched.
    #[error("source checkpoint is already completed: {0}")]
    Completed(String),
    /// Thread ids must differ.
    #[error("source and target thread must differ")]
    SameThread,
    /// The target thread already owns a checkpoint.
    #[error("target checkpoint already exists: {0}")]
    TargetExists(String),
    /// An executor contains tools that have not declared branch isolation.
    #[error("branch executor is not isolated: {0}")]
    ToolsNotIsolated(String),
    /// Checkpoint storage failure.
    #[error("checkpoint: {0}")]
    Checkpoint(String),
    /// Branch invocation failure.
    #[error("branch execution: {0}")]
    Execution(String),
    /// Workspace snapshot failure.
    #[error("environment: {0}")]
    Environment(#[from] EnvironmentError),
}

/// Prepared branch containing a checkpoint and tools bound to its restored
/// workspace. Use this executor to continue the branch.
pub struct PreparedCheckpointBranch {
    /// Branch checkpoint state.
    pub state: AgentRunState,
    /// Restored workspace path.
    pub workspace: PathBuf,
    executor: AgentExecutor,
    checkpointer: Arc<dyn RunCheckpointer>,
    thread_id: String,
}

impl PreparedCheckpointBranch {
    /// Continues this branch, persisting each run checkpoint under its target thread.
    pub async fn invoke(self, input: String) -> Result<String, BranchError> {
        let executor = self
            .executor
            .with_run_checkpointer(self.checkpointer, self.thread_id)
            .with_workspace_directory(&self.workspace)
            .map_err(|error| BranchError::Execution(error.to_string()))?;
        executor
            .invoke(input)
            .await
            .map_err(|error| BranchError::Execution(error.to_string()))
    }
}

/// Loads `source_thread`, creates a branch state with `new_run_id`, restores
/// `snapshot` into `destination`, and saves the branch under `target_thread`.
///
/// The source checkpoint and snapshot are not modified. `new_run_id` must be
/// distinct from the source state's run id.
#[allow(clippy::too_many_arguments)] // Each parameter is a distinct caller-supplied branch input.
pub async fn branch_from_checkpoint(
    executor: &AgentExecutor,
    checkpointer: Arc<dyn RunCheckpointer>,
    source_thread: &str,
    target_thread: &str,
    new_run_id: &str,
    adapter: &LocalWorkspaceAdapter,
    snapshot: &EnvironmentSnapshot,
    destination: &Path,
) -> Result<PreparedCheckpointBranch, BranchError> {
    executor
        .validate_branch_tools()
        .map_err(|error| BranchError::ToolsNotIsolated(error.to_string()))?;
    if source_thread == target_thread {
        return Err(BranchError::SameThread);
    }
    if checkpointer
        .load(target_thread)
        .await
        .map_err(|error| BranchError::Checkpoint(error.to_string()))?
        .is_some()
    {
        return Err(BranchError::TargetExists(target_thread.to_string()));
    }
    let source = checkpointer
        .load(source_thread)
        .await
        .map_err(|error| BranchError::Checkpoint(error.to_string()))?
        .ok_or_else(|| BranchError::NotFound(source_thread.to_string()))?;
    if source.completed {
        return Err(BranchError::Completed(source_thread.to_string()));
    }
    let checkpoint_id = source
        .stable_checkpoint_id()
        .map_err(|error| BranchError::Checkpoint(error.to_string()))?;
    if snapshot.run_id != source.run_id.as_deref().unwrap_or_default()
        || snapshot.checkpoint_iteration != Some(source.iteration)
        || snapshot.checkpoint_id.as_deref() != Some(checkpoint_id.as_str())
    {
        return Err(EnvironmentError::Path(
            "environment snapshot run id or checkpoint iteration does not match source checkpoint"
                .to_string(),
        )
        .into());
    }
    let branch = branch_state(&source, new_run_id)?;
    adapter.restore(snapshot, destination)?;
    let branch_executor = match executor.for_branch_workspace(destination) {
        Ok(executor) => executor,
        Err(error) => {
            let _ = std::fs::remove_dir_all(destination);
            return Err(BranchError::ToolsNotIsolated(error.to_string()));
        }
    };
    if let Err(error) = branch_executor.restore_tool_states(destination, &snapshot.tool_states) {
        let _ = std::fs::remove_dir_all(destination);
        return Err(BranchError::ToolsNotIsolated(error.to_string()));
    }
    match checkpointer.save_if_absent(target_thread, &branch).await {
        Ok(true) => {}
        Ok(false) => {
            let _ = std::fs::remove_dir_all(destination);
            return Err(BranchError::TargetExists(target_thread.to_string()));
        }
        Err(error) => {
            // `restore` created this new destination for this operation. Remove it
            // when checkpoint persistence fails so a retry can use the same path.
            if let Err(cleanup_error) = std::fs::remove_dir_all(destination) {
                return Err(BranchError::Checkpoint(format!(
                    "save failed: {error}; workspace cleanup failed: {cleanup_error}"
                )));
            }
            return Err(BranchError::Checkpoint(error.to_string()));
        }
    }
    Ok(PreparedCheckpointBranch {
        state: branch,
        workspace: destination.to_path_buf(),
        executor: branch_executor,
        checkpointer,
        thread_id: target_thread.to_string(),
    })
}

/// Creates and immediately executes a checkpoint branch using the supplied
/// executor's tool set. The executor is bound to `target_thread` internally,
/// and tool isolation declarations are checked before workspace restoration.
#[allow(clippy::too_many_arguments)] // Each parameter is a distinct caller-supplied branch input.
pub async fn execute_checkpoint_branch(
    executor: AgentExecutor,
    checkpointer: Arc<dyn RunCheckpointer>,
    source_thread: &str,
    target_thread: &str,
    new_run_id: &str,
    adapter: &LocalWorkspaceAdapter,
    snapshot: &EnvironmentSnapshot,
    destination: &Path,
) -> Result<String, BranchError> {
    let source = checkpointer
        .load(source_thread)
        .await
        .map_err(|error| BranchError::Checkpoint(error.to_string()))?
        .ok_or_else(|| BranchError::NotFound(source_thread.to_string()))?;
    let input = source
        .inputs
        .get("input")
        .cloned()
        .ok_or_else(|| BranchError::Execution("source checkpoint has no `input`".into()))?;
    let prepared = branch_from_checkpoint(
        &executor,
        Arc::clone(&checkpointer),
        source_thread,
        target_thread,
        new_run_id,
        adapter,
        snapshot,
        destination,
    )
    .await?;
    prepared.invoke(input).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::{MemoryRunCheckpointer, RunCheckpointer};

    struct BranchAgent;

    #[async_trait::async_trait]
    impl lc_agents::BaseAgent for BranchAgent {
        async fn plan(
            &self,
            _steps: &[lc_agents::AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_agents::AgentOutput, lc_agents::AgentError> {
            Err(lc_agents::AgentError::Other(
                "not invoked by branch setup".into(),
            ))
        }
    }

    struct WritingAgent;

    #[async_trait::async_trait]
    impl lc_agents::BaseAgent for WritingAgent {
        async fn plan(
            &self,
            steps: &[lc_agents::AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_agents::AgentOutput, lc_agents::AgentError> {
            if steps.is_empty() {
                Ok(lc_agents::types::AgentOutput::Action(
                    lc_agents::types::AgentAction {
                        tool: "write_file".into(),
                        tool_input: lc_agents::types::ToolInput::String {
                            value: "branch".into(),
                        },
                        log: "write branch marker".into(),
                        tool_call_id: None,
                        server_executed: false,
                    },
                ))
            } else {
                Ok(lc_agents::types::AgentOutput::Finish(
                    lc_agents::types::AgentFinish::new("done", ""),
                ))
            }
        }
    }

    struct WorkspaceFileTool {
        root: PathBuf,
    }

    #[async_trait::async_trait]
    impl lc_core::tools::BaseTool for WorkspaceFileTool {
        fn name(&self) -> &str {
            "write_file"
        }
        fn description(&self) -> &str {
            "write a marker into the bound workspace"
        }
        async fn run(&self, input: String) -> Result<String, lc_core::tools::ToolError> {
            let content: String = serde_json::from_str(&input)
                .map_err(|error| lc_core::tools::ToolError::ExecutionFailed(error.to_string()))?;
            std::fs::write(self.root.join("branch-marker.txt"), content)
                .map_err(|error| lc_core::tools::ToolError::ExecutionFailed(error.to_string()))?;
            Ok("written".into())
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        fn branch_instance(
            &self,
            workspace: &Path,
        ) -> Result<Arc<dyn lc_core::tools::BaseTool>, lc_core::tools::ToolError> {
            Ok(Arc::new(Self {
                root: workspace.to_path_buf(),
            }))
        }
    }

    fn safe_executor() -> AgentExecutor {
        AgentExecutor::new(Arc::new(BranchAgent), Vec::new())
    }

    async fn capture(
        adapter: &LocalWorkspaceAdapter,
        checkpoint: &AgentRunState,
        seq: u64,
        workdir: &Path,
    ) -> EnvironmentSnapshot {
        let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", checkpoint).await.unwrap();
        let executor = safe_executor()
            .with_run_checkpointer(checkpointer, "source")
            .with_workspace_directory(workdir)
            .unwrap();
        // Run through the real checkpoint path to publish a durable boundary
        // record for this workspace/checkpoint pair.
        assert!(executor.invoke("capture boundary".into()).await.is_err());
        executor
            .capture_environment_snapshot(adapter, seq, "policy-v1", workdir)
            .await
            .unwrap()
    }

    struct FailingSaveCheckpointer {
        source: AgentRunState,
    }

    #[async_trait::async_trait]
    impl RunCheckpointer for FailingSaveCheckpointer {
        async fn save(
            &self,
            _thread_id: &str,
            _state: &AgentRunState,
        ) -> Result<(), lc_agents::ResumeError> {
            Err(lc_agents::ResumeError::Io(
                "simulated save failure".to_string(),
            ))
        }

        async fn load(
            &self,
            thread_id: &str,
        ) -> Result<Option<AgentRunState>, lc_agents::ResumeError> {
            Ok((thread_id == "source").then(|| self.source.clone()))
        }

        async fn save_if_absent(
            &self,
            _thread_id: &str,
            _state: &AgentRunState,
        ) -> Result<bool, lc_agents::ResumeError> {
            Err(lc_agents::ResumeError::Io(
                "simulated save failure".to_string(),
            ))
        }

        async fn clear(&self, _thread_id: &str) -> Result<(), lc_agents::ResumeError> {
            Ok(())
        }
    }

    fn state(run_id: &str, completed: bool) -> AgentRunState {
        AgentRunState {
            run_id: Some(run_id.to_string()),
            parent_run_id: None,
            source_checkpoint_id: None,
            inputs: std::collections::HashMap::from([("input".to_string(), "task".to_string())]),
            steps: Vec::new(),
            iteration: 2,
            tool_calls: 1,
            tokens: Some(10),
            completed,
            pending_actions: Vec::new(),
            applied_tool_calls: Vec::new(),
            task_constraints: Vec::new(),
        }
    }

    fn workspace(root: &Path) -> std::path::PathBuf {
        let dir = root.join("managed/work");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/lib.rs"), "v1").unwrap();
        dir
    }

    #[test]
    fn branch_state_records_its_source_run_and_checkpoint() {
        let source = state("run-1", false);
        let source_checkpoint = source.stable_checkpoint_id().unwrap();
        let branch = branch_state(&source, "run-1-branch").unwrap();
        assert_eq!(branch.run_id.as_deref(), Some("run-1-branch"));
        assert_eq!(branch.parent_run_id.as_deref(), Some("run-1"));
        assert_eq!(
            branch.source_checkpoint_id.as_deref(),
            Some(source_checkpoint.as_str())
        );
        assert_eq!(source.run_id.as_deref(), Some("run-1"));
    }

    #[tokio::test]
    async fn branch_gets_a_new_run_and_isolated_workspace() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let source_state = state("run-1", false);
        let snapshot = capture(&adapter, &source_state, 3, &source_dir).await;
        let checkpointer = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();

        let destination = root.path().join("managed/branch");
        let branch = branch_from_checkpoint(
            &safe_executor(),
            checkpointer.clone(),
            "source",
            "branch",
            "run-2",
            &adapter,
            &snapshot,
            &destination,
        )
        .await
        .unwrap();
        assert_eq!(branch.state.run_id.as_deref(), Some("run-2"));
        assert_eq!(branch.state.iteration, 2);
        assert_eq!(
            std::fs::read_to_string(destination.join("src/lib.rs")).unwrap(),
            "v1"
        );
        assert_eq!(
            checkpointer
                .load("source")
                .await
                .unwrap()
                .unwrap()
                .run_id
                .as_deref(),
            Some("run-1")
        );
        assert_eq!(
            checkpointer
                .load("branch")
                .await
                .unwrap()
                .unwrap()
                .run_id
                .as_deref(),
            Some("run-2")
        );
    }

    const CHILD_ROOT: &str = "LC_BRANCH_CHILD_ROOT";
    const CHILD_SNAPSHOT: &str = "LC_BRANCH_CHILD_SNAPSHOT";

    /// Child body of `branch_works_in_a_fresh_process`.
    #[tokio::test]
    async fn cross_process_child_branches() {
        let Some(root) = std::env::var_os(CHILD_ROOT) else {
            return;
        };
        let Some(snapshot_id) = std::env::var_os(CHILD_SNAPSHOT) else {
            return;
        };
        let root = PathBuf::from(root);
        let adapter = LocalWorkspaceAdapter::new(root.join("managed")).unwrap();
        let snapshot_id = snapshot_id.to_string_lossy();
        let snapshot = adapter.load(snapshot_id.as_ref()).unwrap();
        let checkpointer =
            Arc::new(lc_agents::FileRunCheckpointer::new(root.join("checkpoints")).unwrap());
        let destination = root.join("managed/branch");
        branch_from_checkpoint(
            &safe_executor(),
            checkpointer,
            "source",
            "branch",
            "run-1-branch",
            &adapter,
            &snapshot,
            &destination,
        )
        .await
        .unwrap();
    }

    /// 0.36.0 integration: a branch prepared and saved in one process is
    /// readable from a fresh process sharing the file checkpoint store.
    #[tokio::test]
    async fn branch_works_in_a_fresh_process() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let source_state = state("run-1", false);
        let snapshot = capture(&adapter, &source_state, 3, &source_dir).await;

        let checkpoints = root.path().join("checkpoints");
        lc_agents::FileRunCheckpointer::new(&checkpoints)
            .unwrap()
            .save("source", &source_state)
            .await
            .unwrap();

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "branch::tests::cross_process_child_branches",
                "--nocapture",
            ])
            .env(CHILD_ROOT, root.path())
            .env(CHILD_SNAPSHOT, snapshot.id.as_str())
            .status()
            .unwrap();
        assert!(status.success(), "the child branch process failed");

        let reopened = lc_agents::FileRunCheckpointer::new(&checkpoints).unwrap();
        let branch = reopened
            .load("branch")
            .await
            .unwrap()
            .expect("the child must persist the branch checkpoint");
        assert_eq!(branch.run_id.as_deref(), Some("run-1-branch"));
        assert_eq!(
            std::fs::read_to_string(source_dir.join("src/lib.rs")).unwrap(),
            "v1",
            "the source workspace must be unchanged"
        );
        assert_eq!(
            std::fs::read_to_string(root.path().join("managed/branch/src/lib.rs")).unwrap(),
            "v1"
        );
    }

    struct StatefulTool {
        state: Arc<std::sync::Mutex<i64>>,
        branch_state: Arc<std::sync::Mutex<i64>>,
    }

    #[async_trait::async_trait]
    impl lc_core::tools::BaseTool for StatefulTool {
        fn name(&self) -> &str {
            "stateful"
        }
        fn description(&self) -> &str {
            "external-state test tool"
        }
        async fn run(&self, _: String) -> Result<String, lc_core::tools::ToolError> {
            Ok(self.state.lock().unwrap().to_string())
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        fn branch_instance(
            &self,
            _workspace: &Path,
        ) -> Result<Arc<dyn lc_core::tools::BaseTool>, lc_core::tools::ToolError> {
            Ok(Arc::new(Self {
                state: Arc::clone(&self.branch_state),
                branch_state: Arc::clone(&self.branch_state),
            }))
        }
        fn capture_state(
            &self,
            _: &Path,
        ) -> Result<Option<serde_json::Value>, lc_core::tools::ToolError> {
            Ok(Some(
                serde_json::json!({"value": *self.state.lock().unwrap()}),
            ))
        }
        fn restore_state(
            &self,
            _: &Path,
            state: &serde_json::Value,
        ) -> Result<(), lc_core::tools::ToolError> {
            let value = state
                .get("value")
                .and_then(|value| value.as_i64())
                .ok_or_else(|| {
                    lc_core::tools::ToolError::ExecutionFailed("missing value".to_string())
                })?;
            *self.state.lock().unwrap() = value;
            Ok(())
        }
    }

    struct MutatingStatefulTool {
        state: Arc<std::sync::Mutex<i64>>,
        branch_state: Arc<std::sync::Mutex<i64>>,
    }

    #[async_trait::async_trait]
    impl lc_core::tools::BaseTool for MutatingStatefulTool {
        fn name(&self) -> &str {
            "mutate"
        }
        fn description(&self) -> &str {
            "increments external state"
        }
        async fn run(&self, _: String) -> Result<String, lc_core::tools::ToolError> {
            let mut state = self.state.lock().unwrap();
            *state += 1;
            Ok(state.to_string())
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        fn branch_instance(
            &self,
            _workspace: &Path,
        ) -> Result<Arc<dyn lc_core::tools::BaseTool>, lc_core::tools::ToolError> {
            Ok(Arc::new(Self {
                state: Arc::clone(&self.branch_state),
                branch_state: Arc::clone(&self.branch_state),
            }))
        }
        fn capture_state(
            &self,
            _: &Path,
        ) -> Result<Option<serde_json::Value>, lc_core::tools::ToolError> {
            Ok(Some(
                serde_json::json!({"value": *self.state.lock().unwrap()}),
            ))
        }
        fn restore_state(
            &self,
            _: &Path,
            state: &serde_json::Value,
        ) -> Result<(), lc_core::tools::ToolError> {
            let value = state
                .get("value")
                .and_then(|value| value.as_i64())
                .ok_or_else(|| {
                    lc_core::tools::ToolError::ExecutionFailed("missing value".to_string())
                })?;
            *self.state.lock().unwrap() = value;
            Ok(())
        }
    }

    struct MutateThenFailAgent;

    #[async_trait::async_trait]
    impl lc_agents::BaseAgent for MutateThenFailAgent {
        async fn plan(
            &self,
            steps: &[lc_agents::AgentStep],
            _: &std::collections::HashMap<String, String>,
            _: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_agents::types::AgentOutput, lc_agents::AgentError> {
            if steps.is_empty() {
                Ok(lc_agents::types::AgentOutput::Action(
                    lc_agents::types::AgentAction {
                        tool: "mutate".to_string(),
                        tool_input: lc_agents::types::ToolInput::String {
                            value: String::new(),
                        },
                        log: String::new(),
                        tool_call_id: Some("mutate-1".to_string()),
                        server_executed: false,
                    },
                ))
            } else {
                Err(lc_agents::AgentError::Other(
                    "stop after mutation".to_string(),
                ))
            }
        }
    }

    #[tokio::test]
    async fn strict_run_capture_uses_rebound_tool_state_and_branch_restores_it() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let source_dir = managed.join("source");
        std::fs::create_dir_all(&source_dir).unwrap();
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source_state = state("run-1", false);
        let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();
        let original_state = Arc::new(std::sync::Mutex::new(0i64));
        let branch_state = Arc::new(std::sync::Mutex::new(0i64));
        let executor = AgentExecutor::new(
            Arc::new(MutateThenFailAgent),
            vec![Arc::new(MutatingStatefulTool {
                state: Arc::clone(&original_state),
                branch_state: Arc::clone(&branch_state),
            })],
        )
        .with_run_checkpointer(Arc::clone(&checkpointer), "source")
        .with_workspace_directory(&source_dir)
        .unwrap()
        .with_strict_workspace();
        assert!(executor.invoke("mutate".into()).await.is_err());
        assert_eq!(
            *original_state.lock().unwrap(),
            0,
            "strict mode ran the rebound instance, not the original tool"
        );
        assert_eq!(*branch_state.lock().unwrap(), 1);

        let snapshot = executor
            .capture_environment_snapshot(&adapter, 0, "policy-v1", &source_dir)
            .await
            .unwrap();
        assert_eq!(snapshot.tool_states.len(), 1);
        assert_eq!(
            snapshot.tool_states[0].state["value"], 1,
            "capture must read the rebound instance used by the run"
        );

        let destination = managed.join("branch");
        let prepared = branch_from_checkpoint(
            &executor,
            checkpointer,
            "source",
            "target",
            "branch-run",
            &adapter,
            &snapshot,
            &destination,
        )
        .await
        .unwrap();
        drop(prepared);
        assert_eq!(*branch_state.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn branch_restores_external_tool_state() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = root.path().join("managed/source");
        std::fs::create_dir_all(&source_dir).unwrap();
        let source_state = state("run-1", false);
        let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();
        let tool_state = Arc::new(std::sync::Mutex::new(5i64));
        let branch_state = Arc::new(std::sync::Mutex::new(0i64));
        let executor = AgentExecutor::new(
            Arc::new(BranchAgent),
            vec![Arc::new(StatefulTool {
                state: Arc::clone(&tool_state),
                branch_state: Arc::clone(&branch_state),
            })],
        )
        .with_run_checkpointer(Arc::clone(&checkpointer), "source")
        .with_workspace_directory(&source_dir)
        .unwrap();
        assert!(executor.invoke("capture boundary".into()).await.is_err());
        let snapshot = executor
            .capture_environment_snapshot(&adapter, 0, "policy-v1", &source_dir)
            .await
            .unwrap();
        assert_eq!(snapshot.tool_states.len(), 1);
        assert_eq!(snapshot.tool_states[0].state["value"], 5);

        let destination = root.path().join("managed/branch");
        let prepared = branch_from_checkpoint(
            &executor,
            checkpointer,
            "source",
            "target",
            "branch-run",
            &adapter,
            &snapshot,
            &destination,
        )
        .await
        .unwrap();
        drop(prepared);
        assert_eq!(*branch_state.lock().unwrap(), 5);
        assert_eq!(*tool_state.lock().unwrap(), 5);
    }

    #[tokio::test]
    async fn branch_tools_write_only_to_their_restored_workspaces() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let source_state = state("run-files", false);
        let snapshot = capture(&adapter, &source_state, 1, &source_dir).await;
        let checkpointer = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();
        let executor = AgentExecutor::new(
            Arc::new(WritingAgent),
            vec![Arc::new(WorkspaceFileTool {
                root: source_dir.clone(),
            })],
        );

        for (thread, run, dirname) in [
            ("branch-a", "run-a", "branch-a"),
            ("branch-b", "run-b", "branch-b"),
        ] {
            let destination = root.path().join("managed").join(dirname);
            let prepared = branch_from_checkpoint(
                &executor,
                checkpointer.clone(),
                "source",
                thread,
                run,
                &adapter,
                &snapshot,
                &destination,
            )
            .await
            .unwrap();
            prepared.invoke("write".into()).await.unwrap();
            assert_eq!(
                std::fs::read_to_string(destination.join("branch-marker.txt")).unwrap(),
                "branch"
            );
        }
        assert!(!source_dir.join("branch-marker.txt").exists());
        assert!(!root
            .path()
            .join("managed/branch-a/branch-b/branch-marker.txt")
            .exists());
    }

    #[tokio::test]
    async fn completed_and_same_thread_branches_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let snapshot = capture(&adapter, &state("run-1", false), 0, &source_dir).await;
        let checkpointer = Arc::new(MemoryRunCheckpointer::new());
        checkpointer
            .save("source", &state("run-1", true))
            .await
            .unwrap();
        assert!(matches!(
            branch_from_checkpoint(
                &safe_executor(),
                checkpointer.clone(),
                "source",
                "branch",
                "run-2",
                &adapter,
                &snapshot,
                &root.path().join("managed/b1")
            )
            .await,
            Err(BranchError::Completed(_))
        ));
        checkpointer
            .save("source", &state("run-1", false))
            .await
            .unwrap();
        assert!(matches!(
            branch_from_checkpoint(
                &safe_executor(),
                checkpointer,
                "source",
                "source",
                "run-2",
                &adapter,
                &snapshot,
                &root.path().join("managed/b2")
            )
            .await,
            Err(BranchError::SameThread)
        ));
    }

    #[tokio::test]
    async fn failed_checkpoint_save_removes_the_restored_workspace() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let snapshot = capture(&adapter, &state("run-1", false), 0, &source_dir).await;
        let destination = root.path().join("managed/branch");
        let checkpointer = Arc::new(FailingSaveCheckpointer {
            source: state("run-1", false),
        });

        assert!(matches!(
            branch_from_checkpoint(
                &safe_executor(),
                checkpointer,
                "source",
                "branch",
                "run-2",
                &adapter,
                &snapshot,
                &destination,
            )
            .await,
            Err(BranchError::Checkpoint(_))
        ));
        assert!(!destination.exists());
    }

    #[tokio::test]
    async fn branch_refuses_unisolated_tools_and_mismatched_snapshots() {
        struct UnsafeTool;
        #[async_trait::async_trait]
        impl lc_core::tools::BaseTool for UnsafeTool {
            fn name(&self) -> &str {
                "unsafe"
            }
            fn description(&self) -> &str {
                "tool without branch isolation"
            }
            async fn run(&self, _input: String) -> Result<String, lc_core::tools::ToolError> {
                Ok("side effect".to_string())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source_dir = workspace(root.path());
        let snapshot = capture(&adapter, &state("run-1", false), 0, &source_dir).await;
        let checkpointer = Arc::new(MemoryRunCheckpointer::new());
        checkpointer
            .save("source", &state("run-1", false))
            .await
            .unwrap();
        let unsafe_executor = AgentExecutor::new(Arc::new(BranchAgent), vec![Arc::new(UnsafeTool)]);
        let destination = root.path().join("managed/branch");
        assert!(matches!(
            branch_from_checkpoint(
                &unsafe_executor,
                checkpointer.clone(),
                "source",
                "branch",
                "run-2",
                &adapter,
                &snapshot,
                &destination,
            )
            .await,
            Err(BranchError::ToolsNotIsolated(_))
        ));
        assert!(!destination.exists());

        let mut mismatched = snapshot.clone();
        mismatched.run_id = "another-run".to_string();
        assert!(matches!(
            branch_from_checkpoint(
                &safe_executor(),
                checkpointer.clone(),
                "source",
                "branch",
                "run-2",
                &adapter,
                &mismatched,
                &destination,
            )
            .await,
            Err(BranchError::Environment(_))
        ));
        assert!(!destination.exists());

        checkpointer
            .save("existing-target", &state("old-run", false))
            .await
            .unwrap();
        assert!(matches!(
            branch_from_checkpoint(
                &safe_executor(),
                checkpointer,
                "source",
                "existing-target",
                "run-2",
                &adapter,
                &snapshot,
                &destination,
            )
            .await,
            Err(BranchError::TargetExists(_))
        ));
        assert!(!destination.exists());
    }
}
