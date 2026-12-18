//! An offline, single-host durable Agent with a simulated payment provider.
//!
//! Run `cargo run -p lc-runtime --example reliable_agent`. The parent executes
//! one normal order, kills a child after a second payment, and restarts the
//! worker with the same SQLite database and checkpoints.

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use lc_agents::{
    durable::{
        RunHandle, RunJournal, RunScheduler, RunStatus, SqliteRunJournal, SqliteRunScheduler,
    },
    executor::FileRunCheckpointer,
    reliable::SqliteToolOperationStore,
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent,
    ToolInput,
};
use lc_core::{
    runnables::RunnableConfig,
    tools::{BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability},
};
use lc_runtime::{AgentExecutorFactory, AgentExecutorRunner, RunService};

const CHILD_DIR: &str = "LC_RELIABLE_AGENT_EXAMPLE_CHILD_DIR";
// Fixed IDs make the two independent example runs easy to distinguish.
const NORMAL_RUN: &str = "00000000-0000-4000-8000-000000000001";
const CRASH_RUN: &str = "00000000-0000-4000-8000-000000000002";
// Short leases make this local demo finish quickly; choose production values
// based on real service latency and clock behavior.
const LEASE: Duration = Duration::from_millis(600);

struct OrderAgent;

#[async_trait]
impl BaseAgent for OrderAgent {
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
                tool_call_id: Some("charge-1".into()),
                server_executed: false,
            }))
        } else {
            Ok(AgentOutput::Finish(AgentFinish::new("order completed", "")))
        }
    }
}

/// A file models an external provider, independent of the framework's stores.
/// Each line records a charge. The deliberate non-deduplicating write makes a
/// duplicate execution visible instead of hiding it in the fake provider.
struct FakePayment {
    dir: PathBuf,
    block_after_charge: bool,
}

#[async_trait]
impl BaseTool for FakePayment {
    fn name(&self) -> &str {
        "charge_card"
    }
    fn description(&self) -> &str {
        "Records a simulated payment"
    }
    fn reliability(&self) -> ToolReliability {
        ToolReliability::Recoverable
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        Err(ToolError::ExecutionFailed(
            "operation context is required".into(),
        ))
    }

    async fn run_with_operation(
        &self,
        context: &ToolOperationContext,
        _input: String,
    ) -> Result<String, ToolError> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("provider-charges.log"))
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        writeln!(file, "{}", context.operation_id)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        file.sync_all()
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        if self.block_after_charge {
            // This marker is written only after the provider has recorded the
            // effect; the parent kills this process before it gets a response.
            // Write the full id to a temp file, fsync it, then rename, so the
            // parent can never observe an existing but empty marker.
            let marker = self.dir.join("charge-recorded");
            let tmp = self.dir.join("charge-recorded.tmp");
            {
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .write(true)
                    .open(&tmp)
                    .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
                file.write_all(context.operation_id.as_bytes())
                    .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
                file.sync_all()
                    .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
            }
            std::fs::rename(&tmp, &marker)
                .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
            #[cfg(unix)]
            {
                if let Ok(dir) = std::fs::File::open(&self.dir) {
                    let _ = dir.sync_all();
                }
            }
            std::future::pending::<()>().await;
        }
        Ok("receipt confirmed".into())
    }

    async fn recover_operation(
        &self,
        context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        let log = std::fs::read_to_string(self.dir.join("provider-charges.log"))
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        if log.lines().any(|line| line == context.operation_id) {
            println!(
                "provider lookup confirmed operation {}",
                context.operation_id
            );
            Ok(RecoveryResult::Succeeded("receipt confirmed".into()))
        } else {
            // This demo's local log is authoritative. Real providers must
            // distinguish confirmed absence from an inconclusive lookup.
            Ok(RecoveryResult::ConfirmedNotExecuted)
        }
    }
}

fn service(dir: &Path, block_after_charge: bool) -> Result<RunService, Box<dyn Error>> {
    let workspace_root = dir.join("workspace");
    std::fs::create_dir_all(&workspace_root)?;
    let db = dir.join("durable.db");
    let journal: Arc<dyn RunJournal> = Arc::new(SqliteRunJournal::new(&db)?);
    let scheduler: Arc<dyn RunScheduler> = Arc::new(SqliteRunScheduler::new(&db)?);
    let checkpointer = Arc::new(FileRunCheckpointer::new(dir.join("checkpoints"))?);
    let operations = Arc::new(SqliteToolOperationStore::new(&db)?.with_claim_ttl(LEASE));
    let factory_journal = Arc::clone(&journal);
    let factory: AgentExecutorFactory = Arc::new(move |run_id| {
        let tool_dir = workspace_root.join(run_id);
        std::fs::create_dir_all(&tool_dir).map_err(|error| error.to_string())?;
        Ok(Arc::new(
            AgentExecutor::new(
                Arc::new(OrderAgent),
                vec![Arc::new(FakePayment {
                    dir: tool_dir.clone(),
                    block_after_charge,
                })],
            )
            // The checkpoint thread and journal must identify the same logical run.
            .with_run_checkpointer(checkpointer.clone(), run_id)
            .with_workspace_directory(&tool_dir)
            .map_err(|error| error.to_string())?
            .with_operation_store(operations.clone())
            .with_durable_journal(Arc::clone(&factory_journal))
            .with_durable_run_id(run_id),
        ))
    });
    let runner = Arc::new(AgentExecutorRunner::new(Arc::clone(&journal), factory));
    Ok(RunService::try_new(journal, scheduler, runner)?.with_lease(LEASE))
}

fn charge_ids(dir: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let workspace_root = dir.join("workspace");
    let mut ids = Vec::new();
    for entry in std::fs::read_dir(workspace_root)? {
        let path = entry?.path().join("provider-charges.log");
        if path.is_file() {
            ids.extend(std::fs::read_to_string(path)?.lines().map(str::to_owned));
        }
    }
    Ok(ids)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let worker = service(Path::new(&dir), true)?;
        worker
            .submit_with_id(CRASH_RUN.into(), "buy an item".into())
            .await?;
        worker.process_one().await?;
        return Err("child returned before it was interrupted".into());
    }

    // `--dir` lets operators exercise the filesystem they intend to deploy on.
    // A unique temporary subdirectory is created and removed by this example.
    let mut args = std::env::args_os().skip(1);
    let dir = match args.next() {
        None => tempfile::tempdir()?,
        Some(flag) if flag == "--dir" => {
            let parent = args.next().ok_or("--dir requires an existing directory")?;
            if args.next().is_some() {
                return Err("usage: reliable_agent [--dir EXISTING_DIRECTORY]".into());
            }
            tempfile::Builder::new()
                .prefix("reliable-agent-")
                .tempdir_in(parent)?
        }
        Some(_) => return Err("usage: reliable_agent [--dir EXISTING_DIRECTORY]".into()),
    };
    println!("Demo data: {}", dir.path().display());
    let worker = service(dir.path(), false)?;
    worker
        .submit_with_id(NORMAL_RUN.into(), "buy an item".into())
        .await?;
    worker.process_one().await?;
    let normal = RunHandle::new(worker.journal(), NORMAL_RUN);
    assert_eq!(normal.status().await?, RunStatus::Succeeded);
    assert_eq!(charge_ids(dir.path())?.len(), 1);
    println!(
        "Normal run: {:?}, output: {:?}",
        normal.status().await?,
        normal.output().await?
    );
    drop(worker);

    let mut child = std::process::Command::new(std::env::current_exe()?)
        .env(CHILD_DIR, dir.path())
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(20);
    let interrupted_workspace = dir.path().join("workspace").join(CRASH_RUN);
    while !interrupted_workspace.join("charge-recorded").exists() {
        if let Some(status) = child.try_wait()? {
            return Err(format!("child exited before the payment: {status}").into());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("child did not reach the simulated payment".into());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    child.kill()?;
    child.wait()?;
    println!("Interrupted worker after the provider recorded the second charge.");

    // Both the queue lease and the tool-operation lease must expire after the
    // crash. The restarted worker opens the same database and checkpoint path.
    tokio::time::sleep(LEASE + Duration::from_millis(250)).await;
    let restarted = service(dir.path(), false)?;
    println!(
        "Unfinished runs found: {}",
        restarted.recover_unfinished().await?
    );
    let processed = restarted.process_one().await?;
    assert_eq!(processed.as_deref(), Some(CRASH_RUN));
    let recovered = RunHandle::new(restarted.journal(), CRASH_RUN);
    if recovered.status().await? != RunStatus::Succeeded {
        for event in recovered.events().await? {
            eprintln!("recovery event: {:?}", event.event);
        }
    }
    assert_eq!(recovered.status().await?, RunStatus::Succeeded);
    let ids = charge_ids(dir.path())?;
    let interrupted_id = std::fs::read_to_string(interrupted_workspace.join("charge-recorded"))?;
    assert_eq!(ids.len(), 2, "each of the two orders must charge once");
    assert_eq!(ids.iter().filter(|id| *id == &interrupted_id).count(), 1);
    println!(
        "Recovered run: {:?}, output: {:?}",
        recovered.status().await?,
        recovered.output().await?
    );
    println!(
        "Provider charges: {} total; interrupted operation occurred once.",
        ids.len()
    );
    println!("Temporary demo data is removed on exit.");
    Ok(())
}
