//! Process-level crash safety of the durable run journal.
//!
//! The first scenario kills the child inside the tool (unknown outcome). The
//! second one lets the tool finish, then kills the child while it is planning
//! the next step. Recovery runs with the same journal and must not execute the
//! side-effecting tool again, including when the journal was filtered, redacted
//! or pruned.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lc_agents::durable::{
    DurablePolicy, FileRunJournal, RecordPolicy, RedactionField, Redactor, RunEventKind, RunHandle,
    RunJournal,
};
use lc_agents::{
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent,
    ToolInput,
};
use lc_core::runnables::RunnableConfig;
use lc_core::tools::{BaseTool, ToolError};

const CHILD_DIR: &str = "LC_DURABLE_CRASH_CHILD_DIR";
const CHILD_PHASE: &str = "LC_DURABLE_CRASH_PHASE";
const CHILD_MODE: &str = "LC_DURABLE_CRASH_MODE";
const RUN_ID: &str = "crash-run";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Normal,
    Redacted,
    Filtered,
    Pruned,
}

impl Mode {
    fn from_env() -> Self {
        match std::env::var(CHILD_MODE).as_deref() {
            Ok("redacted") => Self::Redacted,
            Ok("filtered") => Self::Filtered,
            Ok("pruned") => Self::Pruned,
            _ => Self::Normal,
        }
    }
}

struct TaskRedactor;

impl Redactor for TaskRedactor {
    fn redact(&self, _field: RedactionField, value: &str) -> String {
        value.replace("task", "[REDACTED]")
    }
}

fn policy(mode: Mode) -> DurablePolicy {
    match mode {
        Mode::Redacted => DurablePolicy {
            redactor: Some(Arc::new(TaskRedactor)),
            ..Default::default()
        },
        Mode::Filtered => DurablePolicy {
            record: RecordPolicy {
                plans: false,
                tool_events: false,
                steps: false,
                approvals: true,
                child_runs: true,
            },
            ..Default::default()
        },
        Mode::Normal | Mode::Pruned => DurablePolicy::default(),
    }
}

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
            Ok(action())
        } else {
            Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
        }
    }
}

/// Plans one tool call, then blocks when asked to plan the next step. At that
/// point the tool has finished and its result is (or is not) in the journal.
struct AfterToolAgent {
    dir: PathBuf,
}

#[async_trait]
impl BaseAgent for AfterToolAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps.is_empty() {
            return Ok(action());
        }
        std::fs::write(self.dir.join("blocked_after_tool"), "1")
            .map_err(|error| AgentError::Resume(error.to_string()))?;
        std::future::pending::<()>().await;
        unreachable!()
    }
}

fn action() -> AgentOutput {
    AgentOutput::Action(AgentAction {
        tool: "block".into(),
        tool_input: ToolInput::String {
            value: "run".into(),
        },
        log: String::new(),
        tool_call_id: Some("call-1".into()),
        server_executed: false,
    })
}

struct BlockTool {
    dir: PathBuf,
}

#[async_trait]
impl BaseTool for BlockTool {
    fn name(&self) -> &str {
        "block"
    }

    fn description(&self) -> &str {
        "signals the parent, then blocks forever"
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        std::fs::write(self.dir.join("reached"), "1")
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        std::future::pending::<()>().await;
        unreachable!()
    }
}

/// Records every execution and returns immediately, so the run reaches the
/// next planning step with a completed side effect.
struct SideEffectTool {
    dir: PathBuf,
}

#[async_trait]
impl BaseTool for SideEffectTool {
    fn name(&self) -> &str {
        "block"
    }

    fn description(&self) -> &str {
        "appends one line per execution"
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("side_effects"))
            .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        writeln!(file, "1").map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        Ok("ok".to_string())
    }
}

fn executor(dir: &Path) -> AgentExecutor {
    let journal = FileRunJournal::new(dir.join("runs")).unwrap();
    AgentExecutor::new(
        Arc::new(OneAction),
        vec![Arc::new(BlockTool {
            dir: dir.to_path_buf(),
        })],
    )
    .with_durable_journal(Arc::new(journal))
    .with_durable_run_id(RUN_ID)
}

fn after_tool_executor(dir: &Path, mode: Mode) -> AgentExecutor {
    let journal = FileRunJournal::new(dir.join("runs")).unwrap();
    AgentExecutor::new(
        Arc::new(AfterToolAgent {
            dir: dir.to_path_buf(),
        }),
        vec![Arc::new(SideEffectTool {
            dir: dir.to_path_buf(),
        })],
    )
    .with_durable_journal(Arc::new(journal))
    .with_durable_run_id(RUN_ID)
    .with_durable_policy(policy(mode))
}

fn recovery_executor(dir: &Path) -> AgentExecutor {
    let journal = FileRunJournal::new(dir.join("runs")).unwrap();
    AgentExecutor::new(
        Arc::new(OneAction),
        vec![Arc::new(SideEffectTool {
            dir: dir.to_path_buf(),
        })],
    )
    .with_durable_journal(Arc::new(journal))
    .with_durable_run_id(RUN_ID)
}

#[tokio::test]
async fn durable_child() {
    let Some(dir) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let _ = executor(Path::new(&PathBuf::from(dir)))
        .invoke("task".into())
        .await;
    panic!("child returned before the parent killed it");
}

#[tokio::test]
async fn durable_child_after_tool() {
    if std::env::var(CHILD_PHASE).as_deref() != Ok("after_tool") {
        return;
    }
    let dir = PathBuf::from(std::env::var_os(CHILD_DIR).expect("child dir"));
    let _ = after_tool_executor(&dir, Mode::from_env())
        .invoke("task".into())
        .await;
    panic!("child returned before the parent killed it");
}

async fn spawn_child(dir: &Path, phase: &str, mode: Mode, marker: &str) -> std::process::Child {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            if phase == "after_tool" {
                "durable_child_after_tool"
            } else {
                "durable_child"
            },
            "--nocapture",
        ])
        .env(CHILD_DIR, dir)
        .env(CHILD_PHASE, phase)
        .env(CHILD_MODE, format!("{mode:?}").to_lowercase())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(20);
    while !dir.join(marker).exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("child exited before {marker}: {status}");
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child did not reach {marker} in time");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    child
}

#[tokio::test]
async fn process_kill_keeps_the_written_events() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = spawn_child(dir.path(), "in_tool", Mode::Normal, "reached").await;

    child.kill().unwrap();
    child.wait().unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    let journal = FileRunJournal::new(dir.path().join("runs")).unwrap();
    let events = journal.events(RUN_ID).await.unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| match &event.event {
            RunEventKind::RunStarted { .. } => "started",
            RunEventKind::Plan { .. } => "plan",
            RunEventKind::ToolStarted { .. } => "tool_started",
            RunEventKind::ToolFinished { .. } => "tool_finished",
            RunEventKind::StepApplied { .. } => "step_applied",
            RunEventKind::RunFinished { .. } => "finished",
            RunEventKind::RunFailed { .. } => "failed",
            _ => "other",
        })
        .collect();
    assert_eq!(kinds, vec!["started", "plan", "tool_started"]);

    // The journal is still usable after the crash: append a terminal event and
    // reload it.
    let handle = RunHandle::new(Arc::new(journal), RUN_ID);
    handle
        .append(RunEventKind::RunPaused {
            reason: "process killed".to_string(),
        })
        .await
        .unwrap();
    let events = handle.events().await.unwrap();
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunPaused { .. }
    ));
}

#[tokio::test]
async fn crashing_after_a_tool_never_replays_its_side_effect() {
    for mode in [Mode::Normal, Mode::Redacted, Mode::Filtered, Mode::Pruned] {
        let dir = tempfile::tempdir().unwrap();
        let mut child = spawn_child(dir.path(), "after_tool", mode, "blocked_after_tool").await;
        child.kill().unwrap();
        child.wait().unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;

        let journal = FileRunJournal::new(dir.path().join("runs")).unwrap();
        if mode == Mode::Pruned {
            journal.prune(RUN_ID, 1).await.unwrap();
        }
        let readiness = RunHandle::new(
            Arc::new(FileRunJournal::new(dir.path().join("runs")).unwrap()),
            RUN_ID,
        )
        .recovery_readiness()
        .await
        .unwrap();
        match mode {
            Mode::Normal => assert!(readiness.complete, "{readiness:?}"),
            Mode::Redacted | Mode::Filtered | Mode::Pruned => {
                assert!(!readiness.complete, "{mode:?} should be unrecoverable")
            }
        }

        let result = recovery_executor(dir.path()).invoke("task".into()).await;
        match mode {
            Mode::Normal => {
                assert!(
                    matches!(result, Ok(ref output) if output == "done"),
                    "{mode:?} should recover: {result:?}"
                );
            }
            Mode::Redacted | Mode::Filtered | Mode::Pruned => {
                assert!(
                    matches!(result, Err(AgentError::Resume(_))),
                    "{mode:?} must pause instead of replaying: {result:?}"
                );
            }
        }

        let side_effects = std::fs::read_to_string(dir.path().join("side_effects")).unwrap();
        assert_eq!(
            side_effects.lines().count(),
            1,
            "{mode:?} executed the side-effecting tool again"
        );
    }
}
