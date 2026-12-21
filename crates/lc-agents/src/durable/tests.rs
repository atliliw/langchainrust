use super::*;
use crate::types::ToolInput;
use lc_core::tools::BaseTool;
use std::sync::Arc;
use std::time::Duration;

fn action(tool: &str, input: &str) -> AgentAction {
    AgentAction {
        tool: tool.to_string(),
        tool_input: ToolInput::String {
            value: input.to_string(),
        },
        log: String::new(),
        tool_call_id: Some("call-1".to_string()),
        server_executed: false,
    }
}

async fn seeded(journal: Arc<dyn RunJournal>) -> RunHandle {
    let handle = RunHandle::new(journal, "run-1");
    handle
        .append(RunEventKind::RunStarted {
            input: "do it".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "hi")],
            output: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::StepApplied {
            action: action("echo", "hi"),
            observation: "hi".to_string(),
            executed: true,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RunFinished {
            output: "done".to_string(),
            tool_calls: 1,
            tokens: Some(10),
        })
        .await
        .unwrap();
    handle
}

#[tokio::test]
async fn memory_journal_assigns_monotonic_seq() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = seeded(journal).await;
    let events = handle.events().await.unwrap();
    assert_eq!(events.len(), 4);
    assert_eq!(
        events.iter().map(|event| event.seq).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(handle.status().await.unwrap(), RunStatus::Succeeded);
    assert_eq!(handle.output().await.unwrap().as_deref(), Some("done"));
}

#[tokio::test]
async fn file_journal_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    let handle = seeded(journal).await;
    let events = handle.events().await.unwrap();
    assert_eq!(events.len(), 4);
    let reopened: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    let reopened_handle = RunHandle::new(reopened, "run-1");
    assert_eq!(reopened_handle.events().await.unwrap().len(), 4);
}

#[tokio::test]
async fn file_journal_skips_a_torn_trailing_line() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    seeded(journal).await;
    let path = dir.path().join("run-1.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    write!(file, "{{\"run_id\":\"run-1\",\"torn").unwrap();
    drop(file);
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    let events = RunHandle::new(journal, "run-1").events().await.unwrap();
    assert_eq!(events.len(), 4);
}

#[tokio::test]
async fn replay_reconstructs_steps_without_calling_anything() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = seeded(journal).await;
    let replayed = handle.replay().await.unwrap();
    assert_eq!(replayed.output.as_deref(), Some("done"));
    assert_eq!(replayed.steps.len(), 1);
    assert_eq!(replayed.steps[0].observation, "hi");
    assert_eq!(replayed.status, RunStatus::Succeeded);
}

#[tokio::test]
async fn fork_copies_the_prefix_and_links_the_parent() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let source = seeded(journal.clone()).await;
    let forked = source.fork(2).await.unwrap();
    let events = forked.events().await.unwrap();
    assert_eq!(events[0].parent_run_id.as_deref(), Some("run-1"));
    assert_eq!(events[0].root_run_id, "run-1");
    assert!(matches!(
        &events[0].event,
        RunEventKind::RunStarted { fork_of: Some(id), .. } if id == "run-1"
    ));
    // RunStarted + Plan + StepApplied were copied; the terminal event was not.
    assert_eq!(events.len(), 3);
    assert_eq!(forked.steps().await.unwrap().len(), 1);
    assert_eq!(forked.status().await.unwrap(), RunStatus::Running);
}

#[tokio::test]
async fn diff_reports_the_first_divergence() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let left = seeded(journal.clone()).await;
    let right = RunHandle::new(journal.clone(), "run-2");
    right
        .append(RunEventKind::RunStarted {
            input: "do it".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    right
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "different")],
            output: None,
        })
        .await
        .unwrap();
    let diff = left.diff(&right).await.unwrap();
    assert_eq!(diff.common_prefix, 1);
    assert_eq!(diff.first_divergence.as_ref().unwrap().seq, 1);
}

#[tokio::test]
async fn child_runs_form_a_tree() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let parent = seeded(journal).await;
    let child = parent.child("researcher", "find X").await.unwrap();
    parent
        .finish_child(&child, ChildStatus::Succeeded, Some("found".to_string()))
        .await
        .unwrap();
    let child_events = child.events().await.unwrap();
    assert_eq!(child_events[0].parent_run_id.as_deref(), Some("run-1"));
    assert_eq!(child_events[0].root_run_id, "run-1");
    let parent_events = parent.events().await.unwrap();
    assert!(parent_events.iter().any(|event| matches!(
        &event.event,
        RunEventKind::ChildSpawned { child_run_id, .. } if child_run_id == child.run_id()
    )));
    assert!(parent_events.iter().any(|event| matches!(
        &event.event,
        RunEventKind::ChildFinished { child_run_id, status: ChildStatus::Succeeded, .. }
            if child_run_id == child.run_id()
    )));
}

#[tokio::test]
async fn scheduler_claims_leases_and_reclaims() {
    let scheduler = InProcessScheduler::new();
    scheduler
        .enqueue(RunRequest::new("r1", "task"))
        .await
        .unwrap();
    let claimed = scheduler
        .claim("worker-a", Duration::from_millis(50))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.run_id, "r1");
    assert!(scheduler
        .claim("worker-b", Duration::from_millis(50))
        .await
        .unwrap()
        .is_none());
    assert!(scheduler
        .heartbeat("r1", "worker-b", claimed.fence, Duration::from_millis(50))
        .await
        .unwrap()
        .is_none());
    tokio::time::sleep(Duration::from_millis(80)).await;
    let reclaimed = scheduler
        .claim("worker-b", Duration::from_millis(50))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reclaimed.run_id, "r1");
    assert!(scheduler
        .heartbeat("r1", "worker-b", reclaimed.fence, Duration::from_millis(50))
        .await
        .unwrap()
        .is_some());
    assert!(scheduler
        .complete_owned("r1", "worker-a", claimed.fence)
        .await
        .is_err());
    scheduler
        .complete_owned("r1", "worker-b", reclaimed.fence)
        .await
        .unwrap();
    assert_eq!(
        scheduler.status("r1").await.unwrap(),
        Some(RunRequestStatus::Completed)
    );
}

struct AlwaysFail;

impl FailpointHook for AlwaysFail {
    fn hit(&self, point: Failpoint) -> Result<(), FailpointError> {
        Err(FailpointError(point))
    }
}

#[tokio::test]
async fn failpoint_aborts_the_append() {
    let journal: Arc<dyn RunJournal> =
        Arc::new(MemoryRunJournal::new().with_failpoints(Arc::new(AlwaysFail)));
    let result = RunHandle::new(journal.clone(), "r1")
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await;
    assert!(result.is_err());
    assert!(journal.events("r1").await.unwrap().is_empty());
}

#[tokio::test]
async fn scheduler_pause_resume_and_terminal_protection() {
    let scheduler = InProcessScheduler::new();
    scheduler
        .enqueue(RunRequest::new("r1", "task"))
        .await
        .unwrap();
    let first = scheduler
        .claim("worker-a", Duration::from_millis(500))
        .await
        .unwrap()
        .unwrap();

    scheduler
        .pause_owned("r1", "worker-a", first.fence)
        .await
        .unwrap();
    assert_eq!(
        scheduler.status("r1").await.unwrap(),
        Some(RunRequestStatus::Paused)
    );
    assert!(scheduler
        .claim("worker-b", Duration::from_millis(500))
        .await
        .unwrap()
        .is_none());

    scheduler.resume("r1").await.unwrap();
    let resumed = scheduler
        .claim("worker-c", Duration::from_millis(500))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(resumed.run_id, "r1");
    scheduler.cancel("r1").await.unwrap();
    assert!(
        scheduler
            .complete_owned("r1", "worker-c", resumed.fence)
            .await
            .is_err(),
        "a cancelled run must not be overwritten as completed"
    );
    assert_eq!(
        scheduler.status("r1").await.unwrap(),
        Some(RunRequestStatus::Cancelled)
    );
}

#[tokio::test]
async fn expired_lease_cannot_complete_or_pause() {
    let scheduler = InProcessScheduler::new();
    scheduler
        .enqueue(RunRequest::new("r1", "task"))
        .await
        .unwrap();
    let stale = scheduler
        .claim("worker-a", Duration::from_millis(10))
        .await
        .unwrap()
        .unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    assert!(
        scheduler
            .complete_owned("r1", "worker-a", stale.fence)
            .await
            .is_err(),
        "an expired lease must not complete the run"
    );
    assert!(
        scheduler
            .pause_owned("r1", "worker-a", stale.fence)
            .await
            .is_err(),
        "an expired lease must not pause the run"
    );
    assert!(scheduler
        .heartbeat("r1", "worker-a", stale.fence, Duration::from_millis(50))
        .await
        .unwrap()
        .is_none());

    let fresh = scheduler
        .claim("worker-b", Duration::from_millis(500))
        .await
        .unwrap()
        .unwrap();
    assert!(
        scheduler
            .complete_owned("r1", "worker-a", stale.fence)
            .await
            .is_err(),
        "a stale fencing generation must not complete the new lease"
    );
    scheduler
        .complete_owned("r1", "worker-b", fresh.fence)
        .await
        .unwrap();
}

#[tokio::test]
async fn unfinished_runs_excludes_terminal_runs() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    seeded(journal.clone()).await;
    let open = RunHandle::new(journal.clone(), "run-2");
    open.append(RunEventKind::RunStarted {
        input: "still going".to_string(),
        agent: None,
        fork_of: None,
    })
    .await
    .unwrap();
    let unfinished = journal.unfinished_runs().await.unwrap();
    assert_eq!(unfinished.len(), 1);
    assert_eq!(unfinished[0].run_id, "run-2");
}

// Keep the unused import warning away on Rust versions that flag it.
#[allow(dead_code)]
fn _assert_base_tool_is_object_safe(_tool: &dyn BaseTool) {}

struct ScriptedAgent;

#[async_trait::async_trait]
impl crate::executor::BaseAgent for ScriptedAgent {
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        _inputs: &std::collections::HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
        if intermediate_steps.is_empty() {
            Ok(crate::types::AgentOutput::Action(action("echo", "hi")))
        } else {
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("done".to_string(), String::new()),
            ))
        }
    }
}

struct EchoTool {
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl BaseTool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }

    fn description(&self) -> &str {
        "echo"
    }

    async fn run(&self, input: String) -> Result<String, lc_core::tools::ToolError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(input)
    }
}

#[tokio::test]
async fn executor_records_a_complete_run_and_replays_it() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("int-run");

    let answer = executor.invoke("hi".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let handle = RunHandle::new(journal, "int-run");
    let events = handle.events().await.unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| match &event.event {
            RunEventKind::RunStarted { .. } => "started",
            RunEventKind::Plan { .. } => "plan",
            RunEventKind::ToolStarted { .. } => "tool_started",
            RunEventKind::ToolFinished { .. } => "tool_finished",
            RunEventKind::StepApplied { .. } => "step",
            RunEventKind::RunFinished { .. } => "finished",
            _ => "other",
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            "started",
            "plan",
            "tool_started",
            "tool_finished",
            "step",
            "plan",
            "finished"
        ]
    );

    let replayed = handle.replay().await.unwrap();
    assert_eq!(replayed.output.as_deref(), Some("done"));
    assert_eq!(replayed.steps.len(), 1);
    assert_eq!(replayed.status, RunStatus::Succeeded);
}

#[tokio::test]
async fn journal_failure_stops_before_the_tool_runs() {
    let journal: Arc<dyn RunJournal> =
        Arc::new(MemoryRunJournal::new().with_failpoints(Arc::new(AlwaysFail)));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(journal)
    .with_durable_run_id("failing-run");

    let result = executor.invoke("hi".to_string()).await;
    assert!(result.is_err());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn subagent_records_child_runs_in_the_tree() {
    use crate::subagent::{SubagentConfig, SubagentFactory, SubagentTool};

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let parent = RunHandle::new(journal.clone(), "parent-run");
    parent
        .append(RunEventKind::RunStarted {
            input: "delegate".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();

    let factory: SubagentFactory = Arc::new(|_depth| {
        Ok(Arc::new(crate::executor::AgentExecutor::new(
            Arc::new(ScriptedAgent),
            vec![Arc::new(EchoTool {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            })],
        )))
    });
    let tool = SubagentTool::new(SubagentConfig::new("researcher", "delegate"), factory)
        .with_durable_parent(parent.clone());
    let output = tool
        .run(serde_json::json!({"task": "find X"}).to_string())
        .await
        .unwrap();
    assert!(output.contains("\"ok\""));

    let parent_events = parent.events().await.unwrap();
    let child_id = parent_events
        .iter()
        .find_map(|event| match &event.event {
            RunEventKind::ChildSpawned { child_run_id, .. } => Some(child_run_id.clone()),
            _ => None,
        })
        .expect("child was spawned");
    assert!(parent_events.iter().any(|event| matches!(
        &event.event,
        RunEventKind::ChildFinished { child_run_id, status: ChildStatus::Succeeded, .. }
            if child_run_id == &child_id
    )));

    let finished: Vec<_> = parent_events
        .iter()
        .filter(|event| matches!(event.event, RunEventKind::ChildFinished { .. }))
        .collect();
    assert_eq!(finished.len(), 1, "exactly one completion event");
    assert!(matches!(
        &finished[0].event,
        RunEventKind::ChildFinished {
            status: ChildStatus::Succeeded,
            ..
        }
    ));

    let child = RunHandle::new(journal, child_id);
    let child_events = child.events().await.unwrap();
    assert_eq!(child_events[0].parent_run_id.as_deref(), Some("parent-run"));
    assert_eq!(child_events[0].root_run_id, "parent-run");
    assert!(matches!(
        child_events.last().unwrap().event,
        RunEventKind::RunFinished { .. }
    ));
}

#[tokio::test]
async fn journal_resume_reuses_applied_steps_without_rerunning_tools() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let resumed = RunHandle::new(Arc::clone(&journal), "resume-run");
    resumed
        .append(RunEventKind::RunStarted {
            input: "hi".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    resumed
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "hi")],
            output: None,
        })
        .await
        .unwrap();
    resumed
        .append(RunEventKind::StepApplied {
            action: action("echo", "hi"),
            observation: "hi".to_string(),
            executed: true,
        })
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("resume-run");

    let answer = executor.invoke("hi".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    let events = resumed.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::StepApplied { .. }))
            .count(),
        1
    );
    assert!(events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })));
}

#[tokio::test]
async fn journal_resume_replays_a_planned_but_unapplied_call() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let resumed = RunHandle::new(Arc::clone(&journal), "pending-run");
    resumed
        .append(RunEventKind::RunStarted {
            input: "hi".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    resumed
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "hi")],
            output: None,
        })
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("pending-run");

    let answer = executor.invoke("hi".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    let events = resumed.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::StepApplied { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn finished_run_id_is_rejected_instead_of_replayed() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    seeded(Arc::clone(&journal)).await;
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(journal)
    .with_durable_run_id("run-1");

    let result = executor.invoke("hi".to_string()).await;
    assert!(matches!(
        result,
        Err(crate::executor::AgentError::DurableRunFinished(_))
    ));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let again = executor.invoke("hi".to_string()).await;
    assert!(matches!(
        again,
        Err(crate::executor::AgentError::DurableRunFinished(_))
    ));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn forked_run_reuses_the_prefix_without_rerunning_tools() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let source = seeded(Arc::clone(&journal)).await;
    let forked = source.fork(2).await.unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id(forked.run_id());

    let answer = executor.invoke("hi".to_string()).await.unwrap();
    assert_eq!(answer, "done");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let events = forked.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::StepApplied { .. }))
            .count(),
        1
    );
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunFinished { .. }
    ));
}

#[tokio::test]
async fn streaming_run_resumes_from_the_journal() {
    use futures_util::StreamExt;

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let resumed = RunHandle::new(Arc::clone(&journal), "stream-resume");
    resumed
        .append(RunEventKind::RunStarted {
            input: "hi".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    resumed
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "hi")],
            output: None,
        })
        .await
        .unwrap();
    resumed
        .append(RunEventKind::StepApplied {
            action: action("echo", "hi"),
            observation: "hi".to_string(),
            executed: true,
        })
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("stream-resume");

    let mut stream = executor.stream("hi".to_string());
    while let Some(event) = stream.next().await {
        event.unwrap();
    }

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let events = resumed.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::StepApplied { .. }))
            .count(),
        1
    );
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunFinished { .. }
    ));
}

#[tokio::test]
async fn streaming_checkpoint_resume_accepts_runtime_style_run_id() {
    use crate::executor::RunCheckpointer;
    use futures_util::StreamExt;

    let checkpointer = Arc::new(crate::executor::MemoryRunCheckpointer::new());
    let state = crate::executor::AgentRunState {
        run_id: Some("order-42".to_string()),
        parent_run_id: None,
        source_checkpoint_id: None,
        inputs: std::collections::HashMap::from([("input".to_string(), "hi".to_string())]),
        steps: vec![crate::types::AgentStep::new(
            action("echo", "hi"),
            "hi".to_string(),
        )],
        iteration: 1,
        tool_calls: 1,
        tokens: None,
        completed: false,
        pending_actions: Vec::new(),
        applied_tool_calls: Vec::new(),
        task_constraints: Vec::new(),
    };
    checkpointer.save("thread-1", &state).await.unwrap();
    let executor = crate::executor::AgentExecutor::new(Arc::new(ScriptedAgent), vec![])
        .with_run_checkpointer(checkpointer.clone(), "thread-1");

    let mut stream = executor.stream("hi".to_string());
    let mut saw_error = false;
    while let Some(event) = stream.next().await {
        if event.is_err() {
            saw_error = true;
        }
    }

    assert!(
        !saw_error,
        "a runtime-style run id must resume in stream mode"
    );
    assert!(checkpointer.load("thread-1").await.unwrap().is_none());
}

#[tokio::test]
async fn subagent_reuses_the_child_for_the_same_call_id() {
    struct CountingAgent {
        runs: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl crate::executor::BaseAgent for CountingAgent {
        async fn plan(
            &self,
            _steps: &[AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
            self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("child-answer".to_string(), String::new()),
            ))
        }
    }

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let parent = RunHandle::new(Arc::clone(&journal), "parent-run");
    parent
        .append(RunEventKind::RunStarted {
            input: "delegate".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();

    let child_runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&child_runs);
    let factory: crate::subagent::SubagentFactory = Arc::new(move |_depth| {
        Ok(Arc::new(crate::executor::AgentExecutor::new(
            Arc::new(CountingAgent {
                runs: Arc::clone(&counter),
            }),
            vec![],
        )))
    });
    let tool = crate::subagent::SubagentTool::new(
        crate::subagent::SubagentConfig::new("researcher", "delegate"),
        factory,
    )
    .with_durable_parent(parent.clone());

    let request = serde_json::json!({"task": "find X"}).to_string();
    let first = tool
        .run_with_call_id("call-1", request.clone())
        .await
        .unwrap();
    let second = tool.run_with_call_id("call-1", request).await.unwrap();
    assert_eq!(first, second);
    assert_eq!(
        child_runs.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "the child must not run twice for the same planned call"
    );

    let events = parent.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::ChildSpawned { .. }))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::ChildFinished { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn streaming_run_is_recorded_and_replays() {
    use futures_util::StreamExt;

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("stream-run");

    let mut stream = executor.stream("hi".to_string());
    while let Some(event) = stream.next().await {
        event.unwrap();
    }

    let handle = RunHandle::new(journal, "stream-run");
    let events = handle.events().await.unwrap();
    assert!(events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })));
    let replayed = handle.replay().await.unwrap();
    assert_eq!(replayed.output.as_deref(), Some("done"));
    assert_eq!(replayed.steps.len(), 1);
}

struct SecretAgent;

#[async_trait::async_trait]
impl crate::executor::BaseAgent for SecretAgent {
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        _inputs: &std::collections::HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
        if intermediate_steps.is_empty() {
            Ok(crate::types::AgentOutput::Action(action(
                "echo",
                "secret-123",
            )))
        } else {
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("done".to_string(), String::new()),
            ))
        }
    }
}

struct TestRedactor;

impl Redactor for TestRedactor {
    fn redact(&self, _field: RedactionField, value: &str) -> String {
        value.replace("secret", "[REDACTED]")
    }

    fn redact_json(
        &self,
        _field: RedactionField,
        mut value: serde_json::Value,
    ) -> serde_json::Value {
        if let Some(map) = value.as_object_mut() {
            map.insert("token".to_string(), serde_json::json!("[REDACTED]"));
        }
        value
    }
}

#[tokio::test]
async fn record_policy_filters_event_categories_but_keeps_lifecycle() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("policy-run")
    .with_durable_policy(DurablePolicy {
        record: RecordPolicy {
            plans: false,
            tool_events: false,
            steps: false,
            approvals: false,
            child_runs: false,
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let events = RunHandle::new(journal, "policy-run")
        .events()
        .await
        .unwrap();
    assert_eq!(events.len(), 3);
    assert!(matches!(
        events[0].event,
        RunEventKind::RecoveryDataIncomplete { .. }
    ));
    assert!(matches!(events[1].event, RunEventKind::RunStarted { .. }));
    assert!(matches!(events[2].event, RunEventKind::RunFinished { .. }));
}

#[tokio::test]
async fn redactor_and_payload_limit_sanitize_the_journal() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(SecretAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("redact-run")
    .with_tool_spotlight(false)
    .with_durable_policy(DurablePolicy {
        redactor: Some(Arc::new(TestRedactor)),
        retention: RetentionPolicy {
            max_payload_chars: Some(20),
            max_events_per_run: None,
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let events = RunHandle::new(journal, "redact-run")
        .events()
        .await
        .unwrap();
    let observation = events
        .iter()
        .find_map(|event| match &event.event {
            RunEventKind::StepApplied { observation, .. } => Some(observation.clone()),
            _ => None,
        })
        .expect("step applied");
    assert!(observation.contains("[REDACTED]"));
    assert!(!observation.contains("secret"));
}

#[tokio::test]
async fn payload_limit_truncates_long_observations() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(SecretAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("truncate-run")
    .with_durable_policy(DurablePolicy {
        retention: RetentionPolicy {
            max_payload_chars: Some(5),
            max_events_per_run: None,
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let events = RunHandle::new(journal, "truncate-run")
        .events()
        .await
        .unwrap();
    let observation = events
        .iter()
        .find_map(|event| match &event.event {
            RunEventKind::StepApplied { observation, .. } => Some(observation.clone()),
            _ => None,
        })
        .expect("step applied");
    assert!(observation.contains("[truncated]"));
    assert!(!observation.contains("123"));
}

#[tokio::test]
async fn retention_prunes_old_events_after_the_terminal_event() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("prune-run")
    .with_durable_policy(DurablePolicy {
        retention: RetentionPolicy {
            max_payload_chars: None,
            max_events_per_run: Some(2),
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let events = RunHandle::new(journal, "prune-run").events().await.unwrap();
    assert!(events.len() >= 2);
    assert!(matches!(events[0].event, RunEventKind::RunStarted { .. }));
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunFinished { .. }
    ));
}

#[tokio::test]
async fn file_journal_prune_keeps_the_newest_events() {
    let dir = tempfile::tempdir().unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    seeded(Arc::clone(&journal)).await;
    journal.prune("run-1", 2).await.unwrap();
    let events = journal.events("run-1").await.unwrap();
    assert_eq!(events.len(), 3);
    assert_eq!(events[0].seq, 0);
    assert_eq!(events[1].seq, 2);
    assert_eq!(events[2].seq, 3);
}

#[tokio::test]
async fn custom_events_round_trip() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "custom-run");
    handle
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append_custom("review", serde_json::json!({"note": "ok"}))
        .await
        .unwrap();
    let events = handle.events().await.unwrap();
    assert!(matches!(
        &events[1].event,
        RunEventKind::Custom { name, payload }
            if name == "review" && payload["note"] == "ok"
    ));
}

#[tokio::test]
async fn custom_events_are_sanitized_when_the_handle_has_a_policy() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "custom-policy").with_policy(Arc::new(
        DurablePolicy {
            redactor: Some(Arc::new(TestRedactor)),
            retention: RetentionPolicy {
                max_payload_chars: Some(64),
                max_events_per_run: None,
            },
            ..Default::default()
        },
    ));
    handle
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append_custom(
            "review",
            serde_json::json!({"token": "secret", "note": "keep"}),
        )
        .await
        .unwrap();
    let events = handle.events().await.unwrap();
    match &events[1].event {
        RunEventKind::Custom { payload, .. } => {
            assert_eq!(payload["token"], "[REDACTED]");
            assert_eq!(payload["note"], "keep");
        }
        other => panic!("expected custom event, got {other:?}"),
    }
}

#[tokio::test]
async fn file_journal_recovers_from_a_torn_line_without_newline() {
    use std::io::Write;

    let dir = tempfile::tempdir().unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    seeded(Arc::clone(&journal)).await;

    // Simulate a crash mid-write: a fragment with no trailing newline.
    let path = dir.path().join("run-1.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    write!(file, "{{\"run_id\":\"run-1\",\"torn").unwrap();
    drop(file);

    let handle = RunHandle::new(Arc::clone(&journal), "run-1");
    handle
        .append(RunEventKind::RunPaused {
            reason: "after torn line".to_string(),
        })
        .await
        .unwrap();
    let events = handle.events().await.unwrap();
    assert_eq!(events.len(), 5);
    assert_eq!(events.last().unwrap().seq, 4);
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunPaused { .. }
    ));

    // The journal must remain readable and appendable afterwards.
    handle
        .append_custom("after", serde_json::json!({"ok": true}))
        .await
        .unwrap();
    assert_eq!(handle.events().await.unwrap().len(), 6);
}

/// Exhaustive mid-write crash injection: truncate a complete journal at every
/// byte offset, reopen it, and require both reads and appends to work. This
/// covers torn writes at every position a crash could interrupt, not just one
/// hand-picked fragment.
#[tokio::test]
async fn file_journal_survives_truncation_at_every_byte_offset() {
    let source_dir = tempfile::tempdir().unwrap();
    let source: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(source_dir.path()).unwrap());
    seeded(Arc::clone(&source)).await;
    let bytes = std::fs::read(source_dir.path().join("run-1.jsonl")).unwrap();
    assert!(!bytes.is_empty());

    let dir = tempfile::tempdir().unwrap();
    for cut in 0..=bytes.len() {
        std::fs::write(dir.path().join("run-1.jsonl"), &bytes[..cut]).unwrap();
        let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
        let handle = RunHandle::new(Arc::clone(&journal), "run-1");
        let events = handle.events().await.unwrap_or_else(|error| {
            panic!("cut {cut}/{cut_total}: {error}", cut_total = bytes.len())
        });
        for (index, event) in events.iter().enumerate() {
            assert_eq!(
                event.seq as usize, index,
                "cut {cut}: sequence must stay contiguous after a torn tail"
            );
        }
        handle
            .append(RunEventKind::RunPaused {
                reason: format!("append after cut {cut}"),
            })
            .await
            .unwrap_or_else(|error| panic!("cut {cut}: append after torn write failed: {error}"));
        let after = handle.events().await.unwrap();
        assert_eq!(after.len(), events.len() + 1, "cut {cut}");
        assert_eq!(
            after.last().unwrap().seq as usize,
            events.len(),
            "cut {cut}: the new event must follow the recovered tail"
        );
    }
}

#[tokio::test]
async fn file_journal_rejects_a_corrupt_newline_terminated_line() {
    use std::io::Write;

    let dir = tempfile::tempdir().unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    seeded(Arc::clone(&journal)).await;

    // A newline-terminated corrupt line is data corruption, not a torn append.
    let path = dir.path().join("run-1.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap();
    writeln!(file, "{{\"run_id\":\"run-1\",\"corrupt\":true}}").unwrap();
    drop(file);

    let reopened: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(dir.path()).unwrap());
    assert!(reopened.events("run-1").await.is_err());
    let handle = RunHandle::new(reopened, "run-1");
    assert!(handle
        .append(RunEventKind::RunPaused {
            reason: "should not append".to_string(),
        })
        .await
        .is_err());
}

#[tokio::test]
async fn memory_journal_seq_stays_monotonic_after_prune() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    seeded(Arc::clone(&journal)).await;
    journal.prune("run-1", 2).await.unwrap();
    let handle = RunHandle::new(Arc::clone(&journal), "run-1");
    let appended = handle
        .append(RunEventKind::RunPaused {
            reason: "after prune".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(
        appended.seq, 4,
        "seq must continue after the highest kept seq"
    );
}

#[tokio::test]
async fn terminal_status_is_sticky_after_later_annotations() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = seeded(Arc::clone(&journal)).await;
    handle
        .append_custom("after_finish", serde_json::json!({"note": "kept"}))
        .await
        .unwrap();
    assert_eq!(handle.status().await.unwrap(), RunStatus::Succeeded);
    assert!(journal.unfinished_runs().await.unwrap().is_empty());
}

#[tokio::test]
async fn pruned_journal_reports_incomplete_and_fork_refuses() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = seeded(Arc::clone(&journal)).await;
    journal.prune("run-1", 2).await.unwrap();

    let readiness = handle.recovery_readiness().await.unwrap();
    assert!(!readiness.complete);
    assert!(readiness
        .warnings
        .iter()
        .any(|warning| warning.contains("sequence gaps")));
    assert!(!handle.replay().await.unwrap().complete);
    assert!(handle.fork(0).await.is_err());
}

#[tokio::test]
async fn truncated_payloads_mark_replay_incomplete() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(SecretAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("truncated-run")
    .with_durable_policy(DurablePolicy {
        retention: RetentionPolicy {
            max_payload_chars: Some(5),
            max_events_per_run: None,
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let replay = RunHandle::new(journal, "truncated-run")
        .replay()
        .await
        .unwrap();
    assert!(!replay.complete);
    assert!(replay
        .warnings
        .iter()
        .any(|warning| warning.contains("truncated")));
}

#[tokio::test]
async fn fork_rejects_an_out_of_range_point() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let source = seeded(journal.clone()).await;
    assert!(source.fork(99).await.is_err());
    let empty = RunHandle::new(journal, "empty-run");
    assert!(empty.fork(0).await.is_err());
}

struct NoIdAgent;

#[async_trait::async_trait]
impl crate::executor::BaseAgent for NoIdAgent {
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        _inputs: &std::collections::HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
        if intermediate_steps.is_empty() {
            let mut action = action("echo", "hi");
            action.tool_call_id = None;
            Ok(crate::types::AgentOutput::Action(action))
        } else {
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("done".to_string(), String::new()),
            ))
        }
    }
}

#[tokio::test]
async fn planned_actions_without_a_provider_id_get_a_stable_one() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(NoIdAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("no-id-run");

    executor.invoke("hi".to_string()).await.unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let events = RunHandle::new(journal, "no-id-run").events().await.unwrap();
    let step_id = events.iter().find_map(|event| match &event.event {
        RunEventKind::StepApplied { action, .. } => action.tool_call_id.clone(),
        _ => None,
    });
    let step_id = step_id.expect("step applied");
    assert!(step_id.starts_with("call-"));
    assert!(events.iter().any(|event| matches!(
        &event.event,
        RunEventKind::ToolStarted { tool_call_id: Some(id), .. } if id == &step_id
    )));
}

#[tokio::test]
async fn recovery_rejects_an_incomplete_journal() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "incomplete-run");
    handle
        .append(RunEventKind::RunStarted {
            input: "secret input".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RecoveryDataIncomplete {
            reason: "test marker".to_string(),
        })
        .await
        .unwrap();
    // Recovery history that would have to be rebuilt from redacted data.
    handle
        .append(RunEventKind::Plan {
            iteration: 0,
            actions: vec![action("echo", "hi")],
            output: None,
        })
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(journal)
    .with_durable_run_id("incomplete-run");

    let result = executor.invoke("hi".to_string()).await;
    assert!(matches!(
        result,
        Err(crate::executor::AgentError::Resume(_))
    ));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn append_if_no_terminal_has_one_winner() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    RunHandle::new(Arc::clone(&journal), "atomic-run")
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();

    let finished = RunEventDraft::new(
        "atomic-run",
        "atomic-run",
        None,
        RunEventKind::RunFinished {
            output: "ok".to_string(),
            tool_calls: 0,
            tokens: None,
        },
    );
    let failed = RunEventDraft::new(
        "atomic-run",
        "atomic-run",
        None,
        RunEventKind::RunFailed {
            error: "boom".to_string(),
        },
    );
    let (left, right) = tokio::join!(
        journal.append_if_no_terminal(finished),
        journal.append_if_no_terminal(failed)
    );
    let winners = [left.unwrap().is_some(), right.unwrap().is_some()]
        .into_iter()
        .filter(|won| *won)
        .count();
    assert_eq!(winners, 1);
}

#[tokio::test]
async fn annotation_after_pause_does_not_change_status() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "paused-run");
    handle
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RunPaused {
            reason: "waiting".to_string(),
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RecoveryDataIncomplete {
            reason: "marker".to_string(),
        })
        .await
        .unwrap();

    assert_eq!(handle.status().await.unwrap(), RunStatus::Paused);
    assert!(journal
        .unfinished_runs()
        .await
        .unwrap()
        .iter()
        .all(|summary| summary.run_id != "paused-run"));
}

#[tokio::test]
async fn executor_does_not_append_a_second_terminal_event() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "cancelled-run");
    handle
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RunCancelled {
            reason: "caller cancelled".to_string(),
        })
        .await
        .unwrap();

    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("cancelled-run");
    assert!(executor.invoke("hi".to_string()).await.is_err());

    let events = handle.events().await.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event.event,
                RunEventKind::RunFinished { .. }
                    | RunEventKind::RunFailed { .. }
                    | RunEventKind::RunCancelled { .. }
            ))
            .count(),
        1
    );
}

#[tokio::test]
async fn marker_only_journal_is_not_treated_as_fresh() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "marker-only");
    handle
        .append(RunEventKind::RunStarted {
            input: "secret".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RecoveryDataIncomplete {
            reason: "input redacted".to_string(),
        })
        .await
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(journal)
    .with_durable_run_id("marker-only");

    let result = executor.invoke("hi".to_string()).await;
    assert!(matches!(
        result,
        Err(crate::executor::AgentError::Resume(_))
    ));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn disabling_recovery_events_marks_the_journal_incomplete() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("filtered-run")
    .with_durable_policy(DurablePolicy {
        record: RecordPolicy {
            plans: false,
            tool_events: false,
            steps: false,
            approvals: true,
            child_runs: true,
        },
        ..Default::default()
    });

    executor.invoke("hi".to_string()).await.unwrap();
    let readiness = RunHandle::new(journal, "filtered-run")
        .recovery_readiness()
        .await
        .unwrap();
    assert!(!readiness.complete);
    assert!(readiness
        .warnings
        .iter()
        .any(|warning| warning.contains("redacted or truncated")));
}

#[tokio::test]
async fn cancellation_before_run_start_blocks_the_start_event() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let cancelled = journal
        .append_if_no_terminal(RunEventDraft::new(
            "race-run",
            "race-run",
            None,
            RunEventKind::RunCancelled {
                reason: "cancelled before start".to_string(),
            },
        ))
        .await
        .unwrap();
    assert!(cancelled.is_some());

    let started = journal
        .append_if_no_terminal(RunEventDraft::new(
            "race-run",
            "race-run",
            None,
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
        ))
        .await
        .unwrap();
    assert!(started.is_none(), "a cancelled run must not start");
    let events = journal.events("race-run").await.unwrap();
    assert_eq!(events.len(), 1);
    assert!(matches!(events[0].event, RunEventKind::RunCancelled { .. }));
}

#[tokio::test]
async fn stale_fencing_generation_cannot_start_or_finish() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let claim = |fence: u64| {
        RunEventDraft::new(
            "fenced-run",
            "fenced-run",
            None,
            RunEventKind::RunClaimed {
                worker: "worker-a".to_string(),
                fence,
                expires_at_ms: u64::MAX,
            },
        )
    };
    assert!(journal.append_claim(claim(1), 1).await.unwrap().is_some());
    assert!(journal
        .append_fenced(
            RunEventDraft::new(
                "fenced-run",
                "fenced-run",
                None,
                RunEventKind::RunStarted {
                    input: "x".to_string(),
                    agent: None,
                    fork_of: None,
                },
            ),
            1,
        )
        .await
        .unwrap()
        .is_some());
    // A new worker takes over with a higher fence.
    assert!(journal.append_claim(claim(2), 2).await.unwrap().is_some());
    assert!(journal
        .append_fenced(
            RunEventDraft::new(
                "fenced-run",
                "fenced-run",
                None,
                RunEventKind::RunFinished {
                    output: "stale".to_string(),
                    tool_calls: 0,
                    tokens: None,
                },
            ),
            1,
        )
        .await
        .unwrap()
        .is_none());
    assert!(journal.append_claim(claim(1), 1).await.unwrap().is_none());
    assert!(journal
        .append_fenced(
            RunEventDraft::new(
                "fenced-run",
                "fenced-run",
                None,
                RunEventKind::RunFinished {
                    output: "fresh".to_string(),
                    tool_calls: 0,
                    tokens: None,
                },
            ),
            2,
        )
        .await
        .unwrap()
        .is_some());
}

#[tokio::test]
async fn pruning_after_a_terminal_keeps_the_terminal_and_marker() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "pruned-terminal");
    handle
        .append(RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RunFinished {
            output: "ok".to_string(),
            tool_calls: 0,
            tokens: None,
        })
        .await
        .unwrap();
    for index in 0..3 {
        handle
            .append(RunEventKind::Custom {
                name: format!("note-{index}"),
                payload: serde_json::json!({}),
            })
            .await
            .unwrap();
    }
    handle
        .append(RunEventKind::RecoveryDataIncomplete {
            reason: "marker".to_string(),
        })
        .await
        .unwrap();

    journal.prune("pruned-terminal", 1).await.unwrap();
    let events = journal.events("pruned-terminal").await.unwrap();
    assert_eq!(handle.status().await.unwrap(), RunStatus::Succeeded);
    assert!(events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })));
    assert!(events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RecoveryDataIncomplete { .. })));
}

#[tokio::test]
async fn an_executor_with_a_stale_fence_does_not_start() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let claim = |fence: u64| {
        RunEventDraft::new(
            "stale-executor",
            "stale-executor",
            None,
            RunEventKind::RunClaimed {
                worker: "worker".to_string(),
                fence,
                expires_at_ms: u64::MAX,
            },
        )
    };
    journal.append_claim(claim(1), 1).await.unwrap();
    journal.append_claim(claim(2), 2).await.unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(journal)
    .with_durable_run_id("stale-executor")
    .with_durable_fence(1);

    let result = executor.invoke("hi".to_string()).await;
    assert!(result.is_err());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_expired_claim_cannot_write_even_if_it_is_latest() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let expired = RunEventDraft::new(
        "expired-run",
        "expired-run",
        None,
        RunEventKind::RunClaimed {
            worker: "worker".to_string(),
            fence: 1,
            expires_at_ms: 1,
        },
    );
    assert!(journal.append_claim(expired, 1).await.unwrap().is_some());
    assert!(journal
        .append_fenced(
            RunEventDraft::new(
                "expired-run",
                "expired-run",
                None,
                RunEventKind::RunStarted {
                    input: "x".to_string(),
                    agent: None,
                    fork_of: None,
                },
            ),
            1,
        )
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn a_claim_written_late_still_uses_the_granted_expiry() {
    let scheduler = InProcessScheduler::new();
    scheduler
        .enqueue(RunRequest::new("granted-expiry", "task"))
        .await
        .unwrap();
    let request = scheduler
        .claim("worker", Duration::from_millis(10))
        .await
        .unwrap()
        .unwrap();
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    // The process is paused after the claim; writing the claim later must not
    // extend the lease beyond what the scheduler granted.
    journal
        .append_claim(
            RunEventDraft::new(
                "granted-expiry",
                "granted-expiry",
                None,
                RunEventKind::RunClaimed {
                    worker: "worker".to_string(),
                    fence: request.fence,
                    expires_at_ms: request.expires_at_ms,
                },
            ),
            request.fence,
        )
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(journal
        .append_fenced(
            RunEventDraft::new(
                "granted-expiry",
                "granted-expiry",
                None,
                RunEventKind::RunStarted {
                    input: "task".to_string(),
                    agent: None,
                    fork_of: None,
                },
            ),
            request.fence,
        )
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn a_claim_renewal_does_not_change_a_paused_status() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "paused-renewal");
    for event in [
        RunEventKind::RunStarted {
            input: "x".to_string(),
            agent: None,
            fork_of: None,
        },
        RunEventKind::RunPaused {
            reason: "waiting".to_string(),
        },
        RunEventKind::RunClaimed {
            worker: "worker".to_string(),
            fence: 1,
            expires_at_ms: u64::MAX,
        },
    ] {
        handle.append(event).await.unwrap();
    }
    assert_eq!(handle.status().await.unwrap(), RunStatus::Paused);
    assert!(journal
        .unfinished_runs()
        .await
        .unwrap()
        .iter()
        .all(|summary| summary.run_id != "paused-renewal"));
}

#[tokio::test]
async fn a_stale_fenced_redacted_event_leaves_no_marker() {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let claim = |fence: u64| {
        RunEventDraft::new(
            "stale-marker",
            "stale-marker",
            None,
            RunEventKind::RunClaimed {
                worker: "worker".to_string(),
                fence,
                expires_at_ms: u64::MAX,
            },
        )
    };
    journal.append_claim(claim(1), 1).await.unwrap();
    journal.append_claim(claim(2), 2).await.unwrap();
    let handle =
        RunHandle::new(Arc::clone(&journal), "stale-marker").with_policy(Arc::new(DurablePolicy {
            redactor: Some(Arc::new(TestRedactor)),
            ..Default::default()
        }));

    let result = handle
        .append_fenced(
            RunEventKind::RunStarted {
                input: "secret".to_string(),
                agent: None,
                fork_of: None,
            },
            1,
        )
        .await
        .unwrap();
    assert!(result.is_none());
    let events = journal.events("stale-marker").await.unwrap();
    assert!(!events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RecoveryDataIncomplete { .. })));
    assert!(!events
        .iter()
        .any(|event| matches!(event.event, RunEventKind::RunStarted { .. })));
}

#[tokio::test]
async fn approval_decisions_are_recorded_with_their_full_shape() {
    struct DenyHandler;
    #[async_trait::async_trait]
    impl crate::approval::ApprovalHandler for DenyHandler {
        async fn approve(
            &self,
            _ctx: &crate::hooks::ToolCallContext,
        ) -> crate::approval::ApprovalDecision {
            crate::approval::ApprovalDecision::Deny {
                reason: "not allowed".to_string(),
            }
        }
    }

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("approval-run")
    .with_approval(Arc::new(DenyHandler));

    executor.invoke("hi".to_string()).await.unwrap();
    let events = journal.events("approval-run").await.unwrap();
    let decision = events
        .iter()
        .find_map(|event| match &event.event {
            RunEventKind::ApprovalDecided {
                tool_call_id,
                approved,
                decision,
            } => Some((tool_call_id.clone(), *approved, decision.clone())),
            _ => None,
        })
        .expect("approval decision event");
    assert_eq!(decision.0.as_deref(), Some("call-1"));
    assert!(!decision.1);
    assert!(matches!(
        decision.2,
        Some(crate::approval::ApprovalDecision::Deny { .. })
    ));
}

/// 0.36.0: recording the approval decision is part of the action-safety
/// contract. A journal write failure must stop the tool, never let it run
/// unrecorded.
#[tokio::test]
async fn approval_journal_write_failure_blocks_the_tool() {
    struct AllowHandler;

    #[async_trait::async_trait]
    impl crate::approval::ApprovalHandler for AllowHandler {
        async fn approve(
            &self,
            _ctx: &crate::hooks::ToolCallContext,
        ) -> crate::approval::ApprovalDecision {
            crate::approval::ApprovalDecision::Allow
        }
    }

    struct ApprovalFailingJournal {
        inner: MemoryRunJournal,
    }

    #[async_trait::async_trait]
    impl RunJournal for ApprovalFailingJournal {
        async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, JournalError> {
            if matches!(draft.event, RunEventKind::ApprovalDecided { .. }) {
                return Err(JournalError::Backend(
                    "deliberate approval write failure".to_string(),
                ));
            }
            self.inner.append(draft).await
        }

        async fn append_if_no_terminal(
            &self,
            draft: RunEventDraft,
        ) -> Result<Option<RunEvent>, JournalError> {
            self.inner.append_if_no_terminal(draft).await
        }

        async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, JournalError> {
            self.inner.events(run_id).await
        }

        fn store_id(&self) -> String {
            self.inner.store_id()
        }

        async fn list_runs(&self) -> Result<Vec<RunSummary>, JournalError> {
            self.inner.list_runs().await
        }
    }

    let journal: Arc<dyn RunJournal> = Arc::new(ApprovalFailingJournal {
        inner: MemoryRunJournal::new(),
    });
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(ScriptedAgent),
        vec![Arc::new(EchoTool {
            calls: Arc::clone(&calls),
        })],
    )
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id("approval-write-failure")
    .with_approval(Arc::new(AllowHandler));

    let error = executor.invoke("hi".to_string()).await.unwrap_err();
    assert!(error.to_string().contains("approval decision"), "{error}");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the tool must not run without a recorded approval"
    );
}

struct FailHandler;

#[async_trait::async_trait]
impl UnknownHandler for FailHandler {
    async fn on_unknown(&self, _context: &UnknownContext<'_>) -> UnknownDecision {
        UnknownDecision::Fail
    }
}

#[tokio::test]
async fn unknown_policy_decides_pause_fail_or_callback() {
    let context = UnknownContext {
        run_id: "r",
        tool: "t",
        operation_id: "o",
        message: "m",
        refusal: None,
    };
    assert_eq!(
        UnknownPolicy::Pause.decide(&context).await,
        UnknownDecision::Pause
    );
    assert_eq!(
        UnknownPolicy::Fail.decide(&context).await,
        UnknownDecision::Fail
    );
    assert_eq!(
        UnknownPolicy::Callback(Arc::new(FailHandler))
            .decide(&context)
            .await,
        UnknownDecision::Fail
    );
}

struct RefusalHandler;

#[async_trait::async_trait]
impl UnknownHandler for RefusalHandler {
    async fn on_unknown(&self, context: &UnknownContext<'_>) -> UnknownDecision {
        let refusal = context
            .refusal
            .expect("a typed retry refusal must reach the policy");
        assert_eq!(
            refusal.reason,
            crate::reliable::RetryRefusalReason::DeadlinePassed
        );
        UnknownDecision::Pause
    }
}

#[tokio::test]
async fn unknown_context_carries_a_typed_retry_refusal() {
    let refusal = crate::reliable::RetryRefused {
        operation_id: "o".to_string(),
        run_id: "r".to_string(),
        tool_name: "t".to_string(),
        reason: crate::reliable::RetryRefusalReason::DeadlinePassed,
        first_attempt_at_ms: 1_000,
        retry_deadline_at_ms: Some(2_000),
        now_ms: 3_000,
    };
    let message = refusal.to_string();
    let context = UnknownContext {
        run_id: "r",
        tool: "t",
        operation_id: "o",
        message: &message,
        refusal: Some(&refusal),
    };
    assert_eq!(
        UnknownPolicy::Callback(Arc::new(RefusalHandler))
            .decide(&context)
            .await,
        UnknownDecision::Pause
    );
}

struct FlakyAgent;

#[async_trait::async_trait]
impl crate::executor::BaseAgent for FlakyAgent {
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        _inputs: &std::collections::HashMap<String, String>,
        _config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
        if intermediate_steps.is_empty() {
            Ok(crate::types::AgentOutput::Action(action("flaky", "x")))
        } else {
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("done".to_string(), String::new()),
            ))
        }
    }
}

struct AmbiguousTool {
    runs: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl BaseTool for AmbiguousTool {
    fn name(&self) -> &str {
        "flaky"
    }

    fn description(&self) -> &str {
        "fails after a possible side effect"
    }

    async fn run(&self, _input: String) -> Result<String, lc_core::tools::ToolError> {
        self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err(lc_core::tools::ToolError::ExecutionFailed(
            "response lost".to_string(),
        ))
    }

    fn reliability(&self) -> lc_core::tools::ToolReliability {
        lc_core::tools::ToolReliability::Recoverable
    }

    async fn run_with_operation(
        &self,
        _context: &lc_core::tools::ToolOperationContext,
        input: String,
    ) -> Result<String, lc_core::tools::ToolError> {
        self.run(input).await
    }

    async fn recover_operation(
        &self,
        _context: &lc_core::tools::ToolOperationContext,
        _input: &str,
    ) -> Result<lc_core::tools::RecoveryResult, lc_core::tools::ToolError> {
        Ok(lc_core::tools::RecoveryResult::Unknown)
    }
}

async fn run_with_unknown_policy(
    policy: DurablePolicy,
    run_id: &str,
) -> (
    Result<String, crate::executor::AgentError>,
    usize,
    Vec<RunEvent>,
) {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let workspace = tempfile::tempdir().unwrap();
    let executor = crate::executor::AgentExecutor::new(
        Arc::new(FlakyAgent),
        vec![Arc::new(AmbiguousTool {
            runs: Arc::clone(&runs),
        })],
    )
    .with_run_checkpointer(
        Arc::new(crate::executor::MemoryRunCheckpointer::new()),
        "thread",
    )
    .with_workspace_directory(workspace.path())
    .unwrap()
    .with_operation_store(Arc::new(crate::reliable::MemoryToolOperationStore::new()))
    .with_durable_journal(Arc::clone(&journal))
    .with_durable_run_id(run_id)
    .with_durable_policy(policy);

    let result = executor.invoke("hi".to_string()).await;
    let events = RunHandle::new(journal, run_id).events().await.unwrap();
    (
        result,
        runs.load(std::sync::atomic::Ordering::SeqCst),
        events,
    )
}

#[tokio::test]
async fn unknown_policy_pause_stops_without_retrying() {
    let (result, runs, events) =
        run_with_unknown_policy(DurablePolicy::default(), "unknown-pause").await;
    assert!(matches!(
        result,
        Err(crate::executor::AgentError::Resume(_))
    ));
    assert_eq!(runs, 1);
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunPaused { .. }
    ));
}

#[tokio::test]
async fn unknown_policy_fail_marks_the_run_failed() {
    let (result, runs, events) = run_with_unknown_policy(
        DurablePolicy {
            unknown: UnknownPolicy::Fail,
            ..Default::default()
        },
        "unknown-fail",
    )
    .await;
    assert!(matches!(result, Err(crate::executor::AgentError::Other(_))));
    assert_eq!(runs, 1);
    assert!(matches!(
        events.last().unwrap().event,
        RunEventKind::RunFailed { .. }
    ));
}
