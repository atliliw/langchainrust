//! `lc runs` — inspect, replay, fork and compare durable runs.

use std::path::Path;

use langchainrust::{FileRunJournal, RunEventKind, RunHandle, RunJournal, RunStatus};

async fn journal(dir: &Path) -> Result<FileRunJournal, Box<dyn std::error::Error>> {
    Ok(FileRunJournal::new(dir)?)
}

/// Lists every run in the journal directory.
pub async fn list(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let journal = journal(dir).await?;
    let runs = journal.list_runs().await?;
    if runs.is_empty() {
        println!("no runs recorded in {}", dir.display());
        return Ok(());
    }
    println!(
        "{:<24} {:<12} {:<10} {:<8} started_ms",
        "run", "status", "events", "parent"
    );
    for run in runs {
        println!(
            "{:<24} {:<12} {:<10} {:<8} {}",
            run.run_id,
            status_label(run.status),
            run.event_count,
            run.parent_run_id.as_deref().unwrap_or("-"),
            run.started_at_ms,
        );
    }
    Ok(())
}

/// Prints every event of one run.
pub async fn show(dir: &Path, run_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    let handle = RunHandle::new(std::sync::Arc::new(journal(dir).await?), run_id);
    let events = handle.events().await?;
    if events.is_empty() {
        println!("run '{run_id}' not found in {}", dir.display());
        return Ok(());
    }
    println!("run {run_id} — {} event(s)", events.len());
    for event in events {
        println!(
            "[{:>4}] {:<18} {}",
            event.seq,
            event_label(&event.event),
            event_summary(&event.event)
        );
    }
    Ok(())
}

/// Replays a run without calling a model or a tool.
pub async fn replay(dir: &Path, run_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    let handle = RunHandle::new(std::sync::Arc::new(journal(dir).await?), run_id);
    let replayed = handle.replay().await?;
    println!("run {run_id} — {:?}", replayed.status);
    for (index, step) in replayed.steps.iter().enumerate() {
        println!(
            "  step {index}: {}({}) -> {}{}",
            step.action.tool,
            step.action.tool_input,
            if step.observation.len() > 120 {
                format!("{}...", &step.observation[..120])
            } else {
                step.observation.clone()
            },
            if step
                .action
                .tool_call_id
                .as_deref()
                .unwrap_or_default()
                .is_empty()
            {
                String::new()
            } else {
                format!(
                    " [{}]",
                    step.action.tool_call_id.as_deref().unwrap_or_default()
                )
            }
        );
    }
    match &replayed.output {
        Some(output) => println!("output: {output}"),
        None => println!("output: <none>"),
    }
    Ok(())
}

/// Compares two runs and prints the first divergent event.
pub async fn diff(
    dir: &Path,
    left_id: &str,
    right_id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let journal: std::sync::Arc<dyn RunJournal> = std::sync::Arc::new(journal(dir).await?);
    let left = RunHandle::new(std::sync::Arc::clone(&journal), left_id);
    let right = RunHandle::new(journal, right_id);
    let diff = left.diff(&right).await?;
    println!(
        "left={} events={} right={} events={} common_prefix={}",
        left_id, diff.left_len, right_id, diff.right_len, diff.common_prefix
    );
    match diff.first_divergence {
        Some(divergence) => {
            println!("first divergence at seq {}", divergence.seq);
            if let Some(event) = divergence.left {
                println!("  left : {}", event_summary(&event.event));
            }
            if let Some(event) = divergence.right {
                println!("  right: {}", event_summary(&event.event));
            }
        }
        None => println!("runs are identical by event content"),
    }
    Ok(())
}

/// Forks a run at `from_seq` and prints the new run id.
pub async fn fork(
    dir: &Path,
    run_id: &str,
    from_seq: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let handle = RunHandle::new(std::sync::Arc::new(journal(dir).await?), run_id);
    let forked = handle.fork(from_seq).await?;
    println!(
        "forked {} at seq {} -> {}",
        run_id,
        from_seq,
        forked.run_id()
    );
    Ok(())
}

fn status_label(status: RunStatus) -> &'static str {
    match status {
        RunStatus::Running => "running",
        RunStatus::Succeeded => "succeeded",
        RunStatus::Failed => "failed",
        RunStatus::Paused => "paused",
        RunStatus::Cancelled => "cancelled",
        RunStatus::Unknown => "unknown",
    }
}

fn event_label(event: &RunEventKind) -> &'static str {
    match event {
        RunEventKind::RunStarted { .. } => "run_started",
        RunEventKind::Plan { .. } => "plan",
        RunEventKind::ToolStarted { .. } => "tool_started",
        RunEventKind::ToolFinished { .. } => "tool_finished",
        RunEventKind::StepApplied { .. } => "step_applied",
        RunEventKind::ApprovalRequested { .. } => "approval_requested",
        RunEventKind::ApprovalDecided { .. } => "approval_decided",
        RunEventKind::ChildSpawned { .. } => "child_spawned",
        RunEventKind::ChildFinished { .. } => "child_finished",
        RunEventKind::RunPaused { .. } => "run_paused",
        RunEventKind::RunCancelled { .. } => "run_cancelled",
        RunEventKind::RunResumed { .. } => "run_resumed",
        RunEventKind::RunClaimed { .. } => "run_claimed",
        RunEventKind::RecoveryDataIncomplete { .. } => "recovery_data_incomplete",
        RunEventKind::RunFinished { .. } => "run_finished",
        RunEventKind::RunFailed { .. } => "run_failed",
        RunEventKind::Custom { .. } => "custom",
    }
}

fn event_summary(event: &RunEventKind) -> String {
    match event {
        RunEventKind::RunStarted { input, fork_of, .. } => match fork_of {
            Some(source) => format!("input={input:?} fork_of={source}"),
            None => format!("input={input:?}"),
        },
        RunEventKind::Plan {
            iteration,
            actions,
            output,
        } => match output {
            Some(output) => format!("iteration={iteration} output={output:?}"),
            None => format!(
                "iteration={iteration} actions=[{}]",
                actions
                    .iter()
                    .map(|action| action.tool.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        },
        RunEventKind::ToolStarted { tool, .. } => format!("tool={tool}"),
        RunEventKind::ToolFinished { tool, outcome, .. } => {
            format!("tool={tool} outcome={outcome:?}")
        }
        RunEventKind::StepApplied {
            action,
            observation,
            executed,
        } => format!(
            "tool={} executed={executed} observation={:?}",
            action.tool, observation
        ),
        RunEventKind::ApprovalRequested { tool, .. } => format!("tool={tool}"),
        RunEventKind::ApprovalDecided { approved, .. } => format!("approved={approved}"),
        RunEventKind::ChildSpawned {
            child_run_id,
            agent,
            ..
        } => format!("child={child_run_id} agent={agent}"),
        RunEventKind::ChildFinished {
            child_run_id,
            status,
            ..
        } => format!("child={child_run_id} status={status:?}"),
        RunEventKind::RunPaused { reason } => format!("reason={reason}"),
        RunEventKind::RunCancelled { reason } => format!("reason={reason}"),
        RunEventKind::RunResumed { reason } => format!("reason={reason}"),
        RunEventKind::RunClaimed {
            worker,
            fence,
            expires_at_ms,
        } => format!("worker={worker} fence={fence} expires_at_ms={expires_at_ms}"),
        RunEventKind::RecoveryDataIncomplete { reason } => format!("reason={reason}"),
        RunEventKind::RunFinished {
            output, tool_calls, ..
        } => format!("tool_calls={tool_calls} output={output:?}"),
        RunEventKind::RunFailed { error } => format!("error={error}"),
        RunEventKind::Custom { name, payload } => format!("name={name} payload={payload}"),
    }
}
