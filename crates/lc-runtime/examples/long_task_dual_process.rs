//! Real two-process long-task recovery demo (0.37.0 F06).
//!
//! The default mode spawns two separate OS processes:
//! - child A submits a task, records a waiting-input question and exits;
//! - child B opens the same SQLite journal/scheduler, answers once, resumes
//!   the task, completes it and writes a verified evidence report.
//!
//! No model/provider key is used. Run:
//! `cargo run -p lc-runtime --example long_task_dual_process`
//! `cargo run -p lc-runtime --example long_task_dual_process -- --dir D:\some\dir`
//!
//! The automated integration test is `crates/lc-runtime/tests/long_task_dual_process.rs`.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lc_agents::durable::{
    RunEventKind, RunHandle, RunJournal, RunScheduler, SqliteRunJournal, SqliteRunScheduler,
};
use lc_runtime::runs::{RunOutcome, RunRunner};
use lc_runtime::{
    EvidenceCheck, EvidenceConclusion, EvidenceReport, ExecutionState, FileEvidenceReportStore,
    RunService, TaskPhase,
};

const RUN_ID: &str = "dual-process-run";
const QUESTION_ID: &str = "q-1";

struct WaitingRunner {
    journal: Arc<dyn RunJournal>,
}

#[async_trait]
impl RunRunner for WaitingRunner {
    async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
        Err("WaitingRunner only implements run_outcome".to_string())
    }

    async fn run_outcome(&self, run_id: &str, input: &str) -> Result<RunOutcome, String> {
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id);
        let events = handle.events().await.map_err(|error| error.to_string())?;
        let answer = events.iter().rev().find_map(|event| match &event.event {
            RunEventKind::Custom { name, payload } if name == "task_input_provided" => payload
                .get("value")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
            _ => None,
        });
        match answer {
            Some(value) => Ok(RunOutcome::Succeeded {
                output: format!("completed: {input} (scope: {value})"),
            }),
            None => {
                let asked = events.iter().any(|event| {
                    matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_required")
                });
                if !asked {
                    handle
                        .append_custom(
                            "task_input_required",
                            serde_json::json!({
                                "request_id": QUESTION_ID,
                                "question": "Which scope should be checked?"
                            }),
                        )
                        .await
                        .map_err(|error| error.to_string())?;
                }
                Ok(RunOutcome::Paused {
                    reason: "waiting for user input".to_string(),
                })
            }
        }
    }
}

fn build_service(dir: &Path) -> Result<RunService, Box<dyn Error>> {
    let db = dir.join("durable.db");
    let journal: Arc<dyn RunJournal> = Arc::new(SqliteRunJournal::new(&db)?);
    let scheduler: Arc<dyn RunScheduler> = Arc::new(SqliteRunScheduler::new(&db)?);
    let runner = Arc::new(WaitingRunner {
        journal: Arc::clone(&journal),
    });
    let reports = Arc::new(FileEvidenceReportStore::new(dir.join("reports"))?);
    Ok(RunService::try_new(journal, scheduler, runner)?.with_evidence_store(reports))
}

async fn child_a(dir: &Path) -> Result<(), Box<dyn Error>> {
    let service = build_service(dir)?;
    service
        .submit_with_id(RUN_ID.to_string(), "inspect project vA".to_string())
        .await?;
    service.process_one().await?;
    let progress = service.progress(RUN_ID).await?.expect("progress");
    assert!(progress.open_question.is_some());
    println!(
        "[process A] submitted {} and exited while waiting for input (phase={:?})",
        RUN_ID, progress.phase
    );
    Ok(())
}

async fn child_b(dir: &Path) -> Result<(), Box<dyn Error>> {
    let service = build_service(dir)?;
    let waiting = service.progress(RUN_ID).await?.expect("progress");
    assert_eq!(waiting.phase, TaskPhase::WaitingInput);
    assert_eq!(
        waiting
            .open_question
            .as_ref()
            .map(|q| q.request_id.as_str()),
        Some(QUESTION_ID)
    );

    // Answer twice with the same request_id: stored/idempotent exactly once.
    let first = service
        .submit_input(RUN_ID, Some(QUESTION_ID), "scope B")
        .await?;
    let second = service
        .submit_input(RUN_ID, Some(QUESTION_ID), "scope B")
        .await?;
    assert_eq!(first.seq, second.seq);

    service.resume(RUN_ID).await?;
    service.process_one().await?;
    let progress = service.progress(RUN_ID).await?.expect("progress");
    let output = progress.output.clone().unwrap_or_default();
    assert_eq!(progress.phase, TaskPhase::Succeeded);
    assert!(output.contains("scope B"));

    let events = service.events(RUN_ID).await?;
    let provided = events
        .iter()
        .filter(|event| {
            matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
        })
        .count();
    assert_eq!(provided, 1, "input must be applied exactly once");

    let report = EvidenceReport::assemble(
        RUN_ID,
        "vA",
        Some("simulated-artifact-digest".to_string()),
        ExecutionState::Confirmed,
        None,
        vec![
            EvidenceCheck::passed("scope-check", "demo-verifier-v1", "vA")
                .with_artifact_digest("simulated-artifact-digest")
                .with_evidence("answer applied once: scope B"),
        ],
    );
    service.save_evidence_report(&report).await?;
    let stored = service
        .evidence_report(RUN_ID)
        .await?
        .expect("evidence report");
    assert_eq!(stored.conclusion, EvidenceConclusion::Verified);
    println!(
        "[process B] took over, answered once, completed {} (output={output:?}, report={:?})",
        RUN_ID, stored.conclusion
    );
    Ok(())
}

fn spawn_child(role: &str, dir: &Path) -> Result<(), Box<dyn Error>> {
    let exe = std::env::current_exe()?;
    let status = std::process::Command::new(exe)
        .args(["--child", role, "--dir"])
        .arg(dir)
        .status()?;
    if !status.success() {
        return Err(format!("child process {role} failed with {status}").into());
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir_arg = args
        .windows(2)
        .find(|pair| pair[0] == "--dir")
        .map(|pair| PathBuf::from(&pair[1]));
    if let Some(index) = args.iter().position(|arg| arg == "--child") {
        let role = args.get(index + 1).ok_or("--child requires a role")?;
        let dir = dir_arg.ok_or("--child requires --dir")?;
        return match role.as_str() {
            "a" => child_a(&dir).await,
            "b" => child_b(&dir).await,
            other => Err(format!("unknown child role '{other}'").into()),
        };
    }

    let temp_dir;
    let dir = match dir_arg {
        Some(parent) => {
            temp_dir = tempfile::Builder::new()
                .prefix("lc-dual-process-")
                .tempdir_in(parent)?;
            temp_dir.path().to_path_buf()
        }
        None => {
            temp_dir = tempfile::tempdir()?;
            temp_dir.path().to_path_buf()
        }
    };
    println!("Shared data directory: {}", dir.display());
    spawn_child("a", &dir)?;
    spawn_child("b", &dir)?;

    let service = build_service(&dir)?;
    let progress = service.progress(RUN_ID).await?.expect("progress");
    let report = service.evidence_report(RUN_ID).await?.expect("report");
    assert_eq!(progress.phase, TaskPhase::Succeeded);
    assert_eq!(report.conclusion, EvidenceConclusion::Verified);
    println!(
        "Verified after both processes exited: phase={:?} output={:?} report={:?}",
        progress.phase, progress.output, report.conclusion
    );
    println!("Dual-process recovery demo complete. Temporary data removed on exit.");
    Ok(())
}
