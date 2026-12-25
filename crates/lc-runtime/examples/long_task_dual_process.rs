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
const EXPECTED_SCOPE: &str = "scope B";

fn fnv_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Deterministic verifier over the actual run output: it must contain the
/// confirmed scope; the artifact digest is derived from the real output.
fn verify_output(output: &str) -> (String, EvidenceCheck) {
    let digest = fnv_hex(output.as_bytes());
    if output.contains(&format!("scope: {EXPECTED_SCOPE}")) {
        (
            digest.clone(),
            EvidenceCheck::passed("scope-check", "demo-verifier-v1", "vA")
                .with_artifact_digest(digest)
                .with_evidence(format!("run output: {output}")),
        )
    } else {
        (
            digest.clone(),
            EvidenceCheck::failed(
                "scope-check",
                "demo-verifier-v1",
                "vA",
                format!("run output does not contain '{EXPECTED_SCOPE}': {output}"),
            )
            .with_artifact_digest(digest),
        )
    }
}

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

    let (digest, check) = verify_output(&output);
    assert_eq!(
        check.status,
        lc_runtime::CheckStatus::Passed,
        "completed output must satisfy the deterministic scope verifier"
    );
    let report = EvidenceReport::assemble(
        RUN_ID,
        "vA",
        Some(digest),
        ExecutionState::Confirmed,
        None,
        vec![check],
    );
    service.save_evidence_report(&report).await?;
    let stored = service
        .evidence_report(RUN_ID)
        .await?
        .expect("evidence report");
    assert_eq!(stored.conclusion, EvidenceConclusion::Verified);
    assert_eq!(
        stored.artifact_digest.as_deref(),
        Some(fnv_hex(output.as_bytes()).as_str()),
        "report digest must be derived from the actual output"
    );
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

fn parse_dir_arg(args: &[String]) -> Result<Option<PathBuf>, Box<dyn Error>> {
    let mut dir = None;
    let mut index = 0usize;
    while index < args.len() {
        if args[index] == "--dir" {
            let value = args
                .get(index + 1)
                .filter(|value| !value.starts_with("--"))
                .ok_or("--dir requires a directory path")?;
            dir = Some(PathBuf::from(value));
            index += 2;
        } else {
            index += 1;
        }
    }
    Ok(dir)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir_arg = parse_dir_arg(&args)?;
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
    let output = progress.output.clone().unwrap_or_default();
    let (expected_digest, expected_check) = verify_output(&output);
    assert_eq!(report.conclusion, EvidenceConclusion::Verified);
    assert_eq!(
        report.artifact_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert_eq!(report.checks, vec![expected_check]);
    println!(
        "Verified after both processes exited: phase={:?} output={:?} report={:?} digest={}",
        progress.phase, progress.output, report.conclusion, expected_digest
    );
    println!("Dual-process recovery demo complete. Temporary data removed on exit.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_output_cannot_be_verified() {
        let (_, check) = verify_output("completed: inspect project vA (scope: wrong)");
        assert_eq!(check.status, lc_runtime::CheckStatus::Failed);
        let report = EvidenceReport::assemble(
            RUN_ID,
            "vA",
            Some(fnv_hex(b"completed: inspect project vA (scope: wrong)")),
            ExecutionState::Confirmed,
            None,
            vec![check],
        );
        assert_ne!(report.conclusion, EvidenceConclusion::Verified);
        let (_, good) = verify_output("completed: inspect project vA (scope: scope B)");
        assert_eq!(good.status, lc_runtime::CheckStatus::Passed);
    }

    #[test]
    fn missing_dir_value_is_an_error() {
        let args = vec!["example".to_string(), "--dir".to_string()];
        assert!(parse_dir_arg(&args).is_err());
    }
}
