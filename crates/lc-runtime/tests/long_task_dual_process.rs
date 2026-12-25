//! Real two-process recovery acceptance test (0.37.0 F06).
//!
//! Process A submits a task, reaches a waiting-input state and exits.
//! Process B (a separate OS process) opens the same SQLite journal/scheduler,
//! submits the answer exactly once, resumes the task, completes it and writes a
//! verified evidence report. No model/provider key is used.
//!
//! Run: `cargo test -p lc-runtime --test long_task_dual_process -- --nocapture`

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
const ROLE_ENV: &str = "LC_DUAL_PROCESS_ROLE";
const DIR_ENV: &str = "LC_DUAL_PROCESS_DIR";
const EXPECTED_SCOPE: &str = "scope B";

fn fnv_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Deterministic verifier over the actual run output (same contract as the
/// example): digest from real output, pass only when the confirmed scope is
/// present.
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

/// Deterministic runner: on the first attempt it asks for input and pauses; on
/// the resumed attempt it reads the persisted answer and completes the run.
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

fn build_service(dir: &Path) -> Result<RunService, Box<dyn std::error::Error>> {
    let db = dir.join("durable.db");
    let journal: Arc<dyn RunJournal> = Arc::new(SqliteRunJournal::new(&db)?);
    let scheduler: Arc<dyn RunScheduler> = Arc::new(SqliteRunScheduler::new(&db)?);
    let runner = Arc::new(WaitingRunner {
        journal: Arc::clone(&journal),
    });
    let reports = Arc::new(FileEvidenceReportStore::new(dir.join("reports"))?);
    Ok(RunService::try_new(journal, scheduler, runner)?.with_evidence_store(reports))
}

async fn process_a(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let service = build_service(dir)?;
    service
        .submit_with_id(RUN_ID.to_string(), "inspect project vA".to_string())
        .await?;
    service.process_one().await?;
    let progress = service.progress(RUN_ID).await?.expect("progress after A");
    assert!(
        progress.open_question.is_some(),
        "run must be waiting for input before process A exits, got phase {:?}",
        progress.phase
    );
    println!(
        "[child A] waiting for input: phase={:?} question={:?}",
        progress.phase,
        progress.open_question.as_ref().map(|q| &q.question)
    );
    // Do not write a report: B owns completion and verification.
    Ok(())
}

async fn process_b(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let service = build_service(dir)?;
    let waiting = service.progress(RUN_ID).await?.expect("progress in B");
    assert_eq!(waiting.phase, TaskPhase::WaitingInput);
    let question = waiting.open_question.expect("open question in B");
    assert_eq!(question.request_id, QUESTION_ID);

    // Submitting the same answer twice must persist/apply it exactly once.
    let first = service
        .submit_input(RUN_ID, Some(QUESTION_ID), "scope B")
        .await?;
    let second = service
        .submit_input(RUN_ID, Some(QUESTION_ID), "scope B")
        .await?;
    assert_eq!(
        first.seq, second.seq,
        "duplicate submit_input must be idempotent"
    );

    service.resume(RUN_ID).await?;
    service.process_one().await?;

    let progress = service.progress(RUN_ID).await?.expect("progress after B");
    let output = progress.output.clone().unwrap_or_default();
    assert_eq!(progress.phase, TaskPhase::Succeeded);
    assert!(
        output.contains(&format!("scope: {EXPECTED_SCOPE}")),
        "unexpected completed output: {output}"
    );

    let events = service.events(RUN_ID).await?;
    let input_events = events
        .iter()
        .filter(|event| {
            matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
        })
        .count();
    assert_eq!(input_events, 1, "input must be recorded exactly once");
    assert!(
        events.iter().any(|event| matches!(
            &event.event,
            RunEventKind::RunFinished { output, .. } if output.contains("scope B")
        )),
        "journal must contain the final output"
    );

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
        .expect("stored evidence report");
    assert_eq!(stored.conclusion, EvidenceConclusion::Verified);
    assert_eq!(
        stored.artifact_digest.as_deref(),
        Some(fnv_hex(output.as_bytes()).as_str()),
        "report digest must be derived from the actual output"
    );
    println!(
        "[child B] completed: output={output:?} report={:?}",
        stored.conclusion
    );
    Ok(())
}

fn run_child(role: &str, dir: &Path) {
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args(["--exact", "dual_process_child_entry", "--nocapture"])
        .env(ROLE_ENV, role)
        .env(DIR_ENV, dir)
        .output()
        .expect("spawn child process");
    assert!(
        output.status.success(),
        "child process {role} failed (status {:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    println!("{}", String::from_utf8_lossy(&output.stdout));
}

/// Test-harness entry used only when spawned with ROLE_ENV set; a normal test
/// run sees no env var and returns immediately.
#[test]
fn dual_process_child_entry() {
    let Ok(role) = std::env::var(ROLE_ENV) else {
        return;
    };
    let dir = PathBuf::from(std::env::var(DIR_ENV).expect("child dir env"));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(async {
        let result = match role.as_str() {
            "a" => process_a(&dir).await,
            "b" => process_b(&dir).await,
            other => Err(format!("unknown child role '{other}'").into()),
        };
        if let Err(error) = result {
            eprintln!("[child {role}] failed: {error}");
            std::process::exit(2);
        }
    });
}

#[test]
fn dual_process_recovery_across_real_processes() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Process A: submit, wait for input, exit.
    run_child("a", dir.path());
    assert!(dir.path().join("durable.db").exists());

    // Process B: takeover, answer once, complete, verify evidence.
    run_child("b", dir.path());

    // Parent verification against the same persistent stores.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(async {
        let service = build_service(dir.path()).expect("parent service");
        let progress = service
            .progress(RUN_ID)
            .await
            .expect("progress")
            .expect("persisted progress");
        assert_eq!(progress.phase, TaskPhase::Succeeded);
        let output = progress.output.clone().unwrap_or_default();
        assert!(output.contains(&format!("scope: {EXPECTED_SCOPE}")));
        let report = service
            .evidence_report(RUN_ID)
            .await
            .expect("report read")
            .expect("persisted report");
        let (expected_digest, expected_check) = verify_output(&output);
        assert_eq!(report.conclusion, EvidenceConclusion::Verified);
        assert_eq!(
            report.artifact_digest.as_deref(),
            Some(expected_digest.as_str())
        );
        assert_eq!(report.checks, vec![expected_check]);
        let events = service.events(RUN_ID).await.expect("events");
        let provided = events
            .iter()
            .filter(|event| {
                matches!(&event.event, RunEventKind::Custom { name, .. } if name == "task_input_provided")
            })
            .count();
        assert_eq!(provided, 1);
    });
}

#[test]
fn forged_or_wrong_output_cannot_be_verified() {
    let (_, wrong) = verify_output("completed: inspect project vA (scope: tampered)");
    assert_eq!(wrong.status, lc_runtime::CheckStatus::Failed);
    let wrong_report = EvidenceReport::assemble(
        RUN_ID,
        "vA",
        Some(fnv_hex(b"completed: inspect project vA (scope: tampered)")),
        ExecutionState::Confirmed,
        None,
        vec![wrong],
    );
    assert_ne!(wrong_report.conclusion, EvidenceConclusion::Verified);
    let (_, good) = verify_output("completed: inspect project vA (scope: scope B)");
    assert_eq!(good.status, lc_runtime::CheckStatus::Passed);
}
