//! Keyless long-task walkthrough (0.37.0 F06).
//!
//! This example needs no provider key or network access. It uses a
//! deterministic mock agent and local file stores to demonstrate:
//!
//! 1. submitting a task and reading progress;
//! 2. answering a pending input question;
//! 3. pausing, resuming and cancelling;
//! 4. writing/reading a business evidence report (simulated check);
//! 5. building a handoff and continuing in a restarted service instance;
//! 6. reopening the same data directory after the process/store is dropped.
//!
//! Step 6 here is an in-process reopen of the file stores. The full
//! cross-process acceptance (process A submits and exits while waiting for
//! input; process B takes over the same SQLite-backed task, answers once,
//! completes it and verifies evidence) is covered by
//! `cargo test -p lc-runtime --test long_task_dual_process`.
//!
//! Run:
//! ```bash
//! cargo run -p lc-runtime --example long_running_task
//! cargo run -p lc-runtime --example long_running_task -- --dir D:\some\existing\dir
//! ```
//!
//! Data locations (under the printed demo directory):
//! - `journal/`   — durable run events (one JSON file per run)
//! - `reports/`   — evidence reports (one JSON file per run)
//! - `handoffs/`  — immutable versioned handoff snapshots
//!
//! The example creates a unique temporary directory and removes it on exit.
//! With `--dir`, the temporary directory is created inside the given existing
//! directory and also removed on exit.
//!
//! Real-model note: replace the mock agent/runner with a provider-backed
//! `AgentExecutor` (for example `LLMClient::from_env()` + your model factory).
//! Configure budget limits explicitly; the provider's billing basis must be
//! checked separately. Metrics from this mock walkthrough are simulated and
//! must not be compared with real-model runs.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use lc_agents::durable::{FileRunJournal, InProcessScheduler, RunHandle, RunJournal, RunScheduler};
use lc_agents::{
    AgentAction, AgentError, AgentExecutor, AgentFinish, AgentOutput, AgentStep, BaseAgent,
    ToolInput,
};
use lc_core::runnables::RunnableConfig;
use lc_core::tools::{BaseTool, ToolError};
use lc_runtime::{
    AgentExecutorFactory, AgentExecutorRunner, ApprovalContext, ApprovalError, ApprovalSnapshot,
    ApprovalState, ApprovalVerdict, CheckStatus, DynamicApprovals, EvidenceCheck,
    EvidenceConclusion, EvidenceReport, ExecutionState, FileEvidenceReportStore, FileHandoffStore,
    HandoffStore, MemoryApprovalStore, RunService,
};

struct DemoAgent;

#[async_trait]
impl BaseAgent for DemoAgent {
    async fn plan(
        &self,
        steps: &[AgentStep],
        inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if steps.is_empty() {
            Ok(AgentOutput::Action(AgentAction {
                tool: "echo".to_string(),
                tool_input: ToolInput::String {
                    value: inputs
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| "demo task".to_string()),
                },
                log: String::new(),
                tool_call_id: Some("call-1".to_string()),
                server_executed: false,
            }))
        } else {
            let input = inputs.get("input").cloned().unwrap_or_default();
            Ok(AgentOutput::Finish(AgentFinish::new(
                format!("completed: {input}"),
                String::new(),
            )))
        }
    }
}

struct EchoTool;

#[async_trait]
impl BaseTool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn description(&self) -> &str {
        "Echoes the input without side effects"
    }
    async fn run(&self, input: String) -> Result<String, ToolError> {
        Ok(format!("echo: {input}"))
    }
}

fn build_service(data_dir: &Path) -> Result<RunService, Box<dyn Error>> {
    let journal: Arc<dyn RunJournal> = Arc::new(FileRunJournal::new(data_dir.join("journal"))?);
    let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
    let factory_journal = Arc::clone(&journal);
    let factory: AgentExecutorFactory = Arc::new(move |run_id: &str| {
        Ok(Arc::new(
            AgentExecutor::new(Arc::new(DemoAgent), vec![Arc::new(EchoTool)])
                .with_durable_journal(Arc::clone(&factory_journal))
                .with_durable_run_id(run_id),
        ))
    });
    let runner = Arc::new(AgentExecutorRunner::new(Arc::clone(&journal), factory));
    let reports = Arc::new(FileEvidenceReportStore::new(data_dir.join("reports"))?);
    Ok(RunService::try_new(journal, scheduler, runner)?.with_evidence_store(reports))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let dir = match args.next() {
        None => tempfile::tempdir()?,
        Some(flag) if flag == "--dir" => {
            let parent = args.next().ok_or("--dir requires an existing directory")?;
            if args.next().is_some() {
                return Err("usage: long_running_task [--dir EXISTING_DIRECTORY]".into());
            }
            tempfile::Builder::new()
                .prefix("lc-long-task-")
                .tempdir_in(parent)?
        }
        Some(_) => return Err("usage: long_running_task [--dir EXISTING_DIRECTORY]".into()),
    };
    println!("Demo data directory: {}", dir.path().display());

    // 1. Normal completion + progress.
    let service = build_service(dir.path())?;
    let run_a = "demo-normal-run".to_string();
    service
        .submit_with_id(run_a.clone(), "inspect project vA".to_string())
        .await?;
    service.process_one().await?;
    let progress = service.progress(&run_a).await?.expect("progress");
    println!(
        "1. normal completion: phase={:?} steps={} output={:?}",
        progress.phase,
        progress.completed_steps.len(),
        progress.output
    );

    // 2. Pending input question and answer.
    let run_input = "demo-input-run".to_string();
    service
        .submit_with_id(run_input.clone(), "check project scope".to_string())
        .await?;
    RunHandle::new(service.journal(), &run_input)
        .append_custom(
            "task_input_required",
            serde_json::json!({"request_id": "q-1", "question": "Which scope should be checked?"}),
        )
        .await?;
    let waiting = service.progress(&run_input).await?.expect("progress");
    println!(
        "2. waiting for input: phase={:?} question={:?}",
        waiting.phase,
        waiting.open_question.as_ref().map(|q| &q.question)
    );
    service
        .submit_input(&run_input, Some("q-1"), "scope B")
        .await?;
    let answered = service.progress(&run_input).await?.expect("progress");
    println!("   after answer: phase={:?}", answered.phase);
    service.process_one().await?;

    // 3. Pause / resume and cancel.
    let run_pause = "demo-pause-run".to_string();
    service
        .submit_with_id(run_pause.clone(), "pausable task".to_string())
        .await?;
    service.pause(&run_pause).await?;
    println!(
        "3. paused queued run: phase={:?}",
        service.progress(&run_pause).await?.expect("progress").phase
    );
    service.resume(&run_pause).await?;
    service.process_one().await?;
    let run_cancel = "demo-cancel-run".to_string();
    service
        .submit_with_id(run_cancel.clone(), "cancelled task".to_string())
        .await?;
    service.cancel(&run_cancel).await?;
    println!(
        "   cancelled run: phase={:?}",
        service
            .progress(&run_cancel)
            .await?
            .expect("progress")
            .phase
    );

    // 4. Evidence report (simulated deterministic check).
    let report = EvidenceReport::assemble(
        &run_a,
        "vA",
        Some("simulated-artifact-digest".to_string()),
        ExecutionState::Confirmed,
        None,
        vec![
            EvidenceCheck::passed("scope-check", "demo-verifier-v1", "vA")
                .with_artifact_digest("simulated-artifact-digest")
                .with_evidence("simulated: scope B inspected"),
        ],
    );
    service.save_evidence_report(&report).await?;
    let stored = service
        .evidence_report(&run_a)
        .await?
        .expect("saved report");
    println!(
        "4. evidence report: conclusion={:?} checks={} status={:?}",
        stored.conclusion,
        stored.checks.len(),
        stored.checks[0].status
    );
    assert_eq!(stored.conclusion, EvidenceConclusion::Verified);
    assert_eq!(stored.checks[0].status, CheckStatus::Passed);

    // 4b. Target changed from vA to vB: the old report and old approval for
    // vA must not be used for vB. A fresh check and a fresh approval are needed.
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0);
    let stale_report = EvidenceReport::assemble(
        &run_a,
        "vB",
        Some("simulated-artifact-digest".to_string()),
        ExecutionState::Confirmed,
        None,
        vec![
            EvidenceCheck::passed("scope-check", "demo-verifier-v1", "vA")
                .with_artifact_digest("simulated-artifact-digest"),
        ],
    );
    println!(
        "4b. target changed vA->vB: old report for vB => {:?} (must not be Verified)",
        stale_report.conclusion
    );
    assert_eq!(stale_report.conclusion, EvidenceConclusion::Unverifiable);

    let approvals = DynamicApprovals::new(Arc::new(MemoryApprovalStore::new()));
    let make_approval =
        |approval_id: &str, resource_version: &str, operation_id: &str| ApprovalSnapshot {
            approval_id: approval_id.to_string(),
            tenant: "tenant-demo".to_string(),
            subject: "alice".to_string(),
            run_id: Some(run_a.clone()),
            action: "publish_report".to_string(),
            params_hash: "params-hash".to_string(),
            resource_id: "report".to_string(),
            resource_version: resource_version.to_string(),
            policy_version: "policy-p1".to_string(),
            operation_id: operation_id.to_string(),
            expires_at_ms: now_ms + 60_000,
            state: ApprovalState::Pending,
            verdict: None,
            decided_by: None,
            consumed_by_operation_id: None,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
            revision: 0,
        };
    let approval_v1 = approvals
        .request(make_approval("approval-v1", "vA", "publish-op-v1"))
        .await?;
    approvals
        .decide(
            &approval_v1.approval_id,
            ApprovalVerdict::Allow,
            "alice",
            now_ms,
        )
        .await?;
    // The resource is now vB; authorizing the vA approval against vB is refused
    // and the snapshot is invalidated.
    let context_v2 = ApprovalContext {
        tenant: "tenant-demo".to_string(),
        subject: "alice".to_string(),
        action: "publish_report".to_string(),
        params_hash: "params-hash".to_string(),
        resource_id: "report".to_string(),
        resource_version: "vB".to_string(),
        policy_version: "policy-p1".to_string(),
        now_ms: now_ms + 10,
        run_id: Some(run_a.clone()),
    };
    let error = approvals
        .authorize_operation(&approval_v1.approval_id, "publish-op-v1", &context_v2)
        .await
        .expect_err("old approval must not authorize the new version");
    println!("    old approval for vB => {error}");
    assert!(matches!(error, ApprovalError::Invalid(_)));
    // A fresh approval bound to vB succeeds.
    let approval_v2 = approvals
        .request(make_approval("approval-v2", "vB", "publish-op-v2"))
        .await?;
    approvals
        .decide(
            &approval_v2.approval_id,
            ApprovalVerdict::Allow,
            "alice",
            now_ms,
        )
        .await?;
    let mut context_v2_op2 = context_v2.clone();
    context_v2_op2.now_ms = now_ms + 20;
    let consumed = approvals
        .authorize_operation(&approval_v2.approval_id, "publish-op-v2", &context_v2_op2)
        .await?;
    assert_eq!(consumed.state, ApprovalState::Consumed);
    let verified_v2 = EvidenceReport::assemble(
        &run_a,
        "vB",
        Some("simulated-artifact-digest".to_string()),
        ExecutionState::Confirmed,
        None,
        vec![
            EvidenceCheck::passed("scope-check", "demo-verifier-v2", "vB")
                .with_artifact_digest("simulated-artifact-digest"),
        ],
    );
    println!(
        "    re-check for vB => {:?}; new approval => {:?}",
        verified_v2.conclusion, consumed.state
    );
    assert_eq!(verified_v2.conclusion, EvidenceConclusion::Verified);

    // 5. Handoff and continuation in a new run.
    let handoff = service
        .handoff(&run_a, vec!["scope: project vA".to_string()])
        .await?
        .expect("handoff");
    let store = FileHandoffStore::new(dir.path().join("handoffs"))?;
    let stored_handoff = store.save(handoff).await?;
    let run_b = service
        .submit_handoff(
            "continue project inspection".to_string(),
            &stored_handoff,
            4096,
        )
        .await?;
    service.process_one().await?;
    println!(
        "5. handoff v{} used by run {}: phase={:?}",
        stored_handoff.version,
        run_b,
        service.progress(&run_b).await?.expect("progress").phase
    );

    // 6. "Restart": drop the service and reopen the same data directory.
    drop(service);
    let restarted = build_service(dir.path())?;
    let recovered = restarted
        .progress(&run_a)
        .await?
        .expect("persisted progress");
    let persisted_report = restarted
        .evidence_report(&run_a)
        .await?
        .expect("persisted report");
    println!(
        "6. after restart: run {} phase={:?} report={:?} handoff_latest=v{}",
        run_a,
        recovered.phase,
        persisted_report.conclusion,
        store
            .latest(&run_a)
            .await?
            .map_or(0, |record| record.version)
    );
    println!("Demo complete. Temporary data will be removed on exit.");
    Ok(())
}
