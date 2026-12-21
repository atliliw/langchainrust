//! Offline end-to-end demo of the 0.36.0 evaluation / feedback / experience loop.
//!
//! Run it with:
//!
//! ```text
//! cargo run -p langchainrust --example experience_loop \
//!   --features "durable-eval,feedback,experience,experiment,regression,branch"
//! ```
//!
//! Everything is scripted: no model, no network, no real side effect. The demo
//! walks one task through every stage and prints what each stage produced, so
//! the behaviour can be inspected rather than trusted.
//!
//! The story: an agent builds a "checkout" project, a human says it must stay on
//! Rust 1.85, that correction becomes validated experience, the experience is
//! compared against no-experience and a deliberately wrong experience, the run
//! is frozen into a regression case, a checkpoint is branched, and finally the
//! experience is revoked.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use langchainrust::agents::{
    AgentError, AgentFinish, AgentOutput, AgentRunState, AgentStep, BaseAgent,
    MemoryRunCheckpointer, RunCheckpointer,
};
use langchainrust::core::runnables::RunnableConfig;
use langchainrust::{
    annotate_run, execute_checkpoint_branch, export_experience_jsonl, import_experience_jsonl,
    AgentExecutor, BaseTool, EnvironmentSnapshotRef, EvidenceRef, ExperienceDraft, ExperienceScope,
    ExperienceStore, ExperienceUsage, ExperimentAgent, ExperimentAgentFactory, ExperimentCase,
    ExperimentGroup, ExperimentOutput, ExperimentPlan, ExperimentRunner, ExperimentSplit,
    FeedbackError, FeedbackKind, FeedbackRecord, FeedbackService, FeedbackTarget,
    FileRegressionCaseStore, LocalWorkspaceAdapter, MemoryExperienceStore, MemoryFeedbackStore,
    MemoryRunJournal, RegressionAgent, RegressionAgentFactory, RegressionAssertion, RegressionCase,
    RegressionCaseStore, RegressionOutcome, RegressionRunner, RunEventKind, RunHandle, RunJournal,
    SourceRef, StandardRegressionVerifier, ToolError, ToolExpectation,
};

const RUN_ID: &str = "run-42";
const PROJECT: &str = "checkout";

fn section(step: &str, title: &str) {
    println!("\n{step} {title}");
    println!("{}", "-".repeat(72));
}

// ---------------------------------------------------------------------------
// Scripted fixtures used by the demo.
// ---------------------------------------------------------------------------

async fn demo_journal() -> Arc<dyn RunJournal> {
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), RUN_ID);
    for event in [
        RunEventKind::RunStarted {
            input: "build the checkout service".to_string(),
            agent: None,
            fork_of: None,
        },
        RunEventKind::ToolStarted {
            tool_call_id: Some("call-1".to_string()),
            tool: "cargo".to_string(),
            input: r#"{"args":["build"]}"#.to_string(),
        },
        RunEventKind::ToolFinished {
            tool_call_id: Some("call-1".to_string()),
            tool: "cargo".to_string(),
            outcome: langchainrust::ToolOutcome::Ok,
            observation: Some("finished in 1.2s".to_string()),
            error: None,
        },
        RunEventKind::ApprovalDecided {
            tool_call_id: Some("call-1".to_string()),
            approved: true,
            decision: Some(langchainrust::ApprovalDecision::Allow),
        },
        RunEventKind::RunFinished {
            output: "done".to_string(),
            tool_calls: 1,
            tokens: Some(120),
        },
    ] {
        handle.append(event).await.unwrap();
    }
    journal
}

struct ScriptedExperiment;
#[async_trait]
impl ExperimentAgent for ScriptedExperiment {
    async fn run(
        &self,
        input: &str,
        experiences: &[langchainrust::ExperienceRecord],
    ) -> Result<ExperimentOutput, String> {
        let has_msrv_experience = experiences
            .iter()
            .any(|record| record.content.contains("1.85"));
        let has_wrong_experience = experiences
            .iter()
            .any(|record| record.content.contains("Rust 2.0"));
        // The wrong fixture actively changes behaviour, so a case whose baseline
        // passes can visibly regress (negative transfer).
        let answer = if has_msrv_experience {
            format!("{input}:1.85")
        } else if has_wrong_experience {
            format!("{input}:2.0")
        } else if input == "already-good" {
            format!("{input}:1.85")
        } else {
            input.to_string()
        };
        Ok(ExperimentOutput {
            answer,
            tool_calls: 0,
            tokens: Some(3),
            cost_usd: None,
            workspace: None,
        })
    }
}

struct ScriptedExperimentFactory;
impl ExperimentAgentFactory for ScriptedExperimentFactory {
    fn create(
        &self,
        _group: ExperimentGroup,
        _case_id: &str,
    ) -> Result<Arc<dyn ExperimentAgent>, String> {
        Ok(Arc::new(ScriptedExperiment))
    }
}

struct RegressionImpl;
#[async_trait]
impl RegressionAgent for RegressionImpl {
    async fn run(&self, input: &str, workspace: &Path) -> Result<String, String> {
        if !workspace.join("Cargo.toml").is_file() {
            return Err("restored workspace is missing Cargo.toml".to_string());
        }
        Ok(format!("{input}:1.85"))
    }
}

struct RegressionFactory;
impl RegressionAgentFactory for RegressionFactory {
    fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
        Ok(Arc::new(RegressionImpl))
    }
}

/// Finishes immediately; used by the branch executor.
struct FinishAgent;
#[async_trait]
impl BaseAgent for FinishAgent {
    async fn plan(
        &self,
        _steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
    }
}

/// Stops at the checkpoint boundary; the error is expected and only used to
/// publish the workspace boundary record before capture.
struct CheckpointBoundary;
#[async_trait]
impl BaseAgent for CheckpointBoundary {
    async fn plan(
        &self,
        _steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Err(AgentError::Other(
            "stop at the checkpoint boundary".to_string(),
        ))
    }
}

/// Declares that it can be rebound to a restored branch workspace.
struct IsolatedTool;
#[async_trait]
impl BaseTool for IsolatedTool {
    fn name(&self) -> &str {
        "isolated"
    }
    fn description(&self) -> &str {
        "branch-isolated fixture"
    }
    fn supports_branch_isolation(&self) -> bool {
        true
    }
    fn branch_instance(&self, _workspace: &Path) -> Result<Arc<dyn BaseTool>, ToolError> {
        Ok(Arc::new(Self))
    }
    async fn run(&self, _input: String) -> Result<String, ToolError> {
        Ok(String::new())
    }
}

fn source_state() -> AgentRunState {
    AgentRunState {
        run_id: Some(RUN_ID.to_string()),
        parent_run_id: None,
        source_checkpoint_id: None,
        inputs: HashMap::from([(
            "input".to_string(),
            "build the checkout service".to_string(),
        )]),
        steps: Vec::new(),
        iteration: 1,
        tool_calls: 0,
        tokens: None,
        completed: false,
        pending_actions: Vec::new(),
        applied_tool_calls: Vec::new(),
        task_constraints: Vec::new(),
    }
}

fn checkout_scope() -> ExperienceScope {
    ExperienceScope {
        project: Some(PROJECT.to_string()),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// The demo.
// ---------------------------------------------------------------------------

async fn run_demo() -> Result<(), Box<dyn Error>> {
    println!("langchainrust 0.36.0 — offline experience loop");
    println!("no model, no network, no real side effect");

    let journal = demo_journal().await;

    // 1. Durable run -> evaluation projection -------------------------------
    section("[1]", "Durable run -> evaluation projection");
    let annotated = annotate_run(Arc::clone(&journal), RUN_ID).await?;
    println!("  run id          : {RUN_ID}");
    println!("  status          : {:?}", annotated.status);
    println!(
        "  tool calls      : {} (status {:?})",
        annotated.tool_calls.len(),
        annotated.tool_calls[0].status
    );
    println!(
        "  completeness    : complete={} issues={}",
        annotated.completeness.complete,
        annotated.completeness.issues.len()
    );
    let trajectory = annotated.project_strict(
        vec![ToolExpectation::new("cargo").with_argument("args", serde_json::json!(["build"]))],
        None,
    )?;
    println!(
        "  strict projection: {} step(s), final answer {:?}",
        trajectory.steps.len(),
        trajectory.final_answer
    );
    println!("  (read-only: no model or tool was called)");

    // 2. Approval decisions -> feedback -------------------------------------
    section(
        "[2]",
        "Feedback: approvals, validation, dangling references",
    );
    let feedback = FeedbackService::new(Arc::new(MemoryFeedbackStore::new()))
        .with_journal(Arc::clone(&journal));
    let imported = feedback
        .import_approvals(Arc::clone(&journal), RUN_ID)
        .await?;
    let records = feedback.for_run(RUN_ID).await?;
    println!("  imported approvals : {} decision(s)", imported.len());
    for record in &records {
        println!(
            "  feedback           : {} kind={:?} source={}",
            record.feedback_id, record.kind, record.source
        );
    }
    println!(
        "  dangling?          : {:?}",
        feedback.is_dangling(&records[0]).await?
    );

    // A reference to an event that was never recorded is refused, not guessed.
    let rejected = feedback
        .record(FeedbackRecord::new(
            "bad-event",
            FeedbackTarget::Event {
                run_id: RUN_ID.to_string(),
                seq: 99,
            },
            FeedbackKind::Comment,
            serde_json::json!({"text": "there is no event 99"}),
            "demo-user",
        ))
        .await;
    match rejected {
        Err(FeedbackError::UnknownEvent { seq, .. }) => {
            println!("  event validation   : seq {seq} rejected (UnknownEvent)");
        }
        other => return Err(format!("expected UnknownEvent, got {other:?}").into()),
    }

    // 3. Candidate -> validated -> active experience ------------------------
    section("[3]", "Controlled experience lifecycle");
    let experiences = MemoryExperienceStore::new();
    let candidate = experiences
        .create_candidate(ExperienceDraft {
            content: "This project must build on Rust 1.85".to_string(),
            scope: checkout_scope(),
            sources: vec![SourceRef::Feedback {
                feedback_id: records[0].feedback_id.clone(),
            }],
        })
        .await?;
    println!(
        "  candidate          : {} v{} {:?}",
        candidate.id, candidate.version, candidate.state
    );
    println!(
        "  active before proof: {}",
        experiences.query_active(&checkout_scope(), 10).await?.len()
    );
    experiences
        .attach_evidence(
            &candidate.id,
            candidate.version,
            EvidenceRef {
                reference: "ci:msrv".to_string(),
                note: Some("1.85 build passed".to_string()),
            },
            candidate.revision,
        )
        .await?;
    let validated = experiences
        .validate(&candidate.id, candidate.version, candidate.revision + 1)
        .await?;
    println!("  after evidence     : {:?}", validated.state);
    let active = experiences
        .activate(&candidate.id, validated.version, validated.revision)
        .await?;
    println!("  after activation   : {:?}", active.state);
    println!(
        "  active for {PROJECT:<10}: {}",
        experiences.query_active(&checkout_scope(), 10).await?.len()
    );
    let other_scope = ExperienceScope {
        project: Some("other-project".to_string()),
        ..Default::default()
    };
    println!(
        "  active for other   : {} (scope is exact)",
        experiences.query_active(&other_scope, 10).await?.len()
    );
    experiences
        .record_usage(ExperienceUsage::for_run(
            active.id.clone(),
            active.version,
            RUN_ID,
        ))
        .await?;
    println!(
        "  usage for {:<6}: {} run(s)",
        RUN_ID,
        experiences.usages(&active.id, active.version).await?.len()
    );
    let jsonl = export_experience_jsonl(&experiences).await?;
    let imported = import_experience_jsonl(&experiences, &jsonl).await?;
    println!(
        "  export/import      : inserted={} existing={} conflicts={}",
        imported.inserted, imported.existing, imported.conflicts
    );

    // 4. Three-group experiment --------------------------------------------
    section("[4]", "Offline experiment: none / validated / incorrect");
    let mut incorrect = active.clone();
    incorrect.content = "Move the project to Rust 2.0".to_string();
    let runner = ExperimentRunner::new(ExperimentPlan {
        validated: vec![active.clone()],
        incorrect: vec![incorrect],
    })
    .map_err(std::io::Error::other)?;
    let cases = vec![
        ExperimentCase {
            case_id: "msrv-case".to_string(),
            family: "msrv".to_string(),
            split: ExperimentSplit::Test,
            input: "build".to_string(),
            assertion: Arc::new(|answer: &str| answer.ends_with(":1.85")),
        },
        ExperimentCase {
            case_id: "known-good".to_string(),
            family: "msrv".to_string(),
            split: ExperimentSplit::Test,
            input: "already-good".to_string(),
            assertion: Arc::new(|answer: &str| answer.ends_with(":1.85")),
        },
    ];
    let report = runner.run(&cases, &ScriptedExperimentFactory).await;
    println!(
        "  passed             : none={}/{} validated={}/{} incorrect={}/{}",
        report.passed[0],
        report.total,
        report.passed[1],
        report.total,
        report.passed[2],
        report.total
    );
    println!(
        "  improved={} regressed={} negative_transfer={}",
        report.improved, report.regressed, report.negative_transfers
    );
    for comparison in &report.comparisons {
        println!(
            "  case {:<11}: none={} validated={} incorrect={} negative_transfer={}",
            comparison.case_id,
            comparison.no_experience,
            comparison.validated,
            comparison.incorrect,
            comparison.negative_transfer
        );
    }
    for caveat in report.caveats() {
        println!("  caveat             : {caveat}");
    }
    println!("\n{}", report.to_markdown());

    // 5. Regression case ----------------------------------------------------
    section("[5]", "From-run regression case (file store, reopened)");
    let temp = tempfile::tempdir()?;
    let adapter = LocalWorkspaceAdapter::new(temp.path().join("managed"))?;
    let work = temp.path().join("managed/work");
    std::fs::create_dir_all(&work)?;
    std::fs::write(work.join("Cargo.toml"), "rust-version = \"1.85\"\n")?;

    let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());
    checkpointer.save("source", &source_state()).await?;
    let boundary_executor = AgentExecutor::new(Arc::new(CheckpointBoundary), Vec::new())
        .with_run_checkpointer(Arc::clone(&checkpointer), "source")
        .with_workspace_directory(&work)?;
    if boundary_executor
        .invoke("checkpoint".to_string())
        .await
        .is_ok()
    {
        return Err("the boundary executor was expected to stop".into());
    }
    let snapshot = boundary_executor
        .capture_environment_snapshot(&adapter, 3, "policy-v1", &work)
        .await?;

    let case = RegressionCase::from_run(
        Arc::clone(&journal),
        RUN_ID,
        "msrv-case",
        vec![
            RegressionAssertion::Contains {
                text: "1.85".to_string(),
            },
            RegressionAssertion::FileContains {
                path: "Cargo.toml".to_string(),
                text: "1.85".to_string(),
            },
        ],
        Some(EnvironmentSnapshotRef {
            id: snapshot.id.clone(),
            description: "Rust 1.85 workspace".to_string(),
            artifacts: Vec::new(),
        }),
        vec![records[0].feedback_id.clone()],
    )
    .await?;
    println!("  readiness          : ready={}", case.readiness().ready);

    let cases_dir = temp.path().join("cases");
    let store = FileRegressionCaseStore::new(&cases_dir)?;
    store.put(case.clone()).await?;
    drop(store);
    // A fresh process (here: a reopened store) reads the saved case and snapshot.
    let reopened = FileRegressionCaseStore::new(&cases_dir)?;
    let loaded = reopened
        .get("msrv-case")
        .await?
        .ok_or("case was not persisted")?;
    println!(
        "  persisted case     : {} ({})",
        loaded.case_id, loaded.source_run_id
    );
    match RegressionRunner::run(
        &loaded,
        &RegressionFactory,
        &adapter,
        temp.path(),
        &StandardRegressionVerifier,
    )
    .await
    {
        RegressionOutcome::Passed { output } => {
            println!("  rerun              : passed, output={output:?}");
            print!("{}", RegressionOutcome::Passed { output }.report());
        }
        other => return Err(format!("expected Passed, got {other:?}").into()),
    }
    println!("  (the recorded answer is diagnostic only, never the expectation)");

    // 6. Checkpoint branch --------------------------------------------------
    section("[6]", "Checkpoint branch into an isolated workspace");
    let branch_checkpointer = Arc::new(MemoryRunCheckpointer::new());
    branch_checkpointer.save("source", &source_state()).await?;
    let branch_executor = AgentExecutor::new(Arc::new(FinishAgent), vec![Arc::new(IsolatedTool)]);
    let answer = execute_checkpoint_branch(
        branch_executor,
        branch_checkpointer,
        "source",
        "branch",
        "run-42-branch",
        &adapter,
        &snapshot,
        &temp.path().join("managed/branch"),
    )
    .await?;
    println!("  branch run         : run-42-branch");
    println!("  branch answer      : {answer:?}");
    println!(
        "  source unchanged   : {}",
        std::fs::read_to_string(work.join("Cargo.toml"))?.contains("1.85")
    );
    println!(
        "  branch restored    : {}",
        std::fs::read_to_string(temp.path().join("managed/branch/Cargo.toml"))?.contains("1.85")
    );

    // 7. Revoke the experience ---------------------------------------------
    section("[7]", "Revoke the experience");
    let revoked = experiences
        .revoke(
            &active.id,
            active.version,
            "the project moved to Rust 1.90",
            active.revision,
        )
        .await?;
    println!("  state              : {:?}", revoked.state);
    println!(
        "  active after revoke: {}",
        experiences.query_active(&checkout_scope(), 10).await?.len()
    );

    // Summary ---------------------------------------------------------------
    section("[✓]", "Summary");
    println!("  run -> evaluation projection      : ok");
    println!("  feedback (approval + validation)  : ok");
    println!("  experience lifecycle + scope      : ok");
    println!(
        "  experiment (2 cases)              : none={} validated={} incorrect={}",
        report.passed[0], report.passed[1], report.passed[2]
    );
    println!("  regression case (reopened)        : passed");
    println!("  checkpoint branch                 : run-42-branch");
    println!("  revoke hides the experience       : 0 active");
    println!("\nAll work stayed local; nothing was sent anywhere.");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    run_demo().await
}
