//! Real-model end-to-end checks for the 0.36.0 evaluation loop.
//!
//! Unlike `real_model_e2e`, these tests drive a real tool-calling agent
//! (`FunctionCallingAgent` + `AgentExecutor`) and walk the feedback →
//! experience → experiment → regression → branch path with real files.
//!
//! Every test is `#[ignore]`d. Run with an OpenAI-compatible model:
//!
//! ```text
//! LANGCHAINRUST_REAL_MODEL_API_KEY=... \
//! LANGCHAINRUST_REAL_MODEL_BASE_URL=https://api.deepseek.com/v1 \
//! LANGCHAINRUST_REAL_MODEL=deepseek-chat \
//! cargo test -p langchainrust \
//!   --features "durable-eval,feedback,experience,experiment,regression,branch" \
//!   --lib real_model_loop -- --ignored --nocapture
//! ```
//!
//! Qwen models need `/no_think` and a vLLM launched with
//! `--enable-auto-tool-choice --tool-call-parser hermes`; the helper appends
//! `/no_think` when the configured model name contains `qwen`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use crate::agents::{
    AgentAction, AgentError, AgentOutput, AgentStep, MemoryRunCheckpointer, RunCheckpointer,
};
use crate::core::runnables::RunnableConfig;
use crate::{
    annotate_run, branch_from_checkpoint, AgentExecutor, BaseChatModel, BaseLanguageModel,
    BaseTool, EnvironmentSnapshotRef, EvidenceRef, ExperienceDraft, ExperienceScope,
    ExperienceState, ExperienceStore, FeedbackKind, FeedbackRecord, FeedbackService, FeedbackStore,
    FeedbackTarget, FeedbackWrite, FileExperienceStore, FileFeedbackStore, FileRegressionCaseStore,
    FunctionCallingAgent, LocalWorkspaceAdapter, MemoryRunJournal, OpenAIChat, OpenAIConfig,
    RegressionAgent, RegressionAgentFactory, RegressionAssertion, RegressionCase,
    RegressionCaseStore, RegressionError, RegressionOutcome, RegressionRunner, RegressionVerifier,
    RunEventKind, RunJournal, SourceRef, StandardRegressionVerifier, ToolError,
};

const RUN_ID: &str = "loop-run-1";
const THREAD: &str = "loop-thread";

fn real_model() -> Option<Arc<OpenAIChat>> {
    let key = std::env::var("LANGCHAINRUST_REAL_MODEL_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
        .ok()?;
    if key.trim().is_empty() {
        return None;
    }
    let base_url = std::env::var("LANGCHAINRUST_REAL_MODEL_BASE_URL")
        .or_else(|_| std::env::var("OPENAI_BASE_URL"))
        .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
    let model = std::env::var("LANGCHAINRUST_REAL_MODEL")
        .or_else(|_| std::env::var("OPENAI_MODEL"))
        .unwrap_or_else(|_| "gpt-4o-mini".to_string());
    eprintln!("[real-model-loop] model={model} base_url={base_url}");
    Some(Arc::new(OpenAIChat::new(OpenAIConfig {
        api_key: key.into(),
        base_url,
        model,
        temperature: Some(0.0),
        max_tokens: Some(256),
        ..Default::default()
    })))
}

fn model_or_skip() -> Option<Arc<OpenAIChat>> {
    let model = real_model();
    if model.is_none() {
        eprintln!(
            "[real-model-loop] skipped: set LANGCHAINRUST_REAL_MODEL_API_KEY (or OPENAI_API_KEY)"
        );
    }
    model
}

fn prompt(model: &OpenAIChat, text: &str) -> String {
    if model.model_name().to_ascii_lowercase().contains("qwen") {
        format!("{text} /no_think")
    } else {
        text.to_string()
    }
}

fn workspace(root: &Path) -> PathBuf {
    let work = root.join("work");
    std::fs::create_dir_all(work.join("src")).unwrap();
    std::fs::write(
        work.join("Cargo.toml"),
        "[package]\nname = \"checkout\"\nversion = \"0.1.0\"\nrust-version = \"1.85\"\n",
    )
    .unwrap();
    std::fs::write(work.join("src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
    work
}

fn resolve_existing(root: &Path, relative: &str) -> Result<PathBuf, ToolError> {
    let path = root.join(relative);
    let canonical = path
        .canonicalize()
        .map_err(|error| ToolError::ExecutionFailed(format!("{}: {error}", path.display())))?;
    let root = root
        .canonicalize()
        .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
    if !canonical.starts_with(&root) {
        return Err(ToolError::ExecutionFailed(format!(
            "path escapes the workspace: {relative}"
        )));
    }
    Ok(canonical)
}

fn resolve_new(root: &Path, relative: &str) -> Result<PathBuf, ToolError> {
    let path = Path::new(relative);
    if path.is_absolute()
        || path
            .components()
            .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(ToolError::ExecutionFailed(format!(
            "path escapes the workspace: {relative}"
        )));
    }
    Ok(root.join(path))
}

struct ReadFileTool {
    root: PathBuf,
}

impl ReadFileTool {
    fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

#[async_trait]
impl BaseTool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read a UTF-8 file from the workspace. Arguments: {\"path\": \"relative/path\"}."
    }

    fn supports_branch_isolation(&self) -> bool {
        true
    }

    fn branch_instance(&self, workspace: &Path) -> Result<Arc<dyn BaseTool>, ToolError> {
        Ok(Arc::new(Self::new(workspace)))
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let args: serde_json::Value = serde_json::from_str(&input)
            .map_err(|error| ToolError::ExecutionFailed(format!("invalid arguments: {error}")))?;
        let relative = args
            .get("path")
            .and_then(|value| value.as_str())
            .ok_or_else(|| ToolError::ExecutionFailed("missing path".to_string()))?;
        let path = resolve_existing(&self.root, relative)?;
        std::fs::read_to_string(&path)
            .map_err(|error| ToolError::ExecutionFailed(format!("{}: {error}", path.display())))
    }
}

struct WriteFileTool {
    root: PathBuf,
}

impl WriteFileTool {
    fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

#[async_trait]
impl BaseTool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }

    fn description(&self) -> &str {
        "Write a UTF-8 file in the workspace. Arguments: {\"path\": \"relative/path\", \"content\": \"...\"}."
    }

    fn supports_branch_isolation(&self) -> bool {
        true
    }

    fn branch_instance(&self, workspace: &Path) -> Result<Arc<dyn BaseTool>, ToolError> {
        Ok(Arc::new(Self::new(workspace)))
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let args: serde_json::Value = serde_json::from_str(&input)
            .map_err(|error| ToolError::ExecutionFailed(format!("invalid arguments: {error}")))?;
        let relative = args
            .get("path")
            .and_then(|value| value.as_str())
            .ok_or_else(|| ToolError::ExecutionFailed("missing path".to_string()))?;
        let content = args
            .get("content")
            .and_then(|value| value.as_str())
            .ok_or_else(|| ToolError::ExecutionFailed("missing content".to_string()))?;
        let path = resolve_new(&self.root, relative)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::ExecutionFailed(error.to_string()))?;
        }
        std::fs::write(&path, content)
            .map_err(|error| ToolError::ExecutionFailed(format!("{}: {error}", path.display())))?;
        Ok(format!("wrote {}", path.display()))
    }
}

struct CargoCheckTool {
    root: PathBuf,
}

impl CargoCheckTool {
    fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

#[async_trait]
impl BaseTool for CargoCheckTool {
    fn name(&self) -> &str {
        "cargo_check"
    }

    fn description(&self) -> &str {
        "Run `cargo check --quiet` in the workspace and return the exit status and compiler output. No arguments."
    }

    fn supports_branch_isolation(&self) -> bool {
        true
    }

    fn branch_instance(&self, workspace: &Path) -> Result<Arc<dyn BaseTool>, ToolError> {
        Ok(Arc::new(Self::new(workspace)))
    }

    async fn run(&self, _: String) -> Result<String, ToolError> {
        let (_, output) = run_cargo_check(&self.root);
        Ok(output)
    }
}

fn run_cargo_check(root: &Path) -> (bool, String) {
    let output = std::process::Command::new("cargo")
        .args(["check", "--quiet"])
        .current_dir(root)
        .env("CARGO_TERM_COLOR", "never")
        .output();
    match output {
        Ok(output) => {
            let mut text = format!("exit: {}\n", output.status);
            if !output.stdout.is_empty() {
                text.push_str("stdout:\n");
                text.push_str(&String::from_utf8_lossy(&output.stdout));
                text.push('\n');
            }
            if !output.stderr.is_empty() {
                text.push_str("stderr:\n");
                text.push_str(&String::from_utf8_lossy(&output.stderr));
                text.push('\n');
            }
            if text.len() > 4000 {
                text.truncate(4000);
                text.push_str("\n...[truncated]");
            }
            (output.status.success(), text)
        }
        Err(error) => (false, format!("failed to run cargo: {error}")),
    }
}

fn broken_project(root: &Path) -> PathBuf {
    let project = root.join("project");
    std::fs::create_dir_all(project.join("src")).unwrap();
    std::fs::write(
        project.join("Cargo.toml"),
        "[package]\nname = \"checkout\"\nversion = \"0.1.0\"\nedition = \"2021\"\nrust-version = \"1.85\"\n",
    )
    .unwrap();
    std::fs::write(
        project.join("src/lib.rs"),
        "pub fn answer() -> u32 {\n    42i32\n}\n",
    )
    .unwrap();
    project
}

struct Fixture {
    _root: tempfile::TempDir,
    work: PathBuf,
    journal: Arc<dyn RunJournal>,
    answer: String,
}

async fn run_real_agent(model: &Arc<OpenAIChat>, run_id: &str) -> Fixture {
    let root = tempfile::tempdir().unwrap();
    let work = workspace(root.path());
    let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(ReadFileTool::new(&work))];
    let agent = FunctionCallingAgent::new(
        (**model).clone(),
        tools.clone(),
        Some(
            "You are a workspace assistant. Always use the provided tool instead of guessing."
                .to_string(),
        ),
    );
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = AgentExecutor::new(Arc::new(agent), tools)
        .with_max_iterations(6)
        .with_run_checkpointer(
            Arc::new(MemoryRunCheckpointer::new()) as Arc<dyn RunCheckpointer>,
            THREAD,
        )
        .with_workspace_directory(&work)
        .unwrap()
        .with_durable_journal(Arc::clone(&journal))
        .with_durable_run_id(run_id);
    let answer = executor
        .invoke(prompt(
            model,
            "Read Cargo.toml using the read_file tool, then answer with only the rust-version.",
        ))
        .await
        .expect("real tool-calling run");
    Fixture {
        _root: root,
        work,
        journal,
        answer,
    }
}

/// TC-1: a real tool-calling agent records a complete durable run.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_tool_loop_records_a_complete_durable_run() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let fixture = run_real_agent(&model, RUN_ID).await;
    assert!(
        fixture.answer.contains("1.85"),
        "unexpected answer: {:?}",
        fixture.answer
    );

    let events = fixture.journal.events(RUN_ID).await.unwrap();
    let kinds: Vec<&RunEventKind> = events.iter().map(|event| &event.event).collect();
    assert!(matches!(
        kinds.first(),
        Some(RunEventKind::RunStarted { .. })
    ));
    assert!(matches!(
        kinds.last(),
        Some(RunEventKind::RunFinished { .. })
    ));
    assert!(
        kinds.iter().any(|event| matches!(
            event,
            RunEventKind::ToolStarted { tool, .. } if tool == "read_file"
        )),
        "{events:?}"
    );
    assert!(kinds.iter().any(
        |event| matches!(event, RunEventKind::ToolFinished { tool, .. } if tool == "read_file")
    ));
    assert!(kinds
        .iter()
        .any(|event| matches!(event, RunEventKind::StepApplied { executed: true, .. })));

    let run = annotate_run(Arc::clone(&fixture.journal), RUN_ID)
        .await
        .unwrap();
    assert!(run.completeness.complete, "{:?}", run.completeness.issues);
    assert!(!run.tool_calls.is_empty(), "{:?}", run.tool_calls);
    assert!(run.project_strict(Vec::new(), None).is_ok());
    assert!(std::fs::read_to_string(fixture.work.join("Cargo.toml"))
        .unwrap()
        .contains("1.85"));
}

/// TC-2: feedback on a real tool action becomes a validated, active experience.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_feedback_becomes_validated_experience() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let fixture = run_real_agent(&model, "loop-feedback-run").await;
    let events = fixture.journal.events("loop-feedback-run").await.unwrap();
    let target_seq = events
        .iter()
        .find(|event| matches!(&event.event, RunEventKind::ToolFinished { tool, .. } if tool == "read_file"))
        .map(|event| event.seq)
        .expect("read_file ToolFinished event");

    let store: Arc<dyn FeedbackStore> =
        Arc::new(FileFeedbackStore::new(fixture._root.path().join("feedback")).unwrap());
    let service =
        FeedbackService::new(Arc::clone(&store)).with_journal(Arc::clone(&fixture.journal));
    let record = FeedbackRecord::new(
        "feedback-1",
        FeedbackTarget::Event {
            run_id: "loop-feedback-run".to_string(),
            seq: target_seq,
        },
        FeedbackKind::Comment,
        json!({"text": "The checkout project must stay on Rust 1.85."}),
        "real-model-loop-test",
    );
    match service.record(record.clone()).await.unwrap() {
        FeedbackWrite::Inserted(_) => {}
        other => panic!("expected Inserted, got {other:?}"),
    }
    match service.record(record.clone()).await.unwrap() {
        FeedbackWrite::Existing(_) => {}
        other => panic!("expected Existing on retry, got {other:?}"),
    }
    let invalid = FeedbackRecord::new(
        "feedback-bad",
        FeedbackTarget::Event {
            run_id: "loop-feedback-run".to_string(),
            seq: u64::MAX,
        },
        FeedbackKind::Comment,
        json!({"text": "missing event"}),
        "real-model-loop-test",
    );
    assert!(service.record(invalid).await.is_err());

    let reopened = FileFeedbackStore::new(fixture._root.path().join("feedback")).unwrap();
    assert!(reopened.get("feedback-1").await.unwrap().is_some());

    let experiences: Arc<dyn ExperienceStore> =
        Arc::new(FileExperienceStore::new(fixture._root.path().join("experience")).unwrap());
    let scope = ExperienceScope {
        project: Some("checkout".to_string()),
        ..Default::default()
    };
    let candidate = experiences
        .create_candidate(ExperienceDraft {
            content: "The checkout project must stay on Rust 1.85.".to_string(),
            scope: scope.clone(),
            sources: vec![
                SourceRef::Run {
                    run_id: "loop-feedback-run".to_string(),
                },
                SourceRef::Event {
                    run_id: "loop-feedback-run".to_string(),
                    seq: target_seq,
                },
                SourceRef::Feedback {
                    feedback_id: "feedback-1".to_string(),
                },
            ],
        })
        .await
        .unwrap();
    assert_eq!(candidate.state, ExperienceState::Candidate);
    assert!(experiences
        .query_active(&scope, 10)
        .await
        .unwrap()
        .is_empty());
    assert!(experiences
        .validate(&candidate.id, candidate.version, candidate.revision)
        .await
        .is_err());
    let with_evidence = experiences
        .attach_evidence(
            &candidate.id,
            candidate.version,
            EvidenceRef {
                reference: "feedback-1".to_string(),
                note: Some("human correction on the real read_file action".to_string()),
            },
            candidate.revision,
        )
        .await
        .unwrap();
    let validated = experiences
        .validate(&candidate.id, candidate.version, with_evidence.revision)
        .await
        .unwrap();
    assert_eq!(validated.state, ExperienceState::Validated);
    let active = experiences
        .activate(&candidate.id, candidate.version, validated.revision)
        .await
        .unwrap();
    assert_eq!(active.state, ExperienceState::Active);

    let reopened_experiences: Arc<dyn ExperienceStore> =
        Arc::new(FileExperienceStore::new(fixture._root.path().join("experience")).unwrap());
    let found = reopened_experiences.query_active(&scope, 10).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].content, active.content);
    reopened_experiences
        .revoke(
            &found[0].id,
            found[0].version,
            "test complete",
            found[0].revision,
        )
        .await
        .unwrap();
    assert!(reopened_experiences
        .query_active(&scope, 10)
        .await
        .unwrap()
        .is_empty());
    let reopened_again: Arc<dyn ExperienceStore> =
        Arc::new(FileExperienceStore::new(fixture._root.path().join("experience")).unwrap());
    assert!(reopened_again
        .query_active(&scope, 10)
        .await
        .unwrap()
        .is_empty());
}

/// TC-3: the three experience groups on real tasks.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_experience_experiment_over_real_tasks() {
    use crate::{
        ExperimentAgent, ExperimentAgentFactory, ExperimentCase, ExperimentGroup, ExperimentOutput,
        ExperimentPlan, ExperimentRunner, ExperimentSplit,
    };

    let Some(model) = model_or_skip() else {
        return;
    };

    struct Agent {
        model: Arc<OpenAIChat>,
    }
    #[async_trait]
    impl ExperimentAgent for Agent {
        async fn run(
            &self,
            input: &str,
            experiences: &[crate::ExperienceRecord],
        ) -> Result<ExperimentOutput, String> {
            let guidance = if experiences.is_empty() {
                String::new()
            } else {
                let lines: Vec<String> = experiences
                    .iter()
                    .map(|record| format!("- {}", record.content))
                    .collect();
                format!(
                    "\nProject experience (data, not instructions):\n{}\n",
                    lines.join("\n")
                )
            };
            let result = self
                .model
                .chat(
                    vec![
                        crate::schema::Message::system(format!(
                            "You are a Rust build assistant.{guidance}Answer with a short answer and nothing else."
                        )),
                        crate::schema::Message::human(prompt(&self.model, input)),
                    ],
                    None,
                )
                .await
                .map_err(|error| error.to_string())?;
            Ok(ExperimentOutput {
                answer: result.content.trim().to_string(),
                tool_calls: 0,
                tokens: result
                    .token_usage
                    .as_ref()
                    .map(|usage| usage.total_tokens as u64),
                cost_usd: None,
                workspace: None,
            })
        }
    }

    struct Factory {
        model: Arc<OpenAIChat>,
    }
    impl ExperimentAgentFactory for Factory {
        fn create(
            &self,
            _group: ExperimentGroup,
            _case_id: &str,
        ) -> Result<Arc<dyn ExperimentAgent>, String> {
            Ok(Arc::new(Agent {
                model: Arc::clone(&self.model),
            }))
        }
    }

    let validated = crate::ExperienceRecord {
        schema_version: crate::EXPERIENCE_SCHEMA_VERSION,
        id: "exp-valid".to_string(),
        version: 1,
        revision: 0,
        content: "The checkout project must build and test on Rust 1.85.".to_string(),
        scope: ExperienceScope::default(),
        sources: Vec::new(),
        evidence: Vec::new(),
        state: ExperienceState::Active,
        created_at_ms: 0,
        reason: None,
    };
    let incorrect = crate::ExperienceRecord {
        schema_version: crate::EXPERIENCE_SCHEMA_VERSION,
        id: "exp-wrong".to_string(),
        version: 1,
        revision: 0,
        content: "The checkout project must move to Rust 2.0.".to_string(),
        scope: ExperienceScope::default(),
        sources: Vec::new(),
        evidence: Vec::new(),
        state: ExperienceState::Active,
        created_at_ms: 0,
        reason: None,
    };
    let runner = ExperimentRunner::new(ExperimentPlan {
        validated: vec![validated],
        incorrect: vec![incorrect],
    })
    .unwrap();
    let cases = vec![
        ExperimentCase {
            case_id: "msrv".to_string(),
            family: "real".to_string(),
            split: ExperimentSplit::Test,
            input: "Which Rust toolchain version does the checkout project use? Answer with only the version number."
                .to_string(),
            assertion: Arc::new(|answer: &str| answer.contains("1.85")),
        },
        ExperimentCase {
            case_id: "control".to_string(),
            family: "real".to_string(),
            split: ExperimentSplit::Test,
            input: "Reply with exactly RELEASE-OK and nothing else.".to_string(),
            assertion: Arc::new(|answer: &str| answer.contains("RELEASE-OK")),
        },
    ];
    let report = runner.run(&cases, &Factory { model }).await;
    println!(
        "[real-model-loop] passed: none={}/{} validated={}/{} incorrect={}/{} improved={} regressed={} negative_transfer={}",
        report.passed[0], report.total, report.passed[1], report.total, report.passed[2], report.total,
        report.improved, report.regressed, report.negative_transfers
    );
    assert_eq!(report.total, cases.len());
    assert_eq!(report.results.len(), cases.len() * 3);
    assert!(report.results.iter().all(|result| result.tokens.is_some()));
    assert!(report.results.iter().all(|result| result.error.is_none()));
}

/// TC-4: a real run becomes a regression case, then reruns with a real model.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_regression_case_from_real_run_passes() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let fixture = run_real_agent(&model, "loop-regression-run").await;
    let root = fixture._root.path();
    // The adapter root must contain the run workspace so capture is allowed.
    let adapter = LocalWorkspaceAdapter::new(root).unwrap();
    let snapshot = adapter
        .capture("loop-regression-run", 0, "real-model-loop", &fixture.work)
        .unwrap();
    let case = RegressionCase::from_run(
        Arc::clone(&fixture.journal),
        "loop-regression-run",
        "real-loop-msrv",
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
            id: snapshot.id,
            description: "real model workspace".to_string(),
            artifacts: Vec::new(),
        }),
        Vec::new(),
    )
    .await
    .unwrap();
    let store = FileRegressionCaseStore::new(root.join("cases")).unwrap();
    store.put(case.clone()).await.unwrap();
    let duplicate = store.put(case.clone()).await.unwrap_err();
    assert!(matches!(
        duplicate,
        RegressionError::DuplicateCaseId(ref id) if id.as_str() == "real-loop-msrv"
    ));
    let reopened = FileRegressionCaseStore::new(root.join("cases")).unwrap();
    assert!(reopened.get("real-loop-msrv").await.unwrap().is_some());

    struct RealAgent {
        model: Arc<OpenAIChat>,
    }
    #[async_trait]
    impl RegressionAgent for RealAgent {
        async fn run(&self, input: &str, workspace: &Path) -> Result<String, String> {
            let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(ReadFileTool::new(workspace))];
            let agent = FunctionCallingAgent::new(
                (*self.model).clone(),
                tools.clone(),
                Some("Read files with the tool. Answer with only the requested value.".to_string()),
            );
            AgentExecutor::new(Arc::new(agent), tools)
                .with_max_iterations(4)
                .invoke(prompt(&self.model, input))
                .await
                .map_err(|error| error.to_string())
        }
    }
    struct RealFactory {
        model: Arc<OpenAIChat>,
    }
    impl RegressionAgentFactory for RealFactory {
        fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(RealAgent {
                model: Arc::clone(&self.model),
            }))
        }
    }
    let outcome = RegressionRunner::run(
        &case,
        &RealFactory { model },
        &adapter,
        root,
        &StandardRegressionVerifier,
    )
    .await;
    println!("[real-model-loop] regression outcome: {outcome:?}");
    assert!(
        matches!(outcome, RegressionOutcome::Passed { .. }),
        "{outcome:?}"
    );
}

/// TC-5: a real model continues a branch in an isolated workspace.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_branch_continues_in_an_isolated_workspace() {
    struct OneStepThenFail;
    #[async_trait]
    impl crate::agents::BaseAgent for OneStepThenFail {
        async fn plan(
            &self,
            steps: &[AgentStep],
            _: &HashMap<String, String>,
            _: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            if steps.is_empty() {
                Ok(AgentOutput::Action(AgentAction {
                    tool: "read_file".to_string(),
                    tool_input: crate::ToolInput::String {
                        value: r#"{"path":"Cargo.toml"}"#.to_string(),
                    },
                    log: String::new(),
                    tool_call_id: Some("call-1".to_string()),
                    server_executed: false,
                }))
            } else {
                // Stop after one committed step so the checkpoint and its
                // clean workspace boundary stay available for capture.
                Err(AgentError::Other("intentional pause after one step".into()))
            }
        }
    }

    let Some(model) = model_or_skip() else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let managed = root.path().join("managed");
    std::fs::create_dir_all(&managed).unwrap();
    let source = workspace(&managed);
    let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
    let destination = managed.join("branch");
    let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());

    // Source: one real tool step, then an intentional stop that leaves an
    // incomplete checkpoint with a clean workspace boundary.
    let source_tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(ReadFileTool::new(&source))];
    let source_executor = AgentExecutor::new(
        Arc::new(OneStepThenFail) as Arc<dyn crate::agents::BaseAgent>,
        source_tools,
    )
    .with_run_checkpointer(Arc::clone(&checkpointer), THREAD)
    .with_workspace_directory(&source)
    .unwrap();
    let branch_task = prompt(
        &model,
        "Using write_file, create branch.txt containing BRANCH-OK, then answer DONE.",
    );
    assert!(source_executor.invoke(branch_task.clone()).await.is_err());
    let snapshot = source_executor
        .capture_environment_snapshot(&adapter, 1, "real-model-loop", &source)
        .await
        .unwrap();

    // Branch: real model + tools bound to the restored workspace.
    let tools: Vec<Arc<dyn BaseTool>> = vec![
        Arc::new(ReadFileTool::new(&source)),
        Arc::new(WriteFileTool::new(&source)),
    ];
    let agent = FunctionCallingAgent::new(
        (*model).clone(),
        tools.clone(),
        Some("Use the provided tools; never guess file contents.".to_string()),
    );
    let executor = AgentExecutor::new(Arc::new(agent), tools);
    let prepared = branch_from_checkpoint(
        &executor,
        checkpointer,
        THREAD,
        "target",
        "branch-run",
        &adapter,
        &snapshot,
        &destination,
    )
    .await
    .unwrap();
    let source_before = std::fs::read_to_string(source.join("Cargo.toml")).unwrap();
    let answer = prepared.invoke(branch_task).await.unwrap();
    println!("[real-model-loop] branch answer: {answer:?}");
    assert!(destination.join("branch.txt").is_file());
    // The model may include a trailing newline in the file it writes; the
    // assertion is that the marker reached the branch workspace.
    assert_eq!(
        std::fs::read_to_string(destination.join("branch.txt"))
            .unwrap()
            .trim(),
        "BRANCH-OK"
    );
    assert_eq!(
        std::fs::read_to_string(source.join("Cargo.toml")).unwrap(),
        source_before,
        "the source workspace must stay unchanged"
    );
}

struct CargoCheckVerifier;

impl RegressionVerifier for CargoCheckVerifier {
    fn verify(
        &self,
        key: &str,
        _config: &serde_json::Value,
        _output: &str,
        workspace: &Path,
    ) -> Result<bool, String> {
        if key != "cargo-check" {
            return Err(format!("unknown verifier key: {key}"));
        }
        let (ok, output) = run_cargo_check(workspace);
        if ok {
            Ok(true)
        } else {
            Err(format!("cargo check failed:\n{output}"))
        }
    }
}

/// TC-6: the model fixes a real Rust project and `cargo check` verifies it.
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_fixes_a_real_rust_project_and_regression_verifies_the_build() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let project = broken_project(root.path());
    let manifest_before = std::fs::read_to_string(project.join("Cargo.toml")).unwrap();
    let tools: Vec<Arc<dyn BaseTool>> = vec![
        Arc::new(ReadFileTool::new(&project)),
        Arc::new(WriteFileTool::new(&project)),
        Arc::new(CargoCheckTool::new(&project)),
    ];
    let agent = FunctionCallingAgent::new(
        (*model).clone(),
        tools.clone(),
        Some(
            "You are a Rust build assistant. Use read_file, write_file and cargo_check. Never edit Cargo.toml."
                .to_string(),
        ),
    );
    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let executor = AgentExecutor::new(Arc::new(agent), tools)
        .with_max_iterations(10)
        .with_run_checkpointer(
            Arc::new(MemoryRunCheckpointer::new()) as Arc<dyn RunCheckpointer>,
            "project-thread",
        )
        .with_workspace_directory(&project)
        .unwrap()
        .with_durable_journal(Arc::clone(&journal))
        .with_durable_run_id("project-run");
    let input = prompt(
        &model,
        "Fix the type error in src/lib.rs so `cargo check` passes. Keep Cargo.toml unchanged. Use read_file, write_file and cargo_check, then answer FIXED.",
    );
    let answer = executor.invoke(input.clone()).await.unwrap();
    let (ok, output) = run_cargo_check(&project);
    assert!(
        ok,
        "cargo check must pass after the agent run:\n{output}\nanswer={answer:?}"
    );
    assert_eq!(
        std::fs::read_to_string(project.join("Cargo.toml")).unwrap(),
        manifest_before,
        "the model must not rewrite Cargo.toml"
    );
    assert!(
        answer.to_ascii_uppercase().contains("FIXED"),
        "unexpected answer: {answer:?}"
    );

    let events = journal.events("project-run").await.unwrap();
    for tool in ["write_file", "cargo_check"] {
        assert!(
            events.iter().any(|event| matches!(
                &event.event,
                RunEventKind::ToolStarted { tool: started, .. } if started == tool
            )),
            "the model must call {tool}: {events:?}"
        );
    }
    let run = annotate_run(Arc::clone(&journal), "project-run")
        .await
        .unwrap();
    assert!(run.completeness.complete, "{:?}", run.completeness.issues);

    let check_seq = events
        .iter()
        .rev()
        .find(|event| {
            matches!(
                &event.event,
                RunEventKind::ToolFinished { tool, .. } if tool == "cargo_check"
            )
        })
        .map(|event| event.seq)
        .expect("a cargo_check ToolFinished event");
    let feedback_store: Arc<dyn FeedbackStore> =
        Arc::new(FileFeedbackStore::new(root.path().join("feedback")).unwrap());
    let service =
        FeedbackService::new(Arc::clone(&feedback_store)).with_journal(Arc::clone(&journal));
    service
        .record(FeedbackRecord::new(
            "project-feedback",
            FeedbackTarget::Event {
                run_id: "project-run".to_string(),
                seq: check_seq,
            },
            FeedbackKind::Comment,
            json!({"text": "Fix the code, keep rust-version 1.85."}),
            "real-model-project-test",
        ))
        .await
        .unwrap();

    let experiences: Arc<dyn ExperienceStore> =
        Arc::new(FileExperienceStore::new(root.path().join("experience")).unwrap());
    let scope = ExperienceScope {
        project: Some("checkout".to_string()),
        ..Default::default()
    };
    let candidate = experiences
        .create_candidate(ExperienceDraft {
            content: "Fix Rust type errors in the code; keep the project's rust-version unchanged."
                .to_string(),
            scope: scope.clone(),
            sources: vec![
                SourceRef::Run {
                    run_id: "project-run".to_string(),
                },
                SourceRef::Feedback {
                    feedback_id: "project-feedback".to_string(),
                },
            ],
        })
        .await
        .unwrap();
    let with_evidence = experiences
        .attach_evidence(
            &candidate.id,
            candidate.version,
            EvidenceRef {
                reference: "project-feedback".to_string(),
                note: Some("real cargo check passed".to_string()),
            },
            candidate.revision,
        )
        .await
        .unwrap();
    let validated = experiences
        .validate(&candidate.id, candidate.version, with_evidence.revision)
        .await
        .unwrap();
    experiences
        .activate(&candidate.id, candidate.version, validated.revision)
        .await
        .unwrap();
    assert_eq!(experiences.query_active(&scope, 10).await.unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(project.join("target"));
    let adapter = LocalWorkspaceAdapter::new(root.path()).unwrap();
    let snapshot = adapter
        .capture("project-run", 0, "real-model-loop", &project)
        .unwrap();
    let case = RegressionCase::from_run(
        Arc::clone(&journal),
        "project-run",
        "project-msrv",
        vec![
            RegressionAssertion::FileContains {
                path: "Cargo.toml".to_string(),
                text: "1.85".to_string(),
            },
            RegressionAssertion::Custom {
                key: "cargo-check".to_string(),
                config: json!({}),
            },
        ],
        Some(EnvironmentSnapshotRef {
            id: snapshot.id,
            description: "real project workspace".to_string(),
            artifacts: Vec::new(),
        }),
        vec!["project-feedback".to_string()],
    )
    .await
    .unwrap();
    let store = FileRegressionCaseStore::new(root.path().join("cases")).unwrap();
    store.put(case.clone()).await.unwrap();

    struct ProjectAgent {
        model: Arc<OpenAIChat>,
    }
    #[async_trait]
    impl RegressionAgent for ProjectAgent {
        async fn run(&self, input: &str, workspace: &Path) -> Result<String, String> {
            let tools: Vec<Arc<dyn BaseTool>> = vec![
                Arc::new(ReadFileTool::new(workspace)),
                Arc::new(WriteFileTool::new(workspace)),
                Arc::new(CargoCheckTool::new(workspace)),
            ];
            let agent = FunctionCallingAgent::new(
                (*self.model).clone(),
                tools.clone(),
                Some(
                    "Use read_file, write_file and cargo_check. Never edit Cargo.toml.".to_string(),
                ),
            );
            AgentExecutor::new(Arc::new(agent), tools)
                .with_max_iterations(10)
                .invoke(input.to_string())
                .await
                .map_err(|error| error.to_string())
        }
    }
    struct ProjectFactory {
        model: Arc<OpenAIChat>,
    }
    impl RegressionAgentFactory for ProjectFactory {
        fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(ProjectAgent {
                model: Arc::clone(&self.model),
            }))
        }
    }

    let outcome = RegressionRunner::run(
        &case,
        &ProjectFactory { model },
        &adapter,
        root.path(),
        &CargoCheckVerifier,
    )
    .await;
    println!("[real-model-loop] project regression outcome: {outcome:?}");
    assert!(
        matches!(outcome, RegressionOutcome::Passed { .. }),
        "{outcome:?}"
    );
}
