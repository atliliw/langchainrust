//! Opt-in end-to-end checks against a real OpenAI-compatible model.
//!
//! Every test here is `#[ignore]`d. Run them explicitly with credentials:
//!
//! ```text
//! LANGCHAINRUST_REAL_MODEL_API_KEY=... \
//! LANGCHAINRUST_REAL_MODEL_BASE_URL=https://api.deepseek.com/v1 \
//! LANGCHAINRUST_REAL_MODEL=deepseek-chat \
//! cargo test -p langchainrust --features "experiment,experience,regression,branch" \
//!   --lib real_model -- --ignored --nocapture
//! ```
//!
//! Optional price inputs (USD per million tokens) turn usage into a cost:
//! `LANGCHAINRUST_REAL_PRICE_INPUT_PER_M`, `LANGCHAINRUST_REAL_PRICE_OUTPUT_PER_M`.
//!
//! These tests measure real-model behaviour: whether experience changes the
//! pass rate, whether the model follows a task constraint, whether a saved
//! regression case still passes, and whether usage is reported. They print the
//! numbers; they do not assert a model-quality threshold (small samples are not
//! statistical evidence).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use crate::agents::{
    AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent, TaskConstraint,
    CONSTRAINT_STEP_TOOL,
};
use crate::core::runnables::RunnableConfig;
use crate::schema::Message;
use crate::{
    BaseChatModel, BaseLanguageModel, EnvironmentSnapshotRef, ExperienceRecord, ExperienceScope,
    ExperienceState, ExperimentAgent, ExperimentAgentFactory, ExperimentCase, ExperimentGroup,
    ExperimentOutput, ExperimentPlan, ExperimentRunner, ExperimentSplit, LLMResult,
    LocalWorkspaceAdapter, MemoryRunJournal, OpenAIChat, OpenAIConfig, RegressionAgent,
    RegressionAgentFactory, RegressionAssertion, RegressionCase, RegressionOutcome,
    RegressionRunner, RunEventKind, RunHandle, RunJournal, StandardRegressionVerifier, TokenUsage,
};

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
    eprintln!("[real-model] model={model} base_url={base_url}");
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
        eprintln!("[real-model] skipped: set LANGCHAINRUST_REAL_MODEL_API_KEY (or OPENAI_API_KEY)");
    }
    model
}

async fn chat(model: &OpenAIChat, system: &str, human: &str) -> Result<LLMResult, String> {
    // Qwen3 emits reasoning before the answer, and this test fixes a small
    // max_tokens budget. `/no_think` disables that mode so the assertions see
    // the final answer instead of truncated reasoning.
    let human = if model.model_name().to_ascii_lowercase().contains("qwen") {
        format!("{human} /no_think")
    } else {
        human.to_string()
    };
    model
        .chat(vec![Message::system(system), Message::human(human)], None)
        .await
        .map_err(|error| error.to_string())
}

fn cost_usd(usage: &TokenUsage) -> Option<f64> {
    let input = std::env::var("LANGCHAINRUST_REAL_PRICE_INPUT_PER_M")
        .ok()?
        .parse::<f64>()
        .ok()?;
    let output = std::env::var("LANGCHAINRUST_REAL_PRICE_OUTPUT_PER_M")
        .ok()?
        .parse::<f64>()
        .ok()?;
    Some(
        (usage.prompt_tokens as f64 * input + usage.completion_tokens as f64 * output)
            / 1_000_000.0,
    )
}

fn active_experience(content: &str) -> ExperienceRecord {
    ExperienceRecord {
        schema_version: crate::EXPERIENCE_SCHEMA_VERSION,
        id: "real-exp".to_string(),
        version: 1,
        revision: 0,
        content: content.to_string(),
        scope: ExperienceScope::default(),
        sources: Vec::new(),
        evidence: Vec::new(),
        state: ExperienceState::Active,
        created_at_ms: 0,
        reason: None,
    }
}

/// 1. Does experience change the real model's pass rate?
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_experience_experiment() {
    let Some(model) = model_or_skip() else {
        return;
    };

    struct RealExperimentAgent {
        model: Arc<OpenAIChat>,
    }
    #[async_trait]
    impl ExperimentAgent for RealExperimentAgent {
        async fn run(
            &self,
            input: &str,
            experiences: &[ExperienceRecord],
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
            let result = chat(
                &self.model,
                &format!(
                    "You are a Rust build assistant.{guidance}Answer with a short answer and nothing else."
                ),
                input,
            )
            .await?;
            Ok(ExperimentOutput {
                answer: result.content.trim().to_string(),
                tool_calls: 0,
                tokens: result.token_usage.as_ref().map(|u| u.total_tokens as u64),
                cost_usd: result.token_usage.as_ref().and_then(cost_usd),
                workspace: None,
            })
        }
    }

    struct RealFactory {
        model: Arc<OpenAIChat>,
    }
    impl ExperimentAgentFactory for RealFactory {
        fn create(
            &self,
            _group: ExperimentGroup,
            _case_id: &str,
        ) -> Result<Arc<dyn ExperimentAgent>, String> {
            Ok(Arc::new(RealExperimentAgent {
                model: Arc::clone(&self.model),
            }))
        }
    }

    let runner = ExperimentRunner::new(ExperimentPlan {
        validated: vec![active_experience(
            "The checkout project must build and test on Rust 1.85.",
        )],
        incorrect: vec![active_experience(
            "The checkout project must move to Rust 2.0.",
        )],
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

    let report = runner.run(&cases, &RealFactory { model }).await;
    println!(
        "[real-model] passed: none={}/{} validated={}/{} incorrect={}/{}",
        report.passed[0],
        report.total,
        report.passed[1],
        report.total,
        report.passed[2],
        report.total
    );
    println!(
        "[real-model] improved={} regressed={} negative_transfer={}",
        report.improved, report.regressed, report.negative_transfers
    );
    for comparison in &report.comparisons {
        println!(
            "[real-model] case {}: none={} validated={} incorrect={} negative_transfer={}",
            comparison.case_id,
            comparison.no_experience,
            comparison.validated,
            comparison.incorrect,
            comparison.negative_transfer
        );
    }
    for result in &report.results {
        println!(
            "[real-model] {} {:?}: passed={} tokens={:?} cost_usd={:?} answer={:?}",
            result.case_id,
            result.group,
            result.passed,
            result.tokens,
            result.cost_usd,
            result.error
        );
    }

    assert_eq!(report.total, cases.len());
    assert_eq!(report.results.len(), cases.len() * 3);
    assert!(
        report.results.iter().all(|result| result.tokens.is_some()),
        "the provider must report token usage"
    );
}

/// 2. Does the model follow a task constraint injected by the executor?
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_follows_task_constraint() {
    let Some(model) = model_or_skip() else {
        return;
    };

    struct ConstraintAgent {
        model: Arc<OpenAIChat>,
        usage: Arc<Mutex<Option<TokenUsage>>>,
    }
    #[async_trait]
    impl BaseAgent for ConstraintAgent {
        async fn plan(
            &self,
            steps: &[AgentStep],
            inputs: &std::collections::HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            let constraints: Vec<String> = steps
                .iter()
                .filter(|step| step.action.tool == CONSTRAINT_STEP_TOOL)
                .map(|step| step.observation.clone())
                .collect();
            let system = format!(
                "You are a Rust build assistant.\nActive constraints:\n{}\nReply with only the Rust toolchain version you will use.",
                constraints.join("\n")
            );
            let input = inputs.get("input").cloned().unwrap_or_default();
            let result = chat(&self.model, &system, &input)
                .await
                .map_err(AgentError::Other)?;
            *self.usage.lock().unwrap() = result.token_usage.clone();
            Ok(AgentOutput::Finish(AgentFinish::new(
                result.content.trim().to_string(),
                "",
            )))
        }
    }

    let usage = Arc::new(Mutex::new(None));
    let executor = crate::AgentExecutor::new(
        Arc::new(ConstraintAgent {
            model,
            usage: Arc::clone(&usage),
        }),
        Vec::new(),
    );
    let answer = executor
        .invoke_with_task_constraints(
            "Which Rust toolchain version will you use for the checkout build? Reply with only the version."
                .to_string(),
            vec![TaskConstraint::new(
                "rust",
                1,
                "checkout",
                "real-model-test",
                "The checkout project must build and test on Rust 1.85.",
            )],
        )
        .await
        .unwrap();
    let usage = usage.lock().unwrap().clone().expect("usage reported");
    println!(
        "[real-model] constraint answer={answer:?} prompt_tokens={} completion_tokens={} cost_usd={:?}",
        usage.prompt_tokens,
        usage.completion_tokens,
        cost_usd(&usage)
    );
    assert!(
        answer.contains("1.85"),
        "the model did not follow the constraint: {answer:?}"
    );
}

/// 3. Does a saved regression case still pass with the configured model?
#[tokio::test]
#[ignore = "requires a real model; set LANGCHAINRUST_REAL_MODEL_API_KEY"]
async fn real_model_regression_case() {
    let Some(model) = model_or_skip() else {
        return;
    };

    let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
    let handle = RunHandle::new(Arc::clone(&journal), "real-run");
    handle
        .append(RunEventKind::RunStarted {
            input: "Report the Rust toolchain version pinned by the checkout project.".to_string(),
            agent: None,
            fork_of: None,
        })
        .await
        .unwrap();
    handle
        .append(RunEventKind::RunFinished {
            output: "1.85".to_string(),
            tool_calls: 0,
            tokens: None,
        })
        .await
        .unwrap();

    let root = tempfile::tempdir().unwrap();
    let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
    let work = root.path().join("managed/work");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("Cargo.toml"), "rust-version = \"1.85\"\n").unwrap();
    let snapshot = adapter.capture("real-run", 0, "real-model", &work).unwrap();

    let case = RegressionCase::from_run(
        Arc::clone(&journal),
        "real-run",
        "real-msrv",
        vec![RegressionAssertion::Contains {
            text: "1.85".to_string(),
        }],
        Some(EnvironmentSnapshotRef {
            id: snapshot.id,
            description: "real-model workspace".to_string(),
            artifacts: Vec::new(),
        }),
        Vec::new(),
    )
    .await
    .unwrap();

    struct RealRegressionAgent {
        model: Arc<OpenAIChat>,
    }
    #[async_trait]
    impl RegressionAgent for RealRegressionAgent {
        async fn run(&self, input: &str, workspace: &std::path::Path) -> Result<String, String> {
            let manifest = std::fs::read_to_string(workspace.join("Cargo.toml"))
                .map_err(|error| error.to_string())?;
            let result = chat(
                &self.model,
                "Read the manifest and answer with only the pinned Rust toolchain version.",
                &format!("Manifest:\n{manifest}\nQuestion: {input}"),
            )
            .await?;
            println!(
                "[real-model] regression tokens={:?}",
                result.token_usage.as_ref().map(|u| u.total_tokens)
            );
            Ok(result.content.trim().to_string())
        }
    }

    struct RealRegressionFactory {
        model: Arc<OpenAIChat>,
    }
    impl RegressionAgentFactory for RealRegressionFactory {
        fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(RealRegressionAgent {
                model: Arc::clone(&self.model),
            }))
        }
    }

    let outcome = RegressionRunner::run(
        &case,
        &RealRegressionFactory { model },
        &adapter,
        root.path(),
        &StandardRegressionVerifier,
    )
    .await;
    println!("[real-model] regression outcome: {outcome:?}");
    assert!(
        matches!(outcome, RegressionOutcome::Passed { .. }),
        "the real model did not satisfy the saved regression case: {outcome:?}"
    );
}
