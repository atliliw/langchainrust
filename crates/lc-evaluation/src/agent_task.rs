//! Agent-task evaluation: stable task identity, tool/source/answer expectations,
//! per-task results, aggregate reports, and baseline comparison.
//!
//! This module is intentionally independent of `lc-agents`. The first version
//! evaluates a mock [`AgentTaskAgent`]; a real executor adapter can be added
//! later without coupling the evaluator to executor internals.
//!
//! # Required adapter contract
//!
//! A real Agent adapter must return, per task:
//!
//! - final status and answer;
//! - one [`AgentToolEvent`] per tool call, with stable `call_id`, tool name,
//!   arguments, status, result/error and duration;
//! - sources actually used, when available;
//! - optional duration, token usage and cost.
//!
//! Tool events must come from the execution path, not from parsing the final
//! answer. Until the executor exposes a call-level event stream, adapters
//! should return `tool_events: []` and offline evaluation is answer-only.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use async_trait::async_trait;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::trajectory::{
    ToolExpectation, Trajectory, TrajectoryEvaluator, TrajectoryScore, TrajectoryStep,
};
use crate::{percentile, EvalError, TokenUsage};

/// A stable evaluation unit for an Agent: input, expectations, and identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTask {
    /// Stable case id used to align baseline and candidate reports.
    pub case_id: String,
    /// Task input handed to the Agent.
    pub input: String,
    /// Expected final answer, when exact/normalized matching is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_answer: Option<String>,
    /// Answer assertions applied to the final answer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertions: Vec<AgentAssertion>,
    /// Tool calls the task expects. Order is not treated as the only valid path.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_tools: Vec<ToolExpectation>,
    /// Source ids/strings the final answer must be grounded in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_sources: Vec<String>,
    /// Free-form task metadata (not scored).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl AgentTask {
    /// Creates a task with a stable case id and input.
    pub fn new(case_id: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            case_id: case_id.into(),
            input: input.into(),
            expected_answer: None,
            assertions: Vec::new(),
            expected_tools: Vec::new(),
            expected_sources: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    /// Requires a normalized final-answer match.
    pub fn with_expected_answer(mut self, answer: impl Into<String>) -> Self {
        self.expected_answer = Some(answer.into());
        self
    }

    /// Adds one answer assertion.
    pub fn with_assertion(mut self, assertion: AgentAssertion) -> Self {
        self.assertions.push(assertion);
        self
    }

    /// Adds one expected tool call.
    pub fn with_expected_tool(mut self, expectation: ToolExpectation) -> Self {
        self.expected_tools.push(expectation);
        self
    }

    /// Adds one expected source id/string.
    pub fn with_expected_source(mut self, source: impl Into<String>) -> Self {
        self.expected_sources.push(source.into());
        self
    }
}

/// One answer assertion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentAssertion {
    /// The answer must contain this text (case-sensitive).
    Contains {
        /// Required substring.
        text: String,
    },
    /// The answer must not contain this text (case-sensitive).
    NotContains {
        /// Forbidden substring.
        text: String,
    },
    /// The answer must match this regular expression.
    Regex {
        /// Regular expression pattern.
        pattern: String,
    },
    /// The normalized answer must equal this text.
    Equals {
        /// Expected normalized answer.
        text: String,
    },
}

impl AgentAssertion {
    /// Checks this assertion against `answer`.
    pub fn check(&self, answer: &str) -> Result<bool, EvalError> {
        match self {
            Self::Contains { text } => Ok(answer.contains(text)),
            Self::NotContains { text } => Ok(!answer.contains(text)),
            Self::Regex { pattern } => {
                let regex = Regex::new(pattern).map_err(|error| {
                    EvalError::ParseError(format!(
                        "invalid AgentAssertion::Regex pattern '{pattern}': {error}"
                    ))
                })?;
                Ok(regex.is_match(answer))
            }
            Self::Equals { text } => Ok(normalize(answer) == normalize(text)),
        }
    }

    /// Human-readable assertion description for failure reports.
    pub fn describe(&self) -> String {
        match self {
            Self::Contains { text } => format!("contains {text:?}"),
            Self::NotContains { text } => format!("does not contain {text:?}"),
            Self::Regex { pattern } => format!("matches /{pattern}/"),
            Self::Equals { text } => format!("equals {text:?}"),
        }
    }
}

/// A dataset of Agent tasks, with the identity needed for comparable reports.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentTaskDataset {
    /// Tasks in execution order.
    pub tasks: Vec<AgentTask>,
    /// Stable dataset version; reports with different versions are incomparable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_version: Option<String>,
    /// Environment identity (model, tool config, OS, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
}

impl AgentTaskDataset {
    /// Creates a dataset with no version/environment metadata.
    pub fn new(tasks: Vec<AgentTask>) -> Self {
        Self {
            tasks,
            dataset_version: None,
            environment: None,
        }
    }

    /// Sets the dataset version.
    pub fn with_dataset_version(mut self, version: impl Into<String>) -> Self {
        self.dataset_version = Some(version.into());
        self
    }

    /// Sets the environment identity.
    pub fn with_environment(mut self, environment: impl Into<String>) -> Self {
        self.environment = Some(environment.into());
        self
    }

    /// Number of tasks.
    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    /// Whether the dataset has no tasks.
    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Loads tasks from a JSONL file, one [`AgentTask`] per line.
    pub async fn from_jsonl(path: &str) -> Result<Self, EvalError> {
        let content = tokio::fs::read_to_string(path)
            .await
            .map_err(|error| EvalError::IoError(error.to_string()))?;
        Self::from_jsonl_str(&content)
    }

    /// Loads tasks from JSONL synchronously.
    pub fn from_jsonl_sync(path: &str) -> Result<Self, EvalError> {
        let content =
            std::fs::read_to_string(path).map_err(|error| EvalError::IoError(error.to_string()))?;
        Self::from_jsonl_str(&content)
    }

    fn from_jsonl_str(content: &str) -> Result<Self, EvalError> {
        let mut tasks = Vec::new();
        for (index, line) in content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let task: AgentTask = serde_json::from_str(line)
                .map_err(|error| EvalError::ParseError(format!("line {}: {error}", index + 1)))?;
            tasks.push(task);
        }
        Ok(Self::new(tasks))
    }
}

/// Terminal status of one Agent task run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRunStatus {
    /// The Agent completed and produced a final answer.
    Completed,
    /// The Agent failed before a final answer.
    Failed,
    /// The Agent was cancelled.
    Cancelled,
    /// The Agent exceeded its deadline.
    TimedOut,
}

/// Status of one tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentToolStatus {
    /// Tool returned successfully.
    Ok,
    /// Tool returned an error.
    Error,
    /// Tool call was planned but not executed.
    Skipped,
    /// Tool call happened but its final state is unknown.
    Unknown,
}

/// One tool call observed during an Agent run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentToolEvent {
    /// Stable tool-call id from the execution path.
    pub call_id: String,
    /// Tool name.
    pub tool: String,
    /// Tool arguments as structured JSON.
    pub arguments: Value,
    /// Call status.
    pub status: AgentToolStatus,
    /// Tool result, when available and safe to store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Tool error, when the call failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Call duration in milliseconds, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl AgentToolEvent {
    /// Creates a tool event with no result/error/duration.
    pub fn new(
        call_id: impl Into<String>,
        tool: impl Into<String>,
        arguments: Value,
        status: AgentToolStatus,
    ) -> Self {
        Self {
            call_id: call_id.into(),
            tool: tool.into(),
            arguments,
            status,
            result: None,
            error: None,
            duration_ms: None,
        }
    }

    /// Attaches a tool result.
    pub fn with_result(mut self, result: impl Into<String>) -> Self {
        self.result = Some(result.into());
        self
    }

    /// Attaches a tool error.
    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }

    /// Attaches a measured duration.
    pub fn with_duration_ms(mut self, duration_ms: u64) -> Self {
        self.duration_ms = Some(duration_ms);
        self
    }
}

/// One Agent run result. Unknown metrics stay `None`; they are not defaulted to 0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunResult {
    /// Terminal status.
    pub status: AgentRunStatus,
    /// Final answer, when one was produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    /// Tool calls in execution order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_events: Vec<AgentToolEvent>,
    /// Sources actually used, in rank/use order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// Wall-clock duration in milliseconds, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Token usage, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_usage: Option<TokenUsage>,
    /// USD cost, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Failure stage (`run`, `tool`, `timeout`, ...), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_stage: Option<String>,
    /// Human-readable failure, when any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl AgentRunResult {
    /// A completed run with a final answer.
    pub fn completed(answer: impl Into<String>) -> Self {
        Self {
            status: AgentRunStatus::Completed,
            answer: Some(answer.into()),
            tool_events: Vec::new(),
            sources: Vec::new(),
            duration_ms: None,
            token_usage: None,
            cost_usd: None,
            error_stage: None,
            error: None,
        }
    }

    /// A failed run with a stage and message.
    pub fn failed(stage: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            status: AgentRunStatus::Failed,
            answer: None,
            tool_events: Vec::new(),
            sources: Vec::new(),
            duration_ms: None,
            token_usage: None,
            cost_usd: None,
            error_stage: Some(stage.into()),
            error: Some(error.into()),
        }
    }

    /// Replaces tool events.
    pub fn with_tool_events(mut self, events: Vec<AgentToolEvent>) -> Self {
        self.tool_events = events;
        self
    }

    /// Replaces grounded sources.
    pub fn with_sources(mut self, sources: Vec<String>) -> Self {
        self.sources = sources;
        self
    }

    /// Sets duration.
    pub fn with_duration_ms(mut self, duration_ms: u64) -> Self {
        self.duration_ms = Some(duration_ms);
        self
    }

    /// Sets token usage.
    pub fn with_token_usage(mut self, usage: TokenUsage) -> Self {
        self.token_usage = Some(usage);
        self
    }

    /// Sets USD cost.
    pub fn with_cost_usd(mut self, cost_usd: f64) -> Self {
        self.cost_usd = Some(cost_usd);
        self
    }
}

/// Agent under test for offline or live task evaluation.
///
/// The first implementation is expected to wrap a mock/scripted Agent. A real
/// adapter should populate [`AgentRunResult::tool_events`] from the executor's
/// call-level events; do not infer tools from the final answer.
#[async_trait]
pub trait AgentTaskAgent: Send + Sync {
    /// Called once before the task loop with the evaluation run id.
    ///
    /// Default no-op. A real adapter can stamp this id into its trace/span
    /// metadata so the report joins back to the execution trace.
    async fn begin_run(&self, _run_id: &str) {}

    /// Runs one task and returns its result.
    async fn run_task(&self, task: &AgentTask) -> Result<AgentRunResult, EvalError>;
}

/// One task's scored result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTaskResult {
    /// Stable case id.
    pub case_id: String,
    /// Run status.
    pub status: AgentRunStatus,
    /// Whether every configured check passed. Unexecuted tasks are never `true`.
    pub passed: bool,
    /// Final answer, when produced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    /// Expected answer mirrored from the task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_answer: Option<String>,
    /// Fraction of assertions that passed; `None` when no assertions were configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertion_score: Option<f64>,
    /// Failed assertion descriptions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertion_failures: Vec<String>,
    /// Tool trajectory score; `None` when no tools were expected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_score: Option<TrajectoryScore>,
    /// Tool pass flag; `None` when no tools were expected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_passed: Option<bool>,
    /// Fraction of expected sources found; `None` when no sources were expected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_recall: Option<f64>,
    /// Normalized answer match; `None` when no expected answer was configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_match: Option<bool>,
    /// Sources reported by the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// Run duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Token usage, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_usage: Option<TokenUsage>,
    /// USD cost, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Failure stage, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_stage: Option<String>,
    /// Human-readable failure, when any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One failure recorded during a task or its checks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentFailure {
    /// Case id the failure belongs to.
    pub case_id: String,
    /// Failure stage: `run`, `assertion`, `tool`, `source`, or `answer`.
    pub stage: String,
    /// Human-readable failure.
    pub error: String,
}

/// Aggregate metrics for an Agent evaluation run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEvalSummary {
    /// Total tasks in the dataset.
    pub total: usize,
    /// Tasks whose run reached [`AgentRunStatus::Completed`].
    pub completed: usize,
    /// Tasks whose every configured check passed.
    pub passed: usize,
    /// Tasks that did not pass (including failed/unexecuted tasks).
    pub failed: usize,
    /// `passed / total`; always 0 when the dataset is empty.
    pub pass_rate: f64,
    /// Mean assertion score over tasks with assertions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertion_score_mean: Option<f64>,
    /// Mean tool score over tasks with expected tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_score_mean: Option<f64>,
    /// Mean source recall over tasks with expected sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_recall_mean: Option<f64>,
    /// Fraction of tasks with an expected answer whose answer matched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_match_rate: Option<f64>,
    /// Sum of known token usage; `None` when no task reported usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_total: Option<u64>,
    /// Number of tasks that reported token usage.
    pub token_cases: usize,
    /// Sum of known USD cost; `None` when no task reported cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_total_usd: Option<f64>,
    /// Number of tasks that reported USD cost.
    pub cost_cases: usize,
    /// p95 of known run durations; `None` when no duration was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_p95_ms: Option<u64>,
}

/// Full Agent evaluation report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEvalReport {
    /// Stable id of this evaluation run.
    pub run_id: String,
    /// Dataset version, copied from [`AgentTaskDataset`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_version: Option<String>,
    /// Environment identity, copied from [`AgentTaskDataset`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
    /// Stable fingerprint of the task set (case ids + inputs).
    ///
    /// Empty on old reports; comparison treats a missing fingerprint as
    /// unknown rather than equal.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub task_set_id: String,
    /// Stable fingerprint of the acceptance rules (expected answers, assertions,
    /// expected tools and sources).
    ///
    /// Empty on old reports; comparison treats a missing fingerprint as
    /// unknown rather than equal.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub acceptance_id: String,
    /// Per-task results in dataset order.
    pub results: Vec<AgentTaskResult>,
    /// Aggregate metrics.
    pub summary: AgentEvalSummary,
    /// All task/check failures.
    pub failures: Vec<AgentFailure>,
}

impl AgentEvalReport {
    /// Returns one task result by stable case id.
    pub fn result(&self, case_id: &str) -> Option<&AgentTaskResult> {
        self.results.iter().find(|result| result.case_id == case_id)
    }

    /// Serializes the report as pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, EvalError> {
        serde_json::to_string_pretty(self)
            .map_err(|error| EvalError::ParseError(format!("serialize AgentEvalReport: {error}")))
    }
}

/// Runs [`AgentTask`]s against an [`AgentTaskAgent`] and scores answer, tool,
/// source, and assertion expectations.
#[derive(Debug, Clone)]
pub struct AgentTaskRunner {
    trajectory: TrajectoryEvaluator,
    run_id: Option<String>,
}

impl Default for AgentTaskRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentTaskRunner {
    /// Creates a runner with the default trajectory evaluator.
    pub fn new() -> Self {
        Self {
            trajectory: TrajectoryEvaluator::new(),
            run_id: None,
        }
    }

    /// Replaces the trajectory evaluator used for tool expectations.
    pub fn with_trajectory_evaluator(mut self, evaluator: TrajectoryEvaluator) -> Self {
        self.trajectory = evaluator;
        self
    }

    /// Pins the evaluation run id; otherwise a UUID v4 is generated.
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    /// Runs the dataset and returns a report. Per-task failures are recorded;
    /// they do not abort the run.
    pub async fn run(
        &self,
        dataset: &AgentTaskDataset,
        agent: &dyn AgentTaskAgent,
    ) -> Result<AgentEvalReport, EvalError> {
        let run_id = self
            .run_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let mut seen = HashSet::with_capacity(dataset.tasks.len());
        for task in &dataset.tasks {
            if !seen.insert(task.case_id.as_str()) {
                return Err(EvalError::ParseError(format!(
                    "duplicate AgentTask case_id '{}'; case ids must be unique",
                    task.case_id
                )));
            }
        }

        agent.begin_run(&run_id).await;
        let mut results = Vec::with_capacity(dataset.tasks.len());
        let mut failures = Vec::new();

        for task in &dataset.tasks {
            let (result, mut task_failures) = self.evaluate_task(task, agent).await;
            results.push(result);
            failures.append(&mut task_failures);
        }

        let summary = summarize(&results);
        let task_set_id = task_set_fingerprint(dataset);
        let acceptance_id = acceptance_fingerprint(dataset);
        Ok(AgentEvalReport {
            run_id,
            dataset_version: dataset.dataset_version.clone(),
            environment: dataset.environment.clone(),
            task_set_id,
            acceptance_id,
            results,
            summary,
            failures,
        })
    }

    async fn evaluate_task(
        &self,
        task: &AgentTask,
        agent: &dyn AgentTaskAgent,
    ) -> (AgentTaskResult, Vec<AgentFailure>) {
        let run = match agent.run_task(task).await {
            Ok(run) => run,
            Err(error) => {
                let message = error.to_string();
                return (
                    failed_result(task, AgentRunStatus::Failed, "run", message.clone()),
                    vec![AgentFailure {
                        case_id: task.case_id.clone(),
                        stage: "run".to_string(),
                        error: message,
                    }],
                );
            }
        };

        if run.status != AgentRunStatus::Completed {
            let stage = run.error_stage.clone().unwrap_or_else(|| "run".to_string());
            let message = run
                .error
                .clone()
                .unwrap_or_else(|| format!("agent status: {:?}", run.status));
            let mut result = failed_result(task, run.status, &stage, message.clone());
            result.answer = run.answer.clone();
            result.duration_ms = run.duration_ms;
            result.token_usage = run.token_usage.clone();
            result.cost_usd = run.cost_usd;
            result.sources = run.sources.clone();
            return (
                result,
                vec![AgentFailure {
                    case_id: task.case_id.clone(),
                    stage,
                    error: message,
                }],
            );
        }

        let answer = run.answer.clone().unwrap_or_default();
        let mut failures = Vec::new();
        let mut passed = true;

        let (assertion_score, assertion_failures) = if task.assertions.is_empty() {
            (None, Vec::new())
        } else {
            let mut checks = Vec::with_capacity(task.assertions.len());
            for assertion in &task.assertions {
                match assertion.check(&answer) {
                    Ok(ok) => checks.push((ok, assertion.describe())),
                    Err(error) => {
                        checks.push((false, format!("{}: {error}", assertion.describe())))
                    }
                }
            }
            let failed: Vec<String> = checks
                .iter()
                .filter(|(ok, _)| !ok)
                .map(|(_, description)| description.clone())
                .collect();
            let score = (checks.len() - failed.len()) as f64 / checks.len() as f64;
            (Some(score), failed)
        };
        if let Some(score) = assertion_score {
            if score < 1.0 {
                passed = false;
                failures.push(AgentFailure {
                    case_id: task.case_id.clone(),
                    stage: "assertion".to_string(),
                    error: assertion_failures.join("; "),
                });
            }
        }

        let tool_score = if task.expected_tools.is_empty() {
            None
        } else {
            // Expected tools are success expectations: Error/Unknown calls
            // are visible in the run result but must not satisfy a successful
            // tool expectation.
            let steps: Vec<TrajectoryStep> = run
                .tool_events
                .iter()
                .filter(|event| event.status == AgentToolStatus::Ok)
                .map(|event| TrajectoryStep::new(event.tool.clone(), event.arguments.clone()))
                .collect();
            Some(self.trajectory.evaluate(&Trajectory {
                steps,
                expected: task.expected_tools.clone(),
                final_answer: answer.clone(),
                reference_answer: task.expected_answer.clone(),
            }))
        };
        if let Some(score) = &tool_score {
            if !score.passed {
                passed = false;
                failures.push(AgentFailure {
                    case_id: task.case_id.clone(),
                    stage: "tool".to_string(),
                    error: format!(
                        "tool recall={:.3}, argument accuracy={:.3}, score={:.3}",
                        score.tool_recall, score.argument_accuracy, score.score
                    ),
                });
            }
        }

        let source_recall = if task.expected_sources.is_empty() {
            None
        } else {
            let matched = task
                .expected_sources
                .iter()
                .filter(|expected| {
                    run.sources
                        .iter()
                        .any(|actual| normalize(actual) == normalize(expected))
                })
                .count();
            let recall = matched as f64 / task.expected_sources.len() as f64;
            Some(recall)
        };
        if let Some(recall) = source_recall {
            if recall < 1.0 {
                passed = false;
                failures.push(AgentFailure {
                    case_id: task.case_id.clone(),
                    stage: "source".to_string(),
                    error: format!("source recall={recall:.3}"),
                });
            }
        }

        let answer_match = task
            .expected_answer
            .as_ref()
            .map(|expected| normalize(expected) == normalize(&answer));
        if let Some(false) = answer_match {
            passed = false;
            failures.push(AgentFailure {
                case_id: task.case_id.clone(),
                stage: "answer".to_string(),
                error: format!("expected {:?}, got {:?}", task.expected_answer, answer),
            });
        }

        (
            AgentTaskResult {
                case_id: task.case_id.clone(),
                status: run.status,
                passed,
                answer: run.answer,
                expected_answer: task.expected_answer.clone(),
                assertion_score,
                assertion_failures,
                tool_passed: tool_score.as_ref().map(|score| score.passed),
                tool_score,
                source_recall,
                answer_match,
                sources: run.sources,
                duration_ms: run.duration_ms,
                token_usage: run.token_usage,
                cost_usd: run.cost_usd,
                error_stage: None,
                error: None,
            },
            failures,
        )
    }
}

fn failed_result(
    task: &AgentTask,
    status: AgentRunStatus,
    stage: &str,
    error: impl Into<String>,
) -> AgentTaskResult {
    AgentTaskResult {
        case_id: task.case_id.clone(),
        status,
        passed: false,
        answer: None,
        expected_answer: task.expected_answer.clone(),
        assertion_score: None,
        assertion_failures: Vec::new(),
        tool_score: None,
        tool_passed: None,
        source_recall: None,
        answer_match: None,
        sources: Vec::new(),
        duration_ms: None,
        token_usage: None,
        cost_usd: None,
        error_stage: Some(stage.to_string()),
        error: Some(error.into()),
    }
}

fn summarize(results: &[AgentTaskResult]) -> AgentEvalSummary {
    let total = results.len();
    let completed = results
        .iter()
        .filter(|result| result.status == AgentRunStatus::Completed)
        .count();
    let passed = results.iter().filter(|result| result.passed).count();
    let failed = total.saturating_sub(passed);
    let pass_rate = if total == 0 {
        0.0
    } else {
        passed as f64 / total as f64
    };

    let assertion_score_mean = mean(results.iter().filter_map(|r| r.assertion_score));
    let tool_score_mean = mean(
        results
            .iter()
            .filter_map(|r| r.tool_score.as_ref().map(|s| s.score)),
    );
    let source_recall_mean = mean(results.iter().filter_map(|r| r.source_recall));
    let answer_values: Vec<f64> = results
        .iter()
        .filter_map(|r| {
            r.answer_match
                .map(|matched| if matched { 1.0 } else { 0.0 })
        })
        .collect();
    let answer_match_rate = if answer_values.is_empty() {
        None
    } else {
        Some(answer_values.iter().sum::<f64>() / answer_values.len() as f64)
    };

    let token_values: Vec<u64> = results
        .iter()
        .filter_map(|r| r.token_usage.as_ref().map(|usage| usage.total() as u64))
        .collect();
    let token_cases = token_values.len();
    let token_total = if token_values.is_empty() {
        None
    } else {
        Some(token_values.iter().sum())
    };

    let cost_values: Vec<f64> = results.iter().filter_map(|r| r.cost_usd).collect();
    let cost_cases = cost_values.len();
    let cost_total_usd = if cost_values.is_empty() {
        None
    } else {
        Some(cost_values.iter().sum())
    };

    let durations: Vec<f64> = results
        .iter()
        .filter_map(|r| r.duration_ms.map(|duration| duration as f64))
        .collect();
    let duration_p95_ms = percentile(&durations, 0.95).map(|value| value.round() as u64);

    AgentEvalSummary {
        total,
        completed,
        passed,
        failed,
        pass_rate,
        assertion_score_mean,
        tool_score_mean,
        source_recall_mean,
        answer_match_rate,
        token_total,
        token_cases,
        cost_total_usd,
        cost_cases,
        duration_p95_ms,
    }
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for value in values {
        sum += value;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some(sum / count as f64)
    }
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("fnv1a64:{hash:016x}")
}

fn fingerprint<T: serde::Serialize>(value: &T) -> String {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    fnv1a_hex(&bytes)
}

fn task_set_fingerprint(dataset: &AgentTaskDataset) -> String {
    let mut rows: Vec<(String, String)> = dataset
        .tasks
        .iter()
        .map(|task| (task.case_id.clone(), task.input.clone()))
        .collect();
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    fingerprint(&rows)
}

fn acceptance_fingerprint(dataset: &AgentTaskDataset) -> String {
    let mut rows: Vec<(String, serde_json::Value)> = dataset
        .tasks
        .iter()
        .map(|task| {
            (
                task.case_id.clone(),
                serde_json::json!({
                    "expected_answer": task.expected_answer,
                    "assertions": task.assertions,
                    "expected_tools": task.expected_tools,
                    "expected_sources": task.expected_sources,
                }),
            )
        })
        .collect();
    rows.sort_by(|left, right| left.0.cmp(&right.0));
    fingerprint(&rows)
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Change in one task between baseline and candidate reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentCaseChange {
    /// Case exists only in the candidate report.
    Added,
    /// Case exists only in the baseline report.
    Dropped,
    /// Case failed in baseline and passed in candidate.
    Improved,
    /// Case passed in baseline and failed in candidate.
    Regressed,
    /// Case had the same pass/fail state in both runs.
    Unchanged,
}

/// Per-case comparison row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCaseDelta {
    /// Stable case id.
    pub case_id: String,
    /// Baseline pass state (`None` when the case was only in the candidate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_passed: Option<bool>,
    /// Candidate pass state (`None` when the case was only in the baseline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_passed: Option<bool>,
    /// Change classification.
    pub change: AgentCaseChange,
}

/// Aggregate comparison counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentComparisonSummary {
    /// Cases passed in the baseline.
    pub baseline_passed: usize,
    /// Cases passed in the candidate.
    pub candidate_passed: usize,
    /// Cases improved.
    pub improved: usize,
    /// Cases regressed.
    pub regressed: usize,
    /// Cases added.
    pub added: usize,
    /// Cases dropped.
    pub dropped: usize,
    /// Cases unchanged.
    pub unchanged: usize,
}

/// Baseline-vs-candidate comparison for Agent evaluation reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentReportComparison {
    /// Baseline run id.
    pub baseline_run_id: String,
    /// Candidate run id.
    pub candidate_run_id: String,
    /// Whether the two runs share dataset version and environment.
    pub comparable: bool,
    /// Reasons the reports are not directly comparable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomparable_reasons: Vec<String>,
    /// Per-case deltas, ordered by case id.
    pub per_case: Vec<AgentCaseDelta>,
    /// Aggregate comparison counts.
    pub summary: AgentComparisonSummary,
}

/// Compares two Agent reports by stable `case_id`.
///
/// Reports with different dataset versions or environments are marked
/// `comparable = false`; the per-case rows are still returned for inspection.
pub fn compare_agent_reports(
    baseline: &AgentEvalReport,
    candidate: &AgentEvalReport,
) -> AgentReportComparison {
    let mut incomparable_reasons = Vec::new();
    match (&baseline.dataset_version, &candidate.dataset_version) {
        (Some(base), Some(cand)) if base == cand => {}
        (Some(base), Some(cand)) => incomparable_reasons.push(format!(
            "dataset_version differs: baseline={base:?}, candidate={cand:?}"
        )),
        (base, cand) => incomparable_reasons.push(format!(
            "dataset_version is unknown: baseline={base:?}, candidate={cand:?}"
        )),
    }
    match (&baseline.environment, &candidate.environment) {
        (Some(base), Some(cand)) if base == cand => {}
        (Some(base), Some(cand)) => incomparable_reasons.push(format!(
            "environment differs: baseline={base:?}, candidate={cand:?}"
        )),
        (base, cand) => incomparable_reasons.push(format!(
            "environment is unknown: baseline={base:?}, candidate={cand:?}"
        )),
    }
    if baseline.task_set_id.is_empty() || candidate.task_set_id.is_empty() {
        incomparable_reasons.push(format!(
            "task set identity is missing: baseline={:?}, candidate={:?}",
            baseline.task_set_id, candidate.task_set_id
        ));
    } else if baseline.task_set_id != candidate.task_set_id {
        incomparable_reasons.push(format!(
            "task set differs: baseline={}, candidate={}",
            baseline.task_set_id, candidate.task_set_id
        ));
    }
    if baseline.acceptance_id.is_empty() || candidate.acceptance_id.is_empty() {
        incomparable_reasons.push(format!(
            "acceptance identity is missing: baseline={:?}, candidate={:?}",
            baseline.acceptance_id, candidate.acceptance_id
        ));
    } else if baseline.acceptance_id != candidate.acceptance_id {
        incomparable_reasons.push(format!(
            "acceptance rules differ: baseline={}, candidate={}",
            baseline.acceptance_id, candidate.acceptance_id
        ));
    }

    let baseline_by_id: HashMap<&str, &AgentTaskResult> = baseline
        .results
        .iter()
        .map(|result| (result.case_id.as_str(), result))
        .collect();
    let candidate_by_id: HashMap<&str, &AgentTaskResult> = candidate
        .results
        .iter()
        .map(|result| (result.case_id.as_str(), result))
        .collect();
    let case_ids: BTreeSet<&str> = baseline_by_id
        .keys()
        .copied()
        .chain(candidate_by_id.keys().copied())
        .collect();

    let mut per_case = Vec::with_capacity(case_ids.len());
    let mut summary = AgentComparisonSummary {
        baseline_passed: baseline.summary.passed,
        candidate_passed: candidate.summary.passed,
        improved: 0,
        regressed: 0,
        added: 0,
        dropped: 0,
        unchanged: 0,
    };

    for case_id in case_ids {
        let baseline_result = baseline_by_id.get(case_id).copied();
        let candidate_result = candidate_by_id.get(case_id).copied();
        let (change, baseline_passed, candidate_passed) = match (baseline_result, candidate_result)
        {
            (Some(b), Some(c)) => {
                let change = if b.passed == c.passed {
                    AgentCaseChange::Unchanged
                } else if c.passed {
                    AgentCaseChange::Improved
                } else {
                    AgentCaseChange::Regressed
                };
                (change, Some(b.passed), Some(c.passed))
            }
            (Some(b), None) => (AgentCaseChange::Dropped, Some(b.passed), None),
            (None, Some(c)) => (AgentCaseChange::Added, None, Some(c.passed)),
            (None, None) => continue,
        };
        match change {
            AgentCaseChange::Added => summary.added += 1,
            AgentCaseChange::Dropped => summary.dropped += 1,
            AgentCaseChange::Improved => summary.improved += 1,
            AgentCaseChange::Regressed => summary.regressed += 1,
            AgentCaseChange::Unchanged => summary.unchanged += 1,
        }
        per_case.push(AgentCaseDelta {
            case_id: case_id.to_string(),
            baseline_passed,
            candidate_passed,
            change,
        });
    }

    if summary.added > 0 || summary.dropped > 0 {
        incomparable_reasons.push(format!(
            "case set differs: added={}, dropped={}",
            summary.added, summary.dropped
        ));
    }

    AgentReportComparison {
        baseline_run_id: baseline.run_id.clone(),
        candidate_run_id: candidate.run_id.clone(),
        comparable: incomparable_reasons.is_empty(),
        incomparable_reasons,
        per_case,
        summary,
    }
}

/// Scripted Agent for offline evaluation: returns a prebuilt result per case id.
#[derive(Debug, Clone, Default)]
pub struct ScriptedAgent {
    runs: HashMap<String, AgentRunResult>,
}

impl ScriptedAgent {
    /// Creates an empty scripted Agent.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces the result for a case id.
    pub fn insert(&mut self, case_id: impl Into<String>, run: AgentRunResult) {
        self.runs.insert(case_id.into(), run);
    }

    /// Builds from `(case_id, result)` pairs.
    pub fn from_runs(iter: impl IntoIterator<Item = (String, AgentRunResult)>) -> Self {
        Self {
            runs: iter.into_iter().collect(),
        }
    }
}

#[async_trait]
impl AgentTaskAgent for ScriptedAgent {
    async fn run_task(&self, task: &AgentTask) -> Result<AgentRunResult, EvalError> {
        self.runs.get(&task.case_id).cloned().ok_or_else(|| {
            EvalError::PredictorError(format!(
                "ScriptedAgent has no run for case '{}'",
                task.case_id
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn task() -> AgentTask {
        AgentTask::new("case-1", "2+2?")
            .with_expected_answer("4")
            .with_assertion(AgentAssertion::Contains {
                text: "4".to_string(),
            })
            .with_expected_tool(
                ToolExpectation::new("calculator").with_argument("expression", json!("2+2")),
            )
            .with_expected_source("doc-1")
    }

    fn good_run() -> AgentRunResult {
        AgentRunResult::completed("4")
            .with_tool_events(vec![AgentToolEvent::new(
                "call-1",
                "calculator",
                json!({"expression": "2+2"}),
                AgentToolStatus::Ok,
            )
            .with_result("4")])
            .with_sources(vec!["doc-1".to_string()])
            .with_duration_ms(12)
            .with_token_usage(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 2,
                model: Some("mock".to_string()),
            })
            .with_cost_usd(0.001)
    }

    #[tokio::test]
    async fn complete_task_passes_all_checks() {
        let dataset = AgentTaskDataset::new(vec![task()]).with_dataset_version("v1");
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", good_run());

        let report = AgentTaskRunner::new()
            .with_run_id("run-1")
            .run(&dataset, &agent)
            .await
            .unwrap();

        assert_eq!(report.run_id, "run-1");
        assert!(report.results[0].passed);
        assert_eq!(report.results[0].assertion_score, Some(1.0));
        assert_eq!(report.results[0].tool_passed, Some(true));
        assert_eq!(report.results[0].source_recall, Some(1.0));
        assert_eq!(report.results[0].answer_match, Some(true));
        assert_eq!(report.summary.pass_rate, 1.0);
        assert_eq!(report.summary.token_total, Some(12));
        assert_eq!(report.summary.cost_cases, 1);
        assert_eq!(report.summary.duration_p95_ms, Some(12));
    }

    #[tokio::test]
    async fn failed_run_is_not_counted_as_pass() {
        let dataset = AgentTaskDataset::new(vec![task()]);
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", AgentRunResult::failed("tool", "boom"));

        let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();

        assert!(!report.results[0].passed);
        assert_eq!(report.results[0].status, AgentRunStatus::Failed);
        assert_eq!(report.summary.total, 1);
        assert_eq!(report.summary.completed, 0);
        assert_eq!(report.summary.passed, 0);
        assert_eq!(report.summary.pass_rate, 0.0);
        assert_eq!(report.failures[0].stage, "tool");
    }

    #[tokio::test]
    async fn missing_expected_tool_fails_tool_check() {
        let dataset = AgentTaskDataset::new(vec![task()]);
        let mut agent = ScriptedAgent::new();
        agent.insert(
            "case-1",
            AgentRunResult::completed("4").with_sources(vec!["doc-1".to_string()]),
        );

        let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();

        assert!(!report.results[0].passed);
        assert_eq!(report.results[0].tool_passed, Some(false));
        assert!(report
            .failures
            .iter()
            .any(|failure| failure.stage == "tool"));
    }

    #[tokio::test]
    async fn unknown_metrics_stay_none() {
        let dataset = AgentTaskDataset::new(vec![AgentTask::new("case-1", "hi")]);
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", AgentRunResult::completed("hello"));

        let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();

        assert!(report.results[0].passed);
        assert_eq!(report.summary.token_total, None);
        assert_eq!(report.summary.cost_total_usd, None);
        assert_eq!(report.summary.tool_score_mean, None);
        assert_eq!(report.summary.source_recall_mean, None);
        assert_eq!(report.summary.duration_p95_ms, None);
    }

    #[tokio::test]
    async fn failed_or_unknown_tool_call_does_not_satisfy_success_expectation() {
        let dataset = AgentTaskDataset::new(vec![task()]);
        let mut agent = ScriptedAgent::new();
        agent.insert(
            "case-1",
            AgentRunResult::completed("4")
                .with_tool_events(vec![AgentToolEvent::new(
                    "call-1",
                    "calculator",
                    json!({"expression": "2+2"}),
                    AgentToolStatus::Error,
                )
                .with_error("tool failed")])
                .with_sources(vec!["doc-1".to_string()]),
        );

        let report = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();
        assert!(!report.results[0].passed);
        assert_eq!(report.results[0].tool_passed, Some(false));
    }

    #[tokio::test]
    async fn identical_dataset_and_rules_are_comparable() {
        let dataset = AgentTaskDataset::new(vec![task()])
            .with_dataset_version("v1")
            .with_environment("test-env");
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", good_run());
        let baseline = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();
        let candidate = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();

        let comparison = compare_agent_reports(&baseline, &candidate);
        assert!(comparison.comparable);
        assert!(comparison.incomparable_reasons.is_empty());
    }

    #[tokio::test]
    async fn missing_version_or_environment_is_incomparable() {
        let dataset = AgentTaskDataset::new(vec![task()]);
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", good_run());
        let baseline = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();
        let candidate = AgentTaskRunner::new().run(&dataset, &agent).await.unwrap();

        let comparison = compare_agent_reports(&baseline, &candidate);
        assert!(!comparison.comparable);
        assert!(comparison
            .incomparable_reasons
            .iter()
            .any(|reason| reason.contains("dataset_version is unknown")));
        assert!(comparison
            .incomparable_reasons
            .iter()
            .any(|reason| reason.contains("environment is unknown")));
    }

    #[tokio::test]
    async fn changed_case_input_is_incomparable() {
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", good_run());
        let baseline = AgentTaskRunner::new()
            .run(
                &AgentTaskDataset::new(vec![task()])
                    .with_dataset_version("v1")
                    .with_environment("env"),
                &agent,
            )
            .await
            .unwrap();
        let candidate = AgentTaskRunner::new()
            .run(
                &AgentTaskDataset::new(vec![AgentTask::new("case-1", "3+3?")])
                    .with_dataset_version("v1")
                    .with_environment("env"),
                &agent,
            )
            .await
            .unwrap();

        let comparison = compare_agent_reports(&baseline, &candidate);
        assert!(!comparison.comparable);
        assert!(comparison
            .incomparable_reasons
            .iter()
            .any(|reason| reason.contains("task set differs")));
    }

    #[tokio::test]
    async fn added_or_dropped_case_is_incomparable() {
        let mut baseline_agent = ScriptedAgent::new();
        baseline_agent.insert("case-1", good_run());
        let mut candidate_agent = ScriptedAgent::new();
        candidate_agent.insert("case-1", good_run());
        candidate_agent.insert("case-2", good_run());

        let baseline_dataset = AgentTaskDataset::new(vec![task()])
            .with_dataset_version("v1")
            .with_environment("env");
        let candidate_dataset =
            AgentTaskDataset::new(vec![task(), AgentTask::new("case-2", "extra")])
                .with_dataset_version("v1")
                .with_environment("env");

        let baseline = AgentTaskRunner::new()
            .run(&baseline_dataset, &baseline_agent)
            .await
            .unwrap();
        let candidate = AgentTaskRunner::new()
            .run(&candidate_dataset, &candidate_agent)
            .await
            .unwrap();

        let comparison = compare_agent_reports(&baseline, &candidate);
        assert!(!comparison.comparable);
        assert_eq!(comparison.summary.added, 1);
        assert!(comparison
            .incomparable_reasons
            .iter()
            .any(|reason| reason.contains("case set differs")));
    }

    #[tokio::test]
    async fn comparison_marks_version_mismatch_incomparable() {
        let mut agent = ScriptedAgent::new();
        agent.insert("case-1", good_run());
        let baseline = AgentTaskRunner::new()
            .run(
                &AgentTaskDataset::new(vec![task()]).with_dataset_version("v1"),
                &agent,
            )
            .await
            .unwrap();
        let candidate = AgentTaskRunner::new()
            .run(
                &AgentTaskDataset::new(vec![task()]).with_dataset_version("v2"),
                &agent,
            )
            .await
            .unwrap();

        let comparison = compare_agent_reports(&baseline, &candidate);
        assert!(!comparison.comparable);
        assert!(!comparison.incomparable_reasons.is_empty());
        assert_eq!(comparison.summary.unchanged, 1);
    }

    #[tokio::test]
    async fn duplicate_case_ids_are_rejected() {
        let dataset = AgentTaskDataset::new(vec![
            AgentTask::new("case-1", "first"),
            AgentTask::new("case-1", "second"),
        ]);
        let agent = ScriptedAgent::new();
        let error = AgentTaskRunner::new()
            .run(&dataset, &agent)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("duplicate AgentTask case_id"));
    }

    #[tokio::test]
    async fn jsonl_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tasks.jsonl");
        std::fs::write(&path, serde_json::to_string(&task()).unwrap()).unwrap();
        let dataset = AgentTaskDataset::from_jsonl(path.to_str().unwrap())
            .await
            .unwrap();
        assert_eq!(dataset.len(), 1);
        assert_eq!(dataset.tasks[0].case_id, "case-1");
    }
}
