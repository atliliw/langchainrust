//! Reliability evaluation across repeated independent trials (0.37.0 F11).
//!
//! A reliability plan fixes the number of independent trials `k`, the binary
//! pass threshold, and the expected `(task, group)` pairs *before* any result
//! is observed. Two ratios are reported side by side:
//!
//! - `pass@k`: at least one of the `k` independent trials passed;
//! - `pass^k`: all `k` independent trials passed.
//!
//! Retries inside one trial are recorded on the trial but never counted as
//! additional independent trials. Incomplete groups (fewer than `k` trials) and
//! groups with an infrastructure failure are excluded from the primary ratios
//! and listed separately. An end-to-end ratio that counts them as failures is
//! reported alongside, with the denominator stated explicitly.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::verifier::Verifier;

static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(1);

fn unique_run_prefix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed);
    format!("run-{}-{nanos}-{sequence}", std::process::id())
}

/// Resource limits attached to a trial/group, recorded for traceability.
///
/// Enforcement: [`ReliabilityRunner`] enforces `max_duration_ms` per trial
/// attempt with a timeout (a timeout is retryable and is recorded as an
/// infrastructure failure once retries are exhausted).
/// `max_tokens`, `max_cost_usd` and `max_memory_mb` are passed to the agent via
/// [`TrialSpec::resource_limits`] and are advisory: the agent must honor them
/// and report usage/errors itself. `max_concurrency` is also advisory; the
/// runner currently executes trials sequentially (concurrency 1), so it never
/// exceeds a declared limit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrialResourceLimits {
    /// Wall-clock limit per trial attempt, in milliseconds (enforced by
    /// [`ReliabilityRunner`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
    /// Token limit per trial (advisory; the agent must honor it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Cost limit per trial, in USD (advisory; the agent must honor it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    /// Memory limit per trial, in MB (advisory; the agent must honor it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_mb: Option<u64>,
    /// Maximum concurrent trials (advisory; the runner currently runs
    /// sequentially, which never exceeds a declared limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrency: Option<u32>,
}

impl TrialResourceLimits {
    /// Creates empty limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the wall-clock limit.
    pub fn with_max_duration_ms(mut self, max_duration_ms: u64) -> Self {
        self.max_duration_ms = Some(max_duration_ms);
        self
    }

    /// Sets the token limit.
    pub fn with_max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the cost limit.
    pub fn with_max_cost_usd(mut self, max_cost_usd: f64) -> Self {
        self.max_cost_usd = Some(max_cost_usd);
        self
    }

    /// Sets the memory limit.
    pub fn with_max_memory_mb(mut self, max_memory_mb: u64) -> Self {
        self.max_memory_mb = Some(max_memory_mb);
        self
    }

    /// Sets the maximum concurrency.
    pub fn with_max_concurrency(mut self, max_concurrency: u32) -> Self {
        self.max_concurrency = Some(max_concurrency);
        self
    }
}

/// How a trial verdict was produced.
///
/// Model judges should carry their version so human calibration records can be
/// related to the exact judge that was used. Calibration statistics live in
/// [`crate::judge_reliability`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JudgementSource {
    /// Deterministic code assertion.
    Code,
    /// Model judge with its identifier and version.
    ModelJudge {
        /// Judge model identifier.
        judge: String,
        /// Judge prompt/version identifier.
        version: String,
    },
    /// Human reviewer.
    Human {
        /// Reviewer identifier.
        reviewer: String,
    },
}

/// One independent trial result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialResult {
    /// Task id.
    pub task_id: String,
    /// Configuration/group id (for example a model or prompt variant).
    pub group_id: String,
    /// Zero-based independent trial index, `0..k`.
    pub trial_index: usize,
    /// Binary pass verdict from the judge when no score threshold applies.
    pub passed: bool,
    /// Optional partial score in `0.0..=1.0`. When present it is compared with
    /// the plan's `pass_threshold` for the binary verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Infrastructure failure (timeout, provider outage, sandbox failure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infra_error: Option<String>,
    /// Wall-clock latency of the trial in milliseconds, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Known cost of the trial in USD. `None` means unknown and is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Retries performed inside this trial. They do not create new trials.
    #[serde(default)]
    pub retries: u32,
    /// Who/what judged the trial.
    pub source: JudgementSource,
    /// Optional reference to the trace/run produced by the trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_ref: Option<String>,
    /// Optional effective configuration fingerprint (model, options, hardware).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// Effective resource limits applied to this trial, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_limits: Option<TrialResourceLimits>,
    /// Optional model-judge rationale/evidence text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_rationale: Option<String>,
    /// Wall-clock time spent in the model-judge call, when a judge ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_latency_ms: Option<u64>,
    /// Cost reported by the model-judge call, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_cost_usd: Option<f64>,
    /// Tokens reported by the model-judge call, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_tokens: Option<u64>,
}

impl TrialResult {
    /// Creates a trial result with the required identity fields.
    pub fn new(
        task_id: impl Into<String>,
        group_id: impl Into<String>,
        trial_index: usize,
        passed: bool,
    ) -> Self {
        Self {
            task_id: task_id.into(),
            group_id: group_id.into(),
            trial_index,
            passed,
            score: None,
            infra_error: None,
            latency_ms: None,
            cost_usd: None,
            retries: 0,
            source: JudgementSource::Code,
            trace_ref: None,
            config_fingerprint: None,
            resource_limits: None,
            judge_rationale: None,
            judge_latency_ms: None,
            judge_cost_usd: None,
            judge_tokens: None,
        }
    }

    /// Attaches a partial score.
    pub fn with_score(mut self, score: f64) -> Self {
        self.score = Some(score);
        self
    }

    /// Marks the trial as an infrastructure failure.
    pub fn with_infra_error(mut self, error: impl Into<String>) -> Self {
        self.infra_error = Some(error.into());
        self
    }

    /// Records trial latency.
    pub fn with_latency_ms(mut self, latency_ms: u64) -> Self {
        self.latency_ms = Some(latency_ms);
        self
    }

    /// Records trial cost.
    pub fn with_cost_usd(mut self, cost_usd: f64) -> Self {
        self.cost_usd = Some(cost_usd);
        self
    }

    /// Records in-trial retries (never counted as independent trials).
    pub fn with_retries(mut self, retries: u32) -> Self {
        self.retries = retries;
        self
    }

    /// Sets the judgement source.
    pub fn with_source(mut self, source: JudgementSource) -> Self {
        self.source = source;
        self
    }

    /// Records the trace reference for this trial.
    pub fn with_trace_ref(mut self, trace_ref: impl Into<String>) -> Self {
        self.trace_ref = Some(trace_ref.into());
        self
    }

    /// Records the effective configuration fingerprint.
    pub fn with_config_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.config_fingerprint = Some(fingerprint.into());
        self
    }

    /// Records the effective resource limits applied to this trial.
    pub fn with_resource_limits(mut self, limits: TrialResourceLimits) -> Self {
        self.resource_limits = Some(limits);
        self
    }

    /// Records the model judge's rationale/evidence for this trial.
    pub fn with_judge_rationale(mut self, rationale: impl Into<String>) -> Self {
        self.judge_rationale = Some(rationale.into());
        self
    }

    /// Records the wall-clock latency of the model-judge call.
    pub fn with_judge_latency_ms(mut self, latency_ms: u64) -> Self {
        self.judge_latency_ms = Some(latency_ms);
        self
    }

    /// Records cost reported by the model-judge call.
    pub fn with_judge_cost_usd(mut self, cost_usd: f64) -> Self {
        self.judge_cost_usd = Some(cost_usd);
        self
    }

    /// Records tokens reported by the model-judge call.
    pub fn with_judge_tokens(mut self, tokens: u64) -> Self {
        self.judge_tokens = Some(tokens);
        self
    }

    fn effective_passed(&self, threshold: f64) -> bool {
        if self.infra_error.is_some() {
            return false;
        }
        match self.score {
            Some(score) => score >= threshold,
            None => self.passed,
        }
    }
}

/// One expected `(task, group)` cell in a reliability plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskGroupSpec {
    /// Task id.
    pub task_id: String,
    /// Group/configuration id.
    pub group_id: String,
    /// Optional configuration fingerprint expected for this group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
}

impl TaskGroupSpec {
    /// Creates a group spec.
    pub fn new(task_id: impl Into<String>, group_id: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            group_id: group_id.into(),
            config_fingerprint: None,
        }
    }
}

/// Reliability plan fixed before running trials.
#[derive(Debug, Clone, PartialEq)]
pub struct ReliabilityPlan {
    /// Number of independent trials per `(task, group)`.
    pub k: usize,
    /// Fixed binary pass threshold for partial scores.
    pub pass_threshold: f64,
    /// Expected `(task, group)` pairs.
    pub groups: Vec<TaskGroupSpec>,
}

impl ReliabilityPlan {
    /// Builds a plan with the default binary threshold of `1.0`.
    pub fn new(k: usize, groups: Vec<TaskGroupSpec>) -> Result<Self, ReliabilityError> {
        if k == 0 {
            return Err(ReliabilityError::InvalidK);
        }
        let unique: BTreeSet<(&str, &str)> = groups
            .iter()
            .map(|group| (group.task_id.as_str(), group.group_id.as_str()))
            .collect();
        if unique.len() != groups.len() {
            return Err(ReliabilityError::DuplicateGroup);
        }
        Ok(Self {
            k,
            pass_threshold: 1.0,
            groups,
        })
    }

    /// Sets the binary pass threshold applied to partial scores.
    pub fn with_pass_threshold(mut self, threshold: f64) -> Result<Self, ReliabilityError> {
        if !(0.0..=1.0).contains(&threshold) || threshold.is_nan() {
            return Err(ReliabilityError::InvalidThreshold(threshold));
        }
        self.pass_threshold = threshold;
        Ok(self)
    }
}

/// Reliability aggregation errors.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ReliabilityError {
    /// `k` must be at least 1.
    #[error("k must be at least 1")]
    InvalidK,
    /// Pass threshold must be within `0.0..=1.0`.
    #[error("pass threshold {0} must be within 0.0..=1.0")]
    InvalidThreshold(f64),
    /// The plan lists the same `(task, group)` twice.
    #[error("plan contains a duplicate (task, group) pair")]
    DuplicateGroup,
    /// Two trials share the same `(task, group, trial_index)`.
    #[error("duplicate trial {trial_index} for task '{task_id}' group '{group_id}'")]
    DuplicateTrial {
        /// Task id.
        task_id: String,
        /// Group id.
        group_id: String,
        /// Duplicated trial index.
        trial_index: usize,
    },
    /// A trial index is outside `0..k`.
    #[error("trial index {trial_index} is outside 0..{k}")]
    TrialIndexOutOfRange {
        /// Offending index.
        trial_index: usize,
        /// Planned number of trials.
        k: usize,
    },
    /// A trial references a `(task, group)` that the plan did not declare.
    #[error("trial for undeclared group task '{task_id}' group '{group_id}'")]
    UndeclaredGroup {
        /// Task id.
        task_id: String,
        /// Group id.
        group_id: String,
    },
    /// A partial score is outside `0.0..=1.0`.
    #[error("trial score {0} must be within 0.0..=1.0")]
    InvalidScore(f64),
    /// A planned task id has no task definition.
    #[error("task '{0}' is declared in the plan but missing from the task list")]
    MissingTask(String),
    /// Two task definitions share the same task id.
    #[error("duplicate task definition for task '{0}'")]
    DuplicateTask(String),
    /// A task was passed to the runner but not declared in the plan.
    #[error("task '{0}' is not declared in the reliability plan")]
    UnexpectedTask(String),
    /// A task appears in both evaluation splits or is tagged for the wrong split.
    #[error("task '{0}' conflicts with the exploration/regression split")]
    TaskSplitConflict(String),
    /// A planned group id has no group configuration.
    #[error("group '{0}' is declared in the plan but has no ReliabilityGroupConfig")]
    MissingGroupConfig(String),
    /// A group configuration is declared twice.
    #[error("duplicate ReliabilityGroupConfig for group '{0}'")]
    DuplicateGroupConfig(String),
    /// Creating or cleaning an isolated trial workspace failed.
    #[error("trial workspace error: {0}")]
    Workspace(String),
    /// A trial cost is negative or not finite.
    #[error("trial cost {0} must be a finite non-negative USD amount")]
    InvalidCost(f64),
    /// A trial config fingerprint contradicts the plan's expected fingerprint.
    #[error("config fingerprint mismatch for task '{task_id}' group '{group_id}': expected '{expected}', got '{actual}'")]
    ConfigFingerprintMismatch {
        /// Task id.
        task_id: String,
        /// Group id.
        group_id: String,
        /// Expected fingerprint from the plan.
        expected: String,
        /// Actual fingerprint on the trial.
        actual: String,
    },
    /// Plan and group config declare different expected fingerprints for a group.
    #[error(
        "conflicting config fingerprint for group '{group_id}': plan '{plan}', config '{config}'"
    )]
    ConflictingConfigFingerprint {
        /// Group id.
        group_id: String,
        /// Fingerprint declared by the plan.
        plan: String,
        /// Fingerprint declared by the group config.
        config: String,
    },
    /// A resource limit is invalid (for example max_concurrency = 0).
    #[error("invalid resource limits: {0}")]
    InvalidResourceLimits(String),
    /// Calibration input or a model judge call failed.
    #[error("reliability calibration error: {0}")]
    Calibration(String),
}

/// Aggregated result for one `(task, group)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupReport {
    /// Task id.
    pub task_id: String,
    /// Group id.
    pub group_id: String,
    /// Expected number of trials (`k`).
    pub expected_trials: usize,
    /// Observed trials.
    pub observed_trials: usize,
    /// Effective passed trials.
    pub passed_trials: usize,
    /// Trials with an infrastructure failure.
    pub infra_failed_trials: usize,
    /// Whether the group has exactly `k` trials and no infrastructure failure.
    pub complete: bool,
    /// `pass@k` for a complete group (`Some(true/false)`), otherwise `None`.
    pub pass_at_k: Option<bool>,
    /// `pass^k` for a complete group (`Some(true/false)`), otherwise `None`.
    pub pass_pow_k: Option<bool>,
    /// Mean partial score over trials that reported one.
    pub mean_score: Option<f64>,
    /// Mean latency over trials that reported it.
    pub mean_latency_ms: Option<u64>,
    /// Total cost when every observed trial reported a cost.
    pub total_cost_usd: Option<f64>,
    /// Number of observed trials whose cost is unknown.
    pub unknown_cost_trials: usize,
    /// Sum of in-trial retries (informational only).
    pub total_retries: u32,
    /// Trials whose verdict came from a model judge.
    #[serde(default)]
    pub judge_trials: usize,
    /// Model-judge failures/timeouts in this group.
    #[serde(default)]
    pub judge_failures: usize,
    /// Total judge cost when every judge trial reported one (and at least one judge ran).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_cost_usd: Option<f64>,
    /// Judge trials whose cost is unknown.
    #[serde(default)]
    pub unknown_judge_cost_trials: usize,
    /// Total judge tokens when every judge trial reported them (and at least one judge ran).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_tokens: Option<u64>,
    /// Judge trials whose token usage is unknown.
    #[serde(default)]
    pub unknown_judge_token_trials: usize,
    /// Mean model-judge wall-clock latency across judge trials that reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_judge_latency_ms: Option<u64>,
}

/// Reliability report over a whole plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialReliabilityReport {
    /// Planned independent trials per group.
    pub k: usize,
    /// Binary pass threshold.
    pub pass_threshold: f64,
    /// Per-group reports in plan order.
    pub groups: Vec<GroupReport>,
    /// Planned group count.
    pub expected_groups: usize,
    /// Groups included in the primary denominators.
    pub complete_groups: usize,
    /// `pass@k` over complete groups.
    pub pass_at_k: Option<f64>,
    /// `pass^k` over complete groups.
    pub pass_pow_k: Option<f64>,
    /// End-to-end `pass@k`: missing/infra groups count as failures.
    pub e2e_pass_at_k: Option<f64>,
    /// End-to-end `pass^k`: missing/infra groups count as failures.
    pub e2e_pass_pow_k: Option<f64>,
    /// Mean partial score over *complete* groups only. Incomplete or
    /// infrastructure-contaminated groups are excluded from this primary mean.
    pub mean_partial_score: Option<f64>,
    /// Mean partial score across all observed trials that reported one
    /// (including incomplete/infra-contaminated groups), for reference only.
    #[serde(default)]
    pub mean_partial_score_all: Option<f64>,
    /// Total observed trials.
    pub total_trials: usize,
    /// Total cost when every observed trial reported one.
    pub total_cost_usd: Option<f64>,
    /// Observed trials whose cost is unknown.
    pub unknown_cost_trials: usize,
    /// Mean latency across trials that reported it. In model-judge mode this
    /// includes both the agent attempt and the judge call.
    pub mean_latency_ms: Option<u64>,
    /// Number of trials whose verdict came from a model judge.
    #[serde(default)]
    pub judge_trials: usize,
    /// Number of model-judge calls that failed or timed out.
    #[serde(default)]
    pub judge_failures: usize,
    /// Number of model-judge failures caused by timeout.
    #[serde(default)]
    pub judge_timeouts: usize,
    /// Readable list of model-judge failures: `task/group#trial: error`.
    #[serde(default)]
    pub judge_errors: Vec<String>,
    /// Total model-judge cost when every judge trial reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_judge_cost_usd: Option<f64>,
    /// Judge trials whose cost is unknown.
    #[serde(default)]
    pub unknown_judge_cost_trials: usize,
    /// Total model-judge tokens when every judge trial reported them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_judge_tokens: Option<u64>,
    /// Judge trials whose token usage is unknown.
    #[serde(default)]
    pub unknown_judge_token_trials: usize,
    /// Mean model-judge wall-clock latency across judge trials that reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_judge_latency_ms: Option<u64>,
    /// Explicit caveats for missing data, infra failures and denominators.
    pub caveats: Vec<String>,
    /// Individual trial results, so every aggregate traces back to a single
    /// trial (trace reference, retries, resource limits and configuration).
    #[serde(default)]
    pub trials: Vec<TrialResult>,
}

impl TrialReliabilityReport {
    /// Single-line textual summary suitable for logs.
    pub fn summary_line(&self) -> String {
        let ratio = |value: Option<f64>| {
            value.map_or_else(|| "n/a".to_string(), |value| format!("{value:.3}"))
        };
        format!(
            "reliability k={} pass@k={} pass^k={} e2e_pass@k={} e2e_pass^k={} complete_groups={}/{} trials={}",
            self.k,
            ratio(self.pass_at_k),
            ratio(self.pass_pow_k),
            ratio(self.e2e_pass_at_k),
            ratio(self.e2e_pass_pow_k),
            self.complete_groups,
            self.expected_groups,
            self.total_trials,
        )
    }

    /// Renders the report as a Markdown table plus caveats.
    pub fn to_markdown(&self) -> String {
        let mut out = String::from(
            "| Task | Group | Trials | Passed | Infra | pass@k | pass^k | Mean score | Mean latency (ms) | Cost (USD) | Judge trials | Judge cost (USD) | Judge tokens | Judge failures | Mean judge latency (ms) |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        );
        for group in &self.groups {
            let bool_cell = |value: Option<bool>| match value {
                Some(true) => "yes",
                Some(false) => "no",
                None => "n/a",
            };
            let number_cell = |value: Option<f64>| {
                value.map_or_else(|| "n/a".to_string(), |value| format!("{value:.3}"))
            };
            let cost = match group.total_cost_usd {
                Some(cost) => format!("{cost:.4}"),
                None if group.unknown_cost_trials > 0 => {
                    format!("unknown ({} trials)", group.unknown_cost_trials)
                }
                None => "n/a".to_string(),
            };
            let judge_cost = match group.judge_cost_usd {
                Some(cost) => format!("{cost:.4}"),
                None if group.unknown_judge_cost_trials > 0 => {
                    format!("unknown ({} trials)", group.unknown_judge_cost_trials)
                }
                None => "n/a".to_string(),
            };
            let judge_tokens = match group.judge_tokens {
                Some(tokens) => tokens.to_string(),
                None if group.unknown_judge_token_trials > 0 => {
                    format!("unknown ({} trials)", group.unknown_judge_token_trials)
                }
                None => "n/a".to_string(),
            };
            out.push_str(&format!(
                "| {} | {} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                group.task_id,
                group.group_id,
                group.observed_trials,
                group.expected_trials,
                group.passed_trials,
                group.infra_failed_trials,
                bool_cell(group.pass_at_k),
                bool_cell(group.pass_pow_k),
                number_cell(group.mean_score),
                group
                    .mean_latency_ms
                    .map_or_else(|| "n/a".to_string(), |value| value.to_string()),
                cost,
                group.judge_trials,
                judge_cost,
                judge_tokens,
                group.judge_failures,
                group
                    .mean_judge_latency_ms
                    .map_or_else(|| "n/a".to_string(), |value| value.to_string()),
            ));
        }
        out.push('\n');
        out.push_str(&self.summary_line());
        out.push('\n');
        for caveat in &self.caveats {
            out.push_str(&format!("- {caveat}\n"));
        }
        out
    }
}

/// Validates the public fields of a plan (also used for plans constructed via
/// struct literal syntax, which bypass [`ReliabilityPlan::new`]).
fn validate_plan(plan: &ReliabilityPlan) -> Result<(), ReliabilityError> {
    if plan.k == 0 {
        return Err(ReliabilityError::InvalidK);
    }
    if !(0.0..=1.0).contains(&plan.pass_threshold) || !plan.pass_threshold.is_finite() {
        return Err(ReliabilityError::InvalidThreshold(plan.pass_threshold));
    }
    let mut seen = BTreeSet::new();
    for group in &plan.groups {
        if !seen.insert((group.task_id.as_str(), group.group_id.as_str())) {
            return Err(ReliabilityError::DuplicateGroup);
        }
    }
    Ok(())
}

/// Aggregates trial results according to a pre-declared reliability plan.
pub fn aggregate_reliability(
    plan: &ReliabilityPlan,
    trials: &[TrialResult],
) -> Result<TrialReliabilityReport, ReliabilityError> {
    validate_plan(plan)?;
    let planned: BTreeMap<(String, String), &TaskGroupSpec> = plan
        .groups
        .iter()
        .map(|group| ((group.task_id.clone(), group.group_id.clone()), group))
        .collect();
    let mut buckets: BTreeMap<(String, String), Vec<&TrialResult>> = BTreeMap::new();
    let mut seen: BTreeSet<(String, String, usize)> = BTreeSet::new();
    for trial in trials {
        if trial.trial_index >= plan.k {
            return Err(ReliabilityError::TrialIndexOutOfRange {
                trial_index: trial.trial_index,
                k: plan.k,
            });
        }
        if let Some(score) = trial.score {
            if !(0.0..=1.0).contains(&score) || !score.is_finite() {
                return Err(ReliabilityError::InvalidScore(score));
            }
        }
        if let Some(cost) = trial.cost_usd {
            if !cost.is_finite() || cost < 0.0 {
                return Err(ReliabilityError::InvalidCost(cost));
            }
        }
        if let Some(cost) = trial.judge_cost_usd {
            if !cost.is_finite() || cost < 0.0 {
                return Err(ReliabilityError::InvalidCost(cost));
            }
        }
        let key = (trial.task_id.clone(), trial.group_id.clone());
        let Some(spec) = planned.get(&key) else {
            return Err(ReliabilityError::UndeclaredGroup {
                task_id: trial.task_id.clone(),
                group_id: trial.group_id.clone(),
            });
        };
        if let Some(expected) = &spec.config_fingerprint {
            if trial.config_fingerprint.as_deref() != Some(expected.as_str()) {
                return Err(ReliabilityError::ConfigFingerprintMismatch {
                    task_id: trial.task_id.clone(),
                    group_id: trial.group_id.clone(),
                    expected: expected.clone(),
                    actual: trial
                        .config_fingerprint
                        .clone()
                        .unwrap_or_else(|| "<missing>".to_string()),
                });
            }
        }
        if !seen.insert((key.0.clone(), key.1.clone(), trial.trial_index)) {
            return Err(ReliabilityError::DuplicateTrial {
                task_id: trial.task_id.clone(),
                group_id: trial.group_id.clone(),
                trial_index: trial.trial_index,
            });
        }
        buckets.entry(key).or_default().push(trial);
    }

    let mut groups = Vec::with_capacity(plan.groups.len());
    let mut complete_groups = 0usize;
    let mut pass_at_k_hits = 0usize;
    let mut pass_pow_k_hits = 0usize;
    let mut e2e_pass_at_k_hits = 0usize;
    let mut e2e_pass_pow_k_hits = 0usize;
    let mut missing_groups = Vec::new();
    let mut infra_groups = Vec::new();
    let mut complete_score_sum = 0.0f64;
    let mut complete_score_count = 0usize;
    let mut all_score_sum = 0.0f64;
    let mut all_score_count = 0usize;
    let mut latency_sum = 0u128;
    let mut latency_count = 0usize;
    let mut total_cost = 0.0f64;
    let mut total_cost_known = true;
    let mut unknown_cost_trials = 0usize;
    let mut total_trials = 0usize;
    let mut judge_trials_total = 0usize;
    let mut judge_failures_total = 0usize;
    let mut judge_timeouts_total = 0usize;
    let mut judge_errors: Vec<String> = Vec::new();
    let mut total_judge_cost = 0.0f64;
    let mut total_judge_cost_known = true;
    let mut unknown_judge_cost_trials = 0usize;
    let mut total_judge_tokens: u128 = 0;
    let mut total_judge_tokens_known = true;
    let mut unknown_judge_token_trials = 0usize;
    let mut judge_latency_sum = 0u128;
    let mut judge_latency_count = 0usize;

    for spec in &plan.groups {
        let key = (spec.task_id.clone(), spec.group_id.clone());
        let observed = buckets.remove(&key).unwrap_or_default();
        let observed_trials = observed.len();
        total_trials += observed_trials;
        let passed_trials = observed
            .iter()
            .filter(|trial| trial.effective_passed(plan.pass_threshold))
            .count();
        let infra_failed_trials = observed
            .iter()
            .filter(|trial| trial.infra_error.is_some())
            .count();
        let complete = observed_trials == plan.k && infra_failed_trials == 0;
        let group_scores: Vec<f64> = observed.iter().filter_map(|trial| trial.score).collect();
        let mean_score = if group_scores.is_empty() {
            None
        } else {
            Some(group_scores.iter().sum::<f64>() / group_scores.len() as f64)
        };
        let latencies: Vec<u64> = observed
            .iter()
            .filter_map(|trial| trial.latency_ms)
            .collect();
        let mean_latency_ms = if latencies.is_empty() {
            None
        } else {
            Some(
                u64::try_from(
                    latencies.iter().map(|value| *value as u128).sum::<u128>()
                        / latencies.len() as u128,
                )
                .unwrap_or(u64::MAX),
            )
        };
        let mut group_cost = 0.0f64;
        let mut group_unknown_cost = 0usize;
        for trial in &observed {
            match trial.cost_usd {
                Some(cost) => {
                    if !cost.is_finite() || cost < 0.0 {
                        return Err(ReliabilityError::InvalidCost(cost));
                    }
                    group_cost += cost;
                    total_cost += cost;
                    if !group_cost.is_finite() || !total_cost.is_finite() {
                        return Err(ReliabilityError::InvalidCost(cost));
                    }
                }
                None => {
                    group_unknown_cost += 1;
                    unknown_cost_trials += 1;
                    total_cost_known = false;
                }
            }
        }
        let group_total_cost = if observed_trials > 0 && group_unknown_cost == 0 {
            Some(group_cost)
        } else {
            None
        };
        let (pass_at_k, pass_pow_k) = if complete {
            (Some(passed_trials >= 1), Some(passed_trials == plan.k))
        } else {
            (None, None)
        };
        if complete {
            complete_groups += 1;
            if passed_trials >= 1 {
                pass_at_k_hits += 1;
                e2e_pass_at_k_hits += 1;
            }
            if passed_trials == plan.k {
                pass_pow_k_hits += 1;
                e2e_pass_pow_k_hits += 1;
            }
        } else if observed_trials < plan.k {
            missing_groups.push(format!("{}/{}", spec.task_id, spec.group_id));
        } else {
            // Complete in count but contaminated by infrastructure failures.
            infra_groups.push(format!("{}/{}", spec.task_id, spec.group_id));
        }
        for trial in &observed {
            if let Some(score) = trial.score {
                all_score_sum += score;
                all_score_count += 1;
                if complete {
                    complete_score_sum += score;
                    complete_score_count += 1;
                }
            }
            if let Some(latency) = trial.latency_ms {
                latency_sum += latency as u128;
                latency_count += 1;
            }
        }
        let judge_trials = observed
            .iter()
            .filter(|trial| matches!(trial.source, JudgementSource::ModelJudge { .. }))
            .count();
        let judge_failures = observed
            .iter()
            .filter(|trial| {
                matches!(trial.source, JudgementSource::ModelJudge { .. })
                    && trial.infra_error.is_some()
            })
            .count();
        let mut group_judge_cost = 0.0f64;
        let mut group_unknown_judge_cost = 0usize;
        let mut group_judge_tokens: u128 = 0;
        let mut group_unknown_judge_tokens = 0usize;
        let mut group_judge_latency_sum = 0u128;
        let mut group_judge_latency_count = 0usize;
        for trial in &observed {
            if !matches!(trial.source, JudgementSource::ModelJudge { .. }) {
                continue;
            }
            if let Some(error) = &trial.infra_error {
                let is_timeout = error.contains("timed out");
                judge_failures_total += 1;
                if is_timeout {
                    judge_timeouts_total += 1;
                }
                judge_errors.push(format!(
                    "{}/{}#{}: {}",
                    trial.task_id, trial.group_id, trial.trial_index, error
                ));
            }
            match trial.judge_cost_usd {
                Some(cost) => {
                    if !cost.is_finite() || cost < 0.0 {
                        return Err(ReliabilityError::InvalidCost(cost));
                    }
                    group_judge_cost += cost;
                    total_judge_cost += cost;
                    if !group_judge_cost.is_finite() || !total_judge_cost.is_finite() {
                        return Err(ReliabilityError::InvalidCost(cost));
                    }
                }
                None => {
                    group_unknown_judge_cost += 1;
                    unknown_judge_cost_trials += 1;
                    total_judge_cost_known = false;
                }
            }
            match trial.judge_tokens {
                Some(tokens) => {
                    group_judge_tokens += tokens as u128;
                    total_judge_tokens += tokens as u128;
                }
                None => {
                    group_unknown_judge_tokens += 1;
                    unknown_judge_token_trials += 1;
                    total_judge_tokens_known = false;
                }
            }
            if let Some(latency) = trial.judge_latency_ms {
                group_judge_latency_sum += latency as u128;
                group_judge_latency_count += 1;
                judge_latency_sum += latency as u128;
                judge_latency_count += 1;
            }
        }
        judge_trials_total += judge_trials;
        let group_judge_cost_usd = if judge_trials > 0 && group_unknown_judge_cost == 0 {
            Some(group_judge_cost)
        } else {
            None
        };
        let group_judge_tokens = if judge_trials > 0 && group_unknown_judge_tokens == 0 {
            Some(u64::try_from(group_judge_tokens).unwrap_or(u64::MAX))
        } else {
            None
        };
        let group_mean_judge_latency = if group_judge_latency_count == 0 {
            None
        } else {
            Some(
                u64::try_from(group_judge_latency_sum / group_judge_latency_count as u128)
                    .unwrap_or(u64::MAX),
            )
        };
        groups.push(GroupReport {
            task_id: spec.task_id.clone(),
            group_id: spec.group_id.clone(),
            expected_trials: plan.k,
            observed_trials,
            passed_trials,
            infra_failed_trials,
            complete,
            pass_at_k,
            pass_pow_k,
            mean_score,
            mean_latency_ms,
            total_cost_usd: group_total_cost,
            unknown_cost_trials: group_unknown_cost,
            total_retries: observed.iter().map(|trial| trial.retries).sum(),
            judge_trials,
            judge_failures,
            judge_cost_usd: group_judge_cost_usd,
            unknown_judge_cost_trials: group_unknown_judge_cost,
            judge_tokens: group_judge_tokens,
            unknown_judge_token_trials: group_unknown_judge_tokens,
            mean_judge_latency_ms: group_mean_judge_latency,
        });
    }

    let expected_groups = plan.groups.len();
    let ratio = |hits: usize, denominator: usize| -> Option<f64> {
        if denominator == 0 {
            None
        } else {
            Some(hits as f64 / denominator as f64)
        }
    };
    let pass_at_k = ratio(pass_at_k_hits, complete_groups);
    let pass_pow_k = ratio(pass_pow_k_hits, complete_groups);
    // End-to-end: every planned group contributes to the denominator; missing
    // or infrastructure-contaminated groups cannot contribute a pass.
    let e2e_pass_at_k = ratio(e2e_pass_at_k_hits, expected_groups);
    let e2e_pass_pow_k = ratio(e2e_pass_pow_k_hits, expected_groups);

    let mut caveats = Vec::new();
    if complete_groups == 0 && expected_groups > 0 {
        caveats.push(
            "no complete group without infrastructure failures; pass@k and pass^k are not available"
                .to_string(),
        );
    }
    if !missing_groups.is_empty() {
        caveats.push(format!(
            "incomplete groups excluded from pass@k/pass^k: {}",
            missing_groups.join(", ")
        ));
    }
    if !infra_groups.is_empty() {
        caveats.push(format!(
            "infrastructure failures excluded from pass@k/pass^k: {}",
            infra_groups.join(", ")
        ));
    }
    if e2e_pass_at_k.is_some() {
        caveats.push(format!(
            "end-to-end ratios use all {expected_groups} planned groups as the denominator and count missing or infrastructure-failed groups as failures"
        ));
    }
    if unknown_cost_trials > 0 {
        caveats.push(format!(
            "{unknown_cost_trials} trial(s) reported unknown cost; total cost is not shown"
        ));
    }
    if trials.iter().any(|trial| trial.retries > 0) {
        caveats.push(
            "in-trial retries are recorded but never counted as independent trials".to_string(),
        );
    }
    if all_score_count > complete_score_count {
        caveats.push(
            "mean_partial_score uses complete groups only; mean_partial_score_all includes trials from incomplete or infrastructure-contaminated groups"
                .to_string(),
        );
    }
    if judge_trials_total > 0 {
        caveats.push(
            "model-judge cost/tokens are reported separately in total_judge_cost_usd/total_judge_tokens; total_cost_usd covers agent-reported trial cost only, while mean_latency_ms spans agent+judge time; mean_latency_ms and mean_judge_latency_ms include all observed trials (including incomplete and infrastructure-failed groups), unlike mean_partial_score which uses complete groups only"
                .to_string(),
        );
    }
    if judge_failures_total > 0 {
        caveats.push(format!(
            "{judge_failures_total} model-judge call(s) failed ({judge_timeouts_total} timeout(s)); see judge_errors"
        ));
    }
    if judge_timeouts_total > 0 && (unknown_judge_cost_trials > 0 || unknown_judge_token_trials > 0)
    {
        caveats.push(
            "one or more model-judge calls were invoked then timed out; judge usage (cost/tokens) is unknown and total_judge_cost_usd/total_judge_tokens are not shown"
                .to_string(),
        );
    }
    if unknown_judge_cost_trials > 0 {
        caveats.push(format!(
            "{unknown_judge_cost_trials} judge trial(s) reported unknown cost; total_judge_cost_usd is not shown"
        ));
    }
    if unknown_judge_token_trials > 0 {
        caveats.push(format!(
            "{unknown_judge_token_trials} judge trial(s) reported unknown token usage; total_judge_tokens is not shown"
        ));
    }

    Ok(TrialReliabilityReport {
        k: plan.k,
        pass_threshold: plan.pass_threshold,
        groups,
        expected_groups,
        complete_groups,
        pass_at_k,
        pass_pow_k,
        e2e_pass_at_k,
        e2e_pass_pow_k,
        mean_partial_score: if complete_score_count == 0 {
            None
        } else {
            Some(complete_score_sum / complete_score_count as f64)
        },
        mean_partial_score_all: if all_score_count == 0 {
            None
        } else {
            Some(all_score_sum / all_score_count as f64)
        },
        total_trials,
        total_cost_usd: if total_cost_known && total_trials > 0 {
            Some(total_cost)
        } else {
            None
        },
        unknown_cost_trials,
        mean_latency_ms: if latency_count == 0 {
            None
        } else {
            Some(u64::try_from(latency_sum / latency_count as u128).unwrap_or(u64::MAX))
        },
        judge_trials: judge_trials_total,
        judge_failures: judge_failures_total,
        judge_timeouts: judge_timeouts_total,
        judge_errors,
        total_judge_cost_usd: if judge_trials_total > 0 && total_judge_cost_known {
            Some(total_judge_cost)
        } else {
            None
        },
        unknown_judge_cost_trials,
        total_judge_tokens: if judge_trials_total > 0 && total_judge_tokens_known {
            Some(u64::try_from(total_judge_tokens).unwrap_or(u64::MAX))
        } else {
            None
        },
        unknown_judge_token_trials,
        mean_judge_latency_ms: if judge_latency_count == 0 {
            None
        } else {
            Some(u64::try_from(judge_latency_sum / judge_latency_count as u128).unwrap_or(u64::MAX))
        },
        caveats,
        trials: trials.to_vec(),
    })
}

/// One task executed by a reliability trial.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReliabilityTask {
    /// Task id (must match the plan's `task_id`).
    pub task_id: String,
    /// Task input/prompt.
    pub input: String,
}

impl ReliabilityTask {
    /// Creates a task.
    pub fn new(task_id: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            input: input.into(),
        }
    }
}

/// Per-group configuration and limits used by [`ReliabilityRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityGroupConfig {
    /// Group/config id (for example `baseline` or `candidate`).
    pub group_id: String,
    /// Effective configuration fingerprint recorded with every trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// Resource limits recorded with every trial.
    #[serde(default)]
    pub resource_limits: TrialResourceLimits,
    /// Retries allowed *inside* one trial (never counted as independent trials).
    #[serde(default)]
    pub max_retries: u32,
}

impl ReliabilityGroupConfig {
    /// Creates a group configuration.
    pub fn new(group_id: impl Into<String>) -> Self {
        Self {
            group_id: group_id.into(),
            config_fingerprint: None,
            resource_limits: TrialResourceLimits::default(),
            max_retries: 0,
        }
    }

    /// Sets the configuration fingerprint.
    pub fn with_config_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.config_fingerprint = Some(fingerprint.into());
        self
    }

    /// Sets the resource limits.
    pub fn with_resource_limits(mut self, limits: TrialResourceLimits) -> Self {
        self.resource_limits = limits;
        self
    }

    /// Sets the number of retries allowed inside one trial.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }
}

/// Input passed to [`ReliabilityAgent::run_trial`] for one independent trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialSpec {
    /// Task id.
    pub task_id: String,
    /// Task input.
    pub input: String,
    /// Group/config id.
    pub group_id: String,
    /// Effective configuration fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// Zero-based independent trial index.
    pub trial_index: usize,
    /// Zero-based attempt inside this trial (only `> 0` after a retry).
    pub attempt: u32,
    /// Fresh isolated workspace directory for this trial/attempt.
    pub workspace: PathBuf,
    /// Resource limits the agent should respect for this trial.
    pub resource_limits: TrialResourceLimits,
}

/// Output of one trial attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialRunOutput {
    /// Binary pass verdict.
    pub passed: bool,
    /// Optional partial score in `0.0..=1.0`.
    pub score: Option<f64>,
    /// Cost in USD, when known.
    pub cost_usd: Option<f64>,
    /// Latency in milliseconds, when known.
    pub latency_ms: Option<u64>,
    /// Trace reference for this attempt.
    pub trace_ref: Option<String>,
    /// Judgement source.
    pub source: JudgementSource,
    /// Candidate output text passed to an optional model judge.
    pub candidate: String,
}

impl TrialRunOutput {
    /// Creates a passed/failed output.
    pub fn new(passed: bool) -> Self {
        Self {
            passed,
            score: None,
            cost_usd: None,
            latency_ms: None,
            trace_ref: None,
            source: JudgementSource::Code,
            candidate: String::new(),
        }
    }

    /// Attaches a partial score.
    pub fn with_score(mut self, score: f64) -> Self {
        self.score = Some(score);
        self
    }

    /// Records cost.
    pub fn with_cost_usd(mut self, cost_usd: f64) -> Self {
        self.cost_usd = Some(cost_usd);
        self
    }

    /// Records latency.
    pub fn with_latency_ms(mut self, latency_ms: u64) -> Self {
        self.latency_ms = Some(latency_ms);
        self
    }

    /// Records the trace reference.
    pub fn with_trace_ref(mut self, trace_ref: impl Into<String>) -> Self {
        self.trace_ref = Some(trace_ref.into());
        self
    }

    /// Sets the judgement source.
    pub fn with_source(mut self, source: JudgementSource) -> Self {
        self.source = source;
        self
    }

    /// Sets the candidate output text passed to an optional model judge.
    pub fn with_candidate(mut self, candidate: impl Into<String>) -> Self {
        self.candidate = candidate.into();
        self
    }
}

/// Executes one trial in a caller-owned isolated environment. An `Err` is an
/// infrastructure failure and is retried up to the group's `max_retries`.
#[async_trait]
pub trait ReliabilityAgent: Send + Sync {
    /// Runs one trial attempt. The workspace is a fresh directory dedicated to
    /// this task/group/trial and must not be shared with other trials.
    async fn run_trial(&self, spec: &TrialSpec) -> Result<TrialRunOutput, String>;
}

fn sanitize_component(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unnamed".to_string()
    } else {
        cleaned
    }
}

/// Output of a model judge over one trial candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelJudgeOutput {
    /// Normalized score in `0.0..=1.0`.
    pub score: f64,
    /// Optional rationale/evidence text recorded on the trial.
    pub rationale: Option<String>,
    /// Optional cost of the judge call, when known.
    pub cost_usd: Option<f64>,
    /// Optional tokens used by the judge call, when known.
    pub tokens: Option<u64>,
    /// Optional latency of the judge call; the runner also measures wall-clock
    /// time and records the measured value when this is absent.
    pub latency_ms: Option<u64>,
}

/// Model judge callable by [`ReliabilityRunner`].
#[async_trait]
pub trait ReliabilityModelJudge: Send + Sync {
    /// `(judge identifier, judge version)` recorded as the trial's
    /// [`JudgementSource::ModelJudge`].
    fn identity(&self) -> (String, String);
    /// Scores the candidate output for a task on a normalized `0.0..=1.0` scale.
    async fn judge(
        &self,
        task: &ReliabilityTask,
        candidate: &str,
    ) -> Result<ModelJudgeOutput, String>;
}

/// Adapts an existing fine-grained [`Verifier`] (for example
/// [`crate::JudgeVerifier`] backed by a chat model) into a
/// [`ReliabilityModelJudge`].
pub struct VerifierModelJudge {
    verifier: Arc<dyn Verifier>,
    judge: String,
    version: String,
}

impl VerifierModelJudge {
    /// Creates an adapter with an explicit judge identifier and version.
    pub fn new(
        judge: impl Into<String>,
        version: impl Into<String>,
        verifier: Arc<dyn Verifier>,
    ) -> Self {
        Self {
            verifier,
            judge: judge.into(),
            version: version.into(),
        }
    }
}

#[async_trait]
impl ReliabilityModelJudge for VerifierModelJudge {
    fn identity(&self) -> (String, String) {
        (self.judge.clone(), self.version.clone())
    }

    async fn judge(
        &self,
        task: &ReliabilityTask,
        candidate: &str,
    ) -> Result<ModelJudgeOutput, String> {
        let score = self
            .verifier
            .verify(&task.input, candidate)
            .await
            .map_err(|error| error.to_string())?;
        let normalized = score.normalized();
        if !normalized.is_finite() {
            return Err("model judge returned a non-finite score".to_string());
        }
        Ok(ModelJudgeOutput {
            score: normalized.clamp(0.0, 1.0),
            rationale: Some(format!(
                "verifier raw={} max={} confidence={}",
                score.score, score.max_score, score.confidence
            )),
            cost_usd: None,
            tokens: None,
            latency_ms: None,
        })
    }
}

fn cleanup_workspaces(workspaces: &[PathBuf], run_dir: Option<&Path>, keep: bool) {
    if keep {
        return;
    }
    for workspace in workspaces {
        let _ = std::fs::remove_dir_all(workspace);
    }
    if let Some(run_dir) = run_dir {
        // Remove the run directory (including any empty parent trial dirs) but
        // leave the caller's configured workspace_root untouched.
        let _ = std::fs::remove_dir_all(run_dir);
    }
}

/// Upper bound for a single trial duration (one leap year), keeping platform
/// clock arithmetic and `tokio::time::timeout` comfortably in range.
const MAX_TRIAL_DURATION_MS: u64 = 366 * 24 * 60 * 60 * 1000;

fn validate_group_limits(config: &ReliabilityGroupConfig) -> Result<(), ReliabilityError> {
    if config.resource_limits.max_concurrency == Some(0) {
        return Err(ReliabilityError::InvalidResourceLimits(format!(
            "group '{}' declares max_concurrency = 0",
            config.group_id
        )));
    }
    if let Some(limit_ms) = config.resource_limits.max_duration_ms {
        if limit_ms == 0 {
            return Err(ReliabilityError::InvalidResourceLimits(format!(
                "group '{}' declares max_duration_ms = 0",
                config.group_id
            )));
        }
        if limit_ms > MAX_TRIAL_DURATION_MS
            || Instant::now()
                .checked_add(Duration::from_millis(limit_ms))
                .is_none()
        {
            return Err(ReliabilityError::InvalidResourceLimits(format!(
                "group '{}' declares max_duration_ms = {limit_ms}, above the supported maximum of {MAX_TRIAL_DURATION_MS}ms",
                config.group_id
            )));
        }
    }
    if config
        .resource_limits
        .max_cost_usd
        .is_some_and(|cost| !cost.is_finite() || cost < 0.0)
    {
        return Err(ReliabilityError::InvalidCost(
            config.resource_limits.max_cost_usd.unwrap_or_default(),
        ));
    }
    Ok(())
}

/// Runs a [`ReliabilityPlan`] in isolated workspaces and aggregates the results.
///
/// Every trial attempt runs in a fresh workspace under a per-run unique prefix
/// (`run-<pid>-<nanos>-<sequence>`), so concurrent runners sharing the same
/// `workspace_root` never delete or reuse each other's directories. By default
/// trial workspaces are removed when the run finishes (including workspaces
/// left by retries/timeouts); call [`ReliabilityRunner::with_keep_workspaces`]
/// to retain them for inspection.
///
/// Resource-limit enforcement: `max_duration_ms` is enforced per trial attempt
/// by wrapping [`ReliabilityAgent::run_trial`] in `tokio::time::timeout`. A
/// timeout drops the trial future (agents with background tasks must cancel
/// them internally), counts as a failed attempt (retried up to `max_retries`,
/// then recorded as an infrastructure failure) and records the wall-clock
/// latency of the attempt. `max_tokens`, `max_cost_usd`, `max_memory_mb` and
/// `max_concurrency` are advisory declarations passed to the agent; the runner
/// executes trials sequentially (concurrency 1), so `max_concurrency` must not
/// be declared as 0.
///
/// An optional [`ReliabilityModelJudge`] can score each successful attempt's
/// candidate; its normalized score becomes the trial score, pass/fail is
/// derived from the plan's `pass_threshold`, and the trial records
/// [`JudgementSource::ModelJudge`] plus the judge's rationale.
pub struct ReliabilityRunner {
    plan: ReliabilityPlan,
    groups: Vec<ReliabilityGroupConfig>,
    agent: Arc<dyn ReliabilityAgent>,
    workspace_root: PathBuf,
    keep_workspaces: bool,
    model_judge: Option<Arc<dyn ReliabilityModelJudge>>,
}

impl ReliabilityRunner {
    /// Builds a runner. Every group referenced by the plan must have a
    /// [`ReliabilityGroupConfig`]; plan fields are validated even when built
    /// via struct literal syntax.
    pub fn new(
        plan: ReliabilityPlan,
        groups: Vec<ReliabilityGroupConfig>,
        agent: Arc<dyn ReliabilityAgent>,
        workspace_root: impl Into<PathBuf>,
    ) -> Result<Self, ReliabilityError> {
        validate_plan(&plan)?;
        let mut configured = BTreeSet::new();
        for group in &groups {
            validate_group_limits(group)?;
            if !configured.insert(group.group_id.clone()) {
                return Err(ReliabilityError::DuplicateGroupConfig(
                    group.group_id.clone(),
                ));
            }
        }
        for spec in &plan.groups {
            let Some(group) = groups.iter().find(|group| group.group_id == spec.group_id) else {
                return Err(ReliabilityError::MissingGroupConfig(spec.group_id.clone()));
            };
            if let (Some(plan_fp), Some(config_fp)) =
                (&spec.config_fingerprint, &group.config_fingerprint)
            {
                if plan_fp != config_fp {
                    return Err(ReliabilityError::ConflictingConfigFingerprint {
                        group_id: spec.group_id.clone(),
                        plan: plan_fp.clone(),
                        config: config_fp.clone(),
                    });
                }
            }
        }
        Ok(Self {
            plan,
            groups,
            agent,
            workspace_root: workspace_root.into(),
            keep_workspaces: false,
            model_judge: None,
        })
    }

    /// Keeps trial workspaces after the run instead of removing them.
    pub fn with_keep_workspaces(mut self, keep: bool) -> Self {
        self.keep_workspaces = keep;
        self
    }

    /// Attaches a model judge used to score each successful attempt.
    pub fn with_model_judge(mut self, judge: Arc<dyn ReliabilityModelJudge>) -> Self {
        self.model_judge = Some(judge);
        self
    }

    /// Executes all planned `(task, group) × k` independent trials.
    pub async fn run(
        &self,
        tasks: &[ReliabilityTask],
    ) -> Result<TrialReliabilityReport, ReliabilityError> {
        validate_plan(&self.plan)?;
        let mut by_task: BTreeMap<&str, &ReliabilityTask> = BTreeMap::new();
        for task in tasks {
            if by_task.insert(task.task_id.as_str(), task).is_some() {
                return Err(ReliabilityError::DuplicateTask(task.task_id.clone()));
            }
        }
        let planned_task_ids: BTreeSet<&str> = self
            .plan
            .groups
            .iter()
            .map(|group| group.task_id.as_str())
            .collect();
        for planned in &planned_task_ids {
            if !by_task.contains_key(*planned) {
                return Err(ReliabilityError::MissingTask((*planned).to_string()));
            }
        }
        for task in tasks {
            if !planned_task_ids.contains(task.task_id.as_str()) {
                return Err(ReliabilityError::UnexpectedTask(task.task_id.clone()));
            }
        }
        let mut configs: BTreeMap<&str, &ReliabilityGroupConfig> = BTreeMap::new();
        for group in &self.groups {
            validate_group_limits(group)?;
            configs.insert(group.group_id.as_str(), group);
        }
        std::fs::create_dir_all(&self.workspace_root).map_err(|error| {
            ReliabilityError::Workspace(format!("{}: {error}", self.workspace_root.display()))
        })?;
        let run_dir = self.workspace_root.join(unique_run_prefix());
        std::fs::create_dir_all(&run_dir).map_err(|error| {
            ReliabilityError::Workspace(format!("{}: {error}", run_dir.display()))
        })?;
        let mut created_workspaces: Vec<PathBuf> = Vec::new();
        let mut trials = Vec::new();
        for (group_index, spec) in self.plan.groups.iter().enumerate() {
            let Some(task) = by_task.get(spec.task_id.as_str()) else {
                cleanup_workspaces(&created_workspaces, Some(&run_dir), self.keep_workspaces);
                return Err(ReliabilityError::MissingTask(spec.task_id.clone()));
            };
            let Some(config) = configs.get(spec.group_id.as_str()) else {
                cleanup_workspaces(&created_workspaces, Some(&run_dir), self.keep_workspaces);
                return Err(ReliabilityError::MissingGroupConfig(spec.group_id.clone()));
            };
            let fingerprint = config
                .config_fingerprint
                .clone()
                .or_else(|| spec.config_fingerprint.clone());
            for trial_index in 0..self.plan.k {
                let workspace_prefix = format!(
                    "{group_index}-{}-{}-trial-{trial_index}",
                    sanitize_component(&spec.task_id),
                    sanitize_component(&spec.group_id),
                );
                let mut attempt = 0u32;
                let result = loop {
                    let workspace = if attempt == 0 {
                        run_dir.join(&workspace_prefix)
                    } else {
                        run_dir.join(format!("{workspace_prefix}-attempt-{attempt}"))
                    };
                    if workspace.exists() {
                        if let Err(error) = std::fs::remove_dir_all(&workspace) {
                            cleanup_workspaces(
                                &created_workspaces,
                                Some(&run_dir),
                                self.keep_workspaces,
                            );
                            return Err(ReliabilityError::Workspace(format!(
                                "{}: {error}",
                                workspace.display()
                            )));
                        }
                    }
                    if let Err(error) = std::fs::create_dir_all(&workspace) {
                        cleanup_workspaces(
                            &created_workspaces,
                            Some(&run_dir),
                            self.keep_workspaces,
                        );
                        return Err(ReliabilityError::Workspace(format!(
                            "{}: {error}",
                            workspace.display()
                        )));
                    }
                    created_workspaces.push(workspace.clone());
                    let trial_spec = TrialSpec {
                        task_id: task.task_id.clone(),
                        input: task.input.clone(),
                        group_id: spec.group_id.clone(),
                        config_fingerprint: fingerprint.clone(),
                        trial_index,
                        attempt,
                        workspace: workspace.clone(),
                        resource_limits: config.resource_limits.clone(),
                    };
                    let started = Instant::now();
                    let trial_deadline = match config.resource_limits.max_duration_ms {
                        Some(limit_ms) => Some(
                            started
                                .checked_add(Duration::from_millis(limit_ms))
                                .ok_or_else(|| {
                                    ReliabilityError::InvalidResourceLimits(format!(
                                        "group '{}' max_duration_ms = {limit_ms} overflows the platform clock",
                                        config.group_id
                                    ))
                                })?,
                        ),
                        None => None,
                    };
                    let agent_result = match trial_deadline {
                        Some(deadline) => {
                            let limit_ms = config.resource_limits.max_duration_ms.unwrap_or(0);
                            let remaining = deadline.saturating_duration_since(Instant::now());
                            match tokio::time::timeout(remaining, self.agent.run_trial(&trial_spec))
                                .await
                            {
                                Ok(result) => result,
                                Err(_) => Err(format!("trial timed out after {limit_ms}ms")),
                            }
                        }
                        None => self.agent.run_trial(&trial_spec).await,
                    };
                    let attempt_result: Result<TrialResult, String> = match agent_result {
                        Ok(output) => {
                            if let Some(cost) = output.cost_usd {
                                if !cost.is_finite() || cost < 0.0 {
                                    cleanup_workspaces(
                                        &created_workspaces,
                                        Some(&run_dir),
                                        self.keep_workspaces,
                                    );
                                    return Err(ReliabilityError::InvalidCost(cost));
                                }
                            }
                            let agent_elapsed =
                                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                            let agent_latency = output.latency_ms.unwrap_or(agent_elapsed);
                            match &self.model_judge {
                                Some(judge) => {
                                    let (judge_name, version) = judge.identity();
                                    let judge_started = Instant::now();
                                    let judge_future = judge.judge(task, &output.candidate);
                                    // The agent and judge share one trial deadline so
                                    // their combined wall-clock time cannot exceed
                                    // `max_duration_ms`.
                                    let mut judge_skipped = false;
                                    let judge_result = match trial_deadline {
                                        Some(deadline) => {
                                            let remaining =
                                                deadline.saturating_duration_since(Instant::now());
                                            if remaining.is_zero() {
                                                judge_skipped = true;
                                                Err(format!(
                                                    "model judge timed out: trial duration budget {}ms exhausted during the agent attempt",
                                                    config.resource_limits.max_duration_ms.unwrap_or(0)
                                                ))
                                            } else {
                                                match tokio::time::timeout(remaining, judge_future)
                                                    .await
                                                {
                                                    Ok(result) => result,
                                                    Err(_) => Err(format!(
                                                        "model judge timed out after {}ms remaining in the trial duration budget",
                                                        remaining.as_millis()
                                                    )),
                                                }
                                            }
                                        }
                                        None => judge_future.await,
                                    };
                                    let measured_judge_ms =
                                        u64::try_from(judge_started.elapsed().as_millis())
                                            .unwrap_or(u64::MAX);
                                    let total_latency =
                                        u64::try_from(started.elapsed().as_millis())
                                            .unwrap_or(u64::MAX);
                                    match judge_result {
                                        Ok(verdict) => {
                                            if !verdict.score.is_finite()
                                                || !(0.0..=1.0).contains(&verdict.score)
                                            {
                                                cleanup_workspaces(
                                                    &created_workspaces,
                                                    Some(&run_dir),
                                                    self.keep_workspaces,
                                                );
                                                return Err(ReliabilityError::InvalidScore(
                                                    verdict.score,
                                                ));
                                            }
                                            if let Some(cost) = verdict.cost_usd {
                                                if !cost.is_finite() || cost < 0.0 {
                                                    cleanup_workspaces(
                                                        &created_workspaces,
                                                        Some(&run_dir),
                                                        self.keep_workspaces,
                                                    );
                                                    return Err(ReliabilityError::InvalidCost(
                                                        cost,
                                                    ));
                                                }
                                            }
                                            let judge_latency =
                                                verdict.latency_ms.unwrap_or(measured_judge_ms);
                                            let mut result = TrialResult::new(
                                                &task.task_id,
                                                &spec.group_id,
                                                trial_index,
                                                verdict.score >= self.plan.pass_threshold,
                                            )
                                            .with_score(verdict.score)
                                            .with_source(JudgementSource::ModelJudge {
                                                judge: judge_name,
                                                version,
                                            })
                                            .with_retries(attempt)
                                            .with_latency_ms(total_latency)
                                            .with_resource_limits(config.resource_limits.clone())
                                            .with_judge_latency_ms(judge_latency);
                                            if let Some(rationale) = verdict.rationale {
                                                result = result.with_judge_rationale(rationale);
                                            }
                                            if let Some(cost) = output.cost_usd {
                                                result = result.with_cost_usd(cost);
                                            }
                                            if let Some(cost) = verdict.cost_usd {
                                                result = result.with_judge_cost_usd(cost);
                                            }
                                            if let Some(tokens) = verdict.tokens {
                                                result = result.with_judge_tokens(tokens);
                                            }
                                            if let Some(trace_ref) = output.trace_ref {
                                                result = result.with_trace_ref(trace_ref);
                                            }
                                            if let Some(fp) = &fingerprint {
                                                result = result.with_config_fingerprint(fp.clone());
                                            }
                                            let _ = agent_latency;
                                            Ok(result)
                                        }
                                        Err(error) => {
                                            // A judge failure is a trial-level failure:
                                            // never retry the agent (and its side effects) for it.
                                            let mut result = TrialResult::new(
                                                &task.task_id,
                                                &spec.group_id,
                                                trial_index,
                                                false,
                                            )
                                            .with_retries(attempt)
                                            .with_latency_ms(total_latency)
                                            .with_resource_limits(config.resource_limits.clone())
                                            .with_source(JudgementSource::ModelJudge {
                                                judge: judge_name,
                                                version,
                                            })
                                            .with_judge_latency_ms(measured_judge_ms)
                                            .with_infra_error(format!(
                                                "model judge failed: {error}"
                                            ));
                                            if let Some(cost) = output.cost_usd {
                                                result = result.with_cost_usd(cost);
                                            }
                                            if judge_skipped {
                                                // The judge was never invoked because the
                                                // agent consumed the shared trial deadline.
                                                // Record zero judge usage so the report's
                                                // total judge cost/tokens stay known.
                                                result = result
                                                    .with_judge_cost_usd(0.0)
                                                    .with_judge_tokens(0);
                                            }
                                            if let Some(trace_ref) = output.trace_ref {
                                                result = result.with_trace_ref(trace_ref);
                                            }
                                            if let Some(fp) = &fingerprint {
                                                result = result.with_config_fingerprint(fp.clone());
                                            }
                                            Ok(result)
                                        }
                                    }
                                }
                                None => {
                                    let score = match output.score {
                                        Some(score)
                                            if !(0.0..=1.0).contains(&score)
                                                || !score.is_finite() =>
                                        {
                                            cleanup_workspaces(
                                                &created_workspaces,
                                                Some(&run_dir),
                                                self.keep_workspaces,
                                            );
                                            return Err(ReliabilityError::InvalidScore(score));
                                        }
                                        other => other,
                                    };
                                    let mut result = TrialResult::new(
                                        &task.task_id,
                                        &spec.group_id,
                                        trial_index,
                                        output.passed,
                                    )
                                    .with_retries(attempt)
                                    .with_latency_ms(agent_latency)
                                    .with_resource_limits(config.resource_limits.clone())
                                    .with_source(output.source);
                                    if let Some(score) = score {
                                        result = result.with_score(score);
                                    }
                                    if let Some(cost) = output.cost_usd {
                                        result = result.with_cost_usd(cost);
                                    }
                                    if let Some(trace_ref) = output.trace_ref {
                                        result = result.with_trace_ref(trace_ref);
                                    }
                                    if let Some(fp) = &fingerprint {
                                        result = result.with_config_fingerprint(fp.clone());
                                    }
                                    Ok(result)
                                }
                            }
                        }
                        Err(error) => Err(error),
                    };
                    match attempt_result {
                        Ok(result) => break result,
                        Err(error) => {
                            if attempt < config.max_retries {
                                if !self.keep_workspaces {
                                    let _ = std::fs::remove_dir_all(&workspace);
                                }
                                attempt += 1;
                                continue;
                            }
                            let elapsed_ms =
                                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                            let mut result =
                                TrialResult::new(&task.task_id, &spec.group_id, trial_index, false)
                                    .with_retries(attempt)
                                    .with_latency_ms(elapsed_ms)
                                    .with_resource_limits(config.resource_limits.clone())
                                    .with_infra_error(if attempt == 0 {
                                        error
                                    } else {
                                        format!("{error} (after {attempt} retries)")
                                    });
                            if let Some(fingerprint) = &fingerprint {
                                result = result.with_config_fingerprint(fingerprint.clone());
                            }
                            break result;
                        }
                    }
                };
                trials.push(result);
            }
        }
        cleanup_workspaces(&created_workspaces, Some(&run_dir), self.keep_workspaces);
        aggregate_reliability(&self.plan, &trials)
    }
}

/// Removes a trial workspace after inspection, if the caller wants to clean up.
pub fn cleanup_trial_workspace(workspace: &Path) -> Result<(), String> {
    match std::fs::remove_dir_all(workspace) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("{}: {error}", workspace.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(k: usize, tasks: &[&str]) -> ReliabilityPlan {
        let groups = tasks
            .iter()
            .map(|task| TaskGroupSpec::new(*task, "baseline"))
            .collect();
        ReliabilityPlan::new(k, groups).expect("valid plan")
    }

    fn trials_for(task: &str, _k: usize, passed: &[bool]) -> Vec<TrialResult> {
        passed
            .iter()
            .enumerate()
            .map(|(index, passed)| TrialResult::new(task, "baseline", index, *passed))
            .collect()
    }

    #[test]
    fn pass_at_k_and_pass_pow_k_match_the_reference_example() {
        // k = 3: one all-pass group, one single-pass group, one all-fail group.
        // pass@k = 2/3, pass^k = 1/3.
        let plan = plan(3, &["all_pass", "one_pass", "all_fail"]);
        let mut trials = Vec::new();
        trials.extend(trials_for("all_pass", 3, &[true, true, true]));
        trials.extend(trials_for("one_pass", 3, &[true, false, false]));
        trials.extend(trials_for("all_fail", 3, &[false, false, false]));

        let report = aggregate_reliability(&plan, &trials).expect("aggregates");
        assert_eq!(report.complete_groups, 3);
        assert_eq!(report.pass_at_k, Some(2.0 / 3.0));
        assert_eq!(report.pass_pow_k, Some(1.0 / 3.0));
        assert_eq!(report.e2e_pass_at_k, Some(2.0 / 3.0));
        assert_eq!(report.e2e_pass_pow_k, Some(1.0 / 3.0));
        let groups = &report.groups;
        assert_eq!(groups[0].pass_at_k, Some(true));
        assert_eq!(groups[0].pass_pow_k, Some(true));
        assert_eq!(groups[1].pass_at_k, Some(true));
        assert_eq!(groups[1].pass_pow_k, Some(false));
        assert_eq!(groups[2].pass_at_k, Some(false));
        assert_eq!(groups[2].pass_pow_k, Some(false));
    }

    #[test]
    fn retries_do_not_create_extra_trials() {
        let plan = plan(3, &["task"]);
        let mut trials = trials_for("task", 3, &[true, false, false]);
        trials[1] = trials[1].clone().with_retries(5);
        let report = aggregate_reliability(&plan, &trials).unwrap();
        assert_eq!(report.total_trials, 3);
        assert_eq!(report.complete_groups, 1);
        assert_eq!(report.pass_at_k, Some(1.0));
        assert_eq!(report.pass_pow_k, Some(0.0));
        assert_eq!(report.groups[0].total_retries, 5);
    }

    #[test]
    fn infra_failure_is_excluded_from_primary_and_counted_in_e2e() {
        let plan = plan(3, &["ok", "flaky"]);
        let mut trials = trials_for("ok", 3, &[true, true, false]);
        let mut flaky = trials_for("flaky", 3, &[true, true, true]);
        flaky[1] = flaky[1].clone().with_infra_error("provider timeout");
        trials.extend(flaky);

        let report = aggregate_reliability(&plan, &trials).unwrap();
        assert_eq!(report.complete_groups, 1);
        assert_eq!(report.pass_at_k, Some(1.0));
        assert_eq!(report.pass_pow_k, Some(0.0));
        // e2e counts the infra-contaminated group as a failure.
        assert_eq!(report.e2e_pass_at_k, Some(1.0 / 2.0));
        assert_eq!(report.e2e_pass_pow_k, Some(0.0));
        assert_eq!(report.groups[1].infra_failed_trials, 1);
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("infrastructure failures")));
    }

    #[test]
    fn missing_trials_are_listed_and_excluded_from_primary() {
        let plan = plan(3, &["complete", "missing"]);
        let mut trials = trials_for("complete", 3, &[true, false, true]);
        trials.extend(trials_for("missing", 3, &[true, true]));
        let report = aggregate_reliability(&plan, &trials).unwrap();
        assert_eq!(report.complete_groups, 1);
        assert_eq!(report.groups[1].observed_trials, 2);
        assert!(!report.groups[1].complete);
        assert_eq!(report.groups[1].pass_at_k, None);
        assert_eq!(report.e2e_pass_at_k, Some(1.0 / 2.0));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("missing/baseline")));
    }

    #[test]
    fn partial_scores_use_the_fixed_threshold() {
        let plan = plan(2, &["task"])
            .with_pass_threshold(0.75)
            .expect("valid threshold");
        let trials = vec![
            TrialResult::new("task", "baseline", 0, false).with_score(0.8),
            TrialResult::new("task", "baseline", 1, true).with_score(0.5),
        ];
        let report = aggregate_reliability(&plan, &trials).unwrap();
        // 0.8 passes, 0.5 fails regardless of the raw `passed` flags.
        assert_eq!(report.groups[0].passed_trials, 1);
        assert_eq!(report.mean_partial_score, Some(0.65));
        assert_eq!(report.pass_at_k, Some(1.0));
        assert_eq!(report.pass_pow_k, Some(0.0));
    }

    #[test]
    fn unknown_cost_and_latency_are_reported_explicitly() {
        let plan = plan(2, &["task"]);
        let trials = vec![
            TrialResult::new("task", "baseline", 0, true)
                .with_cost_usd(0.25)
                .with_latency_ms(100),
            TrialResult::new("task", "baseline", 1, true).with_latency_ms(300),
        ];
        let report = aggregate_reliability(&plan, &trials).unwrap();
        assert_eq!(report.total_cost_usd, None);
        assert_eq!(report.unknown_cost_trials, 1);
        assert_eq!(report.groups[0].total_cost_usd, None);
        assert_eq!(report.mean_latency_ms, Some(200));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("unknown cost")));
    }

    #[test]
    fn duplicate_and_out_of_range_trials_are_rejected() {
        let plan = plan(2, &["task"]);
        let duplicate = vec![
            TrialResult::new("task", "baseline", 0, true),
            TrialResult::new("task", "baseline", 0, false),
        ];
        assert!(matches!(
            aggregate_reliability(&plan, &duplicate),
            Err(ReliabilityError::DuplicateTrial { .. })
        ));
        let out_of_range = vec![TrialResult::new("task", "baseline", 2, true)];
        assert!(matches!(
            aggregate_reliability(&plan, &out_of_range),
            Err(ReliabilityError::TrialIndexOutOfRange { .. })
        ));
        let undeclared = vec![TrialResult::new("other", "baseline", 0, true)];
        assert!(matches!(
            aggregate_reliability(&plan, &undeclared),
            Err(ReliabilityError::UndeclaredGroup { .. })
        ));
        assert!(matches!(
            ReliabilityPlan::new(0, vec![TaskGroupSpec::new("task", "g")]),
            Err(ReliabilityError::InvalidK)
        ));
    }

    #[test]
    fn markdown_report_contains_group_table_and_caveats() {
        let plan = plan(2, &["task"]);
        let trials = vec![
            TrialResult::new("task", "baseline", 0, true)
                .with_cost_usd(0.1)
                .with_latency_ms(50),
            TrialResult::new("task", "baseline", 1, false)
                .with_score(0.4)
                .with_cost_usd(0.2)
                .with_latency_ms(70),
        ];
        let report = aggregate_reliability(&plan, &trials).unwrap();
        let markdown = report.to_markdown();
        assert!(markdown.contains("| task | baseline | 2/2 | 1 | 0 |"));
        assert!(markdown.contains("pass@k=1.000"));
        assert!(markdown.contains(&report.summary_line()));
    }

    struct IsolatedAgent {
        workspaces: std::sync::Mutex<Vec<PathBuf>>,
        transient_failure: Option<(&'static str, usize)>,
    }

    #[async_trait]
    impl ReliabilityAgent for IsolatedAgent {
        async fn run_trial(&self, spec: &TrialSpec) -> Result<TrialRunOutput, String> {
            self.workspaces.lock().unwrap().push(spec.workspace.clone());
            std::fs::write(
                spec.workspace.join("marker.txt"),
                format!("{}:{}:{}", spec.group_id, spec.trial_index, spec.attempt),
            )
            .map_err(|error| error.to_string())?;
            if let Some((group, trial)) = self.transient_failure {
                if group == spec.group_id && trial == spec.trial_index && spec.attempt == 0 {
                    return Err("transient sandbox failure".to_string());
                }
            }
            let passed = match spec.group_id.as_str() {
                "candidate" => true,
                "baseline" => spec.trial_index == 1,
                _ => false,
            };
            Ok(TrialRunOutput::new(passed)
                .with_cost_usd(0.01)
                .with_latency_ms(10 + spec.trial_index as u64)
                .with_trace_ref(format!(
                    "trace:{}:{}:{}:{}",
                    spec.task_id, spec.group_id, spec.trial_index, spec.attempt
                )))
        }
    }

    #[tokio::test]
    async fn runner_executes_two_configs_in_isolated_workspaces_and_keeps_traceability() {
        let plan = ReliabilityPlan::new(
            2,
            vec![
                TaskGroupSpec::new("t1", "baseline"),
                TaskGroupSpec::new("t1", "candidate"),
            ],
        )
        .unwrap();
        let limits = TrialResourceLimits::new()
            .with_max_duration_ms(5_000)
            .with_max_tokens(1_000)
            .with_max_cost_usd(0.05)
            .with_max_memory_mb(256)
            .with_max_concurrency(1);
        let groups = vec![
            ReliabilityGroupConfig::new("baseline")
                .with_config_fingerprint("cfg-baseline")
                .with_resource_limits(limits.clone())
                .with_max_retries(1),
            ReliabilityGroupConfig::new("candidate")
                .with_config_fingerprint("cfg-candidate")
                .with_resource_limits(limits.clone()),
        ];
        let agent = Arc::new(IsolatedAgent {
            workspaces: std::sync::Mutex::new(Vec::new()),
            transient_failure: Some(("baseline", 0)),
        });
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(plan, groups, agent.clone(), dir.path())
            .unwrap()
            .with_keep_workspaces(true);
        let tasks = vec![ReliabilityTask::new("t1", "solve the task")];
        let report = runner.run(&tasks).await.unwrap();

        // baseline passes only trial 1; candidate passes both.
        assert_eq!(report.pass_at_k, Some(1.0));
        assert_eq!(report.pass_pow_k, Some(0.5));
        assert_eq!(report.total_trials, 4);
        assert_eq!(report.trials.len(), 4);
        // Every trial carries trace, config fingerprint, limits and retries.
        assert!(report.trials.iter().all(|trial| trial.trace_ref.is_some()));
        assert!(report
            .trials
            .iter()
            .all(|trial| trial.resource_limits.as_ref() == Some(&limits)));
        assert!(report
            .trials
            .iter()
            .all(|trial| trial.config_fingerprint.is_some()));
        let baseline_trial0 = report
            .trials
            .iter()
            .find(|trial| trial.group_id == "baseline" && trial.trial_index == 0)
            .unwrap();
        assert_eq!(baseline_trial0.retries, 1);
        assert!(!baseline_trial0.passed);
        assert_eq!(
            baseline_trial0.config_fingerprint.as_deref(),
            Some("cfg-baseline")
        );
        let candidate = report
            .trials
            .iter()
            .filter(|trial| trial.group_id == "candidate")
            .collect::<Vec<_>>();
        assert_eq!(candidate.len(), 2);
        assert!(candidate.iter().all(|trial| trial.passed));

        // Isolated workspaces: every attempt uses its own directory, including
        // the retry after a transient failure.
        let seen = agent.workspaces.lock().unwrap();
        assert_eq!(seen.len(), 5);
        let unique: BTreeSet<&PathBuf> = seen.iter().collect();
        assert_eq!(unique.len(), 5);
        for workspace in &unique {
            let marker = std::fs::read_to_string(workspace.join("marker.txt")).unwrap();
            assert!(!marker.is_empty());
            assert_eq!(std::fs::read_dir(workspace).unwrap().count(), 1);
        }
        let first = (*unique.iter().next().unwrap()).clone();
        assert!(cleanup_trial_workspace(&first).is_ok());
        assert!(!first.exists());
    }

    struct AlwaysFailingAgent;

    #[async_trait]
    impl ReliabilityAgent for AlwaysFailingAgent {
        async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
            Err("sandbox crashed".to_string())
        }
    }

    #[tokio::test]
    async fn runner_records_infrastructure_failure_and_retries_separately() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let groups = vec![ReliabilityGroupConfig::new("g")
            .with_config_fingerprint("cfg-g")
            .with_max_retries(1)];
        let dir = tempfile::tempdir().unwrap();
        let runner =
            ReliabilityRunner::new(plan, groups, Arc::new(AlwaysFailingAgent), dir.path()).unwrap();
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        assert_eq!(report.complete_groups, 0);
        assert_eq!(report.pass_at_k, None);
        assert_eq!(report.e2e_pass_at_k, Some(0.0));
        let trial = &report.trials[0];
        assert!(trial.infra_error.is_some());
        assert_eq!(trial.retries, 1);
        assert!(!trial.passed);
        assert_eq!(trial.config_fingerprint.as_deref(), Some("cfg-g"));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("infrastructure")));
    }

    #[tokio::test]
    async fn runner_reports_duplicate_task_definitions() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .unwrap();
        let error = runner
            .run(&[
                ReliabilityTask::new("t1", "first"),
                ReliabilityTask::new("t1", "second"),
            ])
            .await
            .unwrap_err();
        assert!(matches!(error, ReliabilityError::DuplicateTask(_)));
    }

    #[tokio::test]
    async fn runner_reports_missing_task_and_missing_group_config() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("missing", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let missing_config = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("other")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(
            missing_config,
            ReliabilityError::MissingGroupConfig(_)
        ));
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .unwrap();
        let error = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap_err();
        assert!(matches!(error, ReliabilityError::MissingTask(_)));
    }

    struct SlowAgent {
        delay_ms: u64,
    }

    #[async_trait]
    impl ReliabilityAgent for SlowAgent {
        async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
            tokio::time::sleep(std::time::Duration::from_millis(self.delay_ms)).await;
            Ok(TrialRunOutput::new(true).with_trace_ref("trace-slow"))
        }
    }

    #[tokio::test]
    async fn runner_enforces_max_duration_timeout_as_retryable_infra_failure() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let limits = TrialResourceLimits::new().with_max_duration_ms(50);
        let groups = vec![ReliabilityGroupConfig::new("g")
            .with_resource_limits(limits)
            .with_max_retries(1)];
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            groups,
            Arc::new(SlowAgent { delay_ms: 10_000 }),
            dir.path(),
        )
        .unwrap();
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        assert_eq!(report.complete_groups, 0);
        assert_eq!(report.pass_at_k, None);
        assert_eq!(report.e2e_pass_at_k, Some(0.0));
        let trial = &report.trials[0];
        let error = trial.infra_error.as_deref().unwrap_or_default();
        assert!(
            error.contains("timed out after 50ms"),
            "unexpected error: {error}"
        );
        assert_eq!(trial.retries, 1);
        assert!(!trial.passed);
    }

    #[tokio::test]
    async fn runner_timeout_without_retries_records_single_attempt() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let limits = TrialResourceLimits::new().with_max_duration_ms(50);
        let groups = vec![ReliabilityGroupConfig::new("g").with_resource_limits(limits)];
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            groups,
            Arc::new(SlowAgent { delay_ms: 10_000 }),
            dir.path(),
        )
        .unwrap();
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert_eq!(trial.retries, 0);
        assert!(!trial.passed);
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or_default()
            .contains("trial timed out after 50ms"));
    }

    #[tokio::test]
    async fn runner_accepts_trial_that_finishes_within_limit_or_when_limit_unset() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let limited = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(1_000))],
            Arc::new(SlowAgent { delay_ms: 5 }),
            dir.path(),
        )
        .unwrap();
        let report = limited
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        assert_eq!(report.pass_at_k, Some(1.0));
        assert_eq!(report.trials[0].infra_error, None);
        assert_eq!(report.trials[0].retries, 0);
        assert!(report.trials[0].passed);
        assert_eq!(report.trials[0].trace_ref.as_deref(), Some("trace-slow"));

        let unlimited = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(SlowAgent { delay_ms: 5 }),
            dir.path(),
        )
        .unwrap();
        let report = unlimited
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        assert_eq!(report.pass_at_k, Some(1.0));
        assert!(report.trials[0].infra_error.is_none());
    }
    #[tokio::test]
    async fn runner_cleans_up_trial_workspaces_by_default() {
        let plan = ReliabilityPlan::new(2, vec![TaskGroupSpec::new("t1", "baseline")]).unwrap();
        let groups = vec![ReliabilityGroupConfig::new("baseline").with_max_retries(1)];
        let agent = Arc::new(IsolatedAgent {
            workspaces: std::sync::Mutex::new(Vec::new()),
            transient_failure: Some(("baseline", 0)),
        });
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(plan, groups, agent.clone(), dir.path()).unwrap();
        runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let seen = agent.workspaces.lock().unwrap();
        assert!(!seen.is_empty());
        for workspace in seen.iter() {
            assert!(
                !workspace.exists(),
                "workspace should be cleaned: {workspace:?}"
            );
        }
    }

    #[tokio::test]
    async fn concurrent_runners_share_root_without_colliding_workspaces() {
        let make_runner = |agent: Arc<IsolatedAgent>, root: &Path| {
            let plan = ReliabilityPlan::new(
                2,
                vec![
                    TaskGroupSpec::new("t1", "baseline"),
                    TaskGroupSpec::new("t1", "candidate"),
                ],
            )
            .unwrap();
            let groups = vec![
                ReliabilityGroupConfig::new("baseline"),
                ReliabilityGroupConfig::new("candidate"),
            ];
            ReliabilityRunner::new(plan, groups, agent, root)
                .unwrap()
                .with_keep_workspaces(true)
        };
        let dir = tempfile::tempdir().unwrap();
        let agent_a = Arc::new(IsolatedAgent {
            workspaces: std::sync::Mutex::new(Vec::new()),
            transient_failure: None,
        });
        let agent_b = Arc::new(IsolatedAgent {
            workspaces: std::sync::Mutex::new(Vec::new()),
            transient_failure: None,
        });
        let runner_a = make_runner(agent_a.clone(), dir.path());
        let runner_b = make_runner(agent_b.clone(), dir.path());
        let tasks = vec![ReliabilityTask::new("t1", "task")];
        let (report_a, report_b) = tokio::join!(runner_a.run(&tasks), runner_b.run(&tasks));
        assert!(report_a.is_ok());
        assert!(report_b.is_ok());
        let seen_a = agent_a.workspaces.lock().unwrap().clone();
        let seen_b = agent_b.workspaces.lock().unwrap().clone();
        let set_a: BTreeSet<&PathBuf> = seen_a.iter().collect();
        let set_b: BTreeSet<&PathBuf> = seen_b.iter().collect();
        assert!(
            set_a.is_disjoint(&set_b),
            "runners must not share trial workspaces"
        );
        for workspace in seen_a.iter().chain(seen_b.iter()) {
            assert!(workspace.join("marker.txt").is_file());
        }
    }

    #[test]
    fn struct_literal_invalid_plans_are_rejected_by_aggregate_and_runner() {
        let duplicate = ReliabilityPlan {
            k: 1,
            pass_threshold: 1.0,
            groups: vec![TaskGroupSpec::new("t1", "g"), TaskGroupSpec::new("t1", "g")],
        };
        assert!(matches!(
            aggregate_reliability(&duplicate, &[]),
            Err(ReliabilityError::DuplicateGroup)
        ));
        let bad_threshold = ReliabilityPlan {
            k: 1,
            pass_threshold: f64::NAN,
            groups: vec![TaskGroupSpec::new("t1", "g")],
        };
        assert!(matches!(
            aggregate_reliability(&bad_threshold, &[]),
            Err(ReliabilityError::InvalidThreshold(_))
        ));
        let dir = tempfile::tempdir().unwrap();
        let error = ReliabilityRunner::new(
            duplicate,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(error, ReliabilityError::DuplicateGroup));
        let error = ReliabilityRunner::new(
            bad_threshold,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(error, ReliabilityError::InvalidThreshold(_)));
    }

    #[test]
    fn aggregate_rejects_invalid_cost_and_handles_extreme_latency() {
        let plan = plan(2, &["task"]);
        let bad_cost = vec![
            TrialResult::new("task", "baseline", 0, true).with_cost_usd(f64::NAN),
            TrialResult::new("task", "baseline", 1, true),
        ];
        assert!(matches!(
            aggregate_reliability(&plan, &bad_cost),
            Err(ReliabilityError::InvalidCost(_))
        ));
        let negative = vec![
            TrialResult::new("task", "baseline", 0, true).with_cost_usd(-0.1),
            TrialResult::new("task", "baseline", 1, true),
        ];
        assert!(matches!(
            aggregate_reliability(&plan, &negative),
            Err(ReliabilityError::InvalidCost(_))
        ));
        let extreme = vec![
            TrialResult::new("task", "baseline", 0, true).with_latency_ms(u64::MAX),
            TrialResult::new("task", "baseline", 1, true).with_latency_ms(u64::MAX),
        ];
        let report = aggregate_reliability(&plan, &extreme).unwrap();
        assert_eq!(report.mean_latency_ms, Some(u64::MAX));
    }

    #[test]
    fn partial_score_primary_mean_uses_complete_groups_only() {
        let plan = ReliabilityPlan::new(
            2,
            vec![
                TaskGroupSpec::new("complete", "baseline"),
                TaskGroupSpec::new("incomplete", "baseline"),
            ],
        )
        .unwrap();
        let trials = vec![
            TrialResult::new("complete", "baseline", 0, true).with_score(0.5),
            TrialResult::new("complete", "baseline", 1, false).with_score(0.7),
            TrialResult::new("incomplete", "baseline", 0, true).with_score(0.9),
        ];
        let report = aggregate_reliability(&plan, &trials).unwrap();
        assert!((report.mean_partial_score.unwrap() - 0.6).abs() < 1e-9);
        assert!((report.mean_partial_score_all.unwrap() - 0.7).abs() < 1e-9);
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("mean_partial_score uses complete groups only")));
    }

    #[test]
    fn config_fingerprint_mismatch_is_reported() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let mut plan_with_fp = plan.clone();
        plan_with_fp.groups[0].config_fingerprint = Some("cfg-a".to_string());
        let wrong = vec![TrialResult::new("t1", "g", 0, true).with_config_fingerprint("cfg-b")];
        assert!(matches!(
            aggregate_reliability(&plan_with_fp, &wrong),
            Err(ReliabilityError::ConfigFingerprintMismatch { .. })
        ));
        let missing = vec![TrialResult::new("t1", "g", 0, true)];
        assert!(matches!(
            aggregate_reliability(&plan_with_fp, &missing),
            Err(ReliabilityError::ConfigFingerprintMismatch { .. })
        ));
        let dir = tempfile::tempdir().unwrap();
        let mut plan_fp = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        plan_fp.groups[0].config_fingerprint = Some("plan-fp".to_string());
        let error = ReliabilityRunner::new(
            plan_fp,
            vec![ReliabilityGroupConfig::new("g").with_config_fingerprint("config-fp")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(
            error,
            ReliabilityError::ConflictingConfigFingerprint { .. }
        ));
    }

    #[tokio::test]
    async fn runner_rejects_zero_concurrency_and_cleans_timeout_workspaces() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let error = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_concurrency(0))],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(error, ReliabilityError::InvalidResourceLimits(_)));

        struct TimeoutAgent {
            workspaces: std::sync::Mutex<Vec<PathBuf>>,
        }
        #[async_trait]
        impl ReliabilityAgent for TimeoutAgent {
            async fn run_trial(&self, spec: &TrialSpec) -> Result<TrialRunOutput, String> {
                self.workspaces.lock().unwrap().push(spec.workspace.clone());
                tokio::time::sleep(Duration::from_millis(200)).await;
                Ok(TrialRunOutput::new(true))
            }
        }
        let agent = Arc::new(TimeoutAgent {
            workspaces: std::sync::Mutex::new(Vec::new()),
        });
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(10))
                .with_max_retries(1)],
            agent.clone(),
            dir.path(),
        )
        .unwrap();
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or("")
            .contains("timed out"));
        assert_eq!(trial.retries, 1);
        assert!(trial.latency_ms.is_some());
        for workspace in agent.workspaces.lock().unwrap().iter() {
            assert!(!workspace.exists(), "timeout workspace should be cleaned");
        }
    }

    #[tokio::test]
    async fn runner_can_use_model_judge_and_records_judge_source_and_rationale() {
        use crate::verifier::{ScoreSource, VerificationScore, Verifier};
        use crate::EvalError;

        struct FixedVerifier;
        #[async_trait]
        impl Verifier for FixedVerifier {
            async fn verify(
                &self,
                _task: &str,
                candidate: &str,
            ) -> Result<VerificationScore, EvalError> {
                let normalized = if candidate.contains("good") { 0.9 } else { 0.2 };
                Ok(VerificationScore {
                    score: normalized * 10.0,
                    max_score: 10.0,
                    confidence: 0.5,
                    source: ScoreSource::Judge,
                })
            }
        }
        struct GoodAgent;
        #[async_trait]
        impl ReliabilityAgent for GoodAgent {
            async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
                Ok(TrialRunOutput::new(false)
                    .with_candidate("good answer")
                    .with_latency_ms(5))
            }
        }
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")])
            .unwrap()
            .with_pass_threshold(0.8)
            .unwrap();
        let judge = Arc::new(VerifierModelJudge::new(
            "fixed-judge",
            "v1",
            Arc::new(FixedVerifier),
        ));
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(GoodAgent),
            dir.path(),
        )
        .unwrap()
        .with_model_judge(judge);
        let report = runner
            .run(&[ReliabilityTask::new("t1", "solve")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert!(
            trial.passed,
            "model judge score 0.9 must pass threshold 0.8"
        );
        assert_eq!(trial.score, Some(0.9));
        assert!(matches!(
            &trial.source,
            JudgementSource::ModelJudge { judge, version }
                if judge == "fixed-judge" && version == "v1"
        ));
        assert!(trial
            .judge_rationale
            .as_deref()
            .unwrap_or("")
            .contains("verifier raw=9"));
        assert_eq!(report.pass_at_k, Some(1.0));
    }

    struct CountingAgent {
        calls: std::sync::atomic::AtomicUsize,
        score: Option<f64>,
        passed: bool,
    }

    #[async_trait]
    impl ReliabilityAgent for CountingAgent {
        async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut output = TrialRunOutput::new(self.passed)
                .with_candidate("candidate answer")
                .with_trace_ref("trace-1");
            if let Some(score) = self.score {
                output = output.with_score(score);
            }
            Ok(output)
        }
    }

    struct ScriptedJudge {
        delay_ms: u64,
        response: Result<ModelJudgeOutput, String>,
    }

    #[async_trait]
    impl ReliabilityModelJudge for ScriptedJudge {
        fn identity(&self) -> (String, String) {
            ("scripted-judge".to_string(), "v1".to_string())
        }

        async fn judge(
            &self,
            _task: &ReliabilityTask,
            _candidate: &str,
        ) -> Result<ModelJudgeOutput, String> {
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            self.response.clone()
        }
    }

    #[tokio::test]
    async fn model_judge_timeout_is_a_trial_failure_without_rerunning_agent() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let agent = Arc::new(CountingAgent {
            calls: std::sync::atomic::AtomicUsize::new(0),
            score: None,
            passed: true,
        });
        let judge = Arc::new(ScriptedJudge {
            delay_ms: 200,
            response: Ok(ModelJudgeOutput {
                score: 1.0,
                rationale: None,
                cost_usd: None,
                tokens: None,
                latency_ms: None,
            }),
        });
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(30))
                .with_max_retries(2)],
            agent.clone(),
            dir.path(),
        )
        .unwrap()
        .with_model_judge(judge);
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or("")
            .contains("model judge timed out"));
        assert_eq!(trial.retries, 0);
        assert_eq!(
            agent.calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a judge timeout must not retry the agent"
        );
        assert!(trial.judge_latency_ms.is_some());
        // Workspaces and the run directory are cleaned up even on this path.
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "run directories must be removed after a finished run"
        );
    }

    #[tokio::test]
    async fn model_judge_error_marks_trial_and_usage_is_recorded_even_with_invalid_agent_score() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let agent = Arc::new(CountingAgent {
            calls: std::sync::atomic::AtomicUsize::new(0),
            score: Some(2.5),
            passed: true,
        });
        // Judge error: trial is marked failed and the agent is not retried.
        let failing = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g").with_max_retries(2)],
            agent.clone(),
            dir.path(),
        )
        .unwrap()
        .with_model_judge(Arc::new(ScriptedJudge {
            delay_ms: 0,
            response: Err("judge backend failed".to_string()),
        }));
        let report = failing
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or("")
            .contains("model judge failed: judge backend failed"));
        assert_eq!(trial.retries, 0);
        assert_eq!(agent.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Successful judge: agent's invalid score is ignored, judge usage/time recorded.
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")])
            .unwrap()
            .with_pass_threshold(0.8)
            .unwrap();
        let agent = Arc::new(CountingAgent {
            calls: std::sync::atomic::AtomicUsize::new(0),
            score: Some(2.5),
            passed: true,
        });
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            agent,
            dir.path(),
        )
        .unwrap()
        .with_model_judge(Arc::new(ScriptedJudge {
            delay_ms: 0,
            response: Ok(ModelJudgeOutput {
                score: 0.8,
                rationale: Some("good".to_string()),
                cost_usd: Some(0.02),
                tokens: Some(50),
                latency_ms: Some(7),
            }),
        }));
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let trial = &report.trials[0];
        assert!(trial.passed);
        assert_eq!(trial.score, Some(0.8));
        assert_eq!(trial.judge_cost_usd, Some(0.02));
        assert_eq!(trial.judge_tokens, Some(50));
        assert_eq!(trial.judge_latency_ms, Some(7));
        assert!(matches!(
            trial.source,
            JudgementSource::ModelJudge { ref judge, ref version }
                if judge == "scripted-judge" && version == "v1"
        ));
    }

    #[tokio::test]
    async fn runner_rejects_unexpected_tasks_zero_duration_and_cleans_on_error() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g")],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .unwrap();
        let error = runner
            .run(&[
                ReliabilityTask::new("t1", "task"),
                ReliabilityTask::new("extra", "task"),
            ])
            .await
            .unwrap_err();
        assert!(matches!(error, ReliabilityError::UnexpectedTask(_)));

        let zero_duration = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(0))],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(
            zero_duration,
            ReliabilityError::InvalidResourceLimits(_)
        ));
        let huge_duration = ReliabilityRunner::new(
            plan.clone(),
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(u64::MAX))],
            Arc::new(AlwaysFailingAgent),
            dir.path(),
        )
        .err()
        .unwrap();
        assert!(matches!(
            huge_duration,
            ReliabilityError::InvalidResourceLimits(_)
        ));

        let bad_agent = Arc::new(CountingAgent {
            calls: std::sync::atomic::AtomicUsize::new(0),
            score: Some(2.0),
            passed: false,
        });
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")],
            bad_agent,
            dir.path(),
        )
        .unwrap();
        let error = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap_err();
        assert!(matches!(error, ReliabilityError::InvalidScore(_)));
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "workspace cleanup must remove created trial/run directories"
        );
    }

    #[test]
    fn aggregate_reports_complete_judge_usage_separately_from_agent_cost() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let trial = TrialResult::new("t1", "g", 0, true)
            .with_score(0.9)
            .with_cost_usd(0.01)
            .with_source(JudgementSource::ModelJudge {
                judge: "judge-model".to_string(),
                version: "v1".to_string(),
            })
            .with_judge_cost_usd(0.02)
            .with_judge_tokens(50)
            .with_judge_latency_ms(7);
        let report = aggregate_reliability(&plan, &[trial]).unwrap();
        assert_eq!(report.judge_trials, 1);
        assert_eq!(report.judge_failures, 0);
        assert_eq!(report.total_judge_cost_usd, Some(0.02));
        assert_eq!(report.total_judge_tokens, Some(50));
        assert_eq!(report.mean_judge_latency_ms, Some(7));
        // Trial-level total_cost_usd stays agent-reported cost only.
        assert_eq!(report.total_cost_usd, Some(0.01));
        let group = &report.groups[0];
        assert_eq!(group.judge_trials, 1);
        assert_eq!(group.judge_cost_usd, Some(0.02));
        assert_eq!(group.judge_tokens, Some(50));
        assert_eq!(group.mean_judge_latency_ms, Some(7));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("total_judge_cost_usd")));
        assert!(report.to_markdown().contains("Judge trials"));
    }

    #[test]
    fn aggregate_preserves_judge_failure_details_timeouts_and_unknown_usage() {
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let failed = TrialResult::new("t1", "g", 0, false)
            .with_score(0.3)
            .with_cost_usd(0.01)
            .with_source(JudgementSource::ModelJudge {
                judge: "judge-model".to_string(),
                version: "v1".to_string(),
            })
            .with_judge_latency_ms(5)
            .with_infra_error("model judge failed: model judge timed out after 5ms");
        let report = aggregate_reliability(&plan, &[failed]).unwrap();
        assert_eq!(report.judge_trials, 1);
        assert_eq!(report.judge_failures, 1);
        assert_eq!(report.judge_timeouts, 1);
        assert_eq!(report.judge_errors.len(), 1);
        assert!(report.judge_errors[0].contains("t1/g#0"));
        assert!(report.judge_errors[0].contains("timed out"));
        assert_eq!(report.total_judge_cost_usd, None);
        assert_eq!(report.total_judge_tokens, None);
        assert_eq!(report.unknown_judge_cost_trials, 1);
        assert_eq!(report.unknown_judge_token_trials, 1);
        assert_eq!(report.mean_judge_latency_ms, Some(5));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("model-judge call(s) failed")));
        assert!(report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("unknown cost")));
        assert!(report.caveats.iter().any(|caveat| {
            caveat.contains("invoked then timed out")
                && caveat.contains("judge usage (cost/tokens) is unknown")
        }));
    }

    #[tokio::test]
    async fn skipped_judge_after_agent_exhausts_deadline_reports_zero_judge_usage() {
        struct SlowAgent;
        #[async_trait]
        impl ReliabilityAgent for SlowAgent {
            async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
                // Blocking here (without yielding) completes the future after
                // the trial deadline has already elapsed, so the attempt is
                // returned to the runner and the judge sees zero remaining
                // budget deterministically.
                std::thread::sleep(Duration::from_millis(30));
                Ok(TrialRunOutput::new(true)
                    .with_candidate("answer")
                    .with_cost_usd(0.02))
            }
        }
        struct NeverCalledJudge {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        #[async_trait]
        impl ReliabilityModelJudge for NeverCalledJudge {
            fn identity(&self) -> (String, String) {
                ("never".to_string(), "v1".to_string())
            }
            async fn judge(
                &self,
                _task: &ReliabilityTask,
                _candidate: &str,
            ) -> Result<ModelJudgeOutput, String> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(ModelJudgeOutput {
                    score: 1.0,
                    rationale: None,
                    cost_usd: None,
                    tokens: None,
                    latency_ms: None,
                })
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(10))],
            Arc::new(SlowAgent),
            dir.path(),
        )
        .unwrap()
        .with_model_judge(Arc::new(NeverCalledJudge {
            calls: Arc::clone(&calls),
        }));
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        let trial = &report.trials[0];
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or("")
            .contains("exhausted during the agent attempt"));
        assert_eq!(trial.judge_cost_usd, Some(0.0));
        assert_eq!(trial.judge_tokens, Some(0));
        // Because the skipped judge carries zero usage, the aggregate is known.
        assert_eq!(report.total_judge_cost_usd, Some(0.0));
        assert_eq!(report.total_judge_tokens, Some(0));
        assert!(report.caveats.iter().any(|caveat| {
            caveat.contains("mean_latency_ms and mean_judge_latency_ms include all observed trials")
        }));
    }

    #[tokio::test]
    async fn model_judge_shares_trial_deadline_and_failure_does_not_rerun_agent() {
        struct SlowJudge;
        #[async_trait]
        impl ReliabilityModelJudge for SlowJudge {
            fn identity(&self) -> (String, String) {
                ("slow-judge".to_string(), "v1".to_string())
            }
            async fn judge(
                &self,
                _task: &ReliabilityTask,
                _candidate: &str,
            ) -> Result<ModelJudgeOutput, String> {
                tokio::time::sleep(Duration::from_millis(300)).await;
                Ok(ModelJudgeOutput {
                    score: 1.0,
                    rationale: None,
                    cost_usd: None,
                    tokens: None,
                    latency_ms: None,
                })
            }
        }
        struct CountingAgent {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        #[async_trait]
        impl ReliabilityAgent for CountingAgent {
            async fn run_trial(&self, _spec: &TrialSpec) -> Result<TrialRunOutput, String> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(60)).await;
                Ok(TrialRunOutput::new(false)
                    .with_candidate("good answer")
                    .with_cost_usd(0.01))
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let plan = ReliabilityPlan::new(1, vec![TaskGroupSpec::new("t1", "g")]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let runner = ReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("g")
                .with_resource_limits(TrialResourceLimits::new().with_max_duration_ms(120))],
            Arc::new(CountingAgent {
                calls: Arc::clone(&calls),
            }),
            dir.path(),
        )
        .unwrap()
        .with_model_judge(Arc::new(SlowJudge));
        let started = Instant::now();
        let report = runner
            .run(&[ReliabilityTask::new("t1", "task")])
            .await
            .unwrap();
        let elapsed_ms = started.elapsed().as_millis();
        assert!(
            elapsed_ms < 260,
            "agent+judge must share the 120ms deadline, elapsed={elapsed_ms}ms"
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        let trial = &report.trials[0];
        assert!(trial
            .infra_error
            .as_deref()
            .unwrap_or("")
            .contains("timed out"));
        assert_eq!(trial.retries, 0);
        assert!(trial.judge_latency_ms.is_some());
        assert_eq!(report.judge_failures, 1);
        assert_eq!(report.judge_timeouts, 1);
        assert_eq!(report.total_cost_usd, Some(0.01));
    }
}
