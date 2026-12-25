//! Multi-agent collaboration template (0.37.0 F12, opt-in).
//!
//! An optional planner, executor and independent evaluator exchange versioned
//! handoff files. The planner proposes a goal, acceptance criteria, allowed
//! tools and budget; the host constraints can only tighten (never weaken) that
//! plan. The executor produces artifacts; the evaluator reads only the
//! authorized artifacts and the frozen acceptance criteria and cannot change
//! the plan — a plan-change request stops and returns control to the host.
//!
//! The runner stops on acceptance, repeated rejection past the rework limit,
//! budget exhaustion, or a plan-change request. The single-agent execution
//! path is kept, and [`CollaborationRunner::compare_with_single`] reports
//! quality, duration and cost for both paths on the same task.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Stable digest used for artifact integrity checks.
pub fn artifact_digest(content: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(content.as_bytes());
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("sha256:{hex}")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Role in the collaboration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Plans goal, acceptance criteria, tools and budget.
    Planner,
    /// Produces artifacts.
    Executor,
    /// Independently evaluates artifacts against acceptance criteria.
    Evaluator,
    /// Host application / human operator.
    Host,
}

impl Role {
    /// Stable role label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Planner => "planner",
            Self::Executor => "executor",
            Self::Evaluator => "evaluator",
            Self::Host => "host",
        }
    }
}

/// Reference to a produced artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRef {
    /// Stable artifact id.
    pub id: String,
    /// Authorized path or key read by the artifact source.
    pub path: String,
    /// Optional expected digest of the artifact content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Optional description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl ArtifactRef {
    /// Creates an artifact reference.
    pub fn new(id: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            path: path.into(),
            digest: None,
            description: None,
        }
    }

    /// Sets the expected content digest.
    pub fn with_digest(mut self, digest: impl Into<String>) -> Self {
        self.digest = Some(digest.into());
        self
    }

    /// Sets a description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// One acceptance criterion fixed by the host/planner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptanceCriterion {
    /// Stable criterion id.
    pub id: String,
    /// Human-readable requirement.
    pub description: String,
    /// Whether the criterion is required for acceptance.
    pub required: bool,
}

impl AcceptanceCriterion {
    /// Creates a required criterion.
    pub fn new(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            required: true,
        }
    }

    /// Marks the criterion optional.
    pub fn optional(mut self) -> Self {
        self.required = false;
        self
    }
}

/// Budget and rework limits.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Budget {
    /// Maximum total cost in USD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    /// Maximum total output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Maximum total wall-clock duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
    /// Maximum rework rounds after the first execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rework: Option<u32>,
}

impl Budget {
    /// Creates an empty budget.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum cost.
    pub fn with_max_cost_usd(mut self, max_cost_usd: f64) -> Self {
        self.max_cost_usd = Some(max_cost_usd);
        self
    }

    /// Sets the maximum token count.
    pub fn with_max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the maximum duration.
    pub fn with_max_duration_ms(mut self, max_duration_ms: u64) -> Self {
        self.max_duration_ms = Some(max_duration_ms);
        self
    }

    /// Sets the maximum rework rounds.
    pub fn with_max_rework(mut self, max_rework: u32) -> Self {
        self.max_rework = Some(max_rework);
        self
    }

    /// Effective rework limit (`0` when unset).
    pub fn rework_limit(&self) -> u32 {
        self.max_rework.unwrap_or(0)
    }

    /// Validates budget limits.
    ///
    /// `max_rework = 0` is valid and means no rework. Cost/token/duration
    /// limits must be finite and greater than zero; a zero or negative limit
    /// would stop every run before the first attempt, so it is rejected as an
    /// invalid plan instead of being silently accepted.
    pub fn validate(&self) -> Result<(), CollaborationError> {
        if let Some(cost) = self.max_cost_usd {
            if !cost.is_finite() || cost <= 0.0 {
                return Err(CollaborationError::InvalidPlan(format!(
                    "max_cost_usd must be finite and greater than 0, got {cost}"
                )));
            }
        }
        if let Some(tokens) = self.max_tokens {
            if tokens == 0 {
                return Err(CollaborationError::InvalidPlan(
                    "max_tokens must be greater than 0".to_string(),
                ));
            }
        }
        if let Some(duration) = self.max_duration_ms {
            if duration == 0 {
                return Err(CollaborationError::InvalidPlan(
                    "max_duration_ms must be greater than 0".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Returns a validated budget, preserving builder-style chaining.
    pub fn validated(self) -> Result<Self, CollaborationError> {
        self.validate()?;
        Ok(self)
    }

    /// Combines two budgets, keeping the stricter limit of each field.
    ///
    /// `f64::min` would silently hide a NaN limit; NaN is already rejected by
    /// [`Self::validate`], so this method can use the plain minimum.
    pub fn tighten(&self, other: &Self) -> Self {
        let min_opt = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let min_u64 = |a: Option<u64>, b: Option<u64>| match (a, b) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Self {
            max_cost_usd: min_opt(self.max_cost_usd, other.max_cost_usd),
            max_tokens: min_u64(self.max_tokens, other.max_tokens),
            max_duration_ms: min_u64(self.max_duration_ms, other.max_duration_ms),
            max_rework: min_u64(
                self.max_rework.map(u64::from),
                other.max_rework.map(u64::from),
            )
            .map(|value| value as u32),
        }
    }
}

/// Accumulated spend across roles.
///
/// Accumulated values always contain every *reported* contribution. The
/// `*_known` flags only record whether every contributing step reported that
/// dimension; they never disable budget checks on the known accumulated value.
/// `unknown_fields()` lists dimensions where some step left usage unreported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spend {
    /// Known accumulated cost in USD.
    pub cost_usd: f64,
    /// Whether every contributing step reported a cost.
    pub cost_known: bool,
    /// Known accumulated tokens.
    pub tokens: u64,
    /// Whether every contributing step reported tokens.
    pub tokens_known: bool,
    /// Known accumulated duration in milliseconds.
    pub duration_ms: u64,
    /// Whether every contributing step reported a duration.
    pub duration_known: bool,
}

impl Default for Spend {
    fn default() -> Self {
        Self {
            cost_usd: 0.0,
            cost_known: true,
            tokens: 0,
            tokens_known: true,
            duration_ms: 0,
            duration_known: true,
        }
    }
}

impl Spend {
    /// Adds one step that must report all three dimensions; a missing value
    /// marks that dimension unknown (while known values still accumulate and
    /// remain subject to budget checks).
    fn add(
        &mut self,
        cost: Option<f64>,
        tokens: Option<u64>,
        duration: Option<u64>,
    ) -> Result<(), CollaborationError> {
        self.cost_known = self.cost_known && cost.is_some();
        self.tokens_known = self.tokens_known && tokens.is_some();
        self.duration_known = self.duration_known && duration.is_some();
        self.add_optional(cost, tokens, duration)
    }

    /// Adds optional usage reported by an evaluator. Only reported values are
    /// added; an unreported dimension does not turn an already-known
    /// accumulated value into "unknown". Rejects negative/non-finite cost and
    /// token/duration overflow instead of saturating or wrapping.
    fn add_optional(
        &mut self,
        cost: Option<f64>,
        tokens: Option<u64>,
        duration: Option<u64>,
    ) -> Result<(), CollaborationError> {
        if let Some(cost) = cost {
            if !cost.is_finite() || cost < 0.0 {
                return Err(CollaborationError::InvalidUsage(format!(
                    "cost_usd must be finite and non-negative, got {cost}"
                )));
            }
            self.cost_usd += cost;
            if !self.cost_usd.is_finite() {
                return Err(CollaborationError::InvalidUsage(
                    "accumulated cost_usd overflowed".to_string(),
                ));
            }
        }
        if let Some(tokens) = tokens {
            self.tokens = self.tokens.checked_add(tokens).ok_or_else(|| {
                CollaborationError::InvalidUsage("accumulated tokens overflowed".to_string())
            })?;
        }
        if let Some(duration) = duration {
            self.duration_ms = self.duration_ms.checked_add(duration).ok_or_else(|| {
                CollaborationError::InvalidUsage("accumulated duration_ms overflowed".to_string())
            })?;
        }
        Ok(())
    }

    /// Dimensions for which at least one step left usage unreported.
    pub fn unknown_fields(&self) -> Vec<&'static str> {
        let mut fields = Vec::new();
        if !self.cost_known {
            fields.push("cost_usd");
        }
        if !self.tokens_known {
            fields.push("tokens");
        }
        if !self.duration_known {
            fields.push("duration_ms");
        }
        fields
    }
}

/// Frozen plan agreed by planner and host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Plan version (starts at 1 and only changes through the host).
    pub version: u64,
    /// Task goal.
    pub goal: String,
    /// Acceptance criteria (never weakened by the planner or evaluator).
    pub acceptance: Vec<AcceptanceCriterion>,
    /// Tools the executor is allowed to use.
    pub allowed_tools: Vec<String>,
    /// Combined budget.
    pub budget: Budget,
}

/// Input given to the planner.
#[derive(Debug, Clone)]
pub struct PlannerInput {
    /// Original task text.
    pub task: String,
    /// Host acceptance criteria.
    pub host_acceptance: Vec<AcceptanceCriterion>,
    /// Host budget.
    pub host_budget: Budget,
    /// Host-allowed tools.
    pub allowed_tools: Vec<String>,
}

/// Planner proposal before host tightening.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanDraft {
    /// Goal.
    pub goal: String,
    /// Proposed acceptance criteria.
    pub acceptance: Vec<AcceptanceCriterion>,
    /// Proposed tools.
    pub allowed_tools: Vec<String>,
    /// Proposed budget.
    pub budget: Budget,
}

impl PlanDraft {
    /// Creates a draft.
    pub fn new(goal: impl Into<String>) -> Self {
        Self {
            goal: goal.into(),
            acceptance: Vec::new(),
            allowed_tools: Vec::new(),
            budget: Budget::default(),
        }
    }
}

/// Planner role.
pub trait Planner: Send + Sync {
    /// Produces a plan draft for the task.
    fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String>;
}

/// Input given to the executor for one revision.
#[derive(Debug, Clone)]
pub struct ExecutionContext {
    /// Frozen plan.
    pub plan: Plan,
    /// Zero-based revision number.
    pub revision: u32,
    /// Artifacts produced by the previous revision, if any.
    pub previous_artifacts: Vec<ArtifactRef>,
    /// Feedback from the previous rejection, if any.
    pub feedback: Vec<String>,
}

/// Result of one executor run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    /// Executor summary.
    pub summary: String,
    /// Produced artifacts.
    #[serde(default)]
    pub artifacts: Vec<ArtifactRef>,
    /// Tools the executor reports as invoked during this revision.
    ///
    /// The runner checks these against `plan.allowed_tools`; using any tool
    /// outside the allowed list rejects the revision with
    /// [`CollaborationStop::ToolPolicyViolation`]. This is self-reported:
    /// enforcement is only as complete as the executor's reporting, so hosts
    /// requiring hard guarantees must also enforce tool dispatch through the
    /// runtime `ToolGovernor`/`ApprovalHandler`.
    #[serde(default)]
    pub tool_calls: Vec<String>,
    /// Executor's own success claim (never trusted on its own).
    pub claimed_success: bool,
    /// Cost in USD, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Tokens used, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// Duration in milliseconds, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl ExecutionOutcome {
    /// Creates an outcome.
    pub fn new(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            artifacts: Vec::new(),
            tool_calls: Vec::new(),
            claimed_success: false,
            cost_usd: None,
            tokens: None,
            duration_ms: None,
        }
    }

    /// Appends an artifact.
    pub fn with_artifact(mut self, artifact: ArtifactRef) -> Self {
        self.artifacts.push(artifact);
        self
    }

    /// Records one tool actually invoked by the executor.
    pub fn with_tool_call(mut self, tool: impl Into<String>) -> Self {
        self.tool_calls.push(tool.into());
        self
    }

    /// Records the tools actually invoked by the executor.
    pub fn with_tool_calls(mut self, tools: Vec<String>) -> Self {
        self.tool_calls = tools;
        self
    }

    /// Sets the executor's own success claim.
    pub fn with_claimed_success(mut self, claimed_success: bool) -> Self {
        self.claimed_success = claimed_success;
        self
    }

    /// Records cost.
    pub fn with_cost_usd(mut self, cost_usd: f64) -> Self {
        self.cost_usd = Some(cost_usd);
        self
    }

    /// Records tokens.
    pub fn with_tokens(mut self, tokens: u64) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Records duration.
    pub fn with_duration_ms(mut self, duration_ms: u64) -> Self {
        self.duration_ms = Some(duration_ms);
        self
    }
}

/// Executor role.
pub trait Executor: Send + Sync {
    /// Executes one revision.
    fn execute(&self, context: &ExecutionContext) -> Result<ExecutionOutcome, String>;
}

/// Authorized artifact content passed to the evaluator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactContent {
    /// Artifact id.
    pub artifact_id: String,
    /// Authorized path/key.
    pub path: String,
    /// Verified digest of the content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Artifact content.
    pub content: String,
}

/// Host-controlled artifact reader. It decides which artifacts exist and what
/// content is authorized for the evaluator.
pub trait ArtifactSource: Send + Sync {
    /// Reads an artifact's content.
    fn read(&self, artifact: &ArtifactRef) -> Result<String, String>;
}

/// Result of one business check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Criterion id.
    pub criterion_id: String,
    /// Whether the criterion passed.
    pub passed: bool,
    /// Explanation when it failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Request from the evaluator to change the plan. Never applied automatically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanChangeRequest {
    /// Who requested the change.
    pub requested_by: String,
    /// What change was requested.
    pub detail: String,
}

/// Evaluation report produced by the evaluator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationReport {
    /// Evaluator identifier/version.
    pub evaluator: String,
    /// Whether the result is accepted.
    pub accepted: bool,
    /// Individual check results.
    pub checks: Vec<CheckResult>,
    /// Feedback for the next executor revision.
    #[serde(default)]
    pub feedback: Vec<String>,
    /// Plan change request; stops the run and returns to the host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_change_request: Option<PlanChangeRequest>,
    /// Cost in USD, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Tokens used, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// Duration in milliseconds, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

impl EvaluationReport {
    /// Creates a report with no checks.
    pub fn new(evaluator: impl Into<String>, accepted: bool) -> Self {
        Self {
            evaluator: evaluator.into(),
            accepted,
            checks: Vec::new(),
            feedback: Vec::new(),
            plan_change_request: None,
            cost_usd: None,
            tokens: None,
            duration_ms: None,
        }
    }

    /// Adds a check result.
    pub fn with_check(mut self, check: CheckResult) -> Self {
        self.checks.push(check);
        self
    }
}

/// Input available to the evaluator. It contains only the frozen plan fields
/// and the authorized artifact contents; the evaluator cannot update them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluatorInput {
    /// Frozen goal.
    pub goal: String,
    /// Frozen acceptance criteria.
    pub acceptance: Vec<AcceptanceCriterion>,
    /// Allowed tools.
    pub allowed_tools: Vec<String>,
    /// Authorized artifacts with verified content.
    pub artifacts: Vec<ArtifactContent>,
    /// Executor summary.
    pub summary: String,
    /// Executor's own success claim.
    pub claimed_success: bool,
    /// Artifact errors (missing, unreadable, digest mismatch, or an empty
    /// artifact list despite a success claim).
    pub artifact_errors: Vec<String>,
    /// Tools actually invoked by the executor during this revision.
    pub tool_calls: Vec<String>,
    /// Tool-policy errors (tools used outside `allowed_tools`).
    pub tool_policy_errors: Vec<String>,
}

/// Independent evaluator role.
pub trait Evaluator: Send + Sync {
    /// Evaluates an executor outcome against the frozen plan.
    fn evaluate(&self, input: &EvaluatorInput) -> Result<EvaluationReport, String>;
}

/// Verifies a single acceptance criterion against authorized artifacts.
pub trait CriterionVerifier: Send + Sync {
    /// Returns the check result for `criterion`.
    fn verify(&self, input: &EvaluatorInput, criterion: &AcceptanceCriterion) -> CheckResult;
}

/// Deterministic evaluator that runs every acceptance criterion through a
/// caller-supplied verifier and rejects whenever required artifacts are missing
/// or have digest mismatches.
pub struct RuleEvaluator {
    /// Evaluator identifier/version recorded in reports.
    pub identifier: String,
    /// Criterion verifier.
    pub verifier: Arc<dyn CriterionVerifier>,
}

impl RuleEvaluator {
    /// Creates a rule evaluator.
    pub fn new(identifier: impl Into<String>, verifier: Arc<dyn CriterionVerifier>) -> Self {
        Self {
            identifier: identifier.into(),
            verifier,
        }
    }
}

impl Evaluator for RuleEvaluator {
    fn evaluate(&self, input: &EvaluatorInput) -> Result<EvaluationReport, String> {
        let mut report = EvaluationReport::new(self.identifier.clone(), true);
        for error in &input.tool_policy_errors {
            report.checks.push(CheckResult {
                criterion_id: "tool_policy".to_string(),
                passed: false,
                reason: Some(error.clone()),
            });
            report.feedback.push(error.clone());
            report.accepted = false;
        }
        for error in &input.artifact_errors {
            report.checks.push(CheckResult {
                criterion_id: "artifacts".to_string(),
                passed: false,
                reason: Some(error.clone()),
            });
            report.feedback.push(error.clone());
            report.accepted = false;
        }
        if input.acceptance.is_empty()
            && input.artifacts.is_empty()
            && input.artifact_errors.is_empty()
        {
            // With no acceptance criteria, an empty submission has nothing to
            // evaluate: require at least one artifact instead of accepting an
            // empty result implicitly.
            report.checks.push(CheckResult {
                criterion_id: "artifacts".to_string(),
                passed: false,
                reason: Some("no artifacts submitted".to_string()),
            });
            report.feedback.push("no artifacts submitted".to_string());
            report.accepted = false;
        }
        for criterion in &input.acceptance {
            let check = self.verifier.verify(input, criterion);
            if !check.passed {
                if let Some(reason) = &check.reason {
                    report.feedback.push(format!("{}: {reason}", criterion.id));
                }
                if criterion.required {
                    report.accepted = false;
                }
            }
            report.checks.push(check);
        }
        Ok(report)
    }
}

/// One handoff file exchanged between roles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandoffEnvelope {
    /// Monotonic version assigned by the store.
    pub version: u64,
    /// Plan version this handoff refers to.
    pub plan_version: u64,
    /// Sending role.
    pub from: Role,
    /// Receiving role.
    pub to: Role,
    /// Summary text.
    pub summary: String,
    /// Artifact references included in the handoff.
    #[serde(default)]
    pub artifacts: Vec<ArtifactRef>,
    /// Free-form notes/feedback.
    #[serde(default)]
    pub notes: Vec<String>,
    /// Structured plan goal for plan handoffs (`None` for non-plan handoffs;
    /// older files without this field still load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_goal: Option<String>,
    /// Structured allowed tools for plan handoffs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Structured budget for plan handoffs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
}

/// Versioned file store for handoffs (immutable JSON per version).
#[derive(Debug, Clone)]
pub struct FileHandoffStore {
    dir: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl FileHandoffStore {
    /// Opens or creates a handoff directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, CollaborationError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| CollaborationError::Handoff(format!("{}: {error}", dir.display())))?;
        Ok(Self {
            dir,
            lock: Arc::new(Mutex::new(())),
        })
    }

    /// Directory that holds handoff files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn versioned_files(&self) -> Result<Vec<(u64, PathBuf)>, CollaborationError> {
        let mut versions = Vec::new();
        let entries = std::fs::read_dir(&self.dir)
            .map_err(|error| CollaborationError::Handoff(error.to_string()))?;
        for entry in entries {
            let entry = entry.map_err(|error| CollaborationError::Handoff(error.to_string()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix("handoff-v") {
                if let Some(number) = rest.strip_suffix(".json") {
                    if let Ok(version) = number.parse::<u64>() {
                        versions.push((version, entry.path()));
                    }
                }
            }
        }
        versions.sort_by_key(|(version, _)| *version);
        Ok(versions)
    }

    /// Appends a handoff and returns its assigned version.
    pub fn append(
        &self,
        plan_version: u64,
        from: Role,
        to: Role,
        summary: impl Into<String>,
        artifacts: Vec<ArtifactRef>,
        notes: Vec<String>,
    ) -> Result<u64, CollaborationError> {
        self.append_envelope(
            plan_version,
            from,
            to,
            summary,
            artifacts,
            notes,
            None,
            Vec::new(),
            None,
        )
    }

    /// Appends a structured plan handoff carrying goal, allowed tools and
    /// budget alongside the human-readable summary.
    pub fn append_plan(
        &self,
        plan: &Plan,
        from: Role,
        to: Role,
        summary: impl Into<String>,
        artifacts: Vec<ArtifactRef>,
        notes: Vec<String>,
    ) -> Result<u64, CollaborationError> {
        self.append_envelope(
            plan.version,
            from,
            to,
            summary,
            artifacts,
            notes,
            Some(plan.goal.clone()),
            plan.allowed_tools.clone(),
            Some(plan.budget.clone()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_envelope(
        &self,
        plan_version: u64,
        from: Role,
        to: Role,
        summary: impl Into<String>,
        artifacts: Vec<ArtifactRef>,
        notes: Vec<String>,
        plan_goal: Option<String>,
        allowed_tools: Vec<String>,
        budget: Option<Budget>,
    ) -> Result<u64, CollaborationError> {
        let _guard = self
            .lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut version = self
            .versioned_files()?
            .last()
            .map_or(1, |(last, _)| last + 1);
        let envelope = HandoffEnvelope {
            version,
            plan_version,
            from,
            to,
            summary: summary.into(),
            artifacts,
            notes,
            plan_goal,
            allowed_tools,
            budget,
            created_at_ms: now_ms(),
        };
        loop {
            let mut candidate = envelope.clone();
            candidate.version = version;
            let json = serde_json::to_vec_pretty(&candidate)
                .map_err(|error| CollaborationError::Handoff(error.to_string()))?;
            let path = self.dir.join(format!("handoff-v{version}.json"));
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let temp = self.dir.join(format!(
                ".handoff-v{version}.{}.{}.tmp",
                std::process::id(),
                stamp
            ));
            {
                use std::io::Write;
                let mut file = std::fs::File::create(&temp).map_err(|error| {
                    CollaborationError::Handoff(format!("{}: {error}", temp.display()))
                })?;
                file.write_all(&json).map_err(|error| {
                    CollaborationError::Handoff(format!("{}: {error}", temp.display()))
                })?;
                file.sync_all().map_err(|error| {
                    CollaborationError::Handoff(format!("{}: {error}", temp.display()))
                })?;
            }
            let published = std::fs::hard_link(&temp, &path);
            let _ = std::fs::remove_file(&temp);
            match published {
                Ok(()) => return Ok(version),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    version += 1;
                }
                Err(error) => {
                    return Err(CollaborationError::Handoff(format!(
                        "{}: {error}",
                        path.display()
                    )))
                }
            }
        }
    }

    /// Returns the latest handoff, if any.
    pub fn latest(&self) -> Result<Option<HandoffEnvelope>, CollaborationError> {
        let _guard = self
            .lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((_, path)) = self.versioned_files()?.pop() else {
            return Ok(None);
        };
        let bytes =
            std::fs::read(&path).map_err(|error| CollaborationError::Handoff(error.to_string()))?;
        let envelope = serde_json::from_slice(&bytes)
            .map_err(|error| CollaborationError::Handoff(error.to_string()))?;
        Ok(Some(envelope))
    }

    /// Returns all handoffs in version order.
    pub fn all(&self) -> Result<Vec<HandoffEnvelope>, CollaborationError> {
        let _guard = self
            .lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut envelopes = Vec::new();
        for (_, path) in self.versioned_files()? {
            let bytes = std::fs::read(&path)
                .map_err(|error| CollaborationError::Handoff(error.to_string()))?;
            let envelope: HandoffEnvelope = serde_json::from_slice(&bytes)
                .map_err(|error| CollaborationError::Handoff(error.to_string()))?;
            envelopes.push(envelope);
        }
        Ok(envelopes)
    }
}

/// Host constraints given to the runner. These are upper bounds.
#[derive(Debug, Clone, Default)]
pub struct HostConstraints {
    /// Required acceptance criteria.
    pub acceptance: Vec<AcceptanceCriterion>,
    /// Maximum budget.
    pub budget: Budget,
    /// Allowed tools (an empty list means the planner may choose).
    pub allowed_tools: Vec<String>,
}

impl HostConstraints {
    /// Creates empty host constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds host acceptance criteria.
    pub fn with_acceptance(mut self, acceptance: Vec<AcceptanceCriterion>) -> Self {
        self.acceptance = acceptance;
        self
    }

    /// Sets the host budget.
    pub fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets allowed tools.
    pub fn with_allowed_tools(mut self, allowed_tools: Vec<String>) -> Self {
        self.allowed_tools = allowed_tools;
        self
    }
}

/// One revision record in the collaboration report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionRecord {
    /// Zero-based revision number.
    pub revision: u32,
    /// Executor outcome.
    pub outcome: ExecutionOutcome,
    /// Evaluation report, when the evaluator ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<EvaluationReport>,
    /// Artifact validation errors found before evaluation.
    #[serde(default)]
    pub artifact_errors: Vec<String>,
    /// Tools used outside `allowed_tools` in this revision.
    #[serde(default)]
    pub tool_policy_errors: Vec<String>,
    /// Handoff versions written during this revision.
    #[serde(default)]
    pub handoff_versions: Vec<u64>,
}

/// Why the collaboration run stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CollaborationStop {
    /// The evaluator accepted the result.
    Accepted,
    /// The rework limit was reached while still rejected.
    ReworkLimitExceeded,
    /// The budget was exhausted; control returns to the host.
    BudgetExhausted,
    /// The evaluator requested a plan change; only the host may apply it.
    PlanChangeRequiresHost,
    /// The executor used a tool outside `allowed_tools`; control returns to
    /// the host without accepting the result.
    ToolPolicyViolation,
}

/// Final report of a collaboration run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollaborationReport {
    /// Frozen plan.
    pub plan: Plan,
    /// Revision history.
    pub revisions: Vec<RevisionRecord>,
    /// Where the run stopped.
    pub stop: CollaborationStop,
    /// Accumulated spend.
    pub spend: Spend,
    /// All handoff versions written during the run.
    pub handoff_versions: Vec<u64>,
    /// Latest rejection feedback, when not accepted.
    #[serde(default)]
    pub feedback: Vec<String>,
    /// Plan change request, when `stop` is `PlanChangeRequiresHost`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_change_request: Option<PlanChangeRequest>,
    /// Explicit caveats (for example an accepted result that exceeded budget).
    #[serde(default)]
    pub caveats: Vec<String>,
}

impl CollaborationReport {
    /// Whether the run ended with an accepted result.
    pub fn accepted(&self) -> bool {
        self.stop == CollaborationStop::Accepted
    }
}

/// Collaboration errors.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CollaborationError {
    /// The resulting plan is invalid.
    #[error("invalid plan: {0}")]
    InvalidPlan(String),
    /// Planner failed.
    #[error("planner failed: {0}")]
    Planner(String),
    /// Executor failed.
    #[error("executor failed: {0}")]
    Executor(String),
    /// Evaluator failed.
    #[error("evaluator failed: {0}")]
    Evaluator(String),
    /// Single-agent path failed.
    #[error("single agent failed: {0}")]
    SingleAgent(String),
    /// Handoff file store failed.
    #[error("handoff store failed: {0}")]
    Handoff(String),
    /// Usage reported by a role is invalid (negative/non-finite cost or overflow).
    #[error("invalid usage: {0}")]
    InvalidUsage(String),
}

fn merge_plan(
    task: &str,
    host: &HostConstraints,
    draft: PlanDraft,
) -> Result<Plan, CollaborationError> {
    host.budget
        .validate()
        .map_err(|error| CollaborationError::InvalidPlan(format!("host budget: {error}")))?;
    draft
        .budget
        .validate()
        .map_err(|error| CollaborationError::InvalidPlan(format!("planner budget: {error}")))?;
    let goal = if draft.goal.trim().is_empty() {
        task.to_string()
    } else {
        draft.goal
    };
    if goal.trim().is_empty() {
        return Err(CollaborationError::InvalidPlan(
            "goal must not be empty".to_string(),
        ));
    }
    // Host criteria are authoritative; planner criteria may only add new ids.
    let mut acceptance: BTreeMap<String, AcceptanceCriterion> = BTreeMap::new();
    for criterion in host.acceptance.iter().cloned() {
        acceptance.insert(criterion.id.clone(), criterion);
    }
    for criterion in draft.acceptance {
        acceptance
            .entry(criterion.id.clone())
            .and_modify(|host_criterion| {
                // A planner can never weaken a host criterion.
                if host_criterion.required {
                    host_criterion.required = true;
                }
            })
            .or_insert(criterion);
    }
    let mut criteria: Vec<AcceptanceCriterion> = acceptance.into_values().collect();
    criteria.sort_by(|a, b| a.id.cmp(&b.id));
    let allowed_tools = if host.allowed_tools.is_empty() {
        draft.allowed_tools
    } else if draft.allowed_tools.is_empty() {
        host.allowed_tools.clone()
    } else {
        draft
            .allowed_tools
            .into_iter()
            .filter(|tool| host.allowed_tools.contains(tool))
            .collect()
    };
    let budget = host.budget.tighten(&draft.budget);
    budget.validate()?;
    Ok(Plan {
        version: 1,
        goal,
        acceptance: criteria,
        allowed_tools,
        budget,
    })
}

fn tool_policy_errors(plan: &Plan, outcome: &ExecutionOutcome) -> Vec<String> {
    outcome
        .tool_calls
        .iter()
        .filter(|tool| !plan.allowed_tools.contains(tool))
        .map(|tool| format!("tool '{tool}' is not in the plan's allowed tools"))
        .collect()
}

fn required_checks_passed_and_total(plan: &Plan, evaluation: &EvaluationReport) -> (usize, usize) {
    let required: Vec<&str> = plan
        .acceptance
        .iter()
        .filter(|criterion| criterion.required)
        .map(|criterion| criterion.id.as_str())
        .collect();
    let mut passed = 0usize;
    for id in &required {
        // Use the same last-check semantics as `enforce_required_checks`: if
        // an evaluator reports the same criterion twice (passed then failed),
        // the final verdict is the failing one.
        if evaluation
            .checks
            .iter()
            .rev()
            .find(|check| check.criterion_id == *id)
            .is_some_and(|check| check.passed)
        {
            passed += 1;
        }
    }
    (passed, required.len())
}

/// Ensures every required plan criterion has an explicit passed check. A
/// custom evaluator that silently omits a required criterion can never make
/// the result accepted; missing required checks are recorded as failed checks
/// and returned as feedback for the next revision.
fn enforce_required_checks(plan: &Plan, evaluation: &mut EvaluationReport) -> bool {
    let mut all_ok = true;
    for criterion in plan
        .acceptance
        .iter()
        .filter(|criterion| criterion.required)
    {
        let latest_check = evaluation
            .checks
            .iter()
            .rev()
            .find(|check| check.criterion_id == criterion.id);
        match latest_check {
            Some(check) if check.passed => {}
            Some(_) => {
                all_ok = false;
                evaluation.feedback.push(format!(
                    "required criterion '{}' did not pass",
                    criterion.id
                ));
            }
            None => {
                all_ok = false;
                evaluation.checks.push(CheckResult {
                    criterion_id: criterion.id.clone(),
                    passed: false,
                    reason: Some("evaluator did not report this required check".to_string()),
                });
                evaluation.feedback.push(format!(
                    "required criterion '{}' was not reported by the evaluator",
                    criterion.id
                ));
            }
        }
    }
    if !all_ok {
        evaluation.accepted = false;
    }
    all_ok
}

/// Ensures a custom evaluator's `accepted` flag cannot override artifact or
/// tool-policy errors detected by the runner. Missing checks are appended and
/// the report is forced to rejected so reports, metrics and stop reasons stay
/// consistent.
fn record_evaluation_failure(evaluation: &mut EvaluationReport, criterion_id: &str, error: &str) {
    evaluation.accepted = false;
    let already_recorded = evaluation.checks.iter().any(|check| {
        check.criterion_id == criterion_id
            && !check.passed
            && check.reason.as_deref() == Some(error)
    });
    if !already_recorded {
        evaluation.checks.push(CheckResult {
            criterion_id: criterion_id.to_string(),
            passed: false,
            reason: Some(error.to_string()),
        });
    }
    if !evaluation.feedback.iter().any(|item| item == error) {
        evaluation.feedback.push(error.to_string());
    }
}

fn enforce_evaluation_integrity(
    evaluation: &mut EvaluationReport,
    plan: &Plan,
    outcome: &ExecutionOutcome,
    artifact_errors: &[String],
    tool_policy_errors: &[String],
) {
    for (criterion_id, errors) in [
        ("tool_policy", tool_policy_errors),
        ("artifacts", artifact_errors),
    ] {
        for error in errors {
            record_evaluation_failure(evaluation, criterion_id, error);
        }
    }
    // A custom evaluator may return accepted=true without inspecting the
    // submission. When the plan has no acceptance criteria to check and the
    // executor neither submitted an artifact nor claimed success, there is
    // nothing to accept: force rejection so custom and rule evaluators agree.
    if evaluation.accepted
        && plan.acceptance.is_empty()
        && outcome.artifacts.is_empty()
        && !outcome.claimed_success
    {
        record_evaluation_failure(evaluation, "artifacts", "no artifacts submitted");
    }
}

fn budget_exhausted(budget: &Budget, spend: &Spend) -> Option<String> {
    // Known accumulated values are always compared against the limits, even
    // when another step reported unknown usage; an unknown step must not
    // silently disable enforcement of a known overrun.
    if let Some(max) = budget.max_cost_usd {
        if spend.cost_usd >= max {
            let suffix = if spend.cost_known {
                ""
            } else {
                " (some steps had unknown cost; known total already exceeds the limit)"
            };
            return Some(format!(
                "cost budget exhausted: {:.4} >= {:.4}{suffix}",
                spend.cost_usd, max
            ));
        }
    }
    if let Some(max) = budget.max_tokens {
        if spend.tokens >= max {
            let suffix = if spend.tokens_known {
                ""
            } else {
                " (some steps had unknown token usage; known total already exceeds the limit)"
            };
            return Some(format!(
                "token budget exhausted: {} >= {}{suffix}",
                spend.tokens, max
            ));
        }
    }
    if let Some(max) = budget.max_duration_ms {
        if spend.duration_ms >= max {
            let suffix = if spend.duration_known {
                ""
            } else {
                " (some steps had unknown duration; known total already exceeds the limit)"
            };
            return Some(format!(
                "duration budget exhausted: {}ms >= {}ms{suffix}",
                spend.duration_ms, max
            ));
        }
    }
    None
}

/// Single-agent execution path used for comparison.
pub trait SingleAgent: Send + Sync {
    /// Runs the task directly with the host constraints.
    fn run(&self, task: &str, constraints: &HostConstraints) -> Result<ExecutionOutcome, String>;
}

/// Metrics for one execution path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathMetrics {
    /// Whether the path produced an accepted result.
    pub accepted: bool,
    /// Number of passed checks.
    pub passed_checks: usize,
    /// Number of required checks evaluated.
    pub required_checks: usize,
    /// Total cost in USD, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Total tokens, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<u64>,
    /// Total duration in milliseconds, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Number of executor attempts.
    pub attempts: u32,
}

/// Comparison of single-agent and three-role paths on the same task.
///
/// Cost/token/duration metrics use the same accounting on both sides: executor
/// (or single-agent) usage plus any evaluator usage that was *reported*. A
/// dimension is `None` only when a required executor/single-agent step left
/// that dimension unreported; an evaluator that omits an optional dimension
/// does not make the total unknown. `passed_checks`/`required_checks` count
/// only required acceptance criteria (plus any artifact/tool-policy failures are
/// reflected separately in `accepted`). A reported evaluator usage is added to
/// the total, while a missing optional evaluator dimension never clears an
/// already-known total. `allowed_tools` is enforced on both paths from the
/// executor's self-reported `tool_calls` (a host that needs stronger
/// enforcement must govern tool dispatch itself). Custom evaluators are
/// validated against the plan: a required criterion without an explicit passed
/// check makes the result rejected even if the evaluator reports `accepted`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathComparison {
    /// Metrics of the single-agent path.
    pub single: PathMetrics,
    /// Metrics of the three-role path.
    pub three_role: PathMetrics,
    /// Full collaboration report.
    pub collaboration: CollaborationReport,
    /// Single-agent outcome.
    pub single_outcome: ExecutionOutcome,
    /// Single-agent evaluation, when the evaluator ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_evaluation: Option<EvaluationReport>,
}

/// Planner/executor/evaluator runner with versioned handoff files.
pub struct CollaborationRunner {
    planner: Arc<dyn Planner>,
    executor: Arc<dyn Executor>,
    evaluator: Arc<dyn Evaluator>,
    artifacts: Arc<dyn ArtifactSource>,
    handoffs: FileHandoffStore,
}

impl CollaborationRunner {
    /// Creates a runner writing handoffs under `handoff_dir`.
    pub fn new(
        planner: Arc<dyn Planner>,
        executor: Arc<dyn Executor>,
        evaluator: Arc<dyn Evaluator>,
        artifacts: Arc<dyn ArtifactSource>,
        handoff_dir: impl Into<PathBuf>,
    ) -> Result<Self, CollaborationError> {
        Ok(Self {
            planner,
            executor,
            evaluator,
            artifacts,
            handoffs: FileHandoffStore::new(handoff_dir)?,
        })
    }

    /// Returns the handoff store.
    pub fn handoffs(&self) -> &FileHandoffStore {
        &self.handoffs
    }

    fn load_artifacts(&self, outcome: &ExecutionOutcome) -> (Vec<ArtifactContent>, Vec<String>) {
        let mut contents = Vec::new();
        let mut errors = Vec::new();
        for artifact in &outcome.artifacts {
            match self.artifacts.read(artifact) {
                Ok(content) => {
                    let actual = artifact_digest(&content);
                    if let Some(expected) = &artifact.digest {
                        if expected != &actual {
                            errors.push(format!(
                                "artifact '{}' digest mismatch: expected {expected}, actual {actual}",
                                artifact.id
                            ));
                            continue;
                        }
                    }
                    contents.push(ArtifactContent {
                        artifact_id: artifact.id.clone(),
                        path: artifact.path.clone(),
                        digest: Some(actual),
                        content,
                    });
                }
                Err(error) => {
                    errors.push(format!("artifact '{}' unreadable: {error}", artifact.id))
                }
            }
        }
        if outcome.claimed_success && outcome.artifacts.is_empty() {
            errors.push("executor claimed success without submitting any artifact".to_string());
        }
        (contents, errors)
    }

    fn evaluate(
        &self,
        plan: &Plan,
        outcome: &ExecutionOutcome,
        contents: &[ArtifactContent],
        artifact_errors: &[String],
        tool_policy_errors: &[String],
    ) -> Result<EvaluationReport, CollaborationError> {
        let input = EvaluatorInput {
            goal: plan.goal.clone(),
            acceptance: plan.acceptance.clone(),
            allowed_tools: plan.allowed_tools.clone(),
            artifacts: contents.to_vec(),
            summary: outcome.summary.clone(),
            claimed_success: outcome.claimed_success,
            artifact_errors: artifact_errors.to_vec(),
            tool_calls: outcome.tool_calls.clone(),
            tool_policy_errors: tool_policy_errors.to_vec(),
        };
        self.evaluator
            .evaluate(&input)
            .map_err(CollaborationError::Evaluator)
    }

    /// Runs the planner/executor/evaluator loop.
    pub fn run(
        &self,
        task: &str,
        constraints: HostConstraints,
    ) -> Result<CollaborationReport, CollaborationError> {
        let draft = self
            .planner
            .plan(&PlannerInput {
                task: task.to_string(),
                host_acceptance: constraints.acceptance.clone(),
                host_budget: constraints.budget.clone(),
                allowed_tools: constraints.allowed_tools.clone(),
            })
            .map_err(CollaborationError::Planner)?;
        let plan = merge_plan(task, &constraints, draft)?;
        // Placeholder only: every loop exit assigns the final stop reason
        // before returning (planner/executor/evaluator errors return early).
        let mut report = CollaborationReport {
            plan: plan.clone(),
            revisions: Vec::new(),
            stop: CollaborationStop::ReworkLimitExceeded,
            spend: Spend::default(),
            handoff_versions: Vec::new(),
            feedback: Vec::new(),
            plan_change_request: None,
            caveats: Vec::new(),
        };
        let mut handoff = self.handoffs.append_plan(
            &plan,
            Role::Planner,
            Role::Executor,
            format!("plan: {}", plan.goal),
            Vec::new(),
            plan.acceptance
                .iter()
                .map(|criterion| format!("{}: {}", criterion.id, criterion.description))
                .collect(),
        )?;
        report.handoff_versions.push(handoff);

        let mut previous_artifacts: Vec<ArtifactRef> = Vec::new();
        let mut feedback: Vec<String> = Vec::new();
        let mut revision = 0u32;
        loop {
            if let Some(reason) = budget_exhausted(&plan.budget, &report.spend) {
                report.stop = CollaborationStop::BudgetExhausted;
                report.feedback.push(reason);
                break;
            }
            if revision > plan.budget.rework_limit() {
                report.stop = CollaborationStop::ReworkLimitExceeded;
                break;
            }
            let outcome = self
                .executor
                .execute(&ExecutionContext {
                    plan: plan.clone(),
                    revision,
                    previous_artifacts: previous_artifacts.clone(),
                    feedback: feedback.clone(),
                })
                .map_err(CollaborationError::Executor)?;
            report
                .spend
                .add(outcome.cost_usd, outcome.tokens, outcome.duration_ms)?;
            let (contents, artifact_errors) = self.load_artifacts(&outcome);
            let tool_policy_errors = tool_policy_errors(&plan, &outcome);
            let mut executor_notes = artifact_errors.clone();
            executor_notes.extend(tool_policy_errors.clone());
            handoff = self.handoffs.append(
                plan.version,
                Role::Executor,
                Role::Evaluator,
                outcome.summary.clone(),
                outcome.artifacts.clone(),
                executor_notes,
            )?;
            report.handoff_versions.push(handoff);
            let mut evaluation = self.evaluate(
                &plan,
                &outcome,
                &contents,
                &artifact_errors,
                &tool_policy_errors,
            )?;
            enforce_evaluation_integrity(
                &mut evaluation,
                &plan,
                &outcome,
                &artifact_errors,
                &tool_policy_errors,
            );
            enforce_required_checks(&plan, &mut evaluation);
            // Evaluator usage is optional and accounted identically in both
            // paths: reported values are added; unreported dimensions do not
            // invalidate known executor totals.
            report.spend.add_optional(
                evaluation.cost_usd,
                evaluation.tokens,
                evaluation.duration_ms,
            )?;
            let mut revision_handoffs = vec![handoff];

            if !tool_policy_errors.is_empty() {
                handoff = self.handoffs.append(
                    plan.version,
                    Role::Evaluator,
                    Role::Host,
                    "tool policy violation".to_string(),
                    outcome.artifacts.clone(),
                    tool_policy_errors.clone(),
                )?;
                revision_handoffs.push(handoff);
                report.handoff_versions.push(handoff);
                let mut feedback = evaluation.feedback.clone();
                for error in &tool_policy_errors {
                    if !feedback.contains(error) {
                        feedback.push(error.clone());
                    }
                }
                report.revisions.push(RevisionRecord {
                    revision,
                    outcome,
                    evaluation: Some(evaluation),
                    artifact_errors,
                    tool_policy_errors,
                    handoff_versions: revision_handoffs,
                });
                report.stop = CollaborationStop::ToolPolicyViolation;
                report.feedback = feedback;
                break;
            }

            if let Some(request) = evaluation.plan_change_request.clone() {
                handoff = self.handoffs.append(
                    plan.version,
                    Role::Evaluator,
                    Role::Host,
                    "plan change requested".to_string(),
                    outcome.artifacts.clone(),
                    vec![request.detail.clone()],
                )?;
                revision_handoffs.push(handoff);
                report.handoff_versions.push(handoff);
                report.revisions.push(RevisionRecord {
                    revision,
                    outcome,
                    evaluation: Some(evaluation),
                    artifact_errors,
                    tool_policy_errors,
                    handoff_versions: revision_handoffs,
                });
                report.stop = CollaborationStop::PlanChangeRequiresHost;
                report.plan_change_request = Some(request);
                report.feedback = vec!["plan change requires host confirmation".to_string()];
                break;
            }

            let accepted = evaluation.accepted;
            revision_handoffs.push(self.handoffs.append(
                plan.version,
                Role::Evaluator,
                if accepted { Role::Host } else { Role::Executor },
                if accepted {
                    "accepted".to_string()
                } else {
                    "rejected; revisions requested".to_string()
                },
                outcome.artifacts.clone(),
                evaluation.feedback.clone(),
            )?);
            report
                .handoff_versions
                .push(revision_handoffs.last().copied().unwrap_or(0));

            let feedback_next = evaluation.feedback.clone();
            let next_revision = revision + 1;
            let would_exceed_rework = !accepted && revision >= plan.budget.rework_limit();
            let stop_budget = budget_exhausted(&plan.budget, &report.spend);
            report.revisions.push(RevisionRecord {
                revision,
                outcome: outcome.clone(),
                evaluation: Some(evaluation),
                artifact_errors,
                tool_policy_errors,
                handoff_versions: revision_handoffs,
            });
            if accepted {
                if let Some(reason) = &stop_budget {
                    report
                        .caveats
                        .push(format!("accepted result exceeded budget: {reason}"));
                }
                report.stop = CollaborationStop::Accepted;
                break;
            }
            if let Some(reason) = stop_budget {
                report.stop = CollaborationStop::BudgetExhausted;
                report.feedback = feedback_next;
                report.feedback.push(reason);
                break;
            }
            if would_exceed_rework {
                report.stop = CollaborationStop::ReworkLimitExceeded;
                report.feedback = feedback_next;
                break;
            }
            previous_artifacts = report
                .revisions
                .last()
                .map(|record| record.outcome.artifacts.clone())
                .unwrap_or_default();
            feedback = feedback_next;
            revision = next_revision;
        }
        Ok(report)
    }

    /// Compares the three-role path with a single-agent path on the same task.
    pub fn compare_with_single(
        &self,
        single: &dyn SingleAgent,
        task: &str,
        constraints: HostConstraints,
    ) -> Result<PathComparison, CollaborationError> {
        let collaboration = self.run(task, constraints.clone())?;
        let plan = collaboration.plan.clone();
        // The single-agent path must receive the same effective plan
        // constraints (tightened budget, allowed tools and acceptance
        // criteria), not only the original host upper bounds.
        let effective_constraints = HostConstraints {
            acceptance: plan.acceptance.clone(),
            budget: plan.budget.clone(),
            allowed_tools: plan.allowed_tools.clone(),
        };
        let outcome = single
            .run(task, &effective_constraints)
            .map_err(CollaborationError::SingleAgent)?;
        // Evaluate the single-agent result against the same frozen plan so
        // quality is comparable.
        let (contents, artifact_errors) = self.load_artifacts(&outcome);
        let single_policy_errors = tool_policy_errors(&plan, &outcome);
        let mut evaluation = self.evaluate(
            &plan,
            &outcome,
            &contents,
            &artifact_errors,
            &single_policy_errors,
        )?;
        enforce_evaluation_integrity(
            &mut evaluation,
            &plan,
            &outcome,
            &artifact_errors,
            &single_policy_errors,
        );
        enforce_required_checks(&plan, &mut evaluation);
        let (required_passed, required_checks) =
            required_checks_passed_and_total(&plan, &evaluation);
        let passed_checks = required_passed;
        // Same accounting as the three-role path: executor/single usage plus
        // optional evaluator usage.
        let mut single_spend = Spend::default();
        single_spend.add(outcome.cost_usd, outcome.tokens, outcome.duration_ms)?;
        single_spend.add_optional(
            evaluation.cost_usd,
            evaluation.tokens,
            evaluation.duration_ms,
        )?;
        let single_metrics = PathMetrics {
            accepted: evaluation.accepted && single_policy_errors.is_empty(),
            passed_checks,
            required_checks,
            cost_usd: if single_spend.cost_known {
                Some(single_spend.cost_usd)
            } else {
                None
            },
            tokens: if single_spend.tokens_known {
                Some(single_spend.tokens)
            } else {
                None
            },
            duration_ms: if single_spend.duration_known {
                Some(single_spend.duration_ms)
            } else {
                None
            },
            attempts: 1,
        };
        let last_evaluation = collaboration
            .revisions
            .last()
            .and_then(|record| record.evaluation.as_ref());
        let (passed_three, required_three) = last_evaluation.map_or((0, 0), |report| {
            required_checks_passed_and_total(&plan, report)
        });
        let three_metrics = PathMetrics {
            accepted: collaboration.accepted(),
            passed_checks: passed_three,
            required_checks: required_three,
            cost_usd: if collaboration.spend.cost_known {
                Some(collaboration.spend.cost_usd)
            } else {
                None
            },
            tokens: if collaboration.spend.tokens_known {
                Some(collaboration.spend.tokens)
            } else {
                None
            },
            duration_ms: if collaboration.spend.duration_known {
                Some(collaboration.spend.duration_ms)
            } else {
                None
            },
            attempts: collaboration.revisions.len() as u32,
        };
        Ok(PathComparison {
            single: single_metrics,
            three_role: three_metrics,
            collaboration,
            single_outcome: outcome,
            single_evaluation: Some(evaluation),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct MapSource {
        files: BTreeMap<String, String>,
    }

    impl ArtifactSource for MapSource {
        fn read(&self, artifact: &ArtifactRef) -> Result<String, String> {
            self.files
                .get(&artifact.path)
                .cloned()
                .ok_or_else(|| format!("path '{}' is not authorized or missing", artifact.path))
        }
    }

    struct FixedPlanner;
    impl Planner for FixedPlanner {
        fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
            let mut draft = PlanDraft::new(input.task.clone());
            draft.acceptance.push(AcceptanceCriterion::new(
                "contains-ok",
                "artifact must contain OK",
            ));
            draft.allowed_tools = vec!["write_file".to_string()];
            draft.budget = Budget::new().with_max_rework(2);
            Ok(draft)
        }
    }

    /// Scripted executor: each revision emits the next scripted content.
    struct ScriptedExecutor {
        contents: Mutex<Vec<String>>,
        claimed_success: bool,
        cost: Option<f64>,
    }

    impl ScriptedExecutor {
        fn new(contents: Vec<&str>) -> Self {
            Self {
                contents: Mutex::new(contents.into_iter().map(String::from).collect()),
                claimed_success: true,
                cost: Some(0.01),
            }
        }
    }

    impl Executor for ScriptedExecutor {
        fn execute(&self, context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
            let mut contents = self.contents.lock().unwrap();
            let content = if contents.is_empty() {
                "FAIL".to_string()
            } else {
                contents.remove(0)
            };
            let path = format!("artifact-{}.txt", context.revision);
            let mut outcome = ExecutionOutcome::new(format!("revision {}", context.revision))
                .with_artifact(
                    ArtifactRef::new(format!("a-{}", context.revision), &path)
                        .with_digest(artifact_digest(&content)),
                )
                .with_claimed_success(self.claimed_success);
            if let Some(cost) = self.cost {
                outcome = outcome.with_cost_usd(cost);
            }
            Ok(outcome)
        }
    }

    struct ContainsOk;
    impl CriterionVerifier for ContainsOk {
        fn verify(&self, input: &EvaluatorInput, criterion: &AcceptanceCriterion) -> CheckResult {
            if criterion.id != "contains-ok" {
                return CheckResult {
                    criterion_id: criterion.id.clone(),
                    passed: true,
                    reason: None,
                };
            }
            let passed = input
                .artifacts
                .iter()
                .any(|artifact| artifact.content.contains("OK"));
            CheckResult {
                criterion_id: criterion.id.clone(),
                passed,
                reason: if passed {
                    None
                } else {
                    Some("no artifact contains OK".to_string())
                },
            }
        }
    }

    fn runner(
        dir: &Path,
        executor: Arc<dyn Executor>,
        evaluator: Arc<dyn Evaluator>,
        files: BTreeMap<String, String>,
    ) -> CollaborationRunner {
        CollaborationRunner::new(
            Arc::new(FixedPlanner),
            executor,
            evaluator,
            Arc::new(MapSource { files }),
            dir.join("handoffs"),
        )
        .unwrap()
    }

    fn rule_evaluator() -> Arc<dyn Evaluator> {
        Arc::new(RuleEvaluator::new("rule-v1", Arc::new(ContainsOk)))
    }

    #[test]
    fn three_role_run_accepts_and_writes_versioned_handoffs() {
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]);
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["status OK"])),
            rule_evaluator(),
            files,
        );
        let report = runner
            .run("produce a status report", HostConstraints::new())
            .unwrap();
        assert_eq!(report.stop, CollaborationStop::Accepted);
        assert!(report.accepted());
        assert_eq!(report.revisions.len(), 1);
        assert_eq!(report.handoff_versions, vec![1, 2, 3]);
        let handoffs = runner.handoffs().all().unwrap();
        assert_eq!(handoffs.len(), 3);
        assert_eq!(handoffs[0].from, Role::Planner);
        assert_eq!(handoffs[0].to, Role::Executor);
        assert_eq!(handoffs[2].from, Role::Evaluator);
        assert_eq!(handoffs[2].to, Role::Host);
        assert_eq!(runner.handoffs().latest().unwrap().unwrap().version, 3);
        // Restarting a store over the same directory keeps versions.
        let reopened = FileHandoffStore::new(runner.handoffs().dir()).unwrap();
        assert_eq!(reopened.latest().unwrap().unwrap().version, 3);
    }

    #[test]
    fn forged_success_summary_is_rejected_by_independent_evaluator() {
        let dir = tempfile::tempdir().unwrap();
        // Executor claims success and writes a summary, but the artifact fails
        // the business criterion.
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "not good".to_string())]);
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["not good"])),
            rule_evaluator(),
            files,
        );
        let report = runner
            .run("produce a status report", HostConstraints::new())
            .unwrap();
        assert!(!report.accepted());
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        // Three attempts: revision 0, 1, 2 (max_rework = 2).
        assert_eq!(report.revisions.len(), 3);
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation.checks.iter().any(|check| !check.passed));
    }

    #[test]
    fn digest_mismatch_rejects_before_criteria() {
        struct BadDigestExecutor;
        impl Executor for BadDigestExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("done")
                    .with_artifact(
                        ArtifactRef::new("a-0", "artifact-0.txt").with_digest("deadbeefdeadbeef"),
                    )
                    .with_claimed_success(true))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]);
        let runner = runner(
            dir.path(),
            Arc::new(BadDigestExecutor),
            rule_evaluator(),
            files,
        );
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(0));
        let report = runner.run("task", constraints).unwrap();
        assert!(!report.accepted());
        assert_eq!(report.revisions[0].artifact_errors.len(), 1);
        assert!(report.revisions[0]
            .evaluation
            .as_ref()
            .unwrap()
            .checks
            .iter()
            .any(|check| check.criterion_id == "artifacts" && !check.passed));
    }

    #[test]
    fn repeated_rework_stops_at_limit_and_feeds_back() {
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "bad".to_string())]);
        let executor = Arc::new(ScriptedExecutor::new(vec!["bad", "bad", "bad", "OK"]));
        let runner = runner(dir.path(), executor, rule_evaluator(), files);
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(1));
        let report = runner.run("task", constraints).unwrap();
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        assert_eq!(report.revisions.len(), 2);
        assert!(!report.feedback.is_empty());
    }

    #[test]
    fn budget_exhaustion_stops_and_returns_to_host() {
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "bad".to_string())]);
        let executor = Arc::new(ScriptedExecutor {
            contents: Mutex::new(vec![
                "bad".to_string(),
                "bad".to_string(),
                "bad".to_string(),
            ]),
            claimed_success: true,
            cost: Some(0.12),
        });
        let runner = runner(dir.path(), executor, rule_evaluator(), files);
        let constraints = HostConstraints::new()
            .with_budget(Budget::new().with_max_cost_usd(0.1).with_max_rework(5));
        let report = runner.run("task", constraints).unwrap();
        assert_eq!(report.stop, CollaborationStop::BudgetExhausted);
        // One execution already exceeds the cost cap; no second execution runs.
        assert_eq!(report.revisions.len(), 1);
        assert!(report.feedback.iter().any(|line| line.contains("budget")));
    }

    #[test]
    fn evaluator_plan_change_request_is_not_applied_without_the_host() {
        struct ChangeAskingEvaluator;
        impl Evaluator for ChangeAskingEvaluator {
            fn evaluate(&self, input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                let mut report = EvaluationReport::new("change-asker", false);
                report.plan_change_request = Some(PlanChangeRequest {
                    requested_by: "change-asker".to_string(),
                    detail: "relax acceptance criteria from required to optional".to_string(),
                });
                report
                    .feedback
                    .push(format!("reviewed {} criteria", input.acceptance.len()));
                Ok(report)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]);
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            Arc::new(ChangeAskingEvaluator),
            files,
        );
        let host = HostConstraints::new().with_acceptance(vec![AcceptanceCriterion::new(
            "host-required",
            "host requirement",
        )]);
        let report = runner.run("task", host).unwrap();
        assert_eq!(report.stop, CollaborationStop::PlanChangeRequiresHost);
        assert!(report.plan_change_request.is_some());
        // The plan's criteria are unchanged: the evaluator cannot weaken them.
        assert_eq!(report.plan.acceptance.len(), 2);
        assert!(report
            .plan
            .acceptance
            .iter()
            .any(|criterion| criterion.id == "host-required" && criterion.required));
        assert_eq!(report.plan.version, 1);
    }

    #[test]
    fn host_constraints_tighten_planner_plan() {
        struct LoosePlanner;
        impl Planner for LoosePlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft
                    .acceptance
                    .push(AcceptanceCriterion::new("host-required", "x").optional());
                draft
                    .acceptance
                    .push(AcceptanceCriterion::new("planner-only", "y"));
                draft.allowed_tools = vec!["write_file".to_string(), "shell".to_string()];
                draft.budget = Budget::new().with_max_cost_usd(10.0).with_max_rework(9);
                Ok(draft)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(LoosePlanner),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let constraints = HostConstraints::new()
            .with_acceptance(vec![AcceptanceCriterion::new("host-required", "x")])
            .with_allowed_tools(vec!["write_file".to_string()])
            .with_budget(Budget::new().with_max_cost_usd(1.0).with_max_rework(1));
        let report = runner.run("task", constraints).unwrap();
        let host_criterion = report
            .plan
            .acceptance
            .iter()
            .find(|criterion| criterion.id == "host-required")
            .unwrap();
        assert!(host_criterion.required);
        assert_eq!(report.plan.allowed_tools, vec!["write_file".to_string()]);
        assert_eq!(report.plan.budget.max_cost_usd, Some(1.0));
        assert_eq!(report.plan.budget.max_rework, Some(1));
    }

    #[test]
    fn single_and_three_role_paths_are_compared_on_quality_time_and_cost() {
        struct Single(std::sync::Mutex<Option<HostConstraints>>);
        impl SingleAgent for Single {
            fn run(
                &self,
                _task: &str,
                constraints: &HostConstraints,
            ) -> Result<ExecutionOutcome, String> {
                *self.0.lock().unwrap() = Some(constraints.clone());
                Ok(ExecutionOutcome::new("single attempt")
                    .with_artifact(
                        ArtifactRef::new("single", "single-bad.txt")
                            .with_digest(artifact_digest("not good")),
                    )
                    .with_claimed_success(true)
                    .with_cost_usd(0.02)
                    .with_tokens(50)
                    .with_duration_ms(20))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["status OK"])),
            rule_evaluator(),
            BTreeMap::from([
                ("artifact-0.txt".to_string(), "status OK".to_string()),
                ("single-bad.txt".to_string(), "not good".to_string()),
            ]),
        );
        let single = Single(std::sync::Mutex::new(None));
        let comparison = runner
            .compare_with_single(&single, "task", HostConstraints::new())
            .unwrap();
        let captured = single.0.lock().unwrap().clone().unwrap();
        assert_eq!(captured.allowed_tools, vec!["write_file".to_string()]);
        assert_eq!(captured.budget.max_rework, Some(2));
        assert_eq!(captured.acceptance.len(), 1);
        assert!(comparison.three_role.accepted);
        // The single path's artifact fails the business criterion while the
        // three-role path passed; cost and time are reported for both.
        assert!(!comparison.single.accepted);
        assert_eq!(comparison.single.cost_usd, Some(0.02));
        assert_eq!(comparison.single.duration_ms, Some(20));
        assert_eq!(comparison.three_role.attempts, 1);
        assert_eq!(comparison.three_role.cost_usd, Some(0.01));
    }

    struct CustomExecutor {
        contents: Mutex<Vec<String>>,
        cost: Option<f64>,
        tokens: Option<u64>,
        duration: Option<u64>,
        tool_calls: Vec<String>,
    }

    impl CustomExecutor {
        fn new(contents: Vec<&str>) -> Self {
            Self {
                contents: Mutex::new(contents.into_iter().map(String::from).collect()),
                cost: Some(0.01),
                tokens: None,
                duration: None,
                tool_calls: Vec::new(),
            }
        }
        fn with_usage(
            mut self,
            cost: Option<f64>,
            tokens: Option<u64>,
            duration: Option<u64>,
        ) -> Self {
            self.cost = cost;
            self.tokens = tokens;
            self.duration = duration;
            self
        }
        fn with_tools(mut self, tools: &[&str]) -> Self {
            self.tool_calls = tools.iter().map(|tool| (*tool).to_string()).collect();
            self
        }
    }

    impl Executor for CustomExecutor {
        fn execute(&self, context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
            let mut queue = self.contents.lock().unwrap();
            let content = if queue.is_empty() {
                "bad".to_string()
            } else {
                queue.remove(0)
            };
            let path = format!("artifact-{}.txt", context.revision);
            let mut outcome = ExecutionOutcome::new(format!("revision {}", context.revision))
                .with_artifact(
                    ArtifactRef::new(format!("a-{}", context.revision), &path)
                        .with_digest(artifact_digest(&content)),
                )
                .with_claimed_success(true);
            if let Some(cost) = self.cost {
                outcome = outcome.with_cost_usd(cost);
            }
            if let Some(tokens) = self.tokens {
                outcome = outcome.with_tokens(tokens);
            }
            if let Some(duration) = self.duration {
                outcome = outcome.with_duration_ms(duration);
            }
            for tool in &self.tool_calls {
                outcome = outcome.with_tool_call(tool.clone());
            }
            Ok(outcome)
        }
    }

    struct UsageEvaluator {
        inner: Arc<dyn Evaluator>,
        cost: Option<f64>,
        tokens: Option<u64>,
        duration: Option<u64>,
    }

    impl Evaluator for UsageEvaluator {
        fn evaluate(&self, input: &EvaluatorInput) -> Result<EvaluationReport, String> {
            let mut report = self.inner.evaluate(input)?;
            report.cost_usd = self.cost;
            report.tokens = self.tokens;
            report.duration_ms = self.duration;
            Ok(report)
        }
    }

    #[test]
    fn budget_validation_rejects_zero_negative_and_nan_limits() {
        assert!(Budget::new().with_max_rework(0).validated().is_ok());
        for invalid in [
            Budget::new().with_max_cost_usd(0.0),
            Budget::new().with_max_cost_usd(-1.0),
            Budget::new().with_max_cost_usd(f64::NAN),
            Budget::new().with_max_tokens(0),
            Budget::new().with_max_duration_ms(0),
        ] {
            assert!(matches!(
                invalid.validated(),
                Err(CollaborationError::InvalidPlan(_))
            ));
        }
    }

    #[test]
    fn invalid_budget_on_host_or_planner_fails_the_run() {
        struct BadBudgetPlanner;
        impl Planner for BadBudgetPlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft.budget = Budget::new().with_max_cost_usd(-0.5);
                Ok(draft)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let bad_runner = CollaborationRunner::new(
            Arc::new(BadBudgetPlanner),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        assert!(matches!(
            bad_runner.run("task", HostConstraints::new()),
            Err(CollaborationError::InvalidPlan(_))
        ));
        let dir = tempfile::tempdir().unwrap();
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            rule_evaluator(),
            BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]),
        );
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_duration_ms(0));
        assert!(matches!(
            runner.run("task", constraints),
            Err(CollaborationError::InvalidPlan(_))
        ));
    }

    #[test]
    fn budget_exhausted_compares_known_totals_even_with_unknown_steps() {
        let known_over_cost = Spend {
            cost_usd: 0.5,
            cost_known: false,
            ..Spend::default()
        };
        assert!(
            budget_exhausted(&Budget::new().with_max_cost_usd(0.1), &known_over_cost).is_some()
        );
        let known_over_tokens = Spend {
            tokens: 50,
            tokens_known: false,
            ..Spend::default()
        };
        assert!(budget_exhausted(&Budget::new().with_max_tokens(10), &known_over_tokens).is_some());
        let known_over_duration = Spend {
            duration_ms: 100,
            duration_known: false,
            ..Spend::default()
        };
        assert!(budget_exhausted(
            &Budget::new().with_max_duration_ms(50),
            &known_over_duration
        )
        .is_some());
        let under = Spend {
            cost_usd: 0.01,
            cost_known: false,
            ..Spend::default()
        };
        assert!(budget_exhausted(&Budget::new().with_max_cost_usd(0.1), &under).is_none());
        assert!(known_over_cost.unknown_fields().contains(&"cost_usd"));
    }

    #[test]
    fn evaluator_reporting_only_tokens_does_not_disable_cost_budget() {
        let dir = tempfile::tempdir().unwrap();
        let executor =
            Arc::new(CustomExecutor::new(vec!["bad"]).with_usage(Some(0.12), None, Some(10)));
        let evaluator = Arc::new(UsageEvaluator {
            inner: rule_evaluator(),
            cost: None,
            tokens: Some(100),
            duration: None,
        });
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            executor,
            evaluator,
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "bad".to_string())]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let constraints = HostConstraints::new()
            .with_budget(Budget::new().with_max_cost_usd(0.1).with_max_rework(5));
        let report = runner.run("task", constraints).unwrap();
        assert_eq!(report.stop, CollaborationStop::BudgetExhausted);
        assert_eq!(report.revisions.len(), 1);
        assert_eq!(report.spend.cost_usd, 0.12);
        assert!(report.spend.cost_known);
        assert_eq!(report.spend.tokens, 100);
        assert!(!report.spend.tokens_known);
        assert_eq!(report.spend.duration_ms, 10);
        assert!(report.spend.duration_known);
        assert!(report
            .feedback
            .iter()
            .any(|line| line.contains("cost budget")));
    }

    #[test]
    fn executor_missing_duration_still_enforces_evaluator_duration_budget() {
        let dir = tempfile::tempdir().unwrap();
        let executor =
            Arc::new(CustomExecutor::new(vec!["bad"]).with_usage(Some(0.01), None, None));
        let evaluator = Arc::new(UsageEvaluator {
            inner: rule_evaluator(),
            cost: None,
            tokens: None,
            duration: Some(50),
        });
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            executor,
            evaluator,
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "bad".to_string())]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let constraints = HostConstraints::new()
            .with_budget(Budget::new().with_max_duration_ms(5).with_max_rework(5));
        let report = runner.run("task", constraints).unwrap();
        assert_eq!(report.stop, CollaborationStop::BudgetExhausted);
        assert_eq!(report.revisions.len(), 1);
        assert_eq!(report.spend.duration_ms, 50);
        assert!(!report.spend.duration_known);
        assert!(report
            .feedback
            .iter()
            .any(|line| line.contains("duration budget")));
    }

    #[test]
    fn evaluator_usage_is_counted_in_both_comparison_paths() {
        struct SingleWithUsage;
        impl SingleAgent for SingleWithUsage {
            fn run(
                &self,
                _task: &str,
                _constraints: &HostConstraints,
            ) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("single")
                    .with_artifact(
                        ArtifactRef::new("single", "single.txt").with_digest(artifact_digest("OK")),
                    )
                    .with_claimed_success(true)
                    .with_cost_usd(0.02)
                    .with_tokens(50)
                    .with_duration_ms(20))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let evaluator = Arc::new(UsageEvaluator {
            inner: rule_evaluator(),
            cost: Some(0.05),
            tokens: Some(10),
            duration: Some(5),
        });
        let executor =
            Arc::new(CustomExecutor::new(vec!["OK"]).with_usage(Some(0.01), Some(20), Some(10)));
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            executor,
            evaluator,
            Arc::new(MapSource {
                files: BTreeMap::from([
                    ("artifact-0.txt".to_string(), "OK".to_string()),
                    ("single.txt".to_string(), "OK".to_string()),
                ]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let comparison = runner
            .compare_with_single(&SingleWithUsage, "task", HostConstraints::new())
            .unwrap();
        assert!(comparison.three_role.accepted);
        assert!(comparison.single.accepted);
        assert!(
            (comparison.three_role.cost_usd.unwrap() - 0.06).abs() < 1e-9,
            "unexpected three-role cost: {:?}",
            comparison.three_role.cost_usd
        );
        assert!(
            (comparison.single.cost_usd.unwrap() - 0.07).abs() < 1e-9,
            "unexpected single cost: {:?}",
            comparison.single.cost_usd
        );
        assert_eq!(comparison.three_role.tokens, Some(30));
        assert_eq!(comparison.single.tokens, Some(60));
        assert_eq!(comparison.three_role.duration_ms, Some(15));
        assert_eq!(comparison.single.duration_ms, Some(25));
    }

    #[test]
    fn tool_policy_violation_rejects_and_stops_run() {
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]);
        let violation_runner = runner(
            dir.path(),
            Arc::new(CustomExecutor::new(vec!["OK"]).with_tools(&["shell"])),
            rule_evaluator(),
            files.clone(),
        );
        let report = violation_runner
            .run("task", HostConstraints::new())
            .unwrap();
        assert_eq!(report.stop, CollaborationStop::ToolPolicyViolation);
        assert!(!report.accepted());
        assert_eq!(report.revisions.len(), 1);
        assert_eq!(report.revisions[0].tool_policy_errors.len(), 1);
        assert!(report.feedback.iter().any(|line| line.contains("shell")));
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(evaluation
            .checks
            .iter()
            .any(|check| check.criterion_id == "tool_policy" && !check.passed));
        let handoffs = violation_runner.handoffs().all().unwrap();
        let last = handoffs.last().unwrap();
        assert_eq!(last.to, Role::Host);
        assert_eq!(last.summary, "tool policy violation");

        // The allowed tool is accepted.
        let allowed_runner = runner(
            dir.path(),
            Arc::new(CustomExecutor::new(vec!["OK"]).with_tools(&["write_file"])),
            rule_evaluator(),
            files,
        );
        let accepted = allowed_runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(accepted.stop, CollaborationStop::Accepted);
    }

    #[test]
    fn optional_criterion_failure_is_accepted_but_required_failure_is_not() {
        struct OptionalPlanner;
        impl Planner for OptionalPlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft
                    .acceptance
                    .push(AcceptanceCriterion::new("contains-ok", "must contain OK"));
                draft
                    .acceptance
                    .push(AcceptanceCriterion::new("optional-fail", "optional").optional());
                draft.allowed_tools = vec!["write_file".to_string()];
                draft.budget = Budget::new().with_max_rework(1);
                Ok(draft)
            }
        }
        struct OptionalVerifier;
        impl CriterionVerifier for OptionalVerifier {
            fn verify(
                &self,
                input: &EvaluatorInput,
                criterion: &AcceptanceCriterion,
            ) -> CheckResult {
                if criterion.id == "optional-fail" {
                    return CheckResult {
                        criterion_id: criterion.id.clone(),
                        passed: false,
                        reason: Some("optional check failed".to_string()),
                    };
                }
                ContainsOk.verify(input, criterion)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]);
        let evaluator: Arc<dyn Evaluator> =
            Arc::new(RuleEvaluator::new("rule-v1", Arc::new(OptionalVerifier)));
        let runner = CollaborationRunner::new(
            Arc::new(OptionalPlanner),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            evaluator,
            Arc::new(MapSource { files }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(report.stop, CollaborationStop::Accepted);
        assert!(report.revisions[0]
            .evaluation
            .as_ref()
            .unwrap()
            .checks
            .iter()
            .any(|check| check.criterion_id == "optional-fail" && !check.passed));
    }

    #[test]
    fn empty_acceptance_is_explicitly_accepted_with_artifact_and_rejected_when_missing() {
        struct EmptyPlanner;
        impl Planner for EmptyPlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft.allowed_tools = vec!["write_file".to_string()];
                draft.budget = Budget::new().with_max_rework(0);
                Ok(draft)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "anything".to_string())]);
        let runner = CollaborationRunner::new(
            Arc::new(EmptyPlanner),
            Arc::new(ScriptedExecutor::new(vec!["anything"])),
            rule_evaluator(),
            Arc::new(MapSource { files }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(report.stop, CollaborationStop::Accepted);

        // Claimed success without any artifact is rejected even with no criteria.
        struct EmptyOutcomeExecutor;
        impl Executor for EmptyOutcomeExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("claimed").with_claimed_success(true))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(EmptyPlanner),
            Arc::new(EmptyOutcomeExecutor),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        assert!(!report.accepted());

        // Even without claiming success, an empty submission with no criteria
        // is rejected because RuleEvaluator requires at least one artifact.
        struct SilentEmptyExecutor;
        impl Executor for SilentEmptyExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("done"))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(EmptyPlanner),
            Arc::new(SilentEmptyExecutor),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs-empty"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        assert!(!report.accepted());
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation.checks.iter().any(|check| {
            check.criterion_id == "artifacts"
                && !check.passed
                && check.reason.as_deref() == Some("no artifacts submitted")
        }));
    }

    #[test]
    fn role_errors_propagate_with_the_responsible_role() {
        struct FailPlanner;
        impl Planner for FailPlanner {
            fn plan(&self, _input: &PlannerInput) -> Result<PlanDraft, String> {
                Err("planner boom".to_string())
            }
        }
        struct FailExecutor;
        impl Executor for FailExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Err("executor boom".to_string())
            }
        }
        struct FailEvaluator;
        impl Evaluator for FailEvaluator {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                Err("evaluator boom".to_string())
            }
        }
        struct FailSingle;
        impl SingleAgent for FailSingle {
            fn run(
                &self,
                _task: &str,
                _constraints: &HostConstraints,
            ) -> Result<ExecutionOutcome, String> {
                Err("single boom".to_string())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let base = || {
            runner(
                dir.path(),
                Arc::new(ScriptedExecutor::new(vec!["OK"])),
                rule_evaluator(),
                BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]),
            )
        };
        let planner_fail = CollaborationRunner::new(
            Arc::new(FailPlanner),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs-planner"),
        )
        .unwrap();
        assert!(matches!(
            planner_fail.run("task", HostConstraints::new()),
            Err(CollaborationError::Planner(_))
        ));
        let executor_fail = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(FailExecutor),
            rule_evaluator(),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs-executor"),
        )
        .unwrap();
        assert!(matches!(
            executor_fail.run("task", HostConstraints::new()),
            Err(CollaborationError::Executor(_))
        ));
        let evaluator_fail = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            Arc::new(FailEvaluator),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]),
            }),
            dir.path().join("handoffs-evaluator"),
        )
        .unwrap();
        assert!(matches!(
            evaluator_fail.run("task", HostConstraints::new()),
            Err(CollaborationError::Evaluator(_))
        ));
        assert!(matches!(
            base().compare_with_single(&FailSingle, "task", HostConstraints::new()),
            Err(CollaborationError::SingleAgent(_))
        ));
    }

    #[test]
    fn plan_handoff_contains_structured_goal_tools_and_budget() {
        let dir = tempfile::tempdir().unwrap();
        let files = BTreeMap::from([("artifact-0.txt".to_string(), "OK".to_string())]);
        let runner = runner(
            dir.path(),
            Arc::new(ScriptedExecutor::new(vec!["OK"])),
            rule_evaluator(),
            files,
        );
        let report = runner.run("goal text", HostConstraints::new()).unwrap();
        let handoffs = runner.handoffs().all().unwrap();
        let plan_handoff = &handoffs[0];
        assert_eq!(
            plan_handoff.plan_goal.as_deref(),
            Some(report.plan.goal.as_str())
        );
        assert_eq!(plan_handoff.allowed_tools, vec!["write_file".to_string()]);
        assert_eq!(plan_handoff.budget.as_ref(), Some(&report.plan.budget));
        // Non-plan handoffs leave the structured fields empty.
        assert!(handoffs[1].plan_goal.is_none());
        assert!(handoffs[1].allowed_tools.is_empty());
        assert!(handoffs[1].budget.is_none());
    }

    #[test]
    fn concurrent_handoff_appends_receive_unique_versions() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileHandoffStore::new(dir.path()).unwrap();
        let handles = (0..8)
            .map(|index| {
                let store = store.clone();
                std::thread::spawn(move || {
                    store
                        .append(
                            1,
                            Role::Planner,
                            Role::Executor,
                            format!("handoff {index}"),
                            Vec::new(),
                            Vec::new(),
                        )
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let mut versions = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>();
        versions.sort_unstable();
        assert_eq!(versions, (1..=8).collect::<Vec<_>>());
        assert_eq!(store.all().unwrap().len(), 8);
    }

    struct UsageExecutor {
        cost: Option<f64>,
        tokens: Option<u64>,
        duration: Option<u64>,
        tools: Vec<String>,
    }

    impl Executor for UsageExecutor {
        fn execute(&self, context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
            let path = format!("artifact-{}.txt", context.revision);
            let mut outcome = ExecutionOutcome::new("done")
                .with_artifact(
                    ArtifactRef::new("a-0", path).with_digest(artifact_digest("status OK")),
                )
                .with_claimed_success(true)
                .with_tool_calls(self.tools.clone());
            if let Some(cost) = self.cost {
                outcome = outcome.with_cost_usd(cost);
            }
            if let Some(tokens) = self.tokens {
                outcome = outcome.with_tokens(tokens);
            }
            if let Some(duration) = self.duration {
                outcome = outcome.with_duration_ms(duration);
            }
            Ok(outcome)
        }
    }

    fn usage_runner(
        dir: &Path,
        executor: UsageExecutor,
        evaluator: Arc<dyn Evaluator>,
    ) -> CollaborationRunner {
        CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(executor),
            evaluator,
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]),
            }),
            dir.join("handoffs"),
        )
        .unwrap()
    }

    #[test]
    fn invalid_usage_is_rejected_and_overflow_is_checked() {
        let dir = tempfile::tempdir().unwrap();
        for bad_cost in [-1.0, f64::NAN, f64::INFINITY] {
            let runner = usage_runner(
                dir.path(),
                UsageExecutor {
                    cost: Some(bad_cost),
                    tokens: None,
                    duration: None,
                    tools: vec!["write_file".to_string()],
                },
                rule_evaluator(),
            );
            let error = runner.run("task", HostConstraints::new()).unwrap_err();
            assert!(
                matches!(error, CollaborationError::InvalidUsage(_)),
                "expected InvalidUsage for {bad_cost}, got {error:?}"
            );
        }
        let mut spend = Spend::default();
        spend.add_optional(None, Some(u64::MAX), None).unwrap();
        let overflow = spend.add_optional(None, Some(1), None).unwrap_err();
        assert!(matches!(overflow, CollaborationError::InvalidUsage(_)));
        let mut spend = Spend::default();
        spend.add_optional(None, None, Some(u64::MAX)).unwrap();
        assert!(matches!(
            spend.add_optional(None, None, Some(1)),
            Err(CollaborationError::InvalidUsage(_))
        ));
    }

    #[test]
    fn accepted_over_budget_reports_caveat_and_optional_criterion_not_counted_required() {
        struct OptionalPlanner;
        impl Planner for OptionalPlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft.acceptance.push(AcceptanceCriterion::new(
                    "contains-ok",
                    "artifact must contain OK",
                ));
                draft
                    .acceptance
                    .push(AcceptanceCriterion::new("optional-note", "optional").optional());
                draft.allowed_tools = vec!["write_file".to_string()];
                draft.budget = Budget::new().with_max_rework(2);
                Ok(draft)
            }
        }
        struct OptionalVerifier;
        impl CriterionVerifier for OptionalVerifier {
            fn verify(
                &self,
                input: &EvaluatorInput,
                criterion: &AcceptanceCriterion,
            ) -> CheckResult {
                if criterion.id == "optional-note" {
                    return CheckResult {
                        criterion_id: criterion.id.clone(),
                        passed: false,
                        reason: Some("optional failed".to_string()),
                    };
                }
                ContainsOk.verify(input, criterion)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(OptionalPlanner),
            Arc::new(UsageExecutor {
                cost: Some(2.0),
                tokens: None,
                duration: None,
                tools: vec!["write_file".to_string()],
            }),
            Arc::new(RuleEvaluator::new("rule-v1", Arc::new(OptionalVerifier))),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]),
            }),
            dir.path().join("handoffs"),
        )
        .unwrap();
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_cost_usd(1.0));
        struct SingleOk;
        impl SingleAgent for SingleOk {
            fn run(
                &self,
                _task: &str,
                _constraints: &HostConstraints,
            ) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("single")
                    .with_artifact(ArtifactRef::new("a-0", "artifact-0.txt"))
                    .with_claimed_success(true)
                    .with_tool_call("write_file")
                    .with_cost_usd(0.01))
            }
        }
        let comparison = runner
            .compare_with_single(&SingleOk, "task", constraints)
            .unwrap();
        assert!(comparison.three_role.accepted);
        assert_eq!(comparison.three_role.required_checks, 1);
        assert_eq!(comparison.three_role.passed_checks, 1);
        assert_eq!(comparison.single.required_checks, 1);
        assert_eq!(comparison.single.passed_checks, 1);
        assert!(comparison
            .collaboration
            .caveats
            .iter()
            .any(|caveat| caveat.contains("accepted result exceeded budget")));
    }

    #[test]
    fn tool_policy_violation_takes_priority_over_plan_change_request() {
        struct ChangeAsking;
        impl Evaluator for ChangeAsking {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                let mut report = EvaluationReport::new("change-asker", false);
                report.plan_change_request = Some(PlanChangeRequest {
                    requested_by: "change-asker".to_string(),
                    detail: "change acceptance".to_string(),
                });
                Ok(report)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = usage_runner(
            dir.path(),
            UsageExecutor {
                cost: Some(0.01),
                tokens: None,
                duration: None,
                tools: vec!["shell".to_string()],
            },
            Arc::new(ChangeAsking),
        );
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert_eq!(report.stop, CollaborationStop::ToolPolicyViolation);
        assert!(report.plan_change_request.is_none());
    }

    #[test]
    fn custom_evaluator_cannot_accept_past_artifact_or_tool_policy_errors() {
        struct AlwaysAccept;
        impl Evaluator for AlwaysAccept {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                Ok(EvaluationReport::new("always-accept", true))
            }
        }
        // Missing artifact: the custom evaluator returns accepted=true, but the
        // runner must force rejection and record the artifact error.
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(ScriptedExecutor::new(vec![])),
            Arc::new(AlwaysAccept),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs-integrity"),
        )
        .unwrap();
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(0));
        let report = runner.run("task", constraints).unwrap();
        assert!(!report.accepted());
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation.checks.iter().any(|check| {
            check.criterion_id == "artifacts" && !check.passed && check.reason.is_some()
        }));
        assert!(!evaluation.feedback.is_empty());

        // Disallowed tool: the run stops as ToolPolicyViolation and the saved
        // evaluation is rejected too.
        struct DisallowedToolExecutor;
        impl Executor for DisallowedToolExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("used shell")
                    .with_artifact(ArtifactRef::new("artifact-0.txt", "out.txt"))
                    .with_tool_calls(vec!["shell".to_string()]))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(DisallowedToolExecutor),
            Arc::new(AlwaysAccept),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]),
            }),
            dir.path().join("handoffs-policy"),
        )
        .unwrap();
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(0));
        let report = runner.run("task", constraints).unwrap();
        assert_eq!(report.stop, CollaborationStop::ToolPolicyViolation);
        assert!(!report.accepted());
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation
            .checks
            .iter()
            .any(|check| { check.criterion_id == "tool_policy" && !check.passed }));
    }

    #[test]
    fn custom_evaluator_cannot_accept_empty_submission_without_success_claim() {
        struct EmptyCriteriaPlanner;
        impl Planner for EmptyCriteriaPlanner {
            fn plan(&self, input: &PlannerInput) -> Result<PlanDraft, String> {
                let mut draft = PlanDraft::new(input.task.clone());
                draft.allowed_tools = vec!["write_file".to_string()];
                draft.budget = Budget::new().with_max_rework(0);
                Ok(draft)
            }
        }
        struct AlwaysAccept;
        impl Evaluator for AlwaysAccept {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                Ok(EvaluationReport::new("always-accept", true))
            }
        }
        struct SilentExecutor;
        impl Executor for SilentExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("done"))
            }
        }

        // No criteria, no artifacts, no success claim: a custom evaluator's
        // accepted=true must not stand.
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(EmptyCriteriaPlanner),
            Arc::new(SilentExecutor),
            Arc::new(AlwaysAccept),
            Arc::new(MapSource {
                files: BTreeMap::new(),
            }),
            dir.path().join("handoffs-empty-custom"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert!(!report.accepted());
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation.checks.iter().any(|check| {
            check.criterion_id == "artifacts"
                && !check.passed
                && check.reason.as_deref() == Some("no artifacts submitted")
        }));
        assert!(evaluation
            .feedback
            .iter()
            .any(|item| item == "no artifacts submitted"));

        // With an artifact and no criteria the custom evaluator's acceptance
        // still holds (also verifies the empty-submission guard is narrow).
        struct ArtifactExecutor;
        impl Executor for ArtifactExecutor {
            fn execute(&self, _context: &ExecutionContext) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("done")
                    .with_artifact(ArtifactRef::new("a-0", "artifact-0.txt")))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(EmptyCriteriaPlanner),
            Arc::new(ArtifactExecutor),
            Arc::new(AlwaysAccept),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "anything".to_string())]),
            }),
            dir.path().join("handoffs-empty-custom-artifact"),
        )
        .unwrap();
        let report = runner.run("task", HostConstraints::new()).unwrap();
        assert!(report.accepted());
    }

    #[test]
    fn custom_evaluator_omitting_required_check_is_rejected() {
        struct LazyEvaluator;
        impl Evaluator for LazyEvaluator {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                // Claims acceptance without reporting any checks.
                Ok(EvaluationReport::new("lazy", true))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(ScriptedExecutor::new(vec!["status OK"])),
            Arc::new(LazyEvaluator),
            Arc::new(MapSource {
                files: BTreeMap::from([("artifact-0.txt".to_string(), "status OK".to_string())]),
            }),
            dir.path().join("handoffs-lazy"),
        )
        .unwrap();
        let constraints = HostConstraints::new().with_budget(Budget::new().with_max_rework(0));
        let report = runner.run("task", constraints).unwrap();
        assert!(!report.accepted());
        assert_eq!(report.stop, CollaborationStop::ReworkLimitExceeded);
        let evaluation = report.revisions[0].evaluation.as_ref().unwrap();
        assert!(!evaluation.accepted);
        assert!(evaluation.checks.iter().any(|check| {
            check.criterion_id == "contains-ok"
                && !check.passed
                && check
                    .reason
                    .as_deref()
                    .unwrap_or("")
                    .contains("did not report")
        }));
        assert!(report
            .feedback
            .iter()
            .any(|feedback| feedback.contains("was not reported by the evaluator")));
    }
    #[test]
    fn required_check_metrics_use_last_check_semantics() {
        struct PassThenFailEvaluator;
        impl Evaluator for PassThenFailEvaluator {
            fn evaluate(&self, _input: &EvaluatorInput) -> Result<EvaluationReport, String> {
                let mut report = EvaluationReport::new("pass-then-fail", true);
                report.checks.push(CheckResult {
                    criterion_id: "contains-ok".to_string(),
                    passed: true,
                    reason: None,
                });
                report.checks.push(CheckResult {
                    criterion_id: "contains-ok".to_string(),
                    passed: false,
                    reason: Some("final assertion failed".to_string()),
                });
                Ok(report)
            }
        }
        struct Single;
        impl SingleAgent for Single {
            fn run(
                &self,
                _task: &str,
                _constraints: &HostConstraints,
            ) -> Result<ExecutionOutcome, String> {
                Ok(ExecutionOutcome::new("single")
                    .with_artifact(
                        ArtifactRef::new("single", "single.txt")
                            .with_digest(artifact_digest("not good")),
                    )
                    .with_claimed_success(true)
                    .with_tool_calls(Vec::new()))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let runner = CollaborationRunner::new(
            Arc::new(FixedPlanner),
            Arc::new(ScriptedExecutor::new(vec!["status OK"])),
            Arc::new(PassThenFailEvaluator),
            Arc::new(MapSource {
                files: BTreeMap::from([
                    ("artifact-0.txt".to_string(), "status OK".to_string()),
                    ("single.txt".to_string(), "not good".to_string()),
                ]),
            }),
            dir.path().join("handoffs-last-check"),
        )
        .unwrap();
        let comparison = runner
            .compare_with_single(&Single, "task", HostConstraints::new())
            .unwrap();
        assert!(!comparison.single.accepted);
        assert_eq!(comparison.single.passed_checks, 0);
        assert_eq!(comparison.single.required_checks, 1);
        assert!(!comparison.three_role.accepted);
        assert_eq!(comparison.three_role.passed_checks, 0);
        assert_eq!(comparison.three_role.required_checks, 1);
    }
}
