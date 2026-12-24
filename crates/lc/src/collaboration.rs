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

    /// Combines two budgets, keeping the stricter limit of each field.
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spend {
    /// Known cost in USD.
    pub cost_usd: f64,
    /// Whether every step reported a cost.
    pub cost_known: bool,
    /// Known tokens.
    pub tokens: u64,
    /// Whether every step reported tokens.
    pub tokens_known: bool,
    /// Known duration in milliseconds.
    pub duration_ms: u64,
    /// Whether every step reported a duration.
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
    fn add(&mut self, cost: Option<f64>, tokens: Option<u64>, duration: Option<u64>) {
        self.cost_known = self.cost_known && cost.is_some();
        if let Some(cost) = cost {
            self.cost_usd += cost;
        }
        self.tokens_known = self.tokens_known && tokens.is_some();
        if let Some(tokens) = tokens {
            self.tokens += tokens;
        }
        self.duration_known = self.duration_known && duration.is_some();
        if let Some(duration) = duration {
            self.duration_ms += duration;
        }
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
        for error in &input.artifact_errors {
            report.checks.push(CheckResult {
                criterion_id: "artifacts".to_string(),
                passed: false,
                reason: Some(error.clone()),
            });
            report.feedback.push(error.clone());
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
    /// The evaluator rejected the final available revision.
    Rejected,
    /// The rework limit was reached while still rejected.
    ReworkLimitExceeded,
    /// The budget was exhausted; control returns to the host.
    BudgetExhausted,
    /// The evaluator requested a plan change; only the host may apply it.
    PlanChangeRequiresHost,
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
}

fn merge_plan(
    task: &str,
    host: &HostConstraints,
    draft: PlanDraft,
) -> Result<Plan, CollaborationError> {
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
    Ok(Plan {
        version: 1,
        goal,
        acceptance: criteria,
        allowed_tools,
        budget,
    })
}

fn budget_exhausted(budget: &Budget, spend: &Spend) -> Option<String> {
    if let (Some(max), true) = (budget.max_cost_usd, spend.cost_known) {
        if spend.cost_usd >= max {
            return Some(format!(
                "cost budget exhausted: {:.4} >= {:.4}",
                spend.cost_usd, max
            ));
        }
    }
    if let (Some(max), true) = (budget.max_tokens, spend.tokens_known) {
        if spend.tokens >= max {
            return Some(format!(
                "token budget exhausted: {} >= {}",
                spend.tokens, max
            ));
        }
    }
    if let (Some(max), true) = (budget.max_duration_ms, spend.duration_known) {
        if spend.duration_ms >= max {
            return Some(format!(
                "duration budget exhausted: {}ms >= {}ms",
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
    ) -> Result<EvaluationReport, CollaborationError> {
        let input = EvaluatorInput {
            goal: plan.goal.clone(),
            acceptance: plan.acceptance.clone(),
            allowed_tools: plan.allowed_tools.clone(),
            artifacts: contents.to_vec(),
            summary: outcome.summary.clone(),
            claimed_success: outcome.claimed_success,
            artifact_errors: artifact_errors.to_vec(),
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
        let mut report = CollaborationReport {
            plan: plan.clone(),
            revisions: Vec::new(),
            stop: CollaborationStop::Rejected,
            spend: Spend::default(),
            handoff_versions: Vec::new(),
            feedback: Vec::new(),
            plan_change_request: None,
        };
        let mut handoff = self.handoffs.append(
            plan.version,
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
                .add(outcome.cost_usd, outcome.tokens, outcome.duration_ms);
            let (contents, artifact_errors) = self.load_artifacts(&outcome);
            handoff = self.handoffs.append(
                plan.version,
                Role::Executor,
                Role::Evaluator,
                outcome.summary.clone(),
                outcome.artifacts.clone(),
                artifact_errors.clone(),
            )?;
            report.handoff_versions.push(handoff);
            let evaluation = self.evaluate(&plan, &outcome, &contents, &artifact_errors)?;
            if evaluation.cost_usd.is_some()
                || evaluation.tokens.is_some()
                || evaluation.duration_ms.is_some()
            {
                report.spend.add(
                    evaluation.cost_usd,
                    evaluation.tokens,
                    evaluation.duration_ms,
                );
            }
            let mut revision_handoffs = vec![handoff];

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
                handoff_versions: revision_handoffs,
            });
            if accepted {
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
        if report.stop == CollaborationStop::Rejected {
            // No revision ran at all (for example a budget of zero).
            report.stop = CollaborationStop::BudgetExhausted;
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
        let evaluation = self.evaluate(&plan, &outcome, &contents, &artifact_errors)?;
        let passed_checks = evaluation
            .checks
            .iter()
            .filter(|check| check.passed)
            .count();
        let required_checks = evaluation
            .checks
            .iter()
            .filter(|check| check.criterion_id != "artifacts")
            .count();
        let single_metrics = PathMetrics {
            accepted: evaluation.accepted,
            passed_checks,
            required_checks,
            cost_usd: outcome.cost_usd,
            tokens: outcome.tokens,
            duration_ms: outcome.duration_ms,
            attempts: 1,
        };
        let last_evaluation = collaboration
            .revisions
            .last()
            .and_then(|record| record.evaluation.as_ref());
        let passed_three = last_evaluation.map_or(0, |report| {
            report.checks.iter().filter(|check| check.passed).count()
        });
        let required_three = last_evaluation.map_or(0, |report| {
            report
                .checks
                .iter()
                .filter(|check| check.criterion_id != "artifacts")
                .count()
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
}
