//! Offline controlled-experience experiments (0.36.0, opt-in).
//!
//! The runner compares the same test cases under three conditions: no
//! experience, validated/active experience, and explicitly supplied incorrect
//! experience. It does not call a model or a tool itself: the caller provides a
//! factory, normally backed by scripted agents and simulated tools.
//!
//! The report is descriptive. A small offline run is not evidence that a real
//! model gains the same benefit.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use lc_memory::{ExperienceRecord, ExperienceState, ExperienceStore, ExperienceUsage};
use serde::{Deserialize, Serialize};

/// One comparison condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExperimentGroup {
    /// No experience injected.
    NoExperience,
    /// Explicitly validated and active experience injected.
    ValidatedExperience,
    /// Deliberately incorrect fixture experience injected.
    IncorrectExperience,
}

impl ExperimentGroup {
    /// Stable label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::NoExperience => "no_experience",
            Self::ValidatedExperience => "validated_experience",
            Self::IncorrectExperience => "incorrect_experience",
        }
    }
}

/// Dataset split. The runner only executes `Test` cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperimentSplit {
    /// Used to produce experience.
    Train,
    /// Used to validate experience.
    Validation,
    /// Frozen evaluation cases.
    Test,
}

/// One evaluation case with a caller-owned assertion.
#[derive(Clone)]
pub struct ExperimentCase {
    /// Stable case id.
    pub case_id: String,
    /// Task family, used for reporting only.
    pub family: String,
    /// Dataset split.
    pub split: ExperimentSplit,
    /// Task input.
    pub input: String,
    /// Business assertion over the final answer. It must not read the
    /// condition or the experience set.
    pub assertion: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

impl std::fmt::Debug for ExperimentCase {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExperimentCase")
            .field("case_id", &self.case_id)
            .field("family", &self.family)
            .field("split", &self.split)
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

/// Result of one agent execution in one condition.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentOutput {
    /// Final answer.
    pub answer: String,
    /// Tool calls made by the agent.
    pub tool_calls: usize,
    /// Tokens used, when known.
    pub tokens: Option<u64>,
    /// Cost in USD, when known.
    pub cost_usd: Option<f64>,
    /// Isolated workspace the agent ran in, when it used one. A business
    /// verifier can inspect files/artifacts here.
    pub workspace: Option<PathBuf>,
}

/// Application-defined business verification over a run result.
pub trait ExperimentVerifier: Send + Sync {
    /// Returns whether the business result is acceptable, or an evaluation
    /// error (for example a command that could not run).
    fn verify(&self, output: &ExperimentOutput) -> Result<bool, String>;
}

/// Agent used by the experiment. The factory must return a fresh instance for
/// every `(case, group)` so the conditions cannot share state.
#[async_trait]
pub trait ExperimentAgent: Send + Sync {
    /// Runs one case with the experience set selected for that condition.
    async fn run(
        &self,
        input: &str,
        experiences: &[ExperienceRecord],
    ) -> Result<ExperimentOutput, String>;
}

/// Creates a fresh agent for one condition.
pub trait ExperimentAgentFactory: Send + Sync {
    /// Creates an agent for `group` and `case_id`.
    fn create(
        &self,
        group: ExperimentGroup,
        case_id: &str,
    ) -> Result<Arc<dyn ExperimentAgent>, String>;
}

/// Fixture experience sets.
#[derive(Debug, Clone, Default)]
pub struct ExperimentPlan {
    /// Must be `Active`; the runner rejects anything else.
    pub validated: Vec<ExperienceRecord>,
    /// Deliberately wrong fixtures used only by the incorrect group.
    pub incorrect: Vec<ExperienceRecord>,
}

/// One case/condition result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    /// Case id.
    pub case_id: String,
    /// Condition.
    pub group: ExperimentGroup,
    /// Whether the assertion and any configured business verifier passed.
    pub passed: bool,
    /// Agent or verifier failure, when it returned an error.
    pub error: Option<String>,
    /// Tool calls reported by the agent.
    pub tool_calls: usize,
    /// Tokens, when known.
    pub tokens: Option<u64>,
    /// Cost, when known.
    pub cost_usd: Option<f64>,
    /// Wall-clock duration of the run(s), in milliseconds.
    pub elapsed_ms: u64,
}

/// Per-case comparison across the three conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseComparison {
    /// Case id.
    pub case_id: String,
    /// No-experience result.
    pub no_experience: bool,
    /// Validated-experience result.
    pub validated: bool,
    /// Incorrect-experience result.
    pub incorrect: bool,
    /// `true` when the incorrect condition turned a passing case into a
    /// failure.
    pub negative_transfer: bool,
    /// `true` when at least one condition failed to execute (factory or agent
    /// error). Such a case is excluded from improved/regressed/negative-transfer
    /// counts because execution failure is not a policy outcome.
    pub incomparable: bool,
}

/// Who guarantees that experiment groups do not share a workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentIsolation {
    /// The factory/caller creates and isolates each workspace. This is the
    /// default because the offline runner cannot know a factory's paths.
    #[default]
    CallerManaged,
    /// The host wired a factory that provides a fresh isolated environment for
    /// every run and declares that guarantee.
    FrameworkManaged,
}

/// Aggregate report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentReport {
    /// Results, in case/group order.
    pub results: Vec<CaseResult>,
    /// Per-case comparison.
    pub comparisons: Vec<CaseComparison>,
    /// Passed / total for each condition.
    pub passed: [usize; 3],
    /// Execution errors per condition (factory or agent failures).
    pub errors: [usize; 3],
    /// Cases with at least one execution error; excluded from the comparison
    /// counters below.
    pub incomparable: usize,
    /// Total cases per condition (may differ only if a case errored).
    pub total: usize,
    /// Cases where validated experience helped.
    pub improved: usize,
    /// Cases where validated experience hurt.
    pub regressed: usize,
    /// Cases where incorrect experience turned pass into failure.
    pub negative_transfers: usize,
    /// Non-fatal issues (for example a failed usage-record write).
    pub warnings: Vec<String>,
    /// Caller-recorded configuration (model, policy, temperature, limits).
    pub config: BTreeMap<String, String>,
    /// Number of repetitions per (case, condition).
    pub repeats: usize,
    /// Who is responsible for per-run workspace isolation.
    #[serde(default)]
    pub environment_isolation: EnvironmentIsolation,
}

impl ExperimentReport {
    /// Renders a markdown report with the per-case matrix, errors, token and
    /// cost totals, and the caveats.
    pub fn to_markdown(&self) -> String {
        let mut output =
            String::from("| case | no experience | validated | incorrect | negative transfer |\n");
        output.push_str("|---|---|---|---|---|\n");
        for comparison in &self.comparisons {
            output.push_str(&format!(
                "| {} | {} | {} | {} | {} |\n",
                comparison.case_id,
                yes_no(comparison.no_experience),
                yes_no(comparison.validated),
                yes_no(comparison.incorrect),
                yes_no(comparison.negative_transfer),
            ));
        }
        output.push_str(&format!(
            "\nTotals: none {}/{} · validated {}/{} · incorrect {}/{}\n",
            self.passed[0], self.total, self.passed[1], self.total, self.passed[2], self.total
        ));
        output.push_str(&format!(
            "Environment isolation: {:?} (caller-managed by default; declare framework-managed only if the factory guarantees it)\n",
            self.environment_isolation
        ));
        output.push_str(&format!(
            "Improved {} · regressed {} · negative transfers {} · errors {} · incomparable {}\n",
            self.improved,
            self.regressed,
            self.negative_transfers,
            self.errors.iter().sum::<usize>(),
            self.incomparable
        ));
        let tokens: usize = self
            .results
            .iter()
            .filter_map(|result| result.tokens)
            .sum::<u64>() as usize;
        let known_tokens = self
            .results
            .iter()
            .filter(|result| result.tokens.is_some())
            .count();
        let cost: f64 = self
            .results
            .iter()
            .filter_map(|result| result.cost_usd)
            .sum();
        let known_cost = self
            .results
            .iter()
            .filter(|result| result.cost_usd.is_some())
            .count();
        output.push_str(&format!(
            "Tokens: {tokens} across {known_tokens}/{} results · cost: ${cost:.6} across {known_cost}/{} results\n",
            self.results.len(),
            self.results.len()
        ));
        let errors: Vec<String> = self
            .results
            .iter()
            .filter_map(|result| {
                result.error.as_ref().map(|error| {
                    format!("- {} / {}: {error}", result.case_id, result.group.label())
                })
            })
            .collect();
        if !errors.is_empty() {
            output.push_str("\nErrors:\n");
            output.push_str(&errors.join("\n"));
            output.push('\n');
        }
        if !self.warnings.is_empty() {
            output.push_str("\nWarnings:\n");
            for warning in &self.warnings {
                output.push_str(&format!("- {warning}\n"));
            }
        }
        let caveats = self.caveats();
        if !caveats.is_empty() {
            output.push_str("\nCaveats:\n");
            for caveat in caveats {
                output.push_str(&format!("- {caveat}\n"));
            }
        }
        output
    }

    /// Human-readable warnings about what the report does not prove.
    pub fn caveats(&self) -> Vec<String> {
        let mut caveats = Vec::new();
        if self.total < 20 {
            caveats.push(
                "small sample: this is a demonstration, not evidence of general benefit"
                    .to_string(),
            );
        }
        let missing_cost = self
            .results
            .iter()
            .filter(|result| result.cost_usd.is_none())
            .count();
        if missing_cost > 0 {
            caveats.push(format!(
                "{missing_cost} result(s) have unknown cost; unknown is not zero"
            ));
        }
        if self.incomparable > 0 {
            caveats.push(format!(
                "{} case(s) had execution errors and were excluded from improved/regressed/negative-transfer counts",
                self.incomparable
            ));
        }
        caveats
    }
}

fn merge_repeat(aggregate: &mut Option<CaseResult>, next: CaseResult) {
    match aggregate {
        None => *aggregate = Some(next),
        Some(current) => {
            current.passed &= next.passed;
            if current.error.is_none() {
                current.error = next.error;
            }
            current.tool_calls += next.tool_calls;
            current.tokens = match (current.tokens, next.tokens) {
                (Some(left), Some(right)) => Some(left + right),
                _ => None,
            };
            current.cost_usd = match (current.cost_usd, next.cost_usd) {
                (Some(left), Some(right)) => Some(left + right),
                _ => None,
            };
            current.elapsed_ms += next.elapsed_ms;
        }
    }
}

fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

/// Runs a plan over `cases` using `factory`.
#[derive(Clone, Default)]
pub struct ExperimentRunner {
    plan: ExperimentPlan,
    usage_store: Option<Arc<dyn ExperienceStore>>,
    experience_store: Option<Arc<dyn ExperienceStore>>,
    verifiers: HashMap<String, Arc<dyn ExperimentVerifier>>,
    config: BTreeMap<String, String>,
    repeats: usize,
    environment_isolation: EnvironmentIsolation,
}

impl std::fmt::Debug for ExperimentRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExperimentRunner")
            .field("plan", &self.plan)
            .field("usage_store", &self.usage_store.is_some())
            .field("experience_store", &self.experience_store.is_some())
            .field("verifiers", &self.verifiers.len())
            .field("config", &self.config)
            .field("repeats", &self.repeats)
            .finish()
    }
}

impl ExperimentRunner {
    /// Creates a runner. Returns an error if a "validated" fixture is not
    /// actually active, because the incorrect/experimental path must not
    /// silently promote a candidate.
    pub fn new(plan: ExperimentPlan) -> Result<Self, String> {
        if let Some(record) = plan
            .validated
            .iter()
            .find(|record| record.state != ExperienceState::Active)
        {
            return Err(format!(
                "validated experience {} v{} is {:?}, not active",
                record.id, record.version, record.state
            ));
        }
        Ok(Self {
            plan,
            usage_store: None,
            experience_store: None,
            verifiers: HashMap::new(),
            config: BTreeMap::new(),
            repeats: 1,
            environment_isolation: EnvironmentIsolation::CallerManaged,
        })
    }

    /// Declares who isolates the environment for each group run.
    ///
    /// The default is [`EnvironmentIsolation::CallerManaged`]; the report
    /// records this so readers do not assume framework-managed isolation.
    pub fn with_environment_isolation(mut self, isolation: EnvironmentIsolation) -> Self {
        self.environment_isolation = isolation;
        self
    }

    /// Registers a business verifier for one case id.
    ///
    /// The verifier runs after the text assertion and can inspect the workspace
    /// recorded in [`ExperimentOutput::workspace`].
    pub fn with_verifier(
        mut self,
        case_id: impl Into<String>,
        verifier: Arc<dyn ExperimentVerifier>,
    ) -> Self {
        self.verifiers.insert(case_id.into(), verifier);
        self
    }

    /// Records the configuration used for the experiment (model, policy,
    /// limits). It is reported verbatim and not interpreted by the runner.
    pub fn with_config(mut self, config: BTreeMap<String, String>) -> Self {
        self.config = config;
        self
    }

    /// Runs each (case, condition) this many times. A result passes only when
    /// every repetition passes; tokens, cost, tool calls and elapsed time are
    /// summed. Default 1.
    pub fn with_repeats(mut self, repeats: usize) -> Self {
        self.repeats = repeats.max(1);
        self
    }

    /// Records which cases used each validated experience, and re-reads the
    /// validated records from this store before the run.
    ///
    /// If a record was revoked, invalidated or removed after the runner was
    /// built, the validated group is reported as an execution error instead of
    /// using the stale copy.
    pub fn with_usage_store(mut self, store: Arc<dyn ExperienceStore>) -> Self {
        self.usage_store = Some(Arc::clone(&store));
        self.experience_store = Some(store);
        self
    }

    /// Re-reads validated records from this store before the run.
    pub fn with_experience_store(mut self, store: Arc<dyn ExperienceStore>) -> Self {
        self.experience_store = Some(store);
        self
    }

    /// Re-reads the validated fixtures and requires every one to be Active.
    async fn reload_active_validated(&self) -> Result<Vec<ExperienceRecord>, String> {
        let Some(store) = &self.experience_store else {
            return Ok(self.plan.validated.clone());
        };
        let mut resolved = Vec::with_capacity(self.plan.validated.len());
        for record in &self.plan.validated {
            match store.get(&record.id, record.version).await {
                Ok(Some(current)) if current.state == ExperienceState::Active => {
                    resolved.push(current)
                }
                Ok(Some(current)) => {
                    return Err(format!(
                        "validated experience {} v{} is {:?}, not active",
                        record.id, record.version, current.state
                    ))
                }
                Ok(None) => {
                    return Err(format!(
                        "validated experience {} v{} no longer exists",
                        record.id, record.version
                    ))
                }
                Err(error) => {
                    return Err(format!(
                        "failed to reload validated experience {} v{}: {error}",
                        record.id, record.version
                    ))
                }
            }
        }
        Ok(resolved)
    }

    /// Runs only `Split::Test` cases. `Train`/`Validation` cases are ignored.
    pub async fn run(
        &self,
        cases: &[ExperimentCase],
        factory: &dyn ExperimentAgentFactory,
    ) -> ExperimentReport {
        let test_cases: Vec<&ExperimentCase> = cases
            .iter()
            .filter(|case| case.split == ExperimentSplit::Test)
            .collect();
        let mut results = Vec::new();
        let mut comparisons = Vec::new();
        let mut passed = [0usize; 3];
        let mut errors = [0usize; 3];
        let mut incomparable = 0;
        let mut improved = 0;
        let mut regressed = 0;
        let mut negative_transfers = 0;
        let mut warnings = Vec::new();

        if self.experience_store.is_none() && !self.plan.validated.is_empty() {
            warnings.push(
                "no experience store configured: validated records are treated as fixed offline fixtures and are not re-checked"
                    .to_string(),
            );
        }

        for case in &test_cases {
            let mut group_passed = [false; 3];
            let mut group_error = [false; 3];
            for (index, group) in [
                ExperimentGroup::NoExperience,
                ExperimentGroup::ValidatedExperience,
                ExperimentGroup::IncorrectExperience,
            ]
            .into_iter()
            .enumerate()
            {
                let mut factory_succeeded = false;
                let mut aggregate: Option<CaseResult> = None;
                let mut used_records: Vec<ExperienceRecord> = Vec::new();
                for _ in 0..self.repeats.max(1) {
                    let started = std::time::Instant::now();
                    // A revocation can land between repetitions; re-read before
                    // every actual run instead of reusing the group's snapshot.
                    let repeat_experiences: Vec<ExperienceRecord> = match group {
                        ExperimentGroup::NoExperience => Vec::new(),
                        ExperimentGroup::IncorrectExperience => self.plan.incorrect.clone(),
                        ExperimentGroup::ValidatedExperience => {
                            match self.reload_active_validated().await {
                                Ok(records) => records,
                                Err(error) => {
                                    warnings.push(format!("case {}: {error}", case.case_id));
                                    let result = CaseResult {
                                        case_id: case.case_id.clone(),
                                        group,
                                        passed: false,
                                        error: Some(error),
                                        tool_calls: 0,
                                        tokens: None,
                                        cost_usd: None,
                                        elapsed_ms: 0,
                                    };
                                    merge_repeat(&mut aggregate, result);
                                    break;
                                }
                            }
                        }
                    };
                    for record in &repeat_experiences {
                        if !used_records
                            .iter()
                            .any(|used| used.id == record.id && used.version == record.version)
                        {
                            used_records.push(record.clone());
                        }
                    }
                    let created = factory.create(group, &case.case_id);
                    let result = match created {
                        Ok(agent) => {
                            factory_succeeded = true;
                            match agent.run(&case.input, &repeat_experiences).await {
                                Ok(output) => {
                                    let mut passed = (case.assertion)(&output.answer);
                                    let mut error = None;
                                    if let Some(verifier) = self.verifiers.get(&case.case_id) {
                                        match verifier.verify(&output) {
                                            Ok(verified) => passed &= verified,
                                            Err(verifier_error) => {
                                                passed = false;
                                                error = Some(format!(
                                                    "business verifier failed: {verifier_error}"
                                                ));
                                            }
                                        }
                                    }
                                    CaseResult {
                                        case_id: case.case_id.clone(),
                                        group,
                                        passed,
                                        error,
                                        tool_calls: output.tool_calls,
                                        tokens: output.tokens,
                                        cost_usd: output.cost_usd,
                                        elapsed_ms: 0,
                                    }
                                }
                                Err(error) => CaseResult {
                                    case_id: case.case_id.clone(),
                                    group,
                                    passed: false,
                                    error: Some(error),
                                    tool_calls: 0,
                                    tokens: None,
                                    cost_usd: None,
                                    elapsed_ms: 0,
                                },
                            }
                        }
                        Err(error) => CaseResult {
                            case_id: case.case_id.clone(),
                            group,
                            passed: false,
                            error: Some(error),
                            tool_calls: 0,
                            tokens: None,
                            cost_usd: None,
                            elapsed_ms: 0,
                        },
                    };
                    let mut result = result;
                    result.elapsed_ms = started.elapsed().as_millis() as u64;
                    merge_repeat(&mut aggregate, result);
                }
                if factory_succeeded && group == ExperimentGroup::ValidatedExperience {
                    if let Some(store) = &self.usage_store {
                        for record in &used_records {
                            if let Err(error) = store
                                .record_usage(ExperienceUsage::for_case(
                                    record.id.clone(),
                                    record.version,
                                    case.case_id.clone(),
                                ))
                                .await
                            {
                                log::warn!(
                                    target: "lc::experiment",
                                    "failed to record experience usage for {} v{} case {}: {error}",
                                    record.id,
                                    record.version,
                                    case.case_id
                                );
                                warnings.push(format!(
                                    "failed to record usage for {} v{} case {}: {error}",
                                    record.id, record.version, case.case_id
                                ));
                            }
                        }
                    }
                }
                let result = aggregate.expect("at least one repetition");
                if result.passed {
                    passed[index] += 1;
                }
                if result.error.is_some() {
                    group_error[index] = true;
                    errors[index] += 1;
                }
                group_passed[index] = result.passed;
                results.push(result);
            }
            let case_incomparable = group_error.iter().any(|failed| *failed);
            let mut negative_transfer = false;
            if case_incomparable {
                incomparable += 1;
            } else {
                if group_passed[1] && !group_passed[0] {
                    improved += 1;
                }
                if !group_passed[1] && group_passed[0] {
                    regressed += 1;
                }
                negative_transfer = group_passed[0] && !group_passed[2];
                if negative_transfer {
                    negative_transfers += 1;
                }
            }
            comparisons.push(CaseComparison {
                case_id: case.case_id.clone(),
                no_experience: group_passed[0],
                validated: group_passed[1],
                incorrect: group_passed[2],
                negative_transfer,
                incomparable: case_incomparable,
            });
        }

        ExperimentReport {
            results,
            comparisons,
            passed,
            errors,
            incomparable,
            total: test_cases.len(),
            improved,
            regressed,
            negative_transfers,
            warnings,
            config: self.config.clone(),
            repeats: self.repeats,
            environment_isolation: self.environment_isolation,
        }
    }
}

/// One named factory for branch/variant comparison.
#[derive(Clone)]
pub struct ExperimentVariant {
    /// Stable label shown in the report.
    pub label: String,
    /// Factory for this variant (for example, one checkpoint branch).
    pub factory: Arc<dyn ExperimentAgentFactory>,
}

impl std::fmt::Debug for ExperimentVariant {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExperimentVariant")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

/// One case under one variant.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantCaseResult {
    /// Case id.
    pub case_id: String,
    /// Variant label.
    pub label: String,
    /// Assertion result.
    pub passed: bool,
    /// Agent error, if any.
    pub error: Option<String>,
    /// Tool calls.
    pub tool_calls: usize,
    /// Tokens, when known.
    pub tokens: Option<u64>,
    /// Cost, when known.
    pub cost_usd: Option<f64>,
}

/// Comparison across arbitrary variants (including checkpoint branches).
#[derive(Debug, Clone, PartialEq)]
pub struct VariantReport {
    /// Variant labels, in input order.
    pub labels: Vec<String>,
    /// Results per case/variant.
    pub results: Vec<VariantCaseResult>,
    /// Passed count per variant.
    pub passed: Vec<usize>,
    /// Number of test cases.
    pub total: usize,
    /// Cases with at least one execution error; excluded from `changes`.
    pub incomparable: usize,
    /// Per-case differences from the first variant.
    pub changes: Vec<VariantCaseChange>,
}

/// One case's pass/fail change relative to the first variant.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantCaseChange {
    /// Case id.
    pub case_id: String,
    /// Variant label.
    pub label: String,
    /// `true` when the first variant failed and this one passed.
    pub improved: bool,
    /// `true` when the first variant passed and this one failed.
    pub regressed: bool,
    /// `true` when a variant failed to execute; the case is not comparable.
    pub incomparable: bool,
}

impl VariantReport {
    /// Cases with unknown cost are reported, not counted as zero.
    pub fn unknown_cost_results(&self) -> usize {
        self.results
            .iter()
            .filter(|result| result.cost_usd.is_none())
            .count()
    }
}

/// Runs `cases` under every named variant. Only `Test` cases execute.
pub async fn compare_variants(
    cases: &[ExperimentCase],
    variants: &[ExperimentVariant],
) -> VariantReport {
    let test_cases: Vec<&ExperimentCase> = cases
        .iter()
        .filter(|case| case.split == ExperimentSplit::Test)
        .collect();
    let mut results = Vec::new();
    let mut passed = vec![0usize; variants.len()];
    let mut changes = Vec::new();
    let mut incomparable = 0;
    for case in &test_cases {
        let mut case_passed = vec![false; variants.len()];
        let mut case_error = vec![false; variants.len()];
        for (index, variant) in variants.iter().enumerate() {
            let result = match variant.factory.create(
                // Variant factories are caller-defined; use the validated
                // label as an opaque condition.
                ExperimentGroup::ValidatedExperience,
                &case.case_id,
            ) {
                Ok(agent) => match agent.run(&case.input, &[]).await {
                    Ok(output) => VariantCaseResult {
                        case_id: case.case_id.clone(),
                        label: variant.label.clone(),
                        passed: (case.assertion)(&output.answer),
                        error: None,
                        tool_calls: output.tool_calls,
                        tokens: output.tokens,
                        cost_usd: output.cost_usd,
                    },
                    Err(error) => VariantCaseResult {
                        case_id: case.case_id.clone(),
                        label: variant.label.clone(),
                        passed: false,
                        error: Some(error),
                        tool_calls: 0,
                        tokens: None,
                        cost_usd: None,
                    },
                },
                Err(error) => VariantCaseResult {
                    case_id: case.case_id.clone(),
                    label: variant.label.clone(),
                    passed: false,
                    error: Some(error),
                    tool_calls: 0,
                    tokens: None,
                    cost_usd: None,
                },
            };
            if result.passed {
                passed[index] += 1;
            }
            if result.error.is_some() {
                case_error[index] = true;
            }
            case_passed[index] = result.passed;
            results.push(result);
        }
        let case_incomparable = case_error.iter().any(|failed| *failed);
        if case_incomparable {
            incomparable += 1;
        }
        if let Some(first) = case_passed.first().copied() {
            for (index, variant) in variants.iter().enumerate().skip(1) {
                changes.push(VariantCaseChange {
                    case_id: case.case_id.clone(),
                    label: variant.label.clone(),
                    improved: !case_incomparable && !first && case_passed[index],
                    regressed: !case_incomparable && first && !case_passed[index],
                    incomparable: case_incomparable,
                });
            }
        }
    }
    VariantReport {
        labels: variants
            .iter()
            .map(|variant| variant.label.clone())
            .collect(),
        results,
        passed,
        total: test_cases.len(),
        incomparable,
        changes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ScriptedAgent {
        experience: bool,
        incorrect: bool,
        tool_calls: usize,
    }

    #[async_trait]
    impl ExperimentAgent for ScriptedAgent {
        async fn run(
            &self,
            input: &str,
            experiences: &[ExperienceRecord],
        ) -> Result<ExperimentOutput, String> {
            let has_experience = !experiences.is_empty();
            let answer = if self.incorrect && has_experience {
                "wrong".to_string()
            } else if self.experience && has_experience {
                format!("{input}:fixed")
            } else if input == "harm" {
                // The no-experience condition happens to pass this case, so an
                // incorrect experience can demonstrate negative transfer.
                format!("{input}:fixed")
            } else {
                input.to_string()
            };
            Ok(ExperimentOutput {
                answer,
                tool_calls: self.tool_calls,
                tokens: Some(10),
                cost_usd: None,
                workspace: None,
            })
        }
    }

    struct Factory;

    impl ExperimentAgentFactory for Factory {
        fn create(
            &self,
            group: ExperimentGroup,
            _case_id: &str,
        ) -> Result<Arc<dyn ExperimentAgent>, String> {
            Ok(Arc::new(ScriptedAgent {
                experience: matches!(group, ExperimentGroup::ValidatedExperience),
                incorrect: matches!(group, ExperimentGroup::IncorrectExperience),
                tool_calls: 1,
            }))
        }
    }

    fn record(state: ExperienceState) -> ExperienceRecord {
        ExperienceRecord {
            schema_version: crate::EXPERIENCE_SCHEMA_VERSION,
            id: "exp-1".to_string(),
            version: 1,
            revision: 0,
            content: "pin 1.85".to_string(),
            scope: Default::default(),
            sources: Vec::new(),
            evidence: Vec::new(),
            state,
            created_at_ms: 0,
            reason: None,
        }
    }

    fn case(id: &str, input: &str, split: ExperimentSplit) -> ExperimentCase {
        ExperimentCase {
            case_id: id.to_string(),
            family: "msrv".to_string(),
            split,
            input: input.to_string(),
            assertion: Arc::new(|answer: &str| answer.ends_with(":fixed")),
        }
    }

    #[tokio::test]
    async fn report_separates_improvement_regression_and_negative_transfer() {
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![record(ExperienceState::Active)],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap();
        let cases = vec![
            case("improve", "task", ExperimentSplit::Test),
            case("harm", "harm", ExperimentSplit::Test),
            case("train-1", "train", ExperimentSplit::Train),
        ];
        let report = runner.run(&cases, &Factory).await;
        assert_eq!(report.total, 2);
        assert_eq!(report.passed, [1, 2, 0]);
        assert_eq!(report.improved, 1);
        assert_eq!(report.negative_transfers, 1);
        assert_eq!(report.caveats().len(), 2);
        let markdown = report.to_markdown();
        assert!(markdown.contains("| improve |"), "{markdown}");
        assert!(markdown.contains("Totals: none 1/2"), "{markdown}");
        assert!(markdown.contains("Caveats:"), "{markdown}");
    }

    #[tokio::test]
    async fn runner_records_validated_experience_usages() {
        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>);
        let cases = vec![
            case("c1", "task", ExperimentSplit::Test),
            case("c2", "harm", ExperimentSplit::Test),
        ];
        let _ = runner.run(&cases, &Factory).await;
        let usages = store.usages(&active.id, active.version).await.unwrap();
        assert_eq!(usages.len(), 2, "{usages:?}");
        assert!(usages.iter().all(|usage| usage.run_id.is_none()));
        assert!(usages
            .iter()
            .any(|usage| usage.case_id.as_deref() == Some("c1")));
        assert!(usages
            .iter()
            .any(|usage| usage.case_id.as_deref() == Some("c2")));
    }

    async fn stored_active(store: &lc_memory::MemoryExperienceStore) -> ExperienceRecord {
        let candidate = store
            .create_candidate(crate::ExperienceDraft {
                content: "pin 1.85".to_string(),
                scope: Default::default(),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let with_evidence = store
            .attach_evidence(
                &candidate.id,
                candidate.version,
                crate::EvidenceRef {
                    reference: "ci:msrv".to_string(),
                    note: None,
                },
                candidate.revision,
            )
            .await
            .unwrap();
        let validated = store
            .validate(&candidate.id, candidate.version, with_evidence.revision)
            .await
            .unwrap();
        store
            .activate(&candidate.id, candidate.version, validated.revision)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn revoked_experience_is_not_passed_to_agents() {
        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>);
        store
            .revoke(&active.id, active.version, "revoked", active.revision)
            .await
            .unwrap();
        let cases = vec![case("c1", "task", ExperimentSplit::Test)];
        let report = runner.run(&cases, &Factory).await;
        assert_eq!(report.errors[1], 1, "{report:?}");
        assert_eq!(report.incomparable, 1);
        assert!(
            report.results.iter().any(|result| result.group
                == ExperimentGroup::ValidatedExperience
                && result
                    .error
                    .as_deref()
                    .is_some_and(|error| error.contains("not active"))),
            "{:?}",
            report.results
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("not active")),
            "{:?}",
            report.warnings
        );
        assert!(
            store
                .usages(&active.id, active.version)
                .await
                .unwrap()
                .is_empty(),
            "a revoked experience must not be recorded as used"
        );
    }

    #[tokio::test]
    async fn revocation_during_one_case_stops_later_cases() {
        struct RevokingAgent {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        #[async_trait]
        impl ExperimentAgent for RevokingAgent {
            async fn run(
                &self,
                input: &str,
                _: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                self.store
                    .revoke(&self.id, self.version, "revoked mid-run", self.revision)
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(ExperimentOutput {
                    answer: format!("{input}:fixed"),
                    tool_calls: 0,
                    tokens: Some(1),
                    cost_usd: None,
                    workspace: None,
                })
            }
        }
        struct Factory {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        impl ExperimentAgentFactory for Factory {
            fn create(
                &self,
                group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                if group == ExperimentGroup::ValidatedExperience {
                    Ok(Arc::new(RevokingAgent {
                        store: Arc::clone(&self.store),
                        id: self.id.clone(),
                        version: self.version,
                        revision: self.revision,
                    }))
                } else {
                    Ok(Arc::new(ScriptedAgent {
                        experience: false,
                        incorrect: group == ExperimentGroup::IncorrectExperience,
                        tool_calls: 0,
                    }))
                }
            }
        }

        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>);
        let factory = Factory {
            store: Arc::clone(&store),
            id: active.id.clone(),
            version: active.version,
            revision: active.revision,
        };
        let cases = vec![
            case("c1", "task", ExperimentSplit::Test),
            case("c2", "task", ExperimentSplit::Test),
        ];
        let report = runner.run(&cases, &factory).await;
        let first = report
            .results
            .iter()
            .find(|result| {
                result.case_id == "c1" && result.group == ExperimentGroup::ValidatedExperience
            })
            .unwrap();
        let second = report
            .results
            .iter()
            .find(|result| {
                result.case_id == "c2" && result.group == ExperimentGroup::ValidatedExperience
            })
            .unwrap();
        assert!(first.error.is_none(), "{first:?}");
        assert!(
            second
                .error
                .as_deref()
                .is_some_and(|error| error.contains("not active")),
            "{second:?}"
        );
        assert_eq!(report.errors[1], 1);
        let usages = store.usages(&active.id, active.version).await.unwrap();
        assert_eq!(usages.len(), 1, "only the first case used the record");
    }

    #[tokio::test]
    async fn revocation_during_the_unexperienced_group_stops_the_validated_group() {
        struct RevokingAgent {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        #[async_trait]
        impl ExperimentAgent for RevokingAgent {
            async fn run(
                &self,
                input: &str,
                _: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                self.store
                    .revoke(
                        &self.id,
                        self.version,
                        "revoked before validated group",
                        self.revision,
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(ExperimentOutput {
                    answer: format!("{input}:fixed"),
                    tool_calls: 0,
                    tokens: Some(1),
                    cost_usd: None,
                    workspace: None,
                })
            }
        }
        struct Factory {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        impl ExperimentAgentFactory for Factory {
            fn create(
                &self,
                group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                match group {
                    ExperimentGroup::NoExperience => Ok(Arc::new(RevokingAgent {
                        store: Arc::clone(&self.store),
                        id: self.id.clone(),
                        version: self.version,
                        revision: self.revision,
                    })),
                    _ => Ok(Arc::new(ScriptedAgent {
                        experience: group == ExperimentGroup::ValidatedExperience,
                        incorrect: group == ExperimentGroup::IncorrectExperience,
                        tool_calls: 0,
                    })),
                }
            }
        }

        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>);
        let factory = Factory {
            store: Arc::clone(&store),
            id: active.id.clone(),
            version: active.version,
            revision: active.revision,
        };
        let cases = vec![case("c1", "task", ExperimentSplit::Test)];
        let report = runner.run(&cases, &factory).await;
        let validated = report
            .results
            .iter()
            .find(|result| result.group == ExperimentGroup::ValidatedExperience)
            .unwrap();
        assert!(
            validated
                .error
                .as_deref()
                .is_some_and(|error| error.contains("not active")),
            "{validated:?}"
        );
        assert_eq!(report.errors[1], 1);
        assert!(
            store
                .usages(&active.id, active.version)
                .await
                .unwrap()
                .is_empty(),
            "the validated group never reached the agent"
        );
    }

    #[test]
    fn environment_isolation_defaults_to_caller_and_can_be_declared() {
        let runner = ExperimentRunner::new(ExperimentPlan::default()).unwrap();
        assert_eq!(
            runner.environment_isolation,
            EnvironmentIsolation::CallerManaged
        );
        let runner = runner.with_environment_isolation(EnvironmentIsolation::FrameworkManaged);
        assert_eq!(
            runner.environment_isolation,
            EnvironmentIsolation::FrameworkManaged
        );
    }

    #[tokio::test]
    async fn revocation_between_repetitions_stops_the_next_repeat() {
        struct RevokeOnRun {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        #[async_trait]
        impl ExperimentAgent for RevokeOnRun {
            async fn run(
                &self,
                _: &str,
                _: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                self.store
                    .revoke(
                        &self.id,
                        self.version,
                        "revoked between repeats",
                        self.revision,
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(ExperimentOutput {
                    answer: "fixed".to_string(),
                    tool_calls: 0,
                    tokens: Some(1),
                    cost_usd: None,
                    workspace: None,
                })
            }
        }
        struct Factory {
            store: Arc<lc_memory::MemoryExperienceStore>,
            id: String,
            version: u64,
            revision: u64,
        }
        impl ExperimentAgentFactory for Factory {
            fn create(
                &self,
                group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                match group {
                    ExperimentGroup::ValidatedExperience => Ok(Arc::new(RevokeOnRun {
                        store: Arc::clone(&self.store),
                        id: self.id.clone(),
                        version: self.version,
                        revision: self.revision,
                    })),
                    _ => Ok(Arc::new(ScriptedAgent {
                        experience: false,
                        incorrect: group == ExperimentGroup::IncorrectExperience,
                        tool_calls: 0,
                    })),
                }
            }
        }

        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>)
        .with_repeats(2);
        let report = runner
            .run(
                &[case("c1", "task", ExperimentSplit::Test)],
                &Factory {
                    store: Arc::clone(&store),
                    id: active.id.clone(),
                    version: active.version,
                    revision: active.revision,
                },
            )
            .await;
        let validated = report
            .results
            .iter()
            .find(|result| result.group == ExperimentGroup::ValidatedExperience)
            .unwrap();
        assert!(
            validated
                .error
                .as_deref()
                .is_some_and(|error| error.contains("not active")),
            "the second repeat must re-check and refuse the revoked experience: {validated:?}"
        );
        assert_eq!(report.errors[1], 1);
    }

    #[tokio::test]
    async fn usage_is_recorded_only_after_the_agent_is_created() {
        struct FailingValidated;
        impl ExperimentAgentFactory for FailingValidated {
            fn create(
                &self,
                group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                if group == ExperimentGroup::ValidatedExperience {
                    Err("factory down".to_string())
                } else {
                    Ok(Arc::new(ScriptedAgent {
                        experience: false,
                        incorrect: group == ExperimentGroup::IncorrectExperience,
                        tool_calls: 0,
                    }))
                }
            }
        }

        let store = Arc::new(lc_memory::MemoryExperienceStore::new());
        let active = stored_active(&store).await;
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![active.clone()],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap()
        .with_usage_store(Arc::clone(&store) as Arc<dyn ExperienceStore>);
        let cases = vec![case("c1", "task", ExperimentSplit::Test)];
        let report = runner.run(&cases, &FailingValidated).await;
        assert_eq!(report.errors[1], 1);
        assert!(
            store
                .usages(&active.id, active.version)
                .await
                .unwrap()
                .is_empty(),
            "usage must not be recorded when the agent was never created"
        );
    }

    #[tokio::test]
    async fn business_verifier_and_text_assertion_both_gate_the_result() {
        struct Agent {
            workspace: std::path::PathBuf,
        }
        #[async_trait]
        impl ExperimentAgent for Agent {
            async fn run(
                &self,
                _: &str,
                _: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                Ok(ExperimentOutput {
                    answer: "ok".to_string(),
                    tool_calls: 0,
                    tokens: Some(1),
                    cost_usd: None,
                    workspace: Some(self.workspace.clone()),
                })
            }
        }
        struct Factory {
            workspace: std::path::PathBuf,
        }
        impl ExperimentAgentFactory for Factory {
            fn create(
                &self,
                _: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                Ok(Arc::new(Agent {
                    workspace: self.workspace.clone(),
                }))
            }
        }
        struct MarkerVerifier;
        impl ExperimentVerifier for MarkerVerifier {
            fn verify(&self, output: &ExperimentOutput) -> Result<bool, String> {
                let workspace = output
                    .workspace
                    .as_deref()
                    .ok_or_else(|| "agent did not report a workspace".to_string())?;
                Ok(workspace.join("marker.txt").is_file())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let runner = ExperimentRunner::new(ExperimentPlan::default())
            .unwrap()
            .with_verifier("c1", Arc::new(MarkerVerifier))
            .with_config(BTreeMap::from([(
                "model".to_string(),
                "scripted".to_string(),
            )]))
            .with_repeats(2);
        let cases = vec![ExperimentCase {
            case_id: "c1".to_string(),
            family: "business".to_string(),
            split: ExperimentSplit::Test,
            input: "task".to_string(),
            assertion: Arc::new(|answer: &str| answer == "ok"),
        }];
        let report = runner
            .run(
                &cases,
                &Factory {
                    workspace: dir.path().to_path_buf(),
                },
            )
            .await;
        assert_eq!(report.config["model"], "scripted");
        assert_eq!(report.repeats, 2);
        let validated = report
            .results
            .iter()
            .find(|result| result.group == ExperimentGroup::ValidatedExperience)
            .unwrap();
        assert!(!validated.passed, "the workspace marker is absent");
        assert_eq!(validated.tokens, Some(2), "repeats sum tokens");
        assert_eq!(validated.tool_calls, 0);

        std::fs::write(dir.path().join("marker.txt"), "ok").unwrap();
        let report = runner
            .run(
                &cases,
                &Factory {
                    workspace: dir.path().to_path_buf(),
                },
            )
            .await;
        assert!(report
            .results
            .iter()
            .all(|result| result.passed && result.error.is_none()));
    }

    #[tokio::test]
    async fn repeats_require_every_run_to_pass() {
        struct Alternating {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        #[async_trait]
        impl ExperimentAgent for Alternating {
            async fn run(
                &self,
                _: &str,
                _: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(ExperimentOutput {
                    answer: if call == 0 { "ok" } else { "no" }.to_string(),
                    tool_calls: 1,
                    tokens: Some(10),
                    cost_usd: Some(0.001),
                    workspace: None,
                })
            }
        }
        struct Factory {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl ExperimentAgentFactory for Factory {
            fn create(
                &self,
                _: ExperimentGroup,
                _: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                Ok(Arc::new(Alternating {
                    calls: Arc::clone(&self.calls),
                }))
            }
        }
        let runner = ExperimentRunner::new(ExperimentPlan::default())
            .unwrap()
            .with_repeats(2);
        let cases = vec![ExperimentCase {
            case_id: "c1".to_string(),
            family: "repeat".to_string(),
            split: ExperimentSplit::Test,
            input: "task".to_string(),
            assertion: Arc::new(|answer: &str| answer == "ok"),
        }];
        let report = runner
            .run(
                &cases,
                &Factory {
                    calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                },
            )
            .await;
        let result = &report.results[0];
        assert!(!result.passed);
        assert_eq!(result.tool_calls, 2);
        assert_eq!(result.tokens, Some(20));
        assert_eq!(result.cost_usd, Some(0.002));
    }

    #[tokio::test]
    async fn variant_comparison_reports_regression() {
        struct Fixed;
        #[async_trait]
        impl ExperimentAgent for Fixed {
            async fn run(
                &self,
                input: &str,
                _experiences: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                Ok(ExperimentOutput {
                    answer: format!("{input}:fixed"),
                    tool_calls: 0,
                    tokens: None,
                    cost_usd: None,
                    workspace: None,
                })
            }
        }
        struct FixedFactory;
        impl ExperimentAgentFactory for FixedFactory {
            fn create(
                &self,
                _group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                Ok(Arc::new(Fixed))
            }
        }

        let cases = vec![case("c1", "task", ExperimentSplit::Test)];
        let report = compare_variants(
            &cases,
            &[
                ExperimentVariant {
                    label: "baseline".to_string(),
                    factory: Arc::new(Factory),
                },
                ExperimentVariant {
                    label: "fixed".to_string(),
                    factory: Arc::new(FixedFactory),
                },
            ],
        )
        .await;
        assert_eq!(report.passed, [0, 1]);
        assert_eq!(report.changes.len(), 1);
        assert!(report.changes[0].improved);
        assert!(!report.changes[0].regressed);
    }

    #[tokio::test]
    async fn non_active_validated_fixture_is_rejected() {
        let error = ExperimentRunner::new(ExperimentPlan {
            validated: vec![record(ExperienceState::Candidate)],
            incorrect: Vec::new(),
        })
        .unwrap_err();
        assert!(error.contains("not active"));
    }

    #[tokio::test]
    async fn execution_errors_are_incomparable_not_regressions() {
        struct FailingAgent;
        #[async_trait]
        impl ExperimentAgent for FailingAgent {
            async fn run(
                &self,
                _input: &str,
                _experiences: &[ExperienceRecord],
            ) -> Result<ExperimentOutput, String> {
                Err("backend timeout".to_string())
            }
        }

        struct MixedFactory;
        impl ExperimentAgentFactory for MixedFactory {
            fn create(
                &self,
                group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                match group {
                    ExperimentGroup::ValidatedExperience => Ok(Arc::new(FailingAgent)),
                    ExperimentGroup::IncorrectExperience => Ok(Arc::new(ScriptedAgent {
                        experience: false,
                        incorrect: true,
                        tool_calls: 0,
                    })),
                    ExperimentGroup::NoExperience => Ok(Arc::new(ScriptedAgent {
                        experience: false,
                        incorrect: false,
                        tool_calls: 0,
                    })),
                }
            }
        }

        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![record(ExperienceState::Active)],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap();
        // The baseline passes this case; the validated group errors instead of
        // failing its assertion.
        let cases = vec![case("harm", "harm", ExperimentSplit::Test)];
        let report = runner.run(&cases, &MixedFactory).await;

        assert_eq!(report.passed, [1, 0, 0]);
        assert_eq!(report.errors, [0, 1, 0]);
        assert_eq!(report.incomparable, 1);
        assert_eq!(
            report.regressed, 0,
            "an execution error is not a regression"
        );
        assert_eq!(report.improved, 0);
        assert_eq!(report.negative_transfers, 0);
        assert!(report.comparisons[0].incomparable);
        assert!(report
            .caveats()
            .iter()
            .any(|caveat| caveat.contains("execution errors")));
    }

    #[tokio::test]
    async fn only_test_cases_create_agents() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingFactory {
            creates: Arc<AtomicUsize>,
        }

        impl ExperimentAgentFactory for CountingFactory {
            fn create(
                &self,
                _group: ExperimentGroup,
                _case_id: &str,
            ) -> Result<Arc<dyn ExperimentAgent>, String> {
                self.creates.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(ScriptedAgent {
                    experience: false,
                    incorrect: false,
                    tool_calls: 0,
                }))
            }
        }

        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![record(ExperienceState::Active)],
            incorrect: vec![record(ExperienceState::Active)],
        })
        .unwrap();
        let creates = Arc::new(AtomicUsize::new(0));
        let cases = vec![
            case("test-1", "a", ExperimentSplit::Test),
            case("test-2", "b", ExperimentSplit::Test),
            case("train-1", "c", ExperimentSplit::Train),
            case("validation-1", "d", ExperimentSplit::Validation),
        ];
        let report = runner
            .run(
                &cases,
                &CountingFactory {
                    creates: Arc::clone(&creates),
                },
            )
            .await;

        assert_eq!(report.total, 2);
        assert_eq!(report.results.len(), 6);
        assert_eq!(
            creates.load(Ordering::SeqCst),
            6,
            "train/validation cases must not create agents"
        );
    }
}
