//! Offline controlled-experience experiments (0.36.0, opt-in).
//!
//! The runner compares the same test cases under three conditions: no
//! experience, validated/active experience, and explicitly supplied incorrect
//! experience. It does not call a model or a tool itself: the caller provides a
//! factory, normally backed by scripted agents and simulated tools.
//!
//! The report is descriptive. A small offline run is not evidence that a real
//! model gains the same benefit.

use std::sync::Arc;

use async_trait::async_trait;
use lc_memory::{ExperienceRecord, ExperienceState};

/// One comparison condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct CaseResult {
    /// Case id.
    pub case_id: String,
    /// Condition.
    pub group: ExperimentGroup,
    /// Whether the assertion passed.
    pub passed: bool,
    /// Agent failure, when it returned an error.
    pub error: Option<String>,
    /// Tool calls reported by the agent.
    pub tool_calls: usize,
    /// Tokens, when known.
    pub tokens: Option<u64>,
    /// Cost, when known.
    pub cost_usd: Option<f64>,
}

/// Per-case comparison across the three conditions.
#[derive(Debug, Clone, PartialEq)]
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

/// Aggregate report.
#[derive(Debug, Clone, PartialEq)]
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
}

impl ExperimentReport {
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

/// Runs a plan over `cases` using `factory`.
#[derive(Debug, Clone, Default)]
pub struct ExperimentRunner {
    plan: ExperimentPlan,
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
        Ok(Self { plan })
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
                let experiences = match group {
                    ExperimentGroup::NoExperience => &[][..],
                    ExperimentGroup::ValidatedExperience => &self.plan.validated[..],
                    ExperimentGroup::IncorrectExperience => &self.plan.incorrect[..],
                };
                let result = match factory.create(group, &case.case_id) {
                    Ok(agent) => match agent.run(&case.input, experiences).await {
                        Ok(output) => CaseResult {
                            case_id: case.case_id.clone(),
                            group,
                            passed: (case.assertion)(&output.answer),
                            error: None,
                            tool_calls: output.tool_calls,
                            tokens: output.tokens,
                            cost_usd: output.cost_usd,
                        },
                        Err(error) => CaseResult {
                            case_id: case.case_id.clone(),
                            group,
                            passed: false,
                            error: Some(error),
                            tool_calls: 0,
                            tokens: None,
                            cost_usd: None,
                        },
                    },
                    Err(error) => CaseResult {
                        case_id: case.case_id.clone(),
                        group,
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
