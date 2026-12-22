//! Failure-task comparison from a checkpoint snapshot (0.36.0, opt-in).
//!
//! Compares variants that start from the same frozen regression case and
//! snapshot. Only a caller-declared configuration difference can be presented
//! as a single-factor change; missing snapshots make the report explicitly
//! incomparable.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use crate::{
    EnvironmentSnapshot, LocalWorkspaceAdapter, RegressionAgentFactory, RegressionCase,
    RegressionOutcome, RegressionRunner, RegressionVerifier,
};

/// One policy/model variant to run from the same starting case.
pub struct FailureVariant {
    /// Human-readable label.
    pub label: String,
    /// Fresh agent factory for this variant.
    pub factory: Arc<dyn RegressionAgentFactory>,
    /// Caller-declared configuration (model, policy, limits, ...).
    pub config: BTreeMap<String, String>,
    /// Whether the caller verified that `config` fully describes what the
    /// factory actually uses (model, tools, policy). Leave `false` when the
    /// factory has behavior that is not represented here.
    pub config_verified: bool,
}

/// How many factors a variant actually changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorStatus {
    /// No verified configuration key differs from the baseline.
    None,
    /// Exactly one verified configuration key differs from the baseline.
    Single,
    /// More than one configuration key differs.
    Multiple,
    /// The configuration is empty, incomplete, or not verifiable on either
    /// side.
    Unknown,
}

/// Relationship to the baseline variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VariantRelation {
    /// The first variant.
    Baseline,
    /// Baseline failed and this variant passed.
    Rescued,
    /// Baseline passed and this variant failed.
    Degraded,
    /// Both failed; the failure was not reproduced as a pass.
    NotReproduced,
    /// Both passed.
    StillPassing,
    /// At least one side could not execute.
    Incomparable,
}

/// One variant's result.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FailureVariantReport {
    /// Label.
    pub label: String,
    /// Regression outcome.
    pub outcome: RegressionOutcome,
    /// Run duration.
    pub elapsed_ms: u64,
    /// Config keys whose value differs from the baseline.
    pub changed_keys: Vec<String>,
    /// Whether the change can be claimed as a single verified factor.
    pub factor: FactorStatus,
    /// Relation to the baseline.
    pub relation: VariantRelation,
}

/// Comparison report.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FailureComparisonReport {
    /// Source run.
    pub source_run_id: String,
    /// Snapshot used by every variant, when configured.
    pub snapshot_id: Option<String>,
    /// `false` when the case lacks a snapshot, a variant cannot execute, or
    /// the variants did not start from the same snapshot.
    pub comparable: bool,
    /// `true` when the baseline passed, so the original failure was not
    /// reproduced and a "rescue" cannot be attributed to the change.
    pub baseline_passed: bool,
    /// Reasons for limited comparability or other caveats.
    pub notes: Vec<String>,
    /// Variant reports in input order; the first is the baseline.
    pub variants: Vec<FailureVariantReport>,
}

/// Failure-comparison errors.
#[derive(Debug, thiserror::Error)]
pub enum FailureComparisonError {
    /// No variants.
    #[error("failure comparison needs at least one variant")]
    NoVariants,
    /// The case has no business assertions, so "passed" would be meaningless.
    #[error("failure comparison requires at least one business assertion")]
    MissingAssertions,
    /// The source checkpoint/snapshot does not match the case.
    #[error("failure comparison cannot start: {0}")]
    Incomparable(String),
}

/// A source checkpoint plus the snapshot to restore into each branch.
pub struct FailureCheckpoint {
    /// Checkpoint store that holds `thread_id`.
    pub checkpointer: Arc<dyn lc_agents::executor::RunCheckpointer>,
    /// Thread of the failed run.
    pub thread_id: String,
    /// Snapshot captured at that checkpoint.
    pub snapshot: EnvironmentSnapshot,
}

/// A variant that continues from [`FailureCheckpoint`] instead of rerunning
/// the case from scratch.
pub struct FailureResumeVariant {
    /// Human-readable label.
    pub label: String,
    /// Executor built with the variant's model/tools/policy.
    pub executor: Arc<lc_agents::executor::AgentExecutor>,
    /// Unique id for the branch run.
    pub branch_run_id: String,
    /// Caller-declared configuration.
    pub config: BTreeMap<String, String>,
    /// Whether `config` fully describes the executor.
    pub config_verified: bool,
}

fn changed_keys(
    baseline: &BTreeMap<String, String>,
    variant: &BTreeMap<String, String>,
) -> Vec<String> {
    variant
        .iter()
        .filter(|(key, value)| baseline.get(*key) != Some(*value))
        .map(|(key, _)| key.clone())
        .chain(
            baseline
                .keys()
                .filter(|key| !variant.contains_key(*key))
                .cloned(),
        )
        .collect()
}

fn factor_status(
    changed: &[String],
    config: &BTreeMap<String, String>,
    verified: bool,
    baseline_verified: bool,
) -> FactorStatus {
    if !verified || !baseline_verified || config.is_empty() {
        FactorStatus::Unknown
    } else if changed.is_empty() {
        FactorStatus::None
    } else if changed.len() == 1 {
        FactorStatus::Single
    } else {
        FactorStatus::Multiple
    }
}

fn relation_for(
    index: usize,
    baseline_outcome: &mut Option<RegressionOutcome>,
    outcome: &RegressionOutcome,
) -> VariantRelation {
    if index == 0 {
        *baseline_outcome = Some(outcome.clone());
        VariantRelation::Baseline
    } else {
        match baseline_outcome.as_ref() {
            Some(baseline) => classify(baseline, outcome),
            None => VariantRelation::Incomparable,
        }
    }
}

fn finalize_report(
    case: &RegressionCase,
    ready: bool,
    mut notes: Vec<String>,
    reports: Vec<FailureVariantReport>,
) -> FailureComparisonReport {
    // A variant that turns out not to execute makes the whole comparison
    // incomparable, even when the case looked ready before the run.
    let all_executable = reports
        .iter()
        .all(|report| !matches!(report.outcome, RegressionOutcome::NotExecutable { .. }));
    let comparable = ready && all_executable;
    if ready && !all_executable {
        notes
            .push("at least one variant could not execute; results are not comparable".to_string());
    }
    let baseline_passed = reports
        .first()
        .is_some_and(|report| matches!(report.outcome, RegressionOutcome::Passed { .. }));
    if baseline_passed {
        notes.push(
            "baseline passed: the original failure was not reproduced, so no rescue can be \
             attributed to the change"
                .to_string(),
        );
    }
    if reports
        .iter()
        .any(|report| report.factor == FactorStatus::Unknown)
    {
        notes.push(
            "at least one variant's configuration is incomplete or was not verified; \
             single-factor claims are unknown"
                .to_string(),
        );
    }
    FailureComparisonReport {
        source_run_id: case.source_run_id.clone(),
        snapshot_id: case.snapshot.as_ref().map(|snapshot| snapshot.id.clone()),
        comparable,
        baseline_passed,
        notes,
        variants: reports,
    }
}

/// Runs every variant from the same case/snapshot and classifies the result.
pub async fn compare_failure_variants(
    case: &RegressionCase,
    adapter: &LocalWorkspaceAdapter,
    workspace_root: &Path,
    variants: &[FailureVariant],
    verifier: &dyn RegressionVerifier,
) -> Result<FailureComparisonReport, FailureComparisonError> {
    let Some(baseline) = variants.first() else {
        return Err(FailureComparisonError::NoVariants);
    };
    let readiness = case.readiness();
    let mut notes = Vec::new();
    if !readiness.ready {
        notes.push(format!(
            "case is not executable: {}",
            readiness.missing.join(", ")
        ));
    }
    let mut reports = Vec::new();
    let mut baseline_outcome: Option<RegressionOutcome> = None;
    for (index, variant) in variants.iter().enumerate() {
        let run = RegressionRunner::run_report(
            case,
            variant.factory.as_ref(),
            adapter,
            workspace_root,
            verifier,
        )
        .await;
        let changed = changed_keys(&baseline.config, &variant.config);
        let relation = relation_for(index, &mut baseline_outcome, &run.outcome);
        reports.push(FailureVariantReport {
            label: variant.label.clone(),
            outcome: run.outcome,
            elapsed_ms: run.elapsed_ms,
            factor: factor_status(
                &changed,
                &variant.config,
                variant.config_verified,
                baseline.config_verified && !baseline.config.is_empty(),
            ),
            changed_keys: changed,
            relation,
        });
    }
    Ok(finalize_report(case, readiness.ready, notes, reports))
}

/// Continues every variant from the **same source checkpoint** and classifies
/// the results. Unlike [`compare_failure_variants`], this resumes the saved
/// steps, planning state and tool state instead of rerunning the case.
pub async fn compare_failure_variants_from_checkpoint(
    case: &RegressionCase,
    adapter: &LocalWorkspaceAdapter,
    workspace_root: &Path,
    checkpoint: &FailureCheckpoint,
    variants: &[FailureResumeVariant],
    verifier: &dyn RegressionVerifier,
) -> Result<FailureComparisonReport, FailureComparisonError> {
    let Some(baseline) = variants.first() else {
        return Err(FailureComparisonError::NoVariants);
    };
    if case.assertions.is_empty() {
        return Err(FailureComparisonError::MissingAssertions);
    }
    let readiness = case.readiness();
    if !readiness.ready {
        return Err(FailureComparisonError::Incomparable(format!(
            "case is not executable: {}",
            readiness.missing.join(", ")
        )));
    }
    let snapshot_matches = case.snapshot.as_ref().is_some_and(|snapshot| {
        snapshot.id == checkpoint.snapshot.id && checkpoint.snapshot.run_id == case.source_run_id
    });
    if !snapshot_matches {
        return Err(FailureComparisonError::Incomparable(
            "checkpoint snapshot does not match the case snapshot/source run".to_string(),
        ));
    }
    let mut notes = Vec::new();
    let branch_root = workspace_root.join("failure-branches");
    if let Err(error) = std::fs::create_dir_all(&branch_root) {
        notes.push(format!("create failure branch root: {error}"));
    }

    let mut reports = Vec::new();
    let mut baseline_outcome: Option<RegressionOutcome> = None;
    for (index, variant) in variants.iter().enumerate() {
        let started = std::time::Instant::now();
        let destination = branch_root.join(format!(
            "branch-{}-{}",
            encode_component(&variant.branch_run_id),
            unique_suffix()
        ));
        // Unique per attempt: a failed branch may have left a checkpoint under
        // an earlier thread, and reusing the id must not collide with it.
        let target_thread = format!(
            "{}#failure-compare-{}",
            variant.branch_run_id,
            unique_suffix()
        );
        let new_run_id = format!("{}-{}", variant.branch_run_id, unique_suffix());
        let outcome = match crate::branch_from_checkpoint(
            variant.executor.as_ref(),
            Arc::clone(&checkpoint.checkpointer),
            &checkpoint.thread_id,
            &target_thread,
            &new_run_id,
            adapter,
            &checkpoint.snapshot,
            &destination,
        )
        .await
        {
            Ok(prepared) => match prepared.invoke(case.input.clone()).await {
                Ok(output) => {
                    crate::regression::evaluate_output(case, &output, &destination, verifier)
                }
                // Model, network, provider or configuration failures are not
                // business assertion failures. Keeping them separate prevents
                // "baseline errored, variant ran => rescued".
                Err(error) => RegressionOutcome::NotExecutable {
                    reasons: vec![format!("branched agent failed: {error}")],
                },
            },
            Err(error) => RegressionOutcome::NotExecutable {
                reasons: vec![format!("could not prepare the checkpoint branch: {error}")],
            },
        };
        if let Err(error) = std::fs::remove_dir_all(&destination) {
            log::warn!(
                target: "lc::failure_compare",
                "failed to clean branch workspace {}: {error}",
                destination.display()
            );
        }
        let changed = changed_keys(&baseline.config, &variant.config);
        let relation = relation_for(index, &mut baseline_outcome, &outcome);
        reports.push(FailureVariantReport {
            label: variant.label.clone(),
            outcome,
            elapsed_ms: started.elapsed().as_millis() as u64,
            factor: factor_status(
                &changed,
                &variant.config,
                variant.config_verified,
                baseline.config_verified && !baseline.config.is_empty(),
            ),
            changed_keys: changed,
            relation,
        });
    }
    Ok(finalize_report(case, snapshot_matches, notes, reports))
}

fn encode_component(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn unique_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default();
    format!("{millis}-{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

fn classify(baseline: &RegressionOutcome, variant: &RegressionOutcome) -> VariantRelation {
    if matches!(baseline, RegressionOutcome::NotExecutable { .. })
        || matches!(variant, RegressionOutcome::NotExecutable { .. })
    {
        return VariantRelation::Incomparable;
    }
    match (baseline, variant) {
        (RegressionOutcome::Failed { .. }, RegressionOutcome::Passed { .. }) => {
            VariantRelation::Rescued
        }
        (RegressionOutcome::Passed { .. }, RegressionOutcome::Failed { .. }) => {
            VariantRelation::Degraded
        }
        (RegressionOutcome::Failed { .. }, RegressionOutcome::Failed { .. }) => {
            VariantRelation::NotReproduced
        }
        (RegressionOutcome::Passed { .. }, RegressionOutcome::Passed { .. }) => {
            VariantRelation::StillPassing
        }
        _ => VariantRelation::Incomparable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EnvironmentSnapshotRef, RegressionAgent, RegressionAgentFactory};
    use async_trait::async_trait;
    use lc_agents::executor::{AgentExecutor, FileRunCheckpointer, RunControl};
    use lc_agents::{AgentAction, AgentFinish, AgentOutput, ToolInput};
    use lc_core::tools::{BaseTool, ToolError};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct TwoActionAgent;
    #[async_trait]
    impl lc_agents::BaseAgent for TwoActionAgent {
        async fn plan(
            &self,
            steps: &[lc_agents::AgentStep],
            _: &HashMap<String, String>,
            _: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<AgentOutput, lc_agents::AgentError> {
            if steps.len() < 2 {
                Ok(AgentOutput::Action(AgentAction {
                    tool: "count".to_string(),
                    tool_input: ToolInput::String {
                        value: String::new(),
                    },
                    log: String::new(),
                    tool_call_id: Some(format!("count-{}", steps.len())),
                    server_executed: false,
                }))
            } else {
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
    }

    struct FirstBlockingCountTool {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        runs: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl BaseTool for FirstBlockingCountTool {
        fn name(&self) -> &str {
            "count"
        }
        fn description(&self) -> &str {
            "counts"
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        async fn run(&self, _: String) -> Result<String, ToolError> {
            let run = self.runs.fetch_add(1, Ordering::SeqCst);
            if run == 0 {
                self.started.notify_one();
                self.release.notified().await;
            }
            Ok("tick".to_string())
        }
    }

    struct PlainCountTool {
        runs: Arc<AtomicUsize>,
    }
    #[async_trait]
    impl BaseTool for PlainCountTool {
        fn name(&self) -> &str {
            "count"
        }
        fn description(&self) -> &str {
            "counts"
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        fn branch_instance(
            &self,
            _workspace: &std::path::Path,
        ) -> Result<Arc<dyn BaseTool>, ToolError> {
            Ok(Arc::new(Self {
                runs: Arc::clone(&self.runs),
            }))
        }
        async fn run(&self, _: String) -> Result<String, ToolError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            Ok("tick".to_string())
        }
    }

    #[tokio::test]
    async fn checkpoint_comparison_refuses_a_case_without_assertions_or_matching_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let managed = dir.path().join("managed");
        let work = managed.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let snapshot = adapter.capture("run-1", 0, "p", &work).unwrap();
        let checkpointer: Arc<dyn lc_agents::executor::RunCheckpointer> =
            Arc::new(lc_agents::executor::MemoryRunCheckpointer::new());
        let variant = || FailureResumeVariant {
            label: "baseline".to_string(),
            executor: Arc::new(AgentExecutor::new(Arc::new(TwoActionAgent), vec![])),
            branch_run_id: "branch".to_string(),
            config: BTreeMap::from([("model".to_string(), "a".to_string())]),
            config_verified: true,
        };

        let mut no_assertions = case(Some(&snapshot.id));
        no_assertions.source_run_id = snapshot.run_id.clone();
        no_assertions.assertions.clear();
        let error = compare_failure_variants_from_checkpoint(
            &no_assertions,
            &adapter,
            dir.path(),
            &FailureCheckpoint {
                checkpointer: Arc::clone(&checkpointer),
                thread_id: "failed".to_string(),
                snapshot: snapshot.clone(),
            },
            &[variant()],
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, FailureComparisonError::MissingAssertions));

        let mut wrong_snapshot = case(Some("different-snapshot"));
        wrong_snapshot.source_run_id = snapshot.run_id.clone();
        let error = compare_failure_variants_from_checkpoint(
            &wrong_snapshot,
            &adapter,
            dir.path(),
            &FailureCheckpoint {
                checkpointer,
                thread_id: "failed".to_string(),
                snapshot,
            },
            &[variant()],
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, FailureComparisonError::Incomparable(_)));
    }

    #[tokio::test]
    async fn checkpoint_comparison_resumes_the_saved_step_instead_of_rerunning() {
        let dir = tempfile::tempdir().unwrap();
        let managed = dir.path().join("managed");
        let workspace = managed.join("work");
        std::fs::create_dir_all(&workspace).unwrap();
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let checkpoint_dir = dir.path().join("checkpoints");
        let checkpointer: Arc<dyn lc_agents::executor::RunCheckpointer> =
            Arc::new(FileRunCheckpointer::new(&checkpoint_dir).unwrap());
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let source_runs = Arc::new(AtomicUsize::new(0));
        let control = RunControl::new();
        let source = Arc::new(
            AgentExecutor::new(
                Arc::new(TwoActionAgent),
                vec![Arc::new(FirstBlockingCountTool {
                    started: Arc::clone(&started),
                    release: Arc::clone(&release),
                    runs: Arc::clone(&source_runs),
                })],
            )
            .with_run_checkpointer(Arc::clone(&checkpointer), "failed")
            .with_workspace_directory(&workspace)
            .unwrap()
            .with_run_control(control.clone()),
        );
        let run = tokio::spawn({
            let source = Arc::clone(&source);
            async move { source.invoke("task".to_string()).await }
        });
        started.notified().await;
        control.request_pause();
        release.notify_one();
        assert!(run.await.unwrap().unwrap_err().is_paused());
        assert_eq!(source_runs.load(Ordering::SeqCst), 1);
        let snapshot = source
            .capture_environment_snapshot(&adapter, 1, "p", &workspace)
            .await
            .unwrap();

        let mut case = case(Some(&snapshot.id));
        case.source_run_id = snapshot.run_id.clone();
        case.assertions = vec![crate::RegressionAssertion::Contains {
            text: "done".to_string(),
        }];
        let branch_runs = Arc::new(AtomicUsize::new(0));
        let variants = vec![
            FailureResumeVariant {
                label: "baseline".to_string(),
                executor: Arc::new(AgentExecutor::new(
                    Arc::new(TwoActionAgent),
                    vec![Arc::new(PlainCountTool {
                        runs: Arc::clone(&branch_runs),
                    })],
                )),
                branch_run_id: "branch-a".to_string(),
                config: BTreeMap::from([("model".to_string(), "a".to_string())]),
                config_verified: true,
            },
            FailureResumeVariant {
                label: "candidate".to_string(),
                executor: Arc::new(AgentExecutor::new(
                    Arc::new(TwoActionAgent),
                    vec![Arc::new(PlainCountTool {
                        runs: Arc::clone(&branch_runs),
                    })],
                )),
                branch_run_id: "branch-b".to_string(),
                config: BTreeMap::from([("model".to_string(), "b".to_string())]),
                config_verified: true,
            },
        ];
        let report = compare_failure_variants_from_checkpoint(
            &case,
            &adapter,
            dir.path(),
            &FailureCheckpoint {
                checkpointer,
                thread_id: "failed".to_string(),
                snapshot,
            },
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert!(
            report.comparable,
            "{:?} {:?}",
            report.notes, report.variants
        );
        assert!(
            matches!(report.variants[0].outcome, RegressionOutcome::Passed { .. }),
            "{:?}",
            report.variants
        );
        assert_eq!(
            branch_runs.load(Ordering::SeqCst),
            2,
            "each branch must execute only the second saved step, not replay the first"
        );
        assert_eq!(report.variants[1].relation, VariantRelation::StillPassing);
    }

    struct FixedAgent {
        answer: &'static str,
    }
    #[async_trait]
    impl RegressionAgent for FixedAgent {
        async fn run(&self, _: &str, _: &Path) -> Result<String, String> {
            Ok(self.answer.to_string())
        }
    }
    struct FixedFactory {
        answer: &'static str,
    }
    impl RegressionAgentFactory for FixedFactory {
        fn create(&self, _: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(FixedAgent {
                answer: self.answer,
            }))
        }
    }

    fn case(snapshot_id: Option<&str>) -> RegressionCase {
        RegressionCase {
            schema_version: crate::REGRESSION_SCHEMA_VERSION,
            case_id: "failed-task".to_string(),
            source_run_id: "run-1".to_string(),
            source_seq: None,
            feedback_ids: Vec::new(),
            input: "task".to_string(),
            snapshot: snapshot_id.map(|id| EnvironmentSnapshotRef {
                id: id.to_string(),
                description: "test".to_string(),
                artifacts: Vec::new(),
            }),
            assertions: vec![crate::RegressionAssertion::Contains {
                text: "ok".to_string(),
            }],
            created_at_ms: 0,
            config: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn execution_errors_are_incomparable_rather_than_rescued() {
        let failed = RegressionOutcome::Failed {
            output: "boom".to_string(),
            failed: vec!["assertion".to_string()],
        };
        let passed = RegressionOutcome::Passed {
            output: "ok".to_string(),
        };
        let not_executable = RegressionOutcome::NotExecutable {
            reasons: vec!["provider unavailable".to_string()],
        };
        assert_eq!(
            classify(&failed, &not_executable),
            VariantRelation::Incomparable
        );
        assert_eq!(
            classify(&not_executable, &passed),
            VariantRelation::Incomparable
        );
    }

    #[test]
    fn factor_status_separates_no_change_single_change_and_unknown() {
        let config = BTreeMap::from([("model".to_string(), "b".to_string())]);
        assert_eq!(factor_status(&[], &config, true, true), FactorStatus::None);
        assert_eq!(
            factor_status(&["model".to_string()], &config, true, true),
            FactorStatus::Single
        );
        assert_eq!(
            factor_status(&[], &config, false, true),
            FactorStatus::Unknown
        );
        assert_eq!(
            factor_status(&[], &config, true, false),
            FactorStatus::Unknown,
            "an unverified baseline cannot support a single-factor claim"
        );
    }

    #[tokio::test]
    async fn classifies_rescued_and_degraded_against_the_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let work = dir.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        let snapshot = adapter.capture("run-1", 0, "test", &work).unwrap();
        let case = case(Some(&snapshot.id));
        let variants = vec![
            FailureVariant {
                label: "baseline".to_string(),
                factory: Arc::new(FixedFactory { answer: "no" }),
                config: BTreeMap::from([("model".to_string(), "a".to_string())]),
                config_verified: true,
            },
            FailureVariant {
                label: "candidate".to_string(),
                factory: Arc::new(FixedFactory { answer: "ok" }),
                config: BTreeMap::from([("model".to_string(), "b".to_string())]),
                config_verified: true,
            },
        ];
        let report = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert!(report.comparable);
        assert_eq!(report.variants[1].relation, VariantRelation::Rescued);
        assert_eq!(report.variants[1].changed_keys, vec!["model".to_string()]);
        assert_eq!(report.variants[1].factor, FactorStatus::Single);
        assert!(!report.baseline_passed);
        assert_eq!(report.variants[0].relation, VariantRelation::Baseline);
    }

    struct FailingFactory;
    impl RegressionAgentFactory for FailingFactory {
        fn create(&self, _: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Err("no model credentials".to_string())
        }
    }

    #[tokio::test]
    async fn a_variant_that_cannot_execute_makes_the_report_incomparable() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let work = dir.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        let snapshot = adapter.capture("run-1", 0, "test", &work).unwrap();
        let case = case(Some(&snapshot.id));
        let variants = vec![
            FailureVariant {
                label: "baseline".to_string(),
                factory: Arc::new(FixedFactory { answer: "no" }),
                config: BTreeMap::from([("model".to_string(), "a".to_string())]),
                config_verified: true,
            },
            FailureVariant {
                label: "candidate".to_string(),
                factory: Arc::new(FailingFactory),
                config: BTreeMap::from([("model".to_string(), "b".to_string())]),
                config_verified: true,
            },
        ];
        let report = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert!(
            !report.comparable,
            "a variant that fails to start cannot be compared"
        );
        assert!(report
            .notes
            .iter()
            .any(|note| note.contains("could not execute")));
    }

    #[tokio::test]
    async fn unverified_configuration_cannot_claim_a_single_factor() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let work = dir.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        let snapshot = adapter.capture("run-1", 0, "test", &work).unwrap();
        let case = case(Some(&snapshot.id));
        let variants = vec![
            FailureVariant {
                label: "baseline".to_string(),
                factory: Arc::new(FixedFactory { answer: "no" }),
                config: BTreeMap::from([("model".to_string(), "a".to_string())]),
                config_verified: false,
            },
            FailureVariant {
                label: "candidate".to_string(),
                factory: Arc::new(FixedFactory { answer: "ok" }),
                config: BTreeMap::from([("model".to_string(), "b".to_string())]),
                config_verified: false,
            },
        ];
        let report = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert_eq!(report.variants[1].factor, FactorStatus::Unknown);
        assert!(report
            .notes
            .iter()
            .any(|note| note.contains("single-factor claims are unknown")));
    }

    #[tokio::test]
    async fn a_passing_baseline_is_reported_as_not_reproduced() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let work = dir.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        let snapshot = adapter.capture("run-1", 0, "test", &work).unwrap();
        let case = case(Some(&snapshot.id));
        let variants = vec![
            FailureVariant {
                label: "baseline".to_string(),
                factory: Arc::new(FixedFactory { answer: "ok" }),
                config: BTreeMap::from([("prompt".to_string(), "a".to_string())]),
                config_verified: true,
            },
            FailureVariant {
                label: "candidate".to_string(),
                factory: Arc::new(FixedFactory { answer: "no" }),
                config: BTreeMap::from([("prompt".to_string(), "b".to_string())]),
                config_verified: true,
            },
        ];
        let report = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert!(report.baseline_passed);
        assert_eq!(report.variants[1].relation, VariantRelation::Degraded);
        assert!(report
            .notes
            .iter()
            .any(|note| note.contains("original failure was not reproduced")));
    }

    #[tokio::test]
    async fn missing_snapshot_is_explicitly_incomparable() {
        let dir = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(dir.path().join("managed")).unwrap();
        let case = case(None);
        let variants = vec![FailureVariant {
            label: "baseline".to_string(),
            factory: Arc::new(FixedFactory { answer: "ok" }),
            config: BTreeMap::new(),
            config_verified: false,
        }];
        let report = compare_failure_variants(
            &case,
            &adapter,
            dir.path(),
            &variants,
            &crate::StandardRegressionVerifier,
        )
        .await
        .unwrap();
        assert!(!report.comparable);
        assert!(report
            .notes
            .iter()
            .any(|note| note.contains("not executable")));
        assert!(matches!(
            report.variants[0].outcome,
            RegressionOutcome::NotExecutable { .. }
        ));
    }
}
