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
    LocalWorkspaceAdapter, RegressionAgentFactory, RegressionCase, RegressionOutcome,
    RegressionRunner, RegressionVerifier,
};

/// One policy/model variant to run from the same starting case.
pub struct FailureVariant {
    /// Human-readable label.
    pub label: String,
    /// Fresh agent factory for this variant.
    pub factory: Arc<dyn RegressionAgentFactory>,
    /// Caller-declared configuration (model, policy, limits, ...).
    pub config: BTreeMap<String, String>,
}

/// Relationship to the baseline variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct FailureVariantReport {
    /// Label.
    pub label: String,
    /// Regression outcome.
    pub outcome: RegressionOutcome,
    /// Run duration.
    pub elapsed_ms: u64,
    /// Config keys whose value differs from the baseline.
    pub changed_keys: Vec<String>,
    /// `true` when exactly one config key differs from the baseline.
    pub single_factor: bool,
    /// Relation to the baseline.
    pub relation: VariantRelation,
}

/// Comparison report.
#[derive(Debug, Clone, PartialEq)]
pub struct FailureComparisonReport {
    /// Source run.
    pub source_run_id: String,
    /// Snapshot used by every variant, when configured.
    pub snapshot_id: Option<String>,
    /// `false` when the case lacks a snapshot or is not executable.
    pub comparable: bool,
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
    let comparable = readiness.ready;
    if !comparable {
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
        let changed_keys: Vec<String> = variant
            .config
            .iter()
            .filter(|(key, value)| baseline.config.get(*key) != Some(*value))
            .map(|(key, _)| key.clone())
            .chain(
                baseline
                    .config
                    .keys()
                    .filter(|key| !variant.config.contains_key(*key))
                    .cloned(),
            )
            .collect();
        let relation = if index == 0 {
            baseline_outcome = Some(run.outcome.clone());
            VariantRelation::Baseline
        } else {
            match baseline_outcome.as_ref() {
                Some(baseline) => classify(baseline, &run.outcome),
                // Defensive: an empty baseline cannot happen with the loop
                // ordering, but do not panic if the order is ever changed.
                None => VariantRelation::Incomparable,
            }
        };
        reports.push(FailureVariantReport {
            label: variant.label.clone(),
            outcome: run.outcome,
            elapsed_ms: run.elapsed_ms,
            single_factor: changed_keys.len() == 1,
            changed_keys,
            relation,
        });
    }
    Ok(FailureComparisonReport {
        source_run_id: case.source_run_id.clone(),
        snapshot_id: case.snapshot.as_ref().map(|snapshot| snapshot.id.clone()),
        comparable,
        notes,
        variants: reports,
    })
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
            },
            FailureVariant {
                label: "candidate".to_string(),
                factory: Arc::new(FixedFactory { answer: "ok" }),
                config: BTreeMap::from([("model".to_string(), "b".to_string())]),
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
        assert!(report.variants[1].single_factor);
        assert_eq!(report.variants[0].relation, VariantRelation::Baseline);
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
