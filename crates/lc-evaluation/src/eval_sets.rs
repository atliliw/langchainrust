//! Split evaluation sets and judge calibration (0.37.0 F11).
//!
//! Capability-exploration tasks and regression tasks are executed with separate
//! plans and reported separately so their denominators are never mixed. Human
//! annotation samples (JSONL) are compared with model-judge verdicts to produce
//! an agreement/kappa calibration report.

use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::judge_reliability::cohen_kappa;
use crate::reliability::{
    ReliabilityAgent, ReliabilityError, ReliabilityGroupConfig, ReliabilityModelJudge,
    ReliabilityPlan, ReliabilityRunner, ReliabilityTask, TaskGroupSpec, TrialReliabilityReport,
};

/// Whether a task belongs to capability exploration or regression protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationSplit {
    /// Capability exploration set (new tasks/abilities).
    Exploration,
    /// Regression protection set (must not degrade).
    Regression,
}

/// One task tagged with its evaluation split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitTask {
    /// The reliability task.
    pub task: ReliabilityTask,
    /// Dataset split.
    pub split: EvaluationSplit,
}

impl SplitTask {
    /// Tags a task with a split.
    pub fn new(task: ReliabilityTask, split: EvaluationSplit) -> Self {
        Self { task, split }
    }
}

/// Separate plans for exploration and regression sets.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitReliabilityPlan {
    /// Exploration-set plan.
    pub exploration: ReliabilityPlan,
    /// Regression-set plan.
    pub regression: ReliabilityPlan,
}

impl SplitReliabilityPlan {
    /// Builds split plans with the same `k` and optional pass threshold.
    pub fn new(
        k: usize,
        exploration: Vec<TaskGroupSpec>,
        regression: Vec<TaskGroupSpec>,
        pass_threshold: Option<f64>,
    ) -> Result<Self, ReliabilityError> {
        let mut exploration_plan = ReliabilityPlan::new(k, exploration)?;
        let mut regression_plan = ReliabilityPlan::new(k, regression)?;
        if let Some(threshold) = pass_threshold {
            exploration_plan = exploration_plan.with_pass_threshold(threshold)?;
            regression_plan = regression_plan.with_pass_threshold(threshold)?;
        }
        Ok(Self {
            exploration: exploration_plan,
            regression: regression_plan,
        })
    }
}

/// Separate reports for the two evaluation sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitReliabilityReport {
    /// Capability-exploration report.
    pub exploration: TrialReliabilityReport,
    /// Regression-set report.
    pub regression: TrialReliabilityReport,
}

impl SplitReliabilityReport {
    /// One-line summary with separate denominators for both sets.
    pub fn summary_line(&self) -> String {
        format!(
            "exploration[{}] regression[{}]",
            self.exploration.summary_line(),
            self.regression.summary_line()
        )
    }
}

/// Runs exploration and regression plans separately in isolated workspaces.
pub struct SplitReliabilityRunner {
    exploration: ReliabilityRunner,
    regression: ReliabilityRunner,
}

impl SplitReliabilityRunner {
    /// Builds both split runners. Each plan is validated independently; group
    /// configurations must cover the groups used by either plan.
    pub fn new(
        plan: SplitReliabilityPlan,
        groups: Vec<ReliabilityGroupConfig>,
        agent: Arc<dyn ReliabilityAgent>,
        workspace_root: impl Into<PathBuf>,
    ) -> Result<Self, ReliabilityError> {
        let root = workspace_root.into();
        let exploration =
            ReliabilityRunner::new(plan.exploration, groups.clone(), Arc::clone(&agent), &root)?;
        let regression = ReliabilityRunner::new(plan.regression, groups, agent, &root)?;
        Ok(Self {
            exploration,
            regression,
        })
    }

    /// Keeps workspaces for both runners after the run.
    pub fn with_keep_workspaces(mut self, keep: bool) -> Self {
        self.exploration = self.exploration.with_keep_workspaces(keep);
        self.regression = self.regression.with_keep_workspaces(keep);
        self
    }

    /// Attaches the same model judge to both split runners.
    pub fn with_model_judge(mut self, judge: Arc<dyn ReliabilityModelJudge>) -> Self {
        self.exploration = self.exploration.with_model_judge(Arc::clone(&judge));
        self.regression = self.regression.with_model_judge(judge);
        self
    }

    /// Runs each split separately; reports keep separate denominators.
    pub async fn run(
        &self,
        tasks: &[SplitTask],
    ) -> Result<SplitReliabilityReport, ReliabilityError> {
        let exploration_tasks: Vec<ReliabilityTask> = tasks
            .iter()
            .filter(|task| task.split == EvaluationSplit::Exploration)
            .map(|task| task.task.clone())
            .collect();
        let regression_tasks: Vec<ReliabilityTask> = tasks
            .iter()
            .filter(|task| task.split == EvaluationSplit::Regression)
            .map(|task| task.task.clone())
            .collect();
        let exploration = self.exploration.run(&exploration_tasks).await?;
        let regression = self.regression.run(&regression_tasks).await?;
        Ok(SplitReliabilityReport {
            exploration,
            regression,
        })
    }
}

use std::path::PathBuf;

/// One human-annotated sample paired with a model judge's verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HumanAnnotation {
    /// Stable sample id.
    pub sample_id: String,
    /// Optional task id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Binary verdict from the model judge.
    pub judge_passed: bool,
    /// Binary verdict from the human annotator.
    pub human_passed: bool,
    /// Optional model-judge partial score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_score: Option<f64>,
    /// Optional human partial score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub human_score: Option<f64>,
}

/// Agreement / calibration report between a model judge and human labels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeCalibrationReport {
    /// Number of annotated samples.
    pub n: usize,
    /// Raw binary agreement rate.
    pub agreement: f64,
    /// Cohen's kappa on the binary verdicts (`None` when degenerate).
    pub kappa: Option<f64>,
    /// Sample ids where judge and human disagree.
    pub disagreements: Vec<String>,
    /// Fraction of samples the judge labelled passed.
    pub judge_positive_rate: f64,
    /// Fraction of samples the human labelled passed.
    pub human_positive_rate: f64,
    /// Mean absolute difference over samples with both partial scores.
    pub score_mae: Option<f64>,
}

/// Computes a calibration report from aligned human/judge annotations.
///
/// Rejects empty input, mismatched score samples with a non-finite or
/// out-of-range score, and reports kappa via [`cohen_kappa`].
pub fn calibrate_judge(
    annotations: &[HumanAnnotation],
) -> Result<JudgeCalibrationReport, ReliabilityError> {
    if annotations.is_empty() {
        return Err(ReliabilityError::Calibration(
            "no human annotation samples provided".to_string(),
        ));
    }
    let judge: Vec<bool> = annotations
        .iter()
        .map(|sample| sample.judge_passed)
        .collect();
    let human: Vec<bool> = annotations
        .iter()
        .map(|sample| sample.human_passed)
        .collect();
    let matches = judge.iter().zip(&human).filter(|(a, b)| a == b).count();
    let disagreements = annotations
        .iter()
        .filter(|sample| sample.judge_passed != sample.human_passed)
        .map(|sample| sample.sample_id.clone())
        .collect();
    let mut score_diff_sum = 0.0f64;
    let mut score_diff_count = 0usize;
    for sample in annotations {
        for (label, score) in [
            ("judge_score", sample.judge_score),
            ("human_score", sample.human_score),
        ] {
            if let Some(score) = score {
                if !score.is_finite() || !(0.0..=1.0).contains(&score) {
                    return Err(ReliabilityError::Calibration(format!(
                        "sample '{}' has invalid {label} {score}; expected finite 0.0..=1.0",
                        sample.sample_id
                    )));
                }
            }
        }
        if let (Some(judge_score), Some(human_score)) = (sample.judge_score, sample.human_score) {
            score_diff_sum += (judge_score - human_score).abs();
            score_diff_count += 1;
        }
    }
    let n = annotations.len();
    Ok(JudgeCalibrationReport {
        n,
        agreement: matches as f64 / n as f64,
        kappa: cohen_kappa(&judge, &human),
        disagreements,
        judge_positive_rate: judge.iter().filter(|value| **value).count() as f64 / n as f64,
        human_positive_rate: human.iter().filter(|value| **value).count() as f64 / n as f64,
        score_mae: if score_diff_count == 0 {
            None
        } else {
            Some(score_diff_sum / score_diff_count as f64)
        },
    })
}

/// Parses JSONL human annotation samples (blank lines are ignored).
pub fn parse_human_annotations_jsonl(
    jsonl: &str,
) -> Result<Vec<HumanAnnotation>, ReliabilityError> {
    let mut annotations = Vec::new();
    for (index, line) in jsonl.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let sample: HumanAnnotation = serde_json::from_str(trimmed).map_err(|error| {
            ReliabilityError::Calibration(format!("line {}: {error}", index + 1))
        })?;
        annotations.push(sample);
    }
    Ok(annotations)
}

/// Reads and parses JSONL human annotations from a file.
pub fn read_human_annotations(path: &Path) -> Result<Vec<HumanAnnotation>, ReliabilityError> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        ReliabilityError::Calibration(format!("read {}: {error}", path.display()))
    })?;
    parse_human_annotations_jsonl(&text)
}

/// Reads a JSONL calibration file and computes the calibration report.
pub fn calibrate_judge_from_file(path: &Path) -> Result<JudgeCalibrationReport, ReliabilityError> {
    let annotations = read_human_annotations(path)?;
    calibrate_judge(&annotations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reliability::{ReliabilityGroupConfig, ReliabilityTask, TaskGroupSpec, TrialResult};
    use async_trait::async_trait;

    struct ScriptedAgent;

    #[async_trait]
    impl ReliabilityAgent for ScriptedAgent {
        async fn run_trial(
            &self,
            spec: &crate::reliability::TrialSpec,
        ) -> Result<crate::reliability::TrialRunOutput, String> {
            let passed = match spec.group_id.as_str() {
                "baseline" => spec.trial_index == 1,
                "candidate" => true,
                _ => false,
            };
            Ok(crate::reliability::TrialRunOutput::new(passed).with_cost_usd(0.01))
        }
    }

    #[tokio::test]
    async fn split_runner_keeps_exploration_and_regression_denominators_separate() {
        let plan = SplitReliabilityPlan::new(
            2,
            vec![TaskGroupSpec::new("explore-1", "baseline")],
            vec![
                TaskGroupSpec::new("regress-1", "baseline"),
                TaskGroupSpec::new("regress-1", "candidate"),
            ],
            None,
        )
        .unwrap();
        let groups = vec![
            ReliabilityGroupConfig::new("baseline"),
            ReliabilityGroupConfig::new("candidate"),
        ];
        let dir = tempfile::tempdir().unwrap();
        let runner =
            SplitReliabilityRunner::new(plan, groups, Arc::new(ScriptedAgent), dir.path()).unwrap();
        let tasks = vec![
            SplitTask::new(
                ReliabilityTask::new("explore-1", "explore task"),
                EvaluationSplit::Exploration,
            ),
            SplitTask::new(
                ReliabilityTask::new("regress-1", "regress task"),
                EvaluationSplit::Regression,
            ),
        ];
        let report = runner.run(&tasks).await.unwrap();
        // Exploration: baseline has one pass out of two -> pass@k 1, pass^k 0.
        assert_eq!(report.exploration.complete_groups, 1);
        assert_eq!(report.exploration.pass_at_k, Some(1.0));
        assert_eq!(report.exploration.pass_pow_k, Some(0.0));
        // Regression: both baseline (1/2) and candidate (2/2) complete.
        assert_eq!(report.regression.complete_groups, 2);
        assert_eq!(report.regression.pass_at_k, Some(1.0));
        assert_eq!(report.regression.pass_pow_k, Some(0.5));
        assert!(report.summary_line().contains("exploration["));
    }

    #[test]
    fn calibration_report_computes_agreement_kappa_and_disagreements() {
        let annotations = vec![
            HumanAnnotation {
                sample_id: "s1".to_string(),
                task_id: None,
                judge_passed: true,
                human_passed: true,
                judge_score: Some(0.9),
                human_score: Some(0.8),
            },
            HumanAnnotation {
                sample_id: "s2".to_string(),
                task_id: Some("t1".to_string()),
                judge_passed: true,
                human_passed: false,
                judge_score: Some(0.7),
                human_score: Some(0.6),
            },
            HumanAnnotation {
                sample_id: "s3".to_string(),
                task_id: None,
                judge_passed: false,
                human_passed: false,
                judge_score: None,
                human_score: None,
            },
        ];
        let report = calibrate_judge(&annotations).unwrap();
        assert_eq!(report.n, 3);
        assert!((report.agreement - 2.0 / 3.0).abs() < 1e-9);
        assert!(report.kappa.is_some());
        assert_eq!(report.disagreements, vec!["s2".to_string()]);
        assert!((report.judge_positive_rate - 2.0 / 3.0).abs() < 1e-9);
        assert!((report.human_positive_rate - 1.0 / 3.0).abs() < 1e-9);
        assert!((report.score_mae.unwrap() - 0.1).abs() < 1e-9);
    }

    #[test]
    fn jsonl_annotations_round_trip_and_reject_bad_rows() {
        let jsonl = r#"
{"sample_id":"s1","judge_passed":true,"human_passed":true,"judge_score":1.0,"human_score":1.0}

{"sample_id":"s2","judge_passed":false,"human_passed":true}
"#;
        let parsed = parse_human_annotations_jsonl(jsonl).unwrap();
        assert_eq!(parsed.len(), 2);
        let report = calibrate_judge(&parsed).unwrap();
        assert!((report.agreement - 0.5).abs() < 1e-9);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("annotations.jsonl");
        std::fs::write(&path, jsonl).unwrap();
        let from_file = calibrate_judge_from_file(&path).unwrap();
        assert_eq!(from_file.n, 2);

        assert!(parse_human_annotations_jsonl("not json").is_err());
        let empty = calibrate_judge(&[]).unwrap_err();
        assert!(matches!(empty, ReliabilityError::Calibration(_)));
        let bad_score = vec![HumanAnnotation {
            sample_id: "s1".to_string(),
            task_id: None,
            judge_passed: true,
            human_passed: true,
            judge_score: Some(1.5),
            human_score: None,
        }];
        assert!(matches!(
            calibrate_judge(&bad_score),
            Err(ReliabilityError::Calibration(_))
        ));
    }

    #[tokio::test]
    async fn split_runner_rejects_duplicate_task_in_same_split() {
        let plan = SplitReliabilityPlan::new(
            1,
            vec![TaskGroupSpec::new("t1", "baseline")],
            Vec::new(),
            None,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let runner = SplitReliabilityRunner::new(
            plan,
            vec![ReliabilityGroupConfig::new("baseline")],
            Arc::new(ScriptedAgent),
            dir.path(),
        )
        .unwrap();
        let tasks = vec![
            SplitTask::new(
                ReliabilityTask::new("t1", "a"),
                EvaluationSplit::Exploration,
            ),
            SplitTask::new(
                ReliabilityTask::new("t1", "b"),
                EvaluationSplit::Exploration,
            ),
        ];
        let error = runner.run(&tasks).await.unwrap_err();
        assert!(matches!(error, ReliabilityError::DuplicateTask(_)));
    }

    #[test]
    fn trial_result_constructors_keep_optional_fields_default() {
        let trial = TrialResult::new("t1", "g", 0, true);
        assert!(trial.judge_rationale.is_none());
    }
}
