#![warn(missing_docs)]
//! Evaluation module — LLM application evaluation
//!
//! Provides the `Evaluator` / `PairwiseEvaluator` traits, built-in evaluators, dataset loading,
//! and a batch runner, for quantifying the effect of prompt/model changes.
//!
//! Core types:
//! - `EvalError` / `Score` / `Example` / `Dataset` / `Evaluator` / `Predictor`
//! - `PairwiseEvaluator` (pairwise comparison, a first-class citizen alongside pointwise, P1-1)
//! - `EvalRunner` and the `Report` (with original text + stddev + failure list)
//! - Agent task evaluation: `AgentTask` / `AgentTaskRunner` / `AgentEvalReport`
//!   (tool, source, answer and assertion expectations; offline `ScriptedAgent`)
//! - built-in evaluators: `ExactMatch` / `StringDistance` / `EmbeddingSimilarity` / `LLMAsJudge`
//! - other evaluators: `Bleu` / `Faithfulness` / `PairwiseJudge` / `ContainsKeyword` / `RegexMatch`
//! - N2 (v0.25.0): `compare_reports` / `ReportComparison` — baseline-vs-candidate regression gates;
//!   `compare_reports_with` / `CompareOptions` — drop-aware gating (`gate_on_dropped`) plus a
//!   paired sign-test (`paired_significance` / `PairedSignificance`) so CI can tell noise from change
//! - `HallucinationSpanEvaluator` (feature `hallucination-spans`): flags low-confidence spans in a
//!   generated answer from its own token logprobs, with no second scoring call
//!
//! # Example
//! ```ignore
//! use lc_evaluation::{EvalRunner, ExactMatch, StringDistance, Dataset, Example};
//! let dataset = Dataset::new(vec![Example::new("2+2?", "4")]);
//! let runner = EvalRunner::new(vec![Box::new(ExactMatch), Box::new(StringDistance)]);
//! // let report = runner.run(&dataset, &predictor).await?;
//! ```

mod agent_task;
mod bleu;
mod compare;
mod criteria;
pub mod eval_sets;
mod export;
mod faithfulness;
#[cfg(feature = "hallucination-spans")]
pub mod hallucination;
pub mod judge_reliability;
mod pairwise;
pub mod price;
mod ragas;
pub mod reliability;
mod results;
mod rules;
mod run_annotations;
mod runner;
mod trajectory;
pub mod verifier;

pub use eval_sets::{
    calibrate_judge, calibrate_judge_from_file, parse_human_annotations_jsonl,
    read_human_annotations, EvaluationSplit, HumanAnnotation, JudgeCalibrationReport,
    SplitReliabilityError, SplitReliabilityPlan, SplitReliabilityReport, SplitReliabilityRunner,
    SplitTask,
};
pub use judge_reliability::{
    cohen_kappa, order_swap_consistent, reliability_report, same_family, ReliabilityReport,
};
pub use price::{OverallCost, Price, PriceBook, TokenUsage};
pub use reliability::{
    aggregate_reliability, cleanup_trial_workspace, GroupReport, JudgementSource, ModelJudgeOutput,
    ReliabilityAgent, ReliabilityError, ReliabilityGroupConfig, ReliabilityModelJudge,
    ReliabilityPlan, ReliabilityRunner, ReliabilityTask, TaskGroupSpec, TrialReliabilityReport,
    TrialResourceLimits, TrialResult, TrialRunOutput, TrialSpec, VerifierModelJudge,
};
pub use verifier::{
    best_of_n, score_from_logprobs, BestOfNResult, JudgeVerifier, LogprobVerifier, ScoreSource,
    VerificationScore, Verifier,
};

#[cfg(test)]
mod test_support;

pub use agent_task::{
    compare_agent_reports, AgentAssertion, AgentCaseChange, AgentCaseDelta, AgentComparisonSummary,
    AgentEvalReport, AgentEvalSummary, AgentFailure, AgentReportComparison, AgentRunResult,
    AgentRunStatus, AgentTask, AgentTaskAgent, AgentTaskDataset, AgentTaskResult, AgentTaskRunner,
    AgentToolEvent, AgentToolStatus, ScriptedAgent,
};
pub use bleu::Bleu;
pub use compare::{
    compare_reports, compare_reports_with, paired_significance, CompareOptions, MetricDelta,
    PairedSignificance, Regression, ReportComparison,
};
pub use criteria::{
    Dataset, EvalError, Evaluator, Example, PairwiseEvaluator, Predictor, RagEvaluator, Score,
};
pub use faithfulness::Faithfulness;
#[cfg(feature = "hallucination-spans")]
pub use hallucination::HallucinationSpanEvaluator;
pub use pairwise::{PairwiseJudge, Verdict};
pub use ragas::{AnswerRelevancy, ContextPrecision, ContextRecall};
pub use results::{EmbeddingSimilarity, ExactMatch, LLMAsJudge, StringDistance};
pub use rules::{ContainsKeyword, LengthCheck, RegexMatch};
pub use run_annotations::{
    AnnotatedInput, AnnotatedRun, AnnotatedRunStatus, AnnotatedToolCall, AnnotatedToolStatus,
    Completeness, CompletenessIssue, EventRef, InputStatus, NotEvaluable,
};
pub use runner::{percentile, EvalRunner, ExampleReport, FailureRecord, Report, ScoreSummary};
pub use trajectory::{
    ToolExpectation, Trajectory, TrajectoryEvaluator, TrajectoryScore, TrajectoryStep,
};

#[cfg(test)]
mod integration_tests;
