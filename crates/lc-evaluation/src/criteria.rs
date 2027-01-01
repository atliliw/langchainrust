//! Core evaluation types and traits: EvalError, Score, Example, Dataset,
//! plus the Evaluator / Predictor traits.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Evaluation error
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EvalError {
    /// Underlying IO error (e.g. file read failure).
    #[error("IO error: {0}")]
    IoError(String),
    /// Data parse error (e.g. JSON/JSONL parse failure).
    #[error("parse error: {0}")]
    ParseError(String),
    /// Embedding computation error.
    #[error("embedding error: {0}")]
    EmbeddingError(String),
    /// Predictor execution error.
    #[error("prediction error: {0}")]
    PredictorError(String),
    /// Prediction/reference sample counts differ in corpus-level evaluation (one-to-one).
    #[error(
        "length mismatch: {predictions} predictions vs {references} references; \
         sample counts must match"
    )]
    LengthMismatch {
        /// Prediction sample count
        predictions: usize,
        /// Reference sample count
        references: usize,
    },
    /// Two evaluators configured for one run share a name. Per-example scores and
    /// summaries are keyed by name, so duplicates would make the two views disagree.
    #[error("duplicate evaluator name: '{0}'; each evaluator name must be unique within a run")]
    DuplicateEvaluatorName(String),
}

/// P2-6: errors from the shared judge core (lc-core::judge) map into the evaluation error domain,
/// so `structured_call(...).await?` works directly in a `Result<_, EvalError>` context.
impl From<lc_core::judge::StructuredJudgeError> for EvalError {
    fn from(e: lc_core::judge::StructuredJudgeError) -> Self {
        match e {
            lc_core::judge::StructuredJudgeError::Call(s) => EvalError::PredictorError(s),
            lc_core::judge::StructuredJudgeError::Parse(s) => EvalError::ParseError(s),
            // `StructuredJudgeError` is `#[non_exhaustive]`; forward any future
            // variants to the generic predictor-error slot.
            _ => EvalError::PredictorError(e.to_string()),
        }
    }
}

/// Evaluation score (0.0–1.0, 1.0 is best)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Score {
    /// Score value (0.0–1.0)
    pub value: f64,
    /// Optional score label
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl Score {
    /// Constructs a score between 0.0 and 1.0.
    ///
    /// P2-8: Rust's `f64::clamp(0.0, 1.0)` returns NaN for NaN input, polluting
    /// the summary mean/std. A NaN pre-check is done here, treating it as 0.0
    /// (negative/positive infinity are left to `clamp` to converge to the bounds).
    pub fn new(value: f64) -> Self {
        let value = if value.is_nan() {
            log::warn!("Score::new received NaN, treating as 0.0");
            0.0
        } else {
            value
        };
        Self {
            value: value.clamp(0.0, 1.0),
            label: None,
        }
    }

    /// Attaches a score label (builder style).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns whether the score meets or exceeds `threshold`.
    ///
    /// Convenience helper for gating: `score.pass_above(0.8)` is true when the
    /// score is at least 0.8. The boundary is inclusive, so a score exactly
    /// equal to the threshold counts as passing.
    pub fn pass_above(&self, threshold: f64) -> bool {
        self.value >= threshold
    }
}

/// Evaluation example
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Example {
    /// Evaluation input
    pub input: String,
    /// Reference answer
    pub reference: String,
    /// Retrieved RAG contexts, in retrieval rank order (top-ranked first).
    ///
    /// B9 (v0.22.4): consumed by [`RagEvaluator`]s (context precision/recall).
    /// Old JSONL rows without this field deserialize to an empty vec.
    #[serde(default)]
    pub contexts: Vec<String>,
}

impl Example {
    /// Constructs an evaluation example.
    pub fn new(input: impl Into<String>, reference: impl Into<String>) -> Self {
        Self {
            input: input.into(),
            reference: reference.into(),
            contexts: Vec::new(),
        }
    }

    /// Constructs a RAG evaluation example with retrieved contexts (rank order preserved).
    pub fn with_contexts(
        input: impl Into<String>,
        reference: impl Into<String>,
        contexts: Vec<String>,
    ) -> Self {
        Self {
            input: input.into(),
            reference: reference.into(),
            contexts,
        }
    }
}

/// Dataset
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    /// Evaluation examples in the dataset
    pub examples: Vec<Example>,
}

impl Dataset {
    /// Constructs a dataset.
    pub fn new(examples: Vec<Example>) -> Self {
        Self { examples }
    }

    /// Loads from a JSONL file (one `{input, reference}` per line).
    ///
    /// Async variant (I/O via `tokio::fs`), for the async evaluation pipeline.
    /// The sync counterpart [`Self::from_jsonl_sync`] shares the same parser.
    pub async fn from_jsonl(path: &str) -> Result<Self, EvalError> {
        let content = tokio::fs::read_to_string(path)
            .await
            .map_err(|e| EvalError::IoError(e.to_string()))?;
        Self::from_jsonl_str(&content)
    }

    /// Loads from a JSONL file synchronously, matching the sync `to_jsonl`
    /// export path for offline/non-async use. Shares the parser with the
    /// async [`Self::from_jsonl`], so both align on `{input, reference}` per line.
    pub fn from_jsonl_sync(path: &str) -> Result<Self, EvalError> {
        let content =
            std::fs::read_to_string(path).map_err(|e| EvalError::IoError(e.to_string()))?;
        Self::from_jsonl_str(&content)
    }

    /// Parses JSONL content into a dataset, reporting the 1-based line number
    /// of the first malformed row. Shared by the async and sync file loaders.
    fn from_jsonl_str(content: &str) -> Result<Self, EvalError> {
        let mut examples = Vec::new();
        for (i, line) in content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let ex: Example = serde_json::from_str(line)
                .map_err(|e| EvalError::ParseError(format!("line {}: {}", i + 1, e)))?;
            examples.push(ex);
        }
        Ok(Self { examples })
    }

    /// Returns the number of examples.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    /// Whether the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }
}

/// Evaluator trait
#[async_trait]
pub trait Evaluator: Send + Sync {
    /// Scores a single prediction
    async fn eval(
        &self,
        input: &str,
        prediction: &str,
        reference: &str,
    ) -> Result<Score, EvalError>;

    /// Evaluator name (used in report summaries)
    fn name(&self) -> &str;

    /// Reports the token usage of the most recent [`eval`](Self::eval) call, if the
    /// evaluator meters judge/tool LLM tokens (I3). Defaults to `None` — evaluators
    /// without LLM-judge metering leave the run's cost ledger unaffected.
    async fn report_token_usage(&self) -> Option<crate::TokenUsage> {
        None
    }
}

/// Pairwise-comparison evaluator trait (arena mode): judges which of two answers (A/B) for the same input is better.
///
/// P1-1: a first-class citizen alongside the pointwise `Evaluator`; `EvalRunner` accepts both,
/// so arena evaluation also enters the unified report. Scoring: 1.0 = A wins, 0.5 = tie, 0.0 = B wins.
#[async_trait]
pub trait PairwiseEvaluator: Send + Sync {
    /// Compares answers A and B, returning a 0-1 score
    /// (1.0 = A wins, 0.5 = tie, 0.0 = B wins).
    async fn eval_pair(&self, input: &str, a: &str, b: &str) -> Result<Score, EvalError>;

    /// Evaluator name (used in report summaries)
    fn name(&self) -> &str;

    /// Reports the token usage of the most recent [`eval_pair`](Self::eval_pair) call, if
    /// the evaluator meters judge LLM tokens (I3). Defaults to `None`.
    async fn report_token_usage(&self) -> Option<crate::TokenUsage> {
        None
    }
}

/// RAG evaluator trait (RAGAS-style): scores a prediction together with the retrieved
/// contexts, which a plain [`Evaluator`] has no slot for.
///
/// Contexts are passed in **retrieval rank order** (top-ranked chunk first) — rank-aware
/// metrics such as context precision depend on it. B9 (v0.22.4): accepted by `EvalRunner`
/// alongside [`Evaluator`] / [`PairwiseEvaluator`]; the runner takes contexts from
/// [`Example::contexts`].
#[async_trait]
pub trait RagEvaluator: Send + Sync {
    /// Scores a single prediction given the question, retrieved contexts, and reference answer.
    async fn eval_rag(
        &self,
        input: &str,
        prediction: &str,
        contexts: &[String],
        reference: &str,
    ) -> Result<Score, EvalError>;

    /// Evaluator name (used in report summaries)
    fn name(&self) -> &str;

    /// Reports the token usage of the most recent [`eval_rag`](Self::eval_rag) call, if the
    /// evaluator meters judge/tool LLM tokens (I3). Defaults to `None`.
    async fn report_token_usage(&self) -> Option<crate::TokenUsage> {
        None
    }
}

/// Predictor trait (the object under evaluation: LLMChain / Agent, etc.)
#[async_trait]
pub trait Predictor: Send + Sync {
    /// Predicts on a single input, returning the text result.
    async fn predict(&self, input: &str) -> Result<String, EvalError>;

    /// Return usage with its prediction, including billed failures. Implementors
    /// that support concurrent runs can avoid mutable last-call state here.
    async fn predict_with_usage(
        &self,
        input: &str,
    ) -> (Result<String, EvalError>, Option<crate::TokenUsage>) {
        let result = self.predict(input).await;
        (result, self.report_token_usage().await)
    }

    /// Reports the token usage of the most recent [`predict`](Self::predict) call, if the
    /// predictor meters it (E1). Defaults to `None` — evaluators with no token metering keep
    /// the report's cost ledger at zero (zero behavior change).
    async fn report_token_usage(&self) -> Option<crate::TokenUsage> {
        None
    }

    /// Called once before the dataset loop with the evaluation run id (B9).
    ///
    /// Default no-op. A system under test that runs chains/agents can store the id and put it
    /// into `RunnableConfig.metadata["trace_id"]`; the agent executor then propagates it to
    /// callback/OTel spans, making the eval report's run id the join key to traces.
    async fn begin_run(&self, _run_id: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_score_new_normal() {
        assert!((Score::new(0.5).value - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_score_pass_above() {
        // boundary is inclusive
        assert!(Score::new(0.8).pass_above(0.8));
        assert!(Score::new(0.9).pass_above(0.8));
        assert!(!Score::new(0.7).pass_above(0.8));
    }

    #[test]
    fn test_score_new_clamps_overflow() {
        assert_eq!(Score::new(2.0).value, 1.0);
        assert_eq!(Score::new(-1.0).value, 0.0);
        assert_eq!(Score::new(f64::INFINITY).value, 1.0);
        assert_eq!(Score::new(f64::NEG_INFINITY).value, 0.0);
    }

    /// P2-8: NaN no longer passes through `.clamp(0.0, 1.0)` to pollute the summary statistics.
    #[test]
    fn test_score_new_nan_guarded() {
        assert_eq!(Score::new(f64::NAN).value, 0.0);
        // ensure NaN is cleaned up rather than lingering in the statistics
        assert!(Score::new(f64::NAN).value.is_finite());
    }

    /// P2-2: from_jsonl reads the file asynchronously; a per-line parse failure carries the line number.
    #[tokio::test]
    async fn test_from_jsonl_async() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.jsonl");
        std::fs::write(
            &path,
            "{\"input\":\"q1\",\"reference\":\"a1\"}\n\n{\"input\":\"q2\",\"reference\":\"a2\"}\n",
        )
        .unwrap();
        let dataset = Dataset::from_jsonl(path.to_str().unwrap()).await.unwrap();
        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.examples[1].input, "q2");
        assert_eq!(dataset.examples[1].reference, "a2");
    }

    #[tokio::test]
    async fn test_from_jsonl_missing_file() {
        let err = Dataset::from_jsonl("不存在-的文件.jsonl")
            .await
            .unwrap_err();
        assert!(matches!(err, EvalError::IoError(_)));
    }

    #[tokio::test]
    async fn test_contexts_round_trip_and_old_row_default() {
        // old row without contexts still parses, contexts empty
        let old: Example = serde_json::from_str(r#"{"input":"q","reference":"r"}"#).unwrap();
        assert!(old.contexts.is_empty());

        // new row keeps contexts in their declared (rank) order
        let with_ctx = Example::with_contexts("q", "r", vec!["top".into(), "second".into()]);
        let json = serde_json::to_string(&with_ctx).unwrap();
        let back: Example = serde_json::from_str(&json).unwrap();
        assert_eq!(back.contexts, vec!["top", "second"]);
    }

    #[tokio::test]
    async fn test_from_jsonl_bad_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.jsonl");
        std::fs::write(&path, "{\"input\":\"q\"}\n").unwrap();
        let err = Dataset::from_jsonl(path.to_str().unwrap())
            .await
            .unwrap_err();
        assert!(matches!(err, EvalError::ParseError(_)));
    }

    /// T1: the sync loader shares the same parser and parses a bad line into the
    /// same error domain as the async one, so the from/to jsonl paths align.
    #[test]
    fn test_from_jsonl_sync_parses() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.jsonl");
        std::fs::write(
            &path,
            "{\"input\":\"q1\",\"reference\":\"a1\"}\n{\"input\":\"q2\",\"reference\":\"a2\"}\n",
        )
        .unwrap();
        let dataset = Dataset::from_jsonl_sync(path.to_str().unwrap()).unwrap();
        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.examples[1].input, "q2");
    }

    #[test]
    fn test_from_jsonl_sync_bad_line_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.jsonl");
        std::fs::write(&path, "{\"input\":\"q\"}\n").unwrap();
        let err = Dataset::from_jsonl_sync(path.to_str().unwrap()).unwrap_err();
        assert!(matches!(err, EvalError::ParseError(_)));
    }
}
