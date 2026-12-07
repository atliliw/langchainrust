//! Answer confidence from the answer's own token log-probabilities.
//!
//! [`RAGPipeline::query_with_confidence`](crate::RAGPipeline::query_with_confidence)
//! generates the answer through a [`LogprobChatModel`] and hands the returned
//! token logprobs to [`HallucinationSpanEvaluator`]. Low-probability tokens are
//! merged into spans, so the caller can see *where* the model was unsure without
//! paying for a second scoring call.
//!
//! This is a confidence signal, not a fact check: a model can be confidently
//! wrong, and it can be unsure about phrasing while the facts are right.

use async_trait::async_trait;
use lc_core::language_models::{LogprobChatModel, LogprobResult};
use lc_core::runnables::RunnableConfig;
use lc_evaluation::hallucination::{FlaggedSpan, HallucinationSpanEvaluator};
use lc_schema::Message;

/// Alternatives requested per token when generating for confidence.
pub const DEFAULT_CONFIDENCE_TOP_LOGPROBS: usize = 3;

/// A logprob-capable chat model with its provider error erased, so the pipeline
/// can hold it as a trait object next to the plain `BaseChatModel`.
#[async_trait]
pub trait ConfidenceModel: Send + Sync {
    /// Generates a reply and returns per-token log-probabilities.
    async fn chat_with_logprobs(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
    ) -> Result<LogprobResult, String>;

    /// Config-aware variant used when a caller (e.g. a RAG pipeline) needs
    /// callbacks, sampling overrides or cancellation to reach this call too.
    ///
    /// The default keeps existing implementations working; the blanket
    /// [`LogprobChatModel`] implementation below forwards the config to the
    /// provider.
    async fn chat_with_logprobs_with_config(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
        _config: Option<RunnableConfig>,
    ) -> Result<LogprobResult, String> {
        self.chat_with_logprobs(messages, top_logprobs).await
    }
}

#[async_trait]
impl<M> ConfidenceModel for M
where
    M: LogprobChatModel + Send + Sync,
{
    async fn chat_with_logprobs(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
    ) -> Result<LogprobResult, String> {
        LogprobChatModel::chat_with_logprobs(self, messages, top_logprobs, None)
            .await
            .map_err(|error| error.to_string())
    }

    async fn chat_with_logprobs_with_config(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
        config: Option<RunnableConfig>,
    ) -> Result<LogprobResult, String> {
        LogprobChatModel::chat_with_logprobs(self, messages, top_logprobs, config)
            .await
            .map_err(|error| error.to_string())
    }
}

/// Verdict from inspecting an answer's own token log-probabilities.
#[derive(Debug, Clone)]
pub struct AnswerConfidence {
    /// Whether the answer had at most the evaluator's tolerated number of
    /// flagged spans.
    pub passed: bool,
    /// `1.0` on pass, `0.0` on fail.
    pub score: f64,
    /// `"pass"` or the flagged-span summary produced by the evaluator.
    pub label: Option<String>,
    /// Number of tokens inspected.
    pub token_count: usize,
    /// Mean token probability over tokens that reported a logprob.
    pub mean_prob: f64,
    /// `exp(-mean logprob)`; `1.0` means the model was certain of every token.
    pub perplexity: f64,
    /// Merged low-confidence spans, in order.
    pub spans: Vec<FlaggedSpan>,
}

/// Error produced while turning logprobs into a confidence verdict.
#[derive(Debug, thiserror::Error)]
pub enum ConfidenceError {
    /// The provider returned no token logprobs (it ignored `logprobs: true`).
    #[error("no token logprobs to inspect; the provider returned none")]
    NoLogprobs,
    /// The evaluator rejected the token list.
    #[error("confidence evaluation failed: {0}")]
    Evaluation(String),
}

/// Flags low-confidence spans in `result` with `evaluator`.
///
/// Errors when the result carries no token logprobs, rather than passing an
/// answer that was never inspected.
pub fn assess_answer_confidence(
    result: &LogprobResult,
    evaluator: &HallucinationSpanEvaluator,
) -> Result<AnswerConfidence, ConfidenceError> {
    if result.token_logprobs.is_empty() {
        return Err(ConfidenceError::NoLogprobs);
    }

    let score = evaluator
        .evaluate(result)
        .map_err(|error| ConfidenceError::Evaluation(error.to_string()))?;
    let report = evaluator.detect(&result.token_logprobs);

    Ok(AnswerConfidence {
        passed: score.value >= 1.0,
        score: score.value,
        label: score.label,
        token_count: report.token_count,
        mean_prob: report.mean_prob,
        perplexity: report.perplexity,
        spans: report.spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::language_models::TokenAlternative;
    use lc_core::language_models::TokenLogprob;

    fn token(token: &str, prob: f64) -> TokenLogprob {
        TokenLogprob {
            token: token.to_string(),
            logprob: prob.ln(),
            top_logprobs: Vec::<TokenAlternative>::new(),
        }
    }

    #[test]
    fn confident_answer_passes_without_spans() {
        let result = LogprobResult {
            content: "Canberra.".to_string(),
            token_logprobs: vec![token(" Canberra", 0.95), token(".", 0.99)],
            ..Default::default()
        };

        let confidence =
            assess_answer_confidence(&result, &HallucinationSpanEvaluator::new()).unwrap();
        assert!(confidence.passed);
        assert_eq!(confidence.score, 1.0);
        assert!(confidence.spans.is_empty());
        assert_eq!(confidence.token_count, 2);
    }

    #[test]
    fn low_probability_token_fails_and_names_the_span() {
        let result = LogprobResult {
            content: "The capital is Sydney.".to_string(),
            token_logprobs: vec![
                token("The", 0.99),
                token(" capital", 0.98),
                token(" is", 0.97),
                token(" Sydney", 0.30),
                token(".", 0.99),
            ],
            ..Default::default()
        };

        let confidence =
            assess_answer_confidence(&result, &HallucinationSpanEvaluator::new()).unwrap();
        assert!(!confidence.passed);
        assert_eq!(confidence.score, 0.0);
        assert_eq!(confidence.spans.len(), 1);
        assert_eq!(confidence.spans[0].text.trim(), "Sydney");
        assert!(confidence
            .label
            .as_deref()
            .unwrap_or_default()
            .contains("Sydney"));
    }

    #[test]
    fn missing_logprobs_is_an_error_not_a_pass() {
        let result = LogprobResult::default();
        let error = assess_answer_confidence(&result, &HallucinationSpanEvaluator::new())
            .expect_err("empty logprobs must not silently pass");
        assert!(matches!(error, ConfidenceError::NoLogprobs));
    }
}
