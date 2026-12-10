#![warn(missing_docs)]
// lc-embeddings/src/lib.rs
//! Embedding model implementations for LangChainRust.
//!
//! Provides embedding generation via multiple backends:
//! - OpenAI (`text-embedding-ada-002`, `text-embedding-3-small/large`)
//! - DeepSeek
//! - Qwen (Alibaba Cloud / DashScope)
//! - Local: `BagOfWordsEmbeddings` (always available) and `LocalEmbeddings` (ONNX, feature-gated)
//! - `MockEmbeddings` for testing
//!
//! Multimodal (image+text shared space) backends live behind
//! [`VisionEmbeddings`]: Cohere Embed v4 and DashScope `multimodal-embedding-v1`.

pub mod cached;
pub mod catalog;
mod cohere;
mod deepseek;
mod limiter;
mod local;
mod mock;
mod openai;
pub mod openai_compat;
mod qwen;
mod retry;
pub mod token_level;
mod vision;
mod vision_cohere;
mod vision_qwen;

#[cfg(test)]
mod test_support;

#[cfg(feature = "fastembed")]
mod fastembed_emb;

#[cfg(feature = "local-candle")]
mod candle_emb;

pub use cached::CachingEmbeddings;
// v0.27.0 T3: persistent local model catalog (pre-download / offline staging).
pub use catalog::{
    file_checksum, LocalOnlyFetcher, ModelCatalog, ModelEntry, ModelFetcher, ModelLayout,
    ModelSource, ModelSpec, PrefetchReport, CATALOG_PATH_ENV,
};
pub use cohere::{
    CohereEmbedInputType, CohereEmbeddings, CohereEmbeddingsConfig, COHERE_EMBED_BASE_URL,
    COHERE_EMBED_MODEL,
};
pub use deepseek::{DeepSeekEmbeddings, DeepSeekEmbeddingsConfig, DEEPSEEK_EMBED_MODEL};
pub use limiter::{TokenBucket, TokenPermit};
pub use local::BagOfWordsEmbeddings;
// As of 1.0, `LocalEmbeddings` is not available without the `local-embeddings` feature (the
// old fallback alias was removed); users must explicitly choose — `BagOfWordsEmbeddings` or
// the ONNX version via the feature.
#[cfg(feature = "local-embeddings")]
pub use local::{LocalEmbeddings, LocalEmbeddingsBuilder};
pub use mock::MockEmbeddings;
pub use openai::{OpenAIEmbeddings, OpenAIEmbeddingsConfig};
pub use qwen::{QwenEmbeddings, QwenEmbeddingsConfig, QWEN_EMBED_MODEL};
pub use token_level::{
    char_spans_to_byte_spans, LocalTokenLevelEmbeddings, TokenEmbedding, TokenLevelEmbeddings,
    TokenSpan,
};
// B7 (v0.22.4): cross-modal vision embeddings — trait, mock, and the Cohere
// Embed v4 / DashScope multimodal-embedding-v1 backends.
pub use vision::{ImageInput, MockVisionEmbeddings, VisionEmbeddings};
pub use vision_cohere::{
    CohereVisionEmbeddings, CohereVisionEmbeddingsConfig, COHERE_VISION_DIMENSION,
    COHERE_VISION_EMBED_MODEL,
};
pub use vision_qwen::{
    QwenVisionEmbeddings, QwenVisionEmbeddingsConfig, QWEN_VISION_BASE_URL, QWEN_VISION_DIMENSION,
    QWEN_VISION_EMBED_MODEL,
};

#[cfg(feature = "fastembed")]
pub use fastembed_emb::FastEmbedEmbeddings;

#[cfg(feature = "local-candle")]
pub use candle_emb::{CandleEmbeddings, CandleEmbeddingsBuilder, HfHubFetcher, Quantization};

/// Debug wrapper that always prints `[REDACTED]`, never the wrapped value.
///
/// M-12: provider `Config` structs keep `pub api_key: String` (public API contract) but must
/// not leak the key into logs via a derived `Debug`. Configs implement `Debug` manually and
/// pass their key field through this wrapper so the secret never appears in output.
pub(crate) struct RedactedDebug<T>(pub T);

impl<T> std::fmt::Debug for RedactedDebug<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

use async_trait::async_trait;

/// Embedding error type
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EmbeddingError {
    /// HTTP request error
    #[error("HTTP error: {0}")]
    HttpError(String),

    /// API error
    #[error("API error: {0}")]
    ApiError(String),

    /// Parse error
    #[error("Parse error: {0}")]
    ParseError(String),

    /// Configuration error (e.g. empty API key, unknown model dimension) — fails fast at construction.
    #[error("Configuration error: {0}")]
    Config(String),

    /// Empty input
    #[error("Input is empty")]
    EmptyInput,

    /// Batch embedding misalignment: for N requested texts, the provider returned a vector
    /// count or index outside the expected range (a chunk missing entries / out of order).
    ///
    /// P0-1: reject silently misaligned data — never treat a missing vector as "dissimilar".
    #[error("Embedding batch mismatch: expected {expected} vectors, got position {actual}")]
    BatchMismatch {
        /// The expected number of vectors
        expected: usize,
        /// The position index where the misalignment occurred
        actual: usize,
    },

    /// Some text in a batch got no vector (the provider returned fewer embeddings than requested).
    ///
    /// P0-1: reject silently empty vectors — a missing vector is an explicit error, not a zero vector.
    #[error("Embedding batch contains an empty vector (provider returned fewer embeddings than requested)")]
    EmptyVectorInBatch,

    /// A configured rate limiter exhausted its token budget before a request could
    /// be dispatched (a burst-only bucket ran out of its one-time grant).
    ///
    /// F-01: surfaced immediately instead of hanging the embed call on a limiter
    /// that will never refill.
    #[error("rate limiter exhausted: {0}")]
    RateLimited(String),

    /// A model name is not registered in the [`catalog::ModelCatalog`].
    ///
    /// v0.27.0 T3: an unknown name is a configuration bug, never a cue to fall
    /// back to a different model silently.
    #[error("model '{name}' is not registered in the model catalog")]
    ModelNotFound {
        /// The name that was looked up.
        name: String,
    },

    /// A model is registered in the [`catalog::ModelCatalog`] but its files are
    /// not all present on disk.
    #[error("model '{name}' is registered but not ready: missing {missing:?}")]
    ModelNotReady {
        /// The name that was looked up.
        name: String,
        /// Paths declared by the entry's layout that do not exist.
        missing: Vec<String>,
    },
}

/// Embedding model trait
///
/// Defines the interface for generating text embedding vectors.
///
/// # Normalization contract (P2-8)
///
/// All returned vectors are **L2-normalized** unit vectors (except zero vectors),
/// regardless of whether the provider normalizes internally. This guarantees downstream
/// cosine, dot-product, or L2-distance results do not drift across providers. HTTP
/// providers call [`l2_normalize`] uniformly before returning.
#[async_trait]
pub trait Embeddings: Send + Sync {
    /// Generate an embedding vector for a single text.
    ///
    /// # Arguments
    /// * `text` - Input text
    ///
    /// # Returns
    /// Embedding vector (typically 1536 dimensions or higher)
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Generate embedding vectors for multiple documents.
    ///
    /// # Arguments
    /// * `texts` - List of input texts
    ///
    /// # Returns
    /// List of embedding vectors
    ///
    /// # Semantic contract (P1-1)
    ///
    /// - Any empty or all-whitespace text (`trim().is_empty()`) → `Err(EmbeddingError::EmptyInput)`;
    /// - An empty slice `&[]` is treated as "no text to embed" → `Ok(vec![])` (nothing to do is not an error).
    ///
    /// The default implementation loops over [`Self::embed_query`] with a uniform emptiness
    /// check up front; providers that override it must follow the same contract and not diverge.
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if texts.iter().any(|t| t.trim().is_empty()) {
            return Err(EmbeddingError::EmptyInput);
        }
        let mut embeddings = Vec::new();
        for text in texts {
            embeddings.push(self.embed_query(text).await?);
        }
        Ok(embeddings)
    }

    /// Get the embedding vector dimension.
    fn dimension(&self) -> usize;

    /// Get the model name.
    fn model_name(&self) -> &str;
}

/// Compute cosine similarity between two vectors.
///
/// Re-exported from [`lc_core::math::cosine_similarity`].
pub use lc_core::math::cosine_similarity;

/// In-place L2 normalization: scale `vec` to unit length.
///
/// P2-8: providers normalize returned vectors differently (OpenAI normalizes, BOW
/// self-normalizes, remote providers such as Cohere may not); downstream results using
/// dot-product/L2 distance instead of cosine would drift across providers. This function
/// is the **single** normalization implementation; HTTP providers call it uniformly before
/// returning, ensuring `Embeddings` always produces unit-length vectors.
///
/// A zero vector stays zero (no NaN is produced).
pub fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

/// Rejects a single embedding whose width differs from the provider's declared dimension.
///
/// §3.1: every returned vector is validated against the declared `expected` width
/// before it propagates. A mismatch (server model change, matryoshka `dimensions`
/// truncation, an empty/narrow single-text response) is an explicit `ParseError`
/// instead of a silently-accepted wrong-width vector that downstream retrieval
/// distances / vector-DB indexers trust.
pub(crate) fn ensure_dimension(vector: &[f32], expected: usize) -> Result<(), EmbeddingError> {
    if vector.len() != expected {
        return Err(EmbeddingError::ParseError(format!(
            "embedding has {} dimensions, but the model's declared dimension is {expected}",
            vector.len()
        )));
    }
    Ok(())
}

/// Validates every vector in a batch against the declared dimension (§3.1).
pub(crate) fn ensure_all_dimensions(
    vectors: &[Vec<f32>],
    expected: usize,
) -> Result<(), EmbeddingError> {
    for vector in vectors {
        ensure_dimension(vector, expected)?;
    }
    Ok(())
}

/// Mutex for synchronizing environment-variable mutations in tests.
///
/// Tests that set/remove env vars must acquire this lock to avoid data races
/// when running tests in parallel (the default for `cargo test`).
#[cfg(test)]
static ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity() {
        // Identical vectors
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 0.0001);

        // Orthogonal vectors
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b).unwrap() - 0.0).abs() < 0.0001);

        // Opposite vectors
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b).unwrap() - (-1.0)).abs() < 0.0001);
    }

    #[test]
    fn test_cosine_similarity_different_lengths() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!(cosine_similarity(&a, &b).is_err());
    }
}
