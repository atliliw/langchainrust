// lc-rag/src/adapter.rs
//! RagRunnable adapter - bridges RAGPipeline to the Runnable trait.
//!
//! This allows RAG pipelines to participate in LCEL pipelines via `pipe()`.

use async_trait::async_trait;
use lc_core::runnables::{LcelError, Runnable, RunnableConfig};
use std::sync::Arc;

use crate::pipeline::RAGPipeline;

/// Adapter that wraps a `RAGPipeline` as a `Runnable<String, String>`.
///
/// This enables RAG pipelines to participate in LCEL pipelines:
///
/// ```rust,ignore
/// let rag_runnable = RagRunnable::new(Arc::new(pipeline));
/// let pipeline = rag_runnable.pipe(parser);
/// ```
pub struct RagRunnable {
    pipeline: Arc<RAGPipeline>,
}

impl RagRunnable {
    /// Create a new adapter wrapping the given RAG pipeline.
    pub fn new(pipeline: Arc<RAGPipeline>) -> Self {
        Self { pipeline }
    }
}

#[async_trait]
impl Runnable<String, String> for RagRunnable {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: String,
        config: Option<RunnableConfig>,
    ) -> Result<String, LcelError> {
        // FA-50: forward the caller's LCEL config (cancellation, callbacks,
        // sampling overrides) into the pipeline instead of dropping it.
        self.pipeline
            .query_with_config(&input, config)
            .await
            .map_err(|e| LcelError::Other(format!("RAG query error: {}", e)))
    }

    // stream, batch, transform use default implementations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm25::BM25Retriever;
    use crate::pipeline::RAGPipelineBuilder;
    use lc_providers::{OpenAIChat, OpenAIConfig};

    /// Verifies the adapter can wrap a real RAGPipeline and maps query-time
    /// failures into `LcelError`, completely offline: BM25 needs no network/LLM,
    /// and the `OpenAIChat` is only *constructed* (no call runs until `invoke`,
    /// which fails fast against the unreachable 127.0.0.1 base URL).
    #[tokio::test]
    async fn rag_runnable_wraps_pipeline_and_maps_query_errors() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://127.0.0.1:1/v1");
        let pipeline = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .retriever(BM25Retriever::new())
            .retrieve_k(1)
            .build()
            .expect("a retriever-only pipeline builds with no LLM call");

        let rag_runnable = RagRunnable::new(Arc::new(pipeline));

        // Retrieval returns no sources; the pipeline then calls the LLM, which
        // fails against the unreachable base URL => invoke must surface a mapped
        // `LcelError` (prefixed), not panic inside the adapter.
        let err = rag_runnable
            .invoke("what is rust".to_string(), None)
            .await
            .expect_err("unreachable LLM base URL must fail the query");
        assert!(
            err.to_string().contains("RAG query error"),
            "adapter must wrap pipeline errors: {err}"
        );
    }

    /// FA-50: the adapter must pass the caller's config through — a cancelled
    /// token stops the query before retrieval or the (unreachable) LLM call.
    #[tokio::test]
    async fn rag_runnable_forwards_cancellation_config() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://127.0.0.1:1/v1");
        let pipeline = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .retriever(BM25Retriever::new())
            .retrieve_k(1)
            .build()
            .expect("a retriever-only pipeline builds with no LLM call");
        let rag_runnable = RagRunnable::new(Arc::new(pipeline));

        let token = lc_core::runnables::CancellationToken::new();
        token.cancel();
        let invoke_config = RunnableConfig {
            cancellation_token: Some(token),
            ..RunnableConfig::default()
        };

        let err = rag_runnable
            .invoke("what is rust".to_string(), Some(invoke_config))
            .await
            .expect_err("a cancelled config must abort the query");
        assert!(
            err.to_string().contains("cancelled"),
            "adapter must forward cancellation: {err}"
        );
    }
}
