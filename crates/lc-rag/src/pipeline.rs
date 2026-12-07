// lc-rag/src/pipeline.rs
//! RAGPipeline & RAGPipelineBuilder — a complete RAG pipeline in one line
//!
//! Provides a fluent Builder API that assembles LLM + Embeddings + VectorStore + Retriever
//! into a complete RAG pipeline.
//!
//! # Example
//!
//! ```ignore
//! let rag = RAGPipelineBuilder::new()
//!     .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
//!     .embeddings(OpenAIEmbeddings::new(config)?)
//!     .vector_store(InMemoryVectorStore::new())
//!     .build()?;
//!
//! rag.index_documents(docs).await?;
//! let answer = rag.query("What is RustB?").await?;
//! ```

use lc_core::language_models::BaseChatModel;
use lc_core::runnables::RunnableConfig;
use lc_embeddings::Embeddings;
use lc_providers::ProviderError;
use lc_schema::Message;
use lc_vector_stores::{Document, VectorStore, VectorStoreError};

use crate::retriever::{RetrieverError, RetrieverTrait, SimilarityRetriever};

use std::sync::Arc;

#[cfg(feature = "hallucination-spans")]
use crate::answer_confidence::{ConfidenceModel, DEFAULT_CONFIDENCE_TOP_LOGPROBS};

/// RAG Pipeline — chunking + embedding + storage + retrieval + generation
///
/// Assembles an LLM with a `RetrieverTrait` implementation (BM25, vector similarity,
/// hybrid retrieval, etc.) into a complete RAG pipeline, exposing three core methods:
/// `index_documents()`, `query()`, `query_with_sources()`.
///
/// P0-2: The retrieval path converges on `Arc<dyn RetrieverTrait>` instead of depending
/// directly on `Embeddings + VectorStore`, so any retriever can be swapped in seamlessly.
pub struct RAGPipeline {
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    retriever: Arc<dyn RetrieverTrait>,
    /// Number of documents to retrieve
    retrieve_k: usize,
    /// System prompt
    system_prompt: String,
    /// Optional character budget for the concatenated context. When set,
    /// sources are taken in retrieval order until the budget would be
    /// exceeded (`context_editing::fit_to_budget`), preventing the prompt
    /// from silently overflowing the model window.
    max_context_chars: Option<usize>,
    /// Optional logprob-capable model used by `query_with_confidence`.
    #[cfg(feature = "hallucination-spans")]
    logprob_llm: Option<Arc<dyn ConfidenceModel>>,
    /// Span thresholds used by `query_with_confidence`.
    #[cfg(feature = "hallucination-spans")]
    confidence_evaluator: lc_evaluation::HallucinationSpanEvaluator,
}

impl std::fmt::Debug for RAGPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("RAGPipeline");
        debug
            .field("model_name", &self.llm.model_name())
            .field("retrieve_k", &self.retrieve_k)
            .field("system_prompt", &self.system_prompt)
            .field("max_context_chars", &self.max_context_chars);
        #[cfg(feature = "hallucination-spans")]
        debug.field("has_logprob_llm", &self.logprob_llm.is_some());
        debug.finish()
    }
}

/// True when the optional config carries a cancelled cancellation token.
fn is_cancelled(config: &Option<RunnableConfig>) -> bool {
    config
        .as_ref()
        .and_then(|config| config.cancellation_token.as_ref())
        .is_some_and(|token| token.is_cancelled())
}

impl RAGPipeline {
    /// Indexes documents
    ///
    /// P0-2: Delegates to `RetrieverTrait::add_documents` (embedding + storage are handled
    /// internally by the retriever).
    pub async fn index_documents(&self, documents: Vec<Document>) -> Result<(), RetrieverError> {
        self.retriever.add_documents(documents).await
    }

    /// Query: retrieve + generate an answer
    ///
    /// 1. Embed the question
    /// 2. Retrieve similar documents from the VectorStore
    /// 3. Use the retrieved results as context and let the LLM generate the answer
    pub async fn query(&self, question: &str) -> Result<String, RetrieverError> {
        self.query_with_config(question, None).await
    }

    /// Query with an LCEL [`RunnableConfig`].
    ///
    /// FA-50: forwards the caller's config (cancellation token, callbacks,
    /// sampling overrides) to the LLM instead of dropping it.
    pub async fn query_with_config(
        &self,
        question: &str,
        config: Option<RunnableConfig>,
    ) -> Result<String, RetrieverError> {
        let result = self.query_with_sources_config(question, config).await?;
        Ok(result.answer)
    }

    /// Queries and returns the source documents
    ///
    /// Returns the generated answer and the list of retrieved source documents.
    pub async fn query_with_sources(
        &self,
        question: &str,
    ) -> Result<RAGQueryResult, RetrieverError> {
        self.query_with_sources_config(question, None).await
    }

    /// [`Self::query_with_sources`] with a caller-supplied [`RunnableConfig`].
    ///
    /// The config is forwarded to the generation call so cancellation,
    /// callbacks and sampling overrides reach the model (FA-50). A token that
    /// is already cancelled short-circuits before retrieval or generation.
    pub async fn query_with_sources_config(
        &self,
        question: &str,
        config: Option<RunnableConfig>,
    ) -> Result<RAGQueryResult, RetrieverError> {
        if is_cancelled(&config) {
            return Err(RetrieverError::LlmError(
                "RAG query cancelled by caller".to_string(),
            ));
        }
        let (sources, messages) = self.retrieve_messages(question).await?;
        if is_cancelled(&config) {
            return Err(RetrieverError::LlmError(
                "RAG query cancelled by caller".to_string(),
            ));
        }

        let llm_result = self
            .llm
            .chat(messages, config)
            .await
            .map_err(|e| RetrieverError::LlmError(format!("LLM call failed: {}", e)))?;

        Ok(RAGQueryResult {
            answer: llm_result.content,
            sources,
        })
    }

    /// Query and return the answer together with a confidence verdict derived
    /// from the answer's own token log-probabilities.
    ///
    /// Configure a logprob-capable model with
    /// [`RAGPipelineBuilder::logprob_llm`]. When none is configured, generation
    /// falls back to the regular model and `confidence` is `None`; the pipeline
    /// never fabricates a verdict it did not measure.
    #[cfg(feature = "hallucination-spans")]
    pub async fn query_with_confidence(
        &self,
        question: &str,
    ) -> Result<RAGConfidenceResult, RetrieverError> {
        let (sources, messages) = self.retrieve_messages(question).await?;

        let Some(logprob_llm) = &self.logprob_llm else {
            let llm_result = self
                .llm
                .chat(messages, None)
                .await
                .map_err(|e| RetrieverError::LlmError(format!("LLM call failed: {}", e)))?;
            return Ok(RAGConfidenceResult {
                answer: llm_result.content,
                sources,
                confidence: None,
            });
        };

        let result = logprob_llm
            .chat_with_logprobs(messages, DEFAULT_CONFIDENCE_TOP_LOGPROBS)
            .await
            .map_err(|error| {
                RetrieverError::LlmError(format!("logprob LLM call failed: {error}"))
            })?;

        let confidence =
            crate::answer_confidence::assess_answer_confidence(&result, &self.confidence_evaluator)
                .map_err(|error| {
                    RetrieverError::LlmError(format!(
                        "answer confidence evaluation failed: {error}"
                    ))
                })?;

        Ok(RAGConfidenceResult {
            answer: result.content,
            sources,
            confidence: Some(confidence),
        })
    }

    /// Retrieves sources and builds the generation messages shared by
    /// `query_with_sources` and `query_with_confidence`.
    async fn retrieve_messages(
        &self,
        question: &str,
    ) -> Result<(Vec<Document>, Vec<Message>), RetrieverError> {
        // 1. Retrieve relevant documents (P0-2: delegated to RetrieverTrait)
        let search_results = self
            .retriever
            .retrieve_with_scores(question, self.retrieve_k)
            .await?;

        let sources: Vec<Document> = search_results.iter().map(|r| r.document.clone()).collect();
        // Budget the context before concatenation: keeping retrieval order and
        // dropping whole documents that would exceed the cap is deterministic,
        // citation-preserving, and never splits a document mid-sentence.
        let sources: Vec<Document> = match self.max_context_chars {
            Some(max_chars) => crate::context_editing::fit_to_budget(&sources, Some(max_chars))
                .into_iter()
                .cloned()
                .collect(),
            None => sources,
        };

        // 3. Build the context
        let context = if sources.is_empty() {
            "No relevant documents found.".to_string()
        } else {
            sources
                .iter()
                .enumerate()
                .map(|(i, doc)| format!("[{}] {}", i + 1, doc.page_content()))
                .collect::<Vec<_>>()
                .join("\n\n")
        };

        // 4. Build the generation messages
        let messages = vec![
            Message::system(format!(
                "{}\n\nUse the following context to answer the question. If the context doesn't contain the answer, say so.",
                self.system_prompt
            )),
            Message::human(format!("Context:\n{}\n\nQuestion: {}", context, question)),
        ];

        Ok((sources, messages))
    }
}

/// RAG query result
#[derive(Debug, Clone)]
pub struct RAGQueryResult {
    /// The generated answer
    pub answer: String,
    /// The retrieved source documents
    pub sources: Vec<Document>,
}

/// RAG query result with a logprob-based confidence verdict.
#[cfg(feature = "hallucination-spans")]
#[derive(Debug, Clone)]
pub struct RAGConfidenceResult {
    /// The generated answer
    pub answer: String,
    /// The retrieved source documents
    pub sources: Vec<Document>,
    /// `None` when no logprob-capable model was configured.
    pub confidence: Option<crate::answer_confidence::AnswerConfidence>,
}

// ---------------------------------------------------------------------------
// RAGPipelineBuilder
// ---------------------------------------------------------------------------

/// RAG Pipeline Builder — fluent API for creating a RAG pipeline
///
/// # Example
///
/// ```ignore
/// let rag = RAGPipelineBuilder::new()
///     .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
///     .embeddings(OpenAIEmbeddings::new(config)?)
///     .vector_store(InMemoryVectorStore::new())
///     .build()?;
/// ```
pub struct RAGPipelineBuilder {
    llm: Option<Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>>,
    embeddings: Option<Arc<dyn Embeddings + Send + Sync>>,
    vector_store: Option<Arc<dyn VectorStore + Send + Sync>>,
    /// P0-2: An explicitly passed-in retriever (takes priority); when absent, one is built
    /// from embeddings + vector_store
    retriever: Option<Arc<dyn RetrieverTrait>>,
    retrieve_k: usize,
    system_prompt: Option<String>,
    max_context_chars: Option<usize>,
    #[cfg(feature = "hallucination-spans")]
    logprob_llm: Option<Arc<dyn ConfidenceModel>>,
    #[cfg(feature = "hallucination-spans")]
    confidence_evaluator: lc_evaluation::HallucinationSpanEvaluator,
}

impl RAGPipelineBuilder {
    /// Creates a new RAGPipelineBuilder
    pub fn new() -> Self {
        Self {
            llm: None,
            embeddings: None,
            vector_store: None,
            retriever: None,
            retrieve_k: 4,
            system_prompt: None,
            max_context_chars: None,
            #[cfg(feature = "hallucination-spans")]
            logprob_llm: None,
            #[cfg(feature = "hallucination-spans")]
            confidence_evaluator: lc_evaluation::HallucinationSpanEvaluator::new(),
        }
    }

    /// Caps the concatenated context at `max_chars` characters.
    ///
    /// Sources are kept in retrieval order; the first document that would
    /// exceed the budget and every later one are dropped. This is a
    /// deterministic guard against overflowing the model window, not a
    /// semantic compressor.
    pub fn max_context_chars(mut self, max_chars: usize) -> Self {
        self.max_context_chars = Some(max_chars);
        self
    }

    /// Sets the logprob-capable model used by
    /// [`RAGPipeline::query_with_confidence`].
    ///
    /// Accepts any [`lc_core::language_models::LogprobChatModel`]. Without it,
    /// `query_with_confidence` falls back to the regular model and returns no
    /// confidence verdict.
    #[cfg(feature = "hallucination-spans")]
    pub fn logprob_llm<L>(mut self, llm: L) -> Self
    where
        L: ConfidenceModel + 'static,
    {
        self.logprob_llm = Some(Arc::new(llm));
        self
    }

    /// Overrides the span thresholds used by `query_with_confidence`.
    #[cfg(feature = "hallucination-spans")]
    pub fn confidence_evaluator(
        mut self,
        evaluator: lc_evaluation::HallucinationSpanEvaluator,
    ) -> Self {
        self.confidence_evaluator = evaluator;
        self
    }

    /// Sets the LLM (any type implementing `BaseChatModel`)
    pub fn llm<L>(mut self, llm: L) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        self.llm = Some(lc_providers::wrap_chat_model(llm));
        self
    }

    /// Sets the LLM (from an already-wrapped `Arc<dyn BaseChatModel>`)
    pub fn llm_from_arc(
        mut self,
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    ) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Sets the LLM (from an `LLMClient`)
    pub fn llm_client(mut self, client: lc_providers::LLMClient) -> Self {
        let provider_arc = client.into_inner();
        self.llm = Some(provider_arc);
        self
    }

    /// Sets the Embeddings
    pub fn embeddings<E: Embeddings + Send + Sync + 'static>(mut self, embeddings: E) -> Self {
        self.embeddings = Some(Arc::new(embeddings));
        self
    }

    /// Sets the VectorStore
    pub fn vector_store<V: VectorStore + Send + Sync + 'static>(mut self, store: V) -> Self {
        self.vector_store = Some(Arc::new(store));
        self
    }

    /// Sets a custom retriever (any type implementing `RetrieverTrait`,
    /// such as BM25, UnifiedHybridIndex, etc.)
    ///
    /// P0-2: An explicit retriever takes priority over the similarity retriever built from
    /// `.embeddings() + .vector_store()`.
    pub fn retriever<R>(mut self, retriever: R) -> Self
    where
        R: RetrieverTrait + Send + Sync + 'static,
    {
        self.retriever = Some(Arc::new(retriever));
        self
    }

    /// Sets the retriever (from an already-wrapped `Arc<dyn RetrieverTrait>`)
    pub fn retriever_from_arc(mut self, retriever: Arc<dyn RetrieverTrait>) -> Self {
        self.retriever = Some(retriever);
        self
    }

    /// Sets the number of documents to retrieve
    pub fn retrieve_k(mut self, k: usize) -> Self {
        self.retrieve_k = k;
        self
    }

    /// Sets the system prompt
    pub fn system(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Builds the RAGPipeline
    ///
    /// # Errors
    ///
    /// Returns an error if the LLM, Embeddings, or VectorStore is missing.
    pub fn build(self) -> Result<RAGPipeline, RetrieverError> {
        let llm = self.llm.ok_or_else(|| {
            // 0.27.x: a missing LLM is a configuration gap on the LLM, not an
            // embedding problem (matches the runtime `LlmError` at pipeline.rs:116).
            RetrieverError::LlmError(
                "RAGPipelineBuilder: LLM is required. Call .llm() first.".into(),
            )
        })?;

        // P0-2: Prefer the explicit retriever; otherwise fall back to building a
        // SimilarityRetriever from embeddings + vector_store for backward compatibility.
        let retriever = match self.retriever {
            Some(r) => r,
            None => {
                let embeddings = self.embeddings.ok_or_else(|| {
                    RetrieverError::EmbeddingError(
                        "RAGPipelineBuilder: Embeddings is required (or use .retriever()). Call .embeddings() first."
                            .into(),
                    )
                })?;

                let vector_store = self.vector_store.ok_or_else(|| {
                    RetrieverError::StoreError(VectorStoreError::StorageError(
                        "RAGPipelineBuilder: VectorStore is required (or use .retriever()). Call .vector_store() first."
                            .into(),
                    ))
                })?;

                Arc::new(SimilarityRetriever::new(vector_store, embeddings))
            }
        };

        Ok(RAGPipeline {
            llm,
            retriever,
            retrieve_k: self.retrieve_k,
            system_prompt: self.system_prompt.unwrap_or_else(|| {
                "You are a helpful assistant that answers questions based on the provided context.".to_string()
            }),
            max_context_chars: self.max_context_chars,
            #[cfg(feature = "hallucination-spans")]
            logprob_llm: self.logprob_llm,
            #[cfg(feature = "hallucination-spans")]
            confidence_evaluator: self.confidence_evaluator,
        })
    }
}

impl Default for RAGPipelineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_embeddings::MockEmbeddings;
    use lc_providers::{OpenAIChat, OpenAIConfig};
    use lc_vector_stores::InMemoryVectorStore;

    #[test]
    fn test_builder_missing_llm() {
        let result = RAGPipelineBuilder::new()
            .embeddings(MockEmbeddings::new(3))
            .vector_store(InMemoryVectorStore::new())
            .build();

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("LLM is required"));
    }

    #[test]
    fn test_builder_missing_embeddings() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let result = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .vector_store(InMemoryVectorStore::new())
            .build();

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Embeddings is required"));
    }

    #[test]
    fn test_builder_missing_vector_store() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let result = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .embeddings(MockEmbeddings::new(3))
            .build();

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("VectorStore is required"));
    }

    #[test]
    fn test_builder_success() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let result = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .embeddings(MockEmbeddings::new(3))
            .vector_store(InMemoryVectorStore::new())
            .system("You are a test assistant.")
            .retrieve_k(5)
            .build();

        assert!(result.is_ok());
        let pipeline = result.unwrap();
        assert_eq!(pipeline.retrieve_k, 5);
        assert_eq!(pipeline.system_prompt, "You are a test assistant.");
    }

    #[test]
    fn test_builder_default() {
        let builder = RAGPipelineBuilder::default();
        assert_eq!(builder.retrieve_k, 4);
        assert!(builder.llm.is_none());
    }

    /// P0-2: Supports injecting a custom `RetrieverTrait` implementation (BM25) via
    /// `.retriever()`; `index_documents` delegates to it without needing Embeddings/VectorStore.
    #[tokio::test]
    async fn test_builder_with_custom_retriever() {
        use crate::bm25::BM25Retriever;

        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let rag = RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .retriever(BM25Retriever::new())
            .build()
            .expect("build should succeed");

        rag.index_documents(vec![Document::new("Rust is a systems language")])
            .await
            .expect("index_documents should delegate to BM25 retriever successfully");
    }

    #[cfg(feature = "hallucination-spans")]
    struct MockLogprobModel {
        result: lc_core::language_models::LogprobResult,
    }

    #[cfg(feature = "hallucination-spans")]
    #[async_trait::async_trait]
    impl lc_core::language_models::LogprobChatModel for MockLogprobModel {
        type Error = std::io::Error;

        async fn chat_with_logprobs(
            &self,
            _messages: Vec<Message>,
            _top_logprobs: usize,
            _config: Option<lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_core::language_models::LogprobResult, Self::Error> {
            Ok(self.result.clone())
        }
    }

    #[cfg(feature = "hallucination-spans")]
    fn token(text: &str, probability: f64) -> lc_core::language_models::TokenLogprob {
        lc_core::language_models::TokenLogprob {
            token: text.to_string(),
            logprob: probability.ln(),
            top_logprobs: Vec::new(),
        }
    }

    #[cfg(feature = "hallucination-spans")]
    fn rag_with_logprobs(result: lc_core::language_models::LogprobResult) -> RAGPipeline {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        RAGPipelineBuilder::new()
            .llm(OpenAIChat::new(config))
            .retriever(crate::bm25::BM25Retriever::new())
            .logprob_llm(MockLogprobModel { result })
            .build()
            .expect("build should succeed")
    }

    #[cfg(feature = "hallucination-spans")]
    #[tokio::test]
    async fn query_with_confidence_flags_low_probability_answer() {
        use lc_core::language_models::LogprobResult;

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
        let rag = rag_with_logprobs(result);
        rag.index_documents(vec![Document::new("Canberra is the capital of Australia.")])
            .await
            .unwrap();

        let output = rag
            .query_with_confidence("capital of Australia")
            .await
            .unwrap();
        let confidence = output.confidence.expect("confidence was measured");
        assert!(!confidence.passed);
        assert_eq!(confidence.score, 0.0);
        assert_eq!(confidence.spans.len(), 1);
        assert_eq!(confidence.spans[0].text.trim(), "Sydney");
    }

    #[cfg(feature = "hallucination-spans")]
    struct MockChat;

    #[cfg(feature = "hallucination-spans")]
    #[async_trait::async_trait]
    impl lc_core::runnables::Runnable<Vec<Message>, lc_core::language_models::LLMResult> for MockChat {
        type Error = lc_providers::ProviderError;

        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_core::language_models::LLMResult, Self::Error> {
            lc_core::language_models::BaseChatModel::chat(self, input, config).await
        }
    }

    #[cfg(feature = "hallucination-spans")]
    #[async_trait::async_trait]
    impl
        lc_core::language_models::BaseLanguageModel<
            Vec<Message>,
            lc_core::language_models::LLMResult,
        > for MockChat
    {
        fn model_name(&self) -> &str {
            "mock-chat"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[cfg(feature = "hallucination-spans")]
    #[async_trait::async_trait]
    impl lc_core::language_models::BaseChatModel for MockChat {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<lc_core::runnables::RunnableConfig>,
        ) -> Result<lc_core::language_models::LLMResult, Self::Error> {
            Ok(lc_core::language_models::LLMResult {
                content: "fallback answer".to_string(),
                model: "mock-chat".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<lc_core::runnables::RunnableConfig>,
        ) -> Result<
            std::pin::Pin<
                Box<
                    dyn futures_util::Stream<
                            Item = Result<lc_core::language_models::StreamChunk, Self::Error>,
                        > + Send,
                >,
            >,
            Self::Error,
        > {
            Err(lc_providers::ProviderError::Config(
                "streaming not used".to_string(),
            ))
        }
    }

    #[cfg(feature = "hallucination-spans")]
    #[tokio::test]
    async fn query_with_confidence_without_logprob_model_returns_none() {
        let rag = RAGPipelineBuilder::new()
            .llm(MockChat)
            .retriever(crate::bm25::BM25Retriever::new())
            .build()
            .unwrap();
        rag.index_documents(vec![Document::new("Rust is a systems language")])
            .await
            .unwrap();

        let output = rag.query_with_confidence("Rust").await.unwrap();
        assert_eq!(output.answer, "fallback answer");
        assert!(output.confidence.is_none());
    }

    #[cfg(feature = "hallucination-spans")]
    #[tokio::test]
    async fn query_with_confidence_empty_logprobs_is_an_error() {
        use lc_core::language_models::LogprobResult;

        let rag = rag_with_logprobs(LogprobResult {
            content: "uninspected".to_string(),
            token_logprobs: Vec::new(),
            ..Default::default()
        });
        rag.index_documents(vec![Document::new("Rust is a systems language")])
            .await
            .unwrap();

        let error = rag.query_with_confidence("Rust").await.unwrap_err();
        assert!(error.to_string().contains("no token logprobs"), "{error}");
    }
}
