// lc-rag/src/compression.rs
//! Context compression (RAG-03).
//!
//! [`CompressionRetriever`] wraps any [`RetrieverTrait`] and post-processes the
//! retrieved documents through a [`ContextCompressor`]. Compression shrinks the
//! context handed to the generator without changing *which* documents were
//! recalled, so it composes with every existing retriever (vector, BM25,
//! hybrid, multi-query, …).
//!
//! Two compressors ship in this module:
//!
//! - [`LlmCompressor`] — asks a chat model to either extract the query-relevant
//!   sentences verbatim ([`CompressionMode::Extractive`]) or summarize the
//!   document with an eye on the query ([`CompressionMode::Abstractive`]).
//! - [`NoopCompressor`] — deterministic pass-through, useful as a default and
//!   for tests.
//!
//! Both preserve each document's `id` and `metadata` (source, page, …); only
//! `content` is replaced. A compressor that returns a document set of the same
//! length keeps the original retrieval scores (positionally); otherwise scores
//! are re-attached by document id, then by content, and finally default to
//! `0.0`.

use async_trait::async_trait;
use lc_core::language_models::BaseChatModel;
use lc_prompts::PromptTemplate;
use lc_providers::ProviderError;
use lc_schema::Message;
use lc_vector_stores::{Document, SearchResult};
use std::collections::HashMap;
use std::sync::Arc;

use crate::retriever::{RetrieverError, RetrieverTrait};

/// Post-retrieval context compressor.
///
/// Implementations receive the documents recalled for `query` and return a
/// (usually smaller) set. They must keep source metadata on the documents they
/// keep or rewrite, so downstream citation stays correct.
#[async_trait]
pub trait ContextCompressor: Send + Sync {
    /// Compresses `documents` with respect to `query`.
    async fn compress(
        &self,
        query: &str,
        documents: Vec<Document>,
    ) -> Result<Vec<Document>, RetrieverError>;
}

/// Compression strategy used by [`LlmCompressor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompressionMode {
    /// Keep only the sentences that are relevant to the query, verbatim.
    #[default]
    Extractive,

    /// Rewrite/summarize the document, keeping only query-relevant content.
    Abstractive,
}

const DEFAULT_EXTRACTIVE_PROMPT: &str = r#"You are compressing retrieved context for a question-answering system. Keep only the sentences from the document below that are relevant to the question. Reproduce the kept sentences verbatim, in their original order, separated by spaces. Do not add commentary, headers, or quotes. If nothing is relevant, return an empty string.

Question:
{query}

Document:
{document}

Compressed document:"#;

const DEFAULT_ABSTRACTIVE_PROMPT: &str = r#"You are compressing retrieved context for a question-answering system. Summarize the document below, keeping only the information relevant to the question. Answer with the summary only — no preamble, no quotes. If nothing is relevant, return an empty string.

Question:
{query}

Document:
{document}

Summary:"#;

/// LLM-backed compressor.
///
/// One chat completion per document. The default prompt is extractive; call
/// [`Self::with_mode`] to switch to abstractive, or [`Self::with_prompt`] to
/// supply a custom template using the `{query}` and `{document}` placeholders.
///
/// An empty model response keeps the original content rather than dropping the
/// document — retrieval already decided the document is a candidate, and a
/// terse/refusing model must not silently erase context.
pub struct LlmCompressor {
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    mode: CompressionMode,
    prompt_template: Option<String>,
}

impl LlmCompressor {
    /// Creates an extractive compressor from any [`BaseChatModel`].
    pub fn new<L>(llm: L) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self::new_arc(lc_providers::wrap_chat_model(llm))
    }

    /// Creates a compressor from an already-wrapped chat model.
    pub fn new_arc(llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>) -> Self {
        Self {
            llm,
            mode: CompressionMode::Extractive,
            prompt_template: None,
        }
    }

    /// Sets the compression mode (default: [`CompressionMode::Extractive`]).
    pub fn with_mode(mut self, mode: CompressionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets a custom prompt template.
    ///
    /// The template must contain `{query}` and `{document}`. When both are
    /// missing the prompt cannot carry the chunk, so the default prompt for the
    /// current mode is used instead.
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        let prompt = prompt.into();
        if prompt.contains("{query}") && prompt.contains("{document}") {
            self.prompt_template = Some(prompt);
        }
        self
    }

    /// The active prompt for the configured mode.
    fn prompt(&self) -> &str {
        self.prompt_template.as_deref().unwrap_or(match self.mode {
            CompressionMode::Extractive => DEFAULT_EXTRACTIVE_PROMPT,
            CompressionMode::Abstractive => DEFAULT_ABSTRACTIVE_PROMPT,
        })
    }

    /// Renders the prompt for one document, falling back to plain string
    /// replacement if template formatting rejects the variables.
    fn render_prompt(&self, query: &str, content: &str) -> String {
        let template = PromptTemplate::new(self.prompt());
        let mut vars: HashMap<&str, &str> = HashMap::new();
        vars.insert("query", query);
        vars.insert("document", content);
        template.format(&vars).unwrap_or_else(|_| {
            self.prompt()
                .replace("{query}", query)
                .replace("{document}", content)
        })
    }
}

#[async_trait]
impl ContextCompressor for LlmCompressor {
    async fn compress(
        &self,
        query: &str,
        documents: Vec<Document>,
    ) -> Result<Vec<Document>, RetrieverError> {
        let mut compressed = Vec::with_capacity(documents.len());

        for document in documents {
            let prompt = self.render_prompt(query, &document.content);
            let response = self
                .llm
                .invoke(vec![Message::human(prompt)], None)
                .await
                .map_err(|e| RetrieverError::LlmError(e.to_string()))?;

            let mut result = document;
            let text = response.content.trim();
            // Preserve the original on an empty response: never drop a document
            // because the model produced nothing.
            if !text.is_empty() {
                result.content = text.to_string();
            }
            compressed.push(result);
        }

        Ok(compressed)
    }
}

/// Deterministic pass-through compressor.
///
/// Returns the documents unchanged. Useful as an explicit default and as a
/// reference implementation for the trait.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopCompressor;

#[async_trait]
impl ContextCompressor for NoopCompressor {
    async fn compress(
        &self,
        _query: &str,
        documents: Vec<Document>,
    ) -> Result<Vec<Document>, RetrieverError> {
        Ok(documents)
    }
}

/// Retriever that compresses what the inner retriever returns.
///
/// `retrieve` compresses the plain document list; `retrieve_with_scores`
/// compresses the documents and re-attaches retrieval scores so the caller can
/// still rank the compressed output.
pub struct CompressionRetriever {
    retriever: Arc<dyn RetrieverTrait>,
    compressor: Arc<dyn ContextCompressor>,
}

impl CompressionRetriever {
    /// Wraps `retriever`, compressing every result through `compressor`.
    pub fn new(retriever: Arc<dyn RetrieverTrait>, compressor: Arc<dyn ContextCompressor>) -> Self {
        Self {
            retriever,
            compressor,
        }
    }

    /// Wraps `retriever` with a pass-through compressor.
    pub fn with_noop(retriever: Arc<dyn RetrieverTrait>) -> Self {
        Self::new(retriever, Arc::new(NoopCompressor))
    }

    /// Returns the inner retriever.
    pub fn inner(&self) -> &Arc<dyn RetrieverTrait> {
        &self.retriever
    }
}

#[async_trait]
impl RetrieverTrait for CompressionRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        let documents = self.retriever.retrieve(query, k).await?;
        self.compressor.compress(query, documents).await
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        let original = self.retriever.retrieve_with_scores(query, k).await?;

        let mut score_by_id: HashMap<String, f32> = HashMap::new();
        let mut score_by_content: HashMap<String, f32> = HashMap::new();
        for result in &original {
            if let Some(id) = &result.document.id {
                // Keep the best score if the same id appears twice.
                score_by_id
                    .entry(id.clone())
                    .and_modify(|s| *s = s.max(result.score))
                    .or_insert(result.score);
            }
            score_by_content
                .entry(result.document.content.clone())
                .and_modify(|s| *s = s.max(result.score))
                .or_insert(result.score);
        }

        let documents: Vec<Document> = original
            .iter()
            .map(|result| result.document.clone())
            .collect();
        let same_length = documents.len();
        let compressed = self.compressor.compress(query, documents).await?;
        let positional = compressed.len() == same_length;

        let scored = compressed
            .into_iter()
            .enumerate()
            .map(|(idx, document)| {
                // FA-90: an equal-length result is positionally aligned by contract,
                // so use the original per-index score first. Consulting a content
                // map first collapsed duplicate/ID-less documents to one score (the
                // max), which silently rewrote the inner retriever's ranking.
                let score = if positional {
                    original[idx].score
                } else {
                    document
                        .id
                        .as_ref()
                        .and_then(|id| score_by_id.get(id).copied())
                        .or_else(|| score_by_content.get(&document.content).copied())
                        .unwrap_or(0.0)
                };
                SearchResult { document, score }
            })
            .collect();

        Ok(scored)
    }

    async fn add_documents(&self, documents: Vec<Document>) -> Result<(), RetrieverError> {
        self.retriever.add_documents(documents).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retriever::SimilarityRetriever;
    use lc_embeddings::MockEmbeddings;
    use lc_vector_stores::InMemoryVectorStore;

    /// A deterministic "LLM" is overkill here; the no-op path already proves the
    /// wrapper preserves metadata and scores end to end.
    #[tokio::test]
    async fn compression_retriever_preserves_metadata_and_scores() {
        let store = Arc::new(InMemoryVectorStore::new());
        let embeddings = Arc::new(MockEmbeddings::new(64));
        let inner = Arc::new(SimilarityRetriever::new(store, embeddings));
        inner
            .add_documents(vec![
                Document::new("Rust is a systems language").with_metadata("source", "a.md"),
                Document::new("Python is a scripting language").with_metadata("source", "b.md"),
            ])
            .await
            .unwrap();

        let retriever = CompressionRetriever::with_noop(inner);
        let results = retriever.retrieve_with_scores("language", 2).await.unwrap();

        assert_eq!(results.len(), 2);
        for result in &results {
            assert!(result.document.metadata.contains_key("source"));
        }
        assert!(results[0].score >= results[1].score);
    }

    #[tokio::test]
    async fn noop_compressor_is_identity() {
        let docs = vec![Document::new("keep me").with_metadata("source", "x")];
        let out = NoopCompressor.compress("q", docs).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].content, "keep me");
        assert!(out[0].metadata.contains_key("source"));
    }

    /// Inner retriever returning two ID-less documents with identical content but
    /// different scores — the FA-90 trigger.
    struct DuplicateContentRetriever;

    #[async_trait::async_trait]
    impl RetrieverTrait for DuplicateContentRetriever {
        async fn retrieve(&self, _query: &str, _k: usize) -> Result<Vec<Document>, RetrieverError> {
            Ok(vec![
                Document::new("same content"),
                Document::new("same content"),
            ])
        }

        async fn retrieve_with_scores(
            &self,
            _query: &str,
            _k: usize,
        ) -> Result<Vec<SearchResult>, RetrieverError> {
            Ok(vec![
                SearchResult {
                    document: Document::new("same content"),
                    score: 0.9,
                },
                SearchResult {
                    document: Document::new("same content"),
                    score: 0.1,
                },
            ])
        }

        async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
            Ok(())
        }
    }

    /// FA-90: with equal-length (pass-through) compression, scores stay aligned by
    /// document position; duplicate identical content must not collapse both
    /// documents to the maximum score.
    #[tokio::test]
    async fn duplicate_identical_content_keeps_per_document_scores() {
        let retriever = CompressionRetriever::with_noop(Arc::new(DuplicateContentRetriever));
        let results = retriever.retrieve_with_scores("q", 2).await.unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].score, 0.9, "first document keeps its own score");
        assert_eq!(results[1].score, 0.1, "second document keeps its own score");
    }
}
