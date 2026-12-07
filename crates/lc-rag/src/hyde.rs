// src/retrieval/hyde.rs
//! HyDE (Hypothetical Document Embedding) Retriever implementation
//!
//! Uses an LLM to generate a hypothetical document, then retrieves with that hypothetical
//! document, improving retrieval recall and precision.

use lc_core::language_models::BaseChatModel;
use lc_prompts::PromptTemplate;
use lc_providers::ProviderError;
use lc_schema::Message;
use lc_vector_stores::{Document, SearchResult};

use crate::retriever::RetrieverTrait;
use std::collections::HashSet;
use std::sync::Arc;

/// HyDE error type
#[derive(Debug)]
#[non_exhaustive]
pub enum HyDEError {
    /// LLM call error
    LLMError(String),
    /// Embedding error
    EmbeddingError(String),
    /// Base retriever error
    RetrieverError(String),
}

impl std::fmt::Display for HyDEError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HyDEError::LLMError(msg) => write!(f, "LLM error: {}", msg),
            HyDEError::EmbeddingError(msg) => write!(f, "embedding error: {}", msg),
            HyDEError::RetrieverError(msg) => write!(f, "retrieval error: {}", msg),
        }
    }
}

impl std::error::Error for HyDEError {}

/// HyDE configuration
pub struct HyDEConfig {
    /// Prompt used to generate the hypothetical document
    pub prompt_template: String,

    /// Number of documents to retrieve
    pub k: usize,

    /// Whether to include the original query results
    pub include_original_query: bool,
}

impl Default for HyDEConfig {
    fn default() -> Self {
        Self {
            prompt_template: DEFAULT_HYDE_PROMPT.to_string(),
            k: 5,
            include_original_query: true,
        }
    }
}

impl HyDEConfig {
    /// Creates a `HyDEConfig` with default configuration
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of documents to retrieve
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Sets the prompt template used to generate the hypothetical document
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt_template = prompt.into();
        self
    }

    /// Sets whether to include the original query results
    pub fn with_include_original_query(mut self, include: bool) -> Self {
        self.include_original_query = include;
        self
    }
}

const DEFAULT_HYDE_PROMPT: &str = r#"Please write a passage to answer the question.

Question: {question}

Passage:"#;

/// HyDE Retriever
///
/// Workflow:
/// 1. The user asks a question
/// 2. The LLM generates a hypothetical document (an ideal answer)
/// 3. The hypothetical document is embedded
/// 4. The hypothetical document vector retrieves real documents
/// 5. Returns the relevant documents
pub struct HyDERetriever {
    /// The LLM used to generate the hypothetical document
    ///
    /// P0-3: no longer hardcodes `OpenAIChat`; accepts any LLM implementing `BaseChatModel`.
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    base_retriever: Arc<dyn RetrieverTrait>,
    config: HyDEConfig,
}

impl HyDERetriever {
    /// Creates a HyDERetriever (accepting any LLM implementing `BaseChatModel`)
    ///
    /// P0-3: removes the dead `_embeddings` parameter — embedding the hypothetical document
    /// is handled internally by the `base_retriever`, so no external Embeddings is needed.
    pub fn new<L>(llm: L, base_retriever: Arc<dyn RetrieverTrait>) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self {
            llm: lc_providers::wrap_chat_model(llm),
            base_retriever,
            config: HyDEConfig::default(),
        }
    }

    /// P0-3: builds from an already-wrapped `Arc<dyn BaseChatModel<Error = ProviderError>>`
    pub fn new_arc(
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
        base_retriever: Arc<dyn RetrieverTrait>,
    ) -> Self {
        Self {
            llm,
            base_retriever,
            config: HyDEConfig::default(),
        }
    }

    /// Sets the HyDE configuration
    pub fn with_config(mut self, config: HyDEConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets the number of documents to retrieve
    pub fn with_k(mut self, k: usize) -> Self {
        self.config.k = k;
        self
    }

    /// Sets whether to include the original query results
    pub fn with_include_original_query(mut self, include: bool) -> Self {
        self.config.include_original_query = include;
        self
    }

    async fn generate_hypothetical_document(&self, query: &str) -> Result<String, HyDEError> {
        let template = PromptTemplate::new(&self.config.prompt_template);
        let mut vars = std::collections::HashMap::new();
        vars.insert("question", query);
        let prompt = template
            .format(&vars)
            .unwrap_or_else(|_| self.config.prompt_template.clone());

        let messages = vec![Message::human(prompt)];

        let response = self
            .llm
            .invoke(messages, None)
            .await
            .map_err(|e| HyDEError::LLMError(e.to_string()))?;

        Ok(response.content)
    }

    /// Retrieves documents via the HyDE flow: generates a hypothetical document first, then retrieves and merges deduped results
    pub async fn retrieve(&self, query: &str) -> Result<Vec<Document>, HyDEError> {
        // §3.2 consistency: reuse `retrieve_with_scores`' score-sorted, deduped
        // merge so both API shapes return the same relevance order and magnitude.
        // The bare variant previously returned the hyde-list-then-query-list
        // (unsorted) union while the scored variant sorted by score — two shapes
        // of the same query disagreed. No extra LLM call: the hypothetical
        // document is generated once inside `retrieve_with_scores`.
        let scored = self.retrieve_with_scores(query).await?;
        Ok(scored.into_iter().map(|r| r.document).collect())
    }

    /// Retrieves documents with scores (HyDE flow)
    pub async fn retrieve_with_scores(&self, query: &str) -> Result<Vec<SearchResult>, HyDEError> {
        let hyde_doc = self.generate_hypothetical_document(query).await?;

        let mut all_results: Vec<SearchResult> = Vec::new();
        let mut seen_content: HashSet<String> = HashSet::new();

        let hyde_results = self
            .base_retriever
            .retrieve_with_scores(&hyde_doc, self.config.k)
            .await
            .map_err(|e| HyDEError::RetrieverError(e.to_string()))?;

        for r in &hyde_results {
            seen_content.insert(r.document.content.clone());
        }
        all_results.extend(hyde_results);

        if self.config.include_original_query {
            let query_results = self
                .base_retriever
                .retrieve_with_scores(query, self.config.k)
                .await
                .map_err(|e| HyDEError::RetrieverError(e.to_string()))?;

            for result in query_results {
                if seen_content.insert(result.document.content.clone()) {
                    all_results.push(result);
                }
            }
        }

        all_results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // FA-87: merging the hypothetical-document results with the original-query
        // results can yield up to 2k documents; `k` is the documented number to
        // retrieve, so keep only the top-k by score (stable sort → deterministic).
        all_results.truncate(self.config.k);

        Ok(all_results)
    }

    /// Returns the LLM-generated hypothetical document (without retrieving)
    pub async fn get_hypothetical_document(&self, query: &str) -> Result<String, HyDEError> {
        self.generate_hypothetical_document(query).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::retriever::{RetrieverError, RetrieverTrait};
    use async_trait::async_trait;
    use futures_util::Stream;
    use lc_core::language_models::{BaseLanguageModel, LLMResult, StreamChunk};
    use lc_core::runnables::{Runnable, RunnableConfig};
    use std::pin::Pin;

    /// Fixed-reply chat model; the hypothetical document is irrelevant to the
    /// merge/truncate assertion, only that generation succeeds.
    struct MockChat;

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockChat {
        type Error = ProviderError;
        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: "hypothetical passage".to_string(),
                model: "mock".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockChat {
        fn model_name(&self) -> &str {
            "mock"
        }
        fn get_num_tokens(&self, t: &str) -> usize {
            t.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for MockChat {
        async fn chat(
            &self,
            messages: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            <Self as Runnable<Vec<Message>, LLMResult>>::invoke(self, messages, config).await
        }
        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            Err(ProviderError::Config("no stream".to_string()))
        }
    }

    /// Returns disjoint result sets for the hypothetical document vs the original
    /// query, each exactly `k` long — the FA-87 trigger for a 2k merge.
    struct SplitRetriever;

    #[async_trait]
    impl RetrieverTrait for SplitRetriever {
        async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
            Ok(self
                .retrieve_with_scores(query, k)
                .await?
                .into_iter()
                .map(|r| r.document)
                .collect())
        }

        async fn retrieve_with_scores(
            &self,
            query: &str,
            k: usize,
        ) -> Result<Vec<SearchResult>, RetrieverError> {
            let hits: Vec<(&str, f32)> = if query == "query" {
                vec![("query-0", 0.90), ("query-1", 0.80)]
            } else {
                vec![("hyde-0", 0.95), ("hyde-1", 0.70)]
            };
            Ok(hits
                .into_iter()
                .take(k)
                .map(|(content, score)| SearchResult {
                    document: Document::new(content),
                    score,
                })
                .collect())
        }

        async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
            Ok(())
        }
    }

    /// FA-87: HyDE merges hypothetical-document hits with original-query hits
    /// (up to 2k) and must return at most the configured k, highest score first.
    #[tokio::test]
    async fn retrieve_with_scores_truncates_merged_results_to_k() {
        let retriever = HyDERetriever::new(MockChat, Arc::new(SplitRetriever)).with_k(2);

        let results = retriever.retrieve_with_scores("query").await.unwrap();
        assert_eq!(results.len(), 2, "merged HyDE + query results must honor k");
        assert_eq!(results[0].document.content, "hyde-0");
        assert_eq!(results[1].document.content, "query-0");

        // The document-only API shares the same truncated, score-sorted merge.
        let docs = retriever.retrieve("query").await.unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].content, "hyde-0");
    }

    #[test]
    fn test_hyde_config_default() {
        let config = HyDEConfig::default();

        assert_eq!(config.k, 5);
        assert!(config.include_original_query);
        assert!(config.prompt_template.contains("{question}"));
    }

    #[test]
    fn test_hyde_config_custom() {
        let config = HyDEConfig::new()
            .with_k(10)
            .with_include_original_query(false);

        assert_eq!(config.k, 10);
        assert!(!config.include_original_query);
    }

    #[test]
    fn test_hyde_config_prompt() {
        let custom_prompt = "Answer this: {question}".to_string();
        let config = HyDEConfig::new().with_prompt(custom_prompt.clone());

        assert!(config.prompt_template.contains("{question}"));
    }
}
