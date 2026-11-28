//! Chunk preprocessing (B6): contextual headers and proposition chunking.
//!
//! - [`ContextualHeaderTransformer`] prepends a deterministic header
//!   (title / section / source) to every chunk. Unlike full contextual
//!   retrieval it needs no model, so it is cheap and reproducible.
//! - [`PropositionChunker`] asks a chat model to rewrite a document as atomic
//!   propositions (self-contained statements), one document per proposition.
//!   It composes with any [`BaseChatModel`]; parsing accepts JSON
//!   (`{"propositions":[...]}`) or `<<<PROP>>>` delimiters.

use std::collections::HashMap;

use lc_core::language_models::BaseChatModel;
use lc_schema::Message;
use lc_vector_stores::Document;

use crate::retriever::RetrieverError;

/// Metadata key holding the header that was prepended.
pub const CONTEXTUAL_HEADER_KEY: &str = "contextual_header";

/// Header transformer configuration.
#[derive(Debug, Clone)]
pub struct ContextualHeaderConfig {
    /// Template with `{title}`, `{section}`, `{source}` placeholders.
    pub template: String,
}

impl Default for ContextualHeaderConfig {
    fn default() -> Self {
        Self {
            template: "{title} | {section} | {source}".to_string(),
        }
    }
}

impl ContextualHeaderConfig {
    /// Creates a configuration with the default template.
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the template.
    pub fn with_template(mut self, template: impl Into<String>) -> Self {
        self.template = template.into();
        self
    }
}

/// Deterministic chunk-header transformer.
#[derive(Debug, Clone)]
pub struct ContextualHeaderTransformer {
    config: ContextualHeaderConfig,
}

impl ContextualHeaderTransformer {
    /// Builds the transformer.
    pub fn new(config: ContextualHeaderConfig) -> Self {
        Self { config }
    }

    /// Header text for a document (empty fields collapse away).
    pub fn header(&self, document: &Document) -> String {
        let value = |key: &str| {
            document
                .metadata
                .get(key)
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let title = value("title");
        let section = value("section");
        let source = value("source");
        self.config
            .template
            .replace("{title}", &title)
            .replace("{section}", &section)
            .replace("{source}", &source)
            .split('|')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// Returns a copy with the header prepended (no-op when empty).
    pub fn transform(&self, document: &Document) -> Document {
        let header = self.header(document);
        if header.is_empty() {
            return document.clone();
        }
        let mut transformed = Document::new(format!("{header}\n\n{}", document.content));
        transformed.id = document.id.clone();
        transformed.metadata = document.metadata.clone();
        transformed
            .metadata
            .insert(CONTEXTUAL_HEADER_KEY.to_string(), header.into());
        transformed
    }

    /// Transforms a batch.
    pub fn transform_all(&self, documents: &[Document]) -> Vec<Document> {
        documents
            .iter()
            .map(|document| self.transform(document))
            .collect()
    }
}

impl Default for ContextualHeaderTransformer {
    fn default() -> Self {
        Self::new(ContextualHeaderConfig::default())
    }
}

// ── Proposition chunking ───────────────────────────────────────────────────

const DEFAULT_PROPOSITION_PROMPT: &str = r#"Rewrite the document below as atomic propositions. Each proposition must be a self-contained statement that makes sense without the rest of the document (resolve pronouns and add the subject). Reply with JSON only: {"propositions":["...","..."]}.

Document:
{document}

JSON:"#;

/// Proposition chunker over a chat model.
pub struct PropositionChunker<M: BaseChatModel> {
    llm: M,
    max_propositions: usize,
    prompt_template: String,
}

impl<M: BaseChatModel> PropositionChunker<M> {
    /// Creates a chunker with the default prompt.
    pub fn new(llm: M, max_propositions: usize) -> Self {
        Self {
            llm,
            max_propositions: max_propositions.max(1),
            prompt_template: DEFAULT_PROPOSITION_PROMPT.to_string(),
        }
    }

    /// Replaces the prompt template (`{document}` placeholder required).
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt_template = prompt.into();
        self
    }

    /// Splits one document into proposition documents.
    pub async fn chunk(&self, document: &Document) -> Result<Vec<Document>, RetrieverError> {
        let prompt = self
            .prompt_template
            .replace("{document}", &document.content);
        let result = self
            .llm
            .chat(vec![Message::human(prompt)], None)
            .await
            .map_err(|error| RetrieverError::LlmError(error.to_string()))?;
        let propositions = parse_propositions(&result.content).ok_or_else(|| {
            RetrieverError::LlmError(format!(
                "proposition output is unparseable: {}",
                result.content
            ))
        })?;
        Ok(propositions
            .into_iter()
            .take(self.max_propositions)
            .enumerate()
            .map(|(index, proposition)| {
                let mut metadata: HashMap<String, serde_json::Value> = document.metadata.clone();
                metadata.insert("proposition".to_string(), (index + 1).into());
                if let Some(source_id) = &document.id {
                    metadata.insert("parent_id".to_string(), source_id.clone().into());
                }
                Document {
                    content: proposition,
                    metadata,
                    id: document
                        .id
                        .as_ref()
                        .map(|id| format!("{id}:prop-{}", index + 1)),
                }
            })
            .collect())
    }

    /// Chunks a batch sequentially.
    pub async fn chunk_all(&self, documents: &[Document]) -> Result<Vec<Document>, RetrieverError> {
        let mut out = Vec::new();
        for document in documents {
            out.extend(self.chunk(document).await?);
        }
        Ok(out)
    }
}

/// Parses `{"propositions":[...]}` or repeated `<<<PROP>>>...<<<END_PROP>>>`.
pub fn parse_propositions(text: &str) -> Option<Vec<String>> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(items) = value.get("propositions").and_then(|value| value.as_array()) {
            let propositions: Vec<String> = items
                .iter()
                .filter_map(|value| value.as_str())
                .map(str::trim)
                .filter(|proposition| !proposition.is_empty())
                .map(str::to_string)
                .collect();
            if !propositions.is_empty() {
                return Some(propositions);
            }
        }
    }

    let mut propositions = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<<PROP>>>") {
        let after = &rest[start + "<<<PROP>>>".len()..];
        let end = after.find("<<<END_PROP>>>")?;
        let proposition = after[..end].trim();
        if !proposition.is_empty() {
            propositions.push(proposition.to_string());
        }
        rest = &after[end + "<<<END_PROP>>>".len()..];
    }
    if propositions.is_empty() {
        None
    } else {
        Some(propositions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::Stream;
    use lc_core::language_models::{BaseLanguageModel, LLMResult, StreamChunk};
    use lc_core::runnables::{Runnable, RunnableConfig};
    use lc_providers::ProviderError;
    use std::pin::Pin;

    #[derive(Clone)]
    struct MockModel {
        reply: String,
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockModel {
        type Error = ProviderError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: self.reply.clone(),
                model: "mock".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockModel {
        fn model_name(&self) -> &str {
            "mock"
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

    #[async_trait]
    impl BaseChatModel for MockModel {
        async fn chat(
            &self,
            messages: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, ProviderError> {
            <Self as Runnable<Vec<Message>, LLMResult>>::invoke(self, messages, config).await
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<
            Pin<Box<dyn Stream<Item = Result<StreamChunk, ProviderError>> + Send>>,
            ProviderError,
        > {
            Err(ProviderError::Config("no stream".to_string()))
        }
    }

    #[test]
    fn headers_collapse_missing_fields() {
        let transformer = ContextualHeaderTransformer::default();
        let document = Document::new("body").with_metadata("title", "Rust");
        assert_eq!(transformer.header(&document), "Rust");
        let transformed = transformer.transform(&document);
        assert!(transformed.content.starts_with(
            "Rust

"
        ));
        assert_eq!(
            transformed.metadata[CONTEXTUAL_HEADER_KEY].as_str(),
            Some("Rust")
        );
    }

    #[test]
    fn propositions_parse_json_and_delimiters() {
        assert_eq!(
            parse_propositions(r#"{"propositions":["a","b"]}"#),
            Some(vec!["a".into(), "b".into()])
        );
        assert_eq!(
            parse_propositions("<<<PROP>>>one<<<END_PROP>>><<<PROP>>>two<<<END_PROP>>>"),
            Some(vec!["one".into(), "two".into()])
        );
        assert!(parse_propositions("nothing").is_none());
    }

    #[tokio::test]
    async fn proposition_chunker_builds_documents() {
        let chunker = PropositionChunker::new(
            MockModel {
                reply: r#"{"propositions":["Rust is memory safe.","Rust has no GC."]}"#.to_string(),
            },
            8,
        );
        let document = Document::new("Rust is memory safe and has no GC.")
            .with_id("doc-1")
            .with_metadata("title", "Rust");
        let chunks = chunker.chunk(&document).await.unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1].id.as_deref(), Some("doc-1:prop-2"));
        assert_eq!(chunks[0].metadata["parent_id"], "doc-1");
        assert_eq!(chunks[0].metadata["title"], "Rust");
    }

    #[tokio::test]
    async fn unparseable_propositions_error() {
        let chunker = PropositionChunker::new(
            MockModel {
                reply: "no propositions here".to_string(),
            },
            4,
        );
        let error = chunker.chunk(&Document::new("text")).await.unwrap_err();
        assert!(error.to_string().contains("unparseable"), "{error}");
    }
}
