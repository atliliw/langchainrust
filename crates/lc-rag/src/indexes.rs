//! Alternative index structures (B5).
//!
//! - [`SummaryIndex`] — a short extractive summary per document; retrieval
//!   matches the summary and returns the original document.
//! - [`KeywordTableIndex`] — an inverted keyword table; queries hit keywords
//!   and rank documents by the number of matching terms.
//! - [`HierarchicalNodeIndex`] — paragraphs (leaves) under document nodes;
//!   retrieval returns matched leaves plus their parent document.
//!
//! All three are lexical (crate tokenizer + BM25), so they run offline without
//! embeddings.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;

use crate::bm25::{bm25_score, compute_idf, BM25Params, Tokenizer};
use crate::retriever::{RetrieverError, RetrieverTrait};
use lc_vector_stores::{Document, SearchResult};

// ── shared lexical scoring ─────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct LexicalScorer {
    terms: Vec<HashMap<String, usize>>,
    lengths: Vec<usize>,
    avgdl: f64,
    idf: HashMap<String, f64>,
}

impl LexicalScorer {
    fn build(texts: &[String]) -> Self {
        let tokenizer = Tokenizer::new();
        let mut terms = Vec::with_capacity(texts.len());
        let mut lengths = Vec::with_capacity(texts.len());
        let mut document_freq: HashMap<String, usize> = HashMap::new();
        for text in texts {
            let tokens = tokenizer.tokenize(text);
            let mut freqs: HashMap<String, usize> = HashMap::new();
            for token in &tokens {
                *freqs.entry(token.clone()).or_insert(0) += 1;
            }
            for term in freqs.keys() {
                *document_freq.entry(term.clone()).or_insert(0) += 1;
            }
            lengths.push(tokens.len());
            terms.push(freqs);
        }
        let total = texts.len();
        let idf = document_freq
            .into_iter()
            .map(|(term, count)| (term, compute_idf(count, total)))
            .collect();
        let avgdl = if total == 0 {
            0.0
        } else {
            lengths.iter().sum::<usize>() as f64 / total as f64
        };
        Self {
            terms,
            lengths,
            avgdl,
            idf,
        }
    }

    fn score(&self, query_tokens: &[String], index: usize) -> f32 {
        if index >= self.terms.len() || query_tokens.is_empty() {
            return 0.0;
        }
        bm25_score(
            query_tokens,
            &self.terms[index],
            self.lengths[index],
            self.avgdl,
            &self.idf,
            &BM25Params::default(),
        ) as f32
    }
}

fn ranked(mut scored: Vec<(usize, f32)>, k: usize) -> Vec<(usize, f32)> {
    scored.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.0.cmp(&right.0))
    });
    scored.truncate(k);
    scored
}

fn unsupported(name: &str) -> RetrieverError {
    RetrieverError::OperationNotSupported(format!(
        "{name} is immutable; rebuild the index instead of adding documents"
    ))
}

// ── Summary index ──────────────────────────────────────────────────────────

/// Summary index configuration.
#[derive(Debug, Clone, Copy)]
pub struct SummaryIndexConfig {
    /// Words kept in each extractive summary (at least 1).
    pub max_summary_words: usize,
}

impl Default for SummaryIndexConfig {
    fn default() -> Self {
        Self {
            max_summary_words: 64,
        }
    }
}

/// Extractive summary index.
#[derive(Debug, Clone)]
pub struct SummaryIndex {
    documents: Vec<Document>,
    summaries: Vec<String>,
    scorer: LexicalScorer,
}

impl SummaryIndex {
    /// Builds one summary per document (title + first N words).
    pub fn build(documents: Vec<Document>, config: SummaryIndexConfig) -> Self {
        let max = config.max_summary_words.max(1);
        let summaries: Vec<String> = documents
            .iter()
            .map(|document| {
                let title = document
                    .metadata
                    .get("title")
                    .and_then(|value| value.as_str())
                    .unwrap_or("");
                let body: String = document
                    .content
                    .split_whitespace()
                    .take(max)
                    .collect::<Vec<_>>()
                    .join(" ");
                if title.is_empty() {
                    body
                } else {
                    format!("{title}. {body}")
                }
            })
            .collect();
        let scorer = LexicalScorer::build(&summaries);
        Self {
            documents,
            summaries,
            scorer,
        }
    }

    /// Documents behind the index.
    pub fn documents(&self) -> &[Document] {
        &self.documents
    }

    /// Extractive summaries, in document order.
    pub fn summaries(&self) -> &[String] {
        &self.summaries
    }

    /// Scores summaries and returns the source documents.
    pub fn search(&self, query: &str, k: usize) -> Vec<SearchResult> {
        let tokenizer = Tokenizer::new();
        let tokens = tokenizer.tokenize(query);
        let scored: Vec<(usize, f32)> = (0..self.documents.len())
            .map(|index| (index, self.scorer.score(&tokens, index)))
            .filter(|(_, score)| *score > 0.0)
            .collect();
        ranked(scored, k)
            .into_iter()
            .map(|(index, score)| SearchResult {
                document: self.documents[index].clone(),
                score,
            })
            .collect()
    }
}

/// Retriever over a [`SummaryIndex`].
pub struct SummaryRetriever {
    index: Arc<SummaryIndex>,
}

impl SummaryRetriever {
    /// Wraps a built index.
    pub fn new(index: Arc<SummaryIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl RetrieverTrait for SummaryRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self
            .index
            .search(query, k)
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        Ok(self.index.search(query, k))
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Err(unsupported("SummaryIndex"))
    }
}

// ── Keyword table index ────────────────────────────────────────────────────

/// Keyword-table index configuration.
#[derive(Debug, Clone, Copy)]
pub struct KeywordTableConfig {
    /// Keywords kept per document (at least 1).
    pub keywords_per_document: usize,
}

impl Default for KeywordTableConfig {
    fn default() -> Self {
        Self {
            keywords_per_document: 12,
        }
    }
}

/// Inverted keyword table.
#[derive(Debug, Clone)]
pub struct KeywordTableIndex {
    documents: Vec<Document>,
    table: HashMap<String, Vec<usize>>,
}

impl KeywordTableIndex {
    /// Builds the table from the highest-frequency terms per document.
    pub fn build(documents: Vec<Document>, config: KeywordTableConfig) -> Self {
        let tokenizer = Tokenizer::new();
        let per_doc = config.keywords_per_document.max(1);
        let mut table: HashMap<String, Vec<usize>> = HashMap::new();
        for (index, document) in documents.iter().enumerate() {
            let mut freqs: HashMap<String, usize> = HashMap::new();
            for token in tokenizer.tokenize(&document.content) {
                *freqs.entry(token).or_insert(0) += 1;
            }
            let mut terms: Vec<(String, usize)> = freqs.into_iter().collect();
            terms.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
            for (term, _) in terms.into_iter().take(per_doc) {
                table.entry(term).or_default().push(index);
            }
        }
        Self { documents, table }
    }

    /// Keyword → document indexes.
    pub fn table(&self) -> &HashMap<String, Vec<usize>> {
        &self.table
    }

    /// Documents ranked by the number of matching keywords.
    pub fn search(&self, query: &str, k: usize) -> Vec<SearchResult> {
        let tokenizer = Tokenizer::new();
        let tokens: HashSet<String> = tokenizer.tokenize(query).into_iter().collect();
        let mut hits: HashMap<usize, usize> = HashMap::new();
        for token in tokens {
            if let Some(documents) = self.table.get(&token) {
                for index in documents {
                    *hits.entry(*index).or_insert(0) += 1;
                }
            }
        }
        let mut scored: Vec<(usize, f32)> = hits
            .into_iter()
            .map(|(index, count)| (index, count as f32))
            .collect();
        scored.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        scored.truncate(k);
        scored
            .into_iter()
            .map(|(index, score)| SearchResult {
                document: self.documents[index].clone(),
                score,
            })
            .collect()
    }
}

/// Retriever over a [`KeywordTableIndex`].
pub struct KeywordTableRetriever {
    index: Arc<KeywordTableIndex>,
}

impl KeywordTableRetriever {
    /// Wraps a built index.
    pub fn new(index: Arc<KeywordTableIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl RetrieverTrait for KeywordTableRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self
            .index
            .search(query, k)
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        Ok(self.index.search(query, k))
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Err(unsupported("KeywordTableIndex"))
    }
}

// ── Hierarchical node index ────────────────────────────────────────────────

/// One node in the hierarchy: paragraphs (level 0) under documents (level 1).
#[derive(Debug, Clone)]
pub struct HierarchicalNode {
    /// Node id.
    pub id: usize,
    /// 0 = paragraph, 1 = document.
    pub level: usize,
    /// Parent node id (document nodes have none).
    pub parent: Option<usize>,
    /// Node text.
    pub content: String,
    /// Source document index (leaves inherit their document's index).
    pub document: usize,
}

/// Hierarchical paragraph/document index.
#[derive(Debug, Clone)]
pub struct HierarchicalNodeIndex {
    nodes: Vec<HierarchicalNode>,
    documents: Vec<Document>,
    scorer: LexicalScorer,
}

impl HierarchicalNodeIndex {
    /// Builds paragraph leaves under one parent per document.
    pub fn build(documents: Vec<Document>) -> Self {
        let mut nodes: Vec<HierarchicalNode> = Vec::new();
        for (document_index, document) in documents.iter().enumerate() {
            let parent_id = nodes.len();
            nodes.push(HierarchicalNode {
                id: parent_id,
                level: 1,
                parent: None,
                content: document.content.clone(),
                document: document_index,
            });
            for paragraph in document
                .content
                .split("\n\n")
                .map(str::trim)
                .filter(|paragraph| !paragraph.is_empty())
            {
                let id = nodes.len();
                nodes.push(HierarchicalNode {
                    id,
                    level: 0,
                    parent: Some(parent_id),
                    content: paragraph.to_string(),
                    document: document_index,
                });
            }
        }
        let texts: Vec<String> = nodes.iter().map(|node| node.content.clone()).collect();
        let scorer = LexicalScorer::build(&texts);
        Self {
            nodes,
            documents,
            scorer,
        }
    }

    /// All nodes, parents before their children.
    pub fn nodes(&self) -> &[HierarchicalNode] {
        &self.nodes
    }

    /// Scores every node; matched leaves also return their parent document.
    pub fn search(&self, query: &str, k: usize) -> Vec<SearchResult> {
        let tokenizer = Tokenizer::new();
        let tokens = tokenizer.tokenize(query);
        let scored: Vec<(usize, f32)> = self
            .nodes
            .iter()
            .map(|node| (node.id, self.scorer.score(&tokens, node.id)))
            .filter(|(_, score)| *score > 0.0)
            .collect();
        let mut results: Vec<SearchResult> = Vec::new();
        let mut seen_documents: HashSet<usize> = HashSet::new();
        for (node_id, score) in ranked(scored, k) {
            let node = &self.nodes[node_id];
            results.push(SearchResult {
                document: self.documents[node.document].clone(),
                score,
            });
            if let Some(parent_id) = node.parent {
                let parent = &self.nodes[parent_id];
                if seen_documents.insert(parent.document) {
                    results.push(SearchResult {
                        document: self.documents[parent.document].clone(),
                        score: score * 0.5,
                    });
                }
            }
        }
        results
    }
}

/// Retriever over a [`HierarchicalNodeIndex`].
pub struct HierarchicalNodeRetriever {
    index: Arc<HierarchicalNodeIndex>,
}

impl HierarchicalNodeRetriever {
    /// Wraps a built index.
    pub fn new(index: Arc<HierarchicalNodeIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl RetrieverTrait for HierarchicalNodeRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self
            .index
            .search(query, k)
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        Ok(self.index.search(query, k))
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Err(unsupported("HierarchicalNodeIndex"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<Document> {
        vec![
            Document::new("rust ownership gives memory safety")
                .with_id("d1")
                .with_metadata("title", "Rust memory"),
            Document::new("python pandas handles tables").with_id("d2"),
            Document::new("rust borrow checker enforces lifetimes").with_id("d3"),
        ]
    }

    #[test]
    fn summary_index_matches_summaries_and_returns_documents() {
        let index = SummaryIndex::build(corpus(), SummaryIndexConfig::default());
        assert_eq!(
            index.summaries()[0],
            "Rust memory. rust ownership gives memory safety"
        );
        let results = index.search("memory safety", 2);
        assert_eq!(results[0].document.id.as_deref(), Some("d1"));
    }

    #[test]
    fn keyword_table_ranks_by_matching_keywords() {
        let index = KeywordTableIndex::build(corpus(), KeywordTableConfig::default());
        assert!(index.table().contains_key("rust"));
        let results = index.search("rust lifetimes", 2);
        assert_eq!(results[0].document.id.as_deref(), Some("d3"));
        assert_eq!(results[1].document.id.as_deref(), Some("d1"));
    }

    #[test]
    fn hierarchical_index_returns_leaf_and_parent_document() {
        let documents = vec![
            Document::new("Rust ownership.\n\nBorrow checker.\n\nPython pandas.").with_id("mixed"),
        ];
        let index = HierarchicalNodeIndex::build(documents);
        assert!(index.nodes().iter().any(|node| node.level == 0));
        assert!(index.nodes().iter().any(|node| node.level == 1));
        let results = index.search("borrow checker", 2);
        assert!(results.len() >= 2, "leaf + parent expected");
        assert_eq!(results[0].document.id.as_deref(), Some("mixed"));
    }

    #[tokio::test]
    async fn retrievers_reject_live_ingest() {
        let index = Arc::new(SummaryIndex::build(corpus(), SummaryIndexConfig::default()));
        let retriever = SummaryRetriever::new(index);
        assert_eq!(retriever.retrieve("rust", 1).await.unwrap().len(), 1);
        assert!(matches!(
            retriever.add_documents(vec![Document::new("x")]).await,
            Err(RetrieverError::OperationNotSupported(_))
        ));
    }
}
