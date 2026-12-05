//! Additional retrievers (B7): recursive expansion and ensembles.
//!
//! - [`RecursiveRetriever`] retrieves root documents and expands them into
//!   child documents through a [`DocumentResolver`] (small-to-big, summary →
//!   source, parent → children), up to a depth bound.
//! - [`EnsembleRetriever`] runs several retrievers and fuses their rankings with
//!   weighted reciprocal-rank fusion (RRF).

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::future::join_all;

use crate::retriever::{RetrieverError, RetrieverTrait};
use lc_vector_stores::{Document, SearchResult};

const RRF_K: f32 = 60.0;

/// Dedup key for a document. The tag distinguishes an explicit id from the
/// content fallback, so a document with id `abc` and an id-less document whose
/// *content* is `abc` are not treated as the same document.
fn document_key(document: &Document) -> String {
    match &document.id {
        Some(id) => format!("id:{id}"),
        None => format!("content:{}", document.content),
    }
}

// ── Recursive retriever ────────────────────────────────────────────────────

/// Expands one retrieved document into related documents.
#[async_trait]
pub trait DocumentResolver: Send + Sync {
    /// Returns child/related documents for `document`.
    async fn resolve(&self, document: &Document) -> Result<Vec<Document>, RetrieverError>;
}

/// Retrieves, then recursively expands results through a resolver.
///
/// When the combined roots and expansions exceed `k`, expanded documents are
/// returned before roots so a full root result set cannot hide every child.
pub struct RecursiveRetriever {
    root: Arc<dyn RetrieverTrait>,
    resolver: Arc<dyn DocumentResolver>,
    depth: usize,
    children_per_document: usize,
}

impl RecursiveRetriever {
    /// Builds a retriever; `depth` is the number of expansion rounds (at least 1).
    pub fn new(
        root: Arc<dyn RetrieverTrait>,
        resolver: Arc<dyn DocumentResolver>,
        depth: usize,
    ) -> Self {
        Self {
            root,
            resolver,
            depth: depth.max(1),
            children_per_document: usize::MAX,
        }
    }

    /// Caps children kept per parent (at least 1).
    pub fn with_children_per_document(mut self, limit: usize) -> Self {
        self.children_per_document = limit.max(1);
        self
    }
}

#[async_trait]
impl RetrieverTrait for RecursiveRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self
            .retrieve_with_scores(query, k)
            .await?
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        let roots = self.root.retrieve_with_scores(query, k).await?;
        let mut results: Vec<SearchResult> = Vec::new();
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut frontier: Vec<SearchResult> = Vec::new();

        for root in roots {
            let key = document_key(&root.document);
            if seen.insert(key, results.len()).is_none() {
                results.push(root.clone());
                frontier.push(root);
            }
        }

        let root_count = results.len();

        for _ in 0..self.depth {
            if frontier.is_empty() {
                break;
            }
            let expanded = join_all(
                frontier
                    .iter()
                    .map(|parent| self.resolver.resolve(&parent.document)),
            )
            .await;
            let mut next = Vec::new();
            for (parent, children) in frontier.iter().zip(expanded) {
                let children = children?;
                for child in children.into_iter().take(self.children_per_document) {
                    let key = document_key(&child);
                    if seen.contains_key(&key) {
                        continue;
                    }
                    let score = parent.score * 0.5;
                    seen.insert(key, results.len());
                    let result = SearchResult {
                        document: child,
                        score,
                    };
                    results.push(result.clone());
                    next.push(result);
                }
            }
            frontier = next;
        }

        // Expansion can add children on top of the k roots; the retriever
        // contract is "at most k results", so cap the combined list.
        if results.len() > k && results.len() > root_count {
            results.rotate_left(root_count);
        }
        results.truncate(k);
        Ok(results)
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Err(RetrieverError::OperationNotSupported(
            "RecursiveRetriever is read-only; add documents to the wrapped retriever".to_string(),
        ))
    }
}

// ── Ensemble retriever ─────────────────────────────────────────────────────

/// Weighted ensemble over several retrievers (RRF fusion).
pub struct EnsembleRetriever {
    retrievers: Vec<(Arc<dyn RetrieverTrait>, f32)>,
    candidates_per_retriever: usize,
}

impl EnsembleRetriever {
    /// Builds an ensemble; each entry is `(retriever, weight)`.
    pub fn new(retrievers: Vec<(Arc<dyn RetrieverTrait>, f32)>) -> Self {
        Self {
            retrievers,
            candidates_per_retriever: 20,
        }
    }

    /// Overrides how many candidates each member contributes.
    pub fn with_candidates_per_retriever(mut self, limit: usize) -> Self {
        self.candidates_per_retriever = limit.max(1);
        self
    }
}

#[async_trait]
impl RetrieverTrait for EnsembleRetriever {
    async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(self
            .retrieve_with_scores(query, k)
            .await?
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn retrieve_with_scores(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        let per_retriever = self.candidates_per_retriever.max(k);
        let rankings = join_all(self.retrievers.iter().map(|(retriever, weight)| {
            let weight = *weight;
            async move {
                retriever
                    .retrieve_with_scores(query, per_retriever)
                    .await
                    .map(|results| (results, weight))
            }
        }))
        .await;

        let mut fused: HashMap<String, (Document, f32)> = HashMap::new();
        for ranking in rankings {
            let (results, weight) = ranking?;
            let mut seen = std::collections::HashSet::new();
            for (rank, result) in results.into_iter().enumerate() {
                let key = document_key(&result.document);
                if !seen.insert(key.clone()) {
                    continue;
                }
                let contribution = weight / (RRF_K + rank as f32 + 1.0);
                fused
                    .entry(key)
                    .and_modify(|(_, score)| *score += contribution)
                    .or_insert((result.document, contribution));
            }
        }

        let mut results: Vec<SearchResult> = fused
            .into_values()
            .map(|(document, score)| SearchResult { document, score })
            .collect();
        results.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(k);
        Ok(results)
    }

    async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
        Err(RetrieverError::OperationNotSupported(
            "EnsembleRetriever is read-only; add documents to its members".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct StaticRetriever {
        results: Vec<SearchResult>,
        calls: Mutex<usize>,
    }

    impl StaticRetriever {
        fn new(ids: &[(&str, f32)]) -> Arc<Self> {
            Arc::new(Self {
                results: ids
                    .iter()
                    .map(|(id, score)| SearchResult {
                        document: Document::new(format!("body {id}")).with_id(*id),
                        score: *score,
                    })
                    .collect(),
                calls: Mutex::new(0),
            })
        }
    }

    #[async_trait]
    impl RetrieverTrait for StaticRetriever {
        async fn retrieve(&self, _query: &str, _k: usize) -> Result<Vec<Document>, RetrieverError> {
            Ok(self.results.iter().map(|r| r.document.clone()).collect())
        }

        async fn retrieve_with_scores(
            &self,
            _query: &str,
            _k: usize,
        ) -> Result<Vec<SearchResult>, RetrieverError> {
            *self.calls.lock().unwrap() += 1;
            Ok(self.results.clone())
        }

        async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
            Ok(())
        }
    }

    struct Children;

    #[async_trait]
    impl DocumentResolver for Children {
        async fn resolve(&self, document: &Document) -> Result<Vec<Document>, RetrieverError> {
            Ok(vec![Document::new(format!(
                "child of {}",
                document.content
            ))
            .with_id(format!(
                "{}-child",
                document.id.clone().unwrap_or_default()
            ))])
        }
    }

    #[tokio::test]
    async fn recursive_retriever_expands_to_the_depth_bound() {
        let root = StaticRetriever::new(&[("a", 1.0)]);
        let retriever = RecursiveRetriever::new(root, Arc::new(Children), 2);
        let results = retriever.retrieve_with_scores("q", 5).await.unwrap();
        let ids: Vec<&str> = results
            .iter()
            .map(|result| result.document.id.as_deref().unwrap())
            .collect();
        assert_eq!(ids, vec!["a", "a-child", "a-child-child"]);
        assert!(results[1].score < results[0].score);
    }

    #[tokio::test]
    async fn ensemble_fuses_rankings_with_weights() {
        let left = StaticRetriever::new(&[("a", 0.9), ("b", 0.5)]);
        let right = StaticRetriever::new(&[("b", 0.8), ("c", 0.7)]);
        let ensemble = EnsembleRetriever::new(vec![(left, 1.0), (right, 1.0)]);
        let results = ensemble.retrieve_with_scores("q", 3).await.unwrap();
        // `b` appears in both rankings, so RRF puts it first.
        assert_eq!(results[0].document.id.as_deref(), Some("b"));
        assert_eq!(results.len(), 3);
    }

    #[tokio::test]
    async fn ensemble_counts_each_document_once_per_retriever() {
        let repeated = StaticRetriever::new(&[("a", 1.0), ("a", 0.9), ("b", 0.8)]);
        let other = StaticRetriever::new(&[("b", 1.0)]);
        let ensemble = EnsembleRetriever::new(vec![(repeated, 1.0), (other, 1.0)]);
        let results = ensemble.retrieve_with_scores("q", 2).await.unwrap();
        assert_eq!(results[0].document.id.as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn ensemble_rejects_ingest() {
        let ensemble = EnsembleRetriever::new(vec![(StaticRetriever::new(&[("a", 1.0)]), 1.0)]);
        assert!(matches!(
            ensemble.add_documents(vec![Document::new("x")]).await,
            Err(RetrieverError::OperationNotSupported(_))
        ));
    }

    /// Raw-result retriever used to control document ids/content precisely.
    struct RawRetriever(Vec<SearchResult>);

    #[async_trait]
    impl RetrieverTrait for RawRetriever {
        async fn retrieve(&self, _query: &str, _k: usize) -> Result<Vec<Document>, RetrieverError> {
            Ok(self.0.iter().map(|r| r.document.clone()).collect())
        }

        async fn retrieve_with_scores(
            &self,
            _query: &str,
            _k: usize,
        ) -> Result<Vec<SearchResult>, RetrieverError> {
            Ok(self.0.clone())
        }

        async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
            Ok(())
        }
    }

    /// An explicit id and an id-less document whose *content* equals that id are
    /// different documents; the dedup key must not merge them.
    #[tokio::test]
    async fn ensemble_distinguishes_an_id_from_identical_content() {
        let by_id = Arc::new(RawRetriever(vec![SearchResult {
            document: Document::new("body one").with_id("abc"),
            score: 1.0,
        }]));
        let by_content = Arc::new(RawRetriever(vec![SearchResult {
            document: Document::new("abc"),
            score: 1.0,
        }]));
        let ensemble = EnsembleRetriever::new(vec![(by_id, 1.0), (by_content, 1.0)]);
        let docs = ensemble.retrieve("q", 10).await.unwrap();
        assert_eq!(docs.len(), 2, "id key and content key must not collide");
    }

    /// Expansion can add children; the retriever must still return at most k.
    #[tokio::test]
    async fn recursive_retriever_respects_k_after_expansion() {
        let root = StaticRetriever::new(&[("root", 1.0)]);
        let retriever = RecursiveRetriever::new(root, Arc::new(Children), 1);
        let docs = retriever.retrieve("q", 1).await.unwrap();
        assert_eq!(docs.len(), 1, "expansion must not exceed k");
        assert_eq!(docs[0].id.as_deref(), Some("root-child"));
    }
}
