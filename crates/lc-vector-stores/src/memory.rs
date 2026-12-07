// lc-vector-stores/src/memory.rs
//! In-memory vector store
//!
//! Stores documents and vectors in memory, suitable for small-scale data and tests.

use crate::{
    cosine_similarity, namespaced_storage_key, validate_document_id, validate_namespace, Document,
    MetadataFilter, SearchResult, VectorDocument, VectorStore, VectorStoreError,
};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

/// Rejects a batch whose embeddings disagree on dimension (F-28).
fn validate_batch_dimensions(embeddings: &[Vec<f32>]) -> Result<(), VectorStoreError> {
    if let Some((index, _)) = embeddings.iter().enumerate().find(|(_, e)| e.is_empty()) {
        return Err(VectorStoreError::StorageError(format!(
            "embedding at index {index} is empty; every document needs a vector"
        )));
    }
    if let Some(expected) = embeddings.first().map(|e| e.len()) {
        if let Some((i, emb)) = embeddings
            .iter()
            .enumerate()
            .find(|(_, e)| e.len() != expected)
        {
            return Err(VectorStoreError::StorageError(format!(
                "embedding dimension mismatch: expected {}, got {} at index {}",
                expected,
                emb.len(),
                i
            )));
        }
    }
    Ok(())
}

/// Rejects every caller-supplied id before a batch mutates or fixes anything.
fn validate_document_ids(documents: &[Document]) -> Result<(), VectorStoreError> {
    for document in documents {
        if let Some(id) = &document.id {
            validate_document_id(id)?;
        }
    }
    Ok(())
}

/// Validates and inserts one batch into the storage map under `namespace`.
fn insert_batch(
    store: &mut HashMap<String, VectorDocument>,
    documents: Vec<Document>,
    embeddings: Vec<Vec<f32>>,
    namespace: &str,
) -> Result<Vec<String>, VectorStoreError> {
    if documents.len() != embeddings.len() {
        return Err(VectorStoreError::StorageError(
            "document count and embedding count mismatch".to_string(),
        ));
    }
    validate_batch_dimensions(&embeddings)?;

    // Reject ids that could forge a namespaced storage key before inserting
    // anything, so the batch stays all-or-nothing.
    for document in &documents {
        if let Some(id) = &document.id {
            validate_document_id(id)?;
        }
    }

    let mut ids = Vec::new();
    for (doc, embedding) in documents.into_iter().zip(embeddings) {
        let id = doc.id.clone().unwrap_or_else(|| Uuid::new_v4().to_string());
        validate_document_id(&id)?;
        let storage_key = namespaced_storage_key(namespace, &id);
        store.insert(
            storage_key,
            VectorDocument {
                document: Document {
                    id: Some(id.clone()),
                    content: doc.content,
                    metadata: doc.metadata,
                },
                embedding,
            },
        );
        ids.push(id);
    }
    Ok(ids)
}

/// Establishes or checks the store-wide dimension for a new batch.
fn enforce_store_dimension(
    slot: &mut Option<usize>,
    embeddings: &[Vec<f32>],
) -> Result<(), VectorStoreError> {
    validate_batch_dimensions(embeddings)?;
    let Some(batch_dimension) = embeddings
        .iter()
        .find(|embedding| !embedding.is_empty())
        .map(|embedding| embedding.len())
    else {
        return Ok(());
    };
    match *slot {
        Some(existing) if existing != batch_dimension => {
            Err(VectorStoreError::StorageError(format!(
                "embedding dimension {batch_dimension} does not match store dimension {existing}"
            )))
        }
        Some(_) => Ok(()),
        None => {
            *slot = Some(batch_dimension);
            Ok(())
        }
    }
}

/// In-memory vector store
pub struct InMemoryVectorStore {
    /// Document storage
    documents: Arc<RwLock<HashMap<String, VectorDocument>>>,
    /// Dimension established by the first non-empty embedding; later batches
    /// must match it, not just agree among themselves.
    dimension: Arc<RwLock<Option<usize>>>,
}

impl InMemoryVectorStore {
    /// Creates a new in-memory vector store
    pub fn new() -> Self {
        Self {
            documents: Arc::new(RwLock::new(HashMap::new())),
            dimension: Arc::new(RwLock::new(None)),
        }
    }

    /// F-28: verify the query vector's dimension matches the store's vectors.
    /// The old code swallowed a mismatch with `cosine_similarity(...).unwrap_or(0.0)`,
    /// silently returning garbled all-zero ordering; now it's an explicit error.
    fn validate_query_dimension(
        dimension: Option<usize>,
        store: &HashMap<String, VectorDocument>,
        query_embedding: &[f32],
    ) -> Result<(), VectorStoreError> {
        if store.is_empty() {
            return Ok(());
        }
        if query_embedding.is_empty() {
            return Err(VectorStoreError::StorageError(
                "query embedding is empty; the store contains non-empty vectors".to_string(),
            ));
        }
        if let Some(stored) = dimension {
            if query_embedding.len() != stored {
                return Err(VectorStoreError::StorageError(format!(
                    "query embedding dimension {} does not match stored dimension {}",
                    query_embedding.len(),
                    stored
                )));
            }
        }
        Ok(())
    }
}

impl Default for InMemoryVectorStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // F-28: `insert_batch` rejects a mismatched batch up front instead of
        // silently storing vectors that a later search would mismatch.
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        validate_document_ids(&documents)?;
        let mut dimension = self.dimension.write().await;
        let mut store = self.documents.write().await;
        enforce_store_dimension(&mut dimension, &embeddings)?;
        insert_batch(&mut store, documents, embeddings, "")
    }

    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        validate_document_ids(&documents)?;
        let mut dimension = self.dimension.write().await;
        let mut store = self.documents.write().await;
        enforce_store_dimension(&mut dimension, &embeddings)?;
        insert_batch(&mut store, documents, embeddings, namespace)
    }

    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // The trait default deletes the previous versions before calling
        // `add_documents`, so a batch rejected for a predictable reason (wrong
        // dimension, invalid id) would already have destroyed them. This
        // override validates everything before the first deletion, under the
        // same write locks.
        self.upsert_documents_in_namespace(documents, embeddings, "")
            .await
    }

    fn upsert_is_in_place(&self) -> bool {
        // The override replaces entries in the map under one lock.
        true
    }

    async fn upsert_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        // Validate before deleting anything so a bad batch cannot erase the
        // previous versions and then fail.
        validate_document_ids(&documents)?;
        let mut dimension = self.dimension.write().await;
        enforce_store_dimension(&mut dimension, &embeddings)?;
        let mut store = self.documents.write().await;
        for document in &documents {
            if let Some(id) = &document.id {
                store.remove(&namespaced_storage_key(namespace, id));
            }
        }
        insert_batch(&mut store, documents, embeddings, namespace)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        // Q2: no longer hard-filters score > 0 — under an all-negative corpus the top-k
        // should still be returned; whether to set a threshold is the caller's explicit
        // decision via similarity_search_with_min_score.
        self.similarity_search_with_min_score(query_embedding, k, None)
            .await
    }

    async fn similarity_search_with_min_score(
        &self,
        query_embedding: &[f32],
        k: usize,
        min_score: Option<f32>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let dimension = self.dimension.read().await;
        let store = self.documents.read().await;
        Self::validate_query_dimension(*dimension, &store, query_embedding)?;

        // compute similarity for all documents, filter by threshold first, then take top-k (Q2)
        let mut results: Vec<SearchResult> = store
            .iter()
            .filter(|(key, _)| !key.contains(crate::NAMESPACE_SEPARATOR))
            .filter_map(|(_, vd)| {
                let score = cosine_similarity(query_embedding, &vd.embedding).unwrap_or(0.0);
                if min_score.is_none_or(|t| score >= t) {
                    Some(SearchResult {
                        document: vd.document.clone(),
                        score,
                    })
                } else {
                    None
                }
            })
            .collect();

        // sort by similarity descending
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // return the top k results
        Ok(results.into_iter().take(k).collect())
    }

    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let dimension = self.dimension.read().await;
        let store = self.documents.read().await;
        Self::validate_query_dimension(*dimension, &store, query_embedding)?;

        // S3: in-memory metadata filtering — filter documents by the condition first, then compute similarity and take top-k.
        let mut results: Vec<SearchResult> = store
            .iter()
            .filter(|(key, _)| !key.contains(crate::NAMESPACE_SEPARATOR))
            .filter(|(_, vd)| filter.is_none_or(|f| f.matches(&vd.document.metadata)))
            .map(|(_, vd)| {
                let score = cosine_similarity(query_embedding, &vd.embedding).unwrap_or(0.0);
                SearchResult {
                    document: vd.document.clone(),
                    score,
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Ok(results.into_iter().take(k).collect())
    }

    async fn search_in_namespace(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        validate_namespace(namespace)?;
        let dimension = self.dimension.read().await;
        let store = self.documents.read().await;

        let in_namespace = |key: &str| -> bool {
            if namespace.is_empty() {
                !key.contains(crate::NAMESPACE_SEPARATOR)
            } else {
                key.strip_prefix(namespace)
                    .is_some_and(|rest| rest.starts_with(crate::NAMESPACE_SEPARATOR))
            }
        };

        // Use the store-wide dimension under the same snapshot as the documents
        // instead of an arbitrary first document, which made results depend on
        // HashMap iteration order.
        if store.keys().any(|key| in_namespace(key)) {
            Self::validate_query_dimension(*dimension, &store, query_embedding)?;
        }

        let mut results: Vec<SearchResult> = store
            .iter()
            .filter(|(key, _)| in_namespace(key))
            .map(|(_, vd)| SearchResult {
                document: vd.document.clone(),
                score: cosine_similarity(query_embedding, &vd.embedding).unwrap_or(0.0),
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(results.into_iter().take(k).collect())
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        validate_document_id(id)?;
        let mut store = self.documents.write().await;
        let key = namespaced_storage_key(namespace, id);
        if store.remove(&key).is_none() {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        Ok(())
    }

    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
        let store = self.documents.read().await;
        let mut entries: Vec<(&String, &VectorDocument)> = store.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        Ok(entries
            .into_iter()
            .map(|(_, vd)| vd.document.clone())
            .collect())
    }

    async fn scan_after(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Document>, Option<String>), VectorStoreError> {
        if limit == 0 {
            return Ok((Vec::new(), None));
        }
        let store = self.documents.read().await;
        let mut entries: Vec<(&String, &VectorDocument)> = store.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));

        // Keyset pagination over the storage key: the cursor is opaque to the
        // caller and also disambiguates the same logical id in two namespaces.
        let start = match cursor {
            Some(cursor) => entries.partition_point(|(key, _)| key.as_str() <= cursor),
            None => 0,
        };
        let end = start.saturating_add(limit).min(entries.len());
        let page: Vec<Document> = entries[start..end]
            .iter()
            .map(|(_, vd)| vd.document.clone())
            .collect();
        let next = if end < entries.len() {
            Some(entries[end - 1].0.clone())
        } else {
            None
        };
        Ok((page, next))
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        validate_document_id(id)?;
        let store = self.documents.read().await;
        Ok(store
            .get(&namespaced_storage_key("", id))
            .map(|vd| vd.document.clone()))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        validate_document_id(id)?;
        let store = self.documents.read().await;
        Ok(store
            .get(&namespaced_storage_key("", id))
            .map(|vd| vd.embedding.clone()))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        validate_document_id(id)?;
        let mut store = self.documents.write().await;
        store.remove(&namespaced_storage_key("", id));
        Ok(())
    }

    async fn count(&self) -> usize {
        let store = self.documents.read().await;
        store.len()
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        let mut dimension = self.dimension.write().await;
        let mut store = self.documents.write().await;
        *dimension = None;
        store.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_add_and_search() {
        let store = InMemoryVectorStore::new();

        // add documents
        let docs = vec![
            Document::new("Rust is a systems programming language"),
            Document::new("Python is a scripting language"),
            Document::new("JavaScript is used for web development"),
        ];

        // create simple mock embedding vectors
        let embeddings = vec![
            vec![1.0, 0.0, 0.0], // Rust-related
            vec![0.0, 1.0, 0.0], // Python-related
            vec![0.0, 0.0, 1.0], // JavaScript-related
        ];

        let ids = store.add_documents(docs, embeddings).await.unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(store.count().await, 3);

        // search for similar documents
        let query = vec![0.9, 0.1, 0.0]; // closer to Rust
        let results = store.similarity_search(&query, 2).await.unwrap();

        assert_eq!(results.len(), 2);
        assert!(results[0].document.content.contains("Rust"));
        assert!(results[0].score > results[1].score);
    }

    #[tokio::test]
    async fn test_get_and_delete() {
        let store = InMemoryVectorStore::new();

        let doc = Document::new("Test document").with_id("test-id");
        let embeddings = vec![vec![1.0, 0.0, 0.0]];

        store.add_documents(vec![doc], embeddings).await.unwrap();

        // get the document
        let retrieved = store.get_document("test-id").await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().content, "Test document");

        // delete the document
        store.delete_document("test-id").await.unwrap();
        assert_eq!(store.count().await, 0);

        // fetching again should return None
        let retrieved = store.get_document("test-id").await.unwrap();
        assert!(retrieved.is_none());
    }

    #[tokio::test]
    async fn test_clear() {
        let store = InMemoryVectorStore::new();

        let docs = vec![Document::new("Doc 1"), Document::new("Doc 2")];
        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        store.add_documents(docs, embeddings).await.unwrap();
        assert_eq!(store.count().await, 2);

        store.clear().await.unwrap();
        assert_eq!(store.count().await, 0);
    }

    /// F-28: a batch whose embeddings disagree on dimension is rejected at
    /// `add_documents`, instead of silently storing vectors that later search
    /// would mismatch.
    #[tokio::test]
    async fn test_add_rejects_mismatched_dimensions() {
        let store = InMemoryVectorStore::new();
        let err = store
            .add_documents(
                vec![Document::new("a"), Document::new("b")],
                vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("dimension mismatch"),
            "unexpected error: {err}"
        );
        // nothing was stored.
        assert_eq!(store.count().await, 0);
    }

    /// F-28: searching with a query of the wrong dimension returns an explicit
    /// error rather than garbled all-zero ordering from the swallowed
    /// `unwrap_or(0.0)` fallback.
    #[tokio::test]
    async fn test_search_rejects_dimension_mismatch() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(vec![Document::new("rust doc")], vec![vec![1.0, 0.0, 0.0]])
            .await
            .unwrap();

        let err = store.similarity_search(&[1.0, 0.0], 1).await.unwrap_err();
        assert!(
            err.to_string().contains("dimension"),
            "unexpected error: {err}"
        );

        // filtered search behaves the same.
        let err = store
            .similarity_search_with_filter(&[1.0, 0.0], 1, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("dimension"));
    }

    /// Q1: without a configured embedder, similarity_search_text must report EmbeddingError
    /// explicitly, rather than silently succeeding or panicking.
    #[tokio::test]
    async fn test_similarity_search_text_without_embedder_errors() {
        let store = InMemoryVectorStore::new();
        let err = store.similarity_search_text("hello", 3).await.unwrap_err();
        assert!(matches!(err, VectorStoreError::EmbeddingError(_)));
    }

    /// Q2: under an all-non-positive-score corpus, similarity_search still returns the top-k
    /// (no longer cleared by a score>0 hard filter); similarity_search_with_min_score filters
    /// explicitly by threshold.
    #[tokio::test]
    async fn test_negative_scores_not_dropped() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(
                vec![
                    Document::new("orthogonal-up"),
                    Document::new("opposite"),
                    Document::new("orthogonal-down"),
                ],
                vec![vec![0.0, 1.0], vec![-1.0, 0.0], vec![0.0, -1.0]],
            )
            .await
            .unwrap();

        let query = vec![1.0, 0.0];

        // the old implementation hard-filtered score > 0.0, which would return empty here; now it returns the top-k (3 items, all non-positive).
        let results = store.similarity_search(&query, 3).await.unwrap();
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| r.score <= 0.0));

        // explicit threshold: score >= -0.5 excludes the score = -1.0 entry
        let filtered = store
            .similarity_search_with_min_score(&query, 3, Some(-0.5))
            .await
            .unwrap();
        assert_eq!(filtered.len(), 2);

        // min_score = None behaves identically to similarity_search
        let all = store
            .similarity_search_with_min_score(&query, 3, None)
            .await
            .unwrap();
        assert_eq!(all.len(), 3);
    }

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
    }

    /// S3: in-memory metadata filtering — single condition + AND/OR combination; `filter: None` matches the legacy path.
    #[tokio::test]
    async fn test_metadata_filter() {
        use crate::FilterOp;

        let store = InMemoryVectorStore::new();
        store
            .add_documents(
                vec![
                    Document::new("rust doc")
                        .with_metadata("lang", "rust")
                        .with_metadata("year", 2024),
                    Document::new("python doc")
                        .with_metadata("lang", "python")
                        .with_metadata("year", 2023),
                    Document::new("rust legacy")
                        .with_metadata("lang", "rust")
                        .with_metadata("year", 2020),
                ],
                vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.9, 0.1, 0.0],
                ],
            )
            .await
            .unwrap();

        let query = vec![1.0, 0.0, 0.0];

        // single condition
        let eq = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let r = store
            .similarity_search_with_filter(&query, 5, Some(&eq))
            .await
            .unwrap();
        assert_eq!(r.len(), 2);
        assert!(r
            .iter()
            .all(|s| s.document.metadata.get("lang").and_then(|v| v.as_str()) == Some("rust")));

        // AND combination
        let and = MetadataFilter::and(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "rust"),
            MetadataFilter::field("year", FilterOp::Gte, 2021),
        ]);
        let r = store
            .similarity_search_with_filter(&query, 5, Some(&and))
            .await
            .unwrap();
        assert_eq!(r.len(), 1);
        assert!(r[0].document.content.contains("rust doc"));

        // OR combination
        let or = MetadataFilter::or(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "python"),
            MetadataFilter::field("year", FilterOp::Lt, 2021),
        ]);
        let r = store
            .similarity_search_with_filter(&query, 5, Some(&or))
            .await
            .unwrap();
        assert_eq!(r.len(), 2);

        // filter: None behaves identically to similarity_search (regression)
        let none = store
            .similarity_search_with_filter(&query, 5, None)
            .await
            .unwrap();
        let base = store.similarity_search(&query, 5).await.unwrap();
        assert_eq!(none.len(), base.len());
    }
}

#[cfg(test)]
mod dimension_tests {
    use super::*;

    #[tokio::test]
    async fn a_later_batch_must_match_the_store_dimension() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(vec![Document::new("three")], vec![vec![0.1, 0.2, 0.3]])
            .await
            .unwrap();

        let error = store
            .add_documents(vec![Document::new("four")], vec![vec![0.1, 0.2, 0.3, 0.4]])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("store dimension"), "{error}");
    }

    /// A rejected batch must not fix the store dimension on its way out,
    /// otherwise the next, valid batch is compared against a phantom shape.
    #[tokio::test]
    async fn a_failed_batch_does_not_fix_the_store_dimension() {
        let store = InMemoryVectorStore::new();
        let error = store
            .add_documents(
                vec![Document::new("bad")],
                vec![vec![0.1, 0.2], vec![0.3, 0.4]],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("mismatch"), "{error}");

        store
            .add_documents(vec![Document::new("three")], vec![vec![0.1, 0.2, 0.3]])
            .await
            .unwrap();
    }
}

#[cfg(test)]
mod empty_embedding_tests {
    use super::*;

    #[tokio::test]
    async fn empty_embeddings_are_rejected_on_insert() {
        let store = InMemoryVectorStore::new();
        let error = store
            .add_documents(vec![Document::new("bad")], vec![Vec::new()])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("empty"), "{error}");
    }

    #[tokio::test]
    async fn an_empty_query_is_rejected_when_documents_exist() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(vec![Document::new("ok")], vec![vec![0.1, 0.2, 0.3]])
            .await
            .unwrap();

        let error = store.similarity_search(&[], 1).await.unwrap_err();
        assert!(error.to_string().contains("empty"), "{error}");
    }
}

#[cfg(test)]
mod namespace_isolation_tests {
    use super::*;

    #[tokio::test]
    async fn plain_search_stays_in_the_default_namespace() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents_in_namespace(
                vec![Document::new("tenant")],
                vec![vec![1.0, 0.0, 0.0]],
                "tenant-a",
            )
            .await
            .unwrap();

        let results = store.similarity_search(&[1.0, 0.0, 0.0], 10).await.unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn a_separator_in_the_id_cannot_forge_a_namespaced_key() {
        let store = InMemoryVectorStore::new();
        let crafted = format!("a{}secret", crate::NAMESPACE_SEPARATOR);
        let error = store
            .add_documents(
                vec![Document::new("overwrite").with_id(crafted)],
                vec![vec![1.0, 0.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("control"), "{error}");
    }
}

#[cfg(test)]
mod batch_atomicity_tests {
    use super::*;

    fn crafted_id() -> String {
        format!("x{}y", crate::NAMESPACE_SEPARATOR)
    }

    #[tokio::test]
    async fn a_later_invalid_id_does_not_delete_the_earlier_old_version() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("original").with_id("doc")],
                vec![vec![1.0, 0.0, 0.0]],
            )
            .await
            .unwrap();

        let error = store
            .upsert_documents_in_namespace(
                vec![
                    Document::new("updated").with_id("doc"),
                    Document::new("bad").with_id(crafted_id()),
                ],
                vec![vec![0.9, 0.1, 0.0], vec![0.9, 0.1, 0.0]],
                "",
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("control"), "{error}");

        let kept = store.get_document("doc").await.unwrap().unwrap();
        assert_eq!(kept.content, "original");
        assert_eq!(store.count().await, 1);
    }

    #[tokio::test]
    async fn an_invalid_id_does_not_fix_the_store_dimension() {
        let store = InMemoryVectorStore::new();
        let error = store
            .add_documents(
                vec![Document::new("bad").with_id(crafted_id())],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("control"), "{error}");

        store
            .add_documents(vec![Document::new("ok")], vec![vec![1.0, 0.0, 0.0]])
            .await
            .unwrap();
    }
}
