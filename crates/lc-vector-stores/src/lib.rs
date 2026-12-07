#![warn(missing_docs)]
// lc-vector-stores/src/lib.rs
//! Vector store implementations.
//!
//! Provides document vector storage and retrieval functionality.

/// Separator joining a parent document id to its chunk index to form a
/// deterministic chunk id.
///
/// Unified **across every chunking backend** (in-memory `document_store`,
/// Mongo, Redis, SQLite) so the same `(parent_id, segment)` yields the same
/// `chunk_id` regardless of storage. Prior implementations drifted between
/// `::`, `_`, and `:chunk:`; see `chunk_id`. The double-colon is chosen
/// because it is extremely unlikely to appear inside an arbitrary document id,
/// keeping the `{parent}::{segment}` shape unambiguous.
pub const CHUNK_ID_SEPARATOR: &str = "::";

/// Builds the deterministic `{parent_id}{CHUNK_ID_SEPARATOR}{segment}` chunk id
/// shared by all backends. Prefer this over hand-rolled `format!` so the
/// separator stays in one place (categories: in-memory / mongo / redis / sqlite).
pub(crate) fn chunk_id(parent_id: &str, segment: usize) -> String {
    format!("{parent_id}{CHUNK_ID_SEPARATOR}{segment}")
}

/// Separator used to build a storage key from a namespace and a document id.
///
/// It is the ASCII unit separator (U+001F), which cannot appear in a namespace
/// (rejected by [`validate_namespace`]) and is extremely unlikely in a document
/// id. The empty namespace maps to the plain id, so un-namespaced data written
/// by older versions remains addressable.
pub const NAMESPACE_SEPARATOR: char = '\u{1f}';

/// Validates a namespace string for use as a storage-key prefix.
///
/// Empty namespaces are allowed and mean "the default namespace". A namespace
/// must not contain [`NAMESPACE_SEPARATOR`] (it would make key parsing
/// ambiguous), a NUL byte, or other ASCII control characters.
pub fn validate_namespace(namespace: &str) -> Result<(), VectorStoreError> {
    if namespace
        .chars()
        .any(|c| c == NAMESPACE_SEPARATOR || c == '\0' || (c.is_control() && c != '\t'))
    {
        return Err(VectorStoreError::ConfigError(
            "namespace must not contain control characters (including U+001F)".to_string(),
        ));
    }
    Ok(())
}

/// Rejects a document id that could forge a namespaced storage key.
///
/// The default namespace stores ids verbatim and namespaced keys are
/// `{namespace}{U+001F}{id}`. An id containing U+001F in the default namespace
/// would make `("", "a␟secret")` collide with `("a", "secret")`.
pub(crate) fn validate_document_id(id: &str) -> Result<(), VectorStoreError> {
    if id.contains(NAMESPACE_SEPARATOR) || id.contains('\0') {
        return Err(VectorStoreError::ConfigError(
            "document id must not contain control characters (including U+001F)".to_string(),
        ));
    }
    Ok(())
}

/// Builds the backend storage key for `(namespace, id)`.
///
/// The empty namespace returns `id` unchanged, which keeps data written before
/// namespace support fully compatible. Non-empty namespaces prefix the id with
/// `{namespace}{NAMESPACE_SEPARATOR}`.
pub fn namespaced_storage_key(namespace: &str, id: &str) -> String {
    if namespace.is_empty() {
        id.to_string()
    } else {
        format!("{namespace}{NAMESPACE_SEPARATOR}{id}")
    }
}

/// Strips a namespace prefix from a storage key, returning the logical id.
///
/// `namespace` must be the namespace that produced `key`.
pub fn strip_namespace_prefix<'a>(namespace: &str, key: &'a str) -> &'a str {
    if namespace.is_empty() {
        return key;
    }
    key.strip_prefix(namespace)
        .and_then(|rest| rest.strip_prefix(NAMESPACE_SEPARATOR))
        .unwrap_or(key)
}

/// Percent-encodes a single URL path segment or query-string value (RFC 3986
/// unreserved characters pass through; everything else becomes `%XX`).
///
/// Shared by the HTTP backends so document ids such as `a/b c` become
/// `a%2Fb%20c` instead of silently changing the request path, and Pinecone's
/// `fetch?ids=` query parameter survives ids like `doc::0`.
pub(crate) fn encode_path_segment(segment: &str) -> String {
    use std::fmt::Write as _;

    let mut encoded = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            _ => {
                // Writing to a String cannot fail.
                let _ = write!(encoded, "%{byte:02X}");
            }
        }
    }
    encoded
}

/// Renders a credential in `Debug` output as presence only, never its value.
///
/// Configuration structs are commonly logged, so a derived `Debug` would put
/// API keys, tokens and passwords into logs and diagnostics.
pub(crate) fn redacted_secret(is_set: bool) -> &'static str {
    if is_set {
        "<set>"
    } else {
        "<unset>"
    }
}

pub mod batch;
pub mod chromadb;
pub mod chunked_vector_store;
pub mod document_store;
mod file_store;
pub mod filter;
pub mod lancedb;
mod memory;
pub mod milvus;
pub mod namespaced_document_store;
pub mod neo4j;
mod provider;

#[cfg(feature = "mongodb-persistence")]
mod mongo_document_store;

#[cfg(feature = "qdrant-integration")]
mod qdrant;

#[cfg(feature = "qdrant-integration")]
pub mod hybrid_native;

#[cfg(feature = "redis-storage")]
pub mod redis_store;

#[cfg(feature = "sqlite-storage")]
pub mod sqlite_store;

#[cfg(feature = "pgvector-storage")]
pub mod pgvector;

pub mod pinecone;

#[cfg(feature = "elasticsearch")]
pub mod elasticsearch;

#[cfg(feature = "weaviate")]
pub mod weaviate;

pub use batch::{
    DocumentStoreBatch, StagedDocumentStoreBatch, StagedVectorStoreBatch, VectorStoreBatch,
};
pub use chunked_vector_store::ChunkedVectorStore;
pub use document_store::{
    ChunkedDocumentStore, ChunkedDocumentStoreTrait, DocumentStore, InMemoryChunkedDocumentStore,
    InMemoryDocumentStore,
};
pub use file_store::FileVectorStore;
pub use filter::{FilterOp, MetadataFilter};
pub use lancedb::{LanceDBConfig, LanceDBVectorStore};
pub use memory::InMemoryVectorStore;
pub use milvus::{
    build_insert_body as milvus_build_insert_body, build_search_body as milvus_build_search_body,
    escape_filter_id as milvus_escape_filter_id, parse_search_response as milvus_parse_search,
    MilvusConfig, MilvusVectorStore,
};
pub use namespaced_document_store::NamespacedDocumentStore;
pub use neo4j::{Neo4jConfig, Neo4jVectorStore};
pub use pinecone::PineconeStore;
pub use provider::{VectorStoreBuilder, VectorStoreProvider, VectorStoreType};

#[cfg(feature = "mongodb-persistence")]
pub use mongo_document_store::{MongoChunkedDocumentStore, MongoStoreConfig};

#[cfg(feature = "qdrant-integration")]
pub use qdrant::{QdrantConfig, QdrantDistance, QdrantVectorStore};

#[cfg(feature = "qdrant-integration")]
pub use hybrid_native::{FusionMethod, NativeHybridQuery, NativeHybridSearch};

pub use chromadb::{ChromaDBConfig, ChromaDBVectorStore};

#[cfg(feature = "elasticsearch")]
pub use elasticsearch::{ElasticsearchConfig, ElasticsearchVectorStore};

#[cfg(feature = "weaviate")]
pub use weaviate::{WeaviateConfig, WeaviateVectorStore};

#[cfg(feature = "redis-storage")]
pub use redis_store::{RedisDocumentStore, RedisStoreConfig};

#[cfg(feature = "sqlite-storage")]
pub use sqlite_store::{SQLiteDocumentStore, SQLiteStoreConfig};

#[cfg(feature = "pgvector-storage")]
pub use pgvector::{build_filter_sql, FilterBinding, FilterSql, PGVectorConfig, PGVectorStore};

use async_trait::async_trait;

// Re-export shared document types from lc-shared
pub use lc_shared::document::{ChunkDocument, Document, SearchResult, VectorDocument};

// Re-export cosine_similarity from lc-core
pub use lc_core::math::cosine_similarity;

/// Vector store error types.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VectorStoreError {
    /// Document not found.
    #[error("Document not found: {0}")]
    DocumentNotFound(String),

    /// Embedding error.
    #[error("Embedding error: {0}")]
    EmbeddingError(String),

    /// Storage error.
    #[error("Storage error: {0}")]
    StorageError(String),

    /// Connection error (for remote vector databases).
    #[error("Connection error: {0}")]
    ConnectionError(String),

    /// Configuration error (e.g. missing environment variables, invalid settings).
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// Metadata filtering is not supported (the backend does not override filtered retrieval).
    #[error("Metadata filter not supported: {0}")]
    UnsupportedFilter(String),

    /// A pagination cursor cannot be resumed without risking skipped records
    /// (e.g. the cursor's record was deleted or the cursor is malformed).
    /// Restart the scan from `None` instead of guessing a position.
    #[error("Invalid cursor: {0}")]
    InvalidCursor(String),

    /// A write would overwrite a document the caller does not own (for example
    /// a deterministic chunk id colliding with an unrelated document). Nothing
    /// was written.
    #[error("Document conflict: {0}")]
    DocumentConflict(String),
}

/// Vector store trait.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Adds documents.
    ///
    /// # Arguments
    /// * `documents` - Document list.
    /// * `embeddings` - Embedding vectors for documents.
    ///
    /// # Returns
    /// Document ID list.
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError>;

    /// Idempotently writes a batch of documents (RAG-02).
    ///
    /// Each document that carries an `id` is deleted before the batch is added,
    /// so re-running an ingestion with the same ids updates in place instead of
    /// accumulating duplicates. Documents without an `id` cannot be matched and
    /// are simply added (the backend assigns an id, as in
    /// [`add_documents`](Self::add_documents)).
    ///
    /// The default implementation is backend-agnostic: delete-by-id (ignoring
    /// "not found", which is the normal first-write case) then one
    /// [`add_documents`](Self::add_documents) batch. **It is not atomic**: the
    /// deletes run first, so if the add fails the deleted ids are left missing.
    /// Backends that can pre-validate or upsert natively (in-memory, file,
    /// PGVector, Chroma, Qdrant, Pinecone, ...) override this; a caller that
    /// must keep the previous version of an id when the write fails should
    /// target such a backend or restore the documents itself.
    ///
    /// Returns the stored document ids, in input order.
    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }

        for document in &documents {
            let Some(id) = &document.id else {
                continue;
            };
            match self.delete_document(id).await {
                // `DocumentNotFound` is the expected first-write case.
                Ok(()) | Err(VectorStoreError::DocumentNotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }

        self.add_documents(documents, embeddings).await
    }

    /// Whether [`upsert_documents`](Self::upsert_documents) replaces an
    /// existing vector in place, without a delete-then-write window.
    ///
    /// The trait default deletes first and is therefore **not** atomic. Callers
    /// that must preserve the previous version when a write fails (for example
    /// a RAG index re-ingest) can use this flag to snapshot the overlapping
    /// ids first. Override it only for backends whose write path really does
    /// overwrite/merge by id in one operation.
    fn upsert_is_in_place(&self) -> bool {
        false
    }

    /// Idempotently writes one document (RAG-02).
    ///
    /// See [`upsert_documents`](Self::upsert_documents). Returns the stored id.
    /// A document without an `id` is added with a backend-assigned id — that
    /// write is not idempotent, so supply an `id` when re-ingesting.
    async fn upsert_document(
        &self,
        document: Document,
        embedding: Vec<f32>,
    ) -> Result<String, VectorStoreError> {
        self.upsert_documents(vec![document], vec![embedding])
            .await?
            .pop()
            .ok_or_else(|| {
                VectorStoreError::StorageError(
                    "upsert_document returned no stored id (empty batch?)".to_string(),
                )
            })
    }

    /// Adds documents inside a namespace (RAG-02).
    ///
    /// Namespaces partition a store into independent tenants: a document added
    /// to `"tenant-a"` is invisible to [`search_in_namespace`](Self::search_in_namespace)
    /// for `"tenant-b"` and to the un-namespaced
    /// [`similarity_search`](Self::similarity_search) on backends that implement
    /// strict isolation (in-memory, file, PGVector, Qdrant, Chroma).
    ///
    /// `namespace: ""` is the default namespace, equivalent to
    /// [`add_documents`](Self::add_documents).
    ///
    /// The default implementation returns
    /// [`VectorStoreError::UnsupportedFilter`] so a backend that cannot isolate
    /// tenants never silently writes into a shared bucket.
    async fn add_documents_in_namespace(
        &self,
        _documents: Vec<Document>,
        _embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        Err(VectorStoreError::UnsupportedFilter(format!(
            "this vector store does not support namespaces; cannot add to namespace '{namespace}'"
        )))
    }

    /// Idempotently writes a batch inside a namespace (RAG-02).
    ///
    /// See [`upsert_documents`](Self::upsert_documents) for the idempotency
    /// contract. Default: `UnsupportedFilter` (same rationale as
    /// [`add_documents_in_namespace`](Self::add_documents_in_namespace)).
    async fn upsert_documents_in_namespace(
        &self,
        _documents: Vec<Document>,
        _embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        Err(VectorStoreError::UnsupportedFilter(format!(
            "this vector store does not support namespaced upserts (namespace '{namespace}')"
        )))
    }

    /// Similarity search restricted to one namespace (RAG-02).
    ///
    /// `namespace: ""` searches the default namespace. Backends that do not
    /// implement namespaces return [`VectorStoreError::UnsupportedFilter`]
    /// rather than falling back to a cross-tenant search.
    async fn search_in_namespace(
        &self,
        _query_embedding: &[f32],
        _k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        Err(VectorStoreError::UnsupportedFilter(format!(
            "this vector store does not support namespaced search (namespace '{namespace}')"
        )))
    }

    /// Deletes one document from a namespace (RAG-02).
    ///
    /// Returns [`VectorStoreError::DocumentNotFound`] when the id does not
    /// exist in that namespace. Default: `UnsupportedFilter`.
    async fn delete_in_namespace(
        &self,
        _id: &str,
        namespace: &str,
    ) -> Result<(), VectorStoreError> {
        Err(VectorStoreError::UnsupportedFilter(format!(
            "this vector store does not support namespaced deletes (namespace '{namespace}')"
        )))
    }

    /// Returns every document in the store (RAG-02 pagination support).
    ///
    /// Implementations must return a deterministic order (sort by id) so
    /// [`scan_after`](Self::scan_after) can resume from an opaque cursor.
    /// Default: `UnsupportedFilter` — a backend that cannot enumerate must not
    /// pretend it can page.
    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
        Err(VectorStoreError::UnsupportedFilter(
            "this vector store does not support full-document enumeration".to_string(),
        ))
    }

    /// Cursor-based pagination (RAG-02).
    ///
    /// Returns at most `limit` documents strictly after `cursor` and an opaque
    /// cursor for the next call. `cursor: None` starts from the beginning.
    /// When the returned cursor is `None` the scan is complete.
    ///
    /// The default implementation pages over [`get_all_documents`](Self::get_all_documents)
    /// with an id-sorted order, so backends that only implement enumeration get
    /// pagination for free. In-memory, file, and PGVector override this with a
    /// native (and cheaper) implementation.
    async fn scan_after(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Document>, Option<String>), VectorStoreError> {
        if limit == 0 {
            return Ok((Vec::new(), None));
        }
        let mut documents = self.get_all_documents().await?;
        // Stable order; backends returning an unsorted list still page correctly.
        documents.sort_by(|a, b| {
            a.id.as_deref()
                .unwrap_or("")
                .cmp(b.id.as_deref().unwrap_or(""))
        });
        let start = scan_start_index(&documents, cursor);
        let total = documents.len();
        let end = start.saturating_add(limit).min(total);
        let page: Vec<Document> = documents.drain(start..end).collect();
        let next = if end < total {
            page.last().and_then(|d| d.id.clone())
        } else {
            None
        };
        Ok((page, next))
    }

    /// Starts an explicit batch/transaction handle (RAG-02).
    ///
    /// Backends with native transactions (PGVector) override this to return a
    /// handle that commits atomically; the default collects operations and
    /// replays them, in order, on
    /// [`commit`](VectorStoreBatch::commit) — non-atomic but explicit.
    ///
    /// The returned handle borrows the store, so it must be committed or
    /// rolled back before the store reference is dropped.
    async fn begin_batch(&self) -> Result<Box<dyn VectorStoreBatch + '_>, VectorStoreError>
    where
        Self: Sized,
    {
        Ok(Box::new(StagedVectorStoreBatch::new(self)))
    }

    /// Searches similar documents.
    ///
    /// # Arguments
    /// * `query_embedding` - Query vector.
    /// * `k` - Number of documents to return.
    ///
    /// # Returns
    /// Similar document list (sorted by similarity descending).
    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError>;

    /// Returns this vector store's built-in text embedder, if any.
    ///
    /// Q1: previously the trait only took `query_embedding: &[f32]`, so callers had to embed
    /// the query themselves without a contract saying which embedder to use. With this getter,
    /// implementations that embed internally can accept text directly via
    /// [`similarity_search_text`](Self::similarity_search_text); those without one return
    /// `None`, and the caller gets an explicit error instead of silently using the wrong model.
    fn embed_query(&self) -> Option<&dyn Embeddings> {
        None
    }

    /// Text similarity search: vectorizes `query` with the embedder returned by
    /// [`embed_query`](Self::embed_query), then searches.
    ///
    /// Returns [`VectorStoreError::EmbeddingError`] when no embedder is configured, suggesting
    /// [`similarity_search`](Self::similarity_search) with a query vector instead.
    async fn similarity_search_text(
        &self,
        query: &str,
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let Some(embeddings) = self.embed_query() else {
            return Err(VectorStoreError::EmbeddingError(
                "this vector store has no embedder configured; cannot auto-vectorize the query \
                 text; call similarity_search with a query vector instead"
                    .to_string(),
            ));
        };
        let query_embedding = embeddings
            .embed_query(query)
            .await
            .map_err(|e| VectorStoreError::EmbeddingError(e.to_string()))?;
        self.similarity_search(&query_embedding, k).await
    }

    /// Similarity search with metadata filtering.
    ///
    /// - `filter: None` — no filtering, equivalent to [`similarity_search`](Self::similarity_search).
    /// - `filter: Some(f)` — returns only documents matching the filter, at most `k` entries.
    ///
    /// Default implementation: delegates to [`similarity_search`](Self::similarity_search) when
    /// there is no filter; returns [`VectorStoreError::UnsupportedFilter`] when a filter is given
    /// but the backend does not override it, **without silently ignoring** the filter. Backends
    /// that support filtering should override this method and translate [`MetadataFilter`] into
    /// their native query syntax (Qdrant payload filter / Pinecone filter / Chroma where / …).
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        match filter {
            None => self.similarity_search(query_embedding, k).await,
            Some(_) => Err(VectorStoreError::UnsupportedFilter(
                "this vector store does not support metadata filtering; pass filter: None or \
                 switch to a store that implements similarity_search_with_filter"
                    .to_string(),
            )),
        }
    }

    /// Similarity search with a minimum score threshold.
    ///
    /// - `min_score: None` — no filtering, returns the store's full top-k (even negative scores).
    /// - `min_score: Some(t)` — returns only results with `score >= t`, at most `k` entries.
    ///
    /// Q2: the default implementation re-filters the results of
    /// [`similarity_search`](Self::similarity_search), the best approximation for backends that
    /// cannot threshold directly at retrieval time. Implementations that compute similarity
    /// locally should override this method for the precise "filter first, then take top-k"
    /// semantics.
    async fn similarity_search_with_min_score(
        &self,
        query_embedding: &[f32],
        k: usize,
        min_score: Option<f32>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let results = self.similarity_search(query_embedding, k).await?;
        match min_score {
            Some(threshold) => Ok(results
                .into_iter()
                .filter(|r| r.score >= threshold)
                .collect()),
            None => Ok(results),
        }
    }

    /// Gets document by ID.
    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError>;

    /// Gets document embedding by ID.
    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError>;

    /// Deletes document.
    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError>;

    /// Returns document count.
    async fn count(&self) -> usize;

    /// Clears store.
    async fn clear(&self) -> Result<(), VectorStoreError>;
}

/// Resolves the first page index after `cursor` in an id-sorted slice.
///
/// An exact cursor match resumes at the next row. When the cursor row was
/// deleted (FA-53), fall back to a keyset lookup — the first id strictly
/// greater than the cursor — so later ids are still returned instead of
/// silently ending the scan.
fn scan_start_index(documents: &[Document], cursor: Option<&str>) -> usize {
    let Some(cursor) = cursor else {
        return 0;
    };
    documents
        .iter()
        .position(|d| d.id.as_deref() == Some(cursor))
        .map(|i| i + 1)
        .unwrap_or_else(|| documents.partition_point(|d| d.id.as_deref().unwrap_or("") <= cursor))
}

/// Embedding model trait — re-exported from lc-embeddings.
///
/// Used by vector store implementations that need to embed documents on the fly
/// (e.g., Pinecone's `upsert` method).
pub use lc_embeddings::{EmbeddingError, Embeddings};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_document_creation() {
        let doc = Document::new("Hello, world!")
            .with_metadata("source", "test")
            .with_id("doc-1");

        assert_eq!(doc.content, "Hello, world!");
        assert_eq!(
            doc.metadata.get("source"),
            Some(&serde_json::Value::String("test".to_string()))
        );
        assert_eq!(doc.id, Some("doc-1".to_string()));
    }

    #[test]
    fn test_document_page_content() {
        let doc = Document::new("Test content");
        assert_eq!(doc.page_content(), "Test content");
    }

    /// FA-53: a deleted cursor row must resume by keyset (first id greater than
    /// the cursor), not end the scan.
    #[test]
    fn scan_start_index_resumes_after_deleted_cursor() {
        let docs = vec![
            Document::new("a").with_id("a"),
            Document::new("c").with_id("c"),
            Document::new("d").with_id("d"),
        ];
        assert_eq!(scan_start_index(&docs, None), 0);
        assert_eq!(scan_start_index(&docs, Some("a")), 1);
        assert_eq!(scan_start_index(&docs, Some("c")), 2);
        // "b" was deleted: resume at the first id after it ("c").
        assert_eq!(scan_start_index(&docs, Some("b")), 1);
        // A cursor past the end yields an empty page.
        assert_eq!(scan_start_index(&docs, Some("z")), 3);
    }

    /// RAG-02: re-upserting the same id replaces the stored document instead of
    /// adding a duplicate, and the content/metadata follow the new write.
    #[tokio::test]
    async fn upsert_document_is_idempotent_by_id() {
        let store = InMemoryVectorStore::new();

        let first = Document::new("version one")
            .with_id("doc-1")
            .with_metadata("source", "a.md");
        store.upsert_document(first, vec![1.0, 0.0]).await.unwrap();
        assert_eq!(store.count().await, 1);

        let second = Document::new("version two")
            .with_id("doc-1")
            .with_metadata("source", "b.md");
        store.upsert_document(second, vec![0.0, 1.0]).await.unwrap();

        assert_eq!(store.count().await, 1, "re-upsert must not duplicate");
        let stored = store.get_document("doc-1").await.unwrap().unwrap();
        assert_eq!(stored.content, "version two");
        assert_eq!(
            stored.metadata.get("source"),
            Some(&serde_json::Value::String("b.md".to_string()))
        );
    }

    /// RAG-02: the batch variant deletes every supplied id before adding, and
    /// returns ids in input order.
    #[tokio::test]
    async fn upsert_documents_batch_returns_ids_in_order() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(
                vec![
                    Document::new("old a").with_id("a"),
                    Document::new("old b").with_id("b"),
                ],
                vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            )
            .await
            .unwrap();

        let ids = store
            .upsert_documents(
                vec![
                    Document::new("new a").with_id("a"),
                    Document::new("new b").with_id("b"),
                    Document::new("fresh c").with_id("c"),
                ],
                vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]],
            )
            .await
            .unwrap();

        assert_eq!(ids, vec!["a", "b", "c"]);
        assert_eq!(store.count().await, 3);
        assert_eq!(
            store.get_document("a").await.unwrap().unwrap().content,
            "new a"
        );
    }

    /// RAG-02: a length mismatch is rejected before any delete runs.
    #[tokio::test]
    async fn upsert_documents_rejects_mismatched_batch() {
        let store = InMemoryVectorStore::new();
        let err = store
            .upsert_documents(vec![Document::new("a").with_id("a")], vec![])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("mismatch"));
        assert_eq!(store.count().await, 0);
    }

    /// A batch rejected for a predictable reason (wrong dimension) must leave
    /// the previous version intact: backends override the delete-then-add
    /// default so validation happens before anything is removed.
    #[tokio::test]
    async fn rejected_upsert_keeps_the_previous_document() {
        let store = InMemoryVectorStore::new();
        store
            .add_documents(
                vec![Document::new("version one").with_id("doc-1")],
                vec![vec![1.0, 0.0]],
            )
            .await
            .unwrap();

        let err = store
            .upsert_documents(
                vec![Document::new("version two").with_id("doc-1")],
                vec![vec![1.0]],
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("dimension"), "{err}");

        assert_eq!(store.count().await, 1, "the old version must survive");
        assert_eq!(
            store.get_document("doc-1").await.unwrap().unwrap().content,
            "version one"
        );
    }
}
