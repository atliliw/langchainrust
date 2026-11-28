//! Namespace and pagination support for document-only backends (RAG-02).
//!
//! `VectorStore` carries vector + document data; SQLite, Redis, and MongoDB in
//! this crate are document/chunk stores and therefore cannot implement that
//! trait (there is no embedding column). [`NamespacedDocumentStore`] gives those
//! backends the same multi-tenant and cursor-pagination capabilities without
//! forcing a fake vector API:
//!
//! - namespaces are a natural key prefix on every backend (SQLite rows, Redis
//!   keys, MongoDB documents);
//! - [`scan_after`](NamespacedDocumentStore::scan_after) has a default
//!   implementation over [`get_all_documents`](NamespacedDocumentStore::get_all_documents),
//!   so a backend only supplies deterministic enumeration;
//! - SQLite additionally exposes a native `begin_batch()` returning a
//!   [`DocumentStoreBatch`](crate::DocumentStoreBatch) backed by one SQLite transaction (see
//!   `sqlite_store::SQLiteDocumentStore::begin_batch`).

use async_trait::async_trait;

use crate::{Document, VectorStoreError};

/// Multi-tenant / cursor-pagination interface for document-only backends.
#[async_trait]
pub trait NamespacedDocumentStore: Send + Sync {
    /// Adds documents inside a namespace (upsert semantics per backend).
    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError>;

    /// Gets a document by id inside a namespace.
    async fn get_document_in_namespace(
        &self,
        id: &str,
        namespace: &str,
    ) -> Result<Option<Document>, VectorStoreError>;

    /// Deletes a document by id inside a namespace.
    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError>;

    /// Returns every document in the store, in deterministic id order.
    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError>;

    /// Cursor-based pagination over [`get_all_documents`](Self::get_all_documents).
    ///
    /// The cursor is the id of the last document in the previous page; `None`
    /// starts from the beginning; a `None` result marks the end of the scan.
    async fn scan_after(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Document>, Option<String>), VectorStoreError> {
        if limit == 0 {
            return Ok((Vec::new(), None));
        }
        let mut documents = self.get_all_documents().await?;
        documents.sort_by(|a, b| {
            a.id.as_deref()
                .unwrap_or("")
                .cmp(b.id.as_deref().unwrap_or(""))
        });
        let start = match cursor {
            None => 0,
            Some(cursor) => documents
                .iter()
                .position(|d| d.id.as_deref() == Some(cursor))
                .map(|i| i + 1)
                .unwrap_or(documents.len()),
        };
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
}
