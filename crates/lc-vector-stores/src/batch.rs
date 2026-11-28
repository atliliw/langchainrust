//! Explicit batch/transaction handles (RAG-02).
//!
//! Vector stores and document stores expose `begin_batch()`, which returns a
//! handle whose `add`/`delete` calls are buffered (or, for SQL backends,
//! executed inside a database transaction) until `commit`/`rollback`.
//!
//! Two traits are provided because the two store families carry different
//! payloads:
//!
//! - [`VectorStoreBatch`] — `add(documents, embeddings)`, used by
//!   [`VectorStore`] implementations. PGVector implements
//!   it natively on a SQL transaction.
//! - [`DocumentStoreBatch`] — `add(documents)`, used by document-only SQL
//!   backends such as `SQLiteDocumentStore`, which has no embedding column.
//!
//! [`StagedVectorStoreBatch`] / [`StagedDocumentStoreBatch`] are the default
//! implementations: they collect operations and replay them in order on
//! `commit`. That is explicit but **not atomic**; a mid-commit failure leaves
//! the already-applied operations in place.

use async_trait::async_trait;
use uuid::Uuid;

use crate::document_store::DocumentStore;
use crate::{Document, VectorStore, VectorStoreError};

/// An explicit batch over a [`VectorStore`].
#[async_trait]
pub trait VectorStoreBatch: Send {
    /// Stages one add batch. Returns the ids that will be stored.
    ///
    /// Documents without an id are assigned one immediately so the returned
    /// ids stay stable across `commit`.
    async fn add(
        &mut self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError>;

    /// Stages a delete by id.
    async fn delete(&mut self, id: &str) -> Result<(), VectorStoreError>;

    /// Applies all staged operations (or commits the SQL transaction).
    async fn commit(self: Box<Self>) -> Result<(), VectorStoreError>;

    /// Discards all staged operations (or rolls back the SQL transaction).
    async fn rollback(self: Box<Self>) -> Result<(), VectorStoreError>;
}

/// An explicit batch over a document-only store.
#[async_trait]
pub trait DocumentStoreBatch: Send {
    /// Stages one add batch. Returns the ids that will be stored.
    async fn add(&mut self, documents: Vec<Document>) -> Result<Vec<String>, VectorStoreError>;

    /// Stages a delete by id.
    async fn delete(&mut self, id: &str) -> Result<(), VectorStoreError>;

    /// Applies all staged operations (or commits the SQL transaction).
    async fn commit(self: Box<Self>) -> Result<(), VectorStoreError>;

    /// Discards all staged operations (or rolls back the SQL transaction).
    async fn rollback(self: Box<Self>) -> Result<(), VectorStoreError>;
}

enum VectorBatchOp {
    Add(Vec<Document>, Vec<Vec<f32>>),
    Delete(String),
}

/// Default [`VectorStoreBatch`]: buffers operations and replays them on commit.
///
/// Kept public so backends can embed it in their own default implementation.
pub struct StagedVectorStoreBatch<'a> {
    store: &'a dyn VectorStore,
    ops: Vec<VectorBatchOp>,
}

impl<'a> StagedVectorStoreBatch<'a> {
    /// Creates a staged batch bound to `store`.
    pub fn new(store: &'a dyn VectorStore) -> Self {
        Self {
            store,
            ops: Vec::new(),
        }
    }
}

#[async_trait]
impl VectorStoreBatch for StagedVectorStoreBatch<'_> {
    async fn add(
        &mut self,
        mut documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        let mut ids = Vec::with_capacity(documents.len());
        for document in &mut documents {
            let id = document
                .id
                .clone()
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            document.id = Some(id.clone());
            ids.push(id);
        }
        self.ops.push(VectorBatchOp::Add(documents, embeddings));
        Ok(ids)
    }

    async fn delete(&mut self, id: &str) -> Result<(), VectorStoreError> {
        self.ops.push(VectorBatchOp::Delete(id.to_string()));
        Ok(())
    }

    async fn commit(self: Box<Self>) -> Result<(), VectorStoreError> {
        let mut this = self;
        let ops = std::mem::take(&mut this.ops);
        for op in ops {
            match op {
                VectorBatchOp::Add(documents, embeddings) => {
                    if !documents.is_empty() {
                        this.store.add_documents(documents, embeddings).await?;
                    }
                }
                VectorBatchOp::Delete(id) => match this.store.delete_document(&id).await {
                    // A not-found delete is the normal "nothing to remove" case.
                    Ok(()) | Err(VectorStoreError::DocumentNotFound(_)) => {}
                    Err(e) => return Err(e),
                },
            }
        }
        Ok(())
    }

    async fn rollback(self: Box<Self>) -> Result<(), VectorStoreError> {
        // Dropping the box discards the buffered operations.
        Ok(())
    }
}

enum DocumentBatchOp {
    Add(Vec<Document>),
    Delete(String),
}

/// Default [`DocumentStoreBatch`]: buffers operations and replays them on commit.
pub struct StagedDocumentStoreBatch<'a> {
    store: &'a dyn DocumentStore,
    ops: Vec<DocumentBatchOp>,
}

impl<'a> StagedDocumentStoreBatch<'a> {
    /// Creates a staged batch bound to `store`.
    pub fn new(store: &'a dyn DocumentStore) -> Self {
        Self {
            store,
            ops: Vec::new(),
        }
    }
}

#[async_trait]
impl DocumentStoreBatch for StagedDocumentStoreBatch<'_> {
    async fn add(&mut self, mut documents: Vec<Document>) -> Result<Vec<String>, VectorStoreError> {
        let mut ids = Vec::with_capacity(documents.len());
        for document in &mut documents {
            let id = document
                .id
                .clone()
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            document.id = Some(id.clone());
            ids.push(id);
        }
        self.ops.push(DocumentBatchOp::Add(documents));
        Ok(ids)
    }

    async fn delete(&mut self, id: &str) -> Result<(), VectorStoreError> {
        self.ops.push(DocumentBatchOp::Delete(id.to_string()));
        Ok(())
    }

    async fn commit(self: Box<Self>) -> Result<(), VectorStoreError> {
        let mut this = self;
        let ops = std::mem::take(&mut this.ops);
        for op in ops {
            match op {
                DocumentBatchOp::Add(documents) => {
                    if !documents.is_empty() {
                        this.store.add_documents(documents).await?;
                    }
                }
                DocumentBatchOp::Delete(id) => this.store.delete_document(&id).await?,
            }
        }
        Ok(())
    }

    async fn rollback(self: Box<Self>) -> Result<(), VectorStoreError> {
        Ok(())
    }
}
