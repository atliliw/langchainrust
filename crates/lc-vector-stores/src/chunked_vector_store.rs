// lc-vector-stores/src/chunked_vector_store.rs
//! Chunked Vector Store — split-document vector storage
//!
//! Stores only vectors + chunk_id references; content is fetched from the DocumentStore.
//! Supports the Parent-Child document structure, suitable for long-document splitting scenarios.

use crate::document_store::{ChunkedDocumentStore, ChunkedDocumentStoreTrait, DocumentStore};
use crate::{
    cosine_similarity, ChunkDocument, Document, MetadataFilter, SearchResult, VectorStore,
    VectorStoreError,
};
use async_trait::async_trait;
use futures_util::future;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Vector index entry (stores only the vector + chunk_id)
struct VectorEntry {
    chunk_id: String,
    embedding: Vec<f32>,
}

/// Chunked Vector Store
pub struct ChunkedVectorStore {
    document_store: Arc<ChunkedDocumentStore>,
    vectors: Arc<RwLock<HashMap<String, VectorEntry>>>,
    vector_size: usize,
    /// Serializes replacement of the same parent document. Concurrent
    /// replacements otherwise interleave "read old → replace docs → replace
    /// vectors" and can pair one caller's content with another's embeddings.
    ///
    /// Entries are removed once no invoke holds or awaits the gate, so the table
    /// does not grow with every parent id ever processed.
    parent_locks: std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// Test-only fault injection for the plain-document write path: the next
    /// `add_documents`/`upsert_documents` write fails after the old state was
    /// removed, exercising the rollback.
    #[cfg(test)]
    fail_next_plain_write: std::sync::atomic::AtomicBool,
    /// Test-only instrumentation: how many `add_parent_document` bodies are
    /// currently executing, and the observed maximum (must stay at 1).
    #[cfg(test)]
    concurrent_parent_writes: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    max_concurrent_parent_writes: std::sync::atomic::AtomicUsize,
}

/// Per-parent replacement gate that removes its registry entry when the last
/// holder (or waiter) drops it.
struct ParentLockGuard<'a> {
    registry: &'a std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    key: String,
    gate: Arc<tokio::sync::Mutex<()>>,
}

impl Drop for ParentLockGuard<'_> {
    fn drop(&mut self) {
        // The owning mutex guard is declared after this struct, so it has
        // already been released. Registry + this struct are the only owners
        // when nobody else holds or awaits the gate.
        let mut locks = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if Arc::strong_count(&self.gate) == 2 {
            locks.remove(&self.key);
        }
    }
}

/// Test-only in-flight gauge for the same-parent serialization test.
#[cfg(test)]
struct InFlightGuard<'a> {
    counter: &'a std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.counter
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl ChunkedVectorStore {
    /// Creates a new ChunkedVectorStore
    pub fn new(document_store: Arc<ChunkedDocumentStore>, vector_size: usize) -> Self {
        Self {
            document_store,
            vectors: Arc::new(RwLock::new(HashMap::new())),
            vector_size,
            parent_locks: std::sync::Mutex::new(HashMap::new()),
            #[cfg(test)]
            fail_next_plain_write: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            concurrent_parent_writes: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            max_concurrent_parent_writes: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Selects the replacement gate for one parent id, creating it on first use.
    fn acquire_parent_lock(&self, parent_id: &str) -> ParentLockGuard<'_> {
        let key = parent_id.to_string();
        let gate = {
            let mut locks = self
                .parent_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(
                locks
                    .entry(key.clone())
                    .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
            )
        };
        ParentLockGuard {
            registry: &self.parent_locks,
            key,
            gate,
        }
    }

    /// Lock-free deletion shared by [`delete_document`](VectorStore::delete_document)
    /// (which takes the same-parent gate) and `add_documents` (which already
    /// holds it).
    async fn delete_document_locked(&self, id: &str) -> Result<(), VectorStoreError> {
        // `id` may be a parent document, one of its chunk ids, or both at once
        // (`add_documents` registers an un-split document as its own parent and
        // chunk). Deleting only the chunk left the parent copy readable.
        let is_parent = self.document_store.get_parent_document(id).await?.is_some();
        let is_chunk = self.document_store.get_chunk(id).await?.is_some();
        let chunk_ids: Vec<String> = if is_parent {
            self.document_store
                .get_chunks_for_parent(id)
                .await?
                .into_iter()
                .map(|chunk| chunk.chunk_id)
                .collect()
        } else {
            Vec::new()
        };

        if is_parent {
            self.document_store.delete_document(id).await?;
        } else if is_chunk {
            self.document_store.delete_chunk(id).await?;
        }

        // Keep the index intact if the document backend rejects deletion.
        let mut vectors = self.vectors.write().await;
        vectors.remove(id);
        for chunk_id in chunk_ids {
            vectors.remove(&chunk_id);
        }

        Ok(())
    }

    /// Restores a snapshot captured before a failed write: parent row + chunk
    /// rows + mapping, then the chunk vectors.
    async fn restore_plain_state(
        &self,
        id: &str,
        parent: Option<Document>,
        chunks: Vec<ChunkDocument>,
        vectors: Vec<(String, Vec<f32>)>,
    ) -> Result<(), VectorStoreError> {
        self.document_store
            .restore_parent_state(id, parent, chunks)
            .await?;
        let mut index = self.vectors.write().await;
        for (chunk_id, embedding) in vectors {
            index.insert(
                chunk_id.clone(),
                VectorEntry {
                    chunk_id,
                    embedding,
                },
            );
        }
        Ok(())
    }

    /// Fetches the chunk content document for `chunk_id`, logging (not aborting) on
    /// a read failure or a missing chunk. Shared by the plain top-k and the
    /// metadata-filter paths so both skip a bad chunk identically instead of
    /// duplicating the log-and-continue handling.
    async fn fetch_chunk_document(&self, chunk_id: &str) -> Option<Document> {
        match self.document_store.get_chunk_document(chunk_id).await {
            Ok(Some(doc)) => Some(doc),
            Ok(None) => {
                log::error!(
                    "document for chunk `{}` is missing while retrieving (chunk skipped)",
                    chunk_id
                );
                None
            }
            Err(e) => {
                log::error!(
                    "failed to read document for chunk `{}` while retrieving (chunk skipped): {}",
                    chunk_id,
                    e
                );
                None
            }
        }
    }

    /// Validates the query against the configured dimension. An empty store
    /// returns an empty result, but a non-empty store rejects empty/mismatched
    /// queries instead of scoring everything as `0.0`.
    fn validate_query_dimension(
        &self,
        vectors: &HashMap<String, VectorEntry>,
        query_embedding: &[f32],
    ) -> Result<(), VectorStoreError> {
        if vectors.is_empty() {
            return Ok(());
        }
        if query_embedding.is_empty() {
            return Err(VectorStoreError::StorageError(
                "query embedding is empty; the store contains non-empty vectors".to_string(),
            ));
        }
        if query_embedding.len() != self.vector_size {
            return Err(VectorStoreError::StorageError(format!(
                "query embedding dimension {} does not match stored dimension {}",
                query_embedding.len(),
                self.vector_size
            )));
        }
        Ok(())
    }

    /// Adds a chunk vector (chunk_id + embedding)
    pub async fn add_chunk_vector(
        &self,
        chunk_id: impl Into<String>,
        embedding: Vec<f32>,
    ) -> Result<(), VectorStoreError> {
        if embedding.is_empty() {
            return Err(VectorStoreError::StorageError(
                "embedding is empty; every chunk needs a vector".to_string(),
            ));
        }
        if embedding.len() != self.vector_size {
            return Err(VectorStoreError::StorageError(format!(
                "embedding dimension mismatch: expected {}, got {}",
                self.vector_size,
                embedding.len()
            )));
        }

        let chunk_id = chunk_id.into();
        let mut vectors = self.vectors.write().await;
        vectors.insert(
            chunk_id.clone(),
            VectorEntry {
                chunk_id,
                embedding,
            },
        );

        Ok(())
    }

    /// Adds chunk vectors in bulk
    pub async fn add_chunk_vectors(
        &self,
        chunk_ids: Vec<String>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<(), VectorStoreError> {
        if chunk_ids.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "chunk_id count and embedding count mismatch".to_string(),
            ));
        }
        // Validate the whole batch first: a bad later vector must not leave the
        // earlier ones inserted.
        for (index, embedding) in embeddings.iter().enumerate() {
            if embedding.is_empty() {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding at index {index} is empty; every chunk needs a vector"
                )));
            }
            if embedding.len() != self.vector_size {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding dimension {} does not match stored dimension {} at index {index}",
                    embedding.len(),
                    self.vector_size
                )));
            }
        }

        for (chunk_id, embedding) in chunk_ids.into_iter().zip(embeddings) {
            self.add_chunk_vector(chunk_id, embedding).await?;
        }

        Ok(())
    }

    /// Adds from a Parent document (auto-split + vectorized).
    ///
    /// Fails with [`VectorStoreError::DocumentConflict`] instead of writing when
    /// a generated `{parent}::{n}` chunk id is already used by a different
    /// document (another parent's chunk, or a standalone document registered
    /// under that id).
    pub async fn add_parent_document(
        &self,
        document: Document,
        chunk_size: usize,
        embeddings_fn: impl Fn(&str) -> Vec<f32>,
    ) -> Result<(String, Vec<String>), VectorStoreError> {
        // Validate everything before the document store is touched: replacing
        // first left new content paired with old vectors when an embedding was
        // rejected.
        let parent_id = document
            .id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let parent_gate = self.acquire_parent_lock(&parent_id);
        let _parent_guard = Arc::clone(&parent_gate.gate).lock_owned().await;
        #[cfg(test)]
        let _inflight = {
            let now = self
                .concurrent_parent_writes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            let _ = self
                .max_concurrent_parent_writes
                .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
            InFlightGuard {
                counter: &self.concurrent_parent_writes,
            }
        };
        // Give a competing task a chance to enter the body, so the gauge really
        // proves serialization instead of passing by scheduling luck.
        #[cfg(test)]
        tokio::task::yield_now().await;
        // Snapshot the previous parent, chunks and vectors so a failed store
        // write can restore them instead of leaving a partial replacement.
        let previous_parent = self.document_store.get_parent_document(&parent_id).await?;
        let previous_chunks = self
            .document_store
            .get_chunks_for_parent(&parent_id)
            .await?;
        let previous_vectors: Vec<(String, Vec<f32>)> = {
            let index = self.vectors.read().await;
            previous_chunks
                .iter()
                .map(|chunk| &chunk.chunk_id)
                .chain(std::iter::once(&parent_id))
                .filter_map(|id| {
                    index
                        .get(id)
                        .map(|entry| (id.clone(), entry.embedding.clone()))
                })
                .collect()
        };

        // Split exactly as the document store does, so chunk ids and segment
        // order match the vectors prepared here.
        let splitter =
            lc_shared::splitter::RecursiveCharacterSplitter::new(chunk_size, chunk_size / 10);
        let chunk_texts =
            lc_shared::splitter::TextSplitter::split_text(&splitter, &document.content);
        let mut new_vectors = Vec::with_capacity(chunk_texts.len());
        for (segment, text) in chunk_texts.iter().enumerate() {
            let chunk_id = crate::chunk_id(&parent_id, segment);
            let embedding = embeddings_fn(text);
            if embedding.is_empty() {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding for chunk {chunk_id} is empty"
                )));
            }
            if embedding.len() != self.vector_size {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding dimension {} does not match stored dimension {} for chunk {chunk_id}",
                    embedding.len(),
                    self.vector_size
                )));
            }
            new_vectors.push((chunk_id, embedding));
        }

        // Refuse chunk ids that belong to another document. An independent
        // document may legally be named `{parent}::{n}`; since the chunk row is
        // keyed by that id, writing it would replace the document. Chunks of
        // *this* parent (the set being replaced) are ours and stay writable.
        // Best-effort check: a concurrent writer can still create the id
        // between this check and the write.
        let mut conflicts = Vec::new();
        for (chunk_id, _) in &new_vectors {
            let owned_by_other = match self.document_store.get_chunk(chunk_id).await? {
                Some(chunk) => chunk.parent_id != parent_id,
                // A standalone document registered under this exact id (some
                // backends keep it only in the parent table).
                None => self
                    .document_store
                    .get_parent_document(chunk_id)
                    .await?
                    .is_some(),
            };
            if owned_by_other {
                conflicts.push(chunk_id.clone());
            }
        }
        if !conflicts.is_empty() {
            return Err(VectorStoreError::DocumentConflict(format!(
                "chunk ids for parent {parent_id:?} collide with other documents: {}; \
                 rename or delete those documents before chunking this parent",
                conflicts.join(", ")
            )));
        }

        let mut document = document;
        document.id = Some(parent_id.clone());
        let (stored_parent, chunk_ids) = match self
            .document_store
            .add_parent_document(document, chunk_size)
            .await
        {
            Ok(stored) => stored,
            Err(error) => {
                // The store may have written the parent row before failing:
                // clear any partial state and restore the snapshot.
                if let Err(cleanup) = self.document_store.delete_parent_document(&parent_id).await {
                    log::error!(
                        "chunked store: rollback cleanup failed for `{parent_id}`: {cleanup}"
                    );
                }
                if let Err(restore) = self
                    .restore_plain_state(
                        &parent_id,
                        previous_parent,
                        previous_chunks,
                        previous_vectors,
                    )
                    .await
                {
                    log::error!(
                        "chunked store: rollback restore failed for `{parent_id}`: {restore}"
                    );
                }
                return Err(error);
            }
        };
        debug_assert_eq!(stored_parent, parent_id);

        {
            let mut vectors = self.vectors.write().await;
            for old in &previous_chunks {
                vectors.remove(&old.chunk_id);
            }
            for (chunk_id, embedding) in new_vectors {
                vectors.insert(
                    chunk_id.clone(),
                    VectorEntry {
                        chunk_id,
                        embedding,
                    },
                );
            }
        }

        Ok((parent_id, chunk_ids))
    }

    /// Gets the vector for a chunk_id (M4: O(1) HashMap lookup)
    pub async fn get_embedding(
        &self,
        chunk_id: &str,
    ) -> Result<Option<Vec<f32>>, VectorStoreError> {
        let vectors = self.vectors.read().await;
        Ok(vectors.get(chunk_id).map(|e| e.embedding.clone()))
    }

    /// Gets the number of stored vectors
    pub async fn vector_count(&self) -> usize {
        let vectors = self.vectors.read().await;
        vectors.len()
    }
}

#[async_trait]
impl VectorStore for ChunkedVectorStore {
    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // The trait default deletes each id before writing, which bypasses the
        // ownership pre-check in `add_documents` and can destroy another
        // parent's chunk. `add_documents` is already an upsert for same-id
        // documents (the document store replaces the parent/chunk rows and the
        // vector entry) and validates the whole batch before the first write.
        self.add_documents(documents, embeddings).await
    }

    fn upsert_is_in_place(&self) -> bool {
        // `add_documents` validates the whole batch before replacing rows by id.
        true
    }

    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        // Validate the whole batch before the first insert so a bad vector does
        // not leave earlier documents and vectors behind.
        for (index, embedding) in embeddings.iter().enumerate() {
            if embedding.is_empty() {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding at index {index} is empty; every document needs a vector"
                )));
            }
            if embedding.len() != self.vector_size {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding dimension {} does not match stored dimension {} at index {index}",
                    embedding.len(),
                    self.vector_size
                )));
            }
        }

        let mut ids = Vec::new();

        // Resolve ids up front so the whole batch can be checked before the
        // first write. An independent document whose id happens to equal a
        // chunk id of another parent (`p::0`) would otherwise replace that
        // chunk — the reverse of the auto-chunking collision.
        let resolved_ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        let mut conflicts = Vec::new();
        for id in &resolved_ids {
            if let Some(chunk) = self.document_store.get_chunk(id).await? {
                // A document that is its own parent (normal add) is an update;
                // a chunk of another parent is not ours to overwrite.
                if chunk.parent_id != id.as_str() {
                    conflicts.push(id.clone());
                }
            }
        }
        if !conflicts.is_empty() {
            return Err(VectorStoreError::DocumentConflict(format!(
                "document ids already used by another parent's chunks: {}; \
                 rename or delete those documents first",
                conflicts.join(", ")
            )));
        }

        for ((document, embedding), chunk_id) in
            documents.into_iter().zip(embeddings).zip(resolved_ids)
        {
            // Chunked writes, plain overwrites and deletes for the same id share
            // this gate, so they cannot interleave inside this process.
            let gate = self.acquire_parent_lock(&chunk_id);
            let _guard = Arc::clone(&gate.gate).lock_owned().await;

            // One id for both stores: the document store must store under the
            // same id the vector index uses, otherwise the returned id cannot
            // retrieve the document.
            let mut document = document;
            document.id = Some(chunk_id.clone());

            // Snapshot the previous state so a failed write restores it instead
            // of leaving the id half-updated.
            let previous_parent = self.document_store.get_parent_document(&chunk_id).await?;
            let previous_chunks = self.document_store.get_chunks_for_parent(&chunk_id).await?;
            let previous_vectors: Vec<(String, Vec<f32>)> = {
                let index = self.vectors.read().await;
                previous_chunks
                    .iter()
                    .map(|chunk| &chunk.chunk_id)
                    .chain(std::iter::once(&chunk_id))
                    .filter_map(|id| {
                        index
                            .get(id)
                            .map(|entry| (id.clone(), entry.embedding.clone()))
                    })
                    .collect()
            };

            // Switching an id from a chunked parent to a plain document must
            // drop the old chunk rows, mapping and vectors; otherwise the stale
            // chunks stay readable and keep showing up in retrieval.
            let was_chunked = previous_chunks
                .iter()
                .any(|chunk| chunk.chunk_id != chunk_id);
            if was_chunked {
                self.delete_document_locked(&chunk_id).await?;
            }

            #[cfg(test)]
            let injected_failure = self
                .fail_next_plain_write
                .swap(false, std::sync::atomic::Ordering::SeqCst);
            #[cfg(not(test))]
            let injected_failure = false;

            let write_result = if injected_failure {
                Err(VectorStoreError::StorageError(
                    "injected plain-document write failure".to_string(),
                ))
            } else {
                match self.document_store.add_document(document).await {
                    Ok(stored_id) => {
                        match self.add_chunk_vector(stored_id.clone(), embedding).await {
                            Ok(()) => Ok(stored_id),
                            Err(error) => Err(error),
                        }
                    }
                    Err(error) => Err(error),
                }
            };

            let stored_id = match write_result {
                Ok(stored_id) => stored_id,
                Err(error) => {
                    // The injected failure fires before anything is written, so
                    // there is no partial new state to clean up in that case.
                    if !injected_failure {
                        if let Err(cleanup) = self.document_store.delete_document(&chunk_id).await {
                            log::error!(
                                "chunked store: rollback cleanup failed for `{chunk_id}`: {cleanup}"
                            );
                        }
                    }
                    if let Err(restore) = self
                        .restore_plain_state(
                            &chunk_id,
                            previous_parent,
                            previous_chunks,
                            previous_vectors,
                        )
                        .await
                    {
                        log::error!(
                            "chunked store: rollback restore failed for `{chunk_id}`: {restore}"
                        );
                    }
                    return Err(error);
                }
            };

            ids.push(stored_id);
        }

        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        // Q2: no longer hard-filters score > 0 — top-k must be returned even for all-negative
        // corpora; whether to set a threshold is the caller's explicit choice via similarity_search_with_min_score.
        self.similarity_search_with_min_score(query_embedding, k, None)
            .await
    }

    async fn similarity_search_with_min_score(
        &self,
        query_embedding: &[f32],
        k: usize,
        min_score: Option<f32>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let vectors = self.vectors.read().await;
        self.validate_query_dimension(&vectors, query_embedding)?;

        // compute similarity for all vectors, filter by threshold first, then take top-k (Q2)
        let mut results: Vec<(String, f32)> = vectors
            .values()
            .filter_map(|entry| {
                let score = cosine_similarity(query_embedding, &entry.embedding).unwrap_or(0.0);
                if min_score.is_none_or(|t| score >= t) {
                    Some((entry.chunk_id.clone(), score))
                } else {
                    None
                }
            })
            .collect();

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Fetch documents in batches and keep going until k valid results are
        // collected: a top-ranked vector whose chunk document is missing must
        // not starve the results.
        let mut search_results: Vec<SearchResult> = Vec::new();
        let mut start = 0usize;
        while search_results.len() < k && start < results.len() {
            let end = (start + k.max(1)).min(results.len());
            let batch = &results[start..end];
            let fetched: Vec<Option<SearchResult>> =
                future::join_all(batch.iter().map(|(chunk_id, score)| async move {
                    self.fetch_chunk_document(chunk_id)
                        .await
                        .map(|document| SearchResult {
                            document,
                            score: *score,
                        })
                }))
                .await;

            for result in fetched.into_iter().flatten() {
                search_results.push(result);
                if search_results.len() >= k {
                    break;
                }
            }
            start = end;
        }

        Ok(search_results)
    }

    /// S3: chunked-store metadata filtering.
    ///
    /// The vector index carries no metadata, so filtering requires fetching documents from the
    /// document store by chunk_id. The semantics are "score everything → scan descending,
    /// filtering each item by metadata → stop once k items are collected", guaranteeing the
    /// top-k by similarity after filtering (rather than truncating first and filtering later).
    ///
    /// §4 (map-reduce): the per-candidate document fetches no longer happen one serial
    /// round-trip at a time. All candidates are batch-prefetched in parallel (map step),
    /// then reduced in descending-score order with the metadata filter and early-stop —
    /// identical results, a single latency turn instead of O(candidates) awaits.
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        // filter: None → delegate to plain retrieval (no filtering).
        let Some(filter) = filter else {
            return self.similarity_search(query_embedding, k).await;
        };

        let vectors = self.vectors.read().await;
        self.validate_query_dimension(&vectors, query_embedding)?;

        // 1. score everything
        let mut scored: Vec<(String, f32)> = vectors
            .values()
            .map(|entry| {
                let score = cosine_similarity(query_embedding, &entry.embedding).unwrap_or(0.0);
                (entry.chunk_id.clone(), score)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // 2. map: batch-prefetch every candidate's document in parallel (one latency
        //    turn instead of O(candidates) serial round trips). Missing documents / read
        //    failures are logged and dropped, as before.
        let fetched: HashMap<String, Document> =
            future::join_all(scored.iter().map(|(chunk_id, _score)| async move {
                let doc = self.fetch_chunk_document(chunk_id).await;
                doc.map(|d| (chunk_id.clone(), d))
            }))
            .await
            .into_iter()
            .flatten()
            .collect();

        // 3. reduce: scan descending, filter by metadata, stop once k items are
        //    collected — preserves the top-k-by-similarity-after-filter guarantee.
        let mut results: Vec<SearchResult> = Vec::new();
        for (chunk_id, score) in scored {
            if results.len() >= k {
                break;
            }
            let Some(doc) = fetched.get(&chunk_id) else {
                continue;
            };
            if filter.matches(&doc.metadata) {
                results.push(SearchResult {
                    document: doc.clone(),
                    score,
                });
            }
        }

        Ok(results)
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        self.document_store.get_chunk_document(id).await
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        let vectors = self.vectors.read().await;
        Ok(vectors.get(id).map(|e| e.embedding.clone()))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        // Share the same-parent gate with chunked writes and plain overwrites.
        let gate = self.acquire_parent_lock(id);
        let _guard = Arc::clone(&gate.gate).lock_owned().await;
        self.delete_document_locked(id).await
    }

    async fn count(&self) -> usize {
        self.vector_count().await
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        ChunkedDocumentStoreTrait::clear(&*self.document_store).await?;

        let mut vectors = self.vectors.write().await;
        vectors.clear();

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_embedding(content: &str) -> Vec<f32> {
        let len = content.len() as f32;
        vec![len / 100.0, 0.0, 0.0]
    }

    #[tokio::test]
    async fn test_chunked_vector_store_basic() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 3);

        let chunk_id = "chunk_001".to_string();
        let embedding = vec![1.0, 0.0, 0.0];

        vector_store
            .add_chunk_vector(chunk_id.clone(), embedding.clone())
            .await
            .unwrap();

        assert_eq!(vector_store.vector_count().await, 1);

        let retrieved = vector_store.get_embedding(&chunk_id).await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap(), embedding);
    }

    #[tokio::test]
    async fn test_similarity_search() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 3);

        vector_store
            .add_chunk_vector("chunk_001".to_string(), vec![1.0, 0.0, 0.0])
            .await
            .unwrap();
        vector_store
            .add_chunk_vector("chunk_002".to_string(), vec![0.0, 1.0, 0.0])
            .await
            .unwrap();

        doc_store
            .add_document(Document::new("Rust content").with_id("chunk_001"))
            .await
            .unwrap();
        doc_store
            .add_document(Document::new("Python content").with_id("chunk_002"))
            .await
            .unwrap();

        let query = vec![0.9, 0.1, 0.0];
        let results = vector_store.similarity_search(&query, 2).await.unwrap();

        assert_eq!(results.len(), 2);
        assert!(results[0].score > results[1].score);
    }

    #[tokio::test]
    async fn test_add_parent_document() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 3);

        let doc = Document::new("这是一段很长的测试文本，用于验证分割功能。").with_id("parent_001");

        let (parent_id, chunk_ids) = vector_store
            .add_parent_document(doc, 20, mock_embedding)
            .await
            .unwrap();

        assert_eq!(parent_id, "parent_001");
        assert!(chunk_ids.len() > 1);
        assert_eq!(vector_store.vector_count().await, chunk_ids.len());
    }

    /// Cross-backend chunk-id contract (§4): every chunking backend must yield the
    /// same deterministic `{parent}::{segment}` id via `crate::chunk_id`. The four
    /// backends originally drifted between `_` (mongo), `:chunk:` (redis / sqlite)
    /// and `::` (in-memory); they are now unified on `::`. This test pins the
    /// canonical shape and proves the in-memory auto-split honors the shared
    /// helper, so the other backends (which route through the same helper) inherit
    /// the identical contract.
    #[tokio::test]
    async fn test_chunk_id_contract_shared_separator() {
        // 1. Pin the canonical shape for the whole crate.
        assert_eq!(crate::CHUNK_ID_SEPARATOR, "::");
        assert_eq!(crate::chunk_id("doc-7", 0), "doc-7::0");
        assert_eq!(crate::chunk_id("doc-7", 3), "doc-7::3");

        // 2. The in-memory chunked store must emit `crate::chunk_id`-shaped ids for
        //    every chunk of an auto-split parent (a regression against any
        //    parallel `_` / `:chunk:` construction).
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let doc = Document::new(
            "这是一段很长的测试文本，用于验证跨后端 chunk id 契约。它必须被自动切分成多个片段，\
             以便逐一断言每个片段都由统一的 `::` 分隔符生成，而不是各自后端私自的 `_` 或 `:chunk:`。",
        )
        .with_id("parent-9");

        let (parent_id, chunk_ids) = doc_store.add_parent_document(doc, 15).await.unwrap();
        assert_eq!(parent_id, "parent-9");
        assert!(
            chunk_ids.len() > 1,
            "expected auto-split into multiple chunks"
        );
        for (i, cid) in chunk_ids.iter().enumerate() {
            assert_eq!(*cid, crate::chunk_id(&parent_id, i), "chunk #{i} id");
        }
    }

    /// Q2: similarity_search still returns top-k for an all-non-positive corpus (no longer emptied
    /// by a hard score > 0 filter), and similarity_search_with_min_score allows explicit filtering.
    #[tokio::test]
    async fn test_negative_scores_not_dropped() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 2);

        for (cid, v) in [
            ("chunk_001", vec![0.0, 1.0]),
            ("chunk_002", vec![-1.0, 0.0]),
            ("chunk_003", vec![0.0, -1.0]),
        ] {
            vector_store
                .add_chunk_vector(cid.to_string(), v)
                .await
                .unwrap();
            doc_store
                .add_document(Document::new(cid).with_id(cid))
                .await
                .unwrap();
        }

        let query = vec![1.0, 0.0];

        let results = vector_store.similarity_search(&query, 3).await.unwrap();
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| r.score <= 0.0));

        let filtered = vector_store
            .similarity_search_with_min_score(&query, 3, Some(-0.5))
            .await
            .unwrap();
        assert_eq!(filtered.len(), 2);
    }

    /// S3: chunked-store metadata filtering — filtering happens before top-k, returning the similarity top-k among matching documents.
    #[tokio::test]
    async fn test_similarity_search_with_filter() {
        use crate::FilterOp;

        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 3);

        vector_store
            .add_chunk_vector("chunk_001".to_string(), vec![1.0, 0.0, 0.0])
            .await
            .unwrap();
        vector_store
            .add_chunk_vector("chunk_002".to_string(), vec![0.0, 1.0, 0.0])
            .await
            .unwrap();
        vector_store
            .add_chunk_vector("chunk_003".to_string(), vec![0.9, 0.1, 0.0])
            .await
            .unwrap();

        doc_store
            .add_document(
                Document::new("rust doc")
                    .with_id("chunk_001")
                    .with_metadata("lang", "rust"),
            )
            .await
            .unwrap();
        doc_store
            .add_document(
                Document::new("python doc")
                    .with_id("chunk_002")
                    .with_metadata("lang", "python"),
            )
            .await
            .unwrap();
        doc_store
            .add_document(
                Document::new("rust legacy")
                    .with_id("chunk_003")
                    .with_metadata("lang", "rust"),
            )
            .await
            .unwrap();

        let query = vec![1.0, 0.0, 0.0];

        // single condition: only rust documents are returned, in similarity descending order (chunk_001 > chunk_003)
        let eq = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let r = vector_store
            .similarity_search_with_filter(&query, 5, Some(&eq))
            .await
            .unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].document.content, "rust doc");
        assert_eq!(r[1].document.content, "rust legacy");

        // k applies after filtering
        let r = vector_store
            .similarity_search_with_filter(&query, 1, Some(&eq))
            .await
            .unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].document.content, "rust doc");

        // filter: None behaves identically to similarity_search
        let none = vector_store
            .similarity_search_with_filter(&query, 5, None)
            .await
            .unwrap();
        let base = vector_store.similarity_search(&query, 5).await.unwrap();
        assert_eq!(none.len(), base.len());
    }

    #[tokio::test]
    async fn test_dimension_validation() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let vector_store = ChunkedVectorStore::new(doc_store.clone(), 128);

        let result = vector_store
            .add_chunk_vector("chunk_001".to_string(), vec![1.0, 0.0])
            .await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn add_documents_returns_ids_that_retrieve_the_documents() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        let ids = store
            .add_documents(vec![Document::new("content")], vec![vec![1.0, 0.0, 0.0]])
            .await
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert!(store.get_document(&ids[0]).await.unwrap().is_some());

        let results = store.similarity_search(&[1.0, 0.0, 0.0], 1).await.unwrap();
        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn a_bad_batch_leaves_no_partial_documents() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        let error = store
            .add_documents(
                vec![Document::new("good"), Document::new("bad")],
                vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("dimension"), "{error}");
        assert_eq!(store.count().await, 0);
    }

    #[tokio::test]
    async fn a_query_with_the_wrong_dimension_is_rejected() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);
        store
            .add_chunk_vector("chunk", vec![1.0, 0.0, 0.0])
            .await
            .unwrap();

        let error = store.similarity_search(&[1.0], 1).await.unwrap_err();
        assert!(error.to_string().contains("dimension"), "{error}");
    }

    #[tokio::test]
    async fn replacing_a_parent_drops_its_old_chunk_vectors() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        let (_, old_chunks) = store
            .add_parent_document(Document::new("a".repeat(100)).with_id("parent"), 10, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        assert!(old_chunks.len() > 1);
        assert_eq!(store.vector_count().await, old_chunks.len());

        let (_, new_chunks) = store
            .add_parent_document(Document::new("short").with_id("parent"), 10, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        assert_eq!(new_chunks.len(), 1);
        assert_eq!(store.vector_count().await, 1);
    }
}

#[cfg(test)]
mod retrieval_integrity_tests {
    use super::*;

    #[tokio::test]
    async fn deleting_a_chunk_removes_its_content() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);
        let (_, chunks) = store
            .add_parent_document(Document::new("a".repeat(100)).with_id("parent"), 10, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();

        let chunk_id = chunks[0].clone();
        store.delete_document(&chunk_id).await.unwrap();
        assert!(store.get_document(&chunk_id).await.unwrap().is_none());
        assert!(store.get_embedding(&chunk_id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn search_backfills_when_the_top_vector_has_no_document() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store.clone(), 3);

        store
            .add_chunk_vector("missing", vec![1.0, 0.0, 0.0])
            .await
            .unwrap();
        store
            .add_chunk_vector("valid", vec![0.9, 0.1, 0.0])
            .await
            .unwrap();
        doc_store
            .add_document(Document::new("valid").with_id("valid"))
            .await
            .unwrap();

        let results = store.similarity_search(&[1.0, 0.0, 0.0], 1).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].document.id.as_deref(), Some("valid"));
    }
}

#[cfg(test)]
mod replacement_atomicity_tests {
    use super::*;

    #[tokio::test]
    async fn failed_parent_replacement_keeps_the_original_content() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        store
            .add_parent_document(
                Document::new("original content").with_id("parent"),
                20,
                |_| vec![1.0, 0.0, 0.0],
            )
            .await
            .unwrap();

        let error = store
            .add_parent_document(
                Document::new("replacement content").with_id("parent"),
                20,
                |_| vec![1.0, 0.0],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("dimension"), "{error}");

        let results = store.similarity_search(&[1.0, 0.0, 0.0], 1).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].document.content, "original content");
    }

    /// The per-parent lock table must not grow with every parent id ever seen.
    #[tokio::test]
    async fn parent_lock_entries_are_reclaimed_after_use() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        for parent in ["p1", "p2", "p3"] {
            store
                .add_parent_document(Document::new("some content").with_id(parent), 4, |_| {
                    vec![1.0, 0.0, 0.0]
                })
                .await
                .unwrap();
        }

        assert!(
            store
                .parent_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "parent lock entries must be removed once the gate is released"
        );
    }

    /// Auto-chunking must not overwrite an independent document whose id
    /// happens to match a generated chunk id (`p::0`).
    #[tokio::test]
    async fn chunk_ids_colliding_with_an_independent_document_are_rejected() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        store
            .add_documents(
                vec![Document::new("independent content").with_id("p::0")],
                vec![vec![1.0, 0.0, 0.0]],
            )
            .await
            .unwrap();

        let err = store
            .add_parent_document(Document::new("parent content").with_id("p"), 4, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, VectorStoreError::DocumentConflict(_)),
            "expected DocumentConflict, got {err:?}"
        );

        assert_eq!(
            store.get_document("p::0").await.unwrap().unwrap().content,
            "independent content"
        );
        assert_eq!(store.vector_count().await, 1);
    }

    /// The reverse order of the auto-chunking collision: adding a standalone
    /// document whose id equals an existing parent chunk must be rejected
    /// instead of replacing that chunk.
    #[tokio::test]
    async fn add_documents_must_not_overwrite_another_parents_chunk() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        store
            .add_parent_document(Document::new("parent content").with_id("p"), 4, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        let original = store.get_document("p::0").await.unwrap().unwrap();

        let err = store
            .add_documents(
                vec![Document::new("standalone").with_id("p::0")],
                vec![vec![0.0, 1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, VectorStoreError::DocumentConflict(_)),
            "expected DocumentConflict, got {err:?}"
        );

        let kept = store.get_document("p::0").await.unwrap().unwrap();
        assert_eq!(kept.content, original.content);
    }

    /// The same protection must hold for `upsert_documents`: it must not take
    /// the trait default's delete-then-add path around the ownership check.
    #[tokio::test]
    async fn upsert_documents_must_not_overwrite_another_parents_chunk() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store, 3);

        store
            .add_parent_document(Document::new("parent content").with_id("p"), 4, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        let original = store.get_document("p::0").await.unwrap().unwrap();

        let err = store
            .upsert_documents(
                vec![Document::new("standalone").with_id("p::0")],
                vec![vec![0.0, 1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, VectorStoreError::DocumentConflict(_)),
            "expected DocumentConflict, got {err:?}"
        );

        let kept = store.get_document("p::0").await.unwrap().unwrap();
        assert_eq!(kept.content, original.content);
    }

    /// Switching a chunked parent to a plain document must remove its old chunk
    /// rows and vectors; otherwise the stale chunks stay readable and searchable.
    #[tokio::test]
    async fn plain_document_overwrite_removes_old_chunks() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store.clone(), 3);
        store
            .add_parent_document(Document::new("parent content").with_id("p"), 4, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        assert!(store.get_document("p::0").await.unwrap().is_some());

        store
            .upsert_documents(
                vec![Document::new("plain replacement").with_id("p")],
                vec![vec![0.0, 1.0, 0.0]],
            )
            .await
            .unwrap();

        assert_eq!(
            store.get_document("p").await.unwrap().unwrap().content,
            "plain replacement"
        );
        assert!(
            store.get_document("p::0").await.unwrap().is_none(),
            "the old chunk must be removed when the id becomes a plain document"
        );
        assert_eq!(
            doc_store.get_chunks_for_parent("p").await.unwrap().len(),
            1,
            "only the plain document's own chunk remains"
        );
        assert_eq!(store.vector_count().await, 1);
    }

    /// A failed plain-document overwrite must restore the previous chunked
    /// state (rows, mapping and vectors), not leave the id half-converted.
    #[tokio::test]
    async fn failed_plain_overwrite_restores_the_previous_state() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store.clone(), 3);
        store
            .add_parent_document(Document::new("parent content").with_id("p"), 4, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        let before = store.get_document("p::0").await.unwrap().unwrap().content;
        let vectors_before = store.vector_count().await;

        store
            .fail_next_plain_write
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = store
            .upsert_documents(
                vec![Document::new("plain replacement").with_id("p")],
                vec![vec![0.0, 1.0, 0.0]],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected"), "{error}");

        // `get_document` reads chunk rows; a chunked parent has no chunk with the
        // parent id, so read the parent through the document store.
        assert_eq!(
            doc_store
                .get_parent_document("p")
                .await
                .unwrap()
                .unwrap()
                .content,
            "parent content"
        );
        assert_eq!(
            store.get_document("p::0").await.unwrap().unwrap().content,
            before
        );
        assert_eq!(store.vector_count().await, vectors_before);
    }

    /// A real partial write (parent row stored, chunks not) must restore the
    /// previous parent, chunks and vectors.
    #[tokio::test]
    async fn failed_parent_replacement_restores_the_previous_state() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store.clone(), 3);
        store
            .add_parent_document(Document::new("original content").with_id("p"), 20, |_| {
                vec![1.0, 0.0, 0.0]
            })
            .await
            .unwrap();
        let before_parent = doc_store
            .get_parent_document("p")
            .await
            .unwrap()
            .unwrap()
            .content;
        let before_chunks = doc_store.get_chunks_for_parent("p").await.unwrap().len();
        let before_vectors = store.vector_count().await;

        doc_store
            .fail_next_add_parent
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = store
            .add_parent_document(
                Document::new("replacement content").with_id("p"),
                20,
                |_| vec![0.0, 1.0, 0.0],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected"), "{error}");

        assert_eq!(
            doc_store
                .get_parent_document("p")
                .await
                .unwrap()
                .unwrap()
                .content,
            before_parent
        );
        assert_eq!(
            doc_store.get_chunks_for_parent("p").await.unwrap().len(),
            before_chunks
        );
        assert_eq!(store.vector_count().await, before_vectors);
    }

    /// Same-parent chunked writes are serialized: the gauge must never observe
    /// two `add_parent_document` bodies running at once.
    #[tokio::test]
    async fn concurrent_parent_writes_are_serialized() {
        let store = Arc::new(ChunkedVectorStore::new(
            Arc::new(ChunkedDocumentStore::new()),
            3,
        ));

        let first = {
            let store = store.clone();
            tokio::spawn(async move {
                store
                    .add_parent_document(
                        Document::new("first version content").with_id("p"),
                        8,
                        |_| vec![1.0, 0.0, 0.0],
                    )
                    .await
            })
        };
        let second = {
            let store = store.clone();
            tokio::spawn(async move {
                store
                    .add_parent_document(
                        Document::new("second version content").with_id("p"),
                        8,
                        |_| vec![0.0, 1.0, 0.0],
                    )
                    .await
            })
        };

        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();

        assert_eq!(
            store
                .max_concurrent_parent_writes
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "same-parent chunked writes must not overlap"
        );
    }
}

#[cfg(test)]
mod unsplit_delete_tests {
    use super::*;

    #[tokio::test]
    async fn deleting_an_unsplit_document_removes_the_parent_copy() {
        let doc_store = Arc::new(ChunkedDocumentStore::new());
        let store = ChunkedVectorStore::new(doc_store.clone(), 3);
        let ids = store
            .add_documents(vec![Document::new("content")], vec![vec![1.0, 0.0, 0.0]])
            .await
            .unwrap();

        store.delete_document(&ids[0]).await.unwrap();
        assert!(store.get_document(&ids[0]).await.unwrap().is_none());
        assert!(doc_store
            .get_parent_document(&ids[0])
            .await
            .unwrap()
            .is_none());
    }
}
