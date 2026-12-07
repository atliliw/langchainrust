// lc-vector-stores/src/file_store.rs
//! File-persistent vector store
//!
//! Persists documents and vectors to a local file (JSON serialization), suitable for personal
//! knowledge bases and offline scenarios. Fills the gap between InMemory (not persistent) and
//! external databases (too heavy), similar to SQLite vs MySQL.
//!
//! # Usage
//! ```ignore
//! use lc_vector_stores::FileVectorStore;
//! use std::path::PathBuf;
//!
//! let store = FileVectorStore::new(PathBuf::from("./my_vectors.json"), 1536).unwrap();
//! // add_documents / similarity_search share the same interface as InMemoryVectorStore
//! // every insert/delete is automatically persisted to disk
//! ```

use crate::{
    cosine_similarity, namespaced_storage_key, validate_document_id, validate_namespace, Document,
    MetadataFilter, SearchResult, VectorDocument, VectorStore, VectorStoreError,
};
use async_trait::async_trait;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokio::sync::RwLock;
use uuid::Uuid;

/// Validates and inserts one batch into `data` under `namespace`.
fn insert_batch(
    data: &mut FileStoreData,
    documents: Vec<Document>,
    embeddings: Vec<Vec<f32>>,
    namespace: &str,
) -> Result<Vec<String>, VectorStoreError> {
    if documents.len() != embeddings.len() {
        return Err(VectorStoreError::StorageError(
            "document count and embedding count mismatch".to_string(),
        ));
    }

    // Validate the whole batch before mutating anything, so a bad embedding in
    // the middle cannot leave earlier items in memory while returning an error.
    for (index, embedding) in embeddings.iter().enumerate() {
        if embedding.is_empty() {
            return Err(VectorStoreError::StorageError(format!(
                "embedding at index {index} is empty; every document needs a vector"
            )));
        }
        if embedding.len() != data.dimension {
            return Err(VectorStoreError::StorageError(format!(
                "embedding dimension {} does not match storage dimension {}",
                embedding.len(),
                data.dimension
            )));
        }
    }

    // Reject ids that could forge a namespaced key before mutating anything.
    for document in &documents {
        if let Some(id) = &document.id {
            validate_document_id(id)?;
        }
    }

    let mut ids = Vec::new();
    for (doc, embedding) in documents.into_iter().zip(embeddings) {
        let id = doc.id.clone().unwrap_or_else(|| Uuid::new_v4().to_string());
        validate_document_id(&id)?;
        data.documents.insert(
            namespaced_storage_key(namespace, &id),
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

/// Rejects a query whose dimension differs from the store's vectors instead of
/// silently scoring every document as zero similarity.
fn validate_query_dimension(
    data: &FileStoreData,
    query_embedding: &[f32],
) -> Result<(), VectorStoreError> {
    if data.documents.is_empty() {
        return Ok(());
    }
    if query_embedding.is_empty() {
        return Err(VectorStoreError::StorageError(
            "query embedding is empty; the store contains non-empty vectors".to_string(),
        ));
    }
    if query_embedding.len() != data.dimension {
        return Err(VectorStoreError::StorageError(format!(
            "query embedding dimension {} does not match stored dimension {}",
            query_embedding.len(),
            data.dimension
        )));
    }
    Ok(())
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// Cross-instance exclusive lock backed by an OS advisory record lock
/// (`flock` on Unix, `LockFileEx` on Windows) on `<store>.lock`.
///
/// The in-process `revision` mutex only serializes writes inside one
/// `FileVectorStore`; two instances pointed at the same path could both read
/// the same revision, pass the check, and then overwrite each other. Holding
/// this guard across the check-and-write makes that window atomic.
///
/// The OS releases the lock when the holder exits, so a crashed writer never
/// leaves a stale lock behind, and a live but slow writer keeps ownership for
/// as long as its file handle is open. Contenders retry with a bounded
/// deadline instead of guessing from the lock file's timestamp.
struct FileLock {
    file: std::fs::File,
}

impl Drop for FileLock {
    fn drop(&mut self) {
        // Dropping the handle would also release it; unlock eagerly so the
        // window closes before the rest of the guard is torn down.
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

const LOCK_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const LOCK_RETRY_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

async fn acquire_file_lock(path: &Path) -> Result<FileLock, VectorStoreError> {
    let mut lock_name = path.as_os_str().to_os_string();
    lock_name.push(".lock");
    let lock_path = PathBuf::from(lock_name);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to open vector store lock {}: {error}",
                lock_path.display()
            ))
        })?;
    let deadline = std::time::Instant::now() + LOCK_WAIT_TIMEOUT;

    loop {
        match fs4::FileExt::try_lock(&file) {
            Ok(()) => return Ok(FileLock { file }),
            Err(fs4::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    return Err(VectorStoreError::StorageError(format!(
                        "timed out waiting for vector store lock {}",
                        lock_path.display()
                    )));
                }
                tokio::time::sleep(LOCK_RETRY_INTERVAL).await;
            }
            Err(fs4::TryLockError::Error(error)) => {
                return Err(VectorStoreError::StorageError(format!(
                    "failed to acquire vector store lock {}: {error}",
                    lock_path.display()
                )))
            }
        }
    }
}

/// Writes to a temporary file, then renames, so a crash cannot leave a torn JSON file.
///
/// The temporary name includes the complete original file name plus a unique
/// suffix: `data.json` and `data.bin` in one directory must not share
/// `data.json.tmp`, and two writers on the same store must not share a temp
/// file even if a lock is ever bypassed.
async fn write_file(path: &Path, bytes: &[u8]) -> Result<(), VectorStoreError> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "vector-store".to_string());
    let tmp_path = path.with_file_name(format!("{file_name}.tmp.{}", Uuid::new_v4()));
    let result = async {
        tokio::fs::write(&tmp_path, bytes).await.map_err(|e| {
            VectorStoreError::StorageError(format!("failed to write temporary file: {e}"))
        })?;
        tokio::fs::rename(&tmp_path, path)
            .await
            .map_err(|e| VectorStoreError::StorageError(format!("failed to rename file: {e}")))
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&tmp_path).await;
    }
    result
}

/// Persistent data structure (serialized as JSON)
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct FileStoreData {
    /// Vector dimension (for validation)
    dimension: usize,
    /// Documents + vectors
    documents: HashMap<String, VectorDocument>,
}

/// File-persistent vector store
///
/// Vectors + metadata are serialized to JSON on disk, loaded at startup, and written back
/// automatically after inserts/deletes. Uses `RwLock` for concurrency safety: read operations
/// take a read lock, write operations take a write lock plus persistence.
pub struct FileVectorStore {
    /// Storage file path
    path: PathBuf,
    /// Vector dimension
    dimension: usize,
    /// In-memory data (kept in sync with the file)
    data: RwLock<FileStoreData>,
    /// Hash of the file content this instance last read/wrote. Used to detect
    /// another instance overwriting the file behind our back.
    revision: tokio::sync::Mutex<u64>,
}

impl FileVectorStore {
    /// Reads and parses the backing file, returning its data and content hash.
    async fn load_data(path: &Path) -> Result<(FileStoreData, u64), VectorStoreError> {
        let bytes = tokio::fs::read(path)
            .await
            .map_err(|e| VectorStoreError::StorageError(format!("failed to read file: {}", e)))?;
        let data = serde_json::from_slice::<FileStoreData>(&bytes)
            .map_err(|e| VectorStoreError::StorageError(format!("failed to parse file: {}", e)))?;
        Ok((data, hash_bytes(&bytes)))
    }

    /// Creates or loads a file vector store
    ///
    /// If the file already exists, loads its data; otherwise creates an empty store.
    ///
    /// # Arguments
    /// * `path` - storage file path (a `.json` extension is recommended)
    /// * `dimension` - vector dimension (for validation; when a file exists the file wins)
    pub async fn new(path: PathBuf, dimension: usize) -> Result<Self, VectorStoreError> {
        let (data, revision) = if path.exists() {
            Self::load_data(&path).await?
        } else {
            // The lock lives next to the store file, so the parent directory
            // must exist before opening it; otherwise a fresh nested path fails
            // before it ever reaches the create branch.
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    tokio::fs::create_dir_all(parent).await.map_err(|e| {
                        VectorStoreError::StorageError(format!("failed to create directory: {}", e))
                    })?;
                }
            }
            // The first creator also races other instances: hold the same lock
            // and re-check after acquiring it, so two `new` calls cannot both
            // initialize the file.
            let _lock = acquire_file_lock(&path).await?;
            if path.exists() {
                Self::load_data(&path).await?
            } else {
                let data = FileStoreData {
                    dimension,
                    documents: HashMap::new(),
                };
                let json = serde_json::to_vec(&data).map_err(|e| {
                    VectorStoreError::StorageError(format!("failed to serialize: {}", e))
                })?;
                write_file(&path, &json).await?;
                let revision = hash_bytes(&json);
                (data, revision)
            }
        };

        Ok(Self {
            path,
            dimension: data.dimension,
            data: RwLock::new(data),
            revision: tokio::sync::Mutex::new(revision),
        })
    }

    /// Persists the current data to disk.
    ///
    /// Refuses to write when the file changed since this instance last read or
    /// wrote it: two `FileVectorStore` instances on one path would otherwise
    /// silently overwrite each other's inserts.
    async fn persist(&self, data: &FileStoreData) -> Result<(), VectorStoreError> {
        let json = serde_json::to_vec(data)
            .map_err(|e| VectorStoreError::StorageError(format!("failed to serialize: {}", e)))?;
        let _lock = acquire_file_lock(&self.path).await?;
        let mut revision = self.revision.lock().await;

        match tokio::fs::read(&self.path).await {
            Ok(current) if hash_bytes(&current) != *revision => {
                return Err(VectorStoreError::StorageError(
                    "vector store file was modified by another instance; reload before writing"
                        .to_string(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(VectorStoreError::StorageError(format!(
                    "failed to read file before write: {error}"
                )))
            }
        }

        write_file(&self.path, &json).await?;
        *revision = hash_bytes(&json);
        Ok(())
    }

    /// Returns the vector dimension
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the storage file path
    pub fn path(&self) -> &PathBuf {
        &self.path
    }
}

#[async_trait]
impl VectorStore for FileVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        let mut data = self.data.write().await;
        // Mutate a copy and commit only after the disk write completes. If the
        // task is cancelled while waiting for persistence (or the write fails),
        // the in-memory state still matches the file.
        let mut updated = data.clone();
        let ids = insert_batch(&mut updated, documents, embeddings, "")?;
        self.persist(&updated).await?;
        *data = updated;
        Ok(ids)
    }

    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        let mut data = self.data.write().await;
        let mut updated = data.clone();
        let ids = insert_batch(&mut updated, documents, embeddings, namespace)?;
        self.persist(&updated).await?;
        *data = updated;
        Ok(ids)
    }

    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // Validate on a clone and only persist/swap after the whole batch is
        // known-good; the trait default deletes first and can lose the previous
        // versions when the new batch is rejected.
        self.upsert_documents_in_namespace(documents, embeddings, "")
            .await
    }

    fn upsert_is_in_place(&self) -> bool {
        // The batch is applied to a clone of the map and swapped atomically.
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
        let mut data = self.data.write().await;
        let mut updated = data.clone();
        // Validate every embedding before deleting the previous versions: an
        // invalid batch must leave the current data untouched.
        for (index, embedding) in embeddings.iter().enumerate() {
            if embedding.is_empty() {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding at index {index} is empty; every document needs a vector"
                )));
            }
            if embedding.len() != updated.dimension {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding dimension {} does not match storage dimension {}",
                    embedding.len(),
                    updated.dimension
                )));
            }
        }
        // Validate every id before the first deletion: a later invalid id must
        // not leave the earlier old versions removed.
        for document in &documents {
            if let Some(id) = &document.id {
                validate_document_id(id)?;
            }
        }
        for document in &documents {
            if let Some(id) = &document.id {
                updated
                    .documents
                    .remove(&namespaced_storage_key(namespace, id));
            }
        }
        let ids = insert_batch(&mut updated, documents, embeddings, namespace)?;
        self.persist(&updated).await?;
        *data = updated;
        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let data = self.data.read().await;
        validate_query_dimension(&data, query_embedding)?;

        let mut results: Vec<SearchResult> = data
            .documents
            .iter()
            .filter(|(key, _)| !key.contains(crate::NAMESPACE_SEPARATOR))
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

    /// S3: file-store metadata filtering — the same "filter first, then compute similarity" semantics as the in-memory store.
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let data = self.data.read().await;
        validate_query_dimension(&data, query_embedding)?;

        let mut results: Vec<SearchResult> = data
            .documents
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
        let data = self.data.read().await;
        validate_query_dimension(&data, query_embedding)?;

        let in_namespace = |key: &str| -> bool {
            if namespace.is_empty() {
                !key.contains(crate::NAMESPACE_SEPARATOR)
            } else {
                key.strip_prefix(namespace)
                    .is_some_and(|rest| rest.starts_with(crate::NAMESPACE_SEPARATOR))
            }
        };

        let mut results: Vec<SearchResult> = data
            .documents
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
        let mut data = self.data.write().await;
        let mut updated = data.clone();
        let key = namespaced_storage_key(namespace, id);
        if updated.documents.remove(&key).is_none() {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        self.persist(&updated).await?;
        *data = updated;
        Ok(())
    }

    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
        let data = self.data.read().await;
        let mut entries: Vec<(&String, &VectorDocument)> = data.documents.iter().collect();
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
        let data = self.data.read().await;
        let mut entries: Vec<(&String, &VectorDocument)> = data.documents.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));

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
        let data = self.data.read().await;
        Ok(data
            .documents
            .get(&namespaced_storage_key("", id))
            .map(|vd| vd.document.clone()))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        validate_document_id(id)?;
        let data = self.data.read().await;
        Ok(data
            .documents
            .get(&namespaced_storage_key("", id))
            .map(|vd| vd.embedding.clone()))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        validate_document_id(id)?;
        let mut data = self.data.write().await;
        let mut updated = data.clone();
        updated
            .documents
            .remove(&namespaced_storage_key("", id))
            .ok_or_else(|| VectorStoreError::DocumentNotFound(id.to_string()))?;
        self.persist(&updated).await?;
        *data = updated;
        Ok(())
    }

    async fn count(&self) -> usize {
        let data = self.data.read().await;
        data.documents.len()
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        let mut data = self.data.write().await;
        let mut updated = data.clone();
        updated.documents.clear();
        self.persist(&updated).await?;
        *data = updated;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn test_store_path(dir: &TempDir) -> PathBuf {
        dir.path().join("test_vectors.json")
    }

    #[tokio::test]
    async fn test_new_creates_empty_store() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
        assert_eq!(store.count().await, 0);
        assert_eq!(store.dimension(), 3);
        assert!(path.exists());
    }

    #[tokio::test]
    async fn test_add_and_search() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path, 3).await.unwrap();

        let docs = vec![
            Document::new("Rust is a systems programming language"),
            Document::new("Python is a scripting language"),
            Document::new("JavaScript is used for web development"),
        ];
        let embeddings = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];

        let ids = store.add_documents(docs, embeddings).await.unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(store.count().await, 3);

        let query = vec![0.9, 0.1, 0.0];
        let results = store.similarity_search(&query, 2).await.unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].document.content.contains("Rust"));
        assert!(results[0].score > results[1].score);
    }

    #[tokio::test]
    async fn test_persistence_across_instances() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);

        // first instance: write
        {
            let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
            let doc = Document::new("persistent doc").with_id("p1");
            store
                .add_documents(vec![doc], vec![vec![1.0, 0.0, 0.0]])
                .await
                .unwrap();
        }

        // second instance: load and verify
        {
            let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
            assert_eq!(store.count().await, 1);
            let doc = store.get_document("p1").await.unwrap().unwrap();
            assert_eq!(doc.content, "persistent doc");
        }
    }

    #[tokio::test]
    async fn test_delete_persists() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);

        {
            let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
            let doc = Document::new("to delete").with_id("d1");
            store
                .add_documents(vec![doc], vec![vec![1.0, 0.0, 0.0]])
                .await
                .unwrap();
            store.delete_document("d1").await.unwrap();
        }

        let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
        assert_eq!(store.count().await, 0);
    }

    #[tokio::test]
    async fn test_clear_persists() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);

        {
            let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
            let docs = vec![Document::new("a"), Document::new("b")];
            let embeddings = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
            store.add_documents(docs, embeddings).await.unwrap();
            store.clear().await.unwrap();
        }

        let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
        assert_eq!(store.count().await, 0);
    }

    #[tokio::test]
    async fn test_dimension_mismatch() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path, 3).await.unwrap();

        let doc = Document::new("wrong dim");
        let wrong_embedding = vec![1.0, 0.0]; // dimension 2, storage dimension 3
        let result = store.add_documents(vec![doc], vec![wrong_embedding]).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_get_embedding() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path, 3).await.unwrap();

        let doc = Document::new("embed test").with_id("e1");
        store
            .add_documents(vec![doc], vec![vec![0.5, 0.5, 0.0]])
            .await
            .unwrap();

        let emb = store.get_embedding("e1").await.unwrap().unwrap();
        assert_eq!(emb, vec![0.5, 0.5, 0.0]);
    }

    #[tokio::test]
    async fn test_delete_nonexistent() {
        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path, 3).await.unwrap();

        let result = store.delete_document("no-such-id").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 0.0001);

        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b).unwrap() - 0.0).abs() < 0.0001);
    }

    /// S3: file-store metadata filtering — single condition + AND combination.
    #[tokio::test]
    async fn test_metadata_filter() {
        use crate::FilterOp;

        let dir = TempDir::new().unwrap();
        let path = test_store_path(&dir);
        let store = FileVectorStore::new(path, 3).await.unwrap();

        store
            .add_documents(
                vec![
                    Document::new("rust doc")
                        .with_metadata("lang", "rust")
                        .with_metadata("year", 2024),
                    Document::new("python doc")
                        .with_metadata("lang", "python")
                        .with_metadata("year", 2023),
                ],
                vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
            )
            .await
            .unwrap();

        let query = vec![1.0, 0.0, 0.0];

        let eq = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let r = store
            .similarity_search_with_filter(&query, 5, Some(&eq))
            .await
            .unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].document.content, "rust doc");

        let and = MetadataFilter::and(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "rust"),
            MetadataFilter::field("year", FilterOp::Gt, 2020),
        ]);
        let r = store
            .similarity_search_with_filter(&query, 5, Some(&and))
            .await
            .unwrap();
        assert_eq!(r.len(), 1);

        // filter: None behaves identically to similarity_search
        let none = store
            .similarity_search_with_filter(&query, 5, None)
            .await
            .unwrap();
        let base = store.similarity_search(&query, 5).await.unwrap();
        assert_eq!(none.len(), base.len());
    }
}

#[cfg(test)]
mod consistency_tests {
    use super::*;
    use tempfile::TempDir;

    async fn store(dir: &TempDir, dimension: usize) -> FileVectorStore {
        FileVectorStore::new(dir.path().join("vectors.json"), dimension)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_bad_embedding_does_not_leave_half_a_batch() {
        let dir = TempDir::new().unwrap();
        let store = store(&dir, 3).await;

        let error = store
            .add_documents(
                vec![Document::new("good"), Document::new("bad")],
                vec![vec![0.1, 0.2, 0.3], vec![0.1, 0.2]],
            )
            .await
            .unwrap_err();
        assert!(matches!(error, VectorStoreError::StorageError(_)));
        assert_eq!(store.count().await, 0);
    }

    #[tokio::test]
    async fn a_wrong_dimension_query_is_an_error() {
        let dir = TempDir::new().unwrap();
        let store = store(&dir, 3).await;
        store
            .add_documents(vec![Document::new("doc")], vec![vec![0.1, 0.2, 0.3]])
            .await
            .unwrap();

        let error = store.similarity_search(&[0.1, 0.2], 1).await.unwrap_err();
        assert!(error.to_string().contains("dimension"), "{error}");
    }

    #[tokio::test]
    async fn a_second_instance_refuses_to_overwrite_the_file() {
        let dir = TempDir::new().unwrap();
        let first = store(&dir, 3).await;
        let second = store(&dir, 3).await;

        first
            .add_documents(vec![Document::new("first")], vec![vec![0.1, 0.2, 0.3]])
            .await
            .unwrap();
        let error = second
            .add_documents(vec![Document::new("second")], vec![vec![0.4, 0.5, 0.6]])
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("modified by another instance"),
            "{error}"
        );
    }
}

#[cfg(test)]
mod upsert_rollback_tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn a_failed_upsert_keeps_the_original_document() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("rollback.json");
        let store = FileVectorStore::new(path.clone(), 3).await.unwrap();
        let ids = store
            .add_documents(
                vec![Document::new("original").with_id("doc-1")],
                vec![vec![0.1, 0.2, 0.3]],
            )
            .await
            .unwrap();
        assert_eq!(ids, vec!["doc-1".to_string()]);

        let error = store
            .upsert_documents_in_namespace(
                vec![Document::new("updated").with_id("doc-1")],
                vec![Vec::new()],
                "",
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("empty"), "{error}");

        assert_eq!(store.count().await, 1);
        let kept = store.get_document("doc-1").await.unwrap().unwrap();
        assert_eq!(kept.content, "original");

        // A later successful write must not persist the failed deletion.
        store
            .add_documents(vec![Document::new("second")], vec![vec![0.4, 0.5, 0.6]])
            .await
            .unwrap();
        let reopened = FileVectorStore::new(path, 3).await.unwrap();
        assert_eq!(reopened.count().await, 2);
        assert!(reopened.get_document("doc-1").await.unwrap().is_some());
    }

    /// The plain (default-namespace) upsert must be just as safe: a batch
    /// rejected for an empty vector leaves the original row untouched.
    #[tokio::test]
    async fn a_failed_plain_upsert_keeps_the_original_document() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("rollback-plain.json");
        let store = FileVectorStore::new(path, 3).await.unwrap();
        store
            .add_documents(
                vec![Document::new("original").with_id("doc-1")],
                vec![vec![0.1, 0.2, 0.3]],
            )
            .await
            .unwrap();

        let error = store
            .upsert_documents(
                vec![Document::new("updated").with_id("doc-1")],
                vec![Vec::new()],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("empty"), "{error}");

        assert_eq!(store.count().await, 1);
        assert_eq!(
            store.get_document("doc-1").await.unwrap().unwrap().content,
            "original"
        );
    }
}

#[cfg(test)]
mod namespace_isolation_tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn plain_search_stays_in_the_default_namespace() {
        let dir = TempDir::new().unwrap();
        let store = FileVectorStore::new(dir.path().join("ns.json"), 3)
            .await
            .unwrap();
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
        let dir = TempDir::new().unwrap();
        let store = FileVectorStore::new(dir.path().join("ns.json"), 3)
            .await
            .unwrap();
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
