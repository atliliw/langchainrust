// lc-vector-stores/src/redis_store.rs
//! Redis document store implementation

use async_trait::async_trait;
use lc_shared::splitter::{RecursiveCharacterSplitter, TextSplitter};
use std::sync::Arc;

use crate::document_store::{ChunkDocument, ChunkedDocumentStoreTrait, DocumentStore};
use crate::namespaced_document_store::NamespacedDocumentStore;
use crate::{validate_namespace, Document, VectorStoreError};

/// Redis document store configuration
#[derive(Debug, Clone)]
pub struct RedisStoreConfig {
    /// Redis connection URL
    pub url: String,
    /// Key prefix
    pub key_prefix: String,
}

impl Default for RedisStoreConfig {
    fn default() -> Self {
        Self {
            url: "redis://127.0.0.1:6379".to_string(),
            key_prefix: "langchainrust".to_string(),
        }
    }
}

impl RedisStoreConfig {
    /// Creates a config from a URL, using the default key prefix.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            ..Default::default()
        }
    }
    /// Sets the key prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.key_prefix = prefix.into();
        self
    }
}

/// Checks a live blocking connection out of the shared pool, opening a fresh one only when the pool
/// is empty. The pool lock is released before the network connect so a slow Redis does not block
/// other borrowers while it establishes a new connection.
fn redis_checkout(
    client: &redis::Client,
    pool: &std::sync::Mutex<std::collections::VecDeque<redis::Connection>>,
) -> Result<redis::Connection, VectorStoreError> {
    let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
    match guard.pop_back() {
        Some(conn) => Ok(conn),
        None => {
            drop(guard);
            client
                .get_connection()
                .map_err(|e| VectorStoreError::ConnectionError(e.to_string()))
        }
    }
}

/// Returns a connection to the pool. Only called on the success path; a failed operation drops its
/// `conn` instead, so a broken connection is never recycled back into the pool.
fn redis_release(
    pool: &std::sync::Mutex<std::collections::VecDeque<redis::Connection>>,
    conn: redis::Connection,
) {
    pool.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(conn);
}

/// Redis document store implementation
pub struct RedisDocumentStore {
    config: RedisStoreConfig,
    /// Reusable named client. `redis::Client` is cheap to clone (an inner registry handle); keeping
    /// it avoids re-parsing the URL / re-resolving the connection opener on every small operation.
    client: redis::Client,
    /// Shared FIFO pool of live blocking connections. `redis::Client` does not pool internally, so
    /// we keep a hand-rolled `VecDeque` under a mutex: each op checks one out for its brief blocking
    /// window and returns it on success (dropped on error so a broken connection can't be recycled).
    pool: Arc<std::sync::Mutex<std::collections::VecDeque<redis::Connection>>>,
}

impl RedisDocumentStore {
    /// Connects to Redis per the config, verifies the connection is usable, and creates a store instance.
    pub async fn new(config: RedisStoreConfig) -> Result<Self, VectorStoreError> {
        let client = redis::Client::open(config.url.as_str())
            .map_err(|e| VectorStoreError::ConnectionError(e.to_string()))?;
        // verify the connection; operations then draw from (and replenish) the shared pool instead
        // of re-running `Client::open` + `get_connection` (a TCP/TLS handshake) on every call.
        let _ = client
            .get_connection()
            .map_err(|e| VectorStoreError::ConnectionError(e.to_string()))?;
        Ok(Self {
            config,
            client,
            pool: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
        })
    }

    fn doc_key(&self, id: &str) -> String {
        format!("{}:doc:{}", self.config.key_prefix, id)
    }
    fn chunk_key(&self, id: &str) -> String {
        format!("{}:chunk:{}", self.config.key_prefix, id)
    }
    fn parent_chunks_key(&self, pid: &str) -> String {
        format!("{}:pchunks:{}", self.config.key_prefix, pid)
    }
    fn doc_ids_key(&self) -> String {
        format!("{}:doc_ids", self.config.key_prefix)
    }
    fn parent_ids_key(&self) -> String {
        format!("{}:parent_ids", self.config.key_prefix)
    }
    fn all_chunks_key(&self) -> String {
        format!("{}:all_chunks", self.config.key_prefix)
    }

    /// Document key for a namespace. The empty namespace keeps the legacy key
    /// shape so un-namespaced data written by older versions stays addressable.
    fn ns_doc_key(&self, namespace: &str, id: &str) -> String {
        if namespace.is_empty() {
            self.doc_key(id)
        } else {
            format!("{}:ns:{}:doc:{}", self.config.key_prefix, namespace, id)
        }
    }

    fn ns_doc_ids_key(&self, namespace: &str) -> String {
        if namespace.is_empty() {
            self.doc_ids_key()
        } else {
            format!("{}:ns:{}:doc_ids", self.config.key_prefix, namespace)
        }
    }
}

#[async_trait]
impl DocumentStore for RedisDocumentStore {
    async fn add_document(&self, document: Document) -> Result<String, VectorStoreError> {
        let id = document
            .id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let json = serde_json::to_string(&document)
            .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        let id2 = id.clone();

        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            redis::cmd("SET")
                .arg(format!("{}:doc:{}", config.key_prefix, id2))
                .arg(&json)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            redis::cmd("SADD")
                .arg(format!("{}:doc_ids", config.key_prefix))
                .arg(&id2)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            redis_release(&pool, conn);
            Ok(())
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))??;

        Ok(id)
    }

    async fn add_documents(
        &self,
        documents: Vec<Document>,
    ) -> Result<Vec<String>, VectorStoreError> {
        let mut ids = Vec::new();
        for doc in documents {
            ids.push(self.add_document(doc).await?);
        }
        Ok(ids)
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        let result = self.get_str(&self.doc_key(id)).await?;
        match result {
            Some(json) => match serde_json::from_str(&json) {
                Ok(doc) => Ok(Some(doc)),
                Err(e) => {
                    // the key exists but the payload is corrupted / written by an older schema, distinct from a true miss
                    log::error!(
                        "failed to parse stored payload for document `{}` (corrupted or written by an older schema): {}",
                        id,
                        e
                    );
                    Ok(None)
                }
            },
            None => Ok(None),
        }
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        self.del(&self.doc_key(id)).await?;
        self.srem(&self.doc_ids_key(), id).await
    }

    async fn count(&self) -> usize {
        self.scard(&self.doc_ids_key()).await.unwrap_or(0)
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        // M29: use SCAN + DEL with prefix instead of FLUSHDB to avoid wiping other keys
        self.clear_with_prefix().await
    }
}

impl RedisDocumentStore {
    async fn get_str(&self, key: &str) -> Result<Option<String>, VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || -> Result<Option<String>, VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("GET")
                .arg(&key)
                .query(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn del(&self, key: &str) -> Result<(), VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("DEL")
                .arg(&key)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn srem(&self, key: &str, member: &str) -> Result<(), VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        let (k, m) = (key.to_string(), member.to_string());
        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("SREM")
                .arg(&k)
                .arg(&m)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn smembers(&self, key: &str) -> Result<Vec<String>, VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || -> Result<Vec<String>, VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("SMEMBERS")
                .arg(&key)
                .query(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn scard(&self, key: &str) -> Result<usize, VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        let key = key.to_string();
        tokio::task::spawn_blocking(move || -> Result<usize, VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("SCARD")
                .arg(&key)
                .query(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    /// M29: Clear only keys with the configured prefix using SCAN + DEL
    async fn clear_with_prefix(&self) -> Result<(), VectorStoreError> {
        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;

            let pattern = format!("{}:*", config.key_prefix);
            let mut cursor: u64 = 0;

            loop {
                let (next_cursor, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                    .arg(cursor)
                    .arg("MATCH")
                    .arg(&pattern)
                    .arg("COUNT")
                    .arg(100)
                    .query(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

                if !keys.is_empty() {
                    redis::cmd("DEL")
                        .arg(&keys)
                        .query::<()>(&mut conn)
                        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                }

                cursor = next_cursor;
                if cursor == 0 {
                    break;
                }
            }

            redis_release(&pool, conn);
            Ok(())
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    /// Persists the Redis dataset to disk (RDB snapshot, the `SAVE` command).
    ///
    /// C3: the original `ChunkedDocumentStoreTrait::save` was a fake default method and has been
    /// removed from the trait; Redis persistence is a whole-database RDB snapshot unrelated to any
    /// file path, so this is now a parameterless inherent method.
    pub async fn save_to_disk(&self) -> Result<(), VectorStoreError> {
        let client = self.client.clone();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let result = redis::cmd("SAVE")
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }
}

#[async_trait]
impl ChunkedDocumentStoreTrait for RedisDocumentStore {
    async fn add_parent_document(
        &self,
        document: Document,
        chunk_size: usize,
    ) -> Result<(String, Vec<String>), VectorStoreError> {
        let splitter = RecursiveCharacterSplitter::new(chunk_size, chunk_size / 10);
        let chunks_text = splitter.split_text(&document.content);
        let parent_id = document
            .id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let doc_json = serde_json::to_string(&Document {
            id: Some(parent_id.clone()),
            ..document
        })
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

        // run all Redis operations via spawn_blocking
        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        let pid = parent_id.clone();
        let chunks = chunks_text.clone();

        tokio::task::spawn_blocking(move || -> Result<(String, Vec<String>), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;

            redis::cmd("SET")
                .arg(format!("{}:doc:{}", config.key_prefix, pid))
                .arg(&doc_json)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

            // H6: drop this parent's previous chunk set before writing the new one so a
            // re-ingest that shrank / changed segmentation leaves no stale
            // `{prefix}:chunk:{pid}::{n}` keys nor ghost membership in `pchunks` /
            // `all_chunks` (mirrors the in-memory C5 behavior). SMEMBERS on a
            // never-seen parent returns an empty set, so a first add is a no-op.
            let pchunks_key = format!("{}:pchunks:{}", config.key_prefix, pid);
            let old_ids: Vec<String> = redis::cmd("SMEMBERS")
                .arg(&pchunks_key)
                .query(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            let all_chunks_key = format!("{}:all_chunks", config.key_prefix);
            for old in &old_ids {
                redis::cmd("DEL")
                    .arg(format!("{}:chunk:{}", config.key_prefix, old))
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                redis::cmd("SREM")
                    .arg(&all_chunks_key)
                    .arg(old)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            }
            redis::cmd("DEL")
                .arg(&pchunks_key)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

            let mut chunk_ids = Vec::new();
            for (i, text) in chunks.iter().enumerate() {
                let cid = crate::chunk_id(&pid, i);
                let chunk = ChunkDocument::new(cid.clone(), pid.clone(), text.clone(), i);
                let cjson = serde_json::to_string(&chunk)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                redis::cmd("SET")
                    .arg(format!("{}:chunk:{}", config.key_prefix, cid))
                    .arg(&cjson)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                redis::cmd("SADD")
                    .arg(format!("{}:pchunks:{}", config.key_prefix, pid))
                    .arg(&cid)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                redis::cmd("SADD")
                    .arg(format!("{}:all_chunks", config.key_prefix))
                    .arg(&cid)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                chunk_ids.push(cid);
            }
            redis::cmd("SADD")
                .arg(format!("{}:parent_ids", config.key_prefix))
                .arg(&pid)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            redis::cmd("SADD")
                .arg(format!("{}:doc_ids", config.key_prefix))
                .arg(&pid)
                .query::<()>(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

            redis_release(&pool, conn);
            Ok((pid, chunk_ids))
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn add_parent_documents(
        &self,
        documents: Vec<Document>,
        chunk_size: usize,
    ) -> Result<Vec<(String, Vec<String>)>, VectorStoreError> {
        let mut results = Vec::new();
        for doc in documents {
            results.push(self.add_parent_document(doc, chunk_size).await?);
        }
        Ok(results)
    }

    async fn get_parent_document(
        &self,
        parent_id: &str,
    ) -> Result<Option<Document>, VectorStoreError> {
        self.get_document(parent_id).await
    }

    async fn get_chunk(&self, chunk_id: &str) -> Result<Option<ChunkDocument>, VectorStoreError> {
        match self.get_str(&self.chunk_key(chunk_id)).await? {
            Some(json) => match serde_json::from_str(&json) {
                Ok(chunk) => Ok(Some(chunk)),
                Err(e) => {
                    log::error!(
                        "failed to parse stored payload for chunk `{}` (corrupted or written by an older schema): {}",
                        chunk_id,
                        e
                    );
                    Ok(None)
                }
            },
            None => Ok(None),
        }
    }

    async fn get_chunk_document(
        &self,
        chunk_id: &str,
    ) -> Result<Option<Document>, VectorStoreError> {
        Ok(self.get_chunk(chunk_id).await?.map(|c| c.to_document()))
    }

    async fn get_chunks_for_parent(
        &self,
        parent_id: &str,
    ) -> Result<Vec<ChunkDocument>, VectorStoreError> {
        let ids = self.smembers(&self.parent_chunks_key(parent_id)).await?;
        let mut chunks = Vec::new();
        for id in ids {
            if let Some(c) = self.get_chunk(&id).await? {
                chunks.push(c);
            }
        }
        chunks.sort_by_key(|c| c.segment);
        Ok(chunks)
    }

    async fn get_chunk_documents_for_parent(
        &self,
        parent_id: &str,
    ) -> Result<Vec<Document>, VectorStoreError> {
        Ok(self
            .get_chunks_for_parent(parent_id)
            .await?
            .into_iter()
            .map(|c| c.to_document())
            .collect())
    }

    async fn delete_parent_document(&self, parent_id: &str) -> Result<(), VectorStoreError> {
        let chunks = self.get_chunks_for_parent(parent_id).await?;
        for chunk in &chunks {
            self.del(&self.chunk_key(&chunk.chunk_id)).await?;
            // C1: `add_parent_document` adds each chunk id to the global `all_chunks`
            // set (line 352); deleting the parent must remove them too, or the ids
            // linger as ghost chunks in `chunk_count`/`get_all_chunks` pointing at
            // already-deleted keys.
            self.srem(&self.all_chunks_key(), &chunk.chunk_id).await?;
        }
        self.del(&self.doc_key(parent_id)).await?;
        self.del(&self.parent_chunks_key(parent_id)).await?;
        self.srem(&self.doc_ids_key(), parent_id).await?;
        self.srem(&self.parent_ids_key(), parent_id).await
    }

    async fn parent_count(&self) -> usize {
        self.scard(&self.parent_ids_key()).await.unwrap_or(0)
    }

    async fn chunk_count(&self) -> usize {
        self.scard(&self.all_chunks_key()).await.unwrap_or(0)
    }

    async fn get_all_chunks(&self) -> Result<Vec<ChunkDocument>, VectorStoreError> {
        let ids = self.smembers(&self.all_chunks_key()).await?;
        let mut chunks = Vec::new();
        for id in ids {
            if let Some(c) = self.get_chunk(&id).await? {
                chunks.push(c);
            }
        }
        Ok(chunks)
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        // M29: use SCAN + DEL with prefix instead of FLUSHDB to avoid wiping other keys
        self.clear_with_prefix().await
    }

    fn add_parent_document_blocking(
        &self,
        _document: Document,
        _chunk_size: usize,
    ) -> Result<(String, Vec<String>), VectorStoreError> {
        Err(VectorStoreError::StorageError(
            "blocking not supported, use async API".to_string(),
        ))
    }

    fn get_parent_document_blocking(
        &self,
        _parent_id: &str,
    ) -> Result<Option<Document>, VectorStoreError> {
        Err(VectorStoreError::StorageError(
            "blocking not supported, use async API".to_string(),
        ))
    }

    fn get_chunk_blocking(
        &self,
        _chunk_id: &str,
    ) -> Result<Option<ChunkDocument>, VectorStoreError> {
        Err(VectorStoreError::StorageError(
            "blocking not supported, use async API".to_string(),
        ))
    }

    fn blocking_get_chunks_for_parent(
        &self,
        _parent_id: &str,
    ) -> Result<Vec<ChunkDocument>, VectorStoreError> {
        Err(VectorStoreError::StorageError(
            "blocking not supported, use async API".to_string(),
        ))
    }
}

#[async_trait]
impl NamespacedDocumentStore for RedisDocumentStore {
    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        let mut ids = Vec::with_capacity(documents.len());
        let mut payloads = Vec::with_capacity(documents.len());
        for document in documents {
            let id = document
                .id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            let json = serde_json::to_string(&Document {
                id: Some(id.clone()),
                ..document
            })
            .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            ids.push(id);
            payloads.push(json);
        }

        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        let namespace = namespace.to_string();
        let ids_for_write = ids.clone();
        tokio::task::spawn_blocking(move || -> Result<(), VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let ids_key = if namespace.is_empty() {
                format!("{}:doc_ids", config.key_prefix)
            } else {
                format!("{}:ns:{}:doc_ids", config.key_prefix, namespace)
            };
            for (id, json) in ids_for_write.iter().zip(payloads) {
                let key = if namespace.is_empty() {
                    format!("{}:doc:{}", config.key_prefix, id)
                } else {
                    format!("{}:ns:{}:doc:{}", config.key_prefix, namespace, id)
                };
                redis::cmd("SET")
                    .arg(&key)
                    .arg(json)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                redis::cmd("SADD")
                    .arg(&ids_key)
                    .arg(id)
                    .query::<()>(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
            }
            redis_release(&pool, conn);
            Ok(())
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))??;

        Ok(ids)
    }

    async fn get_document_in_namespace(
        &self,
        id: &str,
        namespace: &str,
    ) -> Result<Option<Document>, VectorStoreError> {
        validate_namespace(namespace)?;
        match self.get_str(&self.ns_doc_key(namespace, id)).await? {
            Some(json) => match serde_json::from_str(&json) {
                Ok(doc) => Ok(Some(doc)),
                Err(e) => {
                    log::error!(
                        "failed to parse stored payload for document `{}` in namespace `{}`: {}",
                        id,
                        namespace,
                        e
                    );
                    Ok(None)
                }
            },
            None => Ok(None),
        }
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        let key = self.ns_doc_key(namespace, id);
        if self.get_str(&key).await?.is_none() {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        self.del(&key).await?;
        self.srem(&self.ns_doc_ids_key(namespace), id).await
    }

    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(move || -> Result<Vec<Document>, VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            let mut keys = Vec::new();
            // Legacy/default keys plus every namespace's document keys.
            for pattern in [
                format!("{}:doc:*", config.key_prefix),
                format!("{}:ns:*:doc:*", config.key_prefix),
            ] {
                let mut cursor: u64 = 0;
                loop {
                    let (next, found): (u64, Vec<String>) = redis::cmd("SCAN")
                        .arg(cursor)
                        .arg("MATCH")
                        .arg(&pattern)
                        .arg("COUNT")
                        .arg(100)
                        .query(&mut conn)
                        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                    keys.extend(found);
                    cursor = next;
                    if cursor == 0 {
                        break;
                    }
                }
            }

            let mut docs = Vec::with_capacity(keys.len());
            for key in keys {
                let json: Option<String> = redis::cmd("GET")
                    .arg(&key)
                    .query(&mut conn)
                    .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                if let Some(json) = json {
                    match serde_json::from_str::<Document>(&json) {
                        Ok(doc) => docs.push(doc),
                        Err(e) => log::error!(
                            "Redis scan: skipping unparseable document at `{}`: {}",
                            key,
                            e
                        ),
                    }
                }
            }
            redis_release(&pool, conn);
            docs.sort_by(|a, b| {
                a.id.as_deref()
                    .unwrap_or("")
                    .cmp(b.id.as_deref().unwrap_or(""))
            });
            Ok(docs)
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }
}
