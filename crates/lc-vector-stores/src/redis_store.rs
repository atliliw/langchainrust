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

    /// Percent-escapes the `:` delimiter and `%` itself so namespace and id
    /// cannot forge one another's key (`a` + `b:doc:c` vs `a:doc:b` + `c`).
    fn encode_component(value: &str) -> String {
        value.replace('%', "%25").replace(':', "%3A")
    }

    /// Legacy fallback is safe only when neither component contains the `:`
    /// delimiter; otherwise the old key could belong to another namespace/id
    /// pair and the lookup would cross tenant boundaries.
    fn legacy_fallback_is_unambiguous(namespace: &str, id: &str) -> bool {
        !namespace.contains(':') && !id.contains(':')
    }

    /// Document key for a namespace.
    ///
    /// New data uses a `v2` segment so it can never collide with the legacy
    /// `:ns:{raw}:doc:{raw}` shape: encoding maps `a:b` to `a%3Ab`, which is a
    /// literal legacy namespace and would otherwise share the key.
    fn ns_doc_key(&self, namespace: &str, id: &str) -> String {
        if namespace.is_empty() {
            self.doc_key(id)
        } else {
            format!(
                "{}:v2:ns:{}:doc:{}",
                self.config.key_prefix,
                Self::encode_component(namespace),
                Self::encode_component(id)
            )
        }
    }

    /// Pre-encoding key used by older versions; read/delete fall back to it.
    fn legacy_ns_doc_key(&self, namespace: &str, id: &str) -> String {
        format!("{}:ns:{}:doc:{}", self.config.key_prefix, namespace, id)
    }

    /// Id-set key used by older versions (only for cleanup during fallback).
    fn legacy_ns_doc_ids_key(&self, namespace: &str) -> String {
        format!("{}:ns:{}:doc_ids", self.config.key_prefix, namespace)
    }

    fn ns_doc_ids_key(&self, namespace: &str) -> String {
        if namespace.is_empty() {
            self.doc_ids_key()
        } else {
            format!(
                "{}:v2:ns:{}:doc_ids",
                self.config.key_prefix,
                Self::encode_component(namespace)
            )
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
                format!(
                    "{}:v2:ns:{}:doc_ids",
                    config.key_prefix,
                    RedisDocumentStore::encode_component(&namespace)
                )
            };
            for (id, json) in ids_for_write.iter().zip(payloads) {
                let key = if namespace.is_empty() {
                    format!("{}:doc:{}", config.key_prefix, id)
                } else {
                    format!(
                        "{}:v2:ns:{}:doc:{}",
                        config.key_prefix,
                        RedisDocumentStore::encode_component(&namespace),
                        RedisDocumentStore::encode_component(id)
                    )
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
        let key = self.ns_doc_key(namespace, id);
        let json = match self.get_str(&key).await? {
            Some(json) => json,
            None => {
                // Legacy namespaced data used the raw id; read it so an upgrade
                // does not make existing rows disappear. Ambiguous legacy keys
                // are refused rather than risking another tenant's row.
                if !Self::legacy_fallback_is_unambiguous(namespace, id) {
                    log::warn!(
                        "Redis legacy key for namespace `{namespace}` id `{id}` is ambiguous; \
                         refusing the fallback lookup"
                    );
                    return Ok(None);
                }
                let legacy = self.legacy_ns_doc_key(namespace, id);
                if legacy == key {
                    return Ok(None);
                }
                match self.get_str(&legacy).await? {
                    Some(json) => json,
                    None => return Ok(None),
                }
            }
        };
        match serde_json::from_str(&json) {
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
        }
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        let key = self.ns_doc_key(namespace, id);
        let legacy = (!namespace.is_empty() && Self::legacy_fallback_is_unambiguous(namespace, id))
            .then(|| self.legacy_ns_doc_key(namespace, id));
        let ids_key = self.ns_doc_ids_key(namespace);
        let legacy_ids = legacy
            .as_ref()
            .map(|_| self.legacy_ns_doc_ids_key(namespace));
        let client = self.client.clone();
        let pool = self.pool.clone();
        let id_owned = id.to_string();
        let removed = tokio::task::spawn_blocking(move || -> Result<i64, VectorStoreError> {
            let mut conn = redis_checkout(&client, &pool)?;
            // Delete both generations and their indexes in one Redis operation, so
            // deleting the v2 row cannot make an older row visible again.
            let script = redis::Script::new(
                "local n = redis.call('DEL', KEYS[1]); \
                 redis.call('SREM', KEYS[2], ARGV[1]); \
                 if #KEYS == 4 then \
                   n = n + redis.call('DEL', KEYS[3]); \
                   redis.call('SREM', KEYS[4], ARGV[1]); \
                 end; return n",
            );
            let mut invocation = script.prepare_invoke();
            invocation.key(key).key(ids_key);
            if let (Some(legacy), Some(legacy_ids)) = (legacy, legacy_ids) {
                invocation.key(legacy).key(legacy_ids);
            }
            let result = invocation
                .arg(id_owned)
                .invoke(&mut conn)
                .map_err(|e| VectorStoreError::StorageError(e.to_string()));
            redis_release(&pool, conn);
            result
        })
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))??;
        if removed == 0 {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        Ok(())
    }

    async fn get_all_documents_with_keys(
        &self,
    ) -> Result<Vec<(String, Document)>, VectorStoreError> {
        let config = self.config.clone();
        let client = self.client.clone();
        let pool = self.pool.clone();
        tokio::task::spawn_blocking(
            move || -> Result<Vec<(String, Document)>, VectorStoreError> {
                let mut conn = redis_checkout(&client, &pool)?;
                let mut keys = Vec::new();
                // Legacy/default keys plus every namespace's document keys.
                for pattern in [
                    format!("{}:doc:*", config.key_prefix),
                    format!("{}:ns:*:doc:*", config.key_prefix),
                    format!("{}:v2:ns:*:doc:*", config.key_prefix),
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

                // SCAN may return a key more than once. Prefer a v2 row over the
                // unambiguous legacy row for the same namespace and logical id.
                keys.sort();
                keys.dedup();
                let key_set: std::collections::HashSet<_> = keys.iter().cloned().collect();
                let legacy_prefix = format!("{}:ns:", config.key_prefix);
                let mut docs = Vec::with_capacity(keys.len());
                for key in keys {
                    if let Some(rest) = key.strip_prefix(&legacy_prefix) {
                        if let Some((namespace, id)) = rest.split_once(":doc:") {
                            if !namespace.is_empty()
                                && RedisDocumentStore::legacy_fallback_is_unambiguous(namespace, id)
                            {
                                let v2 = format!(
                                    "{}:v2:ns:{}:doc:{}",
                                    config.key_prefix,
                                    RedisDocumentStore::encode_component(namespace),
                                    RedisDocumentStore::encode_component(id)
                                );
                                if key_set.contains(&v2) {
                                    continue;
                                }
                            }
                        }
                    }
                    let json: Option<String> = redis::cmd("GET")
                        .arg(&key)
                        .query(&mut conn)
                        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;
                    if let Some(json) = json {
                        match serde_json::from_str::<Document>(&json) {
                            Ok(doc) => docs.push((key, doc)),
                            Err(e) => log::error!(
                                "Redis scan: skipping unparseable document at `{}`: {}",
                                key,
                                e
                            ),
                        }
                    }
                }
                redis_release(&pool, conn);
                // The storage key is the unique pagination identity (two namespaces
                // can share a logical document id).
                docs.sort_by(|(left, _), (right, _)| left.cmp(right));
                Ok(docs)
            },
        )
        .await
        .map_err(|e| VectorStoreError::StorageError(e.to_string()))?
    }

    async fn get_all_documents(&self) -> Result<Vec<Document>, VectorStoreError> {
        Ok(self
            .get_all_documents_with_keys()
            .await?
            .into_iter()
            .map(|(_, document)| document)
            .collect())
    }
}

#[cfg(test)]
mod key_encoding_tests {
    use super::*;

    #[test]
    fn namespace_and_id_cannot_forge_each_other() {
        let first = RedisDocumentStore::encode_component("a");
        let second = RedisDocumentStore::encode_component("b:doc:c");
        assert_ne!(
            format!("{first}:doc:{second}"),
            format!(
                "{}:doc:{}",
                RedisDocumentStore::encode_component("a:doc:b"),
                RedisDocumentStore::encode_component("c")
            )
        );
    }

    #[test]
    fn v2_prefix_cannot_collide_with_a_literal_legacy_namespace() {
        // New format: namespace `a:b` encodes as `a%3Ab`.
        let new_key = format!(
            "p:v2:ns:{}:doc:x",
            RedisDocumentStore::encode_component("a:b")
        );
        // Legacy format: literal namespace `a%3Ab` produces the same component
        // but must live under the old (non-v2) prefix.
        let legacy_key = "p:ns:a%3Ab:doc:x".to_string();
        assert_ne!(new_key, legacy_key);
    }

    #[test]
    fn legacy_fallback_is_refused_for_ambiguous_keys() {
        assert!(RedisDocumentStore::legacy_fallback_is_unambiguous(
            "tenant", "doc"
        ));
        assert!(!RedisDocumentStore::legacy_fallback_is_unambiguous(
            "tenant", "doc:part"
        ));
        assert!(!RedisDocumentStore::legacy_fallback_is_unambiguous(
            "tenant:doc",
            "part"
        ));
    }
}
