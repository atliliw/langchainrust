// lc-memory/src/vectorstore_memory.rs
//! Vector retrieval memory
//!
//! Embeds each conversation turn and stores in a vector store, loading history by semantic relevance to the current input.
//! Suitable for long conversations and cross-session knowledge memory.
//!
//! Retrieval is vector-only by default. [`HybridRetrieval`] (T2) adds a full-text
//! channel: over-fetch a wider candidate pool by similarity, then re-rank it by
//! fusing the vector score with a term-frequency score, so exact literals the
//! embedding blurred (error codes, ids, symbol names) can still surface.

use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::base::{BaseMemory, MemoryError};
use super::semantic::LexicalScorer;
use lc_embeddings::Embeddings;
use lc_vector_stores::{
    Document, FilterOp, MetadataFilter, SearchResult, VectorStore, VectorStoreError,
};

/// Metadata field carrying the kind of document (`"memory"` for conversation turns).
const MEMORY_TYPE_FIELD: &str = "type";
/// Value of [`MEMORY_TYPE_FIELD`] for conversation turns.
const MEMORY_TYPE_VALUE: &str = "memory";
/// FA-85: metadata field carrying the owning memory instance's namespace tag.
const MEMORY_INSTANCE_FIELD: &str = "memory_instance";

/// FA-85: process-local counter making generated instance ids unique even when two
/// instances are created within the same clock tick.
static NEXT_MEMORY_INSTANCE: AtomicU64 = AtomicU64::new(0);

/// Generates a namespace tag for one [`VectorStoreRetrieverMemory`] instance.
fn new_instance_id() -> String {
    let sequence = NEXT_MEMORY_INSTANCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("mem-{:x}-{:x}-{sequence:x}", std::process::id(), nanos)
}

/// Hybrid (vector + full-text) retrieval settings (T2).
///
/// The vector channel alone misses exact literals — an error code, an id, a symbol —
/// because embeddings average them away. Hybrid retrieval over-fetches a wider
/// candidate pool from the vector channel and re-ranks it by fusing the vector score
/// with a full-text (term-frequency) score:
///
/// `fused = (1 − lexical_weight) · vector + lexical_weight · full_text`
///
/// The full-text channel can only reorder candidates the vector channel returned, so
/// `over_fetch` is what buys it room to promote a document that ranked just outside
/// the top-k by similarity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridRetrieval {
    /// Weight of the full-text channel in `[0, 1]`; the vector channel gets the rest.
    pub lexical_weight: f64,
    /// Candidate-pool multiplier: fetch `k * over_fetch` documents before re-ranking.
    pub over_fetch: usize,
}

impl HybridRetrieval {
    /// Enables hybrid retrieval with the given full-text weight (clamped to `[0, 1]`)
    /// and the default 3× over-fetch.
    pub fn new(lexical_weight: f64) -> Self {
        Self {
            lexical_weight: lexical_weight.clamp(0.0, 1.0),
            over_fetch: 3,
        }
    }

    /// Sets the candidate-pool multiplier (clamped to at least 1).
    pub fn with_over_fetch(mut self, over_fetch: usize) -> Self {
        self.over_fetch = over_fetch.max(1);
        self
    }
}

/// Whether a document is a conversation turn written by this memory instance.
///
/// FA-85: shared vector stores can hold turns from several memories (separate users
/// or conversations). Matching only `type = memory` let any instance recall any
/// other instance's turns, so every record is tagged with the writer's instance id
/// and recall requires both `type = memory` and that same tag.
fn is_own_document(instance_id: &str, document: &Document) -> bool {
    document
        .metadata
        .get(MEMORY_TYPE_FIELD)
        .map(|t| t == MEMORY_TYPE_VALUE)
        .unwrap_or(false)
        && document
            .metadata
            .get(MEMORY_INSTANCE_FIELD)
            .map(|tag| tag == instance_id)
            .unwrap_or(false)
}

/// Backend-side filter selecting only this memory instance's own documents.
fn memory_filter(instance_id: &str) -> MetadataFilter {
    MetadataFilter::and(vec![
        MetadataFilter::field(MEMORY_TYPE_FIELD, FilterOp::Eq, MEMORY_TYPE_VALUE),
        MetadataFilter::field(MEMORY_INSTANCE_FIELD, FilterOp::Eq, instance_id),
    ])
}

/// Hard cap on how many rows the fallback scan requests from a store that cannot
/// filter by metadata.
const MAX_MEMORY_FETCH: usize = 10_000;

/// Vector retrieval memory
///
/// Combines `VectorStore` + `Embeddings`: `save_context` embeds each conversation turn and stores in the vector store,
/// `load_memory_variables` retrieves top-k relevant history using the current input.
///
/// With [`with_hybrid_retrieval`](Self::with_hybrid_retrieval) the retrieval becomes
/// hybrid: over-fetch by vector, then re-rank by fusing vector similarity with a
/// full-text score (T2).
///
/// # Store isolation
///
/// Every saved turn is tagged with this instance's [`instance_id`](Self::instance_id)
/// and recall filters on that tag, so multiple memories sharing one vector store
/// cannot retrieve each other's turns. Records written by earlier versions carry no
/// tag and are therefore not recalled; persist the id and pass it to
/// [`with_instance_id`](Self::with_instance_id) to keep recalling a namespace across
/// restarts.
///
/// # Example
/// ```ignore
/// use lc_memory::VectorStoreRetrieverMemory;
/// use lc_vector_stores::InMemoryVectorStore;
/// use lc_embeddings::MockEmbeddings;
///
/// let mut memory = VectorStoreRetrieverMemory::new(
///     InMemoryVectorStore::new(),
///     MockEmbeddings::new(1536),
///     4,
/// );
/// ```
pub struct VectorStoreRetrieverMemory<V, E> {
    store: V,
    embeddings: E,
    /// Number of history entries to retrieve
    k: usize,
    input_key: String,
    output_key: String,
    memory_key: String,
    /// 存文档向量时用 `embed_documents`(true)还是 `embed_query`(false)。
    /// 对严格区分 query/doc 的 provider(OpenAI `input_type`、Cohere `search_document`),
    /// `true` 口径正确;provider 不区分时两者等效。
    document_api: bool,
    /// Document IDs written by this memory, used for targeted clear (not clearing the entire store).
    ///
    /// P1-5 注意:这是**进程内语义**——重启后 `owned_ids` 为空,`clear()` 退化为
    /// 空操作,孤儿文档留在向量库。需跨重启清理时请直接操作向量库。
    owned_ids: Vec<String>,
    /// FA-85: namespace tag written into / filtered from every record, so multiple
    /// memories sharing one vector store cannot recall each other's turns.
    ///
    /// The tag is generated per instance. Records written by versions before this
    /// tag existed carry only `type = memory` and are therefore **not** recalled;
    /// [`with_instance_id`](Self::with_instance_id) lets a caller re-adopt a known
    /// namespace (for example one persisted in application config).
    instance_id: String,
    /// Optional hybrid (vector + full-text) re-ranking of the vector candidates.
    hybrid: Option<HybridRetrieval>,
}

impl<V, E> VectorStoreRetrieverMemory<V, E> {
    /// Create vector retrieval memory
    ///
    /// # Arguments
    /// * `store` - Vector store
    /// * `embeddings` - Embedding model
    /// * `k` - Number of history entries to retrieve
    pub fn new(store: V, embeddings: E, k: usize) -> Self {
        Self {
            store,
            embeddings,
            k,
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            memory_key: "history".to_string(),
            document_api: true,
            owned_ids: Vec::new(),
            instance_id: new_instance_id(),
            hybrid: None,
        }
    }

    /// FA-85: reuse a specific instance namespace instead of a freshly generated one.
    ///
    /// Two memories sharing a vector store are isolated automatically; this setter is
    /// for persisting the namespace in application config (so a restarted memory keeps
    /// recalling its own earlier turns) or for deliberately sharing one logical
    /// conversation between manager instances.
    pub fn with_instance_id(mut self, instance_id: impl Into<String>) -> Self {
        self.instance_id = instance_id.into();
        self
    }

    /// FA-85: the namespace tag this memory writes and reads.
    pub fn instance_id(&self) -> &str {
        &self.instance_id
    }

    /// Set input key name
    pub fn with_input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = key.into();
        self
    }

    /// Set output key name
    pub fn with_output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = key.into();
        self
    }

    /// Set memory variable name
    pub fn with_memory_key(mut self, key: impl Into<String>) -> Self {
        self.memory_key = key.into();
        self
    }

    /// P1-5: 设置存文档向量时使用的嵌入接口。
    ///
    /// 默认 `true`(走 `embed_documents`,query/doc 区分 provider 下口径正确);
    /// 若 provider 不区分,两者等效,可设 `false` 走 `embed_query` 快路径。
    pub fn with_document_api(mut self, use_document_api: bool) -> Self {
        self.document_api = use_document_api;
        self
    }

    /// T2: enables hybrid retrieval — over-fetch vector candidates, then re-rank them
    /// by fusing the vector score with a full-text score.
    pub fn with_hybrid_retrieval(mut self, hybrid: HybridRetrieval) -> Self {
        self.hybrid = Some(hybrid);
        self
    }

    /// T2: convenience for [`with_hybrid_retrieval`](Self::with_hybrid_retrieval) with
    /// the default over-fetch.
    pub fn with_lexical_weight(self, lexical_weight: f64) -> Self {
        self.with_hybrid_retrieval(HybridRetrieval::new(lexical_weight))
    }

    /// T2: the configured hybrid settings, if any.
    pub fn hybrid_retrieval(&self) -> Option<HybridRetrieval> {
        self.hybrid
    }

    /// Fuses the vector and full-text scores of one candidate.
    ///
    /// Vector scores are cosine similarities in `[-1, 1]`; negatives carry no useful
    /// ranking signal for a weighted sum, so they are clamped to `0` before fusing.
    fn fuse(&self, lexical_weight: f64, vector_score: f32, text: &str, query: &str) -> f64 {
        let vector = (vector_score as f64).clamp(0.0, 1.0);
        let lexical = LexicalScorer::score(query, text);
        (lexical_weight * lexical + (1.0 - lexical_weight) * vector).clamp(0.0, 1.0)
    }

    /// Fallback for backends that cannot filter by metadata: fetch the top
    /// `fetch` rows and, when too few are memory rows, double the window. A
    /// short page (fewer rows than requested) proves the store was exhausted, so
    /// fewer than `k` memories is then the complete answer. If the window hits
    /// the cap while the store still returns a full page, completeness cannot be
    /// proven and the call fails explicitly instead of presenting an incomplete
    /// result as complete.
    async fn search_memory_rows(
        &self,
        q_emb: &[f32],
        fetch: usize,
    ) -> Result<Vec<SearchResult>, MemoryError>
    where
        V: VectorStore,
    {
        self.search_memory_rows_with_cap(q_emb, fetch, MAX_MEMORY_FETCH)
            .await
    }

    async fn search_memory_rows_with_cap(
        &self,
        q_emb: &[f32],
        mut fetch: usize,
        max_fetch: usize,
    ) -> Result<Vec<SearchResult>, MemoryError>
    where
        V: VectorStore,
    {
        loop {
            let results = self
                .store
                .similarity_search(q_emb, fetch)
                .await
                .map_err(|e| MemoryError::LoadError(e.to_string()))?;
            let memory_rows = results
                .iter()
                .filter(|r| is_own_document(&self.instance_id, &r.document))
                .count();
            if memory_rows >= self.k {
                return Ok(results);
            }
            if results.len() < fetch {
                // The store returned a short page: the scan is exhaustive.
                return Ok(results);
            }
            if fetch >= max_fetch {
                return Err(MemoryError::LoadError(format!(
                    "recall collected only {memory_rows} memory row(s) out of {fetch} candidates \
                     and cannot confirm the store was fully scanned; use a backend that supports \
                     metadata filtering (`type=memory`) or reduce unrelated documents in the store"
                )));
            }
            let next = fetch.saturating_mul(2);
            if next <= fetch {
                return Err(MemoryError::LoadError(format!(
                    "recall scan window overflowed at {fetch} candidates with only \
                     {memory_rows} memory row(s) found"
                )));
            }
            fetch = next;
        }
    }
}

#[async_trait]
impl<V, E> BaseMemory for VectorStoreRetrieverMemory<V, E>
where
    V: VectorStore,
    E: Embeddings,
{
    fn memory_variables(&self) -> Vec<&str> {
        vec![&self.memory_key]
    }

    fn input_key(&self) -> &str {
        &self.input_key
    }

    fn output_key(&self) -> &str {
        &self.output_key
    }

    async fn load_memory_variables(
        &self,
        inputs: &HashMap<String, String>,
    ) -> Result<HashMap<String, Value>, MemoryError> {
        let mut result = HashMap::new();
        // Use current input as retrieval query
        let query = inputs.get(&self.input_key).cloned().unwrap_or_default();
        if query.trim().is_empty() {
            result.insert(self.memory_key.clone(), Value::String(String::new()));
            return Ok(result);
        }

        let q_emb = self
            .embeddings
            .embed_query(&query)
            .await
            .map_err(|e| MemoryError::LoadError(e.to_string()))?;

        // T2: hybrid retrieval needs a wider candidate pool than it returns, so the
        // full-text channel has something to promote into the top-k.
        let fetch = match self.hybrid {
            Some(hybrid) => self.k.saturating_mul(hybrid.over_fetch),
            None => self.k,
        };

        // Prefer backend-side filtering: it ranks only memory rows, so business
        // documents sharing the store cannot crowd the memory out of the top-k.
        // Backends without metadata filtering fall back to widening the window
        // (a fixed top-k used to return an empty history when a business
        // document ranked first).
        let results = match self
            .store
            .similarity_search_with_filter(&q_emb, fetch, Some(&memory_filter(&self.instance_id)))
            .await
        {
            Ok(results) => results,
            Err(VectorStoreError::UnsupportedFilter(_)) => {
                self.search_memory_rows(&q_emb, fetch).await?
            }
            Err(e) => return Err(MemoryError::LoadError(e.to_string())),
        };

        // P1-5: `type` 元数据真正消费——只召回本记忆写入的文档(type=memory),
        // 共享向量库时避免把其他业务文档混进会话历史。后端过滤后这里仍保留
        // 本地过滤作为兜底(过滤不会放宽)。
        // FA-85: also require this instance's namespace tag, so two memories sharing
        // one store cannot retrieve each other's turns.
        let candidates: Vec<(f32, String)> = results
            .iter()
            .filter(|r| is_own_document(&self.instance_id, &r.document))
            .map(|r| (r.score, r.document.content.clone()))
            .collect();

        let history = match self.hybrid {
            None => candidates
                .into_iter()
                .take(self.k)
                .map(|(_, text)| text)
                .collect::<Vec<_>>()
                .join("\n\n"),
            Some(hybrid) => {
                // Re-rank: fused score first, then the raw vector score, then the text
                // — a total order, so equal scores never reorder between runs.
                let mut reranked: Vec<(f64, f32, String)> = candidates
                    .into_iter()
                    .map(|(score, text)| {
                        let fused = self.fuse(hybrid.lexical_weight, score, &text, &query);
                        (fused, score, text)
                    })
                    .collect();
                reranked.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| a.2.cmp(&b.2))
                });
                reranked.truncate(self.k);
                reranked
                    .into_iter()
                    .map(|(_, _, text)| text)
                    .collect::<Vec<_>>()
                    .join("\n\n")
            }
        };

        result.insert(self.memory_key.clone(), Value::String(history));
        Ok(result)
    }

    async fn save_context(
        &mut self,
        inputs: &HashMap<String, String>,
        outputs: &HashMap<String, String>,
    ) -> Result<(), MemoryError> {
        let input = inputs.get(&self.input_key);
        let output = outputs.get(&self.output_key);

        let text = match (input, output) {
            (Some(i), Some(o)) => format!("Human: {}\nAI: {}", i, o),
            (Some(i), None) => format!("Human: {}", i),
            (None, Some(o)) => format!("AI: {}", o),
            (None, None) => return Ok(()),
        };

        if text.trim().is_empty() {
            return Ok(());
        }

        // P1-5: 存的是"Human+AI 整段历史"(文档),用 embed_documents 走 provider 的
        // 文档口径;若 provider 不区分,等效 embed_query。
        let emb = if self.document_api {
            self.embeddings
                .embed_documents(&[text.as_str()])
                .await
                .map_err(|e| MemoryError::SaveError(e.to_string()))?
                .into_iter()
                .next()
                .ok_or_else(|| {
                    MemoryError::SaveError("embed_documents returned no vectors".to_string())
                })?
        } else {
            self.embeddings
                .embed_query(&text)
                .await
                .map_err(|e| MemoryError::SaveError(e.to_string()))?
        };

        let doc = Document::new(text)
            .with_metadata(MEMORY_TYPE_FIELD, MEMORY_TYPE_VALUE)
            .with_metadata(MEMORY_INSTANCE_FIELD, self.instance_id.as_str());

        let ids = self
            .store
            .add_documents(vec![doc], vec![emb])
            .await
            .map_err(|e| MemoryError::SaveError(e.to_string()))?;

        self.owned_ids.extend(ids);
        Ok(())
    }

    /// 清空本记忆写入的文档。
    ///
    /// P1-5 进程内语义:删除只覆盖本进程累积的 `owned_ids`;重启后 `owned_ids`
    /// 为空,`clear()` 为空操作,需直接操作向量库清理孤儿文档。
    async fn clear(&mut self) -> Result<(), MemoryError> {
        // M-28 + cancellation safety: retire an id from `owned_ids` only after
        // its delete succeeds, and mutate the vec in place rather than taking it
        // up front. If this future is dropped (cancelled) mid-delete, the id is
        // still bookkept, so a retry can finish the cleanup; a delete that did
        // land before the cancellation returns `DocumentNotFound` on retry and is
        // retired then.
        while let Some(id) = self.owned_ids.last().cloned() {
            match self.store.delete_document(&id).await {
                Ok(()) | Err(VectorStoreError::DocumentNotFound(_)) => {
                    self.owned_ids.pop();
                }
                Err(e) => {
                    return Err(MemoryError::ClearError(format!(
                        "Failed to delete document '{}': {}",
                        id, e
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_embeddings::MockEmbeddings;
    use lc_vector_stores::{Document, InMemoryVectorStore, SearchResult, VectorStoreError};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn make_memory(k: usize) -> VectorStoreRetrieverMemory<InMemoryVectorStore, MockEmbeddings> {
        VectorStoreRetrieverMemory::new(InMemoryVectorStore::new(), MockEmbeddings::new(32), k)
    }

    fn inputs(s: &str) -> HashMap<String, String> {
        HashMap::from([("input".to_string(), s.to_string())])
    }

    fn outputs(s: &str) -> HashMap<String, String> {
        HashMap::from([("output".to_string(), s.to_string())])
    }

    /// FA-85: the namespace tag used by tests that hand-build stored documents, so
    /// they match a memory explicitly configured with the same instance id.
    const TEST_INSTANCE: &str = "test-instance";

    fn memory_doc(content: &str) -> Document {
        Document::new(content)
            .with_metadata(MEMORY_TYPE_FIELD, MEMORY_TYPE_VALUE)
            .with_metadata(MEMORY_INSTANCE_FIELD, TEST_INSTANCE)
    }

    #[tokio::test]
    async fn test_save_and_load_roundtrip() {
        let mut mem = make_memory(3);
        mem.save_context(&inputs("apple"), &outputs("fruit"))
            .await
            .unwrap();

        // Load should succeed without error (mock embeddings may not produce positive similarity)
        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let _history = vars.get("history").unwrap().as_str().unwrap();
    }

    #[tokio::test]
    async fn test_top_k_limit() {
        let mut mem = make_memory(2);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();
        mem.save_context(&inputs("banana"), &outputs("b"))
            .await
            .unwrap();
        mem.save_context(&inputs("cherry"), &outputs("c"))
            .await
            .unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        let segments = history.split("\n\n").filter(|s| !s.is_empty()).count();
        assert!(
            segments <= 2,
            "k=2 should retrieve at most 2 segments, got {}",
            segments
        );
    }

    #[tokio::test]
    async fn test_all_retrievable_when_k_large() {
        let mut mem = make_memory(5);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();
        mem.save_context(&inputs("banana"), &outputs("b"))
            .await
            .unwrap();
        mem.save_context(&inputs("cherry"), &outputs("c"))
            .await
            .unwrap();

        // k=5 >= document count, should at least retrieve query-relevant documents
        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(!history.is_empty(), "history should not be empty");
    }

    #[tokio::test]
    async fn test_clear() {
        let mut mem = make_memory(3);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();
        mem.clear().await.unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(history.is_empty());
    }

    #[tokio::test]
    async fn test_empty_query_returns_empty() {
        let mut mem = make_memory(3);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();

        // Empty query should not error, return empty history
        let empty_inputs = HashMap::new();
        let vars = mem.load_memory_variables(&empty_inputs).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(history.is_empty());
    }

    #[tokio::test]
    async fn test_memory_variables() {
        let mem = make_memory(3);
        assert_eq!(mem.memory_variables(), vec!["history"]);
    }

    #[tokio::test]
    async fn test_custom_memory_key() {
        let mem = make_memory(3).with_memory_key("chat_history");
        assert_eq!(mem.memory_variables(), vec!["chat_history"]);
    }

    #[tokio::test]
    async fn test_recall_filters_non_memory_documents() {
        // P1-5: 共享向量库混入非 memory 文档时,召回只返回 type=memory 的文档。
        let mut mem = make_memory(3);
        mem.save_context(&inputs("apple"), &outputs("fruit"))
            .await
            .unwrap();

        // 直接往共享库写入一条非 memory 文档(模拟其他业务文档)。
        let foreign_emb = mem
            .embeddings
            .embed_query("unrelated business document")
            .await
            .unwrap();
        mem.store
            .add_documents(
                vec![Document::new("unrelated business document").with_metadata("type", "kb")],
                vec![foreign_emb],
            )
            .await
            .unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            !history.contains("unrelated business document"),
            "recall should filter non-memory documents, got: {}",
            history
        );
    }

    #[tokio::test]
    async fn widening_unfiltered_search_still_respects_k() {
        let store = ScriptedStore(vec![
            SearchResult {
                document: Document::new("foreign").with_metadata("type", "kb"),
                score: 1.0,
            },
            SearchResult {
                document: memory_doc("first"),
                score: 0.9,
            },
            SearchResult {
                document: memory_doc("second"),
                score: 0.8,
            },
            SearchResult {
                document: memory_doc("third"),
                score: 0.7,
            },
        ]);
        let memory = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(4), 2)
            .with_instance_id(TEST_INSTANCE);
        let vars = memory
            .load_memory_variables(&inputs("query"))
            .await
            .unwrap();
        assert_eq!(vars["history"].as_str().unwrap(), "first\n\nsecond");
    }

    #[tokio::test]
    async fn test_document_api_false_uses_embed_query() {
        // 关闭文档口径后仍能正常写入/召回(provider 不区分时等效)。
        let mut mem = make_memory(3).with_document_api(false);
        mem.save_context(&inputs("apple"), &outputs("fruit"))
            .await
            .unwrap();
        mem.clear().await.unwrap();
    }

    #[tokio::test]
    async fn test_skips_when_nothing_to_save() {
        let mut mem = make_memory(3);
        // Neither input nor output, should return Ok without writing
        mem.save_context(&HashMap::new(), &HashMap::new())
            .await
            .unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(history.is_empty());
    }

    // ---- T2: hybrid (vector + full-text) retrieval ----

    /// Store returning a fixed candidate list in the given order, so the vector
    /// channel's scores are fully controlled by the test.
    struct ScriptedStore(Vec<SearchResult>);

    impl ScriptedStore {
        /// `(vector_score, content)` pairs, most similar first.
        fn new(entries: &[(f32, &str)]) -> Self {
            Self(
                entries
                    .iter()
                    .map(|(score, content)| SearchResult {
                        document: memory_doc(content),
                        score: *score,
                    })
                    .collect(),
            )
        }
    }

    #[async_trait]
    impl VectorStore for ScriptedStore {
        async fn add_documents(
            &self,
            _documents: Vec<Document>,
            _embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            Ok(Vec::new())
        }
        async fn similarity_search(
            &self,
            _query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            Ok(self.0.iter().take(k).cloned().collect())
        }
        async fn get_document(&self, _id: &str) -> Result<Option<Document>, VectorStoreError> {
            Ok(None)
        }
        async fn get_embedding(&self, _id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            Ok(None)
        }
        async fn delete_document(&self, _id: &str) -> Result<(), VectorStoreError> {
            Ok(())
        }
        async fn count(&self) -> usize {
            self.0.len()
        }
        async fn clear(&self) -> Result<(), VectorStoreError> {
            Ok(())
        }
    }

    fn scripted_memory(
        entries: &[(f32, &str)],
        k: usize,
    ) -> VectorStoreRetrieverMemory<ScriptedStore, MockEmbeddings> {
        VectorStoreRetrieverMemory::new(ScriptedStore::new(entries), MockEmbeddings::new(32), k)
            .with_instance_id(TEST_INSTANCE)
    }

    fn segments(vars: &HashMap<String, Value>) -> Vec<String> {
        vars.get("history")
            .unwrap()
            .as_str()
            .unwrap()
            .split("\n\n")
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// The point of hybrid retrieval: the full-text channel promotes an exact-literal
    /// match the vector channel ranked below a topically-similar but literal-free one.
    #[tokio::test]
    async fn hybrid_retrieval_promotes_full_text_match() {
        let entries = [
            (0.9, "we discussed the weather and the weekend plans"),
            (0.4, "the error code E4021 means the quota was exceeded"),
        ];

        // Pure vector: the high-similarity, literal-free turn wins.
        let plain = scripted_memory(&entries, 1);
        let plain_vars = plain
            .load_memory_variables(&inputs("error code E4021"))
            .await
            .unwrap();
        assert!(segments(&plain_vars)[0].contains("weather"));

        // Hybrid with a full-text-heavy weight: the literal match wins.
        let hybrid = scripted_memory(&entries, 1)
            .with_hybrid_retrieval(HybridRetrieval::new(0.8).with_over_fetch(3));
        let hybrid_vars = hybrid
            .load_memory_variables(&inputs("error code E4021"))
            .await
            .unwrap();
        assert_eq!(segments(&hybrid_vars), vec![entries[1].1.to_string()]);
    }

    /// `lexical_weight = 0.0` must degrade exactly to the vector ordering.
    #[tokio::test]
    async fn hybrid_retrieval_with_zero_lexical_weight_is_vector_order() {
        let entries = [
            (0.9, "we discussed the weather and the weekend plans"),
            (0.4, "the error code E4021 means the quota was exceeded"),
        ];
        let mem = scripted_memory(&entries, 2).with_lexical_weight(0.0);
        let vars = mem
            .load_memory_variables(&inputs("error code E4021"))
            .await
            .unwrap();
        let got = segments(&vars);
        assert_eq!(
            got,
            vec![entries[0].1.to_string(), entries[1].1.to_string()]
        );
    }

    /// Over-fetch is what lets the full-text channel reach a document the vector
    /// channel placed outside the top-k.
    #[tokio::test]
    async fn hybrid_retrieval_over_fetch_reaches_beyond_top_k() {
        let entries = [
            (0.95, "alpha unrelated chatter one"),
            (0.90, "beta unrelated chatter two"),
            (0.30, "the migration id ZQ-7781 is the one to use"),
        ];
        // k = 1, over-fetch 3 → the third candidate is fetched and can be promoted.
        let mem = scripted_memory(&entries, 1).with_hybrid_retrieval(HybridRetrieval::new(0.9));
        let vars = mem
            .load_memory_variables(&inputs("migration id ZQ-7781"))
            .await
            .unwrap();
        assert_eq!(segments(&vars), vec![entries[2].1.to_string()]);
    }

    /// The over-fetch pool must never grow the *result* past `k`.
    #[tokio::test]
    async fn hybrid_retrieval_still_caps_results_at_k() {
        let entries = [
            (0.9, "one memory about alpha"),
            (0.8, "two memory about beta"),
            (0.7, "three memory about gamma"),
            (0.6, "four memory about delta"),
        ];
        let mem = scripted_memory(&entries, 2).with_lexical_weight(0.5);
        let vars = mem
            .load_memory_variables(&inputs("memory about"))
            .await
            .unwrap();
        assert_eq!(segments(&vars).len(), 2);
    }

    /// `type = memory` filtering happens *before* re-ranking, so a foreign document
    /// with a perfect full-text match can never enter the history.
    #[tokio::test]
    async fn hybrid_retrieval_filters_foreign_documents_before_reranking() {
        let store = ScriptedStore(vec![
            SearchResult {
                document: Document::new("the error code E4021 means the quota was exceeded")
                    .with_metadata("type", "kb"),
                score: 0.95,
            },
            SearchResult {
                document: memory_doc("an unrelated memory turn"),
                score: 0.2,
            },
        ]);
        let mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(32), 1)
            .with_instance_id(TEST_INSTANCE)
            .with_lexical_weight(1.0);
        let vars = mem
            .load_memory_variables(&inputs("error code E4021"))
            .await
            .unwrap();
        assert_eq!(
            segments(&vars),
            vec!["an unrelated memory turn".to_string()]
        );
    }

    #[test]
    fn hybrid_settings_are_clamped() {
        assert_eq!(HybridRetrieval::new(2.0).lexical_weight, 1.0);
        assert_eq!(HybridRetrieval::new(-1.0).lexical_weight, 0.0);
        assert_eq!(HybridRetrieval::new(0.5).over_fetch, 3);
        assert_eq!(HybridRetrieval::new(0.5).with_over_fetch(0).over_fetch, 1);

        let mem = make_memory(2).with_lexical_weight(0.25);
        assert_eq!(
            mem.hybrid_retrieval(),
            Some(HybridRetrieval::new(0.25)),
            "with_lexical_weight must enable hybrid retrieval"
        );
        assert_eq!(make_memory(2).hybrid_retrieval(), None);
    }

    /// VectorStore that fails exactly the first `delete_document` call, succeeding afterwards,
    /// to exercise M-28's mid-clear partial-failure retry. All other ops delegate to an inner
    /// `InMemoryVectorStore`.
    struct FailsOnceDelete(InMemoryVectorStore, AtomicBool);

    #[async_trait]
    impl VectorStore for FailsOnceDelete {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            self.0.add_documents(documents, embeddings).await
        }
        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.0.similarity_search(query_embedding, k).await
        }
        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            self.0.get_document(id).await
        }
        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.0.get_embedding(id).await
        }
        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            if self.1.swap(false, Ordering::SeqCst) {
                return Err(VectorStoreError::StorageError(
                    "simulated transient delete failure".to_string(),
                ));
            }
            self.0.delete_document(id).await
        }
        async fn count(&self) -> usize {
            self.0.count().await
        }
        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.0.clear().await
        }
    }

    #[tokio::test]
    async fn test_clear_partial_failure_retriable() {
        // M-28: a mid-clear delete failure must not retire the remaining owned ids, so a
        // subsequent clear() can finish deleting them instead of orphaning the docs.
        let store = FailsOnceDelete(InMemoryVectorStore::new(), AtomicBool::new(true));
        let mut mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(32), 3);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();
        mem.save_context(&inputs("banana"), &outputs("b"))
            .await
            .unwrap();

        // first clear hits the simulated failure -> the failed id + the not-yet-tried ids stay tracked
        assert!(mem.clear().await.is_err());
        // second clear succeeds and actually deletes everything (proves nothing got orphaned)
        mem.clear().await.unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        assert!(vars.get("history").unwrap().as_str().unwrap().is_empty());
    }

    /// A business document ranked above a memory must not crowd the memory out:
    /// the backend-side `type=memory` filter ranks only memory rows.
    #[tokio::test]
    async fn backend_filter_prevents_business_documents_from_crowding_out_memories() {
        let mut mem = make_memory(1);
        mem.save_context(&inputs("apple"), &outputs("fruit"))
            .await
            .unwrap();
        // Same vector as the query, so it ranks first without filtering.
        let query_vec = mem.embeddings.embed_query("apple").await.unwrap();
        mem.store
            .add_documents(
                vec![Document::new("business apple doc").with_metadata("type", "kb")],
                vec![query_vec],
            )
            .await
            .unwrap();

        let vars = mem.load_memory_variables(&inputs("apple")).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            history.contains("Human: apple"),
            "memory was crowded out: {history:?}"
        );
    }

    /// Backends without metadata filtering must widen the fetch window until
    /// enough memory rows are collected instead of returning an empty history.
    #[tokio::test]
    async fn fallback_widens_past_business_documents_when_backend_cannot_filter() {
        let store = ScriptedStore(vec![
            SearchResult {
                document: Document::new("business first").with_metadata("type", "kb"),
                score: 0.99,
            },
            SearchResult {
                document: memory_doc("memory second"),
                score: 0.9,
            },
        ]);
        let mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(32), 1)
            .with_instance_id(TEST_INSTANCE);
        let vars = mem
            .load_memory_variables(&inputs("anything"))
            .await
            .unwrap();
        assert_eq!(segments(&vars), vec!["memory second".to_string()]);
    }

    /// When the cap is hit while the store still returns full pages, fewer than
    /// `k` memories cannot be proven complete — the call must fail loudly.
    #[tokio::test]
    async fn recall_errors_when_the_scan_cap_cannot_confirm_completeness() {
        let store = ScriptedStore(vec![
            SearchResult {
                document: Document::new("foreign").with_metadata("type", "kb"),
                score: 1.0,
            },
            SearchResult {
                document: memory_doc("only memory"),
                score: 0.9,
            },
        ]);
        let mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(4), 2)
            .with_instance_id(TEST_INSTANCE);
        let error = mem
            .search_memory_rows_with_cap(&[0.1, 0.2, 0.3, 0.4], 2, 2)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("cannot confirm"),
            "expected an explicit completeness error, got {error}"
        );
    }

    /// A short page proves the store was exhausted: returning fewer than `k`
    /// memories is then the complete, correct answer.
    #[tokio::test]
    async fn recall_accepts_fewer_than_k_when_the_store_is_exhausted() {
        let store = ScriptedStore(vec![
            SearchResult {
                document: Document::new("foreign").with_metadata("type", "kb"),
                score: 1.0,
            },
            SearchResult {
                document: memory_doc("only memory"),
                score: 0.9,
            },
        ]);
        let mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(4), 5)
            .with_instance_id(TEST_INSTANCE);
        let results = mem
            .search_memory_rows_with_cap(&[0.1, 0.2, 0.3, 0.4], 5, 5)
            .await
            .unwrap();
        assert_eq!(results.len(), 2);
    }

    /// Store that can block the first delete, creating a cancellation window.
    #[derive(Clone)]
    struct BlockingDeleteStore {
        inner: Arc<InMemoryVectorStore>,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        block_next: Arc<AtomicBool>,
    }

    #[async_trait]
    impl VectorStore for BlockingDeleteStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            self.inner.add_documents(documents, embeddings).await
        }

        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.inner.similarity_search(query_embedding, k).await
        }

        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            self.inner.get_document(id).await
        }

        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.inner.get_embedding(id).await
        }

        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            if self.block_next.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            self.inner.delete_document(id).await
        }

        async fn count(&self) -> usize {
            self.inner.count().await
        }

        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.inner.clear().await
        }
    }

    /// Cancelling `clear()` mid-delete must leave the id bookkept, so a retry
    /// still removes the document.
    #[tokio::test]
    async fn clear_remains_retriable_after_cancellation() {
        let store = BlockingDeleteStore {
            inner: Arc::new(InMemoryVectorStore::new()),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            block_next: Arc::new(AtomicBool::new(true)),
        };
        let mut mem = VectorStoreRetrieverMemory::new(store.clone(), MockEmbeddings::new(4), 1);
        mem.save_context(&inputs("apple"), &outputs("a"))
            .await
            .unwrap();
        let mem = Arc::new(tokio::sync::Mutex::new(mem));

        let clearing = {
            let mem = mem.clone();
            tokio::spawn(async move { mem.lock().await.clear().await })
        };
        store.entered.notified().await;
        clearing.abort();
        let _ = clearing.await;

        // The blocked delete never ran; the retry must still know about the id.
        mem.lock().await.clear().await.unwrap();
        assert!(
            store.inner.get_all_documents().await.unwrap().is_empty(),
            "the retry must remove the document"
        );
    }

    /// FA-85: records written before the per-instance namespace tag existed (`type =
    /// memory` only) cannot be attributed to one memory, so they are intentionally not
    /// recalled. `with_instance_id` lets callers re-adopt a namespace they control.
    #[tokio::test]
    async fn legacy_untagged_memory_documents_are_not_recalled() {
        let store = ScriptedStore(vec![SearchResult {
            document: Document::new("legacy turn").with_metadata("type", "memory"),
            score: 1.0,
        }]);
        let mem = VectorStoreRetrieverMemory::new(store, MockEmbeddings::new(4), 1)
            .with_instance_id(TEST_INSTANCE);

        let vars = mem.load_memory_variables(&inputs("legacy")).await.unwrap();
        assert_eq!(
            vars["history"].as_str().unwrap(),
            "",
            "unattributed legacy records must not leak into a new instance"
        );
    }

    /// FA-85: two memories sharing one vector store must be isolated by their
    /// per-instance namespace tag — neither can recall the other's turns, and
    /// `clear` removes only the instance's own records.
    #[derive(Clone)]
    struct SharedStore(Arc<InMemoryVectorStore>);

    #[async_trait]
    impl VectorStore for SharedStore {
        async fn add_documents(
            &self,
            documents: Vec<Document>,
            embeddings: Vec<Vec<f32>>,
        ) -> Result<Vec<String>, VectorStoreError> {
            self.0.add_documents(documents, embeddings).await
        }
        async fn similarity_search(
            &self,
            query_embedding: &[f32],
            k: usize,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.0.similarity_search(query_embedding, k).await
        }
        async fn similarity_search_with_filter(
            &self,
            query_embedding: &[f32],
            k: usize,
            filter: Option<&MetadataFilter>,
        ) -> Result<Vec<SearchResult>, VectorStoreError> {
            self.0
                .similarity_search_with_filter(query_embedding, k, filter)
                .await
        }
        async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
            self.0.get_document(id).await
        }
        async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
            self.0.get_embedding(id).await
        }
        async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
            self.0.delete_document(id).await
        }
        async fn count(&self) -> usize {
            self.0.count().await
        }
        async fn clear(&self) -> Result<(), VectorStoreError> {
            self.0.clear().await
        }
    }

    #[tokio::test]
    async fn instances_sharing_a_store_do_not_recall_each_others_turns() {
        let shared = Arc::new(InMemoryVectorStore::new());
        let mut a: VectorStoreRetrieverMemory<SharedStore, MockEmbeddings> =
            VectorStoreRetrieverMemory::new(
                SharedStore(shared.clone()),
                MockEmbeddings::new(32),
                5,
            );
        let mut b: VectorStoreRetrieverMemory<SharedStore, MockEmbeddings> =
            VectorStoreRetrieverMemory::new(
                SharedStore(shared.clone()),
                MockEmbeddings::new(32),
                5,
            );

        a.save_context(
            &inputs("alpha secret of conversation a"),
            &outputs("answer for a"),
        )
        .await
        .unwrap();
        b.save_context(
            &inputs("beta secret of conversation b"),
            &outputs("answer for b"),
        )
        .await
        .unwrap();

        assert_ne!(a.instance_id(), b.instance_id());
        assert_eq!(shared.count().await, 2);

        let a_history = a
            .load_memory_variables(&inputs("alpha secret of conversation a"))
            .await
            .unwrap()["history"]
            .as_str()
            .unwrap()
            .to_string();
        let b_history = b
            .load_memory_variables(&inputs("beta secret of conversation b"))
            .await
            .unwrap()["history"]
            .as_str()
            .unwrap()
            .to_string();

        assert!(a_history.contains("conversation a"));
        assert!(
            !a_history.contains("conversation b"),
            "instance A recalled instance B's turn: {a_history}"
        );
        assert!(b_history.contains("conversation b"));
        assert!(
            !b_history.contains("conversation a"),
            "instance B recalled instance A's turn: {b_history}"
        );

        // `owned_ids` covers this instance's records and nothing else.
        a.clear().await.unwrap();
        assert_eq!(
            shared.count().await,
            1,
            "clear must remove only the clearing instance's records"
        );
        let b_history = b
            .load_memory_variables(&inputs("beta secret of conversation b"))
            .await
            .unwrap()["history"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            b_history.contains("conversation b"),
            "the other instance's records must survive clear: {b_history}"
        );
    }
}
