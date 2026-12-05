use async_trait::async_trait;
use lc_embeddings::{EmbeddingError, Embeddings, MockEmbeddings};
use lc_rag::unified_hybrid::{FusionMode, HybridIndexConfig, UnifiedHybridIndex};
use lc_rag::{DocumentResolver, RecursiveRetriever, RetrieverError, RetrieverTrait};
use lc_vector_stores::{Document, InMemoryVectorStore, SearchResult};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

struct Root;
#[async_trait]
impl RetrieverTrait for Root {
    async fn retrieve(&self, _: &str, _: usize) -> Result<Vec<Document>, RetrieverError> {
        Ok(vec![Document::new("summary").with_id("parent")])
    }
    async fn retrieve_with_scores(
        &self,
        _: &str,
        _: usize,
    ) -> Result<Vec<SearchResult>, RetrieverError> {
        Ok(vec![SearchResult {
            document: Document::new("summary").with_id("parent"),
            score: 1.0,
        }])
    }
    async fn add_documents(&self, _: Vec<Document>) -> Result<(), RetrieverError> {
        Ok(())
    }
}
struct Child;
#[async_trait]
impl DocumentResolver for Child {
    async fn resolve(&self, _: &Document) -> Result<Vec<Document>, RetrieverError> {
        Ok(vec![Document::new("source").with_id("source")])
    }
}
#[tokio::test]
async fn recursive_retrieval_can_return_expanded_source_at_limit() {
    let r = RecursiveRetriever::new(Arc::new(Root), Arc::new(Child), 1);
    assert_eq!(
        r.retrieve("q", 1).await.unwrap()[0].id.as_deref(),
        Some("source")
    );
}
#[test]
fn rrf_distinguishes_ids_and_unidentified_content() {
    use std::hash::{Hash, Hasher};
    let mut h = fnv::FnvHasher::default();
    "content".hash(&mut h);
    let a = Document::new("different").with_id(format!("{:016x}", h.finish()));
    let b = Document::new("content");
    assert_eq!(
        lc_rag::hybrid::reciprocal_rank_fusion(vec![a, b], vec![], 60).len(),
        2
    );
}
#[tokio::test]
async fn weighted_fusion_matches_detailed_retrieval() {
    let config = HybridIndexConfig::new().with_fusion(FusionMode::Weighted {
        bm25_weight: 1.0,
        vector_weight: 0.0,
    });
    let index = UnifiedHybridIndex::with_config(
        Arc::new(MockEmbeddings::new(4)),
        Arc::new(InMemoryVectorStore::new()),
        4,
        config,
    );
    index
        .add_document(Document::new("apple fruit").with_id("fruit"))
        .await
        .unwrap();
    let normal = index.retrieve("apple", 1).await.unwrap();
    let detailed = index.retrieve_with_details("apple", 1).await.unwrap();
    assert!((normal[0].score - detailed[0].rrf_score).abs() < 1e-6);
}
#[tokio::test]
async fn hybrid_details_keep_best_parent_rank() {
    use lc_rag::late_chunking::LateChunk;
    let e = Arc::new(MockEmbeddings::new(4));
    let v = e.embed_query("apple").await.unwrap();
    let index = UnifiedHybridIndex::with_config(
        e,
        Arc::new(InMemoryVectorStore::new()),
        4,
        HybridIndexConfig::new(),
    );
    let chunks = vec![
        LateChunk {
            range: (0, 5),
            text: "apple".into(),
            vector: v.clone(),
        },
        LateChunk {
            range: (6, 11),
            text: "apple".into(),
            vector: v,
        },
    ];
    index
        .add_late_chunked_document(Document::new("apple apple").with_id("p"), &chunks)
        .await
        .unwrap();
    let results = index.retrieve_with_details("apple", 1).await.unwrap();
    assert_eq!(results[0].vector_rank, Some(1));
    assert_eq!(results[0].matched_chunks, vec!["p::0", "p::1"]);
}

#[tokio::test]
async fn merged_bm25_result_retains_only_matching_chunk_ids() {
    use lc_rag::late_chunking::LateChunk;
    let e = Arc::new(MockEmbeddings::new(4));
    let v = e.embed_query("apple").await.unwrap();
    let config = HybridIndexConfig::new()
        .with_top_k(10, 0)
        .with_merge_threshold(0.0);
    let index = UnifiedHybridIndex::with_config(e, Arc::new(InMemoryVectorStore::new()), 4, config);
    let chunks = vec![
        LateChunk {
            range: (0, 5),
            text: "apple".into(),
            vector: v.clone(),
        },
        LateChunk {
            range: (6, 12),
            text: "banana".into(),
            vector: v,
        },
    ];
    index
        .add_late_chunked_document(Document::new("apple banana").with_id("p"), &chunks)
        .await
        .unwrap();
    let results = index.retrieve_with_details("apple", 1).await.unwrap();
    assert_eq!(results[0].matched_chunks, vec!["p::0"]);
}
#[tokio::test]
async fn reindex_removes_obsolete_bm25_chunks() {
    let config = HybridIndexConfig::new()
        .with_chunk_size(20)
        .with_top_k(10, 0)
        .with_merge_threshold(0.0);
    let index = UnifiedHybridIndex::with_config(
        Arc::new(MockEmbeddings::new(4)),
        Arc::new(InMemoryVectorStore::new()),
        4,
        config,
    );
    index
        .add_document(
            Document::new("boring filler words repeating more filler words uniquekeywordxyz")
                .with_id("p"),
        )
        .await
        .unwrap();
    assert!(!index
        .retrieve("uniquekeywordxyz", 5)
        .await
        .unwrap()
        .is_empty());
    index
        .add_document(Document::new("fresh").with_id("p"))
        .await
        .unwrap();
    assert!(index
        .retrieve("uniquekeywordxyz", 5)
        .await
        .unwrap()
        .is_empty());
}
struct FailDocuments(AtomicBool);
#[async_trait]
impl Embeddings for FailDocuments {
    fn dimension(&self) -> usize {
        2
    }
    fn model_name(&self) -> &str {
        "injected"
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>, EmbeddingError> {
        Ok(vec![1.0, 0.0])
    }
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if self.0.load(Ordering::SeqCst) {
            return Err(EmbeddingError::ApiError("injected".into()));
        }
        Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
    }
}

struct WrongWidth(AtomicBool);
#[async_trait]
impl Embeddings for WrongWidth {
    fn dimension(&self) -> usize {
        2
    }
    fn model_name(&self) -> &str {
        "wrong-width"
    }
    async fn embed_query(&self, _: &str) -> Result<Vec<f32>, EmbeddingError> {
        Ok(vec![1.0, 0.0])
    }
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        Ok(texts
            .iter()
            .map(|_| {
                if self.0.load(Ordering::SeqCst) {
                    vec![1.0]
                } else {
                    vec![1.0, 0.0]
                }
            })
            .collect())
    }
}
#[tokio::test]
async fn malformed_embedding_preserves_previous_document() {
    let e = Arc::new(WrongWidth(AtomicBool::new(false)));
    let config = HybridIndexConfig::new()
        .with_chunk_size(100)
        .with_top_k(10, 0)
        .with_merge_threshold(0.0);
    let index =
        UnifiedHybridIndex::with_config(e.clone(), Arc::new(InMemoryVectorStore::new()), 2, config);
    index
        .add_document(Document::new("originalword").with_id("p"))
        .await
        .unwrap();
    e.0.store(true, Ordering::SeqCst);
    assert!(index
        .add_document(Document::new("replacementword").with_id("p"))
        .await
        .is_err());
    assert!(!index.retrieve("originalword", 5).await.unwrap().is_empty());
}
#[tokio::test]
async fn failed_embedding_preserves_previous_document() {
    let e = Arc::new(FailDocuments(AtomicBool::new(false)));
    let config = HybridIndexConfig::new()
        .with_chunk_size(100)
        .with_top_k(10, 0)
        .with_merge_threshold(0.0);
    let index =
        UnifiedHybridIndex::with_config(e.clone(), Arc::new(InMemoryVectorStore::new()), 2, config);
    index
        .add_document(Document::new("originalword").with_id("p"))
        .await
        .unwrap();
    e.0.store(true, Ordering::SeqCst);
    assert!(index
        .add_document(Document::new("replacementword").with_id("p"))
        .await
        .is_err());
    assert!(!index.retrieve("originalword", 5).await.unwrap().is_empty());
}
