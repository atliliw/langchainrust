#![warn(missing_docs)]
// lc-rag/src/lib.rs
//! RAG (Retrieval-Augmented Generation) module for LangChainRust.
//!
//! Provides document loaders, text splitters, retrievers, BM25 search,
//! hybrid retrieval, GraphRAG, HyDE, multi-query, reranking,
//! multimodal (image+text) retrieval, and a full RAG pipeline builder.

pub mod adapter;
pub mod agentic_retrieval;
/// Answer confidence from an answer's own token logprobs (feature
/// `hallucination-spans`).
#[cfg(feature = "hallucination-spans")]
pub mod answer_confidence;
pub mod bm25;
pub mod chunking;
pub mod colbert;
pub mod colbert_finetune;
pub mod compression;
pub mod context_editing;
pub mod context_injection;
pub mod contextual;
pub mod graph_rag;
pub mod hybrid;
pub mod hyde;
pub mod indexes;
pub mod late_chunking;
pub mod loaders;
pub mod mmr;
pub mod multi_query;
pub mod multimodal;
pub mod neural_rerank;
pub mod parent_document;
pub mod pipeline;
pub mod raptor;
pub mod reranking;
pub mod retriever;
pub mod retriever_runnable;
pub mod retrievers;
pub mod self_query;
pub mod semantic_cache;
pub mod semantic_splitter;
pub mod sentence_window;
pub mod splitter;
mod structured;
pub mod unified_hybrid;

pub use adapter::RagRunnable;
pub use agentic_retrieval::{refine_query, IterativeRetrieval, IterativeRetriever};
#[cfg(feature = "hallucination-spans")]
pub use answer_confidence::{
    assess_answer_confidence, AnswerConfidence, ConfidenceError, ConfidenceModel,
    DEFAULT_CONFIDENCE_TOP_LOGPROBS,
};
pub use chunking::{
    parse_propositions, ContextualHeaderConfig, ContextualHeaderTransformer, PropositionChunker,
    CONTEXTUAL_HEADER_KEY,
};
pub use compression::{
    CompressionMode, CompressionRetriever, ContextCompressor, LlmCompressor, NoopCompressor,
};
pub use context_editing::{
    dedup_hits, dedup_hits_with_threshold, fit_to_budget, fit_to_budget_owned, trim_redundant,
    trim_redundant_with_min_run, ContextEditor, ContextEditorConfig, DropReason, EditedDoc,
};
pub use context_injection::{
    ContextInjectionConfig, ContextInjector, CONTEXT_INJECTED_KEY, PARENT_TITLE_KEY,
};
pub use contextual::{
    ContextualConfig, ContextualEnhancer, ContextualError, CONTEXTUAL_METADATA_KEY,
};
#[cfg(feature = "hallucination-spans")]
pub use lc_evaluation::HallucinationSpanEvaluator;
pub use parent_document::ParentDocumentRetriever;
#[cfg(feature = "hallucination-spans")]
pub use pipeline::RAGConfidenceResult;
pub use pipeline::{RAGPipeline, RAGPipelineBuilder, RAGQueryResult};
pub use raptor::{
    RaptorConfig, RaptorIndex, RaptorNode, RaptorRetriever, RaptorSearchMode, RaptorSummarizer,
    RAPTOR_LEVEL_METADATA_KEY, RAPTOR_NODE_METADATA_KEY, RAPTOR_SUMMARY_METADATA_KEY,
};
pub use retriever_runnable::RetrieverRunnable;

pub use loaders::{
    parse_confluence_content, parse_notion_blocks, CSVLoader, ConfluenceLoader, DocumentLoader,
    DocumentStream, DocxLoader, EmailFormat, EmailLoader, EpubLoader, GcsObjectLoader,
    GitRepoLoader, HTMLLoader, JSONLoader, LoaderError, MarkdownLoader, NotionLoader, PDFLoader,
    PptxLoader, S3ObjectLoader, SitemapLoader, SqlDumpLoader, TextLoader, WebScraperLoader,
    XlsxLoader,
};
pub use retriever::{Retriever, RetrieverError, RetrieverTrait, SimilarityRetriever};
pub use retrievers::{DocumentResolver, EnsembleRetriever, RecursiveRetriever};
pub use self_query::{SelfQueryArgs, SelfQueryRetriever};
pub use semantic_cache::{CacheHitKind, CachedRetriever, SemanticCacheConfig, SemanticCacheCore};
pub use semantic_splitter::SemanticSplitter;
pub use sentence_window::SentenceWindowRetriever;
pub use splitter::{
    CodeSplitter, MarkdownHeaderSplitter, RecursiveCharacterSplitter, TextSplitter, TokenSplitter,
};

pub use bm25::{
    AutoMergingConfig, BM25Params, BM25Retriever, ChunkedBM25Retriever, ChunkedSearchResult,
    Tokenizer,
};

pub use hybrid::{filter_by_score, reciprocal_rank_fusion, RetrievalSource, RetrievedDocument};
// T11 (0.23): pure MMR selection (id, relevance, embedding) used as the vector-side
// diversity post-processor behind `UnifiedHybridIndex::retrieve_mmr`.
pub use mmr::mmr;
pub use unified_hybrid::{FusionMode, HybridIndexConfig, HybridSearchResult, UnifiedHybridIndex};

pub use multi_query::{
    MultiQueryConfig, MultiQueryError, MultiQueryRetriever, StaticQueryGenerator,
};

// B7 (v0.22.4): image+text chunking and cross-modal retrieval over one
// shared vision embedding space.
pub use multimodal::{
    ImageAsset, MediaBlock, ModalityFilter, MultimodalChunkConfig, MultimodalChunker,
    MultimodalRetriever, MM_CAPTION_KEY, MM_KIND_IMAGE, MM_KIND_KEY, MM_KIND_TEXT, MM_MIME_KEY,
    MM_URL_KEY,
};

pub use hyde::{HyDEConfig, HyDEError, HyDERetriever};
pub use indexes::{
    HierarchicalNode, HierarchicalNodeIndex, HierarchicalNodeRetriever, KeywordTableConfig,
    KeywordTableIndex, KeywordTableRetriever, SummaryIndex, SummaryIndexConfig, SummaryRetriever,
};
pub use late_chunking::{
    late_chunk, late_index_in, late_index_in_replacing, late_index_in_report, pool_tokens,
    LateChunk, LateChunkConfig, LateIndexReport, StaleCleanup, LATE_CHUNK_PARENT_KEY,
};

pub use colbert::{score as colbert_score, ColbertRerank};
pub use colbert_finetune::{
    build_triplets, distillation_loss, distillation_pair_weights, embed_triplets, finetune_step,
    learn_fusion_weights, margin_components, maxsim_margin_loss, maxsim_score, temperature_softmax,
    train_epoch, EmbeddedTriplet, EpochResult, FusionWeights, MarginComponents, TripletDataset,
    TripletExample,
};
pub use neural_rerank::{rerank_async, AsyncReranker, CohereRerank, JinaRerank};
pub use reranking::{
    BM25Reranker, CrossEncoder, KeywordReranker, LocalCrossEncoderReranker, Reranker,
    RerankingConfig, RerankingError, RerankingExecutor,
};

#[cfg(feature = "graph-postgres")]
pub use graph_rag::PostgresGraphPersistence;
pub use graph_rag::{
    parse_neo4j_snapshot, Community as GraphCommunity, Entity as GraphEntity, FileGraphPersistence,
    GraphPersistence, GraphStore, MemoryGraphPersistence, Neo4jGraphPersistence,
    Relation as GraphRelation,
};
pub use graph_rag::{
    GlobalLevel, GraphRAG, GraphRAGConfig, GraphRAGError, GraphRAGResult, QueryMode,
};

// Re-export key types from dependency crates for convenience
pub use lc_embeddings::{
    cosine_similarity, EmbeddingError, Embeddings, MockEmbeddings, OpenAIEmbeddings,
};
pub use lc_embeddings::{ImageInput, VisionEmbeddings};
pub use lc_vector_stores::{
    ChunkDocument, ChunkedDocumentStore, ChunkedDocumentStoreTrait, ChunkedVectorStore,
    DocumentStore, InMemoryDocumentStore,
};
pub use lc_vector_stores::{
    Document, InMemoryVectorStore, SearchResult, VectorStore, VectorStoreError,
};
