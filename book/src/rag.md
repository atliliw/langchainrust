# RAG & Retrieval

LangChainRust provides a full Retrieval-Augmented Generation stack: document loaders, splitters, BM25, hybrid search (RRF / weighted fusion), HyDE, multi-query, lexical *and hosted neural* reranking, MMR diversity selection, small-to-big retrieval (sentence-window / parent-document), token-level late chunking, and GraphRAG.

## Feature Overview

| Feature | Type | Description |
|---------|------|-------------|
| `RAGPipeline` | Pipeline | End-to-end chunk + embed + store + retrieve + generate |
| `BM25Retriever` | Sparse | Classic BM25 keyword search with English + Chinese tokenization |
| `ChunkedBM25Retriever` | Sparse | BM25 with parent-child auto-merging (LlamaIndex-style) |
| `UnifiedHybridIndex` | Hybrid | Dual-index with auto-splitting and detailed scores |
| `reciprocal_rank_fusion` | Fusion | Combine BM25 + vector results via Reciprocal Rank Fusion |
| `HyDERetriever` | Expansion | Generate hypothetical document, then retrieve with it |
| `MultiQueryRetriever` | Expansion | Generate multiple query variants, merge results |
| `RerankingExecutor` | Reranking | Post-retrieval scoring with `KeywordReranker` or `BM25Reranker` |
| `AsyncReranker` / `CohereRerank` / `JinaRerank` | Neural rerank | Hosted cross-encoder reranking behind one async trait; `rerank_async` helper |
| `mmr` / `retrieve_mmr` | Diversity | Maximal Marginal Relevance: trade relevance against result redundancy |
| `FusionMode::Weighted` | Fusion | Linear `w_bm25·bm25 + w_vec·vector` alternative to RRF |
| `SentenceWindowRetriever` | Small-to-big | Retrieve against single sentences, return a ±N-sentence window |
| `ParentDocumentRetriever` | Small-to-big | Small leaf chunks for recall; any hit returns the whole parent document |
| `late_chunk` / `add_late_chunked_document` | Late chunking | One token-level embedding pass, mean-pool per chunk, inject both legs |
| `GraphRAG` | Graph | Entity/relation extraction, community detection, multi-mode query |
| `SemanticSplitter` | Splitter | Embedding-based semantic chunking |
| `RecursiveCharacterSplitter` | Splitter | Character-level recursive splitting |

## RAGPipeline

```rust
use langchainrust::{
    RAGPipelineBuilder, OpenAIChat, OpenAIConfig,
    OpenAIEmbeddings, OpenAIEmbeddingsConfig, InMemoryVectorStore,
};

let rag = RAGPipelineBuilder::new()
    .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
    .embeddings(OpenAIEmbeddings::new(OpenAIEmbeddingsConfig::new("sk-...")))
    .vector_store(InMemoryVectorStore::new())
    .retrieve_k(5)
    .system("Answer based on the provided context.")
    .build()?;

// Or inject any `RetrieverTrait` implementation directly (BM25, hybrid, ...):
// let rag = RAGPipelineBuilder::new()
//     .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
//     .retriever(BM25Retriever::new())
//     .build()?;

rag.index_documents(docs).await?;
let answer = rag.query("What is Rust?").await?;
let result = rag.query_with_sources("What is Rust?").await?;
// result.answer, result.sources
```

## Hybrid Retrieval with Reranking

```rust
use langchainrust::{
    BM25Retriever, RerankingExecutor, KeywordReranker,
    reciprocal_rank_fusion,
};

// BM25 sparse retrieval
let bm25 = BM25Retriever::new();
bm25.add_documents_sync(docs.clone());

// Vector retrieval (via SimilarityRetriever)
let vector_results: Vec<Document> = retriever.retrieve("query", 10).await?;

// Fuse with Reciprocal Rank Fusion
let fused = reciprocal_rank_fusion(bm25_results, vector_results, 60);

// Rerank
let executor = RerankingExecutor::new(Box::new(KeywordReranker::new()))
    .with_top_n(5)
    .with_min_score(0.1);
let reranked = executor.rerank_documents("query", fused_docs)?;
```

## Neural Cross-Encoder Reranking

Lexical rerankers are cheap and offline; when recall quality matters more, a hosted
cross-encoder scores each candidate against the query jointly. Both providers sit
behind one async trait, so swapping providers does not touch call-site code.

```rust
use langchainrust::{CohereRerank, JinaRerank, AsyncReranker, rerank_async};

// Empty key falls back to COHERE_API_KEY; defaults to rerank-multilingual-v3.0.
// JinaRerank::new("") reads JINA_API_KEY (jina-reranker-v2-base-multilingual).
let cohere = CohereRerank::new("")
    .with_model("rerank-v3.5");             // optional
    // .with_base_url("https://api.cohere.com") (also how tests point at a mock)

// Overshoot on recall, then let the cross-encoder pick the final top_n.
let pool = retriever.retrieve_with_scores("query", 20).await?;
let top: Vec<SearchResult> = rerank_async(&cohere, "query", pool, 5).await?;
```

Contract details worth knowing: the helper maps the API's `results[].index` back to
your input positions (provider order is not guaranteed), a malformed response is an
error rather than silently unsorted input, and both clients bypass ambient proxy
settings (`.no_proxy()`) because rerank endpoints are usually called server-to-server.

## MMR Diversity & Weighted Fusion

RRF sorts purely by rank, so one narrow topic can fill the whole top-k. MMR greedily
picks each next item for *relevance minus similarity to what is already selected*,
with a λ dial: `λ=1` is plain relevance, `λ=0` maximizes diversity (0.5–0.7 is the
usual range).

```rust
use langchainrust::{UnifiedHybridIndex, HybridIndexConfig, FusionMode, mmr};

// Weighted linear fusion instead of the default RRF.
let config = HybridIndexConfig::new()
    .with_fusion(FusionMode::Weighted { bm25_weight: 0.3, vector_weight: 0.7 });
let index = UnifiedHybridIndex::with_config(embeddings, store, 1536, config);

// MMR as a retriever method: pool 20 fused candidates, re-embed just those once,
// return a diversified 5.
let picks = index.retrieve_mmr("query", 20, 5, 0.6).await?;

// Or use the pure algorithm over your own (id, relevance, embedding) triples.
let ids: Vec<String> = mmr(&candidates, 0.6, 5);
```

Fusion scores are min-max normalized inside the candidate pool before MMR, so the λ
trade-off means the same thing under RRF and weighted fusion.

## Small-to-Big Retrieval

Embedding one sentence gives a precise hit; answering usually needs the surrounding
context. Two retrievers implement the small-to-big pattern.

```rust
use langchainrust::{SentenceWindowRetriever, ParentDocumentRetriever,
                    InMemoryChunkedDocumentStore};
use std::sync::Arc;

// Sentence window: index single sentences, return ±N sentences around each hit.
let sw = SentenceWindowRetriever::from_documents(docs)
    .with_window(2)      // two sentences on each side (default)
    .with_top_k(3);
let windows = sw.retrieve("query", 3).await?;   // one deduplicated window per source

// Parent document: tiny leaf chunks for recall, the ENTIRE parent doc for the LLM.
let store = Arc::new(InMemoryChunkedDocumentStore::new());
store.add_parent_with_chunks(parent_doc, vec!["leaf 1".into(), "leaf 2".into()]).await?;
let pdr = ParentDocumentRetriever::new(store);
let parents = pdr.retrieve("query", 4).await?;
```

Unlike `ChunkedBM25Retriever`'s hit-ratio-gated auto-merging, `ParentDocumentRetriever`
*always* returns the parent — leaves exist only for matching.

## Late Chunking

Normal chunking embeds each chunk in isolation, so cross-chunk references lose their
antecedent. Late chunking runs one **token-level** embedding pass over the full
document, then mean-pools token vectors inside each chunk window — every chunk vector
carries document-wide context.

```rust
use langchainrust::{late_chunk, LateChunkConfig, UnifiedHybridIndex};

let config = LateChunkConfig::new().with_chunk_size(256).with_chunk_overlap(32);
let chunks = late_chunk(&token_embedder, &document.content, &config).await?;

// Inject one document into BOTH legs at once: pooled vectors into the vector
// index, chunk texts into the BM25/parent store. Deterministic ids make
// re-registering the same parent idempotent.
index.add_late_chunked_document(document, &chunks).await?;
```

## GraphRAG

```rust
use langchainrust::{GraphRAG, GraphRAGConfig, QueryMode as GraphQueryMode};

let graph_rag = GraphRAG::new(llm).with_config(
    GraphRAGConfig::new()
        .with_max_entities_per_doc(10)
        .with_max_relations_per_doc(10),
);

graph_rag.add_documents(&docs).await?;
graph_rag.build_communities().await?;

let result = graph_rag.query("How does X relate to Y?", GraphQueryMode::Local).await?;
// result.answer, result.sources, result.mode
```

## RAPTOR: Recursive Summary Tree

Short chunks retrieve badly when the answer needs the surrounding topic. RAPTOR
keeps the leaves and adds summarized parents on top of them, so retrieval can
match either the specific chunk or the theme above it.

```rust
use langchainrust::{
    Document, RaptorConfig, RaptorIndex, RaptorRetriever, RaptorSearchMode,
};
use std::sync::Arc;

let index = Arc::new(
    RaptorIndex::build(
        &documents,
        summarizer,                       // Arc<dyn RaptorSummarizer>
        RaptorConfig::new(4, 3),          // cluster_size, levels
    )
    .await?,
);

// Score leaves and summaries together.
let collapsed = RaptorRetriever::new(index.clone());
let hits = collapsed.search_with_scores("rust ownership memory", 5);

// Descend the best summaries and return matched leaves + their ancestors.
let traversal = RaptorRetriever::new(index)
    .with_mode(RaptorSearchMode::TreeTraversal { beam: 2 });
let hits = traversal.search_with_scores("rust ownership memory", 3);
```

- Building is offline: nodes are clustered by token-set Jaccard similarity (at
  most `cluster_size` per cluster) and scored with the crate's BM25; no
  embedding model is required.
- `RaptorSummarizer` is the only model dependency: implement `summarize` with
  any chat model. Summary failures propagate instead of producing a partial tree.
- Results carry `raptor_level`, `raptor_summary`, and `raptor_node_id` metadata,
  so callers can tell a generated summary from an original chunk.
- `RaptorIndex` is immutable after build; `add_documents` returns
  `RetrieverError::OperationNotSupported` — rebuild the index instead.

## Contextual Retrieval

Chunks lose their context when split out of a document: "It grew 3% year over
year." does not say *what* grew. `ContextualEnhancer` asks a small model for one
or two situating sentences per chunk at index time and indexes
`context + original content`.

```rust
use langchainrust::{ContextualEnhancer, Document};

let enhancer = ContextualEnhancer::new(small_llm)     // any BaseChatModel
    .with_max_concurrency(4);
let enhanced = enhancer.enhance_documents(&chunks).await;
// enhanced[i].content = "<context>\n<original>"
// enhanced[i].metadata["contextual_context"] = "<context>"
```

Properties:

- **fail-open**: a failed generation logs a warning and keeps the original
  content, so indexing never blocks on the enhancement;
- **idempotent**: chunks that already carry `contextual_context` are passed
  through, so re-running over an indexed corpus is a no-op;
- bounded concurrency caps index-time cost;
- the original content is preserved under the context prefix, and the context
  stays auditable in metadata.

## Chunking & Splitters

Every splitter implements `TextSplitter::split_text(&self, text) -> Vec<String>`.

| Splitter | Best for |
|---|---|
| `RecursiveCharacterSplitter::new(size, overlap)` | General prose; tries paragraph → sentence → character |
| `TokenSplitter::new(tokens, overlap)` | Word-count budget; deterministic, no tokenizer dependency |
| `MarkdownHeaderSplitter::new().with_max_level(n)` | Split on heading levels, keeping sections together |
| `CodeSplitter::new(size, overlap).with_language("rust")` | Split on language syntax boundaries |
| `SemanticSplitter::new(embeddings, threshold, max_chunk)` | Embedding-based breakpoints (async) |

```rust
use langchainrust::retrieval::{RecursiveCharacterSplitter, TextSplitter};

let splitter = RecursiveCharacterSplitter::new(1_000, 200);
let chunks: Vec<String> = splitter.split_text(&document.content);
```

```rust
use langchainrust::retrieval::{MarkdownHeaderSplitter, CodeSplitter, TokenSplitter};

let markdown = MarkdownHeaderSplitter::new().with_max_level(3);
let code = CodeSplitter::new(800, 100).with_language("rust");
let words = TokenSplitter::new(512, 64);
```

Semantic splitting:

```rust
use langchainrust::retrieval::SemanticSplitter;

let splitter = SemanticSplitter::new(embeddings, 0.75, 1_024);
let chunks = splitter.split_text(text).await?;
let documents = splitter.split_document(&document).await?;   // keeps metadata + chunk index
```

Rules of thumb:

- `TokenSplitter` approximates a token by a whitespace-delimited word — it is
  **not** a BPE tokenizer. CJK text without whitespace counts as one token per
  contiguous run; use a character splitter for those corpora.
- `chunk_overlap` is clamped to `[0, chunk_size-1]` so the splitter always
  advances.
- `SemanticSplitter` costs one embedding pass per segment; pair it with the
  embedding cache when re-ingesting.

## Document Loaders

| Loader | Format |
|--------|--------|
| `TextLoader` | Plain text |
| `CSVLoader` | CSV |
| `MarkdownLoader` | Markdown |
| `HTMLLoader` | HTML |
| `JSONLoader` | JSON |
| `PDFLoader` | PDF |
| `DocxLoader` | Word DOCX |
| `WebScraperLoader` | Web pages |
| `SitemapLoader` | Sitemap XML |
| `XlsxLoader` | Excel workbooks (one document per non-empty row) |
| `PptxLoader` | PowerPoint decks (one document per slide) |
| `EpubLoader` | EPUB books (spine order, one document per chapter) |
| `EmailLoader::eml` / `::mbox` | EML messages and mbox archives |
| `SqlDumpLoader` | SQL dumps (comments stripped, one document per statement) |
| `GitRepoLoader` | Checked-out repositories (text/source files) |

All loaders implement `DocumentLoader` with `async fn load() -> Result<Vec<Document>, LoaderError>`
and the default `load_stream()` / `lazy_load()` replay path.

### Object stores and SaaS connectors

| Connector | Input |
|---|---|
| `S3ObjectLoader` | Public or presigned S3 object URL (SigV4 signing is not built in — presign instead) |
| `GcsObjectLoader` | GCS bucket + object, optional bearer token |
| `NotionLoader` | Notion page blocks (integration token) |
| `ConfluenceLoader` | Confluence storage content (Bearer/Basic auth header) |

Connectors go through the shared SSRF guard (private ranges rejected, IPs pinned,
redirects capped, bodies size-capped). `parse_notion_blocks` and
`parse_confluence_content` are pure JSON→text parsers and can be tested offline.

## GraphRAG Persistence (B4)

`GraphPersistence` snapshots entities, relations, communities, and summaries.
Backends: `FileGraphPersistence` (atomic JSON), `MemoryGraphPersistence`,
`Neo4jGraphPersistence` (one `LCGraphSnapshot` node over the HTTP transactional
endpoint), and `PostgresGraphPersistence` (feature `graph-postgres`, one row).

```rust
let backend = langchainrust::FileGraphSnapshot::new("graph.json");
graph.persist(&backend).await?;   // or graph.save_graph("graph.json")
graph.restore(&backend).await?;   // adjacency rebuilt on load
```

Incremental ingestion dedupes entities by name; `GraphRAGConfig::with_gleaning_rounds(n)`
adds `n` extra extraction rounds that ask the model for missed entities/relations
(merged without duplicates; 0 disables).

## Alternative Indexes (B5)

| Index | Retrieval behaviour |
|---|---|
| `SummaryIndex` | Extractive summary per document (title + first N words); matches summaries, returns source docs |
| `KeywordTableIndex` | Inverted keyword table; ranks documents by matching keyword count |
| `HierarchicalNodeIndex` | Paragraph leaves under document parents; returns matched leaves plus parent docs |

Each ships a `RetrieverTrait` implementation (`SummaryRetriever`,
`KeywordTableRetriever`, `HierarchicalNodeRetriever`). All are lexical/BM25 and
immutable after build.

## Chunk Preprocessing (B6)

```rust
let headers = ContextualHeaderTransformer::new(
    ContextualHeaderConfig::default().with_template("{title} | {section}"),
);
let chunk = headers.transform(&chunk); // deterministic prefix + metadata marker

let chunker = PropositionChunker::new(llm, 12);
let propositions = chunker.chunk(&document).await?; // one doc per proposition
```

`ContextualHeaderTransformer` needs no model; `PropositionChunker` accepts JSON
(`{"propositions":[...]}`) or `<<<PROP>>>` delimiters and keeps the parent id in
metadata.

## Recursive & Ensemble Retrievers (B7)

```rust
let recursive = RecursiveRetriever::new(root, resolver, 2); // depth-bounded expansion
let ensemble = EnsembleRetriever::new(vec![(bm25, 1.0), (vector, 1.0)]);
```

`RecursiveRetriever` expands each hit through a `DocumentResolver` (summary →
source, parent → children) and halves the score per hop. `EnsembleRetriever`
fuses rankings with weighted reciprocal-rank fusion; it is read-only, like the
index retrievers. `LlmCompressor` already provides extractive/abstractive
contextual compression.

## Context Compression (RAG-03)

Compression shrinks the context handed to the generator without changing which
documents were recalled, so it composes with every retriever.

```rust
use std::sync::Arc;
use langchainrust::retrieval::{CompressionRetriever, CompressionMode, LlmCompressor};

let compressor = LlmCompressor::new(llm)
    .with_mode(CompressionMode::Extractive);   // or Abstractive

let retriever: Arc<dyn RetrieverTrait> = Arc::new(
    CompressionRetriever::new(Arc::new(inner), Arc::new(compressor)),
);
```

- **Extractive** keeps relevant sentences verbatim; best when citations must
  quote the source.
- **Abstractive** rewrites/summarizes; cheaper context, less verbatim fidelity.
- `NoopCompressor` / `CompressionRetriever::with_noop` are deterministic
  pass-throughs for tests.
- An empty model response keeps the original document instead of erasing it.

## Self-Query Retrieval

Let the model split a natural-language query into `{ query, filter }`, then run
a metadata-filtered vector search.

```rust
use std::sync::Arc;
use langchainrust::retrieval::SelfQueryRetriever;

let retriever = SelfQueryRetriever::new(
    llm,
    vector_store,
    embeddings,
    vec!["year".into(), "department".into()],  // allowed filter attributes
);
```

- An empty whitelist **disables filtering** (LLM filters are ignored with a
  warning).
- With a non-empty whitelist, a filter on an unknown field returns
  `RetrieverError::InvalidFilter` — it never silently drops the filter and
  returns data that should have been excluded.
- The split uses structured tool arguments, falling back to text parsing when
  the model cannot bind tools.

## Parent-Document Retrieval

Index small chunks, return the enclosing parent document. Good when chunks are
precise for matching but too narrow for generation.

```rust
use std::sync::Arc;
use langchainrust::retrieval::ParentDocumentRetriever;

let retriever = ParentDocumentRetriever::new(store);       // default config
let retriever = ParentDocumentRetriever::with_config(store, config);
```

A leaf hit returns its parent; scores come from the leaf match.

## Context Editing

Post-process retrieved documents deterministically: deduplicate near-identical
hits, remove redundant repeated passages, and fit a character budget.

```rust
use langchainrust::retrieval::{ContextEditor, ContextEditorConfig};

let editor = ContextEditor::with_config(
    ContextEditorConfig::new()
        .with_dedup(true)
        .with_dedup_threshold(0.9)
        .with_trim_redundant(true)
        .with_max_chars(Some(12_000))
        .with_max_documents(Some(8)),
);

let kept = editor.edit(&documents);   // Vec<EditedDoc>, with DropReason
```

`EditedDoc` records why a document was dropped (`DropReason`), so context
reduction is auditable rather than silent.

Free functions are available when you only need one step:
`dedup_hits`, `trim_redundant`, `fit_to_budget`.

## Context Injection

Prepend the parent title/section to each chunk so the generator sees local
context that the chunk itself does not repeat.

```rust
use langchainrust::retrieval::{ContextInjectionConfig, ContextInjector};

let injector = ContextInjector::with_config(
    ContextInjectionConfig::new()
        .with_window(2)
        .with_max_ctx_chars(400),
);

let enriched = injector.inject(&chunks);
let enriched = injector.inject_with_title("Chapter 3 — Billing", &chunks);
```

Injected documents are marked so `ContextInjector::is_injected` can avoid
double-prefixing on a re-run.

## Iterative & Agentic Retrieval

`IterativeRetriever` re-queries until a hit clears a confidence threshold or the
round cap is reached:

```rust
use std::sync::Arc;
use langchainrust::retrieval::IterativeRetriever;

let retriever = IterativeRetriever::new(Arc::new(inner))
    .with_max_rounds(3)
    .with_top_k(4)
    .with_min_score(0.5);
```

`AgenticRetriever` delegates query refinement to an `AgenticPlanner` and stops
explicitly (`Sufficient` / `NoHits` / `MaxRoundsReached`):

```rust
use langchainrust::retrieval::agentic_retrieval::AgenticRetriever;

let retriever = AgenticRetriever::new(Arc::new(inner), planner)
    .with_max_rounds(3)
    .with_top_k(4);
```

Both report how many rounds ran and which termination reason fired, so cost and
behavior are observable.

## Unified Hybrid Index

One index over BM25 + vector retrieval, with a single ingestion path:

```rust
use std::sync::Arc;
use langchainrust::retrieval::{FusionMode, HybridIndexConfig, UnifiedHybridIndex};

let index = UnifiedHybridIndex::with_config(
    embeddings,
    vector_store,
    1536,                         // retained for API compatibility
    HybridIndexConfig::new()
        .with_chunk_size(512)
        .with_top_k(20, 20)       // bm25_k, vector_k
        .with_fusion(FusionMode::Rrf),
);
```

`FusionMode::Rrf` ranks by reciprocal rank (default); `FusionMode::Weighted {
bm25_weight, vector_weight }` min-max normalizes both score sets before a
weighted sum. Use RRF when score scales are incomparable, weighted when you have
calibrated both signals.

## Answer Confidence

Generate with token logprobs and flag low-confidence spans — no second scoring
call.

```toml
[dependencies]
langchainrust = { version = "0.33", features = ["hallucination-spans"] }
```

```rust
let result = pipeline.query_with_confidence("What changed in 0.33?").await?;
if let Some(confidence) = &result.confidence {
    println!("mean_prob={}", confidence.mean_prob);
    println!("perplexity={}", confidence.perplexity);
    for span in &confidence.spans {
        println!("low confidence: {:?}", span);
    }
}
```

- Configure a logprob-capable model with `RAGPipelineBuilder::logprob_llm`.
  Without one the regular model generates the answer and `confidence` is
  `None`. Enabling the feature alone does not configure a model.
- Confidence comes from the answer's own logprobs; it is a signal, **not a fact
  check**. A model can be confidently wrong.
- If a configured logprob model returns no token logprobs, the pipeline
  surfaces confidence assessment failure as `RetrieverError::LlmError`.
  Do not interpret a missing verdict as a low-confidence verdict.
- `HallucinationSpanEvaluator` merges consecutive low-probability tokens into
  spans.

## Late chunking and replacement

`late_index_in_report` returns chunk ids and a `StaleCleanup` status.
Enumerable stores discover old chunks by their `lc.late_chunk_parent` metadata;
unmarked legacy chunks are left in place and reported as `unverified`. For a
backend that cannot enumerate, use `late_index_in_replacing` with the previous
`chunk_ids` to clean up a shorter replacement. `late_index_in` returns only ids,
so use the report form when cleanup status matters.

Replacement is not a transaction: a write or a later deletion can fail after
partial changes. Same-instance, same-parent calls are serialized in-process;
separate store instances and processes need caller coordination. Explicit stale
ids are trusted, so pass only ids belonging to the parent. ID ownership checks
are best effort where a backend cannot fetch documents by id. See the
[0.33.0 upgrade guide](./migration/v0.32-to-v0.33.md#retrieval-and-vector-stores)
for remaining edge cases.

## Choosing a retrieval stack

| Problem | Layer |
|---|---|
| Recall too low on short chunks | Contextual Retrieval, Parent-Document |
| Context too long / noisy | Context Editing, Compression |
| Query needs metadata filters | Self-Query |
| One query is not enough | Multi-Query, Iterative, Agentic |
| Precision still poor | Hybrid + Rerank (RRF/weighted, Cohere/Jina/ColBERT) |
| Multi-hop / corpus-level questions | GraphRAG, RAPTOR |
| Need to know when to trust the answer | Answer Confidence |

