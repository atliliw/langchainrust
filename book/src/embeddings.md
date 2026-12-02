# Embeddings

LangChainRust provides a unified `Embeddings` trait with multiple backends for generating text embedding vectors.

## Supported Providers

| Provider | Struct | Default Model | Dimension | Feature Gate |
|----------|--------|---------------|-----------|-------------|
| OpenAI | `OpenAIEmbeddings` | `text-embedding-ada-002` | 1536 | always |
| DeepSeek | `DeepSeekEmbeddings` | `deepseek-embedding` | 1536 | always |
| Qwen | `QwenEmbeddings` | `text-embedding-v1` | 1536 | always |
| Cohere | `CohereEmbeddings` | `embed-english-v3.0` | 1024 | always |
| FastEmbed | `FastEmbedEmbeddings` | `BGESmallENV15` | 384 | `fastembed` |
| BagOfWords | `BagOfWordsEmbeddings` | `local-bow` | configurable | always |
| Mock | `MockEmbeddings` | `mock-embeddings` | configurable | always |

## Embeddings Trait

```rust
#[async_trait]
pub trait Embeddings: Send + Sync {
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbeddingError>;
    async fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbeddingError>;
    fn dimension(&self) -> usize;
    fn model_name(&self) -> &str;
}
```

## OpenAI Embeddings

```rust
use langchainrust::{OpenAIEmbeddings, OpenAIEmbeddingsConfig};

// From environment (OPENAI_API_KEY)
let embedder = OpenAIEmbeddings::from_env_result()?;

// Explicit config
let embedder = OpenAIEmbeddings::new(
    OpenAIEmbeddingsConfig::new("sk-...")
        .with_model("text-embedding-3-small")
        .with_base_url("https://api.openai.com/v1"),
);

let vec = embedder.embed_query("What is Rust?").await?;
let vecs = embedder.embed_documents(&["doc1 text", "doc2 text"]).await?;
```

## FastEmbed (Local ONNX)

```rust
use langchainrust::FastEmbedEmbeddings;
use fastembed::EmbeddingModel;

// Default model (BGESmallENV15, 384-dim)
let embedder = FastEmbedEmbeddings::default_model()?;

// Specific model
let embedder = FastEmbedEmbeddings::with_model(EmbeddingModel::BGESmallENV15)?;
let vec = embedder.embed_query("hello world").await?;
```

## BagOfWords & Mock

```rust
use langchainrust::{BagOfWordsEmbeddings, MockEmbeddings};

// BagOfWords (no API needed, FNV-1a hash based)
let embedder = BagOfWordsEmbeddings::default_dim(); // 256-dim
let embedder = BagOfWordsEmbeddings::new(128);

// Mock (deterministic pseudo-random for testing)
let embedder = MockEmbeddings::new(1536);
```

## Cosine Similarity

```rust
use langchainrust::cosine_similarity;

let sim = cosine_similarity(&vec_a, &vec_b)?;
// Returns f64 in range [-1.0, 1.0]
```

## Local ONNX (`local-embeddings`)

Runs a BERT/ONNX model in-process; no API key, no network.

```rust
# #[cfg(feature = "local-embeddings")]
# {
use langchainrust::LocalEmbeddings;

let embedder = LocalEmbeddings::from_file("models/bge-small.onnx")?;
// or tune the session pool / batch cap / truncation:
let embedder = LocalEmbeddings::builder()
    .model_path("models/bge-small.onnx")
    .tokenizer_path("models/tokenizer.json")
    .build()?;
# }
```

The tokenizer is auto-discovered next to the model (`tokenizer.json` or
`<model>.json`). Requires rustc ≥ 1.88 (ort).

## Pure-Rust Candle (`local-candle`)

```rust
# #[cfg(feature = "local-candle")]
# {
use langchainrust::{CandleEmbeddings, CandleEmbeddingsBuilder};

let embedder = CandleEmbeddings::from_hf_hub("BAAI/bge-small-en-v1.5")?;
let embedder = CandleEmbeddings::from_dir("./models/bge-small")?;
# }
```

No ONNX runtime and no system libraries; weights are loaded from a local
directory or the HuggingFace hub. `CandleEmbeddingsBuilder` exposes quantization
and device selection.

## Model catalog (offline staging)

`ModelCatalog` describes local model files (path, dimension, tokenizer, optional
checksum) so deployments can pre-download and verify models without network
access.

The catalog API is re-exported by `lc-embeddings`: `ModelCatalog`,
`ModelEntry`, `ModelSource`, `ModelSpec`, `ModelLayout`, `ModelFetcher`,
`LocalOnlyFetcher`, `PrefetchReport`, `file_checksum`, and `CATALOG_PATH_ENV`.

Use `CATALOG_PATH_ENV` to point the process at a catalog file; `LocalOnlyFetcher`
fails instead of downloading when a file is missing. `file_checksum` verifies
staged artifacts.

## Token-level embeddings

Late-interaction models (ColBERT) need one vector per token, not per document:

```rust
use langchainrust::embeddings::{TokenEmbedding, TokenLevelEmbeddings};

let tokens: Vec<TokenEmbedding> = embedder.embed_tokens("hello world").await?;
```

Each `TokenEmbedding` carries a byte span into the original text plus its
L2-normalized vector. This is the input to `lc_rag::ColBERT` reranking and
late chunking.

## Vision embeddings

```rust
use langchainrust::embeddings::{ImageInput, VisionEmbeddings};

let vec = embedder.embed_image(&ImageInput::from_url("https://...")).await?;
let vecs = embedder.embed_images(&images).await?;
```

Cohere and Qwen provide native multimodal embedding backends; the mock backend
is available for tests.

## Caching and rate limiting

```rust
# #[cfg(feature = "local-embeddings")]
# {
use langchainrust::CachingEmbeddings;

let cached = CachingEmbeddings::new(inner, 10_000);   // LRU capacity
# }
```

```rust
use langchainrust::embeddings::TokenBucket;

let bucket = TokenBucket::new(100, 50.0);   // capacity 100, refill 50/sec
bucket.acquire(1).await?;
```

Providers also ship retry helpers (`retry.rs`) that retry on 429/5xx with
backoff. Embedding batch alignment is strict: a mismatched vector count returns
`EmptyVectorInBatch` / `BatchMismatch`, never a silently shifted batch.

## OpenAI-compatible endpoints

DeepSeek and Qwen embeddings share one OpenAI-compatible transport
(`lc_embeddings::openai_compat::OpenAICompatEmbeddings`). Their configs expose
`base_url`, so they can point at any `/v1/embeddings` endpoint (vLLM, LM Studio,
an internal gateway):

```rust
use langchainrust::{DeepSeekEmbeddings, DeepSeekEmbeddingsConfig};

let embedder = DeepSeekEmbeddings::new(DeepSeekEmbeddingsConfig {
    api_key: "local-key".into(),
    base_url: "http://localhost:8000/v1".into(),
    model: "bge-m3".into(),
})?;
```

The same generic type is what the DeepSeek/Qwen aliases instantiate; implement
`CompatConfigAccess + CompatSpec` if you need a new vendor preset.

## Choosing an embedder

| Constraint | Backend |
|---|---|
| Highest quality, network OK | OpenAI `text-embedding-3-large` / Cohere v3 |
| Offline, CPU-only, no native deps | `CandleEmbeddings` |
| Offline, maximum throughput | `LocalEmbeddings` (ONNX, session pool) |
| Deterministic tests | `MockEmbeddings` / `BagOfWordsEmbeddings` |
| Images + text in one space | Cohere / Qwen vision embeddings |
| Token-level (ColBERT) | `LocalTokenLevelEmbeddings` |
