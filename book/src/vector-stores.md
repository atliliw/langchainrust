# Vector Stores

LangChainRust provides a unified `VectorStore` trait with 14 backends for storing and retrieving document embeddings.

## Supported Backends

| Store | Struct | Feature Gate | Auth |
|-------|--------|-------------|------|
| InMemory | `InMemoryVectorStore` | always | None |
| File | `FileVectorStore` | always | None |
| ChromaDB | `ChromaDBVectorStore` | always | `http://localhost:8000` |
| Pinecone | `PineconeStore` | always | API key + host (+ optional `.with_namespace("tenant")`) |
| LanceDB | `LanceDBVectorStore` | always | Optional API key |
| Neo4j | `Neo4jVectorStore` | always | bolt:// + password |
| Milvus | `MilvusVectorStore` | always | `http://host:19530` (+ optional token) |
| Qdrant | `QdrantVectorStore` | `qdrant-integration` | `http://localhost:6334` |
| PGVector | `pgvector` (helpers) | `pgvector-storage` | sqlx connection |
| Redis | `RedisDocumentStore` | `redis-storage` | Redis URL |
| SQLite | `SQLiteDocumentStore` | `sqlite-storage` | File path |
| MongoDB | `MongoChunkedDocumentStore` | `mongodb-persistence` | MongoDB URI |
| Elasticsearch / OpenSearch | `ElasticsearchVectorStore` | `elasticsearch` | URL + optional API key / Basic |
| Weaviate | `WeaviateVectorStore` | `weaviate` | URL + optional API key |

## VectorStore Trait

```rust
#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn add_documents(&self, documents: Vec<Document>, embeddings: Vec<Vec<f32>>) -> Result<Vec<String>, VectorStoreError>;
    async fn similarity_search(&self, query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>, VectorStoreError>;
    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError>;
    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError>;
    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError>;
    async fn count(&self) -> usize;
    async fn clear(&self) -> Result<(), VectorStoreError>;
}
```

## InMemory & File

```rust
use langchainrust::{InMemoryVectorStore, FileVectorStore, Document};

// In-memory (no persistence)
let store = InMemoryVectorStore::new();
let ids = store.add_documents(docs, embeddings).await?;
let results = store.similarity_search(&query_vec, 5).await?;

// File-backed (JSON persistence)
let store = FileVectorStore::new(PathBuf::from("./vectors.json"), 1536)?;
```

## ChromaDB & Qdrant

```rust
use langchainrust::{ChromaDBVectorStore, ChromaDBConfig};

// ChromaDB
let store = ChromaDBVectorStore::new(ChromaDBConfig::new(
    "http://localhost:8000", "my_collection", 1536,
))?;

// Qdrant (feature: qdrant-integration)
use langchainrust::{QdrantVectorStore, QdrantConfig, QdrantDistance};
let store = QdrantVectorStore::new(QdrantConfig::new("http://localhost:6334", "my_collection")
    .with_vector_size(1536)
    .with_distance(QdrantDistance::Cosine))?;
```

## Elasticsearch / OpenSearch

```rust
use langchainrust::{ElasticsearchConfig, ElasticsearchVectorStore, VectorStore};

let store = ElasticsearchVectorStore::new(
    ElasticsearchConfig::new("http://localhost:9200", "lc-docs", 768)
        .with_api_key("..."),          // or .with_basic_auth("user", "pass")
);
store.add_documents(docs, embeddings).await?;
let hits = store.similarity_search(&query_vec, 5).await?;
```

Index mapping uses `dense_vector` (cosine). Namespaces use a reserved
`namespace` keyword field with a term filter.

**Known limits:** the search path targets Elasticsearch 8's `knn` query;
OpenSearch's k-NN uses a different shape and is not fully supported yet.
`count`/`clear` are store-wide (the whole index), not per namespace.

## Weaviate

```rust
use langchainrust::{WeaviateConfig, WeaviateVectorStore, VectorStore};

let store = WeaviateVectorStore::new(
    WeaviateConfig::new("http://localhost:8080", "LcDocs", 768)
        .with_api_key("..."),
);
store.add_documents(docs, embeddings).await?;
let hits = store.similarity_search(&query_vec, 5).await?;
```

Class names must match `^[A-Z][A-Za-z0-9_]*$`. Namespaces use a reserved
`namespace` property and a `where` filter; logical ids are stored separately
and mapped to Weaviate UUIDs.

**Known limits:** metadata is stored as a JSON string (preserved but not
server-filterable); `similarity_search_with_filter` is unsupported;
`count`/`clear` are class-wide.

## Document & Builder Pattern

```rust
use langchainrust::{Document, VectorStoreBuilder, VectorStoreType};

let doc = Document::new("Hello, world!")
    .with_metadata("source", "test")
    .with_id("doc-1");

// Builder pattern
let store = VectorStoreBuilder::in_memory().build().await?;
let store = VectorStoreBuilder::file_backed("./vectors.json", 1536).build().await?;
```

## See also

- [Full usage guide](https://github.com/atliliw/langchainrust/blob/main/docs/USAGE_EN.md)
