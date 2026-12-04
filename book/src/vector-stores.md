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

## Pinecone

```rust
use langchainrust::PineconeStore;

let store = PineconeStore::new("api-key", "https://index-xxxx.svc.pinecone.io")
    .with_namespace("tenant-a");
```

`with_namespace` scopes upsert, query, fetch, delete, and stats to one Pinecone
namespace. `get_document` and `get_embedding` fetch by id; `count` uses
`describe_index_stats`. `clear` is unsupported. The fetch HTTP protocol is
covered by loopback tests; validate connectivity and API compatibility against
your own Pinecone index before deployment.

## LanceDB

```rust
use langchainrust::{LanceDBConfig, LanceDBVectorStore};

let store = LanceDBVectorStore::new(
    LanceDBConfig::new("http://localhost:1337", "documents"),
);
```

`LanceDBConfig` also accepts `with_api_key` / `with_region` for LanceDB Cloud,
and `from_env_result()` reads `LANCEDB_URI` / `LANCEDB_TABLE_NAME`.

## Neo4j

```rust
use langchainrust::{Neo4jConfig, Neo4jVectorStore};

let store = Neo4jVectorStore::new(
    Neo4jConfig::new("bolt://localhost:7687", "neo4j", "password", "doc_index"),
);
```

Combines vector search with graph relationships; node label, properties, and
index name are configurable.

## Milvus

```rust
use langchainrust::{MilvusConfig, MilvusVectorStore};

let store = MilvusVectorStore::new(
    MilvusConfig::new("http://localhost:19530", "lc_docs", 1536),
)?;
```

Uses the Milvus v2 REST API and lazily creates the collection. Distance is
returned as the score with per-metric semantics documented on the store
(COSINE: higher is better; L2: lower is better).

## Redis

```rust
use langchainrust::{RedisDocumentStore, RedisStoreConfig};

let store = RedisDocumentStore::new(RedisStoreConfig::new("redis://127.0.0.1:6379"))
    .await?;
```

## SQLite

```rust
use langchainrust::{SQLiteDocumentStore, SQLiteStoreConfig};

let store = SQLiteDocumentStore::new(SQLiteStoreConfig::new("./vectors.db"))?;
```

Bundled SQLite, no external service; good for local agents and tests.

## MongoDB

```rust
# #[cfg(feature = "mongodb-persistence")]
# async fn mongo() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::{MongoChunkedDocumentStore, MongoStoreConfig};

let store = MongoChunkedDocumentStore::new(
    MongoStoreConfig::new("mongodb://localhost:27017", "app"),
).await?;
store.create_indexes().await?;
# Ok(()) }
```

## PGVector

```rust
# #[cfg(feature = "pgvector-storage")]
# async fn pg() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::{PGVectorConfig, PGVectorStore};

let store = PGVectorStore::connect(
    "postgres://postgres:postgres@localhost:5432/vectors",
    "documents",
    1536,
).await?;
# Ok(()) }
```

`PGVectorConfig::new(database_url, table, dimension)` is the config form.
Metadata filters bind as SQL parameters (text vs `float8`, guarded by
`jsonb_typeof`), never as string interpolation.

## Namespaces, upserts, pagination

Every backend that supports them exposes the same trait methods; unsupported
backends return `UnsupportedFilter` instead of silently crossing tenants.

```rust
use langchainrust::vector_stores::{VectorStore, VectorStoreBatch};

// Idempotent re-ingestion: documents with an id are replaced, not duplicated.
store.upsert_documents(docs, embeddings).await?;
store.upsert_document(doc, embedding).await?;

// Tenant isolation.
store.add_documents_in_namespace(docs, embeddings, "tenant-a").await?;
store.upsert_documents_in_namespace(docs, embeddings, "tenant-a").await?;
let hits = store.search_in_namespace(&query_vec, 5, "tenant-a").await?;
store.delete_in_namespace("doc-1", "tenant-a").await?;

// Deterministic pagination: `scan_after` returns (documents, next_cursor).
let (page, cursor) = store.scan_after(None, 100).await?;
let (next, cursor) = store.scan_after(cursor.as_deref(), 100).await?;

// Multi-step writes (commit all or roll back).
let mut batch = store.begin_batch().await?;
batch.add(vec![doc], vec![embedding]).await?;
batch.delete("old-id").await?;
batch.commit().await?;
```

Backends that implement strict namespace isolation today: in-memory, file,
PGVector, Qdrant, Chroma. Others either support namespaces natively (Pinecone,
Elasticsearch, Weaviate) or return `UnsupportedFilter`.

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
