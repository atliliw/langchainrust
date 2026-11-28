# lc-vector-stores integration matrix

What is actually exercised today, per backend. "Real e2e" means the test talks
to the real backend (an external server, a loopback HTTP stub, or a real local
file/connection); "type-only" means only type conversion / pure request-building
code is covered.

The external-backend tests live in `tests/backends_integration.rs`. They are
always **compiled** (`cargo check --all-targets`) and marked `#[ignore]`, and
each one also no-ops when its environment variable is unset, so
`cargo test -- --ignored` is safe on a machine with only some services running.

| Backend | Cargo feature | Coverage today | `tests/backends_integration.rs` | Env var |
|---------|---------------|----------------|---------------------------------|---------|
| InMemory (`InMemoryVectorStore`) | default | **Real e2e unit tests**: add/search/dimension checks, metadata filters, min-score, upsert, namespaces, `scan_after`, staged batch | not needed (in-process) | — |
| File (`FileVectorStore`) | default | **Real e2e unit tests** with `tempfile`: persistence across instances, delete/clear persistence, filters, namespaces, `scan_after` | not needed (local temp file) | — |
| SQLite (`SQLiteDocumentStore`) | `sqlite-storage` | **Real local e2e** is not yet written; RAG-02 namespace/scan/batch code compiles and runs against a local DB when used | not needed (local file) | — |
| Qdrant (`QdrantVectorStore`) | `qdrant-integration` | Unit tests for payload-filter translation + one ignored native-hybrid e2e; namespace CRUD only via this matrix test | `qdrant_end_to_end` (ignored) | `QDRANT_URL` |
| Chroma (`ChromaDBVectorStore`) | always compiled | Real **loopback HTTP** tests for `clear` paging and filter translation; one ignored live clear test | `chroma_end_to_end` (ignored) | `CHROMA_URL` |
| PGVector (`PGVectorStore`) | `pgvector-storage` | Pure SQL-builder unit tests + three ignored roundtrip/filter/min-score tests; namespace, batch and scan only via this matrix test | `pgvector_end_to_end` (ignored) | `PGVECTOR_TEST_URL` |
| Redis (`RedisDocumentStore`) | `redis-storage` | **Type-only** (no tests in-crate) | `redis_end_to_end` (ignored) | `REDIS_URL` |
| MongoDB (`MongoChunkedDocumentStore`) | `mongodb-persistence` | **Type-only** conversion tests | `mongodb_end_to_end` (ignored) | `MONGODB_URI` |
| LanceDB (`LanceDBVectorStore`) | always compiled | HTTP client unit tests only (no live server test) | — | — |
| Pinecone (`PineconeStore`) | always compiled | HTTP client unit tests only (no live server test) | — | — |
| Neo4j (`Neo4jVectorStore`) | always compiled | HTTP client unit tests only (no live server test) | — | — |

## RAG-02 capability notes

- **Namespaces**
  - Native: InMemory, File, PGVector (row-id key prefix), Qdrant (reserved
    `namespace` payload field), Chroma (reserved `__lc_namespace` metadata
    field), SQLite (row-id key prefix via `NamespacedDocumentStore`), Redis
    (`{prefix}:ns:{namespace}:…` keys), MongoDB (`_id` key prefix).
  - Unsupported (returns `UnsupportedFilter` rather than searching across
    tenants): LanceDB, Pinecone, Neo4j, and any third-party `VectorStore`
    implementation that does not override the namespace methods.
  - The empty namespace (`""`) is the legacy/default partition. Chroma only
    includes documents written after namespace support in that partition,
    because older rows have no `__lc_namespace` metadata field.
- **Cursor pagination** (`scan_after`): native for InMemory, File, PGVector,
  and SQLite/Redis/MongoDB via `NamespacedDocumentStore`; the `VectorStore`
  default pages over `get_all_documents` when a backend implements it, and
  returns `UnsupportedFilter` otherwise.
- **Batch/transaction handles**: `VectorStoreBatch` is native (one SQL
  transaction) for PGVector and staged for other vector stores;
  `DocumentStoreBatch` is native (one SQLite transaction) for
  `SQLiteDocumentStore`. SQLite has no embedding column, so its batch is
  document-only — it is deliberately not a `VectorStoreBatch`.
