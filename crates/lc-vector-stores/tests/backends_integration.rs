//! Ignored end-to-end integration tests for external backends.
//!
//! These tests are **compiled** by `cargo check --all-targets` but are marked
//! `#[ignore]` so the default test run never touches an external service.
//! Each test also no-ops when its environment variable is unset, which makes
//! `cargo test -- --ignored` safe on a developer machine with only some
//! services running:
//!
//! | Backend | Feature | Environment variable |
//! |---------|---------|----------------------|
//! | Qdrant  | `qdrant-integration`   | `QDRANT_URL` (gRPC, e.g. `http://localhost:6334`) |
//! | Chroma  | always compiled        | `CHROMA_URL` (e.g. `http://localhost:8000`) |
//! | Elasticsearch / OpenSearch | `elasticsearch` | `ELASTICSEARCH_URL` (e.g. `http://localhost:9200`) |
//! | Weaviate | `weaviate`            | `WEAVIATE_URL` (e.g. `http://localhost:8080`) |
//! | PGVector| `pgvector-storage`     | `PGVECTOR_TEST_URL` (Postgres with `CREATE EXTENSION vector`) |
//! | Redis   | `redis-storage`        | `REDIS_URL` (e.g. `redis://127.0.0.1:6379`) |
//! | MongoDB | `mongodb-persistence`  | `MONGODB_URI` (e.g. `mongodb://localhost:27017`) |
//!
//! Run one explicitly:
//! ```text
//! QDRANT_URL=http://localhost:6334 cargo test -p lc-vector-stores \
//!     --features qdrant-integration --test backends_integration -- --ignored
//! ```
//!
//! See `tests/integration_matrix.md` for the coverage matrix.

/// Returns the variable, or `None` (with a log line) when unset/empty.
fn env_or_skip(var: &str) -> Option<String> {
    match std::env::var(var) {
        Ok(value) if !value.trim().is_empty() => Some(value),
        _ => {
            eprintln!("{var} is not set; skipping this integration test");
            None
        }
    }
}

// ============================================================================
// Qdrant
// ============================================================================

#[cfg(feature = "qdrant-integration")]
#[tokio::test]
#[ignore = "requires a live Qdrant server; set QDRANT_URL"]
async fn qdrant_end_to_end() {
    use lc_vector_stores::{Document, QdrantConfig, QdrantVectorStore, VectorStore};

    let Some(url) = env_or_skip("QDRANT_URL") else {
        return;
    };
    let collection = format!("lc_it_qdrant_{}", uuid::Uuid::new_v4().simple());
    let store = QdrantVectorStore::new(QdrantConfig::new(url, &collection).with_vector_size(3))
        .await
        .expect("connect to Qdrant");

    let ids = store
        .add_documents(
            vec![
                Document::new("rust doc").with_id("d1"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("add documents");
    assert_eq!(ids, vec!["d1", "d2"]);

    let results = store
        .similarity_search(&[0.9, 0.1, 0.0], 2)
        .await
        .expect("similarity search");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].document.content, "rust doc");

    let fetched = store
        .get_document("d1")
        .await
        .expect("get document")
        .expect("d1 exists");
    assert_eq!(fetched.content, "rust doc");

    // RAG-02: namespace isolation on a native backend.
    store
        .add_documents_in_namespace(
            vec![Document::new("ns doc").with_id("n1")],
            vec![vec![0.0, 0.0, 1.0]],
            "tenant-a",
        )
        .await
        .expect("add namespaced document");
    let ns = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search");
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].document.content, "ns doc");
    let default = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "")
        .await
        .expect("default-namespace search");
    assert!(default
        .iter()
        .all(|r| r.document.id.as_deref() != Some("n1")));

    store
        .delete_in_namespace("n1", "tenant-a")
        .await
        .expect("namespaced delete");
    store.clear().await.expect("drop test collection");
}

// ============================================================================
// Chroma
// ============================================================================

#[tokio::test]
#[ignore = "requires a live Chroma server; set CHROMA_URL"]
async fn chroma_end_to_end() {
    use lc_vector_stores::{ChromaDBConfig, ChromaDBVectorStore, Document, VectorStore};

    let Some(host) = env_or_skip("CHROMA_URL") else {
        return;
    };
    let collection = format!("lc_it_chroma_{}", uuid::Uuid::new_v4().simple());
    let store = ChromaDBVectorStore::new(ChromaDBConfig::new(host, &collection, 3))
        .await
        .expect("connect to Chroma");

    store
        .add_documents(
            vec![
                Document::new("rust doc").with_id("d1"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("add documents");
    assert_eq!(store.count().await, 2);

    let results = store
        .similarity_search(&[0.9, 0.1, 0.0], 2)
        .await
        .expect("similarity search");
    assert!(!results.is_empty());
    assert_eq!(results[0].document.content, "rust doc");

    // RAG-02: namespace isolation via the reserved metadata field.
    store
        .add_documents_in_namespace(
            vec![Document::new("ns doc").with_id("n1")],
            vec![vec![0.0, 0.0, 1.0]],
            "tenant-a",
        )
        .await
        .expect("add namespaced document");
    let ns = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search");
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].document.content, "ns doc");
    // The reserved namespace key must not leak into user metadata.
    assert!(!ns[0].document.metadata.contains_key("__lc_namespace"));

    store
        .delete_in_namespace("n1", "tenant-a")
        .await
        .expect("namespaced delete");
    store.clear().await.expect("drain test collection");
}

// ============================================================================
// Elasticsearch / OpenSearch
// ============================================================================

#[cfg(feature = "elasticsearch")]
#[tokio::test]
#[ignore = "requires a live Elasticsearch/OpenSearch server; set ELASTICSEARCH_URL"]
async fn elasticsearch_end_to_end() {
    use lc_vector_stores::{Document, ElasticsearchConfig, ElasticsearchVectorStore, VectorStore};

    let Some(url) = env_or_skip("ELASTICSEARCH_URL") else {
        return;
    };
    // Elasticsearch index names must be lowercase.
    let index = format!("lc_it_es_{}", uuid::Uuid::new_v4().simple());
    let mut config = ElasticsearchConfig::new(url, index, 3);
    if let Ok(api_key) = std::env::var("ELASTICSEARCH_API_KEY") {
        if !api_key.trim().is_empty() {
            config = config.with_api_key(api_key);
        }
    }
    if let (Ok(user), Ok(password)) = (
        std::env::var("ELASTICSEARCH_USER"),
        std::env::var("ELASTICSEARCH_PASSWORD"),
    ) {
        if !user.trim().is_empty() {
            config = config.with_basic_auth(user, password);
        }
    }
    let store = ElasticsearchVectorStore::new(config);

    let ids = store
        .add_documents(
            vec![
                Document::new("rust doc")
                    .with_id("d1")
                    .with_metadata("lang", "rust"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("add documents");
    assert_eq!(ids, vec!["d1", "d2"]);
    assert_eq!(store.count().await, 2);

    let results = store
        .similarity_search(&[0.9, 0.1, 0.0], 2)
        .await
        .expect("similarity search");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].document.content, "rust doc");
    assert_eq!(results[0].document.metadata["lang"], "rust");

    let fetched = store
        .get_document("d1")
        .await
        .expect("get document")
        .expect("d1 exists");
    assert_eq!(fetched.content, "rust doc");
    assert_eq!(
        store
            .get_embedding("d1")
            .await
            .expect("get embedding")
            .map(|v| v.len()),
        Some(3)
    );

    // RAG-02: namespaces are a reserved `namespace` term filter.
    store
        .add_documents_in_namespace(
            vec![Document::new("ns doc").with_id("n1")],
            vec![vec![0.0, 0.0, 1.0]],
            "tenant-a",
        )
        .await
        .expect("add namespaced document");
    let ns = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search");
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].document.content, "ns doc");
    let default = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "")
        .await
        .expect("default-namespace search");
    assert!(default
        .iter()
        .all(|r| r.document.id.as_deref() != Some("n1")));

    store
        .delete_in_namespace("n1", "tenant-a")
        .await
        .expect("namespaced delete");
    assert!(store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search after delete")
        .is_empty());

    store.clear().await.expect("clear test index");
    assert_eq!(store.count().await, 0);
}

// ============================================================================
// Weaviate
// ============================================================================

#[cfg(feature = "weaviate")]
#[tokio::test]
#[ignore = "requires a live Weaviate server; set WEAVIATE_URL"]
async fn weaviate_end_to_end() {
    use lc_vector_stores::{Document, VectorStore, WeaviateConfig, WeaviateVectorStore};

    let Some(url) = env_or_skip("WEAVIATE_URL") else {
        return;
    };
    // Weaviate class names must start uppercase and contain only [A-Za-z0-9_].
    let class = format!("LcIt{}", uuid::Uuid::new_v4().simple());
    let mut config = WeaviateConfig::new(url, class, 3);
    if let Ok(api_key) = std::env::var("WEAVIATE_API_KEY") {
        if !api_key.trim().is_empty() {
            config = config.with_api_key(api_key);
        }
    }
    let store = WeaviateVectorStore::new(config);

    let ids = store
        .add_documents(
            vec![
                Document::new("rust doc")
                    .with_id("d1")
                    .with_metadata("lang", "rust"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("add documents");
    assert_eq!(ids, vec!["d1", "d2"]);
    assert_eq!(store.count().await, 2);

    let results = store
        .similarity_search(&[0.9, 0.1, 0.0], 2)
        .await
        .expect("similarity search");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].document.content, "rust doc");
    assert_eq!(results[0].document.metadata["lang"], "rust");

    let fetched = store
        .get_document("d1")
        .await
        .expect("get document")
        .expect("d1 exists");
    assert_eq!(fetched.content, "rust doc");
    assert_eq!(
        store
            .get_embedding("d1")
            .await
            .expect("get embedding")
            .map(|v| v.len()),
        Some(3)
    );

    // RAG-02: namespaces are a reserved `namespace` property + `where` filter,
    // and the object UUID derivation includes the namespace.
    store
        .add_documents_in_namespace(
            vec![Document::new("ns doc").with_id("n1")],
            vec![vec![0.0, 0.0, 1.0]],
            "tenant-a",
        )
        .await
        .expect("add namespaced document");
    let ns = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search");
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].document.content, "ns doc");
    let default = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "")
        .await
        .expect("default-namespace search");
    assert!(default
        .iter()
        .all(|r| r.document.id.as_deref() != Some("n1")));

    store
        .delete_in_namespace("n1", "tenant-a")
        .await
        .expect("namespaced delete");
    assert!(store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search after delete")
        .is_empty());

    // Clears every object in the class (the schema class remains).
    store.clear().await.expect("clear test class");
    assert_eq!(store.count().await, 0);
}

// ============================================================================
// PGVector
// ============================================================================

#[cfg(feature = "pgvector-storage")]
#[tokio::test]
#[ignore = "requires PostgreSQL with the pgvector extension; set PGVECTOR_TEST_URL"]
async fn pgvector_end_to_end() {
    use lc_vector_stores::{Document, PGVectorStore, VectorStore};

    let Some(url) = env_or_skip("PGVECTOR_TEST_URL") else {
        return;
    };
    let table = format!("lc_it_pgv_{}", uuid::Uuid::new_v4().simple());
    let store = PGVectorStore::connect(&url, &table, 3)
        .await
        .expect("connect to PostgreSQL");
    store.initialize().await.expect("create table");

    store
        .add_documents(
            vec![
                Document::new("rust doc").with_id("d1"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("add documents");
    assert_eq!(store.count().await, 2);

    let results = store
        .similarity_search(&[0.9, 0.1, 0.0], 2)
        .await
        .expect("similarity search");
    assert_eq!(results[0].document.content, "rust doc");

    // RAG-02: namespaces are a key prefix, no schema migration required.
    store
        .add_documents_in_namespace(
            vec![Document::new("ns doc").with_id("n1")],
            vec![vec![0.0, 0.0, 1.0]],
            "tenant-a",
        )
        .await
        .expect("add namespaced document");
    let ns = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "tenant-a")
        .await
        .expect("namespaced search");
    assert_eq!(ns.len(), 1);
    assert_eq!(ns[0].document.id.as_deref(), Some("n1"));
    let default = store
        .search_in_namespace(&[0.0, 0.0, 1.0], 5, "")
        .await
        .expect("default-namespace search");
    assert!(default
        .iter()
        .all(|r| r.document.id.as_deref() != Some("n1")));

    // RAG-02: a native transaction batch commits atomically.
    let mut batch = store.begin_batch().await.expect("begin batch");
    batch
        .add(
            vec![Document::new("batched").with_id("b1")],
            vec![vec![0.5, 0.5, 0.0]],
        )
        .await
        .expect("stage batch add");
    batch.delete("d2").await.expect("stage batch delete");
    batch.commit().await.expect("commit batch");
    assert!(store.get_document("b1").await.unwrap().is_some());
    assert!(store.get_document("d2").await.unwrap().is_none());

    // RAG-02: keyset pagination.
    let (page, _) = store.scan_after(None, 1).await.expect("first page");
    assert_eq!(page.len(), 1);

    store.clear().await.expect("clear test table");
}

// ============================================================================
// Redis (document store)
// ============================================================================

#[cfg(feature = "redis-storage")]
#[tokio::test]
#[ignore = "requires a live Redis server; set REDIS_URL"]
async fn redis_end_to_end() {
    use lc_vector_stores::document_store::DocumentStore;
    use lc_vector_stores::{
        Document, NamespacedDocumentStore, RedisDocumentStore, RedisStoreConfig,
    };

    let Some(url) = env_or_skip("REDIS_URL") else {
        return;
    };
    let prefix = format!("lc_it_redis_{}", uuid::Uuid::new_v4().simple());
    let store = RedisDocumentStore::new(RedisStoreConfig::new(url).with_prefix(&prefix))
        .await
        .expect("connect to Redis");

    // Simulate an old-version row, then update and delete it after upgrading.
    let client = redis::Client::open(std::env::var("REDIS_URL").unwrap()).unwrap();
    let mut conn = client.get_connection().unwrap();
    let old_key = format!("{prefix}:ns:tenant-a:doc:old");
    let old_index = format!("{prefix}:ns:tenant-a:doc_ids");
    let old_doc = serde_json::to_string(&Document::new("old content").with_id("old")).unwrap();
    redis::cmd("SET")
        .arg(&old_key)
        .arg(old_doc)
        .query::<()>(&mut conn)
        .unwrap();
    redis::cmd("SADD")
        .arg(&old_index)
        .arg("old")
        .query::<()>(&mut conn)
        .unwrap();
    store
        .add_documents_in_namespace(
            vec![Document::new("new content").with_id("old")],
            "tenant-a",
        )
        .await
        .unwrap();
    let matches: Vec<_> = store
        .get_all_documents()
        .await
        .unwrap()
        .into_iter()
        .filter(|doc| doc.id.as_deref() == Some("old"))
        .collect();
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].content, "new content");
    store.delete_in_namespace("old", "tenant-a").await.unwrap();
    assert!(store
        .get_document_in_namespace("old", "tenant-a")
        .await
        .unwrap()
        .is_none());
    assert!(store.get_all_documents().await.unwrap().is_empty());

    store
        .add_document(Document::new("hello").with_id("d1"))
        .await
        .expect("add document");
    let fetched = store
        .get_document("d1")
        .await
        .expect("get document")
        .expect("d1 exists");
    assert_eq!(fetched.content, "hello");
    assert_eq!(store.count().await, 1);

    // RAG-02: namespace keys and cursor pagination.
    store
        .add_documents_in_namespace(
            vec![
                Document::new("ns one").with_id("n1"),
                Document::new("ns two").with_id("n2"),
            ],
            "tenant-a",
        )
        .await
        .expect("add namespaced documents");
    assert_eq!(
        store
            .get_document_in_namespace("n1", "tenant-a")
            .await
            .expect("namespace get")
            .expect("n1 exists")
            .content,
        "ns one"
    );
    // Default namespace must not see tenant-a documents.
    assert!(store
        .get_document_in_namespace("n1", "")
        .await
        .unwrap()
        .is_none());

    let (page, next) = store.scan_after(None, 2).await.expect("first scan page");
    assert_eq!(page.len(), 2);
    if next.is_some() {
        let (rest, _) = store
            .scan_after(next.as_deref(), 10)
            .await
            .expect("next page");
        assert!(!rest.is_empty());
    }

    store
        .delete_in_namespace("n1", "tenant-a")
        .await
        .expect("namespaced delete");
    store.clear().await.expect("clear test keys");
}

// ============================================================================
// MongoDB (chunked document store)
// ============================================================================

#[cfg(feature = "mongodb-persistence")]
#[tokio::test]
#[ignore = "requires a live MongoDB server; set MONGODB_URI"]
async fn mongodb_end_to_end() {
    use lc_vector_stores::document_store::ChunkedDocumentStoreTrait;
    use lc_vector_stores::{
        Document, MongoChunkedDocumentStore, MongoStoreConfig, NamespacedDocumentStore,
    };

    let Some(uri) = env_or_skip("MONGODB_URI") else {
        return;
    };
    let database = format!("lc_it_mongo_{}", uuid::Uuid::new_v4().simple());
    let store = MongoChunkedDocumentStore::new(MongoStoreConfig::new(uri, database))
        .await
        .expect("connect to MongoDB");
    store.create_indexes().await.expect("create indexes");

    let (parent_id, chunk_ids) = store
        .add_parent_document(
            Document::new("alpha beta gamma delta epsilon zeta").with_id("p1"),
            16,
        )
        .await
        .expect("add parent document");
    assert_eq!(parent_id, "p1");
    assert!(!chunk_ids.is_empty());
    assert_eq!(
        store
            .get_parent_document("p1")
            .await
            .expect("get parent")
            .expect("p1 exists")
            .content,
        "alpha beta gamma delta epsilon zeta"
    );
    assert_eq!(
        store
            .get_chunks_for_parent("p1")
            .await
            .expect("get chunks")
            .len(),
        chunk_ids.len()
    );

    // RAG-02: namespaced documents use a prefixed `_id`, so the same logical id
    // can coexist in two tenants.
    store
        .add_documents_in_namespace(vec![Document::new("ns doc").with_id("p1")], "tenant-a")
        .await
        .expect("add namespaced document");
    assert_eq!(
        store
            .get_document_in_namespace("p1", "tenant-a")
            .await
            .expect("namespace get")
            .expect("namespaced p1 exists")
            .content,
        "ns doc"
    );
    assert_eq!(
        store
            .get_document_in_namespace("p1", "")
            .await
            .expect("default get")
            .expect("default p1 exists")
            .content,
        "alpha beta gamma delta epsilon zeta"
    );

    store
        .delete_in_namespace("p1", "tenant-a")
        .await
        .expect("namespaced delete");
    store.clear().await.expect("clear test collections");
}

// ============================================================================
// Milvus
// ============================================================================

#[tokio::test]
#[ignore = "requires a live Milvus server; set MILVUS_URL"]
async fn milvus_end_to_end() {
    use lc_vector_stores::{Document, MilvusConfig, MilvusVectorStore, VectorStore};

    let Some(url) = env_or_skip("MILVUS_URL") else {
        return;
    };
    let collection = format!("lc_it_milvus_{}", uuid::Uuid::new_v4().simple());
    let store =
        MilvusVectorStore::new(MilvusConfig::new(url, collection, 3)).expect("build Milvus store");

    store
        .add_documents(
            vec![
                Document::new("rust doc").with_id("d1"),
                Document::new("python doc").with_id("d2"),
            ],
            vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]],
        )
        .await
        .expect("insert documents");

    let hits = store
        .similarity_search(&[1.0, 0.0, 0.0], 1)
        .await
        .expect("search");
    assert_eq!(hits[0].document.id.as_deref(), Some("d1"));

    store.delete_document("d1").await.expect("delete");
    assert!(store.get_document("d1").await.expect("get").is_none());
    store.clear().await.expect("clear");
}
