// lc-vector-stores/src/elasticsearch.rs
//! Elasticsearch / OpenSearch vector store (feature `elasticsearch`).
//!
//! This backend talks to the Elasticsearch REST API directly with [`reqwest`],
//! so it works against Elasticsearch 8.x and (for the index/bulk/document APIs)
//! OpenSearch, which shares the same request shapes.
//!
//! # Storage model
//!
//! Every document is one Elasticsearch document in a single index:
//!
//! | Field | Type | Purpose |
//! |-------|------|---------|
//! | `content` | `text` | document text returned to callers |
//! | `metadata` | `object` (`enabled: false`) | caller metadata, stored in `_source` but not indexed |
//! | `namespace` | `keyword` | reserved tenant field used as a term filter |
//! | `embedding` (configurable) | `dense_vector` (`cosine`) | the vector |
//!
//! Namespaces use the reserved `namespace` field rather than one index per
//! tenant: a term filter keeps tenants strictly isolated while preserving a
//! single mapping and index.
//!
//! # Reads and writes
//!
//! * Writes use the `_bulk` NDJSON API with `index` actions, which are
//!   idempotent by document id (a re-write replaces the document in place).
//!   Bulk and delete requests pass `refresh=true` so a write is immediately
//!   visible to a following search/count (read-your-writes).
//! * Search tries four query shapes in order, each scoped to the namespace
//!   with a filter: Elasticsearch 8 `knn`, OpenSearch `knn`, Elasticsearch
//!   `script_score` (`cosineSimilarity`), and OpenSearch `knn_score`
//!   (`lang: "knn"`). A 400 moves to the next shape; any other error stops.
//!   If every shape is rejected, the concatenated errors are returned — the
//!   fallback is never silent.
//!
//! [`reqwest`]: https://docs.rs/reqwest

use std::collections::HashMap;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    encode_path_segment, namespaced_storage_key, validate_namespace, Document, SearchResult,
    VectorStore, VectorStoreError,
};

/// Reserved Elasticsearch `_source` field that carries a document's namespace.
pub const ELASTICSEARCH_NAMESPACE_FIELD: &str = "namespace";

/// `_source` field holding the document text.
const CONTENT_FIELD: &str = "content";

/// `_source` field holding caller metadata.
const METADATA_FIELD: &str = "metadata";

/// Default name of the `dense_vector` field.
const DEFAULT_VECTOR_FIELD: &str = "embedding";

/// Elasticsearch / OpenSearch connection and index configuration.
#[derive(Clone)]
pub struct ElasticsearchConfig {
    /// Base URL of the cluster, e.g. `http://localhost:9200`.
    pub url: String,
    /// Index name that stores every document.
    pub index: String,
    /// Basic-auth user name (used only when [`api_key`](Self::api_key) is unset).
    pub username: Option<String>,
    /// Basic-auth password.
    pub password: Option<String>,
    /// API key sent as `Authorization: ApiKey <key>`.
    pub api_key: Option<String>,
    /// Name of the `dense_vector` field (default: `embedding`).
    pub vector_field: String,
    /// Vector dimension declared in the index mapping.
    pub dims: usize,
}

impl std::fmt::Debug for ElasticsearchConfig {
    /// FA-134: username is not secret, but the password and API key never
    /// appear; only whether each is configured.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElasticsearchConfig")
            .field("url", &self.url)
            .field("index", &self.index)
            .field("username", &self.username)
            .field("password", &crate::redacted_secret(self.password.is_some()))
            .field("api_key", &crate::redacted_secret(self.api_key.is_some()))
            .field("vector_field", &self.vector_field)
            .field("dims", &self.dims)
            .finish()
    }
}

impl ElasticsearchConfig {
    /// Creates a configuration with the default vector field (`embedding`).
    pub fn new(url: impl Into<String>, index: impl Into<String>, dims: usize) -> Self {
        Self {
            url: url.into(),
            index: index.into(),
            username: None,
            password: None,
            api_key: None,
            vector_field: DEFAULT_VECTOR_FIELD.to_string(),
            dims,
        }
    }

    /// Uses an API key (`Authorization: ApiKey <key>`), which takes precedence
    /// over basic auth.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Uses HTTP basic authentication.
    pub fn with_basic_auth(
        mut self,
        username: impl Into<String>,
        password: impl Into<String>,
    ) -> Self {
        self.username = Some(username.into());
        self.password = Some(password.into());
        self
    }

    /// Overrides the `dense_vector` field name.
    pub fn with_vector_field(mut self, vector_field: impl Into<String>) -> Self {
        self.vector_field = vector_field.into();
        self
    }
}

/// Elasticsearch / OpenSearch vector store.
pub struct ElasticsearchVectorStore {
    config: ElasticsearchConfig,
    client: reqwest::Client,
    /// Set once the index exists; serializes the first schema round trip.
    index_ready: tokio::sync::OnceCell<()>,
}

impl std::fmt::Debug for ElasticsearchVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElasticsearchVectorStore")
            .field("url", &self.config.url)
            .field("index", &self.config.index)
            .field("vector_field", &self.config.vector_field)
            .field("dims", &self.config.dims)
            .finish()
    }
}

impl ElasticsearchVectorStore {
    /// Creates a store from a configuration.
    pub fn new(config: ElasticsearchConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
            index_ready: tokio::sync::OnceCell::new(),
        }
    }

    /// Returns the store configuration.
    pub fn config(&self) -> &ElasticsearchConfig {
        &self.config
    }

    fn base_url(&self) -> &str {
        self.config.url.trim_end_matches('/')
    }

    fn index_url(&self) -> String {
        format!(
            "{}/{}",
            self.base_url(),
            encode_path_segment(&self.config.index)
        )
    }

    fn bulk_url(&self) -> String {
        // `refresh=true` gives read-your-writes semantics for the next search.
        format!("{}/_bulk?refresh=true", self.index_url())
    }

    fn search_url(&self) -> String {
        format!("{}/_search", self.index_url())
    }

    fn count_url(&self) -> String {
        format!("{}/_count", self.index_url())
    }

    fn delete_by_query_url(&self) -> String {
        format!("{}/_delete_by_query?refresh=true", self.index_url())
    }

    fn doc_url(&self, id: &str) -> String {
        format!("{}/_doc/{}", self.index_url(), encode_path_segment(id))
    }

    /// Builds a request with the configured authentication.
    fn request(&self, method: reqwest::Method, url: &str) -> reqwest::RequestBuilder {
        let request = self.client.request(method, url);
        if let Some(api_key) = &self.config.api_key {
            request.header(reqwest::header::AUTHORIZATION, format!("ApiKey {api_key}"))
        } else if let Some(username) = &self.config.username {
            request.basic_auth(username, self.config.password.as_deref())
        } else {
            request
        }
    }

    /// Sends a request and returns `(status, body)`.
    ///
    /// Transport failures map to [`VectorStoreError::ConnectionError`]; HTTP
    /// status handling is left to the caller because 404 is meaningful on the
    /// get/delete paths.
    async fn send_text(
        &self,
        request: reqwest::RequestBuilder,
        operation: &str,
    ) -> Result<(reqwest::StatusCode, String), VectorStoreError> {
        let response = request.send().await.map_err(|error| {
            VectorStoreError::ConnectionError(format!(
                "Elasticsearch {operation} request failed: {error}"
            ))
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| {
            VectorStoreError::ConnectionError(format!(
                "Elasticsearch {operation} response could not be read: {error}"
            ))
        })?;
        Ok((status, body))
    }

    /// Creates the index the first time an operation needs it.
    async fn ensure_index(&self) -> Result<(), VectorStoreError> {
        self.index_ready
            .get_or_try_init(|| async { self.create_index_if_missing().await })
            .await?;
        Ok(())
    }

    async fn create_index_if_missing(&self) -> Result<(), VectorStoreError> {
        if self.config.dims == 0 {
            return Err(VectorStoreError::ConfigError(
                "Elasticsearch vector dimension must be greater than zero".to_string(),
            ));
        }
        let body = Self::build_index_mapping(&self.config);
        let request = self
            .request(reqwest::Method::PUT, &self.index_url())
            .json(&body);
        let (status, text) = self.send_text(request, "create index").await?;
        if status.is_success() {
            return Ok(());
        }
        // Elasticsearch reports an existing index as 400 with
        // `resource_already_exists_exception` (older nodes use
        // `index_already_exists_exception`); only that code is ignored.
        if status == reqwest::StatusCode::BAD_REQUEST
            && (text.contains("resource_already_exists_exception")
                || text.contains("index_already_exists_exception"))
        {
            return Ok(());
        }
        Err(VectorStoreError::StorageError(format!(
            "Elasticsearch create index HTTP {status}: {text}"
        )))
    }

    /// Builds the index creation body (pure function, convenient for testing).
    fn build_index_mapping(config: &ElasticsearchConfig) -> Value {
        let mut properties = serde_json::Map::new();
        properties.insert(CONTENT_FIELD.to_string(), json!({ "type": "text" }));
        // Keep caller metadata verbatim in `_source` without dynamically
        // indexing arbitrary JSON shapes (which can conflict across documents).
        properties.insert(
            METADATA_FIELD.to_string(),
            json!({ "type": "object", "enabled": false }),
        );
        properties.insert(
            ELASTICSEARCH_NAMESPACE_FIELD.to_string(),
            json!({ "type": "keyword" }),
        );
        properties.insert(
            config.vector_field.clone(),
            json!({
                "type": "dense_vector",
                "dims": config.dims,
                "index": true,
                "similarity": "cosine",
            }),
        );
        json!({ "mappings": { "properties": properties } })
    }

    /// Builds the `_bulk` NDJSON payload (pure function, convenient for testing).
    ///
    /// Each document produces two newline-terminated lines: an `index` action
    /// carrying `_index`/`_id`, and the source object. `index` actions are
    /// idempotent by id, so re-running an ingest replaces the document.
    fn build_bulk_ndjson(
        config: &ElasticsearchConfig,
        documents: &[Document],
        embeddings: &[Vec<f32>],
        ids: &[String],
        namespace: &str,
    ) -> Result<String, VectorStoreError> {
        if documents.len() != embeddings.len() || documents.len() != ids.len() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch bulk shape mismatch: {} documents, {} embeddings, {} ids",
                documents.len(),
                embeddings.len(),
                ids.len()
            )));
        }

        let mut ndjson = String::new();
        for ((document, embedding), id) in documents.iter().zip(embeddings).zip(ids) {
            if embedding.len() != config.dims {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding for document '{id}' has {} dimensions but index '{}' expects {}",
                    embedding.len(),
                    config.index,
                    config.dims
                )));
            }
            let metadata = serde_json::to_value(&document.metadata).map_err(|error| {
                VectorStoreError::StorageError(format!(
                    "failed to serialize metadata for document '{id}': {error}"
                ))
            })?;
            let mut source = serde_json::Map::new();
            source.insert(
                CONTENT_FIELD.to_string(),
                Value::String(document.content.clone()),
            );
            source.insert(METADATA_FIELD.to_string(), metadata);
            source.insert(
                ELASTICSEARCH_NAMESPACE_FIELD.to_string(),
                Value::String(namespace.to_string()),
            );
            source.insert(
                config.vector_field.clone(),
                serde_json::to_value(embedding).map_err(|error| {
                    VectorStoreError::StorageError(format!(
                        "failed to serialize embedding for document '{id}': {error}"
                    ))
                })?,
            );

            // The backend id must include the namespace. Elasticsearch keys its
            // primary `_id` by this value; using the logical id alone let two
            // tenants writing the same id overwrite each other's `_source`.
            let storage_id = namespaced_storage_key(namespace, id);
            let action = json!({
                "index": {
                    "_index": config.index,
                    "_id": storage_id,
                }
            });
            ndjson.push_str(&serde_json::to_string(&action).map_err(|error| {
                VectorStoreError::StorageError(format!(
                    "failed to serialize bulk action for document '{id}': {error}"
                ))
            })?);
            ndjson.push('\n');
            ndjson.push_str(
                &serde_json::to_string(&Value::Object(source)).map_err(|error| {
                    VectorStoreError::StorageError(format!(
                        "failed to serialize bulk source for document '{id}': {error}"
                    ))
                })?,
            );
            ndjson.push('\n');
        }
        Ok(ndjson)
    }

    /// Builds the Elasticsearch 8 `knn` search body, scoped to one namespace.
    fn build_knn_search_body(
        config: &ElasticsearchConfig,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Value {
        json!({
            "size": k,
            "knn": {
                "field": config.vector_field.as_str(),
                "query_vector": query_embedding,
                "k": k,
                "num_candidates": k.saturating_mul(10).max(100),
                "filter": {
                    "term": { ELASTICSEARCH_NAMESPACE_FIELD: namespace }
                }
            },
            "_source": [CONTENT_FIELD, METADATA_FIELD]
        })
    }

    /// Builds the `script_score` fallback body used when `knn` is rejected.
    ///
    /// `cosineSimilarity` ranges over `[-1, 1]`; adding `1.0` keeps the score
    /// non-negative, which Elasticsearch requires for `script_score`.
    fn build_script_score_search_body(
        config: &ElasticsearchConfig,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Value {
        let field = config
            .vector_field
            .replace('\\', "\\\\")
            .replace('\'', "\\'");
        let source = format!("cosineSimilarity(params.query_vector, '{field}') + 1.0");
        json!({
            "size": k,
            "query": {
                "script_score": {
                    "query": {
                        "bool": {
                            "filter": [
                                { "term": { ELASTICSEARCH_NAMESPACE_FIELD: namespace } }
                            ]
                        }
                    },
                    "script": {
                        "source": source,
                        "params": { "query_vector": query_embedding }
                    }
                }
            },
            "_source": [CONTENT_FIELD, METADATA_FIELD]
        })
    }

    /// Builds the OpenSearch 2.x `knn` query body (different from ES 8: the
    /// vector lives in a `query.knn` clause, not a top-level `knn`).
    fn build_opensearch_knn_search_body(
        config: &ElasticsearchConfig,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Value {
        json!({
            "size": k,
            "query": {
                "knn": {
                    config.vector_field.as_str(): {
                        "vector": query_embedding,
                        "k": k,
                        "filter": {
                            "term": { ELASTICSEARCH_NAMESPACE_FIELD: namespace }
                        }
                    }
                }
            },
            "_source": [CONTENT_FIELD, METADATA_FIELD]
        })
    }

    /// Builds the OpenSearch `knn_score` script-score fallback.
    fn build_opensearch_script_score_search_body(
        config: &ElasticsearchConfig,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Value {
        json!({
            "size": k,
            "query": {
                "script_score": {
                    "query": {
                        "bool": {
                            "filter": [
                                { "term": { ELASTICSEARCH_NAMESPACE_FIELD: namespace } }
                            ]
                        }
                    },
                    "script": {
                        "source": "knn_score",
                        "lang": "knn",
                        "params": {
                            "field": config.vector_field.as_str(),
                            "query_value": query_embedding,
                            "space_type": "cosinesimil"
                        }
                    }
                }
            },
            "_source": [CONTENT_FIELD, METADATA_FIELD]
        })
    }

    /// Parses a `_search` response into [`SearchResult`]s.
    fn parse_search_response(
        text: &str,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let response: EsSearchResponse = serde_json::from_str(text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch search response: {error}"
            ))
        })?;
        // `_id` is the namespaced storage key; callers must see the logical id
        // they wrote (the namespace is already implied by the search scope).
        let prefix = namespaced_storage_key(namespace, "");
        Ok(response
            .hits
            .hits
            .into_iter()
            .map(|hit| {
                let source = hit.source.unwrap_or_default();
                let logical_id = if namespace.is_empty() {
                    hit.id
                } else {
                    hit.id
                        .strip_prefix(&prefix)
                        .map(str::to_string)
                        .unwrap_or(hit.id)
                };
                SearchResult {
                    document: Document {
                        content: source.content,
                        metadata: source.metadata,
                        id: Some(logical_id),
                    },
                    score: hit.score,
                }
            })
            .collect())
    }

    /// Sends a search and applies the `knn` → `script_score` fallback.
    async fn search_impl(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        self.ensure_index().await?;

        let strategies = [
            (
                "Elasticsearch knn",
                Self::build_knn_search_body(&self.config, query_embedding, k, namespace),
            ),
            (
                "OpenSearch knn",
                Self::build_opensearch_knn_search_body(&self.config, query_embedding, k, namespace),
            ),
            (
                "Elasticsearch script_score",
                Self::build_script_score_search_body(&self.config, query_embedding, k, namespace),
            ),
            (
                "OpenSearch knn_score script",
                Self::build_opensearch_script_score_search_body(
                    &self.config,
                    query_embedding,
                    k,
                    namespace,
                ),
            ),
        ];

        let mut failures = Vec::new();
        for (name, body) in strategies {
            let request = self
                .request(reqwest::Method::POST, &self.search_url())
                .json(&body);
            let (status, text) = self.send_text(request, name).await?;
            if status.is_success() {
                return Self::parse_search_response(&text, namespace);
            }
            failures.push(format!("{name}: HTTP {status}: {text}"));
            // Only a shape rejection (400) is worth trying the next dialect;
            // auth/transport/5xx errors are real failures.
            if status != reqwest::StatusCode::BAD_REQUEST {
                return Err(VectorStoreError::StorageError(format!(
                    "{name} failed with HTTP {status}: {text}"
                )));
            }
        }
        Err(VectorStoreError::StorageError(format!(
            "Elasticsearch/OpenSearch search failed for every query shape: {}",
            failures.join("; ")
        )))
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        self.ensure_index().await?;
        let request = self.request(reqwest::Method::GET, &self.doc_url(id));
        let (status, text) = self.send_text(request, "get document").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            // Trait contract (shared by the other backends): a missing id is
            // `Ok(None)`, not an error.
            return Ok(None);
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch get document HTTP {status}: {text}"
            )));
        }
        let response: EsGetResponse = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch get response: {error}"
            ))
        })?;
        if !response.found {
            return Ok(None);
        }
        let source = response.source.unwrap_or_default();
        Ok(Some(Document {
            content: source.content,
            metadata: source.metadata,
            id: Some(id.to_string()),
        }))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        self.ensure_index().await?;
        let request = self.request(reqwest::Method::GET, &self.doc_url(id));
        let (status, text) = self.send_text(request, "get embedding").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch get embedding HTTP {status}: {text}"
            )));
        }
        let response: EsGetResponse = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch get response: {error}"
            ))
        })?;
        if !response.found {
            return Ok(None);
        }
        Ok(response
            .source
            .and_then(|source| source.vector(&self.config.vector_field)))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        self.ensure_index().await?;
        let url = format!("{}?refresh=true", self.doc_url(id));
        let request = self.request(reqwest::Method::DELETE, &url);
        let (status, text) = self.send_text(request, "delete document").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(VectorStoreError::DocumentNotFound(id.to_string()));
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch delete document HTTP {status}: {text}"
            )));
        }
        let response: EsDeleteResponse = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch delete response: {error}"
            ))
        })?;
        if response.result == "not_found" {
            return Err(VectorStoreError::DocumentNotFound(id.to_string()));
        }
        Ok(())
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        self.ensure_index().await?;
        // Delete by the namespaced storage id. A delete-by-query on the raw
        // logical id matched the un-namespaced key only and could never see a
        // tenant's document once ids are namespaced.
        let storage_id = namespaced_storage_key(namespace, id);
        let url = format!("{}?refresh=true", self.doc_url(&storage_id));
        let request = self.request(reqwest::Method::DELETE, &url);
        let (status, text) = self.send_text(request, "delete in namespace").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch namespace delete HTTP {status}: {text}"
            )));
        }
        let response: EsDeleteResponse = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch delete response: {error}"
            ))
        })?;
        if response.result == "not_found" {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        Ok(())
    }

    async fn count(&self) -> usize {
        if let Err(error) = self.ensure_index().await {
            log::warn!("Elasticsearch count failed to ensure the index: {error}");
            return 0;
        }
        let request = self.request(reqwest::Method::GET, &self.count_url());
        match self.send_text(request, "count").await {
            Ok((status, text)) if status.is_success() => {
                match serde_json::from_str::<EsCountResponse>(&text) {
                    Ok(response) => response.count as usize,
                    Err(error) => {
                        log::warn!("Elasticsearch count parse failed: {error}");
                        0
                    }
                }
            }
            Ok((status, text)) => {
                log::warn!("Elasticsearch count HTTP {status}: {text}");
                0
            }
            Err(error) => {
                log::warn!("Elasticsearch count request failed: {error}");
                0
            }
        }
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        self.ensure_index().await?;
        let body = json!({ "query": { "match_all": {} } });
        let request = self
            .request(reqwest::Method::POST, &self.delete_by_query_url())
            .json(&body);
        let (status, text) = self.send_text(request, "clear").await?;
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch clear HTTP {status}: {text}"
            )));
        }
        let response: EsDeleteByQueryResponse = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch delete-by-query response: {error}"
            ))
        })?;
        Self::check_delete_by_query(&response)
    }
}

impl ElasticsearchVectorStore {
    /// Rejects partial `_delete_by_query` results instead of reporting success.
    fn check_delete_by_query(response: &EsDeleteByQueryResponse) -> Result<(), VectorStoreError> {
        if response.timed_out || !response.failures.is_empty() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch delete-by-query did not complete cleanly: timed_out={}, failures={}",
                response.timed_out,
                response.failures.len()
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct EsSearchResponse {
    #[serde(default)]
    hits: EsHits,
}

#[derive(Debug, Default, Deserialize)]
struct EsHits {
    #[serde(default)]
    hits: Vec<EsHit>,
}

#[derive(Debug, Deserialize)]
struct EsHit {
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_score", default)]
    score: f32,
    #[serde(rename = "_source", default)]
    source: Option<EsSource>,
}

#[derive(Debug, Default, Deserialize)]
struct EsSource {
    #[serde(default)]
    content: String,
    #[serde(default)]
    metadata: HashMap<String, Value>,
    /// Vector stored in the default `embedding` field.
    #[serde(default)]
    embedding: Option<Vec<f32>>,
    /// FA-98: every other `_source` field, including a vector written to a
    /// configured non-default field. Captured as JSON so the field name can
    /// come from [`ElasticsearchConfig::vector_field`] at read time.
    #[serde(flatten)]
    extra: HashMap<String, Value>,
}

impl EsSource {
    /// Returns the vector from the configured `dense_vector` field.
    ///
    /// The default field keeps its dedicated deserializer; a custom field is
    /// read from the flattened remainder. Documents written by older code (or
    /// by another writer) with the default field remain readable as a fallback.
    fn vector(&self, field: &str) -> Option<Vec<f32>> {
        if field == DEFAULT_VECTOR_FIELD {
            return self.embedding.clone();
        }
        self.extra
            .get(field)
            .and_then(|value| serde_json::from_value(value.clone()).ok())
            .or_else(|| self.embedding.clone())
    }
}

#[derive(Debug, Deserialize)]
struct EsGetResponse {
    #[serde(default = "default_true")]
    found: bool,
    #[serde(rename = "_source", default)]
    source: Option<EsSource>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct EsDeleteResponse {
    #[serde(default)]
    result: String,
}

#[derive(Debug, Deserialize)]
struct EsDeleteByQueryResponse {
    #[serde(default)]
    failures: Vec<Value>,
    #[serde(default)]
    timed_out: bool,
}

#[derive(Debug, Deserialize)]
struct EsCountResponse {
    #[serde(default)]
    count: u64,
}

impl ElasticsearchVectorStore {
    async fn add_documents_impl(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        for document in &documents {
            if let Some(id) = &document.id {
                crate::validate_document_id(id)?;
            }
        }
        self.ensure_index().await?;

        let ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        let ndjson =
            Self::build_bulk_ndjson(&self.config, &documents, &embeddings, &ids, namespace)?;
        let request = self
            .request(reqwest::Method::POST, &self.bulk_url())
            .header(reqwest::header::CONTENT_TYPE, "application/x-ndjson")
            .body(ndjson);
        let (status, text) = self.send_text(request, "bulk index").await?;
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Elasticsearch bulk index HTTP {status}: {text}"
            )));
        }
        Self::check_bulk_response(&text)?;
        Ok(ids)
    }

    /// Rejects partial `_bulk` results instead of reporting success.
    fn check_bulk_response(text: &str) -> Result<(), VectorStoreError> {
        let response: EsBulkResponse = serde_json::from_str(text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Elasticsearch bulk response: {error}"
            ))
        })?;
        if !response.errors {
            return Ok(());
        }
        let errors: Vec<String> = response
            .items
            .iter()
            .filter_map(|item| {
                let action = item.as_object()?.values().next()?;
                action.get("error")?;
                Some(action.to_string())
            })
            .collect();
        Err(VectorStoreError::StorageError(format!(
            "Elasticsearch bulk index reported {} error(s): {}",
            errors.len(),
            errors.join("; ")
        )))
    }
}

#[async_trait]
impl VectorStore for ElasticsearchVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        self.add_documents_impl(documents, embeddings, "").await
    }

    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // The `index` bulk action replaces by `_id`; no delete window.
        self.add_documents_impl(documents, embeddings, "").await
    }

    fn upsert_is_in_place(&self) -> bool {
        true
    }

    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        self.add_documents_impl(documents, embeddings, namespace)
            .await
    }

    async fn upsert_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        // Validate the batch (ids + dimensions) BEFORE deleting the old
        // documents: a wrong-dimension embedding used to delete first and fail
        // in the writer, leaving the tenant without the previous version.
        let ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        Self::build_bulk_ndjson(&self.config, &documents, &embeddings, &ids, namespace)?;
        for document in &documents {
            let Some(id) = &document.id else {
                continue;
            };
            match <Self>::delete_in_namespace(self, id, namespace).await {
                Ok(()) | Err(VectorStoreError::DocumentNotFound(_)) => {}
                Err(error) => return Err(error),
            }
        }
        self.add_documents_impl(documents, embeddings, namespace)
            .await
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        <Self>::search_impl(self, query_embedding, k, "").await
    }

    async fn search_in_namespace(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        validate_namespace(namespace)?;
        <Self>::search_impl(self, query_embedding, k, namespace).await
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        <Self>::get_document(self, id).await
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        <Self>::get_embedding(self, id).await
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        <Self>::delete_document(self, id).await
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        <Self>::delete_in_namespace(self, id, namespace).await
    }

    async fn count(&self) -> usize {
        <Self>::count(self).await
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        <Self>::clear(self).await
    }
}

#[derive(Debug, Deserialize)]
struct EsBulkResponse {
    #[serde(default)]
    errors: bool,
    #[serde(default)]
    items: Vec<Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ElasticsearchConfig {
        ElasticsearchConfig::new("http://localhost:9200/", "documents", 3)
    }

    fn document(id: &str, content: &str) -> Document {
        Document::new(content).with_id(id)
    }

    /// FA-134: config debug output redacts both credential forms.
    #[test]
    fn config_debug_redacts_password_and_api_key() {
        let config = ElasticsearchConfig::new("http://localhost:9200", "idx", 3)
            .with_basic_auth("elastic", "elastic-password")
            .with_api_key("es-api-secret");
        let debug = format!("{config:?}");
        assert!(!debug.contains("elastic-password"));
        assert!(!debug.contains("es-api-secret"));
        assert!(debug.contains("elastic"));
        assert!(debug.contains("<set>"));
    }

    #[test]
    fn config_builders_set_fields() {
        let config = config()
            .with_api_key("secret")
            .with_basic_auth("elastic", "changeme")
            .with_vector_field("vec");
        assert_eq!(config.url, "http://localhost:9200/");
        assert_eq!(config.index, "documents");
        assert_eq!(config.dims, 3);
        assert_eq!(config.api_key.as_deref(), Some("secret"));
        assert_eq!(config.username.as_deref(), Some("elastic"));
        assert_eq!(config.password.as_deref(), Some("changeme"));
        assert_eq!(config.vector_field, "vec");
    }

    #[test]
    fn new_defaults_vector_field() {
        assert_eq!(config().vector_field, "embedding");
    }

    #[test]
    fn index_mapping_uses_dense_vector_cosine() {
        let config = config().with_vector_field("vec");
        let body = ElasticsearchVectorStore::build_index_mapping(&config);
        let properties = &body["mappings"]["properties"];
        assert_eq!(properties["vec"]["type"], "dense_vector");
        assert_eq!(properties["vec"]["dims"], 3);
        assert_eq!(properties["vec"]["similarity"], "cosine");
        assert_eq!(properties[ELASTICSEARCH_NAMESPACE_FIELD]["type"], "keyword");
        assert_eq!(properties[CONTENT_FIELD]["type"], "text");
        assert_eq!(properties[METADATA_FIELD]["enabled"], false);
    }

    #[test]
    fn urls_are_built_and_path_segments_encoded() {
        let store = ElasticsearchVectorStore::new(config());
        assert_eq!(store.index_url(), "http://localhost:9200/documents");
        assert_eq!(
            store.bulk_url(),
            "http://localhost:9200/documents/_bulk?refresh=true"
        );
        assert_eq!(
            store.search_url(),
            "http://localhost:9200/documents/_search"
        );
        assert_eq!(store.count_url(), "http://localhost:9200/documents/_count");
        assert_eq!(
            store.delete_by_query_url(),
            "http://localhost:9200/documents/_delete_by_query?refresh=true"
        );
        assert_eq!(
            store.doc_url("a/b c"),
            "http://localhost:9200/documents/_doc/a%2Fb%20c"
        );
    }

    #[test]
    fn bulk_ndjson_has_action_and_source_lines() {
        let documents = vec![
            document("d1", "rust doc").with_metadata("lang", "rust"),
            document("d2", "python doc"),
        ];
        let embeddings = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let ids = vec!["d1".to_string(), "d2".to_string()];
        let ndjson = ElasticsearchVectorStore::build_bulk_ndjson(
            &config(),
            &documents,
            &embeddings,
            &ids,
            "tenant-a",
        )
        .unwrap();

        assert!(ndjson.ends_with('\n'), "NDJSON must end with a newline");
        let lines: Vec<&str> = ndjson.lines().collect();
        assert_eq!(lines.len(), 4);

        let action: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(action["index"]["_index"], "documents");
        assert_eq!(action["index"]["_id"], "d1");

        let source: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(source[CONTENT_FIELD], "rust doc");
        assert_eq!(source[METADATA_FIELD]["lang"], "rust");
        assert_eq!(source[ELASTICSEARCH_NAMESPACE_FIELD], "tenant-a");
        assert_eq!(source[DEFAULT_VECTOR_FIELD].as_array().unwrap().len(), 3);
    }

    #[test]
    fn bulk_ndjson_uses_configured_vector_field() {
        let config = config().with_vector_field("vec");
        let ndjson = ElasticsearchVectorStore::build_bulk_ndjson(
            &config,
            &[document("d1", "text")],
            &[vec![0.1, 0.2, 0.3]],
            &["d1".to_string()],
            "",
        )
        .unwrap();
        let source: Value = serde_json::from_str(ndjson.lines().nth(1).unwrap()).unwrap();
        assert!(source.get("vec").is_some());
        assert!(source.get(DEFAULT_VECTOR_FIELD).is_none());
    }

    #[test]
    fn bulk_ndjson_rejects_shape_and_dimension_mismatch() {
        let err = ElasticsearchVectorStore::build_bulk_ndjson(
            &config(),
            &[document("d1", "text")],
            &[],
            &["d1".to_string()],
            "",
        )
        .unwrap_err();
        assert!(err.to_string().contains("shape mismatch"), "message: {err}");

        let err = ElasticsearchVectorStore::build_bulk_ndjson(
            &config(),
            &[document("d1", "text")],
            &[vec![1.0, 0.0]],
            &["d1".to_string()],
            "",
        )
        .unwrap_err();
        assert!(err.to_string().contains("dimensions"), "message: {err}");
    }

    #[test]
    fn knn_body_is_namespace_scoped() {
        let body = ElasticsearchVectorStore::build_knn_search_body(
            &config(),
            &[0.1, 0.2, 0.3],
            5,
            "tenant-a",
        );
        assert_eq!(body["knn"]["field"], DEFAULT_VECTOR_FIELD);
        assert_eq!(body["knn"]["k"], 5);
        assert_eq!(body["knn"]["num_candidates"], 100);
        assert!(
            (body["knn"]["query_vector"][0].as_f64().unwrap() as f32 - 0.1).abs() < f32::EPSILON
        );
        assert_eq!(
            body["knn"]["filter"]["term"][ELASTICSEARCH_NAMESPACE_FIELD],
            "tenant-a"
        );
        assert_eq!(body["_source"][0], CONTENT_FIELD);
    }

    #[test]
    fn knn_body_num_candidates_scales_with_k() {
        let body = ElasticsearchVectorStore::build_knn_search_body(&config(), &[1.0], 50, "");
        assert_eq!(body["knn"]["num_candidates"], 500);
    }

    #[test]
    fn script_score_body_requests_cosine_plus_one() {
        let body = ElasticsearchVectorStore::build_script_score_search_body(
            &config(),
            &[0.1, 0.2, 0.3],
            4,
            "",
        );
        let source = body["query"]["script_score"]["script"]["source"]
            .as_str()
            .unwrap();
        assert!(source.contains("cosineSimilarity"));
        assert!(source.contains("'embedding'"));
        assert!(source.contains("+ 1.0"));
        assert_eq!(
            body["query"]["script_score"]["query"]["bool"]["filter"][0]["term"]
                [ELASTICSEARCH_NAMESPACE_FIELD],
            ""
        );
    }

    #[test]
    fn script_score_escapes_quotes_in_vector_field() {
        let config = config().with_vector_field("weird'field");
        let body = ElasticsearchVectorStore::build_script_score_search_body(&config, &[1.0], 1, "");
        let source = body["query"]["script_score"]["script"]["source"]
            .as_str()
            .unwrap();
        assert!(source.contains("weird\\'field"), "source: {source}");
    }

    #[test]
    fn parse_search_response_maps_hits() {
        let text = json!({
            "hits": {
                "hits": [
                    {
                        "_id": "d1",
                        "_score": 0.9,
                        "_source": {
                            "content": "rust doc",
                            "metadata": { "lang": "rust" },
                            "namespace": ""
                        }
                    }
                ]
            }
        })
        .to_string();
        let results = ElasticsearchVectorStore::parse_search_response(&text, "").unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].document.id.as_deref(), Some("d1"));
        assert_eq!(results[0].document.content, "rust doc");
        assert_eq!(results[0].document.metadata["lang"], "rust");
        assert!((results[0].score - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn parse_search_response_accepts_missing_source() {
        let text = json!({ "hits": { "hits": [{ "_id": "d1", "_score": 0.1 }] } }).to_string();
        let results = ElasticsearchVectorStore::parse_search_response(&text, "").unwrap();
        assert_eq!(results[0].document.content, "");
    }

    #[test]
    fn bulk_response_detects_item_errors() {
        let ok = json!({ "errors": false, "items": [] }).to_string();
        assert!(ElasticsearchVectorStore::check_bulk_response(&ok).is_ok());

        let failed = json!({
            "errors": true,
            "items": [
                { "index": { "_id": "d1", "status": 400, "error": { "type": "mapper_parsing_exception" } } }
            ]
        })
        .to_string();
        let err = ElasticsearchVectorStore::check_bulk_response(&failed).unwrap_err();
        assert!(
            err.to_string().contains("mapper_parsing_exception"),
            "message: {err}"
        );
    }

    #[test]
    fn delete_by_query_rejects_partial_results() {
        let response = EsDeleteByQueryResponse {
            failures: vec![json!({ "cause": "boom" })],
            timed_out: false,
        };
        let err = ElasticsearchVectorStore::check_delete_by_query(&response).unwrap_err();
        assert!(err.to_string().contains("did not complete cleanly"));
    }
    #[test]
    fn opensearch_knn_body_shape() {
        let body = ElasticsearchVectorStore::build_opensearch_knn_search_body(
            &config(),
            &[1.0, 0.0, 0.0],
            5,
            "tenant",
        );
        assert_eq!(body["size"], 5);
        assert_eq!(
            body["query"]["knn"]["embedding"]["vector"],
            json!([1.0, 0.0, 0.0])
        );
        assert_eq!(body["query"]["knn"]["embedding"]["k"], 5);
        assert_eq!(
            body["query"]["knn"]["embedding"]["filter"]["term"][ELASTICSEARCH_NAMESPACE_FIELD],
            "tenant"
        );
    }

    #[test]
    fn opensearch_script_score_uses_knn_score() {
        let body = ElasticsearchVectorStore::build_opensearch_script_score_search_body(
            &config(),
            &[1.0, 0.0, 0.0],
            5,
            "tenant",
        );
        let script = &body["query"]["script_score"]["script"];
        assert_eq!(script["source"], "knn_score");
        assert_eq!(script["lang"], "knn");
        assert_eq!(script["params"]["field"], "embedding");
        assert_eq!(script["params"]["space_type"], "cosinesimil");
        assert_eq!(
            body["query"]["script_score"]["query"]["bool"]["filter"][0]["term"]
                [ELASTICSEARCH_NAMESPACE_FIELD],
            "tenant"
        );
    }

    /// FA-98: `get_embedding` reads the configured vector field, not the
    /// literal `embedding`.
    #[test]
    fn get_response_vector_uses_configured_field() {
        let response: EsGetResponse = serde_json::from_value(json!({
            "found": true,
            "_source": {
                "content": "text",
                "metadata": {},
                "vec": [0.1, 0.2, 0.3]
            }
        }))
        .unwrap();
        let source = response.source.expect("source present");
        assert_eq!(source.vector("vec"), Some(vec![0.1, 0.2, 0.3]));
        assert_eq!(source.vector("embedding"), None);
    }

    /// FA-98: the default field keeps working, and a custom field falls back to
    /// a default-field vector when the configured field is absent.
    #[test]
    fn get_response_vector_keeps_default_behavior() {
        let response: EsGetResponse = serde_json::from_value(json!({
            "found": true,
            "_source": { "content": "text", "embedding": [1.0] }
        }))
        .unwrap();
        let source = response.source.expect("source present");
        assert_eq!(source.vector("embedding"), Some(vec![1.0]));
        assert_eq!(
            source.vector("vec"),
            Some(vec![1.0]),
            "legacy default-field vector remains readable"
        );
    }
}
