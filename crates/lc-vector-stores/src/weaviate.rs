// lc-vector-stores/src/weaviate.rs
//! Weaviate vector store (feature `weaviate`).
//!
//! This backend uses Weaviate's REST and GraphQL APIs directly through
//! [`reqwest`]. The schema is created on first use with `vectorizer: none`
//! (vectors are supplied by the caller) and cosine distance.
//!
//! # Namespace model
//!
//! Namespaces are stored in a reserved `namespace` text property and every
//! query, delete and count is scoped with a Weaviate `where` filter. A
//! per-namespace class (`{class}_{namespace}`) was deliberately not chosen:
//! Weaviate class names must match `^[A-Z][A-Za-z0-9_]*$` while namespaces may
//! contain arbitrary printable characters, so classes would require lossy
//! sanitization plus one schema object per tenant. The reserved property keeps
//! a single schema and exact namespace strings.
//!
//! Because Weaviate object ids must be UUIDs, the logical document id is kept
//! in a `doc_id` property and the object UUID is derived deterministically as
//! UUIDv5 over [`namespaced_storage_key`] (`{namespace}` + U+001F + `{id}`).
//! The same logical id therefore maps to different objects in different
//! namespaces, and get/delete can address an object without an extra lookup.
//!
//! # Metadata
//!
//! Caller metadata is arbitrary JSON, which Weaviate's typed properties cannot
//! represent without a schema per field shape. It is serialized to a text
//! property (`metadata`) and parsed back on read; a parse failure is an error,
//! never a silent empty map.
//!
//! [`reqwest`]: https://docs.rs/reqwest
//! [`namespaced_storage_key`]: crate::namespaced_storage_key

use std::collections::HashMap;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    encode_path_segment, namespaced_storage_key, validate_document_id, validate_namespace,
    Document, SearchResult, VectorStore, VectorStoreError,
};

/// Reserved Weaviate property carrying a document's namespace.
const NAMESPACE_PROPERTY: &str = "namespace";

/// Property holding the document text.
const CONTENT_PROPERTY: &str = "content";

/// Property holding the caller metadata serialized as JSON text.
const METADATA_PROPERTY: &str = "metadata";

/// Property holding the caller-facing document id (the object UUID is derived).
const DOC_ID_PROPERTY: &str = "doc_id";

/// Weaviate connection and class configuration.
#[derive(Clone)]
pub struct WeaviateConfig {
    /// Base URL of the Weaviate instance, e.g. `http://localhost:8080`.
    pub url: String,
    /// Class name; must match `^[A-Z][A-Za-z0-9_]*$`.
    pub class: String,
    /// API key sent as `Authorization: Bearer <key>` when no explicit
    /// `Authorization` header is configured.
    pub api_key: Option<String>,
    /// Additional default headers (for example a custom auth or routing header).
    pub headers: Vec<(String, String)>,
    /// Vector dimension.
    pub dims: usize,
}

impl std::fmt::Debug for WeaviateConfig {
    /// FA-134: neither the API key nor default header values (which often
    /// carry an `Authorization` credential) are printed. Header names are kept
    /// so the configuration remains diagnosable.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let header_names: Vec<&str> = self.headers.iter().map(|(name, _)| name.as_str()).collect();
        let headers = format!("{header_names:?} (values redacted)");
        f.debug_struct("WeaviateConfig")
            .field("url", &self.url)
            .field("class", &self.class)
            .field("api_key", &crate::redacted_secret(self.api_key.is_some()))
            .field("headers", &headers)
            .field("dims", &self.dims)
            .finish()
    }
}

impl WeaviateConfig {
    /// Creates a configuration without authentication.
    pub fn new(url: impl Into<String>, class: impl Into<String>, dims: usize) -> Self {
        Self {
            url: url.into(),
            class: class.into(),
            api_key: None,
            headers: Vec::new(),
            dims,
        }
    }

    /// Sets the bearer API key used when no explicit `Authorization` header is
    /// configured.
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Adds one default header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Adds several default headers.
    pub fn with_headers<I, K, V>(mut self, headers: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.headers
            .extend(headers.into_iter().map(|(k, v)| (k.into(), v.into())));
        self
    }
}

/// Weaviate vector store.
pub struct WeaviateVectorStore {
    config: WeaviateConfig,
    client: reqwest::Client,
    /// Set once the class exists; serializes the first schema round trip.
    schema_ready: tokio::sync::OnceCell<()>,
}

impl std::fmt::Debug for WeaviateVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeaviateVectorStore")
            .field("url", &self.config.url)
            .field("class", &self.config.class)
            .field("dims", &self.config.dims)
            .finish()
    }
}

impl WeaviateVectorStore {
    /// Creates a store from a configuration.
    pub fn new(config: WeaviateConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
            schema_ready: tokio::sync::OnceCell::new(),
        }
    }

    /// Returns the store configuration.
    pub fn config(&self) -> &WeaviateConfig {
        &self.config
    }

    /// Validates the parts of the configuration that are interpolated into
    /// URLs and GraphQL text.
    fn validate_config(config: &WeaviateConfig) -> Result<(), VectorStoreError> {
        if config.url.trim().is_empty() {
            return Err(VectorStoreError::ConfigError(
                "Weaviate URL must not be empty".to_string(),
            ));
        }
        if config.dims == 0 {
            return Err(VectorStoreError::ConfigError(
                "Weaviate vector dimension must be greater than zero".to_string(),
            ));
        }
        if !Self::is_valid_class_name(&config.class) {
            return Err(VectorStoreError::ConfigError(format!(
                "Weaviate class '{}' must match ^[A-Z][A-Za-z0-9_]*$",
                config.class
            )));
        }
        Ok(())
    }

    fn is_valid_class_name(class: &str) -> bool {
        let mut chars = class.chars();
        match chars.next() {
            Some(first) if first.is_ascii_uppercase() => {}
            _ => return false,
        }
        class.len() <= 255 && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    }

    fn base_url(&self) -> &str {
        self.config.url.trim_end_matches('/')
    }

    fn schema_url(&self) -> String {
        format!("{}/v1/schema", self.base_url())
    }

    fn schema_class_url(&self) -> String {
        format!(
            "{}/v1/schema/{}",
            self.base_url(),
            encode_path_segment(&self.config.class)
        )
    }

    fn batch_objects_url(&self) -> String {
        format!("{}/v1/batch/objects", self.base_url())
    }

    fn object_url(&self, object_uuid: &str) -> String {
        format!(
            "{}/v1/objects/{}/{}",
            self.base_url(),
            encode_path_segment(&self.config.class),
            encode_path_segment(object_uuid)
        )
    }

    fn graphql_url(&self) -> String {
        format!("{}/v1/graphql", self.base_url())
    }

    /// Builds a request with configured headers and authentication.
    fn request(&self, method: reqwest::Method, url: &str) -> reqwest::RequestBuilder {
        let mut request = self.client.request(method, url);
        for (name, value) in &self.config.headers {
            request = request.header(name, value);
        }
        let has_authorization = self
            .config
            .headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("authorization"));
        if let Some(api_key) = &self.config.api_key {
            if !has_authorization {
                request = request.bearer_auth(api_key);
            }
        }
        request
    }

    /// Sends a request and returns `(status, body)`; transport failures map to
    /// [`VectorStoreError::ConnectionError`].
    async fn send_text(
        &self,
        request: reqwest::RequestBuilder,
        operation: &str,
    ) -> Result<(reqwest::StatusCode, String), VectorStoreError> {
        let response = request.send().await.map_err(|error| {
            VectorStoreError::ConnectionError(format!(
                "Weaviate {operation} request failed: {error}"
            ))
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| {
            VectorStoreError::ConnectionError(format!(
                "Weaviate {operation} response could not be read: {error}"
            ))
        })?;
        Ok((status, body))
    }

    /// Creates the class the first time an operation needs it.
    async fn ensure_schema(&self) -> Result<(), VectorStoreError> {
        Self::validate_config(&self.config)?;
        self.schema_ready
            .get_or_try_init(|| async { self.create_schema_if_missing().await })
            .await?;
        Ok(())
    }

    async fn create_schema_if_missing(&self) -> Result<(), VectorStoreError> {
        let request = self.request(reqwest::Method::GET, &self.schema_class_url());
        let (status, text) = self.send_text(request, "schema lookup").await?;
        if status.is_success() {
            return Ok(());
        }
        if status != reqwest::StatusCode::NOT_FOUND {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate schema lookup HTTP {status}: {text}"
            )));
        }

        let body = Self::build_schema_body(&self.config);
        let request = self
            .request(reqwest::Method::POST, &self.schema_url())
            .json(&body);
        let (status, text) = self.send_text(request, "schema create").await?;
        if status.is_success() {
            return Ok(());
        }
        // A concurrent creator may have won the race.
        if (status == reqwest::StatusCode::CONFLICT
            || status == reqwest::StatusCode::UNPROCESSABLE_ENTITY)
            && text.contains("already exists")
        {
            return Ok(());
        }
        Err(VectorStoreError::StorageError(format!(
            "Weaviate schema create HTTP {status}: {text}"
        )))
    }

    /// Builds the class-creation body (pure function, convenient for testing).
    fn build_schema_body(config: &WeaviateConfig) -> Value {
        json!({
            "class": config.class.as_str(),
            "description": "langchainrust vector store objects",
            "vectorizer": "none",
            "vectorIndexConfig": { "distance": "cosine" },
            "properties": [
                { "name": CONTENT_PROPERTY, "dataType": ["text"] },
                {
                    "name": NAMESPACE_PROPERTY,
                    "dataType": ["text"],
                    "indexFilterable": true,
                    "indexSearchable": false
                },
                {
                    "name": DOC_ID_PROPERTY,
                    "dataType": ["text"],
                    "indexFilterable": true,
                    "indexSearchable": false
                },
                {
                    "name": METADATA_PROPERTY,
                    "dataType": ["text"],
                    "indexFilterable": false,
                    "indexSearchable": false
                }
            ]
        })
    }

    /// Derives the Weaviate object UUID for a logical `(namespace, id)` pair.
    ///
    /// The namespace is part of the UUID input, so the same logical id in two
    /// namespaces is two distinct objects.
    fn object_uuid(namespace: &str, id: &str) -> String {
        let key = namespaced_storage_key(namespace, id);
        uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_OID, key.as_bytes()).to_string()
    }

    /// Builds a `/v1/batch/objects` create payload.
    fn build_batch_body(
        config: &WeaviateConfig,
        documents: &[Document],
        embeddings: &[Vec<f32>],
        ids: &[String],
        namespace: &str,
    ) -> Result<Value, VectorStoreError> {
        if documents.len() != embeddings.len() || documents.len() != ids.len() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate batch shape mismatch: {} documents, {} embeddings, {} ids",
                documents.len(),
                embeddings.len(),
                ids.len()
            )));
        }

        let mut objects = Vec::with_capacity(documents.len());
        for ((document, embedding), id) in documents.iter().zip(embeddings).zip(ids) {
            if embedding.len() != config.dims {
                return Err(VectorStoreError::StorageError(format!(
                    "embedding for document '{id}' has {} dimensions but class '{}' expects {}",
                    embedding.len(),
                    config.class,
                    config.dims
                )));
            }
            let metadata = serde_json::to_string(&document.metadata).map_err(|error| {
                VectorStoreError::StorageError(format!(
                    "failed to serialize metadata for document '{id}': {error}"
                ))
            })?;
            objects.push(json!({
                "class": config.class.as_str(),
                "id": Self::object_uuid(namespace, id),
                "vector": embedding,
                "properties": {
                    CONTENT_PROPERTY: document.content.as_str(),
                    NAMESPACE_PROPERTY: namespace,
                    DOC_ID_PROPERTY: id.as_str(),
                    METADATA_PROPERTY: metadata,
                }
            }));
        }
        Ok(Value::Array(objects))
    }

    /// Builds the GraphQL `nearVector` query, scoped to one namespace.
    fn build_near_vector_query(
        config: &WeaviateConfig,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Value {
        let query = format!(
            "query($v: [Float!]!, $where: WhereFilter) {{ Get {{ {class} \
             (nearVector: {{vector: $v}}, limit: {k}, where: $where) {{ \
             {content} {doc_id} {metadata} _additional {{ distance }} }} }} }}",
            class = config.class,
            content = CONTENT_PROPERTY,
            doc_id = DOC_ID_PROPERTY,
            metadata = METADATA_PROPERTY,
        );
        json!({
            "query": query,
            "variables": {
                "v": query_embedding,
                "where": {
                    "path": [NAMESPACE_PROPERTY],
                    "operator": "Equal",
                    "valueText": namespace,
                }
            }
        })
    }

    /// Builds the aggregate-count GraphQL query.
    fn build_count_query(config: &WeaviateConfig) -> Value {
        json!({
            "query": format!(
                "query {{ Aggregate {{ {} {{ meta {{ count }} }} }} }}",
                config.class
            )
        })
    }

    /// Parses a `nearVector` GraphQL response.
    fn parse_near_vector_response(
        class: &str,
        text: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let response: WeaviateGraphQlResponse = serde_json::from_str(text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Weaviate search response: {error}"
            ))
        })?;
        Self::check_graphql_errors(&response)?;

        let objects = response
            .data
            .and_then(|mut data| data.get.take())
            .and_then(|mut get| get.remove(class))
            .unwrap_or_default();

        let mut results = Vec::with_capacity(objects.len());
        for object in objects {
            let content = object.content.ok_or_else(|| {
                VectorStoreError::StorageError(
                    "Weaviate search hit is missing the content property".to_string(),
                )
            })?;
            let id = object.doc_id.ok_or_else(|| {
                VectorStoreError::StorageError(
                    "Weaviate search hit is missing the doc_id property".to_string(),
                )
            })?;
            let distance = object
                .additional
                .and_then(|additional| additional.distance)
                .ok_or_else(|| {
                    VectorStoreError::StorageError(
                        "Weaviate search hit is missing _additional.distance".to_string(),
                    )
                })?;
            let metadata = Self::parse_metadata_property(object.metadata.as_deref(), &id)?;
            results.push(SearchResult {
                document: Document {
                    content,
                    metadata,
                    id: Some(id),
                },
                // The class uses cosine distance; similarity = 1 - distance.
                score: (1.0 - distance) as f32,
            });
        }
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(results)
    }

    /// Parses an aggregate-count GraphQL response.
    fn parse_count_response(class: &str, text: &str) -> Result<usize, VectorStoreError> {
        let response: WeaviateGraphQlResponse = serde_json::from_str(text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Weaviate count response: {error}"
            ))
        })?;
        Self::check_graphql_errors(&response)?;
        let count = response
            .data
            .and_then(|mut data| data.aggregate.take())
            .and_then(|mut aggregate| aggregate.remove(class))
            .and_then(|items| items.into_iter().next())
            .and_then(|item| item.meta)
            .map(|meta| meta.count as usize)
            .unwrap_or(0);
        Ok(count)
    }

    fn check_graphql_errors(response: &WeaviateGraphQlResponse) -> Result<(), VectorStoreError> {
        let Some(errors) = response.errors.as_ref().filter(|errors| !errors.is_empty()) else {
            return Ok(());
        };
        let detail = serde_json::to_string(errors)
            .unwrap_or_else(|_| "<unserializable GraphQL errors>".to_string());
        Err(VectorStoreError::StorageError(format!(
            "Weaviate GraphQL returned errors: {detail}"
        )))
    }

    /// Parses the JSON-text `metadata` property.
    ///
    /// `None` and an empty string mean "no metadata"; a malformed value is an
    /// error instead of being discarded.
    fn parse_metadata_property(
        raw: Option<&str>,
        id: &str,
    ) -> Result<HashMap<String, Value>, VectorStoreError> {
        match raw {
            None | Some("") => Ok(HashMap::new()),
            Some(text) => serde_json::from_str(text).map_err(|error| {
                VectorStoreError::StorageError(format!(
                    "failed to parse metadata for document '{id}': {error}"
                ))
            }),
        }
    }

    /// Converts a Weaviate object into a [`Document`].
    fn object_to_document(
        object: WeaviateObject,
        fallback_id: &str,
    ) -> Result<Document, VectorStoreError> {
        let WeaviateObject {
            id: object_id,
            properties,
            ..
        } = object;
        let properties = properties.unwrap_or_default();
        let content = properties
            .get(CONTENT_PROPERTY)
            .and_then(Value::as_str)
            .ok_or_else(|| {
                VectorStoreError::StorageError(
                    "Weaviate object is missing the content property".to_string(),
                )
            })?
            .to_string();
        let id = properties
            .get(DOC_ID_PROPERTY)
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                log::warn!(
                    "Weaviate object {} has no doc_id property; using the object UUID as the id",
                    object_id
                );
                if object_id.is_empty() {
                    fallback_id.to_string()
                } else {
                    object_id
                }
            });
        let metadata_raw = properties.get(METADATA_PROPERTY).and_then(Value::as_str);
        let metadata = Self::parse_metadata_property(metadata_raw, &id)?;
        Ok(Document {
            content,
            metadata,
            id: Some(id),
        })
    }

    /// Fails loudly when a batch create reports per-object failures.
    fn check_batch_response(text: &str) -> Result<(), VectorStoreError> {
        let items: Vec<WeaviateBatchItem> = serde_json::from_str(text).map_err(|error| {
            VectorStoreError::StorageError(format!(
                "failed to parse Weaviate batch response: {error}"
            ))
        })?;
        let mut failures = Vec::new();
        for item in items {
            let status = item
                .result
                .as_ref()
                .map(|result| result.status.as_str())
                .unwrap_or("");
            if status == "SUCCESS" && item.errors.is_none() {
                continue;
            }
            let detail = item
                .errors
                .as_ref()
                .or_else(|| {
                    item.result
                        .as_ref()
                        .and_then(|result| result.errors.as_ref())
                })
                .map(|error| error.to_string())
                .unwrap_or_else(|| {
                    if status.is_empty() {
                        "no status reported".to_string()
                    } else {
                        status.to_string()
                    }
                });
            let id = item.id.unwrap_or_else(|| "<unknown>".to_string());
            failures.push(format!("{id}: {detail}"));
        }
        if failures.is_empty() {
            return Ok(());
        }
        Err(VectorStoreError::StorageError(format!(
            "Weaviate batch reported {} failure(s): {}",
            failures.len(),
            failures
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ")
        )))
    }

    /// Writes a batch into one namespace.
    async fn write_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        let ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        for (document, id) in documents.iter().zip(&ids) {
            if document.id.is_some() {
                // Without this, a default-namespace id containing U+001F could
                // hash to the same backend object as another tenant's key.
                validate_document_id(id)?;
            }
        }
        if documents.is_empty() {
            return Ok(ids);
        }
        self.ensure_schema().await?;
        let body = Self::build_batch_body(&self.config, &documents, &embeddings, &ids, namespace)?;
        let request = self
            .request(reqwest::Method::POST, &self.batch_objects_url())
            .json(&body);
        let (status, text) = self.send_text(request, "batch objects").await?;
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate batch objects HTTP {status}: {text}"
            )));
        }
        Self::check_batch_response(&text)?;
        Ok(ids)
    }

    /// Sends a `nearVector` query and parses the result.
    async fn search_impl(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        if k == 0 {
            return Ok(Vec::new());
        }
        self.ensure_schema().await?;
        let body = Self::build_near_vector_query(&self.config, query_embedding, k, namespace);
        let request = self
            .request(reqwest::Method::POST, &self.graphql_url())
            .json(&body);
        let (status, text) = self.send_text(request, "nearVector search").await?;
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate nearVector search HTTP {status}: {text}"
            )));
        }
        Self::parse_near_vector_response(&self.config.class, &text)
    }
}

#[async_trait]
impl VectorStore for WeaviateVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        self.write_documents(documents, embeddings, "").await
    }

    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        self.write_documents(documents, embeddings, namespace).await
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
        // objects: Weaviate's create-by-id fails on an existing id, so the old
        // strategy deleted first and a wrong-dimension batch then left the
        // tenant with neither version.
        let ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        for (document, id) in documents.iter().zip(&ids) {
            if document.id.is_some() {
                validate_document_id(id)?;
            }
        }
        Self::build_batch_body(&self.config, &documents, &embeddings, &ids, namespace)?;
        // Weaviate create-by-id fails when the object already exists, so an
        // idempotent write deletes the previous objects first (the same
        // strategy as the trait's default `upsert_documents`).
        for document in &documents {
            let Some(id) = &document.id else {
                continue;
            };
            match self.delete_in_namespace(id, namespace).await {
                Ok(()) | Err(VectorStoreError::DocumentNotFound(_)) => {}
                Err(error) => return Err(error),
            }
        }
        self.write_documents(documents, embeddings, namespace).await
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        self.search_impl(query_embedding, k, "").await
    }

    async fn search_in_namespace(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        validate_namespace(namespace)?;
        self.search_impl(query_embedding, k, namespace).await
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        self.ensure_schema().await?;
        let object_uuid = Self::object_uuid("", id);
        let url = format!("{}?include=vector", self.object_url(&object_uuid));
        let request = self.request(reqwest::Method::GET, &url);
        let (status, text) = self.send_text(request, "get object").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate get object HTTP {status}: {text}"
            )));
        }
        let object: WeaviateObject = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!("failed to parse Weaviate object: {error}"))
        })?;
        Ok(Some(Self::object_to_document(object, id)?))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        self.ensure_schema().await?;
        let object_uuid = Self::object_uuid("", id);
        let url = format!("{}?include=vector", self.object_url(&object_uuid));
        let request = self.request(reqwest::Method::GET, &url);
        let (status, text) = self.send_text(request, "get vector").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate get vector HTTP {status}: {text}"
            )));
        }
        let object: WeaviateObject = serde_json::from_str(&text).map_err(|error| {
            VectorStoreError::StorageError(format!("failed to parse Weaviate object: {error}"))
        })?;
        Ok(object.vector)
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        self.ensure_schema().await?;
        let object_uuid = Self::object_uuid("", id);
        let request = self.request(reqwest::Method::DELETE, &self.object_url(&object_uuid));
        let (status, text) = self.send_text(request, "delete object").await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(VectorStoreError::DocumentNotFound(id.to_string()));
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate delete object HTTP {status}: {text}"
            )));
        }
        Ok(())
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        self.ensure_schema().await?;
        let object_uuid = Self::object_uuid(namespace, id);
        let request = self.request(reqwest::Method::DELETE, &self.object_url(&object_uuid));
        let (status, text) = self
            .send_text(request, "delete object in namespace")
            .await?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(VectorStoreError::DocumentNotFound(format!(
                "{id} (namespace '{namespace}')"
            )));
        }
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate namespace delete HTTP {status}: {text}"
            )));
        }
        Ok(())
    }

    async fn count(&self) -> usize {
        if let Err(error) = Self::validate_config(&self.config) {
            log::warn!("Weaviate count configuration error: {error}");
            return 0;
        }
        let body = Self::build_count_query(&self.config);
        let request = self
            .request(reqwest::Method::POST, &self.graphql_url())
            .json(&body);
        match self.send_text(request, "aggregate count").await {
            Ok((status, text)) if status.is_success() => {
                match Self::parse_count_response(&self.config.class, &text) {
                    Ok(count) => count,
                    Err(error) => {
                        log::warn!("Weaviate count parse failed: {error}");
                        0
                    }
                }
            }
            Ok((status, text)) => {
                log::warn!("Weaviate count HTTP {status}: {text}");
                0
            }
            Err(error) => {
                log::warn!("Weaviate count request failed: {error}");
                0
            }
        }
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        self.ensure_schema().await?;
        let body = json!({ "match": { "class": self.config.class.as_str() } });
        let request = self
            .request(reqwest::Method::DELETE, &self.batch_objects_url())
            .json(&body);
        let (status, text) = self.send_text(request, "batch delete").await?;
        if !status.is_success() {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate batch delete HTTP {status}: {text}"
            )));
        }
        let response: WeaviateBatchDeleteResponse =
            serde_json::from_str(&text).map_err(|error| {
                VectorStoreError::StorageError(format!(
                    "failed to parse Weaviate batch delete response: {error}"
                ))
            })?;
        let results = response.results.ok_or_else(|| {
            VectorStoreError::StorageError(
                "Weaviate batch delete response is missing results".to_string(),
            )
        })?;
        if results.failed > 0 {
            return Err(VectorStoreError::StorageError(format!(
                "Weaviate batch delete failed for {} object(s): {}",
                results.failed,
                results.output.unwrap_or_default()
            )));
        }
        log::debug!(
            "Weaviate cleared {} object(s) from class {}",
            results.successful,
            self.config.class
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct WeaviateGraphQlResponse {
    #[serde(default)]
    data: Option<WeaviateGraphQlData>,
    #[serde(default)]
    errors: Option<Vec<Value>>,
}

#[derive(Debug, Default, Deserialize)]
struct WeaviateGraphQlData {
    #[serde(rename = "Get", default)]
    get: Option<HashMap<String, Vec<WeaviateGraphQlObject>>>,
    #[serde(rename = "Aggregate", default)]
    aggregate: Option<HashMap<String, Vec<WeaviateAggregateItem>>>,
}

#[derive(Debug, Default, Deserialize)]
struct WeaviateGraphQlObject {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    doc_id: Option<String>,
    #[serde(default)]
    metadata: Option<String>,
    #[serde(default, rename = "_additional")]
    additional: Option<WeaviateAdditional>,
}

#[derive(Debug, Default, Deserialize)]
struct WeaviateAdditional {
    #[serde(default)]
    distance: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct WeaviateAggregateItem {
    #[serde(default)]
    meta: Option<WeaviateAggregateMeta>,
}

#[derive(Debug, Default, Deserialize)]
struct WeaviateAggregateMeta {
    #[serde(default)]
    count: u64,
}

#[derive(Debug, Deserialize)]
struct WeaviateObject {
    #[serde(default)]
    id: String,
    #[serde(default)]
    properties: Option<HashMap<String, Value>>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct WeaviateBatchItem {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    result: Option<WeaviateBatchResult>,
    #[serde(default)]
    errors: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct WeaviateBatchResult {
    #[serde(default)]
    status: String,
    #[serde(default)]
    errors: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct WeaviateBatchDeleteResponse {
    #[serde(default)]
    results: Option<WeaviateBatchDeleteResults>,
}

#[derive(Debug, Deserialize)]
struct WeaviateBatchDeleteResults {
    #[serde(default)]
    successful: u64,
    #[serde(default)]
    failed: u64,
    #[serde(default)]
    output: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> WeaviateConfig {
        WeaviateConfig::new("http://localhost:8080/", "LcDocument", 3)
    }

    fn document(id: &str, content: &str) -> Document {
        Document::new(content).with_id(id)
    }

    /// FA-134: config debug output redacts the API key and header values.
    #[test]
    fn config_debug_redacts_api_key_and_header_values() {
        let config = WeaviateConfig::new("http://localhost:8080", "LcDocument", 3)
            .with_api_key("weaviate-api-secret")
            .with_header("Authorization", "Bearer header-secret");
        let debug = format!("{config:?}");
        assert!(!debug.contains("weaviate-api-secret"));
        assert!(!debug.contains("header-secret"));
        assert!(debug.contains("Authorization"));
        assert!(debug.contains("<set>"));
    }

    #[test]
    fn config_builders_set_fields() {
        let config = config()
            .with_api_key("secret")
            .with_header("X-OpenAI-Api-Key", "key")
            .with_headers(vec![("X-Tenant", "a")]);
        assert_eq!(config.url, "http://localhost:8080/");
        assert_eq!(config.class, "LcDocument");
        assert_eq!(config.dims, 3);
        assert_eq!(config.api_key.as_deref(), Some("secret"));
        assert_eq!(config.headers.len(), 2);
        assert_eq!(config.headers[0].0, "X-OpenAI-Api-Key");
        assert_eq!(config.headers[1].1, "a");
    }

    #[test]
    fn class_name_validation_matches_weaviate_rules() {
        assert!(WeaviateVectorStore::is_valid_class_name("LcDocument"));
        assert!(WeaviateVectorStore::is_valid_class_name("A"));
        assert!(WeaviateVectorStore::is_valid_class_name("Lc_Document_2"));
        assert!(!WeaviateVectorStore::is_valid_class_name("lcDocument"));
        assert!(!WeaviateVectorStore::is_valid_class_name("1LcDocument"));
        assert!(!WeaviateVectorStore::is_valid_class_name("Lc-Document"));
        assert!(!WeaviateVectorStore::is_valid_class_name(""));
    }

    #[test]
    fn validate_config_rejects_bad_inputs() {
        let error = WeaviateVectorStore::validate_config(&WeaviateConfig::new("", "LcDocument", 3))
            .unwrap_err();
        assert!(error.to_string().contains("URL"));

        let error =
            WeaviateVectorStore::validate_config(&WeaviateConfig::new("http://x", "LcDocument", 0))
                .unwrap_err();
        assert!(error.to_string().contains("dimension"));

        let error =
            WeaviateVectorStore::validate_config(&WeaviateConfig::new("http://x", "bad", 3))
                .unwrap_err();
        assert!(error.to_string().contains("must match"));
    }

    #[test]
    fn schema_body_uses_none_vectorizer_and_cosine() {
        let body = WeaviateVectorStore::build_schema_body(&config());
        assert_eq!(body["class"], "LcDocument");
        assert_eq!(body["vectorizer"], "none");
        assert_eq!(body["vectorIndexConfig"]["distance"], "cosine");
        let properties = body["properties"].as_array().unwrap();
        let names: Vec<&str> = properties
            .iter()
            .map(|property| property["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                CONTENT_PROPERTY,
                NAMESPACE_PROPERTY,
                DOC_ID_PROPERTY,
                METADATA_PROPERTY
            ]
        );
        assert_eq!(properties[0]["dataType"][0], "text");
    }

    #[test]
    fn object_uuid_is_deterministic_and_namespace_specific() {
        let first = WeaviateVectorStore::object_uuid("tenant-a", "doc-1");
        let same = WeaviateVectorStore::object_uuid("tenant-a", "doc-1");
        let other_namespace = WeaviateVectorStore::object_uuid("tenant-b", "doc-1");
        let default_namespace = WeaviateVectorStore::object_uuid("", "doc-1");

        assert_eq!(first, same);
        assert_ne!(first, other_namespace);
        assert_ne!(first, default_namespace);
        assert_eq!(first.len(), 36);
        assert!(uuid::Uuid::parse_str(&first).is_ok());
    }

    #[test]
    fn batch_body_contains_class_uuid_properties_and_vector() {
        let documents = vec![document("d1", "rust doc").with_metadata("lang", "rust")];
        let embeddings = vec![vec![1.0, 0.0, 0.0]];
        let ids = vec!["d1".to_string()];
        let body =
            WeaviateVectorStore::build_batch_body(&config(), &documents, &embeddings, &ids, "")
                .unwrap();
        let objects = body.as_array().unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0]["class"], "LcDocument");
        assert_eq!(objects[0]["id"], WeaviateVectorStore::object_uuid("", "d1"));
        assert_eq!(objects[0]["properties"][CONTENT_PROPERTY], "rust doc");
        assert_eq!(objects[0]["properties"][NAMESPACE_PROPERTY], "");
        assert_eq!(objects[0]["properties"][DOC_ID_PROPERTY], "d1");
        let metadata: Value = serde_json::from_str(
            objects[0]["properties"][METADATA_PROPERTY]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metadata["lang"], "rust");
        assert_eq!(objects[0]["vector"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn batch_body_uses_namespace_for_property_and_uuid() {
        let body = WeaviateVectorStore::build_batch_body(
            &config(),
            &[document("d1", "text")],
            &[vec![1.0, 0.0, 0.0]],
            &["d1".to_string()],
            "tenant-a",
        )
        .unwrap();
        assert_eq!(body[0]["properties"][NAMESPACE_PROPERTY], "tenant-a");
        assert_eq!(
            body[0]["id"],
            WeaviateVectorStore::object_uuid("tenant-a", "d1")
        );
    }

    #[test]
    fn batch_body_rejects_shape_and_dimension_mismatch() {
        let error = WeaviateVectorStore::build_batch_body(
            &config(),
            &[document("d1", "text")],
            &[],
            &["d1".to_string()],
            "",
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("shape mismatch"),
            "message: {error}"
        );

        let error = WeaviateVectorStore::build_batch_body(
            &config(),
            &[document("d1", "text")],
            &[vec![1.0, 0.0]],
            &["d1".to_string()],
            "",
        )
        .unwrap_err();
        assert!(error.to_string().contains("dimensions"), "message: {error}");
    }

    #[test]
    fn near_vector_query_is_namespace_scoped() {
        let body = WeaviateVectorStore::build_near_vector_query(
            &config(),
            &[0.1, 0.2, 0.3],
            4,
            "tenant-a",
        );
        let query = body["query"].as_str().unwrap();
        assert!(query.contains("Get { LcDocument"));
        assert!(query.contains("nearVector: {vector: $v}"));
        assert!(query.contains("limit: 4"));
        assert!(query.contains("_additional { distance }"));
        assert!((body["variables"]["v"][0].as_f64().unwrap() as f32 - 0.1).abs() < f32::EPSILON);
        assert_eq!(body["variables"]["where"]["path"][0], NAMESPACE_PROPERTY);
        assert_eq!(body["variables"]["where"]["operator"], "Equal");
        assert_eq!(body["variables"]["where"]["valueText"], "tenant-a");
    }

    #[test]
    fn count_query_selects_aggregate_meta_count() {
        let body = WeaviateVectorStore::build_count_query(&config());
        assert_eq!(
            body["query"],
            "query { Aggregate { LcDocument { meta { count } } } }"
        );
    }

    #[test]
    fn parse_near_vector_response_maps_distance_to_similarity() {
        let text = json!({
            "data": {
                "Get": {
                    "LcDocument": [
                        {
                            "content": "far",
                            "doc_id": "d2",
                            "metadata": "{}",
                            "_additional": { "distance": 0.8 }
                        },
                        {
                            "content": "near",
                            "doc_id": "d1",
                            "metadata": "{\"lang\":\"rust\"}",
                            "_additional": { "distance": 0.1 }
                        }
                    ]
                }
            }
        })
        .to_string();
        let results = WeaviateVectorStore::parse_near_vector_response("LcDocument", &text).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].document.id.as_deref(), Some("d1"));
        assert!((results[0].score - 0.9).abs() < 1e-6);
        assert_eq!(results[0].document.metadata["lang"], "rust");
        assert_eq!(results[1].document.id.as_deref(), Some("d2"));
        assert!((results[1].score - 0.2).abs() < 1e-6);
    }

    #[test]
    fn parse_near_vector_response_surfaces_graphql_errors() {
        let text = json!({
            "errors": [{ "message": "class not found" }]
        })
        .to_string();
        let error =
            WeaviateVectorStore::parse_near_vector_response("LcDocument", &text).unwrap_err();
        assert!(
            error.to_string().contains("class not found"),
            "message: {error}"
        );
    }

    #[test]
    fn parse_near_vector_response_rejects_missing_distance() {
        let text = json!({
            "data": {
                "Get": {
                    "LcDocument": [
                        { "content": "x", "doc_id": "d1", "metadata": "{}" }
                    ]
                }
            }
        })
        .to_string();
        let error =
            WeaviateVectorStore::parse_near_vector_response("LcDocument", &text).unwrap_err();
        assert!(
            error.to_string().contains("_additional.distance"),
            "message: {error}"
        );
    }

    #[test]
    fn parse_count_response_reads_meta_count() {
        let text = json!({
            "data": {
                "Aggregate": { "LcDocument": [{ "meta": { "count": 7 } }] }
            }
        })
        .to_string();
        assert_eq!(
            WeaviateVectorStore::parse_count_response("LcDocument", &text).unwrap(),
            7
        );
    }

    #[test]
    fn parse_count_response_handles_empty_aggregate() {
        let text = json!({ "data": { "Aggregate": {} } }).to_string();
        assert_eq!(
            WeaviateVectorStore::parse_count_response("LcDocument", &text).unwrap(),
            0
        );
    }

    #[test]
    fn metadata_property_round_trips_and_rejects_malformed_json() {
        let mut metadata = HashMap::new();
        metadata.insert("lang".to_string(), Value::String("rust".to_string()));
        let serialized = serde_json::to_string(&metadata).unwrap();
        let parsed = WeaviateVectorStore::parse_metadata_property(Some(&serialized), "d1").unwrap();
        assert_eq!(parsed["lang"], "rust");

        assert!(WeaviateVectorStore::parse_metadata_property(None, "d1")
            .unwrap()
            .is_empty());
        let error =
            WeaviateVectorStore::parse_metadata_property(Some("{not json"), "d1").unwrap_err();
        assert!(error.to_string().contains("failed to parse metadata"));
    }

    #[test]
    fn object_to_document_reads_properties() {
        let object = WeaviateObject {
            id: WeaviateVectorStore::object_uuid("", "d1"),
            properties: Some(HashMap::from([
                (
                    CONTENT_PROPERTY.to_string(),
                    Value::String("rust doc".to_string()),
                ),
                (DOC_ID_PROPERTY.to_string(), Value::String("d1".to_string())),
                (
                    METADATA_PROPERTY.to_string(),
                    Value::String("{\"lang\":\"rust\"}".to_string()),
                ),
            ])),
            vector: Some(vec![1.0, 0.0, 0.0]),
        };
        let document = WeaviateVectorStore::object_to_document(object, "fallback").unwrap();
        assert_eq!(document.id.as_deref(), Some("d1"));
        assert_eq!(document.content, "rust doc");
        assert_eq!(document.metadata["lang"], "rust");
    }

    #[test]
    fn batch_response_detects_failures() {
        let ok = json!([
            { "id": "u1", "result": { "status": "SUCCESS" } }
        ])
        .to_string();
        assert!(WeaviateVectorStore::check_batch_response(&ok).is_ok());

        let failed = json!([
            {
                "id": "u1",
                "result": {
                    "status": "FAILED",
                    "errors": { "error": [{ "message": "id already exists" }] }
                }
            }
        ])
        .to_string();
        let error = WeaviateVectorStore::check_batch_response(&failed).unwrap_err();
        assert!(
            error.to_string().contains("id already exists"),
            "message: {error}"
        );
    }

    #[test]
    fn urls_are_built_and_path_segments_encoded() {
        let store = WeaviateVectorStore::new(config());
        assert_eq!(store.schema_url(), "http://localhost:8080/v1/schema");
        assert_eq!(
            store.schema_class_url(),
            "http://localhost:8080/v1/schema/LcDocument"
        );
        assert_eq!(
            store.batch_objects_url(),
            "http://localhost:8080/v1/batch/objects"
        );
        assert_eq!(store.graphql_url(), "http://localhost:8080/v1/graphql");
        assert_eq!(
            store.object_url("550e8400-e29b-41d4-a716-446655440000"),
            "http://localhost:8080/v1/objects/LcDocument/550e8400-e29b-41d4-a716-446655440000"
        );
    }
}
