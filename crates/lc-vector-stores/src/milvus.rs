//! Milvus vector store (D5) over the Milvus v2 REST API.
//!
//! A collection is created on first write with the quick-create schema:
//! `id` (VarChar primary key), `vector` (the configured dimension), and dynamic
//! fields for `content` / metadata. Searches return `content` and `metadata`.
//!
//! Scores are Milvus distances: with the default `COSINE` metric, higher means
//! more similar. With `L2`, lower means more similar — callers that fuse
//! multiple backends should account for that.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use lc_core::http::HttpClient;
use lc_shared::Document;

use crate::{SearchResult, VectorStore, VectorStoreError};

/// Milvus connection configuration.
#[derive(Clone)]
pub struct MilvusConfig {
    /// Base URL, e.g. `http://127.0.0.1:19530`.
    pub url: String,
    /// Optional API token (Zilliz Cloud / auth-enabled Milvus).
    pub token: Option<String>,
    /// Collection name.
    pub collection: String,
    /// Vector dimension.
    pub dimension: usize,
    /// Metric type (`COSINE`, `L2`, `IP`).
    pub metric_type: String,
}

impl std::fmt::Debug for MilvusConfig {
    /// FA-134: never print the API token; only whether one is configured.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MilvusConfig")
            .field("url", &self.url)
            .field("token", &crate::redacted_secret(self.token.is_some()))
            .field("collection", &self.collection)
            .field("dimension", &self.dimension)
            .field("metric_type", &self.metric_type)
            .finish()
    }
}

impl MilvusConfig {
    /// Creates a config with `COSINE`.
    pub fn new(url: impl Into<String>, collection: impl Into<String>, dimension: usize) -> Self {
        Self {
            url: url.into().trim_end_matches('/').to_string(),
            token: None,
            collection: collection.into(),
            dimension,
            metric_type: "COSINE".to_string(),
        }
    }

    /// Sets the API token.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Sets the metric type.
    pub fn with_metric_type(mut self, metric_type: impl Into<String>) -> Self {
        self.metric_type = metric_type.into();
        self
    }
}

/// Milvus store.
pub struct MilvusVectorStore {
    config: MilvusConfig,
    http: Arc<HttpClient>,
}

impl std::fmt::Debug for MilvusVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MilvusVectorStore")
            .field("url", &self.config.url)
            .field("collection", &self.config.collection)
            .field("dimension", &self.config.dimension)
            .finish()
    }
}

impl MilvusVectorStore {
    /// Builds the client. The collection is created lazily on first write.
    pub fn new(config: MilvusConfig) -> Result<Self, VectorStoreError> {
        let mut builder =
            HttpClient::api().timeouts(Duration::from_secs(10), Duration::from_secs(60));
        if let Some(token) = &config.token {
            builder = builder.bearer(token.clone());
        }
        let http = builder
            .build()
            .map_err(|e| VectorStoreError::StorageError(format!("Milvus HTTP client: {e}")))?;
        Ok(Self {
            config,
            http: Arc::new(http),
        })
    }

    /// Creates the collection when it does not exist yet.
    pub async fn ensure_collection(&self) -> Result<(), VectorStoreError> {
        let has_url = format!("{}/v2/vectordb/collections/has", self.config.url);
        let has = self
            .http
            .post_json_with(
                &has_url,
                &serde_json::json!({"collectionName": self.config.collection}),
                Default::default(),
            )
            .await
            .map_err(|e| self.map_http("Milvus has-collection", e))?;
        let has_json: serde_json::Value = serde_json::from_str(&has.body)
            .map_err(|e| VectorStoreError::StorageError(format!("Milvus has parse: {e}")))?;
        if has_json
            .pointer("/data/has")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            return Ok(());
        }

        let url = format!("{}/v2/vectordb/collections/create", self.config.url);
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "dimension": self.config.dimension,
            "metricType": self.config.metric_type,
            "primaryFieldName": "id",
            "vectorFieldName": "vector",
            "idType": "VarChar",
            "maxLength": 512,
            "enableDynamicField": true,
        });
        let response = self
            .http
            .post_json_with(&url, &body, Default::default())
            .await
            .map_err(|e| self.map_http("Milvus create-collection", e))?;
        check_milvus(&response.body)?;
        Ok(())
    }

    fn map_http(&self, what: &str, error: lc_core::http::HttpError) -> VectorStoreError {
        VectorStoreError::StorageError(format!("{what}: {error}"))
    }

    async fn post(
        &self,
        path: &str,
        body: &serde_json::Value,
        what: &str,
    ) -> Result<serde_json::Value, VectorStoreError> {
        let url = format!("{}/v2/vectordb/{path}", self.config.url);
        let response = self
            .http
            .post_json_with(&url, body, Default::default())
            .await
            .map_err(|e| self.map_http(what, e))?;
        check_milvus(&response.body)
    }
}

fn check_milvus(body: &str) -> Result<serde_json::Value, VectorStoreError> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| VectorStoreError::StorageError(format!("Milvus response parse: {e}")))?;
    let code = value
        .get("code")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);
    if code != 0 {
        let message = value
            .get("message")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown Milvus error");
        return Err(VectorStoreError::StorageError(format!(
            "Milvus error {code}: {message}"
        )));
    }
    Ok(value)
}

/// Escapes a document id for a Milvus string filter.
pub fn escape_filter_id(id: &str) -> String {
    id.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Builds the insert body.
pub fn build_insert_body(
    collection: &str,
    documents: &[Document],
    embeddings: &[Vec<f32>],
    ids: &[String],
) -> serde_json::Value {
    let data: Vec<serde_json::Value> = documents
        .iter()
        .zip(embeddings)
        .zip(ids)
        .map(|((document, vector), id)| {
            serde_json::json!({
                "id": id,
                "vector": vector,
                "content": document.content,
                "metadata": document.metadata,
            })
        })
        .collect();
    serde_json::json!({"collectionName": collection, "data": data})
}

/// Builds the search body.
pub fn build_search_body(collection: &str, vector: &[f32], k: usize) -> serde_json::Value {
    serde_json::json!({
        "collectionName": collection,
        "data": [vector],
        "annsField": "vector",
        "limit": k,
        "outputFields": ["content", "metadata"],
    })
}

/// Parses a search response into scored results.
pub fn parse_search_response(value: &serde_json::Value) -> Vec<SearchResult> {
    let Some(hits) = value.get("data").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    hits.iter()
        .filter_map(|hit| {
            let entity = hit.get("entity").unwrap_or(hit);
            let id = hit
                .get("id")
                .or_else(|| entity.get("id"))
                .and_then(|value| match value {
                    serde_json::Value::String(id) => Some(id.clone()),
                    other => other.as_i64().map(|n| n.to_string()),
                })?;
            let score = hit
                .get("distance")
                .or_else(|| hit.get("score"))
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0) as f32;
            let content = entity
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            let metadata = entity
                .get("metadata")
                .and_then(serde_json::Value::as_object)
                .map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default();
            Some(SearchResult {
                document: Document {
                    content,
                    metadata,
                    id: Some(id),
                },
                score,
            })
        })
        .collect()
}

#[async_trait]
impl VectorStore for MilvusVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        self.ensure_collection().await?;
        let ids: Vec<String> = documents
            .iter()
            .map(|document| {
                document
                    .id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        let body = build_insert_body(&self.config.collection, &documents, &embeddings, &ids);
        self.post("entities/insert", &body, "Milvus insert").await?;
        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let body = build_search_body(&self.config.collection, query_embedding, k);
        let response = self.post("entities/search", &body, "Milvus search").await?;
        Ok(parse_search_response(&response))
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "filter": format!("id == \"{}\"", escape_filter_id(id)),
            "outputFields": ["id", "content", "metadata"],
        });
        let response = self.post("entities/query", &body, "Milvus query").await?;
        let Some(row) = response
            .get("data")
            .and_then(serde_json::Value::as_array)
            .and_then(|rows| rows.first())
        else {
            return Ok(None);
        };
        Ok(Some(Document {
            content: row
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string(),
            metadata: row
                .get("metadata")
                .and_then(serde_json::Value::as_object)
                .map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default(),
            id: Some(id.to_string()),
        }))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "filter": format!("id == \"{}\"", escape_filter_id(id)),
            "outputFields": ["vector"],
        });
        let response = self.post("entities/query", &body, "Milvus query").await?;
        let vector = response
            .get("data")
            .and_then(serde_json::Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(|row| row.get("vector"))
            .and_then(serde_json::Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(serde_json::Value::as_f64)
                    .map(|value| value as f32)
                    .collect()
            });
        Ok(vector)
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "filter": format!("id == \"{}\"", escape_filter_id(id)),
        });
        self.post("entities/delete", &body, "Milvus delete").await?;
        Ok(())
    }

    async fn count(&self) -> usize {
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "filter": "",
            "outputFields": ["count(*)"],
        });
        let Ok(response) = self.post("entities/query", &body, "Milvus count").await else {
            return 0;
        };
        response
            .get("data")
            .and_then(serde_json::Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(|row| row.get("count(*)"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        let body = serde_json::json!({
            "collectionName": self.config.collection,
            "filter": "id != \"\"",
        });
        self.post("entities/delete", &body, "Milvus clear").await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// FA-134: logging a config must not emit the API token.
    #[test]
    fn config_debug_redacts_token() {
        let config = MilvusConfig::new("http://localhost:19530", "docs", 8)
            .with_token("milvus-super-secret");
        let debug = format!("{config:?}");
        assert!(!debug.contains("milvus-super-secret"));
        assert!(debug.contains("<set>"));
        assert!(debug.contains("http://localhost:19530"));
    }

    #[test]
    fn insert_and_search_bodies_are_shaped_for_milvus() {
        let documents = vec![Document::new("rust").with_id("d1")];
        let body = build_insert_body("docs", &documents, &[vec![0.1, 0.2]], &["d1".into()]);
        assert_eq!(body["collectionName"], "docs");
        assert_eq!(body["data"][0]["id"], "d1");
        assert_eq!(body["data"][0]["content"], "rust");

        let search = build_search_body("docs", &[0.1, 0.2], 3);
        assert_eq!(search["annsField"], "vector");
        assert_eq!(search["limit"], 3);
    }

    #[test]
    fn parses_flat_and_entity_search_hits() {
        let response = json!({
            "code": 0,
            "data": [
                {"id":"a","distance":0.9,"content":"alpha","metadata":{"k":1}},
                {"id":"b","distance":0.5,"entity":{"content":"beta","metadata":{}}}
            ]
        });
        let results = parse_search_response(&response);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].document.id.as_deref(), Some("a"));
        assert_eq!(results[0].score, 0.9);
        assert_eq!(results[1].document.content, "beta");
    }

    #[test]
    fn error_codes_surface() {
        let error = check_milvus(r#"{"code":1100,"message":"collection not found"}"#).unwrap_err();
        assert!(error.to_string().contains("collection not found"));
        assert!(check_milvus(r#"{"code":0,"data":[]}"#).is_ok());
    }

    #[test]
    fn ids_are_escaped_for_filters() {
        assert_eq!(escape_filter_id(r#"a"b\c"#), r#"a\"b\\c"#);
    }
}
