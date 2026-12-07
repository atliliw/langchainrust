//! Pinecone vector store (HTTP API)

use std::collections::HashMap;

use async_trait::async_trait;
use lc_core::http::{HttpClient, RequestOptions};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    encode_path_segment, Document, Embeddings, FilterOp, MetadataFilter, SearchResult, VectorStore,
    VectorStoreError,
};

/// Upper bound on each vector's serialized metadata, per the Pinecone REST API
/// ("metadata": each vector's metadata is limited to 40 KiB).
const PINECONE_METADATA_MAX_BYTES: usize = 40 * 1024;

/// Reserved metadata field holding the document body.
///
/// Storing the body here (instead of the caller-visible `content` key) keeps a
/// caller metadata entry named `content` from shadowing the document text on
/// read-back. The field is stripped from the metadata returned to callers.
const PINECONE_CONTENT_FIELD: &str = "_lc_content";

/// Splits the reserved body field out of stored metadata.
///
/// Reads `_lc_content` first, falling back to legacy `content` for vectors
/// written before the reserved field existed, and removes the internal field
/// from the caller-visible metadata.
fn take_document_body(mut metadata: HashMap<String, Value>) -> (String, HashMap<String, Value>) {
    let content = metadata
        .remove(PINECONE_CONTENT_FIELD)
        // Legacy vectors stored the body under `content`.
        .or_else(|| metadata.get("content").cloned())
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_default();
    (content, metadata)
}

/// Pinecone vector store client
pub struct PineconeStore {
    api_key: String,
    host: String,
    http: HttpClient,
    /// Optional Pinecone namespace scoping every read/write.
    namespace: Option<String>,
}

impl PineconeStore {
    /// Create a Pinecone client.
    ///
    /// `host` format: `https://{index-name}.svc.{environment}.pinecone.io`
    pub fn new(api_key: impl Into<String>, host: impl Into<String>) -> Self {
        let http = HttpClient::api()
            .build()
            .expect("build pinecone http client");
        Self {
            api_key: api_key.into(),
            host: host.into(),
            http,
            namespace: None,
        }
    }

    /// Scopes every operation to a Pinecone namespace.
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = Some(namespace.into());
        self
    }

    /// The configured namespace, if any.
    pub fn namespace(&self) -> Option<&str> {
        self.namespace.as_deref()
    }

    /// Adds the namespace to a request body when configured.
    fn apply_namespace(&self, mut body: serde_json::Value) -> serde_json::Value {
        if let Some(namespace) = &self.namespace {
            if let Some(map) = body.as_object_mut() {
                map.insert(
                    "namespace".to_string(),
                    serde_json::Value::String(namespace.clone()),
                );
            }
        }
        body
    }

    /// Per-request options: Pinecone authenticates via the `Api-Key` header.
    fn request_options(&self) -> RequestOptions {
        let mut opts = RequestOptions::new();
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&self.api_key) {
            opts = opts.header(reqwest::header::HeaderName::from_static("api-key"), v);
        }
        opts
    }

    /// Maps unified-layer errors onto [`VectorStoreError`], keeping a
    /// non-2xx status body readable for diagnostics.
    fn map_http_error(prefix: &str, err: lc_core::http::HttpError) -> VectorStoreError {
        let msg = match err {
            lc_core::http::HttpError::Status { status, body }
            | lc_core::http::HttpError::Api(lc_core::http::ApiError { status, body, .. }) => {
                format!("HTTP {status}: {body}")
            }
            other => other.to_string(),
        };
        VectorStoreError::ConnectionError(format!("{prefix}: {msg}"))
    }

    /// Build the upsert request body, storing each document's text in the
    /// reserved `_lc_content` metadata field and failing loudly
    /// when a vector's metadata exceeds the 40 KiB cap.
    ///
    /// 0.25.0 B3: read-back paths recover the document text from the reserved
    /// field ([`PineconeStore::query`]); without the injection the text is
    /// silently lost on the round trip. FA-32: the body is no longer stored
    /// under `content`, so caller metadata using that key cannot shadow it.
    /// Oversized metadata is rejected here instead of surfacing as an opaque
    /// Pinecone 400 transport error.
    pub fn build_upsert_body(
        docs: &[Document],
        vectors: &[Vec<f32>],
        ids: &[String],
    ) -> Result<serde_json::Value, VectorStoreError> {
        if docs.len() != vectors.len() || docs.len() != ids.len() {
            return Err(VectorStoreError::StorageError(format!(
                "Pinecone upsert shape mismatch: {} docs, {} vectors, {} ids",
                docs.len(),
                vectors.len(),
                ids.len()
            )));
        }
        let mut vectors_json: Vec<serde_json::Value> = Vec::with_capacity(docs.len());
        for (i, (doc, id)) in docs.iter().zip(ids.iter()).enumerate() {
            // Store the body under the reserved field; caller metadata
            // (including a `content` key) is preserved unchanged.
            let mut metadata = doc.metadata.clone();
            metadata.remove(PINECONE_CONTENT_FIELD);
            metadata.insert(
                PINECONE_CONTENT_FIELD.to_string(),
                Value::from(doc.content.clone()),
            );
            let metadata_bytes = serde_json::to_vec(&metadata)
                .map_err(|e| {
                    VectorStoreError::StorageError(format!(
                        "failed to serialize Pinecone metadata: {e}"
                    ))
                })?
                .len();
            if metadata_bytes > PINECONE_METADATA_MAX_BYTES {
                return Err(VectorStoreError::StorageError(format!(
                    "vector metadata exceeds the 40 KiB limit ({metadata_bytes} bytes); \
                     refusing to upsert id {id}"
                )));
            }
            vectors_json.push(serde_json::json!({
                "id": id,
                "values": &vectors[i],
                "metadata": metadata,
            }));
        }
        Ok(serde_json::json!({ "vectors": vectors_json }))
    }

    /// Build query request body (pure function, convenient for testing).
    pub fn build_query_body(query_vec: &[f32], top_k: usize) -> serde_json::Value {
        serde_json::json!({
            "vector": query_vec,
            "topK": top_k,
            "includeMetadata": true,
        })
    }

    /// Build query request body with a metadata filter (pure function, convenient for testing).
    ///
    /// S3: extends [`build_query_body`](Self::build_query_body) with a Pinecone `filter` field,
    /// where [`filter_to_pinecone`] translates [`MetadataFilter`] → Pinecone query syntax
    /// (field name → `$op` value, combinations via `$and`/`$or`).
    pub fn build_query_body_filtered(
        query_vec: &[f32],
        top_k: usize,
        filter: &MetadataFilter,
    ) -> serde_json::Value {
        let mut body = Self::build_query_body(query_vec, top_k);
        body["filter"] = filter_to_pinecone(filter);
        body
    }

    /// Upsert documents (auto-embed).
    pub async fn upsert(
        &self,
        docs: &[Document],
        embeddings: &dyn Embeddings,
    ) -> Result<(), VectorStoreError> {
        let texts: Vec<&str> = docs.iter().map(|d| d.content.as_str()).collect();
        let vectors = embeddings
            .embed_documents(&texts)
            .await
            .map_err(|e| VectorStoreError::EmbeddingError(e.to_string()))?;
        let ids: Vec<String> = docs
            .iter()
            .map(|d| {
                d.id.clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();
        let body = self.apply_namespace(Self::build_upsert_body(docs, &vectors, &ids)?);
        let url = format!("{}/vectors/upsert", self.host);
        self.http
            .post_json_with(&url, &body, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone upsert error", e))?;
        Ok(())
    }

    /// Fetches one vector by id through Pinecone's data-plane `fetch` endpoint.
    ///
    /// The REST operation is `GET /vectors/fetch?ids=...&namespace=...`
    /// (form-style repeated `ids` parameters), not a POST with a JSON body.
    ///
    /// Backs [`VectorStore::get_document`]/[`VectorStore::get_embedding`], which
    /// the late-chunking ingest pre-check uses to refuse overwriting an id that
    /// belongs to an unrelated document. An empty `vectors` map means the id
    /// does not exist; a malformed response is an error, never "not found".
    async fn fetch_vector(&self, id: &str) -> Result<Option<FetchedVector>, VectorStoreError> {
        let mut url = format!(
            "{}/vectors/fetch?ids={}",
            self.host,
            encode_path_segment(id)
        );
        if let Some(namespace) = &self.namespace {
            url.push_str("&namespace=");
            url.push_str(&encode_path_segment(namespace));
        }
        let response = self
            .http
            .get_with(&url, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone fetch error", e))?;
        let mut parsed: FetchResponse = serde_json::from_str(&response.body).map_err(|e| {
            VectorStoreError::StorageError(format!("failed to parse Pinecone fetch response: {e}"))
        })?;
        Ok(parsed.vectors.remove(id))
    }

    /// Query similar documents.
    pub async fn query(
        &self,
        query_vec: Vec<f32>,
        top_k: usize,
    ) -> Result<Vec<Document>, VectorStoreError> {
        let body = self.apply_namespace(Self::build_query_body(&query_vec, top_k));
        let url = format!("{}/query", self.host);
        let resp = self
            .http
            .post_json_with(&url, &body, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone query error", e))?;
        let query_resp: QueryResponse = serde_json::from_str(&resp.body).map_err(|e| {
            VectorStoreError::StorageError(format!("failed to parse Pinecone query: {e}"))
        })?;
        let result = query_resp
            .matches
            .into_iter()
            .map(|m| {
                let (content, metadata) = take_document_body(m.metadata.unwrap_or_default());
                Document {
                    content,
                    metadata,
                    id: Some(m.id),
                }
            })
            .collect();
        Ok(result)
    }

    /// Reads index statistics (the only reliable source for a true count).
    ///
    /// The Pinecone REST API provides `describe_index_stats`, returning `totalVectorCount`.
    pub async fn describe_index_stats(&self) -> Result<PineconeIndexStats, VectorStoreError> {
        let url = format!("{}/describe_index_stats", self.host);
        let resp = self
            .http
            .post_json_with(
                &url,
                &self.apply_namespace(serde_json::json!({})),
                self.request_options(),
            )
            .await
            .map_err(|e| Self::map_http_error("Pinecone describe_index_stats error", e))?;
        serde_json::from_str(&resp.body).map_err(|e| {
            VectorStoreError::StorageError(format!(
                "failed to parse describe_index_stats response: {e}"
            ))
        })
    }

    /// Delete by IDs.
    pub async fn delete(&self, ids: &[String]) -> Result<(), VectorStoreError> {
        let url = format!("{}/vectors/delete", self.host);
        let body = self.apply_namespace(serde_json::json!({ "ids": ids }));
        self.http
            .post_json_with(&url, &body, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone delete error", e))?;
        Ok(())
    }

    /// POSTs to `/query` and parses the result (shared by plain and filtered retrieval).
    async fn query_impl(
        &self,
        body: serde_json::Value,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let url = format!("{}/query", self.host);
        let body = self.apply_namespace(body);
        let resp = self
            .http
            .post_json_with(&url, &body, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone query HTTP error", e))?;

        let query_resp: QueryResponse = serde_json::from_str(&resp.body).map_err(|e| {
            VectorStoreError::StorageError(format!("Pinecone query parse error: {e}"))
        })?;

        Ok(query_resp
            .matches
            .into_iter()
            .map(|m| {
                let (content, metadata) = take_document_body(m.metadata.unwrap_or_default());
                let doc = Document {
                    content,
                    metadata,
                    id: Some(m.id.clone()),
                };
                SearchResult {
                    document: doc,
                    score: m.score as f32,
                }
            })
            .collect())
    }
}

/// S3: translates [`MetadataFilter`] → Pinecone `filter` syntax.
///
/// A single-field condition becomes `{ key: { "$op": value } }` (Pinecone supports
/// `$eq $ne $gt $gte $lt $lte $in $nin`); AND/OR combinations become
/// `{ "$and": [...] }` / `{ "$or": [...] }`. The types map one-to-one with [`FilterOp`],
/// with no inexpressible construct.
pub fn filter_to_pinecone(filter: &MetadataFilter) -> serde_json::Value {
    fn op_str(op: FilterOp) -> &'static str {
        match op {
            FilterOp::Eq => "$eq",
            FilterOp::Ne => "$ne",
            FilterOp::Gt => "$gt",
            FilterOp::Gte => "$gte",
            FilterOp::Lt => "$lt",
            FilterOp::Lte => "$lte",
            FilterOp::In => "$in",
            FilterOp::Nin => "$nin",
        }
    }
    match filter {
        MetadataFilter::Field { key, op, value } => {
            serde_json::json!({ key.clone(): { op_str(*op): value.clone() } })
        }
        MetadataFilter::And(filters) => {
            let items: Vec<serde_json::Value> = filters.iter().map(filter_to_pinecone).collect();
            serde_json::json!({ "$and": items })
        }
        MetadataFilter::Or(filters) => {
            let items: Vec<serde_json::Value> = filters.iter().map(filter_to_pinecone).collect();
            serde_json::json!({ "$or": items })
        }
    }
}

#[async_trait]
impl VectorStore for PineconeStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        let ids: Vec<String> = documents
            .iter()
            .map(|d| {
                d.id.clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();

        // Build upsert body keyed by the SAME ids we return to the caller (B3/fix:
        // previously `build_upsert_body` regenerated a fresh UUID for id-less docs, so
        // the returned ids did not match the stored vectors and a later delete/get by
        // the returned id hit nothing). The 40 KiB metadata cap is enforced here
        // (content injection + serialization size check).
        let body = self.apply_namespace(Self::build_upsert_body(&documents, &embeddings, &ids)?);
        let url = format!("{}/vectors/upsert", self.host);
        self.http
            .post_json_with(&url, &body, self.request_options())
            .await
            .map_err(|e| Self::map_http_error("Pinecone upsert HTTP error", e))?;

        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let body = Self::build_query_body(query_embedding, k);
        self.query_impl(body).await
    }

    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // Pinecone's write endpoint is already an upsert; skip the trait
        // default's delete-then-add round trip.
        self.add_documents(documents, embeddings).await
    }

    fn upsert_is_in_place(&self) -> bool {
        // Native upsert endpoint.
        true
    }

    /// S3: similarity search with metadata filtering — filtering is delegated to the server (native Pinecone filter syntax).
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let body = match filter {
            Some(f) => Self::build_query_body_filtered(query_embedding, k, f),
            None => Self::build_query_body(query_embedding, k),
        };
        self.query_impl(body).await
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        let Some(vector) = self.fetch_vector(id).await? else {
            return Ok(None);
        };
        let metadata = vector.metadata.unwrap_or_default();
        // `build_upsert_body` stores the text in the reserved field; read it
        // back the same way `query` does and keep caller metadata intact.
        let (content, metadata) = take_document_body(metadata);
        Ok(Some(Document {
            content,
            metadata,
            id: Some(id.to_string()),
        }))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        Ok(self.fetch_vector(id).await?.map(|vector| vector.values))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        self.delete(&[id.to_string()]).await
    }

    async fn count(&self) -> usize {
        // Q4: real implementation — reads totalVectorCount via describe_index_stats, no longer hardcoded to 0.
        // the trait signature returns usize; on network failure it degrades to 0 and logs (no error raised).
        match self.describe_index_stats().await {
            Ok(stats) => stats.total_vector_count,
            Err(e) => {
                log::warn!("Pinecone count failed, treating as 0: {}", e);
                0
            }
        }
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        Err(VectorStoreError::StorageError(
            "Pinecone does not support clearing all vectors via HTTP API. Delete by namespace or IDs instead.".to_string()
        ))
    }
}

#[derive(Deserialize)]
struct QueryResponse {
    matches: Vec<QueryMatch>,
}

/// Response of the data-plane `fetch` endpoint: `vectors` is required and keyed
/// by id; an existing response for an absent id carries an explicit empty map.
#[derive(Deserialize)]
struct FetchResponse {
    vectors: HashMap<String, FetchedVector>,
}

#[derive(Deserialize)]
struct FetchedVector {
    #[serde(default)]
    values: Vec<f32>,
    #[serde(default)]
    metadata: Option<HashMap<String, Value>>,
}

#[derive(Deserialize)]
struct QueryMatch {
    id: String,
    score: f64,
    metadata: Option<HashMap<String, serde_json::Value>>,
}

/// Response of Pinecone `describe_index_stats` (only the fields we care about).
///
/// Q4: returned by [`PineconeStore::describe_index_stats`], letting callers read the true
/// total vector count; it is also the data source for [`VectorStore::count`].
#[derive(Deserialize)]
pub struct PineconeIndexStats {
    /// Total number of vectors in the index
    #[serde(default)]
    pub total_vector_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// A minimal loopback server: reads one request (headers + body) and replies
    /// with `(status, body)` chosen by `handler(path, full_request_text)` where
    /// `full_request_text` is the raw HTTP request (request line + headers + JSON
    /// body), letting tests assert on headers like `Api-Key`.
    async fn spawn_loopback(
        handler: impl Fn(&str, &str) -> (u16, String) + Send + Sync + 'static,
    ) -> String {
        use std::sync::Arc;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = handler.clone();
                tokio::spawn(async move {
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 4096];
                    let (head_end, len) = loop {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let text = String::from_utf8_lossy(&raw).to_string();
                            let len = text
                                .lines()
                                .find_map(|l| {
                                    let lower = l.to_ascii_lowercase();
                                    lower
                                        .strip_prefix("content-length:")
                                        .map(|v| v.trim().to_string())
                                })
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(0);
                            break (pos + 4, len);
                        }
                        let n = socket.read(&mut buf).await.unwrap_or(0);
                        if n == 0 {
                            break (raw.len(), 0);
                        }
                        raw.extend_from_slice(&buf[..n]);
                    };
                    while raw.len() < head_end + len {
                        let n = socket.read(&mut buf).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&buf[..n]);
                    }
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let path = text.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let (status, resp_body) = handler(&path, &text);
                    let reason = if status == 200 { "OK" } else { "Error" };
                    let head = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        resp_body.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(resp_body.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        format!("http://{}", addr)
    }

    fn doc(id: &str, content: &str) -> Document {
        Document {
            content: content.to_string(),
            metadata: HashMap::new(),
            id: Some(id.to_string()),
        }
    }

    #[test]
    fn test_build_upsert_body() {
        let docs = vec![doc("1", "hello"), doc("2", "world")];
        let vectors = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let ids = vec!["1".to_string(), "2".to_string()];
        let body = PineconeStore::build_upsert_body(&docs, &vectors, &ids).unwrap();
        let vectors_arr = body.get("vectors").unwrap().as_array().unwrap();
        assert_eq!(vectors_arr.len(), 2);
        assert_eq!(vectors_arr[0]["id"], "1");
        assert_eq!(vectors_arr[0]["values"][0], 1.0);
        // The document text is stored in the reserved body field, not `content`.
        assert_eq!(vectors_arr[0]["metadata"]["_lc_content"], "hello");
        assert!(vectors_arr[0]["metadata"].get("content").is_none());
    }

    /// The stored ids must be the caller-supplied ids; the caller generates one
    /// up front for a document without an id (so the returned ids match the
    /// stored vectors — previously the builder re-generated a fresh UUID,
    /// silently orphaning the returned ids).
    #[test]
    fn test_build_upsert_body_uses_supplied_ids() {
        let mut d = doc("", "x");
        d.id = None;
        let ids = vec![uuid::Uuid::new_v4().to_string()];
        let body = PineconeStore::build_upsert_body(&[d], &[vec![0.1]], &ids).unwrap();
        assert_eq!(body["vectors"][0]["id"], ids[0]);
    }

    #[test]
    fn test_build_upsert_body_rejects_shape_mismatch() {
        let docs = vec![doc("1", "a")];
        let ids = vec!["1".to_string(), "2".to_string()]; // too long
        let err = PineconeStore::build_upsert_body(&docs, &[vec![0.1]], &ids).unwrap_err();
        assert!(err.to_string().contains("shape mismatch"), "message: {err}");
    }

    /// FA-32: a caller-supplied `content` metadata key must not overwrite the
    /// document body; both the body and the metadata survive.
    #[test]
    fn test_build_upsert_body_preserves_caller_content_key() {
        let mut d = doc("1", "doc text");
        d.metadata
            .insert("content".to_string(), serde_json::json!("custom"));
        let body =
            PineconeStore::build_upsert_body(&[d], &[vec![1.0]], &["1".to_string()]).unwrap();
        assert_eq!(body["vectors"][0]["metadata"]["content"], "custom");
        assert_eq!(body["vectors"][0]["metadata"]["_lc_content"], "doc text");
    }

    /// 0.25.0 B3: metadata that exceeds the 40 KiB per-vector cap is rejected
    /// loudly at build time, not surfaced as an opaque server 400.
    #[test]
    fn test_build_upsert_body_rejects_oversized_metadata() {
        let mut d = doc("1", "text");
        d.metadata.insert(
            "blob".to_string(),
            serde_json::Value::String("x".repeat(40 * 1024 + 1)),
        );
        let err =
            PineconeStore::build_upsert_body(&[d], &[vec![1.0]], &["1".to_string()]).unwrap_err();
        assert!(err.to_string().contains("40 KiB"), "message: {err}");
    }

    #[test]
    fn test_build_query_body() {
        let body = PineconeStore::build_query_body(&[1.0, 2.0, 3.0], 5);
        assert_eq!(body["topK"], 5);
        assert_eq!(body["includeMetadata"], true);
        assert_eq!(body["vector"][2], 3.0);
    }

    #[test]
    fn test_new() {
        let store = PineconeStore::new("key", "https://index.svc.env.pinecone.io");
        assert_eq!(store.host, "https://index.svc.env.pinecone.io");
    }

    /// S3: single-field condition → Pinecone `{ key: { "$op": value } }`.
    #[test]
    fn test_filter_to_pinecone_field_ops() {
        assert_eq!(
            filter_to_pinecone(&MetadataFilter::field("lang", FilterOp::Eq, "rust")),
            serde_json::json!({ "lang": { "$eq": "rust" } })
        );
        assert_eq!(
            filter_to_pinecone(&MetadataFilter::field("year", FilterOp::Gte, 2020)),
            serde_json::json!({ "year": { "$gte": 2020 } })
        );
        assert_eq!(
            filter_to_pinecone(&MetadataFilter::field("tags", FilterOp::Nin, vec!["blog"])),
            serde_json::json!({ "tags": { "$nin": ["blog"] } })
        );
    }

    /// S3: AND/OR combination → nested `$and`/`$or`.
    #[test]
    fn test_filter_to_pinecone_and_or() {
        let f = MetadataFilter::and(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "rust"),
            MetadataFilter::or(vec![
                MetadataFilter::field("year", FilterOp::Gte, 2020),
                MetadataFilter::field("tags", FilterOp::In, vec!["ml"]),
            ]),
        ]);
        assert_eq!(
            filter_to_pinecone(&f),
            serde_json::json!({
                "$and": [
                    { "lang": { "$eq": "rust" } },
                    { "$or": [
                        { "year": { "$gte": 2020 } },
                        { "tags": { "$in": ["ml"] } }
                    ]}
                ]
            })
        );
    }

    /// S3: the filtered query body = the plain query body + a filter field.
    #[test]
    fn test_build_query_body_filtered() {
        let f = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let body = PineconeStore::build_query_body_filtered(&[1.0, 2.0], 5, &f);
        assert_eq!(body["topK"], 5);
        assert_eq!(body["includeMetadata"], true);
        assert_eq!(
            body["filter"],
            serde_json::json!({ "lang": { "$eq": "rust" } })
        );
    }

    /// 0.25.0 B3: the `metadata.content` injected at upsert time must come back
    /// out of a real (loopback) `/query` call, so a document's text survives the
    /// round trip instead of being silently dropped.
    #[tokio::test]
    async fn test_query_recovers_metadata_content_roundtrip() {
        let base = spawn_loopback(|_path, _request| {
            (
                200,
                serde_json::json!({
                    "matches": [{
                        "id": "abc",
                        "score": 1.0,
                        "metadata": { "content": "hello world" }
                    }]
                })
                .to_string(),
            )
        })
        .await;
        let store = PineconeStore::new("key", &base);
        let docs = store.query(vec![1.0, 2.0], 3).await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].content, "hello world");
        assert_eq!(docs[0].id.as_deref(), Some("abc"));
    }

    /// FA-32: when caller metadata also has a `content` key, the body comes
    /// from the reserved field and the caller's `content` stays in metadata.
    #[tokio::test]
    async fn test_query_prefers_reserved_body_field_over_metadata_content() {
        let base = spawn_loopback(|_path, _request| {
            (
                200,
                serde_json::json!({
                    "matches": [{
                        "id": "abc",
                        "score": 1.0,
                        "metadata": {
                            "_lc_content": "document body",
                            "content": "caller metadata"
                        }
                    }]
                })
                .to_string(),
            )
        })
        .await;
        let store = PineconeStore::new("key", &base);
        let docs = store.query(vec![1.0, 2.0], 3).await.unwrap();
        assert_eq!(docs[0].content, "document body");
        assert_eq!(
            docs[0].metadata.get("content").and_then(Value::as_str),
            Some("caller metadata")
        );
        assert!(
            !docs[0].metadata.contains_key("_lc_content"),
            "the reserved field must be stripped on read"
        );
    }

    /// The ingest pre-check fetches by id to prove ownership; the data-plane
    /// fetch response must restore both the text and the ownership metadata.
    #[tokio::test]
    async fn test_get_document_fetches_by_id() {
        use std::sync::{Arc, Mutex};

        let requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let requests_h = requests.clone();
        let base = spawn_loopback(move |path, request| {
            requests_h
                .lock()
                .unwrap()
                .push(format!("{path}\n{request}"));
            (
                200,
                serde_json::json!({
                    "vectors": {
                        "doc::0": {
                            "id": "doc::0",
                            "values": [1.0, 0.0],
                            "metadata": {
                                "content": "hello",
                                "lc.late_chunk_parent": "doc"
                            }
                        }
                    }
                })
                .to_string(),
            )
        })
        .await;

        // A configured namespace must be sent on the same GET request.
        let store = PineconeStore::new("key", &base).with_namespace("tenant a");
        let document = store.get_document("doc::0").await.unwrap().unwrap();
        assert_eq!(document.content, "hello");
        assert_eq!(document.id.as_deref(), Some("doc::0"));
        assert_eq!(
            document
                .metadata
                .get("lc.late_chunk_parent")
                .and_then(|value| value.as_str()),
            Some("doc")
        );
        assert_eq!(
            store.get_embedding("doc::0").await.unwrap(),
            Some(vec![1.0, 0.0])
        );

        let requests = requests.lock().unwrap().join("\n");
        // Protocol, not just path: fetch is a GET with query parameters.
        assert!(
            requests.contains("GET /vectors/fetch?"),
            "expected GET /vectors/fetch, got {requests}"
        );
        assert!(
            requests.contains("ids=doc%3A%3A0"),
            "expected the percent-encoded id query parameter, got {requests}"
        );
        assert!(
            requests.contains("namespace=tenant%20a"),
            "expected the encoded namespace query parameter, got {requests}"
        );
    }

    /// An id that does not exist comes back as an explicit empty `vectors` map.
    #[tokio::test]
    async fn test_get_document_returns_none_for_a_missing_id() {
        let base = spawn_loopback(|_path, _request| {
            (200, serde_json::json!({ "vectors": {} }).to_string())
        })
        .await;
        let store = PineconeStore::new("key", &base);
        assert!(store.get_document("missing").await.unwrap().is_none());
        assert!(store.get_embedding("missing").await.unwrap().is_none());
    }

    /// A 200 response without the required `vectors` field is malformed, not
    /// "not found": treating it as absent would let the ingest pre-check
    /// overwrite an existing document.
    #[tokio::test]
    async fn test_get_document_rejects_a_response_without_vectors_field() {
        let base = spawn_loopback(|_path, _request| (200, "{}".to_string())).await;
        let store = PineconeStore::new("key", &base);
        let err = store.get_document("doc::0").await.unwrap_err();
        assert!(
            matches!(err, VectorStoreError::StorageError(_)),
            "expected StorageError, got {err:?}"
        );
    }

    /// 0.25.0 B3: every call must carry the `Api-Key` header (not Bearer), else
    /// Pinecone rejects the request with a 401.
    #[tokio::test]
    async fn test_http_sends_api_key_header() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let seen_h = seen.clone();
        let base = spawn_loopback(move |_path, request| {
            let auth: String = request
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("api-key:"))
                .unwrap_or("")
                .to_string();
            let mut guard = seen_h.lock().unwrap();
            *guard = auth;
            (200, serde_json::json!({ "matches": [] }).to_string())
        })
        .await;
        let store = PineconeStore::new("pinecone-key", &base);
        let _ = store.query(vec![1.0], 1).await.unwrap();
        let auth = &*seen.lock().unwrap();
        assert!(
            auth.to_ascii_lowercase().contains("api-key: pinecone-key"),
            "expected Api-Key header, got: {auth:?}"
        );
    }

    /// 0.25.0 B3: a non-2xx response must surface its body text (Pinecone's
    /// error messages live there), not a bare status code.
    #[tokio::test]
    async fn test_non_2xx_surfaces_body_text() {
        let base =
            spawn_loopback(|_path, _request| (400, r#"{"message":"quota exceeded"}"#.to_string()))
                .await;
        let store = PineconeStore::new("key", &base);
        let err = store.query(vec![1.0], 1).await.unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("400"), "message: {msg}");
        assert!(msg.contains("quota exceeded"), "message: {msg}");
    }
}

#[cfg(test)]
mod namespace_tests {
    use super::PineconeStore;

    #[test]
    fn namespace_is_applied_to_request_bodies() {
        let store =
            PineconeStore::new("key", "https://example.pinecone.io").with_namespace("tenant-a");
        let body = store.apply_namespace(serde_json::json!({"topK": 3}));
        assert_eq!(body["namespace"], "tenant-a");
        assert_eq!(body["topK"], 3);
        assert_eq!(store.namespace(), Some("tenant-a"));

        let plain = PineconeStore::new("key", "https://example.pinecone.io");
        assert_eq!(plain.namespace(), None);
        assert!(plain
            .apply_namespace(serde_json::json!({"topK": 1}))
            .get("namespace")
            .is_none());
    }
}
