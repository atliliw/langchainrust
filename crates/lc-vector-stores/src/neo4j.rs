// lc-vector-stores/src/neo4j.rs
//! Neo4j vector store implementation.
//!
//! Uses Neo4j's vector index feature (available since Neo4j 5.11) for
//! similarity search via the Cypher API over HTTP.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_vector_stores::neo4j::{Neo4jVectorStore, Neo4jConfig};
//!
//! let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "password", "my_index");
//! let store = Neo4jVectorStore::new(config);
//! store.add_documents(docs, embeddings).await?;
//! let results = store.similarity_search(&query_embedding, 5).await?;
//! ```

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;

use crate::{Document, FilterOp, MetadataFilter, SearchResult, VectorStore, VectorStoreError};

/// Neo4j vector store configuration.
#[derive(Clone)]
pub struct Neo4jConfig {
    /// Neo4j URI (e.g., "bolt://localhost:7687" or "neo4j://localhost:7687").
    pub uri: String,
    /// Username.
    pub username: String,
    /// Password.
    pub password: String,
    /// Database name (default: "neo4j").
    pub database: String,
    /// Node label for vector documents (default: "Document").
    pub node_label: String,
    /// Vector index name.
    pub index_name: String,
    /// Embedding property name on the node (default: "embedding").
    pub embedding_property: String,
    /// Content property name on the node (default: "content").
    pub content_property: String,
    /// Metadata property name on the node (default: "metadata").
    pub metadata_property: String,
    /// ID property name on the node (default: "id").
    pub id_property: String,
}

impl std::fmt::Debug for Neo4jConfig {
    /// FA-134: never print the password; only whether one is configured.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Neo4jConfig")
            .field("uri", &self.uri)
            .field("username", &self.username)
            .field(
                "password",
                &crate::redacted_secret(!self.password.is_empty()),
            )
            .field("database", &self.database)
            .field("node_label", &self.node_label)
            .field("index_name", &self.index_name)
            .field("embedding_property", &self.embedding_property)
            .field("content_property", &self.content_property)
            .field("metadata_property", &self.metadata_property)
            .field("id_property", &self.id_property)
            .finish()
    }
}

impl Neo4jConfig {
    /// Creates a new Neo4jConfig.
    pub fn new(
        uri: impl Into<String>,
        username: impl Into<String>,
        password: impl Into<String>,
        index_name: impl Into<String>,
    ) -> Self {
        Self {
            uri: uri.into(),
            username: username.into(),
            password: password.into(),
            database: "neo4j".to_string(),
            node_label: "Document".to_string(),
            index_name: index_name.into(),
            embedding_property: "embedding".to_string(),
            content_property: "content".to_string(),
            metadata_property: "metadata".to_string(),
            id_property: "id".to_string(),
        }
    }

    /// Creates config from environment variables.
    pub fn from_env_result() -> Result<Self, VectorStoreError> {
        let uri = std::env::var("NEO4J_URI").map_err(|_| {
            VectorStoreError::ConfigError("NEO4J_URI environment variable not set".to_string())
        })?;
        let username = std::env::var("NEO4J_USERNAME").map_err(|_| {
            VectorStoreError::ConfigError("NEO4J_USERNAME environment variable not set".to_string())
        })?;
        let password = std::env::var("NEO4J_PASSWORD").map_err(|_| {
            VectorStoreError::ConfigError("NEO4J_PASSWORD environment variable not set".to_string())
        })?;
        let index_name = std::env::var("NEO4J_VECTOR_INDEX_NAME").map_err(|_| {
            VectorStoreError::ConfigError(
                "NEO4J_VECTOR_INDEX_NAME environment variable not set".to_string(),
            )
        })?;
        let database = std::env::var("NEO4J_DATABASE").unwrap_or_else(|_| "neo4j".to_string());
        Ok(Self {
            uri,
            username,
            password,
            database,
            index_name,
            ..Default::default()
        })
    }

    /// Sets the database name.
    pub fn with_database(mut self, database: impl Into<String>) -> Self {
        self.database = database.into();
        self
    }

    /// Sets the node label.
    pub fn with_node_label(mut self, label: impl Into<String>) -> Self {
        self.node_label = label.into();
        self
    }

    /// Sets the embedding property name.
    pub fn with_embedding_property(mut self, prop: impl Into<String>) -> Self {
        self.embedding_property = prop.into();
        self
    }

    /// Sets the content property name.
    pub fn with_content_property(mut self, prop: impl Into<String>) -> Self {
        self.content_property = prop.into();
        self
    }
}

impl Default for Neo4jConfig {
    fn default() -> Self {
        Self {
            uri: "bolt://localhost:7687".to_string(),
            username: "neo4j".to_string(),
            password: String::new(),
            database: "neo4j".to_string(),
            node_label: "Document".to_string(),
            index_name: "vector_index".to_string(),
            embedding_property: "embedding".to_string(),
            content_property: "content".to_string(),
            metadata_property: "metadata".to_string(),
            id_property: "id".to_string(),
        }
    }
}

/// Neo4j vector store.
///
/// Communicates with Neo4j via the HTTP transaction API.
pub struct Neo4jVectorStore {
    config: Neo4jConfig,
    client: reqwest::Client,
}

impl std::fmt::Debug for Neo4jVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Neo4jVectorStore")
            .field("uri", &self.config.uri)
            .field("index", &self.config.index_name)
            .finish()
    }
}

impl Neo4jVectorStore {
    /// Creates a new Neo4jVectorStore with the given configuration.
    pub fn new(config: Neo4jConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
        }
    }

    /// Creates from environment variables.
    pub fn from_env_result() -> Result<Self, VectorStoreError> {
        Ok(Self::new(Neo4jConfig::from_env_result()?))
    }

    /// Builds the HTTP API URL for the transaction endpoint.
    fn tx_url(&self) -> String {
        // Convert bolt:// or neo4j:// to http:// for the REST API
        let http_uri = self
            .config
            .uri
            .replace("bolt://", "http://")
            .replace("neo4j://", "http://")
            .replace("bolt+s://", "https://")
            .replace("neo4j+s://", "https://");
        format!(
            "{}/db/{}/tx/commit",
            http_uri.trim_end_matches('/'),
            self.config.database
        )
    }

    /// 0.26.0 §1.9: validates every config string that is interpolated verbatim into a
    /// Cypher statement (node label + the four property names). Called at the top of each
    /// store operation so an unsafe name fails-fast before it reaches the DB.
    fn validate_config(&self) -> Result<(), VectorStoreError> {
        validate_cypher_identifier(&self.config.node_label)?;
        validate_cypher_identifier(&self.config.id_property)?;
        validate_cypher_identifier(&self.config.content_property)?;
        validate_cypher_identifier(&self.config.embedding_property)?;
        validate_cypher_identifier(&self.config.metadata_property)?;
        Ok(())
    }

    /// Builds one `UNWIND` row per document for the batch write.
    ///
    /// FA-137: the caller metadata map cannot be a Neo4j property, so it is
    /// serialized as JSON text under `metadata_property` (round-tripped on
    /// read) *and* mirrored per key under a deterministic hex-encoded property
    /// name. The scalar mirrors are what [`filter_to_cypher`] targets, so
    /// filtering stays server-side without a JSON/APOC function. Values without
    /// a native property type (objects, nested arrays) are only in the JSON
    /// blob and are not filterable, matching the old map-filter limit.
    fn build_document_rows(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        ids: &[String],
    ) -> Result<Vec<serde_json::Value>, VectorStoreError> {
        documents
            .into_iter()
            .zip(embeddings)
            .zip(ids.iter())
            .map(|((doc, embedding), id)| {
                let metadata = serde_json::to_string(&doc.metadata).map_err(|error| {
                    VectorStoreError::StorageError(format!(
                        "failed to serialize metadata for document '{id}': {error}"
                    ))
                })?;

                let mut props = serde_json::Map::new();
                props.insert(self.config.id_property.clone(), json!(id));
                props.insert(self.config.content_property.clone(), json!(doc.content));
                props.insert(self.config.embedding_property.clone(), json!(embedding));
                props.insert(self.config.metadata_property.clone(), json!(metadata));
                for (key, value) in &doc.metadata {
                    if let Some(filterable) = filterable_metadata_value(value) {
                        props.insert(
                            metadata_field_property(&self.config.metadata_property, key),
                            filterable,
                        );
                    }
                }

                Ok(json!({"id": id, "props": props}))
            })
            .collect()
    }

    /// Executes a Cypher query via the HTTP transaction API.
    async fn run_query(
        &self,
        query: &str,
        params: serde_json::Value,
    ) -> Result<Neo4jResponse, VectorStoreError> {
        let body = json!({
            "statements": [{
                "statement": query,
                "parameters": params,
            }]
        });

        let response = self
            .client
            .post(self.tx_url())
            .header("Content-Type", "application/json")
            .header(
                "Authorization",
                format!(
                    "Basic {}",
                    base64_encode(format!("{}:{}", self.config.username, self.config.password))
                ),
            )
            .json(&body)
            .send()
            .await
            .map_err(|e| VectorStoreError::ConnectionError(e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(VectorStoreError::ConnectionError(format!(
                "HTTP {}: {}",
                status, error_text
            )));
        }

        let neo4j_response: Neo4jResponse = response
            .json()
            .await
            .map_err(|e| VectorStoreError::StorageError(e.to_string()))?;

        // Check for Neo4j-level errors
        if let Some(errors) = &neo4j_response.errors {
            if !errors.is_empty() {
                let msg = errors
                    .iter()
                    .map(|e| e.message.clone())
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(VectorStoreError::StorageError(msg));
            }
        }

        Ok(neo4j_response)
    }

    /// Cypher for the batch document upsert.
    ///
    /// FA-165: `SET n += row.props` *merges* the vector-store fields into the
    /// node instead of `SET n = row.props`, which replaced the whole property
    /// map and deleted properties owned by other application parts. Metadata
    /// mirror properties under the `{metadata_property}_` prefix that the new
    /// metadata no longer defines are still vector-store state, so they are
    /// removed explicitly (`SET n[key] = NULL` deletes a property in Neo4j).
    fn write_query(&self) -> String {
        format!(
            "UNWIND $rows AS row \
             MERGE (n:{label} {{{id_prop}: row.id}}) \
             SET n += row.props \
             WITH n, row \
             UNWIND [k IN keys(n) WHERE k STARTS WITH $mirror_prefix \
                     AND NOT (k IN keys(row.props))] AS obsolete \
             SET n[obsolete] = NULL",
            label = self.config.node_label,
            id_prop = self.config.id_property,
        )
    }

    /// `db.index.vector.queryNodes` 前缀(不含 WHERE/RETURN)。
    fn search_query_prefix(&self) -> String {
        "CALL db.index.vector.queryNodes($index_name, $k, $query_vector) \
         YIELD node, score"
            .to_string()
    }

    /// RETURN 子句与排序(普通与过滤检索共用)。
    fn search_query_suffix(&self) -> String {
        format!(
            " RETURN node.{id_prop} AS id, \
                    node.{content_prop} AS content, \
                    node.{metadata_prop} AS metadata, \
                    score \
             ORDER BY score DESC",
            id_prop = self.config.id_property,
            content_prop = self.config.content_property,
            metadata_prop = self.config.metadata_property,
        )
    }

    /// 把 queryNodes 的返回行解析成 [`SearchResult`](普通与过滤检索共用)。
    ///
    /// FA-137: 元数据以 JSON 文本存储(Neo4j 节点属性不能是 map);旧版本写入的
    /// map 仍然兼容读取,但损坏的 JSON 会显式报错而不是静默丢元数据。
    fn parse_search_results(
        &self,
        response: Neo4jResponse,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let Some(neo4j_result) = response.results.first() else {
            return Ok(Vec::new());
        };

        let mut search_results = Vec::new();
        for row in &neo4j_result.data {
            if row.row.len() >= 4 {
                let id = row.row[0].as_str().unwrap_or_default().to_string();
                let content = row.row[1].as_str().unwrap_or_default().to_string();
                let score = row.row[3].as_f64().unwrap_or(0.0) as f32;

                let mut doc = Document::new(content).with_id(id);
                for (key, value) in parse_metadata_property(row.row.get(2))? {
                    doc = doc.with_metadata(key, value);
                }

                search_results.push(SearchResult {
                    document: doc,
                    score,
                });
            }
        }

        Ok(search_results)
    }
}

/// S3: [`MetadataFilter`] → Cypher `WHERE` 表达式 + 参数表。
///
/// - FA-137: metadata is written as JSON text plus one scalar mirror property
///   per key (Neo4j node properties cannot be maps). Each condition targets
///   that mirror: `node.{metadata_prop}_{hex(key)} <op> $fNv`; the value is
///   parameterized (no Cypher injection) and names are monotonically numbered.
/// - `In`/`Nin` 要求值是数组,生成 `... IN $fNv` / `NOT ... IN $fNv`。
/// - 标量操作(`Eq/Ne/Gt/Gte/Lt/Lte`)只接受字符串/数字/布尔值,其余类型返回
///   [`VectorStoreError::UnsupportedFilter`],不静默忽略。
pub fn filter_to_cypher(
    filter: &MetadataFilter,
    metadata_prop: &str,
) -> Result<(String, serde_json::Value), VectorStoreError> {
    // 0.26.0 §1.9: `metadata_prop` is interpolated into `node.{prop}...` verbatim —
    // refuse anything that is not a bare Cypher identifier before it reaches the query.
    validate_cypher_identifier(metadata_prop)?;
    let mut state = CypherState { next: 0 };
    let mut params = serde_json::Map::new();
    let expr = state.expr(filter, metadata_prop, &mut params)?;
    Ok((expr, serde_json::Value::Object(params)))
}

/// Deterministic, injection-safe property name for one metadata entry.
///
/// The key is hex-encoded so arbitrary caller keys (spaces, punctuation,
/// non-ASCII) become a bare Cypher identifier and two different keys can never
/// collide.
fn metadata_field_property(metadata_prop: &str, key: &str) -> String {
    use std::fmt::Write as _;

    let mut name = String::with_capacity(metadata_prop.len() + 1 + key.len() * 2);
    name.push_str(metadata_prop);
    name.push('_');
    for byte in key.as_bytes() {
        // Writing to a String cannot fail.
        let _ = write!(name, "{byte:02x}");
    }
    name
}

/// Neo4j scalar property type family.
///
/// Neo4j lists must be homogeneous, and integers and floats are distinct
/// property types, so a list mixing them cannot be stored even though every
/// element is individually a primitive.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Neo4jScalarKind {
    String,
    Boolean,
    Integer,
    Float,
}

fn neo4j_scalar_kind(value: &serde_json::Value) -> Option<Neo4jScalarKind> {
    use serde_json::Value;

    match value {
        Value::String(_) => Some(Neo4jScalarKind::String),
        Value::Bool(_) => Some(Neo4jScalarKind::Boolean),
        Value::Number(number) if number.is_f64() => Some(Neo4jScalarKind::Float),
        Value::Number(_) => Some(Neo4jScalarKind::Integer),
        _ => None,
    }
}

/// Converts a metadata value to a type Neo4j can store as a property.
///
/// Scalars and *homogeneous* primitive lists are kept as-is. `null` is omitted
/// (Neo4j deletes a property assigned null); objects, nested lists, and mixed
/// type lists have no native property type, so they stay only in the JSON blob.
/// In particular `[1, "x"]` and `[1, 2.5]` are not mirrored: Neo4j requires a
/// list's elements to share one type (FA-164).
fn filterable_metadata_value(value: &serde_json::Value) -> Option<serde_json::Value> {
    use serde_json::Value;

    let Value::Array(items) = value else {
        return neo4j_scalar_kind(value).map(|_| value.clone());
    };
    // An empty list has no contradictory element types; Neo4j stores it as-is.
    let Some(first) = items.first() else {
        return Some(value.clone());
    };
    let kind = neo4j_scalar_kind(first)?;
    if items
        .iter()
        .all(|item| neo4j_scalar_kind(item) == Some(kind))
    {
        Some(value.clone())
    } else {
        None
    }
}

/// Decodes the configured metadata property into a map.
///
/// FA-137: current writes store JSON text; nodes written by older versions
/// stored a map, which is accepted for a rolling upgrade. Malformed JSON is an
/// error rather than a silent empty map.
fn parse_metadata_property(
    value: Option<&serde_json::Value>,
) -> Result<HashMap<String, serde_json::Value>, VectorStoreError> {
    let Some(value) = value else {
        return Ok(HashMap::new());
    };
    // A node written without the metadata property returns JSON null.
    if value.is_null() {
        return Ok(HashMap::new());
    }
    if let Some(map) = value.as_object() {
        return Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
    }
    let Some(text) = value.as_str() else {
        return Err(VectorStoreError::StorageError(format!(
            "metadata property has unexpected type {}",
            value_type_name(value)
        )));
    };
    if text.is_empty() {
        return Ok(HashMap::new());
    }
    match serde_json::from_str::<serde_json::Value>(text).map_err(|error| {
        VectorStoreError::StorageError(format!("failed to parse metadata JSON: {error}"))
    })? {
        serde_json::Value::Object(map) => Ok(map.into_iter().collect()),
        other => Err(VectorStoreError::StorageError(format!(
            "metadata property is not a JSON object (got {})",
            value_type_name(&other)
        ))),
    }
}

/// 递归翻译的计数器(保证参数名唯一)。
struct CypherState {
    next: usize,
}

impl CypherState {
    fn expr(
        &mut self,
        filter: &MetadataFilter,
        metadata_prop: &str,
        params: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, VectorStoreError> {
        match filter {
            MetadataFilter::Field { key, op, value } => {
                let vp = format!("f{}v", self.next);
                self.next += 1;

                // Metadata values live in one scalar mirror property per key;
                // the key is hex-encoded so it is a safe identifier.
                let target = format!("node.{}", metadata_field_property(metadata_prop, key));

                match op {
                    FilterOp::In | FilterOp::Nin => {
                        let arr = value.as_array().ok_or_else(|| {
                            VectorStoreError::UnsupportedFilter(format!(
                                "IN/NIN requires an array value for field `{}`, got {}",
                                key,
                                value_type_name(value)
                            ))
                        })?;
                        params.insert(vp.clone(), serde_json::Value::Array(arr.clone()));
                        if matches!(op, FilterOp::In) {
                            Ok(format!("{} IN ${}", target, vp))
                        } else {
                            Ok(format!("NOT {} IN ${}", target, vp))
                        }
                    }
                    _ => {
                        if !matches!(
                            value,
                            serde_json::Value::String(_)
                                | serde_json::Value::Number(_)
                                | serde_json::Value::Bool(_)
                        ) {
                            return Err(VectorStoreError::UnsupportedFilter(format!(
                                "cannot translate value of type {} to a Cypher comparison for field `{}`",
                                value_type_name(value),
                                key
                            )));
                        }
                        params.insert(vp.clone(), value.clone());
                        Ok(format!("{} {} ${}", target, cypher_op(op), vp))
                    }
                }
            }
            MetadataFilter::And(filters) => self.join(filters, metadata_prop, params, "AND"),
            MetadataFilter::Or(filters) => self.join(filters, metadata_prop, params, "OR"),
        }
    }

    fn join(
        &mut self,
        filters: &[MetadataFilter],
        metadata_prop: &str,
        params: &mut serde_json::Map<String, serde_json::Value>,
        keyword: &str,
    ) -> Result<String, VectorStoreError> {
        let parts = filters
            .iter()
            .map(|f| self.expr(f, metadata_prop, params))
            .collect::<Result<Vec<String>, _>>()?;
        if parts.is_empty() {
            return Ok("TRUE".to_string());
        }
        Ok(parts
            .iter()
            .map(|p| format!("({})", p))
            .collect::<Vec<_>>()
            .join(&format!(" {} ", keyword)))
    }
}

/// S3 / 0.26.0 §1.9: validates a name that will be interpolated verbatim into a Cypher
/// statement (node label, `{id,content,metadata,embedding}_property`) is a **bare Cypher
/// identifier**: `[A-Za-z_][A-Za-z0-9_]*`. The property names and label are configuration
/// strings inserted raw into `node.{prop}` / `(n:{label})` positions; pgvector already
/// whitelists these, neo4j previously did not. Rejecting anything wider (escaped backtick
/// identifiers included) keeps the whitelist tight and closes the gap.
pub(crate) fn validate_cypher_identifier(name: &str) -> Result<(), VectorStoreError> {
    let mut chars = name.chars();
    let valid = match chars.next() {
        Some(c) => c.is_ascii_alphabetic() || c == '_',
        None => false,
    } && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(())
    } else {
        Err(VectorStoreError::ConfigError(format!(
            "invalid Cypher identifier {name:?}: must match [A-Za-z_][A-Za-z0-9_]* \
             (labels and property names are interpolated verbatim)"
        )))
    }
}

fn cypher_op(op: &FilterOp) -> &'static str {
    match op {
        FilterOp::Eq => "=",
        FilterOp::Ne => "<>",
        FilterOp::Gt => ">",
        FilterOp::Gte => ">=",
        FilterOp::Lt => "<",
        FilterOp::Lte => "<=",
        FilterOp::In | FilterOp::Nin => unreachable!("handled by filter_to_cypher"),
    }
}

fn value_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Base64 encoding helper (no external dependency needed).
fn base64_encode(input: String) -> String {
    const CHARSET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes = input.as_bytes();
    let mut result = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };

        result.push(CHARSET[((b0 >> 2) & 0x3F) as usize] as char);
        result.push(CHARSET[(((b0 << 4) | (b1 >> 4)) & 0x3F) as usize] as char);
        result.push(if i + 1 < bytes.len() {
            CHARSET[(((b1 << 2) | (b2 >> 6)) & 0x3F) as usize] as char
        } else {
            '='
        });
        result.push(if i + 2 < bytes.len() {
            CHARSET[(b2 & 0x3F) as usize] as char
        } else {
            '='
        });

        i += 3;
    }
    result
}

// ---------------------------------------------------------------------------
// Neo4j HTTP API response types
// ---------------------------------------------------------------------------

/// Neo4j transaction commit response.
#[derive(Debug, Deserialize)]
struct Neo4jResponse {
    results: Vec<Neo4jResult>,
    errors: Option<Vec<Neo4jError>>,
}

#[derive(Debug, Deserialize)]
struct Neo4jResult {
    data: Vec<Neo4jRow>,
}

#[derive(Debug, Deserialize)]
struct Neo4jRow {
    row: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct Neo4jError {
    message: String,
}

#[async_trait]
impl VectorStore for Neo4jVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        self.validate_config()?;
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::EmbeddingError(
                "Number of documents and embeddings must match".to_string(),
            ));
        }

        let ids: Vec<String> = documents
            .iter()
            .map(|doc| {
                doc.id
                    .clone()
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
            })
            .collect();

        // FA-137: Neo4j node properties cannot hold a map. Store the metadata
        // as JSON text plus per-key scalar mirrors used by server-side filters
        // (see `build_document_rows`).
        let rows = self.build_document_rows(documents, embeddings, &ids)?;

        // FA-165: merge the vector-store fields and pass the mirror prefix so
        // stale metadata mirrors can be removed without touching other
        // properties on the node.
        let params = json!({
            "rows": rows,
            "mirror_prefix": format!("{}_", self.config.metadata_property),
        });
        let query = self.write_query();
        self.run_query(&query, params).await?;

        Ok(ids)
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        self.validate_config()?;
        let query = format!(
            "{}{}",
            self.search_query_prefix(),
            self.search_query_suffix()
        );

        let params = json!({
            "index_name": self.config.index_name,
            "k": k,
            "query_vector": query_embedding,
        });

        let response = self.run_query(&query, params).await?;
        self.parse_search_results(response)
    }

    /// S3: 带元数据过滤的相似度检索 —— 用 Cypher `WHERE` 在服务端过滤
    /// `db.index.vector.queryNodes` 返回的结果(参数化 key/value,防注入)。
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        self.validate_config()?;
        let mut query = self.search_query_prefix();
        let mut params = json!({
            "index_name": self.config.index_name,
            "k": k,
            "query_vector": query_embedding,
        });
        if let Some(f) = filter {
            let (where_clause, extra_params) = filter_to_cypher(f, &self.config.metadata_property)?;
            query.push_str(&format!(" WHERE {}", where_clause));
            if let (Some(base), Some(extra)) = (params.as_object_mut(), extra_params.as_object()) {
                base.extend(extra.clone());
            }
        }
        query.push_str(&self.search_query_suffix());

        let response = self.run_query(&query, params).await?;
        self.parse_search_results(response)
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        self.validate_config()?;
        let query = format!(
            "MATCH (n:{label} {{{id_prop}: $id}}) \
             RETURN n.{content_prop} AS content, n.{metadata_prop} AS metadata",
            label = self.config.node_label,
            id_prop = self.config.id_property,
            content_prop = self.config.content_property,
            metadata_prop = self.config.metadata_property,
        );

        let response = self.run_query(&query, json!({ "id": id })).await?;

        let result = response.results.first();
        let Some(neo4j_result) = result else {
            return Ok(None);
        };

        let row = neo4j_result.data.first();
        let Some(row) = row else {
            return Ok(None);
        };

        if row.row.is_empty() {
            return Ok(None);
        }

        let content = row.row[0].as_str().unwrap_or_default().to_string();
        let mut doc = Document::new(content).with_id(id);

        for (key, value) in parse_metadata_property(row.row.get(1))? {
            doc = doc.with_metadata(key, value);
        }

        Ok(Some(doc))
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        self.validate_config()?;
        let query = format!(
            "MATCH (n:{label} {{{id_prop}: $id}}) \
             RETURN n.{embedding_prop} AS embedding",
            label = self.config.node_label,
            id_prop = self.config.id_property,
            embedding_prop = self.config.embedding_property,
        );

        let response = self.run_query(&query, json!({ "id": id })).await?;

        let result = response.results.first();
        let Some(neo4j_result) = result else {
            return Ok(None);
        };

        let row = neo4j_result.data.first();
        let Some(row) = row else {
            return Ok(None);
        };

        if row.row.is_empty() {
            return Ok(None);
        }

        let embedding: Vec<f32> = row.row[0]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();

        if embedding.is_empty() {
            Ok(None)
        } else {
            Ok(Some(embedding))
        }
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        self.validate_config()?;
        let query = format!(
            "MATCH (n:{label} {{{id_prop}: $id}}) \
             DETACH DELETE n",
            label = self.config.node_label,
            id_prop = self.config.id_property,
        );

        self.run_query(&query, json!({ "id": id })).await?;
        Ok(())
    }

    async fn count(&self) -> usize {
        let query = format!(
            "MATCH (n:{label}) RETURN count(n) AS cnt",
            label = self.config.node_label,
        );

        let result = self.run_query(&query, json!({})).await;
        match result {
            Ok(response) => {
                if let Some(neo4j_result) = response.results.first() {
                    if let Some(row) = neo4j_result.data.first() {
                        if let Some(cnt) = row.row.first() {
                            return cnt.as_u64().unwrap_or(0) as usize;
                        }
                    }
                }
                0
            }
            Err(_) => 0,
        }
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        let query = format!(
            "MATCH (n:{label}) \
             DETACH DELETE n",
            label = self.config.node_label,
        );

        self.run_query(&query, json!({})).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_new() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "my_index");
        assert_eq!(config.uri, "bolt://localhost:7687");
        assert_eq!(config.username, "neo4j");
        assert_eq!(config.password, "pass");
        assert_eq!(config.index_name, "my_index");
        assert_eq!(config.database, "neo4j");
    }

    /// FA-134: config debug output must not leak the password.
    #[test]
    fn config_debug_redacts_password() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "super-secret", "idx");
        let debug = format!("{config:?}");
        assert!(!debug.contains("super-secret"));
        assert!(debug.contains("<set>"));
        assert!(debug.contains("neo4j"));
    }

    #[test]
    fn test_config_builder() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx")
            .with_database("mydb")
            .with_node_label("Chunk")
            .with_embedding_property("vec")
            .with_content_property("text");
        assert_eq!(config.database, "mydb");
        assert_eq!(config.node_label, "Chunk");
        assert_eq!(config.embedding_property, "vec");
        assert_eq!(config.content_property, "text");
    }

    #[test]
    fn test_config_default() {
        let config = Neo4jConfig::default();
        assert_eq!(config.uri, "bolt://localhost:7687");
        assert_eq!(config.node_label, "Document");
        assert_eq!(config.embedding_property, "embedding");
    }

    #[test]
    fn test_tx_url_bolt() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx");
        let store = Neo4jVectorStore::new(config);
        assert_eq!(store.tx_url(), "http://localhost:7687/db/neo4j/tx/commit");
    }

    #[test]
    fn test_tx_url_neo4j_scheme() {
        let config = Neo4jConfig::new("neo4j://host:7687", "neo4j", "pass", "idx");
        let store = Neo4jVectorStore::new(config);
        assert_eq!(store.tx_url(), "http://host:7687/db/neo4j/tx/commit");
    }

    #[test]
    fn test_tx_url_bolt_s() {
        let config = Neo4jConfig::new("bolt+s://host:7687", "neo4j", "pass", "idx");
        let store = Neo4jVectorStore::new(config);
        assert_eq!(store.tx_url(), "https://host:7687/db/neo4j/tx/commit");
    }

    #[test]
    fn test_tx_url_custom_database() {
        let config =
            Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx").with_database("mydb");
        let store = Neo4jVectorStore::new(config);
        assert_eq!(store.tx_url(), "http://localhost:7687/db/mydb/tx/commit");
    }

    #[test]
    fn test_base64_encode() {
        // "neo4j:password" in base64
        let encoded = base64_encode("neo4j:password".to_string());
        assert_eq!(encoded, "bmVvNGo6cGFzc3dvcmQ=");
    }

    #[test]
    fn test_base64_encode_empty() {
        let encoded = base64_encode(String::new());
        assert_eq!(encoded, "");
    }

    #[test]
    fn test_store_new() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx");
        let _store = Neo4jVectorStore::new(config);
    }

    #[test]
    fn test_store_debug() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx");
        let store = Neo4jVectorStore::new(config);
        let debug_str = format!("{:?}", store);
        assert!(debug_str.contains("Neo4jVectorStore"));
        assert!(debug_str.contains("idx"));
    }

    /// 0.26.0 §1.9: bare-identifier whitelist for interpolated label/property names.
    #[test]
    fn test_validate_cypher_identifier() {
        // Accept plain bare identifiers.
        for good in ["metadata", "embedding", "_x", "a1", "node_label"] {
            assert!(
                validate_cypher_identifier(good).is_ok(),
                "{good:?} should be accepted"
            );
        }
        // Reject anything that is not a bare identifier (injection surface when
        // interpolated verbatim into `node.{prop}` / `(n:{label})`).
        for bad in [
            "",
            "1x",
            "meta data",
            "metadata] DETACH",
            "metadata}",
            "`meta`",
            "a-b",
            "a.b",
        ] {
            assert!(
                validate_cypher_identifier(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    /// 0.26.0 §1.9: the public Cypher translator refuses a non-identifier metadata property.
    #[test]
    fn test_filter_to_cypher_rejects_unsafe_property() {
        let f = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let err = filter_to_cypher(&f, "metadata] RETURN 1").unwrap_err();
        assert!(
            matches!(err, VectorStoreError::ConfigError(_)),
            "expected ConfigError, got {err:?}"
        );
    }

    /// 0.26.0 §1.9: a store configured with an unsafe interpolated value must fail-fast
    /// (ConfigError) before any network call, on every store operation.
    #[tokio::test]
    async fn test_store_op_rejects_unsafe_config_without_network() {
        let config = Neo4jConfig::new("bolt://localhost:7687", "neo4j", "pass", "idx")
            .with_embedding_property("embedding] DETACH DELETE n");
        let store = Neo4jVectorStore::new(config);

        let err = store
            .add_documents(vec![], vec![])
            .await
            .expect_err("unsafe config must fail before the network");
        assert!(
            matches!(err, VectorStoreError::ConfigError(_)),
            "expected ConfigError, got {err:?}"
        );
    }

    /// S3: 单字段条件 → 参数化 Cypher 表达式 + 参数表。
    #[test]
    fn test_filter_to_cypher_field() {
        let f = MetadataFilter::field("lang", FilterOp::Eq, "rust");
        let (expr, params) = filter_to_cypher(&f, "metadata").unwrap();
        assert_eq!(expr, "node.metadata_6c616e67 = $f0v");
        assert_eq!(params["f0v"], "rust");

        let (expr, params) = filter_to_cypher(
            &MetadataFilter::field("year", FilterOp::Gte, 2020),
            "metadata",
        )
        .unwrap();
        assert_eq!(expr, "node.metadata_79656172 >= $f0v");
        assert_eq!(params["f0v"], 2020);

        // Ne → <>(Cypher 的不等于)
        let (expr, _) = filter_to_cypher(
            &MetadataFilter::field("lang", FilterOp::Ne, "rust"),
            "metadata",
        )
        .unwrap();
        assert_eq!(expr, "node.metadata_6c616e67 <> $f0v");
    }

    /// S3: IN/NOT IN → 数组参数。
    #[test]
    fn test_filter_to_cypher_in_nin() {
        let (expr, params) = filter_to_cypher(
            &MetadataFilter::field("tags", FilterOp::In, vec!["a", "b"]),
            "meta",
        )
        .unwrap();
        assert_eq!(expr, "node.meta_74616773 IN $f0v");
        assert_eq!(params["f0v"], serde_json::json!(["a", "b"]));

        let (expr, _) = filter_to_cypher(
            &MetadataFilter::field("tags", FilterOp::Nin, vec!["x"]),
            "meta",
        )
        .unwrap();
        assert_eq!(expr, "NOT node.meta_74616773 IN $f0v");

        // IN 值非数组 → 显式报错
        let err = filter_to_cypher(&MetadataFilter::field("tags", FilterOp::In, "oops"), "meta");
        assert!(matches!(err, Err(VectorStoreError::UnsupportedFilter(_))));
    }

    /// S3: AND/OR 组合 → 括号 + 参数名继续递增不冲突。
    #[test]
    fn test_filter_to_cypher_and_or() {
        let f = MetadataFilter::or(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "python"),
            MetadataFilter::and(vec![
                MetadataFilter::field("lang", FilterOp::Eq, "rust"),
                MetadataFilter::field("year", FilterOp::Gt, 2020),
            ]),
        ]);
        let (expr, params) = filter_to_cypher(&f, "metadata").unwrap();
        assert_eq!(
            expr,
            "(node.metadata_6c616e67 = $f0v) OR ((node.metadata_6c616e67 = $f1v) AND (node.metadata_79656172 > $f2v))"
        );
        assert_eq!(params["f0v"], "python");
        assert_eq!(params["f1v"], "rust");
        assert_eq!(params["f2v"], 2020);
    }

    /// S3: 不可表达的标量比较(对象值)显式报错。
    #[test]
    fn test_filter_to_cypher_unsupported_value() {
        let f = MetadataFilter::field("nested", FilterOp::Eq, serde_json::json!({ "a": 1 }));
        assert!(matches!(
            filter_to_cypher(&f, "metadata"),
            Err(VectorStoreError::UnsupportedFilter(_))
        ));
    }

    /// FA-137: the filter property name is a bare identifier for arbitrary
    /// caller keys and cannot collide between two keys.
    #[test]
    fn metadata_field_property_is_safe_and_collision_free() {
        assert_eq!(
            metadata_field_property("metadata", "lang"),
            "metadata_6c616e67"
        );
        assert_eq!(
            metadata_field_property("metadata", "a b"),
            "metadata_612062"
        );
        assert_ne!(
            metadata_field_property("metadata", "a"),
            metadata_field_property("metadata", "a_")
        );
        for key in ["", "a b", "数据", "x] DETACH DELETE n"] {
            let name = metadata_field_property("metadata", key);
            assert!(
                validate_cypher_identifier(&name).is_ok(),
                "{key:?} produced unsafe property {name:?}"
            );
        }
    }

    /// FA-137 / FA-164: only values with a native Neo4j property type are
    /// mirrored for server-side filtering, and lists must be homogeneous
    /// (integers and floats are distinct Neo4j types).
    #[test]
    fn metadata_value_filterability_matches_neo4j_property_types() {
        use serde_json::json;

        assert!(filterable_metadata_value(&json!("s")).is_some());
        assert!(filterable_metadata_value(&json!(3)).is_some());
        assert!(filterable_metadata_value(&json!(3.5)).is_some());
        assert!(filterable_metadata_value(&json!(true)).is_some());
        assert!(filterable_metadata_value(&json!(["a", "b"])).is_some());
        assert!(filterable_metadata_value(&json!([1, 2])).is_some());
        assert!(filterable_metadata_value(&json!([1.5, 2.5])).is_some());
        assert!(filterable_metadata_value(&json!([true, false])).is_some());

        assert!(filterable_metadata_value(&json!(["a", 1, false])).is_none());
        assert!(filterable_metadata_value(&json!([1, "x"])).is_none());
        assert!(
            filterable_metadata_value(&json!([1, 2.5])).is_none(),
            "Neo4j cannot store a list mixing integer and float"
        );
        assert!(filterable_metadata_value(&json!({"a": 1})).is_none());
        assert!(filterable_metadata_value(&json!([["nested"]])).is_none());
        assert!(filterable_metadata_value(&serde_json::Value::Null).is_none());
    }

    /// FA-137: current writes round-trip JSON text; older map-valued nodes are
    /// still readable and malformed JSON is surfaced, not swallowed.
    #[test]
    fn parses_metadata_json_text_and_legacy_map() {
        use serde_json::json;

        let from_text =
            parse_metadata_property(Some(&json!("{\"lang\":\"rust\",\"year\":2020}"))).unwrap();
        assert_eq!(from_text["lang"], json!("rust"));
        assert_eq!(from_text["year"], json!(2020));

        let from_map = parse_metadata_property(Some(&json!({"lang": "rust"}))).unwrap();
        assert_eq!(from_map["lang"], json!("rust"));

        assert!(parse_metadata_property(None).unwrap().is_empty());
        assert!(parse_metadata_property(Some(&serde_json::Value::Null))
            .unwrap()
            .is_empty());
        assert!(parse_metadata_property(Some(&json!("not json"))).is_err());
    }

    /// FA-137: the write row stores metadata as JSON text (not a map) and
    /// mirrors filterable entries under safe scalar property names.
    #[test]
    fn build_document_rows_serializes_metadata_for_neo4j() {
        use serde_json::json;

        let store = Neo4jVectorStore::new(Neo4jConfig::new(
            "bolt://localhost:7687",
            "neo4j",
            "pass",
            "idx",
        ));
        let documents = vec![Document::new("hello")
            .with_id("d1")
            .with_metadata("lang", "rust")
            .with_metadata("nested", json!({"a": 1}))
            .with_metadata("mixed", json!([1, "x"]))];
        let rows = store
            .build_document_rows(documents, vec![vec![0.1, 0.2]], &["d1".to_string()])
            .unwrap();

        let props = rows[0]["props"].as_object().expect("props map");
        assert_eq!(props["id"], json!("d1"));
        assert_eq!(props["content"], json!("hello"));
        let embedding = props["embedding"].as_array().expect("embedding list");
        assert_eq!(embedding.len(), 2);
        assert!((embedding[0].as_f64().unwrap() - 0.1).abs() < 1e-6);
        assert!((embedding[1].as_f64().unwrap() - 0.2).abs() < 1e-6);

        let metadata = props["metadata"]
            .as_str()
            .expect("metadata must be stored as JSON text");
        let parsed: serde_json::Value = serde_json::from_str(metadata).unwrap();
        assert_eq!(parsed["lang"], json!("rust"));
        assert_eq!(parsed["nested"], json!({"a": 1}));
        assert_eq!(parsed["mixed"], json!([1, "x"]));

        // Scalars are mirrored for server-side filtering; maps and mixed-type
        // lists are not (FA-164) but remain in the JSON blob above.
        assert_eq!(props["metadata_6c616e67"], json!("rust"));
        assert!(!props.contains_key("metadata_6e6573746564"));
        assert!(!props.contains_key("metadata_6d69786564"));
    }

    /// FA-165: the batch write merges into the node and removes only stale
    /// metadata mirrors, never unrelated properties.
    #[test]
    fn write_query_merges_props_and_removes_obsolete_mirrors() {
        let store = Neo4jVectorStore::new(Neo4jConfig::new(
            "bolt://localhost:7687",
            "neo4j",
            "pass",
            "idx",
        ));
        let query = store.write_query();

        assert!(
            query.contains("SET n += row.props"),
            "must merge, not replace: {query}"
        );
        assert!(
            !query.contains("SET n = row.props"),
            "must not wipe unrelated node properties: {query}"
        );
        assert!(
            query.contains("k STARTS WITH $mirror_prefix"),
            "must restrict removal to vector-store mirrors: {query}"
        );
        assert!(
            query.contains("NOT (k IN keys(row.props))"),
            "must keep mirrors still present in the new metadata: {query}"
        );
        assert!(
            query.contains("SET n[obsolete] = NULL"),
            "must delete obsolete mirrors: {query}"
        );
    }
}
