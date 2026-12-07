// lc-vector-stores/src/qdrant.rs
//! Qdrant vector store implementation

use crate::hybrid_native::{NativeHybridQuery, NativeHybridSearch};
use crate::{
    validate_document_id, validate_namespace, Document, FilterOp, MetadataFilter, SearchResult,
    VectorStore, VectorStoreError,
};
use async_trait::async_trait;
use qdrant_client::{
    qdrant::{
        vector_output, vectors_output::VectorsOptions, Condition, CreateCollectionBuilder,
        DeletePointsBuilder, Distance, Filter, Fusion, GetPointsBuilder, PointId, PointStruct,
        PrefetchQuery, PrefetchQueryBuilder, Query, QueryPointsBuilder, Range, ScoredPoint,
        UpsertPointsBuilder, VectorParamsBuilder, VectorsOutput,
    },
    Payload, Qdrant,
};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

/// Qdrant configuration
#[derive(Debug, Clone)]
pub struct QdrantConfig {
    /// Qdrant server URL
    pub url: String,
    /// Collection name
    pub collection_name: String,
    /// Vector dimension
    pub vector_size: usize,
    /// Distance metric
    pub distance: QdrantDistance,
}

/// Qdrant distance metric type
#[derive(Debug, Clone, Copy)]
pub enum QdrantDistance {
    /// Cosine similarity
    Cosine,
    /// Euclidean distance
    Euclid,
    /// Dot product
    Dot,
}

impl From<QdrantDistance> for Distance {
    fn from(dist: QdrantDistance) -> Self {
        match dist {
            QdrantDistance::Cosine => Distance::Cosine,
            QdrantDistance::Euclid => Distance::Euclid,
            QdrantDistance::Dot => Distance::Dot,
        }
    }
}

impl Default for QdrantConfig {
    fn default() -> Self {
        Self {
            url: "http://localhost:6334".to_string(),
            collection_name: "langchainrust".to_string(),
            vector_size: 1536,
            distance: QdrantDistance::Cosine,
        }
    }
}

impl QdrantConfig {
    /// Creates a config from a server URL and collection name; remaining fields use defaults.
    pub fn new(url: impl Into<String>, collection_name: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            collection_name: collection_name.into(),
            ..Default::default()
        }
    }

    /// Sets the vector dimension.
    pub fn with_vector_size(mut self, size: usize) -> Self {
        self.vector_size = size;
        self
    }

    /// Sets the distance metric.
    pub fn with_distance(mut self, distance: QdrantDistance) -> Self {
        self.distance = distance;
        self
    }
}

/// Qdrant vector store
pub struct QdrantVectorStore {
    client: Arc<Qdrant>,
    config: QdrantConfig,
}

impl QdrantVectorStore {
    /// Connects to Qdrant per the config, auto-creating the collection if it does not exist.
    pub async fn new(config: QdrantConfig) -> Result<Self, VectorStoreError> {
        let client = Qdrant::from_url(&config.url).build().map_err(|e| {
            VectorStoreError::ConnectionError(format!("failed to connect to Qdrant: {}", e))
        })?;

        let client = Arc::new(client);

        let exists = client
            .collection_exists(&config.collection_name)
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to check collection: {}", e))
            })?;

        if !exists {
            client
                .create_collection(
                    CreateCollectionBuilder::new(&config.collection_name).vectors_config(
                        VectorParamsBuilder::new(
                            config.vector_size as u64,
                            Distance::from(config.distance),
                        ),
                    ),
                )
                .await
                .map_err(|e| {
                    VectorStoreError::StorageError(format!("failed to create collection: {}", e))
                })?;
        }

        Ok(Self { client, config })
    }

    /// Creates a store from the `QDRANT_URL` and `QDRANT_COLLECTION` environment variables.
    pub async fn from_env() -> Result<Self, VectorStoreError> {
        let url =
            std::env::var("QDRANT_URL").unwrap_or_else(|_| "http://localhost:6334".to_string());
        let collection_name =
            std::env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "langchainrust".to_string());

        Self::new(QdrantConfig::new(url, collection_name)).await
    }

    /// Deletes points matching a metadata key-value pair, returning the actual deleted count.
    pub async fn delete_by_metadata(
        &self,
        key: &str,
        value: &str,
    ) -> Result<usize, VectorStoreError> {
        let filter = Filter::must([Condition::matches(key, value.to_string())]);

        // Q4: count matching points by metadata first, then delete, returning the true deleted count.
        // the old implementation returned Ok(0) after deleting — callers wrongly assumed "nothing was deleted".
        let total = self.count().await as u64;
        let matched = self
            .client
            .query(
                QueryPointsBuilder::new(&self.config.collection_name)
                    .query(vec![0.0; self.config.vector_size])
                    .filter(filter.clone())
                    .limit(total.max(1))
                    .with_payload(false),
            )
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!(
                    "failed to count matching points by metadata: {}",
                    e
                ))
            })?;

        let deleted = matched.result.len();

        if deleted > 0 {
            self.client
                .delete_points(
                    DeletePointsBuilder::new(&self.config.collection_name).points(filter),
                )
                .await
                .map_err(|e| {
                    VectorStoreError::StorageError(format!(
                        "failed to delete points by metadata: {}",
                        e
                    ))
                })?;
        }

        Ok(deleted)
    }

    /// Builds the similarity-query builder, optionally attaching a metadata filter (S3).
    ///
    /// Plain and filtered retrieval share the same result parsing; this only translates
    /// [`MetadataFilter`] into a Qdrant payload `Filter` attached to the builder.
    fn build_query_builder(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<QueryPointsBuilder, VectorStoreError> {
        if query_embedding.len() != self.config.vector_size {
            return Err(VectorStoreError::StorageError(format!(
                "query vector dimension mismatch: expected {}, got {}",
                self.config.vector_size,
                query_embedding.len()
            )));
        }

        let mut builder = QueryPointsBuilder::new(&self.config.collection_name)
            .query(query_embedding.to_vec())
            .limit(k as u64)
            .with_payload(true);

        // Plain and filtered retrieval both stay inside the default namespace;
        // a caller that wants another tenant must use `search_in_namespace`.
        let namespace = namespace_filter("");
        let combined = match filter {
            Some(filter) => Filter::must([
                Condition::from(namespace),
                Condition::from(filter_to_qdrant(filter)?),
            ]),
            None => namespace,
        };
        builder = builder.filter(combined);

        Ok(builder)
    }

    /// Runs the query and parses the payload → [`SearchResult`] (shared by plain, filtered,
    /// and native-hybrid retrieval).
    async fn search_impl(
        &self,
        builder: QueryPointsBuilder,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let search_result = self
            .client
            .query(builder)
            .await
            .map_err(|e| VectorStoreError::StorageError(format!("search failed: {}", e)))?;

        Ok(search_result
            .result
            .into_iter()
            .map(scored_point_to_result)
            .collect())
    }

    /// Writes a batch into one namespace.
    ///
    /// The namespace is stored as a reserved `namespace` payload field, and the
    /// deterministic point id includes it so the same logical id can coexist in
    /// different namespaces.
    async fn add_documents_with_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        if documents.len() != embeddings.len() {
            return Err(VectorStoreError::StorageError(
                "document count and embedding count mismatch".to_string(),
            ));
        }
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        validate_namespace(namespace)?;
        for document in &documents {
            if let Some(id) = &document.id {
                validate_document_id(id)?;
            }
        }
        for embedding in &embeddings {
            if embedding.len() != self.config.vector_size {
                return Err(VectorStoreError::StorageError(format!(
                    "vector dimension mismatch: expected {}, got {}",
                    self.config.vector_size,
                    embedding.len()
                )));
            }
        }

        let mut ids = Vec::new();
        let mut points = Vec::new();
        for (doc, embedding) in documents.into_iter().zip(embeddings) {
            let user_id = doc.id.clone().unwrap_or_else(|| Uuid::new_v4().to_string());
            let internal_uuid =
                deterministic_point_uuid(&self.config.collection_name, namespace, &user_id);
            let point_id = PointId::from(internal_uuid.to_string());

            let mut payload = Payload::new();
            payload.insert("content", doc.content.clone());
            payload.insert("doc_id", user_id.clone());
            payload.insert("namespace", namespace.to_string());
            // FA-45: caller metadata keys that collide with an internal field
            // go into the reserved envelope so they survive the round trip
            // instead of being silently dropped. Non-colliding keys stay at
            // the top level, where server-side filters can reach them.
            let (top_level, envelope) = split_caller_metadata(&doc.metadata);
            for (key, value) in top_level {
                payload.insert(key, value);
            }
            if let Some(envelope) = envelope {
                payload.insert(USER_METADATA_ENVELOPE, envelope);
            }

            points.push(PointStruct::new(point_id, embedding, payload));
            ids.push(user_id);
        }

        self.client
            .upsert_points(UpsertPointsBuilder::new(
                &self.config.collection_name,
                points,
            ))
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to insert documents: {}", e))
            })?;
        Ok(ids)
    }
}

/// Reserved payload keys the store writes for its own bookkeeping.
const RESERVED_PAYLOAD_KEYS: [&str; 3] = ["content", "doc_id", "namespace"];

/// Reserved payload key holding caller metadata that would otherwise collide
/// with an internal field.
const USER_METADATA_ENVELOPE: &str = "_lc_user_metadata";

/// Splits caller metadata into top-level payload entries and the reserved
/// envelope.
///
/// FA-45: keys named `content` / `doc_id` / `namespace` would otherwise be
/// overwritten by internal fields (or skipped on write), so they are preserved
/// inside [`USER_METADATA_ENVELOPE`] and merged back on read. All other keys
/// stay top-level and remain filterable.
fn split_caller_metadata(
    metadata: &HashMap<String, Value>,
) -> (Vec<(String, Value)>, Option<Value>) {
    let mut top_level = Vec::new();
    let mut envelope = serde_json::Map::new();
    for (key, value) in metadata {
        if RESERVED_PAYLOAD_KEYS.contains(&key.as_str()) || key == USER_METADATA_ENVELOPE {
            envelope.insert(key.clone(), value.clone());
        } else {
            top_level.push((key.clone(), value.clone()));
        }
    }
    let envelope = if envelope.is_empty() {
        None
    } else {
        Some(Value::Object(envelope))
    };
    (top_level, envelope)
}

/// Builds caller-visible metadata from a Qdrant payload map, merging any
/// colliding keys out of the reserved envelope.
fn metadata_from_payload(
    payload: &HashMap<String, qdrant_client::qdrant::Value>,
) -> HashMap<String, Value> {
    let mut metadata = HashMap::new();
    for (key, value) in payload {
        if RESERVED_PAYLOAD_KEYS.contains(&key.as_str()) {
            continue;
        }
        if key == USER_METADATA_ENVELOPE {
            // Restore colliding caller keys; the envelope itself is internal.
            if let Some(Value::Object(fields)) = payload_value_to_json(value) {
                metadata.extend(fields);
            }
            continue;
        }
        // M-21: preserve the original value (number / bool / object), not just
        // strings — previously numeric/bool metadata was silently dropped on
        // round-trip (server-side filtering matched, but the returned type was lost).
        if let Some(json) = payload_value_to_json(value) {
            metadata.insert(key.clone(), json);
        }
    }
    metadata
}

/// Payload filter selecting exactly one namespace.
fn namespace_filter(namespace: &str) -> Filter {
    if namespace.is_empty() {
        // Matches both an empty string and a missing field, so documents
        // written before namespace support stay in the default namespace.
        Filter::must([Condition::is_empty("namespace")])
    } else {
        Filter::must([Condition::matches("namespace", namespace.to_string())])
    }
}

/// Converts a Qdrant payload [`Value`] to a [`serde_json::Value`].
///
/// Qdrant's high-level payload `Value` and serde's `JsonValue` are distinct types;
/// `Document` metadata is `serde_json::Value`, so retrieval must transcode rather
/// than clone. `Value`'s `Serialize` impl is total over its well-formed `Kind`s, so
/// conversion only fails in practice on a malformed value, which we drop (and the
/// caller's `Option` makes explicit) instead of failing the whole search.
fn payload_value_to_json(value: &qdrant_client::qdrant::Value) -> Option<serde_json::Value> {
    serde_json::to_value(value.clone()).ok()
}

/// Extracts the dense vector data from a Qdrant vectors output (FA-97).
///
/// The store writes one unnamed dense vector, so the unnamed vector is
/// preferred. A collection configured with a single named vector returns it
/// through `VectorsOptions::Vectors`; that sole entry is used rather than
/// reporting a false `None`. Qdrant's conventional names for the default
/// vector (`""` and `"default"`) are tried next if several named vectors
/// exist, and anything else is ambiguous, so it yields `None`.
fn dense_vector_from_output(vectors: Option<&VectorsOutput>) -> Option<Vec<f32>> {
    let vectors = vectors?;
    if let Some(vector) = vectors.get_vector() {
        return dense_vector_data(vector);
    }
    let Some(VectorsOptions::Vectors(named)) = vectors.vectors_options.as_ref() else {
        return None;
    };
    if let Some(vector) = named
        .vectors
        .get("")
        .or_else(|| named.vectors.get("default"))
    {
        return dense_vector_data(vector.clone().into_vector());
    }
    if named.vectors.len() == 1 {
        return named
            .vectors
            .values()
            .next()
            .and_then(|vector| dense_vector_data(vector.clone().into_vector()));
    }
    None
}

/// Returns the data of a dense vector, rejecting sparse/multi/other forms.
fn dense_vector_data(vector: vector_output::Vector) -> Option<Vec<f32>> {
    match vector {
        vector_output::Vector::Dense(dense) => Some(dense.data),
        _ => None,
    }
}

/// Maps a Qdrant `ScoredPoint` to a [`SearchResult`].
///
/// Pure (0.21.0 S4.3): extracted from the inline map so the native-hybrid path
/// shares the exact same payload conventions (`content` / `doc_id` / metadata
/// pass-through) and can be unit-tested without a server.
pub(crate) fn scored_point_to_result(scored_point: ScoredPoint) -> SearchResult {
    let payload = scored_point.payload;

    let content = payload
        .get("content")
        .and_then(|v| v.as_str())
        .map(|s| s.as_str())
        .unwrap_or("")
        .to_string();

    let id = payload
        .get("doc_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let metadata = metadata_from_payload(&payload);

    SearchResult {
        document: Document {
            content,
            metadata,
            id,
        },
        score: scored_point.score,
    }
}

// ============================================================================
// S3: MetadataFilter → Qdrant payload Filter translation
// ============================================================================

/// Match condition for a single scalar value: strings/integers/booleans go through `Match`
/// directly, anything else returns [`UnsupportedFilter`](VectorStoreError::UnsupportedFilter).
///
/// Qdrant's `Match` only supports integer exact matching (no floats); floats with an integral
/// value (e.g. `2020.0`) are normalized to i64, and true decimals cannot be expressed exactly,
/// so they error out honestly.
fn match_condition(key: &str, value: &Value) -> Result<Condition, VectorStoreError> {
    match value {
        Value::String(s) => Ok(Condition::matches(key, s.clone())),
        Value::Bool(b) => Ok(Condition::matches(key, *b)),
        Value::Number(n) => {
            let int = n
                .as_i64()
                .or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64));
            match int {
                Some(i) => Ok(Condition::matches(key, i)),
                None => Err(VectorStoreError::UnsupportedFilter(format!(
                    "Qdrant match condition requires an integer, string, or boolean value, got {n}"
                ))),
            }
        }
        other => Err(VectorStoreError::UnsupportedFilter(format!(
            "Qdrant match condition requires a scalar value, got {other}"
        ))),
    }
}

/// Single-field condition → Qdrant `Condition`.
///
/// - `Eq` → a `must` match; `Ne` → a `must_not` match.
/// - `Gt/Gte/Lt/Lte` → numeric range [`Condition::range`].
/// - `In` → a `should` set of matches (any hit); `Nin` → a `must_not` set (all excluded).
fn field_to_condition(
    key: &str,
    op: FilterOp,
    value: &Value,
) -> Result<Condition, VectorStoreError> {
    match op {
        FilterOp::Eq => match_condition(key, value),
        FilterOp::Ne => Ok(Condition::from(Filter::must_not([match_condition(
            key, value,
        )?]))),
        FilterOp::Gt | FilterOp::Gte | FilterOp::Lt | FilterOp::Lte => {
            let num = value.as_f64().ok_or_else(|| {
                VectorStoreError::UnsupportedFilter(format!(
                    "Qdrant range condition requires a numeric value, got {value}"
                ))
            })?;
            let mut range = Range::default();
            match op {
                FilterOp::Gt => range.gt = Some(num),
                FilterOp::Gte => range.gte = Some(num),
                FilterOp::Lt => range.lt = Some(num),
                FilterOp::Lte => range.lte = Some(num),
                other => {
                    return Err(VectorStoreError::UnsupportedFilter(format!(
                        "Qdrant range condition received non-range op {other:?}"
                    )));
                }
            }
            Ok(Condition::range(key, range))
        }
        FilterOp::In | FilterOp::Nin => {
            let set = value.as_array().ok_or_else(|| {
                VectorStoreError::UnsupportedFilter(format!(
                    "Qdrant {:?} condition requires an array value, got {value}",
                    op
                ))
            })?;
            // Qdrant treats an empty should as always-true, so an empty In ("always false") cannot be expressed; reject explicitly.
            if set.is_empty() && op == FilterOp::In {
                return Err(VectorStoreError::UnsupportedFilter(
                    "Qdrant In condition with an empty array cannot be expressed".to_string(),
                ));
            }
            let conds: Result<Vec<Condition>, _> =
                set.iter().map(|v| match_condition(key, v)).collect();
            match op {
                FilterOp::In => Ok(Condition::from(Filter::should(conds?))),
                FilterOp::Nin => Ok(Condition::from(Filter::must_not(conds?))),
                other => Err(VectorStoreError::UnsupportedFilter(format!(
                    "Qdrant set condition received non-set op {other:?}"
                ))),
            }
        }
    }
}

/// [`MetadataFilter`] subtree → a single `Condition` (And/Or expressed as nested Filters).
///
/// Qdrant's `Condition` natively supports a `Filter` variant (`From<Filter> for Condition`),
/// so arbitrary boolean nesting lands correctly in the underlying payload filter, rather than
/// simply concatenating a should vector at the top level (which would lose semantics in
/// AND(OR, OR) scenarios).
fn to_condition(filter: &MetadataFilter) -> Result<Condition, VectorStoreError> {
    match filter {
        MetadataFilter::Field { key, op, value } => field_to_condition(key, *op, value),
        MetadataFilter::And(items) => {
            let conds: Result<Vec<Condition>, _> = items.iter().map(to_condition).collect();
            Ok(Condition::from(Filter::must(conds?)))
        }
        MetadataFilter::Or(items) => {
            let conds: Result<Vec<Condition>, _> = items.iter().map(to_condition).collect();
            Ok(Condition::from(Filter::should(conds?)))
        }
    }
}

/// [`MetadataFilter`] → Qdrant payload `Filter`.
///
/// The top level is always wrapped in `must` (an empty `And` is always true, a single condition
/// matches directly, `Or` goes through a nested should).
pub fn filter_to_qdrant(filter: &MetadataFilter) -> Result<Filter, VectorStoreError> {
    Ok(Filter::must([to_condition(filter)?]))
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn add_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // 0.22.0 C5: the internal point id is deterministic (UUIDv5 over the
        // user doc id + namespace), so re-adding a document upserts it instead
        // of creating parallel duplicates.
        self.add_documents_with_namespace(documents, embeddings, "")
            .await
    }

    async fn add_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        validate_namespace(namespace)?;
        self.add_documents_with_namespace(documents, embeddings, namespace)
            .await
    }

    async fn upsert_documents(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
    ) -> Result<Vec<String>, VectorStoreError> {
        // Qdrant point ids are deterministic and the write already uses
        // `upsert_points`, so this is the same operation without the trait
        // default's delete-then-add round trip.
        self.add_documents(documents, embeddings).await
    }

    fn upsert_is_in_place(&self) -> bool {
        // Deterministic point ids written through `upsert_points`.
        true
    }

    async fn upsert_documents_in_namespace(
        &self,
        documents: Vec<Document>,
        embeddings: Vec<Vec<f32>>,
        namespace: &str,
    ) -> Result<Vec<String>, VectorStoreError> {
        // Qdrant point ids are deterministic, so an upsert is the same write.
        self.add_documents_in_namespace(documents, embeddings, namespace)
            .await
    }

    async fn search_in_namespace(
        &self,
        query_embedding: &[f32],
        k: usize,
        namespace: &str,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        validate_namespace(namespace)?;
        if query_embedding.len() != self.config.vector_size {
            return Err(VectorStoreError::StorageError(format!(
                "query vector dimension mismatch: expected {}, got {}",
                self.config.vector_size,
                query_embedding.len()
            )));
        }
        let builder = QueryPointsBuilder::new(&self.config.collection_name)
            .query(query_embedding.to_vec())
            .limit(k as u64)
            .with_payload(true)
            .filter(namespace_filter(namespace));
        self.search_impl(builder).await
    }

    async fn delete_in_namespace(&self, id: &str, namespace: &str) -> Result<(), VectorStoreError> {
        validate_namespace(namespace)?;
        let filter = Filter::must([
            Condition::matches("doc_id", id.to_string()),
            Condition::from(namespace_filter(namespace)),
        ]);
        self.client
            .delete_points(DeletePointsBuilder::new(&self.config.collection_name).points(filter))
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!(
                    "failed to delete document in namespace: {}",
                    e
                ))
            })?;
        Ok(())
    }

    async fn similarity_search(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let builder = self.build_query_builder(query_embedding, k, None)?;
        self.search_impl(builder).await
    }

    /// S3: similarity search with metadata filtering — filtering is delegated to the server (payload filter).
    async fn similarity_search_with_filter(
        &self,
        query_embedding: &[f32],
        k: usize,
        filter: Option<&MetadataFilter>,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        let builder = self.build_query_builder(query_embedding, k, filter)?;
        self.search_impl(builder).await
    }

    async fn get_document(&self, id: &str) -> Result<Option<Document>, VectorStoreError> {
        // Only the default namespace: a namespaced document with the same
        // logical id must not leak through the un-namespaced getter.
        let filter = Filter::must([
            Condition::matches("doc_id", id.to_string()),
            Condition::from(namespace_filter("")),
        ]);

        let results = self
            .client
            .query(
                QueryPointsBuilder::new(&self.config.collection_name)
                    .query(vec![0.0; self.config.vector_size])
                    .filter(filter)
                    .limit(1)
                    .with_payload(true),
            )
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to get document: {}", e))
            })?;

        if let Some(point) = results.result.first() {
            let payload_map = point.payload.clone();

            let content = payload_map
                .get("content")
                .and_then(|v| v.as_str())
                .map(|s| s.as_str())
                .unwrap_or("")
                .to_string();

            let doc_id = payload_map
                .get("doc_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            let metadata = metadata_from_payload(&payload_map);

            Ok(Some(Document {
                content,
                metadata,
                id: doc_id,
            }))
        } else {
            Ok(None)
        }
    }

    async fn get_embedding(&self, id: &str) -> Result<Option<Vec<f32>>, VectorStoreError> {
        // Default namespace only (see `get_document`).
        let filter = Filter::must([
            Condition::matches("doc_id", id.to_string()),
            Condition::from(namespace_filter("")),
        ]);

        let results = self
            .client
            .query(
                QueryPointsBuilder::new(&self.config.collection_name)
                    .query(vec![0.0; self.config.vector_size])
                    .filter(filter)
                    .limit(1)
                    .with_payload(true)
                    // FA-97: Qdrant omits vectors unless asked for them, so the
                    // previous request returned payload only and this method
                    // reported an existing embedding as `None`.
                    .with_vectors(true),
            )
            .await
            .map_err(|e| VectorStoreError::StorageError(format!("failed to get vector: {}", e)))?;

        let Some(point) = results.result.first() else {
            return Ok(None);
        };
        if let Some(vector) = dense_vector_from_output(point.vectors.as_ref()) {
            return Ok(Some(vector));
        }

        // FA-97: a server or proxy can still answer a query without vectors.
        // Re-fetch the exact returned point by id with vectors enabled so a
        // payload-only response is not mistaken for a missing embedding.
        let Some(point_id) = point.id.clone() else {
            return Ok(None);
        };
        let fetched = self
            .client
            .get_points(
                GetPointsBuilder::new(&self.config.collection_name, vec![point_id])
                    .with_vectors(true),
            )
            .await
            .map_err(|e| VectorStoreError::StorageError(format!("failed to get vector: {}", e)))?;

        Ok(fetched
            .result
            .first()
            .and_then(|point| dense_vector_from_output(point.vectors.as_ref())))
    }

    async fn delete_document(&self, id: &str) -> Result<(), VectorStoreError> {
        // Default namespace only (see `get_document`).
        let filter = Filter::must([
            Condition::matches("doc_id", id.to_string()),
            Condition::from(namespace_filter("")),
        ]);

        self.client
            .delete_points(DeletePointsBuilder::new(&self.config.collection_name).points(filter))
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to delete document: {}", e))
            })?;

        Ok(())
    }

    async fn count(&self) -> usize {
        let info = self
            .client
            .collection_info(&self.config.collection_name)
            .await;

        info.map(|i| i.result.and_then(|r| r.points_count).unwrap_or(0) as usize)
            .unwrap_or(0)
    }

    async fn clear(&self) -> Result<(), VectorStoreError> {
        let collection_name = self.config.collection_name.clone();

        self.client
            .delete_collection(&collection_name)
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to delete collection: {}", e))
            })?;

        self.client
            .create_collection(
                CreateCollectionBuilder::new(&collection_name).vectors_config(
                    VectorParamsBuilder::new(
                        self.config.vector_size as u64,
                        Distance::from(self.config.distance),
                    ),
                ),
            )
            .await
            .map_err(|e| {
                VectorStoreError::StorageError(format!("failed to recreate collection: {}", e))
            })?;

        Ok(())
    }
}

/// 0.22.0 C5: deterministic internal point id — UUIDv5 over
/// `(collection_name, user_doc_id)` in a fixed namespace. Same document in
/// the same collection always maps to the same point, so re-ingesting a
/// document **upserts** it instead of creating parallel duplicate vectors.
fn deterministic_point_uuid(collection: &str, namespace: &str, doc_id: &str) -> Uuid {
    // Fixed namespace (any constant UUID works; this one is a reserved
    // example namespace so we are not colliding with DNS/OID/URL names).
    let uuid_namespace = uuid::uuid!("167f0e54-3d37-4a72-a58b-8b2a1c6d5f10");
    // Keep the pre-namespace key for the default namespace so existing points
    // keep the same id (re-ingest stays an upsert, not a duplicate).
    //
    // Non-empty namespaces use a `\0` marker plus byte-length prefixes. `\0`
    // cannot appear in a validated document id, so a default-namespace key can
    // never collide with a namespaced one, and the length prefixes make
    // `(namespace, doc_id)` decomposition unambiguous even when either side
    // contains `:` (the old `collection:namespace:doc_id` let `(a:b, c)` and
    // `(a, b:c)` map to the same point).
    let key = if namespace.is_empty() {
        format!("{collection}:{doc_id}")
    } else {
        format!(
            "{collection}:\u{0}{}:{namespace}{}:{doc_id}",
            namespace.len(),
            doc_id.len()
        )
    };
    Uuid::new_v5(&uuid_namespace, key.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = QdrantConfig::default();
        assert_eq!(config.url, "http://localhost:6334");
        assert_eq!(config.collection_name, "langchainrust");
        assert_eq!(config.vector_size, 1536);
    }

    #[test]
    fn test_config_builder() {
        let config = QdrantConfig::new("http://custom:6334", "test_collection")
            .with_vector_size(3072)
            .with_distance(QdrantDistance::Euclid);

        assert_eq!(config.url, "http://custom:6334");
        assert_eq!(config.collection_name, "test_collection");
        assert_eq!(config.vector_size, 3072);
        assert!(matches!(config.distance, QdrantDistance::Euclid));
    }

    /// FA-45: caller metadata keys that collide with an internal payload field
    /// round-trip through the reserved envelope instead of being dropped.
    #[test]
    fn reserved_metadata_roundtrips_through_envelope() {
        let mut caller = HashMap::new();
        caller.insert("content".to_string(), serde_json::json!("caller body"));
        caller.insert("doc_id".to_string(), serde_json::json!("caller-id"));
        caller.insert("source".to_string(), serde_json::json!("x"));

        let (top_level, envelope) = split_caller_metadata(&caller);
        assert_eq!(
            top_level.len(),
            1,
            "only the non-colliding key stays top-level"
        );
        let envelope = envelope.expect("reserved keys use the envelope");

        let mut payload = Payload::new();
        payload.insert("content", "real body");
        payload.insert("doc_id", "real-id");
        payload.insert("namespace", "");
        for (key, value) in top_level {
            payload.insert(key, value);
        }
        payload.insert(USER_METADATA_ENVELOPE, envelope);

        let stored: HashMap<String, qdrant_client::qdrant::Value> = payload.into();
        let restored = metadata_from_payload(&stored);
        assert_eq!(
            restored.get("content").and_then(Value::as_str),
            Some("caller body")
        );
        assert_eq!(
            restored.get("doc_id").and_then(Value::as_str),
            Some("caller-id")
        );
        assert_eq!(restored.get("source").and_then(Value::as_str), Some("x"));
        assert!(!restored.contains_key(USER_METADATA_ENVELOPE));
    }

    /// S3: single-field Eq → must match condition.
    #[test]
    fn test_filter_to_qdrant_eq() {
        let f = filter_to_qdrant(&MetadataFilter::field("lang", FilterOp::Eq, "rust")).unwrap();
        let expected = Filter::must([Condition::matches("lang", "rust".to_string())]);
        assert_eq!(f, expected);
    }

    /// S3: integral floats normalized to i64; Ne → must_not.
    #[test]
    fn test_filter_to_qdrant_ne_number() {
        let f = filter_to_qdrant(&MetadataFilter::field("year", FilterOp::Ne, 2020.0)).unwrap();
        let expected = Filter::must([Condition::from(Filter::must_not([Condition::matches(
            "year", 2020_i64,
        )]))]);
        assert_eq!(f, expected);
    }

    /// S3: Gt/Gte/Lt/Lte → numeric range.
    #[test]
    fn test_filter_to_qdrant_range() {
        let f = filter_to_qdrant(&MetadataFilter::field("year", FilterOp::Gte, 2020)).unwrap();
        let expected = Filter::must([Condition::range(
            "year",
            Range {
                gte: Some(2020.0),
                ..Default::default()
            },
        )]);
        assert_eq!(f, expected);
    }

    /// S3: In → a should set of matches; Nin → a must_not set.
    #[test]
    fn test_filter_to_qdrant_in_nin() {
        let f =
            filter_to_qdrant(&MetadataFilter::field("tag", FilterOp::In, vec!["a", "b"])).unwrap();
        let expected = Filter::must([Condition::from(Filter::should([
            Condition::matches("tag", "a".to_string()),
            Condition::matches("tag", "b".to_string()),
        ]))]);
        assert_eq!(f, expected);

        let f = filter_to_qdrant(&MetadataFilter::field("tag", FilterOp::Nin, vec!["a"])).unwrap();
        let expected = Filter::must([Condition::from(Filter::must_not([Condition::matches(
            "tag",
            "a".to_string(),
        )]))]);
        assert_eq!(f, expected);
    }

    /// S3: AND/OR combination → nested Filter conditions (not flattened, preserving AND(OR,OR) semantics).
    #[test]
    fn test_filter_to_qdrant_and_or() {
        let f = MetadataFilter::and(vec![
            MetadataFilter::field("lang", FilterOp::Eq, "rust"),
            MetadataFilter::or(vec![
                MetadataFilter::field("year", FilterOp::Gte, 2020),
                MetadataFilter::field("tag", FilterOp::In, vec!["ml"]),
            ]),
        ]);
        let expected = Filter::must([Condition::from(Filter::must([
            Condition::matches("lang", "rust".to_string()),
            Condition::from(Filter::should([
                Condition::range(
                    "year",
                    Range {
                        gte: Some(2020.0),
                        ..Default::default()
                    },
                ),
                Condition::from(Filter::should([Condition::matches(
                    "tag",
                    "ml".to_string(),
                )])),
            ])),
        ]))]);
        assert_eq!(filter_to_qdrant(&f).unwrap(), expected);
    }

    /// S3: inexpressible constructs honestly report UnsupportedFilter.
    #[test]
    fn test_filter_to_qdrant_unsupported() {
        // Qdrant Match does not support float exact matching.
        let float_eq = filter_to_qdrant(&MetadataFilter::field("score", FilterOp::Eq, 0.5));
        assert!(matches!(
            float_eq,
            Err(VectorStoreError::UnsupportedFilter(_))
        ));

        // range conditions require a numeric value.
        let range_on_str = filter_to_qdrant(&MetadataFilter::field("year", FilterOp::Gt, "abc"));
        assert!(matches!(
            range_on_str,
            Err(VectorStoreError::UnsupportedFilter(_))
        ));

        // an empty In cannot be expressed (Qdrant treats an empty should as always-true).
        let empty_in = filter_to_qdrant(&MetadataFilter::field(
            "tag",
            FilterOp::In,
            Vec::<String>::new(),
        ));
        assert!(matches!(
            empty_in,
            Err(VectorStoreError::UnsupportedFilter(_))
        ));
    }

    /// FA-97: the unnamed dense vector is returned from a vectors output.
    #[test]
    fn dense_vector_reads_unnamed_vector() {
        let output = VectorsOutput {
            vectors_options: Some(VectorsOptions::Vector(
                qdrant_client::qdrant::VectorOutput {
                    vector: Some(vector_output::Vector::Dense(
                        qdrant_client::qdrant::DenseVector {
                            data: vec![0.25, 0.5, 0.75],
                        },
                    )),
                    ..Default::default()
                },
            )),
        };
        assert_eq!(
            dense_vector_from_output(Some(&output)),
            Some(vec![0.25, 0.5, 0.75])
        );
    }

    /// FA-97: a collection with one named vector must not report `None`.
    #[test]
    fn dense_vector_reads_single_named_vector() {
        let named = qdrant_client::qdrant::NamedVectorsOutput {
            vectors: HashMap::from([(
                "custom".to_string(),
                qdrant_client::qdrant::VectorOutput {
                    vector: Some(vector_output::Vector::Dense(
                        qdrant_client::qdrant::DenseVector {
                            data: vec![1.0, 2.0],
                        },
                    )),
                    ..Default::default()
                },
            )]),
        };
        let output = VectorsOutput {
            vectors_options: Some(VectorsOptions::Vectors(named)),
        };
        assert_eq!(
            dense_vector_from_output(Some(&output)),
            Some(vec![1.0, 2.0])
        );
    }

    /// FA-97: payload-only (absent vectors) is a genuine `None`, not a panic,
    /// and sparse vectors are not mistaken for dense embeddings.
    #[test]
    fn dense_vector_handles_missing_and_non_dense_output() {
        assert_eq!(dense_vector_from_output(None), None);
        assert_eq!(
            dense_vector_from_output(Some(&VectorsOutput::default())),
            None
        );

        let sparse = VectorsOutput {
            vectors_options: Some(VectorsOptions::Vector(
                qdrant_client::qdrant::VectorOutput {
                    vector: Some(vector_output::Vector::Sparse(
                        qdrant_client::qdrant::SparseVector {
                            values: vec![1.0],
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                },
            )),
        };
        assert_eq!(dense_vector_from_output(Some(&sparse)), None);
    }
}

// ============================================================================
// 0.21.0 S4.3: engine-native hybrid fusion (Query API, server-side RRF/DBSF)
// ============================================================================

#[async_trait]
impl NativeHybridSearch for QdrantVectorStore {
    /// Qdrant >= 1.10 serves the Query API with server-side fusion. The client
    /// crate is version-locked (1.18) so the request shape is compile-time
    /// verified; a too-old *server* surfaces its own error from the query.
    fn supports_native_hybrid(&self) -> bool {
        true
    }

    async fn native_hybrid_search(
        &self,
        query: &NativeHybridQuery,
    ) -> Result<Vec<SearchResult>, VectorStoreError> {
        // One prefetch branch per query vector; the engine fuses them.
        let prefetch_limit = query.effective_prefetch_limit();
        let prefetches: Vec<PrefetchQuery> = query
            .query_vectors
            .iter()
            .map(|vector| {
                PrefetchQueryBuilder::default()
                    .query(vector.clone())
                    .limit(prefetch_limit)
                    .build()
            })
            .collect();

        let mut builder = QueryPointsBuilder::new(&self.config.collection_name)
            .prefetch(prefetches)
            .query(Query::new_fusion(Fusion::from(query.fusion)))
            .limit(query.limit as u64)
            .with_payload(true);

        if let Some(filter) = &query.filter {
            builder = builder.filter(filter_to_qdrant(filter)?);
        }

        self.search_impl(builder).await
    }
}

#[cfg(test)]
mod hybrid_native_tests {
    use super::*;
    use crate::hybrid_native::fixtures::scored_point as fixture_point;

    /// Mapping follows the same payload conventions as plain search:
    /// content -> content, doc_id -> id, other string fields -> metadata.
    #[test]
    fn scored_point_maps_to_search_result() {
        let result = scored_point_to_result(fixture_point(1, 0.98, "rust doc", "docs"));
        assert_eq!(result.document.content, "rust doc");
        assert_eq!(result.document.id, None, "no doc_id payload -> no id");
        assert_eq!(result.score, 0.98);
        assert_eq!(
            result
                .document
                .metadata
                .get("source")
                .and_then(|v| v.as_str()),
            Some("docs")
        );
        assert!(
            !result.document.metadata.contains_key("content"),
            "content is not duplicated into metadata"
        );
    }

    /// doc_id payload becomes the document id.
    #[test]
    fn doc_id_payload_becomes_document_id() {
        let mut point = fixture_point(2, 0.9, "hello", "docs");
        point.payload.insert(
            "doc_id".to_string(),
            qdrant_client::qdrant::Value::from("doc-42"),
        );
        let result = scored_point_to_result(point);
        assert_eq!(result.document.id.as_deref(), Some("doc-42"));
    }

    /// Live end-to-end native fusion (needs a real Qdrant; run with
    /// `--ignored` and `QDRANT_URL` set, e.g. `http://localhost:6334`).
    /// Verifies the Query API path (prefetch branches + server-side RRF)
    /// returns results shaped like the plain-search path.
    #[tokio::test]
    #[ignore = "requires a live Qdrant server (QDRANT_URL)"]
    async fn native_hybrid_search_end_to_end() {
        let url = std::env::var("QDRANT_URL").unwrap_or_else(|_| "http://localhost:6334".into());
        let store = QdrantVectorStore::new(
            crate::QdrantConfig::new(url, "lc-native-hybrid-test")
                .with_vector_size(4)
                .with_distance(crate::QdrantDistance::Dot),
        )
        .await
        .expect("connect to Qdrant");

        let docs = vec![
            Document::new("alpha document"),
            Document::new("beta document"),
            Document::new("gamma document"),
        ];
        let embeddings = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ];
        store.add_documents(docs, embeddings).await.unwrap();

        let query =
            NativeHybridQuery::new(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.9, 0.1, 0.0, 0.0]], 2)
                .unwrap();
        assert!(store.supports_native_hybrid());
        let results = store.native_hybrid_search(&query).await.unwrap();
        assert_eq!(results.len(), 2, "fused top-2");
        assert_eq!(results[0].document.content, "alpha document");
    }
}
