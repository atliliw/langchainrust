//! Graph persistence backends (B4).
//!
//! [`GraphPersistence`] snapshots the whole [`GraphStore`] (entities, relations,
//! communities, summaries). Three backends ship in the default build:
//!
//! - [`FileGraphPersistence`] — JSON file, atomic replace;
//! - [`MemoryGraphPersistence`] — in-process snapshot (tests / hand-off);
//! - [`Neo4jGraphPersistence`] — one `LCGraphSnapshot` node via the Neo4j HTTP
//!   transactional endpoint (no driver dependency).
//!
//! Postgres is available behind the `graph-postgres` feature
//! (`PostgresGraphPersistence`, one row per snapshot name).

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::graph_store::GraphStore;
use super::GraphRAGError;

/// Whole-graph snapshot backend.
#[async_trait]
pub trait GraphPersistence: Send + Sync {
    /// Persists `graph`, replacing any previous snapshot.
    async fn save(&self, graph: &GraphStore) -> Result<(), GraphRAGError>;

    /// Loads the snapshot, or `None` when none exists.
    async fn load(&self) -> Result<Option<GraphStore>, GraphRAGError>;
}

// ── File ───────────────────────────────────────────────────────────────────

/// JSON-file persistence.
#[derive(Debug, Clone)]
pub struct FileGraphPersistence {
    path: PathBuf,
}

impl FileGraphPersistence {
    /// Creates a backend for `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Snapshot path.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[async_trait]
impl GraphPersistence for FileGraphPersistence {
    async fn save(&self, graph: &GraphStore) -> Result<(), GraphRAGError> {
        let graph = graph.clone();
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || graph.save_to_file(path))
            .await
            .map_err(|e| GraphRAGError::PersistenceError(format!("save task failed: {e}")))?
            .map_err(GraphRAGError::PersistenceError)
    }

    async fn load(&self) -> Result<Option<GraphStore>, GraphRAGError> {
        if !self.path.exists() {
            return Ok(None);
        }
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || GraphStore::load_from_file(path))
            .await
            .map_err(|e| GraphRAGError::PersistenceError(format!("load task failed: {e}")))?
            .map(Some)
            .map_err(GraphRAGError::PersistenceError)
    }
}

// ── Memory ─────────────────────────────────────────────────────────────────

/// In-process snapshot slot.
#[derive(Debug, Clone, Default)]
pub struct MemoryGraphPersistence {
    snapshot: Arc<RwLock<Option<GraphStore>>>,
}

impl MemoryGraphPersistence {
    /// Creates an empty backend.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl GraphPersistence for MemoryGraphPersistence {
    async fn save(&self, graph: &GraphStore) -> Result<(), GraphRAGError> {
        *self.snapshot.write().await = Some(graph.clone());
        Ok(())
    }

    async fn load(&self) -> Result<Option<GraphStore>, GraphRAGError> {
        Ok(self.snapshot.read().await.clone())
    }
}

// ── Neo4j (HTTP transactional endpoint) ────────────────────────────────────

/// Persists the snapshot as one `LCGraphSnapshot` node over Neo4j's HTTP API.
#[derive(Debug, Clone)]
pub struct Neo4jGraphPersistence {
    endpoint: String,
    authorization: Option<String>,
    name: String,
    client: reqwest::Client,
}

impl Neo4jGraphPersistence {
    /// Creates a backend for `url` (e.g. `http://127.0.0.1:7474`) using the
    /// default database's transactional endpoint.
    pub fn new(
        url: impl Into<String>,
        user: Option<&str>,
        password: Option<&str>,
        name: impl Into<String>,
    ) -> Self {
        let authorization = match (user, password) {
            (Some(user), Some(password)) => Some(format!(
                "Basic {}",
                base64_encode(&format!("{user}:{password}"))
            )),
            _ => None,
        };
        Self {
            endpoint: format!("{}/db/neo4j/tx/commit", url.into().trim_end_matches('/')),
            authorization,
            name: name.into(),
            client: reqwest::Client::new(),
        }
    }

    /// The snapshot node's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Cypher statement used by [`Self::save`].
    pub fn save_request(&self, snapshot: &str) -> Value {
        json!({
            "statements": [{
                "statement": "MERGE (g:LCGraphSnapshot {name: $name}) SET g.snapshot = $snapshot",
                "parameters": {"name": self.name, "snapshot": snapshot}
            }]
        })
    }

    /// Cypher statement used by [`Self::load`].
    pub fn load_request(&self) -> Value {
        json!({
            "statements": [{
                "statement": "MATCH (g:LCGraphSnapshot {name: $name}) RETURN g.snapshot AS snapshot",
                "parameters": {"name": self.name}
            }]
        })
    }

    async fn post(&self, body: &Value) -> Result<Value, GraphRAGError> {
        let mut request = self.client.post(&self.endpoint).json(body);
        if let Some(authorization) = &self.authorization {
            request = request.header("authorization", authorization);
        }
        let response = request
            .send()
            .await
            .map_err(|e| GraphRAGError::PersistenceError(format!("Neo4j request failed: {e}")))?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|e| GraphRAGError::PersistenceError(format!("Neo4j read failed: {e}")))?;
        if !status.is_success() {
            return Err(GraphRAGError::PersistenceError(format!(
                "Neo4j HTTP {status}: {text}"
            )));
        }
        serde_json::from_str(&text)
            .map(|response: Value| {
                // FA-49: Neo4j reports statement failures inside an HTTP 200
                // body via a nonempty `errors` array; treating it as success
                // would claim a save/load that never happened.
                let errors = transactional_errors(&response);
                if errors.is_empty() {
                    Ok(response)
                } else {
                    Err(GraphRAGError::PersistenceError(format!(
                        "Neo4j transactional error(s): {}",
                        errors.join("; ")
                    )))
                }
            })
            .map_err(|e| GraphRAGError::PersistenceError(format!("Neo4j JSON parse: {e}")))?
    }
}

/// Extracts human-readable messages from a Neo4j transactional response's
/// `errors` array (empty when the transaction succeeded).
fn transactional_errors(response: &Value) -> Vec<String> {
    response
        .get("errors")
        .and_then(Value::as_array)
        .map(|errors| {
            errors
                .iter()
                .map(|error| {
                    error
                        .get("message")
                        .and_then(Value::as_str)
                        .or_else(|| error.get("code").and_then(Value::as_str))
                        .map(str::to_string)
                        .unwrap_or_else(|| error.to_string())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Extracts the snapshot string from a Neo4j transactional response.
pub fn parse_neo4j_snapshot(response: &Value) -> Option<String> {
    response
        .get("results")
        .and_then(Value::as_array)
        .and_then(|results| results.first())
        .and_then(|result| result.get("data"))
        .and_then(Value::as_array)
        .and_then(|data| data.first())
        .and_then(|row| row.get("row"))
        .and_then(Value::as_array)
        .and_then(|row| row.first())
        .and_then(Value::as_str)
        .map(str::to_string)
}

#[async_trait]
impl GraphPersistence for Neo4jGraphPersistence {
    async fn save(&self, graph: &GraphStore) -> Result<(), GraphRAGError> {
        let snapshot = graph.to_json().map_err(GraphRAGError::PersistenceError)?;
        self.post(&self.save_request(&snapshot)).await?;
        Ok(())
    }

    async fn load(&self) -> Result<Option<GraphStore>, GraphRAGError> {
        let response = self.post(&self.load_request()).await?;
        match parse_neo4j_snapshot(&response) {
            Some(snapshot) => GraphStore::from_json(&snapshot)
                .map(Some)
                .map_err(GraphRAGError::PersistenceError),
            None => Ok(None),
        }
    }
}

fn base64_encode(input: &str) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes = input.as_bytes();
    let mut output = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let value = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        output.push(ALPHABET[((value >> 18) & 63) as usize] as char);
        output.push(ALPHABET[((value >> 12) & 63) as usize] as char);
        output.push(if chunk.len() > 1 {
            ALPHABET[((value >> 6) & 63) as usize] as char
        } else {
            '='
        });
        output.push(if chunk.len() > 2 {
            ALPHABET[(value & 63) as usize] as char
        } else {
            '='
        });
    }
    output
}

// ── Postgres (optional) ────────────────────────────────────────────────────

/// Postgres snapshot backend (one row per snapshot name).
#[cfg(feature = "graph-postgres")]
pub struct PostgresGraphPersistence {
    pool: sqlx::PgPool,
    name: String,
}

#[cfg(feature = "graph-postgres")]
impl PostgresGraphPersistence {
    /// Connects and creates the snapshot table if needed.
    pub async fn connect(
        database_url: &str,
        name: impl Into<String>,
    ) -> Result<Self, GraphRAGError> {
        let pool = sqlx::PgPool::connect(database_url)
            .await
            .map_err(|e| GraphRAGError::PersistenceError(format!("Postgres connect: {e}")))?;
        sqlx::query(
            "CREATE TABLE IF NOT EXISTS lc_graph_snapshots ( \
             name TEXT PRIMARY KEY, snapshot TEXT NOT NULL, \
             updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())",
        )
        .execute(&pool)
        .await
        .map_err(|e| GraphRAGError::PersistenceError(format!("Postgres schema: {e}")))?;
        Ok(Self {
            pool,
            name: name.into(),
        })
    }
}

#[cfg(feature = "graph-postgres")]
#[async_trait]
impl GraphPersistence for PostgresGraphPersistence {
    async fn save(&self, graph: &GraphStore) -> Result<(), GraphRAGError> {
        let snapshot = graph.to_json().map_err(GraphRAGError::PersistenceError)?;
        sqlx::query(
            "INSERT INTO lc_graph_snapshots (name, snapshot) VALUES ($1, $2) \
             ON CONFLICT (name) DO UPDATE SET snapshot = EXCLUDED.snapshot, updated_at = NOW()",
        )
        .bind(&self.name)
        .bind(snapshot)
        .execute(&self.pool)
        .await
        .map_err(|e| GraphRAGError::PersistenceError(format!("Postgres save: {e}")))?;
        Ok(())
    }

    async fn load(&self) -> Result<Option<GraphStore>, GraphRAGError> {
        let snapshot: Option<(String,)> =
            sqlx::query_as("SELECT snapshot FROM lc_graph_snapshots WHERE name = $1")
                .bind(&self.name)
                .fetch_optional(&self.pool)
                .await
                .map_err(|e| GraphRAGError::PersistenceError(format!("Postgres load: {e}")))?;
        snapshot
            .map(|(snapshot,)| GraphStore::from_json(&snapshot))
            .transpose()
            .map_err(GraphRAGError::PersistenceError)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_rag::graph_store::{Entity, Relation};

    fn sample() -> GraphStore {
        let mut store = GraphStore::new();
        store.add_entity(Entity {
            id: "e1".into(),
            name: "Rust".into(),
            entity_type: "Language".into(),
            description: String::new(),
        });
        store.add_relation(Relation {
            source: "e1".into(),
            target: "e1".into(),
            relation_type: "related".into(),
            description: String::new(),
            doc_id: None,
        });
        store
    }

    #[tokio::test]
    async fn file_backend_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let backend = FileGraphPersistence::new(dir.path().join("graph.json"));
        backend.save(&sample()).await.unwrap();
        let loaded = backend.load().await.unwrap().unwrap();
        assert_eq!(loaded.entity_count(), 1);
        assert_eq!(loaded.relation_count(), 1);
    }

    #[tokio::test]
    async fn memory_backend_roundtrips() {
        let backend = MemoryGraphPersistence::new();
        assert!(backend.load().await.unwrap().is_none());
        backend.save(&sample()).await.unwrap();
        assert_eq!(backend.load().await.unwrap().unwrap().entity_count(), 1);
    }

    #[test]
    fn neo4j_requests_and_response_parse() {
        let backend = Neo4jGraphPersistence::new(
            "http://127.0.0.1:7474",
            Some("neo4j"),
            Some("password"),
            "snap",
        );
        let save = backend.save_request("{}");
        assert_eq!(save["statements"][0]["parameters"]["name"], "snap");
        let load = backend.load_request();
        assert!(load["statements"][0]["statement"]
            .as_str()
            .unwrap()
            .contains("RETURN g.snapshot"));
        let response = json!({"results":[{"data":[{"row":["{\"entities\":{}}"]}]}]});
        assert_eq!(
            parse_neo4j_snapshot(&response).as_deref(),
            Some("{\"entities\":{}}")
        );
        assert_eq!(parse_neo4j_snapshot(&json!({"results":[]})), None);
    }

    /// FA-49: a nonempty transactional `errors` array must be surfaced as an
    /// error even though the HTTP status was 2xx.
    #[test]
    fn neo4j_transactional_errors_are_reported() {
        let ok = json!({
            "results": [],
            "errors": []
        });
        assert!(transactional_errors(&ok).is_empty());

        let failed = json!({
            "results": [],
            "errors": [{
                "code": "Neo.ClientError.Statement.SyntaxError",
                "message": "Invalid input"
            }]
        });
        let errors = transactional_errors(&failed);
        assert_eq!(errors, vec!["Invalid input".to_string()]);
    }

    #[test]
    fn basic_auth_encoding() {
        assert_eq!(base64_encode("user:pass"), "dXNlcjpwYXNz");
    }
}
