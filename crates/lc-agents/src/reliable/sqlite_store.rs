//! SQLite-backed operation store for multi-process, single-machine recovery.
//!
//! The store opens one SQLite connection per operation and uses WAL plus
//! immediate transactions for the read-modify-write windows. That makes
//! `create`, `claim` and `compare_and_swap` atomic across processes on the
//! same host. It is not a multi-instance backend: use a database-backed
//! `ToolOperationStore` implementation if processes run on different hosts.
//!
//! Enable with the `sqlite-store` feature. The database stores the full
//! `OperationRecord` as JSON and keeps the indexed fields (`run_id`, `state`,
//! owner, version) in normal columns.

use super::{now_ms, OperationRecord, OperationStoreError, ToolOperationStore};
use async_trait::async_trait;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::path::PathBuf;
use std::time::Duration;

const UNFINISHED_STATES: &str = "'prepared','in_flight','unknown','needs_review'";

/// SQLite operation store.
///
/// One database file can be shared by multiple local processes. Claims carry
/// the same lease as the other stores, and CAS fencing prevents an expired
/// owner from overwriting a newer worker's state.
#[derive(Debug, Clone)]
pub struct SqliteToolOperationStore {
    path: PathBuf,
    claim_ttl: Duration,
}

impl SqliteToolOperationStore {
    /// Opens (or creates) the database and initializes the schema.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, OperationStoreError> {
        let store = Self {
            path: path.into(),
            claim_ttl: Duration::from_secs(60),
        };
        store.with_connection(|connection| {
            connection
                .execute_batch(
                    "PRAGMA journal_mode=WAL;
                     PRAGMA synchronous=NORMAL;
                     CREATE TABLE IF NOT EXISTS tool_operations (
                         operation_id TEXT PRIMARY KEY,
                         run_id TEXT NOT NULL,
                         state TEXT NOT NULL,
                         owner TEXT,
                         owner_expires_at_ms INTEGER,
                         version INTEGER NOT NULL,
                         record TEXT NOT NULL
                     );
                     CREATE INDEX IF NOT EXISTS idx_tool_operations_run
                         ON tool_operations(run_id);
                     CREATE INDEX IF NOT EXISTS idx_tool_operations_state
                         ON tool_operations(state);",
                )
                .map_err(backend)?;
            Ok(())
        })?;
        Ok(store)
    }

    /// Overrides the claim lease.
    pub fn with_claim_ttl(mut self, claim_ttl: Duration) -> Self {
        self.claim_ttl = claim_ttl;
        self
    }

    fn with_connection<T>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T, OperationStoreError>,
    ) -> Result<T, OperationStoreError> {
        let mut connection = Connection::open(&self.path).map_err(backend)?;
        connection
            .busy_timeout(Duration::from_secs(5))
            .map_err(backend)?;
        operation(&mut connection)
    }

    async fn run<T, F>(&self, operation: F) -> Result<T, OperationStoreError>
    where
        T: Send + 'static,
        F: FnOnce(SqliteToolOperationStore) -> Result<T, OperationStoreError> + Send + 'static,
    {
        let store = self.clone();
        tokio::task::spawn_blocking(move || operation(store))
            .await
            .map_err(|error| OperationStoreError::Backend(format!("sqlite task failed: {error}")))?
    }
}

fn backend(error: rusqlite::Error) -> OperationStoreError {
    OperationStoreError::Backend(format!("sqlite: {error}"))
}

fn parse_record(raw: String) -> Result<OperationRecord, OperationStoreError> {
    serde_json::from_str(&raw)
        .map_err(|error| OperationStoreError::Backend(format!("parse operation record: {error}")))
}

fn serialize_record(record: &OperationRecord) -> Result<String, OperationStoreError> {
    serde_json::to_string(record).map_err(|error| {
        OperationStoreError::Backend(format!("serialize operation record: {error}"))
    })
}

fn select_record(
    connection: &Connection,
    operation_id: &str,
) -> Result<Option<OperationRecord>, OperationStoreError> {
    connection
        .query_row(
            "SELECT record FROM tool_operations WHERE operation_id = ?1",
            params![operation_id],
            |row| row.get::<_, String>(0),
        )
        .optional()
        .map_err(backend)?
        .map(parse_record)
        .transpose()
}

#[async_trait]
impl ToolOperationStore for SqliteToolOperationStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<OperationRecord>, OperationStoreError> {
        let operation_id = operation_id.to_string();
        self.run(move |store| {
            store.with_connection(|connection| select_record(connection, &operation_id))
        })
        .await
    }

    async fn create(&self, record: OperationRecord) -> Result<bool, OperationStoreError> {
        self.run(move |store| {
            let raw = serialize_record(&record)?;
            store.with_connection(|connection| {
                let changed = connection
                    .execute(
                        "INSERT OR IGNORE INTO tool_operations
                         (operation_id, run_id, state, owner, owner_expires_at_ms, version, record)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                        params![
                            record.operation_id,
                            record.run_id,
                            record.state.as_str(),
                            record.owner,
                            record.owner_expires_at_ms.map(|value| value as i64),
                            record.version as i64,
                            raw,
                        ],
                    )
                    .map_err(backend)?;
                Ok(changed > 0)
            })
        })
        .await
    }

    async fn compare_and_swap(
        &self,
        expected_version: u64,
        mut next: OperationRecord,
    ) -> Result<bool, OperationStoreError> {
        self.run(move |store| {
            store.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let Some(current) = select_record(&transaction, &next.operation_id)? else {
                    return Err(OperationStoreError::NotFound(next.operation_id.clone()));
                };
                if current.version != expected_version || current.owner != next.owner {
                    return Ok(false);
                }
                next.version = expected_version.saturating_add(1);
                next.updated_at_ms = now_ms();
                let raw = serialize_record(&next)?;
                let changed = transaction
                    .execute(
                        "UPDATE tool_operations
                         SET state = ?1, owner = ?2, owner_expires_at_ms = ?3,
                             version = ?4, record = ?5
                         WHERE operation_id = ?6 AND version = ?7",
                        params![
                            next.state.as_str(),
                            next.owner,
                            next.owner_expires_at_ms.map(|value| value as i64),
                            next.version as i64,
                            raw,
                            next.operation_id,
                            expected_version as i64,
                        ],
                    )
                    .map_err(backend)?;
                if changed == 0 {
                    return Ok(false);
                }
                transaction.commit().map_err(backend)?;
                Ok(true)
            })
        })
        .await
    }

    async fn claim(&self, operation_id: &str, owner: &str) -> Result<bool, OperationStoreError> {
        let operation_id = operation_id.to_string();
        let owner = owner.to_string();
        let ttl_ms = self.claim_ttl.as_millis() as u64;
        self.run(move |store| {
            store.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let Some(mut record) = select_record(&transaction, &operation_id)? else {
                    return Err(OperationStoreError::NotFound(operation_id.clone()));
                };
                let now = now_ms();
                let live_other_owner = record
                    .owner
                    .as_deref()
                    .is_some_and(|current| current != owner)
                    && record
                        .owner_expires_at_ms
                        .is_some_and(|expires| expires > now);
                if live_other_owner {
                    return Ok(false);
                }
                record.owner = Some(owner.clone());
                record.owner_expires_at_ms = Some(now.saturating_add(ttl_ms));
                let raw = serialize_record(&record)?;
                transaction
                    .execute(
                        "UPDATE tool_operations
                         SET owner = ?1, owner_expires_at_ms = ?2, record = ?3
                         WHERE operation_id = ?4",
                        params![
                            owner,
                            record.owner_expires_at_ms.map(|value| value as i64),
                            raw,
                            operation_id,
                        ],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(true)
            })
        })
        .await
    }

    fn claim_ttl(&self) -> Duration {
        self.claim_ttl
    }

    async fn release(&self, operation_id: &str, owner: &str) -> Result<(), OperationStoreError> {
        let operation_id = operation_id.to_string();
        let owner = owner.to_string();
        self.run(move |store| {
            store.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let Some(mut record) = select_record(&transaction, &operation_id)? else {
                    return Ok(());
                };
                if record.owner.as_deref() != Some(owner.as_str()) {
                    return Ok(());
                }
                record.owner = None;
                record.owner_expires_at_ms = None;
                let raw = serialize_record(&record)?;
                transaction
                    .execute(
                        "UPDATE tool_operations
                         SET owner = NULL, owner_expires_at_ms = NULL, record = ?1
                         WHERE operation_id = ?2 AND owner = ?3",
                        params![raw, operation_id, owner],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(())
            })
        })
        .await
    }

    async fn unfinished_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        let run_id = run_id.to_string();
        self.run(move |store| {
            store.with_connection(|connection| {
                let mut statement = connection
                    .prepare(&format!(
                        "SELECT record FROM tool_operations
                         WHERE run_id = ?1 AND state IN ({UNFINISHED_STATES})
                         ORDER BY operation_id"
                    ))
                    .map_err(backend)?;
                let records = statement
                    .query_map(params![run_id], |row| row.get::<_, String>(0))
                    .map_err(backend)?
                    .map(|row| row.map_err(backend).and_then(parse_record))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(records)
            })
        })
        .await
    }

    async fn operations_for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<OperationRecord>, OperationStoreError> {
        let run_id = run_id.to_string();
        self.run(move |store| {
            store.with_connection(|connection| {
                let mut statement = connection
                    .prepare("SELECT record FROM tool_operations WHERE run_id = ?1 ORDER BY operation_id")
                    .map_err(backend)?;
                let records = statement
                    .query_map(params![run_id], |row| row.get::<_, String>(0))
                    .map_err(backend)?
                    .map(|row| row.map_err(backend).and_then(parse_record))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(records)
            })
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reliable::ToolOperationState;

    fn record(id: &str) -> OperationRecord {
        OperationRecord {
            operation_id: id.to_string(),
            run_id: "run-1".to_string(),
            tool_name: "pay".to_string(),
            tool_call_id: "call-1".to_string(),
            input_hash: "hash".to_string(),
            input: Some("{}".to_string()),
            state: ToolOperationState::Prepared,
            observation: None,
            error: None,
            owner: None,
            owner_expires_at_ms: None,
            attempts: 0,
            first_attempt_at_ms: now_ms(),
            retry_deadline_at_ms: None,
            version: 0,
            updated_at_ms: now_ms(),
        }
    }

    #[tokio::test]
    async fn create_load_and_duplicate() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteToolOperationStore::new(dir.path().join("ops.db")).unwrap();
        assert!(store.create(record("op-1")).await.unwrap());
        assert!(!store.create(record("op-1")).await.unwrap());
        let loaded = store.load("op-1").await.unwrap().unwrap();
        assert_eq!(loaded.operation_id, "op-1");
        assert_eq!(loaded.state, ToolOperationState::Prepared);
    }

    #[tokio::test]
    async fn claim_is_fenced_and_expires() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteToolOperationStore::new(dir.path().join("ops.db"))
            .unwrap()
            .with_claim_ttl(Duration::from_millis(200));
        store.create(record("op-1")).await.unwrap();
        assert!(store.claim("op-1", "a").await.unwrap());
        assert!(!store.claim("op-1", "b").await.unwrap());
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(store.claim("op-1", "b").await.unwrap());
    }

    #[tokio::test]
    async fn cas_checks_version_and_owner() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteToolOperationStore::new(dir.path().join("ops.db")).unwrap();
        store.create(record("op-1")).await.unwrap();
        store.claim("op-1", "a").await.unwrap();
        let mut next = store.load("op-1").await.unwrap().unwrap();
        next.state = ToolOperationState::InFlight;
        assert!(store.compare_and_swap(0, next.clone()).await.unwrap());
        assert!(!store.compare_and_swap(0, next).await.unwrap());
    }

    #[tokio::test]
    async fn lists_run_records() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteToolOperationStore::new(dir.path().join("ops.db")).unwrap();
        store.create(record("op-1")).await.unwrap();
        let mut done = record("op-2");
        done.state = ToolOperationState::Succeeded;
        store.create(done).await.unwrap();
        assert_eq!(store.operations_for_run("run-1").await.unwrap().len(), 2);
        assert_eq!(store.unfinished_for_run("run-1").await.unwrap().len(), 1);
    }
}
