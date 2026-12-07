//! SQLite decision ledger.

use std::path::Path;
use std::sync::Mutex;

use async_trait::async_trait;
use lc_core::decision::{DecisionEvent, LedgerError, RunLedger};
use rusqlite::{params, Connection};

/// Append-only decision ledger backed by SQLite.
///
/// One row per event, keyed `(run_id, seq)`; duplicate appends are ignored.
/// `seq` is stored as `INTEGER` (SQLite is dynamically typed) and ordered
/// numerically on load.
pub struct SqliteLedger {
    conn: Mutex<Connection>,
}

impl SqliteLedger {
    /// Opens (or creates) a ledger database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LedgerError> {
        let conn = Connection::open(path)
            .map_err(|error| LedgerError::Backend(format!("sqlite open: {error}")))?;
        Self::from_connection(conn)
    }

    /// Creates an in-memory ledger (tests).
    pub fn in_memory() -> Result<Self, LedgerError> {
        let conn = Connection::open_in_memory()
            .map_err(|error| LedgerError::Backend(format!("sqlite open: {error}")))?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> Result<Self, LedgerError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS decision_events (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (run_id, seq)
            );
            CREATE TABLE IF NOT EXISTS decision_sequences (
                run_id TEXT PRIMARY KEY,
                next_seq INTEGER NOT NULL
            );",
        )
        .map_err(|error| LedgerError::Backend(format!("sqlite schema: {error}")))?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }
}

#[async_trait]
impl RunLedger for SqliteLedger {
    async fn next_sequence(&self, run_id: &str, floor: u64) -> Result<u64, LedgerError> {
        let floor = i64::try_from(floor).map_err(|_| {
            LedgerError::Backend(format!("sqlite sequence exceeds INTEGER range: {floor}"))
        })?;
        let conn = self.conn.lock().unwrap_or_else(|error| error.into_inner());
        // One atomic statement: first allocation stores floor + 1; later calls
        // advance past both the stored value and any newly observed floor.
        let next: i64 = conn
            .query_row(
                "INSERT INTO decision_sequences (run_id, next_seq) VALUES (?1, ?2 + 1)
                 ON CONFLICT(run_id) DO UPDATE
                     SET next_seq = MAX(decision_sequences.next_seq, ?2) + 1
                 RETURNING next_seq",
                params![run_id, floor],
                |row| row.get(0),
            )
            .map_err(|error| LedgerError::Backend(format!("sqlite sequence: {error}")))?;
        u64::try_from(next)
            .map_err(|_| LedgerError::Backend(format!("sqlite sequence is negative: {next}")))
    }

    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError> {
        let payload = serde_json::to_string(event)
            .map_err(|error| LedgerError::Serialization(error.to_string()))?;
        let seq = i64::try_from(event.seq).map_err(|_| {
            LedgerError::Backend(format!(
                "sqlite sequence exceeds INTEGER range: {}",
                event.seq
            ))
        })?;
        let conn = self.conn.lock().unwrap_or_else(|error| error.into_inner());
        conn.execute(
            "INSERT OR IGNORE INTO decision_events (run_id, seq, payload) VALUES (?1, ?2, ?3)",
            params![event.run_id, seq, payload],
        )
        .map_err(|error| LedgerError::Backend(format!("sqlite insert: {error}")))?;
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Vec<DecisionEvent>, LedgerError> {
        let conn = self.conn.lock().unwrap_or_else(|error| error.into_inner());
        let mut statement = conn
            .prepare("SELECT payload FROM decision_events WHERE run_id = ?1 ORDER BY seq ASC")
            .map_err(|error| LedgerError::Backend(format!("sqlite prepare: {error}")))?;
        let rows = statement
            .query_map(params![run_id], |row| row.get::<_, String>(0))
            .map_err(|error| LedgerError::Backend(format!("sqlite query: {error}")))?;

        let mut events = Vec::new();
        for row in rows {
            let payload =
                row.map_err(|error| LedgerError::Backend(format!("sqlite row: {error}")))?;
            // A stored row that cannot be decoded is corruption, not something
            // to skip: silently returning the surviving rows made callers
            // believe the ledger was complete. Matches the JSONL hardening.
            let event = serde_json::from_str::<DecisionEvent>(&payload).map_err(|error| {
                LedgerError::Backend(format!(
                    "corrupt ledger record in sqlite for run '{run_id}': {error}"
                ))
            })?;
            events.push(event);
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::decision::DecisionKind;

    fn event(seq: u64) -> DecisionEvent {
        DecisionEvent::new(DecisionKind::Route)
            .run_id("r1")
            .seq(seq)
            .to("worker")
    }

    #[tokio::test]
    async fn roundtrips_and_deduplicates() {
        let ledger = SqliteLedger::in_memory().unwrap();
        ledger.append(&event(2)).await.unwrap();
        ledger.append(&event(1)).await.unwrap();
        ledger.append(&event(1)).await.unwrap();

        let events = ledger.load("r1").await.unwrap();
        assert_eq!(events.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2]);
    }

    #[tokio::test]
    async fn sequence_allocation_is_atomic_across_connections() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ledger.db");
        let first = SqliteLedger::open(&path).unwrap();
        let second = SqliteLedger::open(&path).unwrap();

        assert_eq!(first.next_sequence("r1", 0).await.unwrap(), 1);
        assert_eq!(second.next_sequence("r1", 0).await.unwrap(), 2);
        assert_eq!(first.next_sequence("r1", 10).await.unwrap(), 11);
    }
}
