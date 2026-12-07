//! PostgreSQL decision ledger.

use std::sync::Arc;

use async_trait::async_trait;
use lc_core::decision::{DecisionEvent, LedgerError, RunLedger};
use tokio_postgres::NoTls;

/// Append-only decision ledger backed by PostgreSQL.
///
/// One row per event, keyed `(run_id, seq)`; duplicate appends are ignored with
/// `ON CONFLICT DO NOTHING`.
pub struct PostgresLedger {
    client: Arc<tokio_postgres::Client>,
}

impl PostgresLedger {
    /// Connects to `url`, spawns the connection driver, and creates the table.
    pub async fn connect(url: &str) -> Result<Self, LedgerError> {
        let (client, connection) = tokio_postgres::connect(url, NoTls)
            .await
            .map_err(|error| LedgerError::Backend(format!("postgres connect: {error}")))?;
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                log::warn!(target: "lc_observability::ledger", "postgres connection error: {error}");
            }
        });

        client
            .batch_execute(
                "CREATE TABLE IF NOT EXISTS decision_events (
                    run_id TEXT NOT NULL,
                    seq BIGINT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq)
                );
                CREATE TABLE IF NOT EXISTS decision_sequences (
                    run_id TEXT PRIMARY KEY,
                    next_seq BIGINT NOT NULL
                )",
            )
            .await
            .map_err(|error| LedgerError::Backend(format!("postgres schema: {error}")))?;

        Ok(Self {
            client: Arc::new(client),
        })
    }
}

#[async_trait]
impl RunLedger for PostgresLedger {
    async fn next_sequence(&self, run_id: &str, floor: u64) -> Result<u64, LedgerError> {
        let floor = i64::try_from(floor).map_err(|_| {
            LedgerError::Backend(format!("postgres sequence exceeds BIGINT range: {floor}"))
        })?;
        let row = self
            .client
            .query_one(
                "INSERT INTO decision_sequences (run_id, next_seq) VALUES ($1, $2 + 1)
                 ON CONFLICT (run_id) DO UPDATE
                     SET next_seq = GREATEST(decision_sequences.next_seq, $2) + 1
                 RETURNING next_seq",
                &[&run_id, &floor],
            )
            .await
            .map_err(|error| LedgerError::Backend(format!("postgres sequence: {error}")))?;
        let next: i64 = row.get(0);
        u64::try_from(next)
            .map_err(|_| LedgerError::Backend(format!("postgres sequence is negative: {next}")))
    }

    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError> {
        let payload = serde_json::to_string(event)
            .map_err(|error| LedgerError::Serialization(error.to_string()))?;
        let seq = i64::try_from(event.seq).map_err(|_| {
            LedgerError::Backend(format!(
                "postgres sequence exceeds BIGINT range: {}",
                event.seq
            ))
        })?;
        self.client
            .execute(
                "INSERT INTO decision_events (run_id, seq, payload) VALUES ($1, $2, $3)
                 ON CONFLICT (run_id, seq) DO NOTHING",
                &[&event.run_id, &seq, &payload],
            )
            .await
            .map_err(|error| LedgerError::Backend(format!("postgres insert: {error}")))?;
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Vec<DecisionEvent>, LedgerError> {
        let rows = self
            .client
            .query(
                "SELECT payload FROM decision_events WHERE run_id = $1 ORDER BY seq ASC",
                &[&run_id],
            )
            .await
            .map_err(|error| LedgerError::Backend(format!("postgres query: {error}")))?;

        let mut events = Vec::with_capacity(rows.len());
        for row in rows {
            let payload: String = row.get(0);
            // See the SQLite/JSONL paths: an undecodable stored record is
            // corruption and must fail the load instead of being skipped.
            let event = serde_json::from_str::<DecisionEvent>(&payload).map_err(|error| {
                LedgerError::Backend(format!(
                    "corrupt ledger record in postgres for run '{run_id}': {error}"
                ))
            })?;
            events.push(event);
        }
        Ok(events)
    }
}
