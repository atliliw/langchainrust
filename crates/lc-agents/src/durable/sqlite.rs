//! SQLite-backed durable-run journal and scheduler (single machine, multiple
//! local processes).
//!
//! Enable with the `sqlite-store` feature. This is the durable local backend:
//! WAL + immediate transactions make appends and queue claims atomic across
//! processes sharing one database file. It is not a multi-host backend.

use super::{
    retain_events, JournalError, RunEvent, RunEventDraft, RunJournal, RunRequest, RunRequestStatus,
    RunScheduler, RunSummary, SchedulerError,
};
use async_trait::async_trait;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// SQLite-backed run journal.
#[derive(Debug, Clone)]
pub struct SqliteRunJournal {
    path: PathBuf,
}

impl SqliteRunJournal {
    /// Opens (or creates) the database and initializes the schema.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, JournalError> {
        let journal = Self { path: path.into() };
        journal.with_connection(|connection| {
            connection
                .execute_batch(
                    "PRAGMA journal_mode=WAL;
                     PRAGMA synchronous=FULL;
                     CREATE TABLE IF NOT EXISTS run_events (
                         run_id TEXT NOT NULL,
                         seq INTEGER NOT NULL,
                         at_ms INTEGER NOT NULL,
                         root_run_id TEXT NOT NULL,
                         parent_run_id TEXT,
                         data TEXT NOT NULL,
                         PRIMARY KEY (run_id, seq)
                     );
                     CREATE INDEX IF NOT EXISTS idx_run_events_run
                         ON run_events(run_id);",
                )
                .map_err(backend)?;
            Ok(())
        })?;
        Ok(journal)
    }

    fn with_connection<T>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T, JournalError>,
    ) -> Result<T, JournalError> {
        let mut connection = Connection::open(&self.path).map_err(backend)?;
        connection
            .busy_timeout(Duration::from_secs(5))
            .map_err(backend)?;
        operation(&mut connection)
    }

    async fn run<T, F>(&self, operation: F) -> Result<T, JournalError>
    where
        T: Send + 'static,
        F: FnOnce(SqliteRunJournal) -> Result<T, JournalError> + Send + 'static,
    {
        let journal = self.clone();
        tokio::task::spawn_blocking(move || operation(journal))
            .await
            .map_err(|error| JournalError::Backend(format!("sqlite task failed: {error}")))?
    }
}

fn backend(error: rusqlite::Error) -> JournalError {
    JournalError::Backend(format!("sqlite: {error}"))
}

fn parse_event(raw: String) -> Result<RunEvent, JournalError> {
    serde_json::from_str(&raw)
        .map_err(|error| JournalError::Serde(format!("parse run event: {error}")))
}

fn load_events(connection: &Connection, run_id: &str) -> Result<Vec<RunEvent>, JournalError> {
    let mut statement = connection
        .prepare("SELECT data FROM run_events WHERE run_id = ?1 ORDER BY seq ASC")
        .map_err(backend)?;
    let rows = statement
        .query_map(params![run_id], |row| row.get::<_, String>(0))
        .map_err(backend)?;
    let mut events = Vec::new();
    for row in rows {
        events.push(parse_event(row.map_err(backend)?)?);
    }
    Ok(events)
}

#[async_trait]
impl RunJournal for SqliteRunJournal {
    fn store_id(&self) -> String {
        let path = self
            .path
            .canonicalize()
            .unwrap_or_else(|_| self.path.clone());
        format!("sqlite:{}", path.display())
    }

    async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, JournalError> {
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let next: i64 = transaction
                    .query_row(
                        "SELECT COALESCE(MAX(seq), -1) + 1 FROM run_events WHERE run_id = ?1",
                        params![draft.run_id],
                        |row| row.get(0),
                    )
                    .map_err(backend)?;
                let event = draft.clone().into_event(next.max(0) as u64);
                let data = serde_json::to_string(&event)
                    .map_err(|error| JournalError::Serde(error.to_string()))?;
                transaction
                    .execute(
                        "INSERT INTO run_events
                            (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![
                            event.run_id,
                            event.seq as i64,
                            event.at_ms as i64,
                            event.root_run_id,
                            event.parent_run_id,
                            data
                        ],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(event)
            })
        })
        .await
    }

    async fn append_if_no_terminal(
        &self,
        draft: RunEventDraft,
    ) -> Result<Option<RunEvent>, JournalError> {
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let events = load_events(&transaction, &draft.run_id)?;
                if events
                    .iter()
                    .any(|event| super::is_terminal_kind(&event.event))
                {
                    transaction.commit().map_err(backend)?;
                    return Ok(None);
                }
                let next = events.last().map(|event| event.seq + 1).unwrap_or(0);
                let event = draft.clone().into_event(next);
                let data = serde_json::to_string(&event)
                    .map_err(|error| JournalError::Serde(error.to_string()))?;
                transaction
                    .execute(
                        "INSERT INTO run_events
                            (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![
                            event.run_id,
                            event.seq as i64,
                            event.at_ms as i64,
                            event.root_run_id,
                            event.parent_run_id,
                            data
                        ],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(Some(event))
            })
        })
        .await
    }

    async fn append_fenced(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let events = load_events(&transaction, &draft.run_id)?;
                let live_claim = matches!(
                    super::latest_claim(&events),
                    Some((current, expires)) if current == fence && expires > super::now_ms()
                );
                if !live_claim
                    || events
                        .iter()
                        .any(|event| super::is_terminal_kind(&event.event))
                {
                    transaction.commit().map_err(backend)?;
                    return Ok(None);
                }
                let next = events.last().map(|event| event.seq + 1).unwrap_or(0);
                let event = draft.clone().into_event(next);
                let data = serde_json::to_string(&event)
                    .map_err(|error| JournalError::Serde(error.to_string()))?;
                transaction
                    .execute(
                        "INSERT INTO run_events
                            (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![
                            event.run_id,
                            event.seq as i64,
                            event.at_ms as i64,
                            event.root_run_id,
                            event.parent_run_id,
                            data
                        ],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(Some(event))
            })
        })
        .await
    }

    async fn append_claim(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let events = load_events(&transaction, &draft.run_id)?;
                let new_expiry = match &draft.event {
                    super::RunEventKind::RunClaimed { expires_at_ms, .. } => *expires_at_ms,
                    _ => 0,
                };
                let accepted = match super::latest_claim(&events) {
                    None => true,
                    Some((current, current_expiry)) => {
                        fence > current || (fence == current && new_expiry >= current_expiry)
                    }
                };
                if !accepted
                    || events
                        .iter()
                        .any(|event| super::is_terminal_kind(&event.event))
                {
                    transaction.commit().map_err(backend)?;
                    return Ok(None);
                }
                let next = events.last().map(|event| event.seq + 1).unwrap_or(0);
                let event = draft.clone().into_event(next);
                let data = serde_json::to_string(&event)
                    .map_err(|error| JournalError::Serde(error.to_string()))?;
                transaction
                    .execute(
                        "INSERT INTO run_events
                            (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![
                            event.run_id,
                            event.seq as i64,
                            event.at_ms as i64,
                            event.root_run_id,
                            event.parent_run_id,
                            data
                        ],
                    )
                    .map_err(backend)?;
                transaction.commit().map_err(backend)?;
                Ok(Some(event))
            })
        })
        .await
    }

    async fn append_fenced_pair(
        &self,
        marker: RunEventDraft,
        event: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, JournalError> {
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let events = load_events(&transaction, &event.run_id)?;
                if !matches!(
                    super::latest_claim(&events),
                    Some((current, expires)) if current == fence && expires > super::now_ms()
                ) || events
                    .iter()
                    .any(|event| super::is_terminal_kind(&event.event))
                {
                    transaction.commit().map_err(backend)?;
                    return Ok(None);
                }
                let first_seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
                let marker = marker.into_event(first_seq);
                let event = event.into_event(first_seq + 1);
                for item in [&marker, &event] {
                    let data = serde_json::to_string(item)
                        .map_err(|error| JournalError::Serde(error.to_string()))?;
                    transaction
                        .execute(
                            "INSERT INTO run_events
                                (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                            params![
                                item.run_id,
                                item.seq as i64,
                                item.at_ms as i64,
                                item.root_run_id,
                                item.parent_run_id,
                                data
                            ],
                        )
                        .map_err(backend)?;
                }
                transaction.commit().map_err(backend)?;
                Ok(Some(event))
            })
        })
        .await
    }

    async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, JournalError> {
        let run_id = run_id.to_string();
        self.run(move |journal| {
            journal.with_connection(|connection| load_events(connection, &run_id))
        })
        .await
    }

    async fn list_runs(&self) -> Result<Vec<RunSummary>, JournalError> {
        self.run(|journal| {
            journal.with_connection(|connection| {
                let mut statement = connection
                    .prepare("SELECT DISTINCT run_id FROM run_events ORDER BY run_id")
                    .map_err(backend)?;
                let ids = statement
                    .query_map([], |row| row.get::<_, String>(0))
                    .map_err(backend)?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(backend)?;
                let mut summaries = Vec::new();
                for run_id in ids {
                    let events = load_events(connection, &run_id)?;
                    if let Some(first) = events.first() {
                        let last = events.last().expect("non-empty");
                        summaries.push(RunSummary {
                            run_id: run_id.clone(),
                            root_run_id: first.root_run_id.clone(),
                            parent_run_id: first.parent_run_id.clone(),
                            status: super::status_from_events(&events),
                            started_at_ms: first.at_ms,
                            updated_at_ms: last.at_ms,
                            event_count: events.len(),
                        });
                    }
                }
                summaries.sort_by_key(|summary| summary.started_at_ms);
                Ok(summaries)
            })
        })
        .await
    }

    async fn prune(&self, run_id: &str, keep: usize) -> Result<(), JournalError> {
        let run_id = run_id.to_string();
        self.run(move |journal| {
            journal.with_connection(|connection| {
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(backend)?;
                let events = load_events(&transaction, &run_id)?;
                let retained = retain_events(events, keep);
                transaction
                    .execute("DELETE FROM run_events WHERE run_id = ?1", params![run_id])
                    .map_err(backend)?;
                for event in retained {
                    let data = serde_json::to_string(&event)
                        .map_err(|error| JournalError::Serde(error.to_string()))?;
                    transaction
                        .execute(
                            "INSERT INTO run_events
                                (run_id, seq, at_ms, root_run_id, parent_run_id, data)
                             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                            params![
                                event.run_id,
                                event.seq as i64,
                                event.at_ms as i64,
                                event.root_run_id,
                                event.parent_run_id,
                                data
                            ],
                        )
                        .map_err(backend)?;
                }
                transaction.commit().map_err(backend)?;
                Ok(())
            })
        })
        .await
    }
}

/// SQLite-backed run scheduler.
#[derive(Debug, Clone)]
pub struct SqliteRunScheduler {
    path: PathBuf,
    managed: bool,
    definition_version: Option<String>,
}

impl SqliteRunScheduler {
    /// Opens (or creates) the database and initializes the schema.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, SchedulerError> {
        Self::open_queue(path.into(), false)
    }

    /// Open the private managed queue. Legacy workers only address run_queue.
    /// The runtime must initialize and validate its managed schema before use.
    #[doc(hidden)]
    pub fn new_managed(path: impl Into<PathBuf>) -> Result<Self, SchedulerError> {
        Self::open_queue(path.into(), true)
    }

    /// Restrict this managed worker to a registered definition version.
    #[doc(hidden)]
    pub fn for_definition_version(mut self, version: String) -> Self {
        self.definition_version = Some(version);
        self
    }

    fn sql(&self, statement: &'static str) -> std::borrow::Cow<'static, str> {
        if self.managed {
            statement.replace("run_queue", "managed_run_queue").into()
        } else {
            statement.into()
        }
    }

    fn open_queue(path: PathBuf, managed: bool) -> Result<Self, SchedulerError> {
        let scheduler = Self {
            path,
            managed,
            definition_version: None,
        };
        scheduler.with_connection(|connection| {
            connection
                .execute_batch(&scheduler.sql(
                    "PRAGMA journal_mode=WAL;
                     PRAGMA synchronous=FULL;
                     CREATE TABLE IF NOT EXISTS run_queue (
                         run_id TEXT PRIMARY KEY,
                         input TEXT NOT NULL,
                         agent TEXT,
                         enqueued_at_ms INTEGER NOT NULL,
                         status TEXT NOT NULL,
                         worker TEXT,
                         expires_at_ms INTEGER,
                         fence INTEGER NOT NULL DEFAULT 0,
                         context TEXT
                     );
                     CREATE INDEX IF NOT EXISTS idx_run_queue_status
                         ON run_queue(status, enqueued_at_ms);",
                ))
                .map_err(scheduler_backend)?;
            // Pre-0.35 databases do not have the fencing column.
            let _ = connection.execute(
                &scheduler.sql("ALTER TABLE run_queue ADD COLUMN fence INTEGER NOT NULL DEFAULT 0"),
                [],
            );
            let _ = connection.execute(
                &scheduler.sql("ALTER TABLE run_queue ADD COLUMN context TEXT"),
                [],
            );
            Ok(())
        })?;
        Ok(scheduler)
    }

    fn insert_request(
        &self,
        connection: &Connection,
        request: &RunRequest,
    ) -> Result<usize, SchedulerError> {
        if let Some(version) = &self.definition_version {
            connection.execute(
                "INSERT OR IGNORE INTO managed_run_queue
                 (run_id, input, agent, enqueued_at_ms, status, fence, context, definition_version)
                 VALUES (?1, ?2, ?3, ?4, 'queued', ?5, ?6, ?7)",
                params![
                    request.run_id,
                    request.input,
                    request.agent,
                    request.enqueued_at_ms as i64,
                    request.fence as i64,
                    request.context,
                    version
                ],
            )
        } else {
            connection.execute(
                &self.sql(
                    "INSERT OR IGNORE INTO run_queue
                 (run_id, input, agent, enqueued_at_ms, status, fence, context)
                 VALUES (?1, ?2, ?3, ?4, 'queued', ?5, ?6)",
                ),
                params![
                    request.run_id,
                    request.input,
                    request.agent,
                    request.enqueued_at_ms as i64,
                    request.fence as i64,
                    request.context
                ],
            )
        }
        .map_err(scheduler_backend)
    }

    fn with_connection<T>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T, SchedulerError>,
    ) -> Result<T, SchedulerError> {
        let mut connection = Connection::open(&self.path).map_err(scheduler_backend)?;
        connection
            .busy_timeout(Duration::from_secs(5))
            .map_err(scheduler_backend)?;
        operation(&mut connection)
    }

    async fn run<T, F>(&self, operation: F) -> Result<T, SchedulerError>
    where
        T: Send + 'static,
        F: FnOnce(SqliteRunScheduler) -> Result<T, SchedulerError> + Send + 'static,
    {
        let scheduler = self.clone();
        tokio::task::spawn_blocking(move || operation(scheduler))
            .await
            .map_err(|error| SchedulerError::Backend(format!("sqlite task failed: {error}")))?
    }
}

fn scheduler_backend(error: rusqlite::Error) -> SchedulerError {
    SchedulerError::Backend(format!("sqlite: {error}"))
}

#[async_trait]
impl RunScheduler for SqliteRunScheduler {
    async fn enqueue(&self, request: RunRequest) -> Result<(), SchedulerError> {
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                scheduler.insert_request(connection, &request)?;
                // Recovery/resume moves a paused row back to the queue.
                connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'queued'
                         WHERE run_id = ?1 AND status = 'paused'",
                        ),
                        params![request.run_id],
                    )
                    .map_err(scheduler_backend)?;
                // A fresh in-process queue can be behind a persistent journal.
                connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET fence = MAX(fence, ?2)
                         WHERE run_id = ?1",
                        ),
                        params![request.run_id, request.fence as i64],
                    )
                    .map_err(scheduler_backend)?;
                Ok(())
            })
        })
        .await
    }

    async fn enqueue_if_absent(&self, request: RunRequest) -> Result<bool, SchedulerError> {
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = scheduler.insert_request(connection, &request)?;
                Ok(changed > 0)
            })
        })
        .await
    }

    async fn claim(
        &self,
        worker: &str,
        lease: Duration,
    ) -> Result<Option<RunRequest>, SchedulerError> {
        let worker = worker.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let now = now_ms();
                let transaction = connection
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(scheduler_backend)?;
                // Managed admission owns the fair-queue view. Its lease
                // trigger advances the tenant turn in this same transaction.
                let claim_sql = if scheduler.managed {
                    "SELECT run_id, input, agent, enqueued_at_ms, fence, context
                     FROM managed_ready
                     WHERE (status = 'queued' OR (status = 'leased' AND expires_at_ms <= ?1))
                       AND definition_version IS ?2
                     ORDER BY last_turn, enqueued_at_ms, position LIMIT 1"
                } else {
                    "SELECT run_id, input, agent, enqueued_at_ms, fence, context
                     FROM run_queue
                     WHERE status = 'queued' OR (status = 'leased' AND expires_at_ms <= ?1)
                     ORDER BY enqueued_at_ms ASC LIMIT 1"
                };
                let now_int = now as i64;
                let claim_params: &[&dyn rusqlite::ToSql] = if scheduler.managed {
                    &[&now_int, &scheduler.definition_version]
                } else {
                    &[&now_int]
                };
                let candidate = transaction
                    .query_row(claim_sql, claim_params, |row| {
                        Ok(RunRequest {
                            run_id: row.get(0)?,
                            input: row.get(1)?,
                            agent: row.get(2)?,
                            fence: row.get::<_, i64>(4)? as u64,
                            expires_at_ms: 0,
                            enqueued_at_ms: row.get::<_, i64>(3)? as u64,
                            context: row.get(5)?,
                        })
                    })
                    .optional()
                    .map_err(scheduler_backend)?;
                let Some(mut request) = candidate else {
                    transaction.commit().map_err(scheduler_backend)?;
                    return Ok(None);
                };
                transaction
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue
                         SET status = 'leased', worker = ?2, expires_at_ms = ?3,
                             fence = fence + 1
                         WHERE run_id = ?1",
                        ),
                        params![
                            request.run_id,
                            worker,
                            now.saturating_add(lease.as_millis() as u64) as i64
                        ],
                    )
                    .map_err(scheduler_backend)?;
                request.fence = request.fence.saturating_add(1);
                request.expires_at_ms = now.saturating_add(lease.as_millis() as u64);
                transaction.commit().map_err(scheduler_backend)?;
                Ok(Some(request))
            })
        })
        .await
    }

    async fn heartbeat(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
        lease: Duration,
    ) -> Result<Option<u64>, SchedulerError> {
        let run_id = run_id.to_string();
        let worker = worker.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let now = now_ms();
                let renewed = now.saturating_add(lease.as_millis() as u64);
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET expires_at_ms = ?5
                         WHERE run_id = ?1 AND worker = ?2 AND status = 'leased'
                           AND fence = ?3 AND expires_at_ms > ?4",
                        ),
                        params![run_id, worker, fence as i64, now as i64, renewed as i64],
                    )
                    .map_err(scheduler_backend)?;
                Ok((changed > 0).then_some(renewed))
            })
        })
        .await
    }

    async fn complete(&self, run_id: &str) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'completed', worker = NULL,
                            expires_at_ms = NULL WHERE run_id = ?1",
                        ),
                        params![run_id],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    return Err(SchedulerError::NotFound("run not found".to_string()));
                }
                Ok(())
            })
        })
        .await
    }

    async fn complete_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        let worker = worker.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'completed', worker = NULL,
                            expires_at_ms = NULL
                         WHERE run_id = ?1 AND status = 'leased' AND worker = ?2
                           AND fence = ?3 AND expires_at_ms > ?4",
                        ),
                        params![run_id, worker, fence as i64, now_ms() as i64],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    let current: Option<String> = connection
                        .query_row(
                            &scheduler.sql("SELECT status FROM run_queue WHERE run_id = ?1"),
                            params![run_id],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(scheduler_backend)?;
                    match current.as_deref() {
                        Some("completed") => Ok(()),
                        Some(_) => Err(SchedulerError::Backend(
                            "run is not leased by this worker".to_string(),
                        )),
                        None => Err(SchedulerError::NotFound("run not found".to_string())),
                    }
                } else {
                    Ok(())
                }
            })
        })
        .await
    }

    async fn pause_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        let worker = worker.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'paused', worker = NULL,
                            expires_at_ms = NULL
                         WHERE run_id = ?1 AND status = 'leased' AND worker = ?2
                           AND fence = ?3 AND expires_at_ms > ?4",
                        ),
                        params![run_id, worker, fence as i64, now_ms() as i64],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    let current: Option<String> = connection
                        .query_row(
                            &scheduler.sql("SELECT status FROM run_queue WHERE run_id = ?1"),
                            params![run_id],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(scheduler_backend)?;
                    match current.as_deref() {
                        Some("paused") => Ok(()),
                        Some(_) => Err(SchedulerError::Backend(
                            "run is not leased by this worker".to_string(),
                        )),
                        None => Err(SchedulerError::NotFound("run not found".to_string())),
                    }
                } else {
                    Ok(())
                }
            })
        })
        .await
    }

    async fn pause(&self, run_id: &str) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'paused'
                         WHERE run_id = ?1 AND status = 'queued'",
                        ),
                        params![run_id],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    let current: Option<String> = connection
                        .query_row(
                            &scheduler.sql("SELECT status FROM run_queue WHERE run_id = ?1"),
                            params![run_id],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(scheduler_backend)?;
                    return match current.as_deref() {
                        Some("paused") => Ok(()),
                        Some("leased") => Err(SchedulerError::Backend(
                            "run is currently leased by a worker".to_string(),
                        )),
                        Some("completed" | "cancelled") => Err(SchedulerError::Backend(
                            "run is already terminal".to_string(),
                        )),
                        Some(_) => Err(SchedulerError::Backend(
                            "run could not be paused".to_string(),
                        )),
                        None => Err(SchedulerError::NotFound("run not found".to_string())),
                    };
                }
                Ok(())
            })
        })
        .await
    }

    async fn resume(&self, run_id: &str) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'queued'
                         WHERE run_id = ?1 AND status = 'paused'",
                        ),
                        params![run_id],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    return Err(SchedulerError::Backend("run is not paused".to_string()));
                }
                Ok(())
            })
        })
        .await
    }

    async fn cancel(&self, run_id: &str) -> Result<(), SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let changed = connection
                    .execute(
                        &scheduler.sql(
                            "UPDATE run_queue SET status = 'cancelled', worker = NULL,
                            expires_at_ms = NULL
                         WHERE run_id = ?1
                           AND status NOT IN ('completed', 'cancelled')",
                        ),
                        params![run_id],
                    )
                    .map_err(scheduler_backend)?;
                if changed == 0 {
                    let current: Option<String> = connection
                        .query_row(
                            &scheduler.sql("SELECT status FROM run_queue WHERE run_id = ?1"),
                            params![run_id],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(scheduler_backend)?;
                    return match current.as_deref() {
                        Some("completed" | "cancelled") => Ok(()),
                        Some(_) => Ok(()),
                        None => Err(SchedulerError::NotFound("run not found".to_string())),
                    };
                }
                Ok(())
            })
        })
        .await
    }

    async fn status(&self, run_id: &str) -> Result<Option<RunRequestStatus>, SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                let row = connection
                    .query_row(
                        &scheduler.sql(
                            "SELECT status, worker, expires_at_ms FROM run_queue WHERE run_id = ?1",
                        ),
                        params![run_id],
                        |row| {
                            Ok((
                                row.get::<_, String>(0)?,
                                row.get::<_, Option<String>>(1)?,
                                row.get::<_, Option<i64>>(2)?,
                            ))
                        },
                    )
                    .optional()
                    .map_err(scheduler_backend)?;
                Ok(row.map(|(status, worker, expires)| match status.as_str() {
                    "queued" => RunRequestStatus::Queued,
                    "leased" => RunRequestStatus::Leased {
                        worker: worker.unwrap_or_default(),
                        expires_at_ms: expires.unwrap_or_default().max(0) as u64,
                    },
                    "completed" => RunRequestStatus::Completed,
                    "paused" => RunRequestStatus::Paused,
                    "cancelled" => RunRequestStatus::Cancelled,
                    _ => RunRequestStatus::Queued,
                }))
            })
        })
        .await
    }

    async fn request(&self, run_id: &str) -> Result<Option<RunRequest>, SchedulerError> {
        let run_id = run_id.to_string();
        self.run(move |scheduler| {
            scheduler.with_connection(|connection| {
                connection
                    .query_row(
                        &scheduler.sql("SELECT run_id, input, agent, enqueued_at_ms, fence, expires_at_ms, context
                         FROM run_queue WHERE run_id = ?1"),
                        params![run_id],
                        |row| {
                            Ok(RunRequest {
                                run_id: row.get(0)?,
                                input: row.get(1)?,
                                agent: row.get(2)?,
                                enqueued_at_ms: row.get::<_, i64>(3)? as u64,
                                fence: row.get::<_, i64>(4)? as u64,
                                expires_at_ms: row
                                    .get::<_, Option<i64>>(5)?
                                    .unwrap_or_default()
                                    .max(0) as u64,
                                context: row.get(6)?,
                            })
                        },
                    )
                    .optional()
                    .map_err(scheduler_backend)
            })
        })
        .await
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::durable::{RunEventKind, RunHandle};

    #[tokio::test]
    async fn sqlite_journal_round_trips_and_prunes() {
        let dir = tempfile::tempdir().unwrap();
        let journal: std::sync::Arc<dyn RunJournal> =
            std::sync::Arc::new(SqliteRunJournal::new(dir.path().join("runs.db")).unwrap());
        let handle = RunHandle::new(std::sync::Arc::clone(&journal), "run-1");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::Plan {
                iteration: 0,
                actions: Vec::new(),
                output: Some("done".to_string()),
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 0,
                tokens: None,
            })
            .await
            .unwrap();

        let reopened = SqliteRunJournal::new(dir.path().join("runs.db")).unwrap();
        assert_eq!(reopened.events("run-1").await.unwrap().len(), 3);
        reopened.prune("run-1", 1).await.unwrap();
        let events = reopened.events("run-1").await.unwrap();
        assert_eq!(events.first().unwrap().seq, 0);
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn sqlite_scheduler_rejects_expired_and_stale_fences() {
        let dir = tempfile::tempdir().unwrap();
        let scheduler = SqliteRunScheduler::new(dir.path().join("queue.db")).unwrap();
        scheduler
            .enqueue(RunRequest::new("r1", "task"))
            .await
            .unwrap();
        let stale = scheduler
            .claim("worker-a", Duration::from_millis(10))
            .await
            .unwrap()
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;

        assert!(scheduler
            .complete_owned("r1", "worker-a", stale.fence)
            .await
            .is_err());
        assert!(scheduler
            .pause_owned("r1", "worker-a", stale.fence)
            .await
            .is_err());

        let fresh = scheduler
            .claim("worker-b", Duration::from_millis(500))
            .await
            .unwrap()
            .unwrap();
        assert!(fresh.fence > stale.fence);
        assert!(scheduler
            .complete_owned("r1", "worker-a", stale.fence)
            .await
            .is_err());
        scheduler
            .complete_owned("r1", "worker-b", fresh.fence)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn sqlite_enqueue_if_absent_and_request_are_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let scheduler = SqliteRunScheduler::new(dir.path().join("queue.db")).unwrap();
        scheduler
            .enqueue(RunRequest::new("r1", "task").with_fence(3))
            .await
            .unwrap();
        let stored = scheduler.request("r1").await.unwrap().unwrap();
        assert_eq!(stored.input, "task");
        assert_eq!(stored.fence, 3);
        assert!(!scheduler
            .enqueue_if_absent(RunRequest::new("r1", "other"))
            .await
            .unwrap());
        assert!(scheduler
            .enqueue_if_absent(RunRequest::new("r2", "other"))
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn sqlite_scheduler_claims_and_reclaims() {
        let dir = tempfile::tempdir().unwrap();
        let scheduler = SqliteRunScheduler::new(dir.path().join("queue.db")).unwrap();
        scheduler
            .enqueue(RunRequest::new("r1", "task"))
            .await
            .unwrap();
        let lease = Duration::from_secs(300);
        let claimed = scheduler.claim("worker-a", lease).await.unwrap().unwrap();
        assert_eq!(claimed.run_id, "r1");
        assert!(claimed.expires_at_ms > now_ms());
        assert!(scheduler.claim("worker-b", lease).await.unwrap().is_none());

        // Expire only the lease we just observed, independent of runner speed.
        let changed = scheduler
            .with_connection(|connection| {
                connection
                    .execute(
                        "UPDATE run_queue SET expires_at_ms = 0
                         WHERE run_id = ?1 AND worker = ?2 AND fence = ?3 AND status = 'leased'",
                        params![claimed.run_id, "worker-a", claimed.fence as i64],
                    )
                    .map_err(scheduler_backend)
            })
            .unwrap();
        assert_eq!(changed, 1);
        let reclaimed = scheduler.claim("worker-b", lease).await.unwrap().unwrap();
        assert_eq!(reclaimed.run_id, "r1");
        assert_eq!(reclaimed.fence, claimed.fence + 1);
        scheduler.complete("r1").await.unwrap();
        assert_eq!(
            scheduler.status("r1").await.unwrap(),
            Some(RunRequestStatus::Completed)
        );
    }
}
