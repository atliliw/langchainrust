//! Read a control snapshot from the same transaction as its journal cursor.
use super::{read_view, Db, RunService, View};
use crate::{
    progress::{progress_from_events, TaskProgress},
    runs::RunError,
};
use lc_agents::durable::{RunEvent, RunRequestStatus};
use lc_core::Principal;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use std::time::Duration;

// The inbox needs ownership, lifecycle, open tools, questions and approvals.
// Keep the same predicate in the partial index and the query. Detailed views
// always use the complete journal, including annotations and artifacts.
const INBOX_EVENTS: &str = "json_extract(data,'$.event.kind') NOT IN ('custom','run_claimed')
    OR json_extract(data,'$.event.name') IN ('run_ownership','run_ownership_aborted','task_input_required','task_input_provided')";

pub(super) fn initialize(db: &Connection) -> Db<()> {
    db.execute_batch(&format!("CREATE INDEX IF NOT EXISTS managed_inbox_events_v1 ON run_events(run_id,seq) WHERE {INBOX_EVENTS}"))?;
    Ok(())
}

// A watcher owns one read-only connection. Never hold a transaction while
// sleeping. SQLite's per-connection data_version also observes other processes.
pub(super) async fn watch_sqlite(
    path: std::path::PathBuf,
    id: String,
    fence: u64,
    revision: u64,
) -> Result<(), String> {
    let mut ticks = tokio::time::interval(Duration::from_millis(50));
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut reader = tokio::task::spawn_blocking(move || -> Db<_> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.busy_timeout(Duration::from_secs(5))?;
        Ok((db, id, None::<(i64, u64)>))
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    loop {
        ticks.tick().await;
        let checked = tokio::task::spawn_blocking(move || -> Db<_> {
            let (mut db,id,cache) = reader;
            let change = db.query_row("PRAGMA data_version", [], |r|r.get::<_,i64>(0))?;
            let deadline = match cache {
                Some((v,deadline)) if v == change => deadline,
                _ => {
                    let tx = db.transaction()?;
                    let s = super::state(&tx,&id)?;
                    if s.held || s.version != revision {return Ok(None);}
                    let expires = tx.query_row(
                        "SELECT expires_at_ms FROM managed_run_queue WHERE run_id=? AND fence=? AND status='leased'",
                        rusqlite::params![id,fence], |r|r.get::<_,u64>(0)).optional()?.unwrap_or(0);
                    expires.min(s.wait.and_then(|w|w.deadline).unwrap_or(u64::MAX))
                }
            };
            Ok((deadline > super::now()).then_some((db,id,Some((change,deadline)))))
        }).await.map_err(|e|e.to_string())?.map_err(|e|e.to_string())?;
        match checked {
            Some(next) => reader = next,
            None => return Ok(()),
        }
    }
}

impl RunService {
    pub(crate) async fn managed_client_snapshot(
        &self,
        id: &str,
        principal: Option<&Principal>,
    ) -> Result<(TaskProgress, View), RunError> {
        self.read_control_snapshot(id, principal, false).await
    }

    pub(crate) async fn read_control_snapshot(
        &self,
        id: &str,
        principal: Option<&Principal>,
        inbox: bool,
    ) -> Result<(TaskProgress, View), RunError> {
        if self.is_multi_tenant() && principal.is_none() {
            return Err(RunError::Forbidden("authentication required".into()));
        }
        let path = self.managed_store()?.0.clone();
        let run = id.to_string();
        let who = principal.cloned();
        let multi_tenant = self.is_multi_tenant();
        tokio::task::spawn_blocking(move || -> Db<_> {
            let mut connection =
                Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            connection.busy_timeout(Duration::from_secs(5))?;
            let db = connection.transaction()?;
            let queue = db
                .query_row(
                    "SELECT status,worker,expires_at_ms FROM managed_run_queue WHERE run_id=?",
                    [&run],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, Option<String>>(1)?,
                            r.get::<_, Option<u64>>(2)?,
                        ))
                    },
                )
                .optional()?;
            let Some((status, worker, expiry)) = queue else {
                return Ok(Err(RunError::NotFound(run)));
            };
            let sql = if inbox {
                format!("SELECT data FROM run_events INDEXED BY managed_inbox_events_v1 WHERE run_id=? AND ({INBOX_EVENTS}) ORDER BY seq")
            } else {
                "SELECT data FROM run_events WHERE run_id=? ORDER BY seq".to_string()
            };
            let mut query = db.prepare(&sql)?;
            let events = query
                .query_map([&run], |row| row.get::<_, String>(0))?
                .map(|row| -> Db<_> { Ok(serde_json::from_str::<RunEvent>(&row?)?) })
                .collect::<Db<Vec<_>>>()?;
            let owner = crate::identity::ownership_from_events(&events);
            let allowed = match owner {
                Some(owner) => who.as_ref().is_some_and(|who| owner.is_owned_by(who)),
                None => !multi_tenant,
            };
            if !allowed {
                return Ok(Err(RunError::Forbidden("run access denied".into())));
            }
            let queue = match status.as_str() {
                "queued" => RunRequestStatus::Queued,
                "paused" => RunRequestStatus::Paused,
                "completed" => RunRequestStatus::Completed,
                "cancelled" => RunRequestStatus::Cancelled,
                "leased" => {
                    let (Some(worker), Some(expires_at_ms)) = (worker, expiry) else {
                        return Err("incomplete managed lease".into());
                    };
                    RunRequestStatus::Leased {
                        worker,
                        expires_at_ms,
                    }
                }
                _ => return Err("unknown managed queue status".into()),
            };
            let progress = progress_from_events(&run, &events, Some(&queue));
            Ok(Ok((progress, read_view(&db, run)?)))
        })
        .await
        .map_err(|error| RunError::Scheduler(error.to_string()))?
        .map_err(|error| RunError::Scheduler(error.to_string()))?
    }
}
