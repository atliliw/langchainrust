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

impl RunService {
    pub(crate) async fn managed_client_snapshot(
        &self,
        id: &str,
        principal: Option<&Principal>,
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
            let mut query =
                db.prepare("SELECT data FROM run_events WHERE run_id=? ORDER BY seq")?;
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
