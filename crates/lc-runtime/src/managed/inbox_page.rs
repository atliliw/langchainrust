//! Bounded discovery over managed runs. Journal ownership remains authoritative.
use super::{Db, RunError, RunService};
use crate::runs::InboxCursor;
use lc_core::Principal;
use rusqlite::{params, Connection, OpenFlags};
use std::time::Duration;

fn owner_sql(run: &str) -> String {
    format!(
        "SELECT json_extract(e.data,'$.event.payload.tenant_id') AS owner_tenant,
                json_extract(e.data,'$.event.payload.owner')
         FROM run_events e
         WHERE e.run_id={run}
           AND json_extract(e.data,'$.event.kind')='custom'
           AND json_extract(e.data,'$.event.name')='run_ownership'
           AND json_type(e.data,'$.event.payload.tenant_id')='text'
           AND json_type(e.data,'$.event.payload.owner')='text'
           AND json_extract(e.data,'$.event.payload.tenant_id')<>''
           AND json_extract(e.data,'$.event.payload.owner')<>''
           AND e.seq > COALESCE((SELECT max(a.seq) FROM run_events a
              WHERE a.run_id=e.run_id AND json_extract(a.data,'$.event.kind')='custom'
                AND json_extract(a.data,'$.event.name')='run_ownership_aborted'),-1)
         ORDER BY e.seq LIMIT 1"
    )
}

pub(super) fn initialize(db: &Connection) -> Db<()> {
    super::client_view::initialize(db)?;
    let existed: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='managed_inbox_index')",
        [],
        |row| row.get(0),
    )?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS managed_inbox_index(
            run TEXT PRIMARY KEY, created_at_ms INTEGER NOT NULL, tenant TEXT, actor TEXT);
         CREATE INDEX IF NOT EXISTS managed_inbox_actor_cursor
         ON managed_inbox_index(tenant,actor,created_at_ms,run);",
    )?;
    // Capture the first timestamp once. Wakes change queue order and
    // journal retention can drop the original event.
    if !existed {
        db.execute_batch(&format!(
            "INSERT INTO managed_inbox_index(run,created_at_ms)
             SELECT q.run_id, COALESCE((SELECT e.at_ms FROM run_events e
               WHERE e.run_id=q.run_id ORDER BY e.seq LIMIT 1),q.enqueued_at_ms)
             FROM managed_run_queue q;
             UPDATE managed_inbox_index SET (tenant,actor)=({});",
            owner_sql("managed_inbox_index.run")
        ))?;
    }
    // Existing journal APIs append ownership when an administrator adopts a
    // legacy run. Pruning deletes and reinserts records in the same transaction.
    db.execute_batch(&format!(
        "CREATE TRIGGER IF NOT EXISTS managed_inbox_insert AFTER INSERT ON managed_run_queue
         BEGIN
           INSERT INTO managed_inbox_index(run,created_at_ms) VALUES(NEW.run_id,
             COALESCE((SELECT at_ms FROM run_events WHERE run_id=NEW.run_id ORDER BY seq LIMIT 1),
                      NEW.enqueued_at_ms));
           UPDATE managed_inbox_index SET (tenant,actor)=({new_owner}) WHERE run=NEW.run_id;
         END;
         CREATE TRIGGER IF NOT EXISTS managed_inbox_delete AFTER DELETE ON managed_run_queue
         BEGIN DELETE FROM managed_inbox_index WHERE run=OLD.run_id; END;
         CREATE TRIGGER IF NOT EXISTS managed_inbox_owner_insert AFTER INSERT ON run_events
         WHEN json_extract(NEW.data,'$.event.kind')='custom'
           AND json_extract(NEW.data,'$.event.name') IN ('run_ownership','run_ownership_aborted')
         BEGIN
           UPDATE managed_inbox_index SET (tenant,actor)=({new_owner}) WHERE run=NEW.run_id;
         END;
         CREATE TRIGGER IF NOT EXISTS managed_inbox_owner_delete AFTER DELETE ON run_events
         WHEN json_extract(OLD.data,'$.event.kind')='custom'
           AND json_extract(OLD.data,'$.event.name') IN ('run_ownership','run_ownership_aborted')
         BEGIN
           UPDATE managed_inbox_index SET (tenant,actor)=({old_owner}) WHERE run=OLD.run_id;
         END;",
        new_owner = owner_sql("NEW.run_id"),
        old_owner = owner_sql("OLD.run_id"),
    ))?;
    let lanes_current: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='trigger'
         AND name='managed_lane_owner_insert')",
        [],
        |row| row.get(0),
    )?;
    if !lanes_current {
        db.execute_batch(&format!(
            "UPDATE managed_lanes SET tenant=coalesce(
                (SELECT i.tenant FROM managed_inbox_index i WHERE i.run=managed_lanes.run),'')
             WHERE EXISTS(SELECT 1 FROM managed_inbox_index i WHERE i.run=managed_lanes.run);
             CREATE TRIGGER managed_lane_owner_insert AFTER INSERT ON run_events
             WHEN json_extract(NEW.data,'$.event.kind')='custom'
               AND json_extract(NEW.data,'$.event.name') IN ('run_ownership','run_ownership_aborted')
             BEGIN
               UPDATE managed_lanes SET tenant=coalesce(
                 (SELECT owner_tenant FROM ({new_owner}) AS source),'')
               WHERE run=NEW.run_id;
             END;
             CREATE TRIGGER managed_lane_owner_delete AFTER DELETE ON run_events
             WHEN json_extract(OLD.data,'$.event.kind')='custom'
               AND json_extract(OLD.data,'$.event.name') IN ('run_ownership','run_ownership_aborted')
             BEGIN
               UPDATE managed_lanes SET tenant=coalesce(
                 (SELECT owner_tenant FROM ({old_owner}) AS source),'')
               WHERE run=OLD.run_id;
             END;",
            new_owner = owner_sql("NEW.run_id"),
            old_owner = owner_sql("OLD.run_id"),
        ))?;
    }
    Ok(())
}

fn query(
    db: &Connection,
    owner: Option<(&str, &str)>,
    after: (i64, &str),
    limit: usize,
) -> Db<Vec<(InboxCursor, u64)>> {
    let (tenant, actor) = owner.unzip();
    let mut query = db.prepare(
        "SELECT m.created_at_ms,m.run,COALESCE(
             (SELECT e.at_ms FROM run_events e WHERE e.run_id=m.run ORDER BY e.seq DESC LIMIT 1),
             m.created_at_ms)
         FROM managed_inbox_index m
         WHERE m.tenant IS ?1 AND m.actor IS ?2 AND (m.created_at_ms,m.run)>(?3,?4)
         ORDER BY m.created_at_ms,m.run LIMIT ?5",
    )?;
    let results = query
        .query_map(params![tenant, actor, after.0, after.1, limit], |row| {
            Ok((
                InboxCursor {
                    started_at_ms: row.get(0)?,
                    run_id: row.get(1)?,
                },
                row.get(2)?,
            ))
        })?
        .collect::<Result<_, _>>()?;
    Ok(results)
}

impl RunService {
    pub(crate) async fn managed_inbox_candidates(
        &self,
        principal: Option<&Principal>,
        after: Option<&InboxCursor>,
        limit: usize,
    ) -> Result<Vec<(InboxCursor, u64)>, RunError> {
        let path = self.managed_store()?.0.clone();
        let owner = principal.map(|p| (p.tenant_id.clone(), p.subject.clone()));
        let include_ownerless = !self.is_multi_tenant();
        let after = match after {
            Some(cursor) => {
                let Ok(at) = i64::try_from(cursor.started_at_ms) else {
                    return Ok(Vec::new());
                };
                (at, cursor.run_id.clone())
            }
            None => (0, String::new()),
        };
        let limit = limit.clamp(1, 256);
        tokio::task::spawn_blocking(move || -> Db<_> {
            let mut db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            db.busy_timeout(Duration::from_secs(5))?;
            let tx = db.transaction()?;
            let after = (after.0, after.1.as_str());
            let mut rows = if let Some((tenant, actor)) = owner.as_ref() {
                query(&tx, Some((tenant.as_str(), actor.as_str())), after, limit)?
            } else {
                Vec::new()
            };
            if include_ownerless {
                rows.extend(query(&tx, None, after, limit)?);
                rows.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
                rows.truncate(limit);
            }
            Ok(rows)
        })
        .await
        .map_err(|e| RunError::Scheduler(e.to_string()))?
        .map_err(|e| RunError::Scheduler(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managed::{open, ManagedTask, Next, Step};

    struct Work;
    #[async_trait::async_trait]
    impl ManagedTask for Work {
        async fn step(&self, step: Step) -> Result<Next, String> {
            Ok(Next::Done(step.input))
        }
    }

    #[tokio::test]
    async fn d17_inbox_preserves_visibility_and_phase_after_control_history() {
        use crate::managed::{Action, Command};
        use crate::runs::InboxFilter;
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("history.db");
        let service = open(&db, Work).unwrap().with_multi_tenant(true);
        let alice = Principal::new("tenant", "alice");
        let bob = Principal::new("tenant", "bob");
        service
            .submit_with_id_as(&alice, "job".into(), "input".into())
            .await
            .unwrap();
        for i in 0..12 {
            service
                .command(
                    "job",
                    Some(&alice),
                    Command {
                        id: format!("rev-{i}"),
                        expected: i,
                        action: Action::Revise {
                            text: format!("goal {i}"),
                        },
                    },
                )
                .await
                .unwrap();
        }
        for complete in [false, true] {
            if complete {
                service.process_one().await.unwrap().unwrap();
            }
            let detail = service
                .managed_client_snapshot("job", Some(&alice))
                .await
                .unwrap();
            let page = service
                .inbox_as(Some(&alice), InboxFilter::All, None, 10)
                .await
                .unwrap();
            assert_eq!(page.entries.len(), 1);
            assert_eq!(page.entries[0].phase, detail.0.phase);
            assert!(!page.entries[0].answer_required);
            assert!(service
                .inbox_as(Some(&bob), InboxFilter::All, None, 10)
                .await
                .unwrap()
                .entries
                .is_empty());
            assert!(service
                .read_control_snapshot("job", Some(&bob), true)
                .await
                .is_err());
        }
    }

    #[tokio::test]
    async fn managed_inbox_index_pages_only_the_authenticated_owner_and_backfills() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inbox.db");
        let alice = Principal::new("shared-tenant", "alice");
        let bob = Principal::new("shared-tenant", "bob");
        let service = open(&path, Work).unwrap().with_multi_tenant(true);
        for (owner, id) in [(&alice, "one"), (&bob, "foreign"), (&alice, "two")] {
            service
                .submit_with_id_as(owner, id.into(), "work".into())
                .await
                .unwrap();
        }
        let first = service
            .managed_inbox_candidates(Some(&alice), None, 1)
            .await
            .unwrap();
        assert_eq!(first.len(), 1);
        let next = service
            .managed_inbox_candidates(Some(&alice), Some(&first[0].0), 1)
            .await
            .unwrap();
        assert_eq!(next.len(), 1);
        assert!(["one", "two"].contains(&first[0].0.run_id.as_str()));
        assert!(["one", "two"].contains(&next[0].0.run_id.as_str()));
        assert_ne!(first[0].0.run_id, next[0].0.run_id);
        drop(service);
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            "DROP TRIGGER managed_inbox_insert;
            DROP TRIGGER managed_inbox_delete;
            DROP TRIGGER managed_inbox_owner_insert;
            DROP TRIGGER managed_inbox_owner_delete;
            DROP TABLE managed_inbox_index;",
        )
        .unwrap();
        drop(conn);
        let restored = open(&path, Work).unwrap().with_multi_tenant(true);
        let backfilled = restored
            .managed_inbox_candidates(Some(&alice), None, 8)
            .await
            .unwrap();
        let expected = first.into_iter().chain(next).collect::<Vec<_>>();
        assert_eq!(backfilled, expected);
    }

    #[tokio::test]
    async fn owner_adoption_and_retention_preserve_scoped_cursor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ownership.db");
        let owner = Principal::new("tenant", "owner");
        let service = open(&path, Work).unwrap();
        let id = service.submit("work".into()).await.unwrap();
        let old = service
            .managed_inbox_candidates(None, None, 10)
            .await
            .unwrap()[0]
            .0
            .clone();
        service
            .migrate_run_owner(&id, owner.ownership())
            .await
            .unwrap();
        assert!(service
            .managed_inbox_candidates(None, None, 10)
            .await
            .unwrap()
            .is_empty());
        let lane: String = Connection::open(&path)
            .unwrap()
            .query_row(
                "SELECT tenant FROM managed_lanes WHERE run=?",
                [&id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(lane, "tenant");
        service.process_one().await.unwrap();
        service.journal().prune(&id, 1).await.unwrap();
        assert_eq!(
            service.run_ownership(&id).await.unwrap(),
            Some(owner.ownership())
        );
        let rows = service
            .managed_inbox_candidates(Some(&owner), None, 10)
            .await
            .unwrap();
        assert_eq!(rows[0].0, old);
        assert!(service
            .managed_inbox_candidates(None, None, 10)
            .await
            .unwrap()
            .is_empty());
        assert!(service.events_as(&id, None).await.is_err());
    }
}
