//! Explicit waiting-checkpoint conversion between registered SQLite definitions.
use super::*;

struct Before {
    state: Vec<u8>,
    position: Option<u64>,
    owner: Option<lc_core::RunOwnership>,
    checkpoint: Value,
}

fn snapshot(db: &Connection, id: &str, expected: &str, revision: u64) -> Db<Before> {
    let s = state(db, id)?;
    if read_definition_version(db, id)?.as_deref() != Some(expected)
        || status(db, id)? != "paused"
        || !s.waiting
        || s.answer.is_some()
        || s.version != revision
    {
        return Err("waiting checkpoint no longer matches migration".into());
    }
    if !unresolved(db, id)?.is_empty() {
        return Err("unresolved operations block migration".into());
    }
    let mut query = db.prepare("SELECT data FROM run_events WHERE run_id=? ORDER BY seq")?;
    let events = query
        .query_map([id], |row| row.get::<_, String>(0))?
        .map(|row| -> Db<_> { Ok(serde_json::from_str::<RunEvent>(&row?)?) })
        .collect::<Db<Vec<_>>>()?;
    Ok(Before {
        state: serde_json::to_vec(&s)?,
        position: events.last().map(|event| event.seq),
        owner: crate::identity::ownership_from_events(&events),
        checkpoint: s.wait.ok_or("no waiting checkpoint")?.checkpoint,
    })
}

fn authorize(before: &Before, principal: Option<&Principal>, multi_tenant: bool) -> bool {
    match &before.owner {
        Some(owner) => principal.is_some_and(|principal| owner.is_owned_by(principal)),
        None => !multi_tenant,
    }
}

impl RunService {
    /// Convert an inactive waiting checkpoint to this worker's registered version.
    ///
    /// The converter runs outside the database write transaction. On reentry,
    /// ownership, full checkpoint state, operation ledger, control revision and
    /// journal position must still match. Old answers and hints become stale.
    pub async fn migrate_waiting_definition_as(
        &self,
        id: &str,
        principal: Option<&Principal>,
        expected_definition: &str,
        expected_revision: u64,
        convert: impl FnOnce(&Value) -> Result<Value, String> + Send,
    ) -> Result<View, RunError> {
        self.authorize_run(id, principal).await?;
        let store = self.managed_store()?;
        let target = store.4.clone().ok_or_else(|| {
            RunError::Configuration(
                "waiting migration requires a registered destination definition".into(),
            )
        })?;
        if !valid(expected_definition) || expected_definition == target {
            return Err(RunError::Configuration(
                "migration requires a distinct source definition".into(),
            ));
        }
        let id = id.to_owned();
        let expected = expected_definition.to_owned();
        let who = principal.cloned();
        let multi_tenant = self.is_multi_tenant();
        let before = {
            let (id, expected, who) = (id.clone(), expected.clone(), who.clone());
            store
                .tx(move |db| {
                    let before = snapshot(db, &id, &expected, expected_revision)?;
                    if !authorize(&before, who.as_ref(), multi_tenant) {
                        return Err("run owner changed before migration".into());
                    }
                    Ok(before)
                })
                .await
                .map_err(RunError::Scheduler)?
        };
        let converted = convert(&before.checkpoint).map_err(RunError::Scheduler)?;
        store
            .tx(move |db| {
                let current = snapshot(db, &id, &expected, expected_revision)?;
                if !authorize(&current, who.as_ref(), multi_tenant)
                    || before.owner != current.owner
                    || before.state != current.state
                    || before.position != current.position
                {
                    return Err("waiting checkpoint changed during migration".into());
                }
                let mut s = state(db, &id)?;
                let mut wait = s.wait.clone().ok_or("no waiting checkpoint")?;
                wait.checkpoint = converted;
                s.dispatched = s
                    .dispatched
                    .checked_add(1)
                    .ok_or("wait generation exhausted")?;
                let PreparedNext::Wait(mut next) = prepare_next(&id, &s, Next::Wait(wait))? else {
                    return Err("missing migrated wait".into());
                };
                if let Some(timeline) = s.timeline {
                    db.execute(
                        "INSERT INTO managed_timelines(run,generation,data) VALUES(?,?,?)",
                        params![id, s.generation, serde_json::to_string(&timeline)?],
                    )?;
                }
                next.version = next
                    .version
                    .checked_add(1)
                    .ok_or("control revision exhausted")?;
                next.held = s.held;
                db.execute("DELETE FROM managed_inbox WHERE run=?", [&id])?;
                db.execute(
                    "UPDATE managed_run_queue SET definition_version=? WHERE run_id=?",
                    params![target, id],
                )?;
                event(
                    db,
                    &id,
                    Event::Custom {
                        name: "managed_definition_migrated".into(),
                        payload: serde_json::json!({"from":expected,"to":target,
                    "revision":next.version,"generation":next.generation}),
                    },
                )?;
                check(db, &id, &mut next)?;
                save(db, &id, &next)?;
                read_view(db, id)
            })
            .await
            .map_err(RunError::Scheduler)
    }
}
