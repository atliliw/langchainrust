use super::*;

impl PostgresService {
    /// Move an inactive waiting checkpoint to this registered definition.
    ///
    /// A conversion runs outside the transaction. On reentry, the original
    /// version, control revision, checkpoint, journal head and pending
    /// operations are checked again. Old approval and notification handles
    /// remain bound to the previous generation.
    pub async fn migrate_waiting(
        &self,
        who: &Principal,
        id: &str,
        expected_definition: &str,
        expected_revision: u64,
        convert: impl FnOnce(&Value) -> std::result::Result<Value, String> + Send,
    ) -> Result<RunView> {
        if expected_definition == self.definition || !valid(expected_definition) {
            return Err(PostgresError::Input(
                "migration requires a distinct source definition",
            ));
        }
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let old = store.lock(&mut tx, id).await?;
        owner(&old, who)?;
        migratable(&old, expected_definition, expected_revision)?;
        if !store.unresolved(&mut tx, id).await?.is_empty() {
            return Err(PostgresError::Conflict(
                "unresolved operations block migration",
            ));
        }
        let original = serde_json::to_vec(&old.state)?;
        let position = old.next_seq;
        let checkpoint = &old
            .state
            .wait
            .as_ref()
            .ok_or(PostgresError::Conflict("no waiting checkpoint"))?
            .checkpoint;
        tx.commit().await?;
        let changed = convert(checkpoint).map_err(PostgresError::Task)?;

        let mut tx = store.pool.begin().await?;
        let mut run = store.lock(&mut tx, id).await?;
        owner(&run, who)?;
        migratable(&run, expected_definition, expected_revision)?;
        if position != run.next_seq
            || original != serde_json::to_vec(&run.state)?
            || !store.unresolved(&mut tx, id).await?.is_empty()
        {
            return Err(PostgresError::Conflict(
                "waiting checkpoint changed during migration",
            ));
        }
        let at = db_now(&mut tx).await?;
        let previous_wait = run
            .state
            .wait
            .as_ref()
            .ok_or(PostgresError::Conflict("no waiting checkpoint"))?;
        let mut wait = previous_wait.clone();
        wait.checkpoint = changed;
        run.state.dispatched = run
            .state
            .dispatched
            .checked_add(1)
            .ok_or(PostgresError::Conflict("wait generation exhausted"))?;
        let PreparedNext::Wait(mut state) =
            prepare_next(id, &run.state, Next::Wait(wait)).map_err(PostgresError::Task)?
        else {
            return Err(PostgresError::Conflict("missing migrated wait"));
        };
        state.version = state
            .version
            .checked_add(1)
            .ok_or(PostgresError::Conflict("control revision exhausted"))?;
        state.held = run.state.held;
        store.archive_timeline(&mut tx, &mut run).await?;
        run.state = *state;
        run.definition = self.definition.clone();
        sqlx::query("DELETE FROM lc_managed_hints WHERE namespace=$1 AND family=$2 AND run_id=$3")
            .bind(&store.namespace)
            .bind(&store.family)
            .bind(id)
            .execute(&mut *tx)
            .await?;
        let event = diagnostic(
            "managed_definition_migrated",
            json!({
                "from": expected_definition, "to": self.definition,
                "revision": run.state.version, "generation": run.state.generation,
            }),
        );
        store.event(&mut tx, &mut run, at, event, false).await?;
        store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        self.view(who, id).await
    }
}

fn migratable(run: &Run, version: &str, revision: u64) -> Result<()> {
    if run.definition != version
        || run.state.version != revision
        || run.phase != Phase::Waiting
        || run.lease.is_some()
        || !run.state.waiting
        || run.state.answer.is_some()
    {
        return Err(PostgresError::Conflict(
            "run is not waiting at the expected definition and revision",
        ));
    }
    Ok(())
}
