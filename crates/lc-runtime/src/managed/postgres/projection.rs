//! Durable post-commit session delivery, scoped to the registered task and actor.
use super::*;

/// A successful turn awaiting idempotent delivery to its bound session.
pub struct PendingTurn {
    namespace: String,
    family: String,
    target: String,
    origin: (String, u64),
    /// Stable run ID in the source service.
    pub run_id: String,
    /// Redacted user input and effective controls.
    pub request: String,
    /// Redacted terminal answer.
    pub output: String,
    /// Applied revision committed with this result.
    pub revision: u64,
    /// Original commit time, retained on redelivery.
    pub completed_at_ms: u64,
}

impl PostgresService {
    pub(super) async fn stage_projection(&self, tx: &mut Tx<'_>, run: &Run, at: i64) -> Result<()> {
        let Some(target) = self.task.projection_target() else {
            return Ok(());
        };
        if !valid(&target) || run.state.version != run.state.applied {
            return Err(PostgresError::Conflict(
                "invalid projection target or revision",
            ));
        }
        let store = &self.store;
        // Read the journal's already-redacted request. A different worker may
        // now be processing this run with a less restrictive retention policy.
        let raw: String = sqlx::query_scalar(
            "SELECT data FROM lc_managed_events WHERE namespace=$1 AND family=$2 AND run_id=$3
             AND data::jsonb #>> '{event,kind}'='run_started' ORDER BY seq LIMIT 1",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&run.id)
        .fetch_one(&mut **tx)
        .await?;
        let started: RunEvent = serde_json::from_str(&raw)?;
        if !self.policy.should_record(&started.event) {
            return Ok(());
        }
        let Event::RunStarted { mut input, .. } = started.event else {
            return Err(PostgresError::Conflict("missing run start"));
        };
        let state = &run.state;
        if !state.instructions.is_empty() || state.answer.is_some() {
            let controls = json!({"revision":state.version,"instructions":state.instructions,"answer":state.answer,"question":state.answer_key});
            let Event::RunStarted { input: quoted, .. } = self.policy.sanitize(Event::RunStarted {
                input: controls.to_string(),
                agent: None,
                fork_of: None,
            }) else {
                return Err(PostgresError::Conflict("invalid projected controls"));
            };
            input.push_str(&format!(
                "\nApplied controls for revision {}: {quoted}",
                state.version
            ));
        }
        sqlx::query("INSERT INTO lc_managed_pending_turns(namespace,family,run_id,target,completed_at,request)
                     VALUES ($1,$2,$3,$4,$5,$6)")
            .bind(&store.namespace).bind(&store.family).bind(&run.id).bind(target)
            .bind(at).bind(input).execute(&mut **tx).await?;
        Ok(())
    }

    /// Read a requested pending turn or the oldest pending turn for this binding.
    /// Multiple consumers can see the same turn and must use idempotent sinks.
    pub async fn pending_turn(
        &self,
        who: &Principal,
        target: &str,
        id: Option<&str>,
    ) -> Result<Option<PendingTurn>> {
        if self.task.projection_target().as_deref() != Some(target) {
            return Err(PostgresError::NotFound);
        }
        let store = &self.store;
        let row=sqlx::query("SELECT p.run_id,p.request,p.completed_at,r.outcome,r.state FROM lc_managed_pending_turns p
            JOIN lc_managed_runs r USING(namespace,family,run_id)
            WHERE p.namespace=$1 AND p.family=$2 AND p.target=$3 AND r.tenant=$4 AND r.actor=$5
            AND r.definition=$6 AND r.phase='succeeded' AND ($7::text IS NULL OR p.run_id=$7)
            ORDER BY p.completed_at,p.run_id LIMIT 1")
            .bind(&store.namespace).bind(&store.family).bind(target).bind(&who.tenant_id).bind(&who.subject)
            .bind(&self.definition).bind(id).fetch_optional(&store.pool).await?;
        let Some(row) = row else { return Ok(None) };
        let state = decode_state(row.try_get("state")?)?;
        let run_id: String = row.try_get("run_id")?;
        Ok(Some(PendingTurn {
            namespace: store.namespace.clone(),
            family: store.family.clone(),
            target: target.to_owned(),
            origin: (run_id.clone(), state.applied),
            run_id,
            request: row.try_get("request")?,
            output: row.try_get("outcome")?,
            revision: state.applied,
            completed_at_ms: row.try_get::<i64, _>("completed_at")? as u64,
        }))
    }

    /// Remove the pending delivery only after all required writes have succeeded.
    pub async fn acknowledge_turn(&self, who: &Principal, turn: &PendingTurn) -> Result<()> {
        let store = &self.store;
        if turn.run_id != turn.origin.0
            || turn.revision != turn.origin.1
            || store.namespace != turn.namespace
            || store.family != turn.family
            || self.task.projection_target().as_deref() != Some(turn.target.as_str())
        {
            return Err(PostgresError::NotFound);
        }
        let mut tx = store.pool.begin().await?;
        let run = store.lock(&mut tx, &turn.run_id).await?;
        owner(&run, who)?;
        if run.definition != self.definition
            || run.phase != Phase::Succeeded
            || run.state.applied != turn.revision
        {
            return Err(PostgresError::NotFound);
        }
        sqlx::query("DELETE FROM lc_managed_pending_turns WHERE namespace=$1 AND family=$2 AND run_id=$3 AND target=$4")
            .bind(&store.namespace).bind(&store.family).bind(&run.id).bind(&turn.target)
            .execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(())
    }
}
