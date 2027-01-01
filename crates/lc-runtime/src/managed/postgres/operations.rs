use super::*;

impl PgStore {
    pub(super) async fn expire_answer(&self, tx: &mut Tx<'_>, run: &mut Run) -> Result<()> {
        run.state.answer = None;
        run.state.answer_key = None;
        if let Some(id) = run.state.answer_id.take() {
            sqlx::query(
                "UPDATE lc_managed_commands
                 SET receipt=(receipt::jsonb || '{\"status\":\"expired\"}'::jsonb)::text
                 WHERE namespace=$1 AND family=$2 AND run_id=$3 AND id=$4
                 AND (receipt::jsonb ->> 'version')::bigint > $5",
            )
            .bind(&self.namespace)
            .bind(&self.family)
            .bind(&run.id)
            .bind(id)
            .bind(number(run.state.applied)?)
            .execute(&mut **tx)
            .await?;
        }
        Ok(())
    }

    pub(super) async fn begin_step(&self, id: &str, fence: u64, revision: u64) -> Result<bool> {
        let mut tx = self.pool.begin().await?;
        let mut run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, None, at) {
            return Err(PostgresError::LostLease);
        }
        if run.state.held || run.state.version != revision {
            return Err(PostgresError::Conflict(
                "control changed before the worker step",
            ));
        }
        run.state.expired |= wait_deadline(&run.state, at as u64);
        if run.state.expired {
            self.expire_answer(&mut tx, &mut run).await?;
        }
        if run.state.applied != revision {
            run.state.applied = revision;
            self.event(
                &mut tx,
                &mut run,
                at,
                diagnostic("managed_control_observed", json!({"version": revision})),
                false,
            )
            .await?;
        }
        self.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(run.state.expired)
    }

    pub(in crate::managed) async fn current_for_dispatch(
        &self,
        id: &str,
        fence: u64,
        revision: u64,
        check_deadline: bool,
    ) -> Result<bool> {
        let mut tx = self.pool.begin().await?;
        let run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        let current = lease_matches(&run, fence, None, at)
            && !run.state.held
            && run.state.version == revision
            && (!check_deadline || !wait_deadline(&run.state, at as u64));
        tx.commit().await?;
        Ok(current)
    }

    pub(in crate::managed) async fn account(
        &self,
        id: &str,
        fence: u64,
        revision: u64,
        entry: WaitEvent,
        check_current: bool,
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        let mut run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, None, at) {
            return Err(PostgresError::LostLease);
        }
        if check_current
            && (run.state.version != revision
                || run.state.held
                || wait_deadline(&run.state, at as u64))
        {
            return Err(PostgresError::Conflict(
                "managed wait no longer permits polling",
            ));
        }
        if run.state.timeline.is_none() {
            return Err(PostgresError::Conflict("no active wait timeline"));
        }
        super::super::milestone(&mut run.state, entry);
        if serde_json::to_vec(&run.state)?.len()
            > super::super::STATE_BYTES - super::super::TRANSITION_BYTES
        {
            return Err(PostgresError::Input(
                "managed state exceeds the reserved byte limit",
            ));
        }
        self.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(())
    }

    pub(in crate::managed) async fn reserve(
        &self,
        id: &str,
        fence: u64,
        revision: u64,
        key: &str,
        hash: &str,
    ) -> Result<Permit> {
        let mut tx = self.pool.begin().await?;
        let run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, None, at) {
            return Err(PostgresError::LostLease);
        }
        if run.state.version != revision || run.state.held {
            return Err(PostgresError::Conflict(
                "control changed before operation dispatch",
            ));
        }
        let existing: Option<(String, Option<String>)> = sqlx::query_as(
            "SELECT hash,receipt FROM lc_managed_operations
             WHERE namespace=$1 AND family=$2 AND run_id=$3 AND key=$4",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(id)
        .bind(key)
        .fetch_optional(&mut *tx)
        .await?;
        let permit = match existing {
            Some((expected, _)) if expected != hash => {
                return Err(PostgresError::Conflict("operation parameters changed"))
            }
            Some((_, Some(receipt))) => Permit::Confirmed(serde_json::from_str(&receipt)?),
            Some((_, None)) => Permit::Unknown,
            None => {
                if wait_deadline(&run.state, at as u64) {
                    return Err(PostgresError::Conflict("managed wait deadline elapsed"));
                }
                sqlx::query(
                    "INSERT INTO lc_managed_operations(namespace,family,run_id,key,hash)
                    VALUES ($1,$2,$3,$4,$5)",
                )
                .bind(&self.namespace)
                .bind(&self.family)
                .bind(id)
                .bind(key)
                .bind(hash)
                .execute(&mut *tx)
                .await?;
                Permit::Send
            }
        };
        tx.commit().await?;
        Ok(permit)
    }

    pub(in crate::managed) async fn unresolved_for_step(
        &self,
        id: &str,
        fence: u64,
    ) -> Result<Vec<String>> {
        let mut tx = self.pool.begin().await?;
        let run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, None, at) {
            return Err(PostgresError::LostLease);
        }
        let keys = self.unresolved(&mut tx, id).await?;
        tx.commit().await?;
        Ok(keys)
    }

    pub(in crate::managed) async fn confirm_for_step(
        &self,
        id: &str,
        fence: u64,
        key: &str,
        receipt: Value,
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        let run = self.lock(&mut tx, id).await?;
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, None, at) {
            return Err(PostgresError::LostLease);
        }
        self.record_receipt(&mut tx, id, key, receipt).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn record_receipt(
        &self,
        tx: &mut Tx<'_>,
        id: &str,
        key: &str,
        receipt: Value,
    ) -> Result<bool> {
        let encoded = super::super::encode_receipt(key, &receipt).map_err(PostgresError::Input)?;
        let existing: Option<String> = sqlx::query_scalar(
            "SELECT receipt FROM lc_managed_operations
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND key=$4",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(id)
        .bind(key)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or(PostgresError::Conflict("operation was never reserved"))?;
        if let Some(existing) = existing {
            if serde_json::from_str::<Value>(&existing)? != receipt {
                return Err(PostgresError::Conflict(
                    "operation receipt was already committed",
                ));
            }
            return Ok(false);
        }
        sqlx::query(
            "UPDATE lc_managed_operations SET receipt=$5
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND key=$4",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(id)
        .bind(key)
        .bind(encoded)
        .execute(&mut **tx)
        .await?;
        Ok(true)
    }
}

impl PostgresService {
    /// Record independently verified evidence of a pending external operation.
    /// No work is resumed until the owner issues an explicit control.
    pub async fn confirm_operation(
        &self,
        who: &Principal,
        id: &str,
        key: &str,
        receipt: Value,
    ) -> Result<()> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let mut run = store.lock(&mut tx, id).await?;
        owner(&run, who)?;
        if !matches!(run.phase, Phase::Waiting | Phase::Cancelled) {
            return Err(PostgresError::Conflict(
                "operation verification requires a stopped worker",
            ));
        }
        if !store.record_receipt(&mut tx, id, key, receipt).await? {
            tx.commit().await?;
            return Ok(());
        }
        if run.state.verifying && store.unresolved(&mut tx, id).await?.is_empty() {
            run.state.verifying = false;
        }
        let at = db_now(&mut tx).await?;
        let version = run.state.version;
        store
            .event(
                &mut tx,
                &mut run,
                at,
                diagnostic(
                    "managed_operation_verified",
                    json!({"version":version,"key":key}),
                ),
                false,
            )
            .await?;
        store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(())
    }
}
