use super::*;

impl PostgresService {
    /// Reconcile one remote cancellation. After an uncertain send, a worker
    /// queries remote state and does not issue a second cancel request.
    pub async fn reconcile_cancellation(&self) -> Result<bool> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let at = db_now(&mut tx).await?;
        let item: Option<(String, i32, String)> = sqlx::query_as(
            "SELECT c.run_id,c.attempt,r.tenant
             FROM lc_managed_cancels c JOIN lc_managed_runs r USING(namespace,family,run_id)
             WHERE c.namespace=$1 AND c.family=$2 AND r.definition=$3 AND c.due_ms<=$4
             ORDER BY c.due_ms,c.run_id LIMIT 1 FOR UPDATE OF c SKIP LOCKED",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&self.definition)
        .bind(at)
        .fetch_optional(&mut *tx)
        .await?;
        let Some((id, attempt, tenant)) = item else {
            return Ok(false);
        };
        sqlx::query(
            "UPDATE lc_managed_cancels SET state='pending',due_ms=$4,attempt=$5
            WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&id)
        .bind(at.saturating_add(30_000))
        .bind(attempt + 1)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;

        let call = async {
            if attempt == 0 {
                self.task.cancel_remote(&id, Some(&tenant)).await
            } else {
                self.task.reconcile_cancel(&id, Some(&tenant)).await
            }
        };
        let outcome = tokio::time::timeout(Duration::from_secs(10), call)
            .await
            .ok()
            .and_then(std::result::Result::ok);
        let state = match outcome.as_deref() {
            Some(
                v @ ("cancelled" | "completed" | "failed" | "local-only" | "pending" | "queued"
                | "input_required" | "running" | "unbound"),
            ) => v,
            _ => "unknown",
        };
        let mut tx = store.pool.begin().await?;
        let at = db_now(&mut tx).await?;
        let retry = (matches!(
            state,
            "unknown" | "pending" | "queued" | "input_required" | "running" | "unbound"
        ) && attempt < 10)
            .then(|| at.saturating_add(1000_i64 * (1 << attempt.min(6))));
        sqlx::query(
            "UPDATE lc_managed_cancels SET state=$4,due_ms=$5
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND attempt=$6",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&id)
        .bind(state)
        .bind(retry)
        .bind(attempt + 1)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(true)
    }

    /// Return the last known state of the authorized remote cancellation.
    pub async fn remote_cancellation_status(
        &self,
        who: &Principal,
        id: &str,
    ) -> Result<Option<String>> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        owner(&store.lock(&mut tx, id).await?, who)?;
        let value = sqlx::query_scalar(
            "SELECT state FROM lc_managed_cancels
            WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(value)
    }
}
