use super::*;
use crate::managed::{
    schedules::{daily_spec, schedule_occurrences},
    DailyRecurrence, MissedRuns, Schedule, ScheduleSpec,
};

impl PostgresService {
    /// Read an owner-scoped schedule, including its most recent admitted run.
    pub async fn schedule(&self, who: &Principal, id: &str) -> Result<Option<Schedule>> {
        let mut tx = self.store.pool.begin().await?;
        let value = self.load_schedule(&mut tx, who, id, false).await?;
        tx.commit().await?;
        Ok(value)
    }

    async fn load_schedule(
        &self,
        tx: &mut Tx<'_>,
        who: &Principal,
        id: &str,
        lock: bool,
    ) -> Result<Option<Schedule>> {
        let query="SELECT body FROM lc_managed_schedules WHERE namespace=$1 AND family=$2 AND tenant=$3 AND actor=$4 AND id=$5";
        let sql = if lock {
            format!("{query} FOR UPDATE")
        } else {
            query.to_owned()
        };
        let body: Option<String> = sqlx::query_scalar(&sql)
            .bind(&self.store.namespace)
            .bind(&self.store.family)
            .bind(&who.tenant_id)
            .bind(&who.subject)
            .bind(id)
            .fetch_optional(&mut **tx)
            .await?;
        Ok(body.as_deref().map(serde_json::from_str).transpose()?)
    }

    async fn save_schedule(
        &self,
        tx: &mut Tx<'_>,
        who: &Principal,
        value: &Schedule,
    ) -> Result<()> {
        let due = value
            .next_at_ms
            .filter(|_| !value.paused)
            .map(number)
            .transpose()?;
        sqlx::query("INSERT INTO lc_managed_schedules(namespace,family,tenant,actor,id,definition,due_ms,body)
            VALUES($1,$2,$3,$4,$5,$6,$7,$8)
            ON CONFLICT(namespace,family,tenant,actor,id) DO UPDATE SET definition=excluded.definition,
            due_ms=excluded.due_ms,body=excluded.body")
            .bind(&self.store.namespace).bind(&self.store.family).bind(&who.tenant_id).bind(&who.subject)
            .bind(&value.spec.id).bind(&value.definition_version).bind(due).bind(serde_json::to_string(value)?)
            .execute(&mut **tx).await?;
        Ok(())
    }

    /// Create with None or update with the observed configuration revision.
    /// Editing input or missed-run policy preserves progress when timing is unchanged.
    pub async fn put_schedule(
        &self,
        who: &Principal,
        spec: ScheduleSpec,
        expected: Option<u64>,
    ) -> Result<Schedule> {
        self.put_spec(who, spec, None, expected).await
    }

    /// Use the same civil-time and daylight-saving rules as SQLite.
    pub async fn put_iana_daily_schedule(
        &self,
        who: &Principal,
        id: String,
        input: String,
        calendar: DailyRecurrence,
        missed: MissedRuns,
        expected: Option<u64>,
    ) -> Result<Schedule> {
        let spec = daily_spec(id, input, &calendar, missed)
            .map_err(|_| PostgresError::Input("invalid daily schedule"))?;
        self.put_spec(who, spec, Some(calendar), expected).await
    }

    async fn put_spec(
        &self,
        who: &Principal,
        spec: ScheduleSpec,
        calendar: Option<DailyRecurrence>,
        expected: Option<u64>,
    ) -> Result<Schedule> {
        if !valid(&who.tenant_id) || !valid(&who.subject) {
            return Err(PostgresError::Input("invalid schedule owner"));
        }
        spec.validate()
            .map_err(|_| PostgresError::Input("invalid schedule"))?;
        validate_input(&spec)?;
        let mut tx = self.store.pool.begin().await?;
        // Serialize creation even when the schedule row does not exist yet.
        // Never hold the capacity lock while acquiring a schedule lock.
        if expected.is_none() {
            self.lock_capacity(&mut tx).await?;
        }
        let old = self
            .load_schedule(&mut tx, who, &spec.id, expected.is_some())
            .await?;
        if old.as_ref().map(|s| s.revision) != expected {
            return Err(PostgresError::Conflict("schedule revision conflict"));
        }
        let value = Schedule {
            next_at_ms: spec.cursor_after_edit(calendar.as_ref(), old.as_ref()),
            spec,
            calendar,
            revision: match expected {
                None => 0,
                Some(n) => next_revision(n)?,
            },
            paused: old.as_ref().is_some_and(|s| s.paused),
            last_run_id: old.and_then(|s| s.last_run_id),
            definition_version: Some(self.definition.clone()),
        };
        self.save_schedule(&mut tx, who, &value).await?;
        tx.commit().await?;
        Ok(value)
    }

    /// Pause future admissions without affecting already admitted runs.
    pub async fn set_schedule_paused(
        &self,
        who: &Principal,
        id: &str,
        expected: u64,
        paused: bool,
    ) -> Result<Schedule> {
        let mut tx = self.store.pool.begin().await?;
        let mut value = self
            .load_schedule(&mut tx, who, id, true)
            .await?
            .ok_or(PostgresError::NotFound)?;
        if value.revision != expected {
            return Err(PostgresError::Conflict("schedule revision conflict"));
        }
        if !paused {
            validate_input(&value.spec)?;
        }
        value.revision = next_revision(expected)?;
        value.paused = paused;
        self.save_schedule(&mut tx, who, &value).await?;
        tx.commit().await?;
        Ok(value)
    }

    pub(super) async fn admit_due_schedules(&self) -> Result<()> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let at = db_now(&mut tx).await?;
        let rows = sqlx::query(
            "SELECT tenant,actor,body FROM lc_managed_schedules
            WHERE namespace=$1 AND family=$2 AND definition=$3 AND due_ms<=$4
            ORDER BY due_ms,tenant,actor,id LIMIT 16 FOR UPDATE SKIP LOCKED",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&self.definition)
        .bind(at)
        .fetch_all(&mut *tx)
        .await?;
        if rows.is_empty() {
            tx.commit().await?;
            return Ok(());
        }
        let mut free =
            i64::from(self.lock_capacity(&mut tx).await?) - self.pending_count(&mut tx).await?;
        for row in rows {
            let who = Principal::new(
                row.try_get::<String, _>("tenant")?,
                row.try_get::<String, _>("actor")?,
            );
            let mut value: Schedule = serde_json::from_str(row.try_get("body")?)?;
            // Legacy schedules may contain a JSON-escaped NUL. PostgreSQL TEXT
            // rejects it in the run input, rolling back every admission in this
            // transaction. Preserve the due time so the owner can edit and resume.
            if pause_invalid_schedule(&mut value)? {
                self.save_schedule(&mut tx, &who, &value).await?;
                continue;
            }
            let due = value
                .next_at_ms
                .ok_or(PostgresError::Input("missing schedule time"))?;
            let (fire, next) =
                schedule_occurrences(&value.spec, value.calendar.as_ref(), due, at as u64)
                    .map_err(|_| PostgresError::Input("invalid stored schedule"))?;
            if let Some(fire) = fire {
                let existing:Option<String>=sqlx::query_scalar("SELECT run_id FROM lc_managed_schedule_runs
                    WHERE namespace=$1 AND family=$2 AND tenant=$3 AND actor=$4 AND schedule=$5 AND occurrence=$6")
                    .bind(&store.namespace).bind(&store.family).bind(&who.tenant_id).bind(&who.subject)
                    .bind(&value.spec.id).bind(number(fire)?).fetch_optional(&mut *tx).await?;
                if let Some(id) = existing {
                    value.last_run_id = Some(id);
                } else {
                    if free <= 0 {
                        continue;
                    }
                    let id = format!("scheduled-{}", new_worker_id()?);
                    self.insert_admitted(&mut tx, &who, &id, &value.spec.input, at)
                        .await?;
                    sqlx::query("INSERT INTO lc_managed_schedule_runs(namespace,family,tenant,actor,schedule,occurrence,run_id)
                        VALUES($1,$2,$3,$4,$5,$6,$7)")
                        .bind(&store.namespace).bind(&store.family).bind(&who.tenant_id).bind(&who.subject)
                        .bind(&value.spec.id).bind(number(fire)?).bind(&id).execute(&mut *tx).await?;
                    free -= 1;
                    value.last_run_id = Some(id);
                }
            }
            value.next_at_ms = next;
            self.save_schedule(&mut tx, &who, &value).await?;
        }
        tx.commit().await?;
        Ok(())
    }
}

fn validate_input(spec: &ScheduleSpec) -> Result<()> {
    if spec.input.contains('\0') {
        return Err(PostgresError::Input("schedule input contains a null byte"));
    }
    Ok(())
}

fn pause_invalid_schedule(value: &mut Schedule) -> Result<bool> {
    if validate_input(&value.spec).is_ok() {
        return Ok(false);
    }
    value.revision = next_revision(value.revision)?;
    value.paused = true;
    Ok(true)
}

fn next_revision(n: u64) -> Result<u64> {
    n.checked_add(1)
        .ok_or(PostgresError::Conflict("schedule revision overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_invalid_postgres_input_pauses_without_consuming_due_time() {
        let mut value = Schedule {
            spec: ScheduleSpec {
                id: "line".into(),
                input: "a\0b".into(),
                first_at_ms: 10,
                period_ms: None,
                missed: MissedRuns::Latest,
            },
            calendar: None,
            next_at_ms: Some(10),
            revision: 3,
            paused: false,
            last_run_id: None,
            definition_version: Some("v1".into()),
        };
        assert!(validate_input(&value.spec).is_err());
        assert!(pause_invalid_schedule(&mut value).unwrap());
        assert!(value.paused);
        assert_eq!(value.revision, 4);
        assert_eq!(value.next_at_ms, Some(10));
        value.spec.input = "a\\0b".into();
        assert!(validate_input(&value.spec).is_ok());
        assert!(!pause_invalid_schedule(&mut value).unwrap());
        assert_eq!(value.revision, 4);
    }
}
