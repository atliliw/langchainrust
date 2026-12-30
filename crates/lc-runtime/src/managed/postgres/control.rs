use super::*;

impl PostgresService {
    /// Initialize an isolated namespace and register a worker definition.
    ///
    /// The host passes a configured pool and chooses a stable family and
    /// version identifier. Existing definitions reject a changed contract.
    pub async fn open<T: ManagedTask>(
        pool: PgPool,
        namespace: &str,
        family: &str,
        definition: &str,
        capacity: usize,
        task: T,
    ) -> Result<Self> {
        if ![namespace, family, definition].into_iter().all(valid) || capacity == 0 {
            return Err(PostgresError::Input(
                "invalid PostgreSQL managed configuration",
            ));
        }
        let capacity =
            i32::try_from(capacity).map_err(|_| PostgresError::Input("invalid capacity"))?;
        let dispatch_identity = task.dispatch_identity().map_err(PostgresError::Task)?;
        if dispatch_identity
            .as_ref()
            .is_some_and(|digest| digest.len() > 4096)
        {
            return Err(PostgresError::Input(
                "managed dispatch identity exceeds the byte limit",
            ));
        }
        let contract = dispatch_identity.map_or_else(
            || std::any::type_name::<T>().to_owned(),
            |digest| {
                format!(
                    "{}#v1:{:x}",
                    std::any::type_name::<T>(),
                    Sha256::digest(digest)
                )
            },
        );
        let mut tx = pool.begin().await?;
        // Serialize idempotent DDL across concurrent first opens.
        sqlx::query("SELECT pg_advisory_xact_lock(380071, 1)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("CREATE TABLE IF NOT EXISTS lc_managed_schema (version INTEGER PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        let installed: Option<i32> =
            sqlx::query_scalar("SELECT MAX(version) FROM lc_managed_schema")
                .fetch_one(&mut *tx)
                .await?;
        match installed {
            Some(2) => {}
            None | Some(1) => {
                if installed.is_none() {
                    sqlx::raw_sql(include_str!("schema.sql"))
                        .execute(&mut *tx)
                        .await?;
                }
                sqlx::raw_sql(include_str!("wait_timeline.sql"))
                    .execute(&mut *tx)
                    .await?;
                sqlx::query("DELETE FROM lc_managed_schema")
                    .execute(&mut *tx)
                    .await?;
                sqlx::query("INSERT INTO lc_managed_schema(version) VALUES (2)")
                    .execute(&mut *tx)
                    .await?;
            }
            Some(_) => {
                return Err(PostgresError::Conflict(
                    "unsupported PostgreSQL managed schema",
                ))
            }
        }
        let schedules_installed: bool = sqlx::query_scalar(
            "SELECT to_regclass('lc_managed_schedules') IS NOT NULL",
        ).fetch_one(&mut *tx).await?;
        if !schedules_installed {
            sqlx::raw_sql(include_str!("schedules.sql")).execute(&mut *tx).await?;
        }
        sqlx::query(
            "INSERT INTO lc_managed_namespaces(namespace,family,capacity) VALUES ($1,$2,$3)
            ON CONFLICT DO NOTHING",
        )
        .bind(namespace)
        .bind(family)
        .bind(capacity)
        .execute(&mut *tx)
        .await?;
        let stored: i32 = sqlx::query_scalar(
            "SELECT capacity FROM lc_managed_namespaces
            WHERE namespace=$1 AND family=$2 FOR UPDATE",
        )
        .bind(namespace)
        .bind(family)
        .fetch_one(&mut *tx)
        .await?;
        if stored != capacity {
            return Err(PostgresError::Conflict(
                "managed workers disagree on capacity",
            ));
        }
        sqlx::query(
            "INSERT INTO lc_managed_definitions(namespace,family,version,contract)
             VALUES ($1,$2,$3,$4) ON CONFLICT DO NOTHING",
        )
        .bind(namespace)
        .bind(family)
        .bind(definition)
        .bind(&contract)
        .execute(&mut *tx)
        .await?;
        let stored: String = sqlx::query_scalar(
            "SELECT contract FROM lc_managed_definitions
            WHERE namespace=$1 AND family=$2 AND version=$3",
        )
        .bind(namespace)
        .bind(family)
        .bind(definition)
        .fetch_one(&mut *tx)
        .await?;
        if stored != contract {
            return Err(PostgresError::Conflict(
                "definition requires the original dispatch contract",
            ));
        }
        tx.commit().await?;
        Ok(Self {
            store: PgStore {
                pool,
                namespace: namespace.into(),
                family: family.into(),
            },
            task: Arc::new(task),
            definition: definition.into(),
            worker: new_worker_id()?,
            lease: Duration::from_secs(30),
            policy: Arc::new(DurablePolicy::default()),
        })
    }

    /// Configure the worker's claim duration. A worker renews its own lease
    /// while task code runs, but never renews a replaced fence.
    pub fn with_lease(mut self, lease: Duration) -> Result<Self> {
        if lease < Duration::from_millis(100) || lease > Duration::from_secs(3600) {
            return Err(PostgresError::Input("invalid PostgreSQL managed lease"));
        }
        self.lease = lease;
        Ok(self)
    }

    /// Set the policy used to redact journal payloads and completion evidence.
    pub fn with_policy(mut self, policy: DurablePolicy) -> Self {
        self.policy = Arc::new(policy);
        self
    }

    /// Admit a run, its ownership and the first journal record atomically.
    ///
    /// The caller supplies a stable identifier to retry an uncertain admission.
    pub async fn submit(&self, who: &Principal, id: &str, input: &str) -> Result<()> {
        if id.len() > RUN_ID_BYTES
            || !lc_agents::durable::is_valid_run_id(id)
            || !valid(&who.tenant_id)
            || !valid(&who.subject)
            || input.trim().is_empty()
            || input.len() > super::COMMAND_BYTES
        {
            return Err(PostgresError::Input("invalid managed run admission"));
        }
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let capacity: i32 = sqlx::query_scalar(
            "SELECT capacity FROM lc_managed_namespaces
            WHERE namespace=$1 AND family=$2 FOR UPDATE",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .fetch_one(&mut *tx)
        .await?;
        match store.lock(&mut tx, id).await {
            Ok(existing) => {
                owner(&existing, who)?;
                if existing.input != input || existing.definition != self.definition {
                    return Err(PostgresError::Conflict(
                        "run identity already has different admission data",
                    ));
                }
                tx.commit().await?;
                return Ok(());
            }
            Err(PostgresError::NotFound) => {}
            Err(err) => return Err(err),
        }
        let queued: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND phase IN ('queued','waiting','leased')",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .fetch_one(&mut *tx)
        .await?;
        if queued >= i64::from(capacity) {
            return Err(PostgresError::Conflict("managed queue is at capacity"));
        }
        let at = db_now(&mut tx).await?;
        self.insert_admitted(&mut tx, who, id, input, at).await?;
        tx.commit().await?;
        Ok(())
    }

    pub(super) async fn insert_admitted(
        &self, tx: &mut Tx<'_>, who: &Principal, id: &str, input: &str, at: i64,
    ) -> Result<()> {
        let store = &self.store;
        let mut run = Run {
            id: id.into(),
            tenant: who.tenant_id.clone(),
            actor: who.subject.clone(),
            definition: self.definition.clone(),
            input: input.into(),
            phase: Phase::Queued,
            state: State::default(),
            fence: 0,
            next_seq: 0,
            lease: None,
            outcome: None,
        };
        sqlx::query(
            "INSERT INTO lc_managed_runs
            (namespace,family,run_id,definition,tenant,actor,input,phase,enqueued_at,state,created_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,'queued',$8,$9,$8)",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&run.id)
        .bind(&run.definition)
        .bind(&run.tenant)
        .bind(&run.actor)
        .bind(&run.input)
        .bind(at)
        .bind(serde_json::to_string(&run.state)?)
        .execute(&mut **tx)
        .await?;
        store
            .event(
                tx,
                &mut run,
                at,
                diagnostic("managed_admitted", json!({})),
                false,
            )
            .await?;
        store.save(tx, &run, at).await?;
        Ok(())
    }

    /// Return the control state without exposing task input or checkpoint data.
    pub async fn view(&self, who: &Principal, id: &str) -> Result<RunView> {
        let mut tx = self.store.pool.begin().await?;
        let run = self.store.lock(&mut tx, id).await?;
        owner(&run, who)?;
        let now = db_now(&mut tx).await? as u64;
        let unresolved = self.store.unresolved(&mut tx, id).await?;
        let state = &run.state;
        let view = RunView {
            run_id: run.id,
            definition_version: run.definition,
            phase: run.phase,
            revision: state.version,
            applied_revision: state.applied,
            generation: state.generation,
            wait_key: state
                .wait
                .as_ref()
                .filter(|_| state.waiting)
                .map(|w| w.key.clone()),
            awaiting_answer: state.waiting
                && !wait_deadline(state, now)
                && state.answer.is_none()
                && state
                    .wait
                    .as_ref()
                    .is_some_and(|w| w.source.is_none() && w.due.is_none()),
            verifying: state.verifying
                || (!matches!(run.phase, Phase::Queued | Phase::Leased) && !unresolved.is_empty()),
            outcome: run.outcome,
        };
        tx.commit().await?;
        Ok(view)
    }

    /// Read a bounded journal page after the supplied sequence number.
    pub async fn events(
        &self,
        who: &Principal,
        id: &str,
        after: Option<u64>,
        limit: usize,
    ) -> Result<Vec<RunEvent>> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        owner(&store.lock(&mut tx, id).await?, who)?;
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT data FROM lc_managed_events
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND seq>$4 ORDER BY seq LIMIT $5",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .bind(after.map(number).transpose()?.unwrap_or(-1))
        .bind(limit.clamp(1, 500) as i64)
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;
        rows.into_iter()
            .map(|s| serde_json::from_str(&s).map_err(Into::into))
            .collect()
    }

    /// Read the committed timeline for a completed wait generation.
    pub async fn wait_timeline(
        &self,
        who: &Principal,
        id: &str,
        generation: u64,
    ) -> Result<Option<super::super::WaitTimeline>> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        owner(&store.lock(&mut tx, id).await?, who)?;
        let data: Option<String> = sqlx::query_scalar(
            "SELECT data FROM lc_managed_timelines
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND generation=$4",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .bind(number(generation)?)
        .fetch_optional(&mut *tx)
        .await?;
        tx.commit().await?;
        data.as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(Into::into)
    }

    /// Load evidence committed with the final answer or business failure.
    pub async fn completion_report(
        &self,
        who: &Principal,
        id: &str,
    ) -> Result<Option<EvidenceReport>> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        owner(&store.lock(&mut tx, id).await?, who)?;
        let data: Option<String> = sqlx::query_scalar(
            "SELECT report FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        data.as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(Into::into)
    }

    /// Atomically apply one authorized control using an expected revision.
    /// The same command ID and payload can be retried after connection loss.
    pub async fn command(&self, who: &Principal, id: &str, command: Command) -> Result<Receipt> {
        if command.id.starts_with("internal-") {
            return Err(PostgresError::Input("reserved command identity"));
        }
        self.apply_command(who, id, Some(command)).await
    }

    /// Cancel the latest revision under the same database lock as admission.
    /// This prevents concurrent edits from racing a transport's read/modify/write.
    pub async fn cancel_current(&self, who: &Principal, id: &str) -> Result<Receipt> {
        self.apply_command(who, id, None).await
    }

    async fn apply_command(
        &self,
        who: &Principal,
        id: &str,
        supplied: Option<Command>,
    ) -> Result<Receipt> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let mut run = store.lock(&mut tx, id).await?;
        owner(&run, who)?;
        if run.definition != self.definition {
            return Err(PostgresError::Conflict(
                "command requires this run's definition version",
            ));
        }
        if supplied.is_none() && run.phase == Phase::Cancelled {
            let version = run.state.version;
            tx.commit().await?;
            return Ok(Receipt {
                id: format!("internal-pg-cancel-{}", version.saturating_sub(1)),
                version,
                in_flight: false,
                status: "observed".into(),
            });
        }
        let command = supplied.unwrap_or_else(|| Command {
            id: format!("internal-pg-cancel-{}", run.state.version),
            expected: run.state.version,
            action: Action::Cancel,
        });
        let encoded = serde_json::to_vec(&command)?;
        if !valid(&command.id) || encoded.len() > super::COMMAND_BYTES {
            return Err(PostgresError::Input("invalid managed command"));
        }
        let hash = format!("{:x}", Sha256::digest(&encoded));
        if let Some((previous_hash, saved)) = sqlx::query_as::<_, (String, String)>(
            "SELECT hash, receipt FROM lc_managed_commands
             WHERE namespace=$1 AND family=$2 AND run_id=$3 AND id=$4",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .bind(&command.id)
        .fetch_optional(&mut *tx)
        .await?
        {
            if previous_hash != hash {
                return Err(PostgresError::Conflict(
                    "command ID was reused with different content",
                ));
            }
            let mut receipt: Receipt = serde_json::from_str(&saved)?;
            if receipt.version <= run.state.applied {
                receipt.status = "observed".into();
            }
            tx.commit().await?;
            return Ok(receipt);
        }
        if run.phase.terminal() || run.state.version != command.expected {
            return Err(PostgresError::Conflict(
                "run phase or control revision changed",
            ));
        }
        if matches!(command.action, Action::Continue)
            && (!run.state.held
                || (run.state.verifying && !store.unresolved(&mut tx, id).await?.is_empty()))
        {
            return Err(PostgresError::Conflict(
                "manual hold or operation verification must be resolved",
            ));
        }
        self.task
            .validate_action(&command.action)
            .map_err(PostgresError::Task)?;
        let at = db_now(&mut tx).await?;
        let in_flight = run.phase == Phase::Leased;
        let kind = action(&mut run, command.action, at)?;
        let version = run
            .state
            .version
            .checked_add(1)
            .ok_or(PostgresError::Conflict("control revision exhausted"))?;
        run.state.version = version;
        if run.phase == Phase::Cancelled {
            run.lease = None;
            sqlx::query(
                "INSERT INTO lc_managed_cancels(namespace,family,run_id,state,due_ms,attempt)
                VALUES ($1,$2,$3,'queued',$4,0) ON CONFLICT DO NOTHING",
            )
            .bind(&store.namespace)
            .bind(&store.family)
            .bind(id)
            .bind(at)
            .execute(&mut *tx)
            .await?;
            store
                .event(
                    &mut tx,
                    &mut run,
                    at,
                    Event::RunCancelled {
                        reason: "cancelled by owner".into(),
                    },
                    false,
                )
                .await?;
        }
        store
            .event(
                &mut tx,
                &mut run,
                at,
                diagnostic(
                    "managed_control",
                    json!({
                        "version": version, "action": kind, "in_flight": in_flight
                    }),
                ),
                false,
            )
            .await?;
        let receipt = Receipt {
            id: command.id,
            version,
            in_flight,
            status: "accepted".into(),
        };
        sqlx::query(
            "INSERT INTO lc_managed_commands(namespace,family,run_id,id,hash,receipt)
            VALUES ($1,$2,$3,$4,$5,$6)",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .bind(&receipt.id)
        .bind(hash)
        .bind(serde_json::to_string(&receipt)?)
        .execute(&mut *tx)
        .await?;
        store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(receipt)
    }

    /// Accept a trusted run-scoped event hint. It can wake a matching
    /// generation, never supply an answer or prove an external result.
    pub async fn notify_hint(&self, who: &Principal, hint: Hint) -> Result<bool> {
        if !valid(&hint.id) || !valid(&hint.source) || !valid(&hint.key) || hint.generation == 0 {
            return Err(PostgresError::Input("invalid event hint"));
        }
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let mut run = store.lock(&mut tx, &hint.run).await?;
        owner(&run, who)?;
        if run.phase.terminal() || run.definition != self.definition {
            return Ok(false);
        }
        let at = db_now(&mut tx).await?;
        let generation = number(hint.generation)?;
        let expected_early = if run.phase == Phase::Leased {
            (run.state.applied == run.state.version).then_some(run.state.dispatched)
        } else if !run.state.waiting {
            run.state.dispatched.checked_add(1)
        } else {
            None
        };
        let active = run.state.waiting && run.state.generation == hint.generation;
        if active {
            if !run.state.wait.as_ref().is_some_and(|wait| {
                wait.source.as_deref() == Some(hint.source.as_str()) && wait.key == hint.key
            }) {
                return Err(PostgresError::Conflict(
                    "hint does not match the current wait",
                ));
            }
        } else if expected_early != Some(hint.generation) {
            return Ok(false);
        }
        let prior: Option<(i64, String)> = sqlx::query_as(
            "SELECT generation,key FROM lc_managed_hints WHERE namespace=$1 AND family=$2
             AND run_id=$3 AND source=$4 AND hint=$5",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&hint.run)
        .bind(&hint.source)
        .bind(&hint.id)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some((old, key)) = prior {
            if old != generation || key != hint.key {
                return Err(PostgresError::Conflict(
                    "event identity already has a different binding",
                ));
            }
            return Ok(false);
        }
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM lc_managed_hints
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND generation=$4",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&hint.run)
        .bind(generation)
        .fetch_one(&mut *tx)
        .await?;
        if count >= 128 {
            return Err(PostgresError::Conflict("event hint capacity reached"));
        }
        sqlx::query("INSERT INTO lc_managed_hints(namespace,family,run_id,source,hint,generation,key,expires_ms)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8)")
            .bind(&store.namespace).bind(&store.family).bind(&hint.run).bind(&hint.source)
            .bind(&hint.id).bind(generation).bind(&hint.key).bind(at.saturating_add(300_000))
            .execute(&mut *tx).await?;
        if active {
            run.state.signalled = true;
            store.save(&mut tx, &run, at).await?;
        }
        tx.commit().await?;
        Ok(true)
    }
}

fn action(run: &mut Run, action: Action, at: i64) -> Result<&'static str> {
    let state = &mut run.state;
    match action {
        Action::Append { text } => {
            if text.trim().is_empty() {
                return Err(PostgresError::Input("empty instruction"));
            }
            state.instructions.push(text);
            Ok("append")
        }
        Action::Revise { text } => {
            if text.trim().is_empty() {
                return Err(PostgresError::Input("empty instruction"));
            }
            state.instructions = vec![text];
            if state.waiting
                && (state.answer.is_some()
                    || state
                        .wait
                        .as_ref()
                        .is_some_and(|w| w.source.is_some() || w.due.is_some()))
            {
                state.waiting = false;
                state.signalled = false;
                state.expired = false;
                if let Some(wait) = state.wait.as_mut() {
                    wait.deadline = None;
                }
                run.phase = if state.held {
                    Phase::Waiting
                } else {
                    Phase::Queued
                };
            }
            state.answer = None;
            state.answer_key = None;
            Ok("revise")
        }
        Action::Answer {
            generation,
            key,
            value,
        } => {
            if !state.waiting
                || state.generation != generation
                || state.answer.is_some()
                || wait_deadline(state, at as u64)
                || !state.wait.as_ref().is_some_and(|w| {
                    w.due.is_none()
                        && w.source.is_none()
                        && (w.key == key || w.alternate_keys.contains(&key))
                })
            {
                return Err(PostgresError::Conflict("question is no longer available"));
            }
            state.answer = Some(value);
            state.answer_key = Some(key);
            Ok("answer")
        }
        Action::Pause => {
            state.held = true;
            if run.phase != Phase::Leased {
                run.phase = Phase::Waiting;
            }
            Ok("pause")
        }
        Action::Continue => {
            state.held = false;
            state.verifying = false;
            if run.phase == Phase::Waiting && !state.waiting {
                run.phase = Phase::Queued;
            }
            Ok("continue")
        }
        Action::Cancel => {
            run.phase = Phase::Cancelled;
            Ok("cancel")
        }
    }
}
