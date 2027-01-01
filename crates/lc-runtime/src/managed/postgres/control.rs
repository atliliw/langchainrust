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
        sqlx::raw_sql(include_str!("schedules.sql"))
            .execute(&mut *tx)
            .await?;
        sqlx::raw_sql(include_str!("projection.sql"))
            .execute(&mut *tx)
            .await?;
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
        let capacity = self.lock_capacity(&mut tx).await?;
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
        let queued = self.pending_count(&mut tx).await?;
        if queued >= i64::from(capacity) {
            return Err(PostgresError::Conflict("managed queue is at capacity"));
        }
        let at = db_now(&mut tx).await?;
        self.insert_admitted(&mut tx, who, id, input, at).await?;
        tx.commit().await?;
        Ok(())
    }

    pub(super) async fn lock_capacity(&self, tx: &mut Tx<'_>) -> Result<i32> {
        let capacity: i32 = sqlx::query_scalar(
            "SELECT capacity FROM lc_managed_namespaces
            WHERE namespace=$1 AND family=$2 FOR UPDATE",
        )
        .bind(&self.store.namespace)
        .bind(&self.store.family)
        .fetch_one(&mut **tx)
        .await?;
        Ok(capacity)
    }

    pub(super) async fn pending_count(&self, tx: &mut Tx<'_>) -> Result<i64> {
        let queued: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND phase IN ('queued','waiting','leased')",
        )
        .bind(&self.store.namespace)
        .bind(&self.store.family)
        .fetch_one(&mut **tx)
        .await?;
        Ok(queued)
    }

    pub(super) async fn insert_admitted(
        &self,
        tx: &mut Tx<'_>,
        who: &Principal,
        id: &str,
        input: &str,
        at: i64,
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
            alternate_keys: state
                .wait
                .as_ref()
                .filter(|_| state.waiting)
                .map(|w| w.alternate_keys.clone())
                .unwrap_or_default(),
            awaiting_answer: run.phase == Phase::Waiting
                && state.waiting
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

    /// Read the same redacted recovery and control data as SQLite.
    ///
    /// The run lock protects the owner check, outstanding keys and the last
    /// 64 receipts as a single snapshot. Only use opaque, non-secret keys.
    /// Verify an unknown outcome independently before calling confirm_operation.
    pub async fn managed_view(&self, who: &Principal, id: &str) -> Result<super::super::View> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let run = store.lock(&mut tx, id).await?;
        owner(&run, who)?;
        let unresolved = store.unresolved(&mut tx, id).await?;
        let rows = sqlx::query_scalar::<_, String>(
            "SELECT receipt FROM lc_managed_commands
             WHERE namespace=$1 AND family=$2 AND run_id=$3
             ORDER BY ((receipt::jsonb ->> 'version')::bigint) DESC LIMIT 64",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .fetch_all(&mut *tx)
        .await?;
        let receipts = rows
            .iter()
            .map(|row| serde_json::from_str(row))
            .collect::<serde_json::Result<Vec<Receipt>>>()?;
        let remote_cancel = sqlx::query_scalar(
            "SELECT state FROM lc_managed_cancels WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;
        let at = db_now(&mut tx).await? as u64;
        let status = match run.phase {
            Phase::Queued => "queued",
            Phase::Leased => "leased",
            Phase::Waiting => "paused",
            Phase::Succeeded | Phase::Failed => "completed",
            Phase::Cancelled => "cancelled",
        };
        tx.commit().await?;
        Ok(super::super::control_view(
            run.state,
            status.into(),
            receipts,
            unresolved,
            remote_cancel,
            at,
        ))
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
        // The task's policy can consult another service, including this very
        // run. Release the connection before validation, then repeat the
        // authorization, replay and revision checks under the commit lock.
        let mut validated = false;
        let (mut tx, mut run, command, hash) = loop {
            let mut tx = store.pool.begin().await?;
            let run = store.lock(&mut tx, id).await?;
            owner(&run, who)?;
            if run.definition != self.definition {
                return Err(PostgresError::Conflict(
                    "command requires this run's definition version",
                ));
            }
            if supplied.is_none() && run.phase == Phase::Cancelled {
                // Repeating the convenience endpoint must return the actual
                // committed ID and in-flight flag, even when the first caller
                // used the explicit command API.
                let saved: String = sqlx::query_scalar(
                    "SELECT receipt FROM lc_managed_commands
                     WHERE namespace=$1 AND family=$2 AND run_id=$3
                     AND (receipt::jsonb ->> 'version')::bigint=$4",
                )
                .bind(&store.namespace)
                .bind(&store.family)
                .bind(id)
                .bind(number(run.state.version)?)
                .fetch_optional(&mut *tx)
                .await?
                .ok_or(PostgresError::Conflict("cancellation receipt missing"))?;
                let receipt: Receipt = serde_json::from_str(&saved)?;
                tx.commit().await?;
                return Ok(receipt.at_boundary(run.state.applied, true));
            }
            let command = supplied.clone().unwrap_or_else(|| Command {
                id: format!("internal-pg-cancel-{}", run.state.version),
                expected: run.state.version,
                action: Action::Cancel,
            });
            let encoded = command.validated_body().map_err(PostgresError::Input)?;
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
                let receipt: Receipt = serde_json::from_str(&saved)?;
                tx.commit().await?;
                return Ok(receipt.at_boundary(run.state.applied, run.phase == Phase::Cancelled));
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
            if validated {
                break (tx, run, command, hash);
            }
            tx.commit().await?;
            super::super::validate_control(self.task.clone(), command.action)
                .await
                .map_err(PostgresError::Task)?;
            validated = true;
        };
        let at = db_now(&mut tx).await?;
        let in_flight =
            run.phase == Phase::Leased || !store.unresolved(&mut tx, id).await?.is_empty();
        let revising = matches!(command.action, Action::Revise { .. });
        let kind = action(&mut run, command.action, at)?;
        if kind == "answer" {
            run.state.answer_id = Some(command.id.clone());
        }
        if revising {
            // Only queued edits and answers are superseded. Pauses and resumes
            // take effect at admission. Older receipts lack the action field,
            // so consult their original control event by revision.
            sqlx::query(
                "UPDATE lc_managed_commands AS c
                 SET receipt=(c.receipt::jsonb || '{\"status\":\"superseded\"}'::jsonb)::text
                 WHERE namespace=$1 AND family=$2 AND run_id=$3
                 AND (c.receipt::jsonb ->> 'version')::bigint > $4
                 AND c.receipt::jsonb ->> 'status' = 'accepted'
                 AND COALESCE(c.receipt::jsonb ->> 'action',(
                     SELECT e.data::json #>> '{event,payload,action}' FROM lc_managed_events e
                     WHERE e.namespace=c.namespace AND e.family=c.family AND e.run_id=c.run_id
                     AND e.data::json #>> '{event,name}'='managed_control'
                     AND e.data::json #>> '{event,payload,version}'=c.receipt::jsonb ->> 'version'
                     LIMIT 1
                 )) IN ('append','revise','answer')",
            )
            .bind(&store.namespace)
            .bind(&store.family)
            .bind(id)
            .bind(number(run.state.applied)?)
            .execute(&mut *tx)
            .await?;
            // A hint may arrive before the old goal's first claim. Fence its
            // generation while holding the same run lock used by notify_hint.
            let early: Option<i64> = sqlx::query_scalar(
                "SELECT max(generation) FROM lc_managed_hints
                 WHERE namespace=$1 AND family=$2 AND run_id=$3",
            )
            .bind(&store.namespace)
            .bind(&store.family)
            .bind(id)
            .fetch_one(&mut *tx)
            .await?;
            if let Some(generation) = early {
                run.state.dispatched = run.state.dispatched.max(
                    u64::try_from(generation)
                        .map_err(|_| PostgresError::Conflict("invalid hint generation"))?,
                );
            }
        }
        let version = run
            .state
            .version
            .checked_add(1)
            .ok_or(PostgresError::Conflict("control revision exhausted"))?;
        run.state.version = version;
        // Reserve space for lease and recovery markers before accepting any
        // user-controlled state. Continue and cancel must remain available.
        if matches!(kind, "append" | "revise" | "answer" | "pause")
            && serde_json::to_vec(&run.state)?.len()
                > super::super::STATE_BYTES - super::super::TRANSITION_BYTES
        {
            return Err(PostgresError::Input(
                "managed state exceeds the reserved byte limit",
            ));
        }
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
            status: if matches!(kind, "pause" | "continue" | "cancel") {
                "applied"
            } else {
                "accepted"
            }
            .into(),
        };
        let mut persisted = serde_json::to_value(&receipt)?;
        persisted["action"] = json!(kind);
        sqlx::query(
            "INSERT INTO lc_managed_commands(namespace,family,run_id,id,hash,receipt)
            VALUES ($1,$2,$3,$4,$5,$6)",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(id)
        .bind(&receipt.id)
        .bind(hash)
        .bind(serde_json::to_string(&persisted)?)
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
            state.instructions.push(text);
            Ok("append")
        }
        Action::Revise { text } => {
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
                run.phase = if state.held {
                    Phase::Waiting
                } else {
                    Phase::Queued
                };
            }
            // The previous timer can already have been claimed by a worker.
            // Its deadline must never expire the replacement goal.
            if !state.waiting {
                state.expired = false;
                if let Some(wait) = state.wait.as_mut() {
                    wait.deadline = None;
                }
            }
            state.answer = None;
            state.answer_key = None;
            state.answer_id = None;
            Ok("revise")
        }
        Action::Answer {
            generation,
            key,
            value,
        } => {
            if !state.accepts_answer(generation, &key, at as u64) {
                return Err(PostgresError::Conflict("question is no longer available"));
            }
            state.answer = Some(value);
            state.answer_key = Some(key);
            Ok("answer")
        }
        Action::Pause => {
            if state.held {
                return Err(PostgresError::Conflict("run already on manual hold"));
            }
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
            state.waiting = false;
            state.held = false;
            Ok("cancel")
        }
    }
}
