use super::*;

impl PostgresService {
    /// Consume one runnable item. Waiting runs release their worker slot and
    /// can resume under another process using the same definition.
    pub async fn process_one(&self) -> Result<Option<(String, RunOutcome)>> {
        self.admit_due_schedules().await?;
        let Some((mut step, continuation)) = self.claim().await? else {
            return Ok(None);
        };
        let id = step.run_id.clone();
        let fence = step.fence;
        let revision = step.version;
        let task = Arc::clone(&self.task);
        let store = self.store.clone();
        let work = async {
            if continuation {
                step.recovered = task.recover_context(&step).await?;
            }
            step.expired = store
                .begin_step(&id, fence, revision)
                .await
                .map_err(|e| e.to_string())?;
            if step.expired {
                step.answer = None;
                step.answer_key = None;
            }
            let next = task.step(step.clone()).await?;
            match next {
                Next::Done(output) => {
                    // A verifier can itself call a model or external service.
                    // Match SQLite's revision check before starting that work.
                    // Deadline handling belongs to the task's expiry path.
                    if !store
                        .current_for_dispatch(&id, fence, revision, false)
                        .await
                        .map_err(|e| e.to_string())?
                    {
                        return Err("control changed before verification".into());
                    }
                    task.assess_candidate(&step, output).await
                }
                wait => Ok((wait, None)),
            }
        };
        // Keep polling work while renewal waits for its connection or row lock.
        // The task may itself own that resource across an await. Drop the losing
        // future (including any open transaction) before entering finish.
        let heartbeat = async {
            let mut pulse = tokio::time::interval(self.lease / 3);
            pulse.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            pulse.tick().await;
            loop {
                pulse.tick().await;
                match self.renew(&id, fence).await? {
                    Phase::Cancelled => {
                        return Ok(RunOutcome::Cancelled {
                            reason: "cancelled by owner".into(),
                        })
                    }
                    Phase::Leased => {}
                    _ => return Err(PostgresError::LostLease),
                }
            }
        };
        let outcome = tokio::select! {
            result = work => self.finish(&id, fence, revision, result).await?,
            stopped = heartbeat => stopped?,
        };
        Ok(Some((id.clone(), outcome)))
    }

    async fn claim(&self) -> Result<Option<(Step, bool)>> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let at = db_now(&mut tx).await?;
        let row = sqlx::query(
            "SELECT * FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND definition=$3
            AND (phase='queued' OR (phase='waiting' AND wake_ms<=$4)
                OR (phase='leased' AND lease_until<=$4))
            ORDER BY enqueued_at,run_id LIMIT 1 FOR UPDATE SKIP LOCKED",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&self.definition)
        .bind(at)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let mut run = decode(&row)?;
        let at = db_now(&mut tx).await?;
        if run.state.held {
            // A pause received while an earlier worker was leased stays
            // authoritative when that worker does not commit.
            run.phase = Phase::Waiting;
            run.lease = None;
            store.save(&mut tx, &run, at).await?;
            tx.commit().await?;
            return Ok(None);
        }

        run.fence = run
            .fence
            .checked_add(1)
            .ok_or(PostgresError::Conflict("lease fence exhausted"))?;
        run.state.dispatched = run
            .state
            .dispatched
            .checked_add(1)
            .ok_or(PostgresError::Conflict("wait generation exhausted"))?;
        let continuation = run.state.wait.is_some();
        run.state.waiting = false;
        run.state.signalled = false;
        run.state.expired = wait_deadline(&run.state, at as u64);
        if run.state.expired {
            store.expire_answer(&mut tx, &mut run).await?;
        }
        let started: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM lc_managed_events
             WHERE namespace=$1 AND family=$2 AND run_id=$3 AND NOT scheduling AND seq>0
               AND data::jsonb #>> '{event,kind}'='run_started')",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&run.id)
        .fetch_one(&mut *tx)
        .await?;
        if !started {
            let event = self.policy.sanitize(Event::RunStarted {
                input: run.input.clone(),
                agent: None,
                fork_of: None,
            });
            store.event(&mut tx, &mut run, at, event, false).await?;
        }
        if run.phase == Phase::Waiting {
            store
                .event(
                    &mut tx,
                    &mut run,
                    at,
                    Event::RunResumed {
                        reason: "managed wait ready".into(),
                    },
                    true,
                )
                .await?;
        }
        let expires = at.saturating_add(self.lease.as_millis() as i64);
        run.phase = Phase::Leased;
        run.lease = Some(Lease {
            worker: self.worker.clone(),
            until: expires,
        });
        let event = Event::RunClaimed {
            worker: self.worker.clone(),
            fence: run.fence as u64,
            expires_at_ms: expires as u64,
        };
        store.event(&mut tx, &mut run, at, event, true).await?;
        let floor: Option<i64> = sqlx::query_scalar(
            "SELECT MAX(seq) FROM lc_managed_events
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND NOT scheduling",
        )
        .bind(&store.namespace)
        .bind(&store.family)
        .bind(&run.id)
        .fetch_one(&mut *tx)
        .await?;
        store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(Some((
            Step {
                binding: super::super::StepBinding {
                    run: run.id.clone(),
                    tenant: Some(run.tenant.clone()),
                    revision: run.state.version,
                    generation: run.state.dispatched,
                    journal_seq: (run.next_seq - 1) as u64,
                },
                recovered: None,
                journal_seq: (run.next_seq - 1) as u64,
                recovery_floor: floor.unwrap_or(0) as u64,
                run_id: run.id,
                tenant: Some(run.tenant),
                input: run.input,
                version: run.state.version,
                generation: run.state.dispatched,
                instructions: run.state.instructions,
                checkpoint: run.state.wait.map_or(Value::Null, |wait| wait.checkpoint),
                answer: run.state.answer,
                answer_key: run.state.answer_key,
                expired: run.state.expired,
                fence: run.fence as u64,
                store: super::StepStore::Postgres(store.clone()),
            },
            continuation,
        )))
    }

    async fn renew(&self, id: &str, fence: u64) -> Result<Phase> {
        let mut tx = self.store.pool.begin().await?;
        let mut run = self.store.lock(&mut tx, id).await?;
        if run.phase == Phase::Cancelled {
            return Ok(Phase::Cancelled);
        }
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, Some(&self.worker), at) {
            return Err(PostgresError::LostLease);
        }
        run.lease = Some(Lease {
            worker: self.worker.clone(),
            until: at.saturating_add(self.lease.as_millis() as i64),
        });
        self.store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(Phase::Leased)
    }

    async fn finish(
        &self,
        id: &str,
        fence: u64,
        revision: u64,
        result: std::result::Result<(Next, Option<EvidenceWindow>), String>,
    ) -> Result<RunOutcome> {
        let store = &self.store;
        let mut tx = store.pool.begin().await?;
        let mut run = store.lock(&mut tx, id).await?;
        if run.phase == Phase::Cancelled {
            return Ok(RunOutcome::Cancelled {
                reason: "cancelled by owner".into(),
            });
        }
        let at = db_now(&mut tx).await?;
        if !lease_matches(&run, fence, Some(&self.worker), at) {
            return Err(PostgresError::LostLease);
        }
        run.lease = None;
        if run.state.version != revision || run.state.held {
            let reason = "control revision changed".to_string();
            if !run.state.held
                && run
                    .state
                    .wait
                    .as_ref()
                    .is_some_and(|wait| wait.source.is_none() && wait.due.is_none())
                && run.state.answer.is_none()
                && !run.state.expired
            {
                // A revision removed the answer while the old call was in
                // flight. Restore the existing question for the new revision.
                run.state.waiting = true;
            }
            run.phase = if run.state.held || run.state.waiting {
                Phase::Waiting
            } else {
                Phase::Queued
            };
            store
                .event(
                    &mut tx,
                    &mut run,
                    at,
                    Event::RunPaused {
                        reason: reason.clone(),
                    },
                    false,
                )
                .await?;
            store.save(&mut tx, &run, at).await?;
            tx.commit().await?;
            return Ok(RunOutcome::Paused { reason });
        }
        let prepared = result.and_then(|(next, evidence)| {
            prepare_next(id, &run.state, next).map(|next| (next, evidence))
        });
        let outcome = if !matches!(&prepared, Ok((PreparedNext::Wait(_), _)))
            && !store.unresolved(&mut tx, id).await?.is_empty()
        {
            run.state.verifying = true;
            run.state.held = true;
            run.phase = Phase::Waiting;
            let reason = "external operation requires verification".to_string();
            store
                .event(
                    &mut tx,
                    &mut run,
                    at,
                    Event::RunPaused {
                        reason: reason.clone(),
                    },
                    false,
                )
                .await?;
            RunOutcome::Paused { reason }
        } else {
            if prepared.is_err() {
                super::super::milestone(&mut run.state, WaitEvent::Failed);
            }
            super::super::milestone(&mut run.state, WaitEvent::Advance);
            store.archive_timeline(&mut tx, &mut run).await?;
            match prepared {
                Ok((PreparedNext::Wait(state), _)) => {
                    run.state = *state;
                    if let Some(wait) = run.state.wait.as_ref().filter(|wait| wait.source.is_some())
                    {
                        run.state.signalled = sqlx::query_scalar("SELECT EXISTS(
                            SELECT 1 FROM lc_managed_hints WHERE namespace=$1 AND family=$2 AND run_id=$3
                            AND generation=$4 AND source=$5 AND key=$6 AND expires_ms>$7)")
                            .bind(&store.namespace).bind(&store.family).bind(id).bind(number(run.state.generation)?)
                            .bind(&wait.source).bind(&wait.key).bind(at).fetch_one(&mut *tx).await?;
                    }
                    sqlx::query(
                        "DELETE FROM lc_managed_hints
                        WHERE namespace=$1 AND family=$2 AND run_id=$3 AND generation<$4",
                    )
                    .bind(&store.namespace)
                    .bind(&store.family)
                    .bind(id)
                    .bind(number(run.state.generation)?)
                    .execute(&mut *tx)
                    .await?;
                    run.phase = Phase::Waiting;
                    let reason = "managed wait registered".to_string();
                    store
                        .event(
                            &mut tx,
                            &mut run,
                            at,
                            Event::RunPaused {
                                reason: reason.clone(),
                            },
                            false,
                        )
                        .await?;
                    RunOutcome::Paused { reason }
                }
                Ok((PreparedNext::Done(output), evidence)) => {
                    let verification_error = self
                        .persist_evidence(&mut tx, id, revision, evidence, at)
                        .await?;
                    if let Some(error) = verification_error {
                        self.fail(&mut tx, &mut run, at, error).await?
                    } else {
                        let kind = self.policy.sanitize(Event::RunFinished {
                            output,
                            tool_calls: 0,
                            tokens: None,
                        });
                        let Event::RunFinished { output, .. } = &kind else {
                            return Err(PostgresError::Conflict("invalid journal completion kind"));
                        };
                        run.outcome = Some(output.clone());
                        let answer = output.clone();
                        run.phase = Phase::Succeeded;
                        self.stage_projection(&mut tx, &run, at).await?;
                        store.event(&mut tx, &mut run, at, kind, false).await?;
                        RunOutcome::Succeeded { output: answer }
                    }
                }
                Err(error) => self.fail(&mut tx, &mut run, at, error).await?,
            }
        };
        if run.phase.terminal() {
            run.state.waiting = false;
        }
        store.save(&mut tx, &run, at).await?;
        tx.commit().await?;
        Ok(outcome)
    }

    async fn persist_evidence(
        &self,
        tx: &mut Tx<'_>,
        id: &str,
        revision: u64,
        window: Option<EvidenceWindow>,
        at: i64,
    ) -> Result<Option<String>> {
        let Some(window) = window else {
            return Ok(None);
        };
        let assessment = match window.completion_assessment(id, revision, at as u64) {
            Ok(value) => value,
            Err(err) => return Ok(Some(err)),
        };
        let report = RunService::sanitize_evidence_report(&self.policy, assessment.report);
        let passed = report.conclusion == EvidenceConclusion::Verified;
        sqlx::query(
            "UPDATE lc_managed_runs SET report=$4 WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&self.store.namespace)
        .bind(&self.store.family)
        .bind(id)
        .bind(serde_json::to_string(&report)?)
        .execute(&mut **tx)
        .await?;
        Ok((!passed).then(|| "required completion evidence was not verified".into()))
    }

    async fn fail(
        &self,
        tx: &mut Tx<'_>,
        run: &mut Run,
        at: i64,
        error: String,
    ) -> Result<RunOutcome> {
        let kind = self.policy.sanitize(Event::RunFailed { error });
        let Event::RunFailed { error } = &kind else {
            return Err(PostgresError::Conflict("invalid journal failure kind"));
        };
        let error = error.clone();
        run.outcome = Some(error.clone());
        run.phase = Phase::Failed;
        self.store.event(tx, run, at, kind, false).await?;
        Ok(RunOutcome::Failed { error })
    }
}
