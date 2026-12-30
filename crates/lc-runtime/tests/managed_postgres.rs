#![cfg(feature = "managed-postgres")]

use async_trait::async_trait;
use lc_agents::durable::RunEventKind;
use lc_core::Principal;
use lc_runtime::managed::{
    postgres::{Phase, PostgresError, PostgresService},
    Action, Command, Hint, ManagedTask, Next, Permit, Step, Wait,
};
use lc_runtime::runs::RunOutcome;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::Notify;

fn namespace() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("managed-test-{}-{millis}", std::process::id())
}

async fn connect() -> sqlx::PgPool {
    let endpoint =
        std::env::var("LC_TEST_POSTGRES_URL").expect("configure an isolated PostgreSQL URL");
    PgPoolOptions::new()
        .max_connections(4)
        .connect(&endpoint)
        .await
        .unwrap()
}

fn command(id: &str, expected: u64, action: Action) -> Command {
    Command {
        id: id.into(),
        expected,
        action,
    }
}

struct Review(&'static str);

#[async_trait]
impl ManagedTask for Review {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::question(
                "approval",
                json!({"stage": self.0}),
            )));
        }
        if ctx.answer.as_ref() != Some(&json!(true)) {
            return Err("explicit approval required".into());
        }
        if ctx.checkpoint["stage"] != json!(self.0) {
            return Err("checkpoint contract changed".into());
        }
        Ok(Next::Done(format!(
            "{} reviewed {}",
            self.0,
            ctx.instructions.join(" ")
        )))
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn independent_clients_compete_and_resume_one_wait_without_cross_tenant_access() {
    let ns = namespace();
    let a = PostgresService::open(connect().await, &ns, "review", "v1", 1, Review("v1"))
        .await
        .unwrap();
    let b = PostgresService::open(connect().await, &ns, "review", "v1", 1, Review("v1"))
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    let other = Principal::new("other", "operator");
    let (x, y) = tokio::join!(
        a.submit(&owner, "one", "original"),
        b.submit(&owner, "one", "original")
    );
    x.unwrap();
    y.unwrap();
    assert!(matches!(
        b.submit(&owner, "two", "another").await,
        Err(PostgresError::Conflict(_))
    ));
    assert!(matches!(
        b.view(&other, "one").await,
        Err(PostgresError::NotFound)
    ));
    let (x, y) = tokio::join!(a.process_one(), b.process_one());
    assert_ne!(x.unwrap().is_some(), y.unwrap().is_some());
    let waiting = b.view(&owner, "one").await.unwrap();
    assert_eq!(waiting.phase, Phase::Waiting);
    assert!(waiting.awaiting_answer);

    let append = command(
        "add",
        0,
        Action::Append {
            text: "fresh requirement".into(),
        },
    );
    let one = a.command(&owner, "one", append.clone()).await.unwrap();
    let two = b.command(&owner, "one", append).await.unwrap();
    assert_eq!(one, two);
    let answer = command(
        "answer",
        1,
        Action::Answer {
            generation: waiting.generation,
            key: "approval".into(),
            value: json!(true),
        },
    );
    b.command(&owner, "one", answer).await.unwrap();
    drop(a);
    let worker = PostgresService::open(connect().await, &ns, "review", "v1", 1, Review("v1"))
        .await
        .unwrap();
    assert_eq!(
        worker.process_one().await.unwrap(),
        Some((
            "one".into(),
            RunOutcome::Succeeded {
                output: "v1 reviewed fresh requirement".into()
            }
        ))
    );
    let view = worker.view(&owner, "one").await.unwrap();
    assert_eq!(view.applied_revision, 2);
    assert_eq!(view.phase, Phase::Succeeded);
    assert!(worker.process_one().await.unwrap().is_none());
    assert!(worker
        .wait_timeline(&owner, "one", waiting.generation)
        .await
        .unwrap()
        .is_some());
    let events = worker.events(&owner, "one", None, 100).await.unwrap();
    assert!(events.iter().enumerate().all(|(i, e)| e.seq == i as u64));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e.event, RunEventKind::RunFinished { .. }))
            .count(),
        1
    );
}

struct External {
    sent: Arc<Notify>,
    interrupted: bool,
}

#[async_trait]
impl ManagedTask for External {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        match ctx.reserve("payment", &json!({"amount": 5})).await? {
            Permit::Send if self.interrupted => {
                self.sent.notify_one();
                std::future::pending().await
            }
            Permit::Send => Err("second dispatch attempted".into()),
            Permit::Unknown => Err("independent verification required".into()),
            Permit::Confirmed(receipt) if receipt == json!("recorded") => {
                Ok(Next::Done("verified".into()))
            }
            Permit::Confirmed(_) => Err("unexpected receipt".into()),
        }
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn abandoned_lease_reclaims_without_repeating_external_side_effect() {
    let ns = namespace();
    let sent = Arc::new(Notify::new());
    let a = PostgresService::open(
        connect().await,
        &ns,
        "payments",
        "v1",
        4,
        External {
            sent: sent.clone(),
            interrupted: true,
        },
    )
    .await
    .unwrap()
    .with_lease(Duration::from_millis(500))
    .unwrap();
    let b = PostgresService::open(
        connect().await,
        &ns,
        "payments",
        "v1",
        4,
        External {
            sent: sent.clone(),
            interrupted: false,
        },
    )
    .await
    .unwrap();
    let owner = Principal::new("store", "operator");
    a.submit(&owner, "pay", "charge").await.unwrap();
    let child = tokio::spawn(async move { a.process_one().await });
    tokio::time::timeout(Duration::from_secs(5), sent.notified())
        .await
        .unwrap();
    assert!(b.process_one().await.unwrap().is_none());
    child.abort();
    assert!(child.await.unwrap_err().is_cancelled());
    tokio::time::sleep(Duration::from_millis(650)).await;
    let (_, outcome) = b.process_one().await.unwrap().unwrap();
    assert!(matches!(outcome, RunOutcome::Paused { .. }));
    assert!(b.view(&owner, "pay").await.unwrap().verifying);
    assert!(b.process_one().await.unwrap().is_none());
    b.confirm_operation(&owner, "pay", "payment", json!("recorded"))
        .await
        .unwrap();
    b.command(&owner, "pay", command("continue", 0, Action::Continue))
        .await
        .unwrap();
    assert_eq!(
        b.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded {
            output: "verified".into()
        }
    );
    let events = b.events(&owner, "pay", None, 100).await.unwrap();
    let claims: Vec<_> = events
        .iter()
        .filter_map(|event| match event.event {
            RunEventKind::RunClaimed { fence, .. } => Some(fence),
            _ => None,
        })
        .collect();
    assert_eq!(claims, [1, 2, 3]);
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn preserves_old_wait_until_explicit_version_migration_invalidates_old_answer() {
    let ns = namespace();
    let a = PostgresService::open(connect().await, &ns, "review", "v1", 2, Review("v1"))
        .await
        .unwrap();
    let b = PostgresService::open(connect().await, &ns, "review", "v2", 2, Review("v2"))
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    a.submit(&owner, "upgrade", "review").await.unwrap();
    assert!(b.process_one().await.unwrap().is_none());
    assert!(a.process_one().await.unwrap().is_some());
    let prior = a.view(&owner, "upgrade").await.unwrap();
    let after = b
        .migrate_waiting(&owner, "upgrade", "v1", prior.revision, |checkpoint| {
            assert_eq!(checkpoint["stage"], json!("v1"));
            Ok(json!({"stage": "v2"}))
        })
        .await
        .unwrap();
    assert_eq!(after.definition_version, "v2");
    assert!(after.generation > prior.generation);
    let answer = |name, generation| {
        command(
            name,
            after.revision,
            Action::Answer {
                generation,
                key: "approval".into(),
                value: json!(true),
            },
        )
    };
    assert!(matches!(
        b.command(&owner, "upgrade", answer("old", prior.generation))
            .await,
        Err(PostgresError::Conflict(_))
    ));
    assert!(matches!(
        a.command(&owner, "upgrade", answer("wrong-worker", after.generation))
            .await,
        Err(PostgresError::Conflict(_))
    ));
    b.command(&owner, "upgrade", answer("new", after.generation))
        .await
        .unwrap();
    assert!(a.process_one().await.unwrap().is_none());
    assert!(matches!(
        b.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded { .. }
    ));
}

struct EventWait;

#[async_trait]
impl ManagedTask for EventWait {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.checkpoint.is_null() {
            Ok(Next::Wait(Wait::event(
                "build",
                "done",
                60_000,
                json!("waiting"),
            )))
        } else {
            Ok(Next::Done("verified build".into()))
        }
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn reuses_an_early_hint_and_rejects_duplicate_delivery() {
    let ns = namespace();
    let a = PostgresService::open(connect().await, &ns, "events", "v1", 2, EventWait)
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    a.submit(&owner, "job", "watch").await.unwrap();
    let hint = || Hint {
        run: "job".into(),
        source: "build".into(),
        id: "event-1".into(),
        key: "done".into(),
        generation: 1,
        at_ms: 0,
    };
    assert!(a.notify_hint(&owner, hint()).await.unwrap());
    assert!(!a.notify_hint(&owner, hint()).await.unwrap());
    let (_, first) = a.process_one().await.unwrap().unwrap();
    assert!(matches!(first, RunOutcome::Paused { .. }));
    let (_, next) = a.process_one().await.unwrap().unwrap();
    assert!(matches!(next, RunOutcome::Succeeded { .. }));
    assert!(a.process_one().await.unwrap().is_none());
}

struct LiveRevision {
    dispatched: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ManagedTask for LiveRevision {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.version == 0 {
            let mut forged = ctx.clone();
            forged.run_id = "different-run".into();
            assert!(!forged.current().await?);
            assert!(forged
                .reserve("forged-operation", &json!({}))
                .await
                .is_err());
            self.dispatched.notify_one();
            self.release.notified().await;
            forged.run_id = ctx.run_id.clone();
            forged.version = 1;
            assert!(!forged.current().await?);
            assert!(forged.reserve("forged-revision", &json!({})).await.is_err());
        }
        Ok(Next::Done(ctx.instructions.join(",")))
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn stale_worker_cannot_commit_after_a_live_control() {
    let ns = namespace();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let task = || LiveRevision {
        dispatched: started.clone(),
        release: release.clone(),
    };
    let a = PostgresService::open(connect().await, &ns, "revision", "v1", 4, task())
        .await
        .unwrap();
    let b = PostgresService::open(connect().await, &ns, "revision", "v1", 4, task())
        .await
        .unwrap();
    let owner = Principal::new("tenant", "operator");
    a.submit(&owner, "live", "task").await.unwrap();
    let handle = tokio::spawn(async move { a.process_one().await });
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    let receipt = b
        .command(
            &owner,
            "live",
            command(
                "add",
                0,
                Action::Append {
                    text: "requirement".into(),
                },
            ),
        )
        .await
        .unwrap();
    assert!(receipt.in_flight);
    assert_eq!(receipt.status, "accepted");
    release.notify_one();
    assert!(matches!(
        handle.await.unwrap().unwrap().unwrap().1,
        RunOutcome::Paused { .. }
    ));
    assert_eq!(
        b.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded {
            output: "requirement".into()
        }
    );
    assert_eq!(b.view(&owner, "live").await.unwrap().applied_revision, 1);
}

struct CancelOnce(Arc<std::sync::atomic::AtomicUsize>);

#[async_trait]
impl ManagedTask for CancelOnce {
    async fn step(&self, _ctx: Step) -> Result<Next, String> {
        panic!("a cancelled task cannot be dispatched");
    }

    async fn cancel_remote(&self, _id: &str, tenant: Option<&str>) -> Result<String, String> {
        assert_eq!(tenant, Some("tenant"));
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok("cancelled".into())
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn concurrent_remote_cancellation_dispatches_only_one_send() {
    let ns = namespace();
    let sends = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let a = PostgresService::open(
        connect().await,
        &ns,
        "cancel",
        "v1",
        4,
        CancelOnce(sends.clone()),
    )
    .await
    .unwrap();
    let b = PostgresService::open(
        connect().await,
        &ns,
        "cancel",
        "v1",
        4,
        CancelOnce(sends.clone()),
    )
    .await
    .unwrap();
    let owner = Principal::new("tenant", "operator");
    a.submit(&owner, "work", "test").await.unwrap();
    assert!(matches!(
        a.command(
            &owner,
            "work",
            command("internal-pg-cancel-0", 0, Action::Cancel)
        )
        .await,
        Err(PostgresError::Input(_))
    ));
    let (first, second) = tokio::join!(
        a.cancel_current(&owner, "work"),
        b.cancel_current(&owner, "work")
    );
    let (first, second) = (first.unwrap(), second.unwrap());
    assert_eq!(first.id, second.id);
    assert_eq!(first.version, second.version);
    assert!(matches!(
        a.submit(&owner, &"a".repeat(97), "long id").await,
        Err(PostgresError::Input(_))
    ));
    let (x, y) = tokio::join!(a.reconcile_cancellation(), b.reconcile_cancellation());
    assert_ne!(x.unwrap(), y.unwrap());
    assert_eq!(sends.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(
        a.remote_cancellation_status(&owner, "work")
            .await
            .unwrap()
            .as_deref(),
        Some("cancelled")
    );
    assert!(a.process_one().await.unwrap().is_none());
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn postgres_process_takeover_reconciles_an_abandoned_operation() {
    const CHILD_NAMESPACE: &str = "LC_TEST_PG_FENCE_CHILD";
    if let Ok(ns) = std::env::var(CHILD_NAMESPACE) {
        let task = External {
            sent: Arc::new(Notify::new()),
            interrupted: true,
        };
        let service =
            PostgresService::open(connect().await, &ns, "process-failover", "v1", 4, task)
                .await
                .unwrap()
                .with_lease(Duration::from_secs(1))
                .unwrap();
        service.process_one().await.unwrap();
        panic!("child should have been terminated while waiting");
    }

    let ns = namespace();
    let pool = connect().await;
    let task = External {
        sent: Arc::new(Notify::new()),
        interrupted: false,
    };
    let service = PostgresService::open(pool.clone(), &ns, "process-failover", "v1", 4, task)
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    service
        .submit(&owner, "process-job", "charge")
        .await
        .unwrap();
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "postgres_process_takeover_reconciles_an_abandoned_operation",
        ])
        .env(CHILD_NAMESPACE, &ns)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let reserved: bool = sqlx::query_scalar(
                "SELECT EXISTS(SELECT 1 FROM lc_managed_operations WHERE namespace=$1 AND run_id='process-job')")
                .bind(&ns).fetch_one(&pool).await.unwrap();
            if reserved { break; }
            assert!(child.try_wait().unwrap().is_none(), "worker exited before reservation");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }).await.unwrap();
    child.kill().await.unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(outcome) = service.process_one().await.unwrap() {
                break outcome;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(outcome.0, "process-job");
    assert!(matches!(outcome.1, RunOutcome::Paused { .. }));
    assert!(service.view(&owner, "process-job").await.unwrap().verifying);
    service
        .confirm_operation(&owner, "process-job", "payment", json!("recorded"))
        .await
        .unwrap();
    service
        .command(
            &owner,
            "process-job",
            command("continue", 0, Action::Continue),
        )
        .await
        .unwrap();
    assert!(matches!(
        service.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded { .. }
    ));
}

struct BusinessVerdict;

#[async_trait]
impl ManagedTask for BusinessVerdict {
    async fn step(&self, _ctx: Step) -> Result<Next, String> {
        Ok(Next::Done("receipt found".into()))
    }

    async fn completion_evidence(
        &self,
        step: &Step,
        _: &str,
    ) -> Result<Option<lc_runtime::quality::EvidenceWindow>, String> {
        use lc_runtime::{
            evidence::EvidenceCheck,
            quality::{Criterion, EvidenceWindow, Observation},
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let criterion = Criterion {
            id: "receipt".into(),
            verifier: "local".into(),
            source: "ledger".into(),
            resource: "v1".into(),
            required: true,
            ttl_ms: 60_000,
        };
        let mut window = EvidenceWindow::new(
            &step.run_id,
            step.version,
            now + 60_000,
            vec![criterion.clone()],
        )?;
        if step.input == "verified" {
            window.record(
                &step.run_id,
                Observation {
                    revision: step.version,
                    at_ms: now,
                    criterion,
                    check: EvidenceCheck::passed("receipt", "local", "v1")
                        .with_evidence("record-1"),
                },
                now,
            )?;
        }
        Ok(Some(window))
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn completion_report_is_transactionally_visible_with_the_matching_outcome() {
    use lc_runtime::evidence::EvidenceConclusion;
    let ns = namespace();
    let runner = PostgresService::open(connect().await, &ns, "verdict", "v1", 4, BusinessVerdict)
        .await
        .unwrap();
    let observer = PostgresService::open(connect().await, &ns, "verdict", "v1", 4, BusinessVerdict)
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    runner.submit(&owner, "good", "verified").await.unwrap();
    assert!(observer
        .completion_report(&owner, "good")
        .await
        .unwrap()
        .is_none());
    assert!(matches!(
        runner.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded { .. }
    ));
    assert_eq!(
        observer.view(&owner, "good").await.unwrap().phase,
        Phase::Succeeded
    );
    assert_eq!(
        observer
            .completion_report(&owner, "good")
            .await
            .unwrap()
            .unwrap()
            .conclusion,
        EvidenceConclusion::Verified
    );
    runner.submit(&owner, "bad", "absent").await.unwrap();
    assert!(matches!(
        runner.process_one().await.unwrap().unwrap().1,
        RunOutcome::Failed { .. }
    ));
    assert_eq!(
        observer.view(&owner, "bad").await.unwrap().phase,
        Phase::Failed
    );
    assert_ne!(
        observer
            .completion_report(&owner, "bad")
            .await
            .unwrap()
            .unwrap()
            .conclusion,
        EvidenceConclusion::Verified
    );
}
