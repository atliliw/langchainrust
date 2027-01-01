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

#[path = "support/control_contract.rs"]
mod control_contract;

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn managed_contract_postgres_preserves_control_dispositions() {
    let ns = namespace();
    let init = || async {
        PostgresService::open(
            connect().await,
            &ns,
            "control",
            "v1",
            1,
            control_contract::Revision,
        )
        .await
        .unwrap()
    };
    let owner = Principal::new("tenant", "operator");
    let first = init().await;
    first.submit(&owner, "job", "start").await.unwrap();
    for cmd in control_contract::controls() {
        first.command(&owner, "job", cmd).await.unwrap();
    }
    first.process_one().await.unwrap().unwrap();
    drop(first);
    let other = init().await;
    let mut replay = Vec::new();
    for cmd in control_contract::controls() {
        replay.push(other.command(&owner, "job", cmd).await.unwrap().status);
    }
    control_contract::check(&other.managed_view(&owner, "job").await.unwrap(), &replay);
    assert!(other.process_one().await.unwrap().is_none());
}

struct Review(&'static str);

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn managed_contract_postgres_validation_releases_lock_and_rechecks_control() {
    struct Host {
        entered: Arc<Notify>,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }
    #[async_trait]
    impl ManagedTask for Host {
        fn validate_action(&self, action: &Action) -> Result<(), String> {
            if matches!(action, Action::Append { .. }) {
                self.entered.notify_one();
                self.release
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(8))
                    .map_err(|_| "host validation timed out".to_owned())?;
            }
            Ok(())
        }
        async fn step(&self, _: Step) -> Result<Next, String> {
            unreachable!()
        }
    }
    let entered = Arc::new(Notify::new());
    let (send, recv) = std::sync::mpsc::channel();
    let service = PostgresService::open(
        connect().await,
        &namespace(),
        "policy",
        "v1",
        2,
        Host {
            entered: entered.clone(),
            release: std::sync::Mutex::new(recv),
        },
    )
    .await
    .unwrap();
    let owner = Principal::new("store", "operator");
    service.submit(&owner, "job", "order").await.unwrap();
    let edit = {
        let service = service.clone();
        let owner = owner.clone();
        tokio::spawn(async move {
            service
                .command(
                    &owner,
                    "job",
                    command("edit", 0, Action::Append { text: "new".into() }),
                )
                .await
        })
    };
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    let cancelled = tokio::time::timeout(
        Duration::from_secs(4),
        service.command(&owner, "job", command("operator-cancel", 0, Action::Cancel)),
    )
    .await;
    send.send(()).unwrap();
    let cancelled = cancelled.unwrap().unwrap();
    assert_eq!(cancelled.version, 1);
    assert_eq!(
        service.cancel_current(&owner, "job").await.unwrap(),
        cancelled
    );
    assert!(matches!(
        edit.await.unwrap(),
        Err(PostgresError::Conflict(_))
    ));
    let control = service.managed_view(&owner, "job").await.unwrap();
    assert_eq!(control.receipts.len(), 1);
    assert_eq!(control.status, "cancelled");
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn managed_contract_postgres_control_reserves_transition_headroom() {
    let ns = namespace();
    let db = connect().await;
    let service = PostgresService::open(db.clone(), &ns, "headroom", "v1", 1, Review("v1"))
        .await
        .unwrap();
    let owner = Principal::new("store", "operator");
    service.submit(&owner, "job", "review").await.unwrap();
    // Seed a long instruction history just below the control limit. The
    // next edit would fit in storage but spend the reserved recovery space.
    sqlx::query(
        "UPDATE lc_managed_runs SET state = jsonb_set(state::jsonb, '{instructions}',
        jsonb_build_array(repeat('a', 2097152 - 6000)))::text WHERE namespace=$1 AND run_id='job'",
    )
    .bind(&ns)
    .execute(&db)
    .await
    .unwrap();
    let edit = command(
        "too-large",
        0,
        Action::Append {
            text: "b".repeat(3000),
        },
    );
    assert!(matches!(
        service.command(&owner, "job", edit).await,
        Err(PostgresError::Input(_))
    ));
    assert_eq!(
        service.managed_view(&owner, "job").await.unwrap().version,
        0
    );
    assert_eq!(
        service.cancel_current(&owner, "job").await.unwrap().version,
        1
    );
}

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
    use lc_runtime::managed::RecoveryAction;
    assert!(matches!(
        b.managed_view(&Principal::new("other", "operator"), "pay")
            .await,
        Err(PostgresError::NotFound)
    ));
    let pending = b.managed_view(&owner, "pay").await.unwrap();
    assert_eq!(pending.recovery_action(), RecoveryAction::VerifyOperations);
    assert_eq!(pending.unresolved_operations, ["payment"]);
    let key = &pending.unresolved_operations[0];
    assert!(b
        .confirm_operation(&owner, "pay", key, json!(null))
        .await
        .is_err());
    for _ in 0..2 {
        b.confirm_operation(&owner, "pay", key, json!("recorded"))
            .await
            .unwrap();
    }
    assert_eq!(
        b.managed_view(&owner, "pay")
            .await
            .unwrap()
            .recovery_action(),
        RecoveryAction::Continue
    );
    let events = b.events(&owner, "pay", None, 100).await.unwrap();
    assert_eq!(events.iter().filter(|e| matches!(&e.event, RunEventKind::Custom{name,payload} if name == "managed_operation_verified" && payload["key"] == "payment")).count(), 1);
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

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn explicit_null_answer_survives_hold_and_worker_restart() {
    struct OptionalField;
    #[async_trait]
    impl ManagedTask for OptionalField {
        async fn step(&self, ctx: Step) -> Result<Next, String> {
            if ctx.checkpoint.is_null() {
                return Ok(Next::Wait(Wait::question("note", json!("waiting"))));
            }
            assert_eq!(ctx.answer_key.as_deref(), Some("note"));
            assert_eq!(ctx.answer, Some(json!(null)));
            Ok(Next::Done("cleared".into()))
        }
    }
    let ns = namespace();
    let open = || async {
        PostgresService::open(connect().await, &ns, "notes", "v1", 2, OptionalField)
            .await
            .unwrap()
    };
    let owner = Principal::new("store", "operator");
    let first = open().await;
    first.submit(&owner, "note", "edit").await.unwrap();
    first.process_one().await.unwrap().unwrap();
    let waiting = first.view(&owner, "note").await.unwrap();
    first
        .command(&owner, "note", waiting.command("hold", Action::Pause))
        .await
        .unwrap();
    let held = first.view(&owner, "note").await.unwrap();
    assert!(matches!(
        first
            .command(&owner, "note", held.command("second-hold", Action::Pause))
            .await,
        Err(PostgresError::Conflict(_))
    ));
    let clear = held.answer("clear", "note", json!(null)).unwrap();
    first.command(&owner, "note", clear.clone()).await.unwrap();
    drop(first);
    let other = open().await;
    other.command(&owner, "note", clear).await.unwrap();
    let answered = other.view(&owner, "note").await.unwrap();
    assert!(!answered.awaiting_answer);
    assert!(other
        .command(
            &owner,
            "note",
            answered.command(
                "overwrite",
                Action::Answer {
                    generation: held.generation,
                    key: "note".into(),
                    value: json!("late")
                }
            )
        )
        .await
        .is_err());
    other
        .command(&owner, "note", answered.command("resume", Action::Continue))
        .await
        .unwrap();
    assert!(
        matches!(other.process_one().await.unwrap().unwrap().1, RunOutcome::Succeeded { output } if output == "cleared")
    );
    assert!(other.process_one().await.unwrap().is_none());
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

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn revised_goal_rejects_early_hints_after_restart() {
    let ns = namespace();
    let open = || async {
        PostgresService::open(connect().await, &ns, "events", "v1", 2, EventWait)
            .await
            .unwrap()
    };
    let owner = Principal::new("store", "operator");
    let first = open().await;
    first.submit(&owner, "job", "old").await.unwrap();
    let hint = |generation| Hint {
        run: "job".into(),
        source: "build".into(),
        id: format!("event-{generation}"),
        key: "done".into(),
        generation,
        at_ms: 0,
    };
    assert!(first.notify_hint(&owner, hint(1)).await.unwrap());
    first
        .command(
            &owner,
            "job",
            command("change", 0, Action::Revise { text: "new".into() }),
        )
        .await
        .unwrap();
    drop(first);
    let next = open().await;
    next.process_one().await.unwrap().unwrap();
    let wait = next.view(&owner, "job").await.unwrap();
    assert!(wait.generation > 1);
    assert!(!next.notify_hint(&owner, hint(1)).await.unwrap());
    assert!(next.process_one().await.unwrap().is_none());
    assert!(next
        .notify_hint(&owner, hint(wait.generation))
        .await
        .unwrap());
    assert!(matches!(
        next.process_one().await.unwrap().unwrap().1,
        RunOutcome::Succeeded { .. }
    ));
}

struct LiveRevision {
    dispatched: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ManagedTask for LiveRevision {
    async fn completion_evidence(
        &self,
        step: &Step,
        _: &str,
    ) -> Result<Option<lc_runtime::managed::EvidenceWindow>, String> {
        assert_eq!(
            step.version, 1,
            "a superseded candidate reached the verifier"
        );
        Ok(None)
    }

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

use lc_runtime::managed::correction::{CorrectionLoop, Verdict, Verifier};

struct CheckOutput;
#[async_trait]
impl Verifier for CheckOutput {
    async fn verify(&self, _: &Step, output: &str) -> Result<Verdict, String> {
        if output == "corrected" {
            Ok(Verdict::Passed {
                resource: "artifact-v2".into(),
                evidence: "verified-output".into(),
            })
        } else {
            Ok(Verdict::Repair("expected corrected".into()))
        }
    }
}

struct RepairTask(CorrectionLoop);
#[async_trait]
impl ManagedTask for RepairTask {
    async fn step(&self, step: Step) -> Result<Next, String> {
        let feedback = self.0.feedback(&step)?;
        let permit = step
            .reserve("write-once", &json!({"resource":"file"}))
            .await?;
        match permit {
            Permit::Send => {
                assert!(step.checkpoint.is_null());
                step.confirm("write-once", json!({"written":true})).await?;
            }
            Permit::Confirmed(receipt) => assert_eq!(receipt, json!({"written":true})),
            Permit::Unknown => return Err("unconfirmed write".into()),
        }
        if step.version > 0 {
            assert!(feedback.is_none());
        }
        Ok(Next::Done(
            if feedback.as_deref() == Some("expected corrected") {
                "corrected".into()
            } else {
                "initial".into()
            },
        ))
    }

    async fn assess_candidate(
        &self,
        step: &Step,
        output: String,
    ) -> Result<(Next, Option<lc_runtime::quality::EvidenceWindow>), String> {
        self.0.assess(step, output).await
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn correction_takeover_keeps_receipts_limits_and_verified_output() {
    let owner = Principal::new("tenant", "user");
    for change_goal in [false, true] {
        let ns = namespace();
        let open_worker = || async {
            let policy = CorrectionLoop::new("verify-v1", 1, Arc::new(CheckOutput)).unwrap();
            PostgresService::open(connect().await, &ns, "repair", "v1", 2, RepairTask(policy))
                .await
                .unwrap()
        };
        let first = open_worker().await;
        first.submit(&owner, "job", "repair").await.unwrap();
        assert!(matches!(
            first.process_one().await.unwrap().unwrap().1,
            RunOutcome::Paused { .. }
        ));
        assert!(first
            .completion_report(&owner, "job")
            .await
            .unwrap()
            .is_none());
        drop(first);
        let second = open_worker().await;
        let third = open_worker().await;
        if change_goal {
            second
                .command(
                    &owner,
                    "job",
                    command(
                        "revise",
                        0,
                        Action::Revise {
                            text: "different".into(),
                        },
                    ),
                )
                .await
                .unwrap();
        }
        let (a, b) = tokio::join!(second.process_one(), third.process_one());
        assert_ne!(a.unwrap().is_some(), b.unwrap().is_some());
        let view = third.view(&owner, "job").await.unwrap();
        let report = third.completion_report(&owner, "job").await.unwrap();
        if change_goal {
            assert_eq!(view.phase, Phase::Failed);
            assert!(report.is_none());
        } else {
            assert_eq!(view.phase, Phase::Succeeded);
            assert_eq!(view.outcome.as_deref(), Some("corrected"));
            assert_eq!(
                report.unwrap().conclusion,
                lc_runtime::evidence::EvidenceConclusion::Verified
            );
        }
        assert!(second.process_one().await.unwrap().is_none());
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn heartbeat_keeps_polling_work_while_renewal_waits_for_its_row() {
    struct LockDuringPulse(sqlx::PgPool, String);
    #[async_trait]
    impl ManagedTask for LockDuringPulse {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let mut tx = self.0.begin().await.unwrap();
            sqlx::query(
                "SELECT run_id FROM lc_managed_runs WHERE namespace=$1 AND run_id=$2 FOR UPDATE",
            )
            .bind(&self.1)
            .bind(&step.run_id)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_millis(650)).await;
            tx.commit().await.unwrap();
            tokio::time::sleep(Duration::from_millis(1050)).await;
            assert!(step.current().await?);
            Ok(Next::Done("renewed".into()))
        }
    }
    let ns = namespace();
    let pool = connect().await;
    let service = PostgresService::open(
        pool.clone(),
        &ns,
        "heartbeat",
        "v1",
        1,
        LockDuringPulse(pool, ns.clone()),
    )
    .await
    .unwrap()
    .with_lease(Duration::from_millis(1500))
    .unwrap();
    service
        .submit(&Principal::new("tenant", "owner"), "job", "test")
        .await
        .unwrap();
    let (_, outcome) = tokio::time::timeout(Duration::from_secs(6), service.process_one())
        .await
        .expect("heartbeat blocked the owner of the row lock")
        .unwrap()
        .unwrap();
    assert!(matches!(outcome,RunOutcome::Succeeded{output} if output=="renewed"));
}

use lc_runtime::managed::{DailyRecurrence, MissedRuns, ScheduleSpec};
struct Scheduled;
#[async_trait]
impl ManagedTask for Scheduled {
    async fn step(&self, step: Step) -> Result<Next, String> {
        Ok(Next::Done(step.input))
    }
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn schedule_competing_workers_pause_version_and_replay() {
    let ns = namespace();
    let open = || async {
        PostgresService::open(connect().await, &ns, "schedule", "v1", 1, Scheduled)
            .await
            .unwrap()
    };
    let a = open().await;
    let owner = Principal::new("tenant", "a");
    let other = Principal::new("tenant", "b");
    let spec = ScheduleSpec {
        id: "job".into(),
        input: "scheduled".into(),
        first_at_ms: 1,
        period_ms: None,
        missed: MissedRuns::CatchUp,
    };
    a.put_schedule(&owner, spec.clone(), None).await.unwrap();
    assert!(a.schedule(&other, "job").await.unwrap().is_none());
    assert!(a.set_schedule_paused(&other, "job", 0, true).await.is_err());
    a.set_schedule_paused(&owner, "job", 0, true).await.unwrap();
    assert!(a.process_one().await.unwrap().is_none());
    assert!(a.put_schedule(&owner, spec.clone(), Some(0)).await.is_err());
    a.set_schedule_paused(&owner, "job", 1, false)
        .await
        .unwrap();
    a.submit(&owner, "existing", "existing").await.unwrap();
    assert_eq!(a.process_one().await.unwrap().unwrap().0, "existing");
    assert_eq!(
        a.schedule(&owner, "job").await.unwrap().unwrap().next_at_ms,
        Some(1)
    );
    let b = open().await;
    let (x, y) = tokio::join!(a.process_one(), b.process_one());
    let (x, y) = (x.unwrap(), y.unwrap());
    assert_ne!(x.is_some(), y.is_some());
    let id = x.or(y).unwrap().0;
    assert_eq!(
        b.view(&owner, &id).await.unwrap().outcome.as_deref(),
        Some("scheduled")
    );
    assert!(b.view(&other, &id).await.is_err());
    a.put_schedule(&owner, spec, Some(2)).await.unwrap();
    assert!(b.process_one().await.unwrap().is_none());
    let state = b.schedule(&owner, "job").await.unwrap().unwrap();
    assert_eq!(state.last_run_id, Some(id));
    assert_eq!(state.next_at_ms, None);
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL server (LC_TEST_POSTGRES_URL)"]
async fn schedule_calendar_restart_and_missed_intervals() {
    let ns = namespace();
    let owner = Principal::new("tenant", "a");
    let open = || async {
        PostgresService::open(connect().await, &ns, "calendar", "v1", 2, Scheduled)
            .await
            .unwrap()
    };
    let first = open().await;
    let calendar = DailyRecurrence {
        first_day: "2024-03-10".into(),
        local_time: "02:30:00".into(),
        time_zone: "America/New_York".into(),
    };
    let state = first
        .put_iana_daily_schedule(
            &owner,
            "daily".into(),
            "daily".into(),
            calendar,
            MissedRuns::CatchUp,
            None,
        )
        .await
        .unwrap();
    let expected = chrono::DateTime::parse_from_rfc3339("2024-03-11T06:30:00Z")
        .unwrap()
        .timestamp_millis() as u64;
    assert_eq!(state.next_at_ms, Some(expected));
    drop(first);
    let worker = open().await;
    worker.process_one().await.unwrap().unwrap();
    assert_eq!(
        worker
            .schedule(&owner, "daily")
            .await
            .unwrap()
            .unwrap()
            .next_at_ms,
        Some(expected + 86_400_000)
    );
    worker
        .set_schedule_paused(&owner, "daily", 0, true)
        .await
        .unwrap();
    for (id, missed) in [
        ("latest", MissedRuns::Latest),
        ("skip", MissedRuns::Skip { grace_ms: 1 }),
    ] {
        worker
            .put_schedule(
                &owner,
                ScheduleSpec {
                    id: id.into(),
                    input: id.into(),
                    first_at_ms: 1,
                    period_ms: Some(86_400_000),
                    missed,
                },
                None,
            )
            .await
            .unwrap();
    }
    let (_, outcome) = worker.process_one().await.unwrap().unwrap();
    assert!(matches!(outcome,RunOutcome::Succeeded{output} if output=="latest"));
    assert!(worker.process_one().await.unwrap().is_none());
    let skipped = worker.schedule(&owner, "skip").await.unwrap().unwrap();
    assert!(skipped.last_run_id.is_none());
    let mut edit = skipped.spec;
    edit.input = "invalid\0input".into();
    assert!(worker
        .put_schedule(&owner, edit.clone(), Some(skipped.revision))
        .await
        .is_err());
    edit.input = "new input".into();
    edit.missed = MissedRuns::CatchUp;
    let reopened = open().await;
    let updated = reopened
        .put_schedule(&owner, edit, Some(skipped.revision))
        .await
        .unwrap();
    assert_eq!(updated.next_at_ms, skipped.next_at_ms);
    assert!(updated.last_run_id.is_none());
    assert!(reopened.process_one().await.unwrap().is_none());
}
