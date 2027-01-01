#![cfg(feature = "managed")]
use async_trait::async_trait;
use lc_core::Principal;
use lc_runtime::managed::*;
use serde_json::json;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tokio::sync::Notify;
#[path = "support/control_contract.rs"]
mod control_contract;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_contract_sqlite_rechecks_owner_at_commit_and_replays_before_validation() {
    struct Host {
        started: Arc<Notify>,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        validations: AtomicUsize,
    }
    #[async_trait]
    impl ManagedTask for Host {
        fn validate_action(&self, _: &Action) -> Result<(), String> {
            match self.validations.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    self.started.notify_one();
                    self.release
                        .lock()
                        .unwrap()
                        .recv_timeout(std::time::Duration::from_secs(10))
                        .unwrap();
                    Ok(())
                }
                1 => Ok(()),
                _ => Err("policy has changed".into()),
            }
        }
        async fn step(&self, _: Step) -> Result<Next, String> {
            unreachable!()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let started = Arc::new(Notify::new());
    let (send, recv) = std::sync::mpsc::channel();
    let service = Arc::new(
        open(
            dir.path().join("state.db"),
            Host {
                started: started.clone(),
                release: std::sync::Mutex::new(recv),
                validations: AtomicUsize::new(0),
            },
        )
        .unwrap(),
    );
    let run = service.submit("legacy".into()).await.unwrap();
    let owner = Principal::new("store", "operator");
    let command = service
        .managed_view(&run, None)
        .await
        .unwrap()
        .command("edit", Action::Append { text: "new".into() });
    let pending = {
        let (service, run, command) = (service.clone(), run.clone(), command.clone());
        tokio::spawn(async move { service.command(&run, None, command).await })
    };
    tokio::time::timeout(std::time::Duration::from_secs(10), started.notified())
        .await
        .unwrap();
    service
        .migrate_run_owner(&run, owner.ownership())
        .await
        .unwrap();
    send.send(()).unwrap();
    assert!(matches!(
        pending.await.unwrap(),
        Err(RunError::Forbidden(_))
    ));
    assert!(service.managed_view(&run, None).await.is_err());
    for unauthorized in [None, Some(&Principal::new("store", "other"))] {
        assert!(matches!(
            service.pause_as(&run, unauthorized).await,
            Err(RunError::Forbidden(_))
        ));
        assert!(matches!(
            service.resume_as(&run, unauthorized).await,
            Err(RunError::Forbidden(_))
        ));
        assert!(matches!(
            service.cancel_as(&run, unauthorized).await,
            Err(RunError::Forbidden(_))
        ));
    }
    let view = service.managed_view(&run, Some(&owner)).await.unwrap();
    assert_eq!(view.version, 0);
    let accepted = service
        .command(&run, Some(&owner), command.clone())
        .await
        .unwrap();
    assert!(matches!(
        service.pause_as(&run, Some(&owner)).await,
        Err(RunError::Configuration(_))
    ));
    assert_eq!(
        service.command(&run, Some(&owner), command).await.unwrap(),
        accepted
    );
    assert!(service
        .command(
            &run,
            Some(&owner),
            Command {
                id: "next".into(),
                expected: 1,
                action: Action::Pause
            }
        )
        .await
        .is_err());
}

#[tokio::test]
async fn managed_contract_sqlite_confirmation_requires_stopped_worker_and_accepts_reordered_fields()
{
    struct Waiting;
    #[async_trait]
    impl ManagedTask for Waiting {
        async fn step(&self, step: Step) -> Result<Next, String> {
            step.reserve("charge", &json!(7)).await?;
            Ok(Next::Wait(Wait::question("note", json!(1))))
        }
    }
    let tmp = tempfile::tempdir().unwrap();
    let service = open(tmp.path().join("db"), Waiting).unwrap();
    let id = service.submit("payment".into()).await.unwrap();
    service.process_one().await.unwrap().unwrap();
    let waiting = service.managed_view(&id, None).await.unwrap();
    service
        .command(
            &id,
            None,
            waiting.answer("reply", "note", json!("ok")).unwrap(),
        )
        .await
        .unwrap();
    let queued = service.managed_view(&id, None).await.unwrap();
    assert_eq!(queued.status, "queued");
    assert_eq!(queued.recovery_action(), RecoveryAction::Observe);
    let pending = || service.inbox_as(None, lc_runtime::runs::InboxFilter::Pending, None, 10);
    assert!(pending().await.unwrap().entries.is_empty());
    let receipt = json!({"payment":"confirmed","amount":7});
    assert!(service
        .confirm_operation(&id, None, "charge", receipt.clone())
        .await
        .is_err());
    service
        .command(&id, None, queued.command("stop", Action::Cancel))
        .await
        .unwrap();
    service.cancel(&id).await.unwrap();
    let cancelled = service.managed_view(&id, None).await.unwrap();
    assert_eq!(cancelled.version, queued.version + 1);
    assert_eq!(cancelled.receipts[0].id, "stop");
    let review = pending().await.unwrap();
    assert_eq!(review.entries.len(), 1);
    assert!(review.entries[0].verification_required);
    service
        .confirm_operation(&id, None, "charge", receipt)
        .await
        .unwrap();
    assert!(pending().await.unwrap().entries.is_empty());
    service
        .confirm_operation(
            &id,
            None,
            "charge",
            json!({"amount":7,"payment":"confirmed"}),
        )
        .await
        .unwrap();
    assert!(service
        .confirm_operation(
            &id,
            None,
            "charge",
            json!({"amount":8,"payment":"confirmed"})
        )
        .await
        .is_err());
}

#[tokio::test]
async fn managed_contract_sqlite_preserves_control_dispositions() {
    let temp = tempfile::tempdir().unwrap();
    let init = || {
        open(temp.path().join("db"), control_contract::Revision)
            .unwrap()
            .with_multi_tenant(true)
    };
    let owner = Principal::new("tenant", "operator");
    let first = init();
    let id = first.submit_as(&owner, "start".into()).await.unwrap();
    for cmd in control_contract::controls() {
        first.command(&id, Some(&owner), cmd).await.unwrap();
    }
    first.process_one().await.unwrap().unwrap();
    drop(first);
    let other = init();
    let mut replay = Vec::new();
    for cmd in control_contract::controls() {
        replay.push(other.command(&id, Some(&owner), cmd).await.unwrap().status);
    }
    control_contract::check(
        &other.managed_view(&id, Some(&owner)).await.unwrap(),
        &replay,
    );
    assert!(other.process_one().await.unwrap().is_none());
}

struct Demo(Arc<AtomicUsize>, Arc<Notify>, Arc<Notify>);
#[async_trait]
impl ManagedTask for Demo {
    async fn step(&self, s: Step) -> Result<Next, String> {
        if s.input == "event" {
            return Ok(Next::Wait(Wait::event(
                "ci",
                "build",
                60000,
                json!(s.generation),
            )));
        }
        if s.input == "q" {
            return Ok(Next::Wait(if s.generation == 1 {
                Wait::question("approve", json!("A")).until(1)
            } else {
                Wait::question("approve", json!("B"))
            }));
        }
        if s.input == "delay" {
            if s.generation == 1 {
                return Ok(Next::Wait(
                    Wait::timer(0, json!(1)).until(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap()
                            .as_millis() as u64
                            + 250,
                    ),
                ));
            }
            assert!(s.expired);
            return Ok(Next::Done("done".into()));
        }
        if s.input == "edit" {
            assert_eq!(s.instructions, vec!["rev1"]);
        }
        let n = self.0.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            self.1.notify_one();
            self.2.notified().await;
        }
        Ok(Next::Done("done".into()))
    }
}
#[tokio::test(flavor = "current_thread")]
async fn controls_remain_scoped_across_generations_and_workers() {
    let d = tempfile::tempdir().unwrap();
    let n = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(Notify::new());
    let go = Arc::new(Notify::new());
    let make = || {
        open(
            d.path().join("db"),
            Demo(n.clone(), started.clone(), go.clone()),
        )
        .unwrap()
    };
    let r = Arc::new(make().with_multi_tenant(true));
    let p = Principal::new("t", "alice");
    r.submit_with_id_as(&p, "run".into(), "ordinary".into())
        .await
        .unwrap();
    n.store(0, Ordering::SeqCst);
    let w = r.clone();
    let h = tokio::spawn(async move { w.process_one().await });
    tokio::time::timeout(std::time::Duration::from_secs(10), started.notified())
        .await
        .expect("worker failed to reach control boundary");
    assert!(r.resume_as("run", Some(&p)).await.is_err());
    go.notify_one();
    h.await.unwrap().unwrap();
    r.process_one().await.unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 1);
    r.submit_with_id_as(&p, "q".into(), "q".into())
        .await
        .unwrap();
    r.process_one().await.unwrap();
    r.process_one().await.unwrap();
    assert_eq!(r.managed_view("q", Some(&p)).await.unwrap().generation, 2);
    let old = Command {
        id: "late".into(),
        expected: 0,
        action: Action::Answer {
            generation: 1,
            key: "approve".into(),
            value: json!("approve A"),
        },
    };
    assert!(r.command("q", Some(&p), old).await.is_err());
    assert!(r.cancel("q").await.is_err());
    assert!(make().cancel("q").await.is_err());
    r.submit_with_id_as(&p, "delay".into(), "delay".into())
        .await
        .unwrap();
    r.process_one().await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    r.process_one().await.unwrap();
    r.submit_with_id_as(&p, "e".into(), "event".into())
        .await
        .unwrap();
    for generation in [1, 2] {
        r.process_one().await.unwrap();
        let h = Hint {
            run: "e".into(),
            id: "same".into(),
            source: "ci".into(),
            key: "build".into(),
            generation,
            at_ms: 0,
        };
        let result = r.notify_hint(Some(&p), h).await;
        if generation == 1 {
            assert!(result.unwrap())
        } else {
            assert!(result.is_err())
        }
    }
    let r2 = make();
    r2.cancel_as("e", Some(&p)).await.unwrap();
    r.submit_with_id_as(&p, "v".into(), "edit".into())
        .await
        .unwrap();
    for i in [0, 1] {
        r.command(
            "v",
            Some(&p),
            Command {
                id: format!("id{i}"),
                expected: i,
                action: Action::Revise {
                    text: format!("rev{i}"),
                },
            },
        )
        .await
        .unwrap();
    }
    n.store(0, Ordering::SeqCst);
    let w = r.clone();
    let h = tokio::spawn(async move { w.process_one().await });
    tokio::time::timeout(std::time::Duration::from_secs(10), started.notified())
        .await
        .expect("worker failed to reach control boundary");
    let receipts = r.managed_view("v", Some(&p)).await.unwrap().receipts;
    assert_eq!(receipts[0].status, "observed");
    assert_eq!(receipts[1].status, "superseded");
    go.notify_one();
    h.await.unwrap().unwrap();
}

// Concurrency boundaries are controlled by notifications, never by assuming
// that another thread will reach a checkpoint before a fixed delay.
#[derive(Clone, Default)]
struct Boundary {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    calls: Arc<AtomicUsize>,
}
impl Boundary {
    async fn rendezvous(&self) {
        self.entered.notify_one();
        self.release.notified().await;
    }
    async fn ready(&self) {
        tokio::time::timeout(std::time::Duration::from_secs(10), self.entered.notified())
            .await
            .expect("missing rendezvous");
    }
}
#[async_trait]
impl ManagedTask for Boundary {
    async fn recover_context(
        &self,
        s: &Step,
    ) -> Result<Option<lc_runtime::quality::RecoveredContext>, String> {
        if s.input == "cancel" {
            self.rendezvous().await;
        }
        Ok(None)
    }
    async fn completion_evidence(
        &self,
        s: &Step,
        _: &str,
    ) -> Result<Option<lc_runtime::quality::EvidenceWindow>, String> {
        if s.input == "cancel-verify" {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
        Ok(None)
    }
    async fn step(&self, s: Step) -> Result<Next, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match s.input.as_str() {
            "cancel-verify" => {
                self.rendezvous().await;
                Ok(Next::Done("ignored".into()))
            }
            "cancel" => Ok(Next::Wait(Wait::timer(0, json!(1)))),
            "event" => {
                if s.generation == 1 {
                    self.rendezvous().await;
                }
                Ok(Next::Wait(Wait::event("ci", "build", 60000, json!(1))))
            }
            "payment" => {
                let permit = s.reserve("charge", &json!(7)).await?;
                if permit == Permit::Send {
                    assert_eq!(s.unresolved_operations().await?, ["charge"]);
                } else {
                    assert_eq!(permit, Permit::Confirmed(json!("receipt")));
                }
                Ok(Next::Done("paid".into()))
            }
            "question" | "expired" if s.checkpoint.is_null() => {
                let mut wait = Wait::question("approve", json!(1));
                wait.alternate_keys = vec!["approve-other".into()];
                if s.input == "expired" {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis() as u64;
                    wait = wait.until(now + 2000);
                }
                Ok(Next::Wait(wait))
            }
            _ => Ok(Next::Done(
                json!([s.instructions, s.answer, s.answer_key, s.expired]).to_string(),
            )),
        }
    }
}
fn revision(expected: u64) -> Command {
    Command {
        id: "revise".into(),
        expected,
        action: Action::Revise {
            text: "order B".into(),
        },
    }
}
fn answer() -> Command {
    Command {
        id: "answer".into(),
        expected: 0,
        action: Action::Answer {
            generation: 1,
            key: "approve-other".into(),
            value: json!(true),
        },
    }
}
fn signal(run: &str, generation: u64, id: &str) -> Hint {
    Hint {
        run: run.into(),
        generation,
        id: id.into(),
        source: "ci".into(),
        key: "build".into(),
        at_ms: 0,
    }
}
#[tokio::test]
async fn cancellation_while_recovering_never_dispatches_the_recovered_step() {
    let temp = tempfile::tempdir().unwrap();
    let gate = Boundary::default();
    let service = open(temp.path().join("db"), gate.clone()).unwrap();
    let id = service.submit("cancel".into()).await.unwrap();
    service.process_one().await.unwrap();
    let worker = open(temp.path().join("db"), gate.clone()).unwrap();
    let work = tokio::spawn(async move { worker.process_one().await });
    gate.ready().await;
    service.cancel(&id).await.unwrap();
    gate.release.notify_one();
    work.await.unwrap().unwrap();
    assert_eq!(gate.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        service.managed_view(&id, None).await.unwrap().status,
        "cancelled"
    );
}
#[tokio::test]
async fn abandoned_attempt_cannot_donate_its_early_hint() {
    let temp = tempfile::tempdir().unwrap();
    let gate = Boundary::default();
    let service = open(temp.path().join("db"), gate.clone()).unwrap();
    let id = service.submit("event".into()).await.unwrap();
    let worker = open(temp.path().join("db"), gate.clone()).unwrap();
    let work = tokio::spawn(async move { worker.process_one().await });
    gate.ready().await;
    assert!(service
        .notify_hint(None, signal(&id, 1, "early"))
        .await
        .unwrap());
    service.command(&id, None, revision(0)).await.unwrap();
    assert!(!service
        .notify_hint(None, signal(&id, 1, "late"))
        .await
        .unwrap());
    gate.release.notify_one();
    work.await.unwrap().unwrap();
    service.process_one().await.unwrap();
    let view = service.managed_view(&id, None).await.unwrap();
    assert_eq!(view.generation, 2);
    assert_eq!(view.status, "paused");
    assert!(!service
        .notify_hint(None, signal(&id, 1, "old"))
        .await
        .unwrap());
    assert!(service.process_one().await.unwrap().is_none());
    assert!(service
        .notify_hint(None, signal(&id, 2, "new"))
        .await
        .unwrap());
}
#[tokio::test]
async fn callback_namespace_is_per_tenant_even_across_workers() {
    let temp = tempfile::tempdir().unwrap();
    let make = || {
        open(temp.path().join("db"), Boundary::default())
            .unwrap()
            .with_multi_tenant(true)
    };
    let (a, b) = (make(), make());
    let t = Principal::new("t", "alice");
    let other = Principal::new("other", "alice");
    for (id, p) in [("x", &t), ("y", &t), ("z", &other)] {
        a.submit_with_id_as(p, id.into(), "event".into())
            .await
            .unwrap();
    }
    let (x, y) = tokio::join!(
        a.notify_hint(Some(&t), signal("x", 1, "shared")),
        b.notify_hint(Some(&t), signal("y", 1, "shared"))
    );
    assert!(matches!((x, y), (Ok(true), Err(_)) | (Err(_), Ok(true))));
    assert!(b
        .notify_hint(Some(&other), signal("z", 1, "shared"))
        .await
        .unwrap());
}
#[tokio::test]
async fn answer_lifecycle_is_visible_and_legacy_submission_fails_closed() {
    let temp = tempfile::tempdir().unwrap();
    let s = open(temp.path().join("db"), Boundary::default()).unwrap();
    for input in ["question", "expired", "alternate"] {
        let id = s
            .submit(if input == "alternate" {
                "question".into()
            } else {
                input.into()
            })
            .await
            .unwrap();
        s.process_one().await.unwrap();
        assert!(s.submit_input(&id, Some("approve"), "yes").await.is_err());
        let v = s.managed_view(&id, None).await.unwrap();
        assert_eq!(v.alternate_keys, ["approve-other"]);
        s.command(&id, None, answer()).await.unwrap();
        let (status, expected) = match input {
            "question" => {
                s.command(&id, None, revision(1)).await.unwrap();
                ("superseded", json!([["order B"], null, null, false]))
            }
            "expired" => {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis() as u64;
                tokio::time::sleep(std::time::Duration::from_millis(
                    v.due.unwrap().saturating_sub(now) + 20,
                ))
                .await;
                ("expired", json!([[], null, null, true]))
            }
            _ => ("observed", json!([[], true, "approve-other", false])),
        };
        s.process_one().await.unwrap();
        let view = s.managed_view(&id, None).await.unwrap();
        assert_eq!(
            view.receipts
                .iter()
                .find(|c| c.id == "answer")
                .unwrap()
                .status,
            status
        );
        assert_eq!(
            s.progress(&id).await.unwrap().unwrap().output,
            Some(expected.to_string())
        );
    }
}
#[tokio::test]
async fn pending_operations_require_authenticated_confirmation_before_success() {
    let temp = tempfile::tempdir().unwrap();
    let make = || {
        open(temp.path().join("db"), Boundary::default())
            .unwrap()
            .with_multi_tenant(true)
    };
    let s = make();
    let p = Principal::new("tenant", "alice");
    s.submit_with_id_as(&p, "payment".into(), "payment".into())
        .await
        .unwrap();
    s.process_one().await.unwrap();
    drop(s);
    let s = make();
    let v = s.managed_view("payment", Some(&p)).await.unwrap();
    assert!(v.held && v.verifying);
    assert_eq!(v.unresolved_operations, ["charge"]);
    assert_eq!(v.recovery_action(), RecoveryAction::VerifyOperations);
    assert!(s
        .managed_view("payment", Some(&Principal::new("other", "alice")))
        .await
        .is_err());
    assert!(s
        .confirm_operation("payment", Some(&p), "charge", json!(null))
        .await
        .is_err());
    assert_eq!(v.status, "paused");
    assert!(s.resume_as("payment", Some(&p)).await.is_err());
    assert!(s
        .confirm_operation("payment", None, "charge", json!("receipt"))
        .await
        .is_err());
    s.confirm_operation("payment", Some(&p), "charge", json!("receipt"))
        .await
        .unwrap();
    assert!(s
        .confirm_operation("payment", Some(&p), "charge", json!("other"))
        .await
        .is_err());
    assert_eq!(
        s.managed_view("payment", Some(&p))
            .await
            .unwrap()
            .recovery_action(),
        RecoveryAction::Continue
    );
    s.resume_as("payment", Some(&p)).await.unwrap();
    s.process_one().await.unwrap();
    let v = s.managed_view("payment", Some(&p)).await.unwrap();
    assert_eq!(v.status, "completed");
    assert!(v.unresolved_operations.is_empty());
    assert!(!v.verifying);
}

#[tokio::test]
async fn revised_early_callbacks_and_held_answers_never_cross_goals() {
    let temp = tempfile::tempdir().unwrap();
    let s = open(temp.path().join("db"), Boundary::default()).unwrap();
    let id = s.submit("event".into()).await.unwrap();
    assert!(s.notify_hint(None, signal(&id, 1, "early")).await.unwrap());
    s.command(&id, None, revision(0)).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(10), s.process_one())
        .await
        .unwrap()
        .unwrap();
    let v = s.managed_view(&id, None).await.unwrap();
    assert_eq!(v.generation, 2);
    assert_eq!(v.status, "paused");
    assert!(s.process_one().await.unwrap().is_none());
    let id = s.submit("question".into()).await.unwrap();
    s.process_one().await.unwrap();
    s.pause(&id).await.unwrap();
    s.command(
        &id,
        None,
        Command {
            expected: 1,
            ..answer()
        },
    )
    .await
    .unwrap();
    s.command(&id, None, revision(2)).await.unwrap();
    assert!(!s.managed_view(&id, None).await.unwrap().input_ready);
    s.resume(&id).await.unwrap();
    assert_eq!(s.process_one().await.unwrap(), Some(id.clone()));
    assert_eq!(
        s.progress(&id).await.unwrap().unwrap().output,
        Some(json!([["order B"], null, null, false]).to_string())
    );
}
#[tokio::test]
async fn cancellation_during_step_skips_verifier() {
    let temp = tempfile::tempdir().unwrap();
    let gate = Boundary::default();
    let service = open(temp.path().join("db"), gate.clone()).unwrap();
    let id = service.submit("cancel-verify".into()).await.unwrap();
    let worker = open(temp.path().join("db"), gate.clone()).unwrap();
    let work = tokio::spawn(async move { worker.process_one().await });
    gate.ready().await;
    service.cancel(&id).await.unwrap();
    gate.release.notify_one();
    work.await.unwrap().unwrap();
    assert_eq!(gate.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn revising_parallel_work_rejects_old_branch_dispatch_and_publishes_the_new_goal() {
    struct Parallel(Arc<Notify>, Arc<Notify>);
    #[async_trait]
    impl ManagedTask for Parallel {
        async fn step(&self, step: Step) -> Result<Next, String> {
            if step.version == 0 {
                let a = step.clone();
                let b = step.clone();
                let primary = async {
                    self.0.notify_one();
                    a.wait_until_invalidated().await?;
                    assert!(a.reserve("late-primary", &json!({})).await.is_err());
                    Ok::<_, String>(())
                };
                let sibling = async {
                    self.1.notify_one();
                    b.wait_until_invalidated().await?;
                    assert!(b.reserve("late-sibling", &json!({})).await.is_err());
                    Ok::<_, String>(())
                };
                tokio::try_join!(primary, sibling)?;
                return Ok(Next::Done("obsolete".into()));
            }
            assert_eq!(step.instructions, ["new goal"]);
            Ok(Next::Done("new goal applied".into()))
        }
    }
    use lc_agents::durable::RunEventKind;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let left = Arc::new(Notify::new());
    let right = Arc::new(Notify::new());
    let task = || Parallel(left.clone(), right.clone());
    let worker = open(dir.path().join("parallel.db"), task()).unwrap();
    let controller = open(dir.path().join("parallel.db"), task()).unwrap();
    controller
        .submit_with_id("job".into(), "initial".into())
        .await
        .unwrap();
    let active = tokio::spawn(async move { worker.process_one().await });
    tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(left.notified(), right.notified());
    })
    .await
    .unwrap();
    let receipt = controller
        .command(
            "job",
            None,
            Command {
                id: "edit".into(),
                expected: 0,
                action: Action::Revise {
                    text: "new goal".into(),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(receipt.version, 1);
    tokio::time::timeout(Duration::from_secs(10), active)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    controller.process_one().await.unwrap();
    let outcomes: Vec<_> = controller
        .events("job")
        .await
        .unwrap()
        .into_iter()
        .filter_map(|e| match e.event {
            RunEventKind::RunFinished { output, .. } => Some(output),
            _ => None,
        })
        .collect();
    assert_eq!(outcomes, ["new goal applied"]);
}
