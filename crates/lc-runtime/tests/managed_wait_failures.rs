#![cfg(feature = "managed")]
use async_trait::async_trait;
use lc_agents::durable::RunEventKind;
use lc_runtime::{managed::*, quality::WaitEvent};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

#[derive(Clone, Default)]
struct Probe {
    calls: Arc<AtomicUsize>,
    sends: Arc<AtomicUsize>,
}
#[async_trait]
impl ManagedTask for Probe {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if ctx.input == "timeline" {
            if ctx.checkpoint.is_null() {
                return Ok(Next::Wait(Wait::timer(0, json!("restored"))));
            }
            ctx.record_model_cost(33).await?;
        }
        if ctx.input.starts_with("pending") {
            match ctx.reserve("invoice", &json!("a")).await? {
                Permit::Send => {
                    self.sends.fetch_add(1, Ordering::Relaxed);
                }
                Permit::Confirmed(receipt) => {
                    assert_eq!(receipt, json!("verified"));
                    return Ok(Next::Done("ok".into()));
                }
                Permit::Unknown => return Err("unresolved send".into()),
            }
        }
        let wait = match ctx.input.as_str() {
            "question" => Wait::question("key", json!("waiting")),
            "large" | "pending-large" => Wait::question("review", json!("a".repeat(1_000_000))),
            "pending-oversize" => Wait::timer(10, json!("x".repeat(1_048_576))),
            "deep" => Wait::question(
                "review",
                (0..130).fold(Value::Null, |v, _| Value::Array(vec![v])),
            ),
            _ => Wait::question("", json!("invalid")),
        };
        Ok(Next::Wait(wait))
    }
}

async fn append_instructions(s: &lc_runtime::runs::RunService, id: &str) {
    for i in 0..18 {
        s.command(
            id,
            None,
            Command {
                id: format!("c{i}"),
                expected: i,
                action: Action::Append {
                    text: "z".repeat(64_000),
                },
            },
        )
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn combined_checkpoint_limit_fails_once_instead_of_replaying_expired_leases() {
    check_combined_checkpoint_limit(Duration::from_secs(2)).await;
}

#[tokio::test]
#[ignore = "500 ms lease requires a host that can admit the initial claim in 500 ms"]
async fn combined_checkpoint_limit_short_lease_stress() {
    check_combined_checkpoint_limit(Duration::from_millis(500)).await;
}

async fn check_combined_checkpoint_limit(lease: Duration) {
    let d = tempfile::tempdir().unwrap();
    let probe = Probe::default();
    let connect = || {
        open(d.path().join("db"), probe.clone())
            .unwrap()
            .with_lease(lease)
    };
    let s = connect();
    let id = s.submit("large".into()).await.unwrap();
    append_instructions(&s, &id).await;
    let result = s.process_one().await;
    let view = s.managed_view(&id, None).await.unwrap();
    assert!(
        result.is_ok(),
        "result={result:?}, state={view:?}, starts={}",
        probe.calls.load(Ordering::Relaxed)
    );
    assert_eq!(result.unwrap().as_deref(), Some(id.as_str()));
    assert_eq!(s.managed_view(&id, None).await.unwrap().status, "completed");
    assert!(
        matches!(&s.events(&id).await.unwrap().last().unwrap().event,RunEventKind::RunFailed{error} if error.contains("2 MiB"))
    );
    drop(s);
    tokio::time::sleep(lease + Duration::from_millis(150)).await;
    let s = connect();
    s.recover_unfinished().await.unwrap();
    assert!(s.process_one().await.unwrap().is_none());
    assert_eq!(probe.calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn invalid_wait_never_bypasses_reconciliation() {
    let d = tempfile::tempdir().unwrap();
    let probe = Probe::default();
    let connect = || open(d.path().join("db"), probe.clone()).unwrap();
    for (index, mode) in ["pending", "pending-oversize", "pending-large"]
        .into_iter()
        .enumerate()
    {
        let s = connect();
        let id = s.submit(mode.into()).await.unwrap();
        if mode == "pending-large" {
            append_instructions(&s, &id).await;
        }
        s.process_one().await.unwrap();
        drop(s);
        let s = connect();
        let view = s.managed_view(&id, None).await.unwrap();
        assert_eq!(view.status, "paused");
        assert!(view.verifying && view.held);
        assert_eq!(view.unresolved_operations, ["invoice"]);
        assert!(s.resume(&id).await.is_err());
        assert!(s.process_one().await.unwrap().is_none());
        assert!(!s.events(&id).await.unwrap().iter().any(|e| matches!(
            e.event,
            RunEventKind::RunFailed { .. } | RunEventKind::RunFinished { .. }
        )));
        s.confirm_operation(&id, None, "invoice", json!("verified"))
            .await
            .unwrap();
        s.resume(&id).await.unwrap();
        s.process_one().await.unwrap();
        assert_eq!(
            s.progress(&id).await.unwrap().unwrap().output.as_deref(),
            Some("ok")
        );
        assert_eq!(probe.sends.load(Ordering::Relaxed), index + 1);
    }
}

#[tokio::test]
async fn invalid_continuation_preserves_billing_and_records_failure_on_replay() {
    let d = tempfile::tempdir().unwrap();
    let s = open(d.path().join("db"), Probe::default()).unwrap();
    let id = s.submit("timeline".into()).await.unwrap();
    s.process_one().await.unwrap();
    s.process_one().await.unwrap();
    assert!(matches!(
        s.events(&id).await.unwrap().last().unwrap().event,
        RunEventKind::RunFailed { .. }
    ));
    assert!(s
        .managed_metrics()
        .unwrap()
        .render(0)
        .contains("lc_wait_blocked_total 1"));
    drop(s);
    let s = open(d.path().join("db"), Probe::default()).unwrap();
    let t = s.wait_timeline(&id, None, 1).await.unwrap().unwrap();
    assert!(t.events.iter().any(|e| e.2 == WaitEvent::Failed));
    let metrics = t.measure_recorded().unwrap();
    assert_eq!((metrics.calls, metrics.cost), (1, 33));
    assert!(metrics.blockers.iter().any(|e| e == "continuation failed"));
    assert!(s.wait_timeline(&id, None, 2).await.unwrap().is_none());
}

#[tokio::test]
async fn unreadable_nested_wait_is_never_committed() {
    let d = tempfile::tempdir().unwrap();
    let s = open(d.path().join("db"), Probe::default()).unwrap();
    let id = s.submit("deep".into()).await.unwrap();
    s.process_one().await.unwrap();
    assert_eq!(s.managed_view(&id, None).await.unwrap().status, "completed");
    assert!(
        matches!(&s.events(&id).await.unwrap().last().unwrap().event,RunEventKind::RunFailed{error} if error.contains("unreadable"))
    );
}

#[tokio::test]
async fn rejected_nested_answer_leaves_original_question_usable() {
    let d = tempfile::tempdir().unwrap();
    let s = open(d.path().join("db"), Probe::default()).unwrap();
    let id = s.submit("question".into()).await.unwrap();
    s.process_one().await.unwrap();
    let answer = |value| Command {
        id: "answer".into(),
        expected: 0,
        action: Action::Answer {
            generation: 1,
            key: "key".into(),
            value,
        },
    };
    let deep = (0..130).fold(Value::Null, |v, _| Value::Array(vec![v]));
    assert!(s.command(&id, None, answer(deep)).await.is_err());
    let view = s.managed_view(&id, None).await.unwrap();
    assert_eq!(view.version, 0);
    assert_eq!(view.key.as_deref(), Some("key"));
    s.command(&id, None, answer(json!("ok"))).await.unwrap();
}
