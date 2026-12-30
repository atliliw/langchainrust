#![cfg(feature = "managed")]
use async_trait::async_trait;
use lc_runtime::managed::{open, Hint, ManagedTask, Next, Step, Wait};
use lc_runtime::quality::WaitEvent;
use serde_json::json;
use std::time::Duration;

struct Reconcile;
#[async_trait]
impl ManagedTask for Reconcile {
    async fn step(&self, s: Step) -> Result<Next, String> {
        if s.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::event(
                "ledger",
                "result",
                60_000,
                json!("pending"),
            )));
        }
        s.record_poll().await?;
        s.record_model_cost(7).await?;
        s.record_ledger(1, 2, Some(6)).await?;
        Err("unexpected duplicate and overspend".into())
    }
}

#[tokio::test]
async fn replay_separates_operator_hold_and_duplicate_delivery_from_external_delay() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("wait.db");
    let run = open(&path, Reconcile).unwrap();
    let id = run.submit("invoice".into()).await.unwrap();
    run.process_one().await.unwrap();
    run.pause(&id).await.unwrap();
    let h = Hint {
        run: id.clone(),
        generation: 1,
        id: "r1".into(),
        source: "ledger".into(),
        key: "result".into(),
        at_ms: 42,
    };
    assert!(run.notify_hint(None, h.clone()).await.unwrap());
    for _ in 0..3 {
        assert!(!run.notify_hint(None, h.clone()).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(60)).await;
    run.resume(&id).await.unwrap();
    run.process_one().await.unwrap();
    let replay = open(path, Reconcile).unwrap();
    let timeline = replay.wait_timeline(&id, None, 1).await.unwrap().unwrap();
    assert_eq!(timeline.key.0, id);
    assert!(timeline
        .events
        .iter()
        .any(|e| e.2 == WaitEvent::Notification && e.1 == Some(42)));
    assert!(timeline.events.iter().any(|e| e.2 == WaitEvent::Failed));
    let row = timeline.measure_recorded().unwrap();
    assert!(row.pause_ms >= 40, "{row:?}");
    assert_eq!(
        (row.duplicate_notifications, row.polls, row.calls, row.cost),
        (3, 1, 1, 7)
    );
    assert!(row.ledger_checked);
    assert_eq!(row.duplicate_operations, 1);
    assert!(row.blockers.iter().any(|b| b.contains("budget exceeded")));
    let counters = run.managed_metrics().unwrap().render(0);
    for metric in [
        "duplicate_notifications_total 3",
        "model_cost_total 7",
        "blocked_total 1",
        "ledger_checked_total 1",
    ] {
        assert!(counters.contains(metric), "{counters}");
    }
    assert!(replay
        .managed_metrics()
        .unwrap()
        .render(0)
        .contains("lc_wait_samples_total 0"));
}

// Same missing notification, two transient reads and one successful read.
// Both paths use the same poll floor; the comparison is not a speed assertion.
fn query(index: usize) -> Option<&'static str> {
    (index == 3).then_some("verified")
}
struct Script;
#[async_trait]
impl ManagedTask for Script {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        let index = ctx.checkpoint.as_u64().unwrap_or_default() as usize;
        if index > 0 {
            ctx.record_poll().await?;
            if let Some(output) = query(index) {
                return Ok(Next::Done(output.into()));
            }
        }
        if index >= 3 {
            return Err("read budget exhausted".into());
        }
        Ok(Next::Wait(Wait::timer(20, json!(index + 1))))
    }
}
#[tokio::test]
async fn same_missing_signal_script_manual_and_managed() {
    use std::{sync::Arc, time::Instant};
    let start = Instant::now();
    let mut manual = None;
    let mut queries = 0;
    for i in 1..=3 {
        tokio::time::sleep(Duration::from_millis(20)).await;
        queries += 1;
        manual = query(i);
        if manual.is_some() {
            break;
        }
    }
    let manual_elapsed = start.elapsed();
    let dir = tempfile::tempdir().unwrap();
    let run = Arc::new(open(dir.path().join("script.db"), Script).unwrap());
    let start = Instant::now();
    let id = run.submit("check".into()).await.unwrap();
    let worker = run.clone().spawn_worker();
    run.wait_for_terminal(&id, None, Duration::from_secs(20))
        .await
        .unwrap();
    worker.abort();
    let elapsed = start.elapsed();
    assert_eq!(
        run.progress(&id).await.unwrap().unwrap().output.as_deref(),
        manual
    );
    let mut polls = 0;
    let mut calls = 0;
    for generation in 1..=3 {
        let sample = run
            .wait_timeline(&id, None, generation)
            .await
            .unwrap()
            .unwrap()
            .measure_recorded()
            .unwrap();
        assert!(!sample.ledger_checked);
        polls += sample.polls;
        calls += sample.calls;
    }
    assert_eq!((polls, calls), (queries, 0));
    println!("manual host polls={queries} managed host polls=0 remote reads={polls} each model calls={calls} manual={manual_elapsed:?} managed={elapsed:?}");
}
