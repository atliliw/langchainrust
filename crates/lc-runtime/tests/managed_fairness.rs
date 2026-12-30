//! Real queue, separate principals, one execution slot. No model or network.
#![cfg(feature = "managed")]
use async_trait::async_trait;
use lc_core::Principal;
use lc_runtime::managed::{open_with_capacity, ManagedTask, Next, Step, Wait};
use std::sync::{Arc, Mutex};
use std::time::Duration;

struct Tenants(Arc<Mutex<Vec<String>>>);

#[async_trait]
impl ManagedTask for Tenants {
    async fn step(&self, c: Step) -> Result<Next, String> {
        let tenant = c.tenant.as_deref().ok_or("missing tenant")?;
        self.0.lock().unwrap().push(tenant.to_string());
        if tenant == "hot" {
            return Ok(Next::Wait(Wait::timer(0, serde_json::json!(c.generation))));
        }
        Ok(Next::Done("finished".into()))
    }
}
#[tokio::test]
async fn t16_t29_hot_timer_cannot_starve_a_queued_tenant() {
    let d = tempfile::tempdir().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let s = open_with_capacity(d.path().join("shared.db"), Tenants(log.clone()), 2)
        .unwrap()
        .with_multi_tenant(true);
    let (hot, cold) = (
        Principal::new("hot", "same-name"),
        Principal::new("cold", "same-name"),
    );
    s.submit_with_id_as(&hot, "timer".into(), "poll".into())
        .await
        .unwrap();
    s.process_one().await.unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    s.submit_with_id_as(&cold, "once".into(), "finish".into())
        .await
        .unwrap();
    assert!(s
        .submit_with_id_as(&hot, "excess".into(), "too much".into())
        .await
        .is_err());
    assert!(s.managed_view("once", Some(&hot)).await.is_err());
    tokio::time::sleep(Duration::from_millis(20)).await;
    for _ in 0..2 {
        s.process_one().await.unwrap();
    }
    assert_eq!(log.lock().unwrap().as_slice(), ["hot", "cold", "hot"]);
    assert_eq!(
        s.managed_view("once", Some(&cold)).await.unwrap().status,
        "completed"
    );
    s.cancel_as("timer", Some(&hot)).await.unwrap();
    assert!(s.process_one().await.unwrap().is_none());
    s.submit_with_id_as(&cold, "after".into(), "recovered".into())
        .await
        .unwrap();
    s.process_one().await.unwrap();
    assert_eq!(
        s.managed_view("after", Some(&cold)).await.unwrap().status,
        "completed"
    );
}

#[tokio::test]
async fn backlog_does_not_own_every_slot_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let connect = || {
        open_with_capacity(dir.path().join("fair.db"), Tenants(log.clone()), 16)
            .unwrap()
            .with_multi_tenant(true)
    };
    let s = connect();
    for n in 0..8 {
        s.submit_with_id_as(
            &Principal::new("hot", "worker"),
            format!("h{n}"),
            "work".into(),
        )
        .await
        .unwrap();
    }
    s.process_one().await.unwrap();
    drop(s);
    // Recreate the earliest schema-2 preview without lane tracking.
    rusqlite::Connection::open(dir.path().join("fair.db"))
        .unwrap()
        .execute_batch(
            "DROP TRIGGER managed_lane; DROP TRIGGER managed_next_turn;
         DROP VIEW managed_ready; DROP TABLE managed_lanes;",
        )
        .unwrap();
    let s = connect();
    s.submit_with_id_as(
        &Principal::new("cold", "worker"),
        "cold-run".into(),
        "work".into(),
    )
    .await
    .unwrap();
    assert_eq!(s.process_one().await.unwrap().as_deref(), Some("cold-run"));
    assert_eq!(*log.lock().unwrap(), ["hot", "cold"]);
}
