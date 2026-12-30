#![cfg(feature = "managed")]

use async_trait::async_trait;
use lc_agents::durable::RunEventKind;
use lc_core::Principal;
use lc_runtime::managed::{
    open, open_versioned, Action, Command, ManagedTask, MissedRuns, Next, ScheduleSpec, Step, Wait,
};
use serde_json::json;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tempfile::tempdir;

struct Echo {
    version: &'static str,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl ManagedTask for Echo {
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        Ok(Some(self.version.to_owned()))
    }

    async fn step(&self, step: Step) -> Result<Next, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if step.input == "review" && step.checkpoint.is_null() {
            Ok(Next::Wait(Wait::question("approved", json!(self.version))))
        } else {
            Ok(Next::Done(format!("{}:{}", self.version, step.input)))
        }
    }
}

fn echo(version: &'static str, calls: &Arc<AtomicUsize>) -> Echo {
    Echo {
        version,
        calls: Arc::clone(calls),
    }
}

#[tokio::test]
async fn schedule_admission_is_atomic_between_workers_and_does_not_move_ownership() {
    let dir = tempdir().unwrap();
    let db = dir.path().join("schedules.db");
    let calls = Arc::new(AtomicUsize::new(0));
    let connect = || {
        open(&db, echo("baseline", &calls))
            .unwrap()
            .with_multi_tenant(true)
    };
    let first = connect();
    let second = connect();
    let owner = Principal::new("tenant", "owner");
    let other = Principal::new("tenant", "other");
    let spec = ScheduleSpec {
        id: "summary".into(),
        input: "reports".into(),
        first_at_ms: 1,
        period_ms: None,
        missed: MissedRuns::Latest,
    };
    assert!(first.put_schedule(None, spec.clone(), None).await.is_err());
    let item = first
        .put_schedule(Some(&owner), spec.clone(), None)
        .await
        .unwrap();
    first
        .set_schedule_paused(Some(&owner), "summary", item.revision, true)
        .await
        .unwrap();
    assert_eq!(first.process_one().await.unwrap(), None);
    assert!(second
        .schedule(Some(&other), "summary")
        .await
        .unwrap()
        .is_none());
    let resumed = second
        .set_schedule_paused(Some(&owner), "summary", 1, false)
        .await
        .unwrap();
    let (a, b) = tokio::join!(first.process_one(), second.process_one());
    let id = match (a.unwrap(), b.unwrap()) {
        (Some(id), None) | (None, Some(id)) => id,
        result => panic!("unexpected admissions: {result:?}"),
    };
    let saved = second
        .schedule(Some(&owner), "summary")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(saved.last_run_id.as_deref(), Some(id.as_str()));
    assert_eq!(saved.next_at_ms, None);
    let events = second.events_as(&id, Some(&owner)).await.unwrap();
    assert!(
        matches!(&events.last().unwrap().event, RunEventKind::RunFinished { output, .. } if output == "baseline:reports")
    );
    assert!(second.events_as(&id, Some(&other)).await.is_err());
    assert!(first
        .put_schedule(Some(&owner), spec.clone(), Some(0))
        .await
        .is_err());
    first
        .put_schedule(Some(&owner), spec, Some(resumed.revision))
        .await
        .unwrap();
    let reopened = connect();
    assert_eq!(reopened.process_one().await.unwrap(), None);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn new_worker_leaves_waiting_old_run_to_its_definition_and_rollback_can_resume_it() {
    let dir = tempdir().unwrap();
    let db = dir.path().join("versions.db");
    let old_calls = Arc::new(AtomicUsize::new(0));
    let new_calls = Arc::new(AtomicUsize::new(0));
    let v1 = || open_versioned(&db, echo("v1", &old_calls), "review", "v1", 12).unwrap();
    let v2 = || open_versioned(&db, echo("v2", &new_calls), "review", "v2", 12).unwrap();
    let first = v1();
    let id = first.submit("review".into()).await.unwrap();
    assert_eq!(first.process_one().await.unwrap(), Some(id.clone()));
    let generation = first.managed_view(&id, None).await.unwrap().generation;
    drop(first);
    let new = v2();
    let other = new.submit("new work".into()).await.unwrap();
    assert_eq!(new.process_one().await.unwrap(), Some(other.clone()));
    assert_eq!(
        new.run_definition_version(&id, None)
            .await
            .unwrap()
            .as_deref(),
        Some("v1")
    );
    assert_eq!(
        new.run_definition_version(&other, None)
            .await
            .unwrap()
            .as_deref(),
        Some("v2")
    );
    let answer = Command {
        id: "answer".into(),
        expected: 0,
        action: Action::Answer {
            generation,
            key: "approved".into(),
            value: json!(true),
        },
    };
    assert!(new.command(&id, None, answer.clone()).await.is_err());
    let old = v1();
    old.command(&id, None, answer).await.unwrap();
    assert_eq!(new.process_one().await.unwrap(), None);
    assert_eq!(old.process_one().await.unwrap(), Some(id.clone()));
    assert_eq!(old_calls.load(Ordering::Relaxed), 2);
    assert_eq!(new_calls.load(Ordering::Relaxed), 1);
    assert!(open_versioned(&db, echo("v2", &new_calls), "review", "v1", 12).is_err());
    assert!(open(&db, echo("v1", &old_calls)).is_err());
}

#[tokio::test]
async fn queue_admission_keeps_owner_and_inbox_in_one_transaction() {
    use lc_runtime::managed::open_with_capacity;
    let dir = tempdir().unwrap();
    let db = dir.path().join("admission.db");
    let calls = Arc::new(AtomicUsize::new(0));
    let first = open_with_capacity(&db, echo("baseline", &calls), 1).unwrap();
    let second = open_with_capacity(&db, echo("baseline", &calls), 1).unwrap();
    let owner = Principal::new("tenant", "owner");
    let other = Principal::new("tenant", "other");
    let (a, b) = tokio::join!(
        first.submit_with_id_as(&owner, "shared".into(), "task".into()),
        second.submit_with_id_as(&other, "shared".into(), "task".into()),
    );
    assert_ne!(a.is_ok(), b.is_ok());
    let (winner, loser) = if a.is_ok() {
        (&owner, &other)
    } else {
        (&other, &owner)
    };
    assert_eq!(
        first.run_ownership("shared").await.unwrap(),
        Some(winner.ownership())
    );
    assert!(first.events_as("shared", Some(loser)).await.is_err());
    assert!(second
        .submit_with_id_as(winner, "overflow".into(), "task".into())
        .await
        .is_err());
    assert_eq!(second.run_ownership("overflow").await.unwrap(), None);
    assert!(!second
        .journal()
        .list_runs()
        .await
        .unwrap()
        .iter()
        .any(|r| r.run_id == "overflow"));
    assert_eq!(
        second.process_one().await.unwrap().as_deref(),
        Some("shared")
    );
    first
        .submit_with_id("anonymous".into(), "task".into())
        .await
        .unwrap();
    let queued = second.journal().list_runs().await.unwrap();
    assert!(queued.iter().any(|r| r.run_id == "anonymous"));
}

#[tokio::test]
async fn adopting_an_unversioned_database_keeps_its_wait_and_rejects_old_admission() {
    use lc_runtime::managed::{adopt_unversioned, open_with_capacity};
    let dir = tempdir().unwrap();
    let db = dir.path().join("adopt.db");
    let calls = Arc::new(AtomicUsize::new(0));
    let stale = open_with_capacity(&db, echo("baseline", &calls), 4).unwrap();
    let schedule = ScheduleSpec {
        id: "daily".into(),
        input: "scheduled".into(),
        first_at_ms: i64::MAX as u64,
        period_ms: None,
        missed: MissedRuns::Latest,
    };
    stale
        .put_schedule(None, schedule.clone(), None)
        .await
        .unwrap();
    let id = stale.submit("review".into()).await.unwrap();
    assert_eq!(
        stale.process_one().await.unwrap().as_deref(),
        Some(id.as_str())
    );
    assert!(open_versioned(&db, echo("baseline", &calls), "review", "v1", 4).is_err());
    let converted = adopt_unversioned(&db, echo("baseline", &calls), "review", "v1", 4).unwrap();
    assert_eq!(
        converted
            .run_definition_version(&id, None)
            .await
            .unwrap()
            .as_deref(),
        Some("v1")
    );
    assert!(stale.submit("bad".into()).await.is_err());
    assert!(stale.put_schedule(None, schedule, Some(0)).await.is_err());
    assert_eq!(
        converted
            .schedule(None, "daily")
            .await
            .unwrap()
            .unwrap()
            .definition_version
            .as_deref(),
        Some("v1")
    );
    let generation = converted.managed_view(&id, None).await.unwrap().generation;
    converted
        .command(
            &id,
            None,
            Command {
                id: "resume".into(),
                expected: 0,
                action: Action::Answer {
                    generation,
                    key: "approved".into(),
                    value: json!("go"),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(
        converted.process_one().await.unwrap().as_deref(),
        Some(id.as_str())
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn waiting_definition_migration_checks_owner_and_rotates_generation() {
    let dir = tempdir().unwrap();
    let db = dir.path().join("definition-migration.db");
    let calls = Arc::new(AtomicUsize::new(0));
    let first = open_versioned(&db, echo("v1", &calls), "review", "v1", 12).unwrap();
    let second = open_versioned(&db, echo("v2", &calls), "review", "v2", 12).unwrap();
    let owner = Principal::new("tenant", "reviewer");
    let other = Principal::new("tenant", "other");
    let run = first.submit_as(&owner, "review".into()).await.unwrap();
    assert_eq!(first.process_one().await.unwrap(), Some(run.clone()));
    let prior = first.managed_view(&run, Some(&owner)).await.unwrap();
    assert!(second
        .migrate_waiting_definition_as(&run, Some(&other), "v1", 0, |_| Ok(json!("unauthorized")))
        .await
        .is_err());
    let migrated = second
        .migrate_waiting_definition_as(&run, Some(&owner), "v1", 0, |checkpoint| {
            assert_eq!(*checkpoint, json!("v1"));
            Ok(json!("v2"))
        })
        .await
        .unwrap();
    assert_eq!(migrated.version, 1);
    assert!(migrated.generation > prior.generation);
    assert_eq!(
        second
            .run_definition_version(&run, Some(&owner))
            .await
            .unwrap()
            .as_deref(),
        Some("v2")
    );
    let answer = |id: &str, generation| Command {
        id: id.to_owned(),
        expected: 1,
        action: Action::Answer {
            generation,
            key: "approved".into(),
            value: json!(true),
        },
    };
    assert!(second
        .command(&run, Some(&owner), answer("stale", prior.generation))
        .await
        .is_err());
    assert!(first.process_one().await.unwrap().is_none());
    second
        .command(&run, Some(&owner), answer("fresh", migrated.generation))
        .await
        .unwrap();
    assert_eq!(second.process_one().await.unwrap(), Some(run.clone()));
    assert!(
        matches!(&second.events_as(&run, Some(&owner)).await.unwrap().last().unwrap().event,
        RunEventKind::RunFinished { output, .. } if output == "v2:review")
    );
}
