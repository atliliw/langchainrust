#![cfg(feature = "managed")]

use async_trait::async_trait;
use lc_agents::durable::{RunEventDraft, RunEventKind, RunJournal, SqliteRunJournal};
use lc_runtime::{
    evidence::{EvidenceCheck, EvidenceConclusion},
    managed::{open, Action, Command, ManagedTask, Next, Step, Wait},
    quality::{Criterion, EvidenceWindow, Observation},
};
use serde_json::json;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct Review;
#[async_trait]
impl ManagedTask for Review {
    async fn step(&self, s: Step) -> Result<Next, String> {
        if s.checkpoint.is_null() {
            let wait = Wait::timer(600_000, json!("first"));
            return Ok(Next::Wait(if s.input == "expired" {
                wait.until(1)
            } else {
                wait
            }));
        }
        if s.expired || s.instructions != ["new goal"] {
            return Err("stale goal".into());
        }
        Ok(Next::Done("checked".into()))
    }
    async fn completion_evidence(
        &self,
        s: &Step,
        _: &str,
    ) -> Result<Option<EvidenceWindow>, String> {
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let rule = Criterion {
            id: "invoice".into(),
            verifier: "v1".into(),
            source: "orders".into(),
            resource: "snapshot-2".into(),
            required: true,
            ttl_ms: 60_000,
        };
        let mut window =
            EvidenceWindow::new(&s.run_id, s.version, at + 60_000, vec![rule.clone()])?;
        if s.input != "missing" {
            window.record(
                &s.run_id,
                Observation {
                    revision: s.version,
                    at_ms: at,
                    criterion: rule,
                    check: EvidenceCheck::passed("invoice", "v1", "snapshot-2")
                        .with_evidence("ledger/42"),
                },
                at,
            )?;
        }
        Ok(Some(window))
    }
}
fn revise(expected: u64) -> Command {
    Command {
        id: "edit".into(),
        expected,
        action: Action::Revise {
            text: "new goal".into(),
        },
    }
}

#[tokio::test]
async fn recovery_never_adopts_an_unmanaged_journal_append_after_open() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("queue.db");
    let older = SqliteRunJournal::new(&path).unwrap();
    let service = open(&path, Review).unwrap();
    older
        .append(RunEventDraft::new(
            "orphan",
            "orphan",
            None,
            RunEventKind::RunStarted {
                input: "unmanaged".into(),
                agent: None,
                fork_of: None,
            },
        ))
        .await
        .unwrap();
    assert_eq!(service.recover_unfinished().await.unwrap(), 0);
    assert!(service.process_one().await.unwrap().is_none());
    assert_eq!(service.events("orphan").await.unwrap().len(), 1);
    let good = service.submit("valid".into()).await.unwrap();
    let page = service
        .inbox_as(None, lc_runtime::runs::InboxFilter::All, None, 20)
        .await
        .unwrap();
    assert_eq!(page.entries.len(), 1);
    assert_eq!(page.entries[0].cursor.run_id, good);
    assert_eq!(service.process_one().await.unwrap(), Some(good));
}

#[tokio::test]
async fn revision_wakes_timer_and_reports_survive_restart() {
    let d = tempfile::tempdir().unwrap();
    let connect = || {
        open(d.path().join("queue.db"), Review)
            .unwrap()
            .with_multi_tenant(true)
    };
    let owner = lc_core::Principal::new("shop", "operator");
    let other = lc_core::Principal::new("other", "operator");
    for (id, expected) in [
        ("found", EvidenceConclusion::Verified),
        ("missing", EvidenceConclusion::Unverifiable),
    ] {
        let s = connect();
        s.submit_with_id_as(&owner, id.into(), id.into())
            .await
            .unwrap();
        s.process_one().await.unwrap();
        assert!(s.process_one().await.unwrap().is_none());
        s.command(id, Some(&owner), revise(0)).await.unwrap();
        drop(s);
        let s = connect();
        assert_eq!(s.process_one().await.unwrap().as_deref(), Some(id));
        drop(s);
        let s = connect();
        let report = s
            .evidence_report_as(id, Some(&owner))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(report.conclusion, expected);
        assert!(s
            .save_evidence_report_as(&report, Some(&owner))
            .await
            .is_err());
        assert_eq!(report.target_version, "goal/1");
        if id == "found" {
            assert!(report.checks[0]
                .evidence_refs
                .iter()
                .any(|r| r == "ledger/42"));
        }
        assert!(s.evidence_report_as(id, Some(&other)).await.is_err());
        let trace = s.trace_as(id, Some(&owner)).await.unwrap().unwrap();
        assert_eq!(trace.conclusion, Some(expected));
        assert!(trace
            .entries
            .iter()
            .any(|e| e.summary.contains("Revised(1)")));
        assert!(s.trace_as(id, Some(&other)).await.is_err());
        assert!(s.process_one().await.unwrap().is_none());
    }
}

#[tokio::test]
async fn revision_does_not_release_manual_pause() {
    let d = tempfile::tempdir().unwrap();
    let service = open(d.path().join("manual.db"), Review).unwrap();
    let id = service.submit("found".into()).await.unwrap();
    service.process_one().await.unwrap();
    service.pause(&id).await.unwrap();
    service.command(&id, None, revise(1)).await.unwrap();
    assert!(service.process_one().await.unwrap().is_none());
    service.resume(&id).await.unwrap();
    assert_eq!(service.process_one().await.unwrap(), Some(id.clone()));
    assert_eq!(
        service
            .evidence_report(&id)
            .await
            .unwrap()
            .unwrap()
            .conclusion,
        EvidenceConclusion::Verified
    );
}

#[tokio::test]
async fn interrupted_wait_and_wake_are_recovered_exactly_once() {
    const DIR: &str = "LC_MANAGED_PUBLICATION_CHILD_DB";
    if let Some(path) = std::env::var_os(DIR) {
        let path = std::path::PathBuf::from(path);
        let service = open(&path, Review).unwrap();
        let stage = std::env::var("LC_MANAGED_STAGE").unwrap();
        match stage.as_str() {
            "enqueue" => {
                service
                    .submit_with_id("job".into(), "found".into())
                    .await
                    .unwrap();
            }
            "wait" => {
                assert!(service.process_one().await.unwrap().is_some());
            }
            "wake" => {
                service.command("job", None, revise(0)).await.unwrap();
            }
            _ => panic!("unknown stage"),
        }
        std::fs::write(path.with_extension(stage), b"committed").unwrap();
        std::thread::sleep(Duration::from_secs(40));
        panic!("parent did not terminate worker");
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("restart.db");
    for stage in ["enqueue", "wait", "wake"] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "interrupted_wait_and_wake_are_recovered_exactly_once",
            ])
            .env(DIR, &path)
            .env("LC_MANAGED_STAGE", stage)
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        while !path.with_extension(stage).exists() {
            assert!(
                child.try_wait().unwrap().is_none(),
                "worker exited before {stage}"
            );
            if start.elapsed() > Duration::from_secs(30) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("worker timed out during {stage}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        child.kill().unwrap();
        assert!(!child.wait().unwrap().success());
        if stage == "enqueue" {
            continue;
        }
        let service = open(&path, Review)
            .unwrap()
            .with_lease(Duration::from_secs(10));
        service.recover_unfinished().await.unwrap();
        if stage == "wait" {
            assert!(service.process_one().await.unwrap().is_none())
        } else {
            assert_eq!(service.process_one().await.unwrap().as_deref(), Some("job"));
            assert!(service.process_one().await.unwrap().is_none());
            assert_eq!(
                service
                    .events("job")
                    .await
                    .unwrap()
                    .iter()
                    .filter(|e| matches!(e.event, RunEventKind::RunFinished { .. }))
                    .count(),
                1
            );
        }
    }
}

#[tokio::test]
async fn already_ready_timer_cannot_expire_revised_goal() {
    let d = tempfile::tempdir().unwrap();
    let service = open(d.path().join("expired.db"), Review).unwrap();
    let id = service.submit("expired".into()).await.unwrap();
    service.process_one().await.unwrap();
    service.command(&id, None, revise(0)).await.unwrap();
    assert_eq!(service.recover_unfinished().await.unwrap(), 0);
    assert_eq!(service.process_one().await.unwrap(), Some(id.clone()));
    assert_eq!(
        service
            .evidence_report(&id)
            .await
            .unwrap()
            .unwrap()
            .conclusion,
        EvidenceConclusion::Verified
    );
}

#[tokio::test]
async fn http_client_reconnects_to_an_applied_control_and_committed_report() {
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use lc_runtime::runs::{router, RunService};
    use std::sync::Arc;
    use tower::ServiceExt;

    async fn request(
        service: Arc<RunService>,
        method: &str,
        path: &str,
        json: Option<serde_json::Value>,
    ) -> String {
        let body = json.map_or_else(Body::empty, |value| Body::from(value.to_string()));
        let response = router(service)
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("authorization", "Bearer test-hub")
                    .header("content-type", "application/json")
                    .body(body)
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = String::from_utf8(
            to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(
            status == StatusCode::OK
                || status == StatusCode::ACCEPTED
                || status == StatusCode::CREATED,
            "{status} {body}"
        );
        body
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("client.sqlite");
    let owner = lc_core::Principal::new("demo", "hub");
    let connect = || {
        Arc::new(
            open(&path, Review)
                .unwrap()
                .with_multi_tenant(true)
                .with_principal("test-hub", owner.clone()),
        )
    };
    let api = connect();
    request(
        api.clone(),
        "POST",
        "/v1/runs",
        Some(json!({"input":"found","run_id":"job"})),
    )
    .await;
    api.process_one().await.unwrap();
    let before = api
        .progress_as("job", Some(&owner))
        .await
        .unwrap()
        .unwrap()
        .last_seq
        .unwrap();
    let receipt: lc_runtime::managed::Receipt = serde_json::from_str(
        &request(
            api.clone(),
            "POST",
            "/v1/runs/job/control",
            Some(serde_json::to_value(revise(0)).unwrap()),
        )
        .await,
    )
    .unwrap();
    assert_eq!(receipt.version, 1);
    assert_eq!(receipt.status, "accepted");
    drop(api);

    let api = connect();
    assert_eq!(api.process_one().await.unwrap().as_deref(), Some("job"));
    let stream = request(
        api.clone(),
        "GET",
        &format!("/v1/runs/job/events/stream?format=ag_ui&after={before}"),
        None,
    )
    .await;
    assert!(stream.contains("managed_control_observed"));
    assert!(stream.contains("RUN_FINISHED"));
    assert!(!stream.contains("RUN_STARTED"));
    let view: lc_runtime::managed::View =
        serde_json::from_str(&request(api.clone(), "GET", "/v1/runs/job/control", None).await)
            .unwrap();
    assert_eq!(view.applied, 1);
    assert_eq!(view.receipts[0].status, "observed");
    let report: lc_runtime::evidence::EvidenceReport =
        serde_json::from_str(&request(api, "GET", "/v1/runs/job/report", None).await).unwrap();
    assert_eq!(report.conclusion, EvidenceConclusion::Verified);
}
