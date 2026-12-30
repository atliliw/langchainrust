#![cfg(feature = "managed")]

use async_trait::async_trait;
use lc_agents::durable::RunEventKind;
use lc_runtime::{
    managed::*,
    progress::HandoffRecord,
    quality::{RecoveredContext, RecoveryInput},
};
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tokio::{sync::Notify, time::timeout};

#[derive(Clone, Default)]
struct Probe {
    path: PathBuf,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ManagedTask for Probe {
    async fn cancel_remote(&self, _: &str, _: Option<&str>) -> Result<String, String> {
        self.entered.notify_one();
        self.release.notified().await;
        Ok("cancelled".into())
    }

    async fn recover_context(&self, c: &Step) -> Result<Option<RecoveredContext>, String> {
        if c.input != "saved" {
            return Ok(None);
        }
        let saved: HandoffRecord =
            serde_json::from_slice(&std::fs::read(&self.path).unwrap()).unwrap();
        let position = saved.source_last_seq.unwrap();
        assert!(position < c.journal_seq);
        let recover = |record: &HandoffRecord| {
            c.recover(
                RecoveryInput {
                    run_id: &c.run_id,
                    handoff_version: saved.version,
                    journal_seq: c.journal_seq,
                    goal: "saved",
                    revision: c.version,
                    constraints: &[],
                    unresolved: &[],
                    required: &[],
                    max_bytes: 4096,
                },
                record,
                |_| None,
                str::to_owned,
            )
        };
        let mut forged = saved.clone();
        forged.source_event_count -= 1;
        assert!(recover(&forged).is_err());
        forged.source_last_seq = Some(0);
        forged.source_event_count = 1;
        assert!(recover(&forged).is_err());
        forged.source_last_seq = Some(c.journal_seq + 1);
        forged.source_event_count = c.journal_seq as usize + 2;
        assert!(recover(&forged).is_err());
        let context = recover(&saved).map_err(|e| e.to_string())?;
        let input: Value = serde_json::from_str(&context.context).unwrap();
        assert_eq!(input["snapshot"]["seq"], position);
        Ok(Some(context))
    }

    async fn step(&self, c: Step) -> Result<Next, String> {
        if c.input == "revise" {
            let pending = c.unresolved_operations().await?;
            let parameters = json!({"order":"A"});
            if c.version == 0 {
                assert!(pending.is_empty());
                assert_eq!(c.reserve("pay-1", &parameters).await?, Permit::Send);
                self.entered.notify_one();
                self.release.notified().await;
            } else {
                assert_eq!(pending, ["pay-1"]);
                assert_eq!(c.reserve("pay-1", &parameters).await?, Permit::Unknown);
                // A different operation key does not erase the preceding debt.
                assert_eq!(c.reserve("pay-2", &parameters).await?, Permit::Send);
            }
            return Ok(Next::Done("payment".into()));
        }
        if c.checkpoint.is_null() {
            return Ok(Next::Wait(if c.input == "saved" {
                Wait::timer(0, json!(1))
            } else {
                Wait::question("q", json!(1))
            }));
        }
        if c.input == "saved" {
            assert!(c.recovered.is_some());
        } else {
            assert_eq!(c.answer, Some(Value::Null));
            assert_eq!(c.answer_key.as_deref(), Some("q"));
        }
        Ok(Next::Done("done".into()))
    }
}

fn command(action: Action) -> Command {
    Command {
        id: "control".into(),
        expected: 0,
        action,
    }
}

#[tokio::test]
async fn restart_accepts_only_scheduling_growth_after_the_saved_handoff() {
    for edit in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let task = Probe {
            path: dir.path().join("handoff"),
            ..Probe::default()
        };
        let connect = || open(dir.path().join("db"), task.clone()).unwrap();
        let r = connect();
        r.submit_with_id("saved".into(), "saved".into())
            .await
            .unwrap();
        r.process_one().await.unwrap();
        let saved = r.handoff("saved", vec![]).await.unwrap().unwrap();
        std::fs::write(&task.path, serde_json::to_vec(&saved).unwrap()).unwrap();
        if edit {
            r.command(
                "saved",
                None,
                command(Action::Append {
                    text: "new goal".into(),
                }),
            )
            .await
            .unwrap();
        }
        drop(r);
        let restarted = connect();
        restarted.process_one().await.unwrap();
        let events = restarted.events("saved").await.unwrap();
        let last = &events.last().unwrap().event;
        if edit {
            assert!(
                matches!(last, RunEventKind::RunFailed { error } if error.contains("handoff")),
                "{last:?}"
            );
        } else {
            assert!(
                matches!(last, RunEventKind::RunFinished { output, .. } if output == "done"),
                "{last:?}"
            );
        }
    }
}

#[tokio::test]
async fn explicit_null_answer_is_delivered_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let connect = || open(dir.path().join("db"), Probe::default()).unwrap();
    let r = connect();
    r.submit_with_id("q".into(), "null".into()).await.unwrap();
    r.process_one().await.unwrap();
    r.pause("q").await.unwrap();
    let mut answer = command(Action::Answer {
        key: "q".into(),
        generation: 1,
        value: Value::Null,
    });
    answer.expected = r.managed_view("q", None).await.unwrap().version;
    r.command("q", None, answer).await.unwrap();
    drop(r);
    let r = connect();
    assert!(r.managed_view("q", None).await.unwrap().input_ready);
    r.resume("q").await.unwrap();
    r.process_one().await.unwrap();
    let events = r.events("q").await.unwrap();
    assert!(
        matches!(&events.last().unwrap().event, RunEventKind::RunFinished { output, .. } if output == "done")
    );
    let receipts = r.managed_view("q", None).await.unwrap().receipts;
    assert!(receipts
        .iter()
        .any(|r| r.id == "control" && r.status == "observed"));
}

#[tokio::test]
async fn blocked_remote_cancellation_leaves_the_single_worker_available() {
    let dir = tempfile::tempdir().unwrap();
    let task = Probe::default();
    let r = open(dir.path().join("db"), task.clone()).unwrap();
    r.submit_with_id("cancel".into(), "cancel".into())
        .await
        .unwrap();
    r.cancel("cancel").await.unwrap();
    r.submit_with_id("normal".into(), "normal".into())
        .await
        .unwrap();
    timeout(Duration::from_secs(5), async {
        let (_, result) = tokio::join!(task.entered.notified(), r.process_one());
        assert_eq!(result.unwrap().as_deref(), Some("normal"));
        assert_eq!(
            r.managed_view("normal", None).await.unwrap().status,
            "paused"
        );
        assert_eq!(
            r.managed_view("cancel", None)
                .await
                .unwrap()
                .remote_cancel
                .as_deref(),
            Some("pending")
        );
    })
    .await
    .expect("slow cancellation blocked normal execution");
    task.release.notify_one();
    timeout(Duration::from_secs(5), async {
        while r
            .managed_view("cancel", None)
            .await
            .unwrap()
            .remote_cancel
            .as_deref()
            != Some("cancelled")
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn changing_operation_keys_across_revisions_cannot_hide_unresolved_writes() {
    let dir = tempfile::tempdir().unwrap();
    let task = Probe::default();
    let connect = || open(dir.path().join("db"), task.clone()).unwrap();
    let r = connect();
    r.submit_with_id("a".into(), "revise".into()).await.unwrap();
    let edit = async {
        task.entered.notified().await;
        r.command(
            "a",
            None,
            command(Action::Revise {
                text: "use another channel".into(),
            }),
        )
        .await
        .unwrap();
        task.release.notify_one();
    };
    let (_, result) = timeout(Duration::from_secs(5), async {
        tokio::join!(edit, r.process_one())
    })
    .await
    .unwrap();
    result.unwrap();
    drop(r);
    let r = connect();
    r.process_one().await.unwrap();
    let view = r.managed_view("a", None).await.unwrap();
    assert!(view.verifying && view.held);
    assert_eq!(view.unresolved_operations, ["pay-1", "pay-2"]);
}
