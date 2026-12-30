//! Offline observation only. No credentials, publishing or network requests.
//! cargo run -p lc-runtime --features managed --example release_watch
use async_trait::async_trait;
use lc_agents::durable::RunEventKind;
use lc_runtime::{
    evidence::{CheckStatus, EvidenceCheck, EvidenceConclusion, ExecutionState},
    managed::*,
    quality::{Criterion, EvidenceWindow, Observation},
};
use serde_json::json;
use std::{fs, path::PathBuf, process::Command as Process, time::Duration};
const ID: &str = "observe";
const MAIN: &str = "main@0.38.0";
fn manifest() -> Vec<String> {
    (1..=24)
        .map(|i| format!("component-{i}@0.38.0"))
        .chain([MAIN.to_owned()])
        .collect()
}

fn publish_fixture(dir: &std::path::Path, visible: usize) -> std::io::Result<()> {
    let mut rows = manifest();
    if !dir.join("last").exists() {
        rows.swap(19, 24);
    }
    rows.truncate(visible);
    // Extra rows, duplicates and the previous main version cannot satisfy
    // the exact package/version manifest, even if the row count exceeds 25.
    rows.extend(["main@0.37.0".to_owned(), "component-1@0.38.0".to_owned()]);
    fs::write(dir.join("index"), rows.join("\n"))
}
struct Watch(PathBuf);
#[async_trait]
impl ManagedTask for Watch {
    async fn step(&self, c: Step) -> Result<Next, String> {
        if c.input == "short" {
            return Ok(Next::Done("independent work".into()));
        }
        let index = fs::read_to_string(self.0.join("index")).ok();
        let rows: std::collections::HashSet<_> =
            index.as_deref().unwrap_or_default().lines().collect();
        let main_visible = rows.contains(MAIN);
        let expected = manifest();
        let missing: Vec<_> = expected
            .iter()
            .filter(|id| !rows.contains(id.as_str()))
            .collect();
        let count = expected.len() - missing.len();
        let observed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let ci = fs::read_to_string(self.0.join("ci")).ok().as_deref() == Some("ok");
        let tag = fs::read_to_string(self.0.join("tag")).ok().as_deref() == Some("0.38.0");
        let install = fs::read_to_string(self.0.join("install")).ok();
        let checks = [
            ("tag", Some(tag)),
            ("ci", Some(ci)),
            ("index", index.as_ref().map(|_| missing.is_empty())),
            ("installation", install.as_deref().map(|v| v == "passed")),
        ];
        let rules: Vec<_> = checks
            .iter()
            .map(|(id, _)| Criterion {
                id: (*id).into(),
                resource: "0.38.0".into(),
                verifier: "v1".into(),
                source: "offline-fixture".into(),
                required: true,
                ttl_ms: 60_000,
            })
            .collect();
        let mut window =
            EvidenceWindow::new(&c.run_id, c.version, observed + 60_000, rules.clone())?;
        for (criterion, (_, result)) in rules.into_iter().zip(checks) {
            if let Some(ok) = result {
                let mut check = EvidenceCheck::passed(&criterion.id, "v1", "0.38.0")
                    .with_evidence(format!("fixture/{}", criterion.id));
                if !ok {
                    check.status = CheckStatus::Failed;
                }
                window.record(
                    &c.run_id,
                    Observation {
                        revision: c.version,
                        at_ms: observed,
                        criterion,
                        check,
                    },
                    observed,
                )?;
            }
        }
        let assessment = window.assess(c.version, observed, ExecutionState::Confirmed)?;
        let verified = assessment.report.conclusion == EvidenceConclusion::Verified;
        let report = json!({"source":"offline-fixture","index_available":index.is_some(),"checked_at_ms":observed,"revision":c.version,"missing":missing,"visible":count,"simulated_installation":install,"tag":tag,"ci":ci,"verified":verified,"refresh":assessment.refresh});
        println!("{report}");
        if main_visible && c.instructions.iter().any(|s| s == "notify-main") {
            let ledger = self.0.join("receipt");
            match c.reserve("main-visible", &json!("main@0.38.0")).await? {
                Permit::Send => {
                    let mut f = fs::OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&ledger)
                        .map_err(|e| e.to_string())?;
                    std::io::Write::write_all(&mut f, b"sent").map_err(|e| e.to_string())?;
                    f.sync_all().map_err(|e| e.to_string())?;
                    // Deliberately terminate between destination commit and local receipt.
                    std::process::exit(42)
                }
                Permit::Unknown => {
                    if fs::read(&ledger).ok().as_deref() != Some(b"sent") {
                        return Ok(Next::Wait(Wait::question("verify-delivery", report)));
                    }
                    c.confirm("main-visible", json!("sent")).await?;
                }
                Permit::Confirmed(_) => {}
            }
        }
        if verified {
            return Ok(Next::Done(report.to_string()));
        }
        Ok(Next::Wait(Wait::event(
            "ci",
            "build",
            if main_visible { 50 } else { 60_000 },
            report,
        )))
    }
}
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() == 1 {
        for last in [false, true] {
            let tmp = tempfile::tempdir()?;
            if last {
                fs::write(tmp.path().join("last"), "true")?;
            }
            for (phase, code) in [("first", 0), ("crash", 42), ("recover", 0)] {
                let status = Process::new(std::env::current_exe()?)
                    .arg(phase)
                    .arg(tmp.path())
                    .status()?;
                assert_eq!(status.code(), Some(code));
            }
            assert_eq!(fs::read(tmp.path().join("receipt"))?, b"sent");
            println!("Verified 25/25 simulated versions, one reminder, three processes, main last={last}.");
        }
        return Ok(());
    }
    let d = PathBuf::from(&args[2]);
    let s = open(d.join("watch.sqlite"), Watch(d.clone()))?.with_lease(Duration::from_secs(3));
    if args[1] == "first" {
        fs::write(d.join("tag"), "0.38.0")?;
        publish_fixture(&d, 17)?;
        s.submit_with_id(ID.into(), "watch".into()).await?;
        s.process_one().await?;
        assert_eq!(s.managed_view(ID, None).await?.status, "paused");
        let other = s.submit("cancel-example".into()).await?;
        s.process_one().await?;
        s.cancel(&other).await?;
        assert!(
            !s.notify_hint(
                None,
                Hint {
                    run: other.clone(),
                    source: "ci".into(),
                    key: "build".into(),
                    id: "late".into(),
                    generation: 1,
                    at_ms: 0
                }
            )
            .await?
        );
        assert_eq!(s.managed_view(&other, None).await?.status, "cancelled");
        let short = s.submit("short".into()).await?;
        assert_eq!(s.process_one().await?, Some(short));
        s.command(
            ID,
            None,
            Command {
                id: "edit".into(),
                expected: 0,
                action: Action::Append {
                    text: "notify-main".into(),
                },
            },
        )
        .await?;
    } else if args[1] == "crash" {
        fs::write(d.join("ci"), "ok")?;
        let hint = Hint {
            run: ID.into(),
            id: "ci-1".into(),
            source: "ci".into(),
            generation: 1,
            key: "build".into(),
            at_ms: 0,
        };
        assert!(s.notify_hint(None, hint.clone()).await?);
        assert!(!s.notify_hint(None, hint).await?);
        s.process_one().await?;
        assert_eq!(s.managed_view(ID, None).await?.status, "paused");
        publish_fixture(&d, if d.join("last").exists() { 25 } else { 20 })?;
        s.notify_hint(
            None,
            Hint {
                run: ID.into(),
                source: "ci".into(),
                key: "build".into(),
                id: "ci-2".into(),
                generation: 2,
                at_ms: 0,
            },
        )
        .await?;
        s.process_one().await?;
        panic!("expected crash after send")
    } else {
        tokio::time::sleep(Duration::from_millis(3200)).await;
        s.recover_unfinished().await?;
        assert!(s.process_one().await?.is_some());
        publish_fixture(&d, 25)?;
        for state in ["failed", "passed"] {
            fs::write(d.join("install"), state)?;
            tokio::time::sleep(Duration::from_millis(70)).await;
            assert_eq!(s.process_one().await?.as_deref(), Some(ID));
            assert_eq!(
                s.managed_view(ID, None).await?.status,
                if state == "failed" {
                    "paused"
                } else {
                    "completed"
                }
            );
        }
        assert!(s.events(ID).await?.iter().any(|e|matches!(&e.event,RunEventKind::RunFinished{output,..} if output.contains("\"visible\":25"))));
    }
    Ok(())
}
