//! Offline coding fixture. Revise a live verification, reopen the worker and
//! publish only the approved files. No model, compiler or external API is used.
//! cargo run -p langchainrust --features managed-agent --example revised_project
use async_trait::async_trait;
use langchainrust::{
    agents::{
        adaptive_run::{Limits, Report, Step},
        SubagentConfig,
    },
    managed::{self, Action},
    managed_plan::{ManagedPlan, PlanBranch, PlanWorker},
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::Notify;

const EDIT: &str = "Use a compact layout";
const DB: &str = "CREATE TABLE item (id INTEGER PRIMARY KEY);";
const API: &str = "pub const ENDPOINT: &str = \"/items\";";
const OLD: &str = "<main class=\"wide\" data-source=\"/items\"></main>";
const NEW: &str = "<main class=\"compact\" data-source=\"/items\"></main>";

#[derive(Clone)]
struct Project {
    staging: PathBuf,
    checking: Arc<Notify>,
    attempts: Arc<Mutex<BTreeMap<String, usize>>>,
}

fn digest(content: &str) -> String {
    format!("{:x}", Sha256::digest(content))
}

impl Project {
    fn plan(&self) -> ManagedPlan {
        ManagedPlan::new(
            &self.staging,
            "catalog-v1",
            vec![
                Step::new("schema.sql", "schema").reads("storage"),
                Step::new("api.rs", "api").reads("routes"),
                Step::new("index.html", "ui").reads("layout"),
                Step::new("verify", "verify")
                    .reads("checks")
                    .after("schema.sql")
                    .after("api.rs")
                    .after("index.html"),
            ],
            Limits::default(),
            SubagentConfig::new("builder", "offline"),
            self.clone(),
        )
        .unwrap()
    }

    fn read_checked(&self, artifact: &str) -> String {
        assert!(artifact.len() == 64 && artifact.bytes().all(|c| c.is_ascii_hexdigit()));
        let content = std::fs::read_to_string(self.staging.join(artifact)).unwrap();
        assert_eq!(digest(&content), artifact);
        content
    }
}

#[async_trait]
impl PlanWorker for Project {
    fn affected(&self, parent: &managed::Step, steps: &[Step]) -> Result<Vec<String>, String> {
        // A host-authorized, exact edit. Unknown instructions invalidate all.
        let resources: &[&str] = if parent.instructions == [EDIT] {
            &["layout"]
        } else {
            &[]
        };
        Ok(ManagedPlan::affected_by_resources(steps, resources))
    }

    async fn execute(&self, attempt: PlanBranch) -> Report {
        let name = &attempt.branch.step.id;
        *self
            .attempts
            .lock()
            .unwrap()
            .entry(name.clone())
            .or_default() += 1;
        let revised = attempt.parent.instructions == [EDIT];
        let code = match name.as_str() {
            "schema.sql" => DB,
            "api.rs" => API,
            "index.html" if revised => NEW,
            "index.html" => OLD,
            "verify" => {
                let files = attempt.ledger.completed().unwrap();
                assert_eq!(self.read_checked(&files["schema.sql"]), DB);
                assert_eq!(self.read_checked(&files["api.rs"]), API);
                assert_eq!(
                    self.read_checked(&files["index.html"]),
                    if revised { NEW } else { OLD }
                );
                if !revised {
                    self.checking.notify_one();
                    // The framework must interrupt this stale verifier.
                    return std::future::pending().await;
                }
                "compact review passed"
            }
            _ => return Report::Failed,
        };
        attempt.current().await.unwrap();
        // Isolated proposals only. Branches cannot publish into the project.
        let hash = digest(code);
        tokio::fs::write(self.staging.join(&hash), code)
            .await
            .unwrap();
        Report::Artifact {
            digest: hash,
            tokens: 0,
            tool_calls: 0,
            isolated: true,
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("queue.db");
    let project = Project {
        staging: dir.path().join("proposals"),
        checking: Arc::new(Notify::new()),
        attempts: Arc::default(),
    };
    std::fs::create_dir(&project.staging)?;
    let service = managed::open(&db, project.plan())?;
    let run = service.submit("Create a wide item browser".into()).await?;
    assert_eq!(service.process_one().await?, Some(run.clone()));
    let before = project.plan().ledger(&run, None)?.completed()?;
    assert_eq!(before.len(), 3);
    tokio::time::timeout(Duration::from_secs(10), async {
        let steer = async {
            project.checking.notified().await;
            let view = service.managed_view(&run, None).await.unwrap();
            let update = view.command("compact", Action::Revise { text: EDIT.into() });
            service.command(&run, None, update).await.unwrap();
        };
        let (outcome, ()) = tokio::join!(service.process_one(), steer);
        assert_eq!(outcome.unwrap(), Some(run.clone()));
    })
    .await?;
    drop(service);
    let worker = managed::open(&db, project.plan())?;
    for _ in 0..2 {
        assert_eq!(worker.process_one().await?, Some(run.clone()));
    }
    let view = worker.managed_view(&run, None).await?;
    assert_eq!(view.status, "completed");
    assert_eq!(view.applied, 1);
    let progress = project.plan().ledger(&run, None)?.progress()?;
    assert!(progress.complete);
    let after = progress.artifacts;
    assert_eq!(
        project.read_checked(&after["verify"]),
        "compact review passed"
    );
    assert_eq!(before["schema.sql"], after["schema.sql"]);
    assert_eq!(before["api.rs"], after["api.rs"]);
    assert_ne!(before["index.html"], after["index.html"]);
    let destination = dir.path().join("published");
    std::fs::create_dir(&destination)?;
    for name in ["schema.sql", "api.rs", "index.html"] {
        std::fs::write(destination.join(name), project.read_checked(&after[name]))?;
    }
    assert_eq!(
        std::fs::read_to_string(destination.join("index.html"))?,
        NEW
    );
    let calls = project.attempts.lock().unwrap();
    assert_eq!(
        (
            calls["schema.sql"],
            calls["api.rs"],
            calls["index.html"],
            calls["verify"]
        ),
        (1, 1, 2, 2)
    );
    println!(
        "{}",
        serde_json::json!({"run":run,"revision":view.applied,"attempts": *calls,
        "reused":before.iter().filter(|(id,d)|after.get(*id)==Some(*d)).count(),
        "published":"compact","fixture":"offline"})
    );
    Ok(())
}
