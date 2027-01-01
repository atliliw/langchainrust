//! Offline crash drill. A separate process owns the append-only mock payment ledger.
use async_trait::async_trait;
use langchainrust::managed::{self, Action, ManagedTask, Next, Permit, Principal, Step};
use serde_json::json;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

type ResultBox<T> = Result<T, Box<dyn std::error::Error>>;
const KEY: &str = "refund-order-41";
const ROW: &str = "refund-order-41,USD,2500,confirmed";
const CRASH: i32 = 42;

struct Refund(PathBuf);

fn subprocess(mode: &str, root: &Path) -> std::io::Result<std::process::ExitStatus> {
    Command::new(std::env::current_exe()?)
        .arg(mode)
        .arg(root)
        .status()
}

#[async_trait]
impl ManagedTask for Refund {
    async fn step(&self, step: Step) -> Result<Next, String> {
        match step
            .reserve(KEY, &json!({"currency":"USD","cents":2500}))
            .await?
        {
            Permit::Send => {
                let status = subprocess("payment", &self.0).map_err(|e| e.to_string())?;
                if !status.success() {
                    return Err("payment result unknown".into());
                }
                // Deliberately die after external commit but before step.confirm.
                std::process::exit(CRASH)
            }
            Permit::Unknown => Err("inspect independent payment receipt".into()),
            Permit::Confirmed(value) => {
                if value != json!(ROW)
                    || step.instructions.last().map(String::as_str) != Some("verify only")
                {
                    return Err("receipt or revised instruction mismatch".into());
                }
                let rows =
                    fs::read_to_string(self.0.join("payments")).map_err(|e| e.to_string())?;
                if rows.lines().collect::<Vec<_>>() != [ROW] {
                    return Err("unexpected payment history".into());
                }
                Ok(Next::Done("verified".into()))
            }
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ResultBox<()> {
    let owner = Principal::new("store", "operator");
    let open = |root: &Path| {
        managed::open(root.join("runs.sqlite"), Refund(root.to_owned())).map(|s| {
            s.with_multi_tenant(true)
                .with_lease(Duration::from_millis(500))
        })
    };
    let mut args = std::env::args_os().skip(1);
    if let Some(mode) = args.next() {
        let root = PathBuf::from(args.next().ok_or("missing fixture directory")?);
        if mode == "payment" {
            // No peer-side deduplication. A duplicate dispatch leaves two rows.
            let mut file = fs::OpenOptions::new()
                .append(true)
                .open(root.join("payments"))?;
            writeln!(file, "{ROW}")?;
            file.sync_all()?;
            return Ok(());
        }
        if mode != "worker" {
            return Err("unexpected fixture command".into());
        }
        let service = open(&root)?;
        service
            .submit_with_id_as(&owner, "refund".into(), "refund order 41".into())
            .await?;
        service.process_one().await?;
        return Err("crash point not reached".into());
    }
    let dir = tempfile::tempdir()?;
    fs::File::create(dir.path().join("payments"))?;
    assert_eq!(subprocess("worker", dir.path())?.code(), Some(CRASH));
    tokio::time::sleep(Duration::from_millis(750)).await;
    let service = open(dir.path())?;
    service.recover_unfinished().await?;
    assert_eq!(service.process_one().await?.as_deref(), Some("refund"));
    let outsider = Principal::new("another-store", "operator");
    assert!(service
        .managed_view("refund", Some(&outsider))
        .await
        .is_err());
    let view = service.managed_view("refund", Some(&owner)).await?;
    assert!(view.verifying);
    assert_eq!(
        view.recovery_action(),
        managed::RecoveryAction::VerifyOperations
    );
    assert_eq!(view.unresolved_operations, [KEY]);
    assert!(service
        .command(
            "refund",
            Some(&owner),
            view.command("unsafe", Action::Continue)
        )
        .await
        .is_err());
    let rows = fs::read_to_string(dir.path().join("payments"))?;
    assert_eq!(rows.lines().collect::<Vec<_>>(), [ROW]);
    service
        .confirm_operation(
            "refund",
            Some(&owner),
            &view.unresolved_operations[0],
            json!(ROW),
        )
        .await?;
    let revision = service
        .command(
            "refund",
            Some(&owner),
            view.command(
                "change",
                Action::Revise {
                    text: "verify only".into(),
                },
            ),
        )
        .await?;
    let updated = service.managed_view("refund", Some(&owner)).await?;
    assert_eq!(updated.version, revision.version);
    service
        .command(
            "refund",
            Some(&owner),
            updated.command("resume", Action::Continue),
        )
        .await?;
    service.process_one().await?;
    let result = service.progress_as("refund", Some(&owner)).await?.unwrap();
    assert_eq!(result.output.as_deref(), Some("verified"));
    assert_eq!(
        service
            .managed_view("refund", Some(&owner))
            .await?
            .recovery_action(),
        managed::RecoveryAction::Terminal
    );
    assert!(service.process_one().await?.is_none());
    let writes = fs::read_to_string(dir.path().join("payments"))?
        .lines()
        .count();
    assert_eq!(writes, 1);
    println!(
        "{}",
        json!({"payment_writes":writes,"run":"refund","revision":revision.version,"output":result.output})
    );
    Ok(())
}
