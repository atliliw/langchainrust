//! Minimal offline host. Use a stable directory instead of a tempdir in production.
#[path = "../src/diagnostics.rs"]
mod diagnostics;
#[cfg(feature = "managed")]
use async_trait::async_trait;
#[cfg(feature = "managed")]
use lc_runtime::managed::{open, ManagedTask, Next, Step, Wait};
#[cfg(feature = "managed")]
use std::{sync::Arc, time::Duration};

#[cfg(feature = "managed")]
struct Check;
#[cfg(feature = "managed")]
#[async_trait]
impl ManagedTask for Check {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::question("confirm", "ready".into())));
        }
        if ctx.answer.as_ref().and_then(|v| v.as_bool()) != Some(true) {
            return Err("not confirmed".into());
        }
        Ok(Next::Done(ctx.input))
    }
}

#[cfg(not(feature = "managed"))]
fn main() -> Result<(), &'static str> {
    diagnostics::preflight()
}

#[cfg(feature = "managed")]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lc_runtime::managed::{Action, Command};
    diagnostics::preflight()?;
    let storage = tempfile::tempdir()?;
    let service = Arc::new(open(storage.path().join("task.db"), Check)?);
    let id = service.submit("verified".into()).await?;
    service.process_one().await?;
    let view = service.managed_view(&id, None).await?;
    println!(
        "Waiting for {:?} at generation {}",
        view.key, view.generation
    );
    let action = Action::Answer {
        key: view.key.ok_or("missing question")?,
        generation: view.generation,
        value: true.into(),
    };
    service
        .command(
            &id,
            None,
            Command {
                id: "confirm-1".into(),
                expected: view.version,
                action,
            },
        )
        .await?;
    let worker = service.clone().spawn_worker();
    let events = service
        .wait_for_terminal(&id, None, Duration::from_secs(20))
        .await?;
    println!("{events:?}");
    assert_eq!(
        service
            .progress(&id)
            .await?
            .and_then(|p| p.output)
            .as_deref(),
        Some("verified")
    );
    worker.abort();
    Ok(())
}
