//! Minimal offline host. Use a stable directory instead of a tempdir in production.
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
            return Ok(Next::Wait(Wait::timer(100, "ready".into())));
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
    diagnostics::preflight()?;
    let storage = tempfile::tempdir()?;
    let service = Arc::new(open(storage.path().join("task.db"), Check)?);
    let id = service.submit("verified".into()).await?;
    let worker = service.clone().spawn_worker();
    let events = service
        .wait_for_terminal(&id, None, Duration::from_secs(20))
        .await?;
    println!("{events:?}");
    worker.abort();
    Ok(())
}
