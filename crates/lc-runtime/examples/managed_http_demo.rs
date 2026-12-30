//! Run a loopback host with a deterministic managed task for client development.
use async_trait::async_trait;
use lc_runtime::managed::{open, ManagedTask, Next, Step, Wait};
use serde_json::json;
use std::sync::Arc;

struct Demo;

#[async_trait]
impl ManagedTask for Demo {
    async fn step(&self, step: Step) -> Result<Next, String> {
        if step.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::question(
                "review",
                json!({"needs_review":true}),
            )));
        }
        if step.answer.as_ref() != Some(&json!(true)) {
            return Err("review was not approved".into());
        }
        let goal = step
            .instructions
            .last()
            .map(String::as_str)
            .unwrap_or(&step.input);
        Ok(Next::Done(format!("Reviewed task: {goal}")))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db_dir = tempfile::tempdir()?;
    let service = Arc::new(open(db_dir.path().join("demo.sqlite"), Demo)?);
    let worker = service.clone().spawn_worker();
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    println!("MANAGED_DEMO_URL=http://{}", socket.local_addr()?);
    axum::serve(socket, lc_runtime::runs::router(service))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    worker.abort();
    Ok(())
}
