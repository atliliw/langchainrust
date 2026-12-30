//! Two processes can open the same PostgreSQL namespace and resume a task.
use async_trait::async_trait;
use lc_core::Principal;
use lc_runtime::{
    identity::IdentityConfig,
    managed::{
        postgres::{router, PostgresService},
        ManagedTask, Next, Step, Wait,
    },
};
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use std::time::Duration;

struct Review;

#[async_trait]
impl ManagedTask for Review {
    async fn step(&self, step: Step) -> Result<Next, String> {
        if step.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::question(
                "approval",
                json!({"staged":true}),
            )));
        }
        if step.answer != Some(json!(true)) {
            return Err("not approved".into());
        }
        let goal = step
            .instructions
            .last()
            .map(String::as_str)
            .unwrap_or(&step.input);
        Ok(Next::Done(format!("Approved: {goal}")))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = std::env::var("LC_PG_URL")?;
    let namespace = std::env::var("LC_PG_NAMESPACE")?;
    let token = std::env::var("LC_PG_TOKEN")?;
    if token.trim().len() < 16 {
        return Err("LC_PG_TOKEN must contain at least 16 characters".into());
    }
    let pool = PgPoolOptions::new()
        .max_connections(8)
        .connect(&url)
        .await
        .map_err(|_| "could not open the configured database")?;
    let service = PostgresService::open(pool, &namespace, "demo", "v1", 16, Review).await?;
    let worker = service.clone();
    let execution = tokio::spawn(async move {
        loop {
            match worker.process_one().await {
                Ok(Some(_)) => {}
                Ok(None) => tokio::time::sleep(Duration::from_millis(50)).await,
                Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
    });
    let worker = service.clone();
    let reconciliation = tokio::spawn(async move {
        loop {
            let _ = worker.reconcile_cancellation().await;
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    });
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let identity = IdentityConfig::new().with_principal(token, Principal::new("demo", "operator"));
    println!("NATIVE_MANAGED_URL=http://{}", socket.local_addr()?);
    axum::serve(socket, router(service, identity))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    execution.abort();
    reconciliation.abort();
    Ok(())
}
