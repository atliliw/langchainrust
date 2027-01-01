#![cfg(feature = "managed-postgres")]

use async_trait::async_trait;
use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
    Router,
};
use lc_core::Principal;
use lc_runtime::{
    identity::IdentityConfig,
    managed::{
        postgres::{router, PostgresService},
        ManagedTask, Next, Step, Wait,
    },
};
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use tower::ServiceExt;

struct Delivery;
#[async_trait]
impl ManagedTask for Delivery {
    async fn step(&self, step: Step) -> Result<Next, String> {
        if step.checkpoint.is_null() {
            Ok(Next::Wait(Wait::question(
                "approval",
                json!({"stage":"review"}),
            )))
        } else if step.answer == Some(json!(true)) && step.instructions == ["updated"] {
            Ok(Next::Done("approved updated goal".into()))
        } else {
            Err("missed control or answer".into())
        }
    }
}

async fn request(
    app: &Router,
    method: &str,
    path: &str,
    token: &str,
    payload: Option<Value>,
) -> (StatusCode, String) {
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(payload.map_or_else(Body::empty, |v| Body::from(v.to_string())))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    (
        status,
        String::from_utf8(
            to_bytes(res.into_body(), 128 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap(),
    )
}

#[tokio::test]
#[ignore = "requires an isolated PostgreSQL instance via LC_TEST_POSTGRES_URL"]
async fn independent_postgres_clients_resume_the_same_authorized_http_run() {
    let url = std::env::var("LC_TEST_POSTGRES_URL").expect("isolated test database required");
    let ns = format!(
        "http-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let a = PgPoolOptions::new()
        .max_connections(2)
        .connect(&url)
        .await
        .unwrap();
    let b = PgPoolOptions::new()
        .max_connections(2)
        .connect(&url)
        .await
        .unwrap();
    let worker_a = PostgresService::open(a, &ns, "orders", "v1", 8, Delivery)
        .await
        .unwrap();
    let worker_b = PostgresService::open(b, &ns, "orders", "v1", 8, Delivery)
        .await
        .unwrap();
    let auth = IdentityConfig::new()
        .with_principal("a", Principal::new("shop-a", "buyer"))
        .with_principal("b", Principal::new("shop-b", "buyer"));
    let app = router(worker_a.clone(), auth.clone());
    assert_eq!(
        request(
            &app,
            "POST",
            "/v1/runs",
            "a",
            Some(json!({"run_id":"same","input":"original"}))
        )
        .await
        .0,
        StatusCode::ACCEPTED
    );
    assert_eq!(worker_a.process_one().await.unwrap().unwrap().0, "same");
    assert_eq!(
        request(&app, "GET", "/v1/runs/same", "b", None).await.0,
        StatusCode::NOT_FOUND
    );
    let (_, view) = request(&app, "GET", "/v1/runs/same/control", "a", None).await;
    let view: Value = serde_json::from_str(&view).unwrap();
    assert_eq!(view["awaiting_answer"], true);
    assert_eq!(view["recovery_action"], "answer");
    assert_eq!(view["unresolved_operations"], json!([]));
    let (status, page) = request(&app, "GET", "/v1/runs?filter=pending&limit=1", "a", None).await;
    assert_eq!(status, StatusCode::OK);
    let page: Value = serde_json::from_str(&page).unwrap();
    assert_eq!(page["entries"][0]["run_id"], "same");
    assert_eq!(page["entries"][0]["answer_required"], true);
    let (_, other_page) = request(&app, "GET", "/v1/runs?filter=pending&limit=1", "b", None).await;
    assert_eq!(
        serde_json::from_str::<Value>(&other_page).unwrap()["entries"],
        json!([])
    );
    let (_, events) = request(&app, "GET", "/v1/runs/same/events", "a", None).await;
    let events: Vec<lc_agents::durable::RunEvent> = serde_json::from_str(&events).unwrap();
    let seq = events.last().unwrap().seq;
    drop(app);
    drop(worker_a);
    let app = router(worker_b.clone(), auth);
    let control = "/v1/runs/same/control";
    assert_eq!(
        request(
            &app,
            "POST",
            control,
            "a",
            Some(json!({"id":"edit","expected":0,
        "action":{"type":"revise","text":"updated"}}))
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        request(
            &app,
            "POST",
            control,
            "a",
            Some(json!({"id":"approve","expected":1,
        "action":{"type":"answer","generation":view["generation"],"key":"approval","value":true}}))
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(worker_b.process_one().await.unwrap().unwrap().0, "same");
    assert!(worker_b.process_one().await.unwrap().is_none());
    let (_, result) = request(&app, "GET", "/v1/runs/same", "a", None).await;
    assert_eq!(
        serde_json::from_str::<Value>(&result).unwrap()["output"],
        "approved updated goal"
    );
    assert_eq!(
        request(
            &app,
            "GET",
            "/v1/runs/same/events/stream?after=999999",
            "a",
            None
        )
        .await
        .0,
        StatusCode::CONFLICT
    );
    let (_, stream) = request(
        &app,
        "GET",
        &format!("/v1/runs/same/events/stream?after={seq}"),
        "a",
        None,
    )
    .await;
    assert!(stream.contains("run_finished"));
    assert!(!stream.contains("run_started"));
}
