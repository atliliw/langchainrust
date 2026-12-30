#![cfg(feature = "managed")]

use axum::{routing::post, Json, Router};
use lc_agents::durable::{RunScheduler, SqliteRunScheduler};
use lc_runtime::{managed::open, managed_mcp::ManagedMcpTask, mcp_tasks::*};
use serde_json::{json, Value};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

#[tokio::test]
async fn queued_mcp_invocation_cannot_be_retargeted_or_claimed_by_legacy_workers() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("runs");
    let calls = Arc::new(Mutex::new(Vec::new()));
    let log = calls.clone();
    let peer = Router::new().route("/", post(move |Json(req): Json<Value>| {
        let log = log.clone();
        async move {
            log.lock().unwrap().push(req["params"]["name"].clone());
            Json(json!({"jsonrpc":"2.0","id":req["id"],"result":{"content":[{"type":"text","text":"ok"}]}}))
        }
    }));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(l, peer).await.unwrap() });
    let make = |name: &str,
                order: &str,
                endpoint: &str,
                tenant: &str,
                service: &str,
                token: &str,
                folder: &str| {
        open(
            &db,
            ManagedMcpTask::new(
                Arc::new(McpTaskCoordinator::new(
                    Arc::new(FileMcpTaskStore::new(dir.path().join(folder)).unwrap()),
                    Arc::new(
                        HttpMcpTaskClient::new(endpoint)
                            .with_create_tool(name, json!({"order": order}))
                            .with_bearer_token(token),
                    ),
                )),
                tenant,
                service,
                500,
            ),
        )
    };
    let original = || make("lookup", "1", &url, "org", "svc", "token", "bindings").unwrap();
    let legacy = SqliteRunScheduler::new(&db).unwrap();
    let a = original();
    a.submit_with_id("run1".into(), "check order".into())
        .await
        .unwrap();
    drop(a);
    for (tool, order, endpoint, tenant, service, token, folder) in [
        (
            "refund",
            "1",
            url.as_str(),
            "org",
            "svc",
            "token",
            "bindings",
        ),
        ("lookup", "2", &url, "org", "svc", "token", "bindings"),
        (
            "lookup",
            "1",
            "http://127.0.0.1:1",
            "org",
            "svc",
            "token",
            "bindings",
        ),
        ("lookup", "1", &url, "other", "svc", "token", "bindings"),
        ("lookup", "1", &url, "org", "other", "token", "bindings"),
        ("lookup", "1", &url, "org", "svc", "changed", "bindings"),
        ("lookup", "1", &url, "org", "svc", "token", "different"),
    ] {
        assert!(make(tool, order, endpoint, tenant, service, token, folder).is_err());
    }
    for old in [legacy, SqliteRunScheduler::new(&db).unwrap()] {
        assert!(old
            .claim("legacy", Duration::from_secs(120))
            .await
            .unwrap()
            .is_none());
        assert!(old.request("run1").await.unwrap().is_none());
    }
    assert!(calls.lock().unwrap().is_empty());
    let b = original();
    assert_eq!(b.process_one().await.unwrap().as_deref(), Some("run1"));
    assert_eq!(*calls.lock().unwrap(), vec![json!("lookup")]);
    server.abort();
}

#[test]
fn opaque_http_transport_needs_explicit_managed_identity() {
    let make =
        || HttpMcpTaskClient::new("http://127.0.0.1:1").with_http_client(reqwest::Client::new());
    assert!(make().managed_identity().is_none());
    let a = make()
        .with_transport_identity("orders-v1")
        .managed_identity()
        .unwrap();
    let b = make()
        .with_transport_identity("orders-v2")
        .managed_identity()
        .unwrap();
    assert_ne!(a, b);
}
