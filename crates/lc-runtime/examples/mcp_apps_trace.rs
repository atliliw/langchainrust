//! Read-only trace page plus text entry and an interactive action form
//! (0.37.0 F13 HTTP page; protocol-level MCP Apps example lives in
//! `mcp_apps_host`).
//!
//! Runs a local HTTP server (no provider key, no network) on 127.0.0.1:8098:
//!
//! - `GET  /`                              — escaped HTML timeline with plain POST forms
//! - `GET  /trace.txt`                     — the same trace and pending actions as text
//! - `POST /actions`                       — submit an answer via form
//! - `POST /v1/runs/{run_id}/actions`      — the same endpoint targeted by the HTML forms
//!
//! The page carries no scripts and no execution credentials; each form only
//! holds `action_id`, `expected_version`, `request_id`, `value` and the
//! configured owner actor. The actor is resolved from the `x-run-actor` header
//! or the form `actor` field (the page injects the configured owner so a
//! browser works); a missing or wrong actor is rejected with 403. Stale pages,
//! duplicate submissions and invalid values are rejected by `TraceActionLog`.
//!
//! Run:
//! ```bash
//! cargo run -p lc-runtime --example mcp_apps_trace
//! cargo run -p lc-runtime --example mcp_apps_trace -- --self-check
//! curl -s http://127.0.0.1:8098/trace.txt
//! curl -s -H 'x-run-actor: demo' -X POST http://127.0.0.1:8098/v1/runs/demo-run-1/actions \
//!   -d 'action_id=answer:q-1&expected_version=6&request_id=req-1&value=scope+B'
//! ```
//!
//! Owner defaults to `demo`; override with `LC_MCP_APPS_OWNER`.

use std::sync::Arc;

use axum::extract::{Form, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use lc_agents::durable::{RunEvent, RunEventKind, ToolOutcome};
use lc_runtime::trace::DEFAULT_MAX_TRACE_TEXT_BYTES;
use lc_runtime::{
    build_trace, redact_trace_text, ActionChannel, TraceActionError, TraceActionLog,
    TraceActionRequest, TraceActionStatus, TraceEntry, TraceEntryKind, TraceExtras, TraceView,
};

const DEFAULT_RUN_ID: &str = "demo-run-1";
const OWNER_ENV: &str = "LC_MCP_APPS_OWNER";

struct AppState {
    view: Mutex<TraceView>,
    log: Mutex<TraceActionLog>,
    run_id: String,
    owner: String,
}

#[derive(Debug, Deserialize)]
struct ActionForm {
    action_id: String,
    expected_version: u64,
    request_id: String,
    #[serde(default)]
    value: String,
    #[serde(default)]
    channel: Option<String>,
    #[serde(default)]
    actor: Option<String>,
}

fn html_escape(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn configured_owner() -> String {
    std::env::var(OWNER_ENV)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| "demo".to_string())
}

fn demo_trace(owner: &str) -> TraceView {
    let event = |seq: u64, at_ms: u64, kind: RunEventKind| RunEvent {
        run_id: DEFAULT_RUN_ID.to_string(),
        root_run_id: DEFAULT_RUN_ID.to_string(),
        parent_run_id: None,
        seq,
        at_ms,
        event: kind,
    };
    let events = vec![
        event(
            1,
            1_000,
            RunEventKind::RunStarted {
                input: "inspect project and publish report".to_string(),
                agent: Some("demo-worker".to_string()),
                fork_of: None,
            },
        ),
        event(
            2,
            2_000,
            RunEventKind::ToolStarted {
                tool_call_id: Some("call-1".to_string()),
                tool: "remote_check".to_string(),
                input: r#"{"scope":"vA","api_key":"sk-demo-secret"}"#.to_string(),
            },
        ),
        event(
            3,
            3_000,
            RunEventKind::ToolFinished {
                tool_call_id: Some("call-1".to_string()),
                tool: "remote_check".to_string(),
                outcome: ToolOutcome::Ok,
                observation: Some("remote asked for a wider scope".to_string()),
                error: None,
            },
        ),
        event(
            4,
            4_000,
            RunEventKind::Custom {
                name: "task_input_required".to_string(),
                payload: json!({"request_id": "q-1", "question": "Which scope should be checked?"}),
            },
        ),
        event(
            5,
            5_000,
            RunEventKind::ApprovalRequested {
                tool_call_id: Some("call-approval".to_string()),
                tool: "publish_report".to_string(),
            },
        ),
    ];
    build_trace(
        DEFAULT_RUN_ID,
        &events,
        &TraceExtras {
            owner: Some(owner.to_string()),
            ..TraceExtras::default()
        },
    )
}

fn render_page(view: &TraceView, owner: &str) -> String {
    // The demo page has no login; inject the configured owner into each form
    // so a browser can act, while raw curl requests must supply the actor.
    let hidden = format!(
        "<input type=\"hidden\" name=\"actor\" value=\"{}\">",
        html_escape(owner)
    );
    view.render_html()
        .replace("</form>", &format!("{hidden}</form>"))
}

async fn index(State(state): State<Arc<AppState>>) -> Html<String> {
    let view = state.view.lock().await;
    Html(render_page(&view, &state.owner))
}

async fn trace_text(State(state): State<Arc<AppState>>) -> Response {
    let view = state.view.lock().await;
    (
        StatusCode::OK,
        [("content-type", "text/plain; charset=utf-8")],
        view.render_text(),
    )
        .into_response()
}

async fn submit_action_root(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<ActionForm>,
) -> Response {
    handle_action(state, headers, form, None).await
}

async fn submit_action_for_run(
    State(state): State<Arc<AppState>>,
    Path(run_id): Path<String>,
    headers: HeaderMap,
    Form(form): Form<ActionForm>,
) -> Response {
    handle_action(state, headers, form, Some(run_id)).await
}

async fn handle_action(
    state: Arc<AppState>,
    headers: HeaderMap,
    form: ActionForm,
    path_run_id: Option<String>,
) -> Response {
    if let Some(run_id) = path_run_id {
        if run_id != state.run_id {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": "run not found"})),
            )
                .into_response();
        }
    }
    let actor = headers
        .get("x-run-actor")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| {
            form.actor
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        });
    let channel = match form.channel.as_deref() {
        Some("text") => ActionChannel::Text,
        Some("api") => ActionChannel::Api,
        _ => ActionChannel::Ui,
    };
    let request = TraceActionRequest::new(
        form.action_id.clone(),
        form.expected_version,
        form.request_id.clone(),
        channel,
    )
    .with_value(form.value.clone());

    let mut view = state.view.lock().await;
    let mut log = state.log.lock().await;
    match log.submit(&view, actor.as_deref(), request) {
        Ok(result) => {
            if result.status == TraceActionStatus::Accepted {
                let new_version = result.resulting_version;
                view.version = new_version;
                view.pending_actions
                    .retain(|action| action.action_id != result.action_id);
                for action in &mut view.pending_actions {
                    action.expected_version = new_version;
                }
                view.entries.push(TraceEntry {
                    seq: 0,
                    at_ms: None,
                    kind: TraceEntryKind::Lifecycle,
                    summary: redact_trace_text(
                        &format!(
                            "action {} accepted via {:?} with value '{}'",
                            result.action_id, result.channel, form.value
                        ),
                        DEFAULT_MAX_TRACE_TEXT_BYTES,
                    ),
                    detail: None,
                    state: Some("accepted".to_string()),
                });
            }
            (
                StatusCode::OK,
                Json(json!({
                    "request_id": result.request_id,
                    "action_id": result.action_id,
                    "status": result.status,
                    "channel": result.channel,
                    "resulting_version": result.resulting_version,
                    "message": result.message,
                })),
            )
                .into_response()
        }
        Err(error) => {
            let status = match error {
                TraceActionError::Unauthorized => StatusCode::FORBIDDEN,
                TraceActionError::StalePage { .. } => StatusCode::CONFLICT,
                TraceActionError::UnknownAction(_) | TraceActionError::InvalidValue(_) => {
                    StatusCode::BAD_REQUEST
                }
            };
            (status, Json(json!({"error": error.to_string()}))).into_response()
        }
    }
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/trace.txt", get(trace_text))
        .route("/actions", post(submit_action_root))
        .route("/v1/runs/{run_id}/actions", post(submit_action_for_run))
        .with_state(state)
}

fn build_state() -> Arc<AppState> {
    let owner = configured_owner();
    Arc::new(AppState {
        view: Mutex::new(demo_trace(&owner)),
        log: Mutex::new(TraceActionLog::new()),
        run_id: DEFAULT_RUN_ID.to_string(),
        owner,
    })
}

/// In-process HTTP self-check (`--self-check`): verifies the page, text view,
/// authorization, stale rejection and duplicate idempotency without a port.
async fn self_check() -> Result<(), Box<dyn std::error::Error>> {
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let state = build_state();
    let owner = state.owner.clone();
    let version = state.view.lock().await.version;
    let app = build_router(Arc::clone(&state));

    let page = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty())?)
        .await?;
    assert_eq!(page.status(), StatusCode::OK);
    let page = String::from_utf8(page.into_body().collect().await?.to_bytes().to_vec())?;
    assert!(page.contains("/v1/runs/demo-run-1/actions"));
    assert!(page.contains("name=\"actor\""));
    assert!(!page.contains("sk-demo-secret"));

    let text = app
        .clone()
        .oneshot(Request::builder().uri("/trace.txt").body(Body::empty())?)
        .await?;
    let text = String::from_utf8(text.into_body().collect().await?.to_bytes().to_vec())?;
    assert!(text.contains("answer:q-1") && text.contains("approval:call-approval"));

    let form = |actor_header: Option<String>, body: String| {
        let app = app.clone();
        async move {
            let mut builder = Request::builder()
                .method("POST")
                .uri("/v1/runs/demo-run-1/actions")
                .header("content-type", "application/x-www-form-urlencoded");
            if let Some(actor) = actor_header {
                builder = builder.header("x-run-actor", actor);
            }
            app.oneshot(
                builder
                    .body(Body::from(body))
                    .expect("self-check request must build"),
            )
            .await
            .expect("router oneshot")
        }
    };
    // Missing actor -> 403; wrong actor -> 403.
    let no_actor = form(
        None,
        format!(
            "action_id=answer%3Aq-1&expected_version={version}&request_id=req-none&value=scope+B"
        ),
    )
    .await;
    assert_eq!(no_actor.status(), StatusCode::FORBIDDEN);
    let wrong_actor = form(
        Some("intruder".to_string()),
        format!(
            "action_id=answer%3Aq-1&expected_version={version}&request_id=req-bad&value=scope+B"
        ),
    )
    .await;
    assert_eq!(wrong_actor.status(), StatusCode::FORBIDDEN);

    // Correct actor via header -> accepted.
    let answer_body = format!(
        "action_id=answer%3Aq-1&expected_version={version}&request_id=req-ok&value=scope+B"
    );
    let accepted = form(Some(owner.clone()), answer_body.clone()).await;
    assert_eq!(accepted.status(), StatusCode::OK);
    let accepted: serde_json::Value =
        serde_json::from_slice(&accepted.into_body().collect().await?.to_bytes())?;
    assert_eq!(accepted["status"], "accepted");
    let after_answer = accepted["resulting_version"].as_u64().expect("version");
    assert_eq!(after_answer, version + 1);

    // Duplicate request id -> duplicate, no new operation.
    let duplicate = form(Some(owner.clone()), answer_body).await;
    assert_eq!(duplicate.status(), StatusCode::OK);
    let duplicate: serde_json::Value =
        serde_json::from_slice(&duplicate.into_body().collect().await?.to_bytes())?;
    assert_eq!(duplicate["status"], "duplicate");

    // Stale page (old version) -> 409.
    let stale = form(
        Some(owner.clone()),
        format!(
            "action_id=approval%3Acall-approval&expected_version={version}&request_id=req-stale&value=approve"
        ),
    )
    .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);

    // Approval at the current version -> accepted.
    let approve = form(
        Some(owner.clone()),
        format!(
            "action_id=approval%3Acall-approval&expected_version={after_answer}&request_id=req-approve&value=approve"
        ),
    )
    .await;
    assert_eq!(approve.status(), StatusCode::OK);
    let approve: serde_json::Value =
        serde_json::from_slice(&approve.into_body().collect().await?.to_bytes())?;
    assert_eq!(approve["status"], "accepted");
    println!("self-check passed: page/text/auth/stale/duplicate/approval");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|arg| arg == "--self-check") {
        return self_check().await;
    }
    let state = build_state();
    {
        let view = state.view.lock().await;
        println!("{}", view.render_text());
        println!(
            "\nOwner: {} | pending actions: {} | HTML length: {} bytes",
            state.owner,
            view.pending_actions.len(),
            render_page(&view, &state.owner).len()
        );
    }
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8098").await?;
    println!("Listening on http://127.0.0.1:8098 (POST /v1/runs/demo-run-1/actions)");
    axum::serve(listener, app).await?;
    Ok(())
}
