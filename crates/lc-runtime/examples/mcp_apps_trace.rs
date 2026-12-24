//! Read-only trace page plus text entry and an interactive action form
//! (0.37.0 F13, MCP Apps-style example).
//!
//! Runs a local HTTP server (no provider key, no network) on 127.0.0.1:8098:
//!
//! - `GET  /`          — escaped HTML timeline with plain POST forms
//! - `GET  /trace.txt` — the same trace and pending actions as text
//! - `POST /actions`   — submit an answer via form (UI or text channel)
//!
//! The page carries no scripts and no execution credentials; each form only
//! holds `action_id`, `expected_version`, `request_id` and the value. Stale
//! pages, duplicate submissions and unauthorized callers are rejected by
//! `TraceActionLog`.
//!
//! Run:
//! ```bash
//! cargo run -p lc-runtime --example mcp_apps_trace
//! curl -s http://127.0.0.1:8098/trace.txt
//! curl -s -X POST http://127.0.0.1:8098/actions \
//!   -d 'action_id=answer:q-1&expected_version=3&request_id=req-1&value=scope+B'
//! ```
//!
//! Interactive UI: open `http://127.0.0.1:8098/` in a browser and submit the
//! form. Text-only clients can use `GET /trace.txt` and the `curl` command
//! above; both produce the same accepted result and version.

use std::sync::Arc;

use axum::extract::{Form, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::Mutex;

use lc_agents::durable::{RunEvent, RunEventKind, ToolOutcome};
use lc_runtime::{
    build_trace, redact_trace_text, ActionChannel, TraceActionError, TraceActionLog,
    TraceActionRequest, TraceActionStatus, TraceEntry, TraceEntryKind, TraceExtras,
    TracePendingKind, TraceView,
};

struct AppState {
    view: Mutex<TraceView>,
    log: Mutex<TraceActionLog>,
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
}

fn demo_trace() -> TraceView {
    let events = vec![
        RunEvent {
            run_id: "demo-run-1".to_string(),
            root_run_id: "demo-run-1".to_string(),
            parent_run_id: None,
            seq: 1,
            at_ms: 1_000,
            event: RunEventKind::RunStarted {
                input: "inspect project and publish report".to_string(),
                agent: Some("demo-worker".to_string()),
                fork_of: None,
            },
        },
        RunEvent {
            run_id: "demo-run-1".to_string(),
            root_run_id: "demo-run-1".to_string(),
            parent_run_id: None,
            seq: 2,
            at_ms: 2_000,
            event: RunEventKind::ToolStarted {
                tool_call_id: Some("call-1".to_string()),
                tool: "remote_check".to_string(),
                input: r#"{"scope":"vA","api_key":"sk-demo-secret"}"#.to_string(),
            },
        },
        RunEvent {
            run_id: "demo-run-1".to_string(),
            root_run_id: "demo-run-1".to_string(),
            parent_run_id: None,
            seq: 3,
            at_ms: 3_000,
            event: RunEventKind::ToolFinished {
                tool_call_id: Some("call-1".to_string()),
                tool: "remote_check".to_string(),
                outcome: ToolOutcome::Ok,
                observation: Some("remote asked for a wider scope".to_string()),
                error: None,
            },
        },
        RunEvent {
            run_id: "demo-run-1".to_string(),
            root_run_id: "demo-run-1".to_string(),
            parent_run_id: None,
            seq: 4,
            at_ms: 4_000,
            event: RunEventKind::Custom {
                name: "task_input_required".to_string(),
                payload: json!({"request_id": "q-1", "question": "Which scope should be checked?"}),
            },
        },
    ];
    build_trace(
        "demo-run-1",
        &events,
        &TraceExtras {
            owner: Some("demo".to_string()),
            ..TraceExtras::default()
        },
    )
}

async fn index(State(state): State<Arc<AppState>>) -> Html<String> {
    let view = state.view.lock().await;
    Html(view.render_html())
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

async fn submit_action(
    State(state): State<Arc<AppState>>,
    Form(form): Form<ActionForm>,
) -> Response {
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
    match log.submit(&view, Some("demo"), request) {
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
                        lc_runtime::trace::DEFAULT_MAX_TRACE_TEXT_BYTES,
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let view = demo_trace();
    println!("{}", view.render_text());
    println!("\nHTML length: {} bytes", view.render_html().len());
    if let Some(action) = view.pending_actions.first() {
        let kind = match action.kind {
            TracePendingKind::AnswerInput => "answer",
            TracePendingKind::ConfirmApproval => "approve or deny",
            TracePendingKind::ResolveOperation => "resolve",
        };
        println!(
            "Open http://127.0.0.1:8098/ (HTML) or /trace.txt (text). Pending action '{}' ({kind}).",
            action.action_id
        );
    }
    let state = Arc::new(AppState {
        view: Mutex::new(view),
        log: Mutex::new(TraceActionLog::new()),
    });
    let app = Router::new()
        .route("/", get(index))
        .route("/trace.txt", get(trace_text))
        .route("/actions", post(submit_action))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8098").await?;
    println!("Listening on http://127.0.0.1:8098 (Ctrl+C to stop)");
    axum::serve(listener, app).await?;
    Ok(())
}
