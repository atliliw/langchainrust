//! Read-only trace page plus text entry and an interactive action form
//! (0.37.0 F13 HTTP page; protocol-level MCP Apps example lives in
//! `mcp_apps_host`).
//!
//! Runs a local HTTP server (no provider key, no network) on 127.0.0.1:8098:
//!
//! - `GET  /login`                         — token entry page (no trace data)
//! - `POST /session`                       — exchanges a valid token for an HttpOnly cookie
//! - `GET  /`                              — escaped HTML timeline with plain POST forms
//! - `GET  /trace.txt`                     — the same trace and pending actions as text
//! - `POST /actions`                       — submit an answer via form
//! - `POST /v1/runs/{run_id}/actions`      — the same endpoint targeted by the HTML forms
//!
//! The page carries no scripts and no execution credentials. A cryptographically
//! random session token is generated at startup and bound to the configured
//! owner; the page, text view and action endpoints require either the
//! `x-session-token` header (CLI/text clients), the `Authorization: Bearer`
//! header, or the HttpOnly session cookie obtained from `POST /session`. The
//! token is never accepted from the URL query, is never rendered into the HTML
//! source, and the actor is resolved only from the token binding. Responses
//! carrying trace data set `Cache-Control: no-store`. Missing/wrong tokens are
//! rejected with 403. Stale pages, duplicate submissions and invalid values are
//! rejected by `TraceActionLog`.
//!
//! Run:
//! ```bash
//! cargo run -p lc-runtime --example mcp_apps_trace
//! cargo run -p lc-runtime --example mcp_apps_trace -- --self-check
//! # copy the printed session token:
//! TOKEN=<printed token>
//! curl -s -H "x-session-token: $TOKEN" http://127.0.0.1:8098/trace.txt
//! curl -s -H "x-session-token: $TOKEN" -X POST http://127.0.0.1:8098/v1/runs/demo-run-1/actions \
//!   -d 'action_id=answer:q-1&expected_version=6&request_id=req-1&value=scope+B'
//! # browser: open http://127.0.0.1:8098/login and paste the token
//! ```
//!
//! The session cookie is `HttpOnly; SameSite=Strict` but intentionally not
//! `Secure` because this local demo serves plain HTTP on 127.0.0.1; when
//! exposing a similar page behind HTTPS, add `Secure`. HTML responses also send
//! `X-Frame-Options: DENY` and a restrictive `Content-Security-Policy`
//! (`default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'`).
//!
//! Owner defaults to `demo`; override with `LC_MCP_APPS_OWNER`.

use std::sync::Arc;

use axum::extract::{Form, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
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
    session_token: String,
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

#[derive(Debug, Deserialize)]
struct LoginForm {
    token: String,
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

fn render_page(view: &TraceView) -> String {
    // The page never embeds the session token; browsers authenticate with the
    // HttpOnly cookie set by `POST /session` (or an explicit header for CLI).
    view.render_html()
}

fn bearer_token(headers: &HeaderMap) -> Option<String> {
    let value = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())?
        .trim();
    let mut parts = value.split_whitespace();
    let scheme = parts.next()?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some(token.to_string())
}

fn cookie_token(headers: &HeaderMap) -> Option<String> {
    let cookies = headers.get("cookie")?.to_str().ok()?;
    cookies.split(';').find_map(|pair| {
        let (name, value) = pair.trim().split_once('=')?;
        (name == "lc_session")
            .then(|| value.trim().to_string())
            .filter(|value| !value.is_empty())
    })
}

fn header_token(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-session-token")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| bearer_token(headers))
        .or_else(|| cookie_token(headers))
}

fn token_ok(state: &AppState, token: Option<&str>) -> bool {
    token.is_some_and(|token| lc_core::constant_time_eq(token, &state.session_token))
}

fn unauthorized() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({"error": "invalid or missing session token"})),
    )
        .into_response()
}

fn no_store_html(body: String) -> Response {
    (
        StatusCode::OK,
        [
            ("content-type", "text/html; charset=utf-8"),
            ("cache-control", "no-store"),
            ("x-frame-options", "DENY"),
            (
                "content-security-policy",
                "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
            ),
        ],
        body,
    )
        .into_response()
}

async fn login_page() -> Response {
    let body =
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Trace login</title></head>\
<body><h1>Trace session</h1><form method=\"post\" action=\"/session\">\
<label>Session token <input type=\"password\" name=\"token\" autocomplete=\"off\"></label> \
<button type=\"submit\">Open trace</button></form></body></html>"
            .to_string();
    no_store_html(body)
}

async fn create_session(
    State(state): State<Arc<AppState>>,
    Form(form): Form<LoginForm>,
) -> Response {
    if !token_ok(&state, Some(form.token.trim())) {
        return unauthorized();
    }
    let cookie = format!(
        "lc_session={}; HttpOnly; SameSite=Strict; Path=/",
        state.session_token
    );
    let view = state.view.lock().await;
    (
        StatusCode::OK,
        [
            ("content-type", "text/html; charset=utf-8"),
            ("cache-control", "no-store"),
            ("x-frame-options", "DENY"),
            (
                "content-security-policy",
                "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
            ),
            ("set-cookie", cookie.as_str()),
        ],
        render_page(&view),
    )
        .into_response()
}

async fn index(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let token = header_token(&headers);
    if !token_ok(&state, token.as_deref()) {
        return unauthorized();
    }
    let view = state.view.lock().await;
    no_store_html(render_page(&view))
}

async fn trace_text(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let token = header_token(&headers);
    if !token_ok(&state, token.as_deref()) {
        return unauthorized();
    }
    let view = state.view.lock().await;
    (
        StatusCode::OK,
        [
            ("content-type", "text/plain; charset=utf-8"),
            ("cache-control", "no-store"),
        ],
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
    let token = header_token(&headers);
    if !token_ok(&state, token.as_deref()) {
        return unauthorized();
    }
    if let Some(run_id) = path_run_id {
        if run_id != state.run_id {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": "run not found"})),
            )
                .into_response();
        }
    }
    let actor = state.owner.clone();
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
    match log.submit(&view, Some(actor.as_str()), request) {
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
        .route("/login", get(login_page))
        .route("/session", post(create_session))
        .route("/", get(index))
        .route("/trace.txt", get(trace_text))
        .route("/actions", post(submit_action_root))
        .route("/v1/runs/{run_id}/actions", post(submit_action_for_run))
        .with_state(state)
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS CSPRNG is required for session tokens");
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn build_state() -> Arc<AppState> {
    let owner = configured_owner();
    Arc::new(AppState {
        view: Mutex::new(demo_trace(&owner)),
        log: Mutex::new(TraceActionLog::new()),
        run_id: DEFAULT_RUN_ID.to_string(),
        owner,
        session_token: generate_session_token(),
    })
}

/// In-process HTTP self-check (`--self-check`): verifies the page, text view,
/// token authorization (header and HttpOnly cookie; no URL query), stale
/// rejection and duplicate idempotency without a port.
async fn self_check() -> Result<(), Box<dyn std::error::Error>> {
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let state = build_state();
    let token = state.session_token.clone();
    assert_eq!(token.len(), 64, "CSPRNG token must be 256 bits of hex");
    let version = state.view.lock().await.version;
    let app = build_router(Arc::clone(&state));

    // Unauthenticated page/text are rejected.
    let no_token = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty())?)
        .await?;
    assert_eq!(no_token.status(), StatusCode::FORBIDDEN);
    // A valid token in the URL query must NOT authenticate.
    for uri in [
        format!("/?token={token}"),
        format!("/trace.txt?token={token}"),
    ] {
        let query = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty())?)
            .await?;
        assert_eq!(query.status(), StatusCode::FORBIDDEN);
    }
    let wrong_token = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/trace.txt")
                .header("x-session-token", "intruder")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(wrong_token.status(), StatusCode::FORBIDDEN);
    // Bearer parsing is scheme-case-insensitive and tolerates extra whitespace.
    let bearer = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/trace.txt")
                .header("authorization", format!("bEaReR   {token}"))
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(bearer.status(), StatusCode::OK);

    // Login page has no trace data; POST /session exchanges the token for an
    // HttpOnly cookie.
    let login = app
        .clone()
        .oneshot(Request::builder().uri("/login").body(Body::empty())?)
        .await?;
    assert_eq!(login.status(), StatusCode::OK);
    assert_eq!(
        login
            .headers()
            .get("x-frame-options")
            .and_then(|value| value.to_str().ok()),
        Some("DENY")
    );
    assert!(login
        .headers()
        .get("content-security-policy")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("frame-ancestors 'none'")));
    let bad_session = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/session")
                .header("content-type", "application/x-www-form-urlencoded")
                .body(Body::from("token=intruder"))?,
        )
        .await?;
    assert_eq!(bad_session.status(), StatusCode::FORBIDDEN);
    let session = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/session")
                .header("content-type", "application/x-www-form-urlencoded")
                .body(Body::from(format!("token={token}")))?,
        )
        .await?;
    assert_eq!(session.status(), StatusCode::OK);
    let set_cookie = session
        .headers()
        .get("set-cookie")
        .and_then(|value| value.to_str().ok())
        .expect("POST /session must set a cookie")
        .to_string();
    assert!(set_cookie.contains("HttpOnly") && set_cookie.contains("SameSite=Strict"));
    assert_eq!(
        session
            .headers()
            .get("x-frame-options")
            .and_then(|value| value.to_str().ok()),
        Some("DENY")
    );
    let cookie = set_cookie.split(';').next().unwrap_or_default().to_string();
    let session_page = String::from_utf8(session.into_body().collect().await?.to_bytes().to_vec())?;
    assert!(
        !session_page.contains(&token),
        "token must not be rendered in HTML"
    );
    assert!(session_page.contains("/v1/runs/demo-run-1/actions"));

    let page = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/")
                .header("x-session-token", &token)
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(page.status(), StatusCode::OK);
    assert_eq!(
        page.headers()
            .get("cache-control")
            .and_then(|value| value.to_str().ok()),
        Some("no-store")
    );
    let page = String::from_utf8(page.into_body().collect().await?.to_bytes().to_vec())?;
    assert!(page.contains("/v1/runs/demo-run-1/actions"));
    assert!(!page.contains(&token), "token must not be rendered in HTML");
    assert!(!page.contains("name=\"session_token\""));
    assert!(!page.contains("name=\"actor\""));
    assert!(!page.contains("sk-demo-secret"));

    let text = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/trace.txt")
                .header("x-session-token", &token)
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(text.status(), StatusCode::OK);
    let text = String::from_utf8(text.into_body().collect().await?.to_bytes().to_vec())?;
    assert!(text.contains("answer:q-1") && text.contains("approval:call-approval"));

    let cookie_text = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/trace.txt")
                .header("cookie", &cookie)
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(cookie_text.status(), StatusCode::OK);

    let form = |token_header: Option<&str>, cookie: Option<&str>, body: String| {
        let app = app.clone();
        let token_header = token_header.map(str::to_string);
        let cookie = cookie.map(str::to_string);
        async move {
            let mut builder = Request::builder()
                .method("POST")
                .uri("/v1/runs/demo-run-1/actions")
                .header("content-type", "application/x-www-form-urlencoded");
            if let Some(token) = token_header {
                builder = builder.header("x-session-token", token);
            }
            if let Some(cookie) = cookie {
                builder = builder.header("cookie", cookie);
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
    // Missing token / spoofed actor / old form token -> 403.
    let no_token = form(
        None,
        None,
        format!(
            "action_id=answer%3Aq-1&expected_version={version}&request_id=req-none&value=scope+B"
        ),
    )
    .await;
    assert_eq!(no_token.status(), StatusCode::FORBIDDEN);
    let spoofed = form(
        Some("intruder"),
        None,
        format!(
            "action_id=answer%3Aq-1&expected_version={version}&request_id=req-bad&value=scope+B&actor=intruder"
        ),
    )
    .await;
    assert_eq!(spoofed.status(), StatusCode::FORBIDDEN);
    let form_token = form(
        None,
        None,
        format!(
            "action_id=answer%3Aq-1&expected_version={version}&request_id=req-form&value=scope+B&session_token={token}"
        ),
    )
    .await;
    assert_eq!(form_token.status(), StatusCode::FORBIDDEN);

    // Correct session token -> accepted; the server resolves the actor from the
    // token binding, not from any client-provided field.
    let answer_body = format!(
        "action_id=answer%3Aq-1&expected_version={version}&request_id=req-ok&value=scope+B"
    );
    let accepted = form(Some(&token), None, answer_body.clone()).await;
    assert_eq!(accepted.status(), StatusCode::OK);
    let accepted: serde_json::Value =
        serde_json::from_slice(&accepted.into_body().collect().await?.to_bytes())?;
    assert_eq!(accepted["status"], "accepted");
    let after_answer = accepted["resulting_version"].as_u64().expect("version");
    assert_eq!(after_answer, version + 1);

    // Duplicate request id -> duplicate, no new operation.
    let duplicate = form(Some(&token), None, answer_body).await;
    assert_eq!(duplicate.status(), StatusCode::OK);
    let duplicate: serde_json::Value =
        serde_json::from_slice(&duplicate.into_body().collect().await?.to_bytes())?;
    assert_eq!(duplicate["status"], "duplicate");

    // Stale page (old version) -> 409.
    let stale = form(
        Some(&token),
        None,
        format!(
            "action_id=approval%3Acall-approval&expected_version={version}&request_id=req-stale&value=approve"
        ),
    )
    .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);

    // Approval at the current version via the HttpOnly cookie -> accepted.
    let approve = form(
        None,
        Some(&cookie),
        format!(
            "action_id=approval%3Acall-approval&expected_version={after_answer}&request_id=req-approve&value=approve"
        ),
    )
    .await;
    assert_eq!(approve.status(), StatusCode::OK);
    let approve: serde_json::Value =
        serde_json::from_slice(&approve.into_body().collect().await?.to_bytes())?;
    assert_eq!(approve["status"], "accepted");
    println!("self-check passed: page/text/csprng-token/cookie-auth/no-query-token/stale/duplicate/approval");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|arg| arg == "--self-check") {
        return self_check().await;
    }
    let state = build_state();
    let token = state.session_token.clone();
    {
        let view = state.view.lock().await;
        println!("{}", view.render_text());
        println!(
            "\nOwner: {} | pending actions: {} | HTML length: {} bytes",
            state.owner,
            view.pending_actions.len(),
            render_page(&view).len()
        );
    }
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8098").await?;
    println!("Listening on http://127.0.0.1:8098");
    println!("Session token: {token}");
    println!("Browser: open http://127.0.0.1:8098/login and paste the token");
    println!("CLI: curl -H \"x-session-token: $TOKEN\" http://127.0.0.1:8098/trace.txt");
    axum::serve(listener, app).await?;
    Ok(())
}
