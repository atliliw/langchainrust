//! Protocol-level MCP Apps example: trace view, input and approval (0.37.0 F13).
//!
//! Scope is deliberately limited to one runnable example:
//! - an MCP stdio server (newline-delimited JSON-RPC 2.0) exposes a `ui://`
//!   HTML resource (`ui://trace-view`) built from the same redacted
//!   [`TraceView`], a text resource (`trace://run/demo-run-1`) and tools
//!   `trace_text` / `trace_action`;
//! - `trace_action` reuses [`TraceActionLog`] for authorization, expected
//!   version checks, duplicate-request idempotency and value validation;
//! - the default host mode spawns this binary with `--server`, reads the UI
//!   resource, answers the pending input, confirms the pending approval, and
//!   verifies duplicate/stale/unauthorized rejections.
//!
//! Draft / support boundary: this is a scoped MCP Apps-style resource UI over
//! newline-delimited stdio JSON-RPC using MCP protocol version `2024-11-05`
//! (the version advertised in `initialize` and sent by the host) with the
//! standard `resources/list`, `resources/read`, `tools/list`, `tools/call`
//! methods. The newer `2026-07-28` stateless HTTP track and Tasks extension are
//! not exercised by this example. It does not implement a host-specific
//! JavaScript bridge, CSP sandboxing or postMessage protocol; a real MCP Apps
//! host must render the `ui://` HTML resource and route form actions back
//! through `trace_action`. The HTTP page and text entry remain available in
//! `mcp_apps_trace`.
//!
//! Authentication is a local-demo boundary only: the host spawns the server as
//! a child process and passes a random per-run token through the child's
//! environment; the server requires that token on resource/tool methods. This
//! is not a cross-host authentication scheme (same-user processes can inspect
//! the child environment); production hosts must supply their own transport
//! authentication and principal mapping.
//!
//! Run:
//! `cargo run -p lc-runtime --example mcp_apps_host`

use std::sync::Arc;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

use lc_agents::durable::{RunEvent, RunEventKind, ToolOutcome};
use lc_runtime::trace::DEFAULT_MAX_TRACE_TEXT_BYTES;
use lc_runtime::{
    build_trace, redact_trace_text, ActionChannel, TraceActionError, TraceActionLog,
    TraceActionRequest, TraceActionStatus, TraceEntry, TraceEntryKind, TraceExtras, TraceView,
};

const RUN_ID: &str = "demo-run-1";
const UI_URI: &str = "ui://trace-view";
const TEXT_URI: &str = "trace://run/demo-run-1";
const TOKEN_ENV: &str = "LC_MCP_APPS_SERVER_TOKEN";
const OWNER: &str = "demo";
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

struct Session {
    view: TraceView,
    log: TraceActionLog,
}

fn demo_trace() -> TraceView {
    let event = |seq: u64, at_ms: u64, kind: RunEventKind| RunEvent {
        run_id: RUN_ID.to_string(),
        root_run_id: RUN_ID.to_string(),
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
        RUN_ID,
        &events,
        &TraceExtras {
            owner: Some(OWNER.to_string()),
            ..TraceExtras::default()
        },
    )
}

fn server_token_from_env() -> Option<String> {
    std::env::var(TOKEN_ENV)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

fn request_token(params: &Value) -> Option<&str> {
    params
        .get("sessionToken")
        .and_then(Value::as_str)
        .or_else(|| {
            params
                .get("_meta")
                .and_then(|meta| meta.get("sessionToken"))
                .and_then(Value::as_str)
        })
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

// ---------------------------------------------------------------------------
// MCP stdio server (`--server`)
// ---------------------------------------------------------------------------

async fn serve_stdio() -> Result<(), Box<dyn std::error::Error>> {
    let server_token = server_token_from_env();
    let session = Arc::new(Mutex::new(Session {
        view: demo_trace(),
        log: TraceActionLog::new(),
    }));
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut out = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => {
                let response = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {"code": -32700, "message": format!("parse error: {error}")}
                });
                out.write_all(format!("{response}\n").as_bytes()).await?;
                out.flush().await?;
                continue;
            }
        };
        let Some(id) = request.get("id").cloned() else {
            // Notifications (for example notifications/initialized) need no reply.
            continue;
        };
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let params = request.get("params").cloned().unwrap_or(Value::Null);
        let response = dispatch(
            &session,
            server_token.as_deref(),
            id.clone(),
            method,
            params,
        )
        .await;
        out.write_all(format!("{response}\n").as_bytes()).await?;
        out.flush().await?;
    }
    Ok(())
}

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_err(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

fn tool_text(id: Value, text: String, is_error: bool) -> Value {
    rpc_ok(
        id,
        json!({
            "content": [{"type": "text", "text": text}],
            "isError": is_error
        }),
    )
}

async fn dispatch(
    session: &Arc<Mutex<Session>>,
    server_token: Option<&str>,
    id: Value,
    method: &str,
    params: Value,
) -> Value {
    let authenticated = server_token
        .zip(request_token(&params))
        .is_some_and(|(expected, actual)| lc_core::constant_time_eq(expected, actual));
    match method {
        "initialize" => rpc_ok(
            id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"resources": {}, "tools": {}},
                "serverInfo": {"name": "lc-mcp-apps-trace", "version": env!("CARGO_PKG_VERSION")}
            }),
        ),
        "ping" => rpc_ok(id, json!({})),
        "resources/list" => {
            if !authenticated {
                return rpc_err(id, -32001, "unauthorized: invalid or missing session token");
            }
            rpc_ok(
                id,
                json!({
                    "resources": [
                        {"uri": UI_URI, "name": "Trace view", "description": "Redacted trace UI", "mimeType": "text/html"},
                        {"uri": TEXT_URI, "name": "Trace text", "description": "Read-only trace and pending actions", "mimeType": "text/plain"}
                    ]
                }),
            )
        }
        "resources/read" => {
            if !authenticated {
                return rpc_err(id, -32001, "unauthorized: invalid or missing session token");
            }
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            let guard = session.lock().await;
            let (mime, text) = match uri {
                UI_URI => ("text/html", guard.view.render_html()),
                TEXT_URI => ("text/plain", guard.view.render_text()),
                _ => return rpc_err(id, -32002, format!("unknown resource '{uri}'")),
            };
            rpc_ok(
                id,
                json!({"contents": [{"uri": uri, "mimeType": mime, "text": text}]}),
            )
        }
        "tools/list" => {
            if !authenticated {
                return rpc_err(id, -32001, "unauthorized: invalid or missing session token");
            }
            rpc_ok(
                id,
                json!({
                    "tools": [
                        {
                            "name": "trace_action",
                            "description": "Submit an answer, approval decision or operation resolution with expected_version and request_id",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "action_id": {"type": "string"},
                                    "expected_version": {"type": "integer"},
                                    "request_id": {"type": "string"},
                                    "value": {"type": "string"},
                                    "channel": {"type": "string", "enum": ["ui", "text", "api"]}
                                },
                                "required": ["action_id", "expected_version", "request_id", "value"]
                            }
                        },
                        {
                            "name": "trace_text",
                            "description": "Return the redacted read-only trace and pending actions",
                            "inputSchema": {"type": "object", "properties": {}}
                        }
                    ]
                }),
            )
        }
        "tools/call" => {
            if !authenticated {
                return tool_text(id, "action rejected: unauthorized".to_string(), true);
            }
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
            match name {
                "trace_text" => {
                    let guard = session.lock().await;
                    tool_text(id, guard.view.render_text(), false)
                }
                "trace_action" => call_trace_action(session, OWNER, id, &arguments).await,
                other => tool_text(id, format!("unknown tool '{other}'"), true),
            }
        }
        other => rpc_err(id, -32601, format!("method not found: {other}")),
    }
}

async fn call_trace_action(
    session: &Arc<Mutex<Session>>,
    actor: &str,
    id: Value,
    arguments: &Value,
) -> Value {
    let action_id = arguments
        .get("action_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let expected_version = arguments
        .get("expected_version")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let request_id = arguments
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let value = arguments
        .get("value")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let channel = match arguments.get("channel").and_then(Value::as_str) {
        Some("text") => ActionChannel::Text,
        Some("api") => ActionChannel::Api,
        _ => ActionChannel::Ui,
    };
    let request = TraceActionRequest::new(
        action_id.clone(),
        expected_version,
        request_id.clone(),
        channel,
    )
    .with_value(value.clone());
    let mut guard = session.lock().await;
    let Session { view, log } = &mut *guard;
    match log.submit(view, Some(actor), request) {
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
                            result.action_id, result.channel, value
                        ),
                        DEFAULT_MAX_TRACE_TEXT_BYTES,
                    ),
                    detail: None,
                    state: Some("accepted".to_string()),
                });
            }
            let text = serde_json::to_string(&result).unwrap_or_else(|_| "{}".to_string());
            tool_text(id, text, false)
        }
        Err(error) => {
            let status = match error {
                TraceActionError::Unauthorized => "unauthorized",
                TraceActionError::StalePage { .. } => "stale",
                TraceActionError::UnknownAction(_) | TraceActionError::InvalidValue(_) => "invalid",
            };
            tool_text(id, format!("{status}: {error}"), true)
        }
    }
}

// ---------------------------------------------------------------------------
// Host mode (default)
// ---------------------------------------------------------------------------

struct Client {
    child: tokio::process::Child,
    stdin: Option<tokio::process::ChildStdin>,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    next_id: u64,
    session_token: String,
}

impl Drop for Client {
    fn drop(&mut self) {
        // `kill_on_drop(true)` reaps the child asynchronously; try_wait covers
        // the common already-exited case without blocking the runtime.
        let _ = self.child.start_kill();
        let _ = self.child.try_wait();
    }
}

impl Client {
    async fn connect(
        server_token: &str,
        session_token: &str,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let exe = std::env::current_exe()?;
        let mut child = tokio::process::Command::new(exe)
            .arg("--server")
            .env(TOKEN_ENV, server_token)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .kill_on_drop(true)
            .spawn()?;
        let Some(stdin) = child.stdin.take() else {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err("missing child stdin".into());
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err("missing child stdout".into());
        };
        Ok(Self {
            child,
            stdin: Some(stdin),
            lines: BufReader::new(stdout).lines(),
            next_id: 1,
            session_token: session_token.to_string(),
        })
    }

    async fn write_message(&mut self, message: &Value) -> Result<(), String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "child stdin is closed".to_string())?;
        stdin
            .write_all(format!("{message}\n").as_bytes())
            .await
            .map_err(|error| error.to_string())?;
        stdin.flush().await.map_err(|error| error.to_string())
    }

    async fn request(&mut self, method: &str, mut params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        if !params.is_object() {
            params = json!({});
        }
        if let Some(object) = params.as_object_mut() {
            object.insert("sessionToken".to_string(), json!(self.session_token));
        }
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.write_message(&message).await?;
        let line = tokio::time::timeout(REQUEST_TIMEOUT, self.lines.next_line())
            .await
            .map_err(|_| format!("MCP request '{method}' timed out"))?
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "server closed stdout".to_string())?;
        let response: Value = serde_json::from_str(&line)
            .map_err(|error| format!("invalid JSON-RPC response `{line}`: {error}"))?;
        if let Some(error) = response.get("error") {
            return Err(error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("MCP error")
                .to_string());
        }
        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let message = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.write_message(&message).await
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<(String, bool), String> {
        let result = self
            .request("tools/call", json!({"name": name, "arguments": arguments}))
            .await?;
        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let text = result
            .pointer("/content/0/text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        Ok((text, is_error))
    }

    async fn close(mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.shutdown().await;
        }
        let _ = self.child.wait().await;
    }
}

fn parse_version(trace_text: &str) -> u64 {
    trace_text
        .lines()
        .find_map(|line| line.strip_prefix("version: "))
        .and_then(|value| value.trim().parse().ok())
        .expect("trace text contains `version: N`")
}

async fn run_host() -> Result<(), Box<dyn std::error::Error>> {
    let token = generate_session_token();
    let mut client = Client::connect(&token, &token).await?;
    client
        .request("initialize", json!({"protocolVersion": "2024-11-05"}))
        .await?;
    client
        .notify("notifications/initialized", json!({}))
        .await?;

    let resources = client.request("resources/list", json!({})).await?;
    let uris: Vec<&str> = resources["resources"]
        .as_array()
        .map(|items| items.iter().filter_map(|r| r["uri"].as_str()).collect())
        .unwrap_or_default();
    assert!(uris.contains(&UI_URI), "UI resource missing: {uris:?}");

    let ui = client
        .request("resources/read", json!({"uri": UI_URI}))
        .await?;
    let html = ui["contents"][0]["text"].as_str().unwrap_or_default();
    assert!(html.contains("mimeType") || html.contains("<html"));
    assert!(html.contains("answer:q-1"));
    assert!(html.contains("approval:call-approval"));
    assert!(
        !html.contains("sk-demo-secret"),
        "secret leaked into UI resource"
    );
    println!("host: read UI resource ({} bytes, redacted)", html.len());

    let (trace_text, is_error) = client.call_tool("trace_text", json!({})).await?;
    assert!(!is_error);
    let version = parse_version(&trace_text);
    assert!(
        trace_text.contains("expected_version="),
        "pending actions missing"
    );
    println!("host: trace text version={version}");

    // Answer the pending input.
    let (text, is_error) = client
        .call_tool(
            "trace_action",
            json!({
                "action_id": "answer:q-1",
                "expected_version": version,
                "request_id": "host-req-1",
                "value": "scope B"
            }),
        )
        .await?;
    assert!(!is_error, "answer failed: {text}");
    assert!(
        text.contains("\"status\":\"accepted\""),
        "unexpected result: {text}"
    );
    let after_answer = version + 1;

    // Duplicate request_id returns the original result, no second operation.
    let (duplicate, is_error) = client
        .call_tool(
            "trace_action",
            json!({
                "action_id": "answer:q-1",
                "expected_version": version,
                "request_id": "host-req-1",
                "value": "scope B"
            }),
        )
        .await?;
    assert!(!is_error, "duplicate failed: {duplicate}");
    assert!(
        duplicate.contains("\"status\":\"duplicate\""),
        "unexpected duplicate: {duplicate}"
    );

    // Stale page version is rejected.
    let (stale, is_error) = client
        .call_tool(
            "trace_action",
            json!({
                "action_id": "approval:call-approval",
                "expected_version": version,
                "request_id": "host-req-stale",
                "value": "approve"
            }),
        )
        .await?;
    assert!(is_error, "stale action must fail");
    assert!(stale.contains("stale"), "unexpected stale error: {stale}");

    // Confirm the pending approval at the current version.
    let (approved, is_error) = client
        .call_tool(
            "trace_action",
            json!({
                "action_id": "approval:call-approval",
                "expected_version": after_answer,
                "request_id": "host-req-2",
                "value": "approve"
            }),
        )
        .await?;
    assert!(!is_error, "approval failed: {approved}");
    assert!(approved.contains("\"status\":\"accepted\""));
    println!("host: input answered, duplicate/stale rejected, approval confirmed");
    client.close().await;

    // Unauthenticated/incorrect token cannot read or act.
    let mut intruder = Client::connect(&token, "intruder-token").await?;
    intruder
        .request("initialize", json!({"protocolVersion": "2024-11-05"}))
        .await?;
    for (method, params) in [
        ("resources/list", json!({})),
        ("resources/read", json!({"uri": UI_URI})),
        ("tools/list", json!({})),
    ] {
        let error = intruder
            .request(method, params)
            .await
            .expect_err("intruder must not list or read trace resources/tools");
        assert!(
            error.contains("unauthorized"),
            "unexpected error for {method}: {error}"
        );
    }
    let (action_error, is_error) = intruder
        .call_tool(
            "trace_action",
            json!({
                "action_id": "answer:q-1",
                "expected_version": version,
                "request_id": "intruder-req",
                "value": "scope X"
            }),
        )
        .await?;
    assert!(is_error && action_error.contains("unauthorized"));
    intruder.close().await;
    println!("host: unauthorized session token rejected for resource read and action");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|arg| arg == "--server") {
        return serve_stdio().await;
    }
    println!("=== MCP Apps trace example (stdio JSON-RPC host + server) ===");
    run_host().await?;
    println!("MCP Apps host demo complete.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_runtime::TracePendingKind;

    #[test]
    fn demo_trace_has_input_and_approval_actions_and_redacts_secret() {
        let view = demo_trace();
        let actions: Vec<String> = view
            .pending_actions
            .iter()
            .map(|action| action.action_id.clone())
            .collect();
        assert!(actions.contains(&"answer:q-1".to_string()));
        assert!(actions.contains(&"approval:call-approval".to_string()));
        let html = view.render_html();
        assert!(!html.contains("sk-demo-secret"));
        assert!(html.contains("[REDACTED]"));
        let kinds: Vec<TracePendingKind> = view
            .pending_actions
            .iter()
            .map(|action| action.kind)
            .collect();
        assert!(kinds.contains(&TracePendingKind::AnswerInput));
        assert!(kinds.contains(&TracePendingKind::ConfirmApproval));
    }

    #[test]
    fn session_tokens_are_256_bit_hex_and_unique() {
        let first = generate_session_token();
        let second = generate_session_token();
        assert_eq!(first.len(), 64);
        assert!(first.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(first, second);
    }
}
