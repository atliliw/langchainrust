//! Official MCP **Streamable HTTP server** transport (B1, 0.22.4).
//!
//! Server counterpart of [`super::streamable_http::StreamableHttpTransport`]:
//! exposes an [`MCPServer`] over the 2025-03-26 Streamable HTTP protocol so
//! that official TS/Python SDK clients (and [`crate::StreamableMcpClient`])
//! can connect:
//!
//! - one POST endpoint; `GET`/`DELETE` get 405 (server-initiated SSE is not
//!   offered — an honest, spec-allowed boundary);
//! - `initialize` creates an opaque session id returned as `Mcp-Session-Id`;
//!   every later message must echo it (missing → 400, unknown → 404);
//! - notifications (messages without an `id`) answer HTTP 202;
//! - responses are content-negotiated: `application/json` by default, an SSE
//!   `event: message` frame when the client only accepts `text/event-stream`;
//! - `415`/`406` enforce the JSON-RPC content types; an optional
//!   [`crate::auth::TokenValidator`] rejects bad bearer tokens with 401 and a
//!   `WWW-Authenticate: Bearer` challenge the client OAuth layer can parse.
//!
//! One request is served per connection (`Connection: close`): official
//! clients issue a fresh POST per JSON-RPC message, so correctness and session
//! semantics stay simple without HTTP keep-alive bookkeeping.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;

use crate::protocol::{MCPRequest, MCPResponse};
use crate::server::{
    read_http_request, HttpRequest, MCPServer, HTTP_MAX_CONCURRENT_CONNECTIONS,
    HTTP_READ_TIMEOUT_SECS,
};

/// Idle sessions older than this are swept away on the next `initialize`,
/// bounding the in-memory session table.
const SESSION_TTL: Duration = Duration::from_secs(60 * 60);

/// P0-6 (H7): hard ceiling on concurrent live sessions. TTL alone only bounds by
/// *age*, so a caller that `initialize`s faster than the TTL retires them can
/// grow the in-memory session table without bound → memory-exhaustion DoS. When
/// the table is at this capacity a new `initialize` is rejected (503), never
/// silently evicting an active session mid-use. Sized for real workloads while
/// still failing closed under an unbounded initialize flood.
const MAX_SESSIONS: usize = 1024;

/// A live Streamable HTTP session.
struct Session {
    /// Set once the client sends `notifications/initialized`.
    initialized: bool,
    protocol_version: String,
    born: Instant,
    /// Principal that created this session (when authentication is enabled).
    /// Requests carrying the same session id with a different principal are
    /// rejected so two authenticated tenants cannot share session state.
    principal: Option<lc_core::Principal>,
}

/// Shared state behind the accept loop.
struct StreamableState {
    server: Arc<MCPServer>,
    sessions: Mutex<HashMap<String, Session>>,
}

/// Entry point used by [`MCPServer::serve_streamable_http`]; spawns the accept
/// loop and returns the endpoint URL.
pub(crate) fn serve(server: Arc<MCPServer>, listener: TcpListener) -> String {
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_default();
    let state = Arc::new(StreamableState {
        server,
        sessions: Mutex::new(HashMap::new()),
    });
    let semaphore = Arc::new(Semaphore::new(HTTP_MAX_CONCURRENT_CONNECTIONS));

    tokio::spawn(async move {
        loop {
            let (sock, _) = match listener.accept().await {
                Ok(pair) => pair,
                Err(_) => break,
            };
            let state = state.clone();
            let permit = match semaphore.clone().acquire_owned().await {
                Ok(p) => p,
                Err(_) => continue,
            };
            tokio::spawn(async move {
                let _permit = permit; // released when the connection ends
                let mut sock = sock;
                let read = tokio::time::timeout(
                    Duration::from_secs(HTTP_READ_TIMEOUT_SECS),
                    read_http_request(&mut sock),
                )
                .await;
                let request = match read {
                    Ok(Ok(req)) => req,
                    Ok(Err(())) => return, // closed / malformed transport
                    Err(_) => {
                        // Slow loris: reap without spending a response.
                        return;
                    }
                };
                let _ = handle_connection(&state, request, &mut sock).await;
            });
        }
    });

    format!("http://{addr}/mcp")
}

async fn handle_connection(
    state: &Arc<StreamableState>,
    request: HttpRequest,
    sock: &mut TcpStream,
) -> io::Result<()> {
    let mut request_line = request.first_line.splitn(3, ' ');
    let http_method = request_line.next().unwrap_or_default();
    if http_method != "POST" {
        return write_plain(sock, 405, "Method Not Allowed", &[("Allow", "POST")], b"").await;
    }

    let header = |name: &str| -> Option<&str> {
        request
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };

    // Authenticate before content negotiation (same validator as the
    // stateless track): unauthenticated callers must get the challenge, not a
    // 406 caused by their HTTP stack's default `Accept: */*`.
    let mut request_principal: Option<lc_core::Principal> = None;
    if let Some(validator) = state.server.token_validator() {
        let token = header("authorization").and_then(crate::server::parse_bearer_token);
        let claims = match token {
            Some(t) => validator.validate(t).await.ok(),
            None => None,
        };
        match claims {
            Some(claims) => {
                request_principal = state.server.principal_from_claims(&claims);
            }
            None => {
                return write_plain(
                    sock,
                    401,
                    "Unauthorized",
                    &[("WWW-Authenticate", r#"Bearer realm="langchainrust-mcp""#)],
                    b"",
                )
                .await;
            }
        }
    }

    // Content negotiation and content type (2025-03-26 §5.1).
    let content_type = header("content-type").unwrap_or("");
    if !content_type_is_json(content_type) {
        return write_plain(
            sock,
            415,
            "Unsupported Media Type",
            &[("Accept", "application/json")],
            b"expected application/json",
        )
        .await;
    }
    let sse_only = match response_mode(header("accept")) {
        AcceptMode::Json => false,
        AcceptMode::Sse => true,
        AcceptMode::None => {
            return write_plain(
                sock,
                406,
                "Not Acceptable",
                &[("Accept", "application/json, text/event-stream")],
                b"",
            )
            .await;
        }
    };

    let body = match &request.body {
        Some(b) => b.as_str(),
        None => {
            return write_plain(sock, 400, "Bad Request", &[], b"missing request body").await;
        }
    };
    let message: Value = match serde_json::from_str(body) {
        Ok(Value::Object(map)) if map.contains_key("method") => Value::Object(map),
        _ => {
            // JSON-RPC parse error: 400 with an id-null error envelope.
            let envelope = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32700, "message": "parse error"},
            });
            return write_envelope(sock, 400, false, None, &envelope).await;
        }
    };
    let method = message
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let given_session = header("mcp-session-id").map(str::to_string);

    // Notifications (no id) → 202 Accepted.
    if message.get("id").is_none() {
        let session_id = match require_session(state, given_session, request_principal.as_ref()) {
            Ok(id) => id,
            Err(status) => return write_plain(sock, status.0, status.1, &[], b"").await,
        };
        if method == "notifications/initialized" {
            if let Some(session) = state
                .sessions
                .lock()
                .expect("session lock")
                .get_mut(&session_id)
            {
                session.initialized = true;
            }
        }
        state
            .server
            .handle_notification_scoped(Some(&session_id), &method, message.get("params").cloned())
            .await;
        return write_plain(
            sock,
            202,
            "Accepted",
            &[("Mcp-Session-Id", &session_id)],
            b"",
        )
        .await;
    }

    if method == "initialize" {
        if given_session.is_some() {
            return write_plain(
                sock,
                400,
                "Bad Request",
                &[],
                b"initialize must not carry Mcp-Session-Id",
            )
            .await;
        }
        let (id_value, typed_request) = match coerce_request(message) {
            Ok(pair) => pair,
            Err(()) => return write_plain(sock, 400, "Bad Request", &[], b"invalid request").await,
        };
        let response = state
            .server
            .handle_request_with_context(None, request_principal.clone(), typed_request)
            .await;
        if response.error.is_some() {
            let envelope = envelope_with_id(&id_value, &response);
            return write_envelope(sock, 400, sse_only, None, &envelope).await;
        }
        // The response format is selected by initialize, rather than by
        // request headers that can vary as a client reconnects.
        let negotiated = response
            .result
            .as_ref()
            .and_then(|r| r.get("protocolVersion"))
            .and_then(Value::as_str)
            .unwrap_or(crate::MCP_VERSION);
        let session_id = match insert_session(state, request_principal.clone(), negotiated) {
            Ok(id) => id,
            Err(()) => {
                return write_plain(sock, 503, "Service Unavailable", &[], b"too many sessions")
                    .await
            }
        };
        let envelope = versioned_envelope(&id_value, &response, negotiated);
        return write_envelope(
            sock,
            200,
            sse_only,
            Some(SessionHeaders {
                session_id: &session_id,
                protocol_version: Some(negotiated),
            }),
            &envelope,
        )
        .await;
    }

    // Ordinary request: needs a live, initialized session.
    let session_id = match require_session(state, given_session, request_principal.as_ref()) {
        Ok(id) => id,
        Err(status) => return write_plain(sock, status.0, status.1, &[], b"").await,
    };
    let protocol_version = {
        let sessions = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions
            .get(&session_id)
            .filter(|session| session.initialized)
            .map(|session| session.protocol_version.clone())
    };
    let Some(protocol_version) = protocol_version else {
        return write_plain(sock, 400, "Bad Request", &[], b"session not initialized").await;
    };

    let (id_value, typed_request) = match coerce_request(message) {
        Ok(pair) => pair,
        Err(()) => return write_plain(sock, 400, "Bad Request", &[], b"invalid request").await,
    };
    // F1/H3: thread the session scope so cancellation (and any future
    // per-session state) is keyed by (session, id), preventing cross-session
    // id collisions from cancelling the wrong in-flight tool call.
    let response = state
        .server
        .handle_request_with_context(Some(&session_id), request_principal, typed_request)
        .await;
    let envelope = versioned_envelope(&id_value, &response, &protocol_version);
    write_envelope(
        sock,
        200,
        sse_only,
        Some(SessionHeaders {
            session_id: &session_id,
            protocol_version: None,
        }),
        &envelope,
    )
    .await
}

/// How the client wants responses encoded, derived from `Accept`.
enum AcceptMode {
    Json,
    Sse,
    /// Neither supported content type accepted.
    None,
}

fn response_mode(accept: Option<&str>) -> AcceptMode {
    let Some(accept) = accept else {
        // Missing Accept: the spec lets a server assume a Streamable HTTP client.
        return AcceptMode::Json;
    };
    // M-5: honor RFC 9110 `q`-values. A range with `q=0` is *not acceptable* and
    // must never be selected — `text/event-stream;q=0, */*` previously still
    // picked SSE, violating the client's explicit refusal.
    let q_is_zero = |v: &str| -> bool {
        // RFC 9110 lower-bounds `q` at 0.000; any form that numerically equals 0
        // ("0", "0.0", "0.000", "-0") is *not acceptable*. The previous
        // string-trim trick misread `q=0.000` (trailing zeros trimmed left a
        // non-empty "0"), so parse numerically instead — safe for "-0".
        v.trim().parse::<f64>().map(|q| q == 0.0).unwrap_or(false)
    };
    let mut media_ranges: Vec<&str> = Vec::new();
    for part in accept.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let mut pieces = part.split(';');
        let media = pieces.next().unwrap_or("").trim();
        let q_val = pieces.find_map(|p| {
            p.split_once('=').and_then(|(k, v)| {
                if k.trim().eq_ignore_ascii_case("q") {
                    Some(v.trim())
                } else {
                    None
                }
            })
        });
        if q_val.is_some_and(q_is_zero) {
            continue; // explicitly not acceptable to the client
        }
        media_ranges.push(media);
    }
    let listed = |want: &str| media_ranges.iter().any(|m| m.eq_ignore_ascii_case(want));
    let wildcard = media_ranges
        .iter()
        .any(|m| m.eq_ignore_ascii_case("*/*") || m.eq_ignore_ascii_case("application/*"));
    if listed("application/json") {
        return AcceptMode::Json;
    }
    if listed("text/event-stream") {
        return AcceptMode::Sse;
    }
    // A generic HTTP client (reqwest, curl, browsers) sends `*/*`; RFC 9110
    // matches it against application/json, so the direct JSON response stands.
    if wildcard {
        AcceptMode::Json
    } else {
        AcceptMode::None
    }
}

/// Streamable HTTP accepts `application/json` (parameters like `charset`
/// ignored) and the JSON-RPC alias `application/json-rpc`.
fn content_type_is_json(value: &str) -> bool {
    let media = value.split(';').next().unwrap_or("").trim();
    media.eq_ignore_ascii_case("application/json")
        || media.eq_ignore_ascii_case("application/json-rpc")
}

fn require_session(
    state: &Arc<StreamableState>,
    given: Option<String>,
    principal: Option<&lc_core::Principal>,
) -> Result<String, (u16, &'static str)> {
    let session_id = given.ok_or((400u16, "Bad Request"))?;
    let mut sessions = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
    if !sessions.contains_key(&session_id) {
        return Err((404, "Not Found"));
    }
    // Liveness touch (born doubles as last-seen; TTL sweep only needs a bound).
    if let Some(session) = sessions.get_mut(&session_id) {
        if session.principal.as_ref() != principal {
            return Err((403, "Forbidden"));
        }
        session.born = Instant::now();
    }
    Ok(session_id)
}

fn insert_session(
    state: &Arc<StreamableState>,
    principal: Option<lc_core::Principal>,
    protocol_version: &str,
) -> Result<String, ()> {
    let mut sessions = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
    // Opportunistic TTL sweep (age bound).
    let now = Instant::now();
    // F-18: a session retired by the TTL must ALSO drop its resource-subscription
    // interest (keyed by session id in the shared registry). If it leaked, a
    // long-lived sequence of short sessions could fill the 1-M-subscription
    // table and shut new clients out with -32011, even though each session was
    // individually short-lived.
    let mut expired = Vec::new();
    sessions.retain(|id, s| {
        let live = now.duration_since(s.born) < SESSION_TTL;
        if !live {
            expired.push(id.clone());
        }
        live
    });
    for id in expired {
        unsubscribe_session(state, &id);
    }
    // P0-6 (H7): cap by COUNT as well. Reject rather than evict, so a burst of
    // `initialize`s cannot force out sessions another (legitimate) in-flight
    // request is still using.
    if sessions.len() >= MAX_SESSIONS {
        return Err(());
    }
    let id = new_session_id();
    sessions.insert(
        id.clone(),
        Session {
            initialized: false,
            protocol_version: protocol_version.to_string(),
            born: now,
            principal,
        },
    );
    Ok(id)
}

/// Drops a retiring session's resource-subscription interest so the shared
/// registry does not leak entries for a session the transport no longer
/// recognizes (F-18). A no-op when no subscription registry is attached.
fn unsubscribe_session(state: &Arc<StreamableState>, session_id: &str) {
    if let Some(subs) = state.server.subscriptions() {
        subs.unsubscribe_all(session_id);
    }
}

/// 128-bit opaque hex session id (RFC token charset, unguessable).
fn new_session_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("getrandom always succeeds on supported targets");
    let mut id = String::with_capacity(32);
    for byte in bytes {
        // INVARIANT: 入参是 0..=15 的半字节(>>4 / &0x0f),基数 16 下 from_digit 必为 Some。
        id.push(
            std::char::from_digit(u32::from(byte) >> 4, 16)
                .expect("high nibble 0..=15 is always a valid base-16 digit"),
        );
        id.push(
            std::char::from_digit(u32::from(byte) & 0x0f, 16)
                .expect("low nibble 0..=15 is always a valid base-16 digit"),
        );
    }
    id
}

/// Forces a canonical numeric id for the typed request (so a no-id edge case
/// still deserializes), returning the original (possibly string / null) JSON id
/// so the response echoes it verbatim.
///
/// B8 fix: a **real** request id is preserved, not overwritten with `0` —
/// otherwise `handle_tools_call` registers its `requestId → Notify` cancellation
/// slot under the bogus `Number(0)` and the client's `notifications/cancelled`
/// (which carries the true id) misses it, so every cancel on the Streamable
/// HTTP track is a silent no-op and concurrent requests collide on one slot.
/// Only a genuinely id-less message (a notification that slipped past the
/// no-id routing up-stack) falls back to the canonical `0`.
fn coerce_request(mut message: Value) -> Result<(Value, MCPRequest), ()> {
    let id_value = message.get("id").cloned().unwrap_or(Value::Null);
    if message.get("id").is_none() {
        message["id"] = json!(0u64);
    }
    let typed = serde_json::from_value::<MCPRequest>(message).map_err(|_| ())?;
    Ok((id_value, typed))
}

/// Serializes an [`MCPResponse`] while preserving the request's original id.
fn envelope_with_id(id_value: &Value, response: &MCPResponse) -> Value {
    let mut envelope = json!({
        "jsonrpc": "2.0",
        "id": id_value,
    });
    if let Some(error) = &response.error {
        envelope["error"] = serde_json::to_value(error).unwrap_or(Value::Null);
    } else {
        envelope["result"] = response.result.clone().unwrap_or(Value::Null);
    }
    envelope
}

fn versioned_envelope(id: &Value, response: &MCPResponse, version: &str) -> Value {
    let mut envelope = envelope_with_id(id, response);
    if let Some(result) = envelope.get_mut("result") {
        crate::protocol::restrict_result_to_wire_version(result, version);
    }
    envelope
}

/// Extra headers identifying a session response.
struct SessionHeaders<'a> {
    session_id: &'a str,
    /// `initialize` additionally carries the negotiated protocol version, echoed
    /// in the `MCP-Protocol-Version` header (B8). This makes the header track
    /// accurate instead of hardcoded: a `2024-11-05` stateful handshake echoes
    /// [`MCP_VERSION`], while a sessionless stateless handshake (`2026-07-28`)
    /// echoes [`MCP_VERSION_STATELESS`].
    protocol_version: Option<&'a str>,
}

/// Writes a JSON or SSE-framed JSON-RPC response.
async fn write_envelope(
    sock: &mut TcpStream,
    status: u16,
    as_sse: bool,
    session: Option<SessionHeaders<'_>>,
    envelope: &Value,
) -> io::Result<()> {
    let payload = serde_json::to_vec(envelope).unwrap_or_else(|_| b"{}".to_vec());
    let reason = reason_phrase(status);

    if as_sse {
        let mut body = Vec::with_capacity(payload.len() + 32);
        body.extend_from_slice(b"event: message\r\ndata: ");
        body.extend_from_slice(&payload);
        body.extend_from_slice(b"\r\n\r\n");
        sock.write_all(format!("HTTP/1.1 {status} {reason}\r\n").as_bytes())
            .await?;
        sock.write_all(b"Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n")
            .await?;
        if let Some(session) = &session {
            sock.write_all(format!("Mcp-Session-Id: {}\r\n", session.session_id).as_bytes())
                .await?;
            if let Some(pv) = session.protocol_version {
                sock.write_all(format!("MCP-Protocol-Version: {pv}\r\n").as_bytes())
                    .await?;
            }
        }
        sock.write_all(b"Connection: close\r\n").await?;
        sock.write_all(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes())
            .await?;
        sock.write_all(&body).await?;
    } else {
        sock.write_all(format!("HTTP/1.1 {status} {reason}\r\n").as_bytes())
            .await?;
        sock.write_all(b"Content-Type: application/json\r\n")
            .await?;
        if let Some(session) = &session {
            sock.write_all(format!("Mcp-Session-Id: {}\r\n", session.session_id).as_bytes())
                .await?;
            if let Some(pv) = session.protocol_version {
                sock.write_all(format!("MCP-Protocol-Version: {pv}\r\n").as_bytes())
                    .await?;
            }
        }
        sock.write_all(b"Connection: close\r\n").await?;
        sock.write_all(format!("Content-Length: {}\r\n\r\n", payload.len()).as_bytes())
            .await?;
        sock.write_all(&payload).await?;
    }
    sock.flush().await
}

/// Writes a bare status response (no JSON-RPC body) with caller-chosen headers.
async fn write_plain(
    sock: &mut TcpStream,
    status: u16,
    reason: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> io::Result<()> {
    sock.write_all(format!("HTTP/1.1 {status} {reason}\r\n").as_bytes())
        .await?;
    if !body.is_empty() {
        sock.write_all(b"Content-Type: text/plain; charset=utf-8\r\n")
            .await?;
    }
    for (name, value) in extra_headers {
        sock.write_all(format!("{name}: {value}\r\n").as_bytes())
            .await?;
    }
    sock.write_all(b"Connection: close\r\n").await?;
    sock.write_all(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes())
        .await?;
    sock.write_all(body).await?;
    sock.flush().await
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        _ => "Status",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_negotiation_prefers_json() {
        assert!(matches!(
            response_mode(Some("application/json, text/event-stream")),
            AcceptMode::Json
        ));
        assert!(matches!(
            response_mode(Some("text/event-stream")),
            AcceptMode::Sse
        ));
        assert!(matches!(response_mode(Some("text/html")), AcceptMode::None));
        assert!(matches!(response_mode(None), AcceptMode::Json));
        // Quality parameters / whitespace must not confuse token matching.
        assert!(matches!(
            response_mode(Some("text/event-stream;q=0.9 , application/json ;q=0.8")),
            AcceptMode::Json
        ));
        // Generic HTTP clients send wildcard ranges; direct JSON is acceptable.
        assert!(matches!(response_mode(Some("*/*")), AcceptMode::Json));
        assert!(matches!(
            response_mode(Some("application/*")),
            AcceptMode::Json
        ));
        // Explicit SSE still wins over a bare wildcard when listed first.
        assert!(matches!(
            response_mode(Some("text/event-stream, */*;q=0.1")),
            AcceptMode::Sse
        ));
    }

    #[test]
    fn accept_negotiation_honors_q0_refusal() {
        // M-5 regression: `q=0` means "not acceptable" (RFC 9110) and must never be
        // selected — `text/event-stream;q=0, */*` previously returned SSE.
        assert!(matches!(
            response_mode(Some("text/event-stream;q=0, */*")),
            AcceptMode::Json
        ));
        assert!(matches!(
            response_mode(Some("text/event-stream;q=0 , application/json")),
            AcceptMode::Json
        ));
        // Wildcard whitespace / zero spellings all denote q=0.
        assert!(matches!(
            response_mode(Some("text/event-stream ; Q=0.000, application/json")),
            AcceptMode::Json
        ));
        // Excluding JSON leaves SSE, not a selection error.
        assert!(matches!(
            response_mode(Some("application/json;q=0, text/event-stream")),
            AcceptMode::Sse
        ));
    }

    #[test]
    fn json_content_type_accepts_charset_and_alias() {
        assert!(content_type_is_json("application/json"));
        assert!(content_type_is_json("application/json; charset=utf-8"));
        assert!(content_type_is_json("application/json-rpc"));
        assert!(!content_type_is_json("text/plain"));
    }

    #[test]
    fn string_ids_are_echoed_verbatim() {
        let message = json!({"jsonrpc": "2.0", "id": "req-42", "method": "ping"});
        let (id_value, typed) = coerce_request(message).unwrap();
        assert_eq!(id_value, json!("req-42"));
        // B8/F1: a present string id is preserved on the typed request (not
        // zeroed) — the cancellation table keys by it, and zeroing would let
        // two concurrent string-id requests collide on a single cancellation
        // slot. Only a *missing* id is synthesized as `0`.
        assert_eq!(typed.id, crate::JsonRpcId::String("req-42".to_string()));
        let response = MCPResponse {
            jsonrpc: "2.0".to_string(),
            id: Some(crate::JsonRpcId::String("req-42".to_string())),
            result: Some(json!({})),
            error: None,
        };
        let envelope = envelope_with_id(&id_value, &response);
        assert_eq!(envelope["id"], json!("req-42"));
    }

    #[test]
    fn session_ids_are_unique_hex_tokens() {
        let a = new_session_id();
        let b = new_session_id();
        assert_eq!(a.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn session_table_is_count_bounded() {
        // P0-6 (H7): the in-memory session table stops growing past MAX_SESSIONS
        // and refuses new sessions, so a high initialize rate cannot exhaust
        // memory. TTL (age) alone only bounds by recency; this is the count cap.
        let state = Arc::new(StreamableState {
            server: Arc::new(crate::MCPServer::new()),
            sessions: Mutex::new(HashMap::new()),
        });
        for _ in 0..MAX_SESSIONS {
            assert!(
                insert_session(&state, None, crate::MCP_VERSION).is_ok(),
                "room must exist for each session up to the ceiling"
            );
        }
        assert_eq!(state.sessions.lock().unwrap().len(), MAX_SESSIONS);
        assert!(
            insert_session(&state, None, crate::MCP_VERSION).is_err(),
            "a session past the ceiling must be rejected"
        );
        // Rejecting must not have evicted any existing session.
        assert_eq!(state.sessions.lock().unwrap().len(), MAX_SESSIONS);
    }

    /// F-18: a session retired by the TTL sweep has its resource-subscription
    /// interest cleared in the shared registry. Without this, an expired
    /// session's subscriptions would leak and eventually crowd out live
    /// subscribers (registry full → new clients get -32011).
    #[tokio::test]
    async fn expired_session_sweep_clears_its_subscriptions() {
        use crate::subscriptions::ResourceSubscriptions;
        let subs = Arc::new(ResourceSubscriptions::new());
        let server = Arc::new(crate::MCPServer::new().with_subscription_registry(subs.clone()));
        let state = Arc::new(StreamableState {
            server,
            sessions: Mutex::new(HashMap::new()),
        });
        let sess_a = insert_session(&state, None, crate::MCP_VERSION).expect("session a");
        let sess_b = insert_session(&state, None, crate::MCP_VERSION).expect("session b");
        subs.subscribe("file:///a.txt", &sess_a).unwrap();
        subs.subscribe("file:///a.txt", &sess_b).unwrap();
        assert!(subs.is_subscribed("file:///a.txt", &sess_a));

        // Age session a past the TTL so the next insert sweeps it.
        {
            let mut sessions = state.sessions.lock().unwrap();
            if let Some(s) = sessions.get_mut(&sess_a) {
                s.born = Instant::now() - SESSION_TTL - Duration::from_secs(1);
            }
        }
        let _sess_c =
            insert_session(&state, None, crate::MCP_VERSION).expect("session c triggers the sweep");

        // The swept session's subscription is gone; the live one's remains.
        assert!(
            !subs.is_subscribed("file:///a.txt", &sess_a),
            "expired session's subscription must be dropped on TTL sweep"
        );
        assert!(subs.is_subscribed("file:///a.txt", &sess_b));
        assert!(
            subs.is_watched("file:///a.txt"),
            "uri stays watched by the live subscriber"
        );
    }

    /// Loopback TCP pair so a unit test can capture the bytes `write_envelope`
    /// produces (rather than needing a live framework server). Returns
    /// `(server_side, client_side)`. Uses `tokio::net` end to end: wrapping a
    /// std blocking socket via `TcpStream::from_std` panics on modern tokio
    /// ("Registering a blocking socket with the tokio runtime is unsupported").
    async fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().unwrap();
        let client = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connect loopback");
        let (server, _) = listener.accept().await.expect("accept loopback");
        (server, client)
    }

    /// Writes one envelope into a fresh socket pair and returns the captured
    /// response text. `protocol_version` is the negotiated version echoed in
    /// the `MCP-Protocol-Version` header.
    async fn buffer_response(protocol_version: Option<&'static str>) -> String {
        use tokio::io::AsyncReadExt;
        let (mut server, mut client) = socket_pair().await;
        let envelope = json!({"jsonrpc": "2.0", "id": 1, "result": {}});
        let session = protocol_version.map(|pv| SessionHeaders {
            session_id: "s",
            protocol_version: Some(pv),
        });
        write_envelope(&mut server, 200, false, session, &envelope)
            .await
            .unwrap();
        // TCP reads can split headers and body (notably on macOS). Read until
        // the header terminator and the declared Content-Length body are both
        // present, or until the peer closes.
        let terminator = [13u8, 10, 13, 10];
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = client.read(&mut chunk).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(header_end) = buf.windows(4).position(|w| w == terminator) {
                let body_start = header_end + 4;
                let headers = String::from_utf8_lossy(&buf[..header_end]);
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        if name.eq_ignore_ascii_case("content-length") {
                            value.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                if buf.len() >= body_start + content_length {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&buf).to_string()
    }

    #[test]
    fn stateful_ping_and_list_omit_stateless_discriminator_and_cache_fields() {
        let id = json!("ordinary-id");
        for result in [
            json!({"resultType":"complete"}),
            json!({"resultType":"complete","ttlMs":3000,"cacheScope":"public","tools":[]}),
        ] {
            let response = MCPResponse {
                jsonrpc: "2.0".into(),
                id: None,
                result: Some(result.clone()),
                error: None,
            };
            let stateful = versioned_envelope(&id, &response, crate::MCP_VERSION);
            let stateless = versioned_envelope(&id, &response, crate::MCP_VERSION_STATELESS);
            assert_eq!(stateful["id"], id);
            assert!(stateful["result"].get("resultType").is_none());
            assert!(stateful["result"].get("ttlMs").is_none());
            assert!(stateful["result"].get("cacheScope").is_none());
            assert_eq!(stateful["result"].get("tools"), result.get("tools"));
            assert_eq!(stateless["result"], result);
        }
    }

    /// B8: the `MCP-Protocol-Version` header echoes the negotiated protocol
    /// version, so it tracks the wire track (stateful vs stateless) instead of
    /// always being one hardcoded value.
    #[tokio::test]
    async fn protocol_version_header_echoes_negotiated_track() {
        // Stateful handshake (2024-11-05 negotiated).
        let stateful = buffer_response(Some(crate::MCP_VERSION)).await;
        assert!(
            stateful.contains(&format!("MCP-Protocol-Version: {}", crate::MCP_VERSION)),
            "{stateful}"
        );

        // Stateless handshake (2026-07-28 negotiated) — a different header value.
        let stateless = buffer_response(Some(crate::MCP_VERSION_STATELESS)).await;
        assert!(
            stateless.contains(&format!(
                "MCP-Protocol-Version: {}",
                crate::MCP_VERSION_STATELESS
            )),
            "{stateless}"
        );
        assert!(
            !stateless.contains(&format!("MCP-Protocol-Version: {}", crate::MCP_VERSION)),
            "{stateless}"
        );

        // Ordinary (non-initialize) response: no negotiated version → header absent.
        let ordinary = buffer_response(None).await;
        assert!(!ordinary.contains("MCP-Protocol-Version"), "{ordinary}");
    }
    #[tokio::test]
    async fn streamable_http_auth_threads_principal_to_task_provider() {
        use crate::auth::{Claims, TokenValidator};
        use crate::protocol::{MCPError, MCP_VERSION};
        use crate::tasks::{
            ShippingLabel, TaskCallContext, TaskProvider, TaskResponse, TaskState, TaskStatus,
        };
        use std::sync::Mutex as StdMutex;

        struct JwtValidator;
        #[async_trait::async_trait]
        impl TokenValidator for JwtValidator {
            async fn validate(&self, token: &str) -> Result<Claims, String> {
                if token == "good" {
                    Ok(Claims {
                        sub: "alice".to_string(),
                        iss: "tenant-a".to_string(),
                        exp: 9_999_999_999,
                        aud: None,
                        nbf: None,
                    })
                } else if token == "good-b" {
                    Ok(Claims {
                        sub: "bob".to_string(),
                        iss: "tenant-b".to_string(),
                        exp: 9_999_999_999,
                        aud: None,
                        nbf: None,
                    })
                } else {
                    Err("bad token".to_string())
                }
            }
        }
        struct RecordingTasks {
            seen: Arc<StdMutex<Vec<Option<lc_core::Principal>>>>,
        }
        #[async_trait::async_trait]
        impl TaskProvider for RecordingTasks {
            fn supports_tenant_context(&self) -> bool {
                true
            }
            async fn get_task(&self, id: &str) -> Result<TaskResponse, MCPError> {
                let _ = id;
                Err(MCPError::method_not_found())
            }
            async fn get_task_with_context(
                &self,
                id: &str,
                caller: &TaskCallContext,
            ) -> Result<TaskResponse, MCPError> {
                self.seen
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(caller.principal.clone());
                if caller.tenant_id() != Some("tenant-a") || id != "t-1" {
                    return Err(MCPError::new(403, "forbidden"));
                }
                Ok(TaskResponse {
                    id: "t-1".to_string(),
                    title: "tenant task".to_string(),
                    status: TaskStatus {
                        state: TaskState::Completed,
                        reason: None,
                        input_requests: Vec::new(),
                        extensions: None,
                    },
                    kind: "task".to_string(),
                    shipping_label: ShippingLabel {
                        method: "tasks/get".to_string(),
                        protocol_version: MCP_VERSION.to_string(),
                    },
                    last_updated: None,
                    restorable: false,
                    runner_choice: None,
                    scheduled_for_time: None,
                    extensions: None,
                })
            }
        }
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let server = Arc::new(
            crate::MCPServer::new()
                .with_token_validator(Arc::new(JwtValidator))
                .with_task_provider(Arc::new(RecordingTasks {
                    seen: Arc::clone(&seen),
                })),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = server.serve_streamable_http(listener);
        let http = reqwest::Client::new();

        // Unauthenticated initialize is rejected.
        let unauthorized = http
            .post(&endpoint)
            .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), 401);

        let init = http
            .post(&endpoint)
            .header("Authorization", "Bearer good")
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": crate::MCP_VERSION_STATELESS, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(init.status(), 200);
        let session = init
            .headers()
            .get("mcp-session-id")
            .and_then(|value| value.to_str().ok())
            .unwrap()
            .to_string();
        let _ = init.json::<Value>().await.unwrap();

        let note = http
            .post(&endpoint)
            .header("Authorization", "Bearer good")
            .header("Mcp-Session-Id", &session)
            .json(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .send()
            .await
            .unwrap();
        assert_eq!(note.status(), 202);

        let get = http
            .post(&endpoint)
            .header("Authorization", "Bearer good")
            .header("Mcp-Session-Id", &session)
            .json(
                &json!({"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": "t-1"}}),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(get.status(), 200);
        let body: Value = get.json().await.unwrap();
        assert!(body.get("error").is_none(), "tasks/get failed: {body}");
        assert_eq!(body["result"]["id"], "t-1");
        let recorded = seen.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(recorded.len(), 1);
        assert_eq!(
            recorded[0],
            Some(lc_core::Principal::new("tenant-a", "alice"))
        );

        // Another authenticated principal reusing the session id is rejected.
        let stolen = http
            .post(&endpoint)
            .header("Authorization", "Bearer good-b")
            .header("Mcp-Session-Id", &session)
            .json(
                &json!({"jsonrpc": "2.0", "id": 3, "method": "tasks/get", "params": {"id": "t-1"}}),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(stolen.status(), 403);
        // The original principal can still use its session.
        let still_ok = http
            .post(&endpoint)
            .header("Authorization", "Bearer good")
            .header("Mcp-Session-Id", &session)
            .json(
                &json!({"jsonrpc": "2.0", "id": 4, "method": "tasks/get", "params": {"id": "t-1"}}),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(still_ok.status(), 200);
    }
}
