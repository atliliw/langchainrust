//! Axum server: routes, handlers, and graceful shutdown.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use lc_agents::ChatBackend;
use lc_core::language_models::{LLMResult, StreamChunk, TokenUsage};
use lc_schema::Message;
use lc_shared::tools::ToolCall;

use crate::auth::{self, AuthKeyId};
use crate::config::RuntimeConfig;
use crate::metrics::Metrics;
use crate::session::{SessionLocks, SessionStore};

/// Shared server state.
pub struct RuntimeState<B: ChatBackend + 'static> {
    /// Chat backend (model, chain, or agent).
    pub backend: Arc<B>,
    /// Runtime configuration.
    pub config: Arc<RuntimeConfig>,
    /// Session storage.
    pub sessions: Arc<dyn SessionStore>,
    /// Per-session serialization locks.
    pub locks: Arc<SessionLocks>,
    /// Process metrics.
    pub metrics: Arc<Metrics>,
    /// Optional durable run service (`/v1/runs` is mounted when present).
    pub runs: Option<Arc<crate::runs::RunService>>,
}

impl<B: ChatBackend + 'static> RuntimeState<B> {
    /// Builds the default state (no durable run service attached).
    pub fn new(backend: Arc<B>, config: RuntimeConfig, sessions: Arc<dyn SessionStore>) -> Self {
        Self {
            backend,
            config: Arc::new(config),
            sessions,
            locks: Arc::new(SessionLocks::new()),
            metrics: Arc::new(Metrics::default()),
            runs: None,
        }
    }

    /// Mounts the durable run API and worker service.
    pub fn with_runs(mut self, runs: Arc<crate::runs::RunService>) -> Self {
        #[cfg(feature = "managed")]
        if let Some(metrics) = runs.managed_metrics() {
            self.metrics = metrics;
        }
        self.runs = Some(runs);
        self
    }

    /// Prefixes a session id with the caller's key scope when enabled.
    fn scoped_session(&self, session_id: &str, key: Option<&AuthKeyId>) -> String {
        if !self.config.session_scope_by_key {
            return session_id.to_string();
        }
        match key {
            Some(key) => format!("{}_{session_id}", key.0),
            None => session_id.to_string(),
        }
    }
}

/// Marks a session as in-flight for the lifetime of one request, so capacity
/// eviction cannot drop the history the request already read. Released on drop
/// (including every early-return path); for streaming requests the guard moves
/// into the background task and is released after the final append.
struct SessionActivity {
    sessions: Arc<dyn SessionStore>,
    session_id: Option<String>,
}

impl SessionActivity {
    async fn begin(sessions: Arc<dyn SessionStore>, session_id: Option<String>) -> Self {
        if let Some(id) = &session_id {
            sessions.begin_request(id).await;
        }
        Self {
            sessions,
            session_id,
        }
    }
}

impl Drop for SessionActivity {
    fn drop(&mut self) {
        if let Some(id) = self.session_id.take() {
            let sessions = self.sessions.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move { sessions.end_request(&id).await });
            }
        }
    }
}

impl<B: ChatBackend + 'static> Clone for RuntimeState<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            config: Arc::clone(&self.config),
            sessions: Arc::clone(&self.sessions),
            locks: Arc::clone(&self.locks),
            metrics: Arc::clone(&self.metrics),
            runs: self.runs.clone(),
        }
    }
}

/// Builds the HTTP router.
///
/// `/v1/*` is protected by Bearer auth when `config.api_keys` is non-empty;
/// `/healthz`, `/readyz`, and `/metrics` stay unauthenticated for probes.
///
/// The keys are service-wide administrator credentials. Single-tenant run
/// deployments keep the legacy behavior: every accepted key can inspect,
/// stream and cancel any run id. For multi-tenant deployments enable
/// `RunService::with_multi_tenant(true)` and map trusted bearer tokens to
/// `Principal`s with `RunService::with_principal` (or configure trusted proxy
/// headers); every run route then authorizes by persisted run ownership.
pub fn router<B: ChatBackend + 'static>(state: RuntimeState<B>) -> Router {
    let mut api = Router::new()
        .route("/v1/models", get(list_models::<B>))
        .route("/v1/chat/completions", post(chat_completions::<B>));
    let api_keys = state.config.api_keys.clone();
    if !api_keys.is_empty() {
        api = api.layer(middleware::from_fn_with_state(
            Arc::new(api_keys.clone()),
            auth::bearer_auth,
        ));
    }

    let ops = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz::<B>))
        .route("/metrics", get(metrics::<B>));

    let runs = state.runs.clone();
    let mut app = api.merge(ops).with_state(state);
    if let Some(service) = runs {
        let mut runs_router = crate::runs::router(service);
        // The run API is part of `/v1/*`; mount it behind the same Bearer
        // check as the chat routes.
        if !api_keys.is_empty() {
            runs_router = runs_router.layer(middleware::from_fn_with_state(
                Arc::new(api_keys),
                auth::bearer_auth,
            ));
        }
        app = app.merge(runs_router);
    }
    app
}

async fn healthz() -> &'static str {
    "ok"
}

async fn readyz<B: ChatBackend>(State(state): State<RuntimeState<B>>) -> Response {
    if let Err(error) = state.backend.ready() {
        return (StatusCode::SERVICE_UNAVAILABLE, error).into_response();
    }
    (StatusCode::OK, "ready").into_response()
}

async fn metrics<B: ChatBackend>(State(state): State<RuntimeState<B>>) -> Response {
    let active = state.sessions.count().await;
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        state.metrics.render(active),
    )
        .into_response()
}

async fn list_models<B: ChatBackend>(State(state): State<RuntimeState<B>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.config.model,
            "object": "model",
            "created": 0,
            "owned_by": "langchainrust"
        }]
    }))
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<WireMessage>,
    #[serde(default)]
    stream: Option<bool>,
    /// Conversation id; when set, stored history replaces request history and
    /// only the final user message from `messages` is used.
    #[serde(default, alias = "conversation_id")]
    session_id: Option<String>,
    /// Fields the backend cannot honor yet. They are parsed only to reject
    /// them explicitly instead of silently dropping them.
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    logprobs: Option<Value>,
    #[serde(default)]
    n: Option<Value>,
    #[serde(default)]
    temperature: Option<Value>,
    #[serde(default)]
    max_tokens: Option<Value>,
    #[serde(default)]
    top_p: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    user: Option<Value>,
}

/// Rejects request fields the runtime cannot pass through, instead of silently
/// dropping them (an OpenAI SDK client sending `tools` must not get a
/// tool-less answer with a 200).
fn reject_unsupported(request: &ChatRequest) -> Result<(), String> {
    let mut unsupported = Vec::new();
    let mut check = |name: &'static str, present: bool| {
        if present {
            unsupported.push(name);
        }
    };
    check("tools", request.tools.is_some());
    check("tool_choice", request.tool_choice.is_some());
    check("response_format", request.response_format.is_some());
    check("logprobs", request.logprobs.is_some());
    check("n", request.n.is_some());
    check("temperature", request.temperature.is_some());
    check("max_tokens", request.max_tokens.is_some());
    check("top_p", request.top_p.is_some());
    check("stop", request.stop.is_some());
    check("user", request.user.is_some());

    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "unsupported request field(s): {}; this runtime currently accepts \
             messages, stream and session_id",
            unsupported.join(", ")
        ))
    }
}

#[derive(Debug, Clone, Deserialize)]
struct WireMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

fn to_messages(wire: Vec<WireMessage>) -> Result<Vec<Message>, String> {
    wire.into_iter()
        .map(|message| {
            let WireMessage {
                role,
                content,
                tool_call_id,
                tool_calls,
            } = message;
            let content = content.unwrap_or_default();
            match role.as_str() {
                "system" => Ok(Message::system(content)),
                "user" => Ok(Message::human(content)),
                "assistant" => match tool_calls {
                    Some(calls) => Ok(Message::ai_with_tool_calls(content, calls)),
                    None => Ok(Message::ai(content)),
                },
                "tool" => {
                    let id = tool_call_id
                        .ok_or_else(|| "tool message requires tool_call_id".to_string())?;
                    Ok(Message::tool(id, content))
                }
                other => Err(format!(
                    "unsupported message role '{other}' (supported: system, user, assistant, tool)"
                )),
            }
        })
        .collect()
}

/// Resolves the LLM context and the user message to persist.
fn build_context(
    request: &ChatRequest,
    history: Vec<Message>,
) -> Result<(Vec<Message>, Option<Message>), String> {
    if let Some(session_id) = &request.session_id {
        if session_id.is_empty() {
            return Err("session_id must not be empty".to_string());
        }
        let last_user = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "user")
            .and_then(|message| message.content.clone())
            .ok_or_else(|| "a session request must include a user message with text".to_string())?;
        let user = Message::human(last_user);
        let mut messages = history;
        messages.push(user.clone());
        Ok((messages, Some(user)))
    } else {
        let messages = to_messages(request.messages.clone())?;
        if messages.is_empty() {
            return Err("messages must not be empty".to_string());
        }
        let user = messages
            .iter()
            .rev()
            .find(|message| message.message_type == lc_schema::MessageType::Human)
            .cloned();
        Ok((messages, user))
    }
}

async fn chat_completions<B: ChatBackend + 'static>(
    State(state): State<RuntimeState<B>>,
    key: Option<axum::Extension<AuthKeyId>>,
    Json(request): Json<ChatRequest>,
) -> Response {
    if let Err(message) = reject_unsupported(&request) {
        state.metrics.record_error();
        return error_response(StatusCode::BAD_REQUEST, message);
    }

    let streaming = request.stream.unwrap_or(false);
    state.metrics.record_chat(streaming);

    let session_id = request
        .session_id
        .as_deref()
        .map(|id| state.scoped_session(id, key.as_ref().map(|key| &key.0)));

    // Keep this session non-evictable for the whole request. Without it, a
    // burst of new session ids could evict this one while the model is still
    // generating, and the append below would recreate it with only the new
    // turn (history loss).
    let activity = SessionActivity::begin(state.sessions.clone(), session_id.clone()).await;

    // Serialize one request per session: read history, generate, append under
    // the same guard so a concurrent request cannot answer from stale history.
    let session_lock = match &session_id {
        Some(session_id) => Some(state.locks.lock(session_id).await),
        None => None,
    };

    let history = match &session_id {
        Some(session_id) => match state.sessions.history(session_id).await {
            Ok(history) => history,
            Err(error) => {
                state.metrics.record_error();
                return error_response(StatusCode::BAD_REQUEST, error.to_string());
            }
        },
        None => Vec::new(),
    };
    let (messages, user) = match build_context(&request, history) {
        Ok(context) => context,
        Err(message) => {
            state.metrics.record_error();
            return error_response(StatusCode::BAD_REQUEST, message);
        }
    };

    if streaming {
        stream_completion(state, messages, user, session_id, session_lock, activity).await
    } else {
        complete(state, messages, user, session_id, session_lock, activity).await
    }
}

async fn complete<B: ChatBackend + 'static>(
    state: RuntimeState<B>,
    messages: Vec<Message>,
    user: Option<Message>,
    session_id: Option<String>,
    _session_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
    _activity: SessionActivity,
) -> Response {
    let timeout = Duration::from_secs(state.config.request_timeout_secs);
    let result = match tokio::time::timeout(timeout, state.backend.complete(messages)).await {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            state.metrics.record_error();
            return error_response(StatusCode::BAD_GATEWAY, error);
        }
        Err(_) => {
            state.metrics.record_error();
            return error_response(StatusCode::GATEWAY_TIMEOUT, "backend timed out");
        }
    };

    state.metrics.record_usage(result.token_usage.as_ref());
    if let (Some(session_id), Some(user)) = (session_id, user) {
        let assistant = match &result.tool_calls {
            Some(calls) if !calls.is_empty() => {
                Message::ai_with_tool_calls(result.content.clone(), calls.clone())
            }
            _ => Message::ai(result.content.clone()),
        };
        if let Err(error) = state
            .sessions
            .append_turn(&session_id, user, assistant)
            .await
        {
            log::error!("failed to persist session {session_id}: {error}");
            state.metrics.record_error();
            // Report the failure instead of a successful completion the client
            // would assume was stored.
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("session persistence failed: {error}"),
            );
        }
    }

    Json(completion_json(&state.config.model, &result)).into_response()
}

async fn stream_completion<B: ChatBackend + 'static>(
    state: RuntimeState<B>,
    messages: Vec<Message>,
    user: Option<Message>,
    session_id: Option<String>,
    session_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
    activity: SessionActivity,
) -> Response {
    let timeout = Duration::from_secs(state.config.request_timeout_secs);
    let stream = match tokio::time::timeout(timeout, state.backend.stream_chat(messages)).await {
        Ok(Ok(stream)) => stream,
        Ok(Err(error)) => {
            state.metrics.record_error();
            return error_response(StatusCode::BAD_GATEWAY, error);
        }
        Err(_) => {
            state.metrics.record_error();
            return error_response(StatusCode::GATEWAY_TIMEOUT, "backend timed out");
        }
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(32);
    let task_state = state.clone();
    tokio::spawn(async move {
        let _activity = activity;
        stream_events(task_state, stream, user, session_id, tx, session_lock).await;
    });

    Sse::new(receiver_stream(rx)).into_response()
}

fn receiver_stream(
    rx: mpsc::Receiver<Result<Event, Infallible>>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

async fn stream_events<B: ChatBackend + 'static>(
    state: RuntimeState<B>,
    mut stream: std::pin::Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>,
    user: Option<Message>,
    session_id: Option<String>,
    tx: mpsc::Sender<Result<Event, Infallible>>,
    _session_lock: Option<tokio::sync::OwnedMutexGuard<()>>,
) {
    let id = completion_id();
    let created = now();
    let model = state.config.model.clone();
    let mut text = String::new();
    let mut usage: Option<TokenUsage> = None;
    let mut finish_reason: Option<String> = None;
    let mut had_tools = false;
    let mut tool_calls: Option<Vec<ToolCall>> = None;
    let idle_timeout = Duration::from_secs(state.config.request_timeout_secs);

    loop {
        let item = match tokio::time::timeout(idle_timeout, stream.next()).await {
            Ok(Some(item)) => item,
            Ok(None) => break,
            Err(_) => {
                state.metrics.record_error();
                let payload = json!({
                    "error": { "message": "stream idle timeout", "type": "server_error" }
                });
                let _ = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                // A failed stream must not send the success terminator.
                return;
            }
        };
        match item {
            Ok(chunk) => {
                if let Some(reported) = chunk.token_usage.clone() {
                    usage = Some(reported);
                }
                text.push_str(&chunk.text);
                let has_tools = chunk.tool_calls.is_some();
                had_tools |= has_tools;
                if let Some(ref calls) = chunk.tool_calls {
                    if !calls.is_empty() {
                        tool_calls = Some(calls.clone());
                    }
                }
                if let Some(reason) = &chunk.finish_reason {
                    finish_reason = Some(reason.clone());
                }
                let mut delta = json!({ "content": chunk.text });
                if let Some(calls) = &chunk.tool_calls {
                    delta["tool_calls"] = wire_tool_call_deltas(calls);
                }
                let payload = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": if has_tools { json!("tool_calls") } else { Value::Null }
                    }]
                });
                if tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            Err(error) => {
                state.metrics.record_error();
                let payload = json!({
                    "error": { "message": error, "type": "server_error" }
                });
                let _ = tx
                    .send(Ok(Event::default().data(payload.to_string())))
                    .await;
                // A failed stream must not send the success terminator.
                return;
            }
        }
    }

    // Persist before signaling success. The answer text has already been
    // streamed to the client, so a persistence failure is reported as an SSE
    // error frame instead of the success terminator.
    if let (Some(session_id), Some(user)) = (session_id, user) {
        let assistant = match tool_calls {
            Some(calls) => Message::ai_with_tool_calls(text, calls),
            None => Message::ai(text),
        };
        if let Err(error) = state
            .sessions
            .append_turn(&session_id, user, assistant)
            .await
        {
            log::error!("failed to persist session {session_id}: {error}");
            state.metrics.record_error();
            let payload = json!({
                "error": {
                    "message": format!("session persistence failed: {error}"),
                    "type": "server_error"
                }
            });
            let _ = tx
                .send(Ok(Event::default().data(payload.to_string())))
                .await;
            // A failed stream must not send the success terminator.
            return;
        }
    }

    let final_reason = finish_reason.unwrap_or_else(|| {
        if had_tools {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        }
    });
    let finish = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": final_reason }]
    });
    let _ = tx.send(Ok(Event::default().data(finish.to_string()))).await;

    state.metrics.record_usage(usage.as_ref());
    if let Some(reported) = &usage {
        let payload = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage_json(reported)
        });
        let _ = tx
            .send(Ok(Event::default().data(payload.to_string())))
            .await;
    }
    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
}

fn completion_json(model: &str, result: &LLMResult) -> Value {
    let mut message = json!({
        "role": "assistant",
        "content": result.content
    });
    if let Some(calls) = &result.tool_calls {
        message["tool_calls"] = wire_tool_calls(calls);
    }
    let finish_reason = result.finish_reason.clone().unwrap_or_else(|| {
        if result.tool_calls.is_some() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        }
    });
    json!({
        "id": completion_id(),
        "object": "chat.completion",
        "created": now(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": result.token_usage.as_ref().map(usage_json)
    })
}

fn usage_json(usage: &TokenUsage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens
    })
}

fn wire_tool_calls(calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": call.tool_type,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                })
            })
            .collect(),
    )
}

fn wire_tool_call_deltas(calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                json!({
                    "index": index,
                    "id": call.id,
                    "type": call.tool_type,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                })
            })
            .collect(),
    )
}

fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::BAD_GATEWAY | StatusCode::GATEWAY_TIMEOUT => "server_error",
        _ => "invalid_request_error",
    };
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": kind
            }
        })),
    )
        .into_response()
}

fn completion_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{}-{}", now(), sequence)
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0)
}

/// Serves the router on `config.bind` with graceful shutdown.
pub async fn run<B: ChatBackend + 'static>(
    backend: Arc<B>,
    config: RuntimeConfig,
    sessions: Arc<dyn SessionStore>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bind = config.bind.clone();
    let state = RuntimeState {
        backend,
        config: Arc::new(config),
        sessions,
        locks: Arc::new(SessionLocks::new()),
        metrics: Arc::new(Metrics::default()),
        runs: None,
    };
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    log::info!("lc-runtime listening on http://{bind}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    log::info!("shutdown signal received");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use crate::session::MemorySessionStore;
    use lc_agents::ChatBackend;
    use lc_core::language_models::{LLMResult, StreamChunk, TokenUsage};

    #[derive(Clone)]
    struct MockBackend {
        seen: Arc<Mutex<Vec<Vec<Message>>>>,
        content: String,
        usage: Option<TokenUsage>,
        chunks: Vec<StreamChunk>,
    }

    impl MockBackend {
        fn new(content: &str) -> Self {
            Self {
                seen: Arc::new(Mutex::new(Vec::new())),
                content: content.to_string(),
                usage: Some(TokenUsage {
                    prompt_tokens: 3,
                    completion_tokens: 5,
                    total_tokens: 8,
                    cache_read_tokens: 0,
                    cache_creation_tokens: 0,
                }),
                chunks: vec![
                    StreamChunk {
                        text: "he".to_string(),
                        ..StreamChunk::default()
                    },
                    StreamChunk {
                        text: "llo".to_string(),
                        token_usage: Some(TokenUsage {
                            prompt_tokens: 3,
                            completion_tokens: 5,
                            total_tokens: 8,
                            cache_read_tokens: 0,
                            cache_creation_tokens: 0,
                        }),
                        ..StreamChunk::default()
                    },
                ],
            }
        }

        fn seen_count(&self, index: usize) -> usize {
            self.seen.lock().unwrap()[index].len()
        }
    }

    #[async_trait::async_trait]
    impl ChatBackend for MockBackend {
        async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
            self.seen.lock().unwrap().push(messages);
            Ok(LLMResult {
                content: self.content.clone(),
                model: "mock".to_string(),
                token_usage: self.usage.clone(),
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            messages: Vec<Message>,
        ) -> Result<std::pin::Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String>
        {
            self.seen.lock().unwrap().push(messages);
            Ok(Box::pin(futures_util::stream::iter(
                self.chunks.clone().into_iter().map(Ok),
            )))
        }
    }

    fn app(backend: Arc<MockBackend>, api_keys: Vec<String>) -> Router {
        let config = RuntimeConfig {
            bind: "127.0.0.1:0".to_string(),
            api_keys,
            model: "mock-model".to_string(),
            max_messages: 20,
            max_sessions: 1024,
            session_scope_by_key: false,
            request_timeout_secs: 5,
        };
        router(RuntimeState {
            backend,
            config: Arc::new(config),
            sessions: Arc::new(MemorySessionStore::new(20)),
            locks: Arc::new(SessionLocks::new()),
            metrics: Arc::new(Metrics::default()),
            runs: None,
        })
    }

    fn app_with_runs(backend: Arc<MockBackend>, api_keys: Vec<String>) -> Router {
        struct EchoRunner;
        #[async_trait::async_trait]
        impl crate::runs::RunRunner for EchoRunner {
            async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
                Ok(input.to_string())
            }
        }
        let config = RuntimeConfig {
            bind: "127.0.0.1:0".to_string(),
            api_keys,
            model: "mock-model".to_string(),
            max_messages: 20,
            max_sessions: 1024,
            session_scope_by_key: false,
            request_timeout_secs: 5,
        };
        let service = Arc::new(crate::runs::RunService::new(
            Arc::new(lc_agents::durable::MemoryRunJournal::new()),
            Arc::new(lc_agents::durable::InProcessScheduler::new()),
            Arc::new(EchoRunner),
        ));
        router(RuntimeState {
            backend,
            config: Arc::new(config),
            sessions: Arc::new(MemorySessionStore::new(20)),
            locks: Arc::new(SessionLocks::new()),
            metrics: Arc::new(Metrics::default()),
            runs: Some(service),
        })
    }

    async fn call(
        app: Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
        token: Option<&str>,
    ) -> (StatusCode, String) {
        let mut builder = Request::builder().method(method).uri(uri);
        if body.is_some() {
            builder = builder.header("content-type", "application/json");
        }
        if let Some(token) = token {
            builder = builder.header("authorization", format!("Bearer {token}"));
        }
        let body = body
            .map(|value| Body::from(value.to_string()))
            .unwrap_or_else(Body::empty);
        let response = app.oneshot(builder.body(body).unwrap()).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    fn chat_body(session_id: Option<&str>, stream: bool) -> Value {
        let mut body = json!({
            "model": "ignored",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream
        });
        if let Some(session_id) = session_id {
            body["session_id"] = json!(session_id);
        }
        body
    }

    #[tokio::test]
    async fn session_history_is_reused_across_requests() {
        let backend = Arc::new(MockBackend::new("answer"));
        let app = app(backend.clone(), Vec::new());

        let (status, body) = call(
            app.clone(),
            "POST",
            "/v1/chat/completions",
            Some(chat_body(Some("s1"), false)),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("\"usage\""));
        assert!(body.contains("answer"));

        let mut second = chat_body(Some("s1"), false);
        second["messages"] = json!([{"role": "user", "content": "again"}]);
        let (status, _) = call(app, "POST", "/v1/chat/completions", Some(second), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(backend.seen_count(1), 3, "history(2) + new user(1)");
    }

    #[tokio::test]
    async fn stream_emits_deltas_usage_and_done() {
        let backend = Arc::new(MockBackend::new("answer"));
        let app = app(backend, Vec::new());
        let (status, body) = call(
            app,
            "POST",
            "/v1/chat/completions",
            Some(chat_body(None, true)),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("\"content\":\"he\""), "{body}");
        assert!(body.contains("\"content\":\"llo\""), "{body}");
        assert!(body.contains("\"usage\""), "{body}");
        assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
        assert!(body.contains("[DONE]"), "{body}");
    }

    #[tokio::test]
    async fn bearer_auth_protects_run_routes() {
        let app = app_with_runs(
            Arc::new(MockBackend::new("answer")),
            vec!["secret".to_string()],
        );

        let (status, _) = call(
            app.clone(),
            "POST",
            "/v1/runs",
            Some(serde_json::json!({"input": "hello"})),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, _) = call(app.clone(), "GET", "/v1/runs/some-run/events", None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, _) = call(
            app,
            "POST",
            "/v1/runs",
            Some(serde_json::json!({"input": "hello"})),
            Some("secret"),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
    }

    #[tokio::test]
    async fn bearer_auth_protects_v1_routes_only() {
        let backend = Arc::new(MockBackend::new("answer"));
        let app = app(backend, vec!["secret".to_string()]);

        let (status, _) = call(
            app.clone(),
            "POST",
            "/v1/chat/completions",
            Some(chat_body(None, false)),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, _) = call(
            app.clone(),
            "POST",
            "/v1/chat/completions",
            Some(chat_body(None, false)),
            Some("wrong"),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let (status, _) = call(
            app.clone(),
            "POST",
            "/v1/chat/completions",
            Some(chat_body(None, false)),
            Some("secret"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (status, _) = call(app, "GET", "/healthz", None, None).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn health_ready_and_metrics_are_served() {
        let backend = Arc::new(MockBackend::new("answer"));
        let app = app(backend, Vec::new());

        let (status, body) = call(app.clone(), "GET", "/healthz", None, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "ok");

        let (status, body) = call(app.clone(), "GET", "/readyz", None, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "ready");

        let (status, body) = call(app, "GET", "/metrics", None, None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("lc_active_sessions 0"), "{body}");
    }

    #[tokio::test]
    async fn invalid_requests_return_bad_request() {
        let backend = Arc::new(MockBackend::new("answer"));
        let app = app(backend, Vec::new());

        let (status, _) = call(
            app.clone(),
            "POST",
            "/v1/chat/completions",
            Some(json!({"messages": []})),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _) = call(
            app,
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "session_id": "bad/id",
                "messages": [{"role": "user", "content": "hi"}]
            })),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn rejects_tools_instead_of_dropping_them() {
        let request: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "t"}}]
        }))
        .unwrap();

        let error = reject_unsupported(&request).unwrap_err();
        assert!(error.contains("tools"), "{error}");
    }

    #[test]
    fn accepts_the_supported_request_shape() {
        let request: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "session_id": "s1"
        }))
        .unwrap();

        assert!(reject_unsupported(&request).is_ok());
    }
}
