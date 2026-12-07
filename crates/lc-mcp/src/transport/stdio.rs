//! Official MCP stdio transport (B1, 0.22.4): JSON-RPC 2.0 over a local
//! subprocess's stdin/stdout pipes.
//!
//! This is the transport Claude Desktop and the official MCP SDKs use for
//! local servers: the client spawns the server process, one newline-delimited
//! JSON-RPC message per line (messages MUST NOT contain embedded newlines),
//! the server writes logs to stderr, and lifecycle follows the
//! `initialize` → `notifications/initialized` handshake performed by
//! [`crate::StdioMcpClient`].
//!
//! Design notes:
//! - a single writer task owns the child stdin and serializes outgoing frames;
//! - a reader task owns stdout and routes responses to pending request oneshot
//!   channels, answers server-initiated `ping`, and refuses other
//!   server-initiated methods (the client advertises no sampling/roots
//!   capabilities, so a compliant server never sends them);
//! - stderr is drained by a pump task into the `log` facade, so a chatty
//!   server can never block its own stdout pipe;
//! - process exit / pipe EOF fails every pending request with
//!   [`MCPError::connection_lost`] (code -32000).

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::oneshot;

use crate::client_request::{answer_client_request, ClientRequestHandler};
use crate::protocol::{
    notification_message, JsonRpcId, MCPError, MCPRequest, MCPResponse, MCP_ERROR_REQUEST_TIMEOUT,
};
use crate::server::MAX_STDIO_LINE_BYTES;

/// Grace period for the child to exit after its stdin gets EOF, before kill.
const STDIO_SHUTDOWN_GRACE: Duration = Duration::from_millis(800);

/// Spawn specification for an MCP stdio server: program, arguments,
/// extra environment variables and optional working directory.
#[derive(Debug, Clone)]
pub struct StdioCommand {
    /// Executable (looked up on `PATH` when not an absolute path).
    pub program: PathBuf,
    /// Arguments passed after the program name.
    pub args: Vec<String>,
    /// Extra environment variables for the child (merged onto the parent
    /// environment; bearer tokens for hosted backends typically travel here).
    pub envs: Vec<(String, String)>,
    /// Working directory for the child (`None` inherits the client's).
    pub working_dir: Option<PathBuf>,
}

impl StdioCommand {
    /// Creates a spawn spec for `program` (a bare command name resolved on
    /// `PATH`, or any path accepted by [`tokio::process::Command::new`]).
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            envs: Vec::new(),
            working_dir: None,
        }
    }

    /// Appends one argument (chainable).
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Appends multiple arguments (chainable).
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Adds/overrides one environment variable for the child (chainable).
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.envs.push((key.into(), value.into()));
        self
    }

    /// Sets the child's working directory (chainable).
    pub fn working_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }
}

/// Shared transport state (held behind [`Arc`] so the reader/writer tasks and
/// the public handle share one session).
///
/// FA-66: the process/pipe state uses synchronised (`std`) mutexes rather than
/// async mutexes so [`StdioTransport`]'s synchronous `Drop` can close the frame
/// channel and take the child. All critical sections are short and contain no
/// `.await`, so a std mutex is appropriate.
struct Inner {
    /// Outgoing-frame channel sender; `None` after shutdown (channel closed).
    out_tx: StdMutex<Option<tokio::sync::mpsc::UnboundedSender<String>>>,
    /// Pending requests keyed by JSON-RPC id (a number or string id — B8).
    pending: StdMutex<HashMap<JsonRpcId, oneshot::Sender<MCPResponse>>>,
    next_id: AtomicU64,
    child: StdMutex<Option<Child>>,
    closed: AtomicBool,
    /// Optional handler for server-initiated requests (PROTO-03). `None` keeps
    /// the historical behavior: only `ping` is answered, everything else is
    /// rejected with `-32601`.
    request_handler: RwLock<Option<Arc<dyn ClientRequestHandler>>>,
}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inner")
            .field("next_id", &self.next_id)
            .field("closed", &self.closed)
            .field("has_request_handler", &self.has_request_handler())
            .finish_non_exhaustive()
    }
}

impl Inner {
    fn has_request_handler(&self) -> bool {
        self.request_handler
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    fn request_handler(&self) -> Option<Arc<dyn ClientRequestHandler>> {
        self.request_handler
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Remove a pending request synchronously (used from `Drop`, which cannot
    /// await the async mutex). Returns whether an entry was present.
    fn remove_pending(&self, id: &JsonRpcId) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id)
            .is_some()
    }

    /// Best-effort enqueue a `notifications/cancelled` frame (B8).
    ///
    /// Synchronous so [`PendingGuard`] can emit it from `Drop`. The id
    /// serializes as-is so a numeric id stays numeric on the wire.
    fn enqueue_cancelled(&self, request_id: JsonRpcId) {
        let Ok(rid_value) = serde_json::to_value(request_id) else {
            return;
        };
        let params = json!({ "requestId": rid_value });
        let message = notification_message("notifications/cancelled", Some(params));
        let Ok(mut frame) = serde_json::to_string(&message) else {
            return;
        };
        frame.push('\n');
        let guard = self.out_tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = guard.as_ref() {
            let _ = tx.send(frame);
        }
    }
}

/// RAII cleanup for a registered stdio request (FA-70).
///
/// [`StdioTransport::request`] registers a oneshot before writing the frame.
/// Cleanup used to run only in the awaited result branches, so dropping the
/// request future (caller cancellation) left the entry in `pending` forever and
/// never asked the server to stop. This guard removes the entry synchronously
/// when the future is dropped and, if the request was still unanswered,
/// best-effort enqueues `notifications/cancelled`.
struct PendingGuard {
    inner: Arc<Inner>,
    id: JsonRpcId,
    notify_on_drop: bool,
}

impl PendingGuard {
    fn new(inner: Arc<Inner>, id: JsonRpcId) -> Self {
        Self {
            inner,
            id,
            notify_on_drop: true,
        }
    }

    /// The request never reached the wire: remove the entry without emitting a
    /// cancellation notification.
    fn settle_without_cancel(mut self) {
        self.notify_on_drop = false;
        self.inner.remove_pending(&self.id);
    }

    /// The reader task already resolved the request; nothing to clean up.
    fn settle(mut self) {
        self.notify_on_drop = false;
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        let removed = self.inner.remove_pending(&self.id);
        // Only an unanswered request needs a cancellation; a resolved one was
        // already removed by the reader. A closed session has nothing to tell.
        if removed && self.notify_on_drop && !self.inner.closed.load(Ordering::Acquire) {
            self.inner.enqueue_cancelled(self.id.clone());
        }
    }
}

/// MCP stdio transport: one spawned subprocess, newline-delimited JSON-RPC.
#[derive(Debug)]
pub struct StdioTransport {
    inner: Arc<Inner>,
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        // FA-66: a public client/transport dropped without an async `shutdown`
        // must still stop the session. The writer task holds an `Arc<Inner>`,
        // which kept the frame sender alive, so nothing closed the child's
        // stdin and `kill_on_drop` never fired. Close the frame channel here
        // (the writer then drops stdin and exits) and take/drop the child
        // synchronously so `kill_on_drop` reaps the process. The stdout reader
        // observes EOF once the child dies and also releases its `Arc`.
        self.inner.closed.store(true, Ordering::Release);
        let tx = self
            .inner
            .out_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(tx);
        let child = self
            .inner
            .child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(child);
    }
}

impl StdioTransport {
    /// Spawns the server process and starts the reader/writer/stderr tasks.
    ///
    /// Failure to spawn (missing executable, etc.) returns an
    /// [`MCPError::connection_lost`]-class error without any task running.
    pub fn spawn(command: StdioCommand) -> Result<Self, MCPError> {
        Self::spawn_inner(command, None)
    }

    /// Like [`StdioTransport::spawn`], but registers a handler for
    /// server-initiated requests (`sampling/createMessage`, `roots/list`,
    /// `elicitation/create`, `ping`) before the reader task starts (PROTO-03).
    pub fn spawn_with_handler(
        command: StdioCommand,
        handler: Arc<dyn ClientRequestHandler>,
    ) -> Result<Self, MCPError> {
        Self::spawn_inner(command, Some(handler))
    }

    fn spawn_inner(
        command: StdioCommand,
        request_handler: Option<Arc<dyn ClientRequestHandler>>,
    ) -> Result<Self, MCPError> {
        let mut cmd = Command::new(&command.program);
        cmd.args(&command.args)
            .envs(command.envs.iter().cloned())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Safety net: if the handle is dropped without `shutdown`, the
            // reaped child must not outlive the client as an orphan process.
            // `StdioTransport::drop` (FA-66) takes and drops this child, which
            // is what makes `kill_on_drop` fire even when the writer/reader
            // tasks are still winding down.
            .kill_on_drop(true);
        if let Some(dir) = &command.working_dir {
            cmd.current_dir(dir);
        }

        let mut child = cmd.spawn().map_err(|e| {
            MCPError::new(
                -32000,
                format!(
                    "failed to spawn MCP stdio server '{}': {e}",
                    command.program.display()
                ),
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| MCPError::new(-32000, "child stdin was not captured"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| MCPError::new(-32000, "child stdout was not captured"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| MCPError::new(-32000, "child stderr was not captured"))?;

        let (out_tx, out_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let inner = Arc::new(Inner {
            out_tx: StdMutex::new(Some(out_tx)),
            pending: StdMutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            child: StdMutex::new(Some(child)),
            closed: AtomicBool::new(false),
            request_handler: RwLock::new(request_handler),
        });

        tokio::spawn(stdout_reader(inner.clone(), stdout));
        tokio::spawn(stdin_writer(inner.clone(), stdin, out_rx));
        tokio::spawn(stderr_pump(stderr));

        Ok(Self { inner })
    }

    /// Registers (or replaces) the handler for server-initiated requests
    /// (PROTO-03). Takes effect for requests arriving after this call.
    pub fn set_request_handler(&self, handler: Arc<dyn ClientRequestHandler>) {
        *self
            .inner
            .request_handler
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(handler);
    }

    /// Removes the server-request handler, restoring the default `-32601`
    /// behavior for every method except `ping`.
    pub fn clear_request_handler(&self) {
        *self
            .inner
            .request_handler
            .write()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Sends one JSON-RPC request and waits for the matching response.
    ///
    /// A process exit / pipe EOF fails with [`MCPError::connection_lost`];
    /// `timeout` elapsing without a response fails with
    /// [`MCP_ERROR_REQUEST_TIMEOUT`] (-32004).
    ///
    /// FA-70: the registered pending entry is owned by a `PendingGuard`, so
    /// dropping this future (caller cancellation) removes it synchronously and
    /// best-effort sends `notifications/cancelled` — cleanup no longer depends
    /// on reaching an awaited result branch.
    pub async fn request(
        &self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
    ) -> Result<Value, MCPError> {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let json_id: JsonRpcId = id.into();
        let frame = serde_json::to_string(&MCPRequest::new(json_id.clone(), method, params))
            .map_err(|e| MCPError::new(-32603, format!("failed to encode request: {e}")))?;

        let (tx, rx) = oneshot::channel();
        // Register before sending, and re-check `closed` while holding the
        // pending lock: `fail_all_pending` stores `closed` and THEN takes this
        // lock to drain, so either it has not run yet (and will drain this
        // entry on EOF) or it has run (and we fail here) — no entry can be
        // inserted after the drain and abandoned to a timeout.
        {
            let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            if self.inner.closed.load(Ordering::Acquire) {
                return Err(MCPError::connection_lost());
            }
            pending.insert(json_id.clone(), tx);
        }
        let guard = PendingGuard::new(self.inner.clone(), json_id.clone());

        if self.send_frame(frame).await.is_err() {
            // The frame never reached the wire; remove the entry without
            // emitting a cancellation for a request the server never saw.
            guard.settle_without_cancel();
            return Err(MCPError::connection_lost());
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(response)) => {
                // The reader removed the entry before delivering the response.
                guard.settle();
                response.into_result()
            }
            Ok(Err(_)) => {
                // The reader task dropped the sender after EOF / parse shutdown.
                guard.settle();
                Err(MCPError::connection_lost())
            }
            Err(_) => {
                // Dropping the guard below removes the still-pending entry and
                // sends `notifications/cancelled` (B8/FA-70).
                Err(MCPError::new(
                    MCP_ERROR_REQUEST_TIMEOUT,
                    format!("MCP stdio request '{method}' timed out after {timeout:?}"),
                ))
            }
        }
    }

    /// Sends a JSON-RPC notification (no id, no response expected).
    ///
    /// Delivery is best-effort, per the JSON-RPC notification semantics: a
    /// server dying around handshake time must not turn the post-`initialize`
    /// `notifications/initialized` write into a flaky connect failure. The
    /// only hard error is an already-shut-down session (frame channel gone).
    pub async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), MCPError> {
        let message = notification_message(method, params);
        let frame = serde_json::to_string(&message)
            .map_err(|e| MCPError::new(-32603, format!("failed to encode notification: {e}")))?;
        self.send_frame(frame).await
    }

    /// Enqueues one newline-terminated frame; `Err` means the writer task is
    /// gone (process shutting down / dead).
    async fn send_frame(&self, mut frame: String) -> Result<(), MCPError> {
        frame.push('\n');
        let guard = self.inner.out_tx.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(tx) => tx.send(frame).map_err(|_| MCPError::connection_lost()),
            None => Err(MCPError::connection_lost()),
        }
    }

    /// Gracefully shuts the session down: closes stdin (EOF), waits briefly
    /// for the child to exit, then kills it. Idempotent.
    pub async fn shutdown(&self) {
        if self.inner.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        // Drop the outgoing channel: the writer task finishes and closes the
        // child's stdin, giving the server an EOF to exit on.
        let tx = self
            .inner
            .out_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(tx);

        // Take the child out under the synchronous lock, then await it after
        // dropping the guard (a std mutex guard must not live across `.await`).
        let mut child = self
            .inner
            .child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(child) = child.as_mut() {
            match tokio::time::timeout(STDIO_SHUTDOWN_GRACE, child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    // Grace period elapsed: force termination.
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                }
            }
        }
        drop(child);

        // Nothing can answer now; unblock any in-flight requests.
        fail_all_pending(&self.inner).await;
    }
}

/// Reads stdout frames and routes JSON-RPC messages for the session's lifetime.
async fn stdout_reader(inner: Arc<Inner>, stdout: ChildStdout) {
    let mut reader = BufReader::new(stdout);
    loop {
        // Bounded read: a misbehaving server can never OOM this reader by
        // emitting an arbitrarily long line. An oversized frame is *skipped in
        // place* (drained, drop, keep reading) rather than treated as fatal —
        // one malformed/oversized tool result must not kill the whole session
        // and fail every in-flight request (F-19, see #H-5).
        match read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES).await {
            Ok(Frame::Eof) => break, // process exited or closed stdout
            Ok(Frame::Line(line)) => handle_line(&inner, line.trim_end()).await,
            Ok(Frame::OversizeSkipped) => {
                log::warn!(
                    target: "lc_mcp::transport::stdio",
                    "skipping stdio frame >{} bytes (Oversize); in-flight \
                     requests remain intact",
                    MAX_STDIO_LINE_BYTES
                );
            }
            Err(_) => break,
        }
    }
    fail_all_pending(&inner).await;
}

/// The outcome of reading the next stdio frame.
#[derive(Debug)]
enum Frame {
    /// EOF reached with no buffered line.
    Eof,
    /// A complete newline-terminated frame (trailing `\n` included).
    Line(String),
    /// A single frame exceeded the size cap and was discarded in place (the
    /// stream is realigned to the following frame; nothing else was dropped).
    OversizeSkipped,
}

/// Reads the next newline-terminated frame from a stdio stream with a hard
/// per-frame byte cap.
///
/// A frame longer than `max` is not buffered past the cap and is *skipped
/// entirely* — its in-flight remainder is drained without being stored and the
/// reader resumes at the next `\n`-bounded frame. This keeps a single oversized
/// tool result from killing the connection the way a fatal `InvalidData` would
/// (F-19); the memory bound (#H-5) is preserved because nothing past the cap is
/// accumulated.
async fn read_next_frame<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> std::io::Result<Frame> {
    let mut line = String::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            // EOF: return whatever was already buffered (a trailing unterminated
            // line) or an explicit Eof when nothing is pending.
            return Ok(if line.is_empty() {
                Frame::Eof
            } else {
                Frame::Line(line)
            });
        }
        let newline = available.iter().position(|&b| b == b'\n');
        let consumed = match newline {
            Some(pos) => pos + 1,
            None => available.len(),
        };
        if line.len() + consumed > max {
            // Crossed the cap: discard this frame. Consume the current chunk
            // (through its newline if that ended the frame), then drain the
            // continuation — but only if the newline wasn't in this chunk, so a
            // frame that ends inside this chunk isn't double-discarded.
            let ended = newline.is_some();
            reader.consume(consumed);
            if !ended {
                drain_to_newline(reader).await?;
            }
            return Ok(Frame::OversizeSkipped);
        }
        line.push_str(&String::from_utf8_lossy(&available[..consumed]));
        reader.consume(consumed);
        if newline.is_some() {
            return Ok(Frame::Line(line));
        }
    }
}

/// Consumes (without buffering) everything up to and including the next `\n`,
/// so the reader resumes on a frame boundary after skipping an oversized frame.
async fn drain_to_newline<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<()> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(()); // EOF mid-skip
        }
        let newline = available.iter().position(|&b| b == b'\n');
        let consumed = match newline {
            Some(pos) => pos + 1,
            None => available.len(),
        };
        reader.consume(consumed);
        if newline.is_some() {
            return Ok(());
        }
    }
}

/// Parses and dispatches one stdout frame.
async fn handle_line(inner: &Arc<Inner>, line: &str) {
    if line.is_empty() {
        return;
    }
    let message: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => {
            // Per JSON-RPC 2.0: reply with a parse error carrying null id.
            let frame = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32700, "message": "Parse error"},
            })
            .to_string();
            enqueue_best_effort(inner, frame).await;
            return;
        }
    };

    let is_response = message.get("id").is_some()
        && (message.get("result").is_some() || message.get("error").is_some());
    let is_server_request = message.get("id").is_some() && message.get("method").is_some();

    if is_response {
        if let Ok(response) = serde_json::from_value::<MCPResponse>(message) {
            let id = response.id.clone();
            if let Some(id) = id {
                let sender = inner
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                if let Some(tx) = sender {
                    let _ = tx.send(response);
                }
            }
        }
        return;
    }

    if is_server_request {
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        let method = message
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or("")
            .to_string();
        let params = message.get("params").cloned();

        // `ping` is liveness and needs no handler (historical behavior).
        if method == "ping" {
            let frame = json!({"jsonrpc": "2.0", "id": id, "result": {}}).to_string();
            enqueue_best_effort(inner, frame).await;
            return;
        }

        match inner.request_handler() {
            Some(handler) => {
                // Run the handler off the reader task: sampling inference can
                // take a long time and must not stall unrelated responses.
                let inner = inner.clone();
                tokio::spawn(async move {
                    let outcome =
                        answer_client_request(handler.as_ref(), &method, params.as_ref()).await;
                    let frame = match outcome {
                        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                        Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
                    };
                    enqueue_best_effort(&inner, frame.to_string()).await;
                });
            }
            None => {
                // No handler registered: preserve the default -32601 answer.
                let frame = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {"code": -32601, "message": "Method not found (client exposes no server-request capabilities)"},
                })
                .to_string();
                enqueue_best_effort(inner, frame).await;
            }
        }
        return;
    }

    // Server notification (no id): nothing to answer; trace-level diagnostics
    // only — log facade avoids a hard dependency on a subscriber.
    log::trace!(
        target: "lc_mcp::transport::stdio",
        "server notification: {}",
        message
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or("?")
    );
}

/// Enqueues an outgoing frame without failing the reader if the session is
/// already closing.
async fn enqueue_best_effort(inner: &Arc<Inner>, frame: String) {
    let guard = inner.out_tx.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tx) = guard.as_ref() {
        let _ = tx.send(format!("{frame}\n"));
    }
}

/// Fails every pending request with a connection-lost response.
async fn fail_all_pending(inner: &Arc<Inner>) {
    inner.closed.store(true, Ordering::Release);
    // Drain under the lock, then resolve outside it (a oneshot send is
    // synchronous, but keeping the critical section to the map operation leaves
    // Drop's `remove_pending` uncontended).
    let pending: Vec<_> = {
        let mut guard = inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.drain().collect()
    };
    for (id, tx) in pending {
        let response = MCPResponse {
            jsonrpc: "2.0".to_string(),
            id: Some(id),
            result: None,
            error: Some(MCPError::connection_lost()),
        };
        let _ = tx.send(response);
    }
}

/// Owns the child stdin and serializes all outgoing frames.
async fn stdin_writer(
    inner: Arc<Inner>,
    mut stdin: ChildStdin,
    mut out_rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) {
    while let Some(frame) = out_rx.recv().await {
        if stdin.write_all(frame.as_bytes()).await.is_err() {
            break;
        }
        let _ = stdin.flush().await;
    }
    // Channel closed (shutdown) or write failed: drop stdin for EOF.
    let _ = stdin.shutdown().await;
    // A broken write generally means the child is dead; the stdout reader
    // observes EOF and drains pending — nothing more to do here.
    drop(inner);
}

/// Drains the child's stderr into the `log` facade (debug target) so server
/// logging can never fill the pipe and deadlock the server.
async fn stderr_pump(stderr: ChildStderr) {
    let mut reader = BufReader::new(stderr).lines();
    while let Ok(Some(line)) = reader.next_line().await {
        log::debug!(target: "lc_mcp::transport::stdio::stderr", "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spawning a missing executable fails fast with the connection-lost
    /// class, without panicking or leaving tasks behind.
    #[tokio::test]
    async fn spawn_missing_program_errors() {
        let command = StdioCommand::new("definitely-no-such-mcp-binary-0x22f4")
            .arg("--nope")
            .env("K", "V");
        let err = StdioTransport::spawn(command).unwrap_err();
        assert_eq!(err.code, -32000, "{err}");
        assert!(err.to_string().contains("failed to spawn"), "{err}");
    }

    /// A request after explicit shutdown fails immediately (connection lost),
    /// without hanging on a timeout.
    #[tokio::test]
    async fn request_after_shutdown_is_connection_lost() {
        // An instantly-exiting child (`true` / `cmd /C exit 0`): spawn
        // succeeds, shutdown is a fast wait, and the closed flag is set.
        let command = if cfg!(windows) {
            StdioCommand::new("cmd").args(["/C", "exit 0"])
        } else {
            StdioCommand::new("true")
        };
        let transport = StdioTransport::spawn(command).expect("spawn");
        transport.shutdown().await;
        transport.shutdown().await; // idempotent

        let err = transport
            .request("ping", None, Duration::from_secs(5))
            .await
            .unwrap_err();
        assert!(err.is_connection_lost(), "{err}");
    }

    /// F-19: an oversized frame is skipped in place rather than treated as
    /// fatal — following valid frames are read intact, so one >8MiB tool result
    /// cannot kill the connection and drop the rest of the protocol.
    #[tokio::test]
    async fn oversized_frame_is_skipped_and_following_frames_read() {
        use std::io::Cursor;
        let big = "x".repeat(MAX_STDIO_LINE_BYTES + 1024);
        // Oversized first frame, then two valid JSON-RPC frames.
        let data = format!("{big}\n{{\"id\":1}}\n{{\"id\":2}}\n");
        let mut reader = BufReader::new(Cursor::new(data));

        assert!(
            matches!(
                read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
                    .await
                    .unwrap(),
                Frame::OversizeSkipped
            ),
            "oversized frame must be skipped, not fatal"
        );
        let frame = read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
            .await
            .unwrap();
        if let Frame::Line(line) = frame {
            assert_eq!(line.trim_end(), "{\"id\":1}");
        } else {
            panic!("first valid frame must be read after the oversized one, got {frame:?}");
        }
        let frame = read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
            .await
            .unwrap();
        if let Frame::Line(line) = frame {
            assert_eq!(line.trim_end(), "{\"id\":2}");
        } else {
            panic!("second valid frame must be read, got {frame:?}");
        }
        assert!(
            matches!(
                read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
                    .await
                    .unwrap(),
                Frame::Eof
            ),
            "all frames consumed; the reader must then observe EOF, not fail"
        );
    }

    /// F-19 variant: an oversized frame whose newline lands in the *same* buffered
    /// chunk as the reported over-cap must still be skipped exactly once (not
    /// double-discarded past its own newline, which would swallow the next frame).
    #[tokio::test]
    async fn oversized_frame_ending_in_same_chunk_skips_once() {
        use std::io::Cursor;
        // Just over the cap, fed so the newline sits in the first (only) chunk.
        let big = "y".repeat(MAX_STDIO_LINE_BYTES + 4);
        let data = format!("{big}\n{{\"id\":9}}\n");
        let mut reader = BufReader::new(Cursor::new(data));

        assert!(matches!(
            read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
                .await
                .unwrap(),
            Frame::OversizeSkipped
        ));
        let frame = read_next_frame(&mut reader, MAX_STDIO_LINE_BYTES)
            .await
            .unwrap();
        if let Frame::Line(line) = frame {
            assert_eq!(line.trim_end(), "{\"id\":9}");
        } else {
            panic!("the valid frame after the oversized one must be preserved, got {frame:?}");
        }
    }

    /// StdioCommand builders compose.
    #[test]
    fn command_builder_shape() {
        let cmd = StdioCommand::new("srv")
            .arg("--x")
            .args(["a", "b"])
            .env("TOKEN", "t")
            .working_dir("/tmp");
        assert_eq!(cmd.program, PathBuf::from("srv"));
        assert_eq!(cmd.args, vec!["--x", "a", "b"]);
        assert_eq!(cmd.envs, vec![("TOKEN".to_string(), "t".to_string())]);
        assert_eq!(cmd.working_dir, Some(PathBuf::from("/tmp")));
    }

    // ---- FA-70: cancellation-safe pending cleanup ----

    #[test]
    fn pending_guard_removes_the_entry_and_emits_cancelled_on_drop() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let inner = Arc::new(Inner {
            out_tx: StdMutex::new(Some(tx)),
            pending: StdMutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            child: StdMutex::new(None),
            closed: AtomicBool::new(false),
            request_handler: RwLock::new(None),
        });
        let id: JsonRpcId = 7u64.into();
        let (resp_tx, _resp_rx) = oneshot::channel();
        inner
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), resp_tx);

        {
            let _guard = PendingGuard::new(inner.clone(), id.clone());
            // Dropped here, as if the request future were cancelled.
        }

        assert!(
            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty(),
            "a dropped request must remove its pending entry"
        );
        let frame = rx.try_recv().expect("cancellation frame enqueued");
        assert!(frame.contains("notifications/cancelled"), "{frame}");
        assert!(frame.contains("\"requestId\":7"), "{frame}");
    }

    #[test]
    fn settled_pending_guard_does_not_emit_a_cancellation() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let inner = Arc::new(Inner {
            out_tx: StdMutex::new(Some(tx)),
            pending: StdMutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            child: StdMutex::new(None),
            closed: AtomicBool::new(false),
            request_handler: RwLock::new(None),
        });
        let id: JsonRpcId = 9u64.into();
        let (resp_tx, _resp_rx) = oneshot::channel();
        inner
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.clone(), resp_tx);
        // Simulate the reader removing the entry before delivering the reply.
        inner.remove_pending(&id);

        PendingGuard::new(inner.clone(), id).settle();
        assert!(
            rx.try_recv().is_err(),
            "a normal completion must not cancel"
        );
    }

    // ---- FA-66: Drop without async shutdown ----

    /// A child that stays alive until killed (so the test proves Drop reaps it).
    fn long_lived_command() -> StdioCommand {
        if cfg!(windows) {
            // `ping` is the direct child and waits ~30s.
            StdioCommand::new("ping").args(["-n", "30", "127.0.0.1"])
        } else {
            StdioCommand::new("sleep").arg("30")
        }
    }

    #[tokio::test]
    async fn dropping_transport_without_shutdown_releases_child_and_tasks() {
        let transport = StdioTransport::spawn(long_lived_command()).expect("spawn");
        let inner = transport.inner.clone();
        let weak = Arc::downgrade(&inner);

        // Drop without `shutdown()`.
        drop(transport);

        // Drop takes the child synchronously, so `kill_on_drop` fires.
        assert!(
            inner
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_none(),
            "Drop must take the child so kill_on_drop can reap it"
        );

        // Closing the frame channel lets the writer exit; killing the child
        // gives the stdout reader EOF. Both must release their Arc<Inner>.
        drop(inner);
        for _ in 0..100 {
            if weak.upgrade().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            weak.upgrade().is_none(),
            "reader/writer tasks must release Inner after Drop (no Arc cycle)"
        );
    }

    #[tokio::test]
    async fn dropping_request_future_clears_its_pending_entry() {
        let transport = Arc::new(StdioTransport::spawn(long_lived_command()).expect("spawn"));
        let inner = transport.inner.clone();

        let handle = tokio::spawn({
            let transport = transport.clone();
            async move {
                transport
                    .request("test/never-answers", None, Duration::from_secs(30))
                    .await
            }
        });

        // Wait until the request has registered its pending entry.
        for _ in 0..100 {
            let len = inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len();
            if len == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            1
        );

        handle.abort();
        let _ = handle.await;

        // The RAII guard runs when the aborted future is dropped.
        for _ in 0..100 {
            if inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty(),
            "a cancelled request must remove its pending entry"
        );

        drop(transport);
    }
}
