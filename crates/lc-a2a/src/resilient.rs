//! P2-6: layered resilience for the A2A client.
//!
//! [`ResilientA2AClient`] wraps one or more [`A2AClient`]s and adds four
//! independent layers of fault tolerance, so a caller can trade a little extra
//! latency for far fewer hard failures:
//!
//! - **L1 — transport retry**: transient network failures ([`A2AError::Http`],
//!   [`A2AError::Timeout`]) are retried on the same agent with exponential
//!   backoff. API-level errors (a JSON-RPC `error` payload) are *not* retried —
//!   the server answered, it just refused.
//! - **L2 — connection re-establishment**: SSE subscriptions re-establish the
//!   connection a configurable number of times instead of failing on the first
//!   dropped connect.
//! - **L3 — task recovery**: an in-flight task is recovered by polling
//!   `tasks/get` via [`ResilientA2AClient::wait_for_task`] rather than
//!   re-created. A timeout surfaces the `task_id` so the caller can resume the
//!   wait later, or drive the task to a terminal state themselves.
//! - **L4 — degradation**: when the primary agent is unreachable (or refuses an
//!   idempotent operation), the request is retried against the configured
//!   fallback agents in order.
//!
//! L1/L2/L4 are applied automatically by the `send_*`/`get_*`/`cancel_*`
//! helpers; L3 is exposed as a public recovery method and used by the
//! `send_task_and_wait` variants.
//!
//! # Fallback idempotency (FA-65)
//!
//! The in-tree A2A servers keep their `message_id -> task_id` table **per
//! server instance**, so the same id does *not* deduplicate work across
//! independent fallback agents. By default each endpoint therefore gets its
//! own generated `message_id`, and a task-creating send does not fall back
//! after an ambiguous timeout (the primary may already have accepted and
//! started the task). If every configured endpoint shares one durable
//! idempotency authority (for example a single gateway/store), opt in with
//! [`ResilientA2AClient::with_shared_idempotency_authority`]: the same id is
//! then reused across hops and timeout fallback is enabled.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use crate::client::{A2AClient, A2ASseStream};
use crate::protocol::{A2AMessage, A2ATask, A2ATaskDetails, A2ATaskResult, AgentCard, TaskStatus};
use crate::A2AError;

/// A boxed future that borrows the client it operates on (`'a`).
type BoxedOp<'a, T> = Pin<Box<dyn Future<Output = Result<T, A2AError>> + Send + 'a>>;

/// Tuning knobs for [`ResilientA2AClient`].
///
/// All four layers are governed here; the defaults are conservative (small
/// backoff, a couple of retries) so the wrapper is safe to enable everywhere.
#[derive(Debug, Clone)]
pub struct ResilienceConfig {
    /// L1: transport retries per request, on the same agent.
    ///
    /// A retry happens only for transient [`A2AError::Http`]/[`A2AError::Timeout`]
    /// failures; API-level errors surface immediately.
    pub max_transport_retries: usize,
    /// L1: base backoff between retries. The delay grows exponentially
    /// (`base`, `2*base`, `4*base`, ...) per attempt.
    pub retry_base_delay: Duration,
    /// L2: how many times a dropped SSE connection is re-established before the
    /// error is surfaced.
    pub max_reconnect_attempts: usize,
    /// L3: overall deadline for [`ResilientA2AClient::wait_for_task`] (and the
    /// `send_task_and_wait` variants) before the task is reported timed out.
    ///
    /// A timed-out wait is recoverable — the caller keeps the `task_id` and can
    /// call [`ResilientA2AClient::wait_for_task`] again.
    pub task_timeout: Duration,
}

impl Default for ResilienceConfig {
    fn default() -> Self {
        Self {
            max_transport_retries: 2,
            retry_base_delay: Duration::from_millis(50),
            max_reconnect_attempts: 2,
            task_timeout: Duration::from_secs(30),
        }
    }
}

/// How generated `message_id`s are scoped across the fallback chain (FA-65).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackIdempotency {
    /// Default: every endpoint gets its own generated id. A per-server
    /// idempotency table only deduplicates retries that reach that same server,
    /// so ids are never shared across independent agents and a task-creating
    /// send is not retried on another agent after an ambiguous timeout.
    Independent,
    /// The caller declared that all endpoints share one durable idempotency
    /// authority. One generated id is reused across the whole chain and
    /// timeout fallback is safe.
    Shared,
}

/// A client that absorbs transient failures and degrades to backup agents.
///
/// Wraps a primary [`A2AClient`] plus an ordered list of fallback agents (L4).
/// Every operation is attempted against the primary first — with L1 transport
/// retries — and moves down the fallback chain only when the current agent
/// cannot serve the request.
///
/// Exactly-once delivery across fallback hops requires a durable idempotency
/// authority shared by every endpoint; see
/// [`ResilientA2AClient::with_shared_idempotency_authority`]. Without it, each
/// endpoint is treated as an independent authority (the safe default).
pub struct ResilientA2AClient {
    /// The preferred agent.
    primary: A2AClient,
    /// Backup agents tried in order when the primary is unreachable (L4).
    fallbacks: Vec<A2AClient>,
    /// Retry / reconnect / recovery tuning.
    config: ResilienceConfig,
    /// How generated message ids are scoped across endpoints (FA-65).
    fallback_idempotency: FallbackIdempotency,
}

impl ResilientA2AClient {
    /// Create a resilient client around a single primary agent.
    pub fn new(primary: A2AClient, config: ResilienceConfig) -> Self {
        Self {
            primary,
            fallbacks: Vec::new(),
            config,
            fallback_idempotency: FallbackIdempotency::Independent,
        }
    }

    /// Add a fallback agent tried after the primary (L4).
    ///
    /// Multiple fallbacks are consulted in the order they are added.
    pub fn with_fallback(mut self, fallback: A2AClient) -> Self {
        self.fallbacks.push(fallback);
        self
    }

    /// Declare whether every configured endpoint shares one durable
    /// idempotency authority (FA-65).
    ///
    /// `false` (the default) is the safe choice for independent A2A agents,
    /// whose `message_id` tables are per server:
    ///
    /// - each endpoint receives its own generated `message_id`;
    /// - a task-creating send is **not** retried on a fallback after an
    ///   ambiguous timeout, because the primary may already have accepted and
    ///   started the task.
    ///
    /// `true` is only correct when a retry carrying the same `message_id` is
    /// guaranteed to deduplicate across every endpoint (e.g. a shared gateway
    /// or store). It reuses one generated id across the chain and allows
    /// timeout fallback.
    ///
    /// Caller-supplied ids ([`ResilientA2AClient::send_task_with_message_id`])
    /// are always sent verbatim; their cross-endpoint deduplication has the
    /// same shared-authority requirement.
    pub fn with_shared_idempotency_authority(mut self, shared: bool) -> Self {
        self.fallback_idempotency = if shared {
            FallbackIdempotency::Shared
        } else {
            FallbackIdempotency::Independent
        };
        self
    }

    /// The active resilience configuration.
    pub fn config(&self) -> &ResilienceConfig {
        &self.config
    }

    /// The endpoint at `index` (0 = primary, then fallbacks in order).
    fn endpoint(&self, index: usize) -> &A2AClient {
        match index {
            0 => &self.primary,
            i => &self.fallbacks[i - 1],
        }
    }

    /// Message ids for each endpoint (primary first), in endpoint order.
    ///
    /// In the default independent mode every endpoint gets a distinct id so a
    /// fallback cannot rely on another server's per-instance idempotency table.
    /// In shared mode all endpoints reuse one id. An explicit caller id is
    /// always used verbatim on every endpoint.
    fn message_ids_per_endpoint(&self, explicit: Option<&str>) -> Vec<String> {
        let count = 1 + self.fallbacks.len();
        match explicit {
            Some(id) => vec![id.to_string(); count],
            None => match self.fallback_idempotency {
                FallbackIdempotency::Independent => (0..count)
                    .map(|_| uuid::Uuid::new_v4().to_string())
                    .collect(),
                FallbackIdempotency::Shared => {
                    let id = uuid::Uuid::new_v4().to_string();
                    vec![id; count]
                }
            },
        }
    }

    /// Fetch the primary agent's card, retrying transient failures and
    /// degrading to fallbacks (L1/L4).
    pub async fn get_agent_card(&self) -> Result<AgentCard, A2AError> {
        let (card, _) = self
            .with_fallbacks(
                &|c, _| Box::pin(async move { c.get_agent_card().await }),
                should_fallback,
            )
            .await?;
        Ok(card)
    }

    /// Send a task, retrying transient transport failures and degrading to
    /// fallback agents (L1/L4).
    ///
    /// Idempotency scope follows the client's fallback mode: by default each
    /// endpoint receives its own generated `message_id` and an ambiguous
    /// timeout does not hop to another agent (see
    /// [`ResilientA2AClient::with_shared_idempotency_authority`]). L1 retries on
    /// one endpoint always reuse that endpoint's id.
    pub async fn send_task(&self, message: A2AMessage) -> Result<A2ATask, A2AError> {
        let (task, _) = self.send_task_indexed(message).await?;
        Ok(task)
    }

    /// Like [`Self::send_task`], but also reports which endpoint created the
    /// task so the caller can poll that same endpoint (FA-64).
    async fn send_task_indexed(&self, message: A2AMessage) -> Result<(A2ATask, usize), A2AError> {
        let ids = self.message_ids_per_endpoint(None);
        self.with_fallbacks(
            &|c, index| {
                let msg = message.clone();
                let mid = ids[index].clone();
                Box::pin(async move { c.send_task_with_message_id(msg, &mid).await })
            },
            |err| should_fallback_send(err, self.fallback_idempotency),
        )
        .await
    }

    /// Send a task with a caller-chosen idempotency key, retrying L1 failures
    /// and degrading to fallback agents (L1/L4).
    ///
    /// The id is sent verbatim on every endpoint. Cross-endpoint duplicate
    /// suppression only holds when the endpoints share an idempotency
    /// authority; independent servers keep separate tables (FA-65).
    pub async fn send_task_with_message_id(
        &self,
        message: A2AMessage,
        message_id: &str,
    ) -> Result<A2ATask, A2AError> {
        let (task, _) = self
            .send_task_with_message_id_indexed(message, message_id)
            .await?;
        Ok(task)
    }

    async fn send_task_with_message_id_indexed(
        &self,
        message: A2AMessage,
        message_id: &str,
    ) -> Result<(A2ATask, usize), A2AError> {
        let ids = self.message_ids_per_endpoint(Some(message_id));
        self.with_fallbacks(
            &|c, index| {
                let msg = message.clone();
                let mid = ids[index].clone();
                Box::pin(async move { c.send_task_with_message_id(msg, &mid).await })
            },
            |err| should_fallback_send(err, self.fallback_idempotency),
        )
        .await
    }

    /// Resume an `input-required` task (P2-3), retrying and degrading like
    /// [`ResilientA2AClient::send_task`].
    pub async fn resume_task(
        &self,
        task_id: &str,
        message: A2AMessage,
    ) -> Result<A2ATask, A2AError> {
        // Same fallback idempotency contract as `send_task`: a continuation is
        // a side-effecting write, so ids are per endpoint unless the caller
        // declared a shared authority.
        let ids = self.message_ids_per_endpoint(None);
        let (task, _) = self
            .with_fallbacks(
                &|c, index| {
                    let tid = task_id.to_string();
                    let msg = message.clone();
                    let mid = ids[index].clone();
                    Box::pin(async move { c.resume_task_with_message_id(&tid, msg, &mid).await })
                },
                |err| should_fallback_send(err, self.fallback_idempotency),
            )
            .await?;
        Ok(task)
    }

    /// Read a task by ID (idempotent; safe to retry across fallbacks).
    pub async fn get_task(&self, task_id: &str) -> Result<A2ATask, A2AError> {
        let (task, _) = self
            .with_fallbacks(
                &|c, _| {
                    let tid = task_id.to_string();
                    Box::pin(async move { c.get_task(&tid).await })
                },
                should_fallback,
            )
            .await?;
        Ok(task)
    }

    /// Read a task's details and result (idempotent; safe to retry).
    pub async fn get_task_details(&self, task_id: &str) -> Result<A2ATaskDetails, A2AError> {
        let (details, _) = self
            .with_fallbacks(
                &|c, _| {
                    let tid = task_id.to_string();
                    Box::pin(async move { c.get_task_details(&tid).await })
                },
                should_fallback,
            )
            .await?;
        Ok(details)
    }

    /// Cancel a task by ID (idempotent; safe to retry).
    pub async fn cancel_task(&self, task_id: &str) -> Result<A2ATask, A2AError> {
        let (task, _) = self
            .with_fallbacks(
                &|c, _| {
                    let tid = task_id.to_string();
                    Box::pin(async move { c.cancel_task(&tid).await })
                },
                should_fallback,
            )
            .await?;
        Ok(task)
    }

    /// Send a task and block until it reaches a terminal state (L1/L4 + L3).
    ///
    /// The wait is recovered by polling `tasks/get` on **the endpoint that
    /// created the task** (the primary or the fallback that won), never by
    /// re-sending it (FA-64). If the wait times out, the error carries the
    /// `task_id` so the caller can recover later with
    /// [`ResilientA2AClient::wait_for_task`] (which still polls the primary).
    pub async fn send_task_and_wait(
        &self,
        message: A2AMessage,
        timeout: Duration,
    ) -> Result<A2ATaskResult, A2AError> {
        let (task, index) = self.send_task_indexed(message).await?;
        self.wait_for_task_via(self.endpoint(index), &task.id, timeout)
            .await
    }

    /// Idempotent variant of [`ResilientA2AClient::send_task_and_wait`].
    ///
    /// Polls the endpoint that accepted the task, like
    /// [`ResilientA2AClient::send_task_and_wait`].
    pub async fn send_task_and_wait_with_message_id(
        &self,
        message: A2AMessage,
        message_id: &str,
        timeout: Duration,
    ) -> Result<A2ATaskResult, A2AError> {
        let (task, index) = self
            .send_task_with_message_id_indexed(message, message_id)
            .await?;
        self.wait_for_task_via(self.endpoint(index), &task.id, timeout)
            .await
    }

    /// L3: recover an in-flight task by polling `tasks/get` until it reaches a
    /// terminal state, without ever re-creating it.
    ///
    /// Polls the primary agent. Use this when the `task_id` was issued by the
    /// primary; the `send_task_and_wait` variants automatically poll whichever
    /// endpoint created the task. L1 transport retries apply to each individual
    /// `get` so a transient network blip does not abort the wait. Returns the
    /// result on completion, a mapped error for
    /// `failed`/`cancelled`/`rejected`/`expired` and `auth-required`, an
    /// [`A2AError::InputRequired`] when the agent asks for more input, and an
    /// [`A2AError::Timeout`] carrying the `task_id` when `timeout` elapses.
    pub async fn wait_for_task(
        &self,
        task_id: &str,
        timeout: Duration,
    ) -> Result<A2ATaskResult, A2AError> {
        self.wait_for_task_via(&self.primary, task_id, timeout)
            .await
    }

    /// Poll `client` for the outcome of `task_id` (FA-64: the caller may be a
    /// fallback endpoint, not the primary).
    async fn wait_for_task_via(
        &self,
        client: &A2AClient,
        task_id: &str,
        timeout: Duration,
    ) -> Result<A2ATaskResult, A2AError> {
        let start = Instant::now();
        let poll_interval = Duration::from_secs(1);

        loop {
            let details = retry_on(
                client,
                0,
                self.config.max_transport_retries,
                self.config.retry_base_delay,
                &|c, _| {
                    let tid = task_id.to_string();
                    Box::pin(async move { c.get_task_details(&tid).await })
                },
            )
            .await?;

            match details.task.status {
                TaskStatus::Completed => {
                    return details.result.ok_or_else(|| {
                        A2AError::Parse(format!("Task {} completed without a result", task_id))
                    })
                }
                TaskStatus::Failed => {
                    return Err(A2AError::Api {
                        code: -32000,
                        message: details.error.unwrap_or_else(|| "Task failed".to_string()),
                    })
                }
                TaskStatus::Cancelled => {
                    return Err(A2AError::Api {
                        code: -32000,
                        message: format!("Task {} was cancelled", task_id),
                    })
                }
                TaskStatus::Rejected => {
                    return Err(A2AError::Api {
                        code: -32000,
                        message: format!("Task {} was rejected", task_id),
                    })
                }
                TaskStatus::Expired => {
                    return Err(A2AError::Api {
                        code: -32000,
                        message: format!("Task {} expired", task_id),
                    })
                }
                TaskStatus::AuthRequired => {
                    return Err(A2AError::Api {
                        code: 401,
                        message: format!("Task {} requires authentication", task_id),
                    })
                }
                TaskStatus::InputRequired => {
                    // P2-3: the agent needs more information — surface it so the
                    // caller can answer via `resume_task` instead of polling forever.
                    return Err(A2AError::InputRequired {
                        task_id: task_id.to_string(),
                        prompt: details
                            .error
                            .unwrap_or_else(|| "Input required".to_string()),
                    });
                }
                TaskStatus::Submitted | TaskStatus::Working => {
                    if start.elapsed() > timeout {
                        return Err(A2AError::Timeout(format!(
                            "Task {} did not complete within {:?}; \
                             recover by calling wait_for_task again",
                            task_id, timeout
                        )));
                    }
                    tokio::time::sleep(poll_interval).await;
                }
            }
        }
    }

    /// Open an SSE subscription, re-establishing a dropped connection up to
    /// [`ResilienceConfig::max_reconnect_attempts`] times (L2).
    ///
    /// The `sse_url` pins the endpoint, so no fallback hopping is performed
    /// here; reconnection happens against the same agent. Events are also
    /// recoverable via [`ResilientA2AClient::wait_for_task`] if the stream is
    /// lost mid-flight.
    pub async fn connect_sse(&self, sse_url: &str) -> Result<A2ASseStream, A2AError> {
        retry_on(
            &self.primary,
            0,
            self.config.max_reconnect_attempts,
            self.config.retry_base_delay,
            &|c, _| {
                let url = sse_url.to_string();
                Box::pin(async move { c.connect_sse(&url).await })
            },
        )
        .await
    }

    /// Send a task and stream its notifications, reconnecting the subscription
    /// as needed (L2) and retrying the send (L1/L4).
    pub async fn send_task_streaming(
        &self,
        sse_url: &str,
        message: A2AMessage,
    ) -> Result<A2ASseStream, A2AError> {
        let stream = self.connect_sse(sse_url).await?;
        // L1 retries on one endpoint reuse the same id; fallback id scoping
        // follows the client's configured authority (FA-65).
        self.send_task(message).await?;
        Ok(stream)
    }

    /// L4: run `op` against the primary — with L1 retries — then against each
    /// fallback in order until one succeeds.
    ///
    /// `may_fallback` decides whether a failure of the current endpoint should
    /// degrade to the next one; `op` receives the endpoint index so callers can
    /// select a per-endpoint idempotency key. Returns the value together with
    /// the index of the endpoint that produced it.
    async fn with_fallbacks<F, T, P>(&self, op: &F, may_fallback: P) -> Result<(T, usize), A2AError>
    where
        F: for<'a> Fn(&'a A2AClient, usize) -> BoxedOp<'a, T>,
        P: Fn(&A2AError) -> bool,
    {
        let mut last_err: Option<A2AError> = None;
        for (index, client) in std::iter::once(&self.primary)
            .chain(self.fallbacks.iter())
            .enumerate()
        {
            match retry_on(
                client,
                index,
                self.config.max_transport_retries,
                self.config.retry_base_delay,
                op,
            )
            .await
            {
                Ok(value) => return Ok((value, index)),
                // A different agent might still serve this request — degrade.
                Err(err) if may_fallback(&err) => last_err = Some(err),
                // Caller-side or possibly-accepted failures are terminal; see
                // `should_fallback` / `should_fallback_send`.
                Err(err) => return Err(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            A2AError::Http("no A2A endpoints configured for resilient client".to_string())
        }))
    }
}

/// L1: is this error transient enough to retry on the same agent?
fn is_retryable(err: &A2AError) -> bool {
    matches!(err, A2AError::Http(_) | A2AError::Timeout(_))
}

/// L4: could a different agent plausibly succeed where this one failed?
///
/// Transport and API errors might, so they trigger degradation; parse,
/// signature, and input-required errors are intrinsic to the request/agent and
/// surface immediately.
fn should_fallback(err: &A2AError) -> bool {
    !matches!(
        err,
        A2AError::Parse(_) | A2AError::Signature(_) | A2AError::InputRequired { .. }
    )
}

/// L4 for task-creating sends: may the next endpoint be tried?
///
/// A timeout is ambiguous — the request may have reached the endpoint and
/// created (and started) the task before the response was lost. With
/// independent per-server idempotency tables a fallback hop would then run the
/// chain a second time, so the default mode stops there. When the caller
/// declared a shared authority the id is reused and a timeout may fall back.
fn should_fallback_send(err: &A2AError, mode: FallbackIdempotency) -> bool {
    if !should_fallback(err) {
        return false;
    }
    match mode {
        FallbackIdempotency::Shared => true,
        FallbackIdempotency::Independent => !matches!(err, A2AError::Timeout(_)),
    }
}

/// Run `op` against a single client, retrying transient failures with
/// exponential backoff up to `max_retries` (L1).
async fn retry_on<F, T>(
    client: &A2AClient,
    endpoint_index: usize,
    max_retries: usize,
    base_delay: Duration,
    op: &F,
) -> Result<T, A2AError>
where
    F: for<'a> Fn(&'a A2AClient, usize) -> BoxedOp<'a, T>,
{
    for attempt in 0..=max_retries {
        match op(client, endpoint_index).await {
            Ok(value) => return Ok(value),
            Err(err) if attempt < max_retries && is_retryable(&err) => {
                let delay = base_delay.saturating_mul(2u32.saturating_pow(attempt as u32));
                tokio::time::sleep(delay).await;
            }
            // Non-retryable error, or retries exhausted — surface it.
            Err(err) => return Err(err),
        }
    }
    unreachable!("loop covers attempts 0..={max_retries}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    /// Request handler: given the request path and JSON body, return the
    /// HTTP status and response body.
    type Handler = Arc<dyn Fn(&str, &str) -> (u16, String) + Send + Sync>;

    async fn read_request(stream: &mut TcpStream) -> (String, String) {
        let mut buf = vec![0u8; 4096];
        let mut request = Vec::new();
        let mut head_end = None;
        while head_end.is_none() {
            let n = stream.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
            head_end = request.windows(4).position(|w| w == b"\r\n\r\n");
        }
        let head_end = head_end.expect("request head terminator");
        let head = String::from_utf8_lossy(&request[..head_end]).to_string();
        let body_len = head
            .lines()
            .find_map(|l| l.strip_prefix("Content-Length:"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let mut body = request[head_end + 4..].to_vec();
        while body.len() < body_len {
            let n = stream.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            body.extend_from_slice(&buf[..n]);
        }
        let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
        (path, String::from_utf8_lossy(&body).to_string())
    }

    async fn write_response(stream: &mut TcpStream, status: u16, body: &str) {
        let reason = match status {
            200 => "OK",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Status",
        };
        let head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(head.as_bytes()).await;
        let _ = stream.write_all(body.as_bytes()).await;
        let _ = stream.shutdown().await;
    }

    /// Spawn a raw HTTP server on an ephemeral port; returns its base URL.
    async fn spawn_server(handler: Handler) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (stream, _) = match listener.accept().await {
                    Ok(s) => s,
                    Err(_) => break,
                };
                let handler = handler.clone();
                tokio::spawn(async move {
                    let mut stream = stream;
                    let (path, body) = read_request(&mut stream).await;
                    let (status, response) = handler(&path, &body);
                    write_response(&mut stream, status, &response).await;
                });
            }
        });
        format!("http://127.0.0.1:{port}")
    }

    /// A `tasks/send` or `tasks/get` success payload with a completed task.
    fn completed_task_response(task_id: &str, output: &str) -> String {
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"result":{{"task":{{"id":"{task_id}","message":{{"role":"user","content":"hi"}},"status":"completed"}},"result":{{"output":"{output}"}}}}}}"#
        )
    }

    /// A `tasks/send` success payload with a still-working task.
    fn working_task_response(task_id: &str) -> String {
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"result":{{"task":{{"id":"{task_id}","message":{{"role":"user","content":"hi"}},"status":"working"}}}}}}"#
        )
    }

    /// A JSON-RPC error payload (HTTP 200 with an `error` member).
    fn api_error_response() -> String {
        r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"denied"}}"#.to_string()
    }

    fn fast_config() -> ResilienceConfig {
        ResilienceConfig {
            max_transport_retries: 2,
            retry_base_delay: Duration::from_millis(10),
            max_reconnect_attempts: 0,
            task_timeout: Duration::from_secs(5),
        }
    }

    #[tokio::test]
    async fn transport_retry_recovers_from_transient_failures() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let handler: Handler = Arc::new(move |_path, _body| {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                (500, "boom".to_string())
            } else {
                (200, completed_task_response("task-retry", "ok"))
            }
        });
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        let task = client.send_task(A2AMessage::user("hi")).await.unwrap();
        assert_eq!(task.id, "task-retry");
        // Two transport failures + one success = three attempts on the primary.
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn api_error_is_not_retried() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let handler: Handler = Arc::new(move |_path, _body| {
            counter.fetch_add(1, Ordering::SeqCst);
            (200, api_error_response())
        });
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        let err = client.send_task(A2AMessage::user("hi")).await.unwrap_err();
        assert!(matches!(err, A2AError::Api { code: -32000, .. }));
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn falls_back_to_alternate_agent_when_primary_is_down() {
        let primary_hits = Arc::new(AtomicUsize::new(0));
        let hits = primary_hits.clone();
        let primary: Handler = Arc::new(move |_path, _body| {
            hits.fetch_add(1, Ordering::SeqCst);
            (500, "down".to_string())
        });
        let primary_base = spawn_server(primary).await;

        let fallback: Handler =
            Arc::new(|_path, _body| (200, completed_task_response("from-fallback", "ok")));
        let fallback_base = spawn_server(fallback).await;

        let config = ResilienceConfig {
            max_transport_retries: 1,
            retry_base_delay: Duration::from_millis(5),
            ..fast_config()
        };
        let client = ResilientA2AClient::new(A2AClient::new(primary_base).unwrap(), config)
            .with_fallback(A2AClient::new(fallback_base).unwrap());

        let task = client.send_task(A2AMessage::user("hi")).await.unwrap();
        assert_eq!(task.id, "from-fallback");
        assert_eq!(primary_hits.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn does_not_fall_back_on_parse_error() {
        let primary: Handler = Arc::new(|_path, _body| (200, "not-json{{{".to_string()));
        let primary_base = spawn_server(primary).await;

        let fallback_hits = Arc::new(AtomicUsize::new(0));
        let hits = fallback_hits.clone();
        let fallback: Handler = Arc::new(move |_path, _body| {
            hits.fetch_add(1, Ordering::SeqCst);
            (200, completed_task_response("fallback", "ok"))
        });
        let fallback_base = spawn_server(fallback).await;

        let client = ResilientA2AClient::new(A2AClient::new(primary_base).unwrap(), fast_config())
            .with_fallback(A2AClient::new(fallback_base).unwrap());

        let err = client.send_task(A2AMessage::user("hi")).await.unwrap_err();
        assert!(matches!(err, A2AError::Parse(_)));
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);
    }

    /// Extract the idempotency key (`metadata.message_id`) from a JSON-RPC
    /// request body, if present.
    fn extract_message_id(body: &str) -> Option<String> {
        serde_json::from_str::<serde_json::Value>(body)
            .ok()?
            .get("metadata")?
            .get("message_id")?
            .as_str()
            .map(ToOwned::to_owned)
    }

    #[tokio::test]
    async fn transport_retries_reuse_one_stable_message_id() {
        // Invariant (C-A2A-4): every L1 retry of one logical send must carry
        // the *same* idempotency key — otherwise a response lost after the
        // server already created the task makes the retry run the chain twice.
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_in_handler = seen.clone();
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let handler: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                seen_in_handler.lock().unwrap().push(mid);
            }
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                (500, "boom".to_string())
            } else {
                (200, completed_task_response("task-retry", "ok"))
            }
        });
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        let task = client.send_task(A2AMessage::user("hi")).await.unwrap();
        assert_eq!(task.id, "task-retry");

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3, "all three attempts carry a message_id");
        assert!(seen[0].len() > 16, "message_id looks like a fresh uuid");
        assert!(
            seen.iter().all(|mid| mid == &seen[0]),
            "every retry reuses the same id: {seen:?}"
        );
    }

    #[tokio::test]
    async fn fallback_hops_use_distinct_ids_by_default() {
        // FA-65: the in-tree servers keep a per-server idempotency table, so
        // reusing the primary's id on an independent fallback would NOT dedupe
        // the chain. The default independent mode must therefore mint a
        // distinct id per endpoint rather than pretending otherwise.
        let primary_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let primary_seen_h = primary_seen.clone();
        let primary: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                primary_seen_h.lock().unwrap().push(mid);
            }
            (500, "down".to_string())
        });
        let primary_base = spawn_server(primary).await;

        let fallback_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fallback_seen_h = fallback_seen.clone();
        let fallback: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                fallback_seen_h.lock().unwrap().push(mid);
            }
            (200, completed_task_response("from-fallback", "ok"))
        });
        let fallback_base = spawn_server(fallback).await;

        let config = ResilienceConfig {
            max_transport_retries: 1,
            retry_base_delay: Duration::from_millis(5),
            ..fast_config()
        };
        let client = ResilientA2AClient::new(A2AClient::new(primary_base).unwrap(), config)
            .with_fallback(A2AClient::new(fallback_base).unwrap());

        let task = client.send_task(A2AMessage::user("hi")).await.unwrap();
        assert_eq!(task.id, "from-fallback");

        // L1 retries on the primary still reuse one stable id there.
        let primary_ids = primary_seen.lock().unwrap();
        assert_eq!(primary_ids.len(), 2);
        assert!(primary_ids.iter().all(|mid| mid == &primary_ids[0]));
        // The fallback endpoint gets its own id.
        let fallback_ids = fallback_seen.lock().unwrap();
        assert_eq!(fallback_ids.len(), 1);
        assert_ne!(
            &fallback_ids[0], &primary_ids[0],
            "independent fallback endpoints must not share the primary's id"
        );
    }

    #[tokio::test]
    async fn shared_idempotency_authority_reuses_one_id_across_fallbacks() {
        // FA-65: when the caller explicitly declares a shared idempotency
        // authority, the whole chain may reuse one id (and only then is
        // cross-endpoint dedupe meaningful).
        let primary_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let primary_seen_h = primary_seen.clone();
        let primary: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                primary_seen_h.lock().unwrap().push(mid);
            }
            (500, "down".to_string())
        });
        let primary_base = spawn_server(primary).await;

        let fallback_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fallback_seen_h = fallback_seen.clone();
        let fallback: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                fallback_seen_h.lock().unwrap().push(mid);
            }
            (200, completed_task_response("from-fallback", "ok"))
        });
        let fallback_base = spawn_server(fallback).await;

        let config = ResilienceConfig {
            max_transport_retries: 1,
            retry_base_delay: Duration::from_millis(5),
            ..fast_config()
        };
        let client = ResilientA2AClient::new(A2AClient::new(primary_base).unwrap(), config)
            .with_fallback(A2AClient::new(fallback_base).unwrap())
            .with_shared_idempotency_authority(true);

        client.send_task(A2AMessage::user("hi")).await.unwrap();

        let expected = primary_seen.lock().unwrap()[0].clone();
        let fallback_ids = fallback_seen.lock().unwrap();
        assert_eq!(fallback_ids.len(), 1);
        assert_eq!(
            fallback_ids[0], expected,
            "shared-authority mode reuses one id across the chain"
        );
    }

    #[test]
    fn independent_mode_does_not_fall_back_after_an_ambiguous_timeout() {
        // FA-65: a timeout may occur after the primary accepted the task. With
        // independent servers the fallback would run the chain again, so the
        // send path stops instead of degrading. A shared authority makes the
        // retry safe.
        let timeout = A2AError::Timeout("lost response".to_string());
        assert!(
            !should_fallback_send(&timeout, FallbackIdempotency::Independent),
            "independent endpoints must not retry a possibly-accepted send"
        );
        assert!(
            should_fallback_send(&timeout, FallbackIdempotency::Shared),
            "a shared idempotency authority makes timeout fallback safe"
        );
        // A refusal from the server still degrades in both modes.
        let http = A2AError::Http("A2A request failed with status 500".to_string());
        assert!(should_fallback_send(
            &http,
            FallbackIdempotency::Independent
        ));
        assert!(should_fallback_send(&http, FallbackIdempotency::Shared));
        // Caller-side errors never degrade.
        let parse = A2AError::Parse("bad json".to_string());
        assert!(!should_fallback_send(&parse, FallbackIdempotency::Shared));
    }

    #[tokio::test]
    async fn explicit_message_id_is_preserved_on_the_wire() {
        // The caller-supplied idempotency key must reach the wire verbatim
        // across retries (no per-attempt regeneration).
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_h = seen.clone();
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let handler: Handler = Arc::new(move |_path, body| {
            if let Some(mid) = extract_message_id(body) {
                seen_h.lock().unwrap().push(mid);
            }
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                (500, "boom".to_string())
            } else {
                (200, completed_task_response("task-explicit", "ok"))
            }
        });
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        client
            .send_task_with_message_id(A2AMessage::user("hi"), "idem-abc-123")
            .await
            .unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.as_slice(), ["idem-abc-123", "idem-abc-123"]);
    }

    #[tokio::test]
    async fn wait_for_task_recovers_a_pending_task_by_id() {
        let handler: Handler = Arc::new(|_path, body| {
            if body.contains("tasks/get") {
                (200, completed_task_response("t1", "recovered"))
            } else {
                (200, working_task_response("t1"))
            }
        });
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        let result = client
            .send_task_and_wait(A2AMessage::user("hi"), Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(result.output, "recovered");
    }

    #[tokio::test]
    async fn fallback_task_is_polled_on_its_originating_endpoint() {
        // FA-64: when the primary cannot create the task and a fallback does,
        // the wait must poll that fallback for the outcome — not the primary
        // (which would fail forever with its 500).
        let primary: Handler = Arc::new(|_path, _body| (500, "primary down".to_string()));
        let primary_base = spawn_server(primary).await;

        let fallback: Handler = Arc::new(|_path, body| {
            if body.contains("tasks/get") {
                (
                    200,
                    completed_task_response("fallback-task", "from-fallback"),
                )
            } else {
                (200, working_task_response("fallback-task"))
            }
        });
        let fallback_base = spawn_server(fallback).await;

        let config = ResilienceConfig {
            max_transport_retries: 1,
            retry_base_delay: Duration::from_millis(5),
            ..fast_config()
        };
        let client = ResilientA2AClient::new(A2AClient::new(primary_base).unwrap(), config)
            .with_fallback(A2AClient::new(fallback_base).unwrap());

        let result = client
            .send_task_and_wait(A2AMessage::user("hi"), Duration::from_secs(5))
            .await
            .expect("the fallback task must be polled on the endpoint that created it");
        assert_eq!(result.output, "from-fallback");
    }

    #[tokio::test]
    async fn wait_for_task_times_out_and_exposes_task_id_for_recovery() {
        let handler: Handler = Arc::new(|_path, _body| (200, working_task_response("t-stuck")));
        let base = spawn_server(handler).await;

        let client = ResilientA2AClient::new(A2AClient::new(base).unwrap(), fast_config());
        let err = client
            .wait_for_task("t-stuck", Duration::from_millis(100))
            .await
            .unwrap_err();
        assert!(matches!(err, A2AError::Timeout(_)));
        assert!(err.to_string().contains("t-stuck"));
    }

    #[tokio::test]
    async fn connect_sse_reconnects_after_transient_failure() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let handler: Handler = Arc::new(move |_path, _body| {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                (500, "down".to_string())
            } else {
                (200, String::new())
            }
        });
        let base = spawn_server(handler).await;

        let config = ResilienceConfig {
            max_reconnect_attempts: 1,
            retry_base_delay: Duration::from_millis(5),
            ..fast_config()
        };
        let client = ResilientA2AClient::new(A2AClient::new(base.clone()).unwrap(), config);
        let _stream = client.connect_sse(&format!("{base}/events")).await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }
}
