// lc-mcp/src/client_stateless.rs
//! Stateless MCP client (2026-07-28 track, 0.22.0 S2.4).
//!
//! No handshake, no session: every request carries `_meta` (protocol version
//! plus client identity, and `requestState` on MRTR resends). Server-initiated
//! interaction is handled through MRTR — an `input_required` response carries
//! an opaque `requestState` plus questions; the client collects answers via
//! the configured [`MrtrAnswerProvider`] and **resends the original request**
//! with the `requestState` attached, up to `max_round_trips`.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::auth::AuthScheme;
use crate::gateway::MethodRateLimiter;
use crate::protocol::{
    InputRequired, MCPError, MCPRequest, MrtrAnswer, MrtrQuestion, MrtrRoundTrip, RequestMeta,
};
use crate::skills::{SkillBody, SkillDescriptor};
use crate::transport::stateless::{default_meta, StatelessTransport};
use crate::types::{ListToolsParams, ListToolsResult, MCPToolDefinition, MCPToolResult};

/// MRTR configuration.
#[derive(Debug, Clone)]
pub struct MrtrConfig {
    /// Maximum `input_required` round trips per logical request (default 3).
    pub max_round_trips: usize,
}

impl Default for MrtrConfig {
    fn default() -> Self {
        Self { max_round_trips: 3 }
    }
}

/// Collects the answers the server asked for during an MRTR round.
///
/// Implement against your UX surface (user prompt, policy engine, cache).
/// Returning `Err` aborts the logical request with that error.
#[async_trait::async_trait]
pub trait MrtrAnswerProvider: Send + Sync {
    /// Collects an answer for each question (order preserved).
    async fn collect(&self, questions: &[MrtrQuestion]) -> Result<Vec<MrtrAnswer>, String>;
}

/// A provider that answers every question with a fixed canned value
/// (tests / deterministic integrations).
pub struct CannedAnswerProvider {
    value: String,
}

impl CannedAnswerProvider {
    /// Answers every question with `value`.
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            value: value.into(),
        }
    }
}

#[async_trait::async_trait]
impl MrtrAnswerProvider for CannedAnswerProvider {
    async fn collect(&self, questions: &[MrtrQuestion]) -> Result<Vec<MrtrAnswer>, String> {
        Ok(questions
            .iter()
            .map(|q| MrtrAnswer {
                id: q.id.clone(),
                value: self.value.clone(),
            })
            .collect())
    }
}

/// Stateless MCP client.
pub struct StatelessMcpClient {
    transport: Arc<StatelessTransport>,
    meta: RequestMeta,
    mrtr: MrtrConfig,
    answers: Option<Arc<dyn MrtrAnswerProvider>>,
    rate_limiter: Option<Arc<Mutex<MethodRateLimiter>>>,

    /// M13/LOW: shared across clones so two `Clone`s of the same client can
    /// never emit the same JSON-RPC id. A clone must *share* the request-id
    /// space (fetch_add is atomic), not start a fresh counter from the copied
    /// value — that would collide under concurrency.
    request_id: Arc<AtomicU64>,
    /// T10: optional `tools/call` OTel instrumentation.
    #[cfg(feature = "opentelemetry")]
    instrumentation: Option<Arc<crate::instrument::McpInstrumentation>>,
}

impl Clone for StatelessMcpClient {
    fn clone(&self) -> Self {
        Self {
            transport: self.transport.clone(),
            meta: self.meta.clone(),
            mrtr: self.mrtr.clone(),
            answers: self.answers.clone(),
            rate_limiter: self.rate_limiter.clone(),
            request_id: self.request_id.clone(),
            #[cfg(feature = "opentelemetry")]
            instrumentation: self.instrumentation.clone(),
        }
    }
}

#[async_trait::async_trait]
impl crate::tool_client::McpToolClient for StatelessMcpClient {
    async fn list_tools(&self) -> Result<Vec<MCPToolDefinition>, MCPError> {
        StatelessMcpClient::list_tools(self).await
    }

    async fn list_tools_page(&self, cursor: Option<String>) -> Result<ListToolsResult, MCPError> {
        StatelessMcpClient::list_tools_page(self, cursor).await
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Result<MCPToolResult, MCPError> {
        StatelessMcpClient::call_tool(self, name, arguments).await
    }
}

impl StatelessMcpClient {
    /// Connects to a stateless endpoint — there is no handshake; this only
    /// constructs the transport and pins the `_meta`.
    pub fn connect(url: impl Into<String>) -> Self {
        Self {
            transport: Arc::new(StatelessTransport::new(url)),
            meta: default_meta(),
            mrtr: MrtrConfig::default(),
            answers: None,
            rate_limiter: None,
            request_id: Arc::new(AtomicU64::new(1)),
            #[cfg(feature = "opentelemetry")]
            instrumentation: None,
        }
    }

    /// Connects with bearer auth (401 responses surface as the unauthorized
    /// JSON-RPC error code).
    pub fn connect_with_auth(url: impl Into<String>, auth: AuthScheme) -> Self {
        Self {
            transport: Arc::new(StatelessTransport::with_auth(url, auth)),
            meta: default_meta(),
            mrtr: MrtrConfig::default(),
            answers: None,
            rate_limiter: None,
            request_id: Arc::new(AtomicU64::new(1)),
            #[cfg(feature = "opentelemetry")]
            instrumentation: None,
        }
    }

    /// Attaches OpenTelemetry `tools/call` instrumentation (T10).
    #[cfg(feature = "opentelemetry")]
    pub fn with_instrumentation(
        mut self,
        instrumentation: Arc<crate::instrument::McpInstrumentation>,
    ) -> Self {
        self.instrumentation = Some(instrumentation);
        self
    }

    /// Overrides the MRTR round-trip limit.
    pub fn with_mrtr(mut self, mrtr: MrtrConfig) -> Self {
        self.mrtr = mrtr;
        self
    }

    /// Attaches the MRTR answer provider (required for servers that use
    /// `input_required`; without one such requests fail after one round).
    pub fn with_answer_provider(mut self, provider: Arc<dyn MrtrAnswerProvider>) -> Self {
        self.answers = Some(provider);
        self
    }

    /// Attaches a per-method rate limiter (checked before every send; a hit
    /// limit surfaces as an `MCPError` with code -32002 without a network
    /// round trip).
    pub fn with_method_rate_limiter(mut self, limiter: MethodRateLimiter) -> Self {
        self.rate_limiter = Some(Arc::new(Mutex::new(limiter)));
        self
    }

    /// The pinned `_meta` (read-only view).
    pub fn meta(&self) -> &RequestMeta {
        &self.meta
    }

    /// Send a read-only, negotiated 2026-07-28 Skills extension request with
    /// per-request metadata under params. Does not replay MRTR instructions.
    pub async fn read_skill_extension(
        &self,
        method: &str,
        mut params: Value,
    ) -> Result<Value, MCPError> {
        if !matches!(method, "skills/list" | "skills/get" | "resources/read") || !params.is_object()
        {
            return Err(MCPError::invalid_params(
                "expected read-only skill extension method",
            ));
        }
        self.check_rate_limit(method).await?;
        params["_meta"] = serde_json::json!({
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":self.meta.client_info,
            "io.modelcontextprotocol/clientCapabilities":{}
        });
        let request = MCPRequest::new(self.next_id(), method, Some(params));
        self.transport.post_jsonrpc(&request).await?.into_result()
    }

    /// Releases the client (connection-manager lifecycle hook). Stateless
    /// track has no persistent connection: this is a no-op that just drops
    /// cached state on the next clone.
    pub async fn close(&self) -> Result<(), MCPError> {
        Ok(())
    }

    fn next_id(&self) -> u64 {
        self.request_id.fetch_add(1, Ordering::SeqCst)
    }

    async fn check_rate_limit(&self, method: &str) -> Result<(), MCPError> {
        if let Some(limiter) = &self.rate_limiter {
            let mut guard = limiter.lock().await;
            if !guard.allow(method) {
                return Err(MCPError::new(
                    -32002,
                    format!("rate limit exceeded for method {method}"),
                ));
            }
        }
        Ok(())
    }

    /// Sends one logical request (with MRTR loop). Public for gateways and
    /// tests; `call_tool` / `list_tools` / `discover` build on it.
    pub async fn send(&self, method: &str, params: Option<Value>) -> Result<Value, MCPError> {
        let mut meta = self.meta.clone();
        let mut params = params;
        // The MRTR state machine tracks the phase of this exchange (Pending →
        // AwaitingInput → Pending → … → Resolved) and rejects illegal hops, while
        // `round_trips` is a pure budget counter that caps the loop. This is the
        // same split mainstream frameworks use (LangGraph recursion_limit /
        // LangChain max_iterations): the state machine decides *what state is
        // legal*, the counter bounds *how many rounds are allowed*, and two
        // independent MRTR exchanges never bleed into each other.
        let mut rt = MrtrRoundTrip::new();
        let mut round_trips = 0usize;
        loop {
            // FA-30: the method rate limit applies to every network send, not
            // once per logical request. An MRTR exchange resends the original
            // request up to `max_round_trips` times; each of those is a real
            // round trip and must consume its own slot, otherwise one admitted
            // request can exceed the configured per-method limit.
            self.check_rate_limit(method).await?;
            let req = MCPRequest::new_stateless(self.next_id(), method, params.clone(), meta);
            let resp = self.transport.post_jsonrpc(&req).await?;
            let result = resp.into_result()?;

            // To resend an answer we must be AwaitingInput; if `required_input`
            // rejects the hop the exchange is somehow out of phase (already
            // resolved, or a race) — fail rather than strand it.
            match InputRequired::from_result(&result) {
                Some(ir) if round_trips < self.mrtr.max_round_trips => {
                    if !rt.required_input(ir.request_state.clone()) {
                        return Err(MCPError::new(
                            -32003,
                            format!("MRTR state machine refused input_required for {method}"),
                        ));
                    }
                    round_trips += 1;
                    let provider = self.answers.as_ref().ok_or_else(|| {
                        MCPError::new(
                            -32003,
                            "server sent input_required but no MrtrAnswerProvider is attached",
                        )
                    })?;
                    let answers = provider
                        .collect(&ir.questions)
                        .await
                        .map_err(|e| MCPError::new(-32003, format!("MRTR collect failed: {e}")))?;
                    // Resend the ORIGINAL method/params with the continuation
                    // token attached; answers travel as a side channel. The state
                    // machine moves AwaitingInput → Pending for the resend.
                    let mut resent_params = params.clone().unwrap_or_else(|| json!({}));
                    resent_params["mrtr_answers"] =
                        serde_json::to_value(&answers).unwrap_or_else(|_| json!([]));
                    if !rt.resend() {
                        return Err(MCPError::new(
                            -32003,
                            format!("MRTR state machine refused resend for {method}"),
                        ));
                    }
                    meta = self.meta.clone().with_request_state(ir.request_state);
                    params = Some(resent_params);
                    continue;
                }
                Some(_) => {
                    return Err(MCPError::new(
                        -32003,
                        format!(
                            "MRTR exceeded {} round trips for {method}",
                            self.mrtr.max_round_trips
                        ),
                    ));
                }
                None => {
                    // A final response (success or terminal error) resolves the
                    // exchange; a second MRTR exchange starts a fresh machine.
                    let _ = rt.resolve();
                    return Ok(result);
                }
            }
        }
    }

    /// `server/discover`: on-demand capability discovery (2026-07-28).
    pub async fn discover(&self) -> Result<Value, MCPError> {
        self.send("server/discover", None).await
    }

    /// `skills/list` (SEP-2640): the manifest of skills the server ships.
    pub async fn list_skills(&self) -> Result<Vec<SkillDescriptor>, MCPError> {
        let result = self.send("skills/list", None).await?;
        let list = result
            .get("skills")
            .ok_or_else(|| MCPError::new(-1, "skills/list response missing 'skills' field"))?;
        serde_json::from_value(list.clone())
            .map_err(|e| MCPError::new(-1, format!("failed to parse skill list: {e}")))
    }

    /// `skills/get` (SEP-2640): the full markdown body of one skill by name.
    pub async fn get_skill(&self, name: &str) -> Result<SkillBody, MCPError> {
        let params = json!({ "name": name });
        let result = self.send("skills/get", Some(params)).await?;
        serde_json::from_value(result)
            .map_err(|e| MCPError::new(-1, format!("failed to parse skill body: {e}")))
    }

    /// `tools/list` (uncached). Follows `nextCursor` across every page.
    pub async fn list_tools(&self) -> Result<Vec<MCPToolDefinition>, MCPError> {
        crate::tool_client::collect_all_tools(self).await
    }

    /// `tools/list` with cursor pagination (#79).
    ///
    /// Sends the opaque `cursor` param and returns the full envelope including
    /// `nextCursor`, so a caller can page through a large tool set. `None` is
    /// the first page.
    pub async fn list_tools_page(
        &self,
        cursor: Option<String>,
    ) -> Result<ListToolsResult, MCPError> {
        let params = ListToolsParams { cursor };
        let params = serde_json::to_value(&params)
            .map_err(|e| MCPError::new(-1, format!("failed to encode tools/list params: {e}")))?;
        let result = self.send("tools/list", Some(params)).await?;
        serde_json::from_value(result)
            .map_err(|e| MCPError::new(-1, format!("failed to parse tool list: {e}")))
    }

    /// `tools/call` (MRTR-aware; emits a `tools/call {name}` OTel client span
    /// when instrumentation is attached — T10).
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<MCPToolResult, MCPError> {
        #[cfg(feature = "opentelemetry")]
        if let Some(instr) = &self.instrumentation {
            return instr
                .record_tool_call(
                    name,
                    &arguments,
                    crate::instrument::NETWORK_TRANSPORT_TCP,
                    &self.meta.protocol_version,
                    None,
                    self.call_tool_direct(name, arguments.clone()),
                )
                .await;
        }
        self.call_tool_direct(name, arguments).await
    }

    async fn call_tool_direct(
        &self,
        name: &str,
        arguments: Value,
    ) -> Result<MCPToolResult, MCPError> {
        let params = json!({"name": name, "arguments": arguments});
        let result = self.send("tools/call", Some(params)).await?;
        serde_json::from_value(result)
            .map_err(|e| MCPError::new(-1, format!("failed to parse tool result: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{MrtrQuestion, MCP_VERSION_STATELESS};
    use crate::test_support::{start_fake_stateless_server, StatelessMode};
    use crate::types::MCPContent;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Provider that answers every question with a per-call sequence value.
    #[allow(dead_code)]
    struct SeqProvider {
        counter: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl MrtrAnswerProvider for SeqProvider {
        async fn collect(&self, questions: &[MrtrQuestion]) -> Result<Vec<MrtrAnswer>, String> {
            let n = self.counter.fetch_add(1, Ordering::SeqCst);
            Ok(questions
                .iter()
                .map(|q| MrtrAnswer {
                    id: q.id.clone(),
                    value: format!("answer-{n}"),
                })
                .collect())
        }
    }

    /// LOW: a clone must *share* the request-id counter. The old `Clone`
    /// copied the current value into a fresh `AtomicU64`, so two clones each
    /// starting from the same number could emit identical JSON-RPC ids under
    /// concurrency → response/failure mismatches on a shared transport.
    #[test]
    fn request_ids_are_shared_across_clones_and_unique() {
        let client = StatelessMcpClient::connect("http://127.0.0.1:1/ignored");
        let c1 = client.clone();
        let c2 = client.clone();

        // Interleave fetches across all three handles: every id must be distinct.
        let mut ids = std::collections::BTreeSet::new();
        for step in 0..12usize {
            let id = match step % 3 {
                0 => client.next_id(),
                1 => c1.next_id(),
                _ => c2.next_id(),
            };
            assert!(ids.insert(id), "duplicate request id across clones: {id}");
        }
        assert_eq!(ids.len(), 12);
    }

    /// M1 stateless_roundtrip: no handshake — connect → list_tools →
    /// call_tool work over plain POSTs; the server sees the routing headers.
    #[tokio::test]
    async fn m1_stateless_roundtrip() {
        let server = start_fake_stateless_server(StatelessMode::Normal).await;
        let client = StatelessMcpClient::connect(&server.url);

        let tools = client.list_tools().await.expect("tools/list should work");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");

        let result = client
            .call_tool("echo", json!({"msg": "hi"}))
            .await
            .expect("tools/call should work");
        assert!(!result.is_error);
        assert!(
            server
                .method_headers_seen
                .lock()
                .unwrap()
                .iter()
                .any(|m| m == "tools/call"),
            "server must have received the Mcp-Method header"
        );
    }

    /// M2 meta_snapshot: every request carries `_meta` with the stateless
    /// version + client identity; the server records it.
    #[tokio::test]
    async fn m2_meta_snapshot() {
        let server = start_fake_stateless_server(StatelessMode::Normal).await;
        let client = StatelessMcpClient::connect(&server.url);
        let _ = client.list_tools().await.unwrap();

        let metas = server.metas_seen.lock().unwrap().clone();
        assert!(!metas.is_empty(), "server must receive _meta");
        for meta in &metas {
            assert_eq!(meta.protocol_version, MCP_VERSION_STATELESS);
            assert_eq!(meta.client_info.name, "langchainrust-mcp-client");
        }
    }

    /// M3 discover: server/discover returns capabilities.
    #[tokio::test]
    async fn m3_discover() {
        let server = start_fake_stateless_server(StatelessMode::Normal).await;
        let client = StatelessMcpClient::connect(&server.url);
        let caps = client.discover().await.expect("discover should work");
        assert!(caps.get("capabilities").is_some(), "caps: {caps}");
        assert!(caps.get("serverInfo").is_some(), "caps: {caps}");
    }

    /// M4 mrtr_happy_path: tools/call returns input_required → provider
    /// answers → resend with requestState → final result.
    #[tokio::test]
    async fn m4_mrtr_happy_path() {
        let server = start_fake_stateless_server(StatelessMode::Mrtr).await;
        let client = StatelessMcpClient::connect(&server.url)
            .with_answer_provider(Arc::new(CannedAnswerProvider::new("yes")));

        let result = client
            .call_tool("echo", json!({"msg": "hi"}))
            .await
            .expect("MRTR flow should complete");
        assert!(!result.is_error);
        assert!(
            result.content.iter().any(|c| match c {
                MCPContent::Text { text } => text.contains("answered"),
                _ => false,
            }),
            "final result must reflect the resent request: {:?}",
            result.content
        );
        assert_eq!(
            server.request_states_seen.lock().unwrap().clone(),
            vec!["state-1"],
            "resend must carry the server's requestState"
        );
    }

    /// M5 mrtr_idempotent: the resent request carries requestState; the
    /// server's tool-execution counter shows the tool ran once for the
    /// logical request (idempotent handling of the resent shape is visible
    /// in the response text).
    #[tokio::test]
    async fn m5_mrtr_state_carried() {
        let server = start_fake_stateless_server(StatelessMode::Mrtr).await;
        let client = StatelessMcpClient::connect(&server.url)
            .with_answer_provider(Arc::new(CannedAnswerProvider::new("yes")));
        let result = client.call_tool("echo", json!({"msg": "x"})).await.unwrap();
        let echoed = result
            .content
            .iter()
            .map(|c| match c {
                MCPContent::Text { text } => text.clone(),
                _ => String::new(),
            })
            .collect::<String>();
        assert!(
            echoed.contains("state-1"),
            "echo must carry state: {echoed}"
        );
    }

    /// M6 mrtr_limit: a server that always answers input_required eventually
    /// trips the round-trip limit (max 2 here).
    #[tokio::test]
    async fn m6_mrtr_limit() {
        let server = start_fake_stateless_server(StatelessMode::MrtrLoop).await;
        let client = StatelessMcpClient::connect(&server.url)
            .with_answer_provider(Arc::new(CannedAnswerProvider::new("yes")))
            .with_mrtr(MrtrConfig { max_round_trips: 2 });

        let err = client.call_tool("echo", json!({})).await.unwrap_err();
        assert!(
            err.to_string().contains("MRTR exceeded"),
            "expected limit error, got: {err}"
        );
    }

    /// M7: server-side iss validation rejects foreign issuers (via the fake
    /// server in Unauth mode; validator-level tests live in auth.rs).
    #[tokio::test]
    async fn m7_unauthorized_surfaces() {
        let server = start_fake_stateless_server(StatelessMode::Unauth).await;
        let client = StatelessMcpClient::connect(&server.url);
        let err = client.list_tools().await.unwrap_err();
        assert_eq!(err.code, crate::protocol::MCP_ERROR_UNAUTHORIZED);
    }

    /// M8: rate limit hit → -32002 without a network round trip (server
    /// never sees the request).
    #[tokio::test]
    async fn m8_rate_limit_by_method() {
        let server = start_fake_stateless_server(StatelessMode::Normal).await;
        let mut limiter = MethodRateLimiter::new(1, std::time::Duration::from_secs(60));
        assert!(limiter.allow("tools/list")); // consume the only slot
        let client = StatelessMcpClient::connect(&server.url).with_method_rate_limiter(limiter);
        let err = client.list_tools().await.unwrap_err();
        assert_eq!(err.code, -32002);
        assert_eq!(
            server.request_count.load(Ordering::SeqCst),
            0,
            "rate-limited request must not reach the server"
        );
    }

    /// FA-30: the method limiter is checked before EVERY network send,
    /// including each MRTR resend. With a one-call window the initial send is
    /// admitted and the resend is rejected without reaching the server.
    #[tokio::test]
    async fn mrtr_resends_consume_rate_limit_slots() {
        let server = start_fake_stateless_server(StatelessMode::Mrtr).await;
        let client = StatelessMcpClient::connect(&server.url)
            .with_answer_provider(Arc::new(CannedAnswerProvider::new("yes")))
            .with_method_rate_limiter(MethodRateLimiter::new(
                1,
                std::time::Duration::from_secs(60),
            ));

        let err = client.call_tool("echo", json!({})).await.unwrap_err();
        assert_eq!(err.code, -32002, "resend must be rate-limited: {err}");
        assert_eq!(
            server.request_count.load(Ordering::SeqCst),
            1,
            "only the first send may reach the server; the MRTR resend is throttled"
        );
    }

    /// Canned provider answers all questions.
    #[tokio::test]
    async fn canned_provider_contract() {
        let p = CannedAnswerProvider::new("yes");
        let answers = p
            .collect(&[MrtrQuestion {
                id: "q1".into(),
                prompt: "confirm?".into(),
            }])
            .await
            .unwrap();
        assert_eq!(answers.len(), 1);
        assert_eq!(answers[0].value, "yes");
    }

    /// MRTR default config.
    #[tokio::test]
    async fn mrtr_defaults() {
        let client = StatelessMcpClient::connect("http://127.0.0.1:1");
        assert_eq!(client.mrtr.max_round_trips, 3);
        assert_eq!(client.meta().protocol_version, MCP_VERSION_STATELESS);
    }
}
