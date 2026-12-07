// lc-tools/src/browser/mod.rs
//! Browser tool over the Chrome DevTools Protocol (B6, v0.22.4).
//!
//! Unlike plain HTTP fetching ([`crate::URLFetchTool`]), a real browser renders
//! JavaScript, waits for SPA navigation and exposes the post-load DOM. This
//! module drives a **local** Chromium/Chrome debugger (also used by
//! Playwright-managed browsers) over CDP:
//!
//! 1. Start Chrome with `--remote-debugging-port=9222
//!    --remote-allow-origins=*` (the allow-origins flag is required by Chrome
//!    ≥111 for non-browser CDP clients), or launch a Playwright browser and
//!    point at its per-run `webSocketDebuggerUrl` HTTP endpoint.
//! 2. [`CdpBrowserTool::connect("http://127.0.0.1:9222")`](CdpBrowserTool::connect)
//!    opens a fresh tab (`PUT /json/new`) and connects to its CDP WebSocket.
//!
//! Only plain `ws://` is used (the debugger is local), so enabling the
//! `browser-cdp` feature pulls in `tokio-tungstenite` without any TLS stack.
//!
//! ```no_run
//! # async fn demo() -> Result<(), lc_tools::ToolError> {
//! use lc_tools::browser::CdpBrowserTool;
//! use lc_tools::BaseTool;
//! let tool = CdpBrowserTool::connect("http://127.0.0.1:9222").await?;
//! let page = tool
//!     .run(r#"{"operation":"extract_text","url":"https://example.com"}"#.to_string())
//!     .await?;
//! # let _ = page;
//! # Ok(()) }
//! ```

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

use crate::ssrf::url_points_to_private_ip;
use lc_core::tools::{BaseTool, Tool, ToolError};
use std::path::PathBuf;
use std::process::Stdio;
use tokio::process::{Child, Command as ProcessCommand};

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

mod proxy;
use proxy::ResolvingProxy;

/// Per-command CDP deadline.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(15);
/// Deadline for `Page.loadEventFired` after `Page.navigate`.
const LOAD_TIMEOUT: Duration = Duration::from_secs(20);
/// Caller-supplied extra settle time is capped to keep tool runs bounded.
const MAX_WAIT_MS: u64 = 10_000;
/// Extracted page text is truncated to this many characters.
const TEXT_LIMIT: usize = 20_000;
/// At most this many links are returned per page.
const LINK_LIMIT: usize = 200;

/// A CDP connection attached to one browser tab.
///
/// Cheaply cloneable via `Arc` via [`CdpBrowserTool::from_browser`]; all calls
/// are serialized through an internal mutex (CDP sessions multiplex by command
/// id, but serial use keeps event correlation trivially correct for tools).
pub struct CdpBrowser {
    ws: tokio::sync::Mutex<Ws>,
    next_id: AtomicU64,
    /// Reads as the SSRF default during per-hop interception (V0.27, #200).
    allow_private_urls: AtomicBool,
    /// Set when a response arrived from a private address while private access
    /// was disabled (FA-153). CDP cannot pin Chrome's resolver, so the peer
    /// address is verified on `Network.responseReceived`; once set, later
    /// operations fail instead of trusting or exposing that page.
    ssrf_violation: AtomicBool,
    /// FA-153 residual: the address set observed the first time a host was
    /// allowed. A later resolution that differs is a DNS-rebinding signal and
    /// is blocked before Chrome is told to continue.
    dns_pins: std::sync::Mutex<HashMap<String, Vec<IpAddr>>>,
    /// Set when the browser was launched through the local resolving proxy.
    /// Chrome then reports the loopback proxy as `remoteIPAddress` rather than
    /// the origin peer, so the post-hoc address check below must stand down:
    /// the proxy already validated and pinned the address before connecting.
    resolving_proxy: AtomicBool,
}

impl std::fmt::Debug for CdpBrowser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdpBrowser").finish_non_exhaustive()
    }
}

impl CdpBrowser {
    /// Connects to a Chrome debugger HTTP endpoint and opens a fresh tab.
    ///
    /// `debugger_url` is e.g. `http://127.0.0.1:9222` (no trailing slash
    /// required). Tries `PUT /json/new?about:blank`; when the build forbids tab
    /// creation it falls back to the first existing page target from
    /// `GET /json`.
    pub async fn connect(debugger_url: impl AsRef<str>) -> Result<Self, ToolError> {
        let base = debugger_url.as_ref().trim().trim_end_matches('/');
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(ToolError::InvalidInput(
                "debugger URL must start with http:// or https://".to_string(),
            ));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            // SSRF hardening: never follow redirects on the CDP control endpoints —
            // a redirect can bounce to an internal address and leak into the browser's
            // navigation. Same policy as lc-rag's guarded fetch path.
            .redirect(reqwest::redirect::Policy::none())
            // The debugger is always loopback. A system proxy would otherwise
            // intercept these requests and answer 502 instead of Chrome.
            .no_proxy()
            .build()
            .map_err(|e| ToolError::ExecutionFailed(format!("CDP HTTP client error: {e}")))?;

        // Chrome ≥136 requires PUT; older builds accepted POST. Try PUT, then
        // fall back to attaching to an existing page.
        let target = http
            .put(format!(
                "{base}/json/new?{}",
                urlencoding::encode("about:blank")
            ))
            .send()
            .await
            .ok();
        let mut diagnostics: Vec<String> = Vec::new();
        let mut ws_url = match target {
            Some(resp) if resp.status().is_success() => {
                let body = resp.text().await.unwrap_or_default();
                serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|value| page_websocket(&value))
            }
            Some(resp) => {
                diagnostics.push(format!("/json/new: HTTP {}", resp.status()));
                None
            }
            None => {
                diagnostics.push("/json/new: request failed".to_string());
                None
            }
        };
        if ws_url.is_none() {
            // Fallback: reuse an existing page target. Chrome exposes both
            // `/json/list` and `/json`; some hardened builds answer only one.
            for path in ["/json/list", "/json"] {
                let Ok(resp) = http.get(format!("{base}{path}")).send().await else {
                    diagnostics.push(format!("{path}: request failed"));
                    continue;
                };
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    diagnostics.push(format!("{path}: HTTP {status}"));
                    continue;
                }
                match serde_json::from_str::<serde_json::Value>(&body) {
                    Ok(targets) => {
                        diagnostics.push(format!(
                            "{path}: HTTP {status}, {} bytes, {} target(s)",
                            body.len(),
                            targets.as_array().map(Vec::len).unwrap_or(0)
                        ));
                        ws_url = page_websocket(&targets);
                    }
                    Err(error) => diagnostics.push(format!(
                        "{path}: HTTP {status}, non-JSON body ({} bytes): {error}; body={:?}",
                        body.len(),
                        body.chars().take(120).collect::<String>()
                    )),
                }
                if ws_url.is_some() {
                    break;
                }
            }
        }
        if ws_url.is_none() {
            // Last resort: create a tab with the raw (unencoded) target once the
            // browser has had a moment to finish starting.
            tokio::time::sleep(Duration::from_millis(300)).await;
            if let Ok(resp) = http
                .put(format!("{base}/json/new?about:blank"))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let body = resp.text().await.unwrap_or_default();
                    ws_url = serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|value| page_websocket(&value));
                }
            }
        }
        let ws_url = ws_url.ok_or_else(|| {
            ToolError::ExecutionFailed(format!(
                "CDP endpoint exposes no usable page target: {}",
                diagnostics.join("; ")
            ))
        })?;

        let (ws, _) = connect_async(ws_url).await.map_err(|e| {
            ToolError::ExecutionFailed(format!("CDP websocket connect failed: {e}"))
        })?;
        let browser = Self {
            ws: tokio::sync::Mutex::new(ws),
            next_id: AtomicU64::new(0),
            allow_private_urls: AtomicBool::new(false),
            ssrf_violation: AtomicBool::new(false),
            dns_pins: std::sync::Mutex::new(HashMap::new()),
            resolving_proxy: AtomicBool::new(false),
        };
        browser.enable_domains().await?;
        Ok(browser)
    }

    /// Opt in/out of navigating to private/loopback addresses (V0.27, #200).
    pub fn set_allow_private_urls(&self, allow: bool) {
        self.allow_private_urls.store(allow, Ordering::Relaxed);
    }

    /// Whether this browser currently permits private addresses.
    pub fn allow_private(&self) -> bool {
        self.allow_private_urls.load(Ordering::Relaxed)
    }

    /// Declares that this browser's traffic passes through the launcher's local
    /// resolving proxy (FA-153), which validates and pins every target address
    /// before connecting.
    ///
    /// This is needed because Chrome reports the proxy's loopback address as
    /// the response peer; without this flag the post-hoc private-address check
    /// would reject every proxied response. [`ChromeSession::connect`] sets it
    /// automatically. A browser attached to an externally-started Chrome must
    /// leave it off and keeps the best-effort post-hoc check.
    pub fn set_resolving_proxy(&self, enabled: bool) {
        self.resolving_proxy.store(enabled, Ordering::Relaxed);
    }

    /// records the peer address of a `Network.responseReceived` event and flags
    /// a private connection when the private-address opt-in is off (FA-153).
    ///
    /// This fallback is used when attaching to an externally-managed Chrome:
    /// the peer address is known only after Chrome connected and received the
    /// response. What it guarantees is that page content from an internal
    /// connection is not returned, and all later operations fail. A browser
    /// launched by [`ChromeLauncher`] instead routes through the local
    /// resolving proxy, which pins the address before connecting; that browser
    /// sets [`CdpBrowser::set_resolving_proxy`] so this check is skipped (Chrome
    /// reports the loopback proxy, not the origin peer).
    fn note_response_address(&self, value: &serde_json::Value) {
        if self.resolving_proxy.load(Ordering::Relaxed) {
            return;
        }
        let Some(ip) = value
            .pointer("/params/response/remoteIPAddress")
            .and_then(|v| v.as_str())
            .and_then(|addr| addr.parse::<IpAddr>().ok())
        else {
            return;
        };
        if !self.allow_private_urls.load(Ordering::Relaxed) && lc_core::ssrf::is_private_ip(&ip) {
            self.ssrf_violation.store(true, Ordering::Relaxed);
        }
    }

    /// Fails once a private peer was observed, so no page content from that
    /// connection is returned to the caller.
    fn ensure_no_ssrf_violation(&self) -> Result<(), ToolError> {
        if self.ssrf_violation.load(Ordering::Relaxed) {
            return Err(ToolError::ExecutionFailed(
                "SSRF protection: the browser completed a connection to a private/internal \
                 address (possible DNS rebinding); refusing to continue"
                    .to_string(),
            ));
        }
        Ok(())
    }

    async fn enable_domains(&self) -> Result<(), ToolError> {
        self.command("Page.enable", serde_json::json!({})).await?;
        self.command("Runtime.enable", serde_json::json!({}))
            .await?;
        // FA-153: response events carry the peer address Chrome actually used.
        // Enabling `Network` lets the browser verify it against the SSRF policy
        // after the fact (CDP offers no pre-connect resolver pinning).
        self.command("Network.enable", serde_json::json!({}))
            .await?;
        // FA-150: keep request interception armed for the whole lifetime of the
        // tab, not only during `goto`. Every CDP command services paused hops
        // while it waits for its response (see `command`), so background
        // requests and later interactions are checked too. A request issued
        // while no command is running simply stays paused in Chrome until the
        // next command drains it — it is never sent unchecked.
        self.command(
            "Fetch.enable",
            serde_json::json!({"patterns": [{"urlPattern": "*"}]}),
        )
        .await?;
        Ok(())
    }

    /// Sends a command and waits for its matching response. `Fetch.requestPaused`
    /// events seen meanwhile are resolved (FA-150); other events are discarded.
    async fn command(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let fut = async {
            let mut ws = self.ws.lock().await;
            let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
            let envelope = serde_json::json!({"id": id, "method": method, "params": params});
            ws.send(Message::Text(envelope.to_string().into()))
                .await
                .map_err(|e| ToolError::ExecutionFailed(format!("CDP send failed: {e}")))?;
            loop {
                let msg = ws
                    .next()
                    .await
                    .ok_or_else(|| ToolError::ExecutionFailed("CDP websocket closed".to_string()))?
                    .map_err(|e| ToolError::ExecutionFailed(format!("CDP read failed: {e}")))?;
                let Message::Text(text) = msg else { continue };
                let value: serde_json::Value =
                    serde_json::from_str(text.as_str()).map_err(|e| {
                        ToolError::ExecutionFailed(format!("CDP frame parse failed: {e}"))
                    })?;
                if value.get("id").and_then(|v| v.as_u64()) != Some(id) {
                    // FA-150: interception stays armed for the tab lifetime, so
                    // a request paused by a later interaction or a background
                    // script must be decided here too. It is blocked/continued
                    // before the command's own response is awaited.
                    match value.get("method").and_then(|v| v.as_str()) {
                        Some("Fetch.requestPaused") => {
                            let _ = self.resolve_hop(&mut ws, &value).await;
                        }
                        // FA-153: verify the peer address Chrome actually used.
                        Some("Network.responseReceived") => {
                            self.note_response_address(&value);
                        }
                        _ => {}
                    }
                    continue; // event for an earlier command
                }
                if let Some(error) = value.get("error") {
                    return Err(ToolError::ExecutionFailed(format!(
                        "CDP {method} error: {}",
                        error
                    )));
                }
                // `Browser.close` is cleanup: it may run even after a violation
                // so the compromised tab is not left open.
                if method != "Browser.close" {
                    self.ensure_no_ssrf_violation()?;
                }
                return Ok(value
                    .get("result")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null));
            }
        };
        tokio::time::timeout(COMMAND_TIMEOUT, fut)
            .await
            .map_err(|_| ToolError::ExecutionFailed(format!("CDP {method} timed out")))?
    }

    /// Navigates and waits for the load event (bounded by [`LOAD_TIMEOUT`]),
    /// then optionally settles for `wait_ms` more.
    ///
    /// Per-hop SSRF interception is armed for the whole tab lifetime (FA-150):
    /// the `Fetch` domain is enabled once at connect and stays on. Every request
    /// Chrome pauses is validated here, in [`Self::command`] (later interactions
    /// and background requests), or in the settle drain below — private hops
    /// are failed, public ones continued. A top-level check that passed can
    /// therefore not be followed by a redirect, DNS-rebound, or subresource
    /// request to an internal host while the page remains active.
    ///
    /// With `wait_ms`, the post-load window is drained actively so a
    /// `setTimeout`-scheduled navigation that lands after `load` is caught
    /// promptly instead of waiting for the next command.
    async fn goto(&self, url: &str, wait_ms: Option<u64>) -> Result<(), ToolError> {
        self.ensure_no_ssrf_violation()?;
        let fut = async {
            let mut ws = self.ws.lock().await;
            let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
            let envelope = serde_json::json!({
                "id": id,
                "method": "Page.navigate",
                "params": {"url": url},
            });
            ws.send(Message::Text(envelope.to_string().into()))
                .await
                .map_err(|e| ToolError::ExecutionFailed(format!("CDP send failed: {e}")))?;

            let mut got_response = false;
            loop {
                let msg = ws
                    .next()
                    .await
                    .ok_or_else(|| ToolError::ExecutionFailed("CDP websocket closed".to_string()))?
                    .map_err(|e| ToolError::ExecutionFailed(format!("CDP read failed: {e}")))?;
                let Message::Text(text) = msg else { continue };
                let value: serde_json::Value =
                    serde_json::from_str(text.as_str()).map_err(|e| {
                        ToolError::ExecutionFailed(format!("CDP frame parse failed: {e}"))
                    })?;
                if let Some(method) = value.get("method").and_then(|v| v.as_str()) {
                    // V0.27 (#200): a request hop was paused *before* it goes
                    // out — validate its URL now and continue or fail it on the
                    // same connection.
                    if method == "Fetch.requestPaused" {
                        self.resolve_hop(&mut ws, &value).await?;
                        continue;
                    }
                    // FA-153: check the peer address Chrome connected to.
                    if method == "Network.responseReceived" {
                        self.note_response_address(&value);
                        self.ensure_no_ssrf_violation()?;
                        continue;
                    }
                    if method == "Page.loadEventFired" && got_response {
                        return Ok(());
                    }
                }
                if value.get("id").and_then(|v| v.as_u64()) == Some(id) {
                    if let Some(error) = value.get("error") {
                        return Err(ToolError::ExecutionFailed(format!(
                            "CDP Page.navigate error: {error}"
                        )));
                    }
                    // A loader-error result (DNS fail, bad scheme) reports errorText.
                    if let Some(error_text) =
                        value.pointer("/result/errorText").and_then(|v| v.as_str())
                    {
                        return Err(ToolError::ExecutionFailed(format!(
                            "navigation failed: {error_text}"
                        )));
                    }
                    got_response = true;
                }
            }
        };
        let result = match tokio::time::timeout(LOAD_TIMEOUT, fut).await {
            Ok(result) => result,
            Err(_) => {
                // Some pages keep long-polling open and never fire "load": accept
                // a committed navigation once the deadline passes.
                Ok(())
            }
        };
        // R-7: actively validate every hop fired inside the caller's settle
        // window (a `setTimeout`-scheduled navigation that lands post-load used
        // to fall outside the SSRF net). Interception is not disarmed here
        // (FA-150): it stays armed for the tab lifetime and later commands keep
        // answering pauses.
        if let Some(ms) = wait_ms {
            let settle_ms = ms.min(MAX_WAIT_MS);
            let _ = tokio::time::timeout(Duration::from_millis(settle_ms + 1_000), async {
                let mut ws = self.ws.lock().await;
                let deadline = Instant::now() + Duration::from_millis(settle_ms);
                while Instant::now() < deadline {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let step = tokio::time::timeout(remaining, ws.next())
                        .await
                        // The settle window elapsed with no further traffic.
                        .unwrap_or(None);
                    let Some(Ok(msg)) = step else {
                        // Stream ended / read error — traversal is over.
                        break;
                    };
                    let Message::Text(text) = msg else { continue };
                    let Ok(value) = serde_json::from_str::<serde_json::Value>(text.as_str()) else {
                        continue;
                    };
                    match value.get("method").and_then(|v| v.as_str()) {
                        Some("Fetch.requestPaused") => {
                            // Ignore a failed hop reply here: the only realistic failure is the
                            // websocket send itself (i.e. the connection is already gone), and the
                            // settle window is hard-bounded above regardless.
                            let _ = self.resolve_hop(&mut ws, &value).await;
                        }
                        Some("Network.responseReceived") => self.note_response_address(&value),
                        _ => {}
                    }
                }
            })
            .await;
        }
        self.ensure_no_ssrf_violation()?;
        result?;
        Ok(())
    }

    /// Validate one `Fetch.requestPaused` hop against the SSRF policy and continue or fail it
    /// in place (V0.27 #200). Shared by the navigation loop, per-command event
    /// handling, and the post-load settle drain so all use the same decision
    /// rule.
    ///
    /// DNS-rebinding hardening (FA-153): each hop's hostname is re-resolved and
    /// checked here, immediately before Chrome is told to continue it. For a
    /// browser launched by [`ChromeLauncher`], Chrome is also forced through
    /// the local resolving proxy, which validates and pins the address before
    /// connecting — that closes the check-then-connect window. When attaching
    /// to an externally-managed Chrome there is no proxy: this check shrinks
    /// but cannot close that window, so the browser additionally verifies the
    /// peer address Chrome actually used on `Network.responseReceived` (a
    /// private address sets [`CdpBrowser::ssrf_violation`] and aborts the
    /// operation).
    async fn resolve_hop(&self, ws: &mut Ws, value: &serde_json::Value) -> Result<(), ToolError> {
        let request_id = value
            .pointer("/params/requestId")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let request_url = value
            .pointer("/params/request/url")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let allow_private = self.allow_private_urls.load(Ordering::Relaxed);
        // A browser behind the resolving proxy is pinned there, before it
        // connects. Still block a host that resolves private right now (so the
        // caller gets an explicit error), but do not maintain a second pin set
        // here: the proxy's set is authoritative, and a CDN rotation it still
        // serves must not be rejected by a duplicate lookup.
        let block = if self.resolving_proxy.load(Ordering::Relaxed) {
            block_request_hop_unpinned(request_url, allow_private).await?
        } else {
            block_request_hop(request_url, allow_private, &self.dns_pins).await?
        };
        let (hop_method, hop_params) = if block {
            // Deny the request before any packet reaches the net.
            (
                "Fetch.failRequest",
                serde_json::json!({
                    "requestId": request_id,
                    "errorReason": "BlockedByClient",
                }),
            )
        } else {
            (
                "Fetch.continueRequest",
                serde_json::json!({ "requestId": request_id }),
            )
        };
        let hop_id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        ws.send(Message::Text(
            serde_json::json!({
                "id": hop_id,
                "method": hop_method,
                "params": hop_params,
            })
            .to_string()
            .into(),
        ))
        .await
        .map_err(|e| ToolError::ExecutionFailed(format!("CDP send failed: {e}")))?;
        Ok(())
    }

    /// Runs a JS expression, requiring a JSON-serializable by-value result.
    async fn evaluate(&self, expression: &str) -> Result<serde_json::Value, ToolError> {
        self.ensure_no_ssrf_violation()?;
        let result = self
            .command(
                "Runtime.evaluate",
                serde_json::json!({
                    "expression": expression,
                    "returnByValue": true,
                }),
            )
            .await?;
        if let Some(details) = result.get("exceptionDetails") {
            return Err(ToolError::ExecutionFailed(format!(
                "page script failed: {}",
                details
                    .pointer("/exception/description")
                    .or_else(|| details.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("<unknown exception>")
            )));
        }
        Ok(result
            .pointer("/result/value")
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    }

    async fn current_title(&self) -> Result<String, ToolError> {
        Ok(self
            .evaluate("document.title")
            .await?
            .as_str()
            .unwrap_or_default()
            .to_string())
    }

    /// Loads `url`, returning the final page title.
    pub async fn navigate(
        &self,
        url: &str,
        wait_ms: Option<u64>,
    ) -> Result<NavigationInfo, ToolError> {
        self.goto(url, wait_ms).await?;
        Ok(NavigationInfo {
            url: url.to_string(),
            title: self.current_title().await?,
        })
    }

    /// Loads `url` and extracts visible text (`document.body.innerText`).
    pub async fn extract_text(&self, url: &str, wait_ms: Option<u64>) -> Result<String, ToolError> {
        self.goto(url, wait_ms).await?;
        let text = self
            .evaluate("(document.body && document.body.innerText || '')")
            .await?;
        let text = text.as_str().unwrap_or_default();
        if text.chars().count() > TEXT_LIMIT {
            Ok(format!(
                "{}\n... [内容已截断]",
                text.chars().take(TEXT_LIMIT).collect::<String>()
            ))
        } else {
            Ok(text.to_string())
        }
    }

    /// Loads `url` and extracts anchor links (text + absolute href).
    pub async fn extract_links(
        &self,
        url: &str,
        wait_ms: Option<u64>,
    ) -> Result<Vec<PageLink>, ToolError> {
        self.goto(url, wait_ms).await?;
        let expression = format!(
            "JSON.stringify(Array.from(document.querySelectorAll('a[href]'))\
             .slice(0,{LINK_LIMIT})\
             .map(a => ({{text: (a.innerText || a.textContent || '').trim().slice(0,200), \
             href: a.href}})))"
        );
        let value = self.evaluate(&expression).await?;
        parse_jsonish(value).map_err(|e| {
            ToolError::ExecutionFailed(format!("failed to parse page links JSON: {e}"))
        })
    }

    /// Loads `url` and returns title / meta description / final URL.
    pub async fn metadata(
        &self,
        url: &str,
        wait_ms: Option<u64>,
    ) -> Result<PageMetadata, ToolError> {
        self.goto(url, wait_ms).await?;
        // Unquoted attribute value is a valid CSS ident selector, which keeps
        // the Rust/JS quoting trivial.
        let expression = r#"JSON.stringify({title: document.title, description: (document.querySelector('meta[name=description]') || {}).content || '', url: location.href})"#;
        let value = self.evaluate(expression).await?;
        parse_jsonish(value).map_err(|e| {
            ToolError::ExecutionFailed(format!("failed to parse page metadata JSON: {e}"))
        })
    }

    /// The URL the page actually landed on (after HTTP / client-side redirects
    /// and load-time meta-refresh), read via `location.href`.
    async fn current_url(&self) -> Result<String, ToolError> {
        let value = self.evaluate("location.href").await?;
        Ok(value.as_str().map(str::to_string).unwrap_or_default())
    }

    /// Clicks the first element matching `selector` (scrolls it into view).
    pub async fn click(&self, selector: &str) -> Result<(), ToolError> {
        let selector = serde_json::to_string(selector)
            .map_err(|e| ToolError::InvalidInput(format!("invalid selector: {e}")))?;
        let expression = format!(
            "(() => {{ const el = document.querySelector({selector});              if (!el) return 'not-found';              el.scrollIntoView({{block:'center',inline:'center'}});              el.click(); return 'ok'; }})()"
        );
        match self.evaluate(&expression).await?.as_str() {
            Some("ok") => Ok(()),
            Some("not-found") => Err(ToolError::ExecutionFailed(format!(
                "click: no element matches {selector}"
            ))),
            other => Err(ToolError::ExecutionFailed(format!(
                "click: unexpected page result {other:?}"
            ))),
        }
    }

    /// Focuses the element, sets its value, and fires `input` / `change`.
    pub async fn type_into(&self, selector: &str, text: &str) -> Result<(), ToolError> {
        let selector = serde_json::to_string(selector)
            .map_err(|e| ToolError::InvalidInput(format!("invalid selector: {e}")))?;
        let text = serde_json::to_string(text)
            .map_err(|e| ToolError::InvalidInput(format!("invalid text: {e}")))?;
        let expression = format!(
            "(() => {{ const el = document.querySelector({selector});              if (!el) return 'not-found';              el.focus();              if (el.isContentEditable) {{ el.textContent = {text}; }} else {{                const proto = el instanceof HTMLTextAreaElement                  ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;                const setter = Object.getOwnPropertyDescriptor(proto, 'value');                if (setter && setter.set) {{ setter.set.call(el, {text}); }} else {{ el.value = {text}; }}              }}              el.dispatchEvent(new Event('input', {{bubbles:true}}));              el.dispatchEvent(new Event('change', {{bubbles:true}}));              return 'ok'; }})()"
        );
        match self.evaluate(&expression).await?.as_str() {
            Some("ok") => Ok(()),
            Some("not-found") => Err(ToolError::ExecutionFailed(format!(
                "type: no element matches {selector}"
            ))),
            other => Err(ToolError::ExecutionFailed(format!(
                "type: unexpected page result {other:?}"
            ))),
        }
    }

    /// Presses one key through `Input.dispatchKeyEvent` (keyDown + keyUp).
    pub async fn press_key(&self, key: &str) -> Result<(), ToolError> {
        let (code, virtual_key, text) = key_descriptor(key);
        for event in ["keyDown", "keyUp"] {
            let mut params = serde_json::json!({
                "type": event,
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": virtual_key,
            });
            if event == "keyDown" && !text.is_empty() {
                params["text"] = serde_json::json!(text);
            }
            self.command("Input.dispatchKeyEvent", params).await?;
        }
        Ok(())
    }

    /// Captures a screenshot and returns its base64 payload.
    pub async fn screenshot(&self, format: &str, full_page: bool) -> Result<String, ToolError> {
        let format = if format.eq_ignore_ascii_case("jpeg") || format.eq_ignore_ascii_case("jpg") {
            "jpeg"
        } else {
            "png"
        };
        let result = self
            .command(
                "Page.captureScreenshot",
                serde_json::json!({
                    "format": format,
                    "captureBeyondViewport": full_page,
                }),
            )
            .await?;
        result
            .get("data")
            .and_then(|value| value.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                ToolError::ExecutionFailed("screenshot: CDP returned no data".to_string())
            })
    }

    /// Polls until the selector exists and/or the body contains `text`.
    ///
    /// Both conditions must hold when both are supplied. Returns `false` when
    /// the timeout elapses without them becoming true.
    pub async fn wait_for(
        &self,
        selector: Option<&str>,
        text: Option<&str>,
        timeout: Duration,
    ) -> Result<bool, ToolError> {
        if selector.is_none() && text.is_none() {
            return Err(ToolError::InvalidInput(
                "wait_for requires a selector or text".to_string(),
            ));
        }
        let deadline = Instant::now() + timeout;
        loop {
            let mut ready = true;
            if let Some(selector) = selector {
                let selector = serde_json::to_string(selector)
                    .map_err(|e| ToolError::InvalidInput(format!("invalid selector: {e}")))?;
                let expression = format!("!!document.querySelector({selector})");
                ready &= self.evaluate(&expression).await?.as_bool().unwrap_or(false);
            }
            if let Some(text) = text {
                let text = serde_json::to_string(text)
                    .map_err(|e| ToolError::InvalidInput(format!("invalid text: {e}")))?;
                let expression =
                    format!("(document.body ? document.body.innerText.includes({text}) : false)");
                ready &= self.evaluate(&expression).await?.as_bool().unwrap_or(false);
            }
            if ready {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Closes the browser via `Browser.close` (locally launched Chrome exits).
    pub async fn close(&self) -> Result<(), ToolError> {
        self.command("Browser.close", serde_json::json!({})).await?;
        Ok(())
    }
}

/// Maps a key name to (DOM code, Windows virtual key, printable text).
fn key_descriptor(key: &str) -> (String, i64, String) {
    match key {
        "Enter" => ("Enter".to_string(), 13, String::new()),
        "Tab" => ("Tab".to_string(), 9, String::new()),
        "Escape" | "Esc" => ("Escape".to_string(), 27, String::new()),
        "Backspace" => ("Backspace".to_string(), 8, String::new()),
        "Delete" => ("Delete".to_string(), 46, String::new()),
        "ArrowUp" => ("ArrowUp".to_string(), 38, String::new()),
        "ArrowDown" => ("ArrowDown".to_string(), 40, String::new()),
        "ArrowLeft" => ("ArrowLeft".to_string(), 37, String::new()),
        "ArrowRight" => ("ArrowRight".to_string(), 39, String::new()),
        " " | "Space" => ("Space".to_string(), 32, " ".to_string()),
        single if single.chars().count() == 1 => (single.to_string(), 0, single.to_string()),
        other => (other.to_string(), 0, String::new()),
    }
}

/// Launches a local Chrome/Chromium with the debugging port enabled.
///
/// ```no_run
/// # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
/// use lc_tools::browser::{ChromeLauncher, CdpBrowserTool};
///
/// let session = ChromeLauncher::find()
///     .ok_or("install Chrome or set CHROME_PATH")?
///     .with_headless(true)
///     .launch()
///     .await?;
/// // `session.connect()` marks the browser as proxied; a raw
/// // `CdpBrowserTool::connect` would see the proxy's loopback peer.
/// let browser = std::sync::Arc::new(session.connect().await?);
/// let mut tool = CdpBrowserTool::from_browser(browser);
/// # let _ = &mut tool;
/// session.close().await?;
/// # Ok(())
/// # }
/// ```
pub struct ChromeLauncher {
    executable: PathBuf,
    port: Option<u16>,
    headless: bool,
    user_data_dir: Option<PathBuf>,
    /// Policy enforced by the resolving proxy the launched browser is forced
    /// through. Defaults to denying private addresses, matching
    /// [`CdpBrowser`]. A tool that opts in with
    /// [`CdpBrowserTool::with_allow_private_urls`] must launch with this set
    /// too, or the proxy rejects the private target first.
    allow_private_urls: bool,
}

impl ChromeLauncher {
    /// Finds a Chrome/Chromium binary (or `CHROME_PATH`).
    pub fn find() -> Option<Self> {
        Self::find_chrome().map(Self::new)
    }

    /// Returns a Chrome/Chromium executable path from `CHROME_PATH` or common
    /// installation locations.
    pub fn find_chrome() -> Option<PathBuf> {
        if let Ok(path) = std::env::var("CHROME_PATH") {
            let path = PathBuf::from(path);
            if path.is_file() {
                return Some(path);
            }
        }
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &[
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            ]
        } else if cfg!(target_os = "macos") {
            &[
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/Applications/Chromium.app/Contents/MacOS/Chromium",
            ]
        } else {
            &[
                "/usr/bin/google-chrome",
                "/usr/bin/chromium",
                "/usr/bin/chromium-browser",
                "/snap/bin/chromium",
            ]
        };
        let mut paths: Vec<PathBuf> = candidates.iter().map(PathBuf::from).collect();
        if cfg!(target_os = "windows") {
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                paths.push(PathBuf::from(local).join(r"Google\Chrome\Application\chrome.exe"));
            }
        }
        paths.into_iter().find(|path| path.is_file())
    }

    /// Uses an explicit executable.
    pub fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
            port: None,
            headless: true,
            user_data_dir: None,
            allow_private_urls: false,
        }
    }

    /// Uses a fixed debugging port (default: a free local port).
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = Some(port);
        self
    }

    /// Headless mode (default `true`).
    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    /// Uses a fixed user-data directory (default: a fresh temp directory).
    pub fn with_user_data_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.user_data_dir = Some(dir.into());
        self
    }

    /// Allows the launched browser to reach private/loopback targets through
    /// the resolving proxy (default `false`).
    ///
    /// Set this to match [`CdpBrowserTool::with_allow_private_urls`]; otherwise
    /// the proxy rejects the private address before Chrome can navigate.
    pub fn with_allow_private_urls(mut self, allow: bool) -> Self {
        self.allow_private_urls = allow;
        self
    }

    /// Spawns the browser and waits until the debugger endpoint answers.
    pub async fn launch(self) -> Result<ChromeSession, ToolError> {
        if !self.executable.is_file() {
            return Err(ToolError::ExecutionFailed(format!(
                "browser executable not found: {}",
                self.executable.display()
            )));
        }
        let port = self.port.unwrap_or_else(free_port);
        let user_data_dir = self.user_data_dir.unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "lc-chrome-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            ))
        });
        std::fs::create_dir_all(&user_data_dir).map_err(|e| {
            ToolError::ExecutionFailed(format!("cannot create Chrome profile dir: {e}"))
        })?;

        // FA-153: force Chrome through a loopback proxy that resolves, checks
        // and pins every target before connecting. `<-loopback>` keeps loopback
        // targets inside the same policy instead of Chrome bypassing the proxy,
        // and QUIC/WebRTC are disabled so UDP cannot escape it.
        let proxy = ResolvingProxy::start(self.allow_private_urls).await?;

        let mut command = ProcessCommand::new(&self.executable);
        command
            .arg(format!("--remote-debugging-port={port}"))
            .arg(format!("--user-data-dir={}", user_data_dir.display()))
            .arg(format!("--proxy-server=http://127.0.0.1:{}", proxy.port()))
            .arg("--proxy-bypass-list=<-loopback>")
            .arg("--disable-quic")
            .arg("--dns-prefetch-disable")
            .arg("--force-webrtc-ip-handling-policy=disable_non_proxied_udp")
            .arg("--no-first-run")
            .arg("--no-default-browser-check")
            .arg("--remote-allow-origins=*")
            .arg("--disable-background-networking");
        if self.headless {
            command.arg("--headless=new");
        }
        command
            .arg("about:blank")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = command
            .spawn()
            .map_err(|e| ToolError::ExecutionFailed(format!("failed to launch browser: {e}")))?;

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(1))
            .redirect(reqwest::redirect::Policy::none())
            // Loopback probe: bypass any system proxy (a proxy answers 502).
            .no_proxy()
            .build()
            .map_err(|e| ToolError::ExecutionFailed(format!("browser probe client: {e}")))?;
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(response) = client
                .get(format!("http://127.0.0.1:{port}/json/version"))
                .send()
                .await
            {
                if response.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                let _ = child.start_kill();
                let _ = child.wait().await;
                let _ = std::fs::remove_dir_all(&user_data_dir);
                return Err(ToolError::ExecutionFailed(format!(
                    "browser did not expose the debugger on port {port} within 10s"
                )));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        Ok(ChromeSession {
            child,
            debugger_url: format!("http://127.0.0.1:{port}"),
            user_data_dir,
            allow_private_urls: self.allow_private_urls,
            _proxy: proxy,
        })
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(9222)
}

/// A launched browser process.
pub struct ChromeSession {
    child: Child,
    debugger_url: String,
    user_data_dir: PathBuf,
    allow_private_urls: bool,
    /// Keeps the resolving proxy alive exactly as long as the browser session.
    _proxy: ResolvingProxy,
}

impl ChromeSession {
    /// Debugger HTTP endpoint (e.g. `http://127.0.0.1:9222`).
    pub fn debugger_url(&self) -> &str {
        &self.debugger_url
    }

    /// Connects a [`CdpBrowser`] to this session.
    ///
    /// The browser is marked as proxied and inherits the launcher's
    /// private-address policy, so its CDP checks agree with the proxy.
    pub async fn connect(&self) -> Result<CdpBrowser, ToolError> {
        let browser = CdpBrowser::connect(&self.debugger_url).await?;
        browser.set_resolving_proxy(true);
        browser.set_allow_private_urls(self.allow_private_urls);
        Ok(browser)
    }

    /// Kills the process and removes the temporary profile directory.
    pub async fn close(mut self) -> Result<(), ToolError> {
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
        let _ = std::fs::remove_dir_all(&self.user_data_dir);
        Ok(())
    }
}

/// Picks a page target's websocket URL from a `/json` list or a single
/// `/json/new` object.
fn page_websocket(value: &serde_json::Value) -> Option<String> {
    let target = match value {
        serde_json::Value::Array(targets) => targets.iter().find(|target| {
            target.get("type").and_then(|v| v.as_str()) == Some("page")
                && target
                    .get("webSocketDebuggerUrl")
                    .and_then(|v| v.as_str())
                    .is_some()
        })?,
        single if single.get("webSocketDebuggerUrl").is_some() => single,
        _ => return None,
    };
    target
        .get("webSocketDebuggerUrl")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

/// Deserializes a by-value CDP result. Pages return these as JSON strings
/// (`JSON.stringify(...)`); accept both the stringified form and a direct value
/// so non-browser fakes/CDP shims work too.
fn parse_jsonish<T: serde::de::DeserializeOwned>(
    value: serde_json::Value,
) -> Result<T, serde_json::Error> {
    match value {
        serde_json::Value::String(s) => serde_json::from_str(&s),
        other => serde_json::from_value(other),
    }
}

/// Result of the `navigate` operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavigationInfo {
    /// Requested URL.
    pub url: String,
    /// Page title after load.
    pub title: String,
}

/// One extracted anchor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PageLink {
    /// Link text (trimmed, max 200 chars).
    pub text: String,
    /// Absolute href as resolved by the browser.
    pub href: String,
}

/// Page metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageMetadata {
    /// `<title>`.
    pub title: String,
    /// Meta description content, empty when absent.
    pub description: String,
    /// Final URL after client-side/HTTP redirects.
    pub url: String,
}

/// Tool input for the CDP browser.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct BrowserInput {
    /// Operation: `navigate`, `extract_text`, `extract_links`, `metadata`,
    /// `click`, `type`, `key_press`, `screenshot`, `wait_for`, or `close`.
    pub operation: String,
    /// Page URL. Required by the navigation/extraction operations; actions may
    /// pass an empty string to act on the current page. Private addresses are
    /// blocked unless the tool was built with `with_allow_private_urls(true)`.
    #[serde(default)]
    pub url: String,
    /// Extra settle time after the load event, in milliseconds (max 10000).
    #[serde(default)]
    pub wait_ms: Option<u64>,
    /// CSS selector for `click` / `type` / `wait_for`.
    #[serde(default)]
    pub selector: Option<String>,
    /// Text to type (`type`).
    #[serde(default)]
    pub text: Option<String>,
    /// Key name for `key_press` (`Enter`, `Tab`, `Escape`, `ArrowDown`, or a
    /// single character).
    #[serde(default)]
    pub key: Option<String>,
    /// `wait_for` timeout in milliseconds (default 5000, max 30000).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Screenshot format: `png` (default) or `jpeg`.
    #[serde(default)]
    pub format: Option<String>,
    /// Capture the full page (screenshot).
    #[serde(default)]
    pub full_page: Option<bool>,
}

/// Typed output of the CDP browser tool.
#[derive(Debug, Serialize)]
pub struct BrowserOutput {
    /// Operation that ran.
    pub operation: String,
    /// Page URL.
    pub url: String,
    /// Title (navigate/metadata), if the operation produced one.
    pub title: Option<String>,
    /// Extracted text (`extract_text`).
    pub text: Option<String>,
    /// Extracted links (`extract_links`).
    pub links: Option<Vec<PageLink>>,
    /// Meta description (`metadata`).
    pub description: Option<String>,
    /// Base64 screenshot data (`screenshot`).
    pub screenshot_base64: Option<String>,
    /// Whether a `wait_for` condition was met.
    pub found: Option<bool>,
}

/// Browser tool driving a local Chrome via CDP.
///
/// Private/intranet navigation targets are blocked by default (same SSRF
/// posture as [`crate::URLFetchTool`]); opt in with
/// [`CdpBrowserTool::with_allow_private_urls`].
pub struct CdpBrowserTool {
    browser: Arc<CdpBrowser>,
    allow_private_urls: bool,
}

impl std::fmt::Debug for CdpBrowserTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdpBrowserTool")
            .field("allow_private_urls", &self.allow_private_urls)
            .finish_non_exhaustive()
    }
}

impl CdpBrowserTool {
    /// Opens a fresh tab against the given Chrome debugger endpoint.
    ///
    /// When the endpoint belongs to a Chrome launched by [`ChromeLauncher`],
    /// connect through [`ChromeSession::connect`] and wrap it with
    /// [`CdpBrowserTool::from_browser`] instead: the launched browser sits
    /// behind the local resolving proxy, and a raw connection would mistake the
    /// proxy's loopback peer address for an SSRF violation.
    pub async fn connect(debugger_url: impl AsRef<str>) -> Result<Self, ToolError> {
        let browser = Arc::new(CdpBrowser::connect(debugger_url).await?);
        let allow_private_urls = browser.allow_private();
        Ok(Self {
            browser,
            allow_private_urls,
        })
    }

    /// Wraps an already-connected browser (shares one tab across callers).
    pub fn from_browser(browser: Arc<CdpBrowser>) -> Self {
        let allow_private_urls = browser.allow_private();
        Self {
            browser,
            allow_private_urls,
        }
    }

    /// Allows navigating to private/loopback/link-local addresses (SSRF opt-in).
    ///
    /// Mirrors the decision onto the shared [`CdpBrowser`] so per-hop
    /// interception (V0.27, #200) honors the same setting: public-by-default,
    /// and every request Chrome issues is validated against it.
    pub fn with_allow_private_urls(mut self, allow: bool) -> Self {
        self.browser.set_allow_private_urls(allow);
        self.allow_private_urls = allow;
        self
    }

    async fn validate_target(&self, url: &str) -> Result<(), ToolError> {
        validate_navigation_url(url, self.allow_private_urls).await
    }
}

/// Decide whether one request hop must be blocked by per-hop SSRF interception
/// (V0.27, #200).
///
/// Returns `true` when `allow_private` is off and `url` resolves to a
/// private/loopback/link-local address. A private opt-in, or a non-network URL
/// (data:/blob:/about:), is never blocked here — such requests carry no SSRF
/// vector. A resolution/parse failure fails closed: an address that could not
/// be checked is not allowed to leave. Shared by the `Fetch.requestPaused`
/// handler and its tests.
async fn block_request_hop(
    url: &str,
    allow_private: bool,
    pins: &std::sync::Mutex<HashMap<String, Vec<IpAddr>>>,
) -> Result<bool, ToolError> {
    block_request_hop_with(url, allow_private, Some(pins)).await
}

/// Private-address check without the local pin set, for a browser whose
/// traffic is pinned by the resolving proxy instead.
async fn block_request_hop_unpinned(url: &str, allow_private: bool) -> Result<bool, ToolError> {
    block_request_hop_with(url, allow_private, None).await
}

async fn block_request_hop_with(
    url: &str,
    allow_private: bool,
    pins: Option<&std::sync::Mutex<HashMap<String, Vec<IpAddr>>>>,
) -> Result<bool, ToolError> {
    if allow_private
        || url.is_empty()
        || !(url.starts_with("http://") || url.starts_with("https://"))
    {
        return Ok(false);
    }
    let Ok(parsed) = url::Url::parse(url) else {
        return Ok(true);
    };
    let Some(host) = parsed.host_str() else {
        return Ok(true);
    };
    let port = parsed.port_or_known_default().unwrap_or(443);
    let mut addresses: Vec<IpAddr> = match tokio::net::lookup_host((host, port)).await {
        Ok(iter) => iter.map(|addr| addr.ip()).collect(),
        // Fail closed: DNS failure or an unparsable host must not become a
        // silent allow.
        Err(_) => return Ok(true),
    };
    addresses.sort();
    addresses.dedup();
    if addresses.is_empty() || addresses.iter().any(lc_core::ssrf::is_private_ip) {
        return Ok(true);
    }
    match pins {
        Some(pins) => Ok(!check_pinned_addresses(pins, host, &addresses)),
        None => Ok(false),
    }
}

/// Returns whether `addresses` may be used for `host`, pinning the first
/// observed public address set. A later differing set is treated as DNS
/// rebinding (FA-153 residual hardening).
fn check_pinned_addresses(
    pins: &std::sync::Mutex<HashMap<String, Vec<IpAddr>>>,
    host: &str,
    addresses: &[IpAddr],
) -> bool {
    if addresses.is_empty() || addresses.iter().any(lc_core::ssrf::is_private_ip) {
        return false;
    }
    let key = host.to_ascii_lowercase();
    let mut pins = pins.lock().unwrap_or_else(|error| error.into_inner());
    match pins.get(&key) {
        Some(pinned) if pinned.as_slice() != addresses => false,
        Some(_) => true,
        None => {
            pins.insert(key, addresses.to_vec());
            true
        }
    }
}

/// Requires a non-empty CSS selector for selector-driven operations.
fn require_selector(input: &BrowserInput) -> Result<&str, ToolError> {
    input
        .selector
        .as_deref()
        .map(str::trim)
        .filter(|selector| !selector.is_empty())
        .ok_or_else(|| {
            ToolError::InvalidInput("this operation requires a 'selector' field".to_string())
        })
}

/// Scheme + SSRF validation shared by the tool and tests.
async fn validate_navigation_url(url: &str, allow_private: bool) -> Result<(), ToolError> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(ToolError::InvalidInput(
            "URL must start with http:// or https://".to_string(),
        ));
    }
    if !allow_private && url_points_to_private_ip(url).await? {
        return Err(ToolError::ExecutionFailed(format!(
            "SSRF protection blocked navigation to private/internal address: {url}"
        )));
    }
    Ok(())
}

#[async_trait]
impl Tool for CdpBrowserTool {
    type Input = BrowserInput;
    type Output = BrowserOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        // `close` stays available as cleanup after an SSRF violation.
        if input.operation != "close" {
            self.browser.ensure_no_ssrf_violation()?;
        }
        let navigation_op = matches!(
            input.operation.as_str(),
            "navigate" | "extract_text" | "extract_links" | "metadata"
        );
        if navigation_op || !input.url.is_empty() {
            if input.url.is_empty() {
                return Err(ToolError::InvalidInput(
                    "url is required for this operation".to_string(),
                ));
            }
            self.validate_target(&input.url).await?;
        }
        if !input.url.is_empty() && !navigation_op {
            self.browser.goto(&input.url, input.wait_ms).await?;
        }
        let output = match input.operation.as_str() {
            "navigate" => {
                let info = self.browser.navigate(&input.url, input.wait_ms).await?;
                BrowserOutput {
                    operation: "navigate".into(),
                    url: info.url,
                    title: Some(info.title),
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "extract_text" => {
                let text = self.browser.extract_text(&input.url, input.wait_ms).await?;
                BrowserOutput {
                    operation: "extract_text".into(),
                    url: input.url,
                    title: None,
                    text: Some(text),
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "extract_links" => {
                let links = self.browser.extract_links(&input.url, input.wait_ms).await?;
                BrowserOutput {
                    operation: "extract_links".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: Some(links),
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "metadata" => {
                let meta = self.browser.metadata(&input.url, input.wait_ms).await?;
                BrowserOutput {
                    operation: "metadata".into(),
                    url: meta.url,
                    title: Some(meta.title),
                    text: None,
                    links: None,
                    description: Some(meta.description),
                    screenshot_base64: None,
                    found: None,
                }
            }
            "click" => {
                let selector = require_selector(&input)?;
                self.browser.click(selector).await?;
                BrowserOutput {
                    operation: "click".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "type" => {
                let selector = require_selector(&input)?;
                let text = input.text.as_deref().ok_or_else(|| {
                    ToolError::InvalidInput("type requires a 'text' field".to_string())
                })?;
                self.browser.type_into(selector, text).await?;
                BrowserOutput {
                    operation: "type".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "key_press" => {
                let key = input.key.as_deref().ok_or_else(|| {
                    ToolError::InvalidInput("key_press requires a 'key' field".to_string())
                })?;
                self.browser.press_key(key).await?;
                BrowserOutput {
                    operation: "key_press".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            "screenshot" => {
                let format = input.format.as_deref().unwrap_or("png");
                let data = self
                    .browser
                    .screenshot(format, input.full_page.unwrap_or(false))
                    .await?;
                BrowserOutput {
                    operation: "screenshot".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: Some(data),
                    found: None,
                }
            }
            "wait_for" => {
                let timeout = Duration::from_millis(input.timeout_ms.unwrap_or(5_000).min(30_000));
                let found = self
                    .browser
                    .wait_for(input.selector.as_deref(), input.text.as_deref(), timeout)
                    .await?;
                BrowserOutput {
                    operation: "wait_for".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: Some(found),
                }
            }
            "close" => {
                self.browser.close().await?;
                BrowserOutput {
                    operation: "close".into(),
                    url: input.url,
                    title: None,
                    text: None,
                    links: None,
                    description: None,
                    screenshot_base64: None,
                    found: None,
                }
            }
            other => {
                return Err(ToolError::InvalidInput(format!(
                    "unsupported operation: {other}, use: navigate, extract_text, extract_links, metadata, click, type, key_press, screenshot, wait_for, close"
                )))
            }
        };

        // H5 (per-hop SSRF recheck): the initial URL was validated above, but
        // Chrome may follow HTTP / client-side redirects or a load-time
        // meta-refresh to a private address that the one-time check never saw.
        // Re-read the landed URL and reject it if private. Non-http final URLs
        // (about:blank, data:, blob:) are not a network SSRF vector, so skip.
        if !navigation_op {
            return Ok(output);
        }
        let landed = self.browser.current_url().await?;
        if landed.starts_with("http://") || landed.starts_with("https://") {
            validate_navigation_url(&landed, self.allow_private_urls).await?;
        }
        Ok(output)
    }
}

#[async_trait]
impl BaseTool for CdpBrowserTool {
    fn name(&self) -> &str {
        "browser_cdp"
    }

    fn description(&self) -> &str {
        "浏览器工具(Chrome DevTools Protocol,驱动本机 Chrome/Playwright 浏览器,渲染 JS)。\n\n操作类型:\n- navigate: 打开页面,返回加载后的标题\n- extract_text: 打开页面并提取可见正文文本(innerText,最多 20000 字符)\n- extract_links: 打开页面并提取链接(text + 绝对 href,最多 200 条)\n- metadata: 标题 / meta description / 最终 URL\n\n参数:\n- operation: 操作类型\n- url: 页面地址(必须 http/https;默认禁止内网地址)\n- wait_ms: load 事件后额外等待毫秒数(可选,上限 10000)\n\n示例: {\"operation\": \"extract_text\", \"url\": \"https://example.com\", \"wait_ms\": 500}"
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: BrowserInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        let output = self.invoke(parsed).await?;
        let mut text = format!("URL: {}\n操作: {}\n", output.url, output.operation);
        if let Some(title) = output.title {
            text.push_str(&format!("标题: {title}\n"));
        }
        if let Some(description) = output.description {
            text.push_str(&format!("描述: {description}\n"));
        }
        if let Some(page_text) = output.text {
            text.push_str("\n正文:\n");
            text.push_str(&page_text);
        }
        if let Some(links) = output.links {
            text.push_str(&format!("\n链接(共 {} 条):\n", links.len()));
            for (i, link) in links.iter().enumerate() {
                text.push_str(&format!("{}. {} → {}\n", i + 1, link.text, link.href));
            }
        }
        if let Some(found) = output.found {
            text.push_str(&format!("\nwait result: {found}\n"));
        }
        if let Some(data) = output.screenshot_base64 {
            text.push_str(&format!("\nscreenshot: {} bytes (base64)\n", data.len()));
        }
        Ok(text)
    }

    fn args_schema(&self) -> Option<serde_json::Value> {
        serde_json::to_value(schemars::schema_for!(BrowserInput)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serves the CDP HTTP discovery endpoints; the WebSocket side is handled
    /// by [`spawn_fake_cdp_ws`].
    async fn spawn_fake_cdp_http(ws_url: String) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let Ok(Ok(n)) =
                    tokio::time::timeout(Duration::from_secs(2), socket.read(&mut buf)).await
                else {
                    continue;
                };
                let request = String::from_utf8_lossy(&buf[..n]);
                let body = if request.starts_with("PUT /json/new") {
                    format!(
                        r#"{{"targetId":"tab1","type":"page","webSocketDebuggerUrl":"{}"}}"#,
                        ws_url.replace('"', "\\\"")
                    )
                } else {
                    format!(
                        r#"[{{"id":"tab1","type":"page","webSocketDebuggerUrl":"{}"}}]"#,
                        ws_url.replace('"', "\\\"")
                    )
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        format!("http://{addr}")
    }

    /// Minimal fake CDP peer: acks enables/navigate, fires loadEventFired, and
    /// canned Runtime.evaluate results.
    async fn spawn_fake_cdp_ws() -> String {
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            while let Some(Ok(Message::Text(raw))) = ws.next().await {
                let msg: serde_json::Value = match serde_json::from_str(raw.as_str()) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let id = msg.get("id").cloned().unwrap_or(serde_json::Value::Null);
                let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let reply = match method {
                    "Page.enable" | "Runtime.enable" => {
                        serde_json::json!({"id": id, "result": {}})
                    }
                    "Page.navigate" => {
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({"id": id, "result": {"frameId": "f1"}})
                                    .to_string()
                                    .into(),
                            ))
                            .await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({"method": "Page.loadEventFired", "params": {}})
                                    .to_string()
                                    .into(),
                            ))
                            .await;
                        continue;
                    }
                    "Runtime.evaluate" => {
                        let expr = msg
                            .pointer("/params/expression")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let value = if expr.contains("click()") || expr.contains("el.focus()") {
                            serde_json::json!("ok")
                        } else if expr.contains("!!document.querySelector")
                            || expr.contains("innerText.includes")
                        {
                            serde_json::json!(true)
                        } else if expr.contains("querySelectorAll") {
                            serde_json::json!(r#"[{"text":"A","href":"https://a.example/"}]"#)
                        } else if expr.trim() == "location.href" {
                            // Bare `location.href` (used by the per-hop SSRF
                            // recheck): land on a private address so the
                            // public-initial → private-landed case is exercised.
                            serde_json::json!("http://127.0.0.1/")
                        } else if expr.contains("location.href") {
                            serde_json::json!(
                                r#"{"title":"Meta Title","description":"desc","url":"https://example.test/final"}"#
                            )
                        } else if expr.contains("innerText") {
                            serde_json::json!("hello page text")
                        } else {
                            serde_json::json!("Fake Title")
                        };
                        serde_json::json!({"id": id, "result": {"result": {"type": "string", "value": value}}})
                    }
                    "Page.captureScreenshot" => {
                        serde_json::json!({"id": id, "result": {"data": "aGVsbG8="}})
                    }
                    _ => serde_json::json!({"id": id, "result": {}}),
                };
                let _ = ws.send(Message::Text(reply.to_string().into())).await;
            }
        });
        format!("ws://{addr}")
    }

    async fn connect_fake() -> CdpBrowser {
        let ws_url = spawn_fake_cdp_ws().await;
        let http_url = spawn_fake_cdp_http(ws_url).await;
        CdpBrowser::connect(http_url).await.unwrap()
    }

    #[tokio::test]
    async fn navigate_extract_and_metadata_against_fake_cdp() {
        let browser = connect_fake().await;

        let nav = browser
            .navigate("https://example.test/", None)
            .await
            .unwrap();
        assert_eq!(nav.title, "Fake Title");

        let text = browser
            .extract_text("https://example.test/", None)
            .await
            .unwrap();
        assert_eq!(text, "hello page text");

        let links = browser
            .extract_links("https://example.test/", None)
            .await
            .unwrap();
        assert_eq!(
            links,
            vec![PageLink {
                text: "A".into(),
                href: "https://a.example/".into(),
            }]
        );

        let meta = browser
            .metadata("https://example.test/", Some(1))
            .await
            .unwrap();
        assert_eq!(meta.title, "Meta Title");
        assert_eq!(meta.description, "desc");
        assert_eq!(meta.url, "https://example.test/final");
    }

    #[tokio::test]
    async fn public_initial_but_private_landing_is_blocked() {
        // H5 per-hop recheck: the requested URL is public and passes the initial
        // check, but the fake page lands on a loopback address (simulating an
        // HTTP redirect / load-time meta-refresh to an internal host). The
        // post-navigation re-read must block it even though the first check passed.
        // Initial URL is a public IP literal (`1.1.1.1`) so the one-time check
        // passes without a DNS round-trip; the fake then lands on 127.0.0.1.
        let tool = CdpBrowserTool::from_browser(Arc::new(connect_fake().await));
        let input = BrowserInput {
            operation: "navigate".into(),
            url: "http://1.1.1.1:1/".into(),
            ..Default::default()
        };
        let err = tool.invoke(input).await.unwrap_err();
        assert!(
            err.to_string().contains("SSRF"),
            "expected SSRF block on private landing, got: {err}"
        );

        // Opting into private URLs lets the same (initial public, landed
        // private) navigation through.
        let tool = CdpBrowserTool::from_browser(Arc::new(connect_fake().await))
            .with_allow_private_urls(true);
        let input = BrowserInput {
            operation: "navigate".into(),
            url: "http://1.1.1.1:1/".into(),
            ..Default::default()
        };
        assert!(tool.invoke(input).await.is_ok());
    }

    #[tokio::test]
    async fn tool_runs_all_operations_and_rejects_unknown() {
        // Loopback target + explicit SSRF opt-in keeps the test offline (the
        // fake CDP peer never actually opens the URL).
        let target = "http://127.0.0.1:1/page";
        let tool = CdpBrowserTool::from_browser(Arc::new(connect_fake().await))
            .with_allow_private_urls(true);
        let out = tool
            .run(format!(
                r#"{{"operation":"extract_links","url":"{target}"}}"#
            ))
            .await
            .unwrap();
        assert!(out.contains("链接(共 1 条)"));
        assert!(out.contains("https://a.example/"));

        let bad_op = tool
            .run(format!(r#"{{"operation":"fly","url":"{target}"}}"#))
            .await
            .unwrap_err();
        assert!(bad_op.to_string().contains("unsupported operation"));
    }

    #[tokio::test]
    async fn browser_actions_run_against_fake_cdp() {
        use std::time::Duration;

        let browser = connect_fake().await;
        browser.click("#go").await.unwrap();
        browser.type_into("#q", "rust").await.unwrap();
        browser.press_key("Enter").await.unwrap();
        assert_eq!(browser.screenshot("png", true).await.unwrap(), "aGVsbG8=");
        assert!(browser
            .wait_for(Some("#go"), Some("hello"), Duration::from_millis(200))
            .await
            .unwrap());
        browser.close().await.unwrap();
    }

    #[tokio::test]
    async fn tool_exposes_actions_and_requires_their_arguments() {
        let tool = CdpBrowserTool::from_browser(Arc::new(connect_fake().await))
            .with_allow_private_urls(true);

        let shot = tool
            .invoke(BrowserInput {
                operation: "screenshot".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(shot.screenshot_base64.as_deref(), Some("aGVsbG8="));

        let clicked = tool
            .invoke(BrowserInput {
                operation: "click".into(),
                selector: Some("#go".into()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(clicked.operation, "click");

        let missing_selector = tool
            .invoke(BrowserInput {
                operation: "click".into(),
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert!(missing_selector.to_string().contains("selector"));

        let waited = tool
            .invoke(BrowserInput {
                operation: "wait_for".into(),
                selector: Some("#go".into()),
                timeout_ms: Some(200),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(waited.found, Some(true));
    }

    #[tokio::test]
    async fn launcher_rejects_a_missing_executable() {
        let error = match crate::browser::ChromeLauncher::new("definitely-not-chrome")
            .launch()
            .await
        {
            Ok(_) => panic!("launching a missing executable must fail"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("not found"), "{error}");
    }

    #[tokio::test]
    async fn tool_metadata_is_complete() {
        let tool = CdpBrowserTool::from_browser(Arc::new(connect_fake().await));
        assert_eq!(tool.name(), "browser_cdp");
        assert!(tool.description().contains("extract_text"));
        assert!(BaseTool::args_schema(&tool).is_some());
    }

    #[tokio::test]
    async fn rejects_non_http_scheme_and_private_targets_by_default() {
        let err = validate_navigation_url("file:///etc/passwd", false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("http://"));

        let err = validate_navigation_url("http://127.0.0.1:9222/json", false)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("SSRF"), "{}", err);

        // Explicit opt-in passes the SSRF gate (scheme still must be http).
        validate_navigation_url("http://127.0.0.1:9222/json", true)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn per_hop_block_request_private_vs_public() {
        use std::net::{IpAddr, Ipv4Addr};
        let pins = std::sync::Mutex::new(std::collections::HashMap::new());
        // Private IP literals are rejected (no DNS round-trip, stays offline).
        assert!(
            block_request_hop("http://127.0.0.1:1/x", false, &pins)
                .await
                .unwrap(),
            "loopback must be blocked"
        );
        assert!(
            block_request_hop("http://192.168.1.10:1/x", false, &pins)
                .await
                .unwrap(),
            "private RFC1918 must be blocked"
        );
        assert!(
            block_request_hop("http://10.0.0.5:1/x", false, &pins)
                .await
                .unwrap(),
            "private 10/8 must be blocked"
        );
        // Non-network URLs carry no SSRF vector and are never blocked.
        assert!(!block_request_hop("data:text/plain,hi", false, &pins)
            .await
            .unwrap());
        assert!(!block_request_hop("about:blank", false, &pins)
            .await
            .unwrap());
        assert!(!block_request_hop("", false, &pins).await.unwrap());
        // Private opt-in lets a loopback hop through.
        assert!(!block_request_hop("http://127.0.0.1:1/x", true, &pins)
            .await
            .unwrap());
        // A public IP literal is allowed (lc-core considers non-private).
        let ip = IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1));
        assert!(!lc_core::ssrf::is_private_ip(&ip));
    }

    /// FA-153 residual: a host whose DNS answer changes between requests is
    /// treated as rebinding and blocked; a stable set stays pinned.
    #[test]
    fn dns_rebinding_changes_are_blocked() {
        use std::net::{IpAddr, Ipv4Addr};
        let pins = std::sync::Mutex::new(std::collections::HashMap::new());
        let public = vec![IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1))];
        let changed = vec![IpAddr::V4(Ipv4Addr::new(1, 0, 0, 1))];
        let private = vec![IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))];

        assert!(check_pinned_addresses(&pins, "example.com", &public));
        assert!(
            check_pinned_addresses(&pins, "example.com", &public),
            "the pinned set is stable"
        );
        assert!(
            !check_pinned_addresses(&pins, "example.com", &changed),
            "a changed DNS answer must be blocked"
        );
        assert!(
            !check_pinned_addresses(&pins, "other.example", &private),
            "a private answer is blocked even for a new host"
        );
    }

    /// FA-153: CDP cannot pin Chrome's resolver, so the browser verifies the
    /// peer address Chrome actually connected to. A private address observed
    /// while private access is disabled latches a violation that aborts later
    /// operations. This is detection after the connection: the request itself
    /// may already have reached the internal host.
    #[tokio::test]
    async fn private_peer_address_latches_a_violation() {
        let browser = connect_fake().await;
        browser.note_response_address(&serde_json::json!({
            "params": {"response": {"remoteIPAddress": "127.0.0.1"}}
        }));
        assert!(browser.ensure_no_ssrf_violation().is_err());

        // A public peer address, or a response without an address, is fine.
        let browser = connect_fake().await;
        browser.note_response_address(&serde_json::json!({
            "params": {"response": {"remoteIPAddress": "93.184.216.34"}}
        }));
        browser.note_response_address(&serde_json::json!({
            "params": {"response": {}}
        }));
        assert!(browser.ensure_no_ssrf_violation().is_ok());

        // The explicit private-address opt-in disables the guard.
        let browser = connect_fake().await;
        browser.set_allow_private_urls(true);
        browser.note_response_address(&serde_json::json!({
            "params": {"response": {"remoteIPAddress": "127.0.0.1"}}
        }));
        assert!(browser.ensure_no_ssrf_violation().is_ok());
    }

    /// A fake CDP ws that, during `Page.navigate`, pauses a **private** hop
    /// (`Fetch.requestPaused` for a loopback URL) before firing the load event, and
    /// records how the client answered it. The client must `Fetch.failRequest` the
    /// hop and never `Fetch.continueRequest`.
    async fn spawn_intercepting_cdp_ws() -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        use std::sync::Mutex;
        use tokio::net::TcpListener;
        let decisions: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = decisions.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            while let Some(Ok(Message::Text(raw))) = ws.next().await {
                let msg: serde_json::Value = match serde_json::from_str(raw.as_str()) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let id = msg.get("id").cloned().unwrap_or(serde_json::Value::Null);
                let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let ack = || serde_json::json!({"id": id, "result": {}}).to_string();
                match method {
                    "Fetch.enable" | "Fetch.disable" => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                    "Fetch.failRequest" | "Fetch.continueRequest" => {
                        recorder.lock().unwrap().push(method.to_string());
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                    "Page.navigate" => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                        // A loopback hop is paused while navigating.
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({
                                    "method": "Fetch.requestPaused",
                                    "params": {
                                        "requestId": "req-private-1",
                                        "request": {"url": "http://127.0.0.1:1/"},
                                    }
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({"method": "Page.loadEventFired", "params": {}})
                                    .to_string()
                                    .into(),
                            ))
                            .await;
                    }
                    _ => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                }
            }
        });
        (format!("ws://{addr}"), decisions)
    }

    #[tokio::test]
    async fn per_hop_interception_sends_failrequest_for_private() {
        // End-to-end over a mock CDP exchange: connect through the fake HTTP
        // discovery, then navigate. The paused loopback hop must be answered with
        // Fetch.failRequest (default SSRF posture), not continueRequest.
        let (ws_url, decisions) = spawn_intercepting_cdp_ws().await;
        let http_url = spawn_fake_cdp_http(ws_url).await;
        let browser = CdpBrowser::connect(http_url).await.unwrap();

        browser.goto("http://1.1.1.1:1/", None).await.unwrap();

        {
            let got = decisions.lock().unwrap();
            assert_eq!(got.as_slice(), &["Fetch.failRequest".to_string()]);
        }

        // Opting into private URLs lets the same loopback hop through.
        let (ws_url, decisions) = spawn_intercepting_cdp_ws().await;
        let http_url = spawn_fake_cdp_http(ws_url).await;
        let browser = CdpBrowser::connect(http_url).await.unwrap();
        browser.set_allow_private_urls(true);

        browser.goto("http://1.1.1.1:1/", None).await.unwrap();

        let got = decisions.lock().unwrap();
        assert_eq!(got.as_slice(), &["Fetch.continueRequest".to_string()]);
    }

    /// Fake CDP peer for the FA-150 lifetime test: no hop is paused during
    /// navigation, but the first `Runtime.evaluate` (a later interaction)
    /// pauses a private hop before answering.
    async fn spawn_lifetime_interception_cdp_ws() -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        use std::sync::Mutex;
        use tokio::net::TcpListener;
        let methods: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = methods.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            while let Some(Ok(Message::Text(raw))) = ws.next().await {
                let Ok(msg) = serde_json::from_str::<serde_json::Value>(raw.as_str()) else {
                    continue;
                };
                let id = msg.get("id").cloned().unwrap_or(serde_json::Value::Null);
                let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let ack = || serde_json::json!({"id": id, "result": {}}).to_string();
                match method {
                    "Page.navigate" => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({"method": "Page.loadEventFired", "params": {}})
                                    .to_string()
                                    .into(),
                            ))
                            .await;
                    }
                    "Runtime.evaluate" => {
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({
                                    "method": "Fetch.requestPaused",
                                    "params": {
                                        "requestId": "req-late",
                                        "request": {"url": "http://127.0.0.1:9/late"},
                                    }
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({
                                    "id": id,
                                    "result": {"result": {"type": "number", "value": 1}}
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                    }
                    "Fetch.failRequest" | "Fetch.continueRequest" | "Fetch.disable" => {
                        recorder.lock().unwrap().push(method.to_string());
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                    _ => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                }
            }
        });
        (format!("ws://{addr}"), methods)
    }

    #[tokio::test]
    async fn interception_stays_armed_after_navigation() {
        // FA-150: a hop paused by a *later* interaction must still be checked.
        let (ws_url, methods) = spawn_lifetime_interception_cdp_ws().await;
        let http_url = spawn_fake_cdp_http(ws_url).await;
        let browser = CdpBrowser::connect(http_url).await.unwrap();

        browser.goto("http://1.1.1.1:1/", None).await.unwrap();
        browser.evaluate("1").await.unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        while methods.lock().unwrap().is_empty() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let methods = methods.lock().unwrap();
        assert!(
            !methods.iter().any(|method| method == "Fetch.disable"),
            "interception must stay armed for the tab lifetime: {methods:?}"
        );
        assert!(
            methods.iter().any(|method| method == "Fetch.failRequest"),
            "the late private hop must be failed: {methods:?}"
        );
    }

    /// Fake CDP peer whose `Runtime.evaluate` reports a response received from
    /// a private peer address (FA-153).
    async fn spawn_private_peer_cdp_ws() -> String {
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
            while let Some(Ok(Message::Text(raw))) = ws.next().await {
                let Ok(msg) = serde_json::from_str::<serde_json::Value>(raw.as_str()) else {
                    continue;
                };
                let id = msg.get("id").cloned().unwrap_or(serde_json::Value::Null);
                let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let ack = || serde_json::json!({"id": id, "result": {}}).to_string();
                match method {
                    "Page.navigate" => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({"method": "Page.loadEventFired", "params": {}})
                                    .to_string()
                                    .into(),
                            ))
                            .await;
                    }
                    "Runtime.evaluate" => {
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({
                                    "method": "Network.responseReceived",
                                    "params": {"response": {"remoteIPAddress": "127.0.0.1"}}
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                        let _ = ws
                            .send(Message::Text(
                                serde_json::json!({
                                    "id": id,
                                    "result": {"result": {"type": "number", "value": 1}}
                                })
                                .to_string()
                                .into(),
                            ))
                            .await;
                    }
                    _ => {
                        let _ = ws.send(Message::Text(ack().into())).await;
                    }
                }
            }
        });
        format!("ws://{addr}")
    }

    #[tokio::test]
    async fn private_peer_address_aborts_the_operation() {
        let ws_url = spawn_private_peer_cdp_ws().await;
        let http_url = spawn_fake_cdp_http(ws_url).await;
        let browser = CdpBrowser::connect(http_url).await.unwrap();
        browser.goto("http://1.1.1.1:1/", None).await.unwrap();

        let err = browser.evaluate("1").await.unwrap_err();
        assert!(err.to_string().contains("SSRF"), "{err}");

        // The violation is latched: later operations refuse to run.
        let err = browser.goto("http://1.1.1.1:1/", None).await.unwrap_err();
        assert!(err.to_string().contains("SSRF"), "{err}");
    }

    #[tokio::test]
    async fn connect_failure_is_surfaced() {
        let err = CdpBrowser::connect("http://127.0.0.1:1").await.unwrap_err();
        // Either discovery transport failure or a CDP-labeled message.
        let text = err.to_string();
        assert!(
            text.contains("CDP") || text.contains("connection") || text.contains("refused"),
            "{text}"
        );
    }

    #[test]
    fn connect_rejects_non_http_debugger_url() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt.block_on(CdpBrowser::connect("not-a-url")).unwrap_err();
        assert!(err.to_string().contains("http://"));
    }

    /// Live Chrome smoke test; requires a running debugger:
    /// `chrome --remote-debugging-port=9222 --remote-allow-origins=*`.
    /// Enable with `LANGCHAINRUST_TEST_CDP_URL=http://127.0.0.1:9222`.
    #[tokio::test]
    #[ignore = "needs a local Chrome with --remote-debugging-port; set LANGCHAINRUST_TEST_CDP_URL"]
    async fn live_browser_navigation_smoke() {
        let base = std::env::var("LANGCHAINRUST_TEST_CDP_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:9222".to_string());
        let tool = CdpBrowserTool::connect(base).await.unwrap();
        let out = tool
            .run(r#"{"operation":"metadata","url":"https://example.com"}"#.to_string())
            .await
            .unwrap();
        assert!(out.contains("Example Domain"), "{out}");
    }
}
