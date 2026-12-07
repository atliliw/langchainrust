//! HTTP tool with SSRF protection

use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::ssrf::{guarded_get, guarded_post_json, read_body_bounded, MAX_FETCH_BYTES};
use lc_core::tools::{ToolError, ToolRiskProfile};
use lc_core::BaseTool;

/// Maximum characters of a failed response body embedded in the error message.
const ERROR_BODY_PREVIEW_CHARS: usize = 512;

/// Marker appended to a body that hit the fetch byte cap, so a truncated
/// response is distinguishable from a complete one (the tool returns `String`).
pub const TRUNCATION_MARKER: &str = "\n[truncated: response exceeded the fetch limit]";

/// Converts a non-2xx response into an error instead of reporting the error
/// page / rejected write as successful tool output.
fn check_status(status: reqwest::StatusCode, url: &str, body: String) -> Result<String, ToolError> {
    if status.is_success() {
        return Ok(body);
    }
    let preview: String = body.chars().take(ERROR_BODY_PREVIEW_CHARS).collect();
    Err(ToolError::ExecutionFailed(format!(
        "HTTP {status} for {url}: {preview}"
    )))
}

/// Appends [`TRUNCATION_MARKER`] when the bounded reader hit its cap.
fn mark_truncated(mut body: String, truncated: bool) -> String {
    if truncated {
        body.push_str(TRUNCATION_MARKER);
    }
    body
}

/// HTTP request tool (GET/POST) with SSRF protection.
pub struct HTTPTool {
    /// Per-request timeout handed to the per-request pinned client.
    timeout: Duration,
    allow_private_ips: bool,
}

impl HTTPTool {
    /// Creates an HTTP tool with a 30s timeout and SSRF protection enabled.
    pub fn new() -> Self {
        Self {
            timeout: Duration::from_secs(30),
            allow_private_ips: false,
        }
    }

    /// Creates an HTTP tool with a custom timeout (SSRF protection enabled).
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            timeout,
            allow_private_ips: false,
        }
    }

    /// Allow requests to private/internal IP addresses (SSRF opt-in).
    pub fn with_allow_private_ips(mut self, allow: bool) -> Self {
        self.allow_private_ips = allow;
        self
    }

    /// Sends a GET request, following redirects with SSRF checks per hop.
    pub async fn get(&self, url: &str) -> Result<String, ToolError> {
        // SSRF: guarded_get resolves once, validates every answer, pins the validated
        // IPs, then follows redirects manually with the same treatment per hop.
        let resp = guarded_get(url, !self.allow_private_ips, Some(self.timeout)).await?;
        let status = resp.status();
        let (body, truncated) = read_body_bounded(resp, MAX_FETCH_BYTES).await?;
        let body = check_status(status, url, body)?;
        Ok(mark_truncated(body, truncated))
    }

    /// Sends a POST request with a JSON body (single hop, IP-pinned SSRF guard).
    pub async fn post(&self, url: &str, body: Value) -> Result<String, ToolError> {
        // POST never follows redirects (the 3xx response is returned as-is); resolve-once
        // plus IP pinning still closes the DNS-rebinding window on this single hop.
        let resp =
            guarded_post_json(url, &body, !self.allow_private_ips, Some(self.timeout)).await?;
        let status = resp.status();
        let (text, truncated) = read_body_bounded(resp, MAX_FETCH_BYTES).await?;
        // An unfollowed 3xx is a failed write: surface it instead of Ok(body).
        let text = check_status(status, url, text)?;
        Ok(mark_truncated(text, truncated))
    }
}

impl Default for HTTPTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl BaseTool for HTTPTool {
    fn name(&self) -> &str {
        "http_request"
    }

    fn description(&self) -> &str {
        "Make HTTP requests. Input JSON: {\"url\": \"...\", \"method\": \"get|post\", \"body\": {...}}. \
         SSRF protection enabled by default (blocks private IPs)."
    }

    /// S3: consumes raw, untrusted web content — declare the input risk so a policy
    /// layer (Rule of Two) can weigh prompt-injection / tool-abuse surface.
    fn risk(&self) -> ToolRiskProfile {
        ToolRiskProfile {
            untrusted_input: true,
            ..Default::default()
        }
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let v: Value =
            serde_json::from_str(&input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let url = v
            .get("url")
            .and_then(|x| x.as_str())
            .ok_or_else(|| ToolError::InvalidInput("Missing 'url' field".to_string()))?;
        let method = v.get("method").and_then(|x| x.as_str()).unwrap_or("get");
        match method {
            "get" => self.get(url).await,
            "post" => {
                self.post(url, v.get("body").cloned().unwrap_or(Value::Null))
                    .await
            }
            other => Err(ToolError::InvalidInput(format!(
                "Unknown method: {}. Supported: get, post",
                other
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssrf::is_private_ip;
    use std::net::IpAddr;

    #[test]
    fn test_name_description() {
        let t = HTTPTool::new();
        assert_eq!(t.name(), "http_request");
        assert!(t.description().contains("HTTP"));
    }

    #[test]
    fn test_private_ip_detection() {
        assert!(is_private_ip(&IpAddr::from([127, 0, 0, 1])));
        assert!(is_private_ip(&IpAddr::from([10, 0, 0, 1])));
        assert!(is_private_ip(&IpAddr::from([172, 16, 0, 1])));
        assert!(is_private_ip(&IpAddr::from([172, 31, 255, 255])));
        assert!(is_private_ip(&IpAddr::from([192, 168, 1, 1])));
        assert!(is_private_ip(&IpAddr::from([169, 254, 169, 254])));
        assert!(is_private_ip(&IpAddr::from([0, 0, 0, 0])));

        assert!(!is_private_ip(&IpAddr::from([8, 8, 8, 8])));
        assert!(!is_private_ip(&IpAddr::from([1, 1, 1, 1])));
        assert!(!is_private_ip(&IpAddr::from([172, 15, 0, 1])));
        assert!(!is_private_ip(&IpAddr::from([172, 32, 0, 1])));
    }

    #[tokio::test]
    async fn test_ssrf_blocks_localhost() {
        // Rejection happens after resolve but before connect, so no listener is
        // contacted — works offline even though Windows answers every loopback port.
        let tool = HTTPTool::new();
        let result = tool.get("http://127.0.0.1:6379/").await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("SSRF"));
    }

    #[tokio::test]
    async fn test_ssrf_blocks_cloud_metadata() {
        let tool = HTTPTool::new();
        let result = tool.get("http://169.254.169.254/latest/meta-data/").await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("SSRF"));
    }

    #[test]
    fn test_with_timeout_is_recorded() {
        // The opt-in flag and custom timeout are plumbed into guarded_get as
        // (!allow, Some(timeout)); assert the configuration side directly.
        let tool = HTTPTool::with_timeout(Duration::from_secs(7)).with_allow_private_ips(true);
        assert_eq!(tool.timeout, Duration::from_secs(7));
        assert!(tool.allow_private_ips);
    }

    #[tokio::test]
    async fn test_run_invalid_json() {
        let t = HTTPTool::new();
        assert!(t.run("not json".to_string()).await.is_err());
    }

    #[tokio::test]
    async fn test_run_missing_url() {
        let t = HTTPTool::new();
        assert!(t.run(r#"{"method":"get"}"#.to_string()).await.is_err());
    }

    #[tokio::test]
    async fn test_run_unknown_method() {
        let t = HTTPTool::new();
        let r = t
            .run(r#"{"url":"http://x","method":"put"}"#.to_string())
            .await;
        assert!(r.is_err());
    }

    /// Serves one fixed HTTP response on a loopback listener and returns its address.
    async fn one_shot_server(response: String) -> std::net::SocketAddr {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        addr
    }

    #[tokio::test]
    async fn test_get_returns_error_for_http_error_status() {
        let addr = one_shot_server(
            "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n\r\nnot found".to_string(),
        )
        .await;
        let tool = HTTPTool::new().with_allow_private_ips(true);
        let error = tool
            .get(&format!("http://{addr}/missing"))
            .await
            .expect_err("404 must not be reported as successful output");
        assert!(error.to_string().contains("404"), "got: {error}");
    }

    #[tokio::test]
    async fn test_post_returns_error_for_unfollowed_redirect() {
        let addr = one_shot_server(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/\r\nContent-Length: 0\r\n\r\n"
                .to_string(),
        )
        .await;
        let tool = HTTPTool::new().with_allow_private_ips(true);
        let error = tool
            .post(&format!("http://{addr}/write"), serde_json::json!({"x": 1}))
            .await
            .expect_err("an unfollowed POST redirect must not be reported as success");
        assert!(error.to_string().contains("302"), "got: {error}");
    }

    #[test]
    fn test_truncation_marker_distinguishes_truncated_bodies() {
        assert_eq!(mark_truncated("complete".to_string(), false), "complete");
        let truncated = mark_truncated("partial".to_string(), true);
        assert!(truncated.starts_with("partial"));
        assert!(truncated.contains(TRUNCATION_MARKER));
    }
}
