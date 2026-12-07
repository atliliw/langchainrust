//! Notion / Confluence page tools (D4).
//!
//! Both read one page over HTTPS with a bearer/basic Authorization header and
//! return plain text. The JSON→text parsers are pure, so they are testable
//! offline; the HTTP path goes through the shared SSRF guard.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::fmt;

use crate::ssrf::{guarded_get_with_headers, read_body_bounded};
use lc_core::tools::{BaseTool, Tool, ToolError};

/// Resolves the endpoint a credentialed SaaS request will use (FA-146).
///
/// `trusted` is bound when the tool is constructed. A caller-supplied
/// `override_url` is accepted only when it has the same origin (scheme, host,
/// port) as that bound endpoint, so a model-supplied `base_url` can never
/// receive the token/authorization header on an attacker-controlled public
/// host. A same-origin override remains useful for tests or proxies that
/// front the same service.
pub(crate) fn resolve_trusted_endpoint(
    trusted: &str,
    override_url: Option<&str>,
    role: &str,
) -> Result<String, ToolError> {
    let trusted_parsed = url::Url::parse(trusted)
        .map_err(|e| ToolError::InvalidInput(format!("invalid configured {role} endpoint: {e}")))?;
    if trusted_parsed.scheme() != "http" && trusted_parsed.scheme() != "https" {
        return Err(ToolError::InvalidInput(format!(
            "configured {role} endpoint must use http:// or https://"
        )));
    }
    let Some(override_url) = override_url else {
        return Ok(trusted.trim_end_matches('/').to_string());
    };
    let requested = url::Url::parse(override_url)
        .map_err(|e| ToolError::InvalidInput(format!("invalid {role} endpoint override: {e}")))?;
    let same_origin = requested.scheme() == trusted_parsed.scheme()
        && requested.host_str() == trusted_parsed.host_str()
        && requested.port_or_known_default() == trusted_parsed.port_or_known_default();
    if !same_origin {
        return Err(ToolError::InvalidInput(format!(
            "{role} endpoint override must match the origin bound at construction ({}); \
             refusing to send credentials to {}",
            trusted_parsed.origin().ascii_serialization(),
            requested.origin().ascii_serialization()
        )));
    }
    Ok(override_url.trim_end_matches('/').to_string())
}

async fn fetch_json(url: &str, authorization: &str) -> Result<Value, ToolError> {
    let response = guarded_get_with_headers(
        url,
        true,
        Some(std::time::Duration::from_secs(30)),
        &[("authorization", authorization)],
    )
    .await?;
    let status = response.status();
    let (body, _) = read_body_bounded(response, 8 * 1024 * 1024).await?;
    if !status.is_success() {
        return Err(ToolError::ExecutionFailed(format!(
            "HTTP {status} for {url}: {body}"
        )));
    }
    serde_json::from_str(&body)
        .map_err(|error| ToolError::ExecutionFailed(format!("response is not JSON: {error}")))
}

// ── Notion ─────────────────────────────────────────────────────────────────

/// Input for [`NotionPageTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct NotionPageInput {
    /// Notion page id.
    pub page_id: String,
    /// API base URL override (tests/proxies).
    ///
    /// Only accepted when its origin matches the endpoint bound at tool
    /// construction (`https://api.notion.com` by default); the integration
    /// token is never sent to any other origin (FA-146).
    pub base_url: Option<String>,
}

/// Reads a Notion page's top-level blocks as text.
pub struct NotionPageTool {
    token: String,
    base_url: String,
}

/// Debug output never contains the integration token (FA-128): it is routinely logged.
impl fmt::Debug for NotionPageTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let token = if self.token.is_empty() {
            "<unset>"
        } else {
            "<redacted>"
        };
        f.debug_struct("NotionPageTool")
            .field("token", &token)
            .finish()
    }
}

impl NotionPageTool {
    /// Creates the tool from an integration token (endpoint
    /// `https://api.notion.com`).
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            base_url: "https://api.notion.com".to_string(),
        }
    }

    /// Binds a different API endpoint at construction (tests/proxies).
    ///
    /// The token is only ever sent to this bound origin; tool input cannot
    /// redirect it elsewhere (FA-146).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Creates the tool from `NOTION_TOKEN`.
    pub fn from_env() -> Result<Self, ToolError> {
        let token = std::env::var("NOTION_TOKEN")
            .map_err(|_| ToolError::InvalidInput("NOTION_TOKEN is not set".to_string()))?;
        Ok(Self::new(token))
    }
}

/// Extracts plain text from a Notion `blocks/.../children` response.
pub fn parse_notion_blocks(json: &Value) -> String {
    let mut lines = Vec::new();
    let Some(blocks) = json.get("results").and_then(Value::as_array) else {
        return String::new();
    };
    for block in blocks {
        let Some(block_type) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        let Some(payload) = block.get(block_type) else {
            continue;
        };
        if let Some(title) = payload.get("title").and_then(Value::as_str) {
            lines.push(title.to_string());
            continue;
        }
        let Some(rich_text) = payload.get("rich_text").and_then(Value::as_array) else {
            continue;
        };
        let text: String = rich_text
            .iter()
            .filter_map(|run| run.get("plain_text").and_then(Value::as_str))
            .collect();
        if !text.trim().is_empty() {
            lines.push(text.trim().to_string());
        }
    }
    lines.join("\n")
}

/// Upper bound on the number of block pages fetched for one Notion page.
///
/// The API returns at most 100 blocks per response, so this caps one tool call at
/// 10,000 top-level blocks while still following ordinary pages to exhaustion (FA-129).
const NOTION_MAX_BLOCK_PAGES: usize = 100;

/// Returns the cursor for the next block page, or `None` on the last page.
///
/// A `has_more` response without a cursor, or a cursor already seen in this run, would
/// otherwise stop silently or loop forever, so both are reported as errors.
fn next_notion_cursor(
    json: &Value,
    seen: &mut HashSet<String>,
) -> Result<Option<String>, ToolError> {
    if json.get("has_more").and_then(Value::as_bool) != Some(true) {
        return Ok(None);
    }
    let cursor = json
        .get("next_cursor")
        .and_then(Value::as_str)
        .filter(|cursor| !cursor.is_empty())
        .ok_or_else(|| {
            ToolError::ExecutionFailed(
                "Notion reported more blocks but returned no next_cursor".to_string(),
            )
        })?;
    if !seen.insert(cursor.to_string()) {
        return Err(ToolError::ExecutionFailed(format!(
            "Notion pagination repeated cursor {cursor:?}"
        )));
    }
    Ok(Some(cursor.to_string()))
}

#[async_trait]
impl Tool for NotionPageTool {
    type Input = NotionPageInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let base =
            resolve_trusted_endpoint(&self.base_url, input.base_url.as_deref(), "Notion API")?;
        let authorization = format!("Bearer {}", self.token);
        let mut cursor: Option<String> = None;
        let mut seen_cursors = HashSet::new();
        let mut parts: Vec<String> = Vec::new();
        let mut page_count = 0usize;

        loop {
            if page_count == NOTION_MAX_BLOCK_PAGES {
                return Err(ToolError::ExecutionFailed(format!(
                    "Notion page exceeds the {NOTION_MAX_BLOCK_PAGES}-page block limit"
                )));
            }
            page_count += 1;

            let mut url = format!(
                "{base}/v1/blocks/{}/children?page_size=100",
                urlencoding::encode(&input.page_id)
            );
            if let Some(cursor) = &cursor {
                url.push_str("&start_cursor=");
                url.push_str(&urlencoding::encode(cursor));
            }
            let response = guarded_get_with_headers(
                &url,
                true,
                Some(std::time::Duration::from_secs(30)),
                &[
                    ("authorization", authorization.as_str()),
                    ("notion-version", "2022-06-28"),
                ],
            )
            .await?;
            let status = response.status();
            let (body, _) = read_body_bounded(response, 8 * 1024 * 1024).await?;
            if !status.is_success() {
                return Err(ToolError::ExecutionFailed(format!(
                    "Notion returned {status}: {body}"
                )));
            }
            let json: Value = serde_json::from_str(&body).map_err(|e| {
                ToolError::ExecutionFailed(format!("Notion response is not JSON: {e}"))
            })?;

            let text = parse_notion_blocks(&json);
            if !text.is_empty() {
                parts.push(text);
            }

            match next_notion_cursor(&json, &mut seen_cursors)? {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }

        let text = parts.join("\n");
        if text.is_empty() {
            return Err(ToolError::ExecutionFailed(
                "Notion page has no readable text blocks".to_string(),
            ));
        }
        Ok(text)
    }
}

#[async_trait]
impl BaseTool for NotionPageTool {
    fn name(&self) -> &str {
        "notion_page"
    }

    fn description(&self) -> &str {
        "Read a Notion page's top-level blocks as text. Input: {\"page_id\": \"...\"}. Token from NOTION_TOKEN or NotionPageTool::new."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: NotionPageInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

// ── Confluence ─────────────────────────────────────────────────────────────

/// Input for [`ConfluencePageTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ConfluencePageInput {
    /// Content id.
    pub content_id: String,
    /// Wiki base URL override (default `https://your-domain.atlassian.net`).
    ///
    /// Only accepted when its origin matches the endpoint bound at tool
    /// construction; the Authorization header is never sent to any other
    /// origin (FA-146).
    pub base_url: Option<String>,
}

/// Reads Confluence storage-format content as text.
pub struct ConfluencePageTool {
    base_url: String,
    auth_header: String,
}

/// Debug output redacts the Authorization value (FA-128), showing only the host.
impl fmt::Debug for ConfluencePageTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let host = url::Url::parse(&self.base_url)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string))
            .unwrap_or_else(|| "<invalid-url>".to_string());
        f.debug_struct("ConfluencePageTool")
            .field("host", &host)
            .field("auth_header", &"<redacted>")
            .finish()
    }
}

impl ConfluencePageTool {
    /// `auth_header` is the full Authorization value (`Bearer …` or `Basic …`).
    pub fn new(base_url: impl Into<String>, auth_header: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            auth_header: auth_header.into(),
        }
    }
}

/// Strips tags and decodes the common XML entities.
pub fn html_to_text(html: &str) -> String {
    let mut text = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                text.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => text.push(ch),
            _ => {}
        }
    }
    let decoded = text
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns `(title, text)` from a Confluence content response.
pub fn parse_confluence_content(json: &Value) -> (Option<String>, String) {
    let title = json
        .get("title")
        .and_then(Value::as_str)
        .map(str::to_string);
    let storage = json
        .get("body")
        .and_then(|body| body.get("storage"))
        .and_then(|storage| storage.get("value"))
        .and_then(Value::as_str)
        .unwrap_or("");
    (title, html_to_text(storage))
}

#[async_trait]
impl Tool for ConfluencePageTool {
    type Input = ConfluencePageInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let base =
            resolve_trusted_endpoint(&self.base_url, input.base_url.as_deref(), "Confluence")?;
        let url = format!(
            "{base}/wiki/rest/api/content/{}?expand=body.storage",
            urlencoding::encode(&input.content_id)
        );
        let json = fetch_json(&url, &self.auth_header).await?;
        let (title, text) = parse_confluence_content(&json);
        if text.is_empty() {
            return Err(ToolError::ExecutionFailed(
                "Confluence page has no readable body".to_string(),
            ));
        }
        Ok(match title {
            Some(title) => format!("{title}\n\n{text}"),
            None => text,
        })
    }
}

#[async_trait]
impl BaseTool for ConfluencePageTool {
    fn name(&self) -> &str {
        "confluence_page"
    }

    fn description(&self) -> &str {
        "Read a Confluence page (storage format) as text. Input: {\"content_id\": \"...\"}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: ConfluencePageInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_notion_blocks() {
        let json = json!({
            "results": [
                {"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Roadmap"}]}},
                {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "Hello "}, {"plain_text": "world"}]}}
            ]
        });
        assert_eq!(parse_notion_blocks(&json), "Roadmap\nHello world");
    }

    #[test]
    fn parses_confluence_storage() {
        let json = json!({
            "title": "Design",
            "body": {"storage": {"value": "<h1>Design</h1><p>A &amp; B</p>"}}
        });
        let (title, text) = parse_confluence_content(&json);
        assert_eq!(title.as_deref(), Some("Design"));
        assert_eq!(text, "Design A & B");
    }

    #[test]
    fn notion_debug_redacts_the_integration_token() {
        let tool = NotionPageTool::new("secret_notion_token");
        let debug = format!("{tool:?}");
        assert!(debug.contains("NotionPageTool"), "{debug}");
        assert!(!debug.contains("secret_notion_token"), "{debug}");
        assert!(debug.contains("redacted"), "{debug}");
    }

    #[test]
    fn confluence_debug_redacts_the_authorization_header() {
        let tool =
            ConfluencePageTool::new("https://wiki.example.com", "Bearer secret_bearer_token");
        let debug = format!("{tool:?}");
        assert!(debug.contains("wiki.example.com"), "{debug}");
        assert!(!debug.contains("secret_bearer_token"), "{debug}");
        assert!(!debug.contains("Bearer"), "{debug}");
    }

    #[test]
    fn notion_pagination_follows_cursor_and_rejects_repeats() {
        let mut seen = std::collections::HashSet::new();
        let first_page = json!({"has_more": true, "next_cursor": "cursor-2"});
        assert_eq!(
            next_notion_cursor(&first_page, &mut seen)
                .unwrap()
                .as_deref(),
            Some("cursor-2")
        );
        // The same cursor twice would loop forever.
        assert!(next_notion_cursor(&first_page, &mut seen).is_err());

        let last_page = json!({"has_more": false, "next_cursor": null});
        assert!(next_notion_cursor(&last_page, &mut seen).unwrap().is_none());
    }

    #[test]
    fn notion_pagination_rejects_missing_cursor_when_more_pages_exist() {
        let mut seen = std::collections::HashSet::new();
        let json = json!({"has_more": true, "next_cursor": null});
        assert!(next_notion_cursor(&json, &mut seen).is_err());
    }

    #[tokio::test]
    async fn notion_tool_rejects_untrusted_base_url_override() {
        // FA-146: a model-supplied override must never carry the token to a
        // different origin; the rejection happens before any request is built.
        let error = NotionPageTool::new("token")
            .invoke(NotionPageInput {
                page_id: "p".into(),
                base_url: Some("http://127.0.0.1:9000".into()),
            })
            .await
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("origin"), "{text}");
        assert!(text.contains("127.0.0.1"), "{text}");
    }

    #[test]
    fn trusted_endpoint_override_requires_the_same_origin() {
        let accepted = resolve_trusted_endpoint(
            "https://api.notion.com",
            Some("https://api.notion.com/proxy"),
            "Notion API",
        )
        .unwrap();
        assert_eq!(accepted, "https://api.notion.com/proxy");

        for rejected in [
            "https://evil.example/v1",
            "http://api.notion.com/v1",       // scheme downgrade
            "https://api.notion.com:8443/v1", // different port
            "https://api.notion.com@evil.example/v1",
        ] {
            assert!(
                resolve_trusted_endpoint("https://api.notion.com", Some(rejected), "Notion API")
                    .is_err(),
                "{rejected} must not receive the token"
            );
        }

        // No override: the construction-time endpoint is used verbatim.
        assert_eq!(
            resolve_trusted_endpoint("https://wiki.example.com/", None, "Confluence").unwrap(),
            "https://wiki.example.com"
        );
    }
}
