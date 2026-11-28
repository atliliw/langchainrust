//! Notion / Confluence page tools (D4).
//!
//! Both read one page over HTTPS with a bearer/basic Authorization header and
//! return plain text. The JSON→text parsers are pure, so they are testable
//! offline; the HTTP path goes through the shared SSRF guard.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::ssrf::{guarded_get_with_headers, read_body_bounded};
use lc_core::tools::{BaseTool, Tool, ToolError};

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
    pub base_url: Option<String>,
}

/// Reads a Notion page's top-level blocks as text.
#[derive(Debug)]
pub struct NotionPageTool {
    token: String,
}

impl NotionPageTool {
    /// Creates the tool from an integration token.
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into(),
        }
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

#[async_trait]
impl Tool for NotionPageTool {
    type Input = NotionPageInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let base = input
            .base_url
            .as_deref()
            .unwrap_or("https://api.notion.com")
            .trim_end_matches('/');
        let url = format!(
            "{base}/v1/blocks/{}/children?page_size=100",
            urlencoding::encode(&input.page_id)
        );
        let response = guarded_get_with_headers(
            &url,
            true,
            Some(std::time::Duration::from_secs(30)),
            &[
                ("authorization", &format!("Bearer {}", self.token)),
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
        let json: Value = serde_json::from_str(&body)
            .map_err(|e| ToolError::ExecutionFailed(format!("Notion response is not JSON: {e}")))?;
        let text = parse_notion_blocks(&json);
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
    pub base_url: Option<String>,
}

/// Reads Confluence storage-format content as text.
#[derive(Debug)]
pub struct ConfluencePageTool {
    base_url: String,
    auth_header: String,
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
        let base = input
            .base_url
            .as_deref()
            .unwrap_or(&self.base_url)
            .trim_end_matches('/');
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

    #[tokio::test]
    async fn notion_tool_rejects_loopback_base_url() {
        let error = NotionPageTool::new("token")
            .invoke(NotionPageInput {
                page_id: "p".into(),
                base_url: Some("http://127.0.0.1:9000".into()),
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SSRF"), "{error}");
    }
}
