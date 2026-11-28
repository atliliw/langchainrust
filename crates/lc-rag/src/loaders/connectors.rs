//! Cloud object-store and SaaS connectors (B3).
//!
//! - [`S3ObjectLoader`] — a public or pre-signed S3 object URL (SigV4 request
//!   signing is intentionally out of scope; generate a presigned URL instead).
//! - [`GcsObjectLoader`] — a GCS object, with an optional bearer token.
//! - [`NotionLoader`] — a Notion page's top-level blocks; `parse_notion_blocks`
//!   is a pure JSON→text parser so it can be tested offline.
//! - [`ConfluenceLoader`] — Confluence storage-format content;
//!   `parse_confluence_content` is likewise a pure parser.
//!
//! All HTTP goes through `lc_core::ssrf` (private-range rejection, IP pinning,
//! capped redirects). Bodies are size-capped.

use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use super::{html_to_text, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

const CONNECTOR_BODY_LIMIT: usize = 8 * 1024 * 1024; // 8 MiB
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

async fn fetch_text(
    url: &str,
    headers: &[(&str, &str)],
    timeout: Duration,
) -> Result<(String, String), LoaderError> {
    let response = lc_core::ssrf::guarded_get_with_headers(url, true, Some(timeout), headers)
        .await
        .map_err(|error| LoaderError::Other(format!("HTTP request failed {url}: {error}")))?;
    let final_url = response.url().as_str().to_string();
    let status = response.status();
    if !status.is_success() {
        return Err(LoaderError::Other(format!("HTTP error {status} for {url}")));
    }
    let body = super::read_capped_body(response.bytes_stream(), url, CONNECTOR_BODY_LIMIT).await?;
    let text = String::from_utf8(body)
        .map_err(|_| LoaderError::Other(format!("response for {url} is not valid UTF-8")))?;
    Ok((final_url, text))
}

fn owned_headers(pairs: &[(String, String)]) -> Vec<(&str, &str)> {
    pairs
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect()
}

// ── S3 ─────────────────────────────────────────────────────────────────────

/// S3 object loader for a public or presigned URL.
pub struct S3ObjectLoader {
    url: String,
    timeout: Duration,
}

impl S3ObjectLoader {
    /// Creates a loader for `url` (`https://bucket.s3.../key` or a presigned URL).
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Sets the request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[async_trait]
impl DocumentLoader for S3ObjectLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let (final_url, text) = fetch_text(&self.url, &[], self.timeout).await?;
        Ok(vec![Document::new(text)
            .with_metadata("source", self.url.clone())
            .with_metadata("final_url", final_url)
            .with_metadata("connector", "s3")])
    }
}

// ── GCS ────────────────────────────────────────────────────────────────────

/// Google Cloud Storage object loader.
pub struct GcsObjectLoader {
    bucket: String,
    object: String,
    token: Option<String>,
    endpoint: String,
    timeout: Duration,
}

impl GcsObjectLoader {
    /// Creates a loader for `gs://bucket/object` (public or token-authenticated).
    pub fn new(bucket: impl Into<String>, object: impl Into<String>) -> Self {
        Self {
            bucket: bucket.into(),
            object: object.into(),
            token: None,
            endpoint: "https://storage.googleapis.com".to_string(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Sets a bearer token for a private object.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Overrides the endpoint (tests / emulators).
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// The URL this loader will request.
    pub fn url(&self) -> String {
        format!(
            "{}/{}/{}",
            self.endpoint.trim_end_matches('/'),
            self.bucket,
            encode_path(&self.object)
        )
    }
}

fn encode_path(path: &str) -> String {
    let mut encoded = String::with_capacity(path.len());
    for byte in path.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                encoded.push(byte as char)
            }
            other => encoded.push_str(&format!("%{other:02X}")),
        }
    }
    encoded
}

#[async_trait]
impl DocumentLoader for GcsObjectLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let url = self.url();
        let headers: Vec<(String, String)> = self
            .token
            .as_ref()
            .map(|token| vec![("Authorization".to_string(), format!("Bearer {token}"))])
            .unwrap_or_default();
        let (final_url, text) = fetch_text(&url, &owned_headers(&headers), self.timeout).await?;
        Ok(vec![Document::new(text)
            .with_id(format!("gcs:{}/{}", self.bucket, self.object))
            .with_metadata("source", url)
            .with_metadata("final_url", final_url)
            .with_metadata("bucket", self.bucket.clone())
            .with_metadata("object", self.object.clone())
            .with_metadata("connector", "gcs")])
    }
}

// ── Notion ─────────────────────────────────────────────────────────────────

/// Notion page loader (top-level blocks only).
pub struct NotionLoader {
    token: String,
    page_id: String,
    base_url: String,
    timeout: Duration,
}

impl NotionLoader {
    /// Creates a loader for `page_id` authenticated with an integration token.
    pub fn new(token: impl Into<String>, page_id: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            page_id: page_id.into(),
            base_url: "https://api.notion.com".to_string(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Overrides the API base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// The URL this loader will request.
    pub fn url(&self) -> String {
        format!(
            "{}/v1/blocks/{}/children?page_size=100",
            self.base_url.trim_end_matches('/'),
            self.page_id
        )
    }
}

/// Extracts plain text from a Notion `blocks/.../children` JSON response.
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
impl DocumentLoader for NotionLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let headers = vec![
            (
                "Authorization".to_string(),
                format!("Bearer {}", self.token),
            ),
            ("Notion-Version".to_string(), "2022-06-28".to_string()),
        ];
        let (final_url, body) =
            fetch_text(&self.url(), &owned_headers(&headers), self.timeout).await?;
        let json: Value = serde_json::from_str(&body)
            .map_err(|error| LoaderError::Other(format!("Notion response is not JSON: {error}")))?;
        let text = parse_notion_blocks(&json);
        if text.is_empty() {
            return Err(LoaderError::Other(
                "Notion page has no readable text blocks".to_string(),
            ));
        }
        Ok(vec![Document::new(text)
            .with_id(format!("notion:{}", self.page_id))
            .with_metadata("source", final_url)
            .with_metadata("connector", "notion")])
    }
}

// ── Confluence ─────────────────────────────────────────────────────────────

/// Confluence content loader (storage format rendered to text).
pub struct ConfluenceLoader {
    base_url: String,
    content_id: String,
    auth_header: String,
    timeout: Duration,
}

impl ConfluenceLoader {
    /// Creates a loader. `auth_header` is the full Authorization value
    /// (`Bearer <token>` for Cloud, `Basic <base64>` for Server/DC).
    pub fn new(
        base_url: impl Into<String>,
        content_id: impl Into<String>,
        auth_header: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            content_id: content_id.into(),
            auth_header: auth_header.into(),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// The URL this loader will request.
    pub fn url(&self) -> String {
        format!(
            "{}/wiki/rest/api/content/{}?expand=body.storage",
            self.base_url.trim_end_matches('/'),
            self.content_id
        )
    }
}

/// Returns `(title, text)` from a Confluence content JSON response.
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
impl DocumentLoader for ConfluenceLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let headers = vec![("Authorization".to_string(), self.auth_header.clone())];
        let (final_url, body) =
            fetch_text(&self.url(), &owned_headers(&headers), self.timeout).await?;
        let json: Value = serde_json::from_str(&body).map_err(|error| {
            LoaderError::Other(format!("Confluence response is not JSON: {error}"))
        })?;
        let (title, text) = parse_confluence_content(&json);
        if text.is_empty() {
            return Err(LoaderError::Other(
                "Confluence page has no readable body".to_string(),
            ));
        }
        let mut document = Document::new(text)
            .with_id(format!("confluence:{}", self.content_id))
            .with_metadata("source", final_url)
            .with_metadata("connector", "confluence");
        if let Some(title) = title {
            document = document.with_metadata("title", title);
        }
        Ok(vec![document])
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
                {"type": "paragraph", "paragraph": {"rich_text": [
                    {"plain_text": "RAPTOR "}, {"plain_text": "summary tree"}
                ]}},
                {"type": "child_page", "child_page": {"title": "Appendix"}}
            ]
        });
        assert_eq!(
            parse_notion_blocks(&json),
            "Roadmap\nRAPTOR summary tree\nAppendix"
        );
    }

    #[test]
    fn parses_confluence_storage_format() {
        let json = json!({
            "title": "Design",
            "body": {"storage": {"value":
                "<h1>Design</h1><p>RAPTOR &amp; <strong>BM25</strong></p><script>x()</script>"
            }}
        });
        let (title, text) = parse_confluence_content(&json);
        assert_eq!(title.as_deref(), Some("Design"));
        assert_eq!(text, "Design RAPTOR & BM25");
    }

    #[test]
    fn builds_gcs_urls_with_encoded_object_paths() {
        let loader = GcsObjectLoader::new("bucket", "folder/report one.txt");
        assert_eq!(
            loader.url(),
            "https://storage.googleapis.com/bucket/folder/report%20one.txt"
        );
    }

    #[tokio::test]
    async fn connectors_reject_loopback_targets() {
        let error = S3ObjectLoader::new("http://127.0.0.1/object.txt")
            .load()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SSRF"), "{error}");
    }
}
