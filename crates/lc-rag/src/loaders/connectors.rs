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

use std::collections::HashSet;
use std::sync::LazyLock;
use std::time::Duration;

use async_trait::async_trait;
use regex::Regex;
use serde_json::Value;

use super::{html_to_text, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

const CONNECTOR_BODY_LIMIT: usize = 8 * 1024 * 1024; // 8 MiB
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);

/// Defensive cap on Notion block-list pages (100 blocks per page). A cursor
/// loop or a misbehaving server must not hang ingestion forever.
const NOTION_MAX_BLOCK_PAGES: usize = 1_000;

/// FA-145: returns only `scheme://host/path`, dropping the query string (and
/// fragment) so a presigned URL's credentials never reach document metadata.
fn sanitized_url(url: &str) -> String {
    match reqwest::Url::parse(url) {
        Ok(mut parsed) => {
            parsed.set_query(None);
            parsed.set_fragment(None);
            parsed.to_string()
        }
        Err(_) => {
            // Not parseable: fall back to cutting at the first query/fragment
            // marker so signed parameters are still dropped.
            let end = url.find(['?', '#']).unwrap_or(url.len());
            url[..end].to_string()
        }
    }
}

/// Query parameter names whose values may carry reusable credentials.
fn is_sensitive_query_key(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "token"
            | "access_token"
            | "id_token"
            | "api_key"
            | "apikey"
            | "key"
            | "secret"
            | "password"
            | "signature"
            | "sig"
            | "credential"
            | "authorization"
            | "auth"
            | "x-amz-signature"
            | "x-amz-credential"
            | "x-amz-security-token"
            | "x-goog-signature"
            | "x-goog-credential"
            | "awsaccesskeyid"
            | "googleaccessid"
    ) || name.ends_with("_token")
        || name.ends_with("-token")
        || name.ends_with("_secret")
        || name.ends_with("-secret")
        || name.ends_with("_signature")
        || name.ends_with("-signature")
        || name.ends_with("_credential")
        || name.ends_with("-credential")
}

/// FA-145: keeps the URL shape for diagnostics but replaces sensitive query
/// values (for example `X-Amz-Signature`) with `REDACTED`.
fn redact_url_for_diagnostics(url: &str) -> String {
    let Ok(mut parsed) = reqwest::Url::parse(url) else {
        return sanitized_url(url);
    };
    parsed.set_fragment(None);
    let redacted: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(name, value)| {
            let name = name.into_owned();
            let value = if is_sensitive_query_key(&name) {
                "REDACTED".to_string()
            } else {
                value.into_owned()
            };
            (name, value)
        })
        .collect();
    if redacted.is_empty() {
        parsed.set_query(None);
    } else {
        parsed.query_pairs_mut().clear().extend_pairs(redacted);
    }
    parsed.to_string()
}

/// Matches a sensitive query parameter and its (untrusted) value in free-form
/// diagnostic text. The underlying HTTP error's `Display` can include the full
/// request URL, so the final message needs a text-level pass as well.
static SENSITIVE_PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)([\w-]*(?:token|secret|signature|credential|password|api_key|apikey|auth|key)=)[^&#\s"'<>)]*"#,
    )
    .expect("static regex literal must compile")
});

/// FA-145: redacts sensitive `key=value` pairs anywhere in a diagnostic.
fn redact_diagnostics(text: &str) -> String {
    SENSITIVE_PARAM_RE
        .replace_all(text, "${1}REDACTED")
        .into_owned()
}

/// Fetches a connector URL through the SSRF-guarded HTTP client.
///
/// FA-103: caller headers (bearer tokens for Notion/GCS/Confluence) are
/// forwarded only while redirects stay on the original origin; a cross-origin
/// hop drops `Authorization`, `Cookie`, and API-key headers inside
/// [`lc_core::ssrf::guarded_get_with_headers`].
///
/// FA-145: the request uses the full URL, but every diagnostic is built from a
/// redacted form so presigned query credentials do not leak through errors.
async fn fetch_text(
    url: &str,
    headers: &[(&str, &str)],
    timeout: Duration,
) -> Result<(String, String), LoaderError> {
    let diagnostic_url = redact_url_for_diagnostics(url);
    let response = lc_core::ssrf::guarded_get_with_headers(url, true, Some(timeout), headers)
        .await
        .map_err(|error| {
            LoaderError::Other(format!(
                "HTTP request failed {diagnostic_url}: {}",
                redact_diagnostics(&error.to_string())
            ))
        })?;
    let final_url = response.url().as_str().to_string();
    let status = response.status();
    if !status.is_success() {
        return Err(LoaderError::Other(format!(
            "HTTP error {status} for {diagnostic_url}"
        )));
    }
    let body = super::read_capped_body(
        response.bytes_stream(),
        &diagnostic_url,
        CONNECTOR_BODY_LIMIT,
    )
    .await
    .map_err(|error| LoaderError::Other(redact_diagnostics(&error.to_string())))?;
    let text = String::from_utf8(body).map_err(|_| {
        LoaderError::Other(format!("response for {diagnostic_url} is not valid UTF-8"))
    })?;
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
            // FA-145: never persist presigned query parameters in metadata.
            .with_metadata("source", sanitized_url(&self.url))
            .with_metadata("final_url", sanitized_url(&final_url))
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

/// Percent-encodes one query-string value (Notion cursors are opaque tokens
/// that may contain `=`, `+`, `/` and similar characters).
fn encode_query_value(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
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

    /// The URL of the first top-level block page.
    pub fn url(&self) -> String {
        self.children_url(None)
    }

    /// Builds the children URL, optionally starting at `cursor`.
    fn children_url(&self, cursor: Option<&str>) -> String {
        let base = format!(
            "{}/v1/blocks/{}/children?page_size=100",
            self.base_url.trim_end_matches('/'),
            self.page_id
        );
        match cursor {
            Some(cursor) => format!("{base}&start_cursor={}", encode_query_value(cursor)),
            None => base,
        }
    }
}

/// One page of a Notion block list (FA-102).
struct NotionBlockPage {
    text: String,
    has_more: bool,
    next_cursor: Option<String>,
}

/// Parses one `blocks/.../children` response, including its pagination state.
fn parse_notion_page(json: &Value) -> NotionBlockPage {
    NotionBlockPage {
        text: parse_notion_blocks(json),
        has_more: json
            .get("has_more")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        next_cursor: json
            .get("next_cursor")
            .and_then(Value::as_str)
            .filter(|cursor| !cursor.is_empty())
            .map(str::to_string),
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
        let headers = owned_headers(&headers);

        // FA-102: follow `has_more` / `next_cursor` until the block list is
        // exhausted, merging pages in order instead of silently dropping every
        // block after the first 100.
        let mut pages: Vec<String> = Vec::new();
        let mut seen_cursors: HashSet<String> = HashSet::new();
        let mut cursor: Option<String> = None;
        let mut source_url: Option<String> = None;
        let mut reached_end = false;

        for _ in 0..NOTION_MAX_BLOCK_PAGES {
            let (final_url, body) = fetch_text(
                &self.children_url(cursor.as_deref()),
                &headers,
                self.timeout,
            )
            .await?;
            source_url.get_or_insert(final_url);

            let json: Value = serde_json::from_str(&body).map_err(|error| {
                LoaderError::Other(format!("Notion response is not JSON: {error}"))
            })?;
            let NotionBlockPage {
                text,
                has_more,
                next_cursor,
            } = parse_notion_page(&json);
            if !text.is_empty() {
                pages.push(text);
            }

            if !has_more {
                reached_end = true;
                break;
            }
            let Some(next_cursor) = next_cursor else {
                // `has_more` without a cursor: there is nothing to follow.
                break;
            };
            // A repeated cursor would loop forever; stop instead of hanging.
            if !seen_cursors.insert(next_cursor.clone()) {
                break;
            }
            cursor = Some(next_cursor);
        }
        if !reached_end {
            log::warn!(
                "Notion block pagination for page {} stopped before the end (cursor loop or {} page cap)",
                self.page_id,
                NOTION_MAX_BLOCK_PAGES
            );
        }

        let text = pages.join("\n");
        if text.trim().is_empty() {
            return Err(LoaderError::Other(
                "Notion page has no readable text blocks".to_string(),
            ));
        }
        Ok(vec![Document::new(text)
            .with_id(format!("notion:{}", self.page_id))
            .with_metadata("source", source_url.unwrap_or_else(|| self.url()))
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

    /// FA-102: a page response exposes its pagination state.
    #[test]
    fn parses_notion_page_pagination_state() {
        let json = json!({
            "results": [
                {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "first"}]}}
            ],
            "has_more": true,
            "next_cursor": "cursor-token"
        });
        let page = parse_notion_page(&json);
        assert_eq!(page.text, "first");
        assert!(page.has_more);
        assert_eq!(page.next_cursor.as_deref(), Some("cursor-token"));

        let last =
            parse_notion_page(&json!({"results": [], "has_more": false, "next_cursor": null}));
        assert!(!last.has_more);
        assert!(last.next_cursor.is_none());
    }

    /// FA-102: follow-up pages carry the cursor as an encoded query value.
    #[test]
    fn notion_children_url_includes_encoded_cursor() {
        let loader = NotionLoader::new("token", "page-id");
        assert_eq!(
            loader.url(),
            "https://api.notion.com/v1/blocks/page-id/children?page_size=100"
        );
        assert_eq!(
            loader.children_url(Some("a+b/c=")),
            "https://api.notion.com/v1/blocks/page-id/children?page_size=100&start_cursor=a%2Bb%2Fc%3D"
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

    // FA-145: metadata must not carry presigned credentials.
    #[test]
    fn sanitized_source_drops_presigned_query_parameters() {
        let signed = "https://bucket.s3.amazonaws.com/secret.txt?\
                      X-Amz-Algorithm=AWS4-HMAC-SHA256&\
                      X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request&\
                      X-Amz-Signature=deadbeef&X-Amz-Expires=3600";
        assert_eq!(
            sanitized_url(signed),
            "https://bucket.s3.amazonaws.com/secret.txt"
        );
        // Non-URL fallbacks still drop everything from the query marker.
        assert_eq!(
            sanitized_url("bucket/key.txt?token=abc#frag"),
            "bucket/key.txt"
        );
    }

    // FA-145: diagnostics keep the URL shape but redact secret values.
    #[test]
    fn diagnostic_url_redacts_signed_query_values() {
        let signed = "https://bucket.s3.amazonaws.com/secret.txt?\
                      X-Amz-Algorithm=AWS4-HMAC-SHA256&\
                      X-Amz-Credential=AKIAIOSFODNN7EXAMPLE&\
                      X-Amz-Signature=deadbeef&token=abc&X-Amz-Expires=3600";
        let redacted = redact_url_for_diagnostics(signed);
        assert!(!redacted.contains("deadbeef"), "{redacted}");
        assert!(!redacted.contains("AKIAIOSFODNN7EXAMPLE"), "{redacted}");
        assert!(!redacted.contains("abc"), "{redacted}");
        assert!(redacted.contains("X-Amz-Signature=REDACTED"), "{redacted}");
        assert!(redacted.contains("token=REDACTED"), "{redacted}");
        // Non-sensitive parameters are retained for debugging.
        assert!(redacted.contains("X-Amz-Expires=3600"), "{redacted}");
    }

    // FA-145: underlying HTTP errors may embed the full URL in their Display.
    #[test]
    fn diagnostics_text_redacts_embedded_credentials() {
        let message = "error sending request for url \
                       (https://bucket.s3.amazonaws.com/secret.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256&\
                       X-Amz-Credential=AKIAIOSFODNN7EXAMPLE&X-Amz-Signature=deadbeef&token=abc)";
        let redacted = redact_diagnostics(message);
        assert!(!redacted.contains("deadbeef"), "{redacted}");
        assert!(!redacted.contains("AKIAIOSFODNN7EXAMPLE"), "{redacted}");
        assert!(!redacted.contains("abc"), "{redacted}");
        assert!(redacted.contains("X-Amz-Signature=REDACTED"), "{redacted}");
        assert!(redacted.contains("token=REDACTED"), "{redacted}");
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
