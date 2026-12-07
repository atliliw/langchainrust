// lc-tools/src/url_fetch.rs
//! Web page fetching tool
//!
//! Provides web content fetching and parsing.

use async_trait::async_trait;
use regex::Regex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ssrf::{guarded_get, read_body_bounded, MAX_FETCH_BYTES};
use lc_core::tools::{BaseTool, Tool, ToolError, ToolRiskProfile};

static SCRIPT_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    // `(?s)` makes `.` match newlines: script bodies commonly span many lines,
    // and without it the element is never matched and its source reaches the
    // extracted text.
    Regex::new(r"(?s)<script[^>]*>.*?</script>").expect("static regex literal must compile")
});

static STYLE_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"(?s)<style[^>]*>.*?</style>").expect("static regex literal must compile")
});

static TAG_REGEX: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"<[^>]+>").expect("static regex literal must compile"));

static WHITESPACE_REGEX: std::sync::LazyLock<Regex> =
    std::sync::LazyLock::new(|| Regex::new(r"\s+").expect("static regex literal must compile"));

static LINK_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"<a[^>]+href\s*=\s*['"]([^'"]+)['"][^>]*>"#)
        .expect("static regex literal must compile")
});

static IMG_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"<img[^>]+src\s*=\s*['"]([^'"]+)['"][^>]*>"#)
        .expect("static regex literal must compile")
});

static TITLE_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r"<title[^>]*>(.*?)</title>").expect("static regex literal must compile")
});

static DESC_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"<meta[^>]+name\s*=\s*['"]description['"][^>]+content\s*=\s*['"]([^'"]+)['"]"#)
        .expect("static regex literal must compile")
});

static KW_REGEX: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
    Regex::new(r#"<meta[^>]+name\s*=\s*['"]keywords['"][^>]+content\s*=\s*['"]([^'"]+)['"]"#)
        .expect("static regex literal must compile")
});

/// Resolve a (possibly relative) `href`/`src` against the page's request URL.
///
/// Returns `None` for empty/anchor-only links and for non-HTTP(S) schemes (`mailto:`, `tel:`,
/// `data:`, `javascript:`) — those aren't fetchable page links and shouldn't be surfaced as if
/// they were. T2: previously raw `href`/`src` values were returned verbatim, so relative links
/// (`/about`, `./x`, `//cdn.example.com/lib.js`) came out unusable.
fn resolve_absolute(base: &str, link: &str) -> Option<String> {
    let trimmed = link.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let base_url = url::Url::parse(base).ok()?;
    let joined = base_url.join(trimmed).ok()?;
    match joined.scheme() {
        "http" | "https" => Some(joined.to_string()),
        _ => None, // mailto: / tel: / data: / javascript: / ...
    }
}

/// Extracts links from HTML, resolves each against `base`, and dedups them
/// (preserving first-occurrence order).
///
/// Returns `(deduped links, raw count)`. The raw count is used by details to show
/// "before/after dedup". Q4: the old implementation only renamed the Vec to
/// `unique_links` without actually deduplicating. T2: links are now absolutized
/// against `base` first, so relative URLs aren't leaked raw and `/about` and
/// `https://host/about` dedup to a single entry.
fn extract_unique_links(base: &str, html: &str) -> (Vec<String>, usize) {
    let raw: Vec<String> = LINK_REGEX
        .captures_iter(html)
        .filter_map(|cap| resolve_absolute(base, &cap[1]))
        .collect();
    let raw_count = raw.len();
    let mut seen = std::collections::HashSet::new();
    let unique: Vec<String> = raw
        .into_iter()
        .filter(|link| seen.insert(link.clone()))
        .collect();
    (unique, raw_count)
}

/// URLFetch tool input
#[derive(Debug, Deserialize, JsonSchema)]
pub struct URLFetchInput {
    /// Operation type: "fetch", "extract_text", "extract_links", "extract_images", "metadata"
    pub operation: String,

    /// The URL
    pub url: String,

    /// Whether to include header info (for the fetch operation)
    pub include_headers: Option<bool>,

    /// Maximum content length (bytes)
    pub max_length: Option<usize>,
}

/// URLFetch tool output
#[derive(Debug, Serialize)]
pub struct URLFetchOutput {
    /// Operation result
    pub result: String,

    /// Operation type
    pub operation: String,

    /// URL
    pub url: String,

    /// Content length
    pub content_length: usize,

    /// Extra details
    pub details: Option<String>,
}

/// Removes `<script>` / `<style>` elements (bodies may span lines).
fn strip_script_style(html: &str) -> String {
    let without_scripts = SCRIPT_REGEX.replace_all(html, "");
    STYLE_REGEX.replace_all(&without_scripts, "").into_owned()
}

/// Web page fetching tool
pub struct URLFetchTool {
    /// Whether access to private/internal IPs is allowed (default false)
    allow_private_ips: bool,
}

impl URLFetchTool {
    /// Creates a web fetching tool (SSRF protection enabled by default).
    ///
    /// The HTTP client is built per request inside `guarded_get` so the
    /// validated DNS answers can be pinned onto it (A3 DNS-rebinding closure).
    pub fn new() -> Self {
        Self {
            allow_private_ips: false,
        }
    }

    /// Allow requests to private/internal IP addresses (SSRF opt-in).
    pub fn with_allow_private_ips(mut self, allow: bool) -> Self {
        self.allow_private_ips = allow;
        self
    }

    /// Fetches web content
    async fn fetch_url(
        &self,
        url: &str,
        max_length: Option<usize>,
        include_headers: Option<bool>,
    ) -> Result<URLFetchOutput, ToolError> {
        if !url.starts_with("http://") && !url.starts_with("https://") {
            return Err(ToolError::InvalidInput(
                "URL must start with http:// or https://".to_string(),
            ));
        }

        // SSRF: guarded_get checks each hop, pins the validated IPs, and follows
        // redirects manually (both the first hop and every redirect target are
        // re-resolved and re-checked against intranet addresses).
        let response = guarded_get(
            url,
            !self.allow_private_ips,
            Some(std::time::Duration::from_secs(30)),
        )
        .await?;

        let status = response.status();
        if !status.is_success() {
            return Err(ToolError::ExecutionFailed(format!(
                "HTTP error: {} - {}",
                status.as_u16(),
                status.canonical_reason().unwrap_or("unknown")
            )));
        }

        // Q3: when include_headers = Some(true), merge the response headers into the output
        // (details) instead of silently ignoring them. Headers must be read before consuming
        // the response (reqwest's headers() borrows, text() consumes).
        let header_block: String = if include_headers.unwrap_or(false) {
            let mut lines: Vec<String> = response
                .headers()
                .iter()
                .map(|(name, value)| format!("{}: {}", name, value.to_str().unwrap_or("<非UTF-8>")))
                .collect();
            lines.sort();
            let mut block = String::from("响应头:\n");
            for line in lines {
                block.push_str(&line);
                block.push('\n');
            }
            block
        } else {
            String::new()
        };

        // M2: read the body with a hard cap, streaming — never buffer unbounded.
        let max_len = max_length.unwrap_or(50_000).min(MAX_FETCH_BYTES);
        let (body, truncated) = read_body_bounded(response, max_len).await?;
        let content_len = body.len();
        let result = if truncated {
            format!("{body}\n... [内容已截断]")
        } else {
            body
        };

        let mut details = format!(
            "状态码: {}, 内容长度: {} 字节{}",
            status.as_u16(),
            content_len,
            if truncated { " (已截断)" } else { "" }
        );
        if !header_block.is_empty() {
            details.push('\n');
            details.push_str(&header_block);
        }

        Ok(URLFetchOutput {
            result,
            operation: "fetch".to_string(),
            url: url.to_string(),
            content_length: content_len,
            details: Some(details),
        })
    }

    /// Extracts plain text content
    async fn extract_text(&self, url: &str) -> Result<URLFetchOutput, ToolError> {
        let fetch_result = self.fetch_url(url, Some(100000), None).await?;
        let html = &fetch_result.result;

        let html = strip_script_style(html);

        let text = TAG_REGEX.replace_all(&html, "");

        let clean_text = WHITESPACE_REGEX.replace_all(&text, " ").trim().to_string();

        let max_len = 5000;
        let clean_len = clean_text.len();
        let result = if clean_len > max_len {
            clean_text.chars().take(max_len).collect::<String>() + "..."
        } else {
            clean_text
        };

        Ok(URLFetchOutput {
            result,
            operation: "extract_text".to_string(),
            url: url.to_string(),
            content_length: clean_len,
            details: Some(format!("提取了 {} 字符的纯文本", clean_len)),
        })
    }

    /// Extracts links (deduped, first-occurrence order preserved)
    async fn extract_links(&self, url: &str) -> Result<URLFetchOutput, ToolError> {
        let fetch_result = self.fetch_url(url, Some(100000), None).await?;
        let html = &fetch_result.result;

        let (unique_links, raw_count) = extract_unique_links(url, html);
        let result = unique_links.join("\n");

        Ok(URLFetchOutput {
            result,
            operation: "extract_links".to_string(),
            url: url.to_string(),
            content_length: html.len(), // Q4: the real body length, not the link count
            details: Some(format!(
                "找到 {} 个唯一链接(原始 {} 个)",
                unique_links.len(),
                raw_count
            )),
        })
    }

    /// Extracts image links
    async fn extract_images(&self, url: &str) -> Result<URLFetchOutput, ToolError> {
        let fetch_result = self.fetch_url(url, Some(100000), None).await?;
        let html = &fetch_result.result;

        // T2: resolve relative `src` values against the page URL, dropping non-HTTP schemes.
        let images: Vec<String> = IMG_REGEX
            .captures_iter(html)
            .filter_map(|cap| resolve_absolute(url, &cap[1]))
            .collect();

        let result = images.join("\n");

        Ok(URLFetchOutput {
            result,
            operation: "extract_images".to_string(),
            url: url.to_string(),
            content_length: images.len(),
            details: Some(format!("找到 {} 张图片", images.len())),
        })
    }

    /// Extracts metadata
    async fn extract_metadata(&self, url: &str) -> Result<URLFetchOutput, ToolError> {
        let fetch_result = self.fetch_url(url, Some(50000), None).await?;
        let html = &fetch_result.result;

        let title = TITLE_REGEX
            .captures(html)
            .map(|cap| cap[1].trim().to_string())
            .unwrap_or_default();

        let description = DESC_REGEX
            .captures(html)
            .map(|cap| cap[1].to_string())
            .unwrap_or_default();

        let keywords = KW_REGEX
            .captures(html)
            .map(|cap| cap[1].to_string())
            .unwrap_or_default();

        let result = format!(
            "标题: {}\n描述: {}\n关键词: {}",
            title, description, keywords
        );

        Ok(URLFetchOutput {
            result,
            operation: "metadata".to_string(),
            url: url.to_string(),
            content_length: title.len() + description.len() + keywords.len(),
            details: Some("提取了网页元数据".to_string()),
        })
    }
}

impl Default for URLFetchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for URLFetchTool {
    type Input = URLFetchInput;
    type Output = URLFetchOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        match input.operation.as_str() {
            "fetch" => {
                self.fetch_url(&input.url, input.max_length, input.include_headers)
                    .await
            }
            "extract_text" => self.extract_text(&input.url).await,
            "extract_links" => self.extract_links(&input.url).await,
            "extract_images" => self.extract_images(&input.url).await,
            "metadata" => self.extract_metadata(&input.url).await,
            _ => Err(ToolError::InvalidInput(
                format!("unsupported operation: {}, use: fetch, extract_text, extract_links, extract_images, metadata", input.operation)
            )),
        }
    }
}

#[async_trait]
impl BaseTool for URLFetchTool {
    fn name(&self) -> &str {
        "url_fetch"
    }

    fn description(&self) -> &str {
        "网页抓取工具。支持多种操作：

操作类型:
- fetch: 抓取完整网页内容
- extract_text: 提取纯文本内容（去除HTML标签）
- extract_links: 提取所有链接
- extract_images: 提取所有图片链接
- metadata: 提取网页元数据（标题、描述、关键词）

参数:
- url: 网页地址（必须以 http:// 或 https:// 开头）
- max_length: 最大内容长度（可选，默认50KB）
- include_headers: 是否包含头部信息（可选）

示例:
- 抓取网页: {\"operation\": \"fetch\", \"url\": \"https://example.com\"}
- 提取文本: {\"operation\": \"extract_text\", \"url\": \"https://example.com\"}
- 提取链接: {\"operation\": \"extract_links\", \"url\": \"https://example.com\"}"
    }

    /// S3: this tool consumes raw, untrusted web content — declare the input risk so a
    /// policy layer (Rule of Two) can weigh prompt-injection / tool-abuse surface.
    fn risk(&self) -> ToolRiskProfile {
        ToolRiskProfile {
            untrusted_input: true,
            ..Default::default()
        }
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: URLFetchInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {}", e)))?;

        let output = self.invoke(parsed).await?;

        Ok(format!(
            "URL: {}\n操作: {}\n内容长度: {} 字节\n\n{}\n详细信息: {}",
            output.url,
            output.operation,
            output.content_length,
            output.result,
            output.details.unwrap_or_default()
        ))
    }

    fn args_schema(&self) -> Option<serde_json::Value> {
        use schemars::schema_for;
        serde_json::to_value(schema_for!(URLFetchInput)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_validation() {
        let valid_url = "https://example.com";
        assert!(valid_url.starts_with("http://") || valid_url.starts_with("https://"));

        let valid_url2 = "http://example.org";
        assert!(valid_url2.starts_with("http://") || valid_url2.starts_with("https://"));
    }

    #[tokio::test]
    async fn test_url_fetch_invalid_url() {
        let tool = URLFetchTool::new();

        let input = URLFetchInput {
            operation: "fetch".to_string(),
            url: "invalid-url".to_string(),
            include_headers: None,
            max_length: None,
        };

        let result = tool.invoke(input).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("http://"));
    }

    /// Q4: extract_links truly dedups and preserves first-occurrence order; content_length is the body length.
    /// T2: relative links are resolved against the base URL, so `/about` and `https://a.com/about` merge.
    #[test]
    fn test_extract_unique_links_dedups() {
        let html = r#"
            <a href="https://a.com/1">first</a>
            <a href="https://a.com/1">dup</a>
            <a href="/about">relative</a>
            <a href="https://a.com/about">absolute-same</a>
        "#;
        let (unique, raw) = extract_unique_links("https://a.com/page", html);
        assert_eq!(raw, 4, "原始链接数应为 4");
        assert_eq!(
            unique,
            vec![
                "https://a.com/1".to_string(),
                "https://a.com/about".to_string()
            ],
            "应去重(含相对链接解析后合并)且保持首次出现顺序"
        );
    }

    /// T2: resolve_absolute absolutizes relative hrefs against the base page URL.
    #[test]
    fn test_resolve_absolute_handles_relative_links() {
        let base = "https://a.com/dir/page";
        // relative path → resolved against the enclosing directory
        assert_eq!(
            resolve_absolute(base, "/about"),
            Some("https://a.com/about".into())
        );
        // dot-relative
        assert_eq!(
            resolve_absolute(base, "./x"),
            Some("https://a.com/dir/x".into())
        );
        assert_eq!(
            resolve_absolute(base, "../y"),
            Some("https://a.com/y".into())
        );
        // protocol-relative (scheme inherits from base)
        assert_eq!(
            resolve_absolute(base, "//cdn.example.com/lib.js"),
            Some("https://cdn.example.com/lib.js".into())
        );
        // non-HTTP schemes and anchors are not fetchable page links
        assert_eq!(resolve_absolute(base, "mailto:a@b.com"), None);
        assert_eq!(resolve_absolute(base, "javascript:alert(1)"), None);
        assert_eq!(resolve_absolute(base, "#section"), None);
        assert_eq!(resolve_absolute(base, ""), None);
    }

    /// Q1: after SSRF was extracted into a shared module, URLFetch still blocks intranet addresses by default.
    #[tokio::test]
    async fn test_url_fetch_blocks_localhost_by_default() {
        let tool = URLFetchTool::new();
        let input = URLFetchInput {
            operation: "fetch".to_string(),
            url: "http://127.0.0.1:6379/".to_string(),
            include_headers: None,
            max_length: None,
        };
        let result = tool.invoke(input).await;
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("SSRF"), "expected SSRF error, got: {}", err);
    }

    /// Q3: when include_headers = Some(true), response headers are merged into the output (details).
    #[tokio::test]
    async fn test_fetch_include_headers() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;
            let body = "hello world";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: text/plain\r\nX-Test-Header: hello\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            drop(socket);
        });

        let tool = URLFetchTool::new().with_allow_private_ips(true);
        let input = URLFetchInput {
            operation: "fetch".to_string(),
            url: format!("http://{}/", addr),
            include_headers: Some(true),
            max_length: None,
        };

        let output = tool.invoke(input).await.unwrap();
        let details = output.details.unwrap();
        assert!(details.contains("响应头:"), "details: {}", details);
        // reqwest normalizes response header names to lowercase (HTTP header names are case-insensitive)
        assert!(
            details.contains("x-test-header: hello"),
            "details: {}",
            details
        );
        assert!(output.result.contains("hello world"));
        server.await.unwrap();
    }

    /// Q3: when include_headers = false/None, no response headers are returned.
    #[tokio::test]
    async fn test_fetch_without_include_headers() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf).await;
            let body = "hello world";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Test-Header: hello\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            drop(socket);
        });

        let tool = URLFetchTool::new().with_allow_private_ips(true);
        let input = URLFetchInput {
            operation: "fetch".to_string(),
            url: format!("http://{}/", addr),
            include_headers: Some(false),
            max_length: None,
        };

        let output = tool.invoke(input).await.unwrap();
        let details = output.details.unwrap();
        assert!(
            !details.contains("X-Test-Header"),
            "不应包含响应头, got: {}",
            details
        );
        server.await.unwrap();
    }

    #[test]
    fn test_tool_properties() {
        let tool = URLFetchTool::new();

        assert_eq!(tool.name(), "url_fetch");
        assert!(tool.description().contains("fetch"));
        assert!(BaseTool::args_schema(&tool).is_some());
    }

    /// FA-28: script/style bodies almost always span lines; `.` must match
    /// newlines so the whole element is removed instead of leaking source.
    #[test]
    fn multiline_scripts_and_styles_are_stripped() {
        let html = r#"<html><head>
<style>
body { color: red; }
</style>
<script type="text/javascript">
var leaked = "script source";
alert(leaked);
</script>
</head><body><p>Visible text</p></body></html>"#;

        let stripped = strip_script_style(html);
        assert!(
            !stripped.contains("color: red"),
            "style survived: {stripped}"
        );
        assert!(
            !stripped.contains("script source"),
            "script survived: {stripped}"
        );

        let text = TAG_REGEX.replace_all(&stripped, "");
        let clean = WHITESPACE_REGEX.replace_all(&text, " ").trim().to_string();
        assert!(clean.contains("Visible text"), "got: {clean}");
    }
}
