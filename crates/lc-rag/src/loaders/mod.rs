// src/retrieval/loaders/mod.rs
//! Document loader implementations
//!
//! Provides document loading from files in various formats, including PDF, CSV, Text, JSON,
//! Markdown, HTML, etc. v0.4.1 added the WebScraper, Sitemap, and Docx loaders.

mod connectors;
mod csv;
mod docx;
mod email;
mod epub;
mod git_repo;
mod html;
mod json;
mod markdown;
mod pdf;
mod pptx;
mod sitemap;
mod sql_dump;
mod text;
mod web_scraper;
mod xlsx;

pub use connectors::{
    parse_confluence_content, parse_notion_blocks, ConfluenceLoader, GcsObjectLoader, NotionLoader,
    S3ObjectLoader,
};
pub use csv::CSVLoader;
pub use docx::DocxLoader;
pub use email::{EmailFormat, EmailLoader};
pub use epub::EpubLoader;
pub use git_repo::GitRepoLoader;
pub use html::HTMLLoader;
pub use json::JSONLoader;
pub use markdown::MarkdownLoader;
pub use pdf::PDFLoader;
pub use pptx::PptxLoader;
pub use sitemap::SitemapLoader;
pub use sql_dump::SqlDumpLoader;
pub use text::TextLoader;
pub use web_scraper::WebScraperLoader;
pub use xlsx::XlsxLoader;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use lc_vector_stores::Document;
use regex::Regex;
use std::io::Read;
use std::pin::Pin;
use std::sync::LazyLock;
use std::time::Duration;

use crate::retriever::RetrieverError;

/// A5: cap the response body a URL-based loader will accept, so a hostile or
/// misconfigured target cannot exhaust memory by streaming an unbounded body.
const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024; // 1 MiB

/// Unified on-disk file-size budget shared by *every* local-file loader (0.27.0 §4):
/// text/markdown/csv/json enforce it through this module's [`bounded_read_utf8`],
/// PDF and DOCX through an up-front `metadata` stat. One policy, one value — no
/// loader lives on its own budget (the previous PDF/DOCX/JSON constants drifted).
const MAX_LOCAL_FILE_BYTES: usize = 256 * 1024 * 1024; // 256 MiB

/// Unified cap on the *produced* in-memory document text (bytes) for loaders whose
/// on-disk input can expand during extraction (PDF text, decompressed DOCX
/// `word/document.xml`). A compressed/obfuscated source can decompress far beyond
/// its on-disk size, so this is a separate budget from the on-disk file cap above.
const MAX_EXTRACTED_BYTES: usize = 256 * 1024 * 1024; // 256 MiB

/// Asynchronously reads a file as UTF-8, aborting with a `LoaderError` if it
/// exceeds `max_bytes` (bounded read: read-and-check per chunk, so a file that
/// grows between an up-front `metadata` stat and the read is still caught).
///
/// Shared by the text/markdown/csv/json loaders — a single bounded-read
/// implementation keeps the whole loader family consistent.
pub(crate) async fn bounded_read_utf8(
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<String, LoaderError> {
    use tokio::io::AsyncReadExt;
    let mut file = tokio::fs::File::open(path).await?;
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = file.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > max_bytes {
            return Err(LoaderError::Other(format!(
                "file exceeds size bound of {max_bytes} bytes: {}",
                path.display()
            )));
        }
    }
    String::from_utf8(buf).map_err(|e| LoaderError::Other(format!("file is not valid UTF-8: {e}")))
}

/// Bounded binary read for archive-based loaders (ZIP packages).
pub(crate) async fn bounded_read_bytes(
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<Vec<u8>, LoaderError> {
    use tokio::io::AsyncReadExt;
    let metadata = tokio::fs::metadata(path).await?;
    if metadata.len() as usize > max_bytes {
        return Err(LoaderError::Other(format!(
            "file exceeds size bound of {max_bytes} bytes: {}",
            path.display()
        )));
    }
    let mut file = tokio::fs::File::open(path).await?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).await?;
    if buf.len() > max_bytes {
        return Err(LoaderError::Other(format!(
            "file exceeds size bound of {max_bytes} bytes: {}",
            path.display()
        )));
    }
    Ok(buf)
}

/// Reads one ZIP entry as UTF-8, bounded by `max_bytes` (decompression-bomb guard).
pub(crate) fn read_zip_entry_text(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    name: &str,
    max_bytes: usize,
) -> Result<Option<String>, LoaderError> {
    let mut entry = match archive.by_name(name) {
        Ok(entry) => entry,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(error) => {
            return Err(LoaderError::Other(format!(
                "failed to open ZIP entry '{name}': {error}"
            )))
        }
    };
    let mut text = String::new();
    (&mut entry)
        .take((max_bytes + 1) as u64)
        .read_to_string(&mut text)
        .map_err(|error| {
            LoaderError::Other(format!("failed to read ZIP entry '{name}': {error}"))
        })?;
    if text.len() > max_bytes {
        return Err(LoaderError::Other(format!(
            "decompressed ZIP entry '{name}' exceeds {max_bytes} bytes"
        )));
    }
    Ok(Some(text))
}

/// Builds a deterministic document id from a loader format, a source identity,
/// and an in-source position (FA-100).
///
/// Scheme: `{prefix}:{source}:{position}`. `source` is the caller-supplied
/// source path, archive name, or repository path exactly as given (never
/// canonicalized), so a relative path stays relative and no absolute path is
/// invented. The source component is the stable identity that prevents two
/// different files/workbooks/repositories of the same format from producing
/// the same id and overwriting each other in an id-keyed store. `position` is
/// the loader's own stable location (statement index, sheet/row, chapter,
/// slide, message index, or repository-relative path).
pub(crate) fn source_document_id(prefix: &str, source: &str, position: &str) -> String {
    format!("{prefix}:{source}:{position}")
}

/// Decodes XML/HTML entities (`&amp;`, `&#233;`, `&#xE9;`, common named entities).
pub(crate) fn xml_unescape(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(index) = rest.find('&') {
        output.push_str(&rest[..index]);
        let after = &rest[index..];
        let Some(end) = after.find(';') else {
            output.push('&');
            rest = &after[1..];
            continue;
        };
        let entity = &after[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            "mdash" => Some('—'),
            "ndash" => Some('–'),
            "hellip" => Some('…'),
            "rsquo" | "lsquo" => Some('\''),
            "ldquo" | "rdquo" => Some('"'),
            _ => {
                let code = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| {
                        entity
                            .strip_prefix('#')
                            .and_then(|dec| dec.parse::<u32>().ok())
                    });
                code.and_then(char::from_u32)
            }
        };
        match decoded {
            Some(ch) => {
                output.push(ch);
                rest = &after[end + 1..];
            }
            None => {
                output.push('&');
                rest = &after[1..];
            }
        }
    }
    output.push_str(rest);
    output
}

static SCRIPT_STYLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(script|style)[^>]*>.*?</(script|style)>")
        .expect("static script/style regex must compile")
});
static HEAD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<head\b[^>]*>.*?</head>").expect("static head regex must compile")
});
static TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").expect("static tag regex must compile"));

/// Strips head/scripts/styles/tags from HTML/XHTML and collapses whitespace.
pub(crate) fn html_to_text(html: &str) -> String {
    let without_head = HEAD_RE.replace_all(html, " ");
    let without_blocks = SCRIPT_STYLE_RE.replace_all(&without_head, " ");
    let without_tags = TAG_RE.replace_all(&without_blocks, " ");
    let decoded = xml_unescape(&without_tags);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A5: shared SSRF-hardened HTTP fetch used by the URL-based loaders
/// (`HTMLLoader`, `WebScraperLoader`, `SitemapLoader`).
///
/// Redirects are *disabled* at the transport layer — manual redirect handling lives
/// inside `lc_core::ssrf::guarded_get`, which resolves each hop once, validates every
/// address, pins the validated IPs for the actual connection (DNS-rebinding closed),
/// and applies the per-request timeout. The body is then read with a 1 MiB hard cap.
/// Returns the post-redirect final URL and the body text so callers can record the
/// true `source`.
pub(crate) async fn guarded_fetch(
    url: &str,
    timeout: Duration,
) -> Result<(String, String), LoaderError> {
    let resp = lc_core::ssrf::guarded_get(url, true, Some(timeout))
        .await
        .map_err(|e| LoaderError::Other(format!("HTTP request failed {}: {}", url, e)))?;

    let final_url = resp.url().as_str().to_string();

    let status = resp.status();
    if !status.is_success() {
        return Err(LoaderError::Other(format!(
            "HTTP error {}: {}",
            url, status
        )));
    }

    // Stream-capped read: enforce the 1 MiB limit incrementally instead of reading an
    // unbounded body into memory first and only checking afterwards.
    let body = read_capped_body(resp.bytes_stream(), url, MAX_HTTP_BODY_BYTES).await?;

    let text = String::from_utf8(body)
        .map_err(|_| LoaderError::Other(format!("response for {} is not valid UTF-8", url)))?;
    Ok((final_url, text))
}

/// Drain a byte stream into a `Vec<u8>`, aborting as soon as the accumulated
/// size exceeds `max_bytes`. The cap is checked *after every chunk*, so an
/// oversized body is rejected before the remainder of the stream is polled —
/// the caller (and the network peer) never have to buffer the whole response.
/// (A5)
pub(crate) async fn read_capped_body<S, T, E>(
    mut stream: S,
    url: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, LoaderError>
where
    S: Stream<Item = Result<T, E>> + Unpin,
    T: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk
            .map_err(|e| LoaderError::Other(format!("failed to read response {}: {}", url, e)))?;
        body.extend_from_slice(chunk.as_ref());
        if body.len() > max_bytes {
            return Err(LoaderError::Other(format!(
                "response for {} exceeds the {:.0} KiB size limit",
                url,
                max_bytes / 1024
            )));
        }
    }
    Ok(body)
}

/// Document loader error type
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoaderError {
    /// IO error
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    /// CSV parse error
    #[error("CSV parse error: {0}")]
    CsvError(String),

    /// PDF parse error
    #[error("PDF parse error: {0}")]
    PdfError(String),

    /// JSON parse error
    #[error("JSON parse error: {0}")]
    JsonError(String),

    /// Unknown error
    #[error("unknown error: {0}")]
    Other(String),
}

impl From<pdf_extract::Error> for LoaderError {
    fn from(err: pdf_extract::Error) -> Self {
        LoaderError::PdfError(err.to_string())
    }
}

/// A lazily produced stream of documents (RAG-04 streaming ingestion).
///
/// Items use [`RetrieverError`] rather than [`LoaderError`] so a consumer can
/// process loader output and retriever output through one error type. Loader
/// failures are wrapped as [`RetrieverError::LoaderError`].
pub type DocumentStream = Pin<Box<dyn Stream<Item = Result<Document, RetrieverError>> + Send>>;

/// Document loader trait
///
/// Defines the common interface for loading documents from a source.
#[async_trait]
pub trait DocumentLoader: Send + Sync {
    /// Loads documents from the source
    ///
    /// # Returns
    /// The loaded documents
    async fn load(&self) -> Result<Vec<Document>, LoaderError>;

    /// Lazily loads documents as a stream.
    ///
    /// The default implementation calls [`Self::load`] and replays the result
    /// one document at a time, so every loader supports streaming without
    /// changes. Loaders whose source can be read incrementally should override
    /// this method (see [`TextLoader`]).
    async fn load_stream(&self) -> Result<DocumentStream, RetrieverError> {
        let documents = self.load().await?;
        Ok(Box::pin(futures_util::stream::iter(
            documents.into_iter().map(Ok::<Document, RetrieverError>),
        )))
    }

    /// Alias for [`Self::load_stream`] (LangChain-style naming).
    async fn lazy_load(&self) -> Result<DocumentStream, RetrieverError> {
        self.load_stream().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn guarded_fetch_blocks_private_loopback() {
        // A5: a loopback URL must be rejected by the SSRF guard before any request
        // is sent — no network I/O happens, so this test needs no mock server.
        let err = guarded_fetch("http://127.0.0.1/sitemap.xml", Duration::from_secs(5))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("SSRF"),
            "expected an SSRF rejection, got: {err}"
        );
    }

    #[tokio::test]
    async fn guarded_fetch_blocks_link_local() {
        // A5: the cloud metadata address must be blocked even via IPv4-mapped IPv6.
        let err = guarded_fetch(
            "http://[::ffff:169.254.169.254]/latest",
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("SSRF"),
            "expected an SSRF rejection, got: {err}"
        );
    }

    #[tokio::test]
    async fn read_capped_body_accepts_body_exactly_at_the_limit() {
        use futures_util::stream;

        let half = vec![b'a'; MAX_HTTP_BODY_BYTES / 2];
        let chunks: Vec<Result<Vec<u8>, std::convert::Infallible>> =
            vec![Ok(half.clone()), Ok(half)];

        let body = read_capped_body(
            stream::iter(chunks),
            "http://example.com/x",
            MAX_HTTP_BODY_BYTES,
        )
        .await
        .expect("exactly 1 MiB must be accepted");
        assert_eq!(body.len(), MAX_HTTP_BODY_BYTES);
    }

    #[tokio::test]
    async fn read_capped_body_rejects_oversize_without_polling_the_rest() {
        use futures_util::stream;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        // First chunk is already 600 KiB, the second pushes the total to 1.2 MiB.
        // A third "poison" chunk records whether it was ever pulled from the
        // stream — with incremental capping the reader must abort before that.
        let poison_pulled = Arc::new(AtomicUsize::new(0));
        let counter = poison_pulled.clone();
        let chunks: Vec<Result<Vec<u8>, std::convert::Infallible>> = vec![
            Ok(vec![b'a'; 600 * 1024]),
            Ok(vec![b'b'; 600 * 1024]),
            Ok(vec![b'c'; 1024]),
        ];
        let s = stream::unfold(0usize, move |idx| {
            let chunks = chunks.clone();
            let counter = counter.clone();
            async move {
                if idx >= chunks.len() {
                    return None;
                }
                if idx == 2 {
                    counter.fetch_add(1, Ordering::SeqCst);
                }
                let item = chunks[idx].clone();
                Some((item, idx + 1))
            }
        });
        // unfold streams are not `Unpin` (they pin the in-flight future); reqwest's
        // byte stream is Unpin, and boxing matches the production bound.
        let s = Box::pin(s);

        let err = read_capped_body(s, "http://example.com/huge", MAX_HTTP_BODY_BYTES)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("1024 KiB size limit"),
            "expected a size-limit error, got: {err}"
        );
        assert_eq!(
            poison_pulled.load(Ordering::SeqCst),
            0,
            "stream must not be polled for chunks past the cap (unbounded buffering)"
        );
    }

    #[tokio::test]
    async fn read_capped_body_rejects_non_utf8_inside_the_limit() {
        use futures_util::stream;

        let chunks: Vec<Result<Vec<u8>, std::convert::Infallible>> =
            vec![Ok(b"abc".to_vec()), Ok(vec![0xff, 0xfe])];

        // The capped reader itself returns raw bytes; mirror guarded_fetch's
        // UTF-8 conversion to lock the surfaced error.
        let body = read_capped_body(stream::iter(chunks), "http://example.com/bin", 64)
            .await
            .expect("small body accepted");
        let err = String::from_utf8(body).unwrap_err();
        assert!(err.to_string().contains("invalid utf-8"));
    }
}
