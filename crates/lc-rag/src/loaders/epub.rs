//! EPUB loader (B3).
//!
//! An EPUB is a ZIP package. The loader follows the standard chain —
//! `META-INF/container.xml` → the OPF package → the spine order — and emits
//! one [`Document`] per chapter with the chapter title in metadata. When the
//! container is missing it falls back to every `.xhtml` / `.html` entry in
//! archive order.

use std::collections::HashMap;
use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;

use super::{
    bounded_read_bytes, html_to_text, read_zip_entry_text, xml_unescape, DocumentLoader,
    LoaderError,
};
use lc_vector_stores::Document;

static ROOTFILE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<rootfile\b[^>]*\bfull-path="([^"]+)""#).expect("rootfile regex")
});
static ITEM_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<item\b([^>]*)/?>").expect("item regex"));
static ITEMREF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)<itemref\b[^>]*\bidref="([^"]+)""#).expect("itemref regex"));
static ATTR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(\w[\w:-]*)="([^"]*)""#).expect("attribute regex"));
static TITLE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<title\b[^>]*>(.*?)</title>").expect("title regex"));

/// EPUB loader.
pub struct EpubLoader {
    path: String,
}

impl EpubLoader {
    /// Creates a loader for `path`.
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

fn attributes(fragment: &str) -> HashMap<String, String> {
    ATTR_RE
        .captures_iter(fragment)
        .map(|capture| (capture[1].to_lowercase(), capture[2].to_string()))
        .collect()
}

/// Joins `href` against the OPF's directory, resolving `.` / `..`.
fn resolve_path(base_dir: &str, href: &str) -> String {
    let mut parts: Vec<&str> = if base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').collect()
    };
    for segment in href.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn chapter_title(xhtml: &str) -> Option<String> {
    TITLE_RE
        .captures(xhtml)
        .map(|capture| xml_unescape(&capture[1]).trim().to_string())
        .filter(|title| !title.is_empty())
}

fn parse_epub(data: &[u8], source: &str) -> Result<Vec<Document>, LoaderError> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(|error| LoaderError::Other(format!("EPUB is not a valid ZIP: {error}")))?;
    let max = super::MAX_EXTRACTED_BYTES;

    let mut chapters: Vec<(String, Option<String>)> = Vec::new();
    let mut opf_title: Option<String> = None;

    if let Some(container) = read_zip_entry_text(&mut archive, "META-INF/container.xml", max)? {
        let opf_path = ROOTFILE_RE
            .captures(&container)
            .map(|capture| capture[1].to_string());
        if let Some(opf_path) = opf_path {
            if let Some(opf) = read_zip_entry_text(&mut archive, &opf_path, max)? {
                opf_title = TITLE_RE
                    .captures(&opf)
                    .map(|capture| xml_unescape(&capture[1]).trim().to_string())
                    .filter(|title| !title.is_empty());
                let base_dir = opf_path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("");

                let mut manifest: HashMap<String, String> = HashMap::new();
                // FA-155: keep the OPF manifest's document order separately from
                // the id→path lookup. `HashMap` iteration order is randomized, so
                // the no-spine fallback would otherwise assign unstable chapter
                // ids on every re-ingestion.
                let mut manifest_order: Vec<(String, String)> = Vec::new();
                for item in ITEM_RE.captures_iter(&opf) {
                    let attrs = attributes(&item[1]);
                    let (Some(id), Some(href)) = (attrs.get("id"), attrs.get("href")) else {
                        continue;
                    };
                    let media_type = attrs.get("media-type").map(String::as_str).unwrap_or("");
                    if media_type.contains("xhtml")
                        || media_type.contains("html")
                        || href.ends_with(".xhtml")
                        || href.ends_with(".html")
                        || href.ends_with(".htm")
                    {
                        let path = resolve_path(base_dir, href);
                        manifest.insert(id.clone(), path.clone());
                        manifest_order.push((id.clone(), path));
                    }
                }

                for itemref in ITEMREF_RE.captures_iter(&opf) {
                    if let Some(path) = manifest.get(&itemref[1]) {
                        chapters.push((path.clone(), None));
                    }
                }

                // No usable spine: keep manifest order (deterministic across runs).
                if chapters.is_empty() {
                    chapters.extend(manifest_order.into_iter().map(|(_, path)| (path, None)));
                }
            }
        }
    }

    // Fallback for non-standard packages: every XHTML/HTML entry.
    if chapters.is_empty() {
        let mut names: Vec<String> = (0..archive.len())
            .filter_map(|index| {
                archive
                    .by_index(index)
                    .ok()
                    .map(|file| file.name().to_string())
            })
            .filter(|name| {
                name.ends_with(".xhtml") || name.ends_with(".html") || name.ends_with(".htm")
            })
            .collect();
        names.sort();
        chapters.extend(names.into_iter().map(|name| (name, None)));
    }

    let mut documents = Vec::new();
    for (number, (name, _)) in chapters.into_iter().enumerate() {
        let Some(xhtml) = read_zip_entry_text(&mut archive, &name, max)? else {
            continue;
        };
        let text = html_to_text(&xhtml);
        if text.is_empty() {
            continue;
        }
        let title = chapter_title(&xhtml)
            .or_else(|| opf_title.clone())
            .unwrap_or_else(|| format!("chapter {}", number + 1));
        documents.push(
            Document::new(text)
                // FA-100: the EPUB path is part of the id so chapters from
                // different books do not collide.
                .with_id(super::source_document_id(
                    "epub",
                    source,
                    &(number + 1).to_string(),
                ))
                .with_metadata("source", source.to_string())
                .with_metadata("href", name)
                .with_metadata("title", title)
                .with_metadata("chapter", number + 1),
        );
    }
    Ok(documents)
}

#[async_trait]
impl DocumentLoader for EpubLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let path = std::path::PathBuf::from(&self.path);
        let data = bounded_read_bytes(&path, super::MAX_LOCAL_FILE_BYTES).await?;
        let source = self.path.clone();
        tokio::task::spawn_blocking(move || parse_epub(&data, &source))
            .await
            .map_err(|error| LoaderError::Other(format!("EPUB parsing task failed: {error}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn epub() -> Vec<u8> {
        let mut buffer = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buffer));
            let options = zip::write::SimpleFileOptions::default();
            writer
                .start_file("META-INF/container.xml", options)
                .unwrap();
            writer
                .write_all(
                    br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
                )
                .unwrap();
            writer.start_file("OEBPS/content.opf", options).unwrap();
            writer
                .write_all(
                    br#"<package><metadata><dc:title>Test Book</dc:title></metadata>
                        <manifest>
                          <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
                          <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
                        </manifest>
                        <spine><itemref idref="c2"/><itemref idref="c1"/></spine></package>"#,
                )
                .unwrap();
            writer.start_file("OEBPS/ch1.xhtml", options).unwrap();
            writer
                .write_all(
                    br#"<html><head><title>First</title><style>.x{}</style></head>
                        <body><p>RAPTOR builds summary trees.</p></body></html>"#,
                )
                .unwrap();
            writer.start_file("OEBPS/ch2.xhtml", options).unwrap();
            writer
                .write_all(
                    br#"<html><head><title>Second</title></head>
                        <body><p>Contextual retrieval &amp; prefixing.</p></body></html>"#,
                )
                .unwrap();
            writer.finish().unwrap();
        }
        buffer
    }

    #[tokio::test]
    async fn follows_the_spine_and_strips_markup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.epub");
        std::fs::write(&path, epub()).unwrap();

        let documents = EpubLoader::new(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
        // Spine order: c2 first, then c1. Head/title text is stripped.
        assert_eq!(documents[0].content, "Contextual retrieval & prefixing.");
        assert_eq!(documents[0].metadata["title"], "Second");
        assert_eq!(documents[1].content, "RAPTOR builds summary trees.");
        assert_eq!(documents[1].metadata["chapter"], 2);
        // FA-100: the book path is part of the deterministic id.
        assert!(
            documents[0]
                .id
                .as_deref()
                .is_some_and(|id| id.contains("book.epub")),
            "id should include the source: {:?}",
            documents[0].id
        );
    }

    #[test]
    fn resolves_relative_hrefs() {
        assert_eq!(resolve_path("OEBPS", "ch1.xhtml"), "OEBPS/ch1.xhtml");
        assert_eq!(
            resolve_path("OEBPS/text", "../ch1.xhtml"),
            "OEBPS/ch1.xhtml"
        );
    }

    // FA-155: a manifest without a usable spine must fall back to a stable
    // manifest order, not randomized `HashMap` iteration.
    fn epub_without_spine() -> Vec<u8> {
        let mut buffer = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buffer));
            let options = zip::write::SimpleFileOptions::default();
            writer
                .start_file("META-INF/container.xml", options)
                .unwrap();
            writer
                .write_all(
                    br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
                )
                .unwrap();
            writer.start_file("OEBPS/content.opf", options).unwrap();
            writer
                .write_all(
                    br#"<package><metadata><dc:title>No Spine</dc:title></metadata>
                        <manifest>
                          <item id="a" href="a.xhtml" media-type="application/xhtml+xml"/>
                          <item id="b" href="b.xhtml" media-type="application/xhtml+xml"/>
                          <item id="c" href="c.xhtml" media-type="application/xhtml+xml"/>
                        </manifest>
                        <spine></spine></package>"#,
                )
                .unwrap();
            for (name, text) in [("a", "Alpha"), ("b", "Bravo"), ("c", "Charlie")] {
                writer
                    .start_file(format!("OEBPS/{name}.xhtml"), options)
                    .unwrap();
                writer
                    .write_all(format!("<html><body><p>{text}</p></body></html>").as_bytes())
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        buffer
    }

    #[tokio::test]
    async fn no_spine_fallback_keeps_manifest_order_and_stable_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("no-spine.epub");
        std::fs::write(&path, epub_without_spine()).unwrap();

        let loader = || EpubLoader::new(path.to_string_lossy().to_string());
        let first = loader().load().await.unwrap();
        let second = loader().load().await.unwrap();

        let contents = |documents: &[Document]| {
            documents
                .iter()
                .map(|document| document.content.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            contents(&first),
            vec![
                "Alpha".to_string(),
                "Bravo".to_string(),
                "Charlie".to_string()
            ]
        );
        assert_eq!(
            contents(&second),
            vec![
                "Alpha".to_string(),
                "Bravo".to_string(),
                "Charlie".to_string()
            ]
        );

        let ids = |documents: &[Document]| {
            documents
                .iter()
                .map(|document| document.id.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&first), ids(&second));
    }
}
