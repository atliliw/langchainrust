//! PPTX presentation loader (B3).
//!
//! A PPTX deck is a ZIP package; slide text lives in `ppt/slides/slideN.xml`
//! inside `<a:t>` runs grouped by `<a:p>` paragraphs. One [`Document`] is
//! emitted per slide, preserving paragraph breaks.

use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;

use super::{bounded_read_bytes, read_zip_entry_text, xml_unescape, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

static SLIDE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^ppt/slides/slide(\d+)\.xml$").expect("slide regex"));
static PARA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<a:p\b[^>]*>(.*?)</a:p>").expect("paragraph regex"));
static TEXT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<a:t\b[^>]*>(.*?)</a:t>").expect("text regex"));

/// PPTX loader.
pub struct PptxLoader {
    path: String,
}

impl PptxLoader {
    /// Creates a loader for `path`.
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

fn slide_text(xml: &str) -> String {
    let paragraphs: Vec<String> = PARA_RE
        .captures_iter(xml)
        .map(|paragraph| {
            TEXT_RE
                .captures_iter(&paragraph[1])
                .map(|text| xml_unescape(&text[1]))
                .collect::<String>()
                .trim()
                .to_string()
        })
        .filter(|paragraph| !paragraph.is_empty())
        .collect();
    paragraphs.join("\n")
}

fn parse_deck(data: &[u8], source: &str) -> Result<Vec<Document>, LoaderError> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(|error| LoaderError::Other(format!("PPTX is not a valid ZIP: {error}")))?;

    let mut slides: Vec<(usize, String)> = (0..archive.len())
        .filter_map(|index| {
            archive
                .by_index(index)
                .ok()
                .map(|file| file.name().to_string())
        })
        .filter_map(|name| {
            SLIDE_RE
                .captures(&name)
                .and_then(|capture| capture[1].parse::<usize>().ok())
                .map(|number| (number, name))
        })
        .collect();
    slides.sort_by_key(|(number, _)| *number);

    let mut documents = Vec::new();
    for (number, name) in slides {
        let Some(xml) = read_zip_entry_text(&mut archive, &name, super::MAX_EXTRACTED_BYTES)?
        else {
            continue;
        };
        let text = slide_text(&xml);
        if text.is_empty() {
            continue;
        }
        documents.push(
            Document::new(text)
                // FA-100: the deck path is part of the id so slides from
                // different presentations do not collide.
                .with_id(super::source_document_id(
                    "pptx",
                    source,
                    &format!("slide-{number}"),
                ))
                .with_metadata("source", source.to_string())
                .with_metadata("slide", number),
        );
    }
    Ok(documents)
}

#[async_trait]
impl DocumentLoader for PptxLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let path = std::path::PathBuf::from(&self.path);
        let data = bounded_read_bytes(&path, super::MAX_LOCAL_FILE_BYTES).await?;
        let source = self.path.clone();
        tokio::task::spawn_blocking(move || parse_deck(&data, &source))
            .await
            .map_err(|error| LoaderError::Other(format!("PPTX parsing task failed: {error}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn deck() -> Vec<u8> {
        let mut buffer = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buffer));
            let options = zip::write::SimpleFileOptions::default();
            writer.start_file("ppt/slides/slide1.xml", options).unwrap();
            writer
                .write_all(
                    br#"<p:sld><p:cSld><p:spTree>
                        <a:p><a:r><a:t>Why RAPTOR</a:t></a:r></a:p>
                        <a:p><a:r><a:t>Summary nodes</a:t></a:r><a:r><a:t> help recall</a:t></a:r></a:p>
                    </p:spTree></p:cSld></p:sld>"#,
                )
                .unwrap();
            writer.start_file("ppt/slides/slide2.xml", options).unwrap();
            writer
                .write_all(
                    br#"<p:sld><p:cSld><p:spTree>
                        <a:p><a:r><a:t>Next steps</a:t></a:r></a:p>
                    </p:spTree></p:cSld></p:sld>"#,
                )
                .unwrap();
            writer.finish().unwrap();
        }
        buffer
    }

    #[tokio::test]
    async fn loads_one_document_per_slide() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("deck.pptx");
        std::fs::write(&path, deck()).unwrap();

        let documents = PptxLoader::new(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
        assert_eq!(
            documents[0].content,
            "Why RAPTOR\nSummary nodes help recall"
        );
        assert_eq!(documents[1].content, "Next steps");
        assert_eq!(documents[1].metadata["slide"], 2);
        // FA-100: the deck path is part of the deterministic id.
        assert!(
            documents[0]
                .id
                .as_deref()
                .is_some_and(|id| id.contains("deck.pptx")),
            "id should include the source: {:?}",
            documents[0].id
        );
    }
}
