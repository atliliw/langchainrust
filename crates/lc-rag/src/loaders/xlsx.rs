//! XLSX spreadsheet loader (B3).
//!
//! An XLSX workbook is a ZIP package of XML parts. This loader extracts the
//! shared string table (`xl/sharedStrings.xml`) and every worksheet
//! (`xl/worksheets/sheetN.xml`), emitting one [`Document`] per non-empty row
//! with tab-separated cell values. No external spreadsheet crate is required —
//! the existing `zip` + `regex` dependencies are enough.

use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;

use super::{bounded_read_bytes, read_zip_entry_text, xml_unescape, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

static SI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<si\b[^>]*>(.*?)</si>").expect("si regex"));
static T_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<t\b[^>]*>(.*?)</t>").expect("t regex"));
static ROW_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<row\b([^>]*)>(.*?)</row>").expect("row regex"));
static CELL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)<c\b([^>]*)>(.*?)</c>"#).expect("cell regex"));
static V_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<v\b[^>]*>(.*?)</v>").expect("v regex"));
static IS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<is\b[^>]*>(.*?)</is>").expect("is regex"));
static SHEET_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^xl/worksheets/sheet(\d+)\.xml$").expect("sheet regex"));
static ROW_NUMBER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\br="(\d+)""#).expect("row number regex"));
static CELL_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\br="([A-Z]+)\d+""#).expect("cell ref regex"));
static TYPE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\bt="([^"]+)""#).expect("cell type regex"));

/// XLSX loader.
pub struct XlsxLoader {
    path: String,
}

impl XlsxLoader {
    /// Creates a loader for `path`.
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

fn column_index(reference: &str) -> Option<usize> {
    let mut index = 0usize;
    for ch in reference.chars() {
        if !ch.is_ascii_uppercase() {
            return None;
        }
        index = index * 26 + (ch as usize - 'A' as usize + 1);
    }
    Some(index.saturating_sub(1))
}

fn shared_strings(xml: &str) -> Vec<String> {
    SI_RE
        .captures_iter(xml)
        .map(|capture| {
            T_RE.captures_iter(&capture[1])
                .map(|text| xml_unescape(&text[1]))
                .collect::<String>()
        })
        .collect()
}

fn cell_text(attributes: &str, body: &str, shared: &[String]) -> String {
    let cell_type = TYPE_RE
        .captures(attributes)
        .map(|capture| capture[1].to_string())
        .unwrap_or_default();
    match cell_type.as_str() {
        "s" => V_RE
            .captures(body)
            .and_then(|capture| capture[1].trim().parse::<usize>().ok())
            .and_then(|index| shared.get(index).cloned())
            .unwrap_or_default(),
        "inlineStr" => IS_RE
            .captures(body)
            .map(|capture| {
                T_RE.captures_iter(&capture[1])
                    .map(|text| xml_unescape(&text[1]))
                    .collect::<String>()
            })
            .unwrap_or_default(),
        _ => V_RE
            .captures(body)
            .map(|capture| xml_unescape(capture[1].trim()))
            .unwrap_or_default(),
    }
}

fn parse_workbook(data: &[u8], source: &str) -> Result<Vec<Document>, LoaderError> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(|error| LoaderError::Other(format!("XLSX is not a valid ZIP: {error}")))?;

    let max = super::MAX_EXTRACTED_BYTES;
    let shared = match read_zip_entry_text(&mut archive, "xl/sharedStrings.xml", max)? {
        Some(xml) => shared_strings(&xml),
        None => Vec::new(),
    };

    let mut sheets: Vec<(usize, String)> = (0..archive.len())
        .filter_map(|index| {
            archive
                .by_index(index)
                .ok()
                .map(|file| file.name().to_string())
        })
        .filter_map(|name| {
            SHEET_RE
                .captures(&name)
                .and_then(|capture| capture[1].parse::<usize>().ok())
                .map(|number| (number, name))
        })
        .collect();
    sheets.sort_by_key(|(number, _)| *number);

    let mut documents = Vec::new();
    for (number, name) in sheets {
        let Some(xml) = read_zip_entry_text(&mut archive, &name, max)? else {
            continue;
        };
        let sheet_label = format!("sheet{number}");
        for (row_index, capture) in ROW_RE.captures_iter(&xml).enumerate() {
            let attributes = &capture[1];
            let row_number = ROW_NUMBER_RE
                .captures(attributes)
                .and_then(|capture| capture[1].parse::<usize>().ok())
                .unwrap_or(row_index + 1);
            let mut cells: Vec<String> = Vec::new();
            for cell in CELL_RE.captures_iter(&capture[2]) {
                let column = CELL_REF_RE
                    .captures(&cell[1])
                    .and_then(|capture| column_index(&capture[1]))
                    .unwrap_or(cells.len());
                if cells.len() <= column {
                    cells.resize(column + 1, String::new());
                }
                cells[column] = cell_text(&cell[1], &cell[2], &shared);
            }
            while cells.last().is_some_and(|cell| cell.is_empty()) {
                cells.pop();
            }
            if cells.is_empty() {
                continue;
            }
            documents.push(
                Document::new(cells.join("\t"))
                    // FA-100: the source file is part of the id so two
                    // workbooks with a `sheet1` row 1 stay distinct.
                    .with_id(super::source_document_id(
                        "xlsx",
                        source,
                        &format!("{sheet_label}:{row_number}"),
                    ))
                    .with_metadata("source", source.to_string())
                    .with_metadata("sheet", sheet_label.clone())
                    .with_metadata("row", row_number),
            );
        }
    }

    Ok(documents)
}

#[async_trait]
impl DocumentLoader for XlsxLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let path = std::path::PathBuf::from(&self.path);
        let data = bounded_read_bytes(&path, super::MAX_LOCAL_FILE_BYTES).await?;
        let source = self.path.clone();
        tokio::task::spawn_blocking(move || parse_workbook(&data, &source))
            .await
            .map_err(|error| LoaderError::Other(format!("XLSX parsing task failed: {error}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn workbook() -> Vec<u8> {
        let mut buffer = Vec::new();
        {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut buffer));
            let options = zip::write::SimpleFileOptions::default();
            writer.start_file("xl/sharedStrings.xml", options).unwrap();
            writer
                .write_all(
                    br#"<?xml version="1.0"?><sst>
                        <si><t>Name</t></si>
                        <si><r><t>Ali</t></r><r><t>ce</t></r></si>
                        <si><t>Score</t></si>
                    </sst>"#,
                )
                .unwrap();
            writer
                .start_file("xl/worksheets/sheet1.xml", options)
                .unwrap();
            writer
                .write_all(
                    br#"<?xml version="1.0"?><worksheet><sheetData>
                        <row r="1">
                          <c r="A1" t="s"><v>0</v></c>
                          <c r="B1" t="s"><v>2</v></c>
                        </row>
                        <row r="2">
                          <c r="A2" t="s"><v>1</v></c>
                          <c r="B2"><v>42</v></c>
                        </row>
                        <row r="3"><c r="A3" t="inlineStr"><is><t>inline &amp; text</t></is></c></row>
                    </sheetData></worksheet>"#,
                )
                .unwrap();
            writer.finish().unwrap();
        }
        buffer
    }

    #[tokio::test]
    async fn loads_rows_with_shared_and_inline_strings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.xlsx");
        std::fs::write(&path, workbook()).unwrap();

        let documents = XlsxLoader::new(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 3);
        assert_eq!(documents[0].content, "Name\tScore");
        assert_eq!(documents[1].content, "Alice\t42");
        assert_eq!(documents[2].content, "inline & text");
        assert_eq!(documents[0].metadata["sheet"], "sheet1");
        assert_eq!(documents[1].metadata["row"], 2);
        // FA-100: the workbook path is part of the deterministic id.
        assert!(
            documents[0]
                .id
                .as_deref()
                .is_some_and(|id| id.contains("book.xlsx") && id.ends_with("sheet1:1")),
            "id should include the source: {:?}",
            documents[0].id
        );
    }

    #[test]
    fn column_letters_map_to_indexes() {
        assert_eq!(column_index("A"), Some(0));
        assert_eq!(column_index("Z"), Some(25));
        assert_eq!(column_index("AA"), Some(26));
    }
}
