//! B3 loaders + connector parsers, all offline.
//!
//! Generates small XLSX / PPTX / EPUB / EML / MBOX / SQL fixtures in a temp
//! directory, loads them, then exercises the Notion and Confluence pure JSON
//! parsers. No network access.
//!
//! # Run
//! ```bash
//! cargo run --example rag_new_loaders
//! ```

use std::io::Write;

use langchainrust::retrieval::{
    parse_confluence_content, parse_notion_blocks, DocumentLoader, EmailLoader, EpubLoader,
    GitRepoLoader, PptxLoader, SqlDumpLoader, XlsxLoader,
};
use serde_json::json;

fn write_zip(path: &std::path::Path, entries: &[(&str, &str)]) {
    let file = std::fs::File::create(path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default();
    for (name, content) in entries {
        writer.start_file(*name, options).unwrap();
        writer.write_all(content.as_bytes()).unwrap();
    }
    writer.finish().unwrap();
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== B3 loaders (offline fixtures) ===\n");
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    // XLSX
    let xlsx = root.join("book.xlsx");
    write_zip(
        &xlsx,
        &[
            (
                "xl/sharedStrings.xml",
                r#"<sst><si><t>Name</t></si><si><t>Score</t></si><si><t>Alice</t></si></sst>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                r#"<worksheet><sheetData>
                     <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
                     <row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>42</v></c></row>
                   </sheetData></worksheet>"#,
            ),
        ],
    );
    let docs = XlsxLoader::new(xlsx.to_string_lossy().to_string())
        .load()
        .await?;
    println!("xlsx : {} rows, first={:?}", docs.len(), docs[0].content);

    // PPTX
    let pptx = root.join("deck.pptx");
    write_zip(
        &pptx,
        &[(
            "ppt/slides/slide1.xml",
            r#"<p:sld><a:p><a:r><a:t>RAPTOR</a:t></a:r></a:p></p:sld>"#,
        )],
    );
    let docs = PptxLoader::new(pptx.to_string_lossy().to_string())
        .load()
        .await?;
    println!("pptx : {} slides, first={:?}", docs.len(), docs[0].content);

    // EPUB
    let epub = root.join("book.epub");
    write_zip(
        &epub,
        &[
            (
                "META-INF/container.xml",
                r#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#,
            ),
            (
                "OEBPS/content.opf",
                r#"<package><metadata><dc:title>Demo</dc:title></metadata>
                   <manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>
                   <spine><itemref idref="c1"/></spine></package>"#,
            ),
            (
                "OEBPS/ch1.xhtml",
                "<html><head><title>One</title></head><body><p>Summary trees help.</p></body></html>",
            ),
        ],
    );
    let docs = EpubLoader::new(epub.to_string_lossy().to_string())
        .load()
        .await?;
    println!(
        "epub : {} chapters, first={:?}",
        docs.len(),
        docs[0].content
    );

    // EML + MBOX
    let eml = root.join("note.eml");
    std::fs::write(
        &eml,
        "Subject: Release\nContent-Type: text/html\n\n<p>RAPTOR &amp; BM25</p>\n",
    )?;
    let docs = EmailLoader::eml(eml.to_string_lossy().to_string())
        .load()
        .await?;
    println!(
        "eml  : {} message(s), body={:?}",
        docs.len(),
        docs[0].content
    );

    let mbox = root.join("archive.mbox");
    std::fs::write(
        &mbox,
        "From a@example.com Mon Jan  1 00:00:00 2026\nSubject: one\n\nalpha\n\n\
         From b@example.com Tue Jan  2 00:00:00 2026\nSubject: two\n\nbeta\n",
    )?;
    let docs = EmailLoader::mbox(mbox.to_string_lossy().to_string())
        .load()
        .await?;
    println!(
        "mbox : {} messages, bodies={:?}",
        docs.len(),
        docs.iter()
            .map(|document| document.content.as_str())
            .collect::<Vec<_>>()
    );

    // SQL dump
    let sql = root.join("dump.sql");
    std::fs::write(
        &sql,
        "SET NAMES utf8;\nCREATE TABLE t (id INT);\nINSERT INTO t VALUES (1), ('a;b');\n",
    )?;
    let docs = SqlDumpLoader::new(sql.to_string_lossy().to_string())
        .load()
        .await?;
    println!(
        "sql  : {} statements, kinds={:?}",
        docs.len(),
        docs.iter()
            .map(|document| document.metadata["kind"].as_str().unwrap_or(""))
            .collect::<Vec<_>>()
    );

    // Git working tree
    std::fs::create_dir_all(root.join("repo/src"))?;
    std::fs::create_dir_all(root.join("repo/.git"))?;
    std::fs::write(root.join("repo/.git/config"), "[core]")?;
    std::fs::write(root.join("repo/README.md"), "# Repo")?;
    std::fs::write(root.join("repo/src/lib.rs"), "pub fn f() {}")?;
    let docs = GitRepoLoader::new(root.join("repo")).load().await?;
    println!(
        "git  : {} files, paths={:?}",
        docs.len(),
        docs.iter()
            .map(|document| document.metadata["path"].as_str().unwrap_or(""))
            .collect::<Vec<_>>()
    );

    // Connector parsers (the HTTP path is exercised against real endpoints,
    // which an offline example cannot reach).
    let notion = json!({
        "results": [
            {"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Roadmap"}]}},
            {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "RAPTOR ships"}]}}
        ]
    });
    println!("\nnotion     : {:?}", parse_notion_blocks(&notion));

    let confluence = json!({
        "title": "Design",
        "body": {"storage": {"value": "<h1>Design</h1><p>RAPTOR &amp; BM25</p>"}}
    });
    let (title, text) = parse_confluence_content(&confluence);
    println!("confluence : {title:?} -> {text:?}");

    Ok(())
}
