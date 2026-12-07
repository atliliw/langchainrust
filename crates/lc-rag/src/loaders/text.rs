// src/retrieval/loaders/text.rs
//! Text document loader implementation
//!
//! Provides loading content from plain-text files.

use super::{Document, DocumentLoader, DocumentStream, LoaderError};
use crate::retriever::RetrieverError;
use async_trait::async_trait;
use std::path::PathBuf;
use tokio::io::AsyncBufReadExt;

/// Text document loader
///
/// Supports loading plain-text files (.txt), treating the entire file content as one document.
pub struct TextLoader {
    /// Text file path
    pub path: PathBuf,

    /// Whether to split by line (optional)
    /// If true, each line is returned as a separate document
    pub split_by_line: bool,
}

impl TextLoader {
    /// Creates a new Text loader
    ///
    /// # Arguments
    /// * `path` - the text file path
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            split_by_line: false,
        }
    }

    /// Creates a line-splitting Text loader
    ///
    /// Each line is returned as a separate document.
    ///
    /// # Arguments
    /// * `path` - the text file path
    pub fn new_with_line_split(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            split_by_line: true,
        }
    }

    /// Sets whether to split by line
    pub fn with_split_by_line(mut self, split: bool) -> Self {
        self.split_by_line = split;
        self
    }
}

#[async_trait]
impl DocumentLoader for TextLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        // Verify the file exists
        if !self.path.exists() {
            return Err(LoaderError::Other(format!(
                "text file does not exist: {}",
                self.path.display()
            )));
        }

        // Read the file content. 0.26.0 (MEDIUM): was an unbounded sync
        // `read_to_string` — a huge text file was loaded whole into memory with
        // no limit. Use the shared bounded read so all plain-text loaders respect
        // one consistent 256 MiB cap (matches json/docx/pdf policy).
        let content = super::bounded_read_utf8(&self.path, super::MAX_LOCAL_FILE_BYTES).await?;

        if self.split_by_line {
            // FA-37: enumerate the physical source lines before filtering blank
            // ones, so `line_number` matches the file (and agrees with
            // `load_stream`, which counts every line it reads).
            let documents = content
                .lines()
                .enumerate()
                .filter(|(_, line)| !line.trim().is_empty())
                .map(|(idx, line)| {
                    let mut doc = Document::new(line.to_string());
                    doc = doc.with_metadata("source".to_string(), self.path.display().to_string());
                    doc = doc.with_metadata("format".to_string(), "text".to_string());
                    doc = doc.with_metadata("line_number".to_string(), (idx + 1).to_string());
                    doc
                })
                .collect();

            Ok(documents)
        } else {
            // Treat the entire file as one document
            let mut document = Document::new(content);
            document =
                document.with_metadata("source".to_string(), self.path.display().to_string());
            document = document.with_metadata("format".to_string(), "text".to_string());

            Ok(vec![document])
        }
    }

    /// Streams the file incrementally (RAG-04).
    ///
    /// With `split_by_line` each non-empty line is emitted as it is read. In
    /// paragraph mode (the default) blank lines delimit chunks, so a document is
    /// emitted as soon as its paragraph ends rather than after the whole file
    /// has been buffered. The shared 256 MiB local-file bound is enforced as
    /// bytes accumulate; exceeding it yields one error item and ends the stream.
    ///
    /// Every document carries the same `source` / `format` metadata as
    /// [`Self::load`], plus `line_number` for the first line of the chunk.
    async fn load_stream(&self) -> Result<DocumentStream, RetrieverError> {
        if !self.path.exists() {
            return Err(LoaderError::Other(format!(
                "text file does not exist: {}",
                self.path.display()
            ))
            .into());
        }

        let file = tokio::fs::File::open(&self.path)
            .await
            .map_err(LoaderError::from)?;
        let reader = tokio::io::BufReader::new(file);

        struct StreamState {
            reader: tokio::io::BufReader<tokio::fs::File>,
            source: String,
            split_by_line: bool,
            line_number: usize,
            bytes_read: usize,
            paragraph: String,
            paragraph_start_line: usize,
            done: bool,
        }

        let state = StreamState {
            reader,
            source: self.path.display().to_string(),
            split_by_line: self.split_by_line,
            line_number: 0,
            bytes_read: 0,
            paragraph: String::new(),
            paragraph_start_line: 0,
            done: false,
        };

        let stream = futures_util::stream::unfold(state, |mut state| async move {
            if state.done {
                return None;
            }

            loop {
                let mut line = String::new();
                match state.reader.read_line(&mut line).await {
                    Ok(0) => {
                        // EOF — flush a trailing paragraph in paragraph mode.
                        state.done = true;
                        if !state.split_by_line && !state.paragraph.trim().is_empty() {
                            let doc = paragraph_document(
                                &state.source,
                                state.paragraph_start_line,
                                std::mem::take(&mut state.paragraph),
                            );
                            return Some((Ok(doc), state));
                        }
                        return None;
                    }
                    Ok(n) => {
                        state.bytes_read += n;
                        if state.bytes_read > super::MAX_LOCAL_FILE_BYTES {
                            state.done = true;
                            return Some((
                                Err(LoaderError::Other(format!(
                                    "file exceeds size bound of {} bytes: {}",
                                    super::MAX_LOCAL_FILE_BYTES,
                                    state.source
                                ))
                                .into()),
                                state,
                            ));
                        }

                        state.line_number += 1;
                        let content = line.trim_end_matches(['\n', '\r']);

                        if state.split_by_line {
                            if content.trim().is_empty() {
                                continue;
                            }
                            let doc = Document::new(content.to_string())
                                .with_metadata("source", state.source.clone())
                                .with_metadata("format", "text")
                                .with_metadata("line_number", state.line_number.to_string());
                            return Some((Ok(doc), state));
                        }

                        // Paragraph mode: a blank line ends the pending chunk.
                        if content.trim().is_empty() {
                            if state.paragraph.trim().is_empty() {
                                continue;
                            }
                            let doc = paragraph_document(
                                &state.source,
                                state.paragraph_start_line,
                                std::mem::take(&mut state.paragraph),
                            );
                            return Some((Ok(doc), state));
                        }

                        if state.paragraph.is_empty() {
                            state.paragraph_start_line = state.line_number;
                        } else {
                            state.paragraph.push('\n');
                        }
                        state.paragraph.push_str(content);
                    }
                    Err(e) => {
                        state.done = true;
                        return Some((Err(RetrieverError::from(LoaderError::IoError(e))), state));
                    }
                }
            }
        });

        Ok(Box::pin(stream))
    }
}

/// Builds a paragraph document with the loader's standard metadata.
fn paragraph_document(source: &str, start_line: usize, content: String) -> Document {
    Document::new(content)
        .with_metadata("source", source.to_string())
        .with_metadata("format", "text")
        .with_metadata("line_number", start_line.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[tokio::test]
    async fn test_text_loader_nonexistent() {
        let loader = TextLoader::new("./nonexistent.txt");
        let result = loader.load().await;

        assert!(result.is_err());
        match result.unwrap_err() {
            LoaderError::Other(msg) => assert!(msg.contains("does not exist")),
            _ => panic!("Expected Other error"),
        }
    }

    #[tokio::test]
    async fn test_text_loader_single_document() {
        let mut temp_file = NamedTempFile::new().unwrap();
        write!(temp_file, "Hello, World!\nThis is a test.").unwrap();

        let loader = TextLoader::new(temp_file.path());
        let result = loader.load().await;

        assert!(result.is_ok());
        let docs = result.unwrap();
        assert_eq!(docs.len(), 1);
        assert!(docs[0].content.contains("Hello, World!"));
        assert_eq!(
            docs[0].metadata.get("format"),
            Some(&serde_json::Value::String("text".to_string()))
        );
    }

    #[tokio::test]
    async fn test_text_loader_split_by_line() {
        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "Line 1").unwrap();
        writeln!(temp_file, "Line 2").unwrap();
        writeln!(temp_file, "Line 3").unwrap();

        let loader = TextLoader::new_with_line_split(temp_file.path());
        let result = loader.load().await;

        assert!(result.is_ok());
        let docs = result.unwrap();
        assert_eq!(docs.len(), 3);
        assert_eq!(docs[0].content, "Line 1");
        assert_eq!(
            docs[0].metadata.get("line_number"),
            Some(&serde_json::Value::String("1".to_string()))
        );
    }

    #[tokio::test]
    async fn test_text_loader_skip_empty_lines() {
        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "Line 1").unwrap();
        writeln!(temp_file).unwrap();
        writeln!(temp_file, "   ").unwrap();
        writeln!(temp_file, "Line 2").unwrap();

        let loader = TextLoader::new_with_line_split(temp_file.path());
        let result = loader.load().await;

        assert!(result.is_ok());
        let docs = result.unwrap();
        assert_eq!(docs.len(), 2); // empty lines are skipped
    }

    /// FA-37: `line_number` is the physical source line, blank lines included,
    /// and line-split `load` agrees with streaming `load_stream`.
    #[tokio::test]
    async fn test_text_loader_line_numbers_count_physical_lines() {
        use futures_util::StreamExt;

        let mut temp_file = NamedTempFile::new().unwrap();
        writeln!(temp_file, "Line 1").unwrap();
        writeln!(temp_file).unwrap();
        writeln!(temp_file, "   ").unwrap();
        writeln!(temp_file, "Line 2").unwrap();

        let loader = TextLoader::new_with_line_split(temp_file.path());
        let docs = loader.load().await.unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(
            docs[1].metadata.get("line_number"),
            Some(&serde_json::Value::String("4".to_string())),
            "second content line is physical line 4"
        );

        let stream = loader.load_stream().await.unwrap();
        let streamed: Vec<_> = stream.collect().await;
        assert_eq!(streamed.len(), 2);
        assert_eq!(
            streamed[1].as_ref().unwrap().metadata.get("line_number"),
            Some(&serde_json::Value::String("4".to_string())),
            "streaming line numbers must agree with line-split loading"
        );
    }
}
