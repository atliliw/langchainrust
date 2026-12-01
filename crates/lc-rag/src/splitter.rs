// src/retrieval/splitter.rs
//! Text splitter implementation
//!
//! Splits long documents into smaller chunks for easier processing and retrieval.
//! The `TextSplitter` trait and `RecursiveCharacterSplitter` have moved to the lc-shared crate;
//! a re-export is kept here for backward compatibility.

// Re-export shared splitter types from lc-shared
pub use lc_shared::splitter::{ChunkSpan, RecursiveCharacterSplitter, TextSplitter};

/// Approximate token splitter.
///
/// A token is approximated by a whitespace-delimited word, which keeps the
/// splitter deterministic and dependency-free. It is *not* a model tokenizer:
/// use it when a word-count budget is good enough and exact BPE accounting is
/// not required. CJK text without whitespace is treated as one token per
/// contiguous run; pair it with a character splitter for such corpora.
pub struct TokenSplitter {
    /// Maximum tokens per chunk.
    chunk_size: usize,
    /// Tokens repeated from the previous chunk.
    chunk_overlap: usize,
}

impl TokenSplitter {
    /// Creates a token splitter.
    ///
    /// `chunk_size` is clamped to at least 1 and `chunk_overlap` to
    /// `[0, chunk_size - 1]`, so the splitter always advances.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
        let chunk_size = chunk_size.max(1);
        Self {
            chunk_size,
            chunk_overlap: chunk_overlap.min(chunk_size.saturating_sub(1)),
        }
    }
}

impl TextSplitter for TokenSplitter {
    fn split_text(&self, text: &str) -> Vec<String> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        if tokens.is_empty() {
            return Vec::new();
        }

        let step = self.chunk_size - self.chunk_overlap;
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < tokens.len() {
            let end = (start + self.chunk_size).min(tokens.len());
            chunks.push(tokens[start..end].join(" "));
            if end == tokens.len() {
                break;
            }
            start += step;
        }
        chunks
    }
}

/// Markdown section splitter.
///
/// Splits on ATX headings (`#`, `##`, …) up to a configurable level and keeps
/// each heading inside its own section, so chunks remain self-describing
/// ("## Install\n…"). Content before the first heading is emitted as its own
/// chunk.
pub struct MarkdownHeaderSplitter {
    /// Deepest heading level treated as a section boundary (1-based).
    max_level: usize,
}

impl Default for MarkdownHeaderSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkdownHeaderSplitter {
    /// Creates a splitter that breaks on `#`, `##` and `###` headings.
    pub fn new() -> Self {
        Self { max_level: 3 }
    }

    /// Sets the deepest heading level treated as a boundary (clamped to 1..=6).
    pub fn with_max_level(mut self, max_level: usize) -> Self {
        self.max_level = max_level.clamp(1, 6);
        self
    }

    /// Returns the heading level of `line`, or `None` when it is not an ATX
    /// heading (a `#` run followed by a space or end of line) within range.
    fn heading_level(&self, line: &str) -> Option<usize> {
        let level = line.chars().take_while(|c| *c == '#').count();
        if level == 0 || level > self.max_level || level > 6 {
            return None;
        }
        let rest = &line[level..];
        (rest.is_empty() || rest.starts_with(' ')).then_some(level)
    }
}

impl TextSplitter for MarkdownHeaderSplitter {
    fn split_text(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut current = String::new();

        for line in text.lines() {
            if self.heading_level(line).is_some() && !current.trim().is_empty() {
                chunks.push(current.trim_end().to_string());
                current.clear();
            }
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line);
        }

        if !current.trim().is_empty() {
            chunks.push(current.trim_end().to_string());
        }
        chunks
    }
}

/// Language-aware code splitter.
///
/// Groups whole lines up to `chunk_size` characters and prefers to break before
/// a top-level declaration (`fn`, `class`, `func`, …), so functions/classes are
/// not cut in half when they fit the budget. Lines longer than `chunk_size` are
/// hard-split at character boundaries. The language is a hint only; an unknown
/// language falls back to size-based line grouping.
pub struct CodeSplitter {
    /// Maximum characters per chunk.
    chunk_size: usize,
    /// Characters repeated from the previous chunk.
    chunk_overlap: usize,
    language: String,
}

impl CodeSplitter {
    /// Creates a code splitter with size-based grouping.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
        let chunk_size = chunk_size.max(1);
        Self {
            chunk_size,
            chunk_overlap: chunk_overlap.min(chunk_size.saturating_sub(1)),
            language: String::new(),
        }
    }

    /// Sets the language hint (`rust`, `python`, `javascript`, `typescript`,
    /// `go`, `java`, …). Case-insensitive.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = language.into().to_ascii_lowercase();
        self
    }

    /// Whether `line` starts a top-level declaration for the configured
    /// language. Indented lines are never top-level.
    fn is_declaration(&self, line: &str) -> bool {
        if line.is_empty() || line.starts_with(' ') || line.starts_with('\t') {
            return false;
        }
        let prefixes: &[&str] = match self.language.as_str() {
            "rust" => &[
                "fn ",
                "pub fn ",
                "async fn ",
                "pub async fn ",
                "impl ",
                "impl<",
                "struct ",
                "pub struct ",
                "enum ",
                "pub enum ",
                "trait ",
                "pub trait ",
                "mod ",
                "pub mod ",
                "macro_rules!",
            ],
            "python" => &["def ", "async def ", "class ", "@"],
            "javascript" | "js" => &[
                "function ",
                "async function ",
                "class ",
                "export ",
                "const ",
                "let ",
                "var ",
            ],
            "typescript" | "ts" => &[
                "function ",
                "async function ",
                "class ",
                "export ",
                "interface ",
                "type ",
                "const ",
                "let ",
            ],
            "go" => &["func ", "type ", "package ", "import "],
            "java" | "csharp" | "c#" => &[
                "public ",
                "private ",
                "protected ",
                "class ",
                "interface ",
                "enum ",
            ],
            _ => &[],
        };
        prefixes.iter().any(|prefix| line.starts_with(prefix))
    }
}

impl TextSplitter for CodeSplitter {
    fn split_text(&self, text: &str) -> Vec<String> {
        if text.trim().is_empty() {
            return Vec::new();
        }

        let mut chunks: Vec<String> = Vec::new();
        let mut current = String::new();

        for line in text.lines() {
            // Hard-split a single overlong line so `chunk_size` stays an upper bound.
            if line.chars().count() > self.chunk_size {
                if !current.trim().is_empty() {
                    chunks.push(current.trim_end().to_string());
                    current.clear();
                }
                let chars: Vec<char> = line.chars().collect();
                for part in chars.chunks(self.chunk_size) {
                    chunks.push(part.iter().collect());
                }
                continue;
            }

            let added = if current.is_empty() {
                line.chars().count()
            } else {
                line.chars().count() + 1
            };
            let over_budget = current.chars().count() + added > self.chunk_size;
            // Break before a declaration if the current chunk already holds a
            // complete-looking block; otherwise keep grouping lines.
            let declaration_boundary = !current.trim().is_empty()
                && self.is_declaration(line)
                && current.trim_end().ends_with(['}', ';']);

            if over_budget || declaration_boundary {
                let flushed = current.trim_end().to_string();
                let tail = tail_chars(&flushed, self.chunk_overlap);
                if !flushed.trim().is_empty() {
                    chunks.push(flushed);
                }
                current = tail;
                if !current.is_empty() {
                    current.push('\n');
                }
            } else if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line);
        }

        if !current.trim().is_empty() {
            chunks.push(current.trim_end().to_string());
        }
        chunks
    }
}

/// Returns the last `n` characters of `s` (char-safe).
fn tail_chars(s: &str, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    let count = s.chars().count();
    s.chars().skip(count.saturating_sub(n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_shared::document::Document;

    #[test]
    fn test_recursive_splitter() {
        let splitter = RecursiveCharacterSplitter::new(50, 10);

        let text = "This is a sentence. This is another sentence. And a third one.";
        let chunks = splitter.split_text(text);

        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(chunk.len() <= 60); // allow some slack
        }
    }

    #[test]
    fn test_split_document() {
        let splitter = RecursiveCharacterSplitter::new(100, 20);

        let doc = Document::new("First paragraph.\n\nSecond paragraph.\n\nThird paragraph.")
            .with_metadata("source", "test");

        let chunks = splitter.split_document(&doc);

        assert!(!chunks.is_empty());
        for (i, chunk) in chunks.iter().enumerate() {
            assert!(chunk.metadata.contains_key("chunk"));
            assert_eq!(
                chunk.metadata.get("chunk"),
                Some(&serde_json::Value::String(i.to_string()))
            );
            assert_eq!(
                chunk.metadata.get("source"),
                Some(&serde_json::Value::String("test".to_string()))
            );
        }
    }

    #[test]
    fn test_empty_text() {
        let splitter = RecursiveCharacterSplitter::new(100, 20);
        let chunks = splitter.split_text("");
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_small_text() {
        let splitter = RecursiveCharacterSplitter::new(1000, 200);
        let text = "Short text";
        let chunks = splitter.split_text(text);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "Short text");
    }
}
