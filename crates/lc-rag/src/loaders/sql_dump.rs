//! SQL dump loader (B3).
//!
//! Reads a `.sql` dump, drops `--` / `/* ... */` comments (without touching
//! quoted literals), splits on statement terminators outside quotes, and emits
//! one [`Document`] per relevant statement. By default only schema/data
//! statements are kept (`CREATE`, `INSERT`, `ALTER`, `REPLACE`, `UPDATE`);
//! session noise such as `SET`, `BEGIN`, `COMMIT` is skipped. Use
//! [`SqlDumpLoader::include_all`] to keep everything.

use async_trait::async_trait;

use super::{bounded_read_bytes, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

const DEFAULT_KINDS: [&str; 5] = ["CREATE", "INSERT", "ALTER", "REPLACE", "UPDATE"];

/// SQL dump loader.
pub struct SqlDumpLoader {
    path: String,
    kinds: Vec<String>,
}

impl SqlDumpLoader {
    /// Creates a loader with the default statement filter.
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            kinds: DEFAULT_KINDS.iter().map(|kind| kind.to_string()).collect(),
        }
    }

    /// Restricts the loader to the given leading keywords (uppercase).
    pub fn with_kinds<I, S>(mut self, kinds: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.kinds = kinds
            .into_iter()
            .map(|kind| kind.into().to_ascii_uppercase())
            .collect();
        self
    }

    /// Keeps every statement (comments are still stripped).
    pub fn include_all(mut self) -> Self {
        self.kinds.clear();
        self
    }
}

/// Removes comments and splits on `;`, respecting `'`, `"` and backtick quotes.
/// Doubled quotes and MySQL-style backslash escapes (`\'`, `\"`, `\\`) inside
/// `'`/`"` literals are both treated as escaped characters.
fn split_statements(sql: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = sql.chars().peekable();

    while let Some(ch) = chars.next() {
        if let Some(active) = quote {
            current.push(ch);
            // FA-159: MySQL-style literals use backslash escapes (`\'`, `\"`,
            // `\\`). Consume the escaped character so a quote (or a second
            // backslash) inside the literal cannot close the quoted region.
            // Backticks are identifiers and only use doubled-quote escaping.
            if ch == '\\' && (active == '\'' || active == '"') {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
                continue;
            }
            if ch == active {
                if chars.peek() == Some(&active) {
                    // Doubled quote = escaped quote inside a literal.
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                } else {
                    quote = None;
                }
            }
            continue;
        }

        match ch {
            '\'' | '"' | '`' => {
                quote = Some(ch);
                current.push(ch);
            }
            '-' if chars.peek() == Some(&'-') => {
                chars.next();
                for next in chars.by_ref() {
                    if next == '\n' {
                        current.push('\n');
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut previous = '\0';
                for next in chars.by_ref() {
                    if previous == '*' && next == '/' {
                        break;
                    }
                    previous = next;
                }
                current.push(' ');
            }
            ';' => {
                let statement = current.trim().to_string();
                if !statement.is_empty() {
                    statements.push(statement);
                }
                current.clear();
            }
            _ => current.push(ch),
        }
    }

    let tail = current.trim();
    if !tail.is_empty() {
        statements.push(tail.to_string());
    }
    statements
}

fn statement_kind(statement: &str) -> String {
    statement
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_uppercase()
}

fn parse_dump(sql: &str, source: &str, kinds: &[String]) -> Vec<Document> {
    split_statements(sql)
        .into_iter()
        .filter(|statement| {
            kinds.is_empty() || kinds.iter().any(|kind| statement_kind(statement) == *kind)
        })
        .enumerate()
        .map(|(index, statement)| {
            let kind = statement_kind(&statement);
            Document::new(statement)
                // FA-100: include the source so two dumps with the same
                // statement positions do not overwrite each other.
                .with_id(super::source_document_id("sql", source, &index.to_string()))
                .with_metadata("source", source.to_string())
                .with_metadata("kind", kind)
                .with_metadata("statement", index)
        })
        .collect()
}

#[async_trait]
impl DocumentLoader for SqlDumpLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let path = std::path::PathBuf::from(&self.path);
        let bytes = bounded_read_bytes(&path, super::MAX_LOCAL_FILE_BYTES).await?;
        let sql = String::from_utf8_lossy(&bytes).into_owned();
        let source = self.path.clone();
        let kinds = self.kinds.clone();
        tokio::task::spawn_blocking(move || parse_dump(&sql, &source, &kinds))
            .await
            .map_err(|error| LoaderError::Other(format!("SQL dump parsing task failed: {error}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_around_quoted_semicolons_and_comments() {
        let sql = "-- schema\nCREATE TABLE users (id INT);\n\
                   INSERT INTO users VALUES ('a;b', 'it''s'); -- trailing\n\
                   /* block ; comment */ SET NAMES utf8;\n\
                   COMMIT;";
        let statements = split_statements(sql);
        assert_eq!(statements.len(), 4);
        assert!(statements[0].starts_with("CREATE TABLE"));
        assert!(statements[1].contains("'a;b'"));
        assert!(statements[1].contains("'it''s'"));
        assert!(statements[2].starts_with("SET NAMES"));
        assert!(statements[3].starts_with("COMMIT"));
    }

    #[test]
    fn splits_around_backslash_escaped_quotes() {
        // FA-159: the `\'` must not close the literal, so the embedded
        // semicolon stays inside the INSERT statement.
        let sql = r"INSERT INTO t VALUES ('a\';b');CREATE TABLE t (id INT);";
        let statements = split_statements(sql);
        assert_eq!(statements.len(), 2, "{statements:?}");
        assert!(statements[0].contains(r"'a\';b'"), "{:?}", statements[0]);
        assert!(statements[1].starts_with("CREATE TABLE"));
    }

    #[test]
    fn handles_backslash_escaped_backslash_and_quote() {
        // `\\` is an escaped backslash (does not escape the next character);
        // `\"` inside a single-quoted literal stays in the literal.
        let sql = r#"INSERT INTO t VALUES ('a\\b;c', 'd\"e');SELECT 1;"#;
        let statements = split_statements(sql);
        assert_eq!(statements.len(), 2, "{statements:?}");
        assert!(statements[0].contains("'a\\\\b;c'"), "{:?}", statements[0]);
        assert!(statements[0].contains(r#"'d\"e'"#), "{:?}", statements[0]);
        assert!(statements[1].starts_with("SELECT"));
    }

    #[tokio::test]
    async fn keeps_schema_and_data_statements_by_default() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dump.sql");
        std::fs::write(
            &path,
            "SET NAMES utf8;\nCREATE TABLE t (id INT);\nINSERT INTO t VALUES (1);\nCOMMIT;\n",
        )
        .unwrap();

        let documents = SqlDumpLoader::new(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
        assert_eq!(documents[0].metadata["kind"], "CREATE");
        assert_eq!(documents[1].metadata["kind"], "INSERT");
        // FA-100: the source file is part of the deterministic id.
        assert!(
            documents[0]
                .id
                .as_deref()
                .is_some_and(|id| id.contains("dump.sql")),
            "id should include the source: {:?}",
            documents[0].id
        );
    }

    #[tokio::test]
    async fn include_all_keeps_session_statements() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dump.sql");
        std::fs::write(&path, "SET NAMES utf8;\nCREATE TABLE t (id INT);\n").unwrap();

        let documents = SqlDumpLoader::new(path.to_string_lossy().to_string())
            .include_all()
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
        assert_eq!(documents[0].metadata["kind"], "SET");
    }
}
