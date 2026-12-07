//! SQL tool (read-only, SQLite, supports bind parameters)

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

use lc_core::tools::ToolError;
use lc_core::BaseTool;

/// Hard cap on rows a single SELECT may materialize (F-33). An LLM-generated query over a large
/// table is otherwise materialized in full — a DoS vector. Exceeded → the query errors instead.
const MAX_RESULT_ROWS: usize = 1_000;

/// Hard cap on bytes a single SELECT result set may carry (F-33). Guards one wide / verbose row
/// granting a huge allocation even while staying under `MAX_RESULT_ROWS`.
const MAX_RESULT_BYTES: usize = 1_000_000; // 1 MiB

/// SQL query tool (read-only SELECT, table whitelist)
pub struct SQLTool {
    conn: Mutex<rusqlite::Connection>,
    allowed_tables: Vec<String>,
}

impl SQLTool {
    /// Creates a new SQL tool over the SQLite database at `path`.
    pub fn new(path: &str) -> Result<Self, ToolError> {
        let conn = rusqlite::Connection::open(path)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        Ok(Self {
            conn: Mutex::new(conn),
            allowed_tables: Vec::new(),
        })
    }

    /// Restricts queries to the given whitelist of table names.
    pub fn with_allowed_tables(mut self, tables: Vec<String>) -> Self {
        self.allowed_tables = tables;
        self
    }

    /// Execute a SELECT query (read-only, without bind parameters).
    pub fn execute(&self, sql: &str) -> Result<Vec<HashMap<String, String>>, ToolError> {
        self.execute_parameterized(sql, &[])
    }

    /// Execute a SELECT query with bind parameters (read-only, single statement).
    ///
    /// Placeholders `?1` / `?2` ... in the SQL text are bound by position from `params` (Q5) —
    /// values are no longer spliced into the SQL as literals, so injected content only matches
    /// as a literal value and cannot become a new statement.
    /// Validation rules match `execute`: only a single SELECT is allowed; multi-statements,
    /// comments, and dangerous functions are rejected; an optional table whitelist applies.
    pub fn execute_parameterized(
        &self,
        sql: &str,
        params: &[rusqlite::types::Value],
    ) -> Result<Vec<HashMap<String, String>>, ToolError> {
        let trimmed = sql.trim();

        if !trimmed.to_lowercase().starts_with("select") {
            return Err(ToolError::InvalidInput(
                "Only SELECT queries are allowed (read-only)".to_string(),
            ));
        }

        if trimmed.contains(';') {
            return Err(ToolError::InvalidInput(
                "Semicolons are not allowed in queries (single SELECT only)".to_string(),
            ));
        }

        if trimmed.contains("--") || trimmed.contains("/*") || trimmed.contains("*/") {
            return Err(ToolError::InvalidInput(
                "SQL comments are not allowed in queries".to_string(),
            ));
        }

        let lower = trimmed.to_lowercase();
        let dangerous_patterns = [
            // MySQL-flavored patterns (kept for defense-in-depth / cross-dialect hints).
            "into outfile",
            "into dumpfile",
            "load_file",
            "benchmark",
            "sleep",
            "waitfor",
            "exec",
            "execute",
            "xp_",
            "sp_",
            // SQLite-specific file-access / code-loading (this tool is SQLite, and
            // these were the dangerous ones the old MySQL-flavored list missed):
            // ```load_extension``` reads arbitrary local files / loads local code (RCE),
            // readfile()/writefile() read & write arbitrary paths, pragma can alter
            // schema. rusqlite disables load_extension by default (so base risk is low),
            // but the blacklist must not give false assurance. sqlite_master/sqlite_schema
            // introspection is also blocked to avoid leaking schema.
            "load_extension",
            "readfile(",
            "writefile(",
            "pragma",
            "sqlite_master",
            "sqlite_schema",
        ];
        for pattern in dangerous_patterns {
            if lower.contains(pattern) {
                return Err(ToolError::InvalidInput(format!(
                    "Potentially dangerous SQL pattern detected: '{}'",
                    pattern
                )));
            }
        }

        let conn = self
            .conn
            .lock()
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;

        if self.allowed_tables.is_empty() {
            return Self::run_query(&conn, sql, params);
        }

        // Enforce the whitelist inside SQLite itself. A regex over `FROM`/`JOIN`
        // misses quoted/bracketed/backticked identifiers and aliases, so
        // `FROM allowed JOIN "secret"` used to pass. The authorizer is invoked
        // for every table SQLite resolves while preparing the statement, so no
        // spelling variant can hide a read.
        let allowed_lower: Vec<String> = self
            .allowed_tables
            .iter()
            .map(|table| table.to_ascii_lowercase())
            .collect();
        let saw_table = Arc::new(AtomicBool::new(false));
        let denied_table: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        {
            let saw_table = Arc::clone(&saw_table);
            let denied_table = Arc::clone(&denied_table);
            conn.authorizer(Some(move |ctx: AuthContext<'_>| match ctx.action {
                AuthAction::Read { table_name, .. } => {
                    saw_table.store(true, Ordering::SeqCst);
                    if allowed_lower
                        .iter()
                        .any(|allowed| table_name.eq_ignore_ascii_case(allowed))
                    {
                        Authorization::Allow
                    } else {
                        *denied_table.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(table_name.to_string());
                        Authorization::Deny
                    }
                }
                _ => Authorization::Allow,
            }));
        }

        let outcome = Self::run_query(&conn, sql, params);
        conn.authorizer(None::<fn(AuthContext<'_>) -> Authorization>);

        let rows = match outcome {
            Ok(rows) => rows,
            Err(error) => {
                let denied = denied_table
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(table) = denied {
                    return Err(ToolError::InvalidInput(format!(
                        "Table '{}' is not in the allowed list. Allowed: {:?}",
                        table, self.allowed_tables
                    )));
                }
                return Err(error);
            }
        };

        if !saw_table.load(Ordering::SeqCst) {
            return Err(ToolError::InvalidInput(
                "SQL does not reference any table. At least one table must be specified."
                    .to_string(),
            ));
        }
        Ok(rows)
    }

    /// Prepares and materializes one SELECT under the row/byte caps.
    fn run_query(
        conn: &rusqlite::Connection,
        sql: &str,
        params: &[rusqlite::types::Value],
    ) -> Result<Vec<HashMap<String, String>>, ToolError> {
        let mut stmt = conn
            .prepare(sql)
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        let col_names: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let rows = stmt
            .query_map(rusqlite::params_from_iter(params.iter()), |row| {
                let mut m = HashMap::new();
                for (i, col) in col_names.iter().enumerate() {
                    // Read the native SQLite value, then render it losslessly to a
                    // string. Fetching `Option<String>` silently turned INTEGER / REAL
                    // / BLOB columns into an empty string (numeric data vanished).
                    let value: rusqlite::types::Value = row.get(i)?;
                    m.insert(col.clone(), value_to_string(&value));
                }
                Ok(m)
            })
            .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
        // F-33 (MED): materializing a full query result unbounded would let an LLM-generated
        // SELECT over a large table become a DoS (huge row count / row bytes). Enforce hard row
        // and byte caps; stop and error on exceed instead of silently truncating.
        let mut result = Vec::new();
        let mut total_bytes = 0usize;
        for r in rows {
            let row = r.map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
            let row_bytes: usize = row.values().map(|v| v.len()).sum();
            if result.len() + 1 > MAX_RESULT_ROWS || total_bytes + row_bytes > MAX_RESULT_BYTES {
                return Err(ToolError::ExecutionFailed(format!(
                    "Query result exceeds limits (max {} rows / {} bytes)",
                    MAX_RESULT_ROWS, MAX_RESULT_BYTES
                )));
            }
            total_bytes += row_bytes;
            result.push(row);
        }
        Ok(result)
    }
}

#[async_trait]
impl BaseTool for SQLTool {
    fn name(&self) -> &str {
        "sql_query"
    }

    fn description(&self) -> &str {
        "Execute SQL SELECT queries (read-only). Input: SQL string."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let (sql, params) = parse_sql_input(&input)?;
        let rows = self.execute_parameterized(&sql, &params)?;
        serde_json::to_string(&rows).map_err(|e| ToolError::ExecutionFailed(e.to_string()))
    }
}

/// Renders a native SQLite [`rusqlite::types::Value`] into a string without
/// data loss. This is what the tool previously failed to do for non-text
/// columns (see B1 in the framework code review): fetching as `Option<String>`
/// turned every INTEGER / REAL / BLOB cell into an empty string, silently
/// dropping numeric result data. Blobs are shown as a lossy UTF-8 attempt so
/// the caller still sees *something* rather than a blank cell; the raw bytes
/// are intentionally not base64-encoded here to keep the JSON output compact.
fn value_to_string(value: &rusqlite::types::Value) -> String {
    match value {
        rusqlite::types::Value::Null => String::new(),
        rusqlite::types::Value::Integer(i) => i.to_string(),
        rusqlite::types::Value::Real(f) => f.to_string(),
        rusqlite::types::Value::Text(s) => s.clone(),
        rusqlite::types::Value::Blob(b) => String::from_utf8_lossy(b).into_owned(),
    }
}

/// Parses the tool input: prefers `{"sql": "...", "params": [...]}` (parameterized, Q5),
/// otherwise treats the whole input as plain SQL text (compatible with the old interface).
fn parse_sql_input(input: &str) -> Result<(String, Vec<rusqlite::types::Value>), ToolError> {
    if input.trim_start().starts_with('{') {
        let json: serde_json::Value = serde_json::from_str(input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse error: {}", e)))?;
        let sql = json
            .get("sql")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                ToolError::InvalidInput("JSON input must have a 'sql' string field".to_string())
            })?
            .to_string();
        let params = json
            .get("params")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(json_to_sql_value).collect())
            .unwrap_or_default();
        Ok((sql, params))
    } else {
        Ok((input.to_string(), Vec::new()))
    }
}

/// Converts a JSON value into an SQL bind parameter: null → NULL, bool → 0/1,
/// number → Integer/Real, string → Text, any other compound value → NULL.
fn json_to_sql_value(v: &serde_json::Value) -> rusqlite::types::Value {
    use rusqlite::types::Value as SqlValue;
    match v {
        serde_json::Value::Null => SqlValue::Null,
        serde_json::Value::Bool(b) => SqlValue::Integer(*b as i64),
        serde_json::Value::Number(n) => n
            .as_i64()
            .map(SqlValue::Integer)
            .or_else(|| n.as_f64().map(SqlValue::Real))
            .unwrap_or(SqlValue::Null),
        serde_json::Value::String(s) => SqlValue::Text(s.clone()),
        _ => SqlValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_with_data() -> SQLTool {
        let tool = SQLTool::new(":memory:").unwrap();
        {
            let conn = tool.conn.lock().unwrap_or_else(|e| e.into_inner());
            conn.execute("CREATE TABLE users (id INTEGER, name TEXT)", [])
                .unwrap();
            conn.execute("INSERT INTO users VALUES (1, 'Alice')", [])
                .unwrap();
            conn.execute("INSERT INTO users VALUES (2, 'Bob')", [])
                .unwrap();
            // The orders table is used by the multi-table JOIN whitelist tests (its earlier
            // absence made prepare fail with "no such table", but the SQL tests were gated
            // behind a feature so they never ran by default and stayed dormant).
            conn.execute("CREATE TABLE orders (id INTEGER, user_id INTEGER)", [])
                .unwrap();
            conn.execute("INSERT INTO orders VALUES (1, 1)", [])
                .unwrap();
        }
        tool
    }

    #[test]
    fn test_select() {
        let tool = tool_with_data();
        let rows = tool.execute("SELECT * FROM users").unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].get("name"), Some(&"Alice".to_string()));
    }

    #[test]
    fn test_non_select_rejected() {
        let tool = tool_with_data();
        assert!(tool.execute("DROP TABLE users").is_err());
        assert!(tool.execute("INSERT INTO users VALUES (3, 'Eve')").is_err());
    }

    #[test]
    fn test_allowed_tables_exact_match() {
        let tool = tool_with_data().with_allowed_tables(vec!["users".to_string()]);
        assert!(tool.execute("SELECT * FROM users").is_ok());
        assert!(tool.execute("SELECT * FROM users2").is_err());
    }

    #[test]
    fn test_allowed_tables_blocks_unknown() {
        let tool = tool_with_data().with_allowed_tables(vec!["orders".to_string()]);
        assert!(tool.execute("SELECT * FROM users").is_err());
    }

    /// FA-51 regression: the exact quoted-identifier bypass from the audit.
    #[test]
    fn quoted_join_bypass_is_rejected() {
        let tool = SQLTool::new(":memory:").unwrap();
        {
            let conn = tool.conn.lock().unwrap_or_else(|e| e.into_inner());
            conn.execute("CREATE TABLE allowed (id INTEGER)", [])
                .unwrap();
            conn.execute("CREATE TABLE secret (id INTEGER)", [])
                .unwrap();
            conn.execute("INSERT INTO secret VALUES (1)", []).unwrap();
        }
        let tool = tool.with_allowed_tables(vec!["allowed".to_string()]);
        let error = tool
            .execute(r#"SELECT * FROM allowed JOIN "secret" ON 1=1"#)
            .expect_err("quoted table bypassed the whitelist");
        assert!(error.to_string().contains("secret"), "got: {error}");
    }

    #[test]
    fn test_allowed_tables_with_join() {
        let tool =
            tool_with_data().with_allowed_tables(vec!["users".to_string(), "orders".to_string()]);
        assert!(tool
            .execute("SELECT * FROM users JOIN orders ON users.id = orders.user_id")
            .is_ok());
    }

    /// FA-51: quoted/bracketed/backticked identifiers and aliases must not slip
    /// past the whitelist. The authorizer sees the resolved table name.
    #[test]
    fn test_allowed_tables_rejects_quoted_bypass() {
        let tool = tool_with_data().with_allowed_tables(vec!["users".to_string()]);
        for sql in [
            "SELECT * FROM users JOIN \"orders\" ON 1=1",
            "SELECT * FROM users JOIN [orders] ON 1=1",
            "SELECT * FROM users JOIN `orders` ON 1=1",
            "SELECT * FROM users AS u JOIN orders AS o ON 1=1",
            "SELECT * FROM \"orders\"",
        ] {
            assert!(
                tool.execute(sql).is_err(),
                "whitelist bypass was allowed: {sql}"
            );
        }
        // The quoted spelling of an ALLOWED table still works.
        assert!(tool.execute("SELECT * FROM \"users\"").is_ok());
    }

    #[test]
    fn test_allowed_tables_blocks_partial_join() {
        let tool = tool_with_data().with_allowed_tables(vec!["users".to_string()]);
        assert!(tool
            .execute("SELECT * FROM users JOIN orders ON users.id = orders.user_id")
            .is_err());
    }

    #[test]
    fn test_semicolon_rejected() {
        let tool = tool_with_data();
        assert!(tool
            .execute("SELECT * FROM users; DROP TABLE users")
            .is_err());
    }

    #[test]
    fn test_sql_comments_rejected() {
        let tool = tool_with_data();
        assert!(tool.execute("SELECT * FROM users -- comment").is_err());
        assert!(tool
            .execute("SELECT * FROM users /* block comment */")
            .is_err());
    }

    #[test]
    fn test_dangerous_patterns_rejected() {
        let tool = tool_with_data();
        assert!(tool.execute("SELECT sleep(1) FROM users").is_err());
        assert!(tool.execute("SELECT benchmark(1, 1) FROM users").is_err());
    }

    /// S2: SQLite-specific file-access / code-loading functions must be rejected,
    /// not just the old MySQL-flavored list.
    #[test]
    fn test_sqlite_dangerous_functions_rejected() {
        let tool = tool_with_data();
        assert!(tool.execute("SELECT load_extension('evil.so')").is_err());
        assert!(tool
            .execute("SELECT load_extension('/etc/passwd')")
            .is_err());
        assert!(tool.execute("SELECT readfile('/etc/passwd')").is_err());
        assert!(tool.execute("SELECT writefile('/tmp/owned', 'x')").is_err());
        assert!(tool.execute("PRAGMA writable_schema").is_err());
        assert!(tool.execute("SELECT * FROM sqlite_master").is_err());
        assert!(tool.execute("SELECT * FROM sqlite_schema").is_err());
    }

    /// F-33: a SELECT that would exceed the hard row cap must error (not materialize unbounded).
    #[test]
    fn test_result_row_limit_enforced() {
        let tool = SQLTool::new(":memory:").unwrap();
        {
            let conn = tool.conn.lock().unwrap_or_else(|e| e.into_inner());
            conn.execute("CREATE TABLE big (id INTEGER)", []).unwrap();
            // One past the cap so a plain SELECT would blow it.
            for i in 0..(MAX_RESULT_ROWS + 1) {
                conn.execute("INSERT INTO big VALUES (?1)", [i]).unwrap();
            }
        }
        match tool.execute("SELECT * FROM big") {
            Err(ToolError::ExecutionFailed(msg)) => {
                assert!(
                    msg.contains("exceeds limits"),
                    "expected a limits error, got: {msg}"
                );
            }
            other => panic!("expected ExecutionFailed limit error, got: {:?}", other),
        }
    }

    /// Q5: bind parameters take effect by position.
    #[test]
    fn test_parameterized_query() {
        let tool = tool_with_data();
        let rows = tool
            .execute_parameterized(
                "SELECT * FROM users WHERE name = ?1",
                &[rusqlite::types::Value::Text("Alice".to_string())],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get("name"), Some(&"Alice".to_string()));
    }

    /// Q5: even if a parameter value contains an injection snippet, it only matches
    /// as a literal value and cannot form a new statement.
    #[test]
    fn test_parameterized_prevents_injection() {
        let tool = tool_with_data();
        let rows = tool
            .execute_parameterized(
                "SELECT * FROM users WHERE name = ?1",
                &[rusqlite::types::Value::Text(
                    "Alice'; DROP TABLE users;--".to_string(),
                )],
            )
            .unwrap();
        assert!(rows.is_empty(), "注入片段只应作为字面值匹配不到任何行");

        // The table still exists; subsequent queries are unaffected
        let rows = tool.execute("SELECT COUNT(*) FROM users").unwrap();
        assert_eq!(rows.len(), 1);
    }

    #[tokio::test]
    async fn test_run_accepts_parameterized_json() {
        let tool = tool_with_data();
        let result = tool
            .run(r#"{"sql": "SELECT * FROM users WHERE id = ?1", "params": [1]}"#.to_string())
            .await;
        assert!(result.is_ok(), "got error: {:?}", result.err());
        let rows: serde_json::Value = serde_json::from_str(&result.unwrap()).unwrap();
        assert_eq!(rows.as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_run_accepts_raw_sql() {
        let tool = tool_with_data();
        let result = tool.run("SELECT * FROM users".to_string()).await;
        assert!(result.is_ok());
        let rows: serde_json::Value = serde_json::from_str(&result.unwrap()).unwrap();
        assert_eq!(rows.as_array().unwrap().len(), 2);
    }
}
