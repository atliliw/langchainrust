//! Common tool-calling surface across MCP transport tracks (B1, 0.22.4).
//!
//! Every MCP client — the self-contained stateless HTTP track
//! ([`crate::StatelessMcpClient`]) and the official handshake tracks
//! ([`crate::StdioMcpClient`] today, Streamable HTTP next) — can list and call
//! tools. [`McpToolClient`] is the narrow shared surface the rest of the
//! framework programs against, so adapters, timeouts and gateways need no
//! knowledge of which transport a tool lives on.

use async_trait::async_trait;
use serde_json::Value;

use crate::protocol::MCPError;
use crate::types::{ListToolsResult, MCPToolDefinition, MCPToolResult};

/// Maximum pages followed for one `tools/list` call (guards a broken server
/// that never stops returning cursors).
const MAX_TOOL_PAGES: usize = 10_000;

/// Drains every `tools/list` page by following `nextCursor`.
///
/// MCP servers page tool lists (the in-repo server caps a page at 100), so a
/// single unpaginated request silently hides every later tool. A repeated
/// cursor is treated as a protocol error instead of looping forever.
pub(crate) async fn collect_all_tools<C>(client: &C) -> Result<Vec<MCPToolDefinition>, MCPError>
where
    C: McpToolClient + ?Sized,
{
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;
    let mut seen = std::collections::HashSet::new();
    for _ in 0..MAX_TOOL_PAGES {
        let page = client.list_tools_page(cursor.clone()).await?;
        tools.extend(page.tools);
        match page.next_cursor {
            Some(next) if !next.is_empty() => {
                if !seen.insert(next.clone()) {
                    return Err(MCPError::new(
                        -32603,
                        format!("tools/list pagination repeated cursor `{next}`"),
                    ));
                }
                cursor = Some(next);
            }
            _ => return Ok(tools),
        }
    }
    Err(MCPError::new(
        -32603,
        format!("tools/list pagination exceeded {MAX_TOOL_PAGES} pages"),
    ))
}

/// The tool-oriented operations every MCP client track supports.
///
/// Deliberately narrow: handshake/session details differ per track and stay on
/// the concrete clients; tool execution is identical.
#[async_trait]
pub trait McpToolClient: Send + Sync {
    /// Lists the tools the server exposes (`tools/list`).
    async fn list_tools(&self) -> Result<Vec<MCPToolDefinition>, MCPError>;

    /// `tools/list` with cursor pagination (#79).
    ///
    /// Default implementation issues `tools/list` with the cursor and returns
    /// the full envelope including `nextCursor`, so a caller can page through a
    /// large tool set. Concrete clients override `send`-backed pagination; the
    /// fallback here degrades to a single page via `list_tools` when a client
    /// does not implement the cursor-aware path.
    async fn list_tools_page(&self, _cursor: Option<String>) -> Result<ListToolsResult, MCPError> {
        let tools = self.list_tools().await?;
        Ok(ListToolsResult {
            tools,
            next_cursor: None,
        })
    }

    /// Invokes one server tool by its server-side name (`tools/call`).
    async fn call_tool(&self, name: &str, arguments: Value) -> Result<MCPToolResult, MCPError>;
}

#[cfg(test)]
mod pagination_tests {
    use super::*;

    /// Serves a fixed sequence of `(tools, next_cursor)` pages.
    struct PagedClient {
        pages: std::sync::Mutex<Vec<(Vec<MCPToolDefinition>, Option<String>)>>,
    }

    #[async_trait]
    impl McpToolClient for PagedClient {
        async fn list_tools(&self) -> Result<Vec<MCPToolDefinition>, MCPError> {
            Ok(Vec::new())
        }

        async fn list_tools_page(
            &self,
            _cursor: Option<String>,
        ) -> Result<ListToolsResult, MCPError> {
            let mut pages = self.pages.lock().unwrap();
            let (tools, next_cursor) = if pages.is_empty() {
                (Vec::new(), None)
            } else {
                pages.remove(0)
            };
            Ok(ListToolsResult { tools, next_cursor })
        }

        async fn call_tool(
            &self,
            _name: &str,
            _arguments: Value,
        ) -> Result<MCPToolResult, MCPError> {
            Err(MCPError::new(-32601, "not implemented"))
        }
    }

    fn tool(name: &str) -> MCPToolDefinition {
        MCPToolDefinition {
            name: name.to_string(),
            description: String::new(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }

    /// `list_tools` must follow `nextCursor`: a two-page server contributes
    /// both pages, not just the first.
    #[tokio::test]
    async fn collect_all_tools_follows_next_cursor() {
        let client = PagedClient {
            pages: std::sync::Mutex::new(vec![
                (vec![tool("a"), tool("b")], Some("p2".to_string())),
                (vec![tool("c")], None),
            ]),
        };
        let tools = collect_all_tools(&client).await.unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b", "c"]);
    }

    /// A server that repeats a cursor is corrupt; fail instead of looping.
    #[tokio::test]
    async fn collect_all_tools_rejects_repeated_cursor() {
        let client = PagedClient {
            pages: std::sync::Mutex::new(vec![
                (vec![tool("a")], Some("same".to_string())),
                (vec![tool("b")], Some("same".to_string())),
            ]),
        };
        let error = collect_all_tools(&client).await.unwrap_err();
        assert!(error.to_string().contains("repeated cursor"));
    }
}
