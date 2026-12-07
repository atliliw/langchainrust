//! MCP tool namespace isolation (P2-2): `server_name:tool_name` uniquification + conflict policy.
//!
//! Tools declared by 100+ Servers may share names (e.g. several Servers all have `read_file`); merging them
//! straight into the Agent registry would collide. This module uniquifies each tool as
//! `server_name:tool_name` and decides how same-named tools are treated by the explicit [`ToolConflict`]
//! policy:
//!
//! - [`Prefix`](ToolConflict::Prefix): same-named tools are all exposed, each prefixed with `server_name:`;
//! - [`Reject`](ToolConflict::Reject): a second registration of a same-named tool is rejected with an error.
//!
//! Namespaced tools are handed to
//! [`MCPToolAdapter::namespaced`](crate::MCPToolAdapter::namespaced) to attach to the Agent;
//! the LLM sees the prefixed external name, the actual call strips the prefix automatically and uses the
//! Server-side original tool name.

use std::collections::HashMap;

use crate::protocol::MCPError;
use crate::types::MCPToolDefinition;

/// Tool naming conflict handling policy (P2-2).
///
/// How same-named tools from different Servers are treated during `server_name:tool_name` uniquification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolConflict {
    /// Expose all: conflicting tools get a `server_name:` prefix, each same-named tool becomes unique.
    Prefix,
    /// Reject with an error: a second same-named tool (belonging to a different Server) returns an error.
    Reject,
}

/// A namespaced tool entry.
#[derive(Debug, Clone)]
pub struct NamespacedTool {
    /// The unique externally exposed tool name (format `server_name:tool_name`).
    pub full_name: String,
    /// The source Server name (the connection-manager registry key).
    pub server: String,
    /// The original tool definition. The actual call still uses `definition.name` — the Server side does not
    /// know the prefix.
    pub definition: MCPToolDefinition,
}

/// Multi-Server tool namespace registry (P2-2).
///
/// Uniquifies each tool as `server_name:tool_name` and decides how same-named tools are treated by the
/// [`ToolConflict`] policy. External names are generated with [`qualify`](Self::qualify), looked back up with
/// [`resolve`](Self::resolve); namespaced tools handed to
/// [`MCPToolAdapter::namespaced`](crate::MCPToolAdapter::namespaced) automatically strip the prefix and use
/// the original name when attached to an Agent.
#[derive(Debug, Default)]
pub struct ToolNamespace {
    /// `full_name` → `(server, original tool name)`.
    index: HashMap<String, (String, String)>,
}

impl ToolNamespace {
    /// An empty namespace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Generates the unique external name of a tool under a Server.
    pub fn qualify(server: &str, tool: &str) -> String {
        format!("{server}:{tool}")
    }

    /// Parses an external full name back into `(server, original tool name)`; returns `None` when it contains
    /// no `:`.
    pub fn parse(full_name: &str) -> Option<(&str, &str)> {
        full_name.split_once(':')
    }

    /// Registers a batch of tools, namespacing them per the conflict policy.
    ///
    /// - Re-registering the same `full_name` (`server:tool`) always errors;
    /// - under [`Reject`](ToolConflict::Reject), this registration errors when the original tool name already
    ///   belongs to another Server (i.e. it would collide without a prefix);
    /// - under [`Prefix`](ToolConflict::Prefix), same-named tools are each exposed with their own prefix,
    ///   without interfering.
    ///
    /// Registration is **transactional**: every name and conflict is validated
    /// before anything is inserted, so a rejected batch leaves the namespace
    /// completely unchanged. This is what lets an ordinary `sync` retry succeed
    /// after the caller resolves the conflict that failed a previous batch (a
    /// partially-inserted first tool would otherwise make every retry fail with
    /// "already registered").
    ///
    /// Returns the namespacing result, from which the caller can construct
    /// [`MCPToolAdapter::namespaced`](crate::MCPToolAdapter::namespaced).
    pub fn register(
        &mut self,
        server: &str,
        tools: impl IntoIterator<Item = MCPToolDefinition>,
        conflict: ToolConflict,
    ) -> Result<Vec<NamespacedTool>, MCPError> {
        // Phase 1: validate the whole batch against the existing index AND
        // against the batch itself (duplicate fully-qualified names and, under
        // Reject, duplicate original names) without mutating anything.
        let mut pending: Vec<NamespacedTool> = Vec::new();
        let mut batch_full_names: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut batch_orig_names: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for tool in tools {
            let full_name = Self::qualify(server, &tool.name);
            if self.index.contains_key(&full_name) || !batch_full_names.insert(full_name.clone()) {
                return Err(MCPError::new(
                    -1,
                    format!("tool '{full_name}' is already registered"),
                ));
            }
            if conflict == ToolConflict::Reject
                && (self.index.values().any(|(_, orig)| orig == &tool.name)
                    || !batch_orig_names.insert(tool.name.clone()))
            {
                return Err(MCPError::new(
                    -1,
                    format!(
                        "tool '{}' conflicts with another server, refusing registration",
                        tool.name
                    ),
                ));
            }
            pending.push(NamespacedTool {
                full_name,
                server: server.to_string(),
                definition: tool,
            });
        }

        // Phase 2: commit. The namespace is unchanged on any error above.
        for nt in &pending {
            self.index.insert(
                nt.full_name.clone(),
                (nt.server.clone(), nt.definition.name.clone()),
            );
        }
        Ok(pending)
    }

    /// Removes every registration belonging to `server`, returning the removed
    /// fully-qualified names (sorted for deterministic callers).
    ///
    /// Used when a server is reaped/re-registered: stale namespace entries must
    /// not keep routing to a server whose tool set may have changed.
    pub fn remove_server(&mut self, server: &str) -> Vec<String> {
        let mut removed: Vec<String> = self
            .index
            .iter()
            .filter(|(_, (s, _))| s == server)
            .map(|(full, _)| full.clone())
            .collect();
        removed.sort();
        for full in &removed {
            self.index.remove(full);
        }
        removed
    }

    /// Looks an external full name back up as `(server, original tool name)`; returns `None` if not registered.
    pub fn resolve(&self, full_name: &str) -> Option<(&str, &str)> {
        self.index
            .get(full_name)
            .map(|(s, t)| (s.as_str(), t.as_str()))
    }

    /// Enumerates all registered external full names, sorted lexicographically.
    ///
    /// The underlying `HashMap` iteration order is unpredictable across runs, which would make any
    /// positional or wire traversal of the Gateway (P2-8) unified registry non-deterministic; sorting
    /// gives every consumer a stable, reproducible ordering.
    pub fn names(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.index.keys().cloned().collect();
        keys.sort();
        keys
    }

    /// Number of registered tools.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client_stateless::StatelessMcpClient;
    use crate::test_support::{start_fake_stateless_server, StatelessMode};
    use crate::MCPToolAdapter;
    use lc_core::BaseTool;
    use serde_json::json;

    fn tool(name: &str) -> MCPToolDefinition {
        MCPToolDefinition {
            name: name.to_string(),
            description: format!("{name} desc"),
            input_schema: json!({"type": "object"}),
        }
    }

    #[test]
    fn test_qualify_and_parse() {
        let full = ToolNamespace::qualify("fs", "read_file");
        assert_eq!(full, "fs:read_file");
        assert_eq!(ToolNamespace::parse(&full), Some(("fs", "read_file")));
        assert_eq!(ToolNamespace::parse("no_separator"), None);
    }

    /// `names()` must be sorted so registry traversal is deterministic despite the HashMap's
    /// unpredictable iteration order (wire order determinism, P2-8 gateway).
    #[test]
    fn names_are_sorted_deterministically() {
        let mut ns = ToolNamespace::new();
        // Register out of order across mixed servers.
        ns.register("zoo", [tool("aaa"), tool("ccc")], ToolConflict::Prefix)
            .unwrap();
        ns.register("alpha", [tool("bbb")], ToolConflict::Prefix)
            .unwrap();

        let names = ns.names();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(
            names, sorted,
            "names must be lexicographically sorted: {names:?}"
        );
        assert_eq!(
            names,
            vec!["alpha:bbb", "zoo:aaa", "zoo:ccc"],
            "expected the three full names in sorted order"
        );
    }

    /// Prefix policy: same-named tools from different Servers are all exposed, each unique with its own prefix.
    #[test]
    fn test_prefix_policy_exposes_same_name_tools() {
        let mut ns = ToolNamespace::new();
        let a = ns
            .register("server_a", [tool("read")], ToolConflict::Prefix)
            .unwrap();
        let b = ns
            .register("server_b", [tool("read")], ToolConflict::Prefix)
            .unwrap();

        assert_eq!(a[0].full_name, "server_a:read");
        assert_eq!(b[0].full_name, "server_b:read");
        assert_eq!(ns.len(), 2);
        // Lookup routes to the correct server / original name.
        assert_eq!(ns.resolve("server_a:read"), Some(("server_a", "read")));
        assert_eq!(ns.resolve("server_b:read"), Some(("server_b", "read")));
    }

    /// Reject policy: a second registration of a same-named tool from a different Server errors, and the
    /// registry does not grow.
    #[test]
    fn test_reject_policy_rejects_same_name_across_servers() {
        let mut ns = ToolNamespace::new();
        ns.register("server_a", [tool("read")], ToolConflict::Reject)
            .unwrap();
        let err = ns
            .register("server_b", [tool("read")], ToolConflict::Reject)
            .unwrap_err();
        assert!(err.to_string().contains("conflicts"), "{}", err);
        assert_eq!(
            ns.len(),
            1,
            "conflicting tool should not be counted in the registry"
        );
    }

    /// Reject policy: distinct-named tools coexist normally.
    #[test]
    fn test_reject_policy_allows_distinct_tools() {
        let mut ns = ToolNamespace::new();
        ns.register(
            "server_a",
            [tool("read"), tool("write")],
            ToolConflict::Reject,
        )
        .unwrap();
        ns.register("server_b", [tool("search")], ToolConflict::Reject)
            .unwrap();
        assert_eq!(ns.len(), 3);
        assert_eq!(ns.resolve("server_b:search"), Some(("server_b", "search")));
    }

    /// FA-04: a batch that fails on a *later* tool must not leave the earlier
    /// tools inserted. The namespace is validated up front, so a sync retry
    /// after the caller resolves the conflict succeeds.
    #[test]
    fn test_register_is_transactional_on_late_reject_conflict() {
        let mut ns = ToolNamespace::new();
        ns.register("server_a", [tool("read")], ToolConflict::Reject)
            .unwrap();

        // `fresh` is fine but `read` conflicts with server_a; nothing may land.
        let err = ns
            .register(
                "server_b",
                [tool("fresh"), tool("read")],
                ToolConflict::Reject,
            )
            .unwrap_err();
        assert!(err.to_string().contains("conflicts"), "{}", err);
        assert_eq!(ns.len(), 1, "the namespace must be unchanged");
        assert!(
            ns.resolve("server_b:fresh").is_none(),
            "the earlier tool of the failed batch must not be partially registered"
        );

        // An ordinary retry with the conflict resolved now succeeds.
        let out = ns
            .register("server_b", [tool("fresh")], ToolConflict::Reject)
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(ns.len(), 2);
    }

    /// FA-04: a duplicate fully-qualified name *inside one batch* is rejected
    /// before any insertion, leaving the namespace empty.
    #[test]
    fn test_register_duplicate_full_name_within_batch_is_transactional() {
        let mut ns = ToolNamespace::new();
        let err = ns
            .register("s", [tool("a"), tool("a")], ToolConflict::Prefix)
            .unwrap_err();
        assert!(err.to_string().contains("already registered"), "{}", err);
        assert!(ns.is_empty(), "a failed batch must insert nothing");
    }

    /// FA-04: a batch conflicting only with an existing full name also leaves
    /// earlier batch entries uninserted.
    #[test]
    fn test_register_is_transactional_on_late_duplicate_full_name() {
        let mut ns = ToolNamespace::new();
        ns.register("s", [tool("existing")], ToolConflict::Prefix)
            .unwrap();
        let err = ns
            .register("s", [tool("new"), tool("existing")], ToolConflict::Prefix)
            .unwrap_err();
        assert!(err.to_string().contains("already registered"), "{}", err);
        assert_eq!(ns.len(), 1);
        assert!(ns.resolve("s:new").is_none());
    }

    /// FA-44: `remove_server` drops every entry of one server and leaves the
    /// others untouched, returning the removed full names.
    #[test]
    fn test_remove_server_clears_only_that_server() {
        let mut ns = ToolNamespace::new();
        ns.register("a", [tool("x"), tool("y")], ToolConflict::Prefix)
            .unwrap();
        ns.register("b", [tool("x")], ToolConflict::Prefix).unwrap();

        let removed = ns.remove_server("a");
        assert_eq!(removed, vec!["a:x".to_string(), "a:y".to_string()]);
        assert_eq!(ns.len(), 1);
        assert_eq!(ns.resolve("b:x"), Some(("b", "x")));
        assert!(ns.resolve("a:x").is_none());
    }

    /// Re-registering the same `full_name` errors under any policy.
    #[test]
    fn test_duplicate_registration_rejected() {
        let mut ns = ToolNamespace::new();
        ns.register("s", [tool("a")], ToolConflict::Prefix).unwrap();
        let err = ns
            .register("s", [tool("a")], ToolConflict::Prefix)
            .unwrap_err();
        assert!(err.to_string().contains("already registered"), "{}", err);
        assert_eq!(ns.len(), 1);
    }

    /// The conflict policy is decided explicitly per register call: whether a same-named tool conflicts
    /// depends on its source.
    #[test]
    fn test_conflict_policy_per_register_call() {
        let mut ns = ToolNamespace::new();
        ns.register("server_a", [tool("read")], ToolConflict::Prefix)
            .unwrap();
        // server_b's "read" shares the name with server_a: under the Prefix policy both are exposed.
        let b = ns
            .register("server_b", [tool("read")], ToolConflict::Prefix)
            .unwrap();
        assert_eq!(b[0].full_name, "server_b:read");
        assert_eq!(ns.len(), 2);
    }

    /// Namespaced adapter: the LLM sees `server:tool`, the actual call strips the prefix and uses the raw name.
    ///
    /// The fake stateless server's `tools/call` does not validate the tool name — if `run` called with the prefix
    /// and still returned successfully (rather than method-not-found / invalid-params), it proves the routing
    /// went through the original-name path.
    #[tokio::test]
    async fn test_namespaced_adapter_routes_to_raw_name() {
        let fake = start_fake_stateless_server(StatelessMode::Normal).await;
        let client = StatelessMcpClient::connect(&fake.url);

        // A16: routing test — opt into unattended execution so the fail-closed gate lets the call through.
        let adapter = MCPToolAdapter::namespaced(client, "server_a", tool("echo"))
            .allow_unattended_execution();
        // BaseTool::name() → the external name carries the namespace prefix.
        assert_eq!(adapter.name(), "server_a:echo");
        assert_eq!(adapter.display_name(), "server_a:echo");
        assert_eq!(adapter.description(), "echo desc");
        assert!(adapter.args_schema().is_some());
        // run strips the prefix and calls the fake server by the original name "echo"; the fake server echoes
        // the received tool name, so the text containing "echo" (and not the prefixed name) proves the
        // namespace prefix did not leak to the Server side.
        let out = adapter.run("{}".into()).await;
        let text = out.as_deref().unwrap_or_default().to_string();
        assert!(
            text.contains("echo") && !text.contains("server_a"),
            "should call with the raw tool name, not the prefixed full name, actual: {:?}",
            out
        );
    }

    /// A non-namespaced adapter keeps the original name, matching the legacy behavior.
    #[tokio::test]
    async fn test_plain_adapter_keeps_raw_name() {
        let fake = start_fake_stateless_server(StatelessMode::Normal).await;
        let client = StatelessMcpClient::connect(&fake.url);

        let adapter = MCPToolAdapter::new(client, tool("echo"));
        assert_eq!(adapter.name(), "echo");
        assert_eq!(adapter.display_name(), "echo");
    }
}
