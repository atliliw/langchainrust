//! Tool-dispatch governance hook (0.37.0 F04).
//!
//! `AgentExecutor` keeps its existing [`crate::approval::ApprovalHandler`] for
//! collecting human decisions. A host may additionally install a
//! [`ToolGovernor`]; every actual tool dispatch (invoke, stream, recovery,
//! parallel batch and child executors configured by the host) calls
//! [`ToolGovernor::authorize`] with the final tool name and arguments after
//! approval, immediately before execution. A denial is a soft observation; a
//! pause aborts the run with [`crate::executor::AgentError::Resume`] so the
//! caller can resume after re-authorizing.

use async_trait::async_trait;
use lc_core::identity::Principal;
use serde_json::Value;

/// Context passed to a [`ToolGovernor`] for one final tool dispatch.
#[derive(Debug, Clone)]
pub struct ToolGovernanceRequest {
    /// Run id owning this dispatch.
    pub run_id: String,
    /// Final tool name after hooks/approval rewrites.
    pub tool: String,
    /// Stable tool-call id.
    pub tool_call_id: String,
    /// Final tool arguments.
    pub arguments: Value,
    /// Whether this dispatch is part of a resumed/recovered run.
    pub resuming: bool,
    /// Authenticated principal, when the host provided one.
    pub principal: Option<Principal>,
    /// Reliable-execution operation id, when one was assigned.
    pub operation_id: Option<String>,
}

impl ToolGovernanceRequest {
    /// Stable digest of the canonicalized arguments.
    pub fn arguments_digest(&self) -> String {
        arguments_digest(&self.arguments)
    }
}

/// Decision returned by a [`ToolGovernor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolGovernanceDecision {
    /// Allow the tool call to execute.
    Allow,
    /// Deny the tool call; the reason is fed back to the model as an
    /// observation and the tool is not executed.
    Deny {
        /// Human-readable denial reason.
        reason: String,
    },
    /// Pause the run; the tool is not executed and the caller must
    /// re-authorize (policy/credentials/approval) before resuming.
    Pause {
        /// Human-readable pause reason.
        reason: String,
    },
}

/// Host-installed governance check invoked before every tool dispatch.
#[async_trait]
pub trait ToolGovernor: Send + Sync {
    /// Authorizes one final tool dispatch.
    async fn authorize(
        &self,
        request: &ToolGovernanceRequest,
    ) -> Result<ToolGovernanceDecision, String>;
}

/// Canonicalizes JSON values (object keys sorted, arrays preserved) so
/// argument digests are deterministic across maps with different insertion
/// orders.
pub fn canonical_json(value: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Number(number) => out.push_str(&number.to_string()),
            Value::String(text) => {
                out.push_str(&serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string()))
            }
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                for (index, key) in keys.into_iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(
                        &serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string()),
                    );
                    out.push(':');
                    if let Some(child) = map.get(key) {
                        write(child, out);
                    }
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

/// Stable digest of canonicalized tool arguments.
pub fn arguments_digest(arguments: &Value) -> String {
    lc_shared::decision::content_hash(&canonical_json(arguments))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_and_digest_are_order_independent() {
        let first = json!({"b": 2, "a": {"y": true, "x": [1, 2]}});
        let second = json!({"a": {"x": [1, 2], "y": true}, "b": 2});
        assert_eq!(canonical_json(&first), canonical_json(&second));
        assert_eq!(arguments_digest(&first), arguments_digest(&second));
        assert_ne!(arguments_digest(&first), arguments_digest(&json!({"a": 1})));
    }
}
