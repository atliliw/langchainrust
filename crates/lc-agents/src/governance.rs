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

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use lc_core::identity::Principal;
use serde_json::Value;

tokio::task_local! {
    /// Parent executor governance context inherited by nested subagent tools.
    static CURRENT_TOOL_GOVERNANCE: Option<(Arc<dyn ToolGovernor>, Option<Principal>)>;
}

/// Runs `future` with the parent executor's governor/principal available to
/// nested [`SubagentTool`](crate::subagent::SubagentTool) calls.
pub async fn scope_tool_governance<F: Future>(
    governor: Option<Arc<dyn ToolGovernor>>,
    principal: Option<Principal>,
    future: F,
) -> F::Output {
    match governor {
        Some(governor) => {
            CURRENT_TOOL_GOVERNANCE
                .scope(Some((governor, principal)), future)
                .await
        }
        None => CURRENT_TOOL_GOVERNANCE.scope(None, future).await,
    }
}

/// Returns the current task's inherited governor/principal, if any.
pub fn current_tool_governance() -> Option<(Arc<dyn ToolGovernor>, Option<Principal>)> {
    CURRENT_TOOL_GOVERNANCE
        .try_with(|value| value.clone())
        .ok()
        .flatten()
}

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
    /// Loop iteration that produced this planned call.
    pub iteration: usize,
    /// Position of this call inside a parallel action batch.
    pub action_index: usize,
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

    /// Whether this governor accepts `server_executed` provider tools whose
    /// side effect already happened before local dispatch. Defaults to
    /// `false`: the executor fails closed and denies such tools so provider
    /// builtins (web_search / code_interpreter / ...) must be disabled or
    /// governed at the provider configuration layer.
    fn allows_server_executed(&self) -> bool {
        false
    }
}

/// Wraps two governors so both must allow a tool dispatch. The parent/first
/// governor is checked first; a non-`Allow` decision from either is returned
/// unchanged (so a parent `Pause` is not downgraded to an allow).
pub fn combine_tool_governors(
    first: Arc<dyn ToolGovernor>,
    second: Arc<dyn ToolGovernor>,
) -> Arc<dyn ToolGovernor> {
    Arc::new(AllOfToolGovernor { first, second })
}

struct AllOfToolGovernor {
    first: Arc<dyn ToolGovernor>,
    second: Arc<dyn ToolGovernor>,
}

#[async_trait]
impl ToolGovernor for AllOfToolGovernor {
    fn allows_server_executed(&self) -> bool {
        self.first.allows_server_executed() && self.second.allows_server_executed()
    }

    async fn authorize(
        &self,
        request: &ToolGovernanceRequest,
    ) -> Result<ToolGovernanceDecision, String> {
        let decision = self.first.authorize(request).await?;
        if !matches!(decision, ToolGovernanceDecision::Allow) {
            return Ok(decision);
        }
        self.second.authorize(request).await
    }
}

/// Canonicalizes JSON values (object keys sorted, arrays preserved, numeric
/// notation normalized so `1`/`1.0` and `1e2`/`100` match) so argument digests
/// are deterministic across maps with different insertion orders.
///
/// String payloads are not Unicode-normalized: hosts comparing digests across
/// producers should normalize strings (for example NFC) before building the
/// arguments value.
/// Normalizes a JSON float to a canonical decimal string.
///
/// Only fractional trailing zeros are removed; integer-valued magnitudes that
/// do not fit exactly in `i64` keep their full decimal digits (for example
/// `1e20` must not collapse to `"1"`). Zero (including `-0.0`) normalizes to
/// `"0"`, and exponent notation is normalized with an unsigned exponent.
fn canonical_float(float: f64, raw: &str) -> String {
    if !float.is_finite() {
        return raw.to_string();
    }
    if float == 0.0 {
        return "0".to_string();
    }
    if float.fract() == 0.0 && float.abs() <= 9_007_199_254_740_992.0 {
        return (float as i64).to_string();
    }
    let rendered = format!("{float}");
    if let Some((mantissa, exponent)) = rendered.split_once(['e', 'E']) {
        let mantissa = if mantissa.contains('.') {
            mantissa
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            mantissa.to_string()
        };
        let exponent: i32 = exponent.parse().unwrap_or(0);
        return format!("{mantissa}e{exponent}");
    }
    if let Some((integer, fraction)) = rendered.split_once('.') {
        let fraction = fraction.trim_end_matches('0');
        if fraction.is_empty() {
            integer.to_string()
        } else {
            format!("{integer}.{fraction}")
        }
    } else {
        rendered
    }
}

/// Renders JSON with deterministic key ordering and normalized numeric
/// notation, used to build stable tool-argument digests.
pub fn canonical_json(value: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Number(number) => {
                // Normalize equivalent JSON numbers (`1`, `1.0`, `1e2`, `100`)
                // so argument digests do not depend on the producer's notation.
                if let Some(unsigned) = number.as_u64() {
                    out.push_str(&unsigned.to_string());
                } else if let Some(signed) = number.as_i64() {
                    out.push_str(&signed.to_string());
                } else if let Some(float) = number.as_f64() {
                    out.push_str(&canonical_float(float, &number.to_string()));
                } else {
                    out.push_str(&number.to_string());
                }
            }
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

/// Stable digest of canonicalized tool arguments (`sha256:<hex>`).
///
/// Approval parameter bindings compare this digest, so it must be
/// collision-resistant against adversarial tool arguments: SHA-256 replaces
/// the earlier 64-bit FNV-1a digest. Existing approvals recorded with the old
/// `fnv1a64:` prefix must be re-created or recomputed when upgrading.
pub fn arguments_digest(arguments: &Value) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    let digest = Sha256::digest(canonical_json(arguments).as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("sha256:{hex}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn arguments_digest_is_sha256_with_fixed_vector() {
        // SHA-256 of the canonical JSON `{"a":1}`.
        assert_eq!(
            arguments_digest(&json!({"a": 1})),
            "sha256:015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
        );
        assert!(arguments_digest(&json!({"a": 1})).starts_with("sha256:"));
        assert_ne!(
            arguments_digest(&json!({"a": "safe"})),
            arguments_digest(&json!({"a": "evil"}))
        );
    }

    #[test]
    fn canonical_json_and_digest_are_order_independent() {
        let first = json!({"b": 2, "a": {"y": true, "x": [1, 2]}});
        let second = json!({"a": {"x": [1, 2], "y": true}, "b": 2});
        assert_eq!(canonical_json(&first), canonical_json(&second));
        assert_eq!(arguments_digest(&first), arguments_digest(&second));
        assert_ne!(arguments_digest(&first), arguments_digest(&json!({"a": 1})));
    }

    #[test]
    fn numeric_notation_is_normalized_in_digests() {
        assert_eq!(
            arguments_digest(&json!({"n": 1})),
            arguments_digest(&json!({"n": 1.0}))
        );
        assert_eq!(
            arguments_digest(&json!({"n": 1e2})),
            arguments_digest(&json!({"n": 100}))
        );
        assert_eq!(
            arguments_digest(&json!({"n": 1.5})),
            arguments_digest(&json!({"n": 1.50}))
        );
        assert_eq!(canonical_json(&json!(1e2)), "100");
        assert_eq!(canonical_json(&json!(-0.0)), "0");
        // Large integral floats must keep their magnitude and never collide
        // with small integers.
        assert_ne!(
            arguments_digest(&json!({"n": 1e20})),
            arguments_digest(&json!({"n": 1}))
        );
        assert_ne!(
            arguments_digest(&json!({"n": 1e300})),
            arguments_digest(&json!({"n": 1}))
        );
        assert_ne!(
            arguments_digest(&json!({"n": 1e-7})),
            arguments_digest(&json!({"n": 0}))
        );
        assert_eq!(canonical_json(&json!(1e-7)), "0.0000001");
        assert_eq!(canonical_json(&json!(1e20)), format!("{}", 1e20_f64));
    }
}
