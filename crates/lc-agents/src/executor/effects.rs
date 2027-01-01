//! Cross-attempt receipts for a single logical application run.
use super::{AgentError, AgentExecutor};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Live dispatch and operation-store recovery must bind to the same receipt.
pub(super) fn effect_identity(tool: &str, arguments: &Value) -> (String, Value) {
    let parameters = serde_json::json!({"tool": tool, "arguments": arguments});
    let key = format!("effect:{}", crate::arguments_digest(&parameters));
    (key, parameters)
}

/// Explicit business identity is separate from the full approved payload.
/// A changed payload must collide with its original reservation and fail.
pub(super) fn business_key(
    fields: &BTreeMap<String, String>,
    tool: &str,
    arguments: &Value,
) -> Result<Option<String>, AgentError> {
    let Some(field) = fields.get(tool) else {
        return Ok(None);
    };
    let id = arguments
        .get(field)
        .and_then(Value::as_str)
        .filter(|id| {
            !id.is_empty()
                && id.trim() == *id
                && id.len() <= 256
                && !id.chars().any(char::is_control)
        })
        .ok_or_else(|| {
            AgentError::Resume(format!(
                "tool '{tool}' requires a stable business ID in '{field}'"
            ))
        })?;
    let identity = serde_json::json!([tool, field, id]);
    Ok(Some(format!(
        "intent:{}",
        crate::arguments_digest(&identity)
    )))
}

pub(super) fn business_operation_id(run: &str, key: &str) -> String {
    let digest = crate::arguments_digest(&serde_json::json!([run, key]));
    format!("op-business-{}", digest.trim_start_matches("sha256:"))
}

/// Keep existing receipt keys and payloads unchanged for unconfigured tools.
/// With an intent binding, even byte-oriented stores must see identical
/// reservation parameters after a provider reorders JSON object fields.
pub(super) fn reservation(
    tool: &str,
    arguments: &Value,
    business_key: Option<String>,
) -> (String, Value) {
    match business_key {
        Some(key) => (
            key,
            serde_json::json!({"payload_digest": crate::arguments_digest(arguments)}),
        ),
        None => effect_identity(tool, arguments),
    }
}

/// Atomic admission result for a state-changing operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectPermit {
    /// This caller won the reservation and may dispatch once.
    Send,
    /// Reuse the final, post-hook observation without dispatching.
    Confirmed(String),
    /// Execution may have occurred. Reconcile before continuing.
    Unknown,
}

/// One ledger covers exactly one logical run, including all corrective
/// attempts. Implementations must atomically reserve an absent key and keep
/// unresolved entries across cancellation, timeout and tool failure.
#[async_trait]
pub trait EffectLedger: Send + Sync {
    /// Reserve the canonical operation, scoped by this ledger's run.
    async fn reserve(&self, key: &str, parameters: &Value) -> Result<EffectPermit, String>;
    /// Confirm one post-hook observation. Conflicting confirmations must fail.
    async fn confirm(&self, key: &str, output: &str) -> Result<(), String>;
}

/// Process-local implementation. Use a fresh instance for each logical run.
#[derive(Default)]
pub struct MemoryEffectLedger {
    entries: Mutex<HashMap<String, (String, Option<String>)>>,
}

#[async_trait]
impl EffectLedger for MemoryEffectLedger {
    async fn reserve(&self, key: &str, parameters: &Value) -> Result<EffectPermit, String> {
        use std::collections::hash_map::Entry;
        let digest = crate::arguments_digest(parameters);
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "effect ledger unavailable")?;
        match entries.entry(key.to_owned()) {
            Entry::Vacant(entry) => {
                entry.insert((digest, None));
                Ok(EffectPermit::Send)
            }
            Entry::Occupied(entry) => {
                let (existing, output) = entry.get();
                if *existing != digest {
                    return Err("effect parameters changed".into());
                }
                Ok(match output {
                    Some(text) => EffectPermit::Confirmed(text.clone()),
                    None => EffectPermit::Unknown,
                })
            }
        }
    }

    async fn confirm(&self, key: &str, output: &str) -> Result<(), String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "effect ledger unavailable")?;
        let (_, receipt) = entries.get_mut(key).ok_or("missing effect reservation")?;
        if receipt.as_deref().is_some_and(|old| old != output) {
            return Err("conflicting effect receipt".into());
        }
        *receipt = Some(output.to_owned());
        Ok(())
    }
}

impl AgentExecutor {
    /// Bind a tool's logical operation to a top-level string field in its
    /// final approved arguments. A new provider call ID can reuse a confirmed
    /// receipt. Reusing the business ID with any changed payload fails closed.
    ///
    /// The host must authorize this ID and pass it to the destination as an
    /// idempotency key. Use an effect ledger scoped to one logical run, or a
    /// reliable tool with a durable operation store. Keep this binding stable
    /// on recovery. Unconfigured tools retain their existing identity rules.
    pub fn with_business_operation_field(
        mut self,
        tool: impl Into<String>,
        field: impl Into<String>,
    ) -> Result<Self, AgentError> {
        let tool = tool.into();
        let field = field.into();
        if !self.tools_by_name.contains_key(&tool)
            || field.is_empty()
            || field.trim() != field
            || field.len() > 256
            || field.chars().any(char::is_control)
            || self
                .business_fields
                .get(&tool)
                .is_some_and(|existing| existing != &field)
        {
            return Err(AgentError::Other(
                "invalid or conflicting business operation binding".into(),
            ));
        }
        Arc::make_mut(&mut self.business_fields).insert(tool, field);
        Ok(self)
    }

    /// Tool-to-field contract for checking worker compatibility.
    pub fn business_operation_fields(&self) -> &BTreeMap<String, String> {
        &self.business_fields
    }

    /// Install a local repair ledger only when the host has not supplied one.
    pub fn with_default_effect_ledger(mut self) -> Self {
        self.effect_ledger
            .get_or_insert_with(|| Arc::new(MemoryEffectLedger::default()));
        self
    }

    /// Share a run-scoped ledger across attempts. Only tools declaring
    /// state-changing risk or reliable execution participate. The existing
    /// operation-store requirements for reliable tools remain in force.
    pub fn with_effect_ledger(mut self, ledger: Arc<dyn EffectLedger>) -> Self {
        self.effect_ledger = Some(ledger);
        self
    }
}
