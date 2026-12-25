use std::collections::HashMap;

use serde_json::Value;

use lc_chains::base::{BaseChain, ChainError, ChainResult};

use crate::protocol::A2AMessage;

/// Extract the `A2AMessage` from `tasks/send` params.
///
/// Reads `params.message` (a message object); when absent, the whole params
/// become the input content.
pub(crate) fn extract_message(params: &Value) -> A2AMessage {
    match params.get("message") {
        Some(msg_val) => match serde_json::from_value::<A2AMessage>(msg_val.clone()) {
            Ok(mut message) => {
                // Spec-native clients send `parts`, not `content`; normalize so
                // every downstream consumer can keep reading `content`.
                if message.content.is_empty() {
                    message.content = message.text();
                }
                message
            }
            Err(_) => {
                let content = extract_content_text(msg_val.get("content"));
                let content = if content.is_empty() {
                    extract_parts_text(msg_val.get("parts"))
                } else {
                    content
                };
                if content.is_empty() {
                    log::warn!(
                        "tasks/send: message content is not a plain string and yielded no text; \
                     role={:?} content={:?}",
                        msg_val.get("role"),
                        msg_val.get("content")
                    );
                }
                A2AMessage::new(
                    msg_val
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("user"),
                    content,
                )
            }
        },
        None => A2AMessage::user(params.to_string()),
    }
}

/// Extracts text from a spec-native `parts` array.
fn extract_parts_text(parts: Option<&Value>) -> String {
    let Some(parts) = parts.and_then(Value::as_array) else {
        return String::new();
    };
    let mut out = String::new();
    for part in parts {
        let text = part
            .get("text")
            .and_then(Value::as_str)
            .or_else(|| part.get("content").and_then(Value::as_str));
        if let Some(text) = text {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(text);
        }
    }
    if out.is_empty() && !parts.is_empty() {
        out = serde_json::to_string(parts).unwrap_or_default();
    }
    out
}

/// Extract readable text from a message's `content`.
///
/// Handles both plain strings `"hi"` and A2A 2.0 structured content objects
/// `{"type":"text","text":"hi"}`: the object form prefers the `text` / `content`
/// fields; when neither is present, the whole JSON is serialized as content,
/// avoiding silently treating structured content as an empty string.
pub(crate) fn extract_content_text(content: Option<&Value>) -> String {
    match content {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => map
            .get("text")
            .or_else(|| map.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| serde_json::to_string(map).unwrap_or_default()),
        Some(v) => serde_json::to_string(v).unwrap_or_default(),
    }
}

/// Build the chain input map from a full message history (P2-2).
///
/// A single-message history keeps its original content (backward compatible);
/// multi-turn histories are joined as `role: content` lines so the chain sees
/// the whole conversation.
pub(crate) fn build_chain_input_from_history(
    history: &[A2AMessage],
    chain: &dyn BaseChain,
) -> HashMap<String, Value> {
    let content = if history.len() == 1 {
        history[0].text()
    } else {
        history
            .iter()
            .map(|m| format!("{}: {}", m.role, m.text()))
            .collect::<Vec<_>>()
            .join("\n")
    };
    build_chain_input(&content, chain)
}

/// Build the chain input map from message content, using the chain's first
/// declared input key (or a fallback `"input"` key).
pub(crate) fn build_chain_input(content: &str, chain: &dyn BaseChain) -> HashMap<String, Value> {
    let mut map = HashMap::new();
    let input_keys = chain.input_keys();
    if let Some(first_key) = input_keys.first() {
        map.insert(first_key.to_string(), Value::String(content.to_string()));
    } else {
        map.insert("input".to_string(), Value::String(content.to_string()));
    }
    map
}

/// Extract the output text from a chain result (first value).
/// Extracts the textual answer from a chain result.
///
/// FA-170: prefer the chain's declared output keys, in declaration order. A
/// `HashMap`'s iteration order is not stable, so the old `values().next()`
/// could pick a sources array (empty answer) or a different string field. When
/// no declared key yields a string, fall back to the lexicographically first
/// string value so the result stays deterministic.
pub(crate) fn extract_output(result: &ChainResult, output_keys: &[&str]) -> String {
    if let Some(value) = output_keys
        .iter()
        .find_map(|key| result.get(*key).and_then(|value| value.as_str()))
    {
        return value.to_string();
    }

    let mut keys: Vec<&String> = result.keys().collect();
    keys.sort();
    keys.into_iter()
        .find_map(|key| result.get(key).and_then(|value| value.as_str()))
        .unwrap_or("")
        .to_string()
}

/// Whether a chain error signals that more input is needed (P2-3).
///
/// `MissingInput` (a required key is absent) and `InputError` (the input is
/// present but incomplete/malformed) are mapped to the `input-required` task
/// state so the client can resume the conversation.
pub(crate) fn is_input_required(e: &ChainError) -> bool {
    matches!(e, ChainError::MissingInput(_) | ChainError::InputError(_))
}

/// Whether a chain error indicates missing/expired authentication credentials
/// so the task should move to `auth-required` instead of `failed`.
///
/// Structured errors are checked first: an [`crate::AuthError`] anywhere in
/// the error source chain always means `auth-required`. Only when no structured
/// marker is present do we fall back to explicit phrase matching, avoiding
/// false positives such as a business error mentioning "downstream returned
/// 401/authentication failed" or a bare "401".
pub(crate) fn is_auth_required(e: &ChainError) -> bool {
    if is_input_required(e) {
        return false;
    }
    let mut source = std::error::Error::source(e);
    while let Some(error) = source {
        if error.downcast_ref::<crate::AuthError>().is_some() {
            return true;
        }
        source = error.source();
    }
    let text = e.to_string().to_ascii_lowercase();
    [
        "authentication required",
        "auth required",
        "auth-required",
        "invalid authentication token",
        "missing authentication",
        "missing bearer token",
        "bearer token required",
        "missing credential",
        "credentials required",
        "missing api key",
        "api key required",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}
