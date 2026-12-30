use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

/// One content part of an A2A message.
///
/// The A2A wire format carries `parts: [{kind: "text", text: "..."}, ...]`.
/// `data` and `file` parts are preserved verbatim so an unknown part type is
/// never silently dropped.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum A2APart {
    /// Plain text part.
    Text {
        /// Part text.
        text: String,
    },
    /// Structured data part (shape is application-defined).
    Data {
        /// Raw JSON data.
        data: Value,
    },
    /// File reference part (shape is application-defined).
    File {
        /// Raw file descriptor.
        file: Value,
    },
}

/// A message within an A2A task.
///
/// Wire shape (A2A spec):
/// `{ "kind": "message", "messageId": "...", "role": "user",
///    "parts": [...], "contextId": "...", "taskId": "..." }`.
///
/// The legacy flattened `content` field is still emitted when non-empty and
/// accepted on input, so pre-parts peers keep interoperating.
#[derive(Debug, Clone)]
pub struct A2AMessage {
    /// Role of the message sender (e.g. "user", "agent").
    pub role: String,
    /// Flattened text content.
    ///
    /// Kept for backward compatibility with pre-parts callers. New code should
    /// prefer [`A2AMessage::text`], which also understands `parts`.
    pub content: String,
    /// Structured A2A content parts (the spec-native representation).
    pub parts: Vec<A2APart>,
    /// Unique message id (`messageId` on the wire).
    pub message_id: Option<String>,
    /// Context this message belongs to (`contextId`), grouping related tasks.
    pub context_id: Option<String>,
    /// Task this message belongs to (`taskId`), when continuing a task.
    pub task_id: Option<String>,
}

impl A2AMessage {
    /// Create a new message.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        let content = content.into();
        Self {
            role: role.into(),
            parts: vec![A2APart::Text {
                text: content.clone(),
            }],
            content,
            message_id: None,
            context_id: None,
            task_id: None,
        }
    }

    /// Returns the message text, preferring `content` and falling back to the
    /// concatenated `parts` (spec-native input). Non-text parts are serialized
    /// as JSON when no text part exists, so structured input is not lost.
    pub fn text(&self) -> String {
        if !self.content.is_empty() {
            return self.content.clone();
        }
        let mut out = String::new();
        for part in &self.parts {
            if let A2APart::Text { text } = part {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(text);
            }
        }
        if out.is_empty() && !self.parts.is_empty() {
            out = serde_json::to_string(&self.parts).unwrap_or_default();
        }
        out
    }

    /// Create a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Create an agent message.
    pub fn agent(content: impl Into<String>) -> Self {
        Self::new("agent", content)
    }

    /// Set the wire `messageId`.
    pub fn with_message_id(mut self, id: impl Into<String>) -> Self {
        self.message_id = Some(id.into());
        self
    }

    /// Set the wire `contextId`.
    pub fn with_context_id(mut self, id: impl Into<String>) -> Self {
        self.context_id = Some(id.into());
        self
    }

    /// Set the wire `taskId`.
    pub fn with_task_id(mut self, id: impl Into<String>) -> Self {
        self.task_id = Some(id.into());
        self
    }
}

impl Serialize for A2AMessage {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("kind", "message")?;
        if let Some(message_id) = &self.message_id {
            map.serialize_entry("messageId", message_id)?;
        }
        map.serialize_entry("role", &self.role)?;
        if !self.parts.is_empty() {
            map.serialize_entry("parts", &self.parts)?;
        }
        if let Some(context_id) = &self.context_id {
            map.serialize_entry("contextId", context_id)?;
        }
        if let Some(task_id) = &self.task_id {
            map.serialize_entry("taskId", task_id)?;
        }
        // Legacy flattened text for pre-parts readers.
        if !self.content.is_empty() {
            map.serialize_entry("content", &self.content)?;
        }
        map.end()
    }
}

/// Deserialization helper: every field is optional/defaulted so legacy
/// `{role, content}` payloads, spec `{kind, role, parts}` payloads, and mixed
/// shapes all decode.
#[derive(Deserialize)]
struct A2AMessageWire {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    parts: Vec<Value>,
    #[serde(default, rename = "messageId")]
    message_id: Option<String>,
    #[serde(default, rename = "contextId")]
    context_id: Option<String>,
    #[serde(default, rename = "taskId")]
    task_id: Option<String>,
}

impl<'de> Deserialize<'de> for A2AMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = A2AMessageWire::deserialize(deserializer)?;
        let mut message = Self {
            role: wire.role,
            content: wire.content,
            parts: wire
                .parts
                .into_iter()
                .map(|mut part| {
                    if part.get("kind").is_none() {
                        let tag = super::part::untagged_content(&part)
                            .map_err(serde::de::Error::custom)?;
                        part["kind"] = Value::String(tag.into());
                    }
                    serde_json::from_value(part).map_err(serde::de::Error::custom)
                })
                .collect::<Result<Vec<_>, D::Error>>()?,
            message_id: wire.message_id,
            context_id: wire.context_id,
            task_id: wire.task_id,
        };
        // Spec-native input carries text only in `parts`; normalize it so the
        // legacy `content` field is populated for every downstream consumer.
        if message.content.is_empty() {
            message.content = message.text();
        }
        Ok(message)
    }
}
