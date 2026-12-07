//! MCP Completion - completion types and `completion/complete` handling
//!
//! MCP Completion lets a Server provide autocomplete suggestions for prompt arguments or resource URIs.

use crate::protocol::MCPError;
use async_trait::async_trait;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A completion reference type.
///
/// Wire shape (MCP): `{"type": "ref/prompt", "name": "..."}` or
/// `{"type": "ref/resource", "uri": "..."}`. Both optional identifiers are
/// kept so either reference kind round-trips.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRef {
    /// Reference type (`ref/prompt` or `ref/resource`)
    #[serde(rename = "type")]
    pub ref_type: String,
    /// URI of the resource being completed (resource references)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// Prompt name being completed (prompt references)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Completion request argument
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionArgument {
    /// Argument name
    pub name: String,
    /// Current argument value (used to provide completion suggestions)
    pub value: String,
}

/// `completion/complete` request parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRequest {
    /// The reference being completed (wire field `ref`)
    #[serde(rename = "ref", alias = "reference")]
    pub reference: CompletionRef,
    /// The completion argument
    pub argument: CompletionArgument,
}

/// A completion value
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionValue {
    /// Display label of the completion suggestion
    pub label: String,
    /// Optional description of the completion suggestion
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// `completion/complete` response.
///
/// MCP wire shape wraps the suggestions in a `completion` object whose
/// `values` are **strings**:
/// `{"completion": {"values": ["a"], "total": 1, "hasMore": false}}`.
/// The manual serde impls keep the richer in-process [`CompletionValue`] API
/// while emitting/accepting the protocol shape (and the legacy flat form).
#[derive(Debug, Clone)]
pub struct CompletionResult {
    /// List of completion suggestions
    pub values: Vec<CompletionValue>,
    /// Optional total number of completions
    pub total: Option<usize>,
    /// Whether more completion suggestions are available
    pub has_more: bool,
}

#[derive(Serialize)]
struct WireCompletion<'a> {
    completion: WireCompletionBody<'a>,
}

#[derive(Serialize)]
struct WireCompletionBody<'a> {
    values: Vec<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total: Option<usize>,
    #[serde(rename = "hasMore")]
    has_more: bool,
}

impl Serialize for CompletionResult {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        WireCompletion {
            completion: WireCompletionBody {
                values: self
                    .values
                    .iter()
                    .map(|value| value.label.as_str())
                    .collect(),
                total: self.total,
                has_more: self.has_more,
            },
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CompletionResult {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;

        let value = serde_json::Value::deserialize(deserializer)?;
        let body = value.get("completion").unwrap_or(&value);
        let values_value = body
            .get("values")
            .ok_or_else(|| D::Error::missing_field("values"))?;
        let values_array = values_value
            .as_array()
            .ok_or_else(|| D::Error::custom("completion values must be an array"))?;

        let mut values = Vec::with_capacity(values_array.len());
        for item in values_array {
            match item {
                serde_json::Value::String(label) => values.push(CompletionValue {
                    label: label.clone(),
                    description: None,
                }),
                serde_json::Value::Object(object) => {
                    let label = object
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            D::Error::custom("completion value object missing `label`")
                        })?;
                    values.push(CompletionValue {
                        label: label.to_string(),
                        description: object
                            .get("description")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_string),
                    });
                }
                _ => {
                    return Err(D::Error::custom(
                        "completion values must be strings (or label objects)",
                    ))
                }
            }
        }

        Ok(Self {
            values,
            total: body
                .get("total")
                .and_then(serde_json::Value::as_u64)
                .map(|total| total as usize),
            has_more: body
                .get("hasMore")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        })
    }
}

/// Completion provider: once a server registers, `completion/complete` has a data source.
///
/// When nothing is registered the method still returns `method_not_found` (an honest boundary, no pretending to support it).
#[async_trait]
pub trait CompletionProvider: Send + Sync {
    /// Returns the suggestion list for a completion request.
    async fn complete(&self, request: &CompletionRequest) -> Result<CompletionResult, MCPError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completion_ref_serialization() {
        let ref_val = CompletionRef {
            ref_type: "ref/prompt".to_string(),
            uri: Some("prompt://code_review".to_string()),
            name: None,
        };
        let json = serde_json::to_string(&ref_val).unwrap();
        assert!(json.contains("\"type\":\"ref/prompt\""));
        assert!(json.contains("\"uri\":\"prompt://code_review\""));
    }

    #[test]
    fn test_completion_argument_serialization() {
        let arg = CompletionArgument {
            name: "language".to_string(),
            value: "ru".to_string(),
        };
        let json = serde_json::to_string(&arg).unwrap();
        assert!(json.contains("\"name\":\"language\""));
        assert!(json.contains("\"value\":\"ru\""));
    }

    #[test]
    fn test_completion_request_serialization() {
        let req = CompletionRequest {
            reference: CompletionRef {
                ref_type: "ref/prompt".to_string(),
                uri: Some("prompt://code_review".to_string()),
                name: None,
            },
            argument: CompletionArgument {
                name: "language".to_string(),
                value: "ru".to_string(),
            },
        };
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("\"ref\""));
        assert!(json.contains("\"argument\""));
    }

    #[test]
    fn test_completion_value_with_description() {
        let val = CompletionValue {
            label: "rust".to_string(),
            description: Some("Rust programming language".to_string()),
        };
        let json = serde_json::to_string(&val).unwrap();
        assert!(json.contains("\"label\":\"rust\""));
        assert!(json.contains("\"description\""));
    }

    #[test]
    fn test_completion_value_without_description() {
        let val = CompletionValue {
            label: "python".to_string(),
            description: None,
        };
        let json = serde_json::to_string(&val).unwrap();
        assert!(!json.contains("description"));
    }

    #[test]
    fn test_completion_result_deserialization() {
        let json = r#"{"values":[{"label":"rust"},{"label":"ruby"}],"total":2,"hasMore":false}"#;
        let result: CompletionResult = serde_json::from_str(json).unwrap();
        assert_eq!(result.values.len(), 2);
        assert_eq!(result.values[0].label, "rust");
        assert_eq!(result.total, Some(2));
        assert!(!result.has_more);
    }

    #[test]
    fn test_completion_result_defaults() {
        let json = r#"{"values":[{"label":"rust"}]}"#;
        let result: CompletionResult = serde_json::from_str(json).unwrap();
        assert!(result.total.is_none());
        assert!(!result.has_more);
    }

    /// MCP wire shape: `{"completion": {"values": ["str"], ...}}` with string
    /// suggestions, not a flat object array.
    #[test]
    fn completion_result_uses_protocol_wire_shape() {
        let json = r#"{"completion":{"values":["rust","ruby"],"total":2,"hasMore":true}}"#;
        let result: CompletionResult = serde_json::from_str(json).unwrap();
        assert_eq!(
            result
                .values
                .iter()
                .map(|value| value.label.as_str())
                .collect::<Vec<_>>(),
            vec!["rust", "ruby"]
        );
        assert_eq!(result.total, Some(2));
        assert!(result.has_more);

        let encoded = serde_json::to_value(&result).unwrap();
        assert_eq!(
            encoded["completion"]["values"],
            serde_json::json!(["rust", "ruby"])
        );
        assert_eq!(encoded["completion"]["hasMore"], serde_json::json!(true));
        assert!(encoded.get("values").is_none(), "{encoded}");
    }

    /// Standard prompt references use `name` (not `uri`), and the request field
    /// is `ref`.
    #[test]
    fn completion_request_uses_protocol_reference_shape() {
        let request = CompletionRequest {
            reference: CompletionRef {
                ref_type: "ref/prompt".to_string(),
                uri: None,
                name: Some("code_review".to_string()),
            },
            argument: CompletionArgument {
                name: "language".to_string(),
                value: "ru".to_string(),
            },
        };
        let encoded = serde_json::to_value(&request).unwrap();
        assert_eq!(encoded["ref"]["type"], "ref/prompt");
        assert_eq!(encoded["ref"]["name"], "code_review");
        assert!(encoded["ref"].get("uri").is_none());
        assert!(encoded.get("reference").is_none());
    }
}
