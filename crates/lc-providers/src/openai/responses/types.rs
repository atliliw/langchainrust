// src/language_models/openai/responses/types.rs
//! Type definitions for the OpenAI Responses API.
//!
//! Contains configuration, error types, API response structures,
//! and streaming event types used by the Responses API model.

use lc_core::tools::ToolDefinition;
use lc_core::SensitiveString;
use serde::Deserialize;
use serde_json::json;

// ---------------------------------------------------------------------------
// Builtin tools
// ---------------------------------------------------------------------------

/// Built-in tools available through the Responses API.
#[derive(Debug, Clone)]
pub enum BuiltinTool {
    /// Web search via OpenAI.
    WebSearch,
    /// File search over vector stores.
    FileSearch {
        /// IDs of the vector stores to search.
        vector_store_ids: Vec<String>,
    },
    /// Code interpreter sandbox.
    CodeInterpreter,
    /// Computer use (GUI automation).
    ComputerUse {
        /// Display width for GUI automation.
        display_width: Option<u32>,
        /// Display height for GUI automation.
        display_height: Option<u32>,
    },
}

impl BuiltinTool {
    /// Convert to the JSON value expected by the Responses API `tools` field.
    pub(crate) fn to_api_value(&self) -> serde_json::Value {
        match self {
            BuiltinTool::WebSearch => json!({"type": "web_search"}),
            BuiltinTool::FileSearch { vector_store_ids } => json!({
                "type": "file_search",
                "vector_store_ids": vector_store_ids,
            }),
            BuiltinTool::CodeInterpreter => json!({"type": "code_interpreter"}),
            BuiltinTool::ComputerUse {
                display_width,
                display_height,
            } => {
                let mut val = json!({"type": "computer_use"});
                if let Some(w) = display_width {
                    val["display_width"] = json!(w);
                }
                if let Some(h) = display_height {
                    val["display_height"] = json!(h);
                }
                val
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the Responses API model.
#[derive(Clone)]
pub struct ResponsesConfig {
    /// API key.
    pub api_key: SensitiveString,
    /// Model name (e.g. "gpt-4o").
    pub model: String,
    /// Base URL (defaults to `https://api.openai.com/v1`).
    pub base_url: String,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum output tokens.
    pub max_tokens: Option<usize>,
    /// Top-p nucleus sampling.
    pub top_p: Option<f32>,
    /// Built-in tools to include in every request.
    pub builtin_tools: Vec<BuiltinTool>,
    /// Locally-executed function tools bound via
    /// [binding tools on ResponsesModel](crate::openai::responses::model::ResponsesModel::bind_tools).
    pub tools: Vec<ToolDefinition>,
    /// Request-time credential resolver (0.37.0 F04).
    pub credential_resolver: Option<std::sync::Arc<dyn crate::credential_auth::CredentialResolver>>,
}

impl std::fmt::Debug for ResponsesConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResponsesConfig")
            .field("api_key", &"***")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("top_p", &self.top_p)
            .field("builtin_tools", &self.builtin_tools)
            .field("tools", &self.tools)
            .field(
                "credential_resolver",
                &self.credential_resolver.as_ref().map(|_| "<resolver>"),
            )
            .finish()
    }
}

impl Default for ResponsesConfig {
    fn default() -> Self {
        Self {
            api_key: SensitiveString::default(),
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-4o".to_string(),
            temperature: None,
            max_tokens: None,
            top_p: None,
            builtin_tools: Vec::new(),
            tools: Vec::new(),
            credential_resolver: None,
        }
    }
}

impl ResponsesConfig {
    /// Create a new config with the given API key.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: SensitiveString::new(api_key),
            ..Default::default()
        }
    }

    /// Create config from environment variables.
    ///
    /// Reads `OPENAI_API_KEY` (required), `OPENAI_BASE_URL` and
    /// `OPENAI_MODEL` (optional).
    pub fn from_env() -> Result<Self, ResponsesError> {
        let api_key = std::env::var("OPENAI_API_KEY").map_err(|_| {
            ResponsesError::Api("OPENAI_API_KEY environment variable must be set".to_string())
        })?;
        let base_url = std::env::var("OPENAI_BASE_URL")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
        let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o".to_string());
        Ok(Self {
            api_key: SensitiveString::new(api_key),
            base_url,
            model,
            ..Default::default()
        })
    }

    /// Set the model name.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set the base URL.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Set the temperature.
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Set the max output tokens.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Attaches a request-time credential resolver (0.37.0 F04).
    pub fn with_credential_resolver(
        mut self,
        resolver: std::sync::Arc<dyn crate::credential_auth::CredentialResolver>,
    ) -> Self {
        self.credential_resolver = Some(resolver);
        self
    }

    /// Add a built-in tool.
    pub fn with_builtin_tool(mut self, tool: BuiltinTool) -> Self {
        self.builtin_tools.push(tool);
        self
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors produced by the Responses API model.
#[derive(Debug)]
#[non_exhaustive]
pub enum ResponsesError {
    /// HTTP transport error.
    Http(String),
    /// API returned a non-success status.
    Api(String),
    /// Response parsing error.
    Parse(String),
    /// The SSE stream ended before a terminal event (`response.completed`,
    /// `response.failed`, `error`, or `[DONE]`) — the connection was truncated
    /// and the partial output must not be reported as a complete answer.
    StreamInterrupted(String),
}

impl std::fmt::Display for ResponsesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResponsesError::Http(msg) => write!(f, "HTTP error: {}", msg),
            ResponsesError::Api(msg) => write!(f, "API error: {}", msg),
            ResponsesError::Parse(msg) => write!(f, "Parse error: {}", msg),
            ResponsesError::StreamInterrupted(msg) => write!(f, "Stream interrupted: {}", msg),
        }
    }
}

impl std::error::Error for ResponsesError {}

// ---------------------------------------------------------------------------
// Response structures
// ---------------------------------------------------------------------------

/// Top-level response from the `/v1/responses` endpoint.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesApiResponse {
    pub id: String,
    pub object: Option<String>,
    pub model: Option<String>,
    pub output: Vec<ResponsesOutputItem>,
    pub usage: Option<ResponsesUsage>,
}

/// A single item in the `output` array.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum ResponsesOutputItem {
    /// A text message from the model.
    #[serde(rename = "message")]
    Message(ResponsesMessage),
    /// A web search call.
    #[serde(rename = "web_search_call")]
    WebSearchCall(ResponsesWebSearchCall),
    /// A file search call.
    #[serde(rename = "file_search_call")]
    FileSearchCall(ResponsesFileSearchCall),
    /// A code interpreter call.
    #[serde(rename = "code_interpreter_call")]
    CodeInterpreterCall(ResponsesCodeInterpreterCall),
    /// A computer use call.
    #[serde(rename = "computer_call")]
    ComputerCall(ResponsesComputerCall),
    /// A custom-tool function call requested by the model.
    ///
    /// 0.25.0: without this variant every function-calling response failed to
    /// deserialize (an unknown enum tag rejects the whole `output` array).
    #[serde(rename = "function_call")]
    FunctionCall(ResponsesFunctionCall),
    /// Reasoning trace emitted by reasoning models. Carried as raw JSON — it
    /// is not model output and must not break deserialization; the payload is
    /// not surfaced on `LLMResult` in 0.25.0.
    #[serde(rename = "reasoning")]
    #[allow(dead_code)]
    Reasoning(serde_json::Value),
}

/// A `function_call` output item.
///
/// `call_id` is the identifier a later `function_call_output` history item
/// pairs with; `arguments` is a JSON-encoded **string** on the wire.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesFunctionCall {
    /// Server-side item id (`fc_...`).
    pub id: Option<String>,
    /// Call id echoed back by `function_call_output`.
    pub call_id: String,
    pub name: String,
    pub arguments: String,
    pub status: Option<String>,
}

/// Message output item.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesMessage {
    pub id: Option<String>,
    pub role: Option<String>,
    pub content: Vec<ResponsesContentPart>,
    pub status: Option<String>,
}

/// Content part inside a message.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub(crate) enum ResponsesContentPart {
    #[serde(rename = "output_text")]
    OutputText(ResponsesOutputText),
    #[serde(rename = "refusal")]
    Refusal(ResponsesRefusal),
}

/// Text content part.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesOutputText {
    pub text: String,
    #[serde(default)]
    pub annotations: Vec<serde_json::Value>,
}

/// Refusal content part.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesRefusal {
    pub refusal: String,
}

/// Web search call output.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesWebSearchCall {
    pub id: String,
    pub status: String,
    pub query: Option<String>,
}

/// File search call output.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesFileSearchCall {
    pub id: String,
    pub status: String,
    pub query: Option<String>,
}

/// Code interpreter call output.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesCodeInterpreterCall {
    pub id: String,
    pub code: Option<String>,
    pub results: Option<Vec<serde_json::Value>>,
    pub status: Option<String>,
}

/// Computer use call output.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesComputerCall {
    pub id: String,
    pub action: Option<serde_json::Value>,
    pub status: Option<String>,
}

/// Token usage from the Responses API.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
}

// ---------------------------------------------------------------------------
// Stream structures
// ---------------------------------------------------------------------------

/// SSE event types for the Responses API streaming.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
#[serde(tag = "type")]
pub(crate) enum ResponsesStreamEvent {
    /// Emitted when the response object is created.
    #[serde(rename = "response.created")]
    Created(serde_json::Value),
    /// In-progress output item added.
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded(serde_json::Value),
    /// Content part added to an output item.
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded(serde_json::Value),
    /// Text delta for output_text.
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta(ResponsesTextDelta),
    /// Text content part completed.
    #[serde(rename = "response.output_text.done")]
    OutputTextDone(serde_json::Value),
    /// Content part completed.
    #[serde(rename = "response.content_part.done")]
    ContentPartDone(serde_json::Value),
    /// Output item completed.
    #[serde(rename = "response.output_item.done")]
    OutputItemDone(ResponsesOutputItemDone),
    /// Web search call in progress.
    #[serde(rename = "response.web_search_call.in_progress")]
    WebSearchInProgress(serde_json::Value),
    /// Web search call searching.
    #[serde(rename = "response.web_search_call.searching")]
    WebSearchSearching(serde_json::Value),
    /// Web search call completed.
    #[serde(rename = "response.web_search_call.completed")]
    WebSearchCompleted(serde_json::Value),
    /// Code interpreter call in progress.
    #[serde(rename = "response.code_interpreter_call.in_progress")]
    CodeInterpreterInProgress(serde_json::Value),
    /// Code interpreter call code delta.
    #[serde(rename = "response.code_interpreter_call.code_delta")]
    CodeInterpreterCodeDelta(serde_json::Value),
    /// Code interpreter call completed.
    #[serde(rename = "response.code_interpreter_call.completed")]
    CodeInterpreterCompleted(serde_json::Value),
    /// File search call in progress.
    #[serde(rename = "response.file_search_call.in_progress")]
    FileSearchInProgress(serde_json::Value),
    /// File search call completed.
    #[serde(rename = "response.file_search_call.completed")]
    FileSearchCompleted(serde_json::Value),
    /// Response completed.
    #[serde(rename = "response.completed")]
    Completed(ResponsesCompletedEvent),
    /// Response failed server-side.
    #[serde(rename = "response.failed")]
    Failed(serde_json::Value),
    /// Response finished incomplete (e.g. safety or token limits).
    #[serde(rename = "response.incomplete")]
    Incomplete(serde_json::Value),
    /// Top-level stream error event.
    #[serde(rename = "error")]
    Error(ResponsesStreamError),
}

/// `response.output_item.done` event payload.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesOutputItemDone {
    #[serde(default)]
    pub output_index: usize,
    pub item: ResponsesOutputItem,
}

/// Top-level stream error event. The API nests the message under `error`,
/// but tolerate a flat `message` shape too.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesStreamError {
    pub code: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub error: Option<ResponsesStreamErrorBody>,
}

impl ResponsesStreamError {
    pub(crate) fn message(&self) -> String {
        if let Some(body) = &self.error {
            return body.message.clone();
        }
        if let Some(message) = &self.message {
            return message.clone();
        }
        self.code
            .clone()
            .unwrap_or_else(|| "unknown streaming error".to_string())
    }
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesStreamErrorBody {
    #[serde(default)]
    pub code: Option<String>,
    pub message: String,
}

/// Text delta payload.
#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesTextDelta {
    pub delta: String,
}

/// Completed event payload (contains full response).
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub(crate) struct ResponsesCompletedEvent {
    pub response: ResponsesApiResponse,
}
