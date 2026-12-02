// src/language_models/providers/anthropic/error.rs
//! Anthropic error types.

/// Errors that can occur when interacting with the Anthropic API.
#[derive(Debug)]
#[non_exhaustive]
pub enum AnthropicError {
    /// Configuration error (missing credentials, capability negotiation).
    Config(String),
    /// HTTP request error.
    Http(String),
    /// API returned an error.
    Api(String),
    /// Response parsing error.
    Parse(String),
    /// The SSE stream ended before the terminal `message_stop` event — the
    /// connection dropped mid-generation and the partial output is truncated
    /// (A12).
    StreamInterrupted(String),
}

impl std::fmt::Display for AnthropicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnthropicError::Config(msg) => write!(f, "config error: {}", msg),
            AnthropicError::Http(msg) => write!(f, "HTTP error: {}", msg),
            AnthropicError::Api(msg) => write!(f, "API error: {}", msg),
            AnthropicError::Parse(msg) => write!(f, "Parse error: {}", msg),
            AnthropicError::StreamInterrupted(msg) => write!(
                f,
                "stream interrupted before message_stop (output truncated): {}",
                msg
            ),
        }
    }
}

impl std::error::Error for AnthropicError {}

// L2 fix: add From<String> for AnthropicError, matching OpenAIError pattern
impl From<String> for AnthropicError {
    fn from(s: String) -> Self {
        AnthropicError::Api(s)
    }
}
