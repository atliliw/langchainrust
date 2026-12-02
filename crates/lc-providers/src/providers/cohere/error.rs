// lc-providers/src/providers/cohere/error.rs
//! Error types for the Cohere provider.

/// Cohere error type.
#[derive(Debug)]
#[non_exhaustive]
pub enum CohereError {
    /// Configuration error (capability negotiation).
    Config(String),
    /// HTTP request error.
    Http(String),
    /// API error (non-2xx response).
    Api(String),
    /// Response parsing error.
    Parse(String),
    /// M-8: the stream closed before a terminal `message-end` event was seen —
    /// the connection was truncated, so the partial reply must not be treated
    /// as complete.
    StreamInterrupted(String),
}

impl std::fmt::Display for CohereError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CohereError::Config(msg) => write!(f, "Cohere config error: {}", msg),
            CohereError::Http(msg) => write!(f, "Cohere HTTP error: {}", msg),
            CohereError::Api(msg) => write!(f, "Cohere API error: {}", msg),
            CohereError::Parse(msg) => write!(f, "Cohere parse error: {}", msg),
            CohereError::StreamInterrupted(msg) => write!(f, "Cohere stream interrupted: {}", msg),
        }
    }
}

impl std::error::Error for CohereError {}

impl From<String> for CohereError {
    fn from(s: String) -> Self {
        CohereError::Api(s)
    }
}
