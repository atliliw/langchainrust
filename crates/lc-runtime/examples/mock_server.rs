//! Runs the runtime with a deterministic mock backend (no provider key).
//!
//! ```bash
//! cargo run -p lc-runtime --example mock_server
//! curl -s localhost:8099/healthz
//! curl -s -H 'Authorization: Bearer dev-token' \
//!   -H 'content-type: application/json' \
//!   -d '{"session_id":"demo","messages":[{"role":"user","content":"hi"}]}' \
//!   localhost:8099/v1/chat/completions
//! ```

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;

use lc_agents::ChatBackend;
use lc_core::language_models::{LLMResult, StreamChunk, TokenUsage};
use lc_runtime::{run, MemorySessionStore, RuntimeConfig};
use lc_schema::Message;

#[derive(Clone)]
struct MockBackend;

impl MockBackend {
    fn usage() -> TokenUsage {
        TokenUsage {
            prompt_tokens: 4,
            completion_tokens: 6,
            total_tokens: 10,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        }
    }

    fn last_user(messages: &[Message]) -> String {
        messages
            .iter()
            .rev()
            .find(|message| message.message_type == lc_schema::MessageType::Human)
            .map(|message| message.content.clone())
            .unwrap_or_default()
    }
}

#[async_trait]
impl ChatBackend for MockBackend {
    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        Ok(LLMResult {
            content: format!("echo: {}", Self::last_user(&messages)),
            model: "mock".to_string(),
            token_usage: Some(Self::usage()),
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String> {
        let reply = format!("echo: {}", Self::last_user(&messages));
        let chunks = vec![
            StreamChunk {
                text: reply.clone(),
                ..StreamChunk::default()
            },
            StreamChunk {
                text: String::new(),
                token_usage: Some(Self::usage()),
                ..StreamChunk::default()
            },
        ];
        Ok(Box::pin(futures_util::stream::iter(
            chunks.into_iter().map(Ok),
        )))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let config = RuntimeConfig {
        bind: "127.0.0.1:8099".to_string(),
        api_keys: vec!["dev-token".to_string()],
        model: "mock-model".to_string(),
        max_messages: 20,
        max_sessions: 1024,
        session_scope_by_key: false,
        request_timeout_secs: 10,
    };
    let sessions = Arc::new(
        MemorySessionStore::new(config.max_messages).with_max_sessions(config.max_sessions),
    );
    run(Arc::new(MockBackend), config, sessions).await
}
