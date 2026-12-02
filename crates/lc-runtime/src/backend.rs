//! Backend adapter for a chat model.

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;

use lc_agents::ChatBackend;
use lc_core::language_models::{BaseChatModel, LLMResult, StreamChunk};
use lc_providers::ProviderError;
use lc_schema::Message;

type Model = Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>;

/// Adapts an `Arc<dyn BaseChatModel>` into a [`ChatBackend`].
pub struct ModelBackend {
    model: Model,
}

impl ModelBackend {
    /// Wraps a chat model.
    pub fn new(model: Model) -> Self {
        Self { model }
    }
}

#[async_trait]
impl ChatBackend for ModelBackend {
    fn ready(&self) -> Result<(), String> {
        if self.model.model_name().is_empty() {
            Err("model name is empty".to_string())
        } else {
            Ok(())
        }
    }

    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        self.model
            .chat(messages, None)
            .await
            .map_err(|e| e.to_string())
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn futures_util::Stream<Item = Result<StreamChunk, String>> + Send>>, String>
    {
        let stream = self
            .model
            .stream_chat(messages, None)
            .await
            .map_err(|e| e.to_string())?;
        Ok(Box::pin(stream.map(|item| item.map_err(|e| e.to_string()))))
    }
}
