//! Offline fixtures for application tests. Tools configured by the caller still run.

use crate::{
    language_models::ProviderError, BaseChatModel, BaseLanguageModel, LLMResult, Message, Runnable,
    RunnableConfig, StreamChunk,
};
use async_trait::async_trait;
use futures_util::{stream, Stream};
use std::{
    collections::VecDeque,
    pin::Pin,
    sync::{Arc, Mutex},
};

/// A FIFO script of text replies. Each call consumes one reply, including retries.
/// Clones share the queue. Use separate scripts for independent concurrent runs.
/// Streaming emits one complete chunk. No network, credentials or token usage
/// are involved. Use JSON tool mode to script calls to real, trusted tools.
#[derive(Clone)]
pub struct ScriptedChat {
    replies: Arc<Mutex<VecDeque<String>>>,
}

impl ScriptedChat {
    /// Create a finite script. Calls after exhaustion return a configuration error.
    pub fn new(replies: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(replies.into_iter().map(Into::into).collect())),
        }
    }

    /// Number of unconsumed replies, shared across clones.
    pub fn remaining(&self) -> usize {
        self.replies.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn next_reply(&self) -> Result<String, ProviderError> {
        self.replies.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
            .ok_or_else(|| ProviderError::Config("ScriptedChat exhausted. Supply one reply per model call, including tools and retries.".into()))
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for ScriptedChat {
    type Error = ProviderError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, config).await
    }
}

impl BaseLanguageModel<Vec<Message>, LLMResult> for ScriptedChat {
    fn model_name(&self) -> &str {
        "scripted-chat"
    }
    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }
    fn temperature(&self) -> Option<f32> {
        None
    }
    fn max_tokens(&self) -> Option<usize> {
        None
    }
    fn with_temperature(self, _: f32) -> Self {
        self
    }
    fn with_max_tokens(self, _: usize) -> Self {
        self
    }
}

#[async_trait]
impl BaseChatModel for ScriptedChat {
    async fn chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        Ok(LLMResult {
            content: self.next_reply()?,
            model: self.model_name().into(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: Some("stop".into()),
        })
    }

    async fn stream_chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        let mut chunk = StreamChunk::new(self.next_reply()?);
        chunk.finish_reason = Some("stop".into());
        Ok(Box::pin(stream::iter([Ok(chunk)])))
    }
}
