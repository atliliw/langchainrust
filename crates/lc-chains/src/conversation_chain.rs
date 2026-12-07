// lc-chains/src/conversation_chain.rs
//! Conversation Chain
//!
//! A Chain with memory, supporting multi-turn conversations.

use async_trait::async_trait;
use futures_util::StreamExt;
use lc_core::runnables::RunnableConfig;
use lc_core::BaseChatModel;
use lc_memory::{BaseMemory, ConversationBufferMemory};
use lc_providers::{wrap_chat_model, ProviderError};
use lc_schema::Message;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::base::{
    run_chain_with_callbacks, stream_chain_with_callbacks, BaseChain, ChainError, ChainResult,
    ChainStream, StreamToken,
};
use crate::BoxedChatModel;

/// Conversation Chain
///
/// A Chain with memory that automatically saves and loads conversation history.
pub struct ConversationChain {
    llm: BoxedChatModel,
    memory: Arc<Mutex<dyn BaseMemory>>,
    system_prompt: Option<String>,
    input_key: String,
    output_key: String,
    name: String,
    verbose: bool,
}

impl ConversationChain {
    /// Create a new ConversationChain.
    ///
    /// # Arguments
    /// * `llm` - LLM client (any type implementing BaseChatModel)
    /// * `memory` - Conversation memory
    pub fn new<L>(llm: L, memory: ConversationBufferMemory) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self::from_memory(llm, Arc::new(Mutex::new(memory.with_return_messages(true))))
    }

    /// Create a ConversationChain from any [`BaseMemory`] implementation.
    ///
    /// Unlike [`ConversationChain::new`] (which takes the concrete
    /// `ConversationBufferMemory`), this accepts any memory — window, summary,
    /// vector-store, persistent — so the chain's memory is pluggable without
    /// changing the chain source.
    pub fn from_memory<L>(llm: L, memory: Arc<Mutex<dyn BaseMemory>>) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self::from_wrapped_memory(wrap_chat_model(llm), memory)
    }

    /// Construct from an already-wrapped model (internal builder path).
    pub(crate) fn from_wrapped_memory(
        llm: BoxedChatModel,
        memory: Arc<Mutex<dyn BaseMemory>>,
    ) -> Self {
        Self {
            llm,
            memory,
            system_prompt: None,
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            name: "conversation_chain".to_string(),
            verbose: false,
        }
    }

    /// Set system prompt.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set input key name.
    pub fn with_input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = key.into();
        self
    }

    /// Set output key name.
    pub fn with_output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = key.into();
        self
    }

    /// Set chain name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set verbose mode.
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Get memory reference.
    pub fn memory(&self) -> &Arc<Mutex<dyn BaseMemory>> {
        &self.memory
    }

    /// Create a [`ConversationChainBuilder`] from an LLM.
    pub fn builder<L>(llm: L) -> ConversationChainBuilder
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        ConversationChainBuilder::new(llm)
    }

    /// Clear memory.
    pub async fn clear_memory(&self) -> Result<(), ChainError> {
        let mut memory = self.memory.lock().await;
        memory
            .clear()
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Failed to clear memory: {}", e)))?;
        Ok(())
    }

    /// Simplified prediction interface.
    ///
    /// Takes a user input string, returns AI response string.
    pub async fn predict(&self, input: impl Into<String>) -> Result<String, ChainError> {
        let inputs = HashMap::from([(self.input_key.clone(), Value::String(input.into()))]);

        let result = self.invoke(inputs).await?;

        result
            .get(&self.output_key)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| ChainError::OutputError("Missing output".to_string()))
    }

    /// Prepare message list.
    ///
    /// Combines system prompt, history messages, and current user input.
    pub fn prepare_messages(&self, input: &str, history_messages: &[Message]) -> Vec<Message> {
        let mut messages = Vec::new();

        if let Some(system_prompt) = &self.system_prompt {
            messages.push(Message::system(system_prompt));
        }

        for msg in history_messages {
            messages.push(msg.clone());
        }

        messages.push(Message::human(input));

        messages
    }

    /// Load history messages through the memory trait's `load_memory_variables`.
    ///
    /// Accepts any memory shape (array of `Message` objects or a rendered
    /// history string); the current input is forwarded so input-aware memories
    /// (e.g. `VectorStoreRetrieverMemory`) can use it as the retrieval query.
    async fn load_history(&self, input: &str) -> Result<Vec<Message>, ChainError> {
        let memory = self.memory.lock().await;
        // FA-122: address the memory with its own configured key. The chain's
        // `input_key` only names the invoke-input map entry; public setters must
        // not desynchronise it from the memory (e.g. the default buffer's
        // `"input"`).
        let memory_key = memory.input_key().to_string();
        let inputs = HashMap::from([(memory_key, input.to_string())]);
        let vars = memory
            .load_memory_variables(&inputs)
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Failed to load memory: {}", e)))?;
        Ok(crate::base::variables_to_messages(&vars))
    }

    /// Save conversation context.
    async fn save_context(&self, input: &str, output: &str) -> Result<(), ChainError> {
        let mut memory = self.memory.lock().await;

        // FA-122: use the memory's own configured keys. `with_input_key` /
        // `with_output_key` change only the chain's invoke/output map keys; they
        // must not make `save_context` address the memory with keys it does not
        // recognise (which failed with `Missing input key`).
        let input_key = memory.input_key().to_string();
        let output_key = memory.output_key().to_string();
        let inputs = HashMap::from([(input_key, input.to_string())]);
        let outputs = HashMap::from([(output_key, output.to_string())]);

        memory
            .save_context(&inputs, &outputs)
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Failed to save context: {}", e)))?;

        Ok(())
    }

    /// M-20: the config-aware invoke body. `config` is threaded into the LLM call
    /// so sampling overrides, cancellation and LLM callbacks reach the provider;
    /// the config-less `invoke` (None) and `invoke_with_config` (the caller's
    /// config, wrapped in chain-callback dispatch) share this one path.
    async fn invoke_inner(
        &self,
        inputs: HashMap<String, Value>,
        config: Option<&RunnableConfig>,
    ) -> Result<ChainResult, ChainError> {
        self.validate_inputs(&inputs)?;

        let input = inputs
            .get(&self.input_key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ChainError::MissingInput(self.input_key.clone()))?;

        if self.verbose {
            log::debug!("\n=== ConversationChain execution ===");
            log::debug!("User input: {}", input);
        }

        let history_messages = self.load_history(input).await?;

        if self.verbose && !history_messages.is_empty() {
            log::debug!("History message count: {}", history_messages.len());
        }

        let messages = self.prepare_messages(input, &history_messages);

        if self.verbose {
            log::debug!("Total message count: {}", messages.len());
        }

        let result = self
            .llm
            .invoke(messages, config.cloned())
            .await
            .map_err(|e| ChainError::ExecutionError(format!("LLM call failed: {}", e)))?;

        let output = result.content;

        if self.verbose {
            log::debug!("AI response: {}", output);
        }

        self.save_context(input, &output).await?;

        if self.verbose {
            log::debug!("=== ConversationChain complete ===\n");
        }

        let mut result = HashMap::new();
        result.insert(self.output_key.clone(), Value::String(output));

        Ok(result)
    }

    /// M-20: the config-aware streaming body; see [`Self::invoke_inner`].
    async fn stream_inner(
        &self,
        inputs: HashMap<String, Value>,
        config: Option<&RunnableConfig>,
    ) -> Result<ChainStream, ChainError> {
        self.validate_inputs(&inputs)?;

        let input = inputs
            .get(&self.input_key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ChainError::MissingInput(self.input_key.clone()))?;

        let history_messages = self.load_history(input).await?;

        let messages = self.prepare_messages(input, &history_messages);

        let llm_stream = self
            .llm
            .stream_chat(messages, config.cloned())
            .await
            .map_err(|e| ChainError::StreamError(format!("LLM stream failed: {}", e)))?;

        let memory = self.memory.clone();
        let input_str = input.to_string();

        // P1-4: queue tokens through an unbounded channel instead of `try_lock`
        // on a shared mutex. The map closure's sync sender never drops a token,
        // so the memory write sees the full output rather than a truncated one.
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        // A token stream that fails mid-flight leaves only a prefix; that prefix
        // must not be persisted as a complete turn.
        let failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let failed_for_stream = failed.clone();

        let stream = llm_stream.map(move |result| match result {
            Ok(chunk) => {
                let _ = tx.send(chunk.text.clone());
                Ok(StreamToken {
                    token: chunk.text,
                    is_final: false,
                })
            }
            Err(e) => {
                failed_for_stream.store(true, std::sync::atomic::Ordering::SeqCst);
                Err(ChainError::StreamError(format!(
                    "Stream token error: {}",
                    e
                )))
            }
        });

        let finalizer_stream = async move {
            // The channel closes once the map closure's sender is dropped (stream
            // exhausted); drain every queued token into the memory write.
            let mut output = String::new();
            let mut rx = rx;
            while let Some(token) = rx.recv().await {
                output.push_str(&token);
            }

            if failed.load(std::sync::atomic::Ordering::SeqCst) {
                // Do not save a partial answer, and do not emit the terminal
                // success marker that would make it look complete.
                return Err(ChainError::StreamError(
                    "stream failed; partial output was not saved to memory".to_string(),
                ));
            }

            if !output.is_empty() {
                let mut mem = memory.lock().await;
                // FA-122: save under the memory's own keys (see `save_context`),
                // so stream finalization survives input/output key setters.
                let mem_input_key = mem.input_key().to_string();
                let mem_output_key = mem.output_key().to_string();
                let ctx_inputs = HashMap::from([(mem_input_key, input_str.clone())]);
                let ctx_outputs = HashMap::from([(mem_output_key, output)]);
                mem.save_context(&ctx_inputs, &ctx_outputs)
                    .await
                    .map_err(|e| {
                        ChainError::ExecutionError(format!("failed to save context: {e}"))
                    })?;
            }
            Ok(StreamToken {
                token: String::new(),
                is_final: true,
            })
        };

        let final_stream = stream.chain(futures_util::stream::once(finalizer_stream));

        Ok(Box::pin(final_stream))
    }
}

#[async_trait]
impl BaseChain for ConversationChain {
    fn input_keys(&self) -> Vec<&str> {
        vec![&self.input_key]
    }

    fn output_keys(&self) -> Vec<&str> {
        vec![&self.output_key]
    }

    /// Config-less invoke: chain-callback dispatch is skipped, so the LLM call
    /// runs with no config (matching the permissive direct-`invoke` contract).
    async fn invoke(&self, inputs: HashMap<String, Value>) -> Result<ChainResult, ChainError> {
        self.invoke_inner(inputs, None).await
    }

    /// M-20: invoke with the caller's `RunnableConfig`, dispatching chain-level
    /// callbacks (like the default) AND threading `config` into the LLM call so
    /// sampling / cancellation / LLM callbacks reach the provider.
    async fn invoke_with_config(
        &self,
        inputs: HashMap<String, Value>,
        config: Option<RunnableConfig>,
    ) -> Result<ChainResult, ChainError> {
        let inner = config.clone();
        run_chain_with_callbacks(self.name(), inputs, config, |inputs| async move {
            self.invoke_inner(inputs, inner.as_ref()).await
        })
        .await
    }

    /// Stream without a config (no callback dispatch, no LLM sampling overrides).
    async fn stream(&self, inputs: HashMap<String, Value>) -> Result<ChainStream, ChainError> {
        self.stream_inner(inputs, None).await
    }

    /// M-20: stream with the caller's `RunnableConfig`, dispatching chain-level
    /// callbacks (like the default) AND threading `config` into the LLM stream.
    async fn stream_with_config(
        &self,
        inputs: HashMap<String, Value>,
        config: Option<RunnableConfig>,
    ) -> Result<ChainStream, ChainError> {
        let inner = config.clone();
        let output_key = Some(self.output_key.clone());
        stream_chain_with_callbacks(
            self.name(),
            inputs,
            config,
            output_key,
            |inputs| async move { self.stream_inner(inputs, inner.as_ref()).await },
        )
        .await
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// ConversationChain Builder.
///
/// Convenience builder for ConversationChain.
pub struct ConversationChainBuilder {
    llm: BoxedChatModel,
    memory: Option<Arc<Mutex<dyn BaseMemory>>>,
    system_prompt: Option<String>,
    input_key: Option<String>,
    output_key: Option<String>,
    name: Option<String>,
    verbose: Option<bool>,
}

impl ConversationChainBuilder {
    /// Create a new [`ConversationChainBuilder`] with the given chat model.
    pub fn new<L>(llm: L) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self {
            llm: wrap_chat_model(llm),
            memory: None,
            system_prompt: None,
            input_key: None,
            output_key: None,
            name: None,
            verbose: None,
        }
    }

    /// Set the conversation memory.
    pub fn memory<Mem: BaseMemory + 'static>(mut self, memory: Mem) -> Self {
        self.memory = Some(Arc::new(Mutex::new(memory)));
        self
    }

    /// Set the system prompt.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set the input key.
    pub fn input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = Some(key.into());
        self
    }

    /// Set the output key.
    pub fn output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = Some(key.into());
        self
    }

    /// Set the chain name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set verbose mode.
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = Some(verbose);
        self
    }

    /// Build the final [`ConversationChain`].
    pub fn build(self) -> ConversationChain {
        // M-19: the chain's input/output keys (default "input"/"output", overridable
        // via the builder) must reach the default memory, or `save_context` will
        // address it with "query"/"result" while the buffer memory still looks for
        // "input"/"output" → "Missing input key". `ConversationRetrievalChain::new`
        // aligns its memory to "query"/"result"; the builder path missed this.
        let final_input = self.input_key.clone();
        let final_output = self.output_key.clone();

        let mut chain = match self.memory {
            Some(memory) => ConversationChain::from_wrapped_memory(self.llm, memory),
            None => {
                let mut mem = ConversationBufferMemory::new().with_return_messages(true);
                if let Some(key) = &final_input {
                    mem = mem.with_input_key(key.clone());
                }
                if let Some(key) = &final_output {
                    mem = mem.with_output_key(key.clone());
                }
                ConversationChain::from_wrapped_memory(self.llm, Arc::new(Mutex::new(mem)))
            }
        };

        if let Some(prompt) = self.system_prompt {
            chain = chain.with_system_prompt(prompt);
        }

        if let Some(key) = final_input {
            chain = chain.with_input_key(key);
        }

        if let Some(key) = final_output {
            chain = chain.with_output_key(key);
        }

        if let Some(name) = self.name {
            chain = chain.with_name(name);
        }

        if let Some(verbose) = self.verbose {
            chain = chain.with_verbose(verbose);
        }

        chain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::{Stream, StreamExt};
    use lc_core::language_models::{LLMResult, StreamChunk};
    use lc_core::runnables::RunnableConfig;
    use lc_core::{BaseLanguageModel, Runnable};
    use std::pin::Pin;

    struct MockLLM;

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockLLM {
        type Error = ProviderError;
        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: "hello world".to_string(),
                model: "mock".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockLLM {
        fn model_name(&self) -> &str {
            "mock"
        }
        fn get_num_tokens(&self, t: &str) -> usize {
            t.len()
        }
        fn with_temperature(self, _: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for MockLLM {
        async fn chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Ok(LLMResult {
                content: "hello world".to_string(),
                model: "mock".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            let tokens = [
                Ok(StreamChunk::new("hello")),
                Ok(StreamChunk::new(" world")),
            ];
            Ok(Box::pin(futures_util::stream::iter(tokens)))
        }
    }

    /// FA-122: changing the chain's input/output key through the public setters
    /// must not make the default buffer memory reject the saved turn, on either
    /// the invoke or the streaming-finalization path.
    #[tokio::test]
    async fn key_setters_do_not_break_default_memory() {
        let chain = ConversationChain::new(MockLLM, ConversationBufferMemory::new())
            .with_input_key("q")
            .with_output_key("a");

        // Invoke path.
        let answer = chain.predict("hi").await.expect("invoke must save");
        assert_eq!(answer, "hello world");

        // Streaming finalization path.
        let mut stream = chain
            .stream(HashMap::from([(
                "q".to_string(),
                Value::String("again".to_string()),
            )]))
            .await
            .expect("stream must start");
        let mut saw_final = false;
        while let Some(item) = stream.next().await {
            let token = item.expect("stream finalization must save");
            saw_final |= token.is_final;
        }
        assert!(saw_final);

        // Both turns were persisted under the memory's own keys.
        let memory = chain.memory().clone();
        let mem = memory.lock().await;
        let vars = mem.load_memory_variables(&HashMap::new()).await.unwrap();
        let messages = crate::base::variables_to_messages(&vars);
        assert!(messages.iter().any(|m| m.content.contains("hi")));
        assert!(messages.iter().any(|m| m.content.contains("hello world")));
    }
}
