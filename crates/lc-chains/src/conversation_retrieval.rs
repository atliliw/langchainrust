// lc-chains/src/conversation_retrieval.rs
//! ConversationRetrieval Chain
//!
//! Retrieval-augmented generation chain with memory, combining conversation
//! history with document retrieval.

use async_trait::async_trait;
use futures_util::StreamExt;
use lc_core::runnables::RunnableConfig;
use lc_core::BaseChatModel;
use lc_memory::{BaseMemory, ConversationBufferMemory};
use lc_providers::{wrap_chat_model, ProviderError};
use lc_rag::retriever::RetrieverTrait;
use lc_schema::{Message, MessageType};
use lc_shared::document::Document;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::base::{
    run_chain_with_callbacks, stream_chain_with_callbacks, BaseChain, ChainError, ChainResult,
    ChainStream, StreamToken,
};
use crate::BoxedChatModel;

/// ConversationRetrievalChain
///
/// Retrieval-augmented conversation chain with memory that automatically:
/// 1. Loads conversation history
/// 2. Retrieves relevant documents
/// 3. Combines history + context + question
/// 4. LLM generates answer
/// 5. Saves to conversation memory
pub struct ConversationRetrievalChain {
    llm: BoxedChatModel,
    retriever: Arc<dyn RetrieverTrait>,
    memory: Arc<Mutex<dyn BaseMemory>>,

    system_prompt: Option<String>,
    input_key: String,
    output_key: String,
    name: String,

    k: usize,
    verbose: bool,
    return_source_documents: bool,
    source_document_key: String,
}

impl ConversationRetrievalChain {
    /// Create a new [`ConversationRetrievalChain`] with the given LLM,
    /// retriever, and conversation buffer memory.
    pub fn new<L>(
        llm: L,
        retriever: Arc<dyn RetrieverTrait>,
        memory: ConversationBufferMemory,
    ) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        // Align the memory's input/output keys with this chain's defaults
        // ("query"/"result"). `save_context` addresses the memory by these keys,
        // so without alignment persistence silently fails with `Missing input
        // key 'input'` on both the invoke and stream paths.
        Self::from_memory(
            llm,
            retriever,
            Arc::new(Mutex::new(
                memory
                    .with_return_messages(true)
                    .with_input_key("query".to_string())
                    .with_output_key("result".to_string()),
            )),
        )
    }

    /// Create from any [`BaseMemory`] implementation (window / summary /
    /// vector-store / persistent), mirroring `ConversationChain::from_memory`.
    pub fn from_memory<L>(
        llm: L,
        retriever: Arc<dyn RetrieverTrait>,
        memory: Arc<Mutex<dyn BaseMemory>>,
    ) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self {
            llm: wrap_chat_model(llm),
            retriever,
            memory,
            system_prompt: None,
            input_key: "query".to_string(),
            output_key: "result".to_string(),
            name: "conversation_retrieval".to_string(),
            k: 4,
            verbose: false,
            return_source_documents: false,
            source_document_key: "source_documents".to_string(),
        }
    }

    /// Set the system prompt.
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set the input key.
    pub fn with_input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = key.into();
        self
    }

    /// Set the output key.
    pub fn with_output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = key.into();
        self
    }

    /// Set the chain name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set the number of documents to retrieve.
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Set verbose mode.
    pub fn with_verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Set whether to return the source documents with the answer.
    pub fn with_return_source_documents(mut self, return_source: bool) -> Self {
        self.return_source_documents = return_source;
        self
    }

    /// Get the memory reference.
    pub fn memory(&self) -> &Arc<Mutex<dyn BaseMemory>> {
        &self.memory
    }

    /// Clear the conversation memory.
    pub async fn clear_memory(&self) -> Result<(), ChainError> {
        let mut memory = self.memory.lock().await;
        memory
            .clear()
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Failed to clear memory: {}", e)))?;
        Ok(())
    }

    /// Simplified query interface.
    pub async fn query(&self, question: impl Into<String>) -> Result<String, ChainError> {
        let inputs = HashMap::from([(self.input_key.clone(), Value::String(question.into()))]);
        let result = self.invoke(inputs).await?;
        result
            .get(&self.output_key)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| ChainError::OutputError("Missing output result".to_string()))
    }

    fn format_context(&self, documents: &[Document]) -> String {
        // T1: deduplicate repeated documents so a retrieval that returns the same
        // chunk more than once (e.g. overlapping windows / naive duplicates) is not
        // concatenated into the prompt multiple times. Order is preserved; only the
        // first occurrence of each distinct content survives.
        let mut seen = std::collections::HashSet::new();
        documents
            .iter()
            .filter(|doc| seen.insert(&doc.content))
            .map(|doc| doc.content.clone())
            .collect::<Vec<_>>()
            .join("\n\n---\n\n")
    }

    /// Build structured messages for a given history, context, and question.
    pub fn build_messages(
        &self,
        history: &[Message],
        context: &str,
        question: &str,
    ) -> Vec<Message> {
        let mut messages = Vec::new();

        if let Some(system) = &self.system_prompt {
            messages.push(Message::system(system));
        } else {
            messages.push(Message::system(
                "You are an AI assistant. Answer the user's question based on the conversation history and reference information."
            ));
        }

        for msg in history {
            messages.push(msg.clone());
        }

        let human_content = if context.is_empty() {
            question.to_string()
        } else {
            format!(
                "Reference information:\n{}\n\nQuestion: {}",
                context, question
            )
        };
        messages.push(Message::human(&human_content));

        messages
    }

    fn format_history(&self, messages: &[Message]) -> String {
        messages
            .iter()
            .map(|msg| {
                let role = match msg.message_type {
                    MessageType::Human => "User",
                    MessageType::AI => "Assistant",
                    _ => "System",
                };
                format!("{}: {}", role, msg.content)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    async fn load_history(&self, question: &str) -> Result<Vec<Message>, ChainError> {
        let memory = self.memory.lock().await;
        // FA-122: the memory's own key, not the chain's (setter-owned) input key.
        let memory_key = memory.input_key().to_string();
        let inputs = HashMap::from([(memory_key, question.to_string())]);
        let vars = memory
            .load_memory_variables(&inputs)
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Failed to load memory: {}", e)))?;
        Ok(crate::base::variables_to_messages(&vars))
    }

    async fn save_context(&self, input: &str, output: &str) -> Result<(), ChainError> {
        let mut memory = self.memory.lock().await;
        // FA-122: `with_input_key` / `with_output_key` only rename the chain's
        // invoke/output map entries; persistence must keep using the memory's own
        // configured keys (query/result for `new`'s buffer memory).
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

        let question = inputs
            .get(&self.input_key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ChainError::MissingInput(self.input_key.clone()))?;

        if self.verbose {
            log::debug!("\n=== ConversationRetrievalChain Execution ===");
            log::debug!("Question: {}", question);
        }

        // Step 1: Load conversation history
        let history_messages = self.load_history(question).await?;
        let history = self.format_history(&history_messages);

        if self.verbose {
            log::debug!("History messages: {}", history_messages.len());
        }

        // Step 2: Retrieve relevant documents
        if self.verbose {
            log::debug!("\n--- Step 2: Retrieve relevant documents ---");
        }

        let mut documents = self
            .retriever
            .retrieve(question, self.k)
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Retrieval failed: {}", e)))?;

        // L59: enforce the k-limit at the chain boundary even if a retriever
        // returns more than asked (or ignores the cap), so the prompt / memory
        // context is never unbound.
        documents.truncate(self.k);

        if self.verbose {
            log::debug!("Retrieved {} documents", documents.len());
            for (i, doc) in documents.iter().enumerate() {
                // 0.22.0 C6 fix: char-boundary preview (byte slicing panicked on
                // CJK documents; matches retrieval_qa.rs's chars().take(100)).
                let preview: String = doc.content.chars().take(100).collect();
                log::debug!("Document {}: {}", i + 1, preview);
            }
        }

        // Step 3: Assemble Prompt
        if self.verbose {
            log::debug!("\n--- Step 3: Assemble Prompt ---");
        }

        // LOW: `context` was computed here only to log its length, then `format_context` ran a
        // second time to build the messages — build it once and reuse it for both.
        let context_str = self.format_context(&documents);

        if self.verbose {
            log::debug!("History length: {} characters", history.len());
            log::debug!("Context length: {} characters", context_str.len());
        }

        // Step 4: LLM generates answer
        if self.verbose {
            log::debug!("\n--- Step 4: LLM generates answer ---");
        }

        let messages = self.build_messages(&history_messages, &context_str, question);

        let response = self
            .llm
            .invoke(messages, config.cloned())
            .await
            .map_err(|e| ChainError::ExecutionError(format!("LLM call failed: {}", e)))?;

        let answer = response.content;

        if self.verbose {
            log::debug!("Answer: {}", answer);
        }

        // Step 5: Save to memory
        self.save_context(question, &answer).await?;

        if self.verbose {
            log::debug!("=== ConversationRetrievalChain Complete ===\n");
        }

        let mut result = HashMap::new();
        result.insert(self.output_key.clone(), Value::String(answer));

        if self.return_source_documents {
            // Explicit error instead of silently inserting Value::Null (P1-2).
            let sources = crate::base::documents_to_values(&documents)?;
            result.insert(self.source_document_key.clone(), Value::Array(sources));
        }

        Ok(result)
    }

    /// M-20: the config-aware streaming body; see [`Self::invoke_inner`].
    async fn stream_inner(
        &self,
        inputs: HashMap<String, Value>,
        config: Option<&RunnableConfig>,
    ) -> Result<ChainStream, ChainError> {
        self.validate_inputs(&inputs)?;

        let question = inputs
            .get(&self.input_key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ChainError::MissingInput(self.input_key.clone()))?;

        if self.verbose {
            log::debug!("\n=== ConversationRetrievalChain Stream ===");
            log::debug!("Question: {}", question);
        }

        // Step 1: Load conversation history
        let history_messages = self.load_history(question).await?;

        // Step 2: Retrieve relevant documents
        let mut documents = self
            .retriever
            .retrieve(question, self.k)
            .await
            .map_err(|e| ChainError::ExecutionError(format!("Retrieval failed: {}", e)))?;

        // L59: enforce the k-limit at the chain boundary even if a retriever
        // returns more than asked (or ignores the cap), so the prompt / memory
        // context is never unbound.
        documents.truncate(self.k);

        if self.verbose {
            log::debug!("Retrieved {} documents", documents.len());
        }

        // Step 3: Assemble messages (history + context + question)
        let context = self.format_context(&documents);
        let messages = self.build_messages(&history_messages, &context, question);

        // Step 4: Stream LLM tokens
        let llm_stream = self
            .llm
            .stream_chat(messages, config.cloned())
            .await
            .map_err(|e| ChainError::StreamError(format!("LLM stream failed: {}", e)))?;

        let memory = self.memory.clone();
        let question_str = question.to_string();

        // Queue tokens through an unbounded channel; the finalizer drains every
        // token and writes the full output to memory (never a truncated one).
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        // Track upstream failure so a partial prefix is never persisted as a
        // complete turn.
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

            // Step 5: Save to memory
            if !output.is_empty() {
                let mut mem = memory.lock().await;
                // FA-122: use the memory's own keys so streaming finalization also
                // survives input/output key setters.
                let mem_input_key = mem.input_key().to_string();
                let mem_output_key = mem.output_key().to_string();
                let ctx_inputs = HashMap::from([(mem_input_key, question_str.clone())]);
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
impl BaseChain for ConversationRetrievalChain {
    fn input_keys(&self) -> Vec<&str> {
        vec![&self.input_key]
    }

    fn output_keys(&self) -> Vec<&str> {
        if self.return_source_documents {
            vec![&self.output_key, &self.source_document_key]
        } else {
            vec![&self.output_key]
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::Stream;
    use lc_core::language_models::{LLMResult, StreamChunk};
    use lc_core::runnables::RunnableConfig;
    use lc_core::{BaseLanguageModel, Runnable};
    use lc_rag::retriever::RetrieverError;
    use lc_shared::document::SearchResult;
    use std::pin::Pin;

    /// Mock retriever that returns the preloaded documents (up to `k`).
    struct MockRetriever(Vec<Document>);

    #[async_trait]
    impl RetrieverTrait for MockRetriever {
        async fn retrieve(&self, _query: &str, k: usize) -> Result<Vec<Document>, RetrieverError> {
            Ok(self.0.iter().take(k).cloned().collect())
        }
        async fn retrieve_with_scores(
            &self,
            _query: &str,
            _k: usize,
        ) -> Result<Vec<SearchResult>, RetrieverError> {
            Ok(Vec::new())
        }
        async fn add_documents(&self, _documents: Vec<Document>) -> Result<(), RetrieverError> {
            Ok(())
        }
    }

    /// Mock chat model with a deterministic token stream.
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
                Ok(StreamChunk::new(" ")),
                Ok(StreamChunk::new("world")),
            ];
            Ok(Box::pin(futures_util::stream::iter(tokens)))
        }
    }

    fn doc(content: &str) -> Document {
        Document::new(content.to_string())
    }

    /// P2-2: ConversationRetrieval streams real tokens and persists the full
    /// streamed answer to memory once the stream completes.
    #[tokio::test]
    async fn test_conversation_retrieval_stream_saves_to_memory() {
        let retriever: Arc<dyn RetrieverTrait> = Arc::new(MockRetriever(vec![doc("ctx")]));
        let chain =
            ConversationRetrievalChain::new(MockLLM, retriever, ConversationBufferMemory::new());
        let inputs = HashMap::from([("query".to_string(), Value::String("q".to_string()))]);

        let mut stream = chain.stream(inputs).await.unwrap();
        let mut tokens = Vec::new();
        while let Some(item) = stream.next().await {
            tokens.push(item.unwrap());
        }
        let text: String = tokens.iter().map(|t| t.token.as_str()).collect();
        assert_eq!(text, "hello world");
        assert!(tokens.last().unwrap().is_final);

        // Step 5: the streamed answer is written to memory (never truncated).
        let memory = chain.memory().clone();
        let mem = memory.lock().await;
        let vars = mem.load_memory_variables(&HashMap::new()).await.unwrap();
        let messages = crate::base::variables_to_messages(&vars);
        assert!(
            messages.iter().any(|m| m.content.contains("hello world")),
            "memory should contain the streamed answer, got {:?}",
            messages
        );
    }

    #[tokio::test]
    async fn test_conversation_retrieval_stream_missing_input() {
        let retriever: Arc<dyn RetrieverTrait> = Arc::new(MockRetriever(vec![]));
        let chain =
            ConversationRetrievalChain::new(MockLLM, retriever, ConversationBufferMemory::new());
        let err = match chain.stream(HashMap::new()).await {
            Ok(_) => panic!("expected a missing-input error"),
            Err(e) => e,
        };
        assert!(matches!(err, ChainError::MissingInput(_)));
    }

    /// T1: `format_context` drops duplicate document contents, keeping only the
    /// first occurrence of each distinct chunk in retrieval order.
    #[test]
    fn test_format_context_dedups_repeated_documents() {
        let chain = ConversationRetrievalChain::new(
            MockLLM,
            Arc::new(MockRetriever(vec![])),
            ConversationBufferMemory::new(),
        );
        let docs = [doc("a"), doc("b"), doc("a"), doc("c"), doc("b")];
        let ctx = chain.format_context(&docs);
        assert!(ctx.contains("a"), "keeps first 'a': {ctx}");
        assert!(ctx.contains("b"), "keeps first 'b': {ctx}");
        assert!(ctx.contains("c"), "keeps first 'c': {ctx}");
        // "a" must appear exactly once (not the repeated second/third occurrences).
        let count_a = ctx.matches("a").count();
        let count_b = ctx.matches("b").count();
        assert_eq!(count_a, 1, "duplicate 'a' dropped: {ctx}");
        assert_eq!(count_b, 1, "duplicate 'b' dropped: {ctx}");
    }

    /// FA-122: renaming the chain's input/output keys must not break persistence
    /// into the default (memory-owned `query`/`result`) buffer on either path.
    #[tokio::test]
    async fn test_key_setters_keep_default_memory_writable() {
        let retriever: Arc<dyn RetrieverTrait> = Arc::new(MockRetriever(vec![doc("ctx")]));
        let chain =
            ConversationRetrievalChain::new(MockLLM, retriever, ConversationBufferMemory::new())
                .with_input_key("question")
                .with_output_key("answer");

        // Invoke path saves the turn under the memory's own keys.
        let result = chain
            .invoke(HashMap::from([(
                "question".to_string(),
                Value::String("hi".to_string()),
            )]))
            .await
            .expect("invoke must persist after key setters");
        assert_eq!(
            result.get("answer").and_then(|v| v.as_str()),
            Some("hello world")
        );

        // Streaming finalization must persist too (no `Missing input key` error).
        let mut stream = chain
            .stream(HashMap::from([(
                "question".to_string(),
                Value::String("again".to_string()),
            )]))
            .await
            .expect("stream must start");
        let mut saw_final = false;
        while let Some(item) = stream.next().await {
            let token = item.expect("stream finalization must persist after key setters");
            saw_final |= token.is_final;
        }
        assert!(saw_final);

        let memory = chain.memory().clone();
        let mem = memory.lock().await;
        let vars = mem.load_memory_variables(&HashMap::new()).await.unwrap();
        let messages = crate::base::variables_to_messages(&vars);
        assert!(messages.iter().any(|m| m.content.contains("hi")));
        assert!(messages.iter().any(|m| m.content.contains("hello world")));
    }
}
