// lc-memory/src/buffer.rs
//! Conversation Buffer Memory
//!
//! Simple conversation buffer memory that saves all conversation history.

use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;

use super::base::{
    serialize_message_to_prompt, BaseChatMemory, BaseMemory, ChatMessageHistory, MemoryError,
};
use lc_schema::Message;

/// Conversation Buffer Memory
///
/// Saves all conversation history in memory.
///
/// # Example
/// ```ignore
/// use lc_memory::ConversationBufferMemory;
///
/// let mut memory = ConversationBufferMemory::new();
///
/// // Save conversation
/// let inputs = HashMap::from([("input".to_string(), "Hello".to_string())]);
/// let outputs = HashMap::from([("output".to_string(), "Hi!".to_string())]);
/// memory.save_context(&inputs, &outputs).await?;
///
/// // Load memory
/// let memory_vars = memory.load_memory_variables(&HashMap::new()).await?;
/// println!("{:?}", memory_vars.get("history"));
/// ```
#[derive(Debug)]
pub struct ConversationBufferMemory {
    /// Chat history
    chat_memory: ChatMessageHistory,

    /// Input key name (default: "input")
    input_key: String,

    /// Output key name (default: "output")
    output_key: String,

    /// Memory variable name (default: "history")
    memory_key: String,

    /// Whether to return message objects
    return_messages: bool,

    /// FA-140/FA-161: summary of compacted history inherited by a session fork.
    /// Kept separately so `clear` can drop it with the rest of the state.
    compacted_summary: Option<String>,
}

impl ConversationBufferMemory {
    /// Create new conversation buffer memory
    pub fn new() -> Self {
        Self {
            chat_memory: ChatMessageHistory::new(),
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            memory_key: "history".to_string(),
            return_messages: false,
            compacted_summary: None,
        }
    }

    /// Set input key name
    pub fn with_input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = key.into();
        self
    }

    /// Set output key name
    pub fn with_output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = key.into();
        self
    }

    /// Set memory variable name
    pub fn with_memory_key(mut self, key: impl Into<String>) -> Self {
        self.memory_key = key.into();
        self
    }

    /// Set whether to return message objects
    pub fn with_return_messages(mut self, return_messages: bool) -> Self {
        self.return_messages = return_messages;
        self
    }

    /// Create from existing history
    pub fn from_chat_memory(chat_memory: ChatMessageHistory) -> Self {
        Self {
            chat_memory,
            ..Self::new()
        }
    }

    /// Get chat history
    pub fn chat_memory(&self) -> &ChatMessageHistory {
        &self.chat_memory
    }

    /// Get mutable chat history
    pub fn chat_memory_mut(&mut self) -> &mut ChatMessageHistory {
        &mut self.chat_memory
    }

    /// Convert history to string
    fn buffer_as_string(&self) -> String {
        self.chat_memory.to_string()
    }

    /// Convert history to message list
    fn buffer_as_messages(&self) -> Vec<Message> {
        self.chat_memory.messages().to_vec()
    }
}

impl Default for ConversationBufferMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// P0-1: `ConversationBufferMemory` 实现 `BaseChatMemory`,可当聊天缓冲用。
impl BaseChatMemory for ConversationBufferMemory {
    fn messages(&self) -> &[Message] {
        self.chat_memory.messages()
    }

    fn add_message(&mut self, message: Message) {
        self.chat_memory.add_message(message);
    }
}

#[async_trait]
impl BaseMemory for ConversationBufferMemory {
    fn memory_variables(&self) -> Vec<&str> {
        vec![&self.memory_key]
    }

    fn input_key(&self) -> &str {
        &self.input_key
    }

    fn output_key(&self) -> &str {
        &self.output_key
    }

    async fn load_memory_variables(
        &self,
        _inputs: &HashMap<String, String>,
    ) -> Result<HashMap<String, Value>, MemoryError> {
        let mut result = HashMap::new();

        if self.return_messages {
            // Return message list
            // 0.25.0 D6 (M-me5): a message that fails JSON serialization is a
            // real defect — propagate instead of silently injecting Null and
            // dropping context on the floor.
            let mut messages: Vec<Value> = Vec::new();
            if let Some(summary) = &self.compacted_summary {
                messages.push(serialize_message_to_prompt(&Message::system(
                    summary.clone(),
                ))?);
            }
            messages.extend(
                self.buffer_as_messages()
                    .iter()
                    .map(serialize_message_to_prompt)
                    .collect::<Result<Vec<_>, MemoryError>>()?,
            );
            result.insert(self.memory_key.clone(), Value::Array(messages));
        } else {
            // Return string
            let history = self.buffer_as_string();
            let history = match &self.compacted_summary {
                Some(summary) if history.is_empty() => format!("System: {summary}"),
                Some(summary) => format!("System: {summary}\n{history}"),
                None => history,
            };
            result.insert(self.memory_key.clone(), Value::String(history));
        }

        Ok(result)
    }

    /// FA-140/FA-161: the buffer never trims, but keeping the inherited summary
    /// in its own slot preserves the distinction between compacted and live
    /// turns and lets `clear` reset both. Returns true (supported).
    fn set_compacted_summary(&mut self, summary: String) -> bool {
        self.compacted_summary = Some(summary);
        true
    }

    async fn save_context(
        &mut self,
        inputs: &HashMap<String, String>,
        outputs: &HashMap<String, String>,
    ) -> Result<(), MemoryError> {
        // M76: Return error when required keys are missing instead of silently skipping.
        // Validate BOTH keys before touching the history so a failure is atomic — the old order
        // added the user message first and only then checked the output key, leaving a partial
        // (user-only) record behind whenever the caller omitted the output.
        let input = inputs.get(&self.input_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing input key '{}'", self.input_key))
        })?;
        let output = outputs.get(&self.output_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing output key '{}'", self.output_key))
        })?;

        self.chat_memory.add_user_message(input);
        self.chat_memory.add_ai_message(output);

        Ok(())
    }

    async fn clear(&mut self) -> Result<(), MemoryError> {
        self.chat_memory.clear();
        self.compacted_summary = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FA-140/FA-161: the inherited summary is part of memory output, leads the
    /// live turns, and is dropped by `clear`.
    #[tokio::test]
    async fn compacted_summary_renders_first_and_clears_with_memory() {
        let mut memory = ConversationBufferMemory::new();
        assert!(memory.set_compacted_summary("[context summary] old".to_string()));

        let inputs = HashMap::from([("input".to_string(), "new question".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "new answer".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            history.starts_with("System: [context summary] old"),
            "the inherited summary must lead the live history: {history:?}"
        );
        assert!(history.contains("Human: new question"));

        memory.clear().await.unwrap();
        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        assert_eq!(
            vars.get("history").unwrap().as_str().unwrap(),
            "",
            "clear must also drop the inherited summary"
        );
    }

    #[tokio::test]
    async fn test_conversation_buffer_memory() {
        let mut memory = ConversationBufferMemory::new();

        // Save conversation
        let inputs = HashMap::from([("input".to_string(), "Hello".to_string())]);
        let outputs = HashMap::from([(
            "output".to_string(),
            "Hello! How can I help you?".to_string(),
        )]);

        memory.save_context(&inputs, &outputs).await.unwrap();

        // Load memory
        let memory_vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();

        assert!(memory_vars.contains_key("history"));
        let history = memory_vars.get("history").unwrap();
        assert!(history.as_str().unwrap().contains("Human: Hello"));
        assert!(history.as_str().unwrap().contains("AI: Hello"));
    }

    #[tokio::test]
    async fn test_conversation_buffer_memory_multiple() {
        let mut memory = ConversationBufferMemory::new();

        // First round
        let inputs1 = HashMap::from([("input".to_string(), "My name is Zhang San".to_string())]);
        let outputs1 = HashMap::from([("output".to_string(), "Hello Zhang San!".to_string())]);
        memory.save_context(&inputs1, &outputs1).await.unwrap();

        // Second round
        let inputs2 = HashMap::from([("input".to_string(), "What is my name?".to_string())]);
        let outputs2 =
            HashMap::from([("output".to_string(), "Your name is Zhang San".to_string())]);
        memory.save_context(&inputs2, &outputs2).await.unwrap();

        // Check history
        let memory_vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = memory_vars.get("history").unwrap().as_str().unwrap();

        assert!(history.contains("Zhang San"));
        assert!(memory.chat_memory().len() == 4); // 2 rounds * 2 messages
    }

    /// M76: a missing required key must be rejected, not silently skipped — one turn must never
    /// be recorded as a bare Human or AI message because the caller forgot the output (or input).
    #[tokio::test]
    async fn save_context_rejects_missing_input_or_output_key() {
        let mut memory = ConversationBufferMemory::new();

        // Missing input key → SaveError, and nothing is recorded.
        let only_output = HashMap::from([("output".to_string(), "Hi".to_string())]);
        let err = memory
            .save_context(&HashMap::new(), &only_output)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("input"),
            "expected a missing-input error, got: {err}"
        );
        assert_eq!(
            memory.chat_memory().len(),
            0,
            "nothing should be recorded on error"
        );

        // Missing output key → SaveError, and nothing is recorded.
        let only_input = HashMap::from([("input".to_string(), "Hello".to_string())]);
        let err = memory
            .save_context(&only_input, &HashMap::new())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("output"),
            "expected a missing-output error, got: {err}"
        );
        assert_eq!(
            memory.chat_memory().len(),
            0,
            "nothing should be recorded on error"
        );
    }

    #[tokio::test]
    async fn test_conversation_buffer_memory_clear() {
        let mut memory = ConversationBufferMemory::new();

        // Save conversation
        let inputs = HashMap::from([("input".to_string(), "test".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "received".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        assert_eq!(memory.chat_memory().len(), 2);

        // Clear
        memory.clear().await.unwrap();
        assert_eq!(memory.chat_memory().len(), 0);
    }

    /// P0-1: 验证四种 Memory 可实现 `BaseChatMemory`,从而支持
    /// 泛型记忆代码 `fn f<T: BaseChatMemory>(m: &T)` 与 trait 对象。
    #[tokio::test]
    async fn test_base_chat_memory_generic_function() {
        use crate::window::ConversationBufferWindowMemory;

        // 泛型函数:对任意 BaseChatMemory 实现读取消息数
        fn count_messages<T: BaseChatMemory>(memory: &T) -> usize {
            memory.messages().len()
        }

        // Buffer 实现 BaseChatMemory
        let mut buffer = ConversationBufferMemory::new();
        buffer.add_user_message("Hello");
        buffer.add_ai_message("Hi!");
        assert_eq!(count_messages(&buffer), 2);

        // Window 实现 BaseChatMemory
        let mut window = ConversationBufferWindowMemory::new(2);
        window.add_user_message("Q1");
        window.add_ai_message("A1");
        assert_eq!(count_messages(&window), 2);

        // trait 对象(多态分发)
        let mut dyn_mem: Box<dyn BaseChatMemory> = Box::new(ConversationBufferWindowMemory::new(2));
        dyn_mem.add_user_message("q");
        dyn_mem.add_ai_message("a");
        assert_eq!(dyn_mem.messages().len(), 2);
    }

    #[tokio::test]
    async fn test_conversation_buffer_memory_return_messages() {
        let mut memory = ConversationBufferMemory::new().with_return_messages(true);

        let inputs = HashMap::from([("input".to_string(), "Hello".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "Hello!".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        let memory_vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = memory_vars.get("history").unwrap();

        // Should return message array
        assert!(history.is_array());
        let messages = history.as_array().unwrap();
        assert_eq!(messages.len(), 2);
    }
}
