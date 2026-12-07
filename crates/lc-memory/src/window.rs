// lc-memory/src/window.rs
//! Conversation Buffer Window Memory
//!
//! Conversation memory with window, keeping only the last k rounds.

use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;

use super::base::{
    serialize_message_to_prompt, BaseChatMemory, BaseMemory, ChatMessageHistory, MemoryError,
};
use lc_schema::Message;

/// Conversation Buffer Window Memory
///
/// Keeps only the last k rounds of conversation to avoid overly long context.
///
/// # Example
/// ```ignore
/// use lc_memory::ConversationBufferWindowMemory;
///
/// // Keep only the last 2 rounds
/// let mut memory = ConversationBufferWindowMemory::new(2);
/// ```
#[derive(Debug)]
pub struct ConversationBufferWindowMemory {
    /// Chat history
    chat_memory: ChatMessageHistory,

    /// Window size (keep last k rounds, default 5)
    k: usize,

    /// Input key name
    input_key: String,

    /// Output key name
    output_key: String,

    /// Memory variable name
    memory_key: String,

    /// Whether to return message objects
    return_messages: bool,

    /// FA-140/FA-161: summary of compacted history, kept outside the window so
    /// it cannot be evicted by later turns. Prepended on load.
    compacted_summary: Option<String>,
}

impl ConversationBufferWindowMemory {
    /// Create new window memory
    ///
    /// # Arguments
    /// * `k` - Keep last k rounds (each round includes user message and AI message)
    pub fn new(k: usize) -> Self {
        Self {
            chat_memory: ChatMessageHistory::new(),
            k,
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

    /// Get chat history
    pub fn chat_memory(&self) -> &ChatMessageHistory {
        &self.chat_memory
    }

    /// Get window size
    pub fn k(&self) -> usize {
        self.k
    }

    /// Get messages within the window
    ///
    /// Keeps at most the last `k * 2` messages, but never opens mid-turn. A
    /// turn is the run of messages owned by one Human entry: Human →
    /// `AI` → (`Tool` → `AI`)*. Slicing on a raw `k * 2` boundary used to land
    /// on a trailing `Tool`/`AI` segment, exposing a dangling assistant call
    /// without its Human — so the window start is advanced (or, when the tail
    /// holds no Human, extended back) to a Human boundary. Starting on a Human
    /// guarantees every following `Tool`/`AI` still has its owner.
    fn get_window_messages(&self) -> Vec<Message> {
        let messages = self.chat_memory.messages();
        let total = messages.len();
        // FA-77: a zero-round window has no turns to expose. Without this guard the
        // backward Human search below selected the last turn anyway.
        if total == 0 || self.k == 0 {
            return Vec::new();
        }

        let max_messages = self.k.saturating_mul(2);
        if total <= max_messages {
            return messages.to_vec();
        }

        let is_human = |i: usize| matches!(messages[i].message_type, lc_schema::MessageType::Human);

        let ideal = total - max_messages;
        let cut = (ideal..total)
            .find(|&i| is_human(i))
            .or_else(|| (0..ideal).rev().find(|&i| is_human(i)))
            .unwrap_or(ideal);

        messages[cut..].to_vec()
    }

    /// Convert to string
    fn buffer_as_string(&self) -> String {
        self.get_window_messages()
            .iter()
            .map(|msg| {
                let role = match msg.message_type {
                    lc_schema::MessageType::Human => "Human",
                    lc_schema::MessageType::AI => "AI",
                    lc_schema::MessageType::System => "System",
                    lc_schema::MessageType::Tool { .. } => "Tool",
                };
                format!("{}: {}", role, msg.content)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl Default for ConversationBufferWindowMemory {
    fn default() -> Self {
        Self::new(5)
    }
}

/// P0-1: `ConversationBufferWindowMemory` 实现 `BaseChatMemory`。
impl BaseChatMemory for ConversationBufferWindowMemory {
    fn messages(&self) -> &[Message] {
        self.chat_memory.messages()
    }

    fn add_message(&mut self, message: Message) {
        self.chat_memory.add_message(message);
    }
}

#[async_trait]
impl BaseMemory for ConversationBufferWindowMemory {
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
            // 0.25.0 D6 (M-me5): propagate folding failures instead of
            // silently injecting Null.
            let mut messages: Vec<Value> = Vec::new();
            if let Some(summary) = &self.compacted_summary {
                messages.push(serialize_message_to_prompt(&Message::system(
                    summary.clone(),
                ))?);
            }
            messages.extend(
                self.get_window_messages()
                    .iter()
                    .map(serialize_message_to_prompt)
                    .collect::<Result<Vec<_>, MemoryError>>()?,
            );
            result.insert(self.memory_key.clone(), Value::Array(messages));
        } else {
            let window = self.buffer_as_string();
            let history = match &self.compacted_summary {
                Some(summary) if window.is_empty() => format!("System: {summary}"),
                Some(summary) => format!("System: {summary}\n{window}"),
                None => window,
            };
            result.insert(self.memory_key.clone(), Value::String(history));
        }

        Ok(result)
    }

    /// FA-140/FA-161: keep the compacted-history summary outside the window so
    /// later turns cannot evict it. Returns true (supported).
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
        // FA-76: validate BOTH keys before touching the history. The old order appended
        // the user turn and only then failed on the missing output key, so a retry
        // duplicated that turn and left an incomplete turn in the buffer.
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

    #[tokio::test]
    async fn test_window_memory() {
        let mut memory = ConversationBufferWindowMemory::new(2);

        // Add 3 rounds (6 messages total)
        for i in 1..=3 {
            let inputs = HashMap::from([("input".to_string(), format!("Question{}", i))]);
            let outputs = HashMap::from([("output".to_string(), format!("Answer{}", i))]);
            memory.save_context(&inputs, &outputs).await.unwrap();
        }

        // Full history has 6 messages
        assert_eq!(memory.chat_memory().len(), 6);

        // But only returns last 2 rounds (4 messages)
        let memory_vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = memory_vars.get("history").unwrap().as_str().unwrap();

        // Should contain Question2, Answer2, Question3, Answer3
        assert!(!history.contains("Question1"));
        assert!(!history.contains("Answer1"));
        assert!(history.contains("Question2"));
        assert!(history.contains("Answer3"));
    }

    #[tokio::test]
    async fn test_window_memory_smaller_than_k() {
        let mut memory = ConversationBufferWindowMemory::new(5);

        // Only add 2 rounds
        for i in 1..=2 {
            let inputs = HashMap::from([("input".to_string(), format!("Question{}", i))]);
            let outputs = HashMap::from([("output".to_string(), format!("Answer{}", i))]);
            memory.save_context(&inputs, &outputs).await.unwrap();
        }

        // Should return all 4 messages
        let memory_vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = memory_vars.get("history").unwrap().as_str().unwrap();

        assert!(history.contains("Question1"));
        assert!(history.contains("Question2"));
    }

    #[tokio::test]
    async fn test_window_memory_clear() {
        let mut memory = ConversationBufferWindowMemory::new(2);

        let inputs = HashMap::from([("input".to_string(), "test".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "received".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        assert_eq!(memory.chat_memory().len(), 2);

        memory.clear().await.unwrap();
        assert_eq!(memory.chat_memory().len(), 0);
    }

    /// FA-76: a save that fails on the output key must not mutate the history, so a
    /// retry cannot duplicate the user turn or expose a half-turn.
    #[tokio::test]
    async fn missing_output_key_leaves_history_unchanged_for_retry() {
        let mut memory = ConversationBufferWindowMemory::new(2);

        let inputs = HashMap::from([("input".to_string(), "question".to_string())]);
        let missing_output = HashMap::new();

        assert!(memory.save_context(&inputs, &missing_output).await.is_err());
        assert_eq!(
            memory.chat_memory().len(),
            0,
            "a failed save must not append the user turn"
        );

        // Retrying the same turn succeeds exactly once.
        let outputs = HashMap::from([("output".to_string(), "answer".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();
        assert_eq!(memory.chat_memory().len(), 2);
        assert_eq!(memory.chat_memory().messages()[0].content, "question");
        assert_eq!(memory.chat_memory().messages()[1].content, "answer");
    }

    /// FA-140/FA-161: the inherited summary lives outside the window, so it is
    /// still present after later turns have evicted the original dialogue.
    #[tokio::test]
    async fn compacted_summary_survives_window_eviction() {
        let mut memory = ConversationBufferWindowMemory::new(1);
        assert!(memory.set_compacted_summary("[context summary] old".to_string()));

        for i in 1..=2 {
            let inputs = HashMap::from([("input".to_string(), format!("Question{i}"))]);
            let outputs = HashMap::from([("output".to_string(), format!("Answer{i}"))]);
            memory.save_context(&inputs, &outputs).await.unwrap();
        }

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            history.starts_with("System: [context summary] old"),
            "the summary must outlive the evicted window: {history:?}"
        );
        assert!(history.contains("Question2"));
        assert!(!history.contains("Question1"));
    }

    /// FA-77: a window of zero rounds must expose no turns even though the backing
    /// buffer still holds the last human turn.
    #[tokio::test]
    async fn zero_sized_window_exposes_no_turns() {
        let mut memory = ConversationBufferWindowMemory::new(0);
        let inputs = HashMap::from([("input".to_string(), "question".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "answer".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        assert_eq!(memory.chat_memory().len(), 2);
        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        assert_eq!(
            vars.get("history").unwrap().as_str().unwrap(),
            "",
            "k = 0 must return an empty window"
        );
    }
}
