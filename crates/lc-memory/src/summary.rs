// lc-memory/src/summary.rs
//! Conversation Summary Memory
//!
//! Uses LLM to automatically summarize conversation history, solving the long conversation token explosion problem.

use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;

use super::base::{
    serialize_message_to_prompt, BaseChatMemory, BaseMemory, ChatMessageHistory, MemoryError,
};
use lc_core::language_models::BaseChatModel;
use lc_core::language_models::LLMResult;
use lc_core::runnables::Runnable;
use lc_prompts::PromptTemplate;
use lc_schema::Message;

/// Default summary prompt
const DEFAULT_SUMMARY_PROMPT: &str = "Progressively summarize the lines of conversation provided, adding onto the previous summary returning a new summary.

EXAMPLE
Summary of conversation:
Human: My name is Zhang San, I like programming.
AI: Hello Zhang San, nice to meet you! You like programming, any particular language?
Human: I like Rust.
AI: Rust is a great programming language, focused on safety and performance.

New lines of conversation:
Human: I also like Python.
AI: Python is also popular, with concise syntax, suitable for rapid development.

New summary:
Human Zhang San likes programming, especially Rust and Python. AI discussed the characteristics of these two languages with Zhang San.

END OF EXAMPLE

Current summary:
{summary}

New lines of conversation:
{new_lines}

New summary:";

/// Conversation Summary Memory
///
/// Uses LLM to automatically summarize conversation history, avoiding overly long context.
///
/// # Example
/// ```ignore
/// use lc_memory::ConversationSummaryMemory;
/// use lc_providers::OpenAIChat;
///
/// let llm = OpenAIChat::new(config);
/// let memory = ConversationSummaryMemory::new(llm);
///
/// // Automatically generates summary after each conversation round
/// memory.save_context(&inputs, &outputs).await?;
///
/// // Returns summary instead of full history when loading
/// let vars = memory.load_memory_variables(&HashMap::new()).await?;
/// ```
pub struct ConversationSummaryMemory<M: BaseChatModel> {
    llm: M,

    /// Current summary (M67: removed Mutex - &mut self already guarantees exclusive access)
    buffer: String,

    /// Chat history (H29: trimmed after each summary to prevent unbounded growth)
    chat_memory: ChatMessageHistory,

    /// Input key name
    input_key: String,

    /// Output key name
    output_key: String,

    /// Memory variable name
    memory_key: String,

    /// Summary prompt
    summary_prompt: String,

    /// Whether to return message objects
    return_messages: bool,

    /// H29: Maximum number of recent message pairs to keep in chat_memory
    /// after summarization. Older messages are discarded since the summary
    /// already captures their content. Default: 2 (last turn only).
    max_recent_turns: usize,

    /// P2-4: 摘要 LLM 失败时累计的未总结增量(本轮 + 之前失败的轮次)。
    /// 下轮成功总结时并入 `new_lines` 一并总结,保证失败轮次的内容不丢失。
    pending_lines: String,

    /// FA-78: the same failed turns as structured messages, so `load_memory_variables`
    /// can expose them raw while they wait for the next summarization retry. Without
    /// this the model only saw the stale summary and lost the failed turns entirely.
    pending_messages: Vec<Message>,

    /// P2-4: 最近一次摘要 LLM 失败的原因;成功总结或 `clear()` 后清空。
    /// 摘要失败不再让 `save_context` 冒泡错误打断链,而是保留旧摘要继续工作。
    last_summary_error: Option<String>,
}

impl<M: BaseChatModel> ConversationSummaryMemory<M> {
    /// Create a new summary memory
    pub fn new(llm: M) -> Self {
        Self {
            llm,
            buffer: String::new(),
            chat_memory: ChatMessageHistory::new(),
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            memory_key: "history".to_string(),
            summary_prompt: DEFAULT_SUMMARY_PROMPT.to_string(),
            return_messages: false,
            max_recent_turns: 2,
            pending_lines: String::new(),
            pending_messages: Vec::new(),
            last_summary_error: None,
        }
    }

    /// Create from existing messages
    pub fn from_messages(llm: M, messages: Vec<Message>) -> Self {
        let chat_memory = ChatMessageHistory::from_messages(messages);
        Self {
            llm,
            buffer: String::new(),
            chat_memory,
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            memory_key: "history".to_string(),
            summary_prompt: DEFAULT_SUMMARY_PROMPT.to_string(),
            return_messages: false,
            max_recent_turns: 2,
            pending_lines: String::new(),
            pending_messages: Vec::new(),
            last_summary_error: None,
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

    /// Set summary prompt
    pub fn with_summary_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.summary_prompt = prompt.into();
        self
    }

    /// Set whether to return message objects
    pub fn with_return_messages(mut self, return_messages: bool) -> Self {
        self.return_messages = return_messages;
        self
    }

    /// H29: Set maximum recent turns to keep in chat_memory after summarization
    pub fn with_max_recent_turns(mut self, max: usize) -> Self {
        self.max_recent_turns = max;
        self
    }

    /// Get chat history
    pub fn chat_memory(&self) -> &ChatMessageHistory {
        &self.chat_memory
    }

    /// Get current summary
    pub async fn buffer(&self) -> String {
        self.buffer.clone()
    }

    /// P2-4: 最近一次摘要失败的原因(无失败则 `None`)。
    pub fn last_summary_error(&self) -> Option<&str> {
        self.last_summary_error.as_deref()
    }

    /// P2-4: 摘要失败后累计的待总结增量行。
    pub fn pending_lines(&self) -> &str {
        &self.pending_lines
    }

    /// Format new conversation lines
    fn format_new_lines(&self, input: &str, output: &str) -> String {
        format!("Human: {}\nAI: {}", input, output)
    }

    /// Generate new summary
    async fn predict_new_summary(&self, new_lines: &str) -> Result<String, MemoryError> {
        let buffer = self.buffer.clone();

        // P2-4: 把之前失败轮次累计的增量并入本次总结,失败轮次的内容不丢失。
        let mut combined = String::new();
        if !self.pending_lines.is_empty() {
            combined.push_str(&self.pending_lines);
            combined.push('\n');
        }
        combined.push_str(new_lines);

        let prompt = {
            let template = PromptTemplate::new(&self.summary_prompt);
            let mut vars: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
            vars.insert("summary", buffer.as_str());
            vars.insert("new_lines", combined.as_str());
            template
                .format(&vars)
                .unwrap_or_else(|_| self.summary_prompt.clone())
        };

        let messages = vec![Message::human(&prompt)];

        let result =
            self.llm.invoke(messages, None).await.map_err(|e| {
                MemoryError::SaveError(format!("LLM summary generation failed: {}", e))
            })?;

        Ok(result.content)
    }

    /// H29/D2: Trim `chat_memory` to prevent unbounded growth. Since the
    /// summary continuously captures all conversation content, only the most
    /// recent turns are kept for context continuity. Runs on both the success
    /// and the summary-failure path (a failed summarization still appends to
    /// `pending_lines`, so the trimmed content is not lost).
    fn trim_chat_memory(&mut self) {
        let max_messages = self.max_recent_turns * 2;
        let current_len = self.chat_memory.len();
        if current_len > max_messages {
            let messages = self.chat_memory.messages().to_vec();
            self.chat_memory.clear();
            // Preserve System messages and the most recent turns
            let start = current_len.saturating_sub(max_messages);
            for msg in messages.iter().take(start) {
                if matches!(msg.message_type, lc_schema::MessageType::System) {
                    self.chat_memory.add_system_message(&msg.content);
                }
            }
            for msg in messages.iter().skip(start) {
                if matches!(msg.message_type, lc_schema::MessageType::Human) {
                    self.chat_memory.add_user_message(&msg.content);
                } else if matches!(msg.message_type, lc_schema::MessageType::AI) {
                    // 0.22.0 H-M2: this trim drops Tool messages, so keep it
                    // consistent by also dropping any assistant message that
                    // *carries* tool_calls. Keeping an assistant.tool_calls
                    // without its tool results is a dangling pair → OpenAI/
                    // Anthropic 400. (The summary already captured the content.)
                    if msg.tool_calls.is_none() {
                        self.chat_memory.add_ai_message(&msg.content);
                    }
                } else if matches!(msg.message_type, lc_schema::MessageType::System) {
                    self.chat_memory.add_system_message(&msg.content);
                }
            }
        }
    }
}

#[async_trait]
impl<M: BaseChatModel + Send + Sync + 'static> BaseMemory for ConversationSummaryMemory<M>
where
    <M as Runnable<Vec<Message>, LLMResult>>::Error: std::fmt::Display,
{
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

        let buffer = self.buffer.clone();

        if self.return_messages {
            let summary_msg = Message::system(&buffer);
            // MEDIUM-fix: `memory_variables_to_messages` (base.rs) only consumes
            // `Value::Array` or `Value::String` — a bare `Value::Object` is
            // silently dropped, so the summary history vanished for LCEL/session
            // bridging consumers. Render the summary as a one-element message
            // array so the summary survives the messages path.
            let mut messages_value = vec![serialize_message_to_prompt(&summary_msg)?];
            // FA-78: turns whose summarization failed are still pending retry; expose
            // them raw instead of returning only the stale summary.
            messages_value.extend(
                self.pending_messages
                    .iter()
                    .map(serialize_message_to_prompt)
                    .collect::<Result<Vec<_>, MemoryError>>()?,
            );
            result.insert(self.memory_key.clone(), Value::Array(messages_value));
        } else {
            let mut history = buffer;
            if !self.pending_messages.is_empty() {
                if !history.is_empty() {
                    history.push_str("\n\n");
                }
                // FA-78: keep the unsummarized turns visible until a retry succeeds.
                for msg in &self.pending_messages {
                    let role = match msg.message_type {
                        lc_schema::MessageType::Human => "Human",
                        lc_schema::MessageType::AI => "AI",
                        lc_schema::MessageType::System => "System",
                        lc_schema::MessageType::Tool { .. } => "Tool",
                    };
                    history.push_str(&format!("{}: {}\n", role, msg.content));
                }
            }
            result.insert(self.memory_key.clone(), Value::String(history));
        }

        Ok(result)
    }

    /// FA-140/FA-161: a fork inherits the compacted prefix as its starting
    /// summary. A fresh memory has an empty `buffer`; appending keeps a summary
    /// already present (e.g. when a caller seeds after use). Returns true.
    fn set_compacted_summary(&mut self, summary: String) -> bool {
        if self.buffer.is_empty() {
            self.buffer = summary;
        } else {
            self.buffer.push('\n');
            self.buffer.push_str(&summary);
        }
        true
    }

    async fn save_context(
        &mut self,
        inputs: &HashMap<String, String>,
        outputs: &HashMap<String, String>,
    ) -> Result<(), MemoryError> {
        // P1-1: 与 Buffer/Window 一致——缺失 key 返回 SaveError,不再静默用空串
        // 存空消息(否则 LLM 会对 "Human: \nAI: " 空行总结,白烧一次调用)。
        let input = inputs.get(&self.input_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing input key '{}'", self.input_key))
        })?;
        let output = outputs.get(&self.output_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing output key '{}'", self.output_key))
        })?;

        self.chat_memory.add_user_message(input);
        self.chat_memory.add_ai_message(output);

        let new_lines = self.format_new_lines(input, output);

        // P2-4: 摘要失败时保留旧摘要、记录错误并把本轮增量累计到 pending_lines
        // 供下轮重试,而不是让错误冒泡打断上层链。
        let new_summary = match self.predict_new_summary(&new_lines).await {
            Ok(s) => s,
            Err(e) => {
                if !self.pending_lines.is_empty() {
                    self.pending_lines.push('\n');
                }
                self.pending_lines.push_str(&new_lines);
                // FA-78: retain the failed turn as structured messages too, so the
                // load path can surface it raw while it waits for a retry.
                self.pending_messages.push(Message::human(input.as_str()));
                self.pending_messages.push(Message::ai(output.as_str()));
                self.last_summary_error = Some(e.to_string());
                log::warn!(
                    "ConversationSummaryMemory summarization failed, keeping old summary for next retry: {}",
                    e
                );
                // D2 (M-me1): the failure path must trim too — otherwise a
                // persistently failing summary lets chat_memory grow unbounded.
                self.trim_chat_memory();
                return Ok(());
            }
        };

        self.buffer = new_summary;
        self.pending_lines.clear();
        self.pending_messages.clear();
        self.last_summary_error = None;

        // H29/D2: Trim chat_memory to prevent unbounded growth.
        self.trim_chat_memory();

        Ok(())
    }

    async fn clear(&mut self) -> Result<(), MemoryError> {
        self.buffer = String::new();
        self.chat_memory.clear();
        self.pending_lines.clear();
        self.pending_messages.clear();
        self.last_summary_error = None;
        Ok(())
    }
}

/// P0-1: `ConversationSummaryMemory` 实现 `BaseChatMemory`。
impl<M: BaseChatModel + Send + Sync + 'static> BaseChatMemory for ConversationSummaryMemory<M>
where
    <M as Runnable<Vec<Message>, LLMResult>>::Error: std::fmt::Display,
{
    fn messages(&self) -> &[Message] {
        self.chat_memory.messages()
    }

    fn add_message(&mut self, message: Message) {
        self.chat_memory.add_message(message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::memory_variables_to_messages;
    use crate::test_support::MockLlm;
    use lc_providers::{OpenAIChat, OpenAIConfig};

    fn create_test_config() -> OpenAIConfig {
        OpenAIConfig {
            api_key: "sk-test".into(),
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-3.5-turbo".to_string(),
            streaming: false,
            ..Default::default()
        }
    }

    #[test]
    fn test_new() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm);

        assert_eq!(memory.memory_variables(), vec!["history"]);
    }

    #[test]
    fn test_with_options() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm)
            .with_input_key("question")
            .with_output_key("answer")
            .with_memory_key("context");

        assert_eq!(memory.input_key, "question");
        assert_eq!(memory.output_key, "answer");
        assert_eq!(memory.memory_key, "context");
    }

    #[test]
    fn test_from_messages() {
        let llm = OpenAIChat::new(create_test_config());
        let messages = vec![Message::human("Hello"), Message::ai("Hello!")];
        let memory: ConversationSummaryMemory<OpenAIChat> =
            ConversationSummaryMemory::from_messages(llm, messages);

        assert_eq!(memory.chat_memory().len(), 2);
    }

    #[test]
    fn test_format_new_lines() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm);

        let new_lines = memory.format_new_lines("Hello", "Hello!");
        assert_eq!(new_lines, "Human: Hello\nAI: Hello!");
    }

    #[tokio::test]
    async fn test_buffer_initial_empty() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm);

        let buffer = memory.buffer().await;
        assert!(buffer.is_empty());
    }

    #[tokio::test]
    async fn test_load_memory_variables_empty() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm);

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();

        assert!(history.is_empty());
    }

    /// M14: with `return_messages`, the serialized summary system `Message` must be
    /// surfaced as a real value, not the previously swallowed `Value::Null` — the
    /// summary text has to survive serialization.
    #[tokio::test]
    async fn test_load_memory_variables_return_messages_not_null() {
        let llm = OpenAIChat::new(create_test_config());
        let mut memory: ConversationSummaryMemory<OpenAIChat> =
            ConversationSummaryMemory::new(llm).with_return_messages(true);
        memory.buffer = "This is a summary.".to_string();

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let value = vars.get("history").unwrap();
        assert!(
            !value.is_null(),
            "return_messages must yield a Message, not a swallowed Null"
        );
        let json = serde_json::to_value(value).unwrap();
        assert!(
            json.to_string().contains("This is a summary."),
            "summary text must survive serialization, got: {json}"
        );
    }

    /// MEDIUM-fix: with `return_messages`, the summary must survive the
    /// `memory_variables_to_messages` bridge (LCEL / session consumers). The old
    /// single-Object shape was silently dropped by that bridge; as a one-element
    /// Array the summary round-trips and stays visible to consumers.
    #[tokio::test]
    async fn test_return_messages_summary_survives_messages_path() {
        let llm = OpenAIChat::new(create_test_config());
        let mut memory: ConversationSummaryMemory<OpenAIChat> =
            ConversationSummaryMemory::new(llm).with_return_messages(true);
        memory.buffer = "the summary of our talk so far".to_string();

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let messages = memory_variables_to_messages(&vars);
        assert_eq!(messages.len(), 1);
        assert!(
            messages[0]
                .content
                .contains("the summary of our talk so far"),
            "summary must reach the messages path, got: {:?}",
            messages[0].content
        );
        assert!(
            matches!(messages[0].message_type, lc_schema::MessageType::System),
            "the summary should surface as a System message"
        );
    }

    #[tokio::test]
    async fn test_clear() {
        let llm = OpenAIChat::new(create_test_config());
        let mut memory: ConversationSummaryMemory<OpenAIChat> = ConversationSummaryMemory::new(llm);

        memory.chat_memory.add_user_message("test");
        memory.chat_memory.add_ai_message("reply");

        memory.buffer = "Test summary".to_string();

        memory.clear().await.unwrap();

        assert!(memory.buffer().await.is_empty());
        assert_eq!(memory.chat_memory().len(), 0);
    }

    /// P2-4: 摘要 LLM 失败时保留旧摘要、记录错误、不让 `save_context` 冒泡;
    /// 下轮成功总结时把失败轮次补进新摘要。
    #[tokio::test]
    async fn test_summary_failure_keeps_old_summary_and_retries() {
        // MockLlm 按 LIFO 消费:先失败,后成功。
        let llm = MockLlm::new(vec![
            Ok("final summary".to_string()),
            Err("summarizer down".to_string()),
        ]);
        let mut memory: ConversationSummaryMemory<MockLlm> = ConversationSummaryMemory::new(llm);

        let inputs = HashMap::from([("input".to_string(), "你好".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "你好!".to_string())]);

        // 第一轮:摘要失败 -> save_context 返回 Ok,旧摘要保留,错误被记录
        memory.save_context(&inputs, &outputs).await.unwrap();
        assert!(memory.buffer().await.is_empty(), "失败时不应覆盖旧摘要");
        assert!(memory
            .last_summary_error()
            .unwrap()
            .contains("summarizer down"));
        assert!(memory.pending_lines().contains("Human: 你好"));

        // 第二轮:摘要成功 -> 新摘要生效,错误与增量清空
        memory.save_context(&inputs, &outputs).await.unwrap();
        assert_eq!(memory.buffer().await, "final summary");
        assert!(memory.last_summary_error().is_none());
        assert!(memory.pending_lines().is_empty());
    }

    /// FA-78: while a failed turn waits in the retry buffer, loading memory must
    /// expose it raw rather than returning only the stale summary.
    #[tokio::test]
    async fn failed_summary_turns_remain_visible_on_load() {
        let llm = MockLlm::new(vec![Err("summarizer down".to_string())]);
        let mut memory: ConversationSummaryMemory<MockLlm> = ConversationSummaryMemory::new(llm);

        let inputs = HashMap::from([("input".to_string(), "hello".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "hi there".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            history.contains("Human: hello") && history.contains("AI: hi there"),
            "unsummarized turn must stay visible on load, got: {history:?}"
        );
        // The retry buffer is preserved for the next summarization attempt.
        assert!(memory.pending_lines().contains("Human: hello"));
    }

    /// FA-78 (messages path): the pending turn must survive as real Human/AI
    /// messages, not just as text in the string form.
    #[tokio::test]
    async fn failed_summary_turns_survive_return_messages_path() {
        let llm = MockLlm::new(vec![Err("summarizer down".to_string())]);
        let mut memory: ConversationSummaryMemory<MockLlm> =
            ConversationSummaryMemory::new(llm).with_return_messages(true);

        let inputs = HashMap::from([("input".to_string(), "hello".to_string())]);
        let outputs = HashMap::from([("output".to_string(), "hi there".to_string())]);
        memory.save_context(&inputs, &outputs).await.unwrap();

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let messages = memory_variables_to_messages(&vars);
        assert!(
            messages
                .iter()
                .any(|m| matches!(m.message_type, lc_schema::MessageType::Human)
                    && m.content == "hello"),
            "pending human turn must reach the messages path: {messages:?}"
        );
        assert!(
            messages
                .iter()
                .any(|m| matches!(m.message_type, lc_schema::MessageType::AI)
                    && m.content == "hi there"),
            "pending AI turn must reach the messages path: {messages:?}"
        );
    }
}
