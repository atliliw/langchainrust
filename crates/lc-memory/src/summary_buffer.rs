// lc-memory/src/summary_buffer.rs
//! Conversation Summary Buffer Memory
//!
//! Combines summary and full conversation, balancing token consumption and conversation quality.

use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

use super::base::{
    serialize_message_to_prompt, BaseChatMemory, BaseMemory, ChatMessageHistory, MemoryError,
};
use lc_core::language_models::BaseChatModel;
use lc_core::language_models::LLMResult;
use lc_core::runnables::Runnable;
use lc_core::token_counter::{CharRatioCounter, TiktokenCounter, TokenCounter};
use lc_prompts::PromptTemplate;
use lc_schema::{Message, MessageType};

const DEFAULT_SUMMARY_PROMPT: &str =
    "Progressively summarize the conversation, adding new content to the previous summary.

Current summary:
{summary}

New lines of conversation:
{new_lines}

New summary:";

/// 0.26.0 §3.3: 摘要连续失败多少轮后,不等摘要成功先强制把历史修剪回窗口预算,
/// 保证内存有界。瞬态故障在此上限内保留原始消息供重试(不丢数据);持久故障越过
/// 上限即放弃重试,避免 `chat_memory` 因失败批次不断累积而无界膨胀。
const MAX_CONSECUTIVE_SUMMARY_FAILURES: u32 = 3;

/// Conversation Summary Buffer Memory
///
/// Combines summary and full conversation:
/// - Keeps the last k rounds of full conversation (ensuring fluency)
/// - Summarizes older conversations (saving tokens)
///
/// # Example
/// ```ignore
/// use lc_memory::ConversationSummaryBufferMemory;
/// use lc_providers::OpenAIChat;
///
/// let llm = OpenAIChat::new(config);
/// let memory = ConversationSummaryBufferMemory::new(llm, 5); // Keep last 5 rounds
///
/// // After 20 rounds:
/// // - First 15 rounds -> summary
/// // - Last 5 rounds -> full conversation
/// ```
pub struct ConversationSummaryBufferMemory<M: BaseChatModel> {
    llm: M,

    /// M67: Removed `Mutex<String>` - &mut self already guarantees exclusive access
    buffer: String,
    chat_memory: ChatMessageHistory,

    max_token_limit: usize,

    /// P1-2: 可插拔 token 计数器。默认 `TiktokenCounter`(与 `ContextWindow`
    /// 同口径,BPE 预算语义统一);可注入 `CharRatioCounter` 保留零依赖快路径。
    counter: Arc<dyn TokenCounter>,

    input_key: String,
    output_key: String,
    memory_key: String,

    summary_prompt: String,
    return_messages: bool,

    /// P2-4: 最近一次摘要 LLM 失败的原因;成功总结或 `clear()` 后清空。
    /// 摘要失败时保留旧摘要与原始消息,不清空 `chat_memory`,下轮 prune 重试。
    last_summary_error: Option<String>,

    /// 0.26.0 §3.3: 连续摘要失败次数。达到 `max_consecutive_summary_failures`
    /// 后强制窗口修剪,保证内存有界;成功总结或 `clear()` 后清零。
    consecutive_summary_failures: u32,

    /// §3.3: 允许连续失败的最大次数(阈值),默认 [`MAX_CONSECUTIVE_SUMMARY_FAILURES`]。
    /// 可 `with_max_consecutive_summary_failures` 调整。
    max_consecutive_summary_failures: u32,
}

impl<M: BaseChatModel> ConversationSummaryBufferMemory<M> {
    /// 使用给定的 LLM 与 token 预算创建新的摘要缓冲记忆。
    pub fn new(llm: M, max_token_limit: usize) -> Self {
        Self {
            llm,
            buffer: String::new(),
            chat_memory: ChatMessageHistory::new(),
            max_token_limit,
            counter: Self::default_token_counter(),
            input_key: "input".to_string(),
            output_key: "output".to_string(),
            memory_key: "history".to_string(),
            summary_prompt: DEFAULT_SUMMARY_PROMPT.to_string(),
            return_messages: false,
            last_summary_error: None,
            consecutive_summary_failures: 0,
            max_consecutive_summary_failures: MAX_CONSECUTIVE_SUMMARY_FAILURES,
        }
    }

    /// 设置输入 key,`save_context` 用它从 inputs 中取出用户输入。
    pub fn with_input_key(mut self, key: impl Into<String>) -> Self {
        self.input_key = key.into();
        self
    }

    /// 设置输出 key,`save_context` 用它从 outputs 中取出 AI 输出。
    pub fn with_output_key(mut self, key: impl Into<String>) -> Self {
        self.output_key = key.into();
        self
    }

    /// 设置记忆 key,加载的历史将暴露在该 key 下。
    pub fn with_memory_key(mut self, key: impl Into<String>) -> Self {
        self.memory_key = key.into();
        self
    }

    /// 设置用于生成摘要的提示词模板。
    pub fn with_summary_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.summary_prompt = prompt.into();
        self
    }

    /// 设置加载的历史是否以消息列表(而非文本)形式返回。
    pub fn with_return_messages(mut self, return_messages: bool) -> Self {
        self.return_messages = return_messages;
        self
    }

    /// 注入自定义 token 计数器。
    ///
    /// 默认 `TiktokenCounter`(BPE 口径,与 `ContextWindow` 一致);需要零依赖
    /// 快路径时注入 `CharRatioCounter::new(4)`。
    pub fn with_counter(mut self, counter: Arc<dyn TokenCounter>) -> Self {
        self.counter = counter;
        self
    }

    /// §3.3: 设置连续摘要失败多少次后强制窗口修剪(默认 `MAX_CONSECUTIVE_SUMMARY_FAILURES`)。
    pub fn with_max_consecutive_summary_failures(mut self, max: u32) -> Self {
        self.max_consecutive_summary_failures = max.max(1);
        self
    }

    /// P1-3: 从持久化存储回灌摘要状态,保证续写会话摘要链连续。
    pub fn set_summary(&mut self, summary: impl Into<String>) {
        self.buffer = summary.into();
    }

    /// P1-3: 设置 token 预算(持久化 config 的单一来源)。
    pub fn set_max_token_limit(&mut self, max_token_limit: usize) {
        self.max_token_limit = max_token_limit;
    }

    /// 返回底层聊天消息历史的不可变引用。
    pub fn chat_memory(&self) -> &ChatMessageHistory {
        &self.chat_memory
    }

    /// 返回底层聊天消息历史的可变引用。
    pub fn chat_memory_mut(&mut self) -> &mut ChatMessageHistory {
        &mut self.chat_memory
    }

    /// 返回当前配置的 token 预算。
    pub fn max_token_limit(&self) -> usize {
        self.max_token_limit
    }

    /// 返回当前的摘要缓冲内容。
    pub async fn buffer(&self) -> String {
        self.buffer.clone()
    }

    /// P2-4: 最近一次摘要失败的原因(无失败则 `None`)。
    pub fn last_summary_error(&self) -> Option<&str> {
        self.last_summary_error.as_deref()
    }

    /// P1-2: 估算文本 token 数,委托给可插拔计数器(默认 BPE 口径)。
    fn estimate_tokens(&self, text: &str) -> usize {
        self.counter.count_tokens(text) as usize
    }

    /// Rebuild `chat_memory` to contain exactly the kept-window `kept` messages.
    ///
    /// FA-82: `kept` is a contiguous, already-pruned suffix, so every assistant
    /// `tool_calls` message in it is followed by its tool result(s). Keeping the whole
    /// suffix preserves complete call/result pairs; the old rebuild dropped both, which
    /// silently lost tool observations that the summary (covering only the removed
    /// prefix) never captured. A leading `Tool` message can only be an orphan (its call
    /// fell outside the suffix), so it is dropped defensively.
    ///
    /// Shared by the summary-success path and the §3.3 persistent-failure prune, so both
    /// keep the buffer bounded to the window.
    fn retain_to_window(&mut self, kept: &[Message]) {
        self.chat_memory.clear();
        let first_kept = kept
            .iter()
            .position(|msg| !matches!(msg.message_type, MessageType::Tool { .. }))
            .unwrap_or(kept.len());
        for msg in &kept[first_kept..] {
            // H-5: preserve each surviving message's `Message::id` (persistence
            // lineage) through the rebuild. The `add_*_message` helpers mint a
            // fresh id-less `Message`; on the next persistent save
            // `stamp_missing_ids` would then assign a NEW id and the
            // optimistic-lock merge would re-append the already-persisted window —
            // the Mongo doc regrows on EVERY summary (violating M13). Cloning the
            // surviving message keeps its id, so the re-read snapshot dedups
            // against the remote by identity instead of being re-appended.
            self.chat_memory.add_message(msg.clone());
        }
    }

    fn prune_messages(&self, messages: &[Message]) -> Vec<Message> {
        let total_tokens = messages
            .iter()
            .map(|m| self.estimate_tokens(&m.content))
            .sum::<usize>();

        if total_tokens <= self.max_token_limit {
            return messages.to_vec();
        }

        let mut kept_messages = Vec::new();
        let mut current_tokens = 0;

        for msg in messages.iter().rev() {
            let msg_tokens = self.estimate_tokens(&msg.content);
            if current_tokens + msg_tokens <= self.max_token_limit {
                kept_messages.push(msg.clone());
                current_tokens += msg_tokens;
            } else {
                break;
            }
        }

        kept_messages.reverse();

        // 0.22.0 H-M2: the window must not open on an orphaned Tool message.
        // Pruning keeps the newest suffix, so a kept window can start on a
        // `Tool` / tool RESULT whose matching assistant `tool_calls` fell
        // outside the window. A standalone tool message is malformed for
        // OpenAI/Anthropic (tool message without a preceding assistant
        // tool_calls → 400). Drop any leading Tool messages until the window
        // opens on a non-Tool message.
        while kept_messages
            .first()
            .is_some_and(|m| matches!(m.message_type, MessageType::Tool { .. }))
        {
            kept_messages.remove(0);
            // The token budget may now be under the limit; that is fine.
            // Subsequent turns re-run the pruner as history grows.
            if kept_messages.is_empty() {
                break;
            }
        }

        kept_messages
    }

    /// 默认 token 计数器:优先 `TiktokenCounter`(BPE 口径,与 `ContextWindow` 一致);
    /// tiktoken 模型加载失败(离线/缺模型)时优雅降级为字符比估算,
    /// 使 `new()` 保持不可失败的签名。
    fn default_token_counter() -> Arc<dyn TokenCounter> {
        TiktokenCounter::new()
            .map(|c| Arc::new(c) as Arc<dyn TokenCounter>)
            .unwrap_or_else(|_| Arc::new(CharRatioCounter::new(4)) as Arc<dyn TokenCounter>)
    }

    async fn predict_new_summary(&self, new_lines: &str) -> Result<String, MemoryError> {
        let buffer = self.buffer.clone();

        let prompt = {
            let template = PromptTemplate::new(&self.summary_prompt);
            let mut vars: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
            vars.insert("summary", buffer.as_str());
            vars.insert("new_lines", new_lines);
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
}

#[async_trait]
impl<M: BaseChatModel + Send + Sync + 'static> BaseMemory for ConversationSummaryBufferMemory<M>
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
        let messages = self.chat_memory.messages();
        // FA-79: while summarization is failing, the retained raw messages are the
        // only copy of the not-yet-summarized history (the summary is stale). Pruning
        // them to the token window hid everything below the window behind that stale
        // summary, so those turns were absent from the model context until a retry
        // happened to succeed. Expose them all until summarization recovers.
        let pruned = if self.consecutive_summary_failures > 0 {
            messages.to_vec()
        } else {
            self.prune_messages(messages)
        };

        if self.return_messages {
            let mut all_messages = Vec::new();

            if !buffer.is_empty() {
                all_messages.push(Message::system(&buffer));
            }

            all_messages.extend(pruned);

            // 0.25.0 D6 (M-me5): propagate folding failures instead of
            // silently injecting Null.
            // M13: ids (persistence lineage) are stripped before serialization so
            // the prompt history is byte-identical to pre-id-stamping memory output.
            let messages_value: Vec<Value> = all_messages
                .iter()
                .map(serialize_message_to_prompt)
                .collect::<Result<Vec<_>, MemoryError>>()?;

            result.insert(self.memory_key.clone(), Value::Array(messages_value));
        } else {
            let mut history = String::new();

            if !buffer.is_empty() {
                history.push_str(&format!("Summary: {}\n\n", buffer));
            }

            for msg in &pruned {
                let role = match msg.message_type {
                    lc_schema::MessageType::Human => "Human",
                    lc_schema::MessageType::AI => "AI",
                    lc_schema::MessageType::System => "System",
                    lc_schema::MessageType::Tool { .. } => "Tool",
                };
                history.push_str(&format!("{}: {}\n", role, msg.content));
            }

            result.insert(self.memory_key.clone(), Value::String(history));
        }

        Ok(result)
    }

    /// FA-140/FA-161: `buffer` holds the running summary, which is exactly the
    /// slot an inherited compacted prefix belongs in. The pruned window still
    /// renders after it, so the fork keeps both summary and recent turns.
    /// Returns true.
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
        // 存空消息(否则会对空行做无意义摘要,白烧一次 LLM 调用)。
        let input = inputs.get(&self.input_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing input key '{}'", self.input_key))
        })?;
        let output = outputs.get(&self.output_key).ok_or_else(|| {
            MemoryError::SaveError(format!("Missing output key '{}'", self.output_key))
        })?;

        self.chat_memory.add_user_message(input);
        self.chat_memory.add_ai_message(output);

        let messages = self.chat_memory.messages();
        let total_tokens = messages
            .iter()
            .map(|m| self.estimate_tokens(&m.content))
            .sum::<usize>();

        if total_tokens > self.max_token_limit {
            let pruned = self.prune_messages(messages);

            let pruned_count = pruned.len();

            if messages.len() > pruned_count {
                let messages_to_summarize: Vec<&Message> = messages
                    .iter()
                    .take(messages.len() - pruned_count)
                    .collect();

                if !messages_to_summarize.is_empty() {
                    let new_lines: String = messages_to_summarize
                        .iter()
                        .map(|m| {
                            let role = match m.message_type {
                                lc_schema::MessageType::Human => "Human",
                                lc_schema::MessageType::AI => "AI",
                                lc_schema::MessageType::System => "System",
                                lc_schema::MessageType::Tool { .. } => "Tool",
                            };
                            format!("{}: {}", role, m.content)
                        })
                        .collect::<Vec<_>>()
                        .join("\n");

                    // P2-4: 摘要失败时保留旧摘要、不清空 chat_memory(原始消息
                    // 留下,下轮 prune 会再次尝试总结);错误记录到 last_summary_error
                    // 供上层观察,不冒泡打断链。
                    // 0.26.0 §3.3: 但"保留供重试"只对瞬态故障正确——若摘要长期
                    // 失败,每轮失败的待总结批次一直累积,chat_memory 无界膨胀。
                    // 连续失败达阈值后强制修剪回窗口,保证内存有界。
                    match self.predict_new_summary(&new_lines).await {
                        Ok(new_summary) => {
                            self.buffer = new_summary;
                            self.last_summary_error = None;
                            self.consecutive_summary_failures = 0;

                            self.retain_to_window(&pruned);
                        }
                        Err(e) => {
                            self.last_summary_error = Some(e.to_string());
                            self.consecutive_summary_failures += 1;
                            if self.consecutive_summary_failures
                                >= self.max_consecutive_summary_failures
                            {
                                // 越过阈值:放弃重试,将历史修剪回窗口(丢弃未能总结的
                                // 最旧轮次),让内存回到预算内。瞬态故障已获得全部
                                // 重试次数,不会因单次抖动丢数据。
                                self.retain_to_window(&pruned);
                                self.consecutive_summary_failures = 0;
                                log::error!(
                                    "ConversationSummaryBufferMemory: summarization failed {} consecutive times; forced window prune, dropped un-summarized turns to keep memory bounded: {}",
                                    self.max_consecutive_summary_failures, e
                                );
                            } else {
                                log::warn!(
                                    "ConversationSummaryBufferMemory summarization failed (attempt {}), keeping old summary and original messages for next retry: {}",
                                    self.consecutive_summary_failures, e
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    async fn clear(&mut self) -> Result<(), MemoryError> {
        self.buffer = String::new();
        self.chat_memory.clear();
        self.last_summary_error = None;
        self.consecutive_summary_failures = 0;
        Ok(())
    }
}

/// P0-1: `ConversationSummaryBufferMemory` 实现 `BaseChatMemory`。
impl<M: BaseChatModel + Send + Sync + 'static> BaseChatMemory for ConversationSummaryBufferMemory<M>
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
    use crate::test_support::MockLlm;
    use lc_providers::{OpenAIChat, OpenAIConfig};

    fn create_test_config() -> OpenAIConfig {
        OpenAIConfig::default()
    }

    #[test]
    fn test_new() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        assert_eq!(memory.memory_variables(), vec!["history"]);
        assert_eq!(memory.max_token_limit(), 1000);
    }

    #[test]
    fn test_with_options() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 500)
                .with_input_key("question")
                .with_output_key("answer")
                .with_memory_key("context")
                .with_return_messages(true);

        assert_eq!(memory.input_key, "question");
        assert_eq!(memory.output_key, "answer");
        assert_eq!(memory.memory_key, "context");
        assert!(memory.return_messages);
    }

    #[test]
    fn test_estimate_tokens_uses_default_counter() {
        // 默认 TiktokenCounter(BPE 口径);离线时降级 CharRatioCounter。
        // 两种实现下,较长文本的估算 token 数都严格大于较短文本。
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        let text1 = "Hello";
        let text2 = "Hello World";
        let text3 = "This is some Chinese text";

        assert!(memory.estimate_tokens(text1) > 0);
        assert!(memory.estimate_tokens(text2) > memory.estimate_tokens(text1));
        assert!(memory.estimate_tokens(text3) > 0);
    }

    #[test]
    fn test_with_counter_injection() {
        // 注入 CharRatioCounter(ratio=4):8 个字符估算 2 token,可复现、不依赖 tiktoken。
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000)
                .with_counter(std::sync::Arc::new(CharRatioCounter::new(4)));

        assert_eq!(memory.estimate_tokens("abcdefgh"), 2);
    }

    /// 0.26.0 §3.3 — persistent summarization failure must not let
    /// `chat_memory` grow unbounded. After `max_consecutive_summary_failures`
    /// consecutive failures the buffer force-prunes back to the window, so many
    /// failing saves stay bounded instead of accumulating every turn.
    #[tokio::test]
    async fn persistent_summary_failure_keeps_chat_memory_bounded() {
        // LLM always fails summarization.
        let llm = MockLlm::new(vec![Err("summary provider down".to_string()); 100]);
        let mut memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 40)
                .with_counter(std::sync::Arc::new(CharRatioCounter::new(4)))
                .with_max_consecutive_summary_failures(3);

        // 20 large saving turns: each pushes `chat_memory` over the 40-token
        // budget and attempts (and fails) the summary. Without the §3.3 bound
        // this accumulates ~40 messages; with it, memory collapses back to the
        // window every threshold failures.
        for _ in 0..20 {
            let mut inputs = HashMap::new();
            inputs.insert("input".to_string(), "x".repeat(400)); // ~100 tokens
            let mut outputs = HashMap::new();
            outputs.insert("output".to_string(), "y".repeat(20));
            memory.save_context(&inputs, &outputs).await.unwrap();
        }

        let len = memory.chat_memory().messages().len();
        assert!(
            len < 30,
            "chat_memory must stay bounded under persistent summary failure (got {len} messages after 20 saves)"
        );
        assert!(
            memory.last_summary_error().is_some(),
            "the summary failure must remain observable via last_summary_error"
        );
    }

    /// H-5 regression: the summary-window rebuild must preserve each surviving
    /// message's `Message::id` (persistence lineage / invariant M13). Dropping it
    /// makes the next persistent save stamp a fresh id and re-append the
    /// already-persisted window, so the Mongo document grows on EVERY summary.
    #[test]
    fn retain_to_window_preserves_surviving_message_ids() {
        let llm = MockLlm::new(vec![]);
        let mut memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        // A kept window of messages that already carry lineage ids (as after the
        // first persistent save).
        let window = vec![
            Message::human("h1").with_id("id-1"),
            Message::ai("a1").with_id("id-2"),
            Message::human("h2").with_id("id-3"),
            Message::ai("a3").with_id("id-4"),
        ];

        memory.retain_to_window(&window);

        let rebuilt = memory.chat_memory().messages();
        assert_eq!(rebuilt.len(), 4);
        for (orig, rebuilt) in window.iter().zip(rebuilt.iter()) {
            assert_eq!(
                rebuilt.id, orig.id,
                "retain_to_window must preserve Message::id (M13)"
            );
        }
    }

    #[tokio::test]
    async fn test_set_summary_and_token_limit() {
        // P1-3: 持久化回灌摘要 + 预算单一来源。
        let llm = OpenAIChat::new(create_test_config());
        let mut memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        memory.set_summary("previous summary".to_string());
        assert_eq!(memory.buffer().await, "previous summary");

        memory.set_max_token_limit(500);
        assert_eq!(memory.max_token_limit(), 500);
    }

    #[test]
    fn test_prune_messages_within_limit() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        let messages = vec![
            Message::human("Short message 1"),
            Message::ai("Short reply 1"),
        ];

        let pruned = memory.prune_messages(&messages);

        assert_eq!(pruned.len(), 2);
    }

    /// 0.22.0 H-M2: pruning keeps a newest-suffix window, so the budget can cut
    /// right after an old assistant `tool_calls`, leaving a free-standing Tool
    /// message at the front of the kept window. That is malformed for
    /// OpenAI/Anthropic (400); the pruner must drop leading Tool messages.
    #[test]
    fn test_prune_never_opens_on_orphan_tool() {
        let llm = MockLlm::new(vec![Ok("summary".to_string())]);
        // CharRatioCounter(4): 40 chars == 10 tokens exactly (4 chars/token).
        let memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 40)
                .with_counter(std::sync::Arc::new(CharRatioCounter::new(4)));

        // #1 large assistant message (would be cut), then Tool → human → AI.
        // Budget 40 tokens fits only #2+#3+#4 (10+10+10); #1 (250 t) is dropped,
        // leaving the Tool message as the leading kept message — an orphan.
        let messages = vec![
            Message::ai("z".repeat(1000)), // ~250 tokens, pruned
            Message {
                content: "r".repeat(40),
                message_type: MessageType::Tool {
                    tool_call_id: "c1".into(),
                },
                ..Message::human("")
            },
            Message::human("m".repeat(40)),
            Message::ai("f".repeat(40)),
        ];

        let pruned = memory.prune_messages(&messages);

        // The window must not open on the orphaned Tool message.
        assert!(
            !matches!(
                pruned.first().map(|m| &m.message_type),
                Some(MessageType::Tool { .. })
            ),
            "pruned window started on an orphaned Tool message: {:?}",
            pruned.first().map(|m| &m.message_type)
        );
        // The newest user+assistant pair is still preserved.
        assert!(!pruned.is_empty());
        assert!(matches!(pruned[0].message_type, MessageType::Human));
        assert!(matches!(pruned[1].message_type, MessageType::AI));
    }

    #[tokio::test]
    async fn test_buffer_initial_empty() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        let buffer = memory.buffer().await;
        assert!(buffer.is_empty());
    }

    #[tokio::test]
    async fn test_load_memory_variables_empty() {
        let llm = OpenAIChat::new(create_test_config());
        let memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();

        assert!(history.is_empty());
    }

    #[tokio::test]
    async fn test_clear() {
        let llm = OpenAIChat::new(create_test_config());
        let mut memory: ConversationSummaryBufferMemory<OpenAIChat> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        memory.chat_memory.add_user_message("test");
        memory.chat_memory.add_ai_message("reply");

        memory.buffer = "Test summary".to_string();

        memory.clear().await.unwrap();

        assert!(memory.buffer().await.is_empty());
        assert_eq!(memory.chat_memory().len(), 0);
    }

    /// P2-4: 剪枝触发摘要、但摘要 LLM 失败时——保留旧摘要、不清空 chat_memory、
    /// 记录错误且不冒泡;下轮成功总结后摘要生效、错误清空。
    #[tokio::test]
    async fn test_prune_summary_failure_keeps_messages_and_retries() {
        // MockLlm 按 LIFO 消费:第一次剪枝总结失败,第二次成功。
        let llm = MockLlm::new(vec![
            Ok("summary-b".to_string()),
            Err("summarizer down".to_string()),
        ]);
        // CharRatioCounter 保证 token 估算可复现(不依赖 tiktoken 在线)。
        let mut memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 5)
                .with_counter(std::sync::Arc::new(CharRatioCounter::new(4)));

        let long_input =
            "这是一段足够长的中文消息,用来确保本轮消息总 token 数超过预算并触发剪枝总结逻辑";
        let inputs = HashMap::from([("input".to_string(), long_input.to_string())]);
        let outputs = HashMap::from([("output".to_string(), long_input.to_string())]);

        // 第一轮:总 token 超限 -> 触发剪枝总结 -> LLM 失败
        memory.save_context(&inputs, &outputs).await.unwrap();
        assert!(memory.buffer().await.is_empty(), "失败时不应覆盖旧摘要");
        assert!(memory
            .last_summary_error()
            .unwrap()
            .contains("summarizer down"));
        // 失败时不清空原始消息,下轮 prune 才能重试总结
        assert_eq!(memory.chat_memory().len(), 2);

        // 第二轮:再次触发剪枝总结 -> 成功,摘要生效、错误清空
        memory.save_context(&inputs, &outputs).await.unwrap();
        assert_eq!(memory.buffer().await, "summary-b");
        assert!(memory.last_summary_error().is_none());
    }

    /// FA-79: a transient summarization failure keeps the old messages for a retry.
    /// Loading must not prune them away behind the stale summary — the model would lose
    /// every turn below the token window until a retry succeeded.
    #[tokio::test]
    async fn failed_summary_keeps_unsummarized_turns_visible_on_load() {
        let llm = MockLlm::new(vec![Err("summarizer down".to_string()); 10]);
        let mut memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 10)
                .with_counter(std::sync::Arc::new(CharRatioCounter::new(4)))
                // Stay below the force-prune threshold so the retained backlog
                // (the state under test) is not deliberately discarded.
                .with_max_consecutive_summary_failures(10);

        // Six messages of ~7 tokens each: the 10-token window would keep only the
        // newest message, hiding the earlier turns that the failed summary never
        // captured.
        for (i, marker) in ["turn-one", "turn-two", "turn-three"].iter().enumerate() {
            let content = format!("{marker}-padding-content-pad");
            let inputs = HashMap::from([("input".to_string(), content.clone())]);
            let outputs = HashMap::from([("output".to_string(), format!("{content}-{i}"))]);
            memory.save_context(&inputs, &outputs).await.unwrap();
        }

        assert!(memory.last_summary_error().is_some());
        // The raw messages are still retained for the next retry.
        assert_eq!(memory.chat_memory().len(), 6);

        let vars = memory.load_memory_variables(&HashMap::new()).await.unwrap();
        let history = vars.get("history").unwrap().as_str().unwrap();
        assert!(
            history.contains("turn-one") && history.contains("turn-two"),
            "unsummarized turns must remain visible while the summary retry is pending: {history:?}"
        );
    }

    /// FA-82: pruning after a successful summary must not drop a retained assistant
    /// tool call and its result when the summary only covers the removed prefix.
    #[test]
    fn retain_to_window_keeps_complete_tool_pairs() {
        let llm = MockLlm::new(vec![]);
        let mut memory: ConversationSummaryBufferMemory<MockLlm> =
            ConversationSummaryBufferMemory::new(llm, 1000);

        let call = Message::ai_with_tool_calls(
            "",
            vec![lc_shared::ToolCall::builder("c1")
                .name("search")
                .arguments("{}")
                .build()],
        );
        let observation = Message::tool("c1", "tool observation");
        let window = vec![
            call,
            observation,
            Message::human("follow-up question"),
            Message::ai("follow-up answer"),
        ];

        memory.retain_to_window(&window);

        let rebuilt = memory.chat_memory().messages();
        assert_eq!(
            rebuilt.len(),
            4,
            "the complete retained tool pair must survive the summary rebuild"
        );
        assert!(
            rebuilt
                .iter()
                .any(|m| matches!(m.message_type, MessageType::AI) && m.tool_calls.is_some()),
            "the assistant tool call was dropped"
        );
        assert!(
            rebuilt
                .iter()
                .any(|m| matches!(m.message_type, MessageType::Tool { .. })
                    && m.content == "tool observation"),
            "the tool result was dropped"
        );
    }
}
