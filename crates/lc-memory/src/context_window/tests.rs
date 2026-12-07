// lc-memory/src/context_window/tests.rs
//! Tests for context_window module.

use super::*;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;
use lc_core::language_models::{BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk};
use lc_core::runnables::{Runnable, RunnableConfig};
use lc_core::token_counter::TokenCounter;
use lc_providers::{OpenAIChat, OpenAIConfig};
use lc_schema::{Message, MessageType};
use std::pin::Pin;
use tokio::sync::Mutex;

// ---- Mock TokenCounter for deterministic tests ----

/// A simple token counter that counts 1 token per character.
/// This makes it easy to reason about token budgets in tests.
#[derive(Debug)]
struct CharTokenCounter;

impl TokenCounter for CharTokenCounter {
    fn count_tokens(&self, text: &str) -> u32 {
        text.len() as u32
    }

    fn count_messages(&self, messages: &[Message]) -> u32 {
        let mut total = 0u32;
        for msg in messages {
            total += 4; // per-message overhead
            total += self.count_tokens(&msg.content);
        }
        total += 2; // conversation boundary
        total
    }
}

fn char_counter() -> Arc<dyn TokenCounter> {
    Arc::new(CharTokenCounter)
}

// ---- Mock LLM for Summarize strategy tests ----

#[derive(Debug)]
struct MockLLM {
    responses: Arc<Mutex<Vec<String>>>,
}

impl MockLLM {
    fn new(responses: Vec<String>) -> Self {
        Self {
            responses: Arc::new(Mutex::new(responses)),
        }
    }
}

impl BaseLanguageModel<Vec<Message>, LLMResult> for MockLLM {
    fn model_name(&self) -> &str {
        "mock-llm"
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }

    fn with_temperature(self, _temp: f32) -> Self
    where
        Self: Sized,
    {
        self
    }

    fn with_max_tokens(self, _max: usize) -> Self
    where
        Self: Sized,
    {
        self
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for MockLLM {
    type Error = std::convert::Infallible;

    async fn invoke(
        &self,
        _input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let mut responses = self.responses.lock().await;
        let content = responses.pop().unwrap_or_else(|| "Summary".to_string());
        Ok(LLMResult {
            content,
            model: "mock-llm".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseChatModel for MockLLM {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.invoke(messages, config).await
    }

    async fn stream_chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        unimplemented!("stream_chat not needed for tests")
    }
}

/// FA-80 helper: records every conversation it is asked to summarize and always
/// answers with the same fixed-size summary.
#[derive(Debug)]
struct RecordingLLM {
    prompts: Arc<Mutex<Vec<String>>>,
    answer: String,
}

impl RecordingLLM {
    fn new(answer: String) -> (Self, Arc<Mutex<Vec<String>>>) {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                prompts: prompts.clone(),
                answer,
            },
            prompts,
        )
    }
}

impl BaseLanguageModel<Vec<Message>, LLMResult> for RecordingLLM {
    fn model_name(&self) -> &str {
        "recording-llm"
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }

    fn with_temperature(self, _temp: f32) -> Self
    where
        Self: Sized,
    {
        self
    }

    fn with_max_tokens(self, _max: usize) -> Self
    where
        Self: Sized,
    {
        self
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for RecordingLLM {
    type Error = std::convert::Infallible;

    async fn invoke(
        &self,
        input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let conversation = input
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
        self.prompts.lock().await.push(conversation);
        Ok(LLMResult {
            content: self.answer.clone(),
            model: "recording-llm".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseChatModel for RecordingLLM {
    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.invoke(messages, config).await
    }

    async fn stream_chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        unimplemented!("stream_chat not needed for tests")
    }
}

// ---- Helper to build messages ----

fn make_messages(contents: &[(&str, &str)]) -> Vec<Message> {
    contents
        .iter()
        .map(|(role, content)| match *role {
            "system" => Message::system(*content),
            "human" => Message::human(*content),
            "ai" => Message::ai(*content),
            _ => Message::human(*content),
        })
        .collect()
}

// ---- Tests ----

#[test]
fn test_new_creates_truncate_strategy() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(4096).unwrap();
    assert_eq!(cw.max_tokens(), 4096);
}

#[test]
fn test_with_max_tokens() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::with_max_tokens(8192).unwrap();
    assert_eq!(cw.max_tokens(), 8192);
}

#[tokio::test]
async fn test_fit_under_limit_returns_as_is() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(1000)
        .unwrap()
        .with_counter(char_counter());

    let messages = make_messages(&[("human", "Hello"), ("ai", "Hi there")]);

    let result = cw.fit(messages).await.unwrap();
    assert_eq!(result.len(), 2);
}

#[tokio::test]
async fn test_fit_empty_messages() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(100)
        .unwrap()
        .with_counter(char_counter());

    let result = cw.fit(vec![]).await.unwrap();
    assert!(result.is_empty());
}

#[tokio::test]
async fn test_truncate_preserves_system_messages() {
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(30).unwrap().with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "You are"),
        ("human", "Q1?"),
        ("ai", "A1!"),
        ("human", "Q2?"),
        ("ai", "A2!"),
    ]);

    let result = cw.fit(messages).await.unwrap();

    // System message must be preserved.
    assert!(result
        .iter()
        .any(|m| matches!(m.message_type, MessageType::System)));
    // Most recent messages should be kept.
    assert!(result.iter().any(|m| m.content == "A2!"));
}

#[tokio::test]
async fn test_truncate_drops_oldest_first() {
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(25).unwrap().with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "Sys"),
        ("human", "Old question here"),
        ("ai", "Old answer here"),
        ("human", "New"),
        ("ai", "Ans"),
    ]);

    let result = cw.fit(messages).await.unwrap();

    // System message preserved.
    assert!(result.iter().any(|m| m.content == "Sys"));
    // Newest messages kept.
    assert!(result.iter().any(|m| m.content == "Ans"));
    // Old messages dropped.
    assert!(!result.iter().any(|m| m.content == "Old question here"));
}

#[tokio::test]
async fn test_truncate_only_system_messages() {
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(20).unwrap().with_counter(char_counter());

    let messages = make_messages(&[("system", "Hello")]);

    let result = cw.fit(messages).await.unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].content, "Hello");
}

#[tokio::test]
async fn test_truncate_system_only_over_budget() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(5).unwrap().with_counter(char_counter());

    let messages = make_messages(&[("system", "Very long system prompt that exceeds budget")]);

    let result = cw.fit(messages).await.unwrap();
    // System messages are always preserved even if over budget.
    assert_eq!(result.len(), 1);
}

/// The shared `+2` conversation-boundary marker must be charged exactly once to the kept
/// suffix budget (0.26.0 §1.8). The old `truncate` started its running total at 0, so every
/// window was undercounted by the boundary and could keep a suffix whose real
/// `count_messages` cost is over `max_tokens` by 2.
///
/// Regression: each message costs `4 + 4-char content = 8`; two messages are
/// `8 + 8 + 2 boundary = 18` real. With `max_tokens = 17` only one fits (8 + 2 boundary = 10
/// <= 17; adding a second = 18 > 17). The pre-fix loop kept both (16 <= 17), landing the
/// window 2 tokens over budget.
#[tokio::test]
async fn test_truncate_counts_shared_boundary_once() {
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(17).unwrap().with_counter(char_counter());
    let messages = make_messages(&[("human", "aaaa"), ("human", "bbbb")]);
    let result = cw.fit(messages).await.unwrap();

    // Only one message can fit when the boundary token is counted.
    assert_eq!(
        result.len(),
        1,
        "the shared +2 boundary must count toward the budget, got {} messages",
        result.len()
    );
    // The surviving window is genuinely within budget, not 2 tokens over.
    let total = char_counter().count_messages(&result) as usize;
    assert!(
        total <= cw.max_tokens(),
        "result must fit the real budget: {total} > {}",
        cw.max_tokens()
    );
}

#[tokio::test]
async fn test_summarize_replaces_old_messages() {
    // FA-80: the summary may be regenerated when its measured size moves the
    // window boundary, so the mock answers consistently on every call.
    let mock_llm = MockLLM::new(vec!["S.".to_string(); 4]);

    let cw = ContextWindow::with_strategy(50, Strategy::summarize(mock_llm))
        .unwrap()
        .with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "S"),
        ("human", "Q1"),
        ("ai", "A1"),
        ("human", "Q2"),
        ("ai", "A2"),
        ("human", "Q3"),
        ("ai", "A3"),
        ("human", "Q4"),
        ("ai", "A4"),
    ]);

    let result = cw.fit(messages).await.unwrap();

    // System message preserved.
    assert!(result.iter().any(|m| m.content == "S"));

    // Should contain a summary message.
    let summary_msgs: Vec<&Message> = result
        .iter()
        .filter(|m| m.content.starts_with("[Conversation Summary]"))
        .collect();
    assert_eq!(summary_msgs.len(), 1);
    assert!(summary_msgs[0].content.contains("S"));
}

#[tokio::test]
async fn test_summarize_preserves_recent_messages() {
    // FA-80: repeated answers keep the regenerated summary the same size.
    let mock_llm = MockLLM::new(vec!["S.".to_string(); 4]);

    let cw = ContextWindow::with_strategy(50, Strategy::summarize(mock_llm))
        .unwrap()
        .with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "S"),
        ("human", "Q1"),
        ("ai", "A1"),
        ("human", "Q2"),
        ("ai", "A2"),
        ("human", "Q3"),
        ("ai", "A3"),
        ("human", "Q4"),
        ("ai", "A4"),
    ]);

    let result = cw.fit(messages).await.unwrap();

    // Recent messages should be preserved.
    assert!(result.iter().any(|m| m.content == "Q4"));
    assert!(result.iter().any(|m| m.content == "A4"));
}

#[tokio::test]
async fn test_summarize_with_custom_prompt() {
    // FA-80: repeated answers keep the regenerated summary the same size.
    let mock_llm = MockLLM::new(vec!["O.".to_string(); 4]);

    let cw = ContextWindow::with_strategy(
        50,
        Strategy::summarize_with_prompt(mock_llm, "Please compress: {conversation}\nCompressed:"),
    )
    .unwrap()
    .with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "S"),
        ("human", "Q1"),
        ("ai", "A1"),
        ("human", "Q2"),
        ("ai", "A2"),
        ("human", "Q3"),
        ("ai", "A3"),
        ("human", "Q4"),
        ("ai", "A4"),
    ]);

    let result = cw.fit(messages).await.unwrap();
    let summary_msgs: Vec<&Message> = result
        .iter()
        .filter(|m| m.content.starts_with("[Conversation Summary]"))
        .collect();
    assert_eq!(summary_msgs.len(), 1);
    assert!(summary_msgs[0].content.contains("O"));
}

#[tokio::test]
async fn test_summarize_no_non_system_messages() {
    let mock_llm = MockLLM::new(vec!["Should not be called".to_string()]);

    let cw: ContextWindow<MockLLM> =
        ContextWindow::with_strategy(50, Strategy::summarize(mock_llm))
            .unwrap()
            .with_counter(char_counter());

    let messages = make_messages(&[("system", "S")]);

    let result = cw.fit(messages).await.unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].content, "S");
}

#[tokio::test]
async fn test_strategy_truncate_enum() {
    let cw = ContextWindow::with_strategy(100, Strategy::<OpenAIChat>::Truncate)
        .unwrap()
        .with_counter(char_counter());

    let messages = make_messages(&[("human", "Hello"), ("ai", "World")]);

    let result = cw.fit(messages).await.unwrap();
    assert_eq!(result.len(), 2);
}

#[test]
fn test_strategy_summarize_new() {
    let config = OpenAIConfig::default();
    let llm = OpenAIChat::new(config);
    let strategy: Strategy<OpenAIChat> = Strategy::summarize(llm);

    if let Strategy::Summarize { summary_prompt, .. } = &strategy {
        assert!(summary_prompt.contains("{conversation}"));
    } else {
        panic!("Expected Summarize variant");
    }
}

#[test]
fn test_strategy_summarize_with_custom_prompt() {
    let config = OpenAIConfig::default();
    let llm = OpenAIChat::new(config);
    let custom = "Custom: {conversation} ->";
    let strategy: Strategy<OpenAIChat> = Strategy::summarize_with_prompt(llm, custom);

    if let Strategy::Summarize { summary_prompt, .. } = &strategy {
        assert_eq!(summary_prompt, custom);
    } else {
        panic!("Expected Summarize variant");
    }
}

#[tokio::test]
async fn test_fit_with_real_tiktoken_counter() {
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(4096).unwrap();

    let messages = make_messages(&[
        ("system", "You are a helpful assistant."),
        ("human", "Hello!"),
        ("ai", "Hi there! How can I help you?"),
    ]);

    // These short messages should easily fit within 4096 tokens.
    let result = cw.fit(messages).await.unwrap();
    assert_eq!(result.len(), 3);
}

#[tokio::test]
async fn test_truncate_preserves_order() {
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(40).unwrap().with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "Sys"),
        ("human", "Old"),
        ("ai", "OldA"),
        ("human", "New"),
        ("ai", "NewA"),
    ]);

    let result = cw.fit(messages).await.unwrap();

    // Verify order: system first, then conversation in order.
    let types: Vec<String> = result.iter().map(|m| m.type_str()).collect();
    // System should be first.
    assert_eq!(types[0], "system");
}

#[tokio::test]
async fn test_truncate_system_does_not_consume_budget() {
    // M7: system messages do not consume budget. If they did (base = count(system)),
    // a budget of 10 could not even fit the system message itself (4+15+2=21) and the
    // history would be emptied; without counting it, the newest conversation message
    // (cost 5) should survive.
    let cw: ContextWindow<OpenAIChat> =
        ContextWindow::new(10).unwrap().with_counter(char_counter());

    let messages = make_messages(&[("system", "LongSystemPrompt"), ("human", "Q")]);

    let result = cw.fit(messages).await.unwrap();
    assert!(
        result.iter().any(|m| m.content == "Q"),
        "M7: system 不占预算,最新一条对话应保留"
    );
}

#[tokio::test]
async fn test_truncate_keeps_newest_when_budget_tiny() {
    // H7: when the budget is too small for a single conversation message, keep at least the
    // newest one — history is never silently emptied.
    let cw: ContextWindow<OpenAIChat> = ContextWindow::new(2).unwrap().with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "S"),
        ("human", "q1"),
        ("ai", "a1"),
        ("human", "q2"),
    ]);

    let result = cw.fit(messages).await.unwrap();
    assert!(!result.is_empty());
    assert!(
        result.iter().any(|m| m.content == "q2"),
        "H7: 预算再小也应保留最新一条对话"
    );
}

#[tokio::test]
async fn test_summarize_tiny_budget_keeps_recent() {
    // H7: when Summarize can fit no partition, it degrades to truncation — truncation guarantees
    // the newest message survives, unlike `truncate(system_messages)` which silently cleared
    // all history.
    let mock_llm = MockLLM::new(vec!["summary".to_string()]);
    let cw: ContextWindow<MockLLM> = ContextWindow::with_strategy(2, Strategy::summarize(mock_llm))
        .unwrap()
        .with_counter(char_counter());

    let messages = make_messages(&[("system", "S"), ("human", "q1"), ("ai", "a1")]);

    let result = cw.fit(messages).await.unwrap();
    assert!(
        result.iter().any(|m| m.content == "a1"),
        "H7: Summarize 兜底截断应保留最新对话,而非只留 system"
    );
}

#[tokio::test]
async fn test_summarize_fallback_to_truncate() {
    // When the summary + recent messages still exceed the budget,
    // the method falls back to truncation.
    let mock_llm = MockLLM::new(vec![
        "A very long summary that will not fit in the small budget.".to_string(),
    ]);

    // Very small budget that even the summary won't fit.
    let cw: ContextWindow<MockLLM> =
        ContextWindow::with_strategy(20, Strategy::summarize(mock_llm))
            .unwrap()
            .with_counter(char_counter());

    let messages = make_messages(&[
        ("system", "S"),
        ("human", "Q1"),
        ("ai", "A1"),
        ("human", "Q2"),
        ("ai", "A2"),
    ]);

    let result = cw.fit(messages).await.unwrap();
    // Should still return some messages (truncation fallback).
    assert!(!result.is_empty());
}

// ---- T2: real token-counted summary budget ----

/// The summary reservation is derived from `max_tokens` (not a fixed probe
/// string), is overridable, and never takes more than half the budget.
#[test]
fn test_summary_reserve_is_dynamic_and_capped() {
    let base = || -> ContextWindow<OpenAIChat> { ContextWindow::new(1000).unwrap() };

    assert_eq!(
        base().summary_reserve(),
        (1000.0 * DEFAULT_SUMMARY_RESERVE_RATIO) as usize,
        "default reservation must scale with max_tokens"
    );

    // Ratio is clamped to [0, 0.5] so the live window always keeps room.
    assert_eq!(
        base().with_summary_reserve_ratio(0.1).summary_reserve(),
        100
    );
    assert_eq!(
        base().with_summary_reserve_ratio(0.9).summary_reserve(),
        500
    );

    // Explicit override wins, and is capped at half the budget too.
    assert_eq!(base().with_summary_reserve_tokens(40).summary_reserve(), 40);
    assert_eq!(
        base().with_summary_reserve_tokens(700).summary_reserve(),
        500
    );
}

/// A conversation that overflows `max_tokens` on its own, so `fit` actually
/// reaches the summarize path: system `"S"` + ten 2-char turns = 67 tokens.
fn overflow_conversation() -> Vec<Message> {
    make_messages(&[
        ("system", "S"),
        ("human", "Q1"),
        ("ai", "A1"),
        ("human", "Q2"),
        ("ai", "A2"),
        ("human", "Q3"),
        ("ai", "A3"),
        ("human", "Q4"),
        ("ai", "A4"),
        ("human", "Q5"),
        ("ai", "A5"),
    ])
}

/// Number of non-System messages (the live window, excluding the summary).
fn tail_len(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|m| !matches!(m.message_type, MessageType::System))
        .count()
}

/// T2 regression: the summary's own tokens must be charged to the budget.
///
/// The old implementation reserved the cost of the literal `"summary placeholder"`
/// and, on overflow, called `truncate(final_messages)` — where the summary is a
/// `System` message and System messages are free — so the returned list could
/// exceed `max_tokens` by the entire length of the summary. Here the summary
/// costs 30 real tokens, which pushed the old path to 71 tokens against a
/// 60-token budget; the measured-cost rebuild lands at 59.
#[tokio::test]
async fn test_summarize_charges_real_summary_tokens() {
    // "[Conversation Summary] " is 22 chars; a 4-char answer makes the summary
    // message cost 4 + 26 = 30 tokens.
    // FA-80: repeated answers keep the regenerated summary the same size.
    let mock_llm = MockLLM::new(vec!["long".to_string(); 4]);

    let cw: ContextWindow<MockLLM> =
        ContextWindow::with_strategy(60, Strategy::summarize(mock_llm))
            .unwrap()
            .with_counter(char_counter());

    let result = cw.fit(overflow_conversation()).await.unwrap();
    let total = char_counter().count_messages(&result) as usize;

    assert!(
        total <= cw.max_tokens(),
        "the summary's real tokens must be charged: {total} > {}",
        cw.max_tokens()
    );
    assert_eq!(
        result
            .iter()
            .filter(|m| m.content.starts_with("[Conversation Summary]"))
            .count(),
        1,
        "the summary must survive the measured-cost rebuild"
    );
    assert!(result.iter().any(|m| m.content == "S"), "system preserved");
}

/// T2: the window is sized by the summary's *measured* token count, not by the
/// reservation. Same conversation, same budget — only the length of the LLM's
/// answer differs, and the longer summary must cost recent history.
#[tokio::test]
async fn test_summarize_measured_cost_decides_window() {
    // FA-80: repeated answers keep each regenerated summary the same size, so the
    // comparison isolates the summary length rather than mock exhaustion.
    let short_summary = ContextWindow::with_strategy(
        60,
        Strategy::summarize(MockLLM::new(vec!["x".to_string(); 4])),
    )
    .unwrap()
    .with_counter(char_counter());
    let long_summary = ContextWindow::with_strategy(
        60,
        Strategy::summarize(MockLLM::new(vec!["longer summary here".to_string(); 4])),
    )
    .unwrap()
    .with_counter(char_counter());

    let short_result = short_summary.fit(overflow_conversation()).await.unwrap();
    let long_result = long_summary.fit(overflow_conversation()).await.unwrap();

    assert!(
        tail_len(&short_result) > tail_len(&long_result),
        "a longer summary must shrink the live window: {} vs {}",
        tail_len(&short_result),
        tail_len(&long_result)
    );
    for result in [&short_result, &long_result] {
        let total = char_counter().count_messages(result) as usize;
        assert!(
            total <= 60,
            "both runs must respect the budget, got {total}"
        );
    }
}

/// FA-80: when the measured summary pushes the recent-window boundary later than the
/// initial split, the messages between the old and new boundaries must be folded into
/// the summary instead of being silently dropped.
///
/// With the character counter (1 token/char), `max_tokens = 100` and a 25-token
/// reservation, the initial split keeps 14 messages from index 6. A 60-char summary
/// measures 87 tokens, moving the boundary to index 14 — eight messages that the first
/// summary never saw. The fix regenerates the summary over the extended prefix.
#[tokio::test]
async fn summarize_folds_messages_between_initial_and_final_boundary() {
    let (llm, prompts) = RecordingLLM::new("x".repeat(60));
    let cw: ContextWindow<RecordingLLM> =
        ContextWindow::with_strategy(100, Strategy::summarize(llm))
            .unwrap()
            .with_counter(char_counter());

    // 14 four-char messages: 2 boundary + 5 system + 112 messages = 119 > 100.
    let mut messages = vec![Message::system("S")];
    for i in 0..14 {
        let content = format!("m{i:03}");
        if i % 2 == 0 {
            messages.push(Message::human(content));
        } else {
            messages.push(Message::ai(content));
        }
    }

    let result = cw.fit(messages).await.unwrap();

    let recorded = prompts.lock().await.clone();
    assert!(
        recorded.len() >= 2,
        "the summary must be regenerated for the extended prefix, got {} call(s)",
        recorded.len()
    );
    let final_prompt = recorded.last().unwrap();
    assert!(
        final_prompt.contains("m000"),
        "prefix start must be summarized"
    );
    assert!(
        final_prompt.contains("m007"),
        "messages between the initial and final boundaries must be folded into the summary"
    );
    assert!(
        final_prompt.contains("m013"),
        "the prefix up to the final boundary must be summarized"
    );

    let total = char_counter().count_messages(&result) as usize;
    assert!(
        total <= cw.max_tokens(),
        "summarized result must respect the budget: {total} > {}",
        cw.max_tokens()
    );
}
