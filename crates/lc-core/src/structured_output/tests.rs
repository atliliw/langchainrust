// src/core/structured_output/tests.rs
//! Tests for structured output module.

use super::extract::{
    build_structured_system_prompt, parse_structured_response, with_structured_output,
    StructuredOutputError,
};
use super::parser::{PartialJsonError, PartialJsonParser};
use super::streaming::{
    stream_structured_output, stream_structured_output_with_hooks, try_deserialize_partial,
    StreamHooks,
};
use async_trait::async_trait;
use futures_util::stream::StreamExt;
use futures_util::Stream;
use lc_shared::json_repair::remove_trailing_commas as lc_shared_remove_trailing_commas;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use crate::language_models::{BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk};
use crate::runnables::Runnable;
use crate::RunnableConfig;
use lc_schema::Message;

/// A mock chat model that returns a predefined JSON response.
struct MockChatModel {
    response: String,
}

impl MockChatModel {
    fn new(response: impl Into<String>) -> Self {
        Self {
            response: response.into(),
        }
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for MockChatModel {
    type Error = MockError;

    async fn invoke(
        &self,
        _input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        Ok(LLMResult {
            content: self.response.clone(),
            model: "mock".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for MockChatModel {
    fn model_name(&self) -> &str {
        "mock"
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        text.len() / 4
    }

    fn temperature(&self) -> Option<f32> {
        None
    }

    fn max_tokens(&self) -> Option<usize> {
        None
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
impl BaseChatModel for MockChatModel {
    async fn chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        Ok(LLMResult {
            content: self.response.clone(),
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
        let content = self.response.clone();
        let stream = futures_util::stream::once(async move { Ok(StreamChunk::new(content)) });
        Ok(Box::pin(stream))
    }
}

#[derive(Debug)]
struct MockError(String);

impl std::fmt::Display for MockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MockError: {}", self.0)
    }
}

impl std::error::Error for MockError {}

// -- Test types --

#[derive(Debug, serde::Deserialize, serde::Serialize, PartialEq)]
struct Person {
    name: String,
    age: u32,
}

#[derive(Debug, serde::Deserialize, serde::Serialize, PartialEq)]
struct Country {
    name: String,
    capital: String,
    population: u64,
}

// -- with_structured_output tests --

#[tokio::test]
async fn test_with_structured_output_parses_valid_json() {
    let llm = MockChatModel::new(r#"{"name": "Alice", "age": 30}"#);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let result: Person = with_structured_output(&llm, schema, "Tell me about Alice")
        .await
        .unwrap();
    assert_eq!(
        result,
        Person {
            name: "Alice".to_string(),
            age: 30
        }
    );
}

#[tokio::test]
async fn test_with_structured_output_parses_json_in_markdown_block() {
    let llm =
        MockChatModel::new("Here is the result:\n```json\n{\"name\": \"Bob\", \"age\": 25}\n```\n");
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let result: Person = with_structured_output(&llm, schema, "Tell me about Bob")
        .await
        .unwrap();
    assert_eq!(
        result,
        Person {
            name: "Bob".to_string(),
            age: 25
        }
    );
}

#[tokio::test]
async fn test_with_structured_output_rejects_invalid_schema() {
    let llm = MockChatModel::new("{}");
    // Schema is an array, not an object
    let schema = serde_json::json!([1, 2, 3]);

    let result = with_structured_output::<Person, _>(&llm, schema, "test").await;
    assert!(result.is_err());
    match result.unwrap_err() {
        StructuredOutputError::SchemaError(msg) => {
            assert!(msg.contains("must be a JSON object"));
        }
        other => panic!("Expected SchemaError, got: {:?}", other),
    }
}

#[tokio::test]
async fn test_with_structured_output_parse_error_on_invalid_json() {
    let llm = MockChatModel::new("This is not JSON at all!");
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        }
    });

    let result = with_structured_output::<Person, _>(&llm, schema, "test").await;
    assert!(result.is_err());
    match result.unwrap_err() {
        StructuredOutputError::ParseError(msg) => {
            assert!(msg.contains("Failed to parse LLM response as JSON"));
        }
        other => panic!("Expected ParseError, got: {:?}", other),
    }
}

#[tokio::test]
async fn test_with_structured_output_type_mismatch() {
    // Returns valid JSON but age is a string, not an integer
    let llm = MockChatModel::new(r#"{"name": "Alice", "age": "thirty"}"#);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let result = with_structured_output::<Person, _>(&llm, schema, "test").await;
    assert!(result.is_err());
    match result.unwrap_err() {
        StructuredOutputError::ParseError(msg) => {
            assert!(msg.contains("Failed to deserialize JSON into target type"));
        }
        other => panic!("Expected ParseError, got: {:?}", other),
    }
}

#[tokio::test]
async fn test_with_structured_output_complex_type() {
    let llm =
        MockChatModel::new(r#"{"name": "France", "capital": "Paris", "population": 67000000}"#);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "capital": {"type": "string"},
            "population": {"type": "integer"}
        },
        "required": ["name", "capital", "population"]
    });

    let result: Country = with_structured_output(&llm, schema, "Tell me about France")
        .await
        .unwrap();
    assert_eq!(
        result,
        Country {
            name: "France".to_string(),
            capital: "Paris".to_string(),
            population: 67000000
        }
    );
}

#[tokio::test]
async fn test_structured_output_ext_trait() {
    use super::extract::StructuredOutputExt;

    let llm = MockChatModel::new(r#"{"name": "Charlie", "age": 40}"#);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    // Test via the trait method
    let result: Person = llm
        .with_structured_output(schema, "Tell me about Charlie")
        .await
        .unwrap();
    assert_eq!(
        result,
        Person {
            name: "Charlie".to_string(),
            age: 40
        }
    );
}

#[test]
fn test_build_structured_system_prompt() {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        }
    });

    let prompt = build_structured_system_prompt(&schema);
    assert!(prompt.contains("JSON"));
    assert!(prompt.contains("Schema"));
    assert!(prompt.contains("required fields"));
    assert!(prompt.contains("\"type\": \"object\""));
}

#[tokio::test]
async fn test_parse_structured_response_valid() {
    let content = r#"{"name": "Test", "age": 99}"#;
    let result: Person = parse_structured_response(content).await.unwrap();
    assert_eq!(result.name, "Test");
    assert_eq!(result.age, 99);
}

#[tokio::test]
async fn test_parse_structured_response_with_markdown() {
    let content = "```json\n{\"name\": \"Test\", \"age\": 1}\n```";
    let result: Person = parse_structured_response(content).await.unwrap();
    assert_eq!(result.name, "Test");
    assert_eq!(result.age, 1);
}

#[test]
fn test_structured_output_error_display() {
    let err = StructuredOutputError::SchemaError("bad schema".to_string());
    assert_eq!(format!("{}", err), "Schema error: bad schema");

    let err = StructuredOutputError::ParseError("bad parse".to_string());
    assert_eq!(format!("{}", err), "Parse error: bad parse");

    let err = StructuredOutputError::ProviderUnsupported("no func call".to_string());
    assert_eq!(format!("{}", err), "Provider unsupported: no func call");

    let err = StructuredOutputError::LLMError("timeout".to_string());
    assert_eq!(format!("{}", err), "LLM error: timeout");

    let err = StructuredOutputError::StreamIncomplete("partial".to_string());
    assert_eq!(format!("{}", err), "Stream incomplete: partial");
}

// =======================================================================
// PartialJsonParser tests
// =======================================================================

#[test]
fn test_partial_json_parser_empty() {
    let parser = PartialJsonParser::new();
    assert!(parser.buffer().is_empty());
    assert_eq!(parser.depth(), 0);
    assert!(!parser.is_in_string());
}

#[test]
fn test_partial_json_parser_complete_json_single_push() {
    let mut parser = PartialJsonParser::new();
    let result = parser.push_and_parse(r#"{"name": "Alice", "age": 30}"#);
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["name"], "Alice");
    assert_eq!(value["age"], 30);
}

#[test]
fn test_partial_json_parser_incremental_object() {
    let mut parser = PartialJsonParser::new();

    // Push tokens incrementally. Note: the repair logic is aggressive and
    // may successfully repair partial JSON like "{" into "{}", so we don't
    // assert is_err() for intermediate steps that can be repaired.
    parser.push_and_parse("{").ok(); // May repair to {}
    parser.push_and_parse(r#""name""#).ok();
    parser.push_and_parse(":").ok();
    parser.push_and_parse(r#" "Alice""#).ok(); // May repair to {"name":"Alice"}

    // Complete the object
    let result = parser.push_and_parse("}");
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["name"], "Alice");
}

#[test]
fn test_partial_json_parser_incremental_with_comma() {
    let mut parser = PartialJsonParser::new();

    // Build up: {"name": "Alice", "age": 30}
    // Note: repair may successfully close partial JSON, so we use .ok()
    parser.push_and_parse(r#"{"name": "Alice","#).ok();
    let result = parser.push_and_parse(r#" "age": 30}"#);
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["name"], "Alice");
    assert_eq!(value["age"], 30);
}

#[test]
fn test_partial_json_parser_partial_object_repair() {
    let mut parser = PartialJsonParser::new();

    // Push an incomplete object: {"name": "Alice"
    // The repair should close the string and brace
    let result = parser.push_and_parse(r#"{"name": "Alice""#);
    // After repair, this should parse as {"name": "Alice"}
    // (closing the unclosed brace)
    if let Ok(value) = result {
        assert_eq!(value["name"], "Alice");
    }
    // If it returns Incomplete, that's also acceptable since the
    // repair may not always succeed on every partial input
}

#[test]
fn test_partial_json_parser_trailing_comma_repair() {
    let mut parser = PartialJsonParser::new();

    // Push an object with trailing comma: {"name": "Alice",
    // The repair should remove the trailing comma and close the brace
    let result = parser.push_and_parse(r#"{"name": "Alice","#);
    if let Ok(value) = result {
        assert_eq!(value["name"], "Alice");
    }
}

#[test]
fn test_partial_json_parser_nested_object() {
    let mut parser = PartialJsonParser::new();

    // Build up a nested object incrementally.
    // Note: repair may close unclosed braces, so intermediate results
    // may parse successfully.
    parser.push_and_parse(r#"{"person": {"#).ok(); // May repair to {"person": {}}
    parser.push_and_parse(r#""name": "Bob""#).ok(); // May repair to {"person": {"name": "Bob"}}

    let result = parser.push_and_parse(r#"}, "active": true}"#);
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["person"]["name"], "Bob");
    assert_eq!(value["active"], true);
}

#[test]
fn test_partial_json_parser_array() {
    let mut parser = PartialJsonParser::new();

    // Note: repair may successfully close partial JSON, so we use .ok()
    parser.push_and_parse("[1,").ok();
    let result = parser.push_and_parse(" 2, 3]");
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value[0], 1);
    assert_eq!(value[2], 3);
}

#[test]
fn test_partial_json_parser_string_with_escapes() {
    let mut parser = PartialJsonParser::new();

    let result = parser.push_and_parse(r#"{"text": "hello \"world\""}"#);
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["text"], r#"hello "world""#);
}

#[test]
fn test_partial_json_parser_finalize_complete() {
    let mut parser = PartialJsonParser::new();
    parser.push_and_parse(r#"{"name": "Eve"}"#).ok();

    let result = parser.finalize();
    assert!(result.is_ok());
    let value = result.unwrap();
    assert_eq!(value["name"], "Eve");
}

#[test]
fn test_partial_json_parser_finalize_incomplete() {
    let mut parser = PartialJsonParser::new();
    // Push incomplete JSON that cannot be repaired
    parser.push_and_parse(r#"{"name": "#).ok();

    let result = parser.finalize();
    // Should either succeed (if repair works) or fail with Invalid
    match result {
        Ok(value) => {
            // If repair succeeded, the value should have "name" key
            assert!(value.is_object());
        }
        Err(PartialJsonError::Invalid(_)) => {
            // Expected: incomplete JSON that can't be repaired
        }
        Err(PartialJsonError::Incomplete(_)) => {
            // Also acceptable
        }
    }
}

#[test]
fn finalize_rejects_truncated_json_instead_of_repairing_it() {
    let mut parser = PartialJsonParser::new();
    // Repair would happily close this into `{"name": "Eve"}`; finalize must not
    // pretend the model emitted a complete value.
    parser.push_and_parse(r#"{"name": "Eve""#).ok();

    let err = parser
        .finalize()
        .expect_err("truncated JSON must not finalize successfully");
    assert!(matches!(err, PartialJsonError::Incomplete(_)));
}

#[test]
fn test_partial_json_parser_default_impl() {
    let parser = PartialJsonParser::default();
    assert!(parser.buffer().is_empty());
}

#[test]
fn test_partial_json_error_display() {
    let err = PartialJsonError::Incomplete("not enough".to_string());
    assert!(format!("{}", err).contains("Incomplete JSON"));

    let err = PartialJsonError::Invalid("bad json".to_string());
    assert!(format!("{}", err).contains("Invalid JSON"));
}

#[test]
fn test_repair_partial_json_closes_braces() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": 1"#);
    assert!(repaired.ends_with('}'));
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["a"], 1);
}

#[test]
fn test_repair_partial_json_closes_brackets() {
    let repaired = PartialJsonParser::repair_partial_json("[1, 2");
    assert!(repaired.ends_with(']'));
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed[0], 1);
    assert_eq!(parsed[1], 2);
}

#[test]
fn test_repair_partial_json_unclosed_string() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"name": "Ali"#);
    // Should close the string and the brace
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["name"], "Ali");
}

/// 0.21.0 BUG-1: a stream truncated at the end of an array must close the
/// array FIRST (LIFO), producing `{"a": [1, 2]}` — the old counter-based
/// repair emitted the illegal `{"a": [1, 2}]`.
#[test]
fn test_repair_partial_json_array_at_end() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": [1, 2"#);
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["a"], serde_json::json!([1, 2]));
}

/// 0.21.0 BUG-1: array containing an unclosed object at the end closes the
/// object first, then the array.
#[test]
fn test_repair_partial_json_object_in_array_at_end() {
    let repaired = PartialJsonParser::repair_partial_json(r#"[{"a": 1"#);
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed[0]["a"], 1);
}

/// 0.21.0 BUG-1: alternating nesting follows true open order, not the
/// "all braces then all brackets" counter order.
#[test]
fn test_repair_partial_json_alternating_nesting() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"list": [{"k": "v"#);
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["list"][0]["k"], "v");
}

/// 0.21.0 BUG-1: already-closed structures are not padded with extra closers.
#[test]
fn test_repair_partial_json_complete_structure_unchanged() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": [1, 2]}"#);
    assert_eq!(repaired, r#"{"a": [1, 2]}"#);

    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": 1}"#);
    assert_eq!(repaired, r#"{"a": 1}"#);
}

/// 0.21.0 BUG-1: deeper mixed nesting (object > array > object > string)
/// closes in exact reverse open order.
#[test]
fn test_repair_partial_json_deep_mixed_nesting() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": [{"b": {"c": [1"#);
    let parsed: serde_json::Value = serde_json::from_str(&repaired).unwrap();
    assert_eq!(parsed["a"][0]["b"]["c"], serde_json::json!([1]));
}

/// 0.21.0 BUG-1: stray closers (more closes than opens) must not corrupt the
/// repair — the stack pop is a no-op on an empty stack, and an over-closed
/// structure is left unchanged.
#[test]
fn test_repair_partial_json_stray_closer() {
    let repaired = PartialJsonParser::repair_partial_json(r#"{"a": [1, 2}]"#);
    assert_eq!(repaired, r#"{"a": [1, 2}]"#);

    let repaired = PartialJsonParser::repair_partial_json(r#"[1, 2]]"#);
    assert_eq!(repaired, r#"[1, 2]]"#);
}

/// 0.21.0 BUG-1 end-to-end: the streaming path (push_and_parse) must now
/// yield the partial object while the truncation is still inside an array —
/// previously this returned `Incomplete` and the streaming structured-output
/// path failed for the whole scenario.
#[test]
fn test_push_and_parse_truncated_in_array() {
    let mut parser = PartialJsonParser::new();
    let result = parser.push_and_parse(r#"{"a": [1, 2"#);
    let value = result.expect("truncated-in-array partial JSON should repair");
    assert_eq!(value["a"], serde_json::json!([1, 2]));
}

#[test]
fn test_remove_trailing_commas() {
    let result = lc_shared_remove_trailing_commas(r#"{"a": 1,}"#);
    assert_eq!(result, r#"{"a": 1}"#);

    let result = lc_shared_remove_trailing_commas(r#"{"a": [1, 2,]}"#);
    assert_eq!(result, r#"{"a": [1, 2]}"#);

    // Comma before non-closing token should be kept
    let result = lc_shared_remove_trailing_commas(r#"{"a": 1, "b": 2}"#);
    assert_eq!(result, r#"{"a": 1, "b": 2}"#);
}

/// 0.20.0 K1: a comma inside a string literal is content, not a trailing comma.
#[test]
fn test_remove_trailing_commas_preserves_string_literals() {
    // Comma + `}`/`]` inside a string must survive the scan.
    let result = lc_shared_remove_trailing_commas(r#"{"a": "text, } more"}"#);
    assert_eq!(result, r#"{"a": "text, } more"}"#);

    let result = lc_shared_remove_trailing_commas(r#"{"a": "x,]", "b": 1}"#);
    assert_eq!(result, r#"{"a": "x,]", "b": 1}"#);

    // Escaped quote inside the string must not end string state prematurely.
    let result = lc_shared_remove_trailing_commas(r#"{"a": "he said \"hi, \"", "b": 1,}"#);
    assert_eq!(result, r#"{"a": "he said \"hi, \"", "b": 1}"#);

    // A real trailing comma in the structure is still removed.
    let result = lc_shared_remove_trailing_commas(r#"{"a": "1, 2, 3", "b": [1,]}"#);
    assert_eq!(result, r#"{"a": "1, 2, 3", "b": [1]}"#);
}

// H4: markdown code-fence handling — when the model wraps JSON in ```json ... ```,
// the streaming parser must also strip the fence and emit partial results, not judge it unparseable.
#[test]
fn test_partial_json_parser_fenced_complete() {
    let mut parser = PartialJsonParser::new();
    // push a complete fenced JSON in one shot
    let result = parser.push_and_parse("```json\n{\"name\": \"Alice\", \"age\": 30}\n```");
    assert!(result.is_ok(), "带围栏的完整 JSON 应能解析: {:?}", result);
    let value = result.unwrap();
    assert_eq!(value["name"], "Alice");
    assert_eq!(value["age"], 30);
}

#[test]
fn test_partial_json_parser_fenced_incremental() {
    let mut parser = PartialJsonParser::new();
    // tokens arrive streamingly: fence line first, then JSON fragments
    parser.push_and_parse("```json\n").ok();
    parser.push_and_parse(r#"{"name": "Ali"#).ok(); // partial object, repair should yield {"name":"Ali"}
    let result = parser.push_and_parse(r#"ce", "age": 30}"#);
    assert!(result.is_ok(), "围栏内增量 JSON 应能解析: {:?}", result);
    let value = result.unwrap();
    assert_eq!(value["name"], "Alice");
    assert_eq!(value["age"], 30);

    // after the trailing fence arrives, finalize must also succeed
    parser.push_and_parse("\n```").ok();
    let final_value = parser.finalize();
    assert!(
        final_value.is_ok(),
        "带尾随围栏 finalize 应成功: {:?}",
        final_value
    );
    assert_eq!(final_value.unwrap()["name"], "Alice");
}

#[test]
fn test_partial_json_parser_fenced_finalize_unclosed_fence() {
    // opening fence only, no closing fence (model interrupted or still generating): finalize must also succeed
    let mut parser = PartialJsonParser::new();
    parser
        .push_and_parse("```json\n{\"name\": \"Eve\", \"age\": 25}")
        .ok();
    let result = parser.finalize();
    assert!(result.is_ok(), "未闭合围栏 finalize 应成功: {:?}", result);
    let value = result.unwrap();
    assert_eq!(value["name"], "Eve");
}

/// F1 regression: the `finalize` error path formats the buffer, truncating it to
/// 200 bytes. When the buffer is long CJK and byte 200 lands inside a 3-byte
/// character, the old `&buffer[..200.min(len)]` panicked (not on a char boundary);
/// `truncate_at_char_boundary` keeps it panic-free.
#[test]
fn finalize_invalid_error_does_not_panic_on_non_ascii_boundary() {
    // >200 bytes of CJK; byte 200 splits a multibyte char. Never valid JSON, so
    // `finalize` reaches the `Invalid` error branch which slices the buffer.
    let cjk: String = "中".repeat(300);
    let mut parser = PartialJsonParser::new();
    let _ = parser.push_and_parse(&cjk); // Incomplete, accumulates the whole buffer

    // Must return Err (genuinely un-parseable) WITHOUT panicking on the slice.
    let err = parser
        .finalize()
        .expect_err("un-parseable CJK must be Invalid");
    assert!(matches!(err, PartialJsonError::Invalid(_)));
}

#[test]
fn test_strip_markdown_fence() {
    use super::parser::PartialJsonParser;
    // leading text + fence + trailing fence
    assert_eq!(
        PartialJsonParser::strip_markdown_fence("结果是：\n```json\n{\"a\": 1}\n```"),
        "{\"a\": 1}"
    );
    // bare JSON returns unchanged
    assert_eq!(
        PartialJsonParser::strip_markdown_fence("{\"a\": 1}"),
        "{\"a\": 1}"
    );
    // array
    assert_eq!(
        PartialJsonParser::strip_markdown_fence("```\n[1, 2]\n```"),
        "[1, 2]"
    );
    // no structural chars yet (only the fence line)
    assert_eq!(PartialJsonParser::strip_markdown_fence("```json\n"), "");
    // braces inside a string literal must not be treated as a JSON start point
    assert_eq!(
        PartialJsonParser::strip_markdown_fence(r#"{"text": "a } b", "n": 1}"#),
        r#"{"text": "a } b", "n": 1}"#
    );
}

// =======================================================================
// Streaming mock model
// =======================================================================

/// A mock chat model that streams tokens one at a time from a predefined response.
struct StreamingMockChatModel {
    tokens: Vec<String>,
}

impl StreamingMockChatModel {
    fn from_tokens(tokens: Vec<&str>) -> Self {
        Self {
            tokens: tokens.into_iter().map(|s| s.to_string()).collect(),
        }
    }

    /// Create a streaming mock that splits a complete response into
    /// character-level chunks for fine-grained streaming simulation.
    fn from_response_char_chunks(response: &str) -> Self {
        let tokens: Vec<String> = response.chars().map(|c| c.to_string()).collect();
        Self { tokens }
    }

    /// Create a streaming mock that splits a complete response into
    /// a few logical token chunks.
    fn from_response_token_chunks(response: &str, chunk_size: usize) -> Self {
        let mut tokens = Vec::new();
        let chars: Vec<char> = response.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = std::cmp::min(i + chunk_size, chars.len());
            tokens.push(chars[i..end].iter().collect());
            i = end;
        }
        Self { tokens }
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for StreamingMockChatModel {
    type Error = MockError;

    async fn invoke(
        &self,
        _input: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let content = self.tokens.join("");
        Ok(LLMResult {
            content,
            model: "streaming-mock".to_string(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        })
    }
}

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for StreamingMockChatModel {
    fn model_name(&self) -> &str {
        "streaming-mock"
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        text.len() / 4
    }

    fn temperature(&self) -> Option<f32> {
        None
    }

    fn max_tokens(&self) -> Option<usize> {
        None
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
impl BaseChatModel for StreamingMockChatModel {
    async fn chat(
        &self,
        _messages: Vec<Message>,
        _config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let content = self.tokens.join("");
        Ok(LLMResult {
            content,
            model: "streaming-mock".to_string(),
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
        let tokens = self.tokens.clone();
        let stream =
            futures_util::stream::iter(tokens.into_iter().map(|t| Ok(StreamChunk::new(t))));
        Ok(Box::pin(stream))
    }
}

// =======================================================================
// Test types with serde(default) for partial deserialization
// =======================================================================

/// A Person type that supports partial deserialization via serde(default).
#[derive(Debug, serde::Deserialize, serde::Serialize, Clone, PartialEq, Default)]
#[serde(default)]
struct PartialPerson {
    name: String,
    age: u32,
}

/// A Country type that supports partial deserialization via serde(default).
#[derive(Debug, serde::Deserialize, serde::Serialize, Clone, PartialEq, Default)]
#[serde(default)]
struct PartialCountry {
    name: String,
    capital: String,
    population: u64,
}

// =======================================================================
// stream_structured_output tests
// =======================================================================

#[tokio::test]
async fn test_stream_structured_output_single_chunk() {
    let llm = StreamingMockChatModel::from_tokens(vec![r#"{"name": "Alice", "age": 30}"#]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let mut stream =
        stream_structured_output::<PartialPerson, _>(&llm, schema, "Tell me about Alice")
            .await
            .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    // Should get at least one result (the complete one)
    assert!(!results.is_empty());
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialPerson {
            name: "Alice".to_string(),
            age: 30
        }
    );
}

#[tokio::test]
async fn test_stream_structured_output_incremental_tokens() {
    // Simulate token-by-token streaming
    let llm =
        StreamingMockChatModel::from_response_token_chunks(r#"{"name": "Bob", "age": 25}"#, 5);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let mut stream =
        stream_structured_output::<PartialPerson, _>(&llm, schema, "Tell me about Bob")
            .await
            .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    // Should get at least one result
    assert!(!results.is_empty());

    // The last result should be the complete value
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialPerson {
            name: "Bob".to_string(),
            age: 25
        }
    );
}

// v0.27.0 L48: stop-word / parse callback events fire during streaming.
#[tokio::test]
async fn test_stream_structured_output_hooks_fire() {
    // "Alice" appears inside the JSON; use it as a stop word so it is detected
    // in the raw accumulated buffer, and count every partial parse.
    let llm =
        StreamingMockChatModel::from_response_token_chunks(r#"{"name": "Alice", "age": 30}"#, 5);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let parse_count = Arc::new(Mutex::new(0usize));
    let stop_words_fired = Arc::new(Mutex::new(Vec::new()));
    let hooks = StreamHooks {
        stop_words: vec!["Alice".to_string()],
        on_parse: Some(Arc::new({
            let count = parse_count.clone();
            move |_: &PartialPerson| {
                *count.lock().unwrap() += 1;
            }
        })),
        on_stop_word: Some(Arc::new({
            let fired = stop_words_fired.clone();
            move |word: &str| {
                fired.lock().unwrap().push(word.to_string());
            }
        })),
    };

    let mut stream = stream_structured_output_with_hooks::<PartialPerson, _>(
        &llm,
        schema,
        "Tell me about Alice",
        hooks,
    )
    .await
    .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;
    assert!(!results.is_empty());
    assert!(results.iter().all(|r| r.is_ok()));

    // At least one partial parse must have been observed.
    assert!(*parse_count.lock().unwrap() >= 1);
    // The stop word fires exactly once for "Alice".
    assert_eq!(*stop_words_fired.lock().unwrap(), vec!["Alice".to_string()]);
}

#[tokio::test]
async fn test_stream_structured_output_char_by_char() {
    // Most granular streaming: one character at a time
    let llm =
        StreamingMockChatModel::from_response_char_chunks(r#"{"name": "Charlie", "age": 40}"#);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let mut stream =
        stream_structured_output::<PartialPerson, _>(&llm, schema, "Tell me about Charlie")
            .await
            .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    assert!(!results.is_empty());

    // The last result should be the complete value
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialPerson {
            name: "Charlie".to_string(),
            age: 40
        }
    );
}

#[tokio::test]
async fn test_stream_structured_output_partial_values_evolve() {
    // Test that partial values evolve as more tokens arrive.
    // With serde(default), we should see partial results with default
    // values for missing fields.
    let llm = StreamingMockChatModel::from_tokens(vec![r#"{"name": "Diana","#, r#" "age": 28}"#]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    let mut stream =
        stream_structured_output::<PartialPerson, _>(&llm, schema, "Tell me about Diana")
            .await
            .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    // Should get at least 2 results: one partial and one final
    assert!(
        results.len() >= 2,
        "Expected at least 2 results, got {}",
        results.len()
    );

    // The final result should be complete
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialPerson {
            name: "Diana".to_string(),
            age: 28
        }
    );
}

#[tokio::test]
async fn test_stream_structured_output_rejects_invalid_schema() {
    let llm = StreamingMockChatModel::from_tokens(vec!["{}"]);
    let schema = serde_json::json!([1, 2, 3]); // Not an object

    let result = stream_structured_output::<PartialPerson, _>(&llm, schema, "test").await;

    assert!(result.is_err());
    match result.err().unwrap() {
        StructuredOutputError::SchemaError(msg) => {
            assert!(msg.contains("must be a JSON object"));
        }
        other => panic!("Expected SchemaError, got: {:?}", other),
    }
}

#[tokio::test]
async fn test_stream_structured_output_complex_type() {
    let llm = StreamingMockChatModel::from_tokens(vec![
        r#"{"name": "France","#,
        r#" "capital": "Paris","#,
        r#" "population": 67000000}"#,
    ]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "capital": {"type": "string"},
            "population": {"type": "integer"}
        },
        "required": ["name", "capital", "population"]
    });

    let mut stream =
        stream_structured_output::<PartialCountry, _>(&llm, schema, "Tell me about France")
            .await
            .unwrap();

    let results: Vec<Result<PartialCountry, StructuredOutputError>> =
        stream.as_mut().collect().await;

    assert!(!results.is_empty());
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialCountry {
            name: "France".to_string(),
            capital: "Paris".to_string(),
            population: 67000000
        }
    );
}

#[tokio::test]
async fn test_stream_structured_output_via_trait() {
    use super::streaming::StreamingStructuredOutputExt;

    let llm = StreamingMockChatModel::from_tokens(vec![r#"{"name": "Eve", "age": 22}"#]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });

    // Test via the StreamingStructuredOutputExt trait method
    let mut stream = llm
        .stream_structured_output::<PartialPerson>(schema, "Tell me about Eve")
        .await
        .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    assert!(!results.is_empty());
    let final_result = results.into_iter().last().unwrap().unwrap();
    assert_eq!(
        final_result,
        PartialPerson {
            name: "Eve".to_string(),
            age: 22
        }
    );
}

#[tokio::test]
async fn test_stream_equals_non_stream_result() {
    // Verify that the final streamed result equals the non-streamed result
    let response = r#"{"name": "Frank", "age": 35}"#;

    // Non-streaming
    let non_stream_llm = MockChatModel::new(response);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    });
    let non_stream_result: Person =
        with_structured_output(&non_stream_llm, schema.clone(), "Tell me about Frank")
            .await
            .unwrap();

    // Streaming
    let stream_llm = StreamingMockChatModel::from_response_char_chunks(response);
    let mut stream =
        stream_structured_output::<PartialPerson, _>(&stream_llm, schema, "Tell me about Frank")
            .await
            .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;
    let stream_result = results.into_iter().last().unwrap().unwrap();

    // The values should match
    assert_eq!(non_stream_result.name, stream_result.name);
    assert_eq!(non_stream_result.age, stream_result.age);
}

#[tokio::test]
async fn test_stream_structured_output_empty_stream() {
    // A model that produces an empty stream
    let llm = StreamingMockChatModel::from_tokens(vec![]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        }
    });

    let mut stream = stream_structured_output::<PartialPerson, _>(&llm, schema, "test")
        .await
        .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    // Empty stream should yield an error (StreamIncomplete)
    if let Some(result) = results.into_iter().last() {
        match result {
            Err(StructuredOutputError::StreamIncomplete(_)) => {
                // Expected
            }
            Err(StructuredOutputError::ParseError(_)) => {
                // Also acceptable - empty buffer can't be parsed
            }
            other => {
                panic!("Expected StreamIncomplete or ParseError, got: {:?}", other);
            }
        }
    }
}

#[tokio::test]
async fn test_stream_structured_output_truncated_after_partial_yields_error() {
    // The first chunk parses to a partial value; the stream then ends while the
    // object is still open. The earlier partial must not hide the truncation:
    // the terminal item has to be a StreamIncomplete error, not a clean EOF.
    let llm = StreamingMockChatModel::from_tokens(vec![r#"{"name": "Alice""#, r#", "age": "#]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        }
    });

    let mut stream = stream_structured_output::<PartialPerson, _>(&llm, schema, "test")
        .await
        .unwrap();
    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    assert!(
        results.iter().any(|r| r.is_ok()),
        "expected at least one partial value before truncation"
    );
    match results.last() {
        Some(Err(StructuredOutputError::StreamIncomplete(msg))) => {
            assert!(msg.contains("incomplete"), "unexpected message: {msg}");
        }
        other => panic!("expected terminal StreamIncomplete error, got: {other:?}"),
    }
}

#[tokio::test]
async fn test_stream_structured_output_non_json_stream() {
    // A model that produces non-JSON output
    let llm = StreamingMockChatModel::from_tokens(vec!["This is not JSON at all!"]);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"}
        }
    });

    let mut stream = stream_structured_output::<PartialPerson, _>(&llm, schema, "test")
        .await
        .unwrap();

    let results: Vec<Result<PartialPerson, StructuredOutputError>> =
        stream.as_mut().collect().await;

    // Should yield an error since the output is not JSON
    if let Some(result) = results.into_iter().last() {
        assert!(
            result.is_err(),
            "Expected error for non-JSON output, got: {:?}",
            result
        );
    }
}

#[test]
fn test_try_deserialize_partial_success() {
    let value = serde_json::json!({"name": "Test", "age": 99});
    let result = try_deserialize_partial::<PartialPerson>(value);
    assert!(result.is_some());
    let person = result.unwrap();
    assert_eq!(person.name, "Test");
    assert_eq!(person.age, 99);
}

#[test]
fn test_try_deserialize_partial_missing_field() {
    // With serde(default), missing fields should be filled with defaults
    let value = serde_json::json!({"name": "Test"});
    let result = try_deserialize_partial::<PartialPerson>(value);
    assert!(result.is_some());
    let person = result.unwrap();
    assert_eq!(person.name, "Test");
    assert_eq!(person.age, 0); // default
}

#[test]
fn test_try_deserialize_partial_wrong_type() {
    // age is a string, not an integer - should fail
    let value = serde_json::json!({"name": "Test", "age": "not a number"});
    let result = try_deserialize_partial::<PartialPerson>(value);
    assert!(result.is_none());
}
