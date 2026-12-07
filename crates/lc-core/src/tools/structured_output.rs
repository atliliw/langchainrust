// src/core/tools/structured_output.rs
//! Structured output utilities for type-safe LLM responses.

use crate::language_models::LLMResult;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::marker::PhantomData;

/// Wrapper for parsing structured JSON output from LLM responses.
pub struct StructuredOutput<T> {
    result: LLMResult,
    schema: serde_json::Value,
    _phantom: PhantomData<T>,
}

/// Strips a markdown code fence (```json ... ```), returning the inner text.
///
/// Handles both the multi-line form (language tag on the opening line) and the
/// single-line form ```` ```json {...}``` ````. The old implementation only
/// looked for a newline after the opening fence and, on a single-line fence,
/// sliced at the first "```" (offset 0) and returned an empty string.
fn strip_code_fence(content: &str) -> &str {
    let content = content.trim();
    let Some(rest) = content.strip_prefix("```") else {
        return content;
    };
    // A payload may start immediately (` ```{...}`); otherwise the opening
    // line carries a language tag that ends at the first whitespace.
    let body = if rest.starts_with(['{', '[', '"']) {
        rest
    } else {
        match rest.find(['\n', '\r', ' ', '\t']) {
            Some(position) => rest[position..].trim_start(),
            None => rest,
        }
    };
    match body.find("```") {
        Some(end_pos) => body[..end_pos].trim(),
        None => body.trim(),
    }
}

/// Returns the arguments of the forced structured-output tool call, if any.
///
/// The portable path forces a tool literally named `structured_output`; if a
/// provider echoes a different name (or the caller supplied its own tool
/// binding), the first call is used as a best-effort fallback.
fn tool_call_arguments(result: &LLMResult) -> Option<&str> {
    let calls = result.tool_calls.as_ref()?;
    let call = calls
        .iter()
        .find(|call| call.name() == "structured_output")
        .or_else(|| calls.first())?;
    Some(call.arguments())
}

impl<T: DeserializeOwned + JsonSchema> StructuredOutput<T> {
    /// Creates a new StructuredOutput from an LLM result.
    pub fn new(result: LLMResult) -> Self {
        use schemars::schema_for;
        // 0.26.0 §3.3: unify with `BaseTool::args_schema` (J9) — a `JsonSchema`
        // deserializing schema cannot legitimately fail to serialize, so any
        // failure is an internal error and must panic, not silently degrade to
        // `Value::Null` (which would hand the LLM a broken/empty schema).
        let schema = serde_json::to_value(schema_for!(T))
            .expect("[lc-core] StructuredOutput::new: input schema failed to serialize");
        Self {
            result,
            schema,
            _phantom: PhantomData,
        }
    }

    /// Parses the LLM response into the target type.
    ///
    /// Handles markdown code blocks (```json ... ```) wrapping the JSON,
    /// which LLMs commonly produce.
    ///
    /// The portable `with_structured_output` path forces a provider-side
    /// function call (`tool_choice`), so many providers return an **empty
    /// `content`** and put the JSON in `tool_calls[0].function.arguments`.
    /// This parser therefore falls back to the tool-call arguments when the
    /// content is empty or not valid JSON.
    pub fn parse(&self) -> Result<T, serde_json::Error> {
        let content = strip_code_fence(self.result.content.trim());
        let mut last_error = None;

        if !content.is_empty() {
            match serde_json::from_str(content) {
                Ok(parsed) => return Ok(parsed),
                Err(error) => last_error = Some(error),
            }
        }

        if let Some(arguments) = tool_call_arguments(&self.result) {
            let arguments = strip_code_fence(arguments.trim());
            if !arguments.is_empty() {
                match serde_json::from_str(arguments) {
                    Ok(parsed) => return Ok(parsed),
                    Err(error) => last_error = Some(error),
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            <serde_json::Error as serde::de::Error>::custom(
                "structured output is empty: no content and no tool-call arguments",
            )
        }))
    }

    /// Returns the raw payload used for parsing: `content` when non-empty,
    /// otherwise the first structured-output tool call's arguments.
    pub fn raw_content(&self) -> &str {
        if !self.result.content.is_empty() {
            &self.result.content
        } else {
            tool_call_arguments(&self.result).unwrap_or("")
        }
    }

    /// Returns the JSON schema for the output type.
    pub fn schema(&self) -> &serde_json::Value {
        &self.schema
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_shared::tools::ToolCall;
    use serde::Deserialize;

    #[derive(Debug, Deserialize, PartialEq, JsonSchema)]
    struct Person {
        name: String,
        age: u32,
    }

    fn result(content: &str, arguments: Option<&str>) -> LLMResult {
        let tool_calls = arguments.map(|arguments| {
            vec![ToolCall::builder("call_1")
                .name("structured_output")
                .arguments(arguments)
                .build()]
        });
        LLMResult {
            content: content.to_string(),
            tool_calls,
            ..Default::default()
        }
    }

    #[test]
    fn parses_content_json() {
        let parsed = StructuredOutput::<Person>::new(result(r#"{"name":"Ann","age":30}"#, None))
            .parse()
            .unwrap();
        assert_eq!(
            parsed,
            Person {
                name: "Ann".to_string(),
                age: 30
            }
        );
    }

    #[test]
    fn parses_fenced_content() {
        let content = "```json\n{\"name\":\"Ann\",\"age\":30}\n```";
        let parsed = StructuredOutput::<Person>::new(result(content, None))
            .parse()
            .unwrap();
        assert_eq!(parsed.name, "Ann");
    }

    #[test]
    fn falls_back_to_tool_call_arguments() {
        // Forced tool_choice => content is empty, JSON lives in the tool call.
        let parsed =
            StructuredOutput::<Person>::new(result("", Some(r#"{"name":"Ann","age":30}"#)))
                .parse()
                .unwrap();
        assert_eq!(parsed.age, 30);
    }

    #[test]
    fn falls_back_when_content_is_not_json() {
        let parsed = StructuredOutput::<Person>::new(result(
            "Here you go:",
            Some(r#"{"name":"Ann","age":30}"#),
        ))
        .parse()
        .unwrap();
        assert_eq!(parsed.name, "Ann");
    }

    #[test]
    fn prefers_valid_content_over_tool_call() {
        let parsed = StructuredOutput::<Person>::new(result(
            r#"{"name":"Content","age":1}"#,
            Some(r#"{"name":"Tool","age":2}"#),
        ))
        .parse()
        .unwrap();
        assert_eq!(parsed.name, "Content");
    }

    #[test]
    fn errors_when_nothing_parsable() {
        let error = StructuredOutput::<Person>::new(result("", None))
            .parse()
            .unwrap_err();
        assert!(
            error.to_string().contains("structured output is empty"),
            "{error}"
        );
    }

    #[test]
    fn raw_content_falls_back_to_tool_arguments() {
        let output =
            StructuredOutput::<Person>::new(result("", Some(r#"{"name":"Ann","age":30}"#)));
        assert_eq!(output.raw_content(), r#"{"name":"Ann","age":30}"#);
    }
}
