//! Action types and helpers for the computer-use tool.
//!
//! Defines the input/output structures and the operating mode enum used by
//! `ComputerUseTool`, plus the action-building and
//! validation helpers that translate user input into Anthropic API payloads.

use serde_json::Value;

use lc_core::tools::ToolError;

use super::screen::ComputerUseTool;

// ---------------------------------------------------------------------------
// Mode enum
// ---------------------------------------------------------------------------

/// Operating mode for `ComputerUseTool`.
#[derive(Debug, Clone)]
pub enum ComputerMode {
    /// Forward actions to the Anthropic computer-use API.
    AnthropicApi,
    /// Drive the *real* local desktop (screenshot + pointer/keyboard/scroll).
    ///
    /// Compile-time-gated behind the `computer-native` feature and only
    /// reachable by explicitly building the native tool (see
    /// `ComputerUseTool::new_native`).
    Native,
}

// ---------------------------------------------------------------------------
// Input / Output types
// ---------------------------------------------------------------------------

/// Typed input for the computer-use tool (used for schema generation).
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ComputerUseInput {
    /// Action to perform.
    pub action: String,

    /// Coordinate as `[x, y]` for actions that need a position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<Vec<i32>>,

    /// Text to type (for `type` action).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,

    /// Key names to press simultaneously (for `key_press` action).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keys: Option<Vec<String>>,

    /// Scroll direction: `up` or `down` (for `scroll` action).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,

    /// Scroll amount in clicks (for `scroll` action).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<i32>,

    /// Wait duration in milliseconds (for `wait` action).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

/// Typed output from the computer-use tool.
#[derive(Debug, serde::Serialize)]
pub struct ComputerUseOutput {
    /// The requested action.
    ///
    /// `AnthropicApi` mode only asks the model for a tool call and does not
    /// execute it (FA-160); `Native` mode performs it through a screen backend.
    pub action: String,
    /// Result message.
    ///
    /// `AnthropicApi` mode returns a JSON object with `executed: false`, the
    /// requested action, and the model's tool call. `Native` mode returns the
    /// backend's result.
    pub result: String,
    /// Optional base64-encoded screenshot data (for `screenshot` action).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_base64: Option<String>,
}

// ---------------------------------------------------------------------------
// Action helpers (AnthropicApi mode)
// ---------------------------------------------------------------------------

impl ComputerUseTool {
    /// Build the Anthropic messages API request body for a computer-use action.
    pub(super) fn build_anthropic_request(
        &self,
        action_input: &ComputerUseInput,
    ) -> Result<Value, ToolError> {
        let tool_input = self.build_tool_input(action_input)?;
        let tool_input_str = serde_json::to_string(&tool_input).unwrap_or_default();

        Ok(serde_json::json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 4096,
            "tools": [
                {
                    "type": "computer_20250124",
                    "name": "computer",
                    "display_width_px": self.display_width,
                    "display_height_px": self.display_height,
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": format!(
                        "Use the computer tool with these parameters: {}",
                        tool_input_str
                    )
                }
            ],
            "tool_choice": {
                "type": "tool",
                "name": "computer"
            }
        }))
    }

    /// Build the tool-specific input dict that Anthropic's computer-use API
    /// expects for each action type.
    pub(super) fn build_tool_input(&self, input: &ComputerUseInput) -> Result<Value, ToolError> {
        match input.action.as_str() {
            "screenshot" => Ok(serde_json::json!({
                "action": "screenshot"
            })),
            "click" => {
                let coord = input.coordinate.as_deref().unwrap_or(&[0, 0]);
                let button = if input
                    .text
                    .as_deref()
                    .unwrap_or("left")
                    .eq_ignore_ascii_case("right")
                {
                    "right"
                } else {
                    "left"
                };
                Ok(serde_json::json!({
                    "action": "mouse_click",
                    "coordinate": coord,
                    "text": button
                }))
            }
            "type" => Ok(serde_json::json!({
                "action": "type",
                "text": input.text.as_deref().unwrap_or("")
            })),
            "scroll" => {
                let coord = input.coordinate.as_deref().unwrap_or(&[0, 0]);
                let direction = input.direction.as_deref().unwrap_or("down");
                let scroll_direction = if direction.eq_ignore_ascii_case("up") {
                    "up"
                } else if direction.eq_ignore_ascii_case("left") {
                    "left"
                } else if direction.eq_ignore_ascii_case("right") {
                    "right"
                } else {
                    "down"
                };
                Ok(serde_json::json!({
                    "action": "scroll",
                    "coordinate": coord,
                    "direction": scroll_direction,
                    "amount": input.amount.unwrap_or(3)
                }))
            }
            "key_press" => Ok(serde_json::json!({
                "action": "key",
                "text": input.keys.as_deref().unwrap_or(&[]).join("+")
            })),
            "wait" => Ok(serde_json::json!({
                "action": "wait",
                "duration_ms": input.duration_ms.unwrap_or(1000)
            })),
            _ => Err(ToolError::InvalidInput(format!(
                "Unknown action: '{}'. Valid actions: screenshot, click, type, scroll, key_press, wait",
                input.action
            ))),
        }
    }

    /// Send a request to the Anthropic messages API and return the response.
    pub(super) async fn call_anthropic_api(&self, body: &Value) -> Result<String, ToolError> {
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));

        let resp = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", "computer-use-2025-01-24")
            .header("content-type", "application/json")
            .json(body)
            .send()
            .await
            .map_err(|e| {
                ToolError::ExecutionFailed(format!("Anthropic API request failed: {}", e))
            })?;

        let status = resp.status();
        let text = resp.text().await.map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to read response body: {}", e))
        })?;

        if !status.is_success() {
            return Err(ToolError::ExecutionFailed(format!(
                "Anthropic API returned status {}: {}",
                status, text
            )));
        }

        Ok(text)
    }

    /// Execute an action in AnthropicApi mode.
    ///
    /// Anthropic's API only *returns* a computer-use `tool_use` request; it
    /// never performs the action. `AnthropicApi` mode has no screen backend,
    /// so reporting the model reply as an executed action would be false
    /// (FA-160). The returned result therefore explicitly says
    /// `executed: false` and carries the requested action plus the model's
    /// tool call; no screenshot is fabricated.
    pub(super) async fn execute_anthropic(
        &self,
        input: &ComputerUseInput,
    ) -> Result<ComputerUseOutput, ToolError> {
        if self.api_key.is_empty() {
            return Err(ToolError::InvalidInput(
                "API key is required for AnthropicApi mode".to_string(),
            ));
        }

        self.validate_input(input)?;

        let requested_tool_input = self.build_tool_input(input)?;
        let body = self.build_anthropic_request(input)?;
        let response_text = self.call_anthropic_api(&body).await?;

        Ok(anthropic_not_executed_output(
            input,
            &requested_tool_input,
            &response_text,
        ))
    }

    /// Validate the input for the given action.
    pub(super) fn validate_input(&self, input: &ComputerUseInput) -> Result<(), ToolError> {
        let valid_actions = ["screenshot", "click", "type", "scroll", "key_press", "wait"];

        if !valid_actions.contains(&input.action.as_str()) {
            return Err(ToolError::InvalidInput(format!(
                "Unknown action: '{}'. Valid actions: {:?}",
                input.action, valid_actions
            )));
        }

        match input.action.as_str() {
            "click" => {
                if input.coordinate.is_none() {
                    return Err(ToolError::InvalidInput(
                        "'click' action requires 'coordinate' field as [x, y]".to_string(),
                    ));
                }
            }
            "scroll" => {
                if input.coordinate.is_none() {
                    return Err(ToolError::InvalidInput(
                        "'scroll' action requires 'coordinate' field as [x, y]".to_string(),
                    ));
                }
                if input.direction.is_none() {
                    return Err(ToolError::InvalidInput(
                        "'scroll' action requires 'direction' field (up/down/left/right)"
                            .to_string(),
                    ));
                }
            }
            "type" if input.text.is_none() => {
                return Err(ToolError::InvalidInput(
                    "'type' action requires 'text' field".to_string(),
                ));
            }
            "key_press" if input.keys.is_none() => {
                return Err(ToolError::InvalidInput(
                    "'key_press' action requires 'keys' field".to_string(),
                ));
            }
            _ => {}
        }

        if let Some(ref coord) = input.coordinate {
            if coord.len() != 2 {
                return Err(ToolError::InvalidInput(
                    "coordinate must be exactly [x, y]".to_string(),
                ));
            }
            if coord[0] < 0 || coord[0] as u32 > self.display_width {
                return Err(ToolError::InvalidInput(format!(
                    "x coordinate {} out of bounds (0-{})",
                    coord[0], self.display_width
                )));
            }
            if coord[1] < 0 || coord[1] as u32 > self.display_height {
                return Err(ToolError::InvalidInput(format!(
                    "y coordinate {} out of bounds (0-{})",
                    coord[1], self.display_height
                )));
            }
        }

        Ok(())
    }
}

/// Builds the explicit "not executed" result for `AnthropicApi` mode (FA-160).
///
/// The Messages API only produces a computer-use `tool_use` block; without a
/// screen backend nothing runs. The result records the requested action, the
/// model's tool call when present, and `executed: false` so a caller cannot
/// mistake a plan for a performed action. `screenshot_base64` stays `None`
/// because no screen was captured.
fn anthropic_not_executed_output(
    input: &ComputerUseInput,
    requested_tool_input: &Value,
    response_text: &str,
) -> ComputerUseOutput {
    let parsed: Option<Value> = serde_json::from_str(response_text).ok();
    let model_tool_call = parsed.as_ref().and_then(|response| {
        response
            .get("content")
            .and_then(Value::as_array)
            .and_then(|content| {
                content
                    .iter()
                    .find(|block| {
                        block.get("type").and_then(Value::as_str) == Some("tool_use")
                            && block.get("name").and_then(Value::as_str) == Some("computer")
                    })
                    .cloned()
            })
    });
    let stop_reason = parsed
        .as_ref()
        .and_then(|response| response.get("stop_reason"))
        .cloned();

    let mut result = serde_json::json!({
        "executed": false,
        "status": "not_executed",
        "message": concat!(
            "AnthropicApi mode only obtains a computer-use tool_use request from the model; ",
            "no screen backend is attached, so the action was not performed. Use ",
            "ComputerUseTool::new_native() or ComputerUseTool::new_with_backend() to execute ",
            "actions on a screen."
        ),
        "requested_action": requested_tool_input,
        "model_tool_call": model_tool_call,
    });
    if let Some(stop_reason) = stop_reason {
        result["model_stop_reason"] = stop_reason;
    }
    if model_tool_call.is_none() {
        // Preserve the raw reply when it does not parse into the tool_use
        // shape, so the caller can see what the model actually returned.
        result["model_response"] = Value::String(response_text.to_string());
    }

    ComputerUseOutput {
        action: input.action.clone(),
        result: result.to_string(),
        screenshot_base64: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn screenshot_input() -> ComputerUseInput {
        ComputerUseInput {
            action: "screenshot".to_string(),
            coordinate: None,
            text: None,
            keys: None,
            direction: None,
            amount: None,
            duration_ms: None,
        }
    }

    #[test]
    fn anthropic_reply_is_reported_as_not_executed_with_the_tool_call() {
        let response = serde_json::json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": "computer",
                "input": {"action": "screenshot"}
            }]
        })
        .to_string();
        let requested = serde_json::json!({"action": "screenshot"});

        let output = anthropic_not_executed_output(&screenshot_input(), &requested, &response);
        let result: Value = serde_json::from_str(&output.result).unwrap();

        assert_eq!(output.action, "screenshot");
        assert_eq!(result["executed"], serde_json::json!(false));
        assert_eq!(result["status"], "not_executed");
        assert_eq!(result["requested_action"], requested);
        assert_eq!(result["model_tool_call"]["id"], "toolu_1");
        assert_eq!(result["model_tool_call"]["input"]["action"], "screenshot");
        assert_eq!(result["model_stop_reason"], "tool_use");
        assert!(output.screenshot_base64.is_none());
    }

    #[test]
    fn anthropic_reply_without_a_tool_call_keeps_the_raw_response() {
        let output = anthropic_not_executed_output(
            &screenshot_input(),
            &serde_json::json!({"action": "screenshot"}),
            "not json",
        );
        let result: Value = serde_json::from_str(&output.result).unwrap();

        assert_eq!(result["executed"], serde_json::json!(false));
        assert!(result["model_tool_call"].is_null());
        assert_eq!(result["model_response"], "not json");
        assert!(output.screenshot_base64.is_none());
    }
}
