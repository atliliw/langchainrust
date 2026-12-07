//! Slack / Discord incoming-webhook tools (D4).
//!
//! The webhook URL is bound at construction time (it is a secret), never taken
//! from model output. Requests go through the shared SSRF guard; posts do not
//! follow redirects.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::ssrf::{guarded_post_json, read_body_bounded};
use lc_core::tools::{BaseTool, Tool, ToolError};

/// Renders a webhook URL for diagnostics without leaking its secret path.
///
/// Webhook URLs are bearer-like secrets: anyone holding the full URL can post
/// to the endpoint. Debug output therefore keeps only the scheme and host
/// (dropping userinfo) and replaces the path, query and fragment with
/// `<redacted>`. Anything that does not look like an absolute URL is fully
/// redacted.
fn redacted_webhook_url(url: &str) -> String {
    let Some(scheme_end) = url.find("://") else {
        return "<redacted>".to_string();
    };
    let rest = &url[scheme_end + 3..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    // Basic-auth userinfo could itself be a credential; keep only the host.
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    format!("{}://{}/<redacted>", &url[..scheme_end], host)
}

/// Input for [`SlackWebhookTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SlackWebhookInput {
    /// Message text.
    pub text: String,
}

/// Posts messages to a Slack incoming webhook.
pub struct SlackWebhookTool {
    url: String,
}

impl std::fmt::Debug for SlackWebhookTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlackWebhookTool")
            .field("url", &redacted_webhook_url(&self.url))
            .finish()
    }
}

impl SlackWebhookTool {
    /// Binds the tool to a Slack incoming-webhook URL.
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into() }
    }
}

#[async_trait]
impl Tool for SlackWebhookTool {
    type Input = SlackWebhookInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        if input.text.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "text must not be empty".to_string(),
            ));
        }
        let body = serde_json::json!({ "text": input.text });
        let response = guarded_post_json(
            &self.url,
            &body,
            true,
            Some(std::time::Duration::from_secs(15)),
        )
        .await?;
        let status = response.status();
        if !status.is_success() {
            let (text, _) = read_body_bounded(response, 4_096).await.unwrap_or_default();
            return Err(ToolError::ExecutionFailed(format!(
                "Slack webhook returned {status}: {text}"
            )));
        }
        Ok("slack message sent".to_string())
    }
}

#[async_trait]
impl BaseTool for SlackWebhookTool {
    fn name(&self) -> &str {
        "slack_webhook"
    }

    fn description(&self) -> &str {
        "Post a message to a configured Slack incoming webhook. Input: {\"text\": \"...\"}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: SlackWebhookInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

/// Input for [`DiscordWebhookTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct DiscordWebhookInput {
    /// Message content.
    pub content: String,
}

/// Posts messages to a Discord webhook.
pub struct DiscordWebhookTool {
    url: String,
}

impl std::fmt::Debug for DiscordWebhookTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscordWebhookTool")
            .field("url", &redacted_webhook_url(&self.url))
            .finish()
    }
}

impl DiscordWebhookTool {
    /// Binds the tool to a Discord webhook URL.
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into() }
    }
}

#[async_trait]
impl Tool for DiscordWebhookTool {
    type Input = DiscordWebhookInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        if input.content.trim().is_empty() {
            return Err(ToolError::InvalidInput(
                "content must not be empty".to_string(),
            ));
        }
        let body = serde_json::json!({ "content": input.content });
        let response = guarded_post_json(
            &self.url,
            &body,
            true,
            Some(std::time::Duration::from_secs(15)),
        )
        .await?;
        let status = response.status();
        if !status.is_success() {
            let (text, _) = read_body_bounded(response, 4_096).await.unwrap_or_default();
            return Err(ToolError::ExecutionFailed(format!(
                "Discord webhook returned {status}: {text}"
            )));
        }
        Ok("discord message sent".to_string())
    }
}

#[async_trait]
impl BaseTool for DiscordWebhookTool {
    fn name(&self) -> &str {
        "discord_webhook"
    }

    fn description(&self) -> &str {
        "Post a message to a configured Discord webhook. Input: {\"content\": \"...\"}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: DiscordWebhookInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn webhooks_reject_loopback_urls() {
        let error = SlackWebhookTool::new("http://127.0.0.1/hook")
            .invoke(SlackWebhookInput { text: "hi".into() })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SSRF"), "{error}");

        let error = DiscordWebhookTool::new("http://127.0.0.1/hook")
            .invoke(DiscordWebhookInput {
                content: "hi".into(),
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("SSRF"), "{error}");
    }

    #[tokio::test]
    async fn webhooks_reject_empty_text_before_network() {
        let error = SlackWebhookTool::new("https://hooks.slack.com/x")
            .invoke(SlackWebhookInput { text: "  ".into() })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("empty"), "{error}");
    }

    #[test]
    fn bodies_match_each_provider() {
        assert_eq!(serde_json::json!({"text": "hi"})["text"], "hi");
        assert_eq!(serde_json::json!({"content": "hi"})["content"], "hi");
    }

    /// FA-117: Debug must never expose the bearer-like secret path.
    #[test]
    fn webhook_debug_redacts_secret_path() {
        let slack = SlackWebhookTool::new(
            "https://hooks.slack.com/services/T00000000/B00000000/SUPERSECRETTOKEN",
        );
        let slack_debug = format!("{slack:?}");
        assert!(slack_debug.contains("SlackWebhookTool"));
        assert!(slack_debug.contains("hooks.slack.com"));
        assert!(slack_debug.contains("<redacted>"));
        assert!(!slack_debug.contains("SUPERSECRETTOKEN"), "{slack_debug}");
        assert!(!slack_debug.contains("/services/"), "{slack_debug}");

        let discord =
            DiscordWebhookTool::new("https://discord.com/api/webhooks/123456/TOKENABCDEF");
        let discord_debug = format!("{discord:?}");
        assert!(discord_debug.contains("DiscordWebhookTool"));
        assert!(discord_debug.contains("discord.com"));
        assert!(discord_debug.contains("<redacted>"));
        assert!(!discord_debug.contains("TOKENABCDEF"), "{discord_debug}");
        assert!(!discord_debug.contains("/api/webhooks/"), "{discord_debug}");
    }

    /// FA-117: credentials in userinfo are dropped along with the path, and
    /// malformed values are fully redacted instead of echoed.
    #[test]
    fn webhook_debug_drops_userinfo_and_redacts_malformed() {
        let tool = SlackWebhookTool::new("https://user:password@hooks.slack.com/services/x");
        let debug = format!("{tool:?}");
        assert!(debug.contains("hooks.slack.com"));
        assert!(!debug.contains("password"), "{debug}");
        assert!(!debug.contains("user:"), "{debug}");

        let malformed = DiscordWebhookTool::new("not a webhook url/TOKEN");
        let malformed_debug = format!("{malformed:?}");
        assert!(malformed_debug.contains("<redacted>"));
        assert!(!malformed_debug.contains("TOKEN"), "{malformed_debug}");
    }
}
