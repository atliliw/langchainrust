//! Computer Use tool — struct, constructors, and [`BaseTool`] implementation.
//!
//! Supports actions: screenshot, click, type, scroll, key_press, wait.
//! The `AnthropicApi` mode constructs tool-call payloads compatible with
//! Anthropic's computer-use beta.

use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use lc_core::tools::ToolError;
use lc_core::BaseTool;

use super::actions::{ComputerMode, ComputerUseInput, ComputerUseOutput};

// ---------------------------------------------------------------------------
// Tool struct
// ---------------------------------------------------------------------------

/// Computer Use tool that can be registered with `ToolRegistry` and used by
/// any agent.
pub struct ComputerUseTool {
    pub(super) mode: ComputerMode,
    pub(super) api_key: String,
    pub(super) base_url: String,
    pub(super) display_width: u32,
    pub(super) display_height: u32,
    pub(super) client: reqwest::Client,
    /// Optional injected native backend (mock/remote); `None` falls back to the
    /// feature-gated local executor.
    pub(super) backend: Option<std::sync::Arc<dyn super::ScreenBackend>>,
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

impl ComputerUseTool {
    /// Create a new tool in `AnthropicApi` mode.
    pub fn new_anthropic(
        api_key: impl Into<String>,
        display_width: u32,
        display_height: u32,
    ) -> Self {
        Self {
            mode: ComputerMode::AnthropicApi,
            api_key: api_key.into(),
            base_url: "https://api.anthropic.com".to_string(),
            display_width,
            display_height,
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            backend: None,
        }
    }

    /// Create a tool in `Native` mode that drives the *real* local desktop.
    ///
    /// This is the explicit **opt-in** entry point for v0.27 Track 3 (computer
    /// use local execution): it requires the caller to say "yes, run actions on
    /// this machine". Requires the `computer-native` cargo feature to be on;
    /// without it the native executor (and these deps) are not even compiled.
    #[cfg(feature = "computer-native")]
    pub fn new_native(display_width: u32, display_height: u32) -> Self {
        Self {
            mode: ComputerMode::Native,
            api_key: String::new(),
            base_url: String::new(),
            display_width,
            display_height,
            client: reqwest::Client::new(),
            backend: Some(std::sync::Arc::new(super::native::NativeScreenBackend)),
        }
    }

    /// Creates a native-mode tool over an injected backend.
    ///
    /// This is how a mock screen (tests) or a remote screen service is wired
    /// in without the `computer-native` feature or a real display.
    pub fn new_with_backend(
        display_width: u32,
        display_height: u32,
        backend: std::sync::Arc<dyn super::ScreenBackend>,
    ) -> Self {
        Self {
            mode: ComputerMode::Native,
            api_key: String::new(),
            base_url: String::new(),
            display_width,
            display_height,
            client: reqwest::Client::new(),
            backend: Some(backend),
        }
    }

    /// Create with a custom Anthropic-compatible base URL.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Create with a custom HTTP timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        self
    }

    /// Return the current mode.
    pub fn mode(&self) -> &ComputerMode {
        &self.mode
    }
}

impl Default for ComputerUseTool {
    fn default() -> Self {
        Self::new_anthropic(String::new(), 1024, 768)
    }
}

// ---------------------------------------------------------------------------
// BaseTool implementation
// ---------------------------------------------------------------------------

#[async_trait]
impl BaseTool for ComputerUseTool {
    fn name(&self) -> &str {
        "computer_use"
    }

    fn description(&self) -> &str {
        "Computer use tool for screen interaction. \
         Input JSON: {\"action\": \"screenshot|click|type|scroll|key_press|wait\", \
         \"coordinate\": [x, y], \"text\": \"...\", \"keys\": [\"...\"], \
         \"direction\": \"up|down|left|right\", \"amount\": N, \"duration_ms\": N}. \
         - screenshot: capture the current screen. \
         - click: click at (x, y). \
         - type: type text string. \
         - scroll: scroll at (x, y) in direction by amount. \
         - key_press: press key combination. \
         - wait: wait for duration_ms milliseconds."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: ComputerUseInput =
            serde_json::from_str(&input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;

        let output = self.dispatch(&parsed).await?;

        serde_json::to_string(&output).map_err(|e| ToolError::ExecutionFailed(e.to_string()))
    }

    fn args_schema(&self) -> Option<Value> {
        use schemars::schema_for;
        serde_json::to_value(schema_for!(ComputerUseInput)).ok()
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

impl ComputerUseTool {
    /// Dispatch to the appropriate mode handler.
    pub(super) async fn dispatch(
        &self,
        input: &ComputerUseInput,
    ) -> Result<ComputerUseOutput, ToolError> {
        match self.mode {
            ComputerMode::AnthropicApi => self.execute_anthropic(input).await,
            // V0.27 (Track 3): real local execution, feature-gated. Reaching
            // this branch requires an explicit `new_native()` construction.
            ComputerMode::Native => {
                if let Some(backend) = &self.backend {
                    return backend
                        .execute(input, self.display_width, self.display_height)
                        .await;
                }
                #[cfg(feature = "computer-native")]
                {
                    super::native::NativeComputer {
                        width: self.display_width,
                        height: self.display_height,
                    }
                    .execute(input)
                    .await
                }
                #[cfg(not(feature = "computer-native"))]
                {
                    Err(ToolError::InvalidInput(
                        "native computer-use requires the `computer-native` feature or an \
                         injected backend via new_with_backend"
                            .to_string(),
                    ))
                }
            }
        }
    }
}
