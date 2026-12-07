//! AWS Bedrock Runtime provider (Converse API).
//!
//! This module implements a native client for the Bedrock Runtime
//! [Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html)
//! operation without pulling in the AWS SDK:
//!
//! - **Signing** — AWS Signature Version 4 (`SigV4`) is implemented locally
//!   from `hmac` + `sha2`, so the crate keeps its MSRV 1.85 and stays free of
//!   the (much heavier) `aws-sdk-*` dependency tree.
//! - **Credentials** — static credentials only (`AWS_ACCESS_KEY_ID`,
//!   `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`); there is no
//!   instance-metadata / SSO / web-identity credential chain.
//! - **Wire format** — the provider-neutral [`Message`] tree is mapped onto
//!   Converse `system` and `messages` blocks, and the response is parsed back
//!   into [`LLMResult`].
//! - **Multimodal** — images become `image` blocks (base64 bytes or an
//!   `s3://` location) and files become `document` blocks. Audio and video
//!   have no Converse block, so they are replaced with a deterministic text
//!   marker instead of being silently dropped. Images/documents that cannot be
//!   expressed (e.g. a plain `https://` image URL, which Converse does not
//!   fetch) also fall back to a marker.
//! - **Streaming** — `converse-stream` frames its response with the AWS
//!   binary event-stream protocol (prelude with total/headers lengths, typed
//!   headers, JSON payload, trailing message CRC), not SSE. The framer in this
//!   module parses that framing directly from the HTTP byte stream (header
//!   types string/bool/byte/short/integer/long/byte-array/timestamp/UUID are
//!   decoded; CRCs are skipped). Frames split across TCP chunks are buffered
//!   until complete. [`StreamChunk`] text/thinking/tool-call/usage/finish
//!   deltas are surfaced, and the read loop races every read against
//!   [`RunnableConfig::cancellation_token`] when one is supplied.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_providers::providers::{BedrockChat, BedrockConfig};
//!
//! let llm = BedrockChat::new(
//!     BedrockConfig::new("us-east-1", "anthropic.claude-3-5-sonnet-20240620-v1:0")
//!         .with_credentials("AKIA...", "..."),
//! );
//! let result = llm.chat(vec![lc_schema::Message::human("Hello")], None).await?;
//! ```

use std::env;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;
use hmac::{Hmac, Mac};
use lc_callbacks::RunType;
use lc_core::language_models::{
    BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage,
};
use lc_core::model_registry::{
    Capability, CapabilityDecision, CapabilityEnforcement, CapabilityObserver, CapabilityPolicy,
    ModelCapabilities,
};
use lc_core::runnables::{run_tree_from_config, Runnable};
use lc_core::tools::{FunctionCall, ToolCall, ToolDefinition};
use lc_core::RunnableConfig;
use lc_schema::{ContentPart, FileContent, Message, MessageType};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::ProviderError;

/// AWS service name used in the SigV4 credential scope.
const BEDROCK_SERVICE: &str = "bedrock";

/// SigV4 algorithm identifier.
const SIGV4_ALGORITHM: &str = "AWS4-HMAC-SHA256";

/// `Accept` value for the `converse-stream` binary event-stream response.
const STREAM_ACCEPT: &str = "application/vnd.amazon.eventstream";

/// Length of an event-stream prelude: total length, headers length, prelude CRC.
const EVENT_STREAM_PRELUDE_LEN: usize = 12;

/// Length of the trailing CRC-32 of an event-stream message.
const EVENT_STREAM_MESSAGE_CRC_LEN: usize = 4;

/// Smallest possible frame: the prelude plus the trailing message CRC.
const EVENT_STREAM_MIN_FRAME_LEN: usize = EVENT_STREAM_PRELUDE_LEN + EVENT_STREAM_MESSAGE_CRC_LEN;

/// Upper bound on one frame. Bedrock events are small; anything larger is a
/// corrupt length field rather than a real message.
const EVENT_STREAM_MAX_FRAME_LEN: usize = 16 * 1024 * 1024;

type HmacSha256 = Hmac<Sha256>;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors produced by the Bedrock provider.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BedrockError {
    /// The HTTP request could not be completed (DNS, connect, TLS, timeout).
    #[error("Bedrock transport error: {0}")]
    Transport(String),

    /// The service returned a non-success HTTP status.
    #[error("Bedrock HTTP error {status}: {body}")]
    Http {
        /// HTTP status code.
        status: u16,
        /// Response body, verbatim (may contain the service error message).
        body: String,
    },

    /// The response body could not be decoded into the expected Converse
    /// shape.
    #[error("Bedrock parse error: {0}")]
    Parse(String),

    /// Credentials required for SigV4 signing are missing or empty.
    #[error("Bedrock authentication error: {0}")]
    Auth(String),

    /// The provider configuration is invalid (endpoint URL, model id, ...).
    #[error("Bedrock configuration error: {0}")]
    Config(String),

    /// The `converse-stream` connection reported an in-band error, or its
    /// event-stream framing could not be decoded.
    #[error("Bedrock stream error: {0}")]
    Stream(String),

    /// The requested capability is not implemented by this provider.
    #[error("Bedrock unsupported capability: {0}")]
    Unsupported(String),
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for [`BedrockChat`].
#[derive(Clone)]
pub struct BedrockConfig {
    /// AWS region hosting the Bedrock endpoint (e.g. `us-east-1`).
    pub region: String,
    /// Bedrock model or inference-profile identifier
    /// (e.g. `anthropic.claude-3-5-sonnet-20240620-v1:0`).
    pub model_id: String,
    /// AWS access key id. `None` means signing fails with
    /// [`BedrockError::Auth`] at call time.
    pub access_key: Option<String>,
    /// AWS secret access key.
    pub secret_key: Option<String>,
    /// Optional AWS session token for temporary credentials.
    pub session_token: Option<String>,
    /// Optional endpoint override.
    ///
    /// When set it is treated as the request URL base: `/model/{model_id}/converse`
    /// is appended unless the value already ends in `/converse` or
    /// `/converse-stream`. Useful for VPC endpoints and local mocks.
    pub endpoint: Option<String>,
    /// Sampling temperature passed as `inferenceConfig.temperature`.
    pub temperature: Option<f32>,
    /// Maximum number of output tokens passed as `inferenceConfig.maxTokens`.
    pub max_tokens: Option<u32>,
    /// Adds a Converse `cachePoint` block to the system prefix.
    pub prompt_cache: bool,
    /// Declared model capabilities.
    pub capabilities: Option<ModelCapabilities>,
    /// Fallback policy for unsupported declared capabilities.
    pub capability_policy: CapabilityPolicy,
    /// When capabilities are checked.
    pub capability_enforcement: CapabilityEnforcement,
    /// Optional observer for capability decisions.
    pub capability_observer: Option<Arc<dyn CapabilityObserver>>,
}

impl std::fmt::Debug for BedrockConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never leak credentials through `{:?}`.
        f.debug_struct("BedrockConfig")
            .field("region", &self.region)
            .field("model_id", &self.model_id)
            .field("access_key", &self.access_key.as_ref().map(|_| "***"))
            .field("secret_key", &self.secret_key.as_ref().map(|_| "***"))
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .field("endpoint", &self.endpoint)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .field("prompt_cache", &self.prompt_cache)
            .field("capabilities", &self.capabilities)
            .field("capability_policy", &self.capability_policy)
            .field("capability_enforcement", &self.capability_enforcement)
            .field(
                "capability_observer",
                &self.capability_observer.as_ref().map(|_| "<observer>"),
            )
            .finish()
    }
}

impl BedrockConfig {
    /// Creates a configuration for `region` and `model_id`.
    ///
    /// Credentials are left unset; populate them with
    /// [`BedrockConfig::with_credentials`] or use
    /// [`BedrockConfig::from_env_result`].
    pub fn new(region: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self {
            region: region.into(),
            model_id: model_id.into(),
            access_key: None,
            secret_key: None,
            session_token: None,
            endpoint: None,
            temperature: None,
            max_tokens: None,
            prompt_cache: false,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
        }
    }

    /// Adds a Converse `cachePoint` block to the system prefix.
    pub fn with_prompt_cache(mut self, enabled: bool) -> Self {
        self.prompt_cache = enabled;
        self
    }

    /// Declares which capabilities this model supports.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = Some(capabilities);
        self
    }

    /// Fills `capabilities` from a model registry (exact entry, then provider default).
    pub fn with_registry_capabilities(mut self, registry: &lc_core::ModelRegistry) -> Self {
        if let Some(capabilities) =
            crate::capability::registry_capabilities(registry, "bedrock", &self.model_id)
        {
            self.capabilities = Some(capabilities);
        }
        self
    }

    /// Sets the fallback policy for unsupported declared capabilities.
    pub fn with_capability_policy(mut self, policy: CapabilityPolicy) -> Self {
        self.capability_policy = policy;
        self
    }

    /// Selects when capabilities are checked.
    pub fn with_capability_enforcement(mut self, enforcement: CapabilityEnforcement) -> Self {
        self.capability_enforcement = enforcement;
        self
    }

    /// Attaches an observer for capability decisions.
    pub fn with_capability_observer(mut self, observer: Arc<dyn CapabilityObserver>) -> Self {
        self.capability_observer = Some(observer);
        self
    }

    /// Builds the configuration from environment variables.
    ///
    /// Reads:
    /// - `AWS_REGION`, falling back to `AWS_DEFAULT_REGION` (required)
    /// - `BEDROCK_MODEL_ID` (required)
    /// - `AWS_ACCESS_KEY_ID` (required)
    /// - `AWS_SECRET_ACCESS_KEY` (required)
    /// - `AWS_SESSION_TOKEN` (optional)
    ///
    /// # Errors
    /// Returns [`ProviderError::Config`] when a required variable is missing.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        let region = env::var("AWS_REGION")
            .or_else(|_| env::var("AWS_DEFAULT_REGION"))
            .map_err(|_| {
                ProviderError::Config(
                    "AWS_REGION or AWS_DEFAULT_REGION environment variable not set".to_string(),
                )
            })?;
        let model_id = env::var("BEDROCK_MODEL_ID").map_err(|_| {
            ProviderError::Config("BEDROCK_MODEL_ID environment variable not set".to_string())
        })?;
        let access_key = env::var("AWS_ACCESS_KEY_ID").map_err(|_| {
            ProviderError::Config("AWS_ACCESS_KEY_ID environment variable not set".to_string())
        })?;
        let secret_key = env::var("AWS_SECRET_ACCESS_KEY").map_err(|_| {
            ProviderError::Config("AWS_SECRET_ACCESS_KEY environment variable not set".to_string())
        })?;
        let session_token = env::var("AWS_SESSION_TOKEN")
            .ok()
            .filter(|token| !token.is_empty());

        Ok(Self {
            region,
            model_id,
            access_key: Some(access_key),
            secret_key: Some(secret_key),
            session_token,
            endpoint: None,
            temperature: None,
            max_tokens: None,
            prompt_cache: false,
            capabilities: None,
            capability_policy: CapabilityPolicy::default(),
            capability_enforcement: CapabilityEnforcement::default(),
            capability_observer: None,
        })
    }

    /// Sets the static AWS credentials.
    pub fn with_credentials(
        mut self,
        access_key: impl Into<String>,
        secret_key: impl Into<String>,
    ) -> Self {
        self.access_key = Some(access_key.into());
        self.secret_key = Some(secret_key.into());
        self
    }

    /// Sets the AWS session token for temporary credentials.
    pub fn with_session_token(mut self, token: impl Into<String>) -> Self {
        self.session_token = Some(token.into());
        self
    }

    /// Overrides the request endpoint base URL.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the maximum number of output tokens.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// AWS Bedrock Runtime chat client (Converse and ConverseStream APIs).
///
/// See the [module documentation](self) for the implemented surface,
/// including the event-stream framer used by `converse-stream`.
#[derive(Clone)]
pub struct BedrockChat {
    config: BedrockConfig,
    http: reqwest::Client,
    /// Tool definitions bound via [`BedrockChat::bind_tools`].
    tools: Option<Vec<ToolDefinition>>,
}

impl std::fmt::Debug for BedrockChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockChat")
            .field("config", &self.config)
            .field("tools", &self.tools)
            .finish_non_exhaustive()
    }
}

impl crate::sampling::SamplingOverride for BedrockChat {
    fn apply_sampling_overrides(&mut self, temperature: Option<f32>, max_tokens: Option<usize>) {
        if let Some(temperature) = temperature {
            self.config.temperature = Some(temperature);
        }
        if let Some(max_tokens) = max_tokens {
            self.config.max_tokens = Some(u32::try_from(max_tokens).unwrap_or(u32::MAX));
        }
    }
}

impl BedrockChat {
    /// Creates a client from `config`.
    pub fn new(config: BedrockConfig) -> Self {
        Self {
            config,
            http: reqwest::Client::new(),
            tools: None,
        }
    }

    /// Creates a client from environment variables.
    ///
    /// See [`BedrockConfig::from_env_result`] for the variables read.
    ///
    /// # Errors
    /// Returns [`ProviderError::Config`] when a required variable is missing.
    pub fn from_env_result() -> Result<Self, ProviderError> {
        Ok(Self::new(BedrockConfig::from_env_result()?))
    }

    /// Returns the bound model id.
    pub fn model_id(&self) -> &str {
        &self.config.model_id
    }

    /// Binds tool definitions for Converse `toolConfig`.
    ///
    /// Binding a tool named `structured_output` additionally forces
    /// `toolChoice` to that tool (used by
    /// [`BedrockChat::with_structured_output`]).
    pub fn bind_tools(&self, tools: Vec<ToolDefinition>) -> Self {
        Self {
            config: self.config.clone(),
            http: self.http.clone(),
            tools: Some(tools),
        }
    }

    /// Enables structured JSON output.
    ///
    /// The type's JSON Schema is bound as a forced `structured_output` tool;
    /// the response is parsed with [`lc_core::tools::StructuredOutput`], which
    /// accepts either plain JSON content or the tool-call arguments.
    pub fn with_structured_output<T: DeserializeOwned + JsonSchema>(
        &self,
    ) -> BedrockStructuredOutput<T> {
        let schema = serde_json::to_value(schemars::schema_for!(T))
            .unwrap_or_else(|_| json!({"type": "object", "properties": {}}));
        let tool = ToolDefinition::new("structured_output", "Return structured JSON output")
            .with_parameters(schema);
        BedrockStructuredOutput {
            chat: self.bind_tools(vec![tool]),
            _phantom: std::marker::PhantomData,
        }
    }

    /// Resolves the static credentials required for signing.
    fn credentials(&self) -> Result<AwsCredentials, BedrockError> {
        let access_key = self
            .config
            .access_key
            .as_deref()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::Auth(
                    "AWS access key is missing; set AWS_ACCESS_KEY_ID or BedrockConfig::with_credentials"
                        .to_string(),
                )
            })?;
        let secret_key = self
            .config
            .secret_key
            .as_deref()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| {
                BedrockError::Auth(
                    "AWS secret key is missing; set AWS_SECRET_ACCESS_KEY or BedrockConfig::with_credentials"
                        .to_string(),
                )
            })?;
        Ok(AwsCredentials {
            access_key: access_key.to_string(),
            secret_key: secret_key.to_string(),
            session_token: self
                .config
                .session_token
                .clone()
                .filter(|token| !token.is_empty()),
        })
    }

    /// Builds the Converse request URL.
    fn endpoint_url(&self) -> Result<reqwest::Url, BedrockError> {
        self.endpoint_url_for("converse")
    }

    /// Builds the `converse-stream` request URL.
    fn stream_endpoint_url(&self) -> Result<reqwest::Url, BedrockError> {
        self.endpoint_url_for("converse-stream")
    }

    /// Builds the URL for one Converse-family operation.
    ///
    /// An endpoint override that already ends in `/converse` or
    /// `/converse-stream` is treated as complete for `converse`; for
    /// `converse-stream` a trailing `/converse` is translated to
    /// `/converse-stream` so one override serves both paths.
    fn endpoint_url_for(&self, operation: &str) -> Result<reqwest::Url, BedrockError> {
        let url = match self.config.endpoint.as_deref() {
            Some(base) => {
                let base = base.trim_end_matches('/');
                if operation == "converse-stream" {
                    if base.ends_with("/converse-stream") {
                        base.to_string()
                    } else if let Some(stem) = base.strip_suffix("/converse") {
                        format!("{stem}/converse-stream")
                    } else {
                        format!(
                            "{base}/model/{}/{operation}",
                            encode_path_segment(&self.config.model_id)
                        )
                    }
                } else if base.ends_with("/converse") || base.ends_with("/converse-stream") {
                    base.to_string()
                } else {
                    format!(
                        "{base}/model/{}/{operation}",
                        encode_path_segment(&self.config.model_id)
                    )
                }
            }
            None => format!(
                "https://bedrock-runtime.{}.amazonaws.com/model/{}/{}",
                self.config.region,
                encode_path_segment(&self.config.model_id),
                operation
            ),
        };
        reqwest::Url::parse(&url).map_err(|error| {
            BedrockError::Config(format!("invalid Bedrock endpoint URL `{url}`: {error}"))
        })
    }

    /// Builds the Converse JSON request body (pure; unit-tested without I/O).
    #[allow(dead_code)]
    fn build_request_body(&self, messages: &[Message]) -> Result<Value, BedrockError> {
        self.build_request_body_with_decision(messages, None)
    }

    fn build_request_body_with_decision(
        &self,
        messages: &[Message],
        decision: Option<&CapabilityDecision>,
    ) -> Result<Value, BedrockError> {
        let mut system_blocks: Vec<Value> = Vec::new();
        let mut converse_messages: Vec<Value> = Vec::new();

        for message in messages {
            match &message.message_type {
                MessageType::System => {
                    let text = crate::media::message_text_projection(message);
                    if !text.is_empty() {
                        system_blocks.push(json!({"text": text}));
                    }
                }
                MessageType::Human => {
                    let blocks = user_content_blocks(message);
                    push_converse_message(&mut converse_messages, "user", blocks);
                }
                MessageType::AI => {
                    let blocks = assistant_content_blocks(message);
                    push_converse_message(&mut converse_messages, "assistant", blocks);
                }
                MessageType::Tool { tool_call_id } => {
                    let blocks = tool_result_blocks(message, tool_call_id);
                    push_converse_message(&mut converse_messages, "user", blocks);
                }
            }
        }

        if converse_messages.is_empty() {
            return Err(BedrockError::Config(
                "at least one non-system message is required for Bedrock Converse".to_string(),
            ));
        }

        if self.config.prompt_cache && decision.is_none_or(|decision| decision.prompt_cache) {
            system_blocks.push(json!({"cachePoint": {"type": "default"}}));
        }

        let mut body = json!({ "messages": converse_messages });
        if !system_blocks.is_empty() {
            body["system"] = Value::Array(system_blocks);
        }

        let mut inference_config = serde_json::Map::new();
        if let Some(temperature) = self.config.temperature {
            inference_config.insert("temperature".to_string(), json!(temperature));
        }
        if let Some(max_tokens) = self.config.max_tokens {
            inference_config.insert("maxTokens".to_string(), json!(max_tokens));
        }
        if !inference_config.is_empty() {
            body["inferenceConfig"] = Value::Object(inference_config);
        }

        if decision.is_none_or(|decision| decision.native_tools) {
            if let Some(tools) = &self.tools {
                let tool_specs: Vec<Value> = tools
                    .iter()
                    .map(|tool| {
                        let schema = tool
                            .function
                            .parameters
                            .clone()
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                        let mut spec = json!({
                            "name": tool.function.name,
                            "inputSchema": {"json": schema},
                        });
                        if let Some(description) = &tool.function.description {
                            spec["description"] = json!(description);
                        }
                        json!({"toolSpec": spec})
                    })
                    .collect();
                let mut tool_config = json!({"tools": tool_specs});
                if tools
                    .iter()
                    .any(|tool| tool.function.name == "structured_output")
                {
                    tool_config["toolChoice"] = json!({"tool": {"name": "structured_output"}});
                }
                body["toolConfig"] = tool_config;
            }
        }

        Ok(body)
    }

    /// Performs one non-streaming Converse call.
    /// Capabilities this request needs.
    fn requested_capabilities(&self, messages: &[Message]) -> Vec<Capability> {
        let mut requested = Vec::new();
        if self.tools.is_some() {
            requested.push(Capability::Tools);
        }
        if self.config.prompt_cache {
            requested.push(Capability::PromptCache);
        }
        if messages.iter().any(crate::capability::message_has_image) {
            requested.push(Capability::Vision);
        }
        if messages.iter().any(crate::capability::message_has_audio) {
            requested.push(Capability::Audio);
        }
        requested
    }

    /// Resolves capabilities and applies message-level fallbacks.
    fn prepare_request(
        &self,
        messages: Vec<Message>,
        stream: bool,
    ) -> Result<crate::capability::Prepared, BedrockError> {
        let mut requested = self.requested_capabilities(&messages);
        if stream {
            requested.push(Capability::Streaming);
        }
        let gate = crate::capability::CapabilityGate {
            provider: "bedrock",
            model: &self.config.model_id,
            capabilities: self.config.capabilities,
            enforcement: self.config.capability_enforcement,
            policy: &self.config.capability_policy,
            observer: self.config.capability_observer.as_ref(),
        };
        crate::capability::prepare(&gate, messages, requested, None).map_err(BedrockError::Config)
    }

    async fn chat_internal(&self, messages: &[Message]) -> Result<LLMResult, BedrockError> {
        let prepared = self.prepare_request(messages.to_vec(), false)?;
        self.chat_prepared(prepared.messages, prepared.decision)
            .await
    }

    async fn chat_prepared(
        &self,
        messages: Vec<Message>,
        decision: Option<CapabilityDecision>,
    ) -> Result<LLMResult, BedrockError> {
        let body = self.build_request_body_with_decision(&messages, decision.as_ref())?;
        let body_bytes = serde_json::to_vec(&body).map_err(|error| {
            BedrockError::Parse(format!("failed to encode request body: {error}"))
        })?;

        let credentials = self.credentials()?;
        let url = self.endpoint_url()?;
        let host = host_header(&url)?;
        let canonical_query = canonicalize_query(url.query().unwrap_or(""));
        let amz_date = aws_timestamp_now();
        let extra_headers = [("content-type", "application/json")];

        let signature = sigv4_sign(&SigV4RequestParts {
            method: "POST",
            host: &host,
            canonical_uri: url.path(),
            canonical_query: &canonical_query,
            extra_headers: &extra_headers,
            payload: &body_bytes,
            amz_date: &amz_date,
            credentials: &credentials,
            region: &self.config.region,
            service: BEDROCK_SERVICE,
        });

        let mut request = self
            .http
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::HOST, host.as_str())
            .header("x-amz-date", signature.amz_date.as_str())
            .header(
                reqwest::header::AUTHORIZATION,
                signature.authorization.as_str(),
            );
        if let Some(token) = credentials.session_token.as_deref() {
            request = request.header("x-amz-security-token", token);
        }

        let response = request
            .body(body_bytes)
            .send()
            .await
            .map_err(|error| BedrockError::Transport(error.to_string()))?;

        let status = response.status();
        let response_body = response
            .text()
            .await
            .map_err(|error| BedrockError::Transport(error.to_string()))?;

        if !status.is_success() {
            return Err(BedrockError::Http {
                status: status.as_u16(),
                body: response_body,
            });
        }

        parse_converse_response(&response_body, &self.config.model_id)
    }

    /// Opens a `converse-stream` call and returns the decoded chunk stream.
    ///
    /// The HTTP response is consumed on a background task that feeds the raw
    /// bytes through [`EventStreamFramer`] and maps each event with
    /// [`BedrockStreamState`]. The returned stream yields one item per mapped
    /// event; callbacks are layered on by `stream_chat`, not here.
    async fn stream_internal(
        &self,
        messages: &[Message],
        cancel: Option<lc_core::runnables::CancellationToken>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, BedrockError>> + Send>>, BedrockError>
    {
        let prepared = self.prepare_request(messages.to_vec(), true)?;

        if !prepared.streaming(true) {
            let result = self
                .chat_prepared(prepared.messages, prepared.decision.clone())
                .await?;
            return Ok(crate::capability::single_chunk_stream(result));
        }

        let body =
            self.build_request_body_with_decision(&prepared.messages, prepared.decision.as_ref())?;
        let body_bytes = serde_json::to_vec(&body).map_err(|error| {
            BedrockError::Parse(format!("failed to encode request body: {error}"))
        })?;

        let credentials = self.credentials()?;
        let url = self.stream_endpoint_url()?;
        let host = host_header(&url)?;
        let canonical_query = canonicalize_query(url.query().unwrap_or(""));
        let amz_date = aws_timestamp_now();
        let extra_headers = [
            ("accept", STREAM_ACCEPT),
            ("content-type", "application/json"),
        ];

        let signature = sigv4_sign(&SigV4RequestParts {
            method: "POST",
            host: &host,
            canonical_uri: url.path(),
            canonical_query: &canonical_query,
            extra_headers: &extra_headers,
            payload: &body_bytes,
            amz_date: &amz_date,
            credentials: &credentials,
            region: &self.config.region,
            service: BEDROCK_SERVICE,
        });

        let mut request = self
            .http
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, STREAM_ACCEPT)
            .header(reqwest::header::HOST, host.as_str())
            .header("x-amz-date", signature.amz_date.as_str())
            .header(
                reqwest::header::AUTHORIZATION,
                signature.authorization.as_str(),
            );
        if let Some(token) = credentials.session_token.as_deref() {
            request = request.header("x-amz-security-token", token);
        }

        let response = request
            .body(body_bytes)
            .send()
            .await
            .map_err(|error| BedrockError::Transport(error.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let response_body = response.text().await.unwrap_or_default();
            return Err(BedrockError::Http {
                status: status.as_u16(),
                body: response_body,
            });
        }

        let (sender, receiver) = tokio::sync::mpsc::channel(64);
        tokio::spawn(run_event_stream(response.bytes_stream(), cancel, sender));

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(
            receiver,
        )))
    }
}

/// Reads the raw response bytes, decodes event-stream frames, and forwards the
/// mapped chunks.
///
/// Every read is raced against `cancel`; on cancellation, transport error, or
/// framing error the task stops, drops the connection, and closes the channel.
async fn run_event_stream<S, B, E>(
    byte_stream: S,
    cancel: Option<lc_core::runnables::CancellationToken>,
    sender: tokio::sync::mpsc::Sender<Result<StreamChunk, BedrockError>>,
) where
    S: Stream<Item = Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send,
    E: std::fmt::Display + Send,
{
    use futures_util::StreamExt;

    let mut byte_stream = Box::pin(byte_stream);
    let mut framer = EventStreamFramer::new();
    let mut state = BedrockStreamState::default();

    loop {
        let next = if let Some(token) = cancel.as_ref() {
            tokio::select! {
                _ = token.cancelled() => return,
                next = byte_stream.next() => next,
            }
        } else {
            byte_stream.next().await
        };

        let Some(raw) = next else { break };
        let bytes = match raw {
            Ok(bytes) => bytes,
            Err(error) => {
                let _ = sender
                    .send(Err(BedrockError::Transport(error.to_string())))
                    .await;
                return;
            }
        };

        let frames = match framer.push(bytes.as_ref()) {
            Ok(frames) => frames,
            Err(error) => {
                let _ = sender.send(Err(error)).await;
                return;
            }
        };

        for frame in frames {
            let chunks = match state.handle_frame(&frame) {
                Ok(chunks) => chunks,
                Err(error) => {
                    let _ = sender.send(Err(error)).await;
                    return;
                }
            };
            for chunk in chunks {
                if sender.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }
    }

    // A truncated body can end mid-frame: the framer then still holds bytes
    // that never formed a complete event.
    let pending = framer.pending_bytes();
    if pending > 0 {
        let _ = sender
            .send(Err(BedrockError::Stream(format!(
                "Bedrock event stream ended with {pending} undecoded byte(s); the response is truncated"
            ))))
            .await;
        return;
    }

    // `messageStop` is the terminal event. A clean EOF before it (including in
    // the middle of a tool-use block) is a truncated response, so fail instead
    // of flushing a partial tool call with fabricated `{}` arguments.
    match state.finish() {
        Ok(chunks) => {
            for chunk in chunks {
                if sender.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }
        Err(error) => {
            let _ = sender.send(Err(error)).await;
        }
    }
}

/// A typed structured-output call bound to [`BedrockChat`].
pub struct BedrockStructuredOutput<T: DeserializeOwned + JsonSchema> {
    chat: BedrockChat,
    _phantom: std::marker::PhantomData<T>,
}

impl<T: DeserializeOwned + JsonSchema> BedrockStructuredOutput<T> {
    /// Runs the chat call and parses the reply into `T`.
    ///
    /// # Errors
    /// Propagates transport/HTTP/parse errors, and fails with
    /// [`BedrockError::Parse`] when the reply is not valid JSON for `T`.
    pub async fn invoke(&self, messages: Vec<Message>) -> Result<T, BedrockError> {
        let result = self.chat.chat(messages, None).await?;
        lc_core::tools::StructuredOutput::<T>::new(result)
            .parse()
            .map_err(|error| BedrockError::Parse(error.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Message -> Converse content mapping
// ---------------------------------------------------------------------------

/// Appends `blocks` under `role`, merging into the previous message when the
/// role repeats.
///
/// Bedrock expects an alternating user/assistant conversation, and all
/// `toolResult` blocks answering one assistant turn must live in a single user
/// message. Merging consecutive same-role turns produces both properties.
fn push_converse_message(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(content) = last.get_mut("content").and_then(Value::as_array_mut) {
                content.extend(blocks);
                return;
            }
        }
    }
    messages.push(json!({"role": role, "content": blocks}));
}

/// Builds the content blocks of a user turn.
fn user_content_blocks(message: &Message) -> Vec<Value> {
    if !message.content_parts.is_empty() {
        return message
            .content_parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => json!({"text": text}),
                ContentPart::Image { image } => image_block_or_marker(&image.url, "image"),
                ContentPart::File { file } => document_block_or_marker(file),
                ContentPart::ToolResult {
                    tool_use_id,
                    content,
                } => tool_result_block(tool_use_id, content),
                other => unsupported_part_marker(other, "user"),
            })
            .collect();
    }

    let mut blocks = Vec::new();
    if !message.content.is_empty() {
        blocks.push(json!({"text": message.content}));
    }
    for image in &message.images {
        blocks.push(image_block_or_marker(&image.url, "image"));
    }
    for audio in &message.audio {
        blocks.push(unsupported_media_marker("audio", &audio.url));
    }
    for video in &message.videos {
        blocks.push(unsupported_media_marker("video", &video.url));
    }
    for file in &message.files {
        blocks.push(document_block_or_marker(file));
    }
    if blocks.is_empty() {
        blocks.push(json!({"text": ""}));
    }
    blocks
}

/// Builds the content blocks of an assistant turn.
fn assistant_content_blocks(message: &Message) -> Vec<Value> {
    if !message.content_parts.is_empty() {
        return message
            .content_parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => json!({"text": text}),
                ContentPart::ToolUse { id, name, input } => tool_use_block(id, name, input),
                ContentPart::Thinking { text, .. } => json!({
                    "reasoningContent": {"reasoningText": {"text": text}},
                }),
                other => unsupported_part_marker(other, "assistant"),
            })
            .collect();
    }

    let mut blocks = Vec::new();
    if !message.content.is_empty() {
        blocks.push(json!({"text": message.content}));
    }
    // Replayable thinking lives on `ContentPart::Thinking`; `Message` has no
    // top-level thinking field, so the legacy parallel-vector path has none.
    if let Some(tool_calls) = &message.tool_calls {
        for call in tool_calls {
            blocks.push(tool_use_block(
                &call.id,
                &call.function.name,
                &tool_arguments_value(&call.function.arguments),
            ));
        }
    }
    if blocks.is_empty() {
        blocks.push(json!({"text": ""}));
    }
    blocks
}

/// Builds the content blocks of a tool-result turn.
fn tool_result_blocks(message: &Message, fallback_id: &str) -> Vec<Value> {
    if !message.content_parts.is_empty() {
        let blocks: Vec<Value> = message
            .content_parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolResult {
                    tool_use_id,
                    content,
                } => Some(tool_result_block(tool_use_id, content)),
                _ => None,
            })
            .collect();
        if !blocks.is_empty() {
            return blocks;
        }
    }
    vec![tool_result_block(fallback_id, &message.content)]
}

/// One `toolResult` content block.
fn tool_result_block(tool_use_id: &str, content: &str) -> Value {
    json!({
        "toolResult": {
            "toolUseId": tool_use_id,
            "content": [{"text": content}],
        }
    })
}

/// One `toolUse` content block.
fn tool_use_block(id: &str, name: &str, input: &Value) -> Value {
    json!({
        "toolUse": {
            "toolUseId": id,
            "name": name,
            "input": input,
        }
    })
}

/// Converts a JSON-encoded tool argument string into the object Converse
/// expects. A malformed payload is preserved under an `__raw` key rather than
/// being discarded.
fn tool_arguments_value(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(other) => json!({ "value": other }),
        Err(_) => json!({ "__raw": arguments }),
    }
}

/// Emits an image block for a base64 data URI or an `s3://` URI, otherwise a
/// deterministic text marker.
///
/// Converse does not fetch arbitrary `https://` image URLs, so those cannot be
/// mapped natively.
fn image_block_or_marker(url: &str, kind: &str) -> Value {
    if let Some(block) = image_block(url) {
        return block;
    }
    unsupported_media_marker(kind, url)
}

fn image_block(url: &str) -> Option<Value> {
    if let Some((mime, data)) = crate::media::data_uri_parts(url) {
        let format = bedrock_image_format(mime)?;
        return Some(json!({
            "image": {"format": format, "source": {"bytes": data}},
        }));
    }
    if url.starts_with("s3://") {
        let mime = crate::media::mime_from_extension(url)?;
        let format = bedrock_image_format(mime)?;
        return Some(json!({
            "image": {"format": format, "source": {"s3Location": {"uri": url}}},
        }));
    }
    None
}

/// Emits a Converse `document` block, or a deterministic text marker when the
/// attachment cannot be expressed.
fn document_block_or_marker(file: &FileContent) -> Value {
    if let Some(block) = document_block(file) {
        return block;
    }
    unsupported_media_marker("file", &file.url)
}

fn document_block(file: &FileContent) -> Option<Value> {
    let mime = file
        .mime_type
        .as_deref()
        .or_else(|| crate::media::data_uri_parts(&file.url).map(|(mime, _)| mime))
        .or_else(|| crate::media::mime_from_extension(&file.url))?;
    let format = bedrock_document_format(mime)?;
    let name = file
        .name
        .clone()
        .unwrap_or_else(|| crate::media::filename_from_url(&file.url, "document"));
    let source = if let Some((_, data)) = crate::media::data_uri_parts(&file.url) {
        json!({"bytes": data})
    } else if file.url.starts_with("s3://") {
        json!({"s3Location": {"uri": file.url}})
    } else {
        return None;
    };
    Some(json!({
        "document": {"format": format, "name": name, "source": source},
    }))
}

/// Deterministic marker used when a media part has no Converse representation.
fn unsupported_media_marker(kind: &str, url: &str) -> Value {
    json!({"text": format!("[unsupported {kind} attachment: {url}]")})
}

/// Deterministic marker for non-media parts that cannot appear in the given
/// turn's content.
fn unsupported_part_marker(part: &ContentPart, role: &str) -> Value {
    json!({
        "text": format!(
            "[unsupported {role} content part: {}]",
            crate::media::content_part_text_fallback(part)
        ),
    })
}

/// Maps an image MIME type to a Converse `format` value.
fn bedrock_image_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => return None,
    })
}

/// Maps a document MIME type to a Converse `document.format` value.
fn bedrock_document_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "application/pdf" => "pdf",
        "text/csv" => "csv",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "text/html" => "html",
        "text/plain" => "txt",
        "text/markdown" => "md",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Response parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ConverseResponse {
    #[serde(default)]
    output: Option<ConverseOutput>,
    #[serde(rename = "stopReason", default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<ConverseUsage>,
}

#[derive(Debug, Deserialize)]
struct ConverseOutput {
    #[serde(default)]
    message: Option<ConverseMessage>,
}

#[derive(Debug, Deserialize)]
struct ConverseMessage {
    #[serde(default)]
    content: Vec<ConverseContentBlock>,
}

#[derive(Debug, Deserialize)]
struct ConverseContentBlock {
    #[serde(default)]
    text: Option<String>,
    #[serde(rename = "toolUse", default)]
    tool_use: Option<ConverseToolUse>,
    #[serde(rename = "reasoningContent", default)]
    reasoning_content: Option<ConverseReasoningContent>,
}

#[derive(Debug, Deserialize)]
struct ConverseToolUse {
    #[serde(rename = "toolUseId")]
    tool_use_id: String,
    name: String,
    #[serde(default)]
    input: Value,
}

#[derive(Debug, Deserialize)]
struct ConverseReasoningContent {
    #[serde(rename = "reasoningText", default)]
    reasoning_text: Option<ConverseReasoningText>,
}

#[derive(Debug, Deserialize)]
struct ConverseReasoningText {
    text: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ConverseUsage {
    #[serde(rename = "inputTokens", default)]
    input_tokens: usize,
    #[serde(rename = "outputTokens", default)]
    output_tokens: usize,
    #[serde(rename = "totalTokens", default)]
    total_tokens: usize,
}

/// Parses a Converse response body into the provider-neutral result.
fn parse_converse_response(body: &str, model_id: &str) -> Result<LLMResult, BedrockError> {
    let parsed: ConverseResponse = serde_json::from_str(body).map_err(|error| {
        BedrockError::Parse(format!("invalid Bedrock Converse response: {error}"))
    })?;

    let mut content = String::new();
    let mut thinking_content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    if let Some(message) = parsed.output.and_then(|output| output.message) {
        for block in message.content {
            if let Some(text) = block.text {
                content.push_str(&text);
            }
            if let Some(tool_use) = block.tool_use {
                tool_calls.push(ToolCall {
                    id: tool_use.tool_use_id,
                    tool_type: "function".to_string(),
                    server_executed: false,
                    function: FunctionCall {
                        name: tool_use.name,
                        arguments: tool_use.input.to_string(),
                    },
                });
            }
            if let Some(reasoning) = block.reasoning_content {
                if let Some(text) = reasoning.reasoning_text {
                    thinking_content.push_str(&text.text);
                }
            }
        }
    }

    let token_usage = parsed.usage.map(|usage| {
        let total_tokens = if usage.total_tokens == 0 {
            usage.input_tokens + usage.output_tokens
        } else {
            usage.total_tokens
        };
        TokenUsage {
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
            total_tokens,
            ..TokenUsage::default()
        }
    });

    Ok(LLMResult {
        content,
        model: model_id.to_string(),
        token_usage,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        thinking_content: (!thinking_content.is_empty()).then_some(thinking_content),
        finish_reason: parsed.stop_reason,
    })
}

// ---------------------------------------------------------------------------
// AWS event-stream framing
// ---------------------------------------------------------------------------
//
// Wire layout of one message (all integers big-endian):
//
//   prelude:  total_len u32 | headers_len u32 | prelude_crc u32
//   headers:  repeated { name_len u8, name, value_type u8, value }
//   payload:  `total_len - 12 - headers_len - 4` bytes (JSON for Bedrock)
//   crc:      message_crc u32
//
// The CRCs are deliberately not validated: they only detect corruption that
// TLS already covers, and checking them would add a CRC-32 dependency. The
// length fields are still validated so a corrupt frame fails fast instead of
// driving an unbounded allocation.

/// One decoded header value, per the event-stream specification.
#[derive(Debug, Clone, PartialEq, Eq)]
enum EventStreamHeaderValue {
    /// Header type 0 / 1.
    Bool(bool),
    /// Header type 2.
    Byte(i8),
    /// Header type 3.
    Short(i16),
    /// Header type 4.
    Integer(i32),
    /// Header type 5.
    Long(i64),
    /// Header type 6.
    ByteArray(Vec<u8>),
    /// Header type 7.
    String(String),
    /// Header type 8 (milliseconds since the Unix epoch).
    Timestamp(i64),
    /// Header type 9.
    Uuid([u8; 16]),
}

/// One decoded event-stream message.
#[derive(Debug, Clone, PartialEq, Eq)]
struct EventStreamFrame {
    headers: std::collections::BTreeMap<String, EventStreamHeaderValue>,
    payload: Vec<u8>,
}

impl EventStreamFrame {
    /// Returns a string-typed header.
    fn header_str(&self, name: &str) -> Option<&str> {
        match self.headers.get(name) {
            Some(EventStreamHeaderValue::String(value)) => Some(value.as_str()),
            _ => None,
        }
    }

    /// `:message-type` — `"event"`, `"exception"`, or `"error"`.
    fn message_type(&self) -> Option<&str> {
        self.header_str(":message-type")
    }

    /// `:event-type` — the Bedrock event name (`messageStart`, ...).
    fn event_type(&self) -> Option<&str> {
        self.header_str(":event-type")
    }

    /// `:exception-type` — the modeled error name on exception messages.
    fn exception_type(&self) -> Option<&str> {
        self.header_str(":exception-type")
    }
}

/// Buffers raw bytes and yields every complete event-stream frame.
#[derive(Debug, Default)]
struct EventStreamFramer {
    buffer: Vec<u8>,
}

impl EventStreamFramer {
    fn new() -> Self {
        Self::default()
    }

    /// Appends `bytes` and drains all complete frames.
    ///
    /// # Errors
    /// [`BedrockError::Stream`] when the declared lengths are impossible or a
    /// header is truncated. Framing cannot be resynchronised after that, so
    /// the caller must abort the stream.
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<EventStreamFrame>, BedrockError> {
        self.buffer.extend_from_slice(bytes);
        let mut frames = Vec::new();
        while let Some((frame, consumed)) = parse_event_stream_frame(&self.buffer)? {
            frames.push(frame);
            self.buffer.drain(..consumed);
        }
        Ok(frames)
    }

    /// Bytes buffered that do not yet form a complete frame.
    ///
    /// Non-zero at EOF means the body ended mid-frame, which the caller must
    /// treat as a truncated response rather than a clean completion.
    fn pending_bytes(&self) -> usize {
        self.buffer.len()
    }
}

/// Parses the first frame out of `buffer`.
///
/// Returns `Ok(None)` when more bytes are needed; the caller keeps buffering.
fn parse_event_stream_frame(
    buffer: &[u8],
) -> Result<Option<(EventStreamFrame, usize)>, BedrockError> {
    if buffer.len() < EVENT_STREAM_PRELUDE_LEN {
        return Ok(None);
    }

    let total_len = read_u32_be(buffer, 0)? as usize;
    let headers_len = read_u32_be(buffer, 4)? as usize;
    // `prelude_crc` at offset 8 is read-and-ignored.

    if !(EVENT_STREAM_MIN_FRAME_LEN..=EVENT_STREAM_MAX_FRAME_LEN).contains(&total_len) {
        return Err(BedrockError::Stream(format!(
            "invalid event-stream frame length {total_len}"
        )));
    }
    if headers_len > total_len - EVENT_STREAM_MIN_FRAME_LEN {
        return Err(BedrockError::Stream(format!(
            "event-stream headers length {headers_len} exceeds frame length {total_len}"
        )));
    }
    if buffer.len() < total_len {
        return Ok(None);
    }

    let payload_start = EVENT_STREAM_PRELUDE_LEN + headers_len;
    let payload_end = total_len - EVENT_STREAM_MESSAGE_CRC_LEN;
    let headers = parse_event_stream_headers(&buffer[EVENT_STREAM_PRELUDE_LEN..payload_start])?;
    let payload = buffer[payload_start..payload_end].to_vec();

    Ok(Some((EventStreamFrame { headers, payload }, total_len)))
}

/// Decodes the concatenated headers section of one frame.
fn parse_event_stream_headers(
    bytes: &[u8],
) -> Result<std::collections::BTreeMap<String, EventStreamHeaderValue>, BedrockError> {
    let mut headers = std::collections::BTreeMap::new();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        let name_len = bytes[cursor] as usize;
        cursor += 1;
        let name = take_bytes(bytes, cursor, name_len, "header name")?;
        cursor += name_len;
        let name = std::str::from_utf8(name)
            .map_err(|error| BedrockError::Stream(format!("invalid header name: {error}")))?
            .to_string();

        let type_byte = take_bytes(bytes, cursor, 1, "header type")?[0];
        cursor += 1;

        let (value, consumed) = parse_header_value(bytes, cursor, type_byte)?;
        cursor += consumed;
        headers.insert(name, value);
    }

    Ok(headers)
}

/// Decodes one header value starting at `cursor`, returning it and the number
/// of bytes consumed.
fn parse_header_value(
    bytes: &[u8],
    cursor: usize,
    type_byte: u8,
) -> Result<(EventStreamHeaderValue, usize), BedrockError> {
    match type_byte {
        0 => Ok((EventStreamHeaderValue::Bool(true), 0)),
        1 => Ok((EventStreamHeaderValue::Bool(false), 0)),
        2 => {
            let raw = take_bytes(bytes, cursor, 1, "byte header")?;
            Ok((EventStreamHeaderValue::Byte(raw[0] as i8), 1))
        }
        3 => {
            let raw = take_bytes(bytes, cursor, 2, "short header")?;
            Ok((
                EventStreamHeaderValue::Short(i16::from_be_bytes([raw[0], raw[1]])),
                2,
            ))
        }
        4 => {
            let raw = take_bytes(bytes, cursor, 4, "integer header")?;
            Ok((
                EventStreamHeaderValue::Integer(i32::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3],
                ])),
                4,
            ))
        }
        5 => {
            let raw = take_bytes(bytes, cursor, 8, "long header")?;
            Ok((
                EventStreamHeaderValue::Long(i64::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ])),
                8,
            ))
        }
        6 => {
            let raw = take_bytes(bytes, cursor, 2, "byte-array header length")?;
            let len = u16::from_be_bytes([raw[0], raw[1]]) as usize;
            let value = take_bytes(bytes, cursor + 2, len, "byte-array header")?;
            Ok((EventStreamHeaderValue::ByteArray(value.to_vec()), 2 + len))
        }
        7 => {
            let raw = take_bytes(bytes, cursor, 2, "string header length")?;
            let len = u16::from_be_bytes([raw[0], raw[1]]) as usize;
            let value = take_bytes(bytes, cursor + 2, len, "string header")?;
            let value = std::str::from_utf8(value)
                .map_err(|error| BedrockError::Stream(format!("invalid string header: {error}")))?;
            Ok((EventStreamHeaderValue::String(value.to_string()), 2 + len))
        }
        8 => {
            let raw = take_bytes(bytes, cursor, 8, "timestamp header")?;
            Ok((
                EventStreamHeaderValue::Timestamp(i64::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ])),
                8,
            ))
        }
        9 => {
            let raw = take_bytes(bytes, cursor, 16, "uuid header")?;
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(raw);
            Ok((EventStreamHeaderValue::Uuid(uuid), 16))
        }
        other => Err(BedrockError::Stream(format!(
            "unknown event-stream header type {other}"
        ))),
    }
}

/// Reads a big-endian `u32` at `offset` (the caller has bounds-checked the
/// prelude already).
fn read_u32_be(bytes: &[u8], offset: usize) -> Result<u32, BedrockError> {
    let raw = take_bytes(bytes, offset, 4, "prelude field")?;
    Ok(u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

/// Bounds-checked sub-slice.
fn take_bytes<'a>(
    bytes: &'a [u8],
    offset: usize,
    len: usize,
    what: &str,
) -> Result<&'a [u8], BedrockError> {
    bytes.get(offset..offset + len).ok_or_else(|| {
        BedrockError::Stream(format!(
            "truncated event-stream {what} (need {len} bytes at offset {offset}, have {})",
            bytes.len()
        ))
    })
}

// ---------------------------------------------------------------------------
// Stream event -> StreamChunk mapping
// ---------------------------------------------------------------------------

/// A tool call being assembled across `contentBlockStart` / deltas.
#[derive(Debug, Default, Clone)]
struct PendingToolUse {
    tool_use_id: String,
    name: String,
    input: String,
}

impl PendingToolUse {
    /// Converts the accumulator into a chunk carrying one complete tool call.
    ///
    /// Returns `None` when neither an id nor a name was ever seen, which means
    /// the block was not a tool-use block.
    fn into_chunk(self) -> Option<StreamChunk> {
        if self.tool_use_id.is_empty() && self.name.is_empty() {
            return None;
        }
        let arguments = if self.input.is_empty() {
            "{}".to_string()
        } else {
            self.input
        };
        Some(StreamChunk {
            text: String::new(),
            thinking_content: None,
            token_usage: None,
            tool_calls: Some(vec![ToolCall {
                id: self.tool_use_id,
                tool_type: "function".to_string(),
                server_executed: false,
                function: FunctionCall {
                    name: self.name,
                    arguments,
                },
            }]),
            finish_reason: None,
        })
    }
}

/// Payload of one `converse-stream` event.
///
/// A single permissive struct covers every event shape: all fields are
/// optional, so unknown/extra fields and absent members are both tolerated.
/// `usage` has the same shape as the non-streaming [`ConverseUsage`].
#[derive(Debug, Default, Deserialize)]
struct StreamEventPayload {
    #[serde(rename = "contentBlockIndex", default)]
    content_block_index: Option<usize>,
    #[serde(default)]
    delta: Option<StreamDelta>,
    #[serde(default)]
    start: Option<StreamStart>,
    #[serde(rename = "stopReason", default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<ConverseUsage>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamDelta {
    #[serde(default)]
    text: Option<String>,
    #[serde(rename = "toolUse", default)]
    tool_use: Option<StreamToolUseDelta>,
    #[serde(rename = "reasoningContent", default)]
    reasoning_content: Option<StreamReasoningDelta>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamStart {
    #[serde(rename = "toolUse", default)]
    tool_use: Option<StreamToolUseStart>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamToolUseStart {
    #[serde(rename = "toolUseId", default)]
    tool_use_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamToolUseDelta {
    #[serde(default)]
    input: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamReasoningDelta {
    #[serde(default)]
    text: Option<String>,
}

/// Maps `converse-stream` events onto provider-neutral [`StreamChunk`]s.
#[derive(Debug, Default)]
struct BedrockStreamState {
    /// Content-block index -> tool call being assembled.
    tool_uses: std::collections::BTreeMap<usize, PendingToolUse>,
    /// Set once the terminal `messageStop` event has been observed.
    message_stopped: bool,
}

impl BedrockStreamState {
    /// Maps one frame onto zero or more chunks.
    ///
    /// Recognised events: `messageStart`, `contentBlockStart`,
    /// `contentBlockDelta`, `contentBlockStop`, `messageStop`, `metadata`.
    /// Exception messages become [`BedrockError::Stream`]; unknown event types
    /// are logged at debug level and ignored.
    fn handle_frame(&mut self, frame: &EventStreamFrame) -> Result<Vec<StreamChunk>, BedrockError> {
        let message_type = frame.message_type().unwrap_or("event");
        if message_type != "event" {
            let kind = frame
                .exception_type()
                .or_else(|| frame.event_type())
                .unwrap_or(message_type);
            return Err(BedrockError::Stream(format!(
                "Bedrock stream {message_type} `{kind}`: {}",
                String::from_utf8_lossy(&frame.payload)
            )));
        }

        let Some(event_type) = frame.event_type() else {
            log::debug!("Ignoring Bedrock stream frame without an :event-type header");
            return Ok(Vec::new());
        };

        if event_type == "messageStart" {
            return Ok(Vec::new());
        }

        let payload: StreamEventPayload = if frame.payload.is_empty() {
            StreamEventPayload::default()
        } else {
            serde_json::from_slice(&frame.payload).map_err(|error| {
                BedrockError::Stream(format!(
                    "invalid Bedrock stream event `{event_type}` payload: {error}"
                ))
            })?
        };

        let chunks = match event_type {
            "contentBlockStart" => {
                self.handle_content_block_start(&payload);
                Vec::new()
            }
            "contentBlockDelta" => self.handle_content_block_delta(&payload),
            "contentBlockStop" => self.handle_content_block_stop(&payload),
            "messageStop" => self.handle_message_stop(&payload),
            "metadata" => Self::handle_metadata(&payload),
            other => {
                log::debug!("Ignoring unknown Bedrock stream event `{other}`");
                Vec::new()
            }
        };

        Ok(chunks)
    }

    fn handle_content_block_start(&mut self, payload: &StreamEventPayload) {
        let Some(tool_use) = payload
            .start
            .as_ref()
            .and_then(|start| start.tool_use.as_ref())
        else {
            return;
        };
        let index = payload.content_block_index.unwrap_or(0);
        self.tool_uses.insert(
            index,
            PendingToolUse {
                tool_use_id: tool_use.tool_use_id.clone().unwrap_or_default(),
                name: tool_use.name.clone().unwrap_or_default(),
                input: String::new(),
            },
        );
    }

    fn handle_content_block_delta(&mut self, payload: &StreamEventPayload) -> Vec<StreamChunk> {
        let Some(delta) = payload.delta.as_ref() else {
            return Vec::new();
        };

        let mut chunks = Vec::new();
        if let Some(text) = delta.text.as_deref().filter(|text| !text.is_empty()) {
            chunks.push(StreamChunk::new(text));
        }
        if let Some(thinking) = delta
            .reasoning_content
            .as_ref()
            .and_then(|reasoning| reasoning.text.as_deref())
            .filter(|text| !text.is_empty())
        {
            chunks.push(StreamChunk {
                thinking_content: Some(thinking.to_string()),
                ..StreamChunk::default()
            });
        }
        if let Some(input) = delta
            .tool_use
            .as_ref()
            .and_then(|tool_use| tool_use.input.as_deref())
        {
            let index = payload.content_block_index.unwrap_or(0);
            self.tool_uses
                .entry(index)
                .or_default()
                .input
                .push_str(input);
        }

        chunks
    }

    fn handle_content_block_stop(&mut self, payload: &StreamEventPayload) -> Vec<StreamChunk> {
        let Some(tool_use) = self.take_tool_use(payload.content_block_index.unwrap_or(0)) else {
            return Vec::new();
        };
        tool_use.into_chunk().into_iter().collect()
    }

    fn handle_message_stop(&mut self, payload: &StreamEventPayload) -> Vec<StreamChunk> {
        self.message_stopped = true;
        let mut chunks: Vec<StreamChunk> = self.flush_tool_uses();
        if let Some(reason) = &payload.stop_reason {
            chunks.push(StreamChunk {
                finish_reason: Some(reason.clone()),
                ..StreamChunk::default()
            });
        }
        chunks
    }

    fn handle_metadata(payload: &StreamEventPayload) -> Vec<StreamChunk> {
        let Some(usage) = payload.usage.clone() else {
            return Vec::new();
        };
        vec![StreamChunk {
            token_usage: Some(converse_token_usage(usage)),
            ..StreamChunk::default()
        }]
    }

    /// Validates that the stream reached its terminal event.
    ///
    /// A clean EOF before `messageStop` is a truncated response, not a
    /// successful completion: flushing the open tool calls here would hand
    /// callers a tool call with incomplete (or `{}` defaulted) arguments.
    fn finish(&mut self) -> Result<Vec<StreamChunk>, BedrockError> {
        if !self.message_stopped {
            return Err(BedrockError::Stream(
                "Bedrock event stream ended before `messageStop`; the response is truncated"
                    .to_string(),
            ));
        }
        Ok(self.flush_tool_uses())
    }

    fn take_tool_use(&mut self, index: usize) -> Option<PendingToolUse> {
        self.tool_uses.remove(&index)
    }

    fn flush_tool_uses(&mut self) -> Vec<StreamChunk> {
        let indexes: Vec<usize> = self.tool_uses.keys().copied().collect();
        indexes
            .into_iter()
            .filter_map(|index| {
                self.tool_uses
                    .remove(&index)
                    .and_then(PendingToolUse::into_chunk)
            })
            .collect()
    }
}

/// Converts Converse usage counters into [`TokenUsage`], deriving the total
/// when the provider omits it.
fn converse_token_usage(usage: ConverseUsage) -> TokenUsage {
    let total_tokens = if usage.total_tokens == 0 {
        usage.input_tokens + usage.output_tokens
    } else {
        usage.total_tokens
    };
    TokenUsage {
        prompt_tokens: usage.input_tokens,
        completion_tokens: usage.output_tokens,
        total_tokens,
        ..TokenUsage::default()
    }
}

// ---------------------------------------------------------------------------
// SigV4 signing
// ---------------------------------------------------------------------------

/// Static AWS credentials used for SigV4.
#[derive(Clone)]
struct AwsCredentials {
    access_key: String,
    secret_key: String,
    session_token: Option<String>,
}

impl std::fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key", &"***")
            .field("secret_key", &"***")
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .finish()
    }
}

/// Inputs to one SigV4 signature computation.
struct SigV4RequestParts<'a> {
    method: &'a str,
    host: &'a str,
    /// Already percent-encoded request path, beginning with `/`.
    canonical_uri: &'a str,
    /// Already percent-encoded, sorted query string (empty when absent).
    canonical_query: &'a str,
    /// Additional signed headers, lowercased later.
    extra_headers: &'a [(&'a str, &'a str)],
    payload: &'a [u8],
    /// UTC timestamp in `YYYYMMDDTHHMMSSZ` form.
    amz_date: &'a str,
    credentials: &'a AwsCredentials,
    region: &'a str,
    service: &'a str,
}

/// The signature material produced by [`sigv4_sign`].
///
/// The extra fields document the intermediate values and are asserted against
/// AWS's published test vector; only `authorization`/`amz_date` are read on the
/// request path.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
struct SigV4Signature {
    /// Full `Authorization` header value.
    authorization: String,
    /// `x-amz-date` header value.
    amz_date: String,
    /// Semicolon-joined signed header names.
    signed_headers: String,
    /// Hex SHA-256 of the payload.
    payload_hash: String,
    /// Hex HMAC-SHA256 signature.
    signature: String,
}

/// Computes an AWS Signature Version 4 signature.
///
/// The canonical request is built from the method, already-encoded URI and
/// query, the lowercased/sorted signed headers (`host`, `x-amz-date`, optional
/// `x-amz-security-token`, plus `extra_headers`), and the payload hash. The
/// signing key is `HMAC(HMAC(HMAC(HMAC("AWS4"+secret, date), region), service),
/// "aws4_request")`.
fn sigv4_sign(parts: &SigV4RequestParts<'_>) -> SigV4Signature {
    let payload_hash = sha256_hex(parts.payload);
    let date = &parts.amz_date[..8.min(parts.amz_date.len())];

    let mut headers: Vec<(String, String)> = Vec::with_capacity(parts.extra_headers.len() + 3);
    headers.push(("host".to_string(), normalize_header_value(parts.host)));
    headers.push((
        "x-amz-date".to_string(),
        normalize_header_value(parts.amz_date),
    ));
    for (name, value) in parts.extra_headers {
        headers.push((name.to_ascii_lowercase(), normalize_header_value(value)));
    }
    if let Some(token) = parts.credentials.session_token.as_deref() {
        headers.push((
            "x-amz-security-token".to_string(),
            normalize_header_value(token),
        ));
    }
    headers.sort_by(|left, right| left.0.cmp(&right.0));

    let canonical_headers: String = headers
        .iter()
        .map(|(name, value)| format!("{name}:{value}\n"))
        .collect();
    let signed_headers = headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        parts.method,
        parts.canonical_uri,
        parts.canonical_query,
        canonical_headers,
        signed_headers,
        payload_hash
    );
    let scope = format!("{date}/{}/{}/aws4_request", parts.region, parts.service);
    let string_to_sign = format!(
        "{SIGV4_ALGORITHM}\n{}\n{scope}\n{}",
        parts.amz_date,
        sha256_hex(canonical_request.as_bytes())
    );

    let k_date = hmac_sha256(
        format!("AWS4{}", parts.credentials.secret_key).as_bytes(),
        date.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, parts.region.as_bytes());
    let k_service = hmac_sha256(&k_region, parts.service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = to_hex(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "{SIGV4_ALGORITHM} Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        parts.credentials.access_key
    );

    SigV4Signature {
        authorization,
        amz_date: parts.amz_date.to_string(),
        signed_headers,
        payload_hash,
        signature,
    }
}

/// Returns the current UTC time in the `YYYYMMDDTHHMMSSZ` format SigV4 needs.
fn aws_timestamp_now() -> String {
    chrono::Utc::now().format("%Y%m%dT%H%M%SZ").to_string()
}

/// Returns the `Host` header value (including a non-default port, if any).
fn host_header(url: &reqwest::Url) -> Result<String, BedrockError> {
    let host = url
        .host_str()
        .ok_or_else(|| BedrockError::Config(format!("Bedrock URL has no host: {url}")))?;
    Ok(match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_string(),
    })
}

/// Sorts raw query pairs into SigV4 canonical order.
///
/// Requests built by this provider carry no query string; this exists for
/// endpoint overrides that do.
fn canonicalize_query(query: &str) -> String {
    if query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<&str> = query.split('&').collect();
    pairs.sort_unstable();
    pairs.join("&")
}

/// AWS `UriEncode` for a single path segment (unreserved characters preserved,
/// everything else uppercase-percent-encoded).
fn encode_path_segment(segment: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(segment.len());
    for &byte in segment.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                encoded.push(byte as char);
            }
            _ => {
                encoded.push('%');
                encoded.push(HEX[(byte >> 4) as usize] as char);
                encoded.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
    }
    encoded
}

/// Trims a header value and collapses runs of spaces to one, per SigV4.
fn normalize_header_value(value: &str) -> String {
    let trimmed = value.trim();
    let mut normalized = String::with_capacity(trimmed.len());
    let mut previous_was_space = false;
    for character in trimmed.chars() {
        if character == ' ' {
            if !previous_was_space {
                normalized.push(' ');
            }
            previous_was_space = true;
        } else {
            normalized.push(character);
            previous_was_space = false;
        }
    }
    normalized
}

/// Lowercase hex encoding (no `hex` dependency).
fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

/// SHA-256 of `data`, hex-encoded.
fn sha256_hex(data: &[u8]) -> String {
    to_hex(Sha256::digest(data).as_slice())
}

/// HMAC-SHA256 of `data` keyed by `key`. HMAC accepts keys of any length.
fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac =
        <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC accepts keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().as_slice().to_vec()
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

#[async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for BedrockChat {
    fn model_name(&self) -> &str {
        &self.config.model_id
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        lc_core::token_counter::count_tokens(text).unwrap_or_else(|error| {
            log::warn!("Token counting failed, falling back to byte-length estimation: {error}");
            text.len()
        })
    }

    fn temperature(&self) -> Option<f32> {
        self.config.temperature
    }

    fn max_tokens(&self) -> Option<usize> {
        self.config.max_tokens.map(|max| max as usize)
    }

    fn with_temperature(mut self, temperature: f32) -> Self {
        self.config.temperature = Some(temperature);
        self
    }

    fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.config.max_tokens = Some(u32::try_from(max_tokens).unwrap_or(u32::MAX));
        self
    }
}

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for BedrockChat {
    type Error = BedrockError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, config).await
    }

    /// Streams a `converse-stream` call as one [`LLMResult`] per event.
    ///
    /// See [`BaseChatModel::stream_chat`] for the callback-aware variant.
    async fn stream(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LLMResult, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;

        let model = self.config.model_id.clone();
        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config
            .as_ref()
            .and_then(|config| config.cancellation_token.clone());
        let chunks = effective.stream_internal(&input, cancel).await?;

        // Emit one `LLMResult` per decoded event, mirroring the Gemini/Anthropic
        // `Runnable::stream` adapters (callbacks belong to `stream_chat`).
        let stream = chunks.map(move |chunk_result| {
            chunk_result.map(|chunk| LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                tool_calls: chunk.tool_calls,
                thinking_content: chunk.thinking_content,
                finish_reason: chunk.finish_reason,
            })
        });

        Ok(Box::pin(stream))
    }
}

#[async_trait]
impl BaseChatModel for BedrockChat {
    fn uses_json_tool_protocol(&self) -> bool {
        crate::capability::uses_json_tool_protocol(
            self.config.capabilities,
            self.config.capability_enforcement,
            &self.config.capability_policy,
        )
    }

    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        let run_name = config
            .as_ref()
            .and_then(|config| config.run_name.clone())
            .unwrap_or_else(|| format!("{}:chat", self.config.model_id));

        let mut run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.iter().map(|message| message.content.clone()).collect::<Vec<_>>(),
                "model": self.config.model_id,
            }),
            config.as_ref(),
        );

        if let Some(config) = &config {
            if let Some(callbacks) = &config.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let result = effective.chat_internal(&messages).await;

        match result {
            Ok(response) => {
                run.end(json!({
                    "content": &response.content,
                    "model": &response.model,
                    "token_usage": &response.token_usage,
                }));
                if let Some(config) = &config {
                    if let Some(callbacks) = &config.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_end(&run, &response.content).await;
                        }
                    }
                }
                Ok(response)
            }
            Err(error) => {
                run.end_with_error(error.to_string());
                if let Some(config) = &config {
                    if let Some(callbacks) = &config.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_error(&run, &error.to_string()).await;
                        }
                    }
                }
                Err(error)
            }
        }
    }

    /// Streams a `converse-stream` call.
    ///
    /// Starts the run, emits `on_llm_new_token` / `on_llm_thinking` per delta,
    /// and closes the run exactly once through the crate's stream finalizer
    /// (`on_llm_end` on completion, `on_llm_error` on failure, cancellation,
    /// or a dropped consumer).
    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        use futures_util::StreamExt;

        let run_name = config
            .as_ref()
            .and_then(|config| config.run_name.clone())
            .unwrap_or_else(|| format!("{}:stream", self.config.model_id));

        let mut run = run_tree_from_config(
            run_name,
            RunType::Llm,
            json!({
                "messages": messages.iter().map(|message| message.content.clone()).collect::<Vec<_>>(),
                "model": self.config.model_id,
            }),
            config.as_ref(),
        );

        if let Some(config) = &config {
            if let Some(callbacks) = &config.callbacks {
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &messages).await;
                }
            }
        }

        let effective = crate::sampling::with_sampling_overrides(self, &config);
        let cancel = config
            .as_ref()
            .and_then(|config| config.cancellation_token.clone());
        let chunks = match effective.stream_internal(&messages, cancel.clone()).await {
            Ok(chunks) => chunks,
            Err(error) => {
                // The run was already started above, so it must be closed even
                // when the stream never establishes.
                run.end_with_error(error.to_string());
                if let Some(config) = &config {
                    if let Some(callbacks) = &config.callbacks {
                        for handler in callbacks.handlers() {
                            handler.on_llm_error(&run, &error.to_string()).await;
                        }
                    }
                }
                return Err(error);
            }
        };

        let callbacks = config.and_then(|config| config.callbacks);
        let token_callbacks = callbacks.clone();
        let token_run = run.clone();
        let chunks = chunks.then(move |chunk_result| {
            let callbacks = token_callbacks.clone();
            let run = token_run.clone();
            async move {
                if let (Ok(chunk), Some(callbacks)) = (&chunk_result, &callbacks) {
                    for handler in callbacks.handlers() {
                        if !chunk.text.is_empty() {
                            handler.on_llm_new_token(&run, &chunk.text).await;
                        }
                        if let Some(thinking) = &chunk.thinking_content {
                            handler.on_llm_thinking(&run, thinking).await;
                        }
                    }
                }
                chunk_result
            }
        });

        Ok(crate::stream_finalize::finalize_stream(
            Box::pin(chunks),
            run,
            callbacks,
            cancel,
        ))
    }

    fn bind_tools(
        &self,
        tools: Vec<ToolDefinition>,
    ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
        Some(Box::new(self.bind_tools(tools)))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ENV_TEST_LOCK;

    fn config() -> BedrockConfig {
        BedrockConfig::new("us-east-1", "anthropic.claude-3-5-sonnet-20240620-v1:0")
            .with_credentials("AKIDEXAMPLE", "secret")
    }

    #[test]
    fn sigv4_matches_aws_documented_test_vector() {
        // AWS General Reference, "Examples of the complete Version 4 signing
        // process" (IAM ListUsers, us-east-1).
        let credentials = AwsCredentials {
            access_key: "AKIDEXAMPLE".to_string(),
            secret_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_string(),
            session_token: None,
        };
        let extra_headers = [(
            "content-type",
            "application/x-www-form-urlencoded; charset=utf-8",
        )];
        let signature = sigv4_sign(&SigV4RequestParts {
            method: "GET",
            host: "iam.amazonaws.com",
            canonical_uri: "/",
            canonical_query: "Action=ListUsers&Version=2010-05-08",
            extra_headers: &extra_headers,
            payload: b"",
            amz_date: "20150830T123600Z",
            credentials: &credentials,
            region: "us-east-1",
            service: "iam",
        });

        assert_eq!(
            signature.payload_hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(signature.signed_headers, "content-type;host;x-amz-date");
        assert_eq!(
            signature.signature,
            "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
        );
        assert_eq!(
            signature.authorization,
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/iam/aws4_request, \
             SignedHeaders=content-type;host;x-amz-date, \
             Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
        );
    }

    #[test]
    fn sigv4_signs_session_token_header() {
        let credentials = AwsCredentials {
            access_key: "AKIDEXAMPLE".to_string(),
            secret_key: "secret".to_string(),
            session_token: Some("token-value".to_string()),
        };
        let signature = sigv4_sign(&SigV4RequestParts {
            method: "POST",
            host: "bedrock-runtime.us-east-1.amazonaws.com",
            canonical_uri: "/model/test/converse",
            canonical_query: "",
            extra_headers: &[("content-type", "application/json")],
            payload: b"{}",
            amz_date: "20240101T000000Z",
            credentials: &credentials,
            region: "us-east-1",
            service: "bedrock",
        });

        assert_eq!(
            signature.signed_headers,
            "content-type;host;x-amz-date;x-amz-security-token"
        );
        assert!(signature
            .authorization
            .contains("Credential=AKIDEXAMPLE/20240101/us-east-1/bedrock/aws4_request"));
        assert!(signature
            .authorization
            .contains("SignedHeaders=content-type;host;x-amz-date;x-amz-security-token"));
    }

    #[test]
    fn builds_basic_converse_body() {
        let chat = BedrockChat::new(config().with_temperature(0.5).with_max_tokens(64));
        let body = chat
            .build_request_body(&[Message::system("Be concise."), Message::human("Hello")])
            .expect("body");

        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["text"], "Hello");
        assert_eq!(body["system"][0]["text"], "Be concise.");
        assert_eq!(body["inferenceConfig"]["temperature"].as_f64(), Some(0.5));
        assert_eq!(body["inferenceConfig"]["maxTokens"].as_u64(), Some(64));
        assert!(body.get("toolConfig").is_none());
    }

    #[test]
    fn merges_consecutive_same_role_messages() {
        let chat = BedrockChat::new(config());
        let body = chat
            .build_request_body(&[
                Message::human("first"),
                Message::human("second"),
                Message::ai("answer"),
                Message::tool("call-1", "result-1"),
                Message::tool("call-2", "result-2"),
            ])
            .expect("body");

        let messages = body["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 3, "user, assistant, merged tool results");
        assert_eq!(messages[0]["content"].as_array().expect("content").len(), 2);
        assert_eq!(messages[2]["role"], "user");
        let tool_blocks = messages[2]["content"].as_array().expect("tool content");
        assert_eq!(tool_blocks.len(), 2);
        assert_eq!(tool_blocks[0]["toolResult"]["toolUseId"], "call-1");
        assert_eq!(tool_blocks[1]["toolResult"]["toolUseId"], "call-2");
    }

    #[test]
    fn maps_bound_tools_to_tool_config() {
        let tool =
            ToolDefinition::new("lookup_weather", "Look up the weather").with_parameters(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }));
        let chat = BedrockChat::new(config()).bind_tools(vec![tool]);
        let body = chat
            .build_request_body(&[Message::human("weather?")])
            .expect("body");

        let spec = &body["toolConfig"]["tools"][0]["toolSpec"];
        assert_eq!(spec["name"], "lookup_weather");
        assert_eq!(spec["description"], "Look up the weather");
        assert_eq!(spec["inputSchema"]["json"]["required"][0], "city");
        assert!(body["toolConfig"].get("toolChoice").is_none());
    }

    #[test]
    fn structured_output_tool_is_forced() {
        let tool = ToolDefinition::new("structured_output", "Return structured JSON output");
        let chat = BedrockChat::new(config()).bind_tools(vec![tool]);
        let body = chat
            .build_request_body(&[Message::human("json please")])
            .expect("body");
        assert_eq!(
            body["toolConfig"]["toolChoice"]["tool"]["name"],
            "structured_output"
        );
    }

    #[test]
    fn maps_assistant_tool_calls_to_tool_use_blocks() {
        let chat = BedrockChat::new(config());
        let call = ToolCall {
            id: "call-9".to_string(),
            tool_type: "function".to_string(),
            server_executed: false,
            function: FunctionCall {
                name: "lookup".to_string(),
                arguments: "{\"q\":\"rust\"}".to_string(),
            },
        };
        let body = chat
            .build_request_body(&[
                Message::human("search"),
                Message::ai_with_tool_calls("", vec![call]),
            ])
            .expect("body");

        let block = &body["messages"][1]["content"][0]["toolUse"];
        assert_eq!(block["toolUseId"], "call-9");
        assert_eq!(block["name"], "lookup");
        assert_eq!(block["input"]["q"], "rust");
    }

    #[test]
    fn maps_data_uri_image_to_bytes_block() {
        let chat = BedrockChat::new(config());
        let image = lc_schema::ImageContent::from_base64_with_mime("aGVsbG8=", "image/png");
        let body = chat
            .build_request_body(&[Message::human("describe").with_image(image)])
            .expect("body");

        let block = &body["messages"][0]["content"][1]["image"];
        assert_eq!(block["format"], "png");
        assert_eq!(block["source"]["bytes"], "aGVsbG8=");
    }

    #[test]
    fn maps_data_uri_file_to_document_block() {
        let chat = BedrockChat::new(config());
        let file =
            lc_schema::FileContent::from_base64("cGRm", "application/pdf").with_name("report.pdf");
        let body = chat
            .build_request_body(&[Message::human("summarize").with_file(file)])
            .expect("body");

        let block = &body["messages"][0]["content"][1]["document"];
        assert_eq!(block["format"], "pdf");
        assert_eq!(block["name"], "report.pdf");
        assert_eq!(block["source"]["bytes"], "cGRm");
    }

    #[test]
    fn unsupported_media_becomes_deterministic_text_marker() {
        let chat = BedrockChat::new(config());
        let audio = lc_schema::AudioContent::from_url("https://example.com/voice.mp3");
        let image = lc_schema::ImageContent::from_url("https://example.com/photo.png");
        let body = chat
            .build_request_body(&[Message::human("look").with_audio(audio).with_image(image)])
            .expect("body");

        let blocks = body["messages"][0]["content"].as_array().expect("content");
        let texts: Vec<&str> = blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect();
        assert!(texts
            .iter()
            .any(|text| text == &"[unsupported audio attachment: https://example.com/voice.mp3]"));
        assert!(texts
            .iter()
            .any(|text| text == &"[unsupported image attachment: https://example.com/photo.png]"));
    }

    #[test]
    fn parses_converse_response_with_text_tool_use_and_usage() {
        let body = json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Let me check."},
                        {"toolUse": {
                            "toolUseId": "tool-1",
                            "name": "lookup",
                            "input": {"city": "Paris"}
                        }}
                    ]
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19}
        })
        .to_string();

        let result = parse_converse_response(&body, "test-model").expect("parse");
        assert_eq!(result.content, "Let me check.");
        assert_eq!(result.model, "test-model");
        assert_eq!(result.finish_reason.as_deref(), Some("tool_use"));
        let usage = result.token_usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 12);
        assert_eq!(usage.completion_tokens, 7);
        assert_eq!(usage.total_tokens, 19);
        let calls = result.tool_calls.expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "tool-1");
        assert_eq!(calls[0].function.name, "lookup");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn parses_converse_response_derives_total_when_absent() {
        let body = json!({
            "output": {"message": {"content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 3, "outputTokens": 4}
        })
        .to_string();
        let result = parse_converse_response(&body, "m").expect("parse");
        assert_eq!(result.token_usage.expect("usage").total_tokens, 7);
    }

    #[test]
    fn encodes_model_id_colons_in_path() {
        assert_eq!(
            encode_path_segment("anthropic.claude-v2:1"),
            "anthropic.claude-v2%3A1"
        );
        assert_eq!(encode_path_segment("a b/c"), "a%20b%2Fc");
    }

    #[test]
    fn endpoint_url_uses_region_model_and_preserves_encoded_path() {
        let chat = BedrockChat::new(config());
        let url = chat.endpoint_url().expect("url");
        assert_eq!(
            url.host_str(),
            Some("bedrock-runtime.us-east-1.amazonaws.com")
        );
        assert_eq!(
            url.path(),
            "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse"
        );
    }

    #[test]
    fn endpoint_override_is_used_verbatim_when_complete() {
        let chat =
            BedrockChat::new(config().with_endpoint("http://localhost:4566/model/m/converse"));
        let url = chat.endpoint_url().expect("url");
        assert_eq!(url.as_str(), "http://localhost:4566/model/m/converse");
    }

    #[test]
    fn endpoint_override_gets_converse_suffix() {
        let chat = BedrockChat::new(config().with_endpoint("http://localhost:4566/"));
        let url = chat.endpoint_url().expect("url");
        assert_eq!(
            url.as_str(),
            "http://localhost:4566/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse"
        );
    }

    #[test]
    fn config_from_env_reads_region_fallback_and_credentials() {
        let _lock = ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let variables = [
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
            "BEDROCK_MODEL_ID",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
        ];
        let saved: Vec<(String, Option<String>)> = variables
            .iter()
            .map(|key| ((*key).to_string(), env::var(key).ok()))
            .collect();
        for key in variables {
            env::remove_var(key);
        }
        env::set_var("AWS_DEFAULT_REGION", "eu-west-1");
        env::set_var("BEDROCK_MODEL_ID", "model-from-env");
        env::set_var("AWS_ACCESS_KEY_ID", "access");
        env::set_var("AWS_SECRET_ACCESS_KEY", "secret");
        env::set_var("AWS_SESSION_TOKEN", "session");

        let config = BedrockConfig::from_env_result().expect("env config");
        assert_eq!(config.region, "eu-west-1");
        assert_eq!(config.model_id, "model-from-env");
        assert_eq!(config.access_key.as_deref(), Some("access"));
        assert_eq!(config.secret_key.as_deref(), Some("secret"));
        assert_eq!(config.session_token.as_deref(), Some("session"));

        for (key, value) in saved {
            match value {
                Some(value) => env::set_var(&key, value),
                None => env::remove_var(&key),
            }
        }
    }

    #[test]
    fn config_from_env_fails_without_credentials() {
        let _lock = ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let saved_access = env::var("AWS_ACCESS_KEY_ID").ok();
        let saved_secret = env::var("AWS_SECRET_ACCESS_KEY").ok();
        let saved_region = env::var("AWS_REGION").ok();
        let saved_default_region = env::var("AWS_DEFAULT_REGION").ok();
        let saved_model = env::var("BEDROCK_MODEL_ID").ok();

        env::set_var("AWS_REGION", "us-east-1");
        env::set_var("BEDROCK_MODEL_ID", "m");
        env::remove_var("AWS_ACCESS_KEY_ID");
        env::remove_var("AWS_SECRET_ACCESS_KEY");

        let error = BedrockConfig::from_env_result().expect_err("missing credentials");
        assert!(error.to_string().contains("AWS_ACCESS_KEY_ID"));

        for (key, value) in [
            ("AWS_ACCESS_KEY_ID", saved_access),
            ("AWS_SECRET_ACCESS_KEY", saved_secret),
            ("AWS_REGION", saved_region),
            ("AWS_DEFAULT_REGION", saved_default_region),
            ("BEDROCK_MODEL_ID", saved_model),
        ] {
            match value {
                Some(value) => env::set_var(key, value),
                None => env::remove_var(key),
            }
        }
    }

    #[test]
    fn debug_redacts_credentials() {
        let chat = BedrockChat::new(
            BedrockConfig::new("us-east-1", "m")
                .with_credentials("AKIDEXAMPLE", "SUPER-SECRET-VALUE")
                .with_session_token("session-secret"),
        );
        let debug = format!("{chat:?}");
        assert!(!debug.contains("AKIDEXAMPLE"));
        assert!(!debug.contains("SUPER-SECRET-VALUE"));
        assert!(!debug.contains("session-secret"));
    }

    #[tokio::test]
    async fn stream_chat_requires_credentials() {
        let chat = BedrockChat::new(BedrockConfig::new("us-east-1", "m"));
        let result = chat.stream_chat(vec![Message::human("hi")], None).await;
        assert!(matches!(result, Err(BedrockError::Auth(_))));
    }

    #[test]
    fn stream_endpoint_uses_converse_stream_path() {
        let chat = BedrockChat::new(config());
        assert_eq!(
            chat.stream_endpoint_url().expect("url").path(),
            "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse-stream"
        );

        let chat =
            BedrockChat::new(config().with_endpoint("http://localhost:4566/model/m/converse"));
        assert_eq!(
            chat.stream_endpoint_url().expect("url").as_str(),
            "http://localhost:4566/model/m/converse-stream"
        );

        let chat = BedrockChat::new(
            config().with_endpoint("http://localhost:4566/model/m/converse-stream"),
        );
        assert_eq!(
            chat.stream_endpoint_url().expect("url").as_str(),
            "http://localhost:4566/model/m/converse-stream"
        );
    }

    // ----- AWS event-stream framing -------------------------------------

    /// Encodes one string-typed header (type 7).
    fn encode_string_header(name: &str, value: &str) -> Vec<u8> {
        let mut encoded = Vec::new();
        encoded.push(name.len() as u8);
        encoded.extend_from_slice(name.as_bytes());
        encoded.push(7);
        encoded.extend_from_slice(&(value.len() as u16).to_be_bytes());
        encoded.extend_from_slice(value.as_bytes());
        encoded
    }

    /// Encodes one bool-typed header (type 0 = true, 1 = false).
    fn encode_bool_header(name: &str, value: bool) -> Vec<u8> {
        let mut encoded = Vec::new();
        encoded.push(name.len() as u8);
        encoded.extend_from_slice(name.as_bytes());
        encoded.push(if value { 0 } else { 1 });
        encoded
    }

    /// Encodes one integer-typed header (type 4).
    fn encode_integer_header(name: &str, value: i32) -> Vec<u8> {
        let mut encoded = Vec::new();
        encoded.push(name.len() as u8);
        encoded.extend_from_slice(name.as_bytes());
        encoded.push(4);
        encoded.extend_from_slice(&value.to_be_bytes());
        encoded
    }

    /// Wraps `headers` + `payload` in a complete frame. CRCs are zero because
    /// the framer deliberately does not validate them.
    fn build_frame(headers: &[u8], payload: &[u8], total_len_override: Option<usize>) -> Vec<u8> {
        let total_len = total_len_override.unwrap_or(
            EVENT_STREAM_PRELUDE_LEN + headers.len() + payload.len() + EVENT_STREAM_MESSAGE_CRC_LEN,
        );
        let mut frame = Vec::new();
        frame.extend_from_slice(&(total_len as u32).to_be_bytes());
        frame.extend_from_slice(&(headers.len() as u32).to_be_bytes());
        frame.extend_from_slice(&0u32.to_be_bytes()); // prelude CRC
        frame.extend_from_slice(headers);
        frame.extend_from_slice(payload);
        frame.extend_from_slice(&0u32.to_be_bytes()); // message CRC
        frame
    }

    /// Builds a Bedrock event frame with the three standard headers.
    fn event_frame(event_type: &str, payload: &Value) -> Vec<u8> {
        let mut headers = encode_string_header(":event-type", event_type);
        headers.extend(encode_string_header(":content-type", "application/json"));
        headers.extend(encode_string_header(":message-type", "event"));
        build_frame(&headers, payload.to_string().as_bytes(), None)
    }

    /// Decodes `chunks` through one shared framer.
    fn decode_frames(chunks: &[Vec<u8>]) -> Vec<EventStreamFrame> {
        let mut framer = EventStreamFramer::new();
        let mut frames = Vec::new();
        for chunk in chunks {
            frames.extend(framer.push(chunk).expect("decode frame"));
        }
        frames
    }

    #[test]
    fn decodes_frame_with_string_bool_and_integer_headers() {
        let mut headers = encode_string_header(":event-type", "metadata");
        // Real event frames carry `:message-type`; without it the assertion
        // below was checking a header the fixture never encoded.
        headers.extend(encode_string_header(":message-type", "event"));
        headers.extend(encode_bool_header("flag", true));
        headers.extend(encode_bool_header("other", false));
        headers.extend(encode_integer_header("count", 42));
        let payload = br#"{"usage":{"inputTokens":1,"outputTokens":2,"totalTokens":3}}"#;
        let frame = build_frame(&headers, payload, None);

        let frames = decode_frames(&[frame]);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].event_type(), Some("metadata"));
        assert_eq!(frames[0].message_type(), Some("event"));
        assert_eq!(
            frames[0].headers.get("flag"),
            Some(&EventStreamHeaderValue::Bool(true))
        );
        assert_eq!(
            frames[0].headers.get("other"),
            Some(&EventStreamHeaderValue::Bool(false))
        );
        assert_eq!(
            frames[0].headers.get("count"),
            Some(&EventStreamHeaderValue::Integer(42))
        );
        assert_eq!(frames[0].payload, payload);
    }

    #[test]
    fn buffers_frame_split_across_two_chunks() {
        let frame = event_frame(
            "contentBlockDelta",
            &json!({"contentBlockIndex": 0, "delta": {"text": "split"}}),
        );

        // Split inside the 12-byte prelude, then inside the payload.
        for split in [7, frame.len() / 2, frame.len() - 1] {
            let mut framer = EventStreamFramer::new();
            assert!(framer.push(&frame[..split]).expect("partial").is_empty());
            let frames = framer.push(&frame[split..]).expect("complete");
            assert_eq!(frames.len(), 1, "split at {split}");
            assert_eq!(frames[0].event_type(), Some("contentBlockDelta"));
            assert_eq!(framer.buffer.len(), 0, "buffer drained after a frame");
        }
    }

    #[test]
    fn buffers_frame_arriving_one_byte_at_a_time() {
        let frame = event_frame("messageStart", &json!({"role": "assistant"}));
        let mut framer = EventStreamFramer::new();
        let mut frames = Vec::new();
        for (index, byte) in frame.iter().enumerate() {
            let produced = framer.push(std::slice::from_ref(byte)).expect("byte");
            if index + 1 < frame.len() {
                assert!(produced.is_empty(), "no frame before the last byte");
            } else {
                frames = produced;
            }
        }
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].event_type(), Some("messageStart"));
    }

    #[test]
    fn decodes_multiple_frames_from_one_chunk() {
        let first = event_frame("messageStop", &json!({"stopReason": "end_turn"}));
        let second = event_frame(
            "metadata",
            &json!({"usage": {"inputTokens": 1, "outputTokens": 2}}),
        );
        let mut combined = first;
        combined.extend_from_slice(&second);

        let frames = decode_frames(&[combined]);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].event_type(), Some("messageStop"));
        assert_eq!(frames[1].event_type(), Some("metadata"));
    }

    #[test]
    fn rejects_malformed_frames() {
        // Declared total length is impossible (smaller than the prelude+CRC).
        let frame = build_frame(&[], b"payload", Some(4));
        let error = decode_frames_result(&[frame]).expect_err("bad total length");
        assert!(matches!(error, BedrockError::Stream(_)));

        // Declared headers length does not fit inside the frame.
        let mut frame = build_frame(&[], b"payload", None);
        frame[4..8].copy_from_slice(&500u32.to_be_bytes());
        let error = decode_frames_result(&[frame]).expect_err("bad headers length");
        assert!(matches!(error, BedrockError::Stream(_)));

        // A header value runs past the headers section.
        let mut headers = encode_string_header(":event-type", "metadata");
        headers.truncate(headers.len() - 2);
        let frame = build_frame(&headers, b"{}", None);
        let error = decode_frames_result(&[frame]).expect_err("truncated header value");
        assert!(matches!(error, BedrockError::Stream(_)));

        // Unknown header value type.
        let mut headers = Vec::new();
        headers.push(5u8);
        headers.extend_from_slice(b"weird");
        headers.push(42);
        let frame = build_frame(&headers, b"{}", None);
        let error = decode_frames_result(&[frame]).expect_err("unknown header type");
        assert!(matches!(error, BedrockError::Stream(_)));
    }

    fn decode_frames_result(chunks: &[Vec<u8>]) -> Result<Vec<EventStreamFrame>, BedrockError> {
        let mut framer = EventStreamFramer::new();
        let mut frames = Vec::new();
        for chunk in chunks {
            frames.extend(framer.push(chunk)?);
        }
        Ok(frames)
    }

    #[test]
    fn maps_text_reasoning_usage_and_stop_reason_events() {
        let frames = decode_frames(&[
            event_frame("messageStart", &json!({"role": "assistant"})),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "think"}}}),
            ),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"text": "Hello"}}),
            ),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"text": " world"}}),
            ),
            // A text block closing produces no chunk.
            event_frame("contentBlockStop", &json!({"contentBlockIndex": 1})),
            event_frame("messageStop", &json!({"stopReason": "end_turn"})),
            event_frame(
                "metadata",
                &json!({"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}),
            ),
            // Unknown events are ignored, not fatal.
            event_frame("someFutureEvent", &json!({"whatever": true})),
        ]);

        let mut state = BedrockStreamState::default();
        let mut chunks = Vec::new();
        for frame in &frames {
            chunks.extend(state.handle_frame(frame).expect("event"));
        }

        assert_eq!(chunks.len(), 5, "thinking, 2 text, finish, usage");
        assert_eq!(chunks[0].thinking_content.as_deref(), Some("think"));
        assert!(chunks[0].text.is_empty());
        assert_eq!(chunks[1].text, "Hello");
        assert_eq!(chunks[2].text, " world");
        assert_eq!(chunks[3].finish_reason.as_deref(), Some("end_turn"));
        let usage = chunks[4].token_usage.as_ref().expect("usage");
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 5);
        assert_eq!(usage.total_tokens, 15);
    }

    #[test]
    fn accumulates_tool_use_deltas_and_emits_on_block_stop() {
        let frames = decode_frames(&[
            event_frame("messageStart", &json!({"role": "assistant"})),
            event_frame(
                "contentBlockStart",
                &json!({
                    "contentBlockIndex": 1,
                    "start": {"toolUse": {"toolUseId": "tu-1", "name": "lookup"}},
                }),
            ),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "{\"city\":"}}}),
            ),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "\"Paris\"}"}}}),
            ),
            event_frame("contentBlockStop", &json!({"contentBlockIndex": 1})),
            event_frame("messageStop", &json!({"stopReason": "tool_use"})),
        ]);

        let mut state = BedrockStreamState::default();
        let mut chunks = Vec::new();
        for frame in &frames {
            chunks.extend(state.handle_frame(frame).expect("event"));
        }

        assert_eq!(chunks.len(), 2, "tool call then finish reason");
        let calls = chunks[0].tool_calls.as_ref().expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "tu-1");
        assert_eq!(calls[0].function.name, "lookup");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert_eq!(chunks[1].finish_reason.as_deref(), Some("tool_use"));
        assert!(state.tool_uses.is_empty());
    }

    #[test]
    fn eof_before_message_stop_is_a_truncated_stream_error() {
        // FA-118: an open tool-use block plus a clean EOF must not be flushed
        // as a successful tool call with fabricated `{}` arguments.
        let mut state = BedrockStreamState::default();
        for frame in decode_frames(&[
            event_frame(
                "contentBlockStart",
                &json!({
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "tu-2", "name": "lookup"}},
                }),
            ),
            event_frame(
                "contentBlockDelta",
                &json!({"contentBlockIndex": 0, "delta": {"toolUse": {"input": "{\"city\":"}}}),
            ),
        ]) {
            state.handle_frame(&frame).expect("event");
        }

        let error = state.finish().expect_err("truncated stream");
        assert!(matches!(error, BedrockError::Stream(_)));
        assert!(error.to_string().contains("messageStop"));
        assert!(!state.message_stopped);
        assert_eq!(
            state.tool_uses.len(),
            1,
            "truncation must not flush the incomplete tool call"
        );
    }

    #[test]
    fn message_stop_completes_the_stream() {
        let mut state = BedrockStreamState::default();
        for frame in decode_frames(&[event_frame(
            "messageStop",
            &json!({"stopReason": "end_turn"}),
        )]) {
            state.handle_frame(&frame).expect("event");
        }
        assert!(state.finish().expect("complete stream").is_empty());
    }

    /// FA-118: bytes left after the last complete frame mean the body ended
    /// mid-frame.
    #[test]
    fn framer_reports_bytes_remaining_mid_frame() {
        let frame = event_frame("messageStop", &json!({"stopReason": "end_turn"}));
        let split = frame.len() / 2;
        let mut framer = EventStreamFramer::new();
        assert!(framer.push(&frame[..split]).expect("partial").is_empty());
        assert_eq!(framer.pending_bytes(), split);
        assert_eq!(framer.push(&frame[split..]).expect("complete").len(), 1);
        assert_eq!(framer.pending_bytes(), 0);
    }

    /// FA-118: the end-to-end task fails on EOF before the terminal event.
    #[tokio::test]
    async fn run_event_stream_rejects_eof_before_message_stop() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        run_event_stream(
            futures_util::stream::iter(vec![Ok::<Vec<u8>, String>(event_frame(
                "messageStart",
                &json!({"role": "assistant"}),
            ))]),
            None,
            sender,
        )
        .await;

        let mut errors = Vec::new();
        while let Some(item) = receiver.recv().await {
            if let Err(error) = item {
                errors.push(error.to_string());
            }
        }
        assert_eq!(errors.len(), 1, "one terminal error expected: {errors:?}");
        assert!(errors[0].contains("messageStop"), "{:?}", errors[0]);
    }

    /// FA-118: the end-to-end task fails when the body ends mid-frame, even if
    /// the dropped suffix would have contained `messageStop`.
    #[tokio::test]
    async fn run_event_stream_rejects_truncated_final_frame() {
        let frame = event_frame("messageStop", &json!({"stopReason": "end_turn"}));
        let truncated = frame[..frame.len() - 3].to_vec();

        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        run_event_stream(
            futures_util::stream::iter(vec![Ok::<Vec<u8>, String>(truncated)]),
            None,
            sender,
        )
        .await;

        let mut errors = Vec::new();
        while let Some(item) = receiver.recv().await {
            if let Err(error) = item {
                errors.push(error.to_string());
            }
        }
        assert_eq!(errors.len(), 1, "one terminal error expected: {errors:?}");
        assert!(errors[0].contains("truncated"), "{:?}", errors[0]);
    }

    #[test]
    fn exception_frame_becomes_a_stream_error() {
        let mut headers = encode_string_header(":message-type", "exception");
        headers.extend(encode_string_header(
            ":exception-type",
            "throttlingException",
        ));
        headers.extend(encode_string_header(":content-type", "application/json"));
        let frame = build_frame(&headers, br#"{"message":"slow down"}"#, None);
        let frames = decode_frames(&[frame]);

        let mut state = BedrockStreamState::default();
        let error = state.handle_frame(&frames[0]).expect_err("exception event");
        assert!(matches!(error, BedrockError::Stream(_)));
        assert!(error.to_string().contains("throttlingException"));
        assert!(error.to_string().contains("slow down"));
    }

    #[test]
    fn missing_credentials_surface_auth_error() {
        let chat = BedrockChat::new(BedrockConfig::new("us-east-1", "m"));
        let error = chat.credentials().expect_err("no credentials");
        assert!(matches!(error, BedrockError::Auth(_)));
    }

    #[test]
    fn empty_message_list_is_a_config_error() {
        let chat = BedrockChat::new(config());
        let error = chat.build_request_body(&[]).expect_err("no messages");
        assert!(matches!(error, BedrockError::Config(_)));
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;

    #[test]
    fn prompt_cache_adds_a_cache_point() {
        let config =
            BedrockConfig::new("us-east-1", "anthropic.claude-3-5-sonnet").with_prompt_cache(true);
        let chat = BedrockChat::new(config);
        let body = chat
            .build_request_body(&[Message::system("be terse"), Message::human("hi")])
            .unwrap();

        let system = body["system"].as_array().expect("system blocks");
        assert!(
            system.iter().any(|block| block.get("cachePoint").is_some()),
            "{system:?}"
        );
    }
}
