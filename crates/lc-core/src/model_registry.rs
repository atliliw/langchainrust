//! Dynamic model registry (B3, 0.22.4).
//!
//! A [`ModelRegistry`] catalogs models independently of concrete clients:
//! provider slug, model id, context window, output cap, feature flags and
//! [`ModelPrice`]. Routers ([`crate::router_llm::RouterLLM`]) read prices from
//! a shared registry; callers can `register` custom/self-hosted models or
//! [`ModelRegistry::fetch`] a JSON catalog over HTTP, so price/capability
//! updates need no library release.
//!
//! Remote catalog JSON shape:
//!
//! ```json
//! {
//!   "version": 1,
//!   "models": [
//!     {
//!       "provider": "openai",
//!       "id": "gpt-4o-mini",
//!       "context_window": 128000,
//!       "max_output_tokens": 16384,
//!       "capabilities": {
//!         "tools": true,
//!         "vision": false,
//!         "json_mode": true,
//!         "reasoning": false,
//!         "audio": false
//!       },
//!       "price": { "input_per_1k": 0.15, "output_per_1k": 0.60 }
//!     }
//!   ]
//! }
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cost::{CostError, ModelPrice};

/// Feature flags advertised by a model.
///
/// All fields default to `false` when omitted from a remote payload, so newly
/// added capabilities parse safely against older catalogs. `streaming` is the
/// one exception: almost every chat model streams, and a catalog written before
/// the flag existed must not be read as "cannot stream".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Streaming responses.
    #[serde(default = "default_streaming")]
    pub streaming: bool,
    /// Native function/tool calling.
    #[serde(default)]
    pub tools: bool,
    /// Provider-enforced structured output (JSON schema / response format).
    #[serde(default)]
    pub structured_output: bool,
    /// Image (vision) inputs.
    #[serde(default)]
    pub vision: bool,
    /// Provider-side prompt caching.
    #[serde(default)]
    pub prompt_cache: bool,
    /// Per-token log-probabilities.
    #[serde(default)]
    pub logprobs: bool,
    /// Reasoning/thinking model.
    #[serde(default)]
    pub reasoning: bool,
    /// Audio input/output.
    #[serde(default)]
    pub audio: bool,
    /// Strict JSON / structured output mode (an output-format flag, tracked
    /// separately from [`Self::structured_output`]).
    #[serde(default)]
    pub json_mode: bool,
}

fn default_streaming() -> bool {
    true
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            streaming: true,
            tools: false,
            structured_output: false,
            vision: false,
            prompt_cache: false,
            logprobs: false,
            reasoning: false,
            audio: false,
            json_mode: false,
        }
    }
}

impl ModelCapabilities {
    /// Whether this declaration supports `capability`.
    pub fn supports(self, capability: Capability) -> bool {
        match capability {
            Capability::Streaming => self.streaming,
            Capability::Tools => self.tools,
            Capability::StructuredOutput => self.structured_output,
            Capability::Vision => self.vision,
            Capability::PromptCache => self.prompt_cache,
            Capability::Logprobs => self.logprobs,
            Capability::Reasoning => self.reasoning,
            Capability::Audio => self.audio,
        }
    }
}

/// One model capability that can be negotiated before a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Capability {
    /// Streaming responses.
    Streaming,
    /// Native function/tool calling.
    Tools,
    /// Provider-enforced structured output.
    StructuredOutput,
    /// Image inputs.
    Vision,
    /// Provider-side prompt caching.
    PromptCache,
    /// Per-token log-probabilities.
    Logprobs,
    /// Reasoning/thinking output.
    Reasoning,
    /// Audio inputs.
    Audio,
}

impl Capability {
    /// Stable machine label, suitable for metrics dimensions.
    pub fn label(self) -> &'static str {
        match self {
            Capability::Streaming => "streaming",
            Capability::Tools => "tools",
            Capability::StructuredOutput => "structured_output",
            Capability::Vision => "vision",
            Capability::PromptCache => "prompt_cache",
            Capability::Logprobs => "logprobs",
            Capability::Reasoning => "reasoning",
            Capability::Audio => "audio",
        }
    }
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Capability::Streaming => "streaming",
            Capability::Tools => "tool calling",
            Capability::StructuredOutput => "structured output",
            Capability::Vision => "vision",
            Capability::PromptCache => "prompt cache",
            Capability::Logprobs => "logprobs",
            Capability::Reasoning => "reasoning",
            Capability::Audio => "audio",
        })
    }
}

/// Result of looking up a model's declared capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityCheck {
    /// Whether the model (or its provider default) declared anything at all.
    /// `false` means "unknown", never "supports everything".
    pub declared: bool,
    /// The declared capabilities (all-false except streaming for unknown models).
    pub capabilities: ModelCapabilities,
    /// Requested capabilities the declaration does not cover.
    pub missing: Vec<Capability>,
}

impl CapabilityCheck {
    /// Whether every requested capability is declared as supported.
    pub fn is_supported(&self) -> bool {
        self.missing.is_empty()
    }
}

/// What to do when a model does not support native tool calling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ToolsFallback {
    /// Fail before sending the request.
    #[default]
    Error,
    /// Omit `tools` and let the caller use a JSON prompt protocol.
    JsonMode,
}

/// What to do when a model cannot enforce structured output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StructuredFallback {
    /// Fail before sending the request.
    #[default]
    Error,
    /// Inject the schema into the prompt and parse locally.
    PromptAndParse,
}

/// What to do when a model cannot stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum StreamingFallback {
    /// Fail before sending the request.
    #[default]
    Error,
    /// Return one complete chunk instead of a stream.
    NonStreaming,
}

/// What to do when a model cannot accept images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum VisionFallback {
    /// Fail before sending the request.
    #[default]
    Error,
    /// Remove image parts and keep the text.
    DropImages,
}

/// Explicit fallback policy. Every variant defaults to fail-fast; degradation
/// must be opted into, never silent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CapabilityPolicy {
    /// Tool-calling fallback.
    pub tools: ToolsFallback,
    /// Structured-output fallback.
    pub structured_output: StructuredFallback,
    /// Streaming fallback.
    pub streaming: StreamingFallback,
    /// Vision fallback.
    pub vision: VisionFallback,
}

/// When the request path checks capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CapabilityEnforcement {
    /// Check only when the caller declared capabilities (backward compatible).
    #[default]
    WhenDeclared,
    /// Never check; keep the pre-0.33 behavior.
    Off,
    /// Require a declaration; a missing one is a configuration error.
    Strict,
}

/// One resolved capability action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapabilityActionKind {
    /// Sent as requested.
    Native,
    /// Tools omitted; JSON prompt mode expected.
    DegradedJsonMode,
    /// Schema injected into the prompt; parse locally.
    DegradedPromptAndParse,
    /// One complete chunk returned instead of a stream.
    DegradedNonStreaming,
    /// Image parts removed.
    DroppedImages,
    /// Unsupported optional feature turned off.
    Disabled,
    /// Request rejected before sending.
    Rejected,
}

impl CapabilityActionKind {
    /// Stable machine label, suitable for metrics dimensions.
    pub fn label(self) -> &'static str {
        match self {
            CapabilityActionKind::Native => "native",
            CapabilityActionKind::DegradedJsonMode => "degraded_json_mode",
            CapabilityActionKind::DegradedPromptAndParse => "degraded_prompt_and_parse",
            CapabilityActionKind::DegradedNonStreaming => "degraded_non_streaming",
            CapabilityActionKind::DroppedImages => "dropped_images",
            CapabilityActionKind::Disabled => "disabled",
            CapabilityActionKind::Rejected => "rejected",
        }
    }
}

/// An action taken for one capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityAction {
    /// The capability this action concerns.
    pub capability: Capability,
    /// What was decided.
    pub kind: CapabilityActionKind,
}

/// Resolved request shape after capability negotiation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapabilityDecision {
    /// Send native `tools`.
    pub native_tools: bool,
    /// Use a JSON prompt protocol instead.
    pub json_mode: bool,
    /// Send the provider's structured-output constraint.
    pub structured_output: bool,
    /// Inject the schema into the prompt and parse locally.
    pub structured_prompt: bool,
    /// Stream the response.
    pub stream: bool,
    /// Include image parts.
    pub include_vision: bool,
    /// Include the prompt-cache request.
    pub prompt_cache: bool,
    /// Request token logprobs.
    pub logprobs: bool,
    /// Send the reasoning knob.
    pub reasoning: bool,
    /// Include audio parts.
    pub audio: bool,
    /// Human-readable notes for every degradation.
    pub notes: Vec<String>,
    /// Structured actions for observers/metrics.
    pub actions: Vec<CapabilityAction>,
}

impl CapabilityDecision {
    fn mark_native(&mut self, capability: Capability) {
        match capability {
            Capability::Streaming => self.stream = true,
            Capability::Tools => self.native_tools = true,
            Capability::StructuredOutput => self.structured_output = true,
            Capability::Vision => self.include_vision = true,
            Capability::PromptCache => self.prompt_cache = true,
            Capability::Logprobs => self.logprobs = true,
            Capability::Reasoning => self.reasoning = true,
            Capability::Audio => self.audio = true,
        }
    }
}

/// Capability negotiation failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CapabilityError {
    /// The model does not support a required capability and no fallback was
    /// configured.
    #[error(
        "model '{provider}/{model}' does not support {capability}; \
         enable a fallback policy or choose another model"
    )]
    Unsupported {
        /// Provider slug.
        provider: String,
        /// Model id.
        model: String,
        /// The unsupported capability.
        capability: Capability,
        /// Actions decided before rejection (including `Rejected`).
        actions: Vec<CapabilityAction>,
    },
}

impl CapabilityError {
    /// The capability that caused the rejection.
    pub fn capability(&self) -> Capability {
        match self {
            CapabilityError::Unsupported { capability, .. } => *capability,
        }
    }

    /// Actions decided before rejection, including the `Rejected` action.
    pub fn actions(&self) -> &[CapabilityAction] {
        match self {
            CapabilityError::Unsupported { actions, .. } => actions,
        }
    }
}

/// One negotiation event handed to a [`CapabilityObserver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityEvent {
    /// Provider slug.
    pub provider: String,
    /// Model id.
    pub model: String,
    /// Capabilities the request needed.
    pub requested: Vec<Capability>,
    /// Requested capabilities the declaration does not cover.
    pub missing: Vec<Capability>,
    /// Decisions taken (including `Rejected` on fail-fast).
    pub actions: Vec<CapabilityAction>,
}

/// Receives one structured event per checked request.
pub trait CapabilityObserver: Send + Sync {
    /// Called after negotiation, including when it rejects the request.
    fn on_capability_decision(&self, event: &CapabilityEvent);
}

/// Resolves requested capabilities into a concrete request shape.
///
/// Supported capabilities are used natively. Unsupported ones are either
/// degraded according to `policy` or rejected; optional features (cache,
/// logprobs, reasoning, audio) are always disabled rather than fatal.
pub fn resolve_capabilities(
    provider: &str,
    model: &str,
    check: &CapabilityCheck,
    required: &[Capability],
    policy: &CapabilityPolicy,
) -> Result<CapabilityDecision, CapabilityError> {
    let mut decision = CapabilityDecision::default();

    for &capability in required {
        if check.capabilities.supports(capability) {
            decision.mark_native(capability);
            decision.actions.push(CapabilityAction {
                capability,
                kind: CapabilityActionKind::Native,
            });
            continue;
        }

        let (degraded, note) = match capability {
            Capability::Tools => match policy.tools {
                ToolsFallback::Error => return Err(reject(provider, model, capability, &decision)),
                ToolsFallback::JsonMode => {
                    decision.json_mode = true;
                    (CapabilityActionKind::DegradedJsonMode, "tools -> json_mode")
                }
            },
            Capability::StructuredOutput => match policy.structured_output {
                StructuredFallback::Error => {
                    return Err(reject(provider, model, capability, &decision))
                }
                StructuredFallback::PromptAndParse => {
                    decision.structured_prompt = true;
                    (
                        CapabilityActionKind::DegradedPromptAndParse,
                        "structured_output -> prompt_and_parse",
                    )
                }
            },
            Capability::Streaming => match policy.streaming {
                StreamingFallback::Error => {
                    return Err(reject(provider, model, capability, &decision))
                }
                StreamingFallback::NonStreaming => (
                    CapabilityActionKind::DegradedNonStreaming,
                    "streaming -> non_streaming",
                ),
            },
            Capability::Vision => match policy.vision {
                VisionFallback::Error => {
                    return Err(reject(provider, model, capability, &decision))
                }
                VisionFallback::DropImages => (
                    CapabilityActionKind::DroppedImages,
                    "vision -> dropped images",
                ),
            },
            Capability::PromptCache => (CapabilityActionKind::Disabled, "prompt_cache disabled"),
            Capability::Logprobs => (CapabilityActionKind::Disabled, "logprobs disabled"),
            Capability::Reasoning => (CapabilityActionKind::Disabled, "reasoning disabled"),
            Capability::Audio => (CapabilityActionKind::Disabled, "audio dropped"),
        };

        decision.notes.push(note.to_string());
        decision.actions.push(CapabilityAction {
            capability,
            kind: degraded,
        });
    }

    Ok(decision)
}

fn reject(
    provider: &str,
    model: &str,
    capability: Capability,
    decision: &CapabilityDecision,
) -> CapabilityError {
    let mut actions = decision.actions.clone();
    actions.push(CapabilityAction {
        capability,
        kind: CapabilityActionKind::Rejected,
    });
    CapabilityError::Unsupported {
        provider: provider.to_string(),
        model: model.to_string(),
        capability,
        actions,
    }
}

/// One catalog entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Provider slug (`"openai"`, `"anthropic"`, `"groq"`, `"custom"` ...).
    pub provider: String,
    /// Model id as used in API calls.
    pub id: String,
    /// Maximum context window in tokens.
    pub context_window: usize,
    /// Maximum output tokens the model accepts; `None` when undeclared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<usize>,
    /// Capability flags.
    #[serde(default)]
    pub capabilities: ModelCapabilities,
    /// USD price per 1K tokens.
    pub price: ModelPrice,
}

impl ModelInfo {
    /// Creates an entry with the given essentials and no capability flags.
    pub fn new(
        provider: impl Into<String>,
        id: impl Into<String>,
        context_window: usize,
        price: ModelPrice,
    ) -> Self {
        Self {
            provider: provider.into(),
            id: id.into(),
            context_window,
            max_output_tokens: None,
            capabilities: ModelCapabilities::default(),
            price,
        }
    }

    /// Builder-style setter for the output cap.
    pub fn with_max_output(mut self, max_output_tokens: usize) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Builder-style setter for capability flags.
    pub fn with_capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// The canonical `"<provider>/<id>"` key.
    pub fn key(&self) -> String {
        format!("{}/{}", self.provider, self.id)
    }
}

/// Wire format of a remote catalog.
#[derive(Debug, Clone, Deserialize)]
struct CatalogEnvelope {
    #[serde(default)]
    #[allow(dead_code)]
    version: Option<u32>,
    models: Vec<ModelInfo>,
}

/// Provider/model catalog. Cheap to clone (entries shared via `Arc`).
#[derive(Debug, Clone, Default)]
pub struct ModelRegistry {
    models: HashMap<String, Arc<ModelInfo>>,
    provider_defaults: HashMap<String, ModelCapabilities>,
}

impl ModelRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds/overwrites one entry.
    pub fn register(&mut self, info: ModelInfo) {
        self.models.insert(info.key(), Arc::new(info));
    }

    /// Builder-style entry registration.
    pub fn with(mut self, info: ModelInfo) -> Self {
        self.register(info);
        self
    }

    /// Adds a provider-level capability default.
    pub fn with_provider_default(
        mut self,
        provider: impl Into<String>,
        defaults: ModelCapabilities,
    ) -> Self {
        self.provider_defaults.insert(provider.into(), defaults);
        self
    }

    /// Adds provider-level capability defaults in bulk.
    pub fn with_provider_defaults(
        mut self,
        defaults: impl IntoIterator<Item = (String, ModelCapabilities)>,
    ) -> Self {
        for (provider, capabilities) in defaults {
            self.provider_defaults.insert(provider, capabilities);
        }
        self
    }

    /// Provider-level defaults, when declared.
    pub fn provider_default(&self, provider: &str) -> Option<ModelCapabilities> {
        self.provider_defaults.get(provider).copied()
    }

    /// Resolves `required` for a model: exact catalog entry first, then the
    /// provider default, then an explicit "undeclared" answer.
    ///
    /// An unknown model is never reported as supporting anything other than
    /// streaming, which is the one capability a chat model can be assumed to
    /// have.
    pub fn check(&self, provider: &str, model: &str, required: &[Capability]) -> CapabilityCheck {
        let (declared, capabilities) = if let Some(info) = self.get(provider, model) {
            (true, info.capabilities)
        } else if let Some(defaults) = self.provider_default(provider) {
            (true, defaults)
        } else {
            (false, ModelCapabilities::default())
        };

        let missing = required
            .iter()
            .copied()
            .filter(|capability| !capabilities.supports(*capability))
            .collect();

        CapabilityCheck {
            declared,
            capabilities,
            missing,
        }
    }

    /// Merges every entry of `other` into this registry (other wins on key
    /// collision — a remote catalog can therefore override built-in prices).
    pub fn merge(&mut self, other: ModelRegistry) {
        for (key, info) in other.models {
            self.models.insert(key, info);
        }
    }

    /// Lookup by provider + model id.
    pub fn get(&self, provider: &str, model: &str) -> Option<&Arc<ModelInfo>> {
        self.models.get(&format!("{provider}/{model}"))
    }

    /// Lookup by canonical `"<provider>/<id>"` key.
    pub fn get_by_key(&self, key: &str) -> Option<&Arc<ModelInfo>> {
        self.models.get(key)
    }

    /// All registered entries (arbitrary order).
    pub fn models(&self) -> impl Iterator<Item = &Arc<ModelInfo>> {
        self.models.values()
    }

    /// Entries of one provider.
    pub fn models_of<'a>(
        &'a self,
        provider: &'a str,
    ) -> impl Iterator<Item = &'a Arc<ModelInfo>> + 'a {
        self.models.values().filter(move |m| m.provider == provider)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Parses a remote/JSON catalog (`{"version":..,"models":[...]}` or a bare
    /// `[ModelInfo]` array).
    pub fn from_json(json: &str) -> Result<Self, CostError> {
        // Accept both the enveloped object and a bare array.
        if let Ok(envelope) = serde_json::from_str::<CatalogEnvelope>(json) {
            return Ok(Self::from_iter(envelope.models));
        }
        let models: Vec<ModelInfo> = serde_json::from_str(json)
            .map_err(|e| CostError::Payload(format!("catalog JSON parse failed: {e}")))?;
        Ok(Self::from_iter(models))
    }

    /// Serializes the registry to the enveloped catalog JSON.
    pub fn to_json(&self) -> Result<String, CostError> {
        // `models` is a HashMap, so iteration order is not stable across runs
        // or map resizes. Sort for a deterministic catalog (diffable output,
        // stable snapshots and tests).
        let mut models: Vec<&ModelInfo> = self.models.values().map(AsRef::as_ref).collect();
        models.sort_by(|left, right| {
            left.provider
                .cmp(&right.provider)
                .then_with(|| left.id.cmp(&right.id))
        });
        Ok(serde_json::json!({ "version": 1, "models": models }).to_string())
    }

    /// Downloads and parses a remote catalog with a fresh blocking-capable
    /// `reqwest` client.
    pub async fn fetch(url: &str) -> Result<Self, CostError> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| CostError::Fetch(e.to_string()))?;
        Self::fetch_with_client(&client, url).await
    }

    /// Downloads and parses a remote catalog with a caller-provided client
    /// (shared connection pool, custom timeouts/proxies/auth headers).
    pub async fn fetch_with_client(client: &reqwest::Client, url: &str) -> Result<Self, CostError> {
        let resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| CostError::Fetch(e.to_string()))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(CostError::Fetch(format!(
                "catalog GET {url} returned HTTP {status}"
            )));
        }
        let body = resp
            .text()
            .await
            .map_err(|e| CostError::Fetch(e.to_string()))?;
        Self::from_json(&body)
    }

    fn from_iter(iter: impl IntoIterator<Item = ModelInfo>) -> Self {
        let mut registry = Self::new();
        for info in iter {
            registry.register(info);
        }
        registry
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ModelInfo {
        ModelInfo::new("openai", "gpt-x", 128_000, ModelPrice::new(1.0, 4.0))
            .with_max_output(16_384)
            .with_capabilities(ModelCapabilities {
                tools: true,
                json_mode: true,
                ..ModelCapabilities::default()
            })
    }

    #[test]
    fn register_and_lookup() {
        let registry = ModelRegistry::new().with(sample());
        assert_eq!(registry.len(), 1);
        let info = registry.get("openai", "gpt-x").expect("registered");
        assert_eq!(info.context_window, 128_000);
        assert_eq!(info.max_output_tokens, Some(16_384));
        assert!(info.capabilities.tools);
        assert!(registry.get_by_key("openai/gpt-x").is_some());
        assert!(registry.get("anthropic", "gpt-x").is_none());
        assert_eq!(registry.models_of("openai").count(), 1);
        assert_eq!(registry.models_of("google").count(), 0);
    }

    #[test]
    fn merge_other_wins_on_collision() {
        let mut base =
            ModelRegistry::new().with(ModelInfo::new("p", "m", 1000, ModelPrice::new(1.0, 1.0)));
        let newer =
            ModelRegistry::new().with(ModelInfo::new("p", "m", 2000, ModelPrice::new(2.0, 2.0)));
        base.merge(newer);
        assert_eq!(base.get("p", "m").unwrap().context_window, 2000);
    }

    #[test]
    fn parses_enveloped_json_with_defaults() {
        let json = serde_json::json!({
            "version": 1,
            "models": [
                {
                    "provider": "custom",
                    "id": "local-llm",
                    "context_window": 32768,
                    "price": { "input_per_1k": 0.0, "output_per_1k": 0.0 }
                }
            ]
        })
        .to_string();
        let registry = ModelRegistry::from_json(&json).unwrap();
        let info = registry.get("custom", "local-llm").unwrap();
        assert_eq!(info.context_window, 32768);
        assert_eq!(info.max_output_tokens, None);
        assert!(!info.capabilities.tools);
        assert_eq!(info.price, ModelPrice::free());
    }

    #[test]
    fn parses_bare_array_json() {
        let json = serde_json::json!([
            {
                "provider": "groq",
                "id": "llama-x",
                "context_window": 131072,
                "capabilities": { "tools": true },
                "price": { "input_per_1k": 0.59, "output_per_1k": 0.79 }
            }
        ])
        .to_string();
        let registry = ModelRegistry::from_json(&json).unwrap();
        assert_eq!(registry.len(), 1);
        assert!(registry.get("groq", "llama-x").unwrap().capabilities.tools);
    }

    #[test]
    fn invalid_json_is_payload_error() {
        let err = ModelRegistry::from_json("{not json").unwrap_err();
        assert!(matches!(err, CostError::Payload(_)));
    }

    #[test]
    fn round_trips_through_json() {
        let registry = ModelRegistry::new().with(sample());
        let json = registry.to_json().unwrap();
        let parsed = ModelRegistry::from_json(&json).unwrap();
        assert_eq!(
            parsed.get("openai", "gpt-x").unwrap().as_ref(),
            registry.get("openai", "gpt-x").unwrap().as_ref()
        );
    }

    #[tokio::test]
    async fn fetch_reports_http_errors_as_fetch_error() {
        // Unroutable port → connection error, surfaced as Fetch (not a panic).
        let err = ModelRegistry::fetch("http://127.0.0.1:1/catalog.json").await;
        assert!(matches!(err, Err(CostError::Fetch(_))));
    }

    #[test]
    fn capabilities_default_to_streaming_only() {
        let capabilities = ModelCapabilities::default();
        assert!(capabilities.supports(Capability::Streaming));
        assert!(!capabilities.supports(Capability::Tools));
        assert!(!capabilities.supports(Capability::Vision));
    }

    #[test]
    fn check_prefers_exact_entry_over_provider_default() {
        let registry = ModelRegistry::new().with(sample()).with_provider_default(
            "openai",
            ModelCapabilities {
                tools: false,
                ..ModelCapabilities::default()
            },
        );

        let exact = registry.check("openai", "gpt-x", &[Capability::Tools]);
        assert!(exact.declared && exact.is_supported());

        let defaulted = registry.check("openai", "unlisted", &[Capability::Tools]);
        assert!(defaulted.declared);
        assert_eq!(defaulted.missing, vec![Capability::Tools]);
    }

    #[test]
    fn unknown_model_is_never_assumed_to_support_tools() {
        let check = ModelRegistry::new().check("nobody", "nothing", &[Capability::Tools]);
        assert!(!check.declared);
        assert!(!check.is_supported());
        assert_eq!(check.missing, vec![Capability::Tools]);
    }

    fn unsupported_tools_check() -> CapabilityCheck {
        CapabilityCheck {
            declared: true,
            capabilities: ModelCapabilities::default(),
            missing: vec![Capability::Tools],
        }
    }

    #[test]
    fn resolve_degrades_tools_to_json_mode_when_configured() {
        let policy = CapabilityPolicy {
            tools: ToolsFallback::JsonMode,
            ..CapabilityPolicy::default()
        };
        let decision = resolve_capabilities(
            "llama.cpp",
            "local",
            &unsupported_tools_check(),
            &[Capability::Tools],
            &policy,
        )
        .unwrap();

        assert!(!decision.native_tools);
        assert!(decision.json_mode);
        assert!(decision
            .actions
            .iter()
            .any(|action| action.kind == CapabilityActionKind::DegradedJsonMode));
    }

    #[test]
    fn resolve_rejects_unsupported_tools_by_default() {
        let error = resolve_capabilities(
            "llama.cpp",
            "local",
            &unsupported_tools_check(),
            &[Capability::Tools],
            &CapabilityPolicy::default(),
        )
        .unwrap_err();

        assert!(error.to_string().contains("tool calling"), "{error}");
        assert!(error
            .actions()
            .iter()
            .any(|action| action.kind == CapabilityActionKind::Rejected));
    }

    #[test]
    fn resolve_disables_optional_capabilities_without_failing() {
        let check = CapabilityCheck {
            declared: true,
            capabilities: ModelCapabilities::default(),
            missing: vec![Capability::Logprobs, Capability::Reasoning],
        };
        let decision = resolve_capabilities(
            "p",
            "m",
            &check,
            &[Capability::Logprobs, Capability::Reasoning],
            &CapabilityPolicy::default(),
        )
        .unwrap();

        assert!(!decision.logprobs);
        assert!(!decision.reasoning);
        assert_eq!(decision.actions.len(), 2);
        assert!(decision
            .actions
            .iter()
            .all(|action| action.kind == CapabilityActionKind::Disabled));
    }

    #[test]
    fn resolve_records_native_actions_for_supported_capabilities() {
        let check = CapabilityCheck {
            declared: true,
            capabilities: ModelCapabilities {
                tools: true,
                streaming: true,
                ..ModelCapabilities::default()
            },
            missing: Vec::new(),
        };
        let decision = resolve_capabilities(
            "openai",
            "gpt-4o",
            &check,
            &[Capability::Tools, Capability::Streaming],
            &CapabilityPolicy::default(),
        )
        .unwrap();

        assert!(decision.native_tools);
        assert!(decision.stream);
        assert_eq!(decision.actions.len(), 2);
        assert!(decision
            .actions
            .iter()
            .all(|action| action.kind == CapabilityActionKind::Native));
    }
}
