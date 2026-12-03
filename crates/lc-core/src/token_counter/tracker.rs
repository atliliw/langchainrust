//! Token-tracking LLM wrapper and cost estimation

use std::pin::Pin;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::language_models::{
    BaseLanguageModel, LLMResult, LogprobChatModel, LogprobResult, StreamChunk, TokenUsage,
};
use crate::observability::{MetricsSink, ObsEvent, TokenUsageEvent};
use crate::runnables::Runnable;
use crate::runnables::{RUN_META_COST_SCOPE, RUN_META_TRACE_ID};
use crate::tools::ToolDefinition;
use crate::{BaseChatModel, RunnableConfig};

/// Reads the enclosing per-run cost-attribution scope from a [`RunnableConfig`]
/// (P0-5). None when the config is absent or does not carry a scope.
fn read_cost_scope(config: Option<&RunnableConfig>) -> Option<&str> {
    config
        .and_then(|c| c.metadata.get(RUN_META_COST_SCOPE))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
}

/// Reads the enclosing run's trace id from the config metadata (None when
/// absent). Used to tag cost events with the owning run's `trace_id` so they
/// join the run's `AgentMetrics`/`RunError` events across observability
/// backends.
fn read_trace_id(config: Option<&RunnableConfig>) -> Option<&str> {
    config
        .and_then(|c| c.metadata.get(RUN_META_TRACE_ID))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
}
use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use lc_schema::Message;
use tokio::sync::Mutex;

use super::counter::{TokenCounter, TrackerTokenUsage};
use super::tiktoken::TiktokenCounter;
use super::TokenCounterError;
use crate::cost::CostTracker;

/// LLM wrapper with token statistics
///
/// Wraps any `BaseChatModel`, accumulating prompt / completion token usage automatically,
/// preferring the real usage returned by the LLM, falling back to tiktoken estimates.
///
/// v0.20.1: implements `BaseChatModel` itself, so a tracked LLM can be plugged
/// directly into framework agents (e.g. `FunctionCallingAgent::new`); every
/// `chat`/`stream`/`bind_tools` call inside the agent loop is counted, and
/// `get_usage`/`estimate_cost` reflect the cumulative agent-run usage.
pub struct TokenTrackingLLM<L: BaseChatModel> {
    llm: L,
    counter: Arc<dyn TokenCounter>,
    usage: Arc<Mutex<TrackerTokenUsage>>,
    /// Optional observability sink (v0.20.2): exports a `TokenUsage` event after
    /// each call that reports usage. `None` by default — behavior unchanged.
    metrics_sink: Option<Arc<dyn MetricsSink>>,
    /// Optional cost tracker (B3): prices and aggregates every counted call.
    cost_tracker: Option<Arc<CostTracker>>,
    /// Provider slug used when pricing calls (`"openai"`, ...); `None` prices by
    /// model-only table entries.
    provider: Option<String>,
}

/// Everything needed to close out a streamed call exactly once, whether the
/// consumer drains the stream or drops it early.
struct StreamFinalizeState {
    recorded: Arc<Mutex<TokenUsage>>,
    text: Arc<Mutex<String>>,
    usage: Arc<Mutex<TrackerTokenUsage>>,
    counter: Arc<dyn TokenCounter>,
    estimated_prompt: usize,
    tracker: Option<Arc<CostTracker>>,
    sink: Option<Arc<dyn MetricsSink>>,
    provider: Option<String>,
    model: String,
    trace: Option<String>,
    scope: Option<String>,
    /// Runtime captured when the stream was created, so Drop can still schedule
    /// finalization when the stream is dropped outside `Handle::try_current`.
    handle: Option<tokio::runtime::Handle>,
    /// Serializes finalization attempts; a canceled attempt releases it and a
    /// retry re-runs from the start.
    finalize_lock: Arc<Mutex<()>>,
    /// Stable id for this stream. `CostTracker` uses it to make finalization
    /// idempotent across retries.
    stream_id: u64,
    /// Whether the estimated usage was already added to the tracker's own
    /// cumulative counter.
    usage_added: Arc<AtomicBool>,
    /// Whether the estimated-usage token event was already exported.
    estimate_event_sent: Arc<AtomicBool>,
}

static STREAM_SEQUENCE: AtomicU64 = AtomicU64::new(1);

async fn finalize_stream(state: Arc<StreamFinalizeState>, done: Arc<AtomicBool>) {
    let _guard = state.finalize_lock.lock().await;
    if done.load(Ordering::Acquire) {
        return;
    }

    let (prompt, completion, total) = {
        let recorded = state.recorded.lock().await;
        (
            recorded.prompt_tokens,
            recorded.completion_tokens,
            recorded.total_tokens,
        )
    };
    if prompt > 0 || completion > 0 || total > 0 {
        // Aggregates were recorded chunk by chunk; close the single per-call
        // record and Cost event with the complete stream totals. `stream_id`
        // makes a retry after cancellation a no-op.
        if let Some(tracker) = &state.tracker {
            tracker
                .finish_stream_once(
                    state.stream_id,
                    state.trace.as_deref(),
                    state.scope.as_deref(),
                    state.provider.as_deref(),
                    &state.model,
                    prompt,
                    completion,
                )
                .await;
        }
        done.store(true, Ordering::Release);
        return;
    }

    // The stream never reported usage: estimate from the text delivered so far.
    let completion = state.counter.count_tokens(&state.text.lock().await) as usize;
    let prompt = state.estimated_prompt;
    let total = prompt + completion;
    if !state.usage_added.load(Ordering::Acquire) {
        state.usage.lock().await.add(prompt, completion);
        state.usage_added.store(true, Ordering::Release);
    }
    // Mark the estimate event only after the export returns, so a cancelled
    // export is retried instead of being permanently treated as sent.
    if !state.estimate_event_sent.load(Ordering::Acquire) {
        if let Some(sink) = &state.sink {
            let evt = ObsEvent::TokenUsage(TokenUsageEvent {
                usage: TokenUsage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: total,
                    ..TokenUsage::default()
                },
                trace_id: state.trace.clone(),
                provider: state.provider.clone(),
                model: Some(state.model.clone()),
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_core::token_counter", "token usage export failed: {e}");
            }
        }
        state.estimate_event_sent.store(true, Ordering::Release);
    }
    if let Some(tracker) = &state.tracker {
        tracker
            .record_stream_estimate_once(
                state.stream_id,
                state.trace.as_deref(),
                state.scope.as_deref(),
                state.provider.as_deref(),
                &state.model,
                prompt,
                completion,
            )
            .await;
    }
    done.store(true, Ordering::Release);
}

/// Drop guard that finalizes a streamed call if the consumer stops early.
///
/// The terminal `finish` future calls [`StreamFinalizer::finalize`] on normal
/// completion. Dropping the stream before that future is polled runs the same
/// finalization in a spawned task, so token totals, the per-call cost record,
/// and the Cost event stay consistent.
struct StreamFinalizer {
    state: Arc<StreamFinalizeState>,
    done: Arc<AtomicBool>,
}

impl StreamFinalizer {
    async fn finalize(&self) {
        finalize_stream(self.state.clone(), self.done.clone()).await;
    }
}

impl Drop for StreamFinalizer {
    fn drop(&mut self) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        let handle = tokio::runtime::Handle::try_current()
            .ok()
            .or_else(|| self.state.handle.clone());
        let Some(handle) = handle else {
            return;
        };
        let state = self.state.clone();
        let done = self.done.clone();
        handle.spawn(async move {
            finalize_stream(state, done).await;
        });
    }
}

impl<L: BaseChatModel> TokenTrackingLLM<L> {
    /// Wraps an LLM with a custom counter.
    pub fn new(llm: L, counter: Arc<dyn TokenCounter>) -> Self {
        Self {
            llm,
            counter,
            usage: Arc::new(Mutex::new(TrackerTokenUsage::new())),
            metrics_sink: None,
            cost_tracker: None,
            provider: None,
        }
    }

    /// Wraps with a model-aware Tiktoken counter.
    ///
    /// `gpt-4o` / `gpt-5` / o-series models are counted with `o200k_base`;
    /// other models keep `cl100k_base`.
    pub fn for_openai(llm: L) -> Result<Self, TokenCounterError> {
        let counter = TiktokenCounter::for_model(llm.model_name())?;
        Ok(Self::new(llm, Arc::new(counter)))
    }

    /// Attaches an observability sink: after each call that reports usage the
    /// wrapper exports a `TokenUsage` event (real when the provider reports it,
    /// otherwise the tiktoken estimate). The sink is shared across wrappers
    /// rebuilt by `bind_tools`/`with_temperature`/`with_max_tokens`.
    pub fn with_metrics_sink(mut self, sink: Arc<dyn MetricsSink>) -> Self {
        self.metrics_sink = Some(sink);
        self
    }

    /// Attaches a [`CostTracker`] (B3): every counted call is priced under the
    /// model's provider/id and aggregated on the shared tracker. Share one
    /// `Arc<CostTracker>` across models/runs to get per-run or per-session
    /// totals. The tracker keeps working when the model has no price entry
    /// (tokens/calls counted, cost 0).
    pub fn with_cost_tracker(mut self, tracker: Arc<CostTracker>) -> Self {
        self.cost_tracker = Some(tracker);
        self
    }

    /// Declares the provider slug (`"openai"`, `"anthropic"`, ...) used when
    /// looking up prices. Defaults to `None` (model-only table lookup).
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// Calls the LLM and counts tokens.
    ///
    /// Inherent method (kept for backward compatibility); delegates to
    /// `Self::chat_tracked`. When the model is reached through
    /// `dyn BaseChatModel` (e.g. inside an agent), the trait `chat` takes over —
    /// both count through the same helper, so the two paths never diverge.
    pub async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, L::Error> {
        self.chat_tracked(messages, config).await
    }

    /// Shared counting entry point for the inherent `chat` and the trait `chat`.
    async fn chat_tracked(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, L::Error> {
        let estimated_prompt = self.counter.count_messages(&messages);
        // P0-5: read the per-run cost scope before `config` is moved into the
        // inner model, so we can still attribute the recorded call afterwards.
        let cost_scope = read_cost_scope(config.as_ref()).map(str::to_string);
        let trace_id = read_trace_id(config.as_ref()).map(str::to_string);
        let result = self.llm.chat(messages, config).await?;

        // prefer the real usage returned by the LLM, otherwise use the estimate.
        // `TrackerTokenUsage` and `language_models::TokenUsage` are both usize,
        // so no precision-loss conversion is needed (Q6).
        let (prompt, completion) = result
            .token_usage
            .as_ref()
            .map(|u| (u.prompt_tokens, u.completion_tokens))
            .unwrap_or((
                estimated_prompt as usize,
                self.counter.count_tokens(&result.content) as usize,
            ));

        self.usage.lock().await.add(prompt, completion);

        // Model the call is attributed to (reported by the model, else the
        // configured model name); shared by cost attribution and the exported
        // token-usage event.
        let model = if result.model.is_empty() {
            self.llm.model_name().to_string()
        } else {
            result.model.clone()
        };

        // B3: price the call on the shared tracker (no-op without a tracker;
        // unpriced models aggregate tokens/calls at zero cost).
        if let Some(tracker) = &self.cost_tracker {
            // P0-5: attribute to the enclosing run's cost scope when the config
            // carries one, so concurrent runs sharing this tracker don't bleed
            // spend into each other's incremental budget.
            tracker
                .record_scoped(
                    trace_id.as_deref(),
                    cost_scope.as_deref(),
                    self.provider.as_deref(),
                    self.llm.model_name(),
                    prompt,
                    completion,
                )
                .await;
        }

        // v0.20.2: export a TokenUsage event once counted (real or estimate).
        // Failure is only warned — never propagated to the caller.
        if let Some(sink) = &self.metrics_sink {
            let evt = ObsEvent::TokenUsage(TokenUsageEvent {
                usage: TokenUsage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: result
                        .token_usage
                        .as_ref()
                        .map(|u| u.total_tokens)
                        .unwrap_or(prompt + completion),
                    ..TokenUsage::default()
                },
                trace_id: trace_id.clone(),
                provider: self.provider.clone(),
                model: Some(model),
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_core::token_counter", "token usage export failed: {e}");
            }
        }

        Ok(result)
    }

    /// Returns the cumulative usage
    pub async fn get_usage(&self) -> TrackerTokenUsage {
        self.usage.lock().await.clone()
    }

    /// Resets the statistics
    pub async fn reset(&self) {
        self.usage.lock().await.reset();
    }

    /// Estimates the cost (USD)
    pub async fn estimate_cost(&self, pricing: &ModelPricing) -> f64 {
        let usage = self.get_usage().await;
        pricing.calculate(usage.prompt_tokens, usage.completion_tokens)
    }
}

#[async_trait]
impl<L> Runnable<Vec<Message>, LLMResult> for TokenTrackingLLM<L>
where
    L: BaseChatModel + Send + Sync,
{
    type Error = L::Error;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat_tracked(input, config).await
    }

    async fn stream(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<LLMResult, Self::Error>> + Send>>, Self::Error>
    {
        // `batch` keeps the default `Runnable` implementation (concurrent via
        // `invoke`, which counts each input).
        // Convert the counted `StreamChunk` stream into an `LLMResult` stream,
        // mirroring `OpenAIChat::stream`.
        let model = self.llm.model_name().to_string();
        let stream = self.stream_chat(input, config).await?;
        let stream = stream.map(move |item| match item {
            Ok(chunk) => Ok(LLMResult {
                content: chunk.text,
                model: model.clone(),
                token_usage: chunk.token_usage,
                tool_calls: chunk.tool_calls,
                thinking_content: None,
                finish_reason: None,
            }),
            Err(e) => Err(e),
        });
        Ok(Box::pin(stream))
    }
}

#[async_trait]
impl<L> BaseLanguageModel<Vec<Message>, LLMResult> for TokenTrackingLLM<L>
where
    L: BaseChatModel + Send + Sync,
{
    fn model_name(&self) -> &str {
        self.llm.model_name()
    }

    fn get_num_tokens(&self, text: &str) -> usize {
        self.llm.get_num_tokens(text)
    }

    fn temperature(&self) -> Option<f32> {
        self.llm.temperature()
    }

    fn max_tokens(&self) -> Option<usize> {
        self.llm.max_tokens()
    }

    fn with_temperature(self, temp: f32) -> Self
    where
        Self: Sized,
    {
        // A rebuilt wrapper shares the same counter + usage Arcs, so the count
        // (and cost aggregation) survives parameter overrides.
        Self {
            llm: self.llm.with_temperature(temp),
            counter: self.counter.clone(),
            usage: self.usage.clone(),
            metrics_sink: self.metrics_sink.clone(),
            cost_tracker: self.cost_tracker.clone(),
            provider: self.provider.clone(),
        }
    }

    fn with_max_tokens(self, max: usize) -> Self
    where
        Self: Sized,
    {
        Self {
            llm: self.llm.with_max_tokens(max),
            counter: self.counter.clone(),
            usage: self.usage.clone(),
            metrics_sink: self.metrics_sink.clone(),
            cost_tracker: self.cost_tracker.clone(),
            provider: self.provider.clone(),
        }
    }
}

#[async_trait]
impl<L> BaseChatModel for TokenTrackingLLM<L>
where
    L: BaseChatModel + Send + Sync,
{
    fn cost_tracking(&self) -> Option<(Arc<CostTracker>, Option<String>)> {
        self.cost_tracker
            .clone()
            .map(|tracker| (tracker, self.provider.clone()))
    }

    fn uses_json_tool_protocol(&self) -> bool {
        self.llm.uses_json_tool_protocol()
    }

    async fn chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat_tracked(messages, config).await
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        // Retain streamed text so providers without usage can still be estimated.
        let estimated_prompt = self.counter.count_messages(&messages) as usize;
        let model_name = self.llm.model_name().to_string();
        // P0-5: read the per-run cost scope before `config` is moved into the
        // inner model; the owned value is captured into the counting closure so
        // streaming usage is attributed to the enclosing run's bucket too.
        let cost_scope = read_cost_scope(config.as_ref()).map(str::to_string);
        let trace_id = read_trace_id(config.as_ref()).map(str::to_string);
        let stream = self.llm.stream_chat(messages, config).await?;
        let usage = self.usage.clone();
        let sink = self.metrics_sink.clone();
        let cost_tracker = self.cost_tracker.clone();
        let provider = self.provider.clone();
        // A stream may carry `token_usage` on several chunks. Compatible
        // endpoints report running cumulative totals, so record the delta of
        // each component as soon as it grows. Deferring everything to the end
        // of the stream would lose the whole call when the provider errors or
        // the consumer stops polling early: dropping the stream skips the
        // terminal future entirely.
        let recorded: Arc<Mutex<TokenUsage>> = Arc::new(Mutex::new(TokenUsage::default()));
        let text = Arc::new(Mutex::new(String::new()));
        let finalizer = StreamFinalizer {
            state: Arc::new(StreamFinalizeState {
                recorded: recorded.clone(),
                text: text.clone(),
                usage: usage.clone(),
                counter: self.counter.clone(),
                estimated_prompt,
                tracker: cost_tracker.clone(),
                sink: sink.clone(),
                provider: provider.clone(),
                model: model_name.clone(),
                trace: trace_id.clone(),
                scope: cost_scope.clone(),
                handle: tokio::runtime::Handle::try_current().ok(),
                finalize_lock: Arc::new(Mutex::new(())),
                stream_id: STREAM_SEQUENCE.fetch_add(1, Ordering::Relaxed),
                usage_added: Arc::new(AtomicBool::new(false)),
                estimate_event_sent: Arc::new(AtomicBool::new(false)),
            }),
            done: Arc::new(AtomicBool::new(false)),
        };
        let stream = stream.then(move |item| {
            let recorded = recorded.clone();
            let text = text.clone();
            let usage = usage.clone();
            let sink = sink.clone();
            let cost_tracker = cost_tracker.clone();
            let provider = provider.clone();
            let model_name = model_name.clone();
            let cost_scope = cost_scope.clone();
            let trace_id = trace_id.clone();
            async move {
                if let Ok(chunk) = &item {
                    text.lock().await.push_str(&chunk.text);
                    if let Some(reported) = &chunk.token_usage {
                        let (prompt, completion, first_usage) = {
                            let mut recorded = recorded.lock().await;
                            let first_usage = recorded.prompt_tokens == 0
                                && recorded.completion_tokens == 0
                                && recorded.total_tokens == 0;
                            let prompt = reported
                                .prompt_tokens
                                .saturating_sub(recorded.prompt_tokens);
                            let completion = reported
                                .completion_tokens
                                .saturating_sub(recorded.completion_tokens);
                            recorded.prompt_tokens =
                                recorded.prompt_tokens.max(reported.prompt_tokens);
                            recorded.completion_tokens =
                                recorded.completion_tokens.max(reported.completion_tokens);
                            recorded.total_tokens =
                                recorded.total_tokens.max(reported.total_tokens);
                            (prompt, completion, first_usage)
                        };
                        if prompt > 0 || completion > 0 {
                            usage.lock().await.add(prompt, completion);
                            if let Some(tracker) = &cost_tracker {
                                if first_usage {
                                    tracker
                                        .begin_stream_scoped(
                                            cost_scope.as_deref(),
                                            provider.as_deref(),
                                            &model_name,
                                            prompt,
                                            completion,
                                        )
                                        .await;
                                } else {
                                    // Later chunks of the same streaming call
                                    // must not count as extra model calls.
                                    tracker
                                        .record_stream_increment_scoped(
                                            cost_scope.as_deref(),
                                            provider.as_deref(),
                                            &model_name,
                                            prompt,
                                            completion,
                                        )
                                        .await;
                                }
                            }
                            if let Some(sink) = &sink {
                                // Emit the delta, not a running snapshot: sinks
                                // that sum token events would otherwise count
                                // the same tokens once per chunk.
                                let evt = ObsEvent::TokenUsage(TokenUsageEvent {
                                    usage: TokenUsage {
                                        prompt_tokens: prompt,
                                        completion_tokens: completion,
                                        total_tokens: prompt + completion,
                                        ..TokenUsage::default()
                                    },
                                    trace_id: trace_id.clone(),
                                    provider: provider.clone(),
                                    model: Some(model_name.clone()),
                                });
                                if let Err(e) = sink.export(&evt).await {
                                    log::warn!(
                                        target: "lc_core::token_counter",
                                        "token usage export failed: {e}"
                                    );
                                }
                            }
                        }
                    }
                }
                item
            }
        });
        let finish = futures_util::stream::once(async move {
            // Normal completion: close out once. If the consumer drops the
            // stream before this future is polled, `StreamFinalizer`'s Drop
            // runs the same finalization in a spawned task.
            finalizer.finalize().await;
            None::<Result<StreamChunk, L::Error>>
        })
        .filter_map(|item| async move { item });
        Ok(Box::pin(stream.chain(finish)))
    }

    fn bind_tools(
        &self,
        tools: Vec<ToolDefinition>,
    ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
        // Bind tools on the inner model, then re-wrap the bound model in a
        // `TokenTrackingLLM` sharing the same counter + usage Arcs, so counting
        // survives tool binding. Requires the `Box<dyn BaseChatModel>` glue
        // (S3) so the box itself satisfies `L: BaseChatModel`.
        let bound = self.llm.bind_tools(tools)?;
        Some(Box::new(TokenTrackingLLM {
            llm: bound,
            counter: self.counter.clone(),
            usage: self.usage.clone(),
            metrics_sink: self.metrics_sink.clone(),
            cost_tracker: self.cost_tracker.clone(),
            provider: self.provider.clone(),
        }))
    }
}

/// Model pricing (per 1K tokens, USD)
pub struct ModelPricing {
    /// Per-1K prompt token price (USD)
    pub prompt_price_per_1k: f64,
    /// Per-1K completion token price (USD)
    pub completion_price_per_1k: f64,
}

impl ModelPricing {
    /// Creates custom model pricing.
    pub fn new(prompt: f64, completion: f64) -> Self {
        Self {
            prompt_price_per_1k: prompt,
            completion_price_per_1k: completion,
        }
    }

    /// gpt-4o-mini pricing (USD / 1K tokens)
    pub fn gpt4o_mini() -> Self {
        Self::new(0.15, 0.60)
    }

    /// gpt-4o pricing (USD / 1K tokens)
    pub fn gpt4o() -> Self {
        Self::new(2.50, 10.00)
    }

    /// Calculates the cost
    pub fn calculate(&self, prompt: usize, completion: usize) -> f64 {
        (prompt as f64 / 1000.0) * self.prompt_price_per_1k
            + (completion as f64 / 1000.0) * self.completion_price_per_1k
    }
}

#[async_trait]
impl<L> LogprobChatModel for TokenTrackingLLM<L>
where
    L: BaseChatModel + LogprobChatModel + Send + Sync,
{
    type Error = <L as LogprobChatModel>::Error;

    async fn chat_with_logprobs(
        &self,
        messages: Vec<Message>,
        top_logprobs: usize,
        config: Option<RunnableConfig>,
    ) -> Result<LogprobResult, Self::Error> {
        let estimated_prompt = self.counter.count_messages(&messages);
        let cost_scope = read_cost_scope(config.as_ref()).map(str::to_string);
        let trace_id = read_trace_id(config.as_ref()).map(str::to_string);

        let result = self
            .llm
            .chat_with_logprobs(messages, top_logprobs, config)
            .await?;

        let (prompt, completion) = result
            .token_usage
            .as_ref()
            .map(|usage| (usage.prompt_tokens, usage.completion_tokens))
            .unwrap_or((
                estimated_prompt as usize,
                self.counter.count_tokens(&result.content) as usize,
            ));

        self.usage.lock().await.add(prompt, completion);

        let model = if result.model.is_empty() {
            self.llm.model_name().to_string()
        } else {
            result.model.clone()
        };

        if let Some(tracker) = &self.cost_tracker {
            tracker
                .record_scoped(
                    trace_id.as_deref(),
                    cost_scope.as_deref(),
                    self.provider.as_deref(),
                    self.llm.model_name(),
                    prompt,
                    completion,
                )
                .await;
        }

        if let Some(sink) = &self.metrics_sink {
            let event = ObsEvent::TokenUsage(TokenUsageEvent {
                usage: TokenUsage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: result
                        .token_usage
                        .as_ref()
                        .map(|usage| usage.total_tokens)
                        .unwrap_or(prompt + completion),
                    ..TokenUsage::default()
                },
                trace_id,
                provider: self.provider.clone(),
                model: Some(model),
            });
            if let Err(error) = sink.export(&event).await {
                log::warn!(
                    target: "lc_core::token_counter",
                    "token usage export failed: {error}"
                );
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_pricing_gpt4o_mini() {
        let p = ModelPricing::gpt4o_mini();
        // 1000 prompt * 0.15/1k + 1000 completion * 0.60/1k = 0.75
        let cost = p.calculate(1000, 1000);
        assert!((cost - 0.75).abs() < 0.001);
    }

    #[test]
    fn test_model_pricing_zero() {
        let p = ModelPricing::gpt4o_mini();
        assert_eq!(p.calculate(0, 0), 0.0);
    }

    #[test]
    fn test_model_pricing_custom() {
        let p = ModelPricing::new(1.0, 2.0);
        // 500 * 1.0/1k + 250 * 2.0/1k = 0.5 + 0.5 = 1.0
        let cost = p.calculate(500, 250);
        assert!((cost - 1.0).abs() < 0.001);
    }

    // NOTE: Tests that require OpenAIChat live in the lc-providers crate
    // because lc-core cannot depend on lc-providers (circular dependency).
    // The TokenTrackingLLM integration is tested there instead.

    use crate::language_models::TokenUsage;
    use crate::observability::ObsError;
    use crate::token_counter::CharRatioCounter;

    /// Mock model driving the `TokenTrackingLLM` trait tests (v0.20.1).
    #[derive(Debug, Clone)]
    struct MockChatModel {
        /// Usage reported by `chat`; `None` = provider reports no usage.
        chat_usage: Option<TokenUsage>,
        /// Usage reported on the final streaming chunk; `None` = none in stream.
        stream_usage: Option<TokenUsage>,
        /// Whether `bind_tools` succeeds (tool-capable mock).
        tool_capable: bool,
        /// F-15 harness: emit many chunks, every one carrying `stream_usage`
        /// (compatible endpoints report running usage totals per delta).
        stream_usage_every_chunk: bool,
    }

    #[derive(Debug)]
    struct MockError;

    impl std::fmt::Display for MockError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "mock error")
        }
    }

    impl std::error::Error for MockError {}

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockChatModel {
        type Error = MockError;

        async fn invoke(
            &self,
            input: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.chat(input, config).await
        }
    }

    #[async_trait]
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockChatModel {
        fn model_name(&self) -> &str {
            "mock-model"
        }

        fn get_num_tokens(&self, text: &str) -> usize {
            text.len() / 4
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
                content: "mock reply".to_string(),
                model: "mock-model".to_string(),
                token_usage: self.chat_usage.clone(),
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
            let chunks: Vec<Result<StreamChunk, Self::Error>> = if self.stream_usage_every_chunk {
                // F-15: 10 deltas, every one carrying the same usage (as some
                // compatible endpoints report per chunk).
                (0..10_u32)
                    .map(|_| {
                        Ok(StreamChunk {
                            thinking_content: None,
                            text: "x".to_string(),
                            token_usage: self.stream_usage.clone(),
                            tool_calls: None,
                            finish_reason: None,
                        })
                    })
                    .collect()
            } else {
                vec![
                    Ok(StreamChunk::new("hello")),
                    Ok(StreamChunk {
                        thinking_content: None,
                        text: " world".to_string(),
                        token_usage: self.stream_usage.clone(),
                        tool_calls: None,
                        finish_reason: None,
                    }),
                ]
            };
            Ok(Box::pin(futures_util::stream::iter(chunks)))
        }

        fn bind_tools(
            &self,
            _tools: Vec<ToolDefinition>,
        ) -> Option<Box<dyn BaseChatModel<Error = Self::Error> + Send + Sync>> {
            self.tool_capable.then(|| {
                Box::new(self.clone()) as Box<dyn BaseChatModel<Error = MockError> + Send + Sync>
            })
        }
    }

    fn tracked_mock(
        chat_usage: Option<TokenUsage>,
        tool_capable: bool,
    ) -> TokenTrackingLLM<MockChatModel> {
        TokenTrackingLLM::new(
            MockChatModel {
                chat_usage,
                stream_usage: None,
                tool_capable,
                stream_usage_every_chunk: false,
            },
            Arc::new(CharRatioCounter::new(4)),
        )
    }

    #[tokio::test]
    async fn chat_accumulates_real_usage_across_calls() {
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 20,
                total_tokens: 120,
                ..TokenUsage::default()
            }),
            false,
        );
        let msgs = vec![Message::human("hi")];
        tracked.chat(msgs.clone(), None).await.unwrap();
        tracked.chat(msgs, None).await.unwrap();

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 200);
        assert_eq!(usage.completion_tokens, 40);
        assert_eq!(usage.total_tokens, 240);
    }

    #[tokio::test]
    async fn chat_via_dyn_base_chat_model_counts() {
        // The agent path reaches `TokenTrackingLLM` through `dyn BaseChatModel`,
        // so the trait impl (not the inherent method) must count.
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 7,
                completion_tokens: 3,
                total_tokens: 10,
                ..TokenUsage::default()
            }),
            false,
        );
        let model: &dyn BaseChatModel<Error = MockError> = &tracked;
        model.chat(vec![Message::human("hi")], None).await.unwrap();

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 7);
        assert_eq!(usage.completion_tokens, 3);
    }

    #[tokio::test]
    async fn chat_estimates_when_provider_reports_no_usage() {
        let tracked = tracked_mock(None, false);
        tracked
            .chat(vec![Message::human("hello world")], None)
            .await
            .unwrap();

        let usage = tracked.get_usage().await;
        assert!(usage.prompt_tokens > 0, "prompt should be estimated");
        assert!(
            usage.completion_tokens > 0,
            "completion should be estimated"
        );
    }

    #[tokio::test]
    async fn stream_chat_accumulates_real_usage() {
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 50,
                completion_tokens: 15,
                total_tokens: 65,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: false,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)));

        let stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;
        assert_eq!(items.len(), 2);
        assert!(items[0].is_ok());

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 50);
        assert_eq!(usage.completion_tokens, 15);
    }

    /// F-15: compatible endpoints report `token_usage` on every delta chunk
    /// (running totals). The once-guard must make usage/cost counted exactly once
    /// per stream, not once per chunk.
    #[tokio::test]
    async fn stream_with_usage_on_every_chunk_counts_once() {
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 20,
                total_tokens: 120,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: true, // 10 deltas, all carrying usage
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)));

        let stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;
        assert_eq!(items.len(), 10);

        // Counted once (single chunk's usage), not multiplied by 10.
        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 20);
        assert_eq!(usage.total_tokens, 120);
    }

    /// Usage reported before the consumer stops polling must already be
    /// recorded: dropping the stream skips the terminal accounting future.
    #[tokio::test]
    async fn stream_usage_is_recorded_without_reaching_the_end() {
        use crate::cost::{ModelPrice, PricingTable};

        let table = PricingTable::new().with("mock", "mock-model", ModelPrice::new(1.0, 2.0));
        let tracker = Arc::new(CostTracker::new(Arc::new(table)));
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 20,
                total_tokens: 120,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: true,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)))
            .with_provider("mock")
            .with_cost_tracker(tracker.clone());

        let mut stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 20);
        assert_eq!(usage.total_tokens, 120);
        // The Drop finalizer closes the per-call record and cost event even
        // though the terminal future never ran.
        assert_eq!(tracker.records().await.len(), 1);
        assert!((tracker.total_cost_usd().await - 0.14).abs() < 1e-9);
    }

    #[tokio::test]
    async fn stream_estimate_is_recorded_without_reaching_the_end() {
        let tracker = Arc::new(CostTracker::with_builtin_prices());
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: None,
            tool_capable: false,
            stream_usage_every_chunk: false,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)))
            .with_cost_tracker(tracker.clone());

        let mut stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        assert!(stream.next().await.is_some());
        drop(stream);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        let usage = tracked.get_usage().await;
        assert!(usage.total_tokens > 0, "estimate should still be recorded");
        assert_eq!(tracker.records().await.len(), 1);
        assert_eq!(tracker.report().await.calls, 1);
    }

    #[tokio::test]
    async fn runnable_stream_counts_through_stream_chat() {
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 5,
                completion_tokens: 5,
                total_tokens: 10,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: false,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)));

        let stream = tracked
            .stream(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;
        assert_eq!(items.len(), 2);
        assert!(items[0].is_ok());

        let usage = tracked.get_usage().await;
        assert_eq!(usage.total_tokens, 10);
    }

    #[tokio::test]
    async fn bind_tools_keeps_shared_usage() {
        // bind_tools re-wraps the boxed model in a `TokenTrackingLLM` sharing the
        // same usage `Arc`; counting must continue after tools are attached.
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 4,
                total_tokens: 14,
                ..TokenUsage::default()
            }),
            true,
        );

        let bound = tracked
            .bind_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get current weather",
            )])
            .expect("tool-capable mock must bind");
        bound.chat(vec![Message::human("hi")], None).await.unwrap();

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 4);
    }

    #[test]
    fn bind_tools_returns_none_when_model_incapable() {
        let tracked = tracked_mock(None, false);
        assert!(tracked
            .bind_tools(vec![ToolDefinition::new("t", "t")])
            .is_none());
    }

    #[test]
    fn base_model_metadata_passthrough() {
        let tracked = tracked_mock(None, false);
        assert_eq!(tracked.model_name(), "mock-model");
        // "hello world" = 11 bytes, / 4 = 2
        assert_eq!(tracked.get_num_tokens("hello world"), 2);
    }

    #[tokio::test]
    async fn with_temperature_preserves_usage() {
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 3,
                completion_tokens: 1,
                total_tokens: 4,
                ..TokenUsage::default()
            }),
            false,
        );
        let tracked = tracked.with_temperature(0.5).with_max_tokens(128);
        tracked
            .chat(vec![Message::human("hi")], None)
            .await
            .unwrap();

        let usage = tracked.get_usage().await;
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 1);
    }

    // --- v0.20.2: observability sink ---------------------------------------

    /// Mock sink recording events in a shared buffer.
    struct MockSink {
        events: Arc<Mutex<Vec<ObsEvent>>>,
        fail: bool,
    }

    #[async_trait]
    impl MetricsSink for MockSink {
        async fn export(&self, event: &ObsEvent) -> Result<(), ObsError> {
            if self.fail {
                return Err(ObsError::Transport("mock failure".to_string()));
            }
            self.events.lock().await.push(event.clone());
            Ok(())
        }
    }

    fn tracked_mock_with_sink(
        tool_capable: bool,
        events: Arc<Mutex<Vec<ObsEvent>>>,
    ) -> (TokenTrackingLLM<MockChatModel>, Arc<Mutex<Vec<ObsEvent>>>) {
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 20,
                total_tokens: 120,
                ..TokenUsage::default()
            }),
            tool_capable,
        )
        .with_metrics_sink(Arc::new(MockSink {
            events: events.clone(),
            fail: false,
        }));
        (tracked, events)
    }

    #[tokio::test]
    async fn with_metrics_sink_exports_token_usage_after_chat() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let (tracked, events) = tracked_mock_with_sink(false, events);

        tracked
            .chat(vec![Message::human("hi")], None)
            .await
            .unwrap();

        let captured = events.lock().await;
        assert_eq!(captured.len(), 1);
        match &captured[0] {
            ObsEvent::TokenUsage(u) => {
                assert_eq!(u.usage.prompt_tokens, 100);
                assert_eq!(u.usage.completion_tokens, 20);
                assert_eq!(u.usage.total_tokens, 120);
            }
            ObsEvent::AgentMetrics(_) => panic!("unexpected event kind"),
            ObsEvent::Cost(_) => panic!("unexpected event kind"),
            ObsEvent::RunError(_) => panic!("unexpected event kind"),
        }
    }

    #[tokio::test]
    async fn stream_chat_exports_usage_when_sink_attached() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 50,
                completion_tokens: 15,
                total_tokens: 65,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: false,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)))
            .with_metrics_sink(Arc::new(MockSink {
                events: events.clone(),
                fail: false,
            }));

        let stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;
        assert_eq!(items.len(), 2);
        assert!(items[0].is_ok());

        let captured = events.lock().await;
        assert_eq!(captured.len(), 1);
        match &captured[0] {
            ObsEvent::TokenUsage(u) => assert_eq!(u.usage.total_tokens, 65),
            ObsEvent::AgentMetrics(_) => panic!("unexpected event kind"),
            ObsEvent::Cost(_) => panic!("unexpected event kind"),
            ObsEvent::RunError(_) => panic!("unexpected event kind"),
        }
    }

    #[tokio::test]
    async fn sink_export_failure_is_warned_and_flow_continues() {
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 4,
                total_tokens: 14,
                ..TokenUsage::default()
            }),
            false,
        )
        .with_metrics_sink(Arc::new(MockSink {
            events: Arc::new(Mutex::new(Vec::new())),
            fail: true,
        }));

        let result = tracked.chat(vec![Message::human("hi")], None).await;
        assert!(result.is_ok(), "export failure must not propagate");

        let usage = tracked.get_usage().await;
        assert_eq!(usage.total_tokens, 14);
    }

    #[tokio::test]
    async fn bind_tools_keeps_metrics_sink_attached() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let (tracked, events) = tracked_mock_with_sink(true, events);

        let bound = tracked
            .bind_tools(vec![ToolDefinition::new(
                "get_weather",
                "Get current weather",
            )])
            .expect("tool-capable mock must bind");
        bound.chat(vec![Message::human("hi")], None).await.unwrap();

        let captured = events.lock().await;
        assert_eq!(captured.len(), 1);
        match &captured[0] {
            ObsEvent::TokenUsage(u) => assert_eq!(u.usage.prompt_tokens, 100),
            ObsEvent::AgentMetrics(_) => panic!("unexpected event kind"),
            ObsEvent::Cost(_) => panic!("unexpected event kind"),
            ObsEvent::RunError(_) => panic!("unexpected event kind"),
        }
    }

    // --- B3: CostTracker integration ---------------------------------------

    use crate::cost::{CostTracker, ModelPrice, PricingTable};

    #[tokio::test]
    async fn unpriced_stream_without_usage_is_recorded() {
        let tracker = Arc::new(CostTracker::new(Arc::new(PricingTable::new())));
        let tracked = tracked_mock(None, false).with_cost_tracker(tracker.clone());
        let config =
            RunnableConfig::new().with_metadata(RUN_META_COST_SCOPE, serde_json::json!("run-1"));
        let chunks: Vec<_> = tracked
            .stream_chat(vec![Message::human("hello")], Some(config))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(chunks.iter().all(Result::is_ok));
        assert_eq!(tracker.report().await.unpriced_calls, 1);
        assert_eq!(tracker.run_cost_breakdown("run-1").await.unpriced_calls, 1);
    }

    #[tokio::test]
    async fn chat_prices_calls_on_shared_cost_tracker() {
        let table = PricingTable::new().with("mock", "mock-model", ModelPrice::new(2.0, 8.0));
        let tracker = Arc::new(CostTracker::new(Arc::new(table)));
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 1000,
                completion_tokens: 500,
                total_tokens: 1500,
                ..TokenUsage::default()
            }),
            false,
        )
        .with_provider("mock")
        .with_cost_tracker(tracker.clone());

        tracked
            .chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        tracked
            .chat(vec![Message::human("hi")], None)
            .await
            .unwrap();

        // 2 * (1000*2/1k + 500*8/1k) = 2 * 6 = 12
        assert_eq!(tracker.total_cost_usd().await, 12.0);
        let report = tracker.report().await;
        assert_eq!(report.calls, 2);
        assert_eq!(report.by_model["mock/mock-model"].cost_usd, 12.0);
    }

    #[tokio::test]
    async fn stream_prices_terminal_usage_on_cost_tracker() {
        let table = PricingTable::new().with("mock", "mock-model", ModelPrice::new(1.0, 2.0));
        let tracker = Arc::new(CostTracker::new(Arc::new(table)));
        let llm = MockChatModel {
            chat_usage: None,
            stream_usage: Some(TokenUsage {
                prompt_tokens: 1000,
                completion_tokens: 1000,
                total_tokens: 2000,
                ..TokenUsage::default()
            }),
            tool_capable: false,
            stream_usage_every_chunk: false,
        };
        let tracked = TokenTrackingLLM::new(llm, Arc::new(CharRatioCounter::new(4)))
            .with_provider("mock")
            .with_cost_tracker(tracker.clone());

        let stream = tracked
            .stream_chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let _: Vec<_> = stream.collect().await;

        // 1000*1/1k + 1000*2/1k = 3
        assert_eq!(tracker.total_cost_usd().await, 3.0);
    }

    #[tokio::test]
    async fn cost_tracker_survives_temperature_and_tool_rebuilds() {
        // "mock-model" is not in the built-in table: calls count but price zero.
        let tracker = Arc::new(CostTracker::with_builtin_prices());
        let tracked = tracked_mock(
            Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 10,
                total_tokens: 20,
                ..TokenUsage::default()
            }),
            true,
        )
        .with_cost_tracker(tracker.clone());

        let rebuilt = tracked.with_temperature(0.1).with_max_tokens(64);
        rebuilt
            .chat(vec![Message::human("hi")], None)
            .await
            .unwrap();
        let bound = rebuilt
            .bind_tools(vec![ToolDefinition::new("t", "t")])
            .unwrap();
        bound.chat(vec![Message::human("hi")], None).await.unwrap();

        // Unpriced "mock-model" => cost 0, but both rebuilt wrappers count.
        assert_eq!(tracker.report().await.calls, 2);
        assert_eq!(tracker.total_cost_usd().await, 0.0);
    }
}
