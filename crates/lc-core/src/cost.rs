//! Unified cost tracking (B3, 0.22.4).
//!
//! Per provider/model pricing, cumulative USD spend aggregation per run or
//! session, and hard budget enforcement. A single [`CostTracker`] is shared
//! (`Arc`) across every LLM call of a run — or across multiple runs of one
//! session — and [`CostTracker::record`] prices each call through its
//! [`PricingTable`], aggregates the totals, and optionally emits a
//! [`crate::observability::ObsEvent::Cost`] record.
//!
//! Design notes:
//! - Prices are quoted **USD per 1,000 tokens** (matching the legacy
//!   [`crate::token_counter::ModelPricing`]); zero is a valid price (local /
//!   OSS models).
//! - Calls to models absent from the table are still counted (calls/tokens)
//!   with unpriced calls marked separately. Budgeted executors reject calls
//!   whose model price is unknown.
//! - The tracker only *measures*. The hard stop lives next to the existing
//!   budget gates (`lc-agents::executor::BudgetConfig::max_cost_usd`), keeping
//!   enforcement policy out of the measurement primitive.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;

use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::language_models::TokenUsage;
use crate::observability::{MetricsSink, ObsEvent};

/// Price of one model, in USD per 1,000 tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    /// USD per 1,000 **input** (prompt) tokens.
    pub input_per_1k: f64,
    /// USD per 1,000 **output** (completion) tokens.
    pub output_per_1k: f64,
}

impl ModelPrice {
    /// Creates a price entry.
    pub fn new(input_per_1k: f64, output_per_1k: f64) -> Self {
        Self {
            input_per_1k,
            output_per_1k,
        }
    }

    /// Free entry (local / open-source / self-hosted model).
    pub fn free() -> Self {
        Self::new(0.0, 0.0)
    }

    /// Prices one call. Pure function — the core of the whole tracker.
    pub fn cost_of(&self, prompt_tokens: usize, completion_tokens: usize) -> f64 {
        (prompt_tokens as f64 / 1000.0) * self.input_per_1k
            + (completion_tokens as f64 / 1000.0) * self.output_per_1k
    }

    /// Single comparable cost figure for routing weights, assuming a
    /// representative 3:1 prompt:completion traffic mix (75% input, 25%
    /// output). Callers that know their real mix should price calls directly.
    pub fn blended_per_1k(&self) -> f64 {
        0.75 * self.input_per_1k + 0.25 * self.output_per_1k
    }
}

/// Provider/model pricing table.
///
/// Lookup keys on `(provider, model)`; entries whose provider is `None` act as
/// model-only fallbacks (matched when no provider-qualified entry exists).
#[derive(Debug, Clone, Default)]
pub struct PricingTable {
    qualified: HashMap<(String, String), ModelPrice>,
    model_only: HashMap<String, ModelPrice>,
}

impl PricingTable {
    /// Empty table (every call prices at zero).
    pub fn new() -> Self {
        Self::default()
    }

    /// Built-in snapshot of common models (USD/1K, as of 2026-09).
    ///
    /// This is a convenience seed, not a maintained source of truth: provider
    /// prices change frequently. Fetch a current [`crate::model_registry::ModelRegistry`]
    /// remotely and convert it with [`PricingTable::from_registry`] for
    /// production accounting.
    pub fn builtin() -> Self {
        let mut t = Self::new();
        for (provider, model, input, output) in [
            ("openai", "gpt-4o", 2.5, 10.0),
            ("openai", "gpt-4o-mini", 0.15, 0.60),
            ("openai", "gpt-4.1", 2.0, 8.0),
            ("openai", "gpt-4.1-mini", 0.40, 1.60),
            ("openai", "o4-mini", 1.10, 4.40),
            ("anthropic", "claude-3-5-sonnet-latest", 3.0, 15.0),
            ("anthropic", "claude-3-5-haiku-latest", 0.80, 4.0),
            ("google", "gemini-1.5-pro", 1.25, 5.0),
            ("google", "gemini-1.5-flash", 0.075, 0.30),
            ("groq", "llama-3.3-70b-versatile", 0.59, 0.79),
            ("groq", "llama-3.1-8b-instant", 0.05, 0.08),
            ("deepseek", "deepseek-chat", 0.27, 1.10),
        ] {
            t.insert(Some(provider), model, ModelPrice::new(input, output));
        }
        t
    }

    /// Adds/replaces a qualified entry; returns the table for chaining.
    pub fn with(
        mut self,
        provider: impl Into<String>,
        model: impl Into<String>,
        price: ModelPrice,
    ) -> Self {
        self.insert(Some(provider), model, price);
        self
    }

    /// Adds/replaces a model-only fallback entry.
    pub fn with_model_only(mut self, model: impl Into<String>, price: ModelPrice) -> Self {
        self.insert(Option::<&str>::None, model, price);
        self
    }

    /// Inserts an entry. `provider = None` registers a model-only fallback.
    pub fn insert(
        &mut self,
        provider: Option<impl Into<String>>,
        model: impl Into<String>,
        price: ModelPrice,
    ) {
        let model = model.into();
        match provider {
            Some(provider) => {
                self.qualified.insert((provider.into(), model), price);
            }
            None => {
                self.model_only.insert(model, price);
            }
        }
    }

    /// Lookup: provider-qualified first, then the model-only fallback.
    pub fn get(&self, provider: Option<&str>, model: &str) -> Option<&ModelPrice> {
        if let Some(provider) = provider {
            if let Some(price) = self
                .qualified
                .get(&(provider.to_string(), model.to_string()))
            {
                return Some(price);
            }
        }
        self.model_only.get(model)
    }

    /// Number of registered entries.
    pub fn len(&self) -> usize {
        self.qualified.len() + self.model_only.len()
    }

    /// Whether no entry is registered.
    pub fn is_empty(&self) -> bool {
        self.qualified.is_empty() && self.model_only.is_empty()
    }

    /// Builds a table from a model registry (qualified entries only).
    pub fn from_registry(registry: &crate::model_registry::ModelRegistry) -> Self {
        let mut table = Self::new();
        for info in registry.models() {
            table.insert(Some(info.provider.clone()), info.id.clone(), info.price);
        }
        table
    }
}

/// One priced LLM call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostRecord {
    /// Provider slug (`"openai"`, `"anthropic"`, ...); `None` when the caller
    /// did not declare one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Model id as reported by the model.
    pub model: String,
    /// Prompt tokens of the call.
    pub prompt_tokens: usize,
    /// Completion tokens of the call.
    pub completion_tokens: usize,
    /// Priced USD cost (0.0 when the table has no entry).
    pub cost_usd: f64,
    /// Whether a price was configured for this model.
    #[serde(default)]
    pub priced: bool,
}

/// Aggregated spend of one `(provider, model)` key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelSpend {
    /// Number of calls.
    pub calls: usize,
    /// Calls for which no price was configured.
    #[serde(default)]
    pub unpriced_calls: usize,
    /// Cumulative prompt tokens.
    pub prompt_tokens: usize,
    /// Cumulative completion tokens.
    pub completion_tokens: usize,
    /// Cumulative USD spend.
    pub cost_usd: f64,
}

/// Kind of spend a [`CostTracker`] buckets (成本门纳入工具/嵌入). The budget
/// gate reads a scope's `total`, so tool / embedding spend recorded via
/// [`CostTracker::record_cost_scoped`] joins LLM spend under the same run budget;
/// the per-type buckets feed layered aggregation and reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CostType {
    /// LLM generation spend (priced via the pricing table on token counts).
    Llm,
    /// Tool-invocation spend (caller-priced, e.g. a web-search API call).
    Tool,
    /// Embedding-model spend (caller-priced).
    Embedding,
}

/// Per-scope spend split by cost type. The budget gate reads `total`; the
/// per-type fields feed `run_cost_usd_by_type` and layered reporting.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScopeCosts {
    /// Cumulative spend across every cost type in this scope (what the budget
    /// gate and [`CostTracker::run_cost_usd`] read).
    pub total: f64,
    /// LLM-generation spend.
    pub llm: f64,
    /// LLM calls for which no price was configured.
    #[serde(default)]
    pub unpriced_calls: usize,
    /// Tool-invocation spend.
    pub tool: f64,
    /// Embedding spend.
    pub embedding: f64,
}

/// Point-in-time aggregate report of a [`CostTracker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostReport {
    /// Optional run/session label the tracker was scoped with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Total calls recorded.
    pub calls: usize,
    /// Total prompt tokens.
    pub prompt_tokens: usize,
    /// Total completion tokens.
    pub completion_tokens: usize,
    /// Total USD spend across all models.
    pub total_cost_usd: f64,
    /// Total LLM calls without configured pricing.
    #[serde(default)]
    pub unpriced_calls: usize,
    /// Per-model breakdown keyed `"<provider>/<model>"` (or `"<model>"` when no
    /// provider was declared).
    pub by_model: HashMap<String, ModelSpend>,
}

#[derive(Default)]
struct Inner {
    calls: usize,
    prompt_tokens: usize,
    completion_tokens: usize,
    total_cost_usd: f64,
    by_model: HashMap<String, ModelSpend>,
    records: Vec<CostRecord>,
    /// Per-run scoped spend (P0-5). Maps a run-scope label to the USD that
    /// scope alone spent. Concurrent runs sharing one tracker each write their
    /// own key here so budget gates can read `run_cost_usd(scope)` instead of
    /// the global `total_cost_usd()` and never cross-contaminate each other's
    /// incremental spend. Value is split per [`CostType`] so tool / embedding
    /// spend recorded into a scope rolls into its budget too. Unscoped `record`
    /// calls fold into a `None`-keyed bucket so the global aggregate remains the
    /// union of all scopes.
    by_scope: HashMap<Option<String>, ScopeCosts>,
    /// Stream ids whose finalization already applied. A canceled finalizer is
    /// retried by the Drop guard; this set makes the retry a no-op instead of
    /// counting the call, tokens, and record a second time.
    finalized_streams: HashSet<u64>,
    /// Insertion order for `finalized_streams`, so the cap evicts only the
    /// oldest ids instead of clearing the whole table (which would re-admit a
    /// just-finalized stream and double-count its retry).
    finalized_order: VecDeque<u64>,
    /// Stream ids whose Cost event was already exported. Kept separate from
    /// accounting so a retry can re-send an event that was cancelled mid-export
    /// without recording the call again.
    notified_streams: HashSet<u64>,
}

/// Caps the set of finalized stream ids, evicting oldest-first.
const MAX_TRACKED_STREAMS: usize = 100_000;

/// Claims `stream_id` for accounting; `false` means it already ran.
fn claim_stream(inner: &mut Inner, stream_id: u64) -> bool {
    if inner.finalized_streams.contains(&stream_id) {
        return false;
    }
    while inner.finalized_order.len() >= MAX_TRACKED_STREAMS {
        match inner.finalized_order.pop_front() {
            Some(oldest) => {
                inner.finalized_streams.remove(&oldest);
                inner.notified_streams.remove(&oldest);
            }
            None => break,
        }
    }
    inner.finalized_streams.insert(stream_id);
    inner.finalized_order.push_back(stream_id);
    true
}

/// Thread-safe cumulative cost tracker.
///
/// Construct once per run (or share one per session), attach it to a
/// [`crate::token_counter::TokenTrackingLLM`] with
/// `with_cost_tracker`, optionally share the same `Arc` with an
/// `AgentExecutor::with_cost_tracker` for hard budget enforcement.
pub struct CostTracker {
    table: Arc<PricingTable>,
    scope: Option<String>,
    sink: Option<Arc<dyn MetricsSink>>,
    inner: Mutex<Inner>,
    /// Per-stream notification locks. A global lock let one stalled sink block
    /// finalization of unrelated streams; keying by stream id isolates them.
    notify_locks: StdMutex<HashMap<u64, Arc<Mutex<()>>>>,
    /// Cap on the per-call `records` buffer (F-30). Beyond this, the oldest
    /// entries are evicted FIFO so a shared, long-lived tracker cannot grow
    /// `records` without bound. Aggregates (`total_cost_usd`, `by_model`,
    /// `by_scope`) are unaffected — they fold all calls into fixed counters.
    max_records: usize,
}

/// Default `records` cap: large enough to never perturb real workloads, low
/// enough to bound a runaway shared-lifetime tracker.
pub(crate) const DEFAULT_MAX_RECORDS: usize = 100_000;

/// Holds one stream's notification gate; removes the registry entry once no
/// other invoke holds or waits on it — including when the task is cancelled
/// while the event export is in flight, which previously leaked the entry.
struct NotifyLockGuard<'a> {
    registry: &'a StdMutex<HashMap<u64, Arc<Mutex<()>>>>,
    key: u64,
    gate: Arc<Mutex<()>>,
}

impl Drop for NotifyLockGuard<'_> {
    fn drop(&mut self) {
        let mut locks = self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if Arc::strong_count(&self.gate) == 2 {
            locks.remove(&self.key);
        }
    }
}

impl CostTracker {
    /// Tracker over the given pricing table.
    pub fn new(table: impl Into<Arc<PricingTable>>) -> Self {
        Self {
            table: table.into(),
            scope: None,
            sink: None,
            inner: Mutex::new(Inner::default()),
            notify_locks: StdMutex::new(HashMap::new()),
            max_records: DEFAULT_MAX_RECORDS,
        }
    }

    /// Bounds the retained per-call `records` buffer (F-30): the oldest
    /// `records.len() - max_records` entries are evicted FIFO once the cap is
    /// exceeded. Use a per-run `reset()` for a hard drop.
    pub fn with_max_records(mut self, max_records: usize) -> Self {
        self.max_records = max_records;
        self
    }

    /// Appends one per-call record, evicting oldest entries beyond `max_records`.
    fn push_record(&self, inner: &mut Inner, record: CostRecord) {
        inner.records.push(record);
        if inner.records.len() > self.max_records {
            let excess = inner.records.len() - self.max_records;
            inner.records.drain(..excess);
            log::warn!(
                target: "lc_core::cost",
                "cost record buffer exceeded max_records={max_records}: evicting {excess} oldest entries",
                max_records = self.max_records
            );
        }
    }

    /// Tracker over the built-in price snapshot.
    pub fn with_builtin_prices() -> Self {
        Self::new(Arc::new(PricingTable::builtin()))
    }

    /// Labels this tracker with a run/session id (carried in reports and
    /// emitted `cost` events).
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }

    /// Attaches an observability sink: every `record` emits one
    /// [`ObsEvent::Cost`]. Sink failures are warned, never propagated.
    pub fn with_metrics_sink(mut self, sink: Arc<dyn MetricsSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// The pricing table backing this tracker.
    pub fn pricing(&self) -> &PricingTable {
        &self.table
    }

    /// Scope label carried by emitted events.
    ///
    /// An explicit per-call run scope wins; when the caller passes none (plain
    /// [`record`](Self::record)), fall back to the tracker's `with_scope` label
    /// instead of dropping the label.
    fn event_scope(&self, scope: Option<&str>) -> Option<String> {
        scope.or(self.scope.as_deref()).map(str::to_string)
    }

    /// Records one LLM call and returns its USD cost.
    ///
    /// Models absent from the table price at 0.0 but still count toward token /
    /// call aggregates. The observability event (when attached) is exported
    /// *after* aggregation; export failure only logs a warning.
    pub async fn record(
        &self,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> f64 {
        self.record_scoped(
            None,
            None,
            provider,
            model,
            prompt_tokens,
            completion_tokens,
        )
        .await
    }

    /// Records one LLM call attributed to a per-run scope and returns its USD
    /// cost.
    ///
    /// P0-5: concurrent runs share one `Arc<CostTracker>` (the LLM is
    /// `Arc`-shared), so a run computing its incremental spend from
    /// `total_cost_usd() - baseline` sees *every* concurrent run's spend mixed
    /// in. Attaching a per-run scope label lets the tracker keep an isolated
    /// bucket per scope; a budget gate then reads [`Self::run_cost_usd`] for its
    /// own scope only. The call still feeds the global aggregates and `records`,
    /// so session-level reporting is unchanged. `None` scope is the unscoped
    /// bucket (identical behavior to [`Self::record`]).
    pub async fn record_scoped(
        &self,
        trace_id: Option<&str>,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> f64 {
        let priced = self.table.get(provider, model).is_some();
        let cost = match self.table.get(provider, model) {
            Some(p) => p.cost_of(prompt_tokens, completion_tokens),
            None => {
                // 0.26.0 §3.5: an unpriced model silently costing $0 hides
                // budget surprises, so this is a *warn* signpost (usage still
                // counted) rather than a swallowed `debug!` or silent zero.
                // Local models legitimately price at 0.0 but are then present in
                // the table; absent-from-table is a distinct misconfiguration
                // worth surfacing. Tokens still count toward the aggregates.
                log::warn!(
                    "lc_core::cost: model '{model}' has no price in the pricing table \
                     -> cost recorded as $0 (usage/tokens still counted); add it to \
                     PricingTable or `with_model_only` to price it"
                );
                0.0
            }
        };

        let record = CostRecord {
            provider: provider.map(str::to_string),
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            cost_usd: cost,
            priced,
        };
        let key = match provider {
            Some(provider) => format!("{provider}/{model}"),
            None => model.to_string(),
        };

        {
            let mut inner = self.inner.lock().await;
            inner.calls += 1;
            inner.prompt_tokens += prompt_tokens;
            inner.completion_tokens += completion_tokens;
            inner.total_cost_usd += cost;
            let entry = inner.by_model.entry(key).or_default();
            entry.calls += 1;
            entry.unpriced_calls += usize::from(!priced);
            entry.prompt_tokens += prompt_tokens;
            entry.completion_tokens += completion_tokens;
            entry.cost_usd += cost;
            // Scope bucket: isolate concurrent runs' spend, split by cost type
            // (Llm here; tool/embedding via `record_cost_scoped`). Folded into
            // the `None` bucket when no scope is attached so the global totals
            // stay the union of every scope.
            let scoped = inner.by_scope.entry(scope.map(str::to_string)).or_default();
            scoped.total += cost;
            scoped.llm += cost;
            scoped.unpriced_calls += usize::from(!priced);
            self.push_record(&mut inner, record);
        }

        if let Some(sink) = &self.sink {
            let evt = ObsEvent::Cost(crate::observability::CostEvent {
                trace_id: trace_id.map(str::to_string),
                scope: self.event_scope(scope),
                provider: provider.map(str::to_string),
                model: model.to_string(),
                prompt_tokens,
                completion_tokens,
                cost_usd: cost,
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_core::cost", "cost event export failed: {e}");
            }
        }

        cost
    }

    /// Starts a streaming call and folds its first usage chunk into the
    /// aggregates.
    ///
    /// Like [`record_scoped`](Self::record_scoped) this counts one call, but it
    /// **defers** the per-call `record` and the `Cost` event until
    /// [`finish_stream_scoped`](Self::finish_stream_scoped), so both carry the
    /// complete stream totals instead of only the first chunk.
    pub async fn begin_stream_scoped(
        &self,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> f64 {
        let priced = self.table.get(provider, model).is_some();
        let cost = match self.table.get(provider, model) {
            Some(pricing) => pricing.cost_of(prompt_tokens, completion_tokens),
            None => {
                log::warn!(
                    "lc_core::cost: model '{model}' has no price in the pricing table \
                     -> cost recorded as $0 (usage/tokens still counted); add it to \
                     PricingTable or `with_model_only` to price it"
                );
                0.0
            }
        };
        let key = match provider {
            Some(provider) => format!("{provider}/{model}"),
            None => model.to_string(),
        };

        let mut inner = self.inner.lock().await;
        inner.calls += 1;
        inner.prompt_tokens += prompt_tokens;
        inner.completion_tokens += completion_tokens;
        inner.total_cost_usd += cost;
        let entry = inner.by_model.entry(key).or_default();
        entry.calls += 1;
        entry.unpriced_calls += usize::from(!priced);
        entry.prompt_tokens += prompt_tokens;
        entry.completion_tokens += completion_tokens;
        entry.cost_usd += cost;
        let scoped = inner.by_scope.entry(scope.map(str::to_string)).or_default();
        scoped.total += cost;
        scoped.llm += cost;
        scoped.unpriced_calls += usize::from(!priced);
        cost
    }

    /// Adds usage from a later chunk of an already-recorded streaming call.
    ///
    /// [`record_scoped`](Self::record_scoped) counts a new call, pushes a
    /// per-call record, and emits a `Cost` event. Streaming providers that
    /// report a running cumulative usage on every chunk would then be counted
    /// as many calls. The first usage-bearing chunk records the call; later
    /// increments only add the delta to the token / cost aggregates (global,
    /// per-model, per-scope) so `calls` / `unpriced_calls` stay at one and the
    /// per-call buffer does not contain partial rows.
    pub async fn record_stream_increment_scoped(
        &self,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> f64 {
        let cost = self
            .table
            .get(provider, model)
            .map(|pricing| pricing.cost_of(prompt_tokens, completion_tokens))
            .unwrap_or(0.0);
        let key = match provider {
            Some(provider) => format!("{provider}/{model}"),
            None => model.to_string(),
        };

        let mut inner = self.inner.lock().await;
        inner.prompt_tokens += prompt_tokens;
        inner.completion_tokens += completion_tokens;
        inner.total_cost_usd += cost;
        let entry = inner.by_model.entry(key).or_default();
        entry.prompt_tokens += prompt_tokens;
        entry.completion_tokens += completion_tokens;
        entry.cost_usd += cost;
        let scoped = inner.by_scope.entry(scope.map(str::to_string)).or_default();
        scoped.total += cost;
        scoped.llm += cost;
        cost
    }

    /// Finishes a streaming call with its cumulative totals.
    ///
    /// The aggregate counters were updated incrementally by
    /// [`begin_stream_scoped`](Self::begin_stream_scoped) and
    /// [`record_stream_increment_scoped`](Self::record_stream_increment_scoped);
    /// this pushes exactly one per-call [`CostRecord`] and emits exactly one
    /// `Cost` event, both carrying the complete stream usage.
    pub async fn finish_stream_scoped(
        &self,
        trace_id: Option<&str>,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> f64 {
        let priced = self.table.get(provider, model).is_some();
        let cost = self
            .table
            .get(provider, model)
            .map(|pricing| pricing.cost_of(prompt_tokens, completion_tokens))
            .unwrap_or(0.0);
        let record = CostRecord {
            provider: provider.map(str::to_string),
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            cost_usd: cost,
            priced,
        };
        // Emit the event before appending the record: if this await is
        // cancelled, no partial per-call record exists and a retry can run the
        // whole finalization again.
        if let Some(sink) = &self.sink {
            let evt = ObsEvent::Cost(crate::observability::CostEvent {
                trace_id: trace_id.map(str::to_string),
                scope: self.event_scope(scope),
                provider: provider.map(str::to_string),
                model: model.to_string(),
                prompt_tokens,
                completion_tokens,
                cost_usd: cost,
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_core::cost", "cost event export failed: {e}");
            }
        }

        {
            let mut inner = self.inner.lock().await;
            self.push_record(&mut inner, record);
        }

        cost
    }

    /// Finalizes a streamed call exactly once.
    ///
    /// Returns `None` when `stream_id` was already finalized (a retry after the
    /// finalizer future was cancelled), so the retry cannot count the call or
    /// push a second record.
    #[allow(clippy::too_many_arguments)]
    pub async fn finish_stream_once(
        &self,
        stream_id: u64,
        trace_id: Option<&str>,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Option<f64> {
        let priced = self.table.get(provider, model).is_some();
        let cost = self
            .table
            .get(provider, model)
            .map(|pricing| pricing.cost_of(prompt_tokens, completion_tokens))
            .unwrap_or(0.0);
        let record = CostRecord {
            provider: provider.map(str::to_string),
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            cost_usd: cost,
            priced,
        };
        let accounted = {
            let mut inner = self.inner.lock().await;
            let accounted = claim_stream(&mut inner, stream_id);
            if accounted {
                self.push_record(&mut inner, record);
            }
            accounted
        };
        // Serialize notification so two concurrent finalizers for the same
        // stream do not both export; re-check after taking the lock.
        let notify_gate = NotifyLockGuard {
            registry: &self.notify_locks,
            key: stream_id,
            gate: {
                let mut locks = self
                    .notify_locks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Arc::clone(
                    locks
                        .entry(stream_id)
                        .or_insert_with(|| Arc::new(Mutex::new(()))),
                )
            },
        };
        let _notify = Arc::clone(&notify_gate.gate).lock_owned().await;
        let already_notified = {
            let inner = self.inner.lock().await;
            inner.notified_streams.contains(&stream_id)
        };
        if !already_notified {
            if let Some(sink) = &self.sink {
                let evt = ObsEvent::Cost(crate::observability::CostEvent {
                    trace_id: trace_id.map(str::to_string),
                    scope: self.event_scope(scope),
                    provider: provider.map(str::to_string),
                    model: model.to_string(),
                    prompt_tokens,
                    completion_tokens,
                    cost_usd: cost,
                });
                if let Err(e) = sink.export(&evt).await {
                    log::warn!(target: "lc_core::cost", "cost event export failed: {e}");
                }
            }
            let mut inner = self.inner.lock().await;
            inner.notified_streams.insert(stream_id);
        }
        drop(_notify);
        accounted.then_some(cost)
    }

    /// Records the estimated usage of a streamed call exactly once.
    ///
    /// This is the estimate counterpart of
    /// [`finish_stream_once`](Self::finish_stream_once): the call count, token
    /// aggregates, per-scope spend, and the single `CostRecord` all move in one
    /// locked step, and a retry for the same `stream_id` is a no-op.
    #[allow(clippy::too_many_arguments)]
    pub async fn record_stream_estimate_once(
        &self,
        stream_id: u64,
        trace_id: Option<&str>,
        scope: Option<&str>,
        provider: Option<&str>,
        model: &str,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Option<f64> {
        let priced = self.table.get(provider, model).is_some();
        let cost = self
            .table
            .get(provider, model)
            .map(|pricing| pricing.cost_of(prompt_tokens, completion_tokens))
            .unwrap_or(0.0);
        let key = match provider {
            Some(provider) => format!("{provider}/{model}"),
            None => model.to_string(),
        };
        let record = CostRecord {
            provider: provider.map(str::to_string),
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            cost_usd: cost,
            priced,
        };
        let accounted = {
            let mut inner = self.inner.lock().await;
            let accounted = claim_stream(&mut inner, stream_id);
            if accounted {
                inner.calls += 1;
                inner.prompt_tokens += prompt_tokens;
                inner.completion_tokens += completion_tokens;
                inner.total_cost_usd += cost;
                let entry = inner.by_model.entry(key).or_default();
                entry.calls += 1;
                entry.unpriced_calls += usize::from(!priced);
                entry.prompt_tokens += prompt_tokens;
                entry.completion_tokens += completion_tokens;
                entry.cost_usd += cost;
                let scoped = inner.by_scope.entry(scope.map(str::to_string)).or_default();
                scoped.total += cost;
                scoped.llm += cost;
                scoped.unpriced_calls += usize::from(!priced);
                self.push_record(&mut inner, record);
            }
            accounted
        };
        // Concurrent finalizers serialize here and re-check the notification
        // flag: only one of them exports the event.
        let notify_gate = NotifyLockGuard {
            registry: &self.notify_locks,
            key: stream_id,
            gate: {
                let mut locks = self
                    .notify_locks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Arc::clone(
                    locks
                        .entry(stream_id)
                        .or_insert_with(|| Arc::new(Mutex::new(()))),
                )
            },
        };
        let _notify = Arc::clone(&notify_gate.gate).lock_owned().await;
        let already_notified = {
            let inner = self.inner.lock().await;
            inner.notified_streams.contains(&stream_id)
        };
        if !already_notified {
            if let Some(sink) = &self.sink {
                let evt = ObsEvent::Cost(crate::observability::CostEvent {
                    trace_id: trace_id.map(str::to_string),
                    scope: self.event_scope(scope),
                    provider: provider.map(str::to_string),
                    model: model.to_string(),
                    prompt_tokens,
                    completion_tokens,
                    cost_usd: cost,
                });
                if let Err(e) = sink.export(&evt).await {
                    log::warn!(target: "lc_core::cost", "cost event export failed: {e}");
                }
            }
            let mut inner = self.inner.lock().await;
            inner.notified_streams.insert(stream_id);
        }
        drop(_notify);
        accounted.then_some(cost)
    }

    /// Records one call from a provider-annotated [`TokenUsage`].
    pub async fn record_usage(
        &self,
        provider: Option<&str>,
        model: &str,
        usage: &TokenUsage,
    ) -> f64 {
        self.record(
            provider,
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
        )
        .await
    }

    /// Records caller-priced spend (tool / embedding / service calls) attributed
    /// to a run scope and a [`CostType`], so it joins the LLM spend that
    /// [`record`](Self::record_scoped) buckets for the same scope and is counted
    /// by the budget gate's `run_cost_usd`. `cost_usd` is taken as-given (no
    /// pricing-table lookup — the caller already priced the call). The record
    /// feeds the global aggregates, the per-scope cost-type buckets, `records`,
    /// and (when a sink is attached) one `Cost` observability event carrying the
    /// run `trace_id`/`scope`, so non-LLM spend joins the run's other events.
    /// Negative costs are rejected with a warning and ignored.
    pub async fn record_cost_scoped(
        &self,
        trace_id: Option<&str>,
        scope: Option<&str>,
        cost_type: CostType,
        provider: Option<&str>,
        model: &str,
        cost_usd: f64,
    ) {
        if !cost_usd.is_finite() || cost_usd < 0.0 {
            log::warn!(
                target: "lc_core::cost",
                "non-finite or negative cost {cost_usd} for {model} ignored"
            );
            return;
        }
        {
            let mut inner = self.inner.lock().await;
            inner.calls += 1;
            inner.total_cost_usd += cost_usd;
            let key = match provider {
                Some(provider) => format!("{provider}/{model}"),
                None => model.to_string(),
            };
            let entry = inner.by_model.entry(key).or_default();
            entry.calls += 1;
            entry.cost_usd += cost_usd;
            let scoped = inner.by_scope.entry(scope.map(str::to_string)).or_default();
            scoped.total += cost_usd;
            match cost_type {
                CostType::Llm => scoped.llm += cost_usd,
                CostType::Tool => scoped.tool += cost_usd,
                CostType::Embedding => scoped.embedding += cost_usd,
            }
            self.push_record(
                &mut inner,
                CostRecord {
                    provider: provider.map(str::to_string),
                    model: model.to_string(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cost_usd,
                    priced: true,
                },
            );
        }
        if let Some(sink) = &self.sink {
            let evt = ObsEvent::Cost(crate::observability::CostEvent {
                trace_id: trace_id.map(str::to_string),
                scope: self.event_scope(scope),
                provider: provider.map(str::to_string),
                model: model.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd,
            });
            if let Err(e) = sink.export(&evt).await {
                log::warn!(target: "lc_core::cost", "cost event export failed: {e}");
            }
        }
    }

    /// Cumulative USD spend (the value the budget gate reads).
    pub async fn total_cost_usd(&self) -> f64 {
        self.inner.lock().await.total_cost_usd
    }

    /// USD spend attributed to a single run scope (P0-5).
    ///
    /// A budget gate running inside one of several *concurrent* runs sharing
    /// this tracker must read its own scope here — never `total_cost_usd()`
    /// minus a stale baseline — so another run's interleaved spend cannot leak
    /// into its incremental budget. The value is the scope's `total`, i.e. the
    /// union of LLC / tool / embedding spend recorded for that scope, so a
    /// `max_cost_usd` budget gate now covers non-LLM spend too. Returns 0.0 for
    /// an unknown scope.
    pub async fn run_cost_usd(&self, scope: &str) -> f64 {
        self.inner
            .lock()
            .await
            .by_scope
            .get(&Some(scope.to_string()))
            .map(|c| c.total)
            .unwrap_or(0.0)
    }

    /// Layered aggregation (`run_cost_usd` 分层聚合): USD spend attributed to a
    /// single run scope and one cost kind (LLM / tool / embedding). Reads only
    /// the requested bucket, so a run can report how much of its spend was LLM
    /// vs. tool vs. embedding. Returns 0.0 for an unknown scope.
    pub async fn run_cost_usd_by_type(&self, scope: &str, cost_type: CostType) -> f64 {
        let inner = self.inner.lock().await;
        let Some(costs) = inner.by_scope.get(&Some(scope.to_string())) else {
            return 0.0;
        };
        match cost_type {
            CostType::Llm => costs.llm,
            CostType::Tool => costs.tool,
            CostType::Embedding => costs.embedding,
        }
    }

    /// Per-scope cost breakdown by [`CostType`] (LLM + tool + embedding + total),
    /// for reporting a run's spend composition.
    pub async fn run_cost_breakdown(&self, scope: &str) -> ScopeCosts {
        self.inner
            .lock()
            .await
            .by_scope
            .get(&Some(scope.to_string()))
            .cloned()
            .unwrap_or_default()
    }

    /// Snapshot report of everything recorded so far.
    pub async fn report(&self) -> CostReport {
        let inner = self.inner.lock().await;
        CostReport {
            scope: self.scope.clone(),
            calls: inner.calls,
            prompt_tokens: inner.prompt_tokens,
            completion_tokens: inner.completion_tokens,
            total_cost_usd: inner.total_cost_usd,
            unpriced_calls: inner
                .by_model
                .values()
                .map(|entry| entry.unpriced_calls)
                .sum(),
            by_model: inner.by_model.clone(),
        }
    }

    /// Every individual call recorded so far (oldest first).
    pub async fn records(&self) -> Vec<CostRecord> {
        self.inner.lock().await.records.clone()
    }

    /// Resets all accumulation (e.g. start a new run while keeping the same
    /// session-scoped tracker).
    pub async fn reset(&self) {
        *self.inner.lock().await = Inner::default();
    }
}

/// Errors from loading a price/model catalog (local JSON or remote fetch).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CostError {
    /// Transport/HTTP failure while fetching a remote catalog.
    #[error("cost catalog fetch failed: {0}")]
    Fetch(String),
    /// JSON payload did not match the catalog schema.
    #[error("cost catalog payload invalid: {0}")]
    Payload(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_calculation_is_exact() {
        let p = ModelPrice::new(2.0, 8.0);
        // 500 in * 2/1k + 250 out * 8/1k = 1.0 + 2.0 = 3.0
        assert_eq!(p.cost_of(500, 250), 3.0);
        assert_eq!(p.cost_of(0, 0), 0.0);
        // 1k/1k at full price
        assert_eq!(p.cost_of(1000, 1000), 10.0);
    }

    #[test]
    fn free_prices_remain_zero() {
        assert_eq!(ModelPrice::free().cost_of(10_000, 10_000), 0.0);
    }

    #[test]
    fn blended_mix_weights_input_three_quarters() {
        // 0.75*4 + 0.25*8 = 3 + 2 = 5
        assert_eq!(ModelPrice::new(4.0, 8.0).blended_per_1k(), 5.0);
    }

    #[test]
    fn table_qualified_entry_shadows_model_only() {
        let table = PricingTable::new()
            .with("openai", "gpt-x", ModelPrice::new(1.0, 2.0))
            .with_model_only("gpt-x", ModelPrice::new(9.0, 9.0));
        assert_eq!(
            table.get(Some("openai"), "gpt-x"),
            Some(&ModelPrice::new(1.0, 2.0))
        );
        // A different provider falls back to the model-only entry.
        assert_eq!(
            table.get(Some("proxy"), "gpt-x"),
            Some(&ModelPrice::new(9.0, 9.0))
        );
        // No provider at all also uses model-only.
        assert_eq!(table.get(None, "gpt-x"), Some(&ModelPrice::new(9.0, 9.0)));
        assert_eq!(table.get(Some("openai"), "missing"), None);
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn builtin_table_covers_seeded_models() {
        let table = PricingTable::builtin();
        assert!(table.len() >= 10);
        assert_eq!(
            table.get(Some("openai"), "gpt-4o-mini"),
            Some(&ModelPrice::new(0.15, 0.60))
        );
    }

    #[tokio::test]
    async fn tracker_aggregates_per_model_and_total() {
        let tracker = CostTracker::new(Arc::new(
            PricingTable::new()
                .with("openai", "gpt-x", ModelPrice::new(2.0, 8.0))
                .with("anthropic", "c-x", ModelPrice::new(3.0, 15.0)),
        ));

        // call 1: 1000/500 on gpt-x -> 2 + 4 = 6
        let c1 = tracker.record(Some("openai"), "gpt-x", 1000, 500).await;
        assert_eq!(c1, 6.0);
        // call 2: 2000/0 on gpt-x -> 4
        tracker.record(Some("openai"), "gpt-x", 2000, 0).await;
        // call 3: 1000/1000 on c-x -> 3 + 15 = 18
        tracker.record(Some("anthropic"), "c-x", 1000, 1000).await;

        assert_eq!(tracker.total_cost_usd().await, 28.0);
        let report = tracker.report().await;
        assert_eq!(report.calls, 3);
        assert_eq!(report.prompt_tokens, 4000);
        assert_eq!(report.completion_tokens, 1500);
        assert_eq!(report.by_model["openai/gpt-x"].calls, 2);
        assert_eq!(report.by_model["openai/gpt-x"].cost_usd, 10.0);
        assert_eq!(report.by_model["anthropic/c-x"].cost_usd, 18.0);
        assert_eq!(tracker.records().await.len(), 3);
    }

    #[tokio::test]
    async fn unpriced_usage_is_visible_per_run_and_session() {
        let tracker = CostTracker::new(Arc::new(
            PricingTable::new().with_model_only("free", ModelPrice::free()),
        ));
        tracker
            .record_scoped(None, Some("run-1"), None, "unknown", 10, 5)
            .await;
        tracker
            .record_scoped(None, Some("run-2"), None, "free", 10, 5)
            .await;
        assert_eq!(tracker.run_cost_breakdown("run-1").await.unpriced_calls, 1);
        assert_eq!(tracker.run_cost_breakdown("run-2").await.unpriced_calls, 0);
        let report = tracker.report().await;
        assert_eq!(report.unpriced_calls, 1);
        assert_eq!(report.by_model["unknown"].unpriced_calls, 1);
        assert_eq!(report.by_model["free"].unpriced_calls, 0);
    }

    #[tokio::test]
    async fn unknown_model_prices_zero_but_still_counts() {
        let tracker = CostTracker::with_builtin_prices();
        let cost = tracker.record(Some("local"), "oss-model", 1000, 1000).await;
        assert_eq!(cost, 0.0);
        let report = tracker.report().await;
        assert_eq!(report.calls, 1);
        assert_eq!(report.total_cost_usd, 0.0);
        assert_eq!(report.by_model["local/oss-model"].prompt_tokens, 1000);
    }

    #[tokio::test]
    async fn reset_clears_accumulation() {
        let tracker = CostTracker::with_builtin_prices();
        tracker
            .record(Some("openai"), "gpt-4o-mini", 1000, 1000)
            .await;
        assert_eq!(tracker.total_cost_usd().await, 0.75);
        tracker.reset().await;
        assert_eq!(tracker.total_cost_usd().await, 0.0);
        assert_eq!(tracker.report().await.calls, 0);
    }

    #[tokio::test]
    async fn cost_type_layering_feeds_budget_gate() {
        let tracker = CostTracker::with_builtin_prices();
        // LLM spend via the token-priced path.
        tracker
            .record_scoped(
                None,
                Some("run-x"),
                Some("openai"),
                "gpt-4o-mini",
                1000,
                1000,
            )
            .await; // $0.75
                    // Tool + embedding spend via the caller-priced path.
        tracker
            .record_cost_scoped(
                None,
                Some("run-x"),
                CostType::Tool,
                Some("search"),
                "web-api",
                0.50,
            )
            .await;
        tracker
            .record_cost_scoped(
                None,
                Some("run-x"),
                CostType::Embedding,
                Some("openai"),
                "text-embedding-3-small",
                0.25,
            )
            .await;

        // The budget gate's read (`run_cost_usd`) now includes tool/embedding spend.
        assert_eq!(tracker.run_cost_usd("run-x").await, 0.75 + 0.50 + 0.25);
        // Layered reads isolate each kind.
        assert_eq!(
            tracker.run_cost_usd_by_type("run-x", CostType::Llm).await,
            0.75
        );
        assert_eq!(
            tracker.run_cost_usd_by_type("run-x", CostType::Tool).await,
            0.50
        );
        assert_eq!(
            tracker
                .run_cost_usd_by_type("run-x", CostType::Embedding)
                .await,
            0.25
        );
        let breakdown = tracker.run_cost_breakdown("run-x").await;
        assert_eq!(breakdown.total, 1.5);
        assert_eq!(breakdown.llm, 0.75);
        assert_eq!(breakdown.tool, 0.50);
        assert_eq!(breakdown.embedding, 0.25);
        // Unknown scope still reads zero.
        assert_eq!(
            tracker.run_cost_usd_by_type("nope", CostType::Tool).await,
            0.0
        );
    }

    #[tokio::test]
    async fn scoped_runs_do_not_cross_contaminate_incremental_spend() {
        // P0-5 regression: two concurrent runs sharing one tracker (the LLM is
        // Arc-shared) must read only their own scoped spend. Simulates run A
        // spending, then interleaved run B, then run A again — run_cost_usd(A)
        // must stay A's total, never B's.
        let tracker = CostTracker::with_builtin_prices();

        // run A spends $0.75 (1000/1000 on gpt-4o-mini).
        tracker
            .record_scoped(
                None,
                Some("run-a"),
                Some("openai"),
                "gpt-4o-mini",
                1000,
                1000,
            )
            .await;
        // interleaved run B spends twice.
        tracker
            .record_scoped(
                None,
                Some("run-b"),
                Some("openai"),
                "gpt-4o-mini",
                1000,
                1000,
            )
            .await;
        tracker
            .record_scoped(
                None,
                Some("run-b"),
                Some("anthropic"),
                "claude-3-5-haiku-latest",
                1000,
                1000,
            )
            .await;
        // run A spends again.
        tracker
            .record_scoped(
                None,
                Some("run-a"),
                Some("openai"),
                "gpt-4o-mini",
                1000,
                1000,
            )
            .await;

        // Each run's scoped read equals exactly its own spend, unaffected by the
        // other run's interleaved records.
        assert_eq!(tracker.run_cost_usd("run-a").await, 1.5); // 2 * 0.75
                                                              // 0.75 (gpt-4o-mini) + 4.80 (haiku 1000/1000 @ 0.80/4.00 per 1k)
        assert_eq!(tracker.run_cost_usd("run-b").await, 5.55);
        assert_eq!(tracker.run_cost_usd("unknown-scope").await, 0.0);

        // The global aggregate is still the union of every scope.
        assert_eq!(tracker.total_cost_usd().await, 7.05);
        assert_eq!(tracker.report().await.calls, 4);
    }

    #[tokio::test]
    async fn report_serializes_scope_and_totals() {
        let tracker = CostTracker::with_builtin_prices().with_scope("run-7");
        tracker
            .record(Some("openai"), "gpt-4o-mini", 1000, 1000)
            .await;
        let json = serde_json::to_value(tracker.report().await).unwrap();
        assert_eq!(json["scope"], "run-7");
        assert_eq!(json["total_cost_usd"], 0.75);
        assert_eq!(json["by_model"]["openai/gpt-4o-mini"]["calls"], 1);
    }

    /// F-30: a shared, long-lived tracker's per-call `records` buffer must not
    /// grow without bound. With a small `max_records`, growth stops at the cap
    /// and the oldest entries are evicted (FIFO) while the aggregates still fold
    /// every call in.
    #[tokio::test]
    async fn records_buffer_is_capped_and_evicts_oldest() {
        let tracker = CostTracker::with_builtin_prices().with_max_records(3);

        // seven calls across two models; first model is "openai/gpt-4o-mini".
        for _ in 0..4 {
            tracker
                .record(Some("openai"), "gpt-4o-mini", 1000, 1000)
                .await; // 0.75 each
        }
        for _ in 0..3 {
            tracker
                .record(Some("anthropic"), "claude-3-5-haiku-latest", 1000, 1000)
                .await; // 4.80 each
        }
        assert_eq!(tracker.records().await.len(), 3);

        // Oldest (openai/gpt-4o-mini) entries were evicted; the newest three are
        // the anthropic calls.
        let records = tracker.records().await;
        assert!(
            records.iter().all(|r| r.model == "claude-3-5-haiku-latest"),
            "oldest records should be evicted, got: {records:?}"
        );

        // Aggregates still fold *all* calls (calls not capped).
        assert_eq!(
            tracker
                .record_scoped(None, None, Some("openai"), "gpt-4o-mini", 1000, 1000)
                .await,
            0.75
        );
        assert_eq!(tracker.report().await.calls, 8);
        // 4 * 0.75 + 3 * 4.80 (haiku) + 0.75 (final scoped) = 3.0 + 14.4 + 0.75 = 18.15
        assert!((tracker.total_cost_usd().await - 18.15).abs() < 1e-6);
    }

    #[tokio::test]
    async fn stream_increments_do_not_add_calls_or_records() {
        let tracker = CostTracker::with_builtin_prices();
        tracker
            .begin_stream_scoped(Some("run"), Some("openai"), "gpt-4o-mini", 100, 10)
            .await;
        let increment = tracker
            .record_stream_increment_scoped(Some("run"), Some("openai"), "gpt-4o-mini", 10, 5)
            .await;
        assert!(increment > 0.0);
        let final_cost = tracker
            .finish_stream_scoped(None, Some("run"), Some("openai"), "gpt-4o-mini", 110, 15)
            .await;
        assert!(final_cost > increment);

        let report = tracker.report().await;
        assert_eq!(report.calls, 1);
        assert_eq!(report.prompt_tokens, 110);
        assert_eq!(report.completion_tokens, 15);
        assert_eq!(tracker.run_cost_breakdown("run").await.unpriced_calls, 0);
        let records = tracker.records().await;
        assert_eq!(records.len(), 1);
        // The one record carries the whole stream, not just its first chunk.
        assert_eq!(records[0].prompt_tokens, 110);
        assert_eq!(records[0].completion_tokens, 15);
    }
}

#[cfg(test)]
mod scope_event_tests {
    use super::*;
    use crate::observability::ObsError;

    #[derive(Default)]
    struct CaptureSink(std::sync::Mutex<Vec<ObsEvent>>);

    #[async_trait::async_trait]
    impl MetricsSink for CaptureSink {
        async fn export(&self, event: &ObsEvent) -> Result<(), ObsError> {
            self.0.lock().unwrap().push(event.clone());
            Ok(())
        }
    }

    #[tokio::test]
    async fn cost_events_carry_the_run_scope() {
        let sink = Arc::new(CaptureSink::default());
        let tracker = CostTracker::with_builtin_prices().with_metrics_sink(sink.clone());

        tracker
            .record_scoped(None, Some("run-a"), Some("openai"), "gpt-4o-mini", 10, 5)
            .await;
        tracker
            .record_cost_scoped(
                None,
                Some("run-b"),
                CostType::Tool,
                Some("search"),
                "web",
                0.01,
            )
            .await;

        let events = sink.0.lock().unwrap();
        let scopes: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                ObsEvent::Cost(cost) => Some(cost.scope.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            scopes,
            vec![Some("run-a".to_string()), Some("run-b".to_string())]
        );
    }

    #[tokio::test]
    async fn plain_record_falls_back_to_the_tracker_scope() {
        let sink = Arc::new(CaptureSink::default());
        let tracker = CostTracker::with_builtin_prices()
            .with_scope("run-a")
            .with_metrics_sink(sink.clone());

        tracker.record(Some("openai"), "gpt-4o-mini", 10, 5).await;

        let events = sink.0.lock().unwrap();
        let scope = match &events[0] {
            ObsEvent::Cost(cost) => cost.scope.clone(),
            _ => panic!("expected a cost event"),
        };
        assert_eq!(scope.as_deref(), Some("run-a"));
    }

    #[tokio::test]
    async fn non_finite_costs_are_rejected() {
        let tracker = CostTracker::with_builtin_prices();
        tracker
            .record_cost_scoped(None, Some("run"), CostType::Tool, None, "tool", f64::NAN)
            .await;
        tracker.record(Some("openai"), "gpt-4o-mini", 100, 10).await;

        let total = tracker.total_cost_usd().await;
        assert!(total.is_finite(), "NaN must not poison the accumulator");
        assert!(tracker.run_cost_usd("run").await.is_finite());
    }

    /// Sink that blocks inside `export`, creating a cancellation window.
    struct BlockingSink {
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl MetricsSink for BlockingSink {
        async fn export(&self, _event: &ObsEvent) -> Result<(), crate::observability::ObsError> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(())
        }
    }

    /// Cancelling a stream finalizer while its event export is in flight must
    /// not leave the per-stream notification lock in the registry.
    #[tokio::test]
    async fn cancelled_export_does_not_leak_the_notify_lock() {
        let sink = Arc::new(BlockingSink {
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
        });
        let tracker =
            Arc::new(CostTracker::new(PricingTable::new()).with_metrics_sink(sink.clone()));

        let recording = tracker.clone();
        let handle = tokio::spawn(async move {
            recording
                .record_stream_estimate_once(7, None, None, Some("p"), "m", 10, 10)
                .await
        });
        sink.entered.notified().await;
        handle.abort();
        let _ = handle.await;

        assert!(
            tracker
                .notify_locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "the cancelled export must remove its notification lock"
        );
    }
}
