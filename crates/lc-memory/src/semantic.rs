// lc-memory/src/semantic.rs
//! B4 (v0.22.4): two-tier semantic memory — a unified [`MemoryStore`] abstraction
//! (namespaced key-value + semantic recall) with a short-/long-term split and
//! weighted-decay ranking.
//!
//! # Why a second memory abstraction
//!
//! [`crate::BaseMemory`] manages **conversation history** (messages injected into the
//! next prompt). The types in this module manage **knowledge**: durable facts about the
//! user / task extracted from completed turns, addressable by namespace (e.g. one per
//! user or session) and retrievable by meaning rather than by recency in a transcript.
//!
//! # The two tiers
//!
//! - [`ShortTermMemory`] is the in-thread working tier: bounded per namespace
//!   (`capacity`, FIFO eviction), exact key-value lookups plus semantic search purely by
//!   similarity. Nothing is persisted; a dropped store is a forgotten store.
//! - [`LongTermMemory`] is unbounded and ranks candidates the way generative-agent
//!   systems do: `score = w_similarity · sim + w_recency · 2^(−age/half_life) +
//!   w_importance · importance` ([`DecayWeights`]). Frequently re-accessed memories
//!   stay fresh; old, unimportant ones naturally sink — nothing is deleted on the read
//!   path.
//! - [`TwoTierMemory`] wires the two together: writes land in the short tier;
//!   [`consolidate`](TwoTierMemory::consolidate) promotes entries that clear the
//!   [`PromotionPolicy`] (high importance **or** enough re-accesses). Recall searches
//!   both tiers with one uniform weighted formula and de-duplicates by key
//!   (short tier wins on collision).
//!
//! # Semantics without a mandatory embedding dependency
//!
//! [`SemanticScorer`] is a pluggable trait; the always-available [`LexicalScorer`]
//! ranks by cosine over term-frequency vectors (Unicode-aware tokenization), so the
//! whole abstraction and its tests run offline with zero extra dependencies. An
//! embedding-backed scorer can be supplied with `with_scorer` without touching the
//! stores.
//!
//! # Hybrid retrieval (T2)
//!
//! Dense and full-text retrieval fail differently — embeddings match paraphrase but
//! blur rare literals, term matching does the opposite. [`HybridScorer`] wraps a
//! dense scorer together with a full-text one and returns their weighted fusion, so
//! the same stores gain hybrid ranking by swapping one `Arc<dyn SemanticScorer>`.
//!
//! All time-dependent logic takes an injected clock, so decay/consolidation tests are
//! pure — no sleeps.

use async_trait::async_trait;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use super::MemoryError;

/// Injectable wall clock (defaults to [`SystemTime::now`]).
pub type Clock = Arc<dyn Fn() -> SystemTime + Send + Sync>;

fn real_clock() -> Clock {
    Arc::new(SystemTime::now)
}

// ───────────────────────────── data model ─────────────────────────────

/// A storable unit of knowledge.
///
/// `importance` is clamped into `[0, 1]` by the stores; `key` must be stable within a
/// namespace (re-putting the same key updates the entry).
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryItem {
    /// Stable identifier within the namespace.
    pub key: String,
    /// The memory text, matched by semantic search.
    pub text: String,
    /// Importance in `[0, 1]` (higher resists decay and promotes sooner).
    pub importance: f64,
    /// Arbitrary structured annotations (user id, source turn, …).
    pub metadata: HashMap<String, String>,
}

impl MemoryItem {
    /// Creates a memory with default importance `0.5` and no metadata.
    pub fn new(key: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            text: text.into(),
            importance: 0.5,
            metadata: HashMap::new(),
        }
    }

    /// Sets the importance (clamped to `[0, 1]` at write time anyway).
    pub fn with_importance(mut self, importance: f64) -> Self {
        self.importance = importance.clamp(0.0, 1.0);
        self
    }

    /// Adds one metadata annotation.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Replaces the whole metadata map.
    pub fn with_metadata(mut self, metadata: HashMap<String, String>) -> Self {
        self.metadata = metadata;
        self
    }
}

/// A memory with its lifecycle bookkeeping.
#[derive(Debug, Clone)]
pub struct StoredMemory {
    /// The stored item.
    pub item: MemoryItem,
    /// First write time.
    pub created_at: SystemTime,
    /// Most recent access (put/get/search hit).
    pub last_access_at: SystemTime,
    /// Number of accesses since the entry was created.
    pub access_count: u64,
}

impl StoredMemory {
    fn fresh(item: MemoryItem, now: SystemTime) -> Self {
        Self {
            item,
            created_at: now,
            last_access_at: now,
            access_count: 1,
        }
    }

    fn touch(&mut self, now: SystemTime) {
        self.last_access_at = now;
        self.access_count = self.access_count.saturating_add(1);
    }
}

/// Which tier a recall hit came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    /// The bounded in-thread working tier.
    Short,
    /// The decayed long-term tier.
    Long,
}

/// A recall result.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryHit {
    /// Stable key within the namespace.
    pub key: String,
    /// The memory text.
    pub text: String,
    /// Final ranking score in `[0, 1]`.
    pub score: f64,
    /// Importance in `[0, 1]`.
    pub importance: f64,
    /// Originating tier.
    pub tier: MemoryTier,
    /// Entry metadata.
    pub metadata: HashMap<String, String>,
}

impl MemoryHit {
    fn from_stored(stored: &StoredMemory, score: f64, tier: MemoryTier) -> Self {
        Self {
            key: stored.item.key.clone(),
            text: stored.item.text.clone(),
            score,
            importance: stored.item.importance,
            tier,
            metadata: stored.item.metadata.clone(),
        }
    }
}

/// A semantic recall query against one namespace.
#[derive(Debug, Clone)]
pub struct MemoryQuery<'q> {
    /// Namespace to search (isolated from every other namespace).
    pub namespace: &'q str,
    /// Query text.
    pub text: &'q str,
    /// Maximum hits to return.
    pub k: usize,
    /// Hits scoring below this are dropped.
    pub min_score: f64,
}

impl<'q> MemoryQuery<'q> {
    /// Creates a query with defaults `k = 5`, `min_score = 0.0`.
    pub fn new(namespace: &'q str, text: &'q str) -> Self {
        Self {
            namespace,
            text,
            k: 5,
            min_score: 0.0,
        }
    }

    /// Sets the maximum number of hits.
    pub fn k(mut self, k: usize) -> Self {
        self.k = k.max(1);
        self
    }

    /// Sets the minimum score filter.
    pub fn min_score(mut self, min_score: f64) -> Self {
        self.min_score = min_score;
        self
    }
}

/// Namespaced key-value store with semantic recall.
///
/// Implementations are expected to be cheaply `Arc`-shareable (`Send + Sync`) and never
/// to panic on the read path; failures surface as [`MemoryError`].
#[async_trait]
pub trait MemoryStore: Send + Sync {
    /// Writes/updates an item in the namespace. Re-putting an existing key refreshes
    /// its content and access time.
    async fn put(&self, namespace: &str, item: MemoryItem) -> Result<(), MemoryError>;

    /// Exact key lookup (`None` when absent). Counts as an access.
    async fn get(&self, namespace: &str, key: &str) -> Result<Option<MemoryItem>, MemoryError>;

    /// Semantic recall, best score first, capped at `query.k`.
    async fn search(&self, query: &MemoryQuery<'_>) -> Result<Vec<MemoryHit>, MemoryError>;

    /// Removes one entry; returns whether it existed.
    async fn forget(&self, namespace: &str, key: &str) -> Result<bool, MemoryError>;

    /// Drops every entry in the namespace; returns the number removed.
    async fn clear_namespace(&self, namespace: &str) -> Result<usize, MemoryError>;

    /// Number of entries stored under the namespace.
    async fn len_namespace(&self, namespace: &str) -> Result<usize, MemoryError>;
}

fn validate(namespace: &str, item: &MemoryItem) -> Result<(), MemoryError> {
    if namespace.trim().is_empty() {
        return Err(MemoryError::Other(
            "memory namespace must not be empty".into(),
        ));
    }
    if item.key.trim().is_empty() {
        return Err(MemoryError::Other("memory key must not be empty".into()));
    }
    if item.text.trim().is_empty() {
        return Err(MemoryError::Other("memory text must not be empty".into()));
    }
    Ok(())
}

// ───────────────────────────── scoring ─────────────────────────────

/// Pluggable semantic similarity between two texts.
///
/// Implementations return a value in `[0, 1]` (1 = identical meaning). Embedding-based
/// scorers can back this trait; the default [`LexicalScorer`] needs no model.
#[async_trait]
pub trait SemanticScorer: Send + Sync {
    /// Similarity between `query` and `document` in `[0, 1]`.
    async fn similarity(&self, query: &str, document: &str) -> f64;
}

/// Dependency-free scorer: cosine similarity over Unicode word term-frequency vectors.
///
/// Deterministic and offline — the reference scorer for the working tier and tests.
#[derive(Debug, Default, Clone)]
pub struct LexicalScorer;

impl LexicalScorer {
    /// Creates the scorer.
    pub fn new() -> Self {
        Self
    }

    fn token_vector(text: &str) -> HashMap<String, f64> {
        let mut v: HashMap<String, f64> = HashMap::new();
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            *v.entry(token.to_lowercase()).or_insert(0.0) += 1.0;
        }
        v
    }

    /// Pure cosine over term-frequency vectors (exposed for direct testing).
    pub fn score(query: &str, document: &str) -> f64 {
        let a = Self::token_vector(query);
        let b = Self::token_vector(document);
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        // Iterate the smaller map.
        let (small, large) = if a.len() <= b.len() {
            (&a, &b)
        } else {
            (&b, &a)
        };
        let mut dot = 0.0;
        for (term, freq) in small {
            dot += freq * large.get(term).copied().unwrap_or(0.0);
        }
        let norm_a: f64 = a.values().map(|v| v * v).sum::<f64>().sqrt();
        let norm_b: f64 = b.values().map(|v| v * v).sum::<f64>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }
}

#[async_trait]
impl SemanticScorer for LexicalScorer {
    async fn similarity(&self, query: &str, document: &str) -> f64 {
        Self::score(query, document)
    }
}

/// Hybrid retrieval: fuses a dense (vector/embedding) channel with a full-text channel.
///
/// The two channels fail in different ways, which is the whole reason to run both:
///
/// - A **dense** scorer matches meaning, so "how do I rotate the signing key" finds a
///   paragraph that never says "rotate". It blurs rare literals — an error code, a
///   user id, a symbol name — into an averaged vector.
/// - A **full-text** scorer (the default is [`LexicalScorer`], term-frequency cosine)
///   nails exactly those literals, but misses paraphrase entirely.
///
/// Fusing them, `score = w · dense + (1 − w) · text`, keeps both behaviours. Use it
/// anywhere a [`SemanticScorer`] is accepted:
///
/// ```ignore
/// let scorer = Arc::new(HybridScorer::new(dense_scorer).with_dense_weight(0.6));
/// let memory = LongTermMemory::with_config(DecayWeights::default(), scorer);
/// ```
///
/// `dense_weight` defaults to `0.5` (an even split) and is clamped to `[0, 1]`;
/// `0.0` degenerates to full-text only and `1.0` to dense only.
pub struct HybridScorer {
    dense: Arc<dyn SemanticScorer>,
    text: Arc<dyn SemanticScorer>,
    dense_weight: f64,
}

impl std::fmt::Debug for HybridScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridScorer")
            .field("dense_weight", &self.dense_weight)
            .finish_non_exhaustive()
    }
}

impl HybridScorer {
    /// Fuses `dense` with the dependency-free [`LexicalScorer`] full-text channel,
    /// weighted 50/50.
    pub fn new(dense: Arc<dyn SemanticScorer>) -> Self {
        Self::with_text_scorer(dense, Arc::new(LexicalScorer::new()))
    }

    /// Fuses two explicit channels (e.g. a BM25 service on the text side).
    pub fn with_text_scorer(dense: Arc<dyn SemanticScorer>, text: Arc<dyn SemanticScorer>) -> Self {
        Self {
            dense,
            text,
            dense_weight: 0.5,
        }
    }

    /// Sets the dense channel's weight; the full-text channel gets the remainder.
    /// Clamped to `[0, 1]`.
    pub fn with_dense_weight(mut self, dense_weight: f64) -> Self {
        self.dense_weight = dense_weight.clamp(0.0, 1.0);
        self
    }

    /// The dense channel's weight (`1 - this` is the full-text weight).
    pub fn dense_weight(&self) -> f64 {
        self.dense_weight
    }
}

#[async_trait]
impl SemanticScorer for HybridScorer {
    async fn similarity(&self, query: &str, document: &str) -> f64 {
        let dense = self.dense.similarity(query, document).await;
        let text = self.text.similarity(query, document).await;
        let fused = self.dense_weight * dense + (1.0 - self.dense_weight) * text;
        // A misbehaving channel could return out-of-range values; the trait contract
        // says `[0, 1]`, so keep the fused score inside it.
        fused.clamp(0.0, 1.0)
    }
}

// ───────────────────────── short-term tier ─────────────────────────

#[derive(Debug)]
struct ShortNamespace {
    entries: HashMap<String, StoredMemory>,
    /// Insertion order for FIFO eviction (one entry per present key).
    order: VecDeque<String>,
}

impl ShortNamespace {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }
}

/// Bounded in-thread working memory (one FIFO queue per namespace).
///
/// Recall ranks by raw scorer similarity. Cloning is cheap when shared via `Arc`.
pub struct ShortTermMemory {
    inner: Mutex<HashMap<String, ShortNamespace>>,
    capacity: usize,
    scorer: Arc<dyn SemanticScorer>,
    clock: Clock,
}

impl std::fmt::Debug for ShortTermMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShortTermMemory")
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl ShortTermMemory {
    /// Creates a store with the given per-namespace capacity and the default
    /// [`LexicalScorer`].
    pub fn new(capacity: usize) -> Self {
        Self::with_scorer(capacity, Arc::new(LexicalScorer::new()))
    }

    /// Creates a store with a custom semantic scorer.
    pub fn with_scorer(capacity: usize, scorer: Arc<dyn SemanticScorer>) -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            capacity: capacity.max(1),
            scorer,
            clock: real_clock(),
        }
    }

    /// Overrides the wall clock (tests).
    #[cfg(test)]
    fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// Per-namespace entry capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clones the entries of one namespace without holding the lock across await
    /// (the async scorer must not run under a std Mutex).
    fn snapshot(&self, namespace: &str) -> Vec<StoredMemory> {
        let inner = self.inner.lock().unwrap();
        inner
            .get(namespace)
            .map(|ns| ns.entries.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Refreshes last-access metadata for the given keys present in the namespace.
    fn touch(&self, namespace: &str, keys: &[String]) {
        let now = (self.clock)();
        let mut inner = self.inner.lock().unwrap();
        if let Some(ns) = inner.get_mut(namespace) {
            for key in keys {
                if let Some(stored) = ns.entries.get_mut(key) {
                    stored.touch(now);
                }
            }
        }
    }

    /// D7/L-me1: keys of one namespace (without cloning entry values).
    fn keys(&self, namespace: &str) -> Vec<String> {
        let inner = self.inner.lock().unwrap();
        inner
            .get(namespace)
            .map(|ns| ns.entries.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// D7/L-me1: atomically remove-and-return one entry together with its FIFO
    /// position. The key is also removed from the eviction queue, so stale keys
    /// cannot consume eviction slots later. Differs from `forget` in that
    /// `consolidate` uses it to promote the *current* entry rather than a stale
    /// snapshot clone — eliminating the read-then-forget race where a concurrent
    /// re-put of a promoted key would be silently deleted.
    async fn take(
        &self,
        namespace: &str,
        key: &str,
    ) -> Result<Option<(StoredMemory, usize)>, MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::Other(format!("short-term lock poisoned: {e}")))?;
        let Some(ns) = inner.get_mut(namespace) else {
            return Ok(None);
        };
        let Some(stored) = ns.entries.remove(key) else {
            return Ok(None);
        };
        let position = ns
            .order
            .iter()
            .position(|queued| queued == key)
            .unwrap_or(ns.order.len());
        let _ = ns.order.remove(position);
        Ok(Some((stored, position)))
    }

    /// Restores an entry removed by [`take`](Self::take), preserving its access
    /// statistics (created/access time, access count) and FIFO position instead
    /// of re-inserting it as a fresh entry. If a concurrent writer re-put the
    /// key meanwhile, the newer record wins.
    async fn restore(
        &self,
        namespace: &str,
        stored: StoredMemory,
        position: usize,
    ) -> Result<(), MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::Other(format!("short-term lock poisoned: {e}")))?;
        let ns = inner
            .entry(namespace.to_string())
            .or_insert_with(ShortNamespace::new);
        let key = stored.item.key.clone();
        if ns.entries.contains_key(&key) {
            return Ok(());
        }
        let index = position.min(ns.order.len());
        ns.order.insert(index, key.clone());
        ns.entries.insert(key, stored);
        // A concurrent `put` may have consumed the slot freed by `take`.
        while ns.entries.len() > self.capacity {
            let Some(oldest) = ns.order.pop_front() else {
                break;
            };
            ns.entries.remove(&oldest);
        }
        Ok(())
    }
}

#[async_trait]
impl MemoryStore for ShortTermMemory {
    async fn put(&self, namespace: &str, item: MemoryItem) -> Result<(), MemoryError> {
        validate(namespace, &item)?;
        let now = (self.clock)();
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("short-term lock poisoned: {e}")))?;
        let ns = inner
            .entry(namespace.to_string())
            .or_insert_with(ShortNamespace::new);
        let item = MemoryItem {
            importance: item.importance.clamp(0.0, 1.0),
            ..item
        };
        match ns.entries.get_mut(&item.key) {
            Some(existing) => {
                existing.item = item;
                existing.touch(now);
            }
            None => {
                if ns.entries.len() >= self.capacity {
                    if let Some(oldest) = ns.order.pop_front() {
                        ns.entries.remove(&oldest);
                    }
                }
                ns.order.push_back(item.key.clone());
                ns.entries
                    .insert(item.key.clone(), StoredMemory::fresh(item, now));
            }
        }
        Ok(())
    }

    async fn get(&self, namespace: &str, key: &str) -> Result<Option<MemoryItem>, MemoryError> {
        let now = (self.clock)();
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("short-term lock poisoned: {e}")))?;
        Ok(inner.get_mut(namespace).and_then(|ns| {
            ns.entries.get_mut(key).map(|stored| {
                stored.touch(now);
                stored.item.clone()
            })
        }))
    }

    async fn search(&self, query: &MemoryQuery<'_>) -> Result<Vec<MemoryHit>, MemoryError> {
        if query.namespace.trim().is_empty() {
            return Err(MemoryError::Other(
                "memory namespace must not be empty".into(),
            ));
        }
        let entries = self.snapshot(query.namespace);
        let mut scored: Vec<MemoryHit> = Vec::with_capacity(entries.len());
        for stored in &entries {
            let sim = self.scorer.similarity(query.text, &stored.item.text).await;
            if sim >= query.min_score {
                scored.push(MemoryHit::from_stored(stored, sim, MemoryTier::Short));
            }
        }
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let hit_keys: Vec<String> = scored.iter().take(query.k).map(|h| h.key.clone()).collect();
        scored.truncate(query.k);
        self.touch(query.namespace, &hit_keys);
        Ok(scored)
    }

    async fn forget(&self, namespace: &str, key: &str) -> Result<bool, MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("short-term lock poisoned: {e}")))?;
        let removed = inner
            .get_mut(namespace)
            .map(|ns| {
                if ns.entries.remove(key).is_some() {
                    ns.order.retain(|k| k != key);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        Ok(removed)
    }

    async fn clear_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("short-term lock poisoned: {e}")))?;
        Ok(inner
            .remove(namespace)
            .map(|ns| ns.entries.len())
            .unwrap_or(0))
    }

    async fn len_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("short-term lock poisoned: {e}")))?;
        Ok(inner.get(namespace).map(|ns| ns.entries.len()).unwrap_or(0))
    }
}

// ───────────────────────── long-term tier ──────────────────────────

/// Weights and half-life of the long-term ranking formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayWeights {
    /// Weight of semantic similarity.
    pub similarity: f64,
    /// Weight of recency.
    pub recency: f64,
    /// Weight of importance.
    pub importance: f64,
    /// Age at which the recency term is 0.5.
    pub recency_half_life: Duration,
}

impl Default for DecayWeights {
    fn default() -> Self {
        Self {
            similarity: 0.7,
            recency: 0.15,
            importance: 0.15,
            recency_half_life: Duration::from_secs(7 * 24 * 3600),
        }
    }
}

impl DecayWeights {
    /// Creates weights with the default 0.7 / 0.15 / 0.15 mix and a 7-day half-life.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets all three mix weights (need not sum to 1; the score is a plain weighted sum).
    pub fn with_weights(mut self, similarity: f64, recency: f64, importance: f64) -> Self {
        self.similarity = similarity;
        self.recency = recency;
        self.importance = importance;
        self
    }

    /// Sets the recency half-life.
    pub fn with_half_life(mut self, half_life: Duration) -> Self {
        self.recency_half_life = half_life;
        self
    }

    /// Pure ranking score. `age` is time since last access; `similarity`/`importance`
    /// are in `[0, 1]`.
    pub fn score(&self, similarity: f64, importance: f64, age: Duration) -> f64 {
        let half = self.recency_half_life.as_secs_f64().max(f64::MIN_POSITIVE);
        let recency = (-age.as_secs_f64() / half * std::f64::consts::LN_2).exp();
        let raw =
            self.similarity * similarity + self.recency * recency + self.importance * importance;
        raw.clamp(0.0, 1.0)
    }
}

/// Default per-namespace entry ceiling for long-term memory (0.25.0 D4/M-me3).
const DEFAULT_LONG_TERM_CAPACITY: usize = 256;

/// Long-term memory with weighted-decay ranking, bounded by capacity + optional TTL.
pub struct LongTermMemory {
    inner: Mutex<HashMap<String, HashMap<String, StoredMemory>>>,
    weights: DecayWeights,
    scorer: Arc<dyn SemanticScorer>,
    clock: Clock,
    /// Max entries per namespace; `None` = unbounded (avoids only-rising growth).
    capacity: Option<usize>,
    /// Optional age-out: entries idle past this TTL are evicted.
    ttl: Option<Duration>,
}

impl std::fmt::Debug for LongTermMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LongTermMemory")
            .field("weights", &self.weights)
            .finish_non_exhaustive()
    }
}

impl LongTermMemory {
    /// Creates a store with default [`DecayWeights`] and [`LexicalScorer`].
    pub fn new() -> Self {
        Self::with_config(DecayWeights::default(), Arc::new(LexicalScorer::new()))
    }

    /// Whether `key` currently has a long-term entry. Non-touching: unlike
    /// `get` this does not count as an access.
    fn contains(&self, namespace: &str, key: &str) -> Result<bool, MemoryError> {
        let inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("long-term lock poisoned: {e}")))?;
        Ok(inner
            .get(namespace)
            .is_some_and(|map| map.contains_key(key)))
    }

    /// Replaces an existing entry's item (text, importance, metadata) with the
    /// incoming one while keeping the entry's identity (earliest creation time)
    /// and accumulating accesses. Used by write-through `put`: a fresh value
    /// must *replace* the durable attributes, not merge with them (a merge would
    /// resurrect the old importance/metadata after the short tier evicts the
    /// fresh value). Promotion still uses [`upsert`](Self::upsert), where merging
    /// evidence is the point.
    fn overwrite(&self, namespace: &str, incoming: StoredMemory) -> Result<(), MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("long-term lock poisoned: {e}")))?;
        let map = inner.entry(namespace.to_string()).or_default();
        match map.get_mut(&incoming.item.key) {
            None => {
                map.insert(incoming.item.key.clone(), incoming);
            }
            Some(existing) => {
                existing.created_at = existing.created_at.min(incoming.created_at);
                existing.item = incoming.item;
                existing.last_access_at = incoming.last_access_at;
                existing.access_count = existing.access_count.saturating_add(1);
            }
        }
        let now = (self.clock)();
        self.enforce_bounds(map, now);
        Ok(())
    }

    /// Creates a store with explicit weights and scorer.
    pub fn with_config(weights: DecayWeights, scorer: Arc<dyn SemanticScorer>) -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            weights,
            scorer,
            clock: real_clock(),
            capacity: Some(DEFAULT_LONG_TERM_CAPACITY),
            ttl: None,
        }
    }

    /// Sets the per-namespace entry ceiling (FIFO-by-value eviction of the
    /// lowest-ranked entries above the cap). `None` disables the bound.
    pub fn with_capacity(mut self, capacity: Option<usize>) -> Self {
        self.capacity = capacity;
        self
    }

    /// Sets an idle TTL: entries not accessed within `ttl` are evicted.
    pub fn with_ttl(mut self, ttl: Option<Duration>) -> Self {
        self.ttl = ttl;
        self
    }

    /// Overrides the wall clock (tests).
    #[cfg(test)]
    fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// Ranking configuration.
    pub fn weights(&self) -> &DecayWeights {
        &self.weights
    }

    /// Direct upsert used by [`TwoTierMemory`] promotion (merges with an existing entry).
    fn upsert(&self, namespace: &str, incoming: StoredMemory) -> Result<(), MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("long-term lock poisoned: {e}")))?;
        let map = inner.entry(namespace.to_string()).or_default();
        match map.get_mut(&incoming.item.key) {
            None => {
                map.insert(incoming.item.key.clone(), incoming);
            }
            Some(existing) => {
                // Merge: keep the older creation time, the freshest access, summed
                // accesses, the highest importance, and the newer text/metadata.
                existing.created_at = existing.created_at.min(incoming.created_at);
                existing.last_access_at = existing.last_access_at.max(incoming.last_access_at);
                existing.access_count = existing.access_count.saturating_add(incoming.access_count);
                existing.item.importance = existing.item.importance.max(incoming.item.importance);
                for (k, v) in incoming.item.metadata {
                    existing.item.metadata.insert(k, v);
                }
                existing.item.text = incoming.item.text;
            }
        }
        // D4/M-me3: promotion via upsert must trim the long tier too, otherwise
        // consolidate would only ever grow it ("只升不降").
        let now = (self.clock)();
        self.enforce_bounds(map, now);
        Ok(())
    }

    /// D4/M-me3: enforce the capacity ceiling and optional TTL on a namespace map.
    ///
    /// TTL removes entries idle past the deadline. Capacity evicts the
    /// lowest-value entries first — value is the same weighted decay score used
    /// by ranking (with a zero similarity term), so the bound preserves the
    /// highest-importance/most-recently-accessed memories.
    fn enforce_bounds(&self, map: &mut HashMap<String, StoredMemory>, now: SystemTime) {
        if let Some(ttl) = self.ttl {
            map.retain(|_k, st| {
                now.duration_since(st.last_access_at)
                    .map(|d| d <= ttl)
                    .unwrap_or(true)
            });
        }
        if let Some(cap) = self.capacity {
            while map.len() > cap {
                match map
                    .iter()
                    .min_by(|(_, a), (_, b)| {
                        let va = self.eviction_value(a, now);
                        let vb = self.eviction_value(b, now);
                        va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(k, _)| k.clone())
                {
                    Some(k) => {
                        map.remove(&k);
                    }
                    None => break,
                }
            }
        }
    }

    /// Lower-bound value of one entry for capacity eviction.
    fn eviction_value(&self, stored: &StoredMemory, now: SystemTime) -> f64 {
        let age = now
            .duration_since(stored.last_access_at)
            .unwrap_or(Duration::ZERO);
        // Zero similarity term: rank purely on importance × recency × access
        // via the configured weights.
        self.weights.score(0.0, stored.item.importance, age)
    }

    fn snapshot(&self, namespace: &str) -> Vec<StoredMemory> {
        let inner = self.inner.lock().unwrap();
        inner
            .get(namespace)
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    fn touch(&self, namespace: &str, keys: &[String]) {
        let now = (self.clock)();
        let mut inner = self.inner.lock().unwrap();
        if let Some(map) = inner.get_mut(namespace) {
            for key in keys {
                if let Some(stored) = map.get_mut(key) {
                    stored.touch(now);
                }
            }
        }
    }
}

impl Default for LongTermMemory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl MemoryStore for LongTermMemory {
    async fn put(&self, namespace: &str, item: MemoryItem) -> Result<(), MemoryError> {
        validate(namespace, &item)?;
        let now = (self.clock)();
        self.upsert(
            namespace,
            StoredMemory::fresh(
                MemoryItem {
                    importance: item.importance.clamp(0.0, 1.0),
                    ..item
                },
                now,
            ),
        )
    }

    async fn get(&self, namespace: &str, key: &str) -> Result<Option<MemoryItem>, MemoryError> {
        let now = (self.clock)();
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("long-term lock poisoned: {e}")))?;
        Ok(inner
            .get_mut(namespace)
            .and_then(|m| m.get_mut(key))
            .map(|stored| {
                stored.touch(now);
                stored.item.clone()
            }))
    }

    async fn search(&self, query: &MemoryQuery<'_>) -> Result<Vec<MemoryHit>, MemoryError> {
        if query.namespace.trim().is_empty() {
            return Err(MemoryError::Other(
                "memory namespace must not be empty".into(),
            ));
        }
        let now = (self.clock)();
        let entries = self.snapshot(query.namespace);
        let mut scored: Vec<MemoryHit> = Vec::with_capacity(entries.len());
        for stored in entries {
            let sim = self.scorer.similarity(query.text, &stored.item.text).await;
            let age = now
                .duration_since(stored.last_access_at)
                .unwrap_or(Duration::ZERO);
            let score = self.weights.score(sim, stored.item.importance, age);
            if score >= query.min_score {
                scored.push(MemoryHit::from_stored(&stored, score, MemoryTier::Long));
            }
        }
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let hit_keys: Vec<String> = scored.iter().take(query.k).map(|h| h.key.clone()).collect();
        scored.truncate(query.k);
        self.touch(query.namespace, &hit_keys);
        Ok(scored)
    }

    async fn forget(&self, namespace: &str, key: &str) -> Result<bool, MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("long-term lock poisoned: {e}")))?;
        Ok(inner
            .get_mut(namespace)
            .map(|m| m.remove(key).is_some())
            .unwrap_or(false))
    }

    async fn clear_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("long-term lock poisoned: {e}")))?;
        Ok(inner.remove(namespace).map(|m| m.len()).unwrap_or(0))
    }

    async fn len_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let inner = self
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("long-term lock poisoned: {e}")))?;
        Ok(inner.get(namespace).map(|m| m.len()).unwrap_or(0))
    }
}

// ─────────────────────── promotion / two tiers ──────────────────────

/// Policy deciding which short-term entries consolidate into long-term memory.
///
/// An entry qualifies when **either** condition holds: importance is at least
/// `min_importance`, or it has been accessed at least `min_access_count` times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotionPolicy {
    /// Importance floor for immediate promotion.
    pub min_importance: f64,
    /// Re-access threshold for promotion of merely-useful memories.
    pub min_access_count: u64,
}

impl Default for PromotionPolicy {
    fn default() -> Self {
        Self {
            min_importance: 0.8,
            min_access_count: 3,
        }
    }
}

impl PromotionPolicy {
    /// Creates the default policy (importance ≥ 0.8 or ≥ 3 accesses).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the importance floor.
    pub fn with_min_importance(mut self, min_importance: f64) -> Self {
        self.min_importance = min_importance.clamp(0.0, 1.0);
        self
    }

    /// Sets the re-access threshold.
    pub fn with_min_access_count(mut self, min_access_count: u64) -> Self {
        self.min_access_count = min_access_count;
        self
    }

    /// Pure predicate over a stored entry.
    pub fn qualifies(&self, stored: &StoredMemory) -> bool {
        stored.item.importance >= self.min_importance
            || stored.access_count >= self.min_access_count
    }
}

/// Two-tier memory: bounded short-term working store + decayed long-term store.
///
/// - Writes ([`put`](MemoryStore::put)) always land in the short tier.
/// - [`get`](MemoryStore::get) checks the short tier first, then the long tier.
/// - [`search`](MemoryStore::search) scores **both** tiers with the long-term weighted
///   formula (so cross-tier ordering is on one scale), de-duplicating by key with the
///   short tier preferred.
/// - [`consolidate`](TwoTierMemory::consolidate) promotes qualifying short-term entries
///   into long-term memory and removes them from the short tier.
pub struct TwoTierMemory {
    short: Arc<ShortTermMemory>,
    long: Arc<LongTermMemory>,
    policy: Mutex<PromotionPolicy>,
    scorer: Arc<dyn SemanticScorer>,
    weights: DecayWeights,
    clock: Clock,
    /// Serializes a write-through `put`, a `forget`, and a consolidation pass.
    ///
    /// `put` reads the long-tier presence bit and then writes; consolidation
    /// removes a short entry and promotes it; `forget` deletes from both tiers.
    /// Without one lock across these paths, a `put` that observed "absent" can
    /// interleave with a promotion and leave the older promoted value in the long
    /// tier (where it resurfaces after short-tier eviction), and a concurrent
    /// `forget` can be undone by the promotion's in-flight insert (FA-86).
    write_lock: tokio::sync::Mutex<()>,
}

impl std::fmt::Debug for TwoTierMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoTierMemory")
            .field("policy", &self.policy)
            .field("weights", &self.weights)
            .finish_non_exhaustive()
    }
}

impl TwoTierMemory {
    /// Creates a two-tier store with default capacity/weights/scorer/policy.
    pub fn new(short_capacity: usize) -> Self {
        let scorer: Arc<dyn SemanticScorer> = Arc::new(LexicalScorer::new());
        let weights = DecayWeights::default();
        Self {
            short: Arc::new(ShortTermMemory::with_scorer(short_capacity, scorer.clone())),
            long: Arc::new(LongTermMemory::with_config(weights, scorer.clone())),
            policy: Mutex::new(PromotionPolicy::default()),
            scorer,
            weights,
            clock: real_clock(),
            write_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Replaces the promotion policy.
    pub fn with_policy(self, policy: PromotionPolicy) -> Self {
        *self.policy.lock().unwrap() = policy;
        self
    }

    /// Overrides the wall clock on both tiers and the unified ranking.
    ///
    /// Test-only constructor: call **before** seeding data — the tiers are rebuilt, so
    /// previously stored entries are lost.
    #[cfg(test)]
    pub(crate) fn with_clock(mut self, clock: Clock) -> Self {
        let capacity = self.short.capacity();
        self.short = Arc::new(
            ShortTermMemory::with_scorer(capacity, self.scorer.clone()).with_clock(clock.clone()),
        );
        self.long = Arc::new(
            LongTermMemory::with_config(self.weights, self.scorer.clone())
                .with_clock(clock.clone()),
        );
        self.clock = clock;
        self
    }

    /// The short-term tier (direct access for seeding/tests).
    pub fn short_term(&self) -> Arc<ShortTermMemory> {
        self.short.clone()
    }

    /// The long-term tier (direct access for seeding/tests).
    pub fn long_term(&self) -> Arc<LongTermMemory> {
        self.long.clone()
    }

    /// Replaces the promotion policy at runtime.
    pub fn set_policy(&self, policy: PromotionPolicy) {
        *self.policy.lock().unwrap() = policy;
    }

    /// Promotes qualifying short-term entries of one namespace into long-term memory,
    /// removing promoted entries from the short tier. Returns the promoted keys.
    pub async fn consolidate_namespace(&self, namespace: &str) -> Result<Vec<String>, MemoryError> {
        // Serialize against write-through `put`: the presence check and the
        // short-tier write must not interleave with take+promote.
        let _write = self.write_lock.lock().await;
        let policy = *self
            .policy
            .lock()
            .map_err(|e| MemoryError::Other(format!("promotion policy lock poisoned: {e}")))?;
        // D7/L-me1: key-driven promotion via atomic take-then-decide. We advance
        // by key (never a whole-namespace snapshot clone), taking the *current*
        // entry atomically so a concurrent re-put cannot be deleted by a stale
        // forget. Non-qualifying entries are restored with their access
        // statistics and FIFO position intact.
        let keys = self.short.keys(namespace);
        let mut promoted = Vec::new();
        for key in keys {
            let Some((stored, position)) = self.short.take(namespace, &key).await? else {
                // Already taken/removed concurrently — nothing to promote.
                continue;
            };
            if policy.qualifies(&stored) {
                self.long.upsert(namespace, stored)?;
                promoted.push(key);
            } else {
                // Not qualified: put it back (it was only removed to make the
                // promotion decision atomic against concurrent re-puts).
                self.short.restore(namespace, stored, position).await?;
            }
        }
        Ok(promoted)
    }

    /// Promotes qualifying entries across every short-term namespace.
    pub async fn consolidate(&self) -> Result<Vec<String>, MemoryError> {
        let namespaces: Vec<String> = self.short.inner.lock().unwrap().keys().cloned().collect();
        let mut all = Vec::new();
        for namespace in namespaces {
            all.extend(self.consolidate_namespace(&namespace).await?);
        }
        Ok(all)
    }

    /// Unified weighted score for cross-tier ranking (same scale for every candidate).
    async fn rank_one(&self, stored: &StoredMemory, query: &str, now: SystemTime) -> f64 {
        let sim = self.scorer.similarity(query, &stored.item.text).await;
        let age = now
            .duration_since(stored.last_access_at)
            .unwrap_or(Duration::ZERO);
        self.weights.score(sim, stored.item.importance, age)
    }
}

#[async_trait]
impl MemoryStore for TwoTierMemory {
    async fn put(&self, namespace: &str, item: MemoryItem) -> Result<(), MemoryError> {
        // Write through to the long tier when the key already has a durable
        // value: the short tier is bounded, and evicting the fresh value used to
        // resurrect the older long-term text on the next `get`. Keeping the long
        // tier in sync means the newest value always survives eviction.
        //
        // The presence check and both writes are one critical section with
        // `consolidate_namespace`, so a concurrent promotion cannot insert the
        // older short value into the long tier between our check and write.
        let _write = self.write_lock.lock().await;
        let in_long = self.long.contains(namespace, &item.key)?;
        let for_long = in_long.then(|| item.clone());
        self.short.put(namespace, item).await?;
        if let Some(item) = for_long {
            let now = (self.clock)();
            self.long
                .overwrite(namespace, StoredMemory::fresh(item, now))?;
        }
        Ok(())
    }

    async fn get(&self, namespace: &str, key: &str) -> Result<Option<MemoryItem>, MemoryError> {
        if let Some(item) = self.short.get(namespace, key).await? {
            return Ok(Some(item));
        }
        self.long.get(namespace, key).await
    }

    async fn search(&self, query: &MemoryQuery<'_>) -> Result<Vec<MemoryHit>, MemoryError> {
        if query.namespace.trim().is_empty() {
            return Err(MemoryError::Other(
                "memory namespace must not be empty".into(),
            ));
        }
        let now = (self.clock)();

        // Resolve the effective version per key BEFORE scoring. The short tier
        // holds the freshest write, so an older long-term value with the same
        // key must never surface — not even when the short value falls below
        // `min_score`. Filtering first and de-duplicating afterwards used to let
        // the stale long-term value through in exactly that case.
        let mut effective: HashMap<String, (StoredMemory, MemoryTier)> = HashMap::new();
        for stored in self.long.snapshot(query.namespace) {
            effective.insert(stored.item.key.clone(), (stored, MemoryTier::Long));
        }
        for stored in self.short.snapshot(query.namespace) {
            // Short wins unconditionally: it is the current value for this key.
            effective.insert(stored.item.key.clone(), (stored, MemoryTier::Short));
        }

        let mut hits: Vec<MemoryHit> = Vec::with_capacity(effective.len());
        for (stored, tier) in effective.values() {
            let score = self.rank_one(stored, query.text, now).await;
            if score >= query.min_score {
                hits.push(MemoryHit::from_stored(stored, score, *tier));
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                // Stable across runs even for equal scores (HashMap iteration
                // order must not leak into the result).
                .then_with(|| a.key.cmp(&b.key))
        });
        hits.truncate(query.k);

        // Refresh access metadata in the tier each surviving hit came from.
        let mut short_keys = Vec::new();
        let mut long_keys = Vec::new();
        for hit in &hits {
            match hit.tier {
                MemoryTier::Short => short_keys.push(hit.key.clone()),
                MemoryTier::Long => long_keys.push(hit.key.clone()),
            }
        }
        self.short.touch(query.namespace, &short_keys);
        self.long.touch(query.namespace, &long_keys);
        Ok(hits)
    }

    async fn forget(&self, namespace: &str, key: &str) -> Result<bool, MemoryError> {
        // FA-86: participate in the promotion write lock. Consolidation removes a
        // qualifying short-term entry and then inserts it into the long tier; without
        // this lock a concurrent `forget` could delete the key from both tiers between
        // those two steps and return with the key absent, only for the in-flight
        // promotion to insert it again (resurrecting a forgotten entry).
        let _write = self.write_lock.lock().await;
        let in_short = self.short.forget(namespace, key).await?;
        let in_long = self.long.forget(namespace, key).await?;
        Ok(in_short || in_long)
    }

    async fn clear_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let mut short = self
            .short
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("short-term lock poisoned: {e}")))?;
        let mut long = self
            .long
            .inner
            .lock()
            .map_err(|e| MemoryError::SaveError(format!("long-term lock poisoned: {e}")))?;
        let short_entries = short.remove(namespace);
        let long_entries = long.remove(namespace);
        let mut keys = std::collections::HashSet::new();
        if let Some(ns) = short_entries {
            keys.extend(ns.entries.into_keys());
        }
        if let Some(ns) = long_entries {
            keys.extend(ns.into_keys());
        }
        Ok(keys.len())
    }

    async fn len_namespace(&self, namespace: &str) -> Result<usize, MemoryError> {
        let short = self
            .short
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("short-term lock poisoned: {e}")))?;
        let long = self
            .long
            .inner
            .lock()
            .map_err(|e| MemoryError::LoadError(format!("long-term lock poisoned: {e}")))?;
        let mut keys = std::collections::HashSet::new();
        if let Some(ns) = short.get(namespace) {
            keys.extend(ns.entries.keys());
        }
        if let Some(ns) = long.get(namespace) {
            keys.extend(ns.keys());
        }
        Ok(keys.len())
    }
}

// ─────────────────────────── extraction ─────────────────────────────

/// Turns a completed conversation turn into durable memories.
///
/// Implementations call an LLM, apply heuristics, or simply filter; returning an empty
/// vector means "nothing worth remembering from this turn". The agent executor runs
/// this on a detached task so a slow extractor never blocks the control loop.
#[async_trait]
pub trait MemoryExtractor: Send + Sync {
    /// Extracts zero or more memories from one user/assistant exchange.
    async fn extract(
        &self,
        namespace: &str,
        user_input: &str,
        assistant_output: &str,
    ) -> Result<Vec<MemoryItem>, MemoryError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock_at(secs: u64) -> Clock {
        Arc::new(move || std::time::UNIX_EPOCH + Duration::from_secs(secs))
    }

    fn item(key: &str, text: &str, importance: f64) -> MemoryItem {
        MemoryItem::new(key, text).with_importance(importance)
    }

    #[tokio::test]
    async fn lexical_scorer_ranks_shared_terms_first() {
        assert!(LexicalScorer::score("rust memory decay", "rust memory decay") > 0.99);
        let exact =
            LexicalScorer::score("rust agent framework", "the rust agent framework is fast");
        let unrelated = LexicalScorer::score("rust agent framework", "banana bread recipe sunday");
        assert!(exact > unrelated);
        assert_eq!(LexicalScorer::score("", "anything"), 0.0);
    }

    #[tokio::test]
    async fn namespace_isolation_covers_get_search_forget_and_clear() {
        let store = ShortTermMemory::new(10);
        store
            .put("a", item("k1", "shared secret alpha", 0.5))
            .await
            .unwrap();
        store
            .put("b", item("k1", "shared secret beta", 0.5))
            .await
            .unwrap();

        // Exact KV is namespaced.
        assert_eq!(
            store.get("a", "k1").await.unwrap().unwrap().text,
            "shared secret alpha"
        );
        assert_eq!(store.len_namespace("a").await.unwrap(), 1);
        assert_eq!(store.len_namespace("b").await.unwrap(), 1);
        assert_eq!(store.len_namespace("c").await.unwrap(), 0);

        // Semantic recall never crosses namespaces.
        let hits_a = store
            .search(&MemoryQuery::new("a", "secret alpha").k(5))
            .await
            .unwrap();
        assert_eq!(hits_a.len(), 1);
        assert_eq!(hits_a[0].text, "shared secret alpha");
        assert!(store
            .search(&MemoryQuery::new("c", "secret"))
            .await
            .unwrap()
            .is_empty());

        // Forget / clear stay inside the namespace.
        assert!(store.forget("a", "k1").await.unwrap());
        assert!(!store.forget("a", "k1").await.unwrap());
        assert_eq!(store.len_namespace("b").await.unwrap(), 1);
        assert_eq!(store.clear_namespace("b").await.unwrap(), 1);
        assert_eq!(store.len_namespace("b").await.unwrap(), 0);
    }

    #[tokio::test]
    async fn short_term_validates_inputs_and_evicts_fifo() {
        let store = ShortTermMemory::new(2);
        assert!(store.put("ns", MemoryItem::new("", "x")).await.is_err());
        assert!(store.put("ns", MemoryItem::new("k", " ")).await.is_err());
        assert!(store.put("", MemoryItem::new("k", "x")).await.is_err());

        store
            .put("ns", item("first", "first entry text", 0.5))
            .await
            .unwrap();
        store
            .put("ns", item("second", "second entry text", 0.5))
            .await
            .unwrap();
        store
            .put("ns", item("third", "third entry text", 0.5))
            .await
            .unwrap();
        assert_eq!(store.len_namespace("ns").await.unwrap(), 2);
        assert!(store.get("ns", "first").await.unwrap().is_none());
        assert!(store.get("ns", "second").await.unwrap().is_some());
        assert!(store.get("ns", "third").await.unwrap().is_some());

        // Re-putting an existing key does not consume an extra slot.
        store
            .put("ns", item("second", "second updated", 0.9))
            .await
            .unwrap();
        assert_eq!(store.len_namespace("ns").await.unwrap(), 2);
        assert_eq!(
            store.get("ns", "second").await.unwrap().unwrap().importance,
            0.9
        );
    }

    #[tokio::test]
    async fn get_counts_as_access_for_promotion() {
        let store = ShortTermMemory::new(10);
        store
            .put("ns", item("k", "watched fact", 0.1))
            .await
            .unwrap();
        store.get("ns", "k").await.unwrap();
        store.get("ns", "k").await.unwrap();
        // put itself counts as access 1 → two more gets reach 3.
        let stored = store.snapshot("ns").pop().unwrap();
        assert_eq!(stored.access_count, 3);
    }

    /// Mutable clock handle shared between the test and the store.
    fn moving_clock(secs: Arc<Mutex<u64>>) -> Clock {
        Arc::new(move || std::time::UNIX_EPOCH + Duration::from_secs(*secs.lock().unwrap()))
    }

    #[tokio::test]
    async fn long_term_decay_rewards_recency_and_importance() {
        // Pure formula: identical similarity, recency and importance move the score.
        let w = DecayWeights::default().with_half_life(Duration::from_secs(10));
        let fresh = w.score(1.0, 0.5, Duration::from_secs(0));
        let stale = w.score(1.0, 0.5, Duration::from_secs(30));
        assert!(fresh > stale);
        let important_stale = w.score(1.0, 1.0, Duration::from_secs(30));
        assert!(important_stale > stale);
        // At one half-life the recency term contributes half its weight.
        let half = w.score(0.0, 0.0, Duration::from_secs(10));
        assert!((half - 0.15 * 0.5).abs() < 1e-9);

        // End-to-end: same text (identical similarity) written at t=0 and t=100, queried
        // at t=100 — the newer entry must outrank the stale one.
        let t = Arc::new(Mutex::new(0u64));
        let long = LongTermMemory::with_config(
            DecayWeights::default().with_half_life(Duration::from_secs(10)),
            Arc::new(LexicalScorer::new()),
        )
        .with_clock(moving_clock(t.clone()));
        long.put("ns", item("old", "same fact wording", 0.5))
            .await
            .unwrap();
        *t.lock().unwrap() = 100;
        long.put("ns", item("new", "same fact wording", 0.5))
            .await
            .unwrap();

        let hits = long
            .search(&MemoryQuery::new("ns", "same fact wording").k(5))
            .await
            .unwrap();
        assert_eq!(hits[0].key, "new");
        assert_eq!(hits[0].tier, MemoryTier::Long);
        assert!(hits[0].score > hits[1].score);
    }

    #[tokio::test]
    async fn consolidation_promotes_by_importance_or_access_and_merges() {
        let mem = TwoTierMemory::new(10).with_clock(clock_at(0));
        mem.put("ns", item("hot", "important fact", 0.95))
            .await
            .unwrap();
        mem.put("ns", item("warm", "reaccessed fact", 0.2))
            .await
            .unwrap();
        mem.put("ns", item("cold", "ignored fact", 0.2))
            .await
            .unwrap();
        // Warm earns two re-accesses (put = 1, total 3 → threshold).
        mem.get("ns", "warm").await.unwrap();
        mem.get("ns", "warm").await.unwrap();

        let promoted = mem.consolidate_namespace("ns").await.unwrap();
        assert!(promoted.contains(&"hot".to_string()));
        assert!(promoted.contains(&"warm".to_string()));
        assert!(!promoted.contains(&"cold".to_string()));
        assert_eq!(promoted.len(), 2);

        // Promoted entries left the short tier and live in long-term.
        assert!(mem.short_term().get("ns", "hot").await.unwrap().is_none());
        assert_eq!(mem.long_term().len_namespace("ns").await.unwrap(), 2);
        assert_eq!(mem.short_term().len_namespace("ns").await.unwrap(), 1);
        // get() still resolves promoted entries through the long tier.
        assert!(mem.get("ns", "hot").await.unwrap().is_some());

        // Re-promotion merges rather than duplicating: same key returns from short with
        // a lower importance and accumulated accesses.
        mem.put("ns", item("hot", "important fact refined", 0.3))
            .await
            .unwrap();
        mem.short_term().get("ns", "hot").await.unwrap();
        mem.short_term().get("ns", "hot").await.unwrap();
        let again = mem.consolidate_namespace("ns").await.unwrap();
        assert_eq!(again, vec!["hot".to_string()]);
        let merged = mem.long_term().get("ns", "hot").await.unwrap().unwrap();
        assert_eq!(merged.text, "important fact refined");
        // Write-through already replaced the durable attributes with the newest
        // write (importance 0.3); re-promotion merges equal values.
        assert!((merged.importance - 0.3).abs() < f64::EPSILON);
        assert_eq!(mem.long_term().len_namespace("ns").await.unwrap(), 2);
    }

    /// Promoted entries must also leave the short tier's FIFO queue: stale queue
    /// keys used to consume eviction slots and let the tier grow past capacity.
    #[tokio::test]
    async fn consolidation_removes_promoted_keys_from_the_eviction_queue() {
        let mem = TwoTierMemory::new(2)
            .with_policy(PromotionPolicy::default().with_min_importance(0.0))
            .with_clock(clock_at(0));
        mem.put("ns", item("a", "alpha fact", 0.5)).await.unwrap();
        mem.put("ns", item("b", "beta fact", 0.5)).await.unwrap();
        assert_eq!(mem.consolidate_namespace("ns").await.unwrap().len(), 2);
        assert_eq!(mem.short_term().len_namespace("ns").await.unwrap(), 0);

        mem.put("ns", item("c", "gamma fact", 0.5)).await.unwrap();
        mem.put("ns", item("d", "delta fact", 0.5)).await.unwrap();
        mem.put("ns", item("e", "epsilon fact", 0.5)).await.unwrap();
        assert_eq!(
            mem.short_term().len_namespace("ns").await.unwrap(),
            2,
            "stale queue entries must not let the short tier exceed capacity"
        );
        assert!(mem.short_term().get("ns", "c").await.unwrap().is_none());
    }

    /// A non-promoted entry keeps its access count across a consolidate pass:
    /// restoring it via a fresh put used to reset the count and block promotion.
    #[tokio::test]
    async fn consolidation_preserves_access_counts_of_unpromoted_entries() {
        let mem = TwoTierMemory::new(10)
            .with_policy(
                PromotionPolicy::default()
                    .with_min_importance(1.0)
                    .with_min_access_count(3),
            )
            .with_clock(clock_at(0));
        mem.put("ns", item("kept", "useful fact", 0.2))
            .await
            .unwrap();
        mem.get("ns", "kept").await.unwrap(); // access 2

        assert!(mem.consolidate_namespace("ns").await.unwrap().is_empty());

        mem.get("ns", "kept").await.unwrap(); // access 3
        let promoted = mem.consolidate_namespace("ns").await.unwrap();
        assert_eq!(promoted, vec!["kept".to_string()]);
    }

    /// A key rewritten in the short tier must never surface the older long-term
    /// value — not even when the fresh short value falls below the score
    /// threshold (filter-then-dedupe used to leak the stale one).
    #[tokio::test]
    async fn search_never_returns_a_stale_long_term_value_for_a_fresher_short_one() {
        let mem = TwoTierMemory::new(10)
            .with_policy(PromotionPolicy::default().with_min_importance(0.0))
            .with_clock(clock_at(0));
        mem.put("ns", item("contact", "apple", 0.5)).await.unwrap();
        mem.consolidate_namespace("ns").await.unwrap(); // long: apple
        mem.put("ns", item("contact", "banana", 0.5)).await.unwrap(); // short: banana

        // "banana" scores well below 0.5 against "apple"; the stale long value
        // would score ~0.9 and used to slip through the threshold.
        let hits = mem
            .search(&MemoryQuery::new("ns", "apple").min_score(0.5).k(5))
            .await
            .unwrap();
        assert!(
            hits.iter().all(|hit| hit.text != "apple"),
            "stale long-term value surfaced: {:?}",
            hits.iter().map(|hit| hit.text.as_str()).collect::<Vec<_>>()
        );
    }

    /// Writing a key that already has a long-term value must update the durable
    /// tier too: evicting the fresh short-tier value must not resurrect the old
    /// long-term text.
    #[tokio::test]
    async fn evicting_a_fresh_short_value_does_not_resurrect_the_old_long_value() {
        let mem = TwoTierMemory::new(1)
            .with_policy(PromotionPolicy::default().with_min_importance(0.0))
            .with_clock(clock_at(0));
        mem.put("ns", item("x", "old", 0.5)).await.unwrap();
        mem.consolidate_namespace("ns").await.unwrap(); // long: x=old

        mem.put("ns", item("x", "new", 0.5)).await.unwrap(); // short x=new, long updated
                                                             // Capacity 1: writing another key evicts the short x entry.
        mem.put("ns", item("other", "evicts x", 0.5)).await.unwrap();

        let got = mem.get("ns", "x").await.unwrap().unwrap();
        assert_eq!(
            got.text, "new",
            "the durable tier must hold the newest value"
        );
    }

    /// Write-through replaces the durable item's attributes too: the old
    /// importance and metadata must not merge back after the short value is
    /// evicted.
    #[tokio::test]
    async fn write_through_replaces_importance_and_metadata_instead_of_merging() {
        let mem = TwoTierMemory::new(1)
            .with_policy(PromotionPolicy::default().with_min_importance(0.0))
            .with_clock(clock_at(0));
        let mut old = item("x", "old", 0.9);
        old.metadata
            .insert("source".to_string(), "old-doc".to_string());
        mem.put("ns", old).await.unwrap();
        mem.consolidate_namespace("ns").await.unwrap(); // long: x importance 0.9 + metadata

        // Fresh value: lower importance, no metadata.
        mem.put("ns", item("x", "new", 0.1)).await.unwrap();
        // Evict the short entry.
        mem.put("ns", item("other", "evicts x", 0.5)).await.unwrap();

        let got = mem.get("ns", "x").await.unwrap().unwrap();
        assert_eq!(got.text, "new");
        assert!((got.importance - 0.1).abs() < f64::EPSILON);
        assert!(
            got.metadata.is_empty(),
            "old metadata must not reappear: {:?}",
            got.metadata
        );
    }

    /// A `put` that observes "absent from the long tier" must not race a
    /// consolidation that promotes the older short-tier value. Both paths share
    /// one write lock, so after eviction the durable tier holds the newest text.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_put_and_consolidate_do_not_resurrect_a_stale_value() {
        for _ in 0..64 {
            let mem = Arc::new(
                TwoTierMemory::new(1)
                    .with_policy(PromotionPolicy::default().with_min_importance(0.0))
                    .with_clock(clock_at(0)),
            );
            mem.put("ns", item("x", "old", 0.5)).await.unwrap();

            let writer = {
                let mem = mem.clone();
                tokio::spawn(async move { mem.put("ns", item("x", "new", 0.5)).await })
            };
            let promoter = {
                let mem = mem.clone();
                tokio::spawn(async move { mem.consolidate_namespace("ns").await })
            };
            writer.await.unwrap().unwrap();
            promoter.await.unwrap().unwrap();

            // Evict the short-tier copy so `get` falls back to the durable tier.
            mem.put("ns", item("other", "evicts x", 0.5)).await.unwrap();
            let got = mem.get("ns", "x").await.unwrap().unwrap();
            assert_eq!(
                got.text, "new",
                "a concurrent consolidation resurrected the stale value"
            );
        }
    }

    #[tokio::test]
    async fn two_tier_search_merges_dedupes_and_ranks_on_one_scale() {
        let mem = TwoTierMemory::new(10)
            .with_policy(PromotionPolicy::default().with_min_importance(0.0))
            .with_clock(clock_at(0));
        mem.put("ns", item("short_only", "alpha distinctive tokens", 0.5))
            .await
            .unwrap();
        mem.put("ns", item("both", "gamma shared wording here", 0.5))
            .await
            .unwrap();
        mem.consolidate_namespace("ns").await.unwrap(); // both → long
                                                        // Re-write "both" into short so it exists in both tiers; add a long-only item.
        mem.put("ns", item("both", "gamma shared wording here fresher", 0.5))
            .await
            .unwrap();
        mem.long_term()
            .put("ns", item("long_only", "beta another memory", 0.5))
            .await
            .unwrap();

        let hits = mem
            .search(
                &MemoryQuery::new("ns", "gamma shared wording")
                    .k(10)
                    .min_score(0.3),
            )
            .await
            .unwrap();
        let keys: Vec<&str> = hits.iter().map(|h| h.key.as_str()).collect();
        assert!(keys.contains(&"both"));
        // A zero-similarity memory (importance-only score 0.075) is filtered out.
        assert!(!keys.contains(&"short_only"));
        assert!(!keys.contains(&"long_only"));
        // No duplicate key from the two tiers.
        assert_eq!(keys.iter().filter(|k| **k == "both").count(), 1);
        // The freshest "both" wins over the stale long-only match.
        assert_eq!(hits[0].key, "both");

        // forget clears whichever tier holds the key; "both" lives in both tiers and
        // is removed from both.
        assert!(mem.forget("ns", "long_only").await.unwrap());
        assert!(mem.forget("ns", "both").await.unwrap());
        // long still holds short_only; short is now empty.
        assert_eq!(mem.len_namespace("ns").await.unwrap(), 1);
    }

    // ---- T2: hybrid (vector + full-text) scorer ----

    /// Dense stand-in: a fixed similarity per document text.
    struct FixedScorer(HashMap<String, f64>);

    impl FixedScorer {
        fn shared(entries: &[(&str, f64)]) -> Arc<dyn SemanticScorer> {
            Arc::new(Self(
                entries
                    .iter()
                    .map(|(text, score)| (text.to_string(), *score))
                    .collect(),
            ))
        }
    }

    #[async_trait]
    impl SemanticScorer for FixedScorer {
        async fn similarity(&self, _query: &str, document: &str) -> f64 {
            self.0.get(document).copied().unwrap_or(0.0)
        }
    }

    const WEATHER: &str = "we discussed the weather and the weekend plans";
    const LITERAL: &str = "the error code E4021 means the quota was exceeded";

    #[tokio::test]
    async fn hybrid_scorer_weights_choose_the_channel() {
        let dense = FixedScorer::shared(&[(WEATHER, 0.9), (LITERAL, 0.1)]);
        let query = "error code E4021";

        // Dense-favoured mixes still follow the embedding (0.9 vs 0.1 is a wide gap).
        let leaning_dense = HybridScorer::new(dense.clone()).with_dense_weight(0.5);
        assert!(
            leaning_dense.similarity(query, WEATHER).await
                > leaning_dense.similarity(query, LITERAL).await
        );

        // Past the crossover the full-text channel takes over: the literal match wins.
        let leaning_text = HybridScorer::new(dense.clone()).with_dense_weight(0.3);
        assert!(
            leaning_text.similarity(query, LITERAL).await
                > leaning_text.similarity(query, WEATHER).await
        );

        // Dense-only: the embedding's favourite wins.
        let dense_only = HybridScorer::new(dense.clone()).with_dense_weight(1.0);
        assert!(
            dense_only.similarity(query, WEATHER).await
                > dense_only.similarity(query, LITERAL).await
        );

        // Full-text-only: the literal match wins outright.
        let text_only = HybridScorer::new(dense).with_dense_weight(0.0);
        assert!(text_only.similarity(query, LITERAL).await > 0.0);
        assert_eq!(text_only.similarity(query, WEATHER).await, 0.0);
    }

    #[tokio::test]
    async fn hybrid_scorer_clamps_weights_and_scores() {
        assert_eq!(
            HybridScorer::new(FixedScorer::shared(&[]))
                .with_dense_weight(2.0)
                .dense_weight(),
            1.0
        );
        assert_eq!(
            HybridScorer::new(FixedScorer::shared(&[]))
                .with_dense_weight(-1.0)
                .dense_weight(),
            0.0
        );
        assert_eq!(
            HybridScorer::new(FixedScorer::shared(&[])).dense_weight(),
            0.5
        );

        // A channel that violates the [0, 1] contract must not leak out.
        let rogue = FixedScorer::shared(&[("doc", 5.0)]);
        let scorer = HybridScorer::new(rogue).with_dense_weight(1.0);
        assert_eq!(scorer.similarity("q", "doc").await, 1.0);
    }

    /// End-to-end: the same store and weights, only the scorer swapped — the hybrid
    /// one retrieves by literal, the dense-only one by meaning.
    #[tokio::test]
    async fn long_term_memory_ranks_hybrid_over_dense_only() {
        let dense = FixedScorer::shared(&[(WEATHER, 0.9), (LITERAL, 0.1)]);
        let query = MemoryQuery::new("ns", "error code E4021").k(5);

        let dense_only = LongTermMemory::with_config(DecayWeights::default(), dense.clone())
            .with_clock(clock_at(0));
        dense_only
            .put("ns", item("weather", WEATHER, 0.5))
            .await
            .unwrap();
        dense_only
            .put("ns", item("literal", LITERAL, 0.5))
            .await
            .unwrap();
        let hits = dense_only.search(&query).await.unwrap();
        assert_eq!(
            hits[0].key, "weather",
            "dense-only ranking follows the embedding"
        );

        let hybrid = LongTermMemory::with_config(
            DecayWeights::default(),
            Arc::new(HybridScorer::new(dense).with_dense_weight(0.3)),
        )
        .with_clock(clock_at(0));
        hybrid
            .put("ns", item("weather", WEATHER, 0.5))
            .await
            .unwrap();
        hybrid
            .put("ns", item("literal", LITERAL, 0.5))
            .await
            .unwrap();
        let hits = hybrid.search(&query).await.unwrap();
        assert_eq!(
            hits[0].key, "literal",
            "hybrid ranking recovers the literal match"
        );
    }

    #[tokio::test]
    async fn empty_namespace_and_query_validation() {
        let mem = TwoTierMemory::new(4);
        assert!(mem.search(&MemoryQuery::new(" ", "x")).await.is_err());
        assert!(mem.put(" ", item("k", "v", 0.5)).await.is_err());
    }

    /// FA-86: `forget` and promotion share the write lock, so a concurrent
    /// consolidation can never re-insert an entry that `forget` removed. Without the
    /// lock, consolidation's take-then-upsert window let a forgotten key reappear in
    /// the long tier after `forget` returned.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_forget_and_consolidate_leave_the_key_absent() {
        for _ in 0..128 {
            let mem = Arc::new(
                TwoTierMemory::new(1)
                    .with_policy(PromotionPolicy::default().with_min_importance(0.0))
                    .with_clock(clock_at(0)),
            );
            mem.put("ns", item("x", "secret fact", 0.5)).await.unwrap();

            let forgetter = {
                let mem = mem.clone();
                tokio::spawn(async move { mem.forget("ns", "x").await })
            };
            let promoter = {
                let mem = mem.clone();
                tokio::spawn(async move { mem.consolidate_namespace("ns").await })
            };
            forgetter.await.unwrap().unwrap();
            promoter.await.unwrap().unwrap();

            assert!(
                mem.get("ns", "x").await.unwrap().is_none(),
                "a concurrent consolidation resurrected a forgotten key"
            );
            assert_eq!(
                mem.len_namespace("ns").await.unwrap(),
                0,
                "a forgotten key must stay absent in every tier"
            );
        }
    }
}
