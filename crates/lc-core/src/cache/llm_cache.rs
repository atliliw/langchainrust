// src/core/cache/llm_cache.rs
//! LLM call cache implementation.
//!
//! In-memory LRU cache that memoizes repeated LLM call results.
//! Supports optional TTL expiry and a maximum-entry limit.

use crate::language_models::LLMResult;
use lc_schema::Message;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

/// Error type for the LLM cache.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CacheError {
    /// Failed to serialize the cache key.
    #[error("cache key serialization failed: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// Cached LLM result, with separate absolute-write and LRU timestamps.
///
/// F-14: `cached_at` (the absolute write time) drives TTL and is *not* refreshed
/// on hits, so a frequently-accessed entry still expires after the configured
/// TTL and never serves stale answers indefinitely. `last_accessed` tracks LRU
/// order and *is* refreshed on every hit, so eviction still prefers the
/// least-recently-used entry.
#[derive(Debug, Clone)]
pub struct CachedLLMResult {
    /// The LLM result
    pub result: LLMResult,
    /// Absolute time the entry was stored (TTL baseline, never sliding on hits).
    pub cached_at: Instant,
    /// Most-recent access time (LRU order, refreshed on every hit).
    pub last_accessed: Instant,
}

/// Cache configuration
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Maximum cache entries (0 = unlimited)
    pub max_entries: usize,
    /// TTL expiry (None = never expires)
    pub ttl: Option<Duration>,
    /// Whether the cache is enabled
    pub enabled: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 1000,
            ttl: Some(Duration::from_secs(3600)), // expires after 1 hour by default
            enabled: true,
        }
    }
}

impl CacheConfig {
    /// Creates a cache config with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Disables TTL (never expires)
    pub fn no_ttl(mut self) -> Self {
        self.ttl = None;
        self
    }

    /// Sets the TTL
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    /// Sets the maximum entry count
    pub fn with_max_entries(mut self, max: usize) -> Self {
        self.max_entries = max;
        self
    }

    /// Disables the cache
    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }
}

/// LLM call cache
///
/// Caches LLM call inputs/outputs, avoiding duplicate API calls for identical requests.
///
/// # Example
/// ```ignore
/// use langchainrust::core::cache::LLMCache;
///
/// let cache = LLMCache::new();
/// cache.put("key", llm_result).await;
///
/// if let Some(cached) = cache.get("key").await {
///     println!("缓存命中: {}", cached.result.content);
/// }
/// ```
pub struct LLMCache {
    config: CacheConfig,
    store: RwLock<HashMap<String, CachedLLMResult>>,
    /// Total cache hits (v0.27.0 T2: hit metrics, so callers can observe how
    /// effective the memoization is without instrumenting the call site).
    hits: AtomicU64,
    /// Total cache misses.
    misses: AtomicU64,
}

impl LLMCache {
    /// Creates a cache with default configuration.
    pub fn new() -> Self {
        Self::with_config(CacheConfig::default())
    }

    /// Creates a cache with the given configuration.
    pub fn with_config(config: CacheConfig) -> Self {
        Self {
            config,
            store: RwLock::new(HashMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Builds a cache key from a message list.
    ///
    /// Serializes the message list to a JSON string as the key.
    /// Includes the model name so calls to different models do not affect each other.
    /// On serialization failure, returns an error instead of falling back to an empty string (M34).
    pub fn build_key(messages: &[Message], model: &str) -> Result<String, CacheError> {
        let serialized = serde_json::to_string(messages).map_err(CacheError::Serialization)?;
        Ok(format!("{}:{}", model, serialized))
    }

    /// Fetches a cached result.
    ///
    /// An expired entry is removed immediately (H36). A hit refreshes `cached_at`,
    /// keeping the cache in true LRU semantics (Q7: a hit makes the entry the most-recently used).
    /// Each call updates the `hits`/`misses` counters (v0.27.0 T2).
    pub async fn get(&self, key: &str) -> Option<CachedLLMResult> {
        if !self.config.enabled {
            return None;
        }

        let store = self.store.read().await;
        let Some(entry) = store.get(key) else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        // check TTL: an entry present but expired is a miss (it yielded no result)
        if let Some(ttl) = self.config.ttl {
            if entry.cached_at.elapsed() > ttl {
                // H36: expired entries must be removed; drop the read lock first, then take the write lock
                drop(store);
                let mut store = self.store.write().await;
                // Double-check after acquiring write lock
                if let Some(entry) = store.get(key) {
                    if entry.cached_at.elapsed() > ttl {
                        store.remove(key);
                    }
                }
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }

        let result = entry.clone();
        self.hits.fetch_add(1, Ordering::Relaxed);

        // F-14: refresh the *LRU* timestamp on a hit (touch `last_accessed`, not
        // `cached_at`). Keeping the TTL baseline untouched means a key that is hit
        // every few seconds still dies when its absolute write time exceeds the TTL,
        // instead of sliding forever. Drop the read lock, then take the write lock to update.
        drop(store);
        let mut store = self.store.write().await;
        if let Some(entry) = store.get_mut(key) {
            entry.last_accessed = Instant::now();
        }

        Some(result)
    }

    /// Stores a cached result
    pub async fn put(&self, key: impl Into<String>, result: LLMResult) {
        if !self.config.enabled {
            return;
        }

        let mut store = self.store.write().await;
        let key = key.into();

        // Updating an existing key must not evict a different entry: the cache
        // size does not grow in that case.
        let is_update = store.contains_key(&key);
        if !is_update && self.config.max_entries > 0 && store.len() >= self.config.max_entries {
            // F-14: evict the least-recently-*accessed* entry (LRU), not the
            // oldest-written one. `cached_at` now never slides so it no longer
            // doubles as the LRU key.
            if let Some(oldest_key) = store
                .iter()
                .min_by_key(|(_, v)| v.last_accessed)
                .map(|(k, _)| k.clone())
            {
                store.remove(&oldest_key);
            }
        }

        store.insert(
            key,
            CachedLLMResult {
                result,
                cached_at: Instant::now(),
                last_accessed: Instant::now(),
            },
        );
    }

    /// Clears the cache
    pub async fn clear(&self) {
        let mut store = self.store.write().await;
        store.clear();
    }

    /// Returns the cache size
    pub async fn len(&self) -> usize {
        let store = self.store.read().await;
        store.len()
    }

    /// Whether the cache is empty
    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    /// Removes expired entries
    pub async fn evict_expired(&self) -> usize {
        if let Some(ttl) = self.config.ttl {
            let mut store = self.store.write().await;
            let before = store.len();
            store.retain(|_, v| v.cached_at.elapsed() <= ttl);
            before - store.len()
        } else {
            0
        }
    }

    /// Returns the number of cache hits (v0.27.0 T2).
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Returns the number of cache misses (v0.27.0 T2).
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Returns the cache hit rate in `[0, 1]`, or `None` before any lookup.
    pub fn hit_rate(&self) -> Option<f64> {
        let hits = self.hits();
        let misses = self.misses();
        let total = hits + misses;
        if total == 0 {
            None
        } else {
            Some(hits as f64 / total as f64)
        }
    }

    /// Resets the hit/miss counters to zero.
    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }
}

impl Default for LLMCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::language_models::TokenUsage;

    fn make_result(content: &str) -> LLMResult {
        LLMResult {
            content: content.to_string(),
            model: "test-model".to_string(),
            token_usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                ..TokenUsage::default()
            }),
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        }
    }

    #[tokio::test]
    async fn test_cache_put_and_get() {
        let cache = LLMCache::new();
        let key = "test-key";
        let result = make_result("Hello, world!");

        cache.put(key.to_string(), result.clone()).await;
        let cached = cache.get(key).await;

        assert!(cached.is_some());
        assert_eq!(cached.unwrap().result.content, "Hello, world!");
    }

    #[tokio::test]
    async fn test_cache_miss() {
        let cache = LLMCache::new();
        let cached = cache.get("non-existent").await;
        assert!(cached.is_none());
    }

    #[tokio::test]
    async fn test_cache_clear() {
        let cache = LLMCache::new();
        cache.put("k1".to_string(), make_result("r1")).await;
        cache.put("k2".to_string(), make_result("r2")).await;
        assert_eq!(cache.len().await, 2);

        cache.clear().await;
        assert_eq!(cache.len().await, 0);
    }

    #[tokio::test]
    async fn test_cache_disabled() {
        let config = CacheConfig::new().disabled();
        let cache = LLMCache::with_config(config);

        cache.put("key".to_string(), make_result("test")).await;
        let cached = cache.get("key").await;
        assert!(cached.is_none());
    }

    #[tokio::test]
    async fn test_cache_ttl_expiry() {
        let config = CacheConfig::new().with_ttl(Duration::from_millis(10));
        let cache = LLMCache::with_config(config);

        cache.put("key".to_string(), make_result("test")).await;
        assert!(cache.get("key").await.is_some());

        // wait for expiry
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(cache.get("key").await.is_none());
    }

    #[tokio::test]
    async fn test_cache_max_entries() {
        let config = CacheConfig::new().with_max_entries(3).no_ttl();
        let cache = LLMCache::with_config(config);

        cache.put("a".to_string(), make_result("1")).await;
        cache.put("b".to_string(), make_result("2")).await;
        cache.put("c".to_string(), make_result("3")).await;
        assert_eq!(cache.len().await, 3);

        // past the cap: evict the oldest entry
        cache.put("d".to_string(), make_result("4")).await;
        assert_eq!(cache.len().await, 3);
        // "a" should have been evicted
        assert!(cache.get("a").await.is_none());
    }

    #[tokio::test]
    async fn test_cache_get_refreshes_lru_order() {
        // max_entries = 2: hit on "a" must make "a" the most-recent entry, so
        // inserting "c" evicts "b" (the old LRU) instead of "a".
        let config = CacheConfig::new().with_max_entries(2).no_ttl();
        let cache = LLMCache::with_config(config);

        cache.put("a".to_string(), make_result("1")).await;
        cache.put("b".to_string(), make_result("2")).await;

        // Hit "a" → refreshes its cached_at.
        assert!(cache.get("a").await.is_some());

        // Push past the cap: the LRU evicts "b", keeping "a".
        cache.put("c".to_string(), make_result("3")).await;
        assert!(cache.get("a").await.is_some());
        assert!(cache.get("b").await.is_none());
        assert!(cache.get("c").await.is_some());
    }

    /// F-14: hits refresh the *LRU* timestamp (`last_accessed`) only — the TTL
    /// baseline (`cached_at`, the write time) never slides. A key hit inside the TTL
    /// window must still expire once its absolute write time exceeds the TTL,
    /// instead of being kept alive forever by frequent access.
    #[tokio::test]
    async fn test_frequent_hits_do_not_slide_ttl() {
        let config = CacheConfig::new().with_ttl(Duration::from_millis(30));
        let cache = LLMCache::with_config(config);

        cache.put("key".to_string(), make_result("v")).await;
        let write = cache
            .store
            .read()
            .await
            .get("key")
            .cloned()
            .expect("entry just stored");

        // Hit the key (still inside the TTL window).
        assert!(cache.get("key").await.is_some(), "within the TTL window");

        // After the hit: the LRU timestamp moved, the write-time TTL baseline did not.
        let after = cache
            .store
            .read()
            .await
            .get("key")
            .cloned()
            .expect("entry still present");
        assert_eq!(
            after.cached_at, write.cached_at,
            "hits must not refresh the TTL baseline"
        );
        assert!(
            after.last_accessed > write.cached_at,
            "hits must refresh the LRU timestamp"
        );

        // Let absolute write-time exceed the TTL by a comfortable margin (60ms over
        // 30ms; robust even under heavy load). Despite the recent hit, the entry
        // must expire because the write-time TTL never slid.
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            cache.get("key").await.is_none(),
            "absolute TTL must still expire despite a recent hit"
        );
    }

    #[tokio::test]
    async fn test_cache_no_ttl() {
        let config = CacheConfig::new().no_ttl();
        let cache = LLMCache::with_config(config);

        cache.put("key".to_string(), make_result("persist")).await;

        // should not expire even after a long wait
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(cache.get("key").await.is_some());
    }

    #[tokio::test]
    async fn test_cache_evict_expired() {
        // 0 TTL forces immediate expiry
        let config = CacheConfig::new().with_ttl(Duration::from_millis(0));
        let cache = LLMCache::with_config(config);

        cache.put("key".to_string(), make_result("test")).await;
        tokio::time::sleep(Duration::from_millis(1)).await;

        let evicted = cache.evict_expired().await;
        assert_eq!(evicted, 1);
        assert!(cache.is_empty().await);
    }

    #[tokio::test]
    async fn test_cache_build_key() {
        let messages = vec![Message::human("Hello"), Message::ai("Hi!")];
        let key = LLMCache::build_key(&messages, "gpt-4").unwrap();
        assert!(key.contains("gpt-4"));
        assert!(key.contains("Hello"));
    }

    #[tokio::test]
    async fn test_cache_is_empty() {
        let cache = LLMCache::new();
        assert!(cache.is_empty().await);

        cache.put("key".to_string(), make_result("test")).await;
        assert!(!cache.is_empty().await);
    }

    #[tokio::test]
    async fn test_cache_hit_miss_metrics() {
        let cache = LLMCache::new();
        assert_eq!(cache.hit_rate(), None);

        // miss
        assert!(cache.get("absent").await.is_none());
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 1);

        // put + hit
        cache.put("k".to_string(), make_result("v")).await;
        assert!(cache.get("k").await.is_some());
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hit_rate(), Some(0.5));

        // another hit → 2/3
        assert!(cache.get("k").await.is_some());
        assert_eq!(cache.hits(), 2);
        assert_eq!(cache.misses(), 1);
        assert!((cache.hit_rate().unwrap() - 2.0 / 3.0).abs() < 1e-9);

        // reset
        cache.reset_stats();
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.hit_rate(), None);
    }
}

#[cfg(test)]
mod update_capacity_tests {
    use super::*;
    use crate::language_models::TokenUsage;

    fn make_result(content: &str) -> LLMResult {
        LLMResult {
            content: content.to_string(),
            model: "test-model".to_string(),
            token_usage: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                ..TokenUsage::default()
            }),
            tool_calls: None,
            thinking_content: None,
            finish_reason: None,
        }
    }

    #[tokio::test]
    async fn updating_an_existing_key_does_not_evict_another() {
        let config = CacheConfig::new().with_max_entries(2).no_ttl();
        let cache = LLMCache::with_config(config);

        cache.put("a".to_string(), make_result("1")).await;
        cache.put("b".to_string(), make_result("2")).await;
        // Updating `b` keeps the size at two; `a` must survive.
        cache.put("b".to_string(), make_result("updated")).await;

        assert!(cache.get("a").await.is_some());
        assert_eq!(cache.get("b").await.unwrap().result.content, "updated");
    }
}
