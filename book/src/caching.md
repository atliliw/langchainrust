# Caching

LangChainRust has five independent cache layers. They solve different problems
and are **off by default** — enable each one deliberately.

| Layer | Type | Saves | Where |
|---|---|---|---|
| LLM result cache | exact request hash → response | repeated calls | `lc-core::cache::LLMCache` |
| Provider prompt cache | prefix/breakpoints → provider-side cache | input tokens | `PromptCache` in provider config |
| Semantic retrieval cache | query → retrieved documents | embedding + search | `lc-rag::CachedRetriever` |
| Agent response cache | serialized `AgentOutput` | full agent loops | `lc-agents::ResponseCache` |
| Embedding cache | text → vector | embedding calls | `lc-embeddings::CachingEmbeddings` |

## LLM result cache

In-memory LRU with optional TTL. The key is built from the message list and the
model name, so any change in content, role, tools, or model is a miss.

```rust
use std::time::Duration;
use langchainrust::core::cache::LLMCache;

let cache = LLMCache::with_config(
    langchainrust::core::cache::CacheConfig::default()
        .with_ttl(Duration::from_secs(3600))
        .with_max_entries(2_000),
);

let key = LLMCache::build_key(&messages, "gpt-4o-mini")?;
if let Some(hit) = cache.get(&key).await {
    return Ok(hit.result);
}
let result = llm.chat(messages, None).await?;
cache.put(key, result.clone()).await;
```

`CacheConfig` defaults: `max_entries = 1000`, `ttl = 1 hour`, `enabled = true`.
`disabled()` keeps the API but every lookup misses. TTL never slides on hits, so
a hot entry still expires; LRU order is refreshed on each hit.

## Provider prompt cache

`PromptCache` is a provider-agnostic request describing *what* to cache. Every
provider maps it to its own mechanism; unsupported knobs are ignored.

```rust
use langchainrust::core::PromptCache;

let cache = PromptCache::new()
    .with_key("tenant-42")
    .with_ttl("5m")
    .with_last_message_breakpoint(true);
```

| Knob | Anthropic | OpenAI |
|---|---|---|
| `with_ttl` | `5m` / `1h` ephemeral window | ignored |
| `with_key` | ignored | `prompt_cache_key` bucket |
| `with_last_message_breakpoint` | marks the conversation tail | ignored |

```rust
// OpenAI / OpenAI-compatible
let config = OpenAIConfig::from_env_result()?.with_prompt_cache(cache);

// Anthropic
let config = AnthropicConfig::from_env_result()?
    .with_prompt_caching(true)
    .with_prompt_cache_ttl("1h");
```

## Semantic retrieval cache

Caches *retrieval results*, keyed by query. A byte-identical query is a lexical
hit (always preferred); a paraphrased query is a semantic hit when its embedding
is within `threshold` cosine similarity of a cached query.

```rust
use std::sync::Arc;
use langchainrust::retrieval::{CachedRetriever, SemanticCacheConfig};

let cached = CachedRetriever::new(
    Arc::new(inner_retriever),
    Arc::new(embeddings),
    SemanticCacheConfig {
        threshold: 0.95,
        max_entries: 512,
        ttl: Some(std::time::Duration::from_secs(900)),
    },
);
```

Properties that matter:

- `k` is part of the key: the same query with a different `k` recomputes rather
  than slicing a padded result.
- Hits are reported as `CacheHitKind::Lexical` / `Semantic` for metrics.
- FIFO eviction plus optional TTL bound the footprint; call `invalidate()` when
  the corpus changes.

## Agent response cache

`ResponseCache` stores the serialized `AgentOutput` of a whole agent run — the
biggest saving, and the biggest correctness risk.

```rust
use std::sync::Arc;
use langchainrust::agents::{MemoryCache, ResponseCache};

let cache: Arc<dyn ResponseCache> = Arc::new(MemoryCache::with_capacity(256));
```

Implement `ResponseCache` for Redis/disk if the cache must be shared across
processes; only `get` / `put` / `clear` are required.

> Never cache agent runs with side effects (writes, emails, payments, shell
> commands) unless the cache key includes every input that affects the side
> effect. Prefer caching only read-only research/QA agents.

## Embedding cache

```rust
use langchainrust::embeddings::CachingEmbeddings;

let cached = CachingEmbeddings::new(inner_embeddings, 10_000);
```

Capacity is entry count; the oldest entries are evicted FIFO.

## Choosing a layer

| Goal | Use |
|---|---|
| Same prompt asked repeatedly in one process | `LLMCache` |
| Long system prompt replayed every turn | provider `PromptCache` |
| Users ask paraphrases of the same question | semantic retrieval cache |
| Expensive multi-step agent re-run | agent `ResponseCache` (read-only only) |
| Re-ingesting the same corpus | `CachingEmbeddings` |

## Pitfalls

- **Cache keys must include the model.** Identical prompts to different models
  return different answers.
- **Retrieved context is part of the answer.** If RAG context changes and you
  cache the final answer, you serve stale facts; cache at the retrieval layer
  instead, where invalidation is observable.
- **Prompt caching is not free** for all providers: Anthropic charges a write
  premium, so caching a prefix used once is a loss.
- **Semantic hits are approximate.** Keep `threshold` high (0.95+) for factual
  corpora; lower values are only safe for recommendation-style retrieval.
