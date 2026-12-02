# Memory

LangChainRust provides conversation memory management with multiple strategies: buffer, window, summary, summary-buffer, persistent, and context window.

## Memory Types

| Type | Struct | Description | Use Case |
|------|--------|-------------|----------|
| Buffer | `ConversationBufferMemory` | Stores all messages | Short conversations |
| Window | `ConversationBufferWindowMemory` | Keeps last k rounds | Bounded history |
| Summary | `ConversationSummaryMemory` | LLM-compressed summary | Long conversations |
| SummaryBuffer | `ConversationSummaryBufferMemory` | Summary + recent messages | Balanced approach |
| Persistent | `PersistentMemory` trait | Load/save to storage | Cross-session |
| ContextWindow | `ContextWindow` | Token-budget fitting | LLM context limits |
| VectorStore | `VectorStoreRetrieverMemory` | Semantic retrieval | Large history |

## Buffer & Window Memory

```rust
use langchainrust::{ConversationBufferMemory, ConversationBufferWindowMemory};
use std::collections::HashMap;

// Buffer -- stores everything
let mut memory = ConversationBufferMemory::new()
    .with_input_key("input".to_string())
    .with_output_key("output".to_string());

memory.save_context(
    &HashMap::from([("input".into(), "What is Rust?".into())]),
    &HashMap::from([("output".into(), "A systems language.".into())]),
).await?;

let loaded = memory.load_memory_variables(&HashMap::new()).await?;

// Window -- keeps last k rounds
let mut memory = ConversationBufferWindowMemory::new(5); // last 5 rounds
```

## Summary & SummaryBuffer Memory

```rust
use langchainrust::{ConversationSummaryMemory, ConversationSummaryBufferMemory, OpenAIChat};

// Summary -- LLM compresses history
let mut memory = ConversationSummaryMemory::new(llm)
    .with_max_recent_turns(2);

// SummaryBuffer -- hybrid with token limit
let mut memory = ConversationSummaryBufferMemory::new(llm, 4000)
    .with_memory_key("history");
```

## ContextWindow

```rust
use langchainrust::{ContextWindow, Strategy};

// Truncate strategy (default) -- drops oldest, preserves system messages
let cw: ContextWindow<OpenAIChat> = ContextWindow::new(4096)?;
let fitted = cw.fit(messages).await?;

// Summarize strategy -- LLM compresses older messages
let cw = ContextWindow::with_strategy(4096, Strategy::summarize(llm))?;
let fitted = cw.fit(messages).await?;
```

> **Budget semantics (Truncate)**: System 消息恒保留且不占预算;若 System 自身超预算,原样返回(可能超预算)。

## Persistent Memory

```rust
use langchainrust::{PersistentMemory, PersistenceConfig};

let config = PersistenceConfig::new()
    .with_auto_save(true)
    .with_token_limit(4000);

// Implement PersistentMemory for your storage backend
// Methods: load_from_store, save_to_store, delete_session, session_exists
```

## ChatMessageHistory

```rust
use langchainrust::ChatMessageHistory;

let mut history = ChatMessageHistory::new();
history.add_user_message("Hello");
history.add_ai_message("Hi there!");
history.add_system_message("You are helpful.");
let messages = history.messages();
```

## Composable `ContextManager`

Picking one memory type is limiting: you often want a buffer for recent turns,
token-budget compression, and semantic retrieval at the same time.
`ContextManager` composes four independent concerns.

```rust
use langchainrust::memory::context_manager::ContextManagerBuilder;

let memory = ContextManagerBuilder::new()
    // .read(...).write(...).compress(...).retrieve(...) — all optional
    .build();
```

| Concern | Default | Alternatives |
|---|---|---|
| Read | buffer-backed | buffer, semantic |
| Write | buffer-backed | buffer, semantic, windowed |
| Compress | passthrough | `TokenBudgetCompressStrategy`, `ContextWindowCompressStrategy` |
| Retrieve | none | semantic store |

Order is fixed and deterministic: **read → compress → merge-retrieve**. The
manager implements `BaseMemory`, so it is drop-in anywhere a single memory type
was used.

```rust
use langchainrust::memory::context_manager::TokenBudgetCompressStrategy;
use langchainrust::TiktokenCounter;

let memory = ContextManagerBuilder::new()
    .compress(TokenBudgetCompressStrategy::new(
        8_000,
        Box::new(TiktokenCounter::for_model("gpt-4o-mini")?),
    ))
    .build();
```

## Semantic memory (knowledge, not transcript)

`BaseMemory` manages conversation history. Semantic memory manages **durable
facts** addressable by namespace and recallable by meaning.

```rust
use std::sync::Arc;
use langchainrust::memory::{
    MemoryItem, MemoryQuery, MemoryStore, TwoTierMemory,
};

let memory = TwoTierMemory::new(2_000);   // short-term capacity

memory
    .put("user-42", MemoryItem::new("timezone", "Europe/Berlin"))
    .await?;
memory
    .put("user-42", MemoryItem::new("plan", "on the Pro tier").with_importance(0.9))
    .await?;

let hits = memory
    .search(&MemoryQuery::new("user-42", "what plan?").k(3))
    .await?;
for hit in hits {
    println!("{} ({:.2})", hit.item.text, hit.score);
}
```

Two tiers:

- `ShortTermMemory` — bounded, FIFO, in-process working memory.
- `LongTermMemory` — unbounded, ranked by
  `w_similarity·sim + w_recency·2^(−age/half_life) + w_importance·importance`.
- `TwoTierMemory` — writes to short; `consolidate_namespace` promotes entries
  that clear the `PromotionPolicy` (importance or re-access count); recall
  searches both and de-duplicates (short wins).

The default `LexicalScorer` is dependency-free and offline. Supply an
embedding-backed `SemanticScorer` via `with_scorer` for paraphrase recall;
`HybridScorer` blends dense and lexical scores.

## Agent memory extraction

Conversation history is not knowledge. `LlmMemoryExtractor` turns one completed
exchange into zero or more durable `MemoryItem`s, which you then write into
`TwoTierMemory` (or any `MemoryStore`).

```rust
use std::sync::Arc;
use langchainrust::agents::LlmMemoryExtractor;
use langchainrust::memory::{MemoryExtractor, TwoTierMemory};

let extractor = LlmMemoryExtractor::new(Arc::new(llm));
let memory = TwoTierMemory::new(2_000);

let items = extractor
    .extract("user-42", "I moved to Berlin", "Noted — your timezone is Europe/Berlin.")
    .await?;

for item in items {
    memory.put("user-42", item).await?;
}
```

- The extractor returns facts, preferences, and durable task state — not a
  summary of the turn.
- It uses one LLM call per exchange; run it asynchronously after responding if
  latency matters.
- Deduplicate by key (`MemoryItem::new(key, text)` replaces the same key) and
  set `importance` so consolidation/forgetting can rank entries.
- `MemoryExtractor` is the trait to implement if you want deterministic
  extraction in tests or a cheaper model.

## Forgetting (TTL + decay)

```rust
use std::time::Duration;
use langchainrust::memory::{
    FileMemoryStore, ForgetConfig, ForgettingCurve, ForgettingMemory,
};

let files = FileMemoryStore::new("./memory")?;
let memory = ForgettingMemory::new(
    files,
    ForgetConfig::new()
        .with_ttl(Duration::from_secs(86_400))
        .with_min_importance(0.3)
        .with_curve(
            ForgettingCurve::new()
                .with_base_half_life(Duration::from_secs(3_600))
                .with_reinforcement(0.5),
        ),
)?;
```

Retention decays with age; re-access reinforces. Entries below the importance
floor are forgotten first. Use it for agent scratchpads and long-lived user
profiles where unbounded growth is unacceptable.

## File-backed memory

```rust
use langchainrust::memory::FileMemoryStore;

let files = FileMemoryStore::new("./memory")?;
files.create("notes", "hello")?;
files.append("notes", "\nworld")?;
files.str_replace("notes", "world", "there")?;
files.rename("notes", "notes-v2")?;
let entries = files.list()?;
files.delete("notes-v2")?;
```

Operations are synchronous and path-safe (names are validated); `root()` exposes
the directory for backup.

## Vector-store memory

Retrieve relevant past turns instead of replaying the whole transcript:

```rust
use langchainrust::memory::VectorStoreRetrieverMemory;

let memory = VectorStoreRetrieverMemory::new(store, embeddings, 4)
    .with_memory_key("history")
    .with_hybrid_retrieval(
        langchainrust::memory::vectorstore_memory::HybridRetrieval::new(0.3),
    );
```

`HybridRetrieval::new(lexical_weight)` blends BM25-style lexical matching with
dense similarity; `over_fetch` controls how many candidates are pulled before
fusion.

## Persistent memory

`PersistentMemory` is a **trait**, not a struct: any memory can implement it to
load/save/delete per session.

```rust
use langchainrust::memory::PersistentMemory;

pub trait PersistentMemory: BaseMemory {
    async fn load_from_store(&mut self, session_id: &str) -> Result<(), MemoryError>;
    async fn save_to_store(&mut self, session_id: &str) -> Result<(), MemoryError>;
    async fn delete_session(&self, session_id: &str) -> Result<(), MemoryError>;
    async fn session_exists(&self, session_id: &str) -> Result<bool, MemoryError>;
    fn current_session_id(&self) -> Option<String>;
    fn set_session_id(&mut self, session_id: String);
}
```

`PersistenceConfig` controls `auto_save`, `auto_load`, and the summary-buffer
`token_limit`.

MongoDB-backed implementation (`mongodb-persistence` feature):

```rust
# #[cfg(feature = "mongodb-persistence")]
# async fn mongo() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::memory::MongoPersistentMemory;

let memory = MongoPersistentMemory::new(
    "mongodb://localhost:27017",
    "app",
    "conversations",
    llm,
    8_000,             // summary-buffer token limit
).await?;
# Ok(()) }
```

## Memory attached to a runnable

```rust
use std::sync::Arc;
use langchainrust::memory::RunnableWithMessageHistory;

let chain = RunnableWithMessageHistory::new(llm, memory)
    .with_input_key("question")
    .with_output_key("answer");

// Or one memory per session:
use std::sync::Arc;
use tokio::sync::Mutex;
use langchainrust::memory::ConversationBufferMemory;

let chain = RunnableWithMessageHistory::with_session_history(llm, |_session_id| {
    Arc::new(Mutex::new(Box::new(
        ConversationBufferMemory::new().with_return_messages(true),
    ) as Box<dyn langchainrust::memory::BaseMemory>))
})
.with_max_sessions(1_000);
```

## Choosing a memory

| Need | Use |
|---|---|
| Recent turns, simple | `ConversationBufferMemory` |
| Bounded window | `ConversationBufferWindowMemory` |
| Long history, cheap prompt | `ConversationSummaryMemory` / `SummaryBuffer` |
| Token-aware truncation | `ContextWindow` / `ContextManager` |
| User facts recalled by meaning | `TwoTierMemory` / semantic `MemoryStore` |
| Relevant historical turns | `VectorStoreRetrieverMemory` |
| Bounded lifetime | `ForgettingMemory` |
| Multi-session persistence | `PersistentMemory` + `EventSessionManager` |
