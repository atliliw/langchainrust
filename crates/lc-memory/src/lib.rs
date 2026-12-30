#![warn(missing_docs)]
// lc-memory/src/lib.rs
//! Memory system for conversation history management.
//!
//! Provides conversation memory management functionality.
//!
//! # Core Concepts
//!
//! - **BaseMemory**: Base trait for memory.
//! - **ConversationBufferMemory**: Simple conversation buffer.
//! - **ConversationBufferWindowMemory**: Conversation buffer with window.
//! - **ConversationSummaryMemory**: LLM-based summary compression.
//! - **ConversationSummaryBufferMemory**: Hybrid compression (summary + recent messages).
//! - **PersistentMemory**: Trait for persistent memory storage.
//! - **ContextWindow**: Fits messages within a token budget.
//!
//! # Feature Flags
//!
//! - `mongodb-persistence` — Enables `MongoPersistentMemory` (MongoDB-backed persistent memory).
//! - `vectorstore-memory` — Enables `VectorStoreRetrieverMemory` (vector-store-backed memory).

pub mod base;
pub mod buffer;
pub mod context_manager;
pub mod context_window;
pub mod decay;
/// 0.36.0: explicit, versioned experience records (separate from conversation memory).
pub mod experience;
pub mod experience_index;
pub mod file_memory;
/// 0.37.0: layered memory, citations and offline consolidation.
pub mod layered;
/// Persistent, scope-bound offline memory consolidation.
pub mod layered_file;
pub mod persistent;
pub mod semantic;
pub mod summary;
pub mod summary_buffer;
pub mod window;
pub mod with_history;

#[cfg(feature = "vectorstore-memory")]
pub mod vectorstore_memory;

#[cfg(feature = "mongodb-persistence")]
pub mod mongo_memory;

#[cfg(test)]
mod test_support;

pub use base::{
    memory_variables_to_messages, BaseChatMemory, BaseMemory, ChatMessageHistory, MemoryError,
};
pub use buffer::ConversationBufferMemory;
pub use context_manager::{ContextManager, ContextManagerBuilder, ReadStrategy, WriteStrategy};
pub use context_window::{ContextWindow, Strategy};
pub use decay::{ForgetConfig, ForgettingCurve, ForgettingMemory};
pub use experience::{
    export_experience_jsonl, import_experience_jsonl, EvidenceRef, ExperienceDraft,
    ExperienceError, ExperienceImportSummary, ExperienceRecord, ExperienceScope, ExperienceState,
    ExperienceStore, ExperienceUsage, ExperienceUsageState, FileExperienceStore,
    MemoryExperienceStore, ShareRevocationKey, SourceRef, EXPERIENCE_SCHEMA_VERSION,
};
#[cfg(feature = "vectorstore-memory")]
pub use experience_index::EmbeddingExperienceIndex;
pub use experience_index::{ExperienceIndex, LexicalExperienceIndex};
pub use file_memory::{FileMemoryError, FileMemoryStore, MemoryEntry};
pub use layered::{
    AuditKind, AuditRecord, ConsolidationSummary, EntryState, InjectedEntry, InjectionResult,
    KnowledgeEntry, LayeredMemory, LayeredMemoryError, MemoryCitation, MemoryNote, MemoryScope,
    RunRecord,
};
pub use persistent::{MemoryData, PersistenceConfig, PersistentMemory};
pub use semantic::{
    DecayWeights, HybridScorer, LexicalScorer, LongTermMemory, MemoryExtractor, MemoryHit,
    MemoryItem, MemoryQuery, MemoryStore, MemoryTier, PromotionPolicy, SemanticScorer,
    ShortTermMemory, StoredMemory, TwoTierMemory,
};
pub use summary::ConversationSummaryMemory;
pub use summary_buffer::ConversationSummaryBufferMemory;
pub use window::ConversationBufferWindowMemory;
pub use with_history::{RunnableWithMessageHistory, SharedMemory};

#[cfg(feature = "vectorstore-memory")]
pub use vectorstore_memory::VectorStoreRetrieverMemory;

#[cfg(feature = "mongodb-persistence")]
pub use mongo_memory::MongoPersistentMemory;
