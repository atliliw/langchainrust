//! Event-sourced session manager (0.22.0 S4.5) — the events-API counterpart
//! of the deprecated mutable-history [`crate::SessionManager`].
//!
//! Same conversation semantics (chat = append user message → LLM → append
//! reply → persist), but persistence is an append-only [`EventStore`]:
//! history is a projection, compaction appends a `Snapshot`, and forks copy
//! prefixes. Crash-safe by construction: every append is idempotent, so a
//! crash between "persist" and "ack" is recovered by replaying the batch.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use lc_core::BaseChatModel;
use lc_memory::BaseMemory;
use lc_schema::{Message, MessageType};
use tokio::sync::Mutex;

use super::checkpoint::SessionCheckpoint;
use super::model::{EventPayload, SessionEvent, Turn};
use super::replay::{
    age_bounded_turns, merge_projections, project, replay_active_session, ProjectedSession,
};
use super::store::{EventStore, PendingMemoryTurn};
use crate::store::SessionError;

const MAIN_BRANCH: &str = "main";

/// Configuration for automatic compaction: when the projected turn count
/// exceeds `max_turns`, a deterministic `Snapshot` event is appended that
/// represents all but the most recent `max_turns` turns. Mirrors the
/// lc-agents `CompactionStrategy` discipline (turn granularity, no LLM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoCompaction {
    /// Keep at most this many recent turns verbatim (floor: ≥ 1).
    pub max_turns: usize,
    /// Optional age bound (T2): turns older than this are eligible for
    /// compaction even when `max_turns` is not exceeded.
    ///
    /// A turn-count threshold alone never reclaims an *idle* session — three
    /// turns from two years ago sit below every count-based limit, so their
    /// events stay in the log forever. `max_age` is what lets
    /// [`EventSessionManager::gc`] reclaim them. `None` = count-only (the
    /// historical behavior).
    pub max_age: Option<Duration>,
}

impl AutoCompaction {
    /// Validates the turn floor.
    pub fn new(max_turns: usize) -> Result<Self, SessionError> {
        if max_turns == 0 {
            return Err(SessionError::StoreError(
                "AutoCompaction::max_turns must be >= 1".into(),
            ));
        }
        Ok(Self {
            max_turns,
            max_age: None,
        })
    }

    /// Adds an age bound (see [`AutoCompaction::max_age`]).
    pub fn with_max_age(mut self, max_age: Duration) -> Self {
        self.max_age = Some(max_age);
        self
    }
}

/// Factory that produces a fresh per-session event memory instance.
pub(crate) type MemoryFactory = Arc<dyn Fn() -> Arc<Mutex<dyn BaseMemory>> + Send + Sync + 'static>;
/// Lazily-created per-session event memory instances, keyed by
/// `(session id, branch)`. FA-140: the branch is part of the key so a fork's
/// memory is a distinct instance from its parent's — a turn saved on one
/// branch can never enter the other branch's model context.
pub(crate) type SessionMemories = Arc<Mutex<HashMap<(String, String), Arc<Mutex<dyn BaseMemory>>>>>;

/// Event-sourced session manager.
pub struct EventSessionManager {
    store: Arc<dyn EventStore>,
    branch: String,

    /// Optional memory component (same wiring discipline as the deprecated
    /// manager): with memory, the LLM context = memory history + current
    /// user message; without it, the projected session history is used.
    memory: Option<Arc<Mutex<dyn BaseMemory>>>,
    memory_input_key: String,
    memory_output_key: String,

    /// 0.22.0 H-M1: per-session memory **factory**. When set, each session
    /// gets a fresh memory instance on first use, so one session's history
    /// can never leak into another's context. Without it the legacy shared
    /// `memory` instance is used (manager-level singleton → cross-session
    /// contamination; prefer the factory once memory spans multiple sessions).
    memory_factory: Option<MemoryFactory>,
    /// Lazily-created per-session memory instances, keyed by session id.
    session_memories: SessionMemories,

    /// Turn-based context window: with `Some(n)`, a `chat()` without memory
    /// feeds only the most recent `n` turns' messages; `None` = full history.
    max_context_turns: Option<usize>,

    /// Automatic compaction policy (`None` = never compact).
    auto_compaction: Option<AutoCompaction>,

    /// Optional durable checkpoint (`None` = recovery always replays the whole
    /// log, which is always correct but never skips work).
    checkpoint: Option<Arc<dyn SessionCheckpoint>>,
    // FA-06 / F-10: the "memory saved, log append pending" marker previously
    // lived here. It now lives on the `EventStore` surface so two managers over
    // the same store share retry dedupe (and the file store persists it across
    // a process restart). Residual limitation: a crash after the event batch is
    // committed but before the marker is cleared can still make an explicit
    // retry append the turn a second time — the marker prevents a duplicate
    // *memory* save, not a duplicate log event.
}

/// Default auto-compaction threshold for [`EventSessionManager`] (0.25.0
/// E1/H-s1). Kept bounded so an unintentionally long session cannot grow the
/// event log without limit; subscribers can raise/lower it or disable it via
/// `with_auto_compaction`.
const DEFAULT_AUTO_COMPACTION_TURNS: usize = 1024;

impl EventSessionManager {
    /// Creates a manager over the given event store (branch `"main"`).
    pub fn new(store: Arc<dyn EventStore>) -> Self {
        Self {
            store,
            branch: MAIN_BRANCH.to_string(),
            memory: None,
            memory_factory: None,
            session_memories: Arc::new(Mutex::new(HashMap::new())),
            memory_input_key: "input".to_string(),
            memory_output_key: "output".to_string(),
            max_context_turns: None,
            // E1/H-s1: a non-`None` default so an unconfigured manager still
            // bounds its event log (crash-safe-by-default). Compaction is a
            // deterministic snapshot — no LLM — so it is safe as a default.
            auto_compaction: Some(AutoCompaction {
                max_turns: DEFAULT_AUTO_COMPACTION_TURNS,
                max_age: None,
            }),
            checkpoint: None,
        }
    }

    /// Name of the configured event branch.
    pub fn branch_name(&self) -> &str {
        &self.branch
    }

    /// Operates on a non-main branch (a fork target).
    pub fn with_branch(mut self, branch: impl Into<String>) -> Self {
        self.branch = branch.into();
        self
    }

    /// Attaches a memory component (see the deprecated manager's P2-1).
    ///
    /// Legacy shared-instance wiring: the *same* memory backs every session,
    /// so sessions share context. Prefer [`Self::with_memory_factory`] when
    /// memory must be isolated per session (H-M1).
    pub fn with_memory(mut self, memory: Arc<Mutex<dyn BaseMemory>>) -> Self {
        self.memory = Some(memory);
        self
    }

    /// 0.22.0 H-M1: attaches a per-session memory **factory**. Each session
    /// receives a fresh memory instance on first use, so its history stays
    /// isolated across sessions (no cross-session contamination). Falls back
    /// to the shared `with_memory` instance when the factory is absent.
    pub fn with_memory_factory<F>(mut self, factory: F) -> Self
    where
        F: Fn() -> Arc<Mutex<dyn BaseMemory>> + Send + Sync + 'static,
    {
        self.memory_factory = Some(Arc::new(factory));
        self
    }

    /// Aligns custom memory input/output keys (defaults `"input"`/`"output"`).
    pub fn with_memory_keys(
        mut self,
        input_key: impl Into<String>,
        output_key: impl Into<String>,
    ) -> Self {
        self.memory_input_key = input_key.into();
        self.memory_output_key = output_key.into();
        self
    }

    /// Turn-based context window for memory-less chats.
    pub fn with_max_context_turns(mut self, n: usize) -> Self {
        self.max_context_turns = Some(n);
        self
    }

    /// Enables automatic compaction after each turn.
    pub fn with_auto_compaction(mut self, policy: AutoCompaction) -> Self {
        self.auto_compaction = Some(policy);
        self
    }

    /// Attaches a durable checkpoint store (T2), enabling
    /// [`Self::save_checkpoint`] and the fast path of [`Self::recover_session`].
    ///
    /// Without one, recovery replays the whole log — always correct, just never
    /// cheap. [`super::checkpoint::FileCheckpoint`] is the built-in durable
    /// implementation; a Mongo/Redis-backed [`SessionCheckpoint`] plugs in the
    /// same way.
    pub fn with_checkpoint(mut self, checkpoint: Arc<dyn SessionCheckpoint>) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    /// The attached checkpoint store, if any.
    pub fn checkpoint(&self) -> Option<&Arc<dyn SessionCheckpoint>> {
        self.checkpoint.as_ref()
    }

    /// 0.28.1 F-09: gets the striped lock that serializes the session's
    /// `chat()`/`record_tool_use()` sequence. Delegated to the
    /// [`EventStore::session_lock`], whose table lives in the store and is
    /// therefore shared by *every* manager over the same store — including two
    /// independently-constructed managers (one per request/restart). Forked
    /// managers also share automatically, since they wrap the same store. A
    /// shared lock is what keeps concurrent turns from computing the same
    /// `next_id`, which the idempotent append would silently drop (data loss).
    async fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        self.store.session_lock(session_id, &self.branch)
    }

    async fn next_id(&self, session_id: &str) -> Result<u64, SessionError> {
        Ok(self.store.latest_id(session_id, &self.branch).await? + 1)
    }

    /// 0.22.0 H-M1: resolves the memory for a session. With a factory attached,
    /// each `(session, branch)` gets (and reuses) its own fresh instance;
    /// otherwise the legacy shared instance is returned.
    ///
    /// FA-140: scoping the factory instance by branch as well as session keeps a
    /// fork's memory separate from its parent's, so trunk and fork turns never
    /// leak into each other's model context.
    async fn session_memory(&self, session_id: &str) -> Option<Arc<Mutex<dyn BaseMemory>>> {
        if let Some(factory) = &self.memory_factory {
            let key = (session_id.to_string(), self.branch.clone());
            let mut map = self.session_memories.lock().await;
            Some(map.entry(key).or_insert_with(|| factory()).clone())
        } else {
            self.memory.clone()
        }
    }

    async fn turn_count(&self, session_id: &str) -> Result<(u64, u64), SessionError> {
        // Returns (next_id, next turn index). The index must stay monotonic
        // after compaction prunes old turns — counting surviving UserMessage
        // events reused indices, making `read_turns_range` and checkpoint
        // merges address the wrong turn. Tool events deliberately share the
        // index of the *next* chat turn (grouping tool activity with it), so
        // only non-tool events raise the index; the compaction Snapshot floors
        // it at the last index already used. Session-creation `Metadata` is
        // bookkeeping, not a turn: counting it made the first real round start
        // at 1, contradicting the documented 0-based turn contract.
        let events = self.store.read(session_id, &self.branch, None).await?;
        let next_id = events.last().map(|e| e.id + 1).unwrap_or(1);
        let next_turn = events
            .iter()
            .filter(|event| {
                !matches!(
                    event.payload,
                    EventPayload::Metadata { .. }
                        | EventPayload::ToolCall { .. }
                        | EventPayload::ToolResult { .. }
                        | EventPayload::ToolEdit { .. }
                        | EventPayload::ToolUndo { .. }
                )
            })
            .map(|event| event.turn_index)
            .max()
            .map(|latest| latest.saturating_add(1))
            .unwrap_or(0);
        Ok((next_id, next_turn))
    }

    async fn append(
        &self,
        session_id: &str,
        turn_index: u64,
        payload: EventPayload,
    ) -> Result<u64, SessionError> {
        let id = self.next_id(session_id).await?;
        self.store
            .append(&SessionEvent::now(
                id,
                session_id,
                turn_index,
                self.branch.clone(),
                payload,
            ))
            .await?;
        Ok(id)
    }

    /// Creates a session (events namespace): appends an empty-marker `Metadata`
    /// event so the session exists in the log, returns its id.
    pub async fn create_session(&self) -> Result<String, SessionError> {
        let id = uuid::Uuid::now_v7().to_string();
        self.append(
            &id,
            0,
            EventPayload::Metadata {
                key: "created".into(),
                value: serde_json::json!({}),
            },
        )
        .await?;
        Ok(id)
    }

    /// E1/H-s1: deletes a session's history and reaps its lazy bookkeeping.
    ///
    /// Removes every stored event for the session (all branches) and drops the
    /// per-session memory + striped lock entries so the manager does not
    /// accumulate them for a session that no longer exists. This closes the
    /// lifecycle loop that `create_session` opens — deleted sessions don't
    /// leave a stale log or orphaned per-session state behind.
    pub async fn delete_session(&self, session_id: &str) -> Result<(), SessionError> {
        // Serialize with `chat()`/`record_tool_use()`: a turn paused in the LLM
        // call holds the same per-session lock, so it cannot append its events
        // after the deletion and resurrect the session.
        let _guard = self.store.lock_session_operation(session_id).await?;
        let history_exists = !self
            .store
            .read(session_id, &self.branch, None)
            .await?
            .is_empty();
        // T2: drop the durable snapshot too. The event log is gone, so a
        // surviving checkpoint would resurrect the deleted session's history
        // the next time `recover_session` ran.
        if let Some(cp) = &self.checkpoint {
            cp.remove_session(session_id).await?;
        }
        self.store.clear_session(session_id).await?;
        // Reap lazily-created per-session state (best-effort; the entries may
        // never have been created if the session was only created, not chatted).
        // FA-140: entries are keyed by `(session, branch)`, so drop every branch.
        self.session_memories
            .lock()
            .await
            .retain(|(session, _), _| session.as_str() != session_id);
        // FA-06: the pending-memory marker lives on the store, so clear it there
        // (shared by every manager over this store).
        self.store.clear_pending_memory_turn(session_id).await?;
        if history_exists {
            Ok(())
        } else {
            // Nothing was stored for this session — treat as not-found so a
            // caller can distinguish "deleted an existing session" from "no such session".
            Err(SessionError::NotFound(session_id.to_string()))
        }
    }

    /// Reaps a session's lazily-created per-session cache (memory instance + striped lock)
    /// without touching its stored history.
    ///
    /// With an attached [`Self::with_memory_factory`], each session's memory instance is created
    /// on first use and is otherwise held in the manager forever — `delete_session` is the only
    /// entry point that drops it, yet a long-lived manager accumulates one entry per ever-visited
    /// session even after they become idle. `release_session_cache` gives an idle-reaper a valve:
    /// it frees those resident entries while keeping the session and its stored events alive. The
    /// next `chat()` on the session lazily recreates a fresh memory instance (resetting any
    /// in-memory context, per the ordinary per-session-memory semantics). Idempotent — no-op for
    /// sessions that never accumulated cache entries.
    pub async fn release_session_cache(&self, session_id: &str) {
        let Ok(_guard) = self.store.lock_session_operation(session_id).await else {
            return;
        };
        if let Ok(Some(_)) = self.store.load_pending_memory_turn(session_id).await {
            return;
        }
        // FA-140: memory entries are keyed by `(session, branch)`; this manager
        // can only release its own branch's instance.
        self.session_memories
            .lock()
            .await
            .remove(&(session_id.to_string(), self.branch.clone()));
    }

    /// Full history of a session (compat view: projected messages).
    pub async fn history(&self, session_id: &str) -> Result<Vec<Message>, SessionError> {
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        Ok(project(&events)?.messages)
    }

    /// Replays a session into a legacy mutable [`crate::Session`] view.
    pub async fn replay_session(
        &self,
        session_id: &str,
    ) -> Result<crate::session::Session, SessionError> {
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        replay_active_session(&events)
    }

    /// Forks a session: copies the branch prefix into `dst_branch` and returns
    /// a manager pinned to it (callers keep the original untouched).
    ///
    /// FA-140: the fork's memory is branch-scoped and initialized from the
    /// forked history, so trunk and fork never observe each other's turns.
    /// Forking a session wired to a legacy *shared* memory instance
    /// ([`Self::with_memory`]) is rejected — that instance cannot be copied per
    /// branch, and sharing it would leak turns across branches. Use
    /// [`Self::with_memory_factory`] instead.
    pub async fn fork_session(
        &self,
        session_id: &str,
        dst_branch: &str,
        until_id: Option<u64>,
    ) -> Result<EventSessionManager, SessionError> {
        // FA-140: reject before copying anything — a shared `with_memory`
        // instance cannot be branch-scoped, so a memory-backed fork must use a
        // factory (or go without memory).
        if self.memory_factory.is_none() && self.memory.is_some() {
            return Err(SessionError::Memory(
                "Unsupported: cannot fork a session backed by a shared memory instance \
                 (`with_memory`); attach a per-session `with_memory_factory` so each \
                 branch gets its own memory"
                    .to_string(),
            ));
        }
        // Exclude in-flight turns on every branch while the fork copies the log;
        // all mutators take this lock before their branch lock.
        let _wide_guard = self.store.lock_session_operation(session_id).await?;
        // FA-162: remember whether this call creates the destination branch. Only
        // a branch created by this attempt may be rolled back on a seeding error —
        // an already-existing destination is an idempotent re-fork and must survive.
        let dst_was_empty = self
            .store
            .read(session_id, dst_branch, None)
            .await?
            .is_empty();
        self.store
            .fork(session_id, &self.branch, dst_branch, until_id)
            .await?;
        let mut forked = EventSessionManager::new(self.store.clone());
        forked.branch = dst_branch.to_string();
        // FA-140: `memory` is `None` here (a shared instance was rejected above).
        forked.memory = self.memory.clone();
        // H-M1: a fork continues the same per-session memory *factory*; the
        // lazily-created instances are keyed by `(session, branch)`, so the
        // fork's entry is distinct from the trunk's (see below).
        forked.memory_factory = self.memory_factory.clone();
        forked.session_memories = self.session_memories.clone();
        forked.memory_input_key = self.memory_input_key.clone();
        forked.memory_output_key = self.memory_output_key.clone();
        forked.max_context_turns = self.max_context_turns;
        forked.auto_compaction = self.auto_compaction;
        // T2: a fork is a durable session in its own right, so it inherits the
        // checkpoint store (snapshots are keyed by branch, so trunk and fork
        // never overwrite each other).
        forked.checkpoint = self.checkpoint.clone();
        // F-09: trunk and fork need no explicit lock sharing — the striped
        // lock is store-scoped now, so both wrap the same store and serialize
        // automatically. FA-06: the pending-memory marker is store-scoped too,
        // so a fork (which shares the same per-session memory) dedups a retry
        // exactly like trunk without any manager-to-manager copying.
        //
        // FA-140: build the fork's branch-scoped memory now, seeded from the
        // forked log. Without this, the first `chat()` on the fork would look up
        // `(session, dst_branch)` and create an empty factory instance (losing
        // the branch's own prefix) or, before the keying fix, reuse the trunk's
        // instance (cross-branch leakage).
        if let Some(factory) = &self.memory_factory {
            let memory = factory();
            if let Err(error) = self
                .seed_forked_memory(session_id, dst_branch, &memory)
                .await
            {
                // FA-162: the destination log was already copied. Clear it before
                // returning so the caller gets no half-created fork and a retry is
                // not blocked by an orphan destination branch. If the destination
                // pre-existed, leave it alone (the re-fork was idempotent).
                if dst_was_empty {
                    if let Err(rollback) = self.store.clear_branch(session_id, dst_branch).await {
                        log::warn!(
                            target: "lc_sessions::events::manager",
                            "failed to roll back the destination branch {dst_branch} of session \
                             {session_id} after a memory-seeding error: {rollback}"
                        );
                    }
                }
                return Err(error);
            }
            forked
                .session_memories
                .lock()
                .await
                .insert((session_id.to_string(), dst_branch.to_string()), memory);
        }
        Ok(forked)
    }

    /// FA-140: fills a fork's fresh memory from the forked branch's log, so the
    /// branch's model context starts with the history it inherited (and only
    /// that history — turns beyond `until_id` were not copied by the fork).
    ///
    /// Seeding replays completed user/assistant turns through `save_context`,
    /// the only generic write on [`BaseMemory`].
    ///
    /// FA-161: a compacted prefix is represented by `Snapshot` events, not by a
    /// user/assistant pair, so it previously never reached the fork's memory —
    /// the fork's model could not see the summary its event log still held. The
    /// snapshot summaries are now seeded first, in event order, matching the
    /// projection's ordering (summaries lead the retained dialogue).
    ///
    /// The summaries are joined into one block and stored through
    /// [`BaseMemory::set_compacted_summary`], which keeps the inherited prefix
    /// outside any window/trimming policy. A memory that cannot represent the
    /// block returns `false`; the fork then fails closed instead of silently
    /// handing the branch a model context that is missing its compacted
    /// history (FA-140 residual).
    async fn seed_forked_memory(
        &self,
        session_id: &str,
        branch: &str,
        memory: &Arc<Mutex<dyn BaseMemory>>,
    ) -> Result<(), SessionError> {
        let events = self.store.read(session_id, branch, None).await?;
        if events.is_empty() {
            return Ok(());
        }
        let projection = project(&events)?;
        let mut mem = memory.lock().await;
        // FA-161: compacted summaries first (the projector already hoists them).
        // FA-140 residual: the summary slot is one piece of state, so all
        // summaries are joined in event order and stored once. A memory that
        // cannot keep them outside its window (returns false) makes the fork
        // fail closed: seeding only the retained turns would hand the branch a
        // model context that silently dropped its inherited prefix.
        let summaries: Vec<String> = projection
            .messages
            .iter()
            .filter(|m| {
                m.message_type == MessageType::System && m.content.starts_with("[context summary]")
            })
            .map(|m| m.content.clone())
            .collect();
        if !summaries.is_empty() && !mem.set_compacted_summary(summaries.join("\n")) {
            return Err(SessionError::Memory(
                "cannot seed the compacted history summary into the forked memory: the \
                 memory type does not implement BaseMemory::set_compacted_summary, so the \
                 branch would start without its inherited context"
                    .to_string(),
            ));
        }
        for turn in &projection.turns {
            let input = turn.events.iter().find_map(|event| match &event.payload {
                EventPayload::UserMessage { content } => Some(content.clone()),
                _ => None,
            });
            let output = turn.events.iter().find_map(|event| match &event.payload {
                EventPayload::AssistantMessage { content } => Some(content.clone()),
                _ => None,
            });
            let (Some(input), Some(output)) = (input, output) else {
                continue;
            };
            mem.save_context(
                &HashMap::from([(self.memory_input_key.clone(), input)]),
                &HashMap::from([(self.memory_output_key.clone(), output)]),
            )
            .await
            .map_err(|e| SessionError::Memory(format!("failed to seed forked memory: {e}")))?;
        }
        Ok(())
    }

    /// Chats within a session: append user message → LLM → append reply →
    /// persist. Same contract as the deprecated manager's `chat`.
    pub async fn chat<L: BaseChatModel>(
        &self,
        session_id: &str,
        llm: &L,
        user_message: String,
    ) -> Result<String, SessionError>
    where
        L::Error: std::fmt::Display,
    {
        self.run_turn(session_id, user_message, |messages| async move {
            llm.chat(messages, None)
                .await
                .map(|answer| answer.content)
                .map_err(|error| SessionError::Llm(error.to_string()))
        })
        .await
    }

    /// Execute a turn using a caller-provided agent or model.
    ///
    /// The callback receives the projected context and the current user
    /// message. The current user message and returned answer are committed
    /// together on success. A pending memory commit may reuse a stored answer
    /// without invoking the callback. This API holds the session operation lock
    /// throughout the callback. Do not call back into the same session.
    ///
    /// The host must authorize access to the session before invoking this API.
    /// The callback remains responsible for reconciling any external effects
    /// if an event append fails after it returns.
    pub async fn run_turn<F, Fut>(
        &self,
        session_id: &str,
        user_message: String,
        run: F,
    ) -> Result<String, SessionError>
    where
        F: FnOnce(Vec<Message>) -> Fut,
        Fut: std::future::Future<Output = Result<String, SessionError>>,
    {
        self.run_turn_with_replay_check(session_id, user_message, run, |_, _| async { Ok(()) })
            .await
    }

    /// Like [Self::run_turn], with a check on a pending answer restored from
    /// memory. The check runs under the session lock before appending events.
    /// Rejection keeps the pending marker and never replays the original work.
    pub async fn run_turn_with_replay_check<F, Fut, C, Checked>(
        &self,
        session_id: &str,
        user_message: String,
        run: F,
        check: C,
    ) -> Result<String, SessionError>
    where
        F: FnOnce(Vec<Message>) -> Fut,
        Fut: std::future::Future<Output = Result<String, SessionError>>,
        C: FnOnce(String, String) -> Checked,
        Checked: std::future::Future<Output = Result<(), SessionError>>,
    {
        // C7 fix: serialize the whole turn against concurrent chat()/record_tool_use()
        // on the same session — without the lock, two requests compute the same
        // next id and the idempotent append silently drops one user message.
        let _wide_guard = self.store.lock_session_operation(session_id).await?;
        let session_lock = self.session_lock(session_id).await;
        let _session_guard = session_lock.lock().await;

        let (next_id, turn_count) = self.turn_count(session_id).await?;
        if next_id == 1 {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let turn_index = turn_count;

        // E2/M-s1: the user message is NOT persisted up front. If the LLM call
        // below fails, persisting it first would leave an orphan user message
        // in the log (a message with no reply), which the next `chat()` would
        // project as dangling context. Instead the current user message is
        // folded into the LLM context explicitly, and both the UserMessage and
        // AssistantMessage are appended only after the LLM responds. (Legacy
        // manager parity: write-after-success.)

        // 1. Build the LLM context. H-M1: resolve this session's own memory
        // (per-session factory instance, or the legacy shared one).
        let session_memory = self.session_memory(session_id).await;
        // FA-06: the pending marker is store-scoped, so a retry that reaches a
        // different manager over the same store still sees the prior attempt's
        // `(branch, input, output)` and does not re-run the model / memory save.
        let pending_response = self.store.load_pending_memory_turn(session_id).await?;
        if let Some(pending) = &pending_response {
            if pending.branch != self.branch || pending.input != user_message {
                return Err(SessionError::Memory(
                    "a previous turn is pending; retry the same input on its original branch first"
                        .into(),
                ));
            }
        }
        let content = if let Some(pending) = pending_response.clone() {
            check(pending.input, pending.output.clone()).await?;
            pending.output
        } else {
            let mut messages = if let Some(memory) = &session_memory {
                let mem = memory.lock().await;
                let inputs = HashMap::from([(self.memory_input_key.clone(), user_message.clone())]);
                let vars = mem
                    .load_memory_variables(&inputs)
                    .await
                    .map_err(|e| SessionError::Memory(format!("failed to load memory: {e}")))?;
                lc_memory::memory_variables_to_messages(&vars)
            } else {
                let events = self.store.read(session_id, &self.branch, None).await?;
                match self.max_context_turns {
                    Some(n) => last_n_turns_messages(&events, n)?,
                    None => project(&events)?.messages,
                }
            };
            messages.push(Message::human(&user_message));
            run(messages).await?
        };

        // Retain the response with the pending memory write until its event batch
        // commits, so a retry cannot generate and save a different answer.
        let replay_key = PendingMemoryTurn {
            branch: self.branch.clone(),
            input: user_message.clone(),
            output: content.clone(),
        };

        // 2. Commit memory *before* the event-log appends (§3.2): memory save
        // is gated on the LLM succeeding, and the log turn is appended only
        // after memory persists. The old "log first, memory second" order meant
        // a failed `save_context` left a committed, replayable log turn that a
        // caller retried into a *duplicate* (each append is a fresh id; there is
        // no content-level de-duplication). The residual risk — memory committed
        // but a later append fails — is handled by F-10 below (dedup on retry),
        // so the rare duplicate that used to land in memory is prevented too.
        if let Some(memory) = &session_memory {
            // F-10: if a prior attempt committed this exact turn to memory but
            // its log append failed, re-saving would register the sentence twice.
            // Detect that replay (same turn identity) and skip the redundant save.
            let is_retry_after_failed_append = pending_response.as_ref() == Some(&replay_key);
            if !is_retry_after_failed_append {
                let mut mem = memory.lock().await;
                let inputs = HashMap::from([(self.memory_input_key.clone(), user_message.clone())]);
                let outputs = HashMap::from([(self.memory_output_key.clone(), content.clone())]);
                mem.save_context(&inputs, &outputs)
                    .await
                    .map_err(|e| SessionError::Memory(format!("failed to save memory: {e}")))?;
            }
            // Memory is committed for this turn. Record the pending marker on
            // the store before the log append: if `next_id` fails or the task is
            // cancelled before the append, a retry (on this or another manager
            // over the same store) must still skip the memory save. The append
            // path clears it on success. With a file-backed store this await is
            // the durable write; a failed marker write is logged rather than
            // aborting, because the primary append may still succeed.
            if let Err(error) = self
                .store
                .save_pending_memory_turn(session_id, &replay_key)
                .await
            {
                log::warn!(
                    target: "lc_sessions::events::manager",
                    "failed to record the pending-memory marker for session {session_id}: {error}"
                );
            }
        }

        // 3. Persist the turn now that both the LLM and memory succeeded. The
        // {user, assistant} pair is delivered as ONE atomic `append_batch` (a
        // single store write): an atomic batch either lands both events or
        // neither, so a mid-write store failure can no longer leave an orphan
        // UserMessage with no reply. The two ids are computed up front under the
        // session's striped lock (F-09/C7), so they are consecutive and
        // idempotent appends still hold on crash replay.
        let first_id = self.next_id(session_id).await?;
        let pair = vec![
            SessionEvent::now(
                first_id,
                session_id,
                turn_index,
                self.branch.clone(),
                EventPayload::UserMessage {
                    content: user_message,
                },
            ),
            SessionEvent::now(
                first_id + 1,
                session_id,
                turn_index,
                self.branch.clone(),
                EventPayload::AssistantMessage {
                    content: content.clone(),
                },
            ),
        ];
        // Keep the marker recorded after the memory commit if the append fails.
        self.store.append_batch(&pair).await?;
        // The log append succeeded — memory and log are reconciled for this
        // turn; drop any pending-memory marker (no-op on a normal first attempt).
        if let Err(error) = self.store.clear_pending_memory_turn(session_id).await {
            log::warn!(
                target: "lc_sessions::events::manager",
                "failed to clear the pending-memory marker for session {session_id}: {error}"
            );
        }

        // 4. Auto-compaction (deterministic snapshot, no LLM), shared with the
        // idle-session `gc()` path.
        if let Some(policy) = self.auto_compaction {
            if let Err(error) = self.compact_and_prune(session_id, policy.max_turns).await {
                log::warn!("automatic compaction failed for session {session_id}: {error}");
            }
        }

        Ok(content)
    }

    /// Record a confirmed external turn without invoking a model or memory writer.
    ///
    /// The caller authorizes the session and proves the external turn completed.
    /// The user, assistant, receipt and content digest append atomically.
    /// Exact redelivery returns false. Reuse with different content fails.
    /// Earlier receipt-only entries with pruned messages retain ID-only deduplication.
    /// A custom store must retain reserved managed turn markers on prefix pruning.
    pub async fn record_confirmed_turn(
        &self,
        session_id: &str,
        receipt: &str,
        input: String,
        output: String,
    ) -> Result<bool, SessionError> {
        use super::store::MANAGED_TURN_MARKER;
        use sha2::{Digest, Sha256};
        if receipt.trim().is_empty() || receipt.len() > 256 {
            return Err(SessionError::StoreError(
                "invalid confirmed turn receipt".into(),
            ));
        }
        let _wide_guard = self.store.lock_session_operation(session_id).await?;
        let session_lock = self.session_lock(session_id).await;
        let _session_guard = session_lock.lock().await;
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // Keep the original receipt string readable to older workers. The
        // adjacent digest survives prefix compaction under the same reserved
        // key, without retaining the original text or depending on separators.
        let mut hash = Sha256::new();
        for field in [receipt, input.as_str(), output.as_str()] {
            hash.update((field.len() as u64).to_be_bytes());
            hash.update(field.as_bytes());
        }
        let digest = format!("{:x}", hash.finalize());
        if let Some(index) = events.iter().position(|event| {
            matches!(&event.payload,
            EventPayload::Metadata { key, value }
                if key == MANAGED_TURN_MARKER && value.as_str() == Some(receipt))
        }) {
            let marker = &events[index];
            let conflict = match events.get(index + 1) {
                Some(SessionEvent {
                    id,
                    payload: EventPayload::Metadata { key, value },
                    ..
                }) if key == MANAGED_TURN_MARKER
                    && value.is_object()
                    && marker.id.checked_add(1) == Some(*id) =>
                {
                    value.get("sha256").and_then(|v| v.as_str()) != Some(digest.as_str())
                }
                _ => matches!(&events[..index],
                    [.., user, assistant] if user.id.checked_add(2) == Some(marker.id)
                        && assistant.id.checked_add(1) == Some(marker.id)
                        && matches!((&user.payload, &assistant.payload),
                            (EventPayload::UserMessage { content: original_input },
                             EventPayload::AssistantMessage { content: original_output })
                            if original_input != &input || original_output != &output)),
            };
            if conflict {
                return Err(SessionError::StoreError(
                    "confirmed turn receipt reused with different content".into(),
                ));
            }
            return Ok(false);
        }
        if self
            .store
            .load_pending_memory_turn(session_id)
            .await?
            .is_some()
        {
            return Err(SessionError::Memory(
                "reconcile the pending session memory turn first".into(),
            ));
        }
        let (first, turn_index) = self.turn_count(session_id).await?;
        let last = first
            .checked_add(3)
            .ok_or_else(|| SessionError::StoreError("session event ids exhausted".into()))?;
        let events = [
            (first, EventPayload::UserMessage { content: input }),
            (
                first + 1,
                EventPayload::AssistantMessage { content: output },
            ),
            (
                first + 2,
                EventPayload::Metadata {
                    key: MANAGED_TURN_MARKER.into(),
                    value: receipt.into(),
                },
            ),
            (
                last,
                EventPayload::Metadata {
                    key: MANAGED_TURN_MARKER.into(),
                    value: serde_json::json!({"sha256": digest}),
                },
            ),
        ]
        .map(|(id, payload)| {
            SessionEvent::now(id, session_id, turn_index, self.branch.clone(), payload)
        });
        self.store.append_batch(&events).await?;
        if let Some(policy) = self.auto_compaction {
            if let Err(error) = self.compact_and_prune(session_id, policy.max_turns).await {
                log::warn!("automatic compaction failed after confirmed turn: {error}");
            }
        }
        Ok(true)
    }

    /// Compaction step shared by `chat()` (count-triggered) and [`Self::gc`]
    /// (age-triggered).
    ///
    /// Appends the deterministic Snapshot standing in for everything beyond the
    /// most recent `keep_turns` turns, then physically prunes the summarized
    /// prefix (§3.1): the snapshot is the durable replacement for those dropped
    /// turns, so their raw events are removed and the log stays *bounded*
    /// instead of growing without limit. Returns `true` when the log changed.
    ///
    /// Callers hold the session's striped lock.
    async fn compact_and_prune(
        &self,
        session_id: &str,
        keep_turns: usize,
    ) -> Result<bool, SessionError> {
        let events = self.store.read(session_id, &self.branch, None).await?;
        let next_id = events.last().map(|e| e.id + 1).unwrap_or(1);
        let Some(snapshot) = super::replay::compact_to_snapshot(next_id, &events, keep_turns)?
        else {
            return Ok(false);
        };
        let prune_before = super::replay::compaction_prune_boundary(&events, keep_turns)?;
        // A committed pair may be the only evidence that an interrupted
        // memory write already landed. Retire its stale marker under the
        // session-wide lock before removing that evidence. A genuinely
        // pending turn must remain available for retry.
        if prune_before.is_some()
            && self
                .store
                .load_pending_memory_turn(session_id)
                .await?
                .is_none()
        {
            self.store.clear_pending_memory_turn(session_id).await?;
        }
        self.store.append(&snapshot).await?;
        if let Some(before_id) = prune_before {
            self.store
                .delete_before(session_id, &self.branch, before_id)
                .await?;
        }
        Ok(true)
    }

    /// Reclaims an idle session's event log (T2: physical GC).
    ///
    /// `chat()` only compacts while someone is talking to the session, and only
    /// once the turn count crosses `max_turns`. A session that went quiet — a
    /// support thread with three turns from last year — therefore keeps every
    /// event it ever wrote. `gc()` applies the same deterministic snapshot +
    /// prune to a session nobody is talking to, tightening the turn budget by
    /// [`AutoCompaction::max_age`] so turns older than the bound are compacted
    /// away even when the count is low.
    ///
    /// A scheduled reaper can sweep idle sessions with this; it takes the
    /// session's striped lock, so it cannot race a concurrent `chat()`.
    ///
    /// Returns `true` when the log was compacted, `false` when there was nothing
    /// to do (no policy attached, or the session is already within budget).
    /// Errors with [`SessionError::NotFound`] for a session with no events.
    pub async fn gc(&self, session_id: &str) -> Result<bool, SessionError> {
        let _wide_guard = self.store.lock_session_operation(session_id).await?;
        let session_lock = self.session_lock(session_id).await;
        let _session_guard = session_lock.lock().await;

        let Some(policy) = self.auto_compaction else {
            return Ok(false);
        };
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // With an age bound, the effective budget is the tighter of the two:
        // at most `max_turns` turns, and only those that ended after the cutoff.
        let keep_turns = match policy.max_age {
            Some(max_age) => {
                let now_ms = chrono::Utc::now().timestamp_millis();
                age_bounded_turns(&project(&events)?.turns, policy.max_turns, max_age, now_ms)
            }
            None => policy.max_turns,
        };
        self.compact_and_prune(session_id, keep_turns).await
    }

    /// Materializes the session's current projection into the attached
    /// checkpoint (T2).
    ///
    /// Deliberately explicit rather than automatic: the projection is
    /// O(history), so writing one on every turn would be pure write
    /// amplification, and `chat()` should not grow a new failure mode for a
    /// step it does not need. Call it on whatever cadence fits — after every N
    /// turns, when a session goes idle, or from a periodic task.
    ///
    /// Returns `true` when a checkpoint was written, `false` when no checkpoint
    /// store is attached (nothing to write to). Errors with
    /// [`SessionError::NotFound`] for a session with no events.
    pub async fn save_checkpoint(&self, session_id: &str) -> Result<bool, SessionError> {
        let Some(cp) = &self.checkpoint else {
            return Ok(false);
        };
        let _guard = self.store.lock_session_operation(session_id).await?;
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        let projection = project(&events)?;
        cp.save(session_id, &self.branch, projection.last_id, &projection)
            .await?;
        Ok(true)
    }

    /// Rebuilds a session's projection, using the checkpoint to skip most of
    /// the replay (T2).
    ///
    /// Fast path: the latest snapshot for `(session_id, branch)` is loaded and
    /// only the events appended since its `up_to_id` are replayed, then merged
    /// ([`merge_projections`]). The result is identical to projecting the whole
    /// log — that is the checkpoint's contract. Without an attached checkpoint,
    /// without a stored snapshot, or when the snapshot is behind a compaction
    /// that rewrote the log's shape, this degrades to a full replay, which is
    /// always correct.
    ///
    /// Errors with [`SessionError::NotFound`] for a session with no events.
    pub async fn recover_session(
        &self,
        session_id: &str,
    ) -> Result<ProjectedSession, SessionError> {
        let events = self.store.read(session_id, &self.branch, None).await?;
        if events.is_empty() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        if let Some(cp) = &self.checkpoint {
            if let Some((up_to_id, base)) = cp.latest(session_id, &self.branch).await? {
                // A snapshot ahead of the log (the log was pruned or cleared
                // after it was written) cannot be trusted as a prefix.
                if up_to_id <= events.last().map(|e| e.id).unwrap_or(0) {
                    // M-s1: a compaction that ran *after* this checkpoint was
                    // written rewrote the log — it pruned the summarized prefix
                    // and appended a deterministic Snapshot marker the base never
                    // folded in. The base is then no longer a prefix of the live
                    // log: merging only the tail would resurrect turns the
                    // compacted log already summarized, so `base ⊕ tail` would
                    // diverge from `project(&events)`. Detect that rewrite and
                    // degrade to a full replay (identical to what projecting the
                    // final log yields, per the checkpoint's contract).
                    let log_was_compacted_after_checkpoint = events.iter().any(|e| {
                        e.id > up_to_id && matches!(e.payload, EventPayload::Snapshot { .. })
                    });
                    if !log_was_compacted_after_checkpoint {
                        let tail: Vec<SessionEvent> =
                            events.iter().filter(|e| e.id > up_to_id).cloned().collect();
                        if tail.is_empty() {
                            return Ok(base);
                        }
                        return Ok(merge_projections(base, project(&tail)?));
                    }
                }
            }
        }
        project(&events)
    }

    /// Appends an explicit tool call/result pair (for agent-style loops that
    /// want their tool activity inside the session log). Both events share
    /// the current turn; pairing is by `call_id`.
    pub async fn record_tool_use(
        &self,
        session_id: &str,
        tool: &str,
        tool_input: serde_json::Value,
        call_id: &str,
        observation: &str,
    ) -> Result<(), SessionError> {
        // C7 fix: same serialization as chat() — the Call/Result pair must
        // not interleave with another turn's events under concurrency.
        let _wide_guard = self.store.lock_session_operation(session_id).await?;
        let session_lock = self.session_lock(session_id).await;
        let _session_guard = session_lock.lock().await;

        // L12: parity with chat()/history()/replay_session() — a session with no events
        // does not exist, so recording tool activity into it must error rather than
        // silently creating an orphaned tool log for a never-created session.
        let (next_id, turn_count) = self.turn_count(session_id).await?;
        if next_id == 1 {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // FA-09: commit the Call + Result pair as ONE atomic batch, matching
        // `chat()`'s turn write. Two independent appends could leave a tool call
        // without its result (append failure / cancellation between them), and a
        // retry would then log a second call before the result.
        let pair = vec![
            SessionEvent::now(
                next_id,
                session_id,
                turn_count,
                self.branch.clone(),
                EventPayload::ToolCall {
                    tool: tool.to_string(),
                    tool_input,
                    call_id: call_id.to_string(),
                },
            ),
            SessionEvent::now(
                next_id + 1,
                session_id,
                turn_count,
                self.branch.clone(),
                EventPayload::ToolResult {
                    call_id: call_id.to_string(),
                    observation: observation.to_string(),
                },
            ),
        ];
        self.store.append_batch(&pair).await?;
        Ok(())
    }
}

/// Messages of the most recent turns (projected from the log).
///
/// E2/M-s1 window semantics: `n` = number of *completed* turns kept. Since the
/// current in-flight user message is persisted only after the LLM succeeds, it
/// is not in `events`; `chat()` appends it to the returned slice. So window 1 =
/// the previous completed turn's messages, and combined with the caller's human
/// message that mirrors the deprecated manager's message-count window (parity:
/// `2n` completed messages + 1 current, same as the legacy pre-write behavior).
///
/// 0.22.0 audit fix: projection errors are **propagated** instead of silently
/// returning an empty list (an empty context sent to the LLM is an API 400).
fn last_n_turns_messages(events: &[SessionEvent], n: usize) -> Result<Vec<Message>, SessionError> {
    let p = project(events)?;
    // F-11: a Snapshot is context metadata, not a turn — it must not consume a
    // turn-window slot. After an auto-compaction the projected turn list ends
    // with the Snapshot standing in for the compacted prefix; if it were counted
    // as the newest "turn" it would shrink the window by one and evict the newest
    // *real* turn, leaving the model only "[context summary]". Count real turns.
    let real_turns: Vec<&Turn> = p.turns.iter().filter(|t| !is_snapshot_turn(t)).collect();
    let total = real_turns.len();
    let skip_turns = total.saturating_sub(n);
    let boundary_turn = real_turns.get(skip_turns);
    match boundary_turn {
        Some(first_kept) => {
            let first_kept_id = first_kept.events.first().map(|e| e.id).unwrap_or(0);
            // FA-141: the compaction summary describes the oldest turns, so it
            // must lead the windowed context (it is appended at the log tail).
            let mut out: Vec<Message> = events
                .iter()
                .filter_map(|e| match &e.payload {
                    EventPayload::Snapshot { summary, .. } => {
                        // Context metadata, not user speech (same fix as the projector).
                        Some(Message::system(format!("[context summary] {summary}")))
                    }
                    _ => None,
                })
                .collect();
            for e in events {
                if e.id >= first_kept_id {
                    match &e.payload {
                        EventPayload::UserMessage { content } => {
                            out.push(Message::human(content));
                        }
                        EventPayload::AssistantMessage { content } => {
                            out.push(Message::ai(content));
                        }
                        EventPayload::Snapshot { .. } => {
                            // Already emitted at the front (FA-141).
                        }
                        // T2: the windowed path used to drop tool activity
                        // entirely, so a windowed replay made the model think
                        // nothing had ever been called. Same labeled context
                        // lines as `project()` (a raw tool message would need a
                        // preceding assistant `tool_calls`, which a replayed log
                        // does not have).
                        EventPayload::ToolCall { .. }
                        | EventPayload::ToolResult { .. }
                        | EventPayload::ToolEdit { .. }
                        | EventPayload::ToolUndo { .. } => {
                            if let Some(msg) = super::replay::tool_context_message(&e.payload) {
                                out.push(msg);
                            }
                        }
                        EventPayload::Metadata { .. } => {}
                    }
                }
            }
            Ok(out)
        }
        None => Ok(p.messages),
    }
}

/// F-11: whether a projected turn is a synthetic `Snapshot` slot rather than a
/// real conversation turn. `project()` stores a `Snapshot` event as a
/// single-event turn; that turn must be excluded from turn-window accounting.
fn is_snapshot_turn(t: &Turn) -> bool {
    matches!(
        t.events.first().map(|e| &e.payload),
        Some(EventPayload::Snapshot { .. })
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::checkpoint::{FileCheckpoint, NoopCheckpoint, SessionCheckpoint};
    use crate::events::replay::assert_no_orphan_tool_results;
    use crate::events::store::MemoryEventStore;
    use async_trait::async_trait;
    use futures_util::Stream;
    use lc_core::language_models::{BaseLanguageModel, LLMResult, StreamChunk};
    use lc_core::runnables::{Runnable, RunnableConfig};
    use lc_memory::MemoryError;
    use std::pin::Pin;

    fn manager() -> EventSessionManager {
        EventSessionManager::new(Arc::new(MemoryEventStore::new()))
    }

    #[tokio::test]
    async fn session_delivery_binds_receipts_across_pruning_and_reopen() {
        let store = Arc::new(MemoryEventStore::new());
        let manager = EventSessionManager::new(store.clone());
        let id = manager.create_session().await.unwrap();
        assert!(manager
            .record_confirmed_turn(&id, "one", "ab".into(), "c".into())
            .await
            .unwrap());
        assert!(manager
            .record_confirmed_turn(&id, "two", "next".into(), "ok".into())
            .await
            .unwrap());
        store.delete_before(&id, "main", 6).await.unwrap();
        let reopened = EventSessionManager::new(store);
        assert!(!reopened
            .record_confirmed_turn(&id, "one", "ab".into(), "c".into())
            .await
            .unwrap());
        for (input, output) in [("a", "bc"), ("ab", "changed")] {
            let error = reopened
                .record_confirmed_turn(&id, "one", input.into(), output.into())
                .await
                .unwrap_err();
            assert!(error.to_string().contains("different content"));
        }
        assert_eq!(reopened.history(&id).await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn session_delivery_accepts_original_string_receipts() {
        let store = Arc::new(MemoryEventStore::new());
        let manager = EventSessionManager::new(store.clone());
        let id = manager.create_session().await.unwrap();
        manager
            .run_turn(&id, "a".into(), |_| async { Ok("b".into()) })
            .await
            .unwrap();
        store
            .append(&SessionEvent::now(
                4,
                &id,
                0,
                "main",
                EventPayload::Metadata {
                    key: super::super::store::MANAGED_TURN_MARKER.into(),
                    value: "legacy".into(),
                },
            ))
            .await
            .unwrap();
        assert!(manager
            .record_confirmed_turn(&id, "legacy", "a".into(), "other".into())
            .await
            .is_err());
        store.delete_before(&id, "main", 4).await.unwrap();
        assert!(!manager
            .record_confirmed_turn(&id, "legacy", "a".into(), "b".into())
            .await
            .unwrap());
    }

    #[derive(Debug)]
    struct MockError(String);
    impl std::fmt::Display for MockError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}", self.0)
        }
    }
    impl std::error::Error for MockError {}

    #[derive(Clone)]
    struct MockLlm {
        response: String,
        received: Arc<Mutex<Vec<Vec<Message>>>>,
    }
    impl MockLlm {
        fn new(response: &str) -> Self {
            Self {
                response: response.into(),
                received: Arc::new(Mutex::new(Vec::new())),
            }
        }
        async fn received(&self) -> Vec<Vec<Message>> {
            self.received.lock().await.clone()
        }
    }
    impl BaseLanguageModel<Vec<Message>, LLMResult> for MockLlm {
        fn model_name(&self) -> &str {
            "mock"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _t: f32) -> Self
        where
            Self: Sized,
        {
            self
        }
        fn with_max_tokens(self, _m: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }
    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for MockLlm {
        type Error = MockError;
        async fn invoke(
            &self,
            input: Vec<Message>,
            _c: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.received.lock().await.push(input);
            Ok(LLMResult {
                content: self.response.clone(),
                model: "mock".into(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }
    #[async_trait]
    impl BaseChatModel for MockLlm {
        async fn chat(
            &self,
            messages: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.invoke(messages, config).await
        }
        async fn stream_chat(
            &self,
            _m: Vec<Message>,
            _c: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            unimplemented!("stream not exercised here")
        }
    }

    /// LLM that always fails — used to prove E2/M-s1: a failed `chat()` must
    /// not leave an orphan user message polluting the event log.
    struct FailingLlm;
    impl FailingLlm {
        fn new() -> Self {
            Self
        }
    }
    impl BaseLanguageModel<Vec<Message>, LLMResult> for FailingLlm {
        fn model_name(&self) -> &str {
            "failing-mock"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _t: f32) -> Self
        where
            Self: Sized,
        {
            self
        }
        fn with_max_tokens(self, _m: usize) -> Self
        where
            Self: Sized,
        {
            self
        }
    }
    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for FailingLlm {
        type Error = MockError;
        async fn invoke(
            &self,
            _input: Vec<Message>,
            _c: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            Err(MockError("boom".into()))
        }
    }
    #[async_trait]
    impl BaseChatModel for FailingLlm {
        async fn chat(
            &self,
            messages: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.invoke(messages, config).await
        }
        async fn stream_chat(
            &self,
            _m: Vec<Message>,
            _c: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            unimplemented!("stream not exercised here")
        }
    }

    #[derive(Clone)]
    struct RecordingMemory {
        history: String,
        saved: Arc<Mutex<Vec<(String, String)>>>,
    }
    impl RecordingMemory {
        fn new(history: &str) -> Self {
            Self {
                history: history.into(),
                saved: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }
    #[async_trait]
    impl BaseMemory for RecordingMemory {
        fn memory_variables(&self) -> Vec<&str> {
            vec!["history"]
        }
        async fn load_memory_variables(
            &self,
            _i: &HashMap<String, String>,
        ) -> Result<HashMap<String, serde_json::Value>, MemoryError> {
            let mut vars = HashMap::new();
            vars.insert(
                "history".into(),
                serde_json::Value::String(self.history.clone()),
            );
            Ok(vars)
        }
        async fn save_context(
            &mut self,
            i: &HashMap<String, String>,
            o: &HashMap<String, String>,
        ) -> Result<(), MemoryError> {
            self.saved.lock().await.push((
                i.get("input").cloned().unwrap_or_default(),
                o.get("output").cloned().unwrap_or_default(),
            ));
            Ok(())
        }
        async fn clear(&mut self) -> Result<(), MemoryError> {
            Ok(())
        }
    }

    /// Chat accumulates history across turns via the event log (E2 parity
    /// with the deprecated manager's accumulation test).
    #[tokio::test]
    async fn chat_accumulates_history_across_turns() {
        let llm = MockLlm::new("回复");
        let mgr = manager();
        let id = mgr.create_session().await.unwrap();

        mgr.chat(&id, &llm, "第一句".to_string()).await.unwrap();
        mgr.chat(&id, &llm, "第二句".to_string()).await.unwrap();

        let received = llm.received().await;
        assert_eq!(received.len(), 2);
        assert_eq!(received[1].len(), 3, "second turn sees accumulated history");
        assert_eq!(received[1][0].content, "第一句");
        assert_eq!(received[1][1].content, "回复");
        assert_eq!(received[1][2].content, "第二句");
    }

    /// Memory wiring: context = memory history + current message; save_context called.
    #[tokio::test]
    async fn chat_with_memory() {
        let llm = MockLlm::new("你好,我是 AI");
        let rec = Arc::new(Mutex::new(RecordingMemory::new("Human: 在吗\nAI: 在")));
        let mgr = manager().with_memory(rec.clone());
        let id = mgr.create_session().await.unwrap();

        let reply = mgr.chat(&id, &llm, "你好".to_string()).await.unwrap();
        assert_eq!(reply, "你好,我是 AI");

        let received = llm.received().await;
        assert_eq!(received[0].len(), 2);
        assert_eq!(received[0][1].content, "你好");

        let saved = rec.lock().await.saved.lock().await.clone();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0], ("你好".into(), "你好,我是 AI".into()));
    }

    /// Turn-based context window: window 1 = the previous turn verbatim
    /// (user + AI) plus the current user message — turn granularity keeps
    /// pairs intact, unlike a message-count window.
    #[tokio::test]
    async fn chat_respects_turn_window() {
        let llm = MockLlm::new("回复");
        let mgr = manager().with_max_context_turns(1);
        let id = mgr.create_session().await.unwrap();

        mgr.chat(&id, &llm, "第一句".to_string()).await.unwrap();
        mgr.chat(&id, &llm, "第二句".to_string()).await.unwrap();

        let received = llm.received().await;
        assert_eq!(received.len(), 2);
        assert_eq!(
            received[1].len(),
            3,
            "window 1 = previous turn verbatim + current user message"
        );
        assert_eq!(received[1][0].content, "第一句");
        assert_eq!(received[1][1].content, "回复");
        assert_eq!(received[1][2].content, "第二句");
    }

    /// E2/M-s1 regression: a failed LLM call must NOT leave an orphan
    /// user message in the log; otherwise the next `chat()` projects the
    /// unconsumed message as dangling context.
    #[tokio::test]
    async fn failed_chat_leaves_no_orphan_user_message() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone());
        let id = mgr.create_session().await.unwrap();

        let failing = FailingLlm::new();
        let err = mgr.chat(&id, &failing, "忘记这句".to_string()).await;
        assert!(
            matches!(err, Err(SessionError::Llm(_))),
            "expected LLM failure"
        );

        // The user message must not have been persisted: the log holds only
        // the session metadata event, no UserMessage payload.
        let events = store.read(&id, "main", None).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e.payload, EventPayload::UserMessage { .. }))
                .count(),
            0,
            "failed chat() must not persist the user message"
        );

        // And a subsequent successful chat() must not surface the dropped text:
        // its context contains only the current user message, nothing lingering.
        let llm = MockLlm::new("回复");
        mgr.chat(&id, &llm, "这次成功".to_string()).await.unwrap();
        let received = llm.received().await;
        assert_eq!(
            received.len(),
            1,
            "the failing chat never reached a MockLlm"
        );
        assert_eq!(
            received[0].len(),
            1,
            "only the successful user message is in context"
        );
        assert_eq!(received[0][0].content, "这次成功");
    }

    /// Per-session cache eviction: `release_session_cache` frees a session's
    /// lazily-created memory entry so a long-lived manager does not hold it
    /// resident forever, while the session and its stored history survive. (The
    /// striped lock no longer lives in the manager — F-09 moved it into the
    /// store — so only the memory cache is evicted here.)
    #[tokio::test]
    async fn release_session_cache_evicts_lazy_state_but_keeps_session() {
        let store = Arc::new(MemoryEventStore::new());
        let mut mgr = EventSessionManager::new(store.clone());
        mgr.memory_factory = Some(Arc::new(|| {
            Arc::new(tokio::sync::Mutex::new(
                lc_memory::ConversationBufferMemory::new(),
            )) as Arc<tokio::sync::Mutex<dyn lc_memory::BaseMemory>>
        }));
        let id = mgr.create_session().await.unwrap();

        // First use lazily creates the per-session memory entry.
        assert!(mgr.session_memory(&id).await.is_some());
        assert_eq!(
            mgr.session_memories.lock().await.len(),
            1,
            "memory cache populated on first use"
        );

        // Eviction releases the resident entry and is idempotent.
        mgr.release_session_cache(&id).await;
        mgr.release_session_cache(&id).await;
        assert_eq!(
            mgr.session_memories.lock().await.len(),
            0,
            "memory cache released"
        );

        // The session survives — its stored history is still intact — and the next
        // use lazily recreates a fresh memory instance.
        assert!(
            mgr.history(&id).await.is_ok(),
            "history survives cache eviction"
        );
        assert!(mgr.session_memory(&id).await.is_some());
        assert_eq!(
            mgr.session_memories.lock().await.len(),
            1,
            "recreated lazily on next use"
        );
    }

    /// Auto-compaction: over the limit, a Snapshot is appended, the windowed
    /// context shrinks, and the summary preserves the dropped turns.
    #[tokio::test]
    async fn auto_compaction_appends_snapshot() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap());
        let id = mgr.create_session().await.unwrap();

        for t in 0..4 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        let events = store.read(&id, "main", None).await.unwrap();
        assert!(events.iter().any(|e| matches!(
            e.payload,
            EventPayload::Snapshot { compacted_turns, .. } if compacted_turns >= 1
        )));
        // Snapshot events do not create orphan tool results (invariant holds).
        assert_eq!(assert_no_orphan_tool_results(&events).unwrap(), 0);
    }

    /// H-bounded: after auto-compaction the summarized prefix is physically
    /// removed, so the event log stays bounded (not just context-bounded) —
    /// it holds only the kept recent turns plus snapshots, not every turn ever
    /// chatted (§3.1).
    #[tokio::test]
    async fn auto_compaction_prunes_compacted_prefix() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap());
        let id = mgr.create_session().await.unwrap();

        // 8 turns ≥ max_turns=2 triggers compaction on every chat past the 2nd.
        for t in 0..8 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        let events = store.read(&id, "main", None).await.unwrap();
        // Raw storage would be 8 turns * 2 events = 16+; a bounded log is well
        // under that (2 kept turns + snapshots).
        assert!(
            events.len() <= 8,
            "event log must stay bounded after compaction, got {} events",
            events.len()
        );
        // The very oldest content survives inside a snapshot summary...
        assert!(events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::Snapshot { summary, .. } if summary.contains("问题0")
        )));
        // ...but its raw events are gone (turn 0's user message was pruned).
        assert!(!events.iter().any(|e| matches!(
            &e.payload,
            EventPayload::UserMessage { content } if content == "问题0"
        )));
        // Ids remain append-order monotonic, so idempotent appends still hold.
        let ids: Vec<u64> = events.iter().map(|e| e.id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted, "ids stay monotonic after prefix pruning");
    }

    /// Memory whose save_context fails — proves §3.2: a failed memory save must
    /// NOT commit a log turn, otherwise a caller retry would append a duplicate.
    #[derive(Clone)]
    struct FailingMemory;
    #[async_trait]
    impl BaseMemory for FailingMemory {
        fn memory_variables(&self) -> Vec<&str> {
            vec!["history"]
        }
        async fn load_memory_variables(
            &self,
            _i: &HashMap<String, String>,
        ) -> Result<HashMap<String, serde_json::Value>, MemoryError> {
            Ok(HashMap::new())
        }
        async fn save_context(
            &mut self,
            _i: &HashMap<String, String>,
            _o: &HashMap<String, String>,
        ) -> Result<(), MemoryError> {
            Err(MemoryError::SaveError("boom".into()))
        }
        async fn clear(&mut self) -> Result<(), MemoryError> {
            Ok(())
        }
    }

    /// §3.2 regression: when save_context fails the event log must not contain
    /// the turn — so a retry does not recreate a duplicate conversation.
    #[tokio::test]
    async fn failed_save_context_commits_no_log_turn() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_memory(Arc::new(Mutex::new(FailingMemory)));
        let id = mgr.create_session().await.unwrap();

        let err = mgr.chat(&id, &llm, "会被丢弃吗".to_string()).await;
        assert!(
            matches!(err, Err(SessionError::Memory(_))),
            "a failing save_context must surface as a Memory error"
        );

        // No user/assistant payload was appended for the failed turn.
        let events = store.read(&id, "main", None).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(
                    e.payload,
                    EventPayload::UserMessage { .. } | EventPayload::AssistantMessage { .. }
                ))
                .count(),
            0,
            "failed save_context must not commit a log turn"
        );
    }

    /// Tool recording lands in the log as a paired call/result in one turn.
    #[tokio::test]
    async fn record_tool_use_pairs() {
        let mgr = manager();
        let id = mgr.create_session().await.unwrap();
        mgr.record_tool_use(&id, "search", serde_json::json!({"q": "x"}), "c1", "found")
            .await
            .unwrap();

        let events = mgr.store.read(&id, "main", None).await.unwrap();
        assert_eq!(assert_no_orphan_tool_results(&events).unwrap(), 0);
    }

    /// L12: recording a tool call into a session that was never created must error
    /// (NotFound), matching chat()/history() — it must not silently create an orphan
    /// tool log for a nonexistent session.
    #[tokio::test]
    async fn record_tool_use_nonexistent_session_errors() {
        let mgr = manager();
        let err = mgr
            .record_tool_use(
                "nope",
                "search",
                serde_json::json!({"q": "x"}),
                "c1",
                "found",
            )
            .await
            .unwrap_err();
        assert!(matches!(err, SessionError::NotFound(_)));
    }

    /// Forked sessions diverge independently (manager pinned to the branch).
    #[tokio::test]
    async fn forked_manager_diverges() {
        let llm = MockLlm::new("回复");
        let mgr = manager();
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "主干".to_string()).await.unwrap();

        let forked = mgr.fork_session(&id, "experiment", None).await.unwrap();
        forked.chat(&id, &llm, "分支".to_string()).await.unwrap();

        assert_eq!(mgr.history(&id).await.unwrap().len(), 2);
        assert_eq!(forked.history(&id).await.unwrap().len(), 4);
    }

    // ---- FA-140: branch-scoped memory on fork ------------------------------

    /// FA-140: a fork gets its own memory instance (keyed by `(session,
    /// branch)`), seeded from the forked log. Trunk turns must never enter the
    /// fork context and vice versa.
    #[tokio::test]
    async fn fork_gets_branch_scoped_memory_seeded_from_its_log() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let creations = Arc::new(AtomicUsize::new(0));
        let creations2 = creations.clone();
        let mgr = EventSessionManager::new(store.clone()).with_memory_factory(move || {
            creations2.fetch_add(1, Ordering::SeqCst);
            Arc::new(Mutex::new(lc_memory::ConversationBufferMemory::new()))
        });
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "主干问题".to_string()).await.unwrap();

        let forked = mgr.fork_session(&id, "experiment", None).await.unwrap();
        forked
            .chat(&id, &llm, "分支问题".to_string())
            .await
            .unwrap();
        mgr.chat(&id, &llm, "主干后续".to_string()).await.unwrap();

        // Trunk (main) and fork (experiment) each created their own instance.
        assert_eq!(
            creations.load(Ordering::SeqCst),
            2,
            "the fork must not reuse the trunk's memory instance"
        );

        let received = llm.received().await;
        assert_eq!(received.len(), 3);

        // The fork's first turn starts from the forked history it inherited.
        let fork_ctx: Vec<&str> = received[1].iter().map(|m| m.content.as_str()).collect();
        assert!(
            fork_ctx.iter().any(|c| c.contains("主干问题")),
            "fork memory must be seeded from the forked log: {fork_ctx:?}"
        );
        assert!(fork_ctx.iter().any(|c| c.contains("分支问题")));

        // The trunk never sees the fork-only turn.
        let trunk_ctx: Vec<&str> = received[2].iter().map(|m| m.content.as_str()).collect();
        assert!(
            !trunk_ctx.iter().any(|c| c.contains("分支问题")),
            "a fork turn must not leak into the trunk context: {trunk_ctx:?}"
        );
        assert!(trunk_ctx.iter().any(|c| c.contains("主干问题")));
    }

    /// FA-140: a fork cut at `until_id` seeds its memory only from the copied
    /// prefix — trunk turns beyond the cut never reach the fork's context.
    #[tokio::test]
    async fn fork_until_id_does_not_see_trunk_turns_beyond_the_cut() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone()).with_memory_factory(|| {
            Arc::new(Mutex::new(lc_memory::ConversationBufferMemory::new()))
        });
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "第一轮".to_string()).await.unwrap();
        mgr.chat(&id, &llm, "第二轮".to_string()).await.unwrap();

        // Cut after the first turn's assistant reply (metadata=1, user=2, ai=3).
        let events = store.read(&id, "main", None).await.unwrap();
        let cut = events
            .iter()
            .find(|e| {
                matches!(&e.payload, EventPayload::AssistantMessage { content } if content == "回复")
            })
            .map(|e| e.id)
            .expect("the first turn's reply exists");

        let forked = mgr
            .fork_session(&id, "experiment", Some(cut))
            .await
            .unwrap();
        forked
            .chat(&id, &llm, "分支问题".to_string())
            .await
            .unwrap();

        let received = llm.received().await;
        let fork_ctx: Vec<&str> = received[2].iter().map(|m| m.content.as_str()).collect();
        assert!(
            fork_ctx.iter().any(|c| c.contains("第一轮")),
            "the fork sees its copied prefix: {fork_ctx:?}"
        );
        assert!(
            !fork_ctx.iter().any(|c| c.contains("第二轮")),
            "the fork must not see trunk turns beyond until_id: {fork_ctx:?}"
        );
    }

    /// FA-140: the legacy shared `with_memory` instance cannot be branch-scoped,
    /// so forking such a session is rejected explicitly (and copies nothing).
    #[tokio::test]
    async fn fork_rejects_a_shared_memory_instance() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_memory(Arc::new(Mutex::new(RecordingMemory::new(""))));
        let id = mgr.create_session().await.unwrap();

        let err = mgr
            .fork_session(&id, "experiment", None)
            .await
            .err()
            .expect("forking a shared-memory session must be rejected");
        assert!(
            matches!(err, SessionError::Memory(ref msg) if msg.contains("Unsupported")),
            "got: {err:?}"
        );
        assert!(
            store
                .read(&id, "experiment", None)
                .await
                .unwrap()
                .is_empty(),
            "a rejected fork must not copy any events"
        );
    }

    /// FA-161: a fork seeded after compaction must carry the `Snapshot` summary
    /// into its memory. The event log always held the summary, but the fork's
    /// model reads memory, not the projection, so skipping snapshots hid the
    /// compacted history from it.
    #[tokio::test]
    async fn fork_memory_seeding_includes_compacted_summary() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap())
            .with_memory_factory(|| {
                Arc::new(Mutex::new(lc_memory::ConversationBufferMemory::new()))
            });
        let id = mgr.create_session().await.unwrap();
        // 4 turns under a budget of 2 compacts turns 0-1 into a Snapshot.
        for t in 0..4 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }
        let events = store.read(&id, "main", None).await.unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e.payload, EventPayload::Snapshot { .. })),
            "setup must produce a compaction snapshot"
        );

        let forked = mgr.fork_session(&id, "experiment", None).await.unwrap();
        forked
            .chat(&id, &llm, "分支问题".to_string())
            .await
            .unwrap();

        let received = llm.received().await;
        let fork_ctx: Vec<&str> = received
            .last()
            .unwrap()
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert!(
            fork_ctx
                .iter()
                .any(|c| c.contains("[context summary]") && c.contains("问题0")),
            "the fork's memory must include the compacted summary: {fork_ctx:?}"
        );
        assert!(
            fork_ctx.iter().any(|c| c.contains("问题3")),
            "the retained recent turns must still be seeded: {fork_ctx:?}"
        );
        assert!(fork_ctx.iter().any(|c| c.contains("分支问题")));
    }

    /// FA-140 residual: a memory that cannot keep the compacted summary must
    /// make the fork fail closed. Seeding only the retained turns would leave
    /// the branch's model without the prefix the event log says it inherited.
    #[tokio::test]
    async fn fork_fails_closed_when_memory_cannot_store_compacted_summary() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap())
            .with_memory_factory(|| Arc::new(Mutex::new(RecordingMemory::new(""))));
        let id = mgr.create_session().await.unwrap();
        for t in 0..4 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        let err = mgr
            .fork_session(&id, "experiment", None)
            .await
            .err()
            .expect("a fork whose memory cannot store the summary must fail");
        assert!(
            matches!(err, SessionError::Memory(ref msg) if msg.contains("set_compacted_summary")),
            "got: {err:?}"
        );
        assert!(
            store
                .read(&id, "experiment", None)
                .await
                .unwrap()
                .is_empty(),
            "the failed fork must roll back the copied destination branch"
        );
    }

    /// FA-162: when memory seeding fails after the destination branch was copied,
    /// the branch is rolled back. The caller gets an error and no half-created
    /// fork, and a retry is not blocked by an orphan destination branch.
    #[tokio::test]
    async fn fork_rolls_back_destination_branch_when_memory_seeding_fails() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let id = EventSessionManager::new(store.clone())
            .create_session()
            .await
            .unwrap();
        EventSessionManager::new(store.clone())
            .chat(&id, &llm, "问题".to_string())
            .await
            .unwrap();

        let failing = EventSessionManager::new(store.clone())
            .with_memory_factory(|| Arc::new(Mutex::new(FailingMemory)));
        let err = failing
            .fork_session(&id, "experiment", None)
            .await
            .err()
            .expect("seeding failure must surface");
        assert!(matches!(err, SessionError::Memory(_)), "got: {err:?}");
        assert!(
            store
                .read(&id, "experiment", None)
                .await
                .unwrap()
                .is_empty(),
            "the copied destination branch must be rolled back"
        );

        // A retry over the same store is not blocked by an orphan branch.
        let retry = EventSessionManager::new(store.clone()).with_memory_factory(|| {
            Arc::new(Mutex::new(lc_memory::ConversationBufferMemory::new()))
        });
        let forked = retry
            .fork_session(&id, "experiment", None)
            .await
            .expect("retry after rollback must succeed");
        assert_eq!(forked.history(&id).await.unwrap().len(), 2);
    }

    /// chat on a nonexistent session errors like the deprecated manager.
    #[tokio::test]
    async fn chat_nonexistent_errors() {
        let mgr = manager();
        let err = mgr
            .chat("nope", &MockLlm::new("x"), "hi".to_string())
            .await
            .unwrap_err();
        assert!(matches!(err, SessionError::NotFound(_)));
    }

    /// H-M1: a memory *factory* gives each session its own instance — distinct
    /// sessions never share (and thus never contaminate) each other's memory.
    #[tokio::test]
    async fn memory_factory_isolates_sessions() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let llm = MockLlm::new("ok");
        let creations = Arc::new(AtomicUsize::new(0));
        let creations2 = creations.clone();
        let mgr = manager().with_memory_factory(move || {
            creations2.fetch_add(1, Ordering::SeqCst);
            Arc::new(Mutex::new(RecordingMemory::new("")))
        });

        let a = mgr.create_session().await.unwrap();
        let b = mgr.create_session().await.unwrap();

        mgr.chat(&a, &llm, "A问题".to_string()).await.unwrap();
        mgr.chat(&b, &llm, "B问题".to_string()).await.unwrap();
        // Two distinct sessions -> two distinct memory instances.
        assert_eq!(creations.load(Ordering::SeqCst), 2);

        // A repeat turn on session A reuses A's own instance (not a third one).
        mgr.chat(&a, &llm, "A再问".to_string()).await.unwrap();
        assert_eq!(creations.load(Ordering::SeqCst), 2);
    }

    /// Checkpoint placeholder wiring compiles and is a no-op.
    #[tokio::test]
    async fn checkpoint_noop_wiring() {
        let cp = NoopCheckpoint;
        let mgr = manager();
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &MockLlm::new("r"), "hi".to_string())
            .await
            .unwrap();
        let events = mgr.store.read(&id, "main", None).await.unwrap();
        let p = project(&events).unwrap();
        cp.save(&id, "main", p.last_id, &p).await.unwrap();
        assert!(cp.latest(&id, "main").await.unwrap().is_none());
    }

    // ---- T2: tool activity in the windowed context -------------------------

    /// T2: a windowed context keeps tool activity. The window used to drop tool
    /// events, so a session whose agent had run `search` looked to the model as
    /// if nothing had ever been called.
    #[tokio::test]
    async fn windowed_context_keeps_tool_activity() {
        let llm = MockLlm::new("回复");
        let mgr = manager().with_max_context_turns(1);
        let id = mgr.create_session().await.unwrap();

        mgr.chat(&id, &llm, "第一句".to_string()).await.unwrap();
        mgr.record_tool_use(
            &id,
            "search_docs",
            serde_json::json!({"q": "x"}),
            "c1",
            "found it",
        )
        .await
        .unwrap();
        mgr.chat(&id, &llm, "第二句".to_string()).await.unwrap();

        let received = llm.received().await;
        let window = received.last().unwrap();
        let contents: Vec<&str> = window.iter().map(|m| m.content.as_str()).collect();
        assert!(
            contents.contains(&"[tool call] search_docs"),
            "the tool name must survive the window, got {contents:?}"
        );
        assert!(
            contents.iter().any(|c| c.starts_with("[tool result]")),
            "the observation must survive the window, got {contents:?}"
        );
    }

    // ---- T2: idle-session GC ----------------------------------------------

    /// Stamps an event with an explicit timestamp.
    fn at(mut e: SessionEvent, ts: i64) -> SessionEvent {
        e.ts = ts;
        e
    }

    /// Seeds `turns` completed turns into `store`, all timestamped `ts` ago.
    async fn seed_old_turns(
        store: &MemoryEventStore,
        id: &str,
        turns: u64,
        ts: i64,
        first_id: u64,
    ) {
        for t in 0..turns {
            store
                .append(&at(
                    SessionEvent::now(
                        first_id + t * 2,
                        id,
                        t,
                        "main",
                        EventPayload::UserMessage {
                            content: format!("问题{t}"),
                        },
                    ),
                    ts,
                ))
                .await
                .unwrap();
            store
                .append(&at(
                    SessionEvent::now(
                        first_id + t * 2 + 1,
                        id,
                        t,
                        "main",
                        EventPayload::AssistantMessage {
                            content: format!("回答{t}"),
                        },
                    ),
                    ts,
                ))
                .await
                .unwrap();
        }
    }

    /// T2: `gc()` reclaims an *idle* session — one whose turn count never
    /// crosses the count threshold, so `chat()`-driven compaction never fires
    /// and its events would otherwise stay in the log forever.
    #[tokio::test]
    async fn gc_reclaims_an_idle_session_by_age() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone()).with_auto_compaction(
            AutoCompaction::new(8)
                .unwrap()
                .with_max_age(Duration::from_secs(3600)),
        );
        let id = mgr.create_session().await.unwrap();
        let long_ago = chrono::Utc::now().timestamp_millis() - 10 * 24 * 3600 * 1000;
        seed_old_turns(&store, &id, 3, long_ago, 2).await;

        // 3 turns is far below max_turns = 8, so nothing was compacted yet...
        let before = store.read(&id, "main", None).await.unwrap();
        assert!(!before
            .iter()
            .any(|e| matches!(e.payload, EventPayload::Snapshot { .. })));

        // ...but the age bound makes every turn eligible.
        assert!(
            mgr.gc(&id).await.unwrap(),
            "gc must compact an idle session"
        );

        let after = store.read(&id, "main", None).await.unwrap();
        assert!(
            after
                .iter()
                .any(|e| matches!(&e.payload, EventPayload::Snapshot { summary, .. } if summary.contains("问题0"))),
            "the dropped turns must be preserved in the snapshot summary"
        );
        assert!(
            !after.iter().any(|e| matches!(&e.payload, EventPayload::UserMessage { content } if content == "问题0")),
            "the raw events of the summarized prefix must be pruned"
        );
        assert!(after.len() < before.len(), "the log must actually shrink");
    }

    /// Without an age bound, `gc()` leaves a low-turn session alone — the
    /// historical count-only behavior is unchanged.
    #[tokio::test]
    async fn gc_without_age_bound_keeps_a_low_turn_session() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(8).unwrap());
        let id = mgr.create_session().await.unwrap();
        let long_ago = chrono::Utc::now().timestamp_millis() - 10 * 24 * 3600 * 1000;
        seed_old_turns(&store, &id, 3, long_ago, 2).await;

        assert!(
            !mgr.gc(&id).await.unwrap(),
            "nothing to compact under max_turns"
        );
        // A count-triggered gc over the threshold does compact.
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(1).unwrap());
        assert!(mgr.gc(&id).await.unwrap());
    }

    /// `gc()` on a session that does not exist errors rather than creating one,
    /// and a manager with compaction disabled is a no-op.
    #[tokio::test]
    async fn gc_edge_cases() {
        let mgr = manager();
        assert!(matches!(
            mgr.gc("nope").await.unwrap_err(),
            SessionError::NotFound(_)
        ));

        let id = mgr.create_session().await.unwrap();
        // `create_session` only writes metadata; nothing to compact.
        assert!(!mgr.gc(&id).await.unwrap());

        // A manager with compaction disabled never reclaims anything.
        let mut disabled = EventSessionManager::new(Arc::new(MemoryEventStore::new()));
        disabled.auto_compaction = None;
        let id2 = disabled.create_session().await.unwrap();
        assert!(!disabled.gc(&id2).await.unwrap());
    }

    // ---- T2: durable checkpoint + recovery --------------------------------

    fn scratch_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lc-sessions-mgr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// T2 end-to-end: a snapshot written before a restart lets the next process
    /// recover the session by replaying only the tail — and the result is
    /// identical to projecting the whole log.
    #[tokio::test]
    async fn recover_session_uses_the_checkpoint_and_merges_the_tail() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let llm = MockLlm::new("回复");

        let id = {
            let mgr = EventSessionManager::new(store.clone())
                .with_checkpoint(Arc::new(FileCheckpoint::new(&dir)));
            let id = mgr.create_session().await.unwrap();
            mgr.chat(&id, &llm, "第一句".to_string()).await.unwrap();
            mgr.chat(&id, &llm, "第二句".to_string()).await.unwrap();
            assert!(
                mgr.save_checkpoint(&id).await.unwrap(),
                "a checkpoint is written"
            );
            // Two more turns land *after* the snapshot.
            mgr.chat(&id, &llm, "第三句".to_string()).await.unwrap();
            mgr.chat(&id, &llm, "第四句".to_string()).await.unwrap();
            id
        };

        // Restart: a fresh manager over the same store + checkpoint directory.
        let cp = Arc::new(FileCheckpoint::new(&dir));
        let mgr = EventSessionManager::new(store.clone()).with_checkpoint(cp.clone());
        let events = store.read(&id, "main", None).await.unwrap();
        let full = project(&events).unwrap();

        let (up_to_id, _) = cp.latest(&id, "main").await.unwrap().unwrap();
        assert!(
            up_to_id < full.last_id,
            "the snapshot must be behind the log, so recovery really replays a tail"
        );

        let recovered = mgr.recover_session(&id).await.unwrap();
        assert_eq!(
            recovered, full,
            "checkpoint + tail must equal the full projection"
        );
        assert_eq!(
            recovered.messages.len(),
            8,
            "4 turns = 4 user + 4 assistant messages"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Recovery without a checkpoint (or with one that has no snapshot yet) is a
    /// full replay — degraded, never wrong.
    #[tokio::test]
    async fn recover_session_falls_back_to_full_replay() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone());
        let llm = MockLlm::new("回复");
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "你好".to_string()).await.unwrap();

        let full = project(&store.read(&id, "main", None).await.unwrap()).unwrap();
        assert_eq!(mgr.recover_session(&id).await.unwrap(), full);

        // A checkpoint store with nothing in it behaves the same way.
        let dir = scratch_dir();
        let mgr = EventSessionManager::new(store.clone())
            .with_checkpoint(Arc::new(FileCheckpoint::new(&dir)));
        assert_eq!(mgr.recover_session(&id).await.unwrap(), full);

        assert!(matches!(
            mgr.recover_session("nope").await.unwrap_err(),
            SessionError::NotFound(_)
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A stale snapshot (the log was cleared out from under it) must not be
    /// trusted as a prefix — recovery falls back to replaying the log.
    #[tokio::test]
    async fn recover_session_ignores_a_snapshot_ahead_of_the_log() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let cp = Arc::new(FileCheckpoint::new(&dir));
        let mgr = EventSessionManager::new(store.clone()).with_checkpoint(cp.clone());
        let llm = MockLlm::new("回复");
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "你好".to_string()).await.unwrap();

        // A snapshot claiming an id the log does not reach (e.g. the log was
        // rebuilt): recovery must not silently return the stale prefix.
        let stale = project(&store.read(&id, "main", None).await.unwrap()).unwrap();
        cp.save(&id, "main", 9_999, &stale).await.unwrap();

        let full = project(&store.read(&id, "main", None).await.unwrap()).unwrap();
        assert_eq!(mgr.recover_session(&id).await.unwrap(), full);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// M-s1 regression: after a compaction rewrites the log (prunes the
    /// summarized prefix and appends a Snapshot marker), recovery must NOT trust
    /// the stale pre-compaction checkpoint base. The old code took the fast path
    /// (base + tail) and resurrected turns the compacted log had already
    /// summarized, so the recovered projection diverged from the live one. It
    /// must detect the compaction rewrite and degrade to a full replay.
    #[tokio::test]
    async fn recover_session_degrades_to_full_replay_after_compaction() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let llm = MockLlm::new("回复");
        let cp = Arc::new(FileCheckpoint::new(&dir));

        // Phase 1: a manager that does not compact yet, so the durable base is a
        // pre-compaction projection.
        let id = {
            let mgr = EventSessionManager::new(store.clone())
                .with_checkpoint(cp.clone())
                .with_auto_compaction(AutoCompaction::new(64).unwrap());
            let id = mgr.create_session().await.unwrap();
            for t in 0..3u32 {
                mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
            }
            assert!(mgr.save_checkpoint(&id).await.unwrap());
            id
        };
        let (up_to_id, _base) = cp.latest(&id, "main").await.unwrap().unwrap();

        // Phase 2: a fresh manager (a "restart") with aggressive compaction
        // rewrites the log. The phase-1 checkpoint base is left stale — it
        // predates the Snapshot markers appended here.
        let mgr = EventSessionManager::new(store.clone())
            .with_checkpoint(cp.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap());
        for t in 3..=9u32 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        let events = store.read(&id, "main", None).await.unwrap();
        // The precondition the fix keys off of: a compaction Snapshot landed
        // strictly after the stale checkpoint base.
        assert!(
            events
                .iter()
                .any(|e| { e.id > up_to_id && matches!(e.payload, EventPayload::Snapshot { .. }) }),
            "setup must leave a Snapshot after up_to_id={up_to_id}"
        );

        let full = project(&events).unwrap();
        let recovered = mgr.recover_session(&id).await.unwrap();
        assert_eq!(
            recovered, full,
            "recovery after a compaction rewrite must equal the full projection"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `save_checkpoint` is a no-op (not an error) when no store is attached,
    /// and errors for a session with no events once one is.
    #[tokio::test]
    async fn save_checkpoint_edge_cases() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone());
        assert!(mgr.checkpoint().is_none());

        // No store attached → `false` for any session, existing or not: there is
        // nowhere to write, so session existence is not even consulted.
        let id = mgr.create_session().await.unwrap();
        assert!(!mgr.save_checkpoint(&id).await.unwrap());
        assert!(!mgr.save_checkpoint("nope").await.unwrap());

        // With a store attached, a session with no events is NotFound.
        let mgr = EventSessionManager::new(store.clone())
            .with_checkpoint(Arc::new(FileCheckpoint::new(&dir)));
        assert!(mgr.checkpoint().is_some());
        assert!(mgr.save_checkpoint(&id).await.unwrap());
        assert!(matches!(
            mgr.save_checkpoint("nope").await.unwrap_err(),
            SessionError::NotFound(_)
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Deleting a session drops its snapshot too: otherwise the next recovery
    /// would resurrect the deleted session's history.
    #[tokio::test]
    async fn delete_session_drops_the_checkpoint() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let cp = Arc::new(FileCheckpoint::new(&dir));
        let mgr = EventSessionManager::new(store.clone()).with_checkpoint(cp.clone());
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &MockLlm::new("r"), "hi".to_string())
            .await
            .unwrap();
        mgr.save_checkpoint(&id).await.unwrap();
        assert!(cp.latest(&id, "main").await.unwrap().is_some());

        mgr.delete_session(&id).await.unwrap();
        assert!(
            cp.latest(&id, "main").await.unwrap().is_none(),
            "a deleted session must not leave a resurrectable snapshot"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A fork inherits the checkpoint store and keys snapshots by branch, so
    /// trunk and fork never overwrite each other's snapshot.
    #[tokio::test]
    async fn fork_checkpoints_are_branch_isolated() {
        let dir = scratch_dir();
        let store = Arc::new(MemoryEventStore::new());
        let cp = Arc::new(FileCheckpoint::new(&dir));
        let mgr = EventSessionManager::new(store.clone()).with_checkpoint(cp.clone());
        let llm = MockLlm::new("回复");
        let id = mgr.create_session().await.unwrap();
        mgr.chat(&id, &llm, "主干".to_string()).await.unwrap();

        let forked = mgr.fork_session(&id, "experiment", None).await.unwrap();
        assert!(forked.checkpoint().is_some(), "the fork inherits the store");
        forked.chat(&id, &llm, "分支".to_string()).await.unwrap();

        mgr.save_checkpoint(&id).await.unwrap();
        forked.save_checkpoint(&id).await.unwrap();

        let (main_id, main_p) = cp.latest(&id, "main").await.unwrap().unwrap();
        let (fork_id, fork_p) = cp.latest(&id, "experiment").await.unwrap().unwrap();
        assert_eq!(main_p.messages.len(), 2, "trunk snapshot is the trunk's");
        assert_eq!(fork_p.messages.len(), 4, "fork snapshot is the fork's");
        assert!(fork_id > main_id);

        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- M-s2: atomic turn append -------------------------------------------

    /// A store wrapper that counts how events are delivered — per-event `append`
    /// vs atomic `append_batch` — so a test can prove chat() commits the
    /// {user, assistant} turn in ONE atomic batch instead of two standalone
    /// appends.
    #[derive(Default)]
    struct CountingStore {
        inner: MemoryEventStore,
        appends: std::sync::atomic::AtomicUsize,
        append_batches: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl EventStore for CountingStore {
        async fn append(&self, event: &SessionEvent) -> Result<(), SessionError> {
            self.appends
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.append(event).await
        }
        async fn append_batch(&self, events: &[SessionEvent]) -> Result<(), SessionError> {
            self.append_batches
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.append_batch(events).await
        }
        async fn read(
            &self,
            session_id: &str,
            branch: &str,
            after: Option<u64>,
        ) -> Result<Vec<SessionEvent>, SessionError> {
            self.inner.read(session_id, branch, after).await
        }
        async fn read_turns_range(
            &self,
            session_id: &str,
            branch: &str,
            from_turn: u64,
            to_turn: u64,
        ) -> Result<Vec<SessionEvent>, SessionError> {
            self.inner
                .read_turns_range(session_id, branch, from_turn, to_turn)
                .await
        }
        async fn fork(
            &self,
            session_id: &str,
            src_branch: &str,
            dst_branch: &str,
            until_id: Option<u64>,
        ) -> Result<usize, SessionError> {
            self.inner
                .fork(session_id, src_branch, dst_branch, until_id)
                .await
        }
        async fn latest_id(&self, session_id: &str, branch: &str) -> Result<u64, SessionError> {
            self.inner.latest_id(session_id, branch).await
        }
        async fn clear_session(&self, session_id: &str) -> Result<(), SessionError> {
            self.inner.clear_session(session_id).await
        }
        async fn delete_before(
            &self,
            session_id: &str,
            branch: &str,
            before_id: u64,
        ) -> Result<(), SessionError> {
            self.inner
                .delete_before(session_id, branch, before_id)
                .await
        }
        fn session_lock(&self, session_id: &str, branch: &str) -> Arc<Mutex<()>> {
            self.inner.session_lock(session_id, branch)
        }

        fn session_wide_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
            self.inner.session_wide_lock(session_id)
        }

        // FA-06: forward the store-scoped pending-memory marker to the wrapped
        // `MemoryEventStore`, so managers sharing this wrapper really share it.
        async fn load_pending_memory_turn(
            &self,
            session_id: &str,
        ) -> Result<Option<crate::events::store::PendingMemoryTurn>, SessionError> {
            self.inner.load_pending_memory_turn(session_id).await
        }
        async fn save_pending_memory_turn(
            &self,
            session_id: &str,
            turn: &crate::events::store::PendingMemoryTurn,
        ) -> Result<(), SessionError> {
            self.inner.save_pending_memory_turn(session_id, turn).await
        }
        async fn clear_pending_memory_turn(&self, session_id: &str) -> Result<(), SessionError> {
            self.inner.clear_pending_memory_turn(session_id).await
        }
    }

    /// M-s2 regression: chat() must persist the {user, assistant} turn as ONE
    /// atomic `append_batch` (a single store write) — not two standalone
    /// `append`s — so a mid-write store failure cannot orphan a UserMessage
    /// with no reply. The pair still lands ordered and paired under one turn.
    #[tokio::test]
    async fn chat_appends_the_turn_as_one_atomic_batch() {
        let store = Arc::new(CountingStore::default());
        let mgr = EventSessionManager::new(store.clone());
        let id = mgr.create_session().await.unwrap();
        let llm = MockLlm::new("回复");

        let appends_before = store.appends.load(std::sync::atomic::Ordering::SeqCst);
        let batches_before = store
            .append_batches
            .load(std::sync::atomic::Ordering::SeqCst);

        mgr.chat(&id, &llm, "你好".to_string()).await.unwrap();

        assert_eq!(
            store
                .append_batches
                .load(std::sync::atomic::Ordering::SeqCst)
                - batches_before,
            1,
            "a turn must land as a single atomic append_batch"
        );
        assert_eq!(
            store.appends.load(std::sync::atomic::Ordering::SeqCst) - appends_before,
            0,
            "chat() must not fall back to two per-event append() calls"
        );

        // The pair still landed ordered and paired, sharing one turn_index with
        // consecutive (monotonic, idempotent) ids.
        let mut chat_events = store
            .inner
            .read(&id, "main", None)
            .await
            .unwrap()
            .into_iter()
            .filter(|e| {
                matches!(
                    e.payload,
                    EventPayload::UserMessage { .. } | EventPayload::AssistantMessage { .. }
                )
            });
        let u = chat_events.next().expect("a user message was appended");
        let a = chat_events
            .next()
            .expect("an assistant message was appended");
        assert!(
            chat_events.next().is_none(),
            "chat() must append exactly one {{user, assistant}} pair"
        );
        assert_eq!(
            (u.turn_index, a.turn_index),
            (0, 0),
            "user and assistant share the same turn_index"
        );
        assert_eq!(a.id, u.id + 1, "ids must stay consecutive");
        match (&u.payload, &a.payload) {
            (
                EventPayload::UserMessage { content },
                EventPayload::AssistantMessage { content: reply },
            ) => {
                assert_eq!((content.as_str(), reply.as_str()), ("你好", "回复"));
            }
            other => panic!("expected in-order user then assistant, got {other:?}"),
        }
    }

    // ---- F-11: a Snapshot must not occupy a turn-window slot ----------------

    /// F-11 regression: after auto-compaction appends a Snapshot to the log
    /// tail, a tight turn window must still include the newest *real* turn. The
    /// Snapshot used to be counted as the newest turn, which shoved the actual
    /// latest turn out of a `with_max_context_turns(1)` window, leaving only
    /// "[context summary]" for the model to reason with.
    #[tokio::test]
    async fn compaction_snapshot_does_not_evict_the_real_turn_from_the_window() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap())
            .with_max_context_turns(1);
        let id = mgr.create_session().await.unwrap();
        for t in 0..5 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        // Precondition: compaction really fired and left a Snapshot marker.
        let events = store.read(&id, "main", None).await.unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e.payload, EventPayload::Snapshot { .. })),
            "setup must produce a Snapshot"
        );

        // The last chat ("问题4") projects a window of the one previous real
        // turn plus the current message. The newest real turn must survive.
        let received = llm.received().await;
        let last = received.last().unwrap();
        let contents: Vec<&str> = last.iter().map(|m| m.content.as_str()).collect();
        assert!(
            contents.iter().any(|c| c.contains("问题3")),
            "the newest real turn (问题3's assistant reply turn) must stay in the window, got {contents:?}"
        );
        assert!(
            contents.iter().any(|c| c.contains("问题4")),
            "the current user message is present, got {contents:?}"
        );
        // The window must not collapse to just a summarized-context line.
        assert!(
            !contents.iter().all(|c| c.starts_with("[context summary]")),
            "window must still hold a real turn, got {contents:?}"
        );
    }

    /// FA-141: the compaction Snapshot is appended at the log tail but summarizes
    /// the *oldest* turns. The windowed context must place its summary before the
    /// retained turns it precedes (chronological order, no mid-conversation
    /// system message).
    #[tokio::test]
    async fn windowed_context_puts_the_summary_before_the_retained_turns() {
        let llm = MockLlm::new("回复");
        let store = Arc::new(MemoryEventStore::new());
        let mgr = EventSessionManager::new(store.clone())
            .with_auto_compaction(AutoCompaction::new(2).unwrap())
            .with_max_context_turns(1);
        let id = mgr.create_session().await.unwrap();
        for t in 0..5 {
            mgr.chat(&id, &llm, format!("问题{t}")).await.unwrap();
        }

        let received = llm.received().await;
        let last = received.last().unwrap();
        let contents: Vec<&str> = last.iter().map(|m| m.content.as_str()).collect();
        assert!(
            last[0].content.starts_with("[context summary]"),
            "the summary must lead the window, got {contents:?}"
        );
        assert!(
            contents.iter().any(|c| c.contains("问题3")),
            "the retained recent turn follows the summary, got {contents:?}"
        );
        assert_eq!(
            last.last().unwrap().content,
            "问题4",
            "the current user message is last, got {contents:?}"
        );
    }

    // ---- F-10: a failed log append + retry must not duplicate memory --------

    /// F-10: a store whose `append_batch` fails once (injected), then succeeds.
    #[derive(Default)]
    struct FlakyStore {
        inner: MemoryEventStore,
        fail_next_batch: std::sync::atomic::AtomicBool,
    }
    impl FlakyStore {
        fn fail_next_append_batch(&self) {
            self.fail_next_batch
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    #[async_trait]
    impl EventStore for FlakyStore {
        async fn append(&self, event: &SessionEvent) -> Result<(), SessionError> {
            self.inner.append(event).await
        }
        async fn append_batch(&self, events: &[SessionEvent]) -> Result<(), SessionError> {
            if self
                .fail_next_batch
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(SessionError::StoreError(
                    "injected append_batch failure".to_string(),
                ));
            }
            self.inner.append_batch(events).await
        }
        async fn read(
            &self,
            session_id: &str,
            branch: &str,
            after: Option<u64>,
        ) -> Result<Vec<SessionEvent>, SessionError> {
            self.inner.read(session_id, branch, after).await
        }
        async fn read_turns_range(
            &self,
            session_id: &str,
            branch: &str,
            from_turn: u64,
            to_turn: u64,
        ) -> Result<Vec<SessionEvent>, SessionError> {
            self.inner
                .read_turns_range(session_id, branch, from_turn, to_turn)
                .await
        }
        async fn fork(
            &self,
            session_id: &str,
            src_branch: &str,
            dst_branch: &str,
            until_id: Option<u64>,
        ) -> Result<usize, SessionError> {
            self.inner
                .fork(session_id, src_branch, dst_branch, until_id)
                .await
        }
        async fn latest_id(&self, session_id: &str, branch: &str) -> Result<u64, SessionError> {
            self.inner.latest_id(session_id, branch).await
        }
        async fn clear_session(&self, session_id: &str) -> Result<(), SessionError> {
            self.inner.clear_session(session_id).await
        }
        async fn delete_before(
            &self,
            session_id: &str,
            branch: &str,
            before_id: u64,
        ) -> Result<(), SessionError> {
            self.inner
                .delete_before(session_id, branch, before_id)
                .await
        }
        fn session_lock(&self, session_id: &str, branch: &str) -> Arc<Mutex<()>> {
            self.inner.session_lock(session_id, branch)
        }

        fn session_wide_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
            self.inner.session_wide_lock(session_id)
        }

        // FA-06: forward the store-scoped pending-memory marker to the wrapped
        // `MemoryEventStore`, so managers sharing this wrapper really share it.
        async fn load_pending_memory_turn(
            &self,
            session_id: &str,
        ) -> Result<Option<crate::events::store::PendingMemoryTurn>, SessionError> {
            self.inner.load_pending_memory_turn(session_id).await
        }
        async fn save_pending_memory_turn(
            &self,
            session_id: &str,
            turn: &crate::events::store::PendingMemoryTurn,
        ) -> Result<(), SessionError> {
            self.inner.save_pending_memory_turn(session_id, turn).await
        }
        async fn clear_pending_memory_turn(&self, session_id: &str) -> Result<(), SessionError> {
            self.inner.clear_pending_memory_turn(session_id).await
        }
    }

    /// F-10 regression: when the durable log append fails after memory has
    /// already committed the turn, a retry of the same turn must add the turn to
    /// memory (and the log) exactly once — the sentence must not land twice.
    #[tokio::test]
    async fn failed_append_then_retry_does_not_duplicate_the_memory_turn() {
        let llm = MockLlm::new("answer");
        let store = Arc::new(FlakyStore::default());
        let rec = Arc::new(Mutex::new(RecordingMemory::new("")));
        let mgr = EventSessionManager::new(store.clone()).with_memory(rec.clone());
        let id = mgr.create_session().await.unwrap();

        // A second manager on a copied branch (what a fork manager is). FA-140
        // rejects `fork_session` for a shared `with_memory` instance, so copy the
        // branch at the store level; the pending-memory marker is store-scoped.
        store.fork(&id, "main", "other", None).await.unwrap();
        let fork = EventSessionManager::new(store.clone()).with_branch("other");
        // First attempt: memory commits, but the log append fails.
        store.fail_next_append_batch();
        let err = mgr.chat(&id, &llm, "question".to_string()).await;
        assert!(
            matches!(err, Err(SessionError::StoreError(_))),
            "the injected append failure must surface"
        );

        mgr.release_session_cache(&id).await;
        assert!(fork.chat(&id, &llm, "question".to_string()).await.is_err());
        // Retry the same turn: the memory save is deduped, the log append lands.
        mgr.chat(&id, &llm, "question".to_string())
            .await
            .expect("the retry succeeds");

        // The sentence landed in memory exactly once (not twice)...
        let saved = rec.lock().await.saved.lock().await.clone();
        assert_eq!(saved.len(), 1, "retry must not duplicate the memory turn");
        assert_eq!(saved[0], ("question".into(), "answer".into()));

        // ...and in the durable log exactly once too.
        let events = store.inner.read(&id, "main", None).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(
                    &e.payload,
                    EventPayload::UserMessage { content } if content == "question"
                ))
                .count(),
            1,
            "the log must hold one copy of the turn"
        );
    }

    /// FA-06: the pending-memory marker is store-scoped, so a retry sent to a
    /// *different* manager over the same store dedupes the memory save too. The
    /// historical manager-field marker would be invisible to `mgr_b`, which
    /// would run the model and save the turn a second time.
    #[tokio::test]
    async fn retry_on_another_manager_dedupes_the_memory_turn() {
        let llm = MockLlm::new("answer");
        let store = Arc::new(FlakyStore::default());
        let rec = Arc::new(Mutex::new(RecordingMemory::new("")));
        let mgr_a = EventSessionManager::new(store.clone()).with_memory(rec.clone());
        let id = mgr_a.create_session().await.unwrap();
        let mgr_b = EventSessionManager::new(store.clone()).with_memory(rec.clone());

        // Attempt on A: memory commits, log append fails.
        store.fail_next_append_batch();
        assert!(mgr_a.chat(&id, &llm, "question".to_string()).await.is_err());

        // Retry the same turn on a *different* manager over the same store.
        mgr_b
            .chat(&id, &llm, "question".to_string())
            .await
            .expect("retry on another manager succeeds");

        let saved = rec.lock().await.saved.lock().await.clone();
        assert_eq!(
            saved.len(),
            1,
            "a retry on another manager must not duplicate the memory turn"
        );
        assert_eq!(saved[0], ("question".into(), "answer".into()));
    }

    // ---- F-09: store-scoped locks serialise independent managers ------------
    /// F-09: two independently-constructed managers over the SAME store resolve
    /// to the same per-session lock, so holding one manager's lock blocks the
    /// other — they cannot race the same log and lose a turn. This is the
    /// deterministic version of the concurrency guarantee (proves sharing, not
    /// just "usually serializes").
    #[tokio::test]
    async fn two_managers_share_the_same_striped_lock() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr_a = EventSessionManager::new(store.clone());
        let id = mgr_a.create_session().await.unwrap();
        let mgr_b = EventSessionManager::new(store.clone());

        // While A holds the session's lock, B's lock on the same session must be
        // held too — both names resolve to ONE underlying store-scoped lock.
        let lock_a = mgr_a.session_lock(&id).await;
        let _guard_a = lock_a.lock().await;
        let lock_b = mgr_b.session_lock(&id).await;
        assert!(
            lock_b.try_lock().is_err(),
            "B's lock must be held while A is in the critical section (locks not shared across managers)"
        );
        drop(_guard_a);
        // A released → B can now acquire the very same lock (they are one object).
        let _guard_b = lock_b.try_lock().expect("A released the shared lock");
    }

    /// F-09: two managers concurrently chatting the same session must not lose
    /// either turn — previously both computed the same next_id and the
    /// idempotent append silently dropped one. Store-scoped locks serialise the
    /// turns, so both user messages survive.
    #[tokio::test]
    async fn concurrent_chat_across_two_managers_loses_no_turn() {
        let llm0 = MockLlm::new("r0");
        let llm1 = MockLlm::new("r1");
        let store = Arc::new(MemoryEventStore::new());
        let id = {
            let mgr = EventSessionManager::new(store.clone());
            mgr.create_session().await.unwrap()
        };
        let mgr_a = EventSessionManager::new(store.clone());
        let mgr_b = EventSessionManager::new(store.clone());
        let ida = id.clone();
        let idb = id.clone();
        let ta =
            tokio::spawn(
                async move { mgr_a.chat(&ida, &llm0, "并发A".to_string()).await.unwrap() },
            );
        let tb =
            tokio::spawn(
                async move { mgr_b.chat(&idb, &llm1, "并发B".to_string()).await.unwrap() },
            );
        let (ra, rb) = tokio::join!(ta, tb);
        ra.unwrap();
        rb.unwrap();

        // Both user messages must survive — the shared lock prevents the id
        // collision that would silently drop one turn.
        let events = store.read(&id, "main", None).await.unwrap();
        let users: Vec<&str> = events
            .iter()
            .filter_map(|e| match &e.payload {
                EventPayload::UserMessage { content } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            users.contains(&"并发A"),
            "turn A must survive under concurrency, got {users:?}"
        );
        assert!(
            users.contains(&"并发B"),
            "turn B must survive under concurrency, got {users:?}"
        );
        assert_eq!(
            users.len(),
            2,
            "no turn may be lost under concurrency, got {users:?}"
        );
    }

    /// LLM that blocks the first chat, creating an in-flight-turn window.
    struct BlockingLlm {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        block_next: std::sync::atomic::AtomicBool,
    }

    #[async_trait]
    impl Runnable<Vec<Message>, LLMResult> for BlockingLlm {
        type Error = MockError;

        async fn invoke(
            &self,
            _input: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            if self
                .block_next
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                self.entered.notify_one();
                self.release.notified().await;
            }
            Ok(LLMResult {
                content: "reply".to_string(),
                model: "blocking".to_string(),
                token_usage: None,
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }
    }

    impl BaseLanguageModel<Vec<Message>, LLMResult> for BlockingLlm {
        fn model_name(&self) -> &str {
            "blocking"
        }
        fn get_num_tokens(&self, text: &str) -> usize {
            text.len()
        }
        fn with_temperature(self, _t: f32) -> Self {
            self
        }
        fn with_max_tokens(self, _m: usize) -> Self {
            self
        }
    }

    #[async_trait]
    impl BaseChatModel for BlockingLlm {
        async fn chat(
            &self,
            messages: Vec<Message>,
            config: Option<RunnableConfig>,
        ) -> Result<LLMResult, Self::Error> {
            self.invoke(messages, config).await
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
            _config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
        {
            unimplemented!("stream not exercised here")
        }
    }

    /// Deleting a session must wait for an in-flight chat; otherwise the chat
    /// appends its turn after the deletion and resurrects the session.
    #[tokio::test]
    async fn delete_session_waits_for_an_inflight_chat() {
        let mgr = Arc::new(manager());
        let id = mgr.create_session().await.unwrap();
        let llm = Arc::new(BlockingLlm {
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            block_next: std::sync::atomic::AtomicBool::new(true),
        });

        let chatting = {
            let mgr = mgr.clone();
            let llm = llm.clone();
            let id = id.clone();
            tokio::spawn(async move { mgr.chat(&id, llm.as_ref(), "hi".to_string()).await })
        };
        llm.entered.notified().await;

        let deleting = {
            let mgr = mgr.clone();
            let id = id.clone();
            tokio::spawn(async move { mgr.delete_session(&id).await })
        };
        // Give the deletion a chance to reach the session lock while the chat
        // is still paused inside the LLM call.
        tokio::task::yield_now().await;

        llm.release.notify_one();
        chatting.await.unwrap().unwrap();
        deleting.await.unwrap().unwrap();

        assert!(
            mgr.history(&id).await.is_err(),
            "a deleted session must not be resurrected by the in-flight chat"
        );
    }

    /// Deletion clears every branch, so it must also wait for turns in flight on
    /// a forked branch (whose lock key differs from the main branch).
    #[tokio::test]
    async fn delete_session_waits_for_inflight_chats_on_other_branches() {
        let store = Arc::new(MemoryEventStore::new());
        let mgr = Arc::new(EventSessionManager::new(store.clone()));
        let id = mgr.create_session().await.unwrap();
        let forked = Arc::new(mgr.fork_session(&id, "experiment", None).await.unwrap());

        let llm = Arc::new(BlockingLlm {
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            block_next: std::sync::atomic::AtomicBool::new(true),
        });
        let chatting = {
            let forked = forked.clone();
            let llm = llm.clone();
            let id = id.clone();
            tokio::spawn(async move {
                forked
                    .chat(&id, llm.as_ref(), "forked hi".to_string())
                    .await
            })
        };
        llm.entered.notified().await;

        let deleting = {
            let mgr = mgr.clone();
            let id = id.clone();
            tokio::spawn(async move { mgr.delete_session(&id).await })
        };
        tokio::task::yield_now().await;

        llm.release.notify_one();
        chatting.await.unwrap().unwrap();
        deleting.await.unwrap().unwrap();

        assert!(
            store
                .read(&id, "experiment", None)
                .await
                .unwrap()
                .is_empty(),
            "the forked branch must not be resurrected by the in-flight turn"
        );
        assert!(store.read(&id, "main", None).await.unwrap().is_empty());
    }
}
