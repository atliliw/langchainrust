//! Event store trait and the in-memory implementation (0.22.0 S4.2/S4.7).
//!
//! Idempotency contract: `append` with a `(session_id, branch, id)` key that
//! already exists is a **no-op success**, not an error — crash replays never
//! duplicate events.

use async_trait::async_trait;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::sync::Arc;

use super::model::SessionEvent;
use crate::store::SessionError;

/// FA-06 / F-10: marker for one chat turn whose memory save already landed but
/// whose event-log append has not been acknowledged yet.
///
/// It lives on the store (not the manager) so two managers over the same store
/// share retry dedupe. The identity is `(branch, input, output)`: a retry that
/// reproduces the same turn skips the redundant memory save. Process-restart
/// survival depends on the store (see [`EventStore::load_pending_memory_turn`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PendingMemoryTurn {
    /// Branch the in-flight turn belongs to.
    pub branch: String,
    /// The user input of the turn.
    pub input: String,
    /// The assistant output already saved to memory.
    pub output: String,
}

pub(super) const MANAGED_TURN_MARKER: &str = "lc.managed_turn";

pub(super) fn retain_managed_turn_marker(event: &SessionEvent, before_id: u64) -> bool {
    before_id != u64::MAX
        && matches!(&event.payload, super::model::EventPayload::Metadata { key, .. } if key == MANAGED_TURN_MARKER)
}

/// Append-only event storage. Keys are `(session_id, branch, id)`.
#[async_trait]
pub trait EventStore: Send + Sync {
    /// Holds session-wide exclusion for one manager operation. File-backed
    /// implementations can additionally coordinate with other processes. The
    /// default uses `session_wide_lock` and therefore requires implementors to
    /// return the same lock for callers that share a store.
    async fn lock_session_operation(
        &self,
        session_id: &str,
    ) -> Result<Box<dyn Send>, SessionError> {
        Ok(Box::new(
            self.session_wide_lock(session_id).lock_owned().await,
        ))
    }
    /// Appends one event. Idempotent on `(session_id, branch, id)`.
    async fn append(&self, event: &SessionEvent) -> Result<(), SessionError>;

    /// Appends a batch (atomicity per store implementation; the in-memory
    /// store is atomic under its lock).
    ///
    /// FA-22: the file-backed implementation writes a multi-event batch as one
    /// JSONL line so a torn write is ignored as a whole instead of exposing
    /// only the first half of a turn.
    async fn append_batch(&self, events: &[SessionEvent]) -> Result<(), SessionError>;

    /// FA-06 / F-10: reads the pending-memory marker for `session_id`.
    ///
    /// The marker is set after a turn's memory save and cleared once the event
    /// batch commits. Hosting it on the store (rather than a manager field)
    /// means independently-constructed managers over the same store share the
    /// dedupe decision instead of each saving the same retried turn to memory.
    ///
    /// The default returns `None` (third-party stores keep the historical
    /// behavior: retry dedupe is manager-local/absent). [`MemoryEventStore`]
    /// shares it across managers in this process; [`super::FileEventStore`]
    /// persists it to disk so it also survives a process restart.
    async fn load_pending_memory_turn(
        &self,
        _session_id: &str,
    ) -> Result<Option<PendingMemoryTurn>, SessionError> {
        Ok(None)
    }

    /// FA-06 / F-10: records the pending-memory marker. The default is a no-op.
    async fn save_pending_memory_turn(
        &self,
        _session_id: &str,
        _turn: &PendingMemoryTurn,
    ) -> Result<(), SessionError> {
        Ok(())
    }

    /// FA-06 / F-10: clears the pending-memory marker (the event batch
    /// committed). The default is a no-op; implementations treat absence as
    /// success.
    async fn clear_pending_memory_turn(&self, _session_id: &str) -> Result<(), SessionError> {
        Ok(())
    }

    /// Reads events of one branch with `id > after`, id-ascending.
    /// `after = None` reads from the beginning.
    async fn read(
        &self,
        session_id: &str,
        branch: &str,
        after: Option<u64>,
    ) -> Result<Vec<SessionEvent>, SessionError>;

    /// Field-based range query (0.27.0 L252): returns the events on a branch
    /// whose `turn_index` is within `[from, to]` (inclusive), id-ascending.
    /// Unlike `read` (which walks by event id) this addresses the log *by turn*:
    /// a caller slicing out a window of conversation history does not need to
    /// know the event ids that delimit each turn.
    async fn read_turns_range(
        &self,
        session_id: &str,
        branch: &str,
        from_turn: u64,
        to_turn: u64,
    ) -> Result<Vec<SessionEvent>, SessionError>;

    /// Copies all events of `src_branch` with `id <= until_id` (None = all)
    /// into `dst_branch`, preserving ids and order. Returns the count copied.
    async fn fork(
        &self,
        session_id: &str,
        src_branch: &str,
        dst_branch: &str,
        until_id: Option<u64>,
    ) -> Result<usize, SessionError>;

    /// Highest event id on a branch (0 when the branch is empty) — callers
    /// derive the next id from it, which is what makes `append` idempotent.
    async fn latest_id(&self, session_id: &str, branch: &str) -> Result<u64, SessionError>;

    /// E1/H-s1: deletes every event belonging to `session_id` (all branches).
    /// Used by session teardown; after this, a re-created session starts with
    /// an empty log rather than inheriting stale history.
    async fn clear_session(&self, session_id: &str) -> Result<(), SessionError>;

    /// H-bounded: physically removes events of one branch with `id < before_id`
    /// (a prefix pruned after compaction). This is what makes compaction
    /// *reclaim* storage instead of only bounding the LLM context (§3.1):
    /// a compacted `Snapshot` is the deterministic, durable replacement for the
    /// turns it summarizes, so those old events can be dropped. Higher ids are
    /// untouched, so `latest_id`/`next_id` stay monotonic and idempotent appends
    /// hold. It is a no-op when `before_id == 0`.
    async fn delete_before(
        &self,
        session_id: &str,
        branch: &str,
        before_id: u64,
    ) -> Result<(), SessionError>;

    /// FA-162: deletes every event on one branch, leaving other branches (and
    /// the session's pending-memory marker) untouched. Used to roll back a
    /// fork whose destination branch was copied but whose memory seeding failed,
    /// so a retry is not blocked by an orphan destination.
    ///
    /// The default routes through [`EventStore::delete_before`] with
    /// `u64::MAX`, which is a no-op for an already-empty branch. Stores with a
    /// cheaper range-delete can override it.
    async fn clear_branch(&self, session_id: &str, branch: &str) -> Result<(), SessionError> {
        self.delete_before(session_id, branch, u64::MAX).await
    }

    /// F-09: returns the striped lock that serializes one manager's
    /// `chat()`/`record_tool_use()` sequence for a `(session_id, branch)` log.
    ///
    /// A store-backed implementation returns the *same* lock to every caller,
    /// so two independently-constructed managers over the same store (e.g. one
    /// per request or restart) mutually exclude each other instead of racing
    /// the same log — a race makes two `chat()` compute the same `next_id`,
    /// and the idempotent append silently drops the losing turn (data loss).
    /// The default returns a fresh lock per call (no cross-manager
    /// serialization); third-party stores opt into sharing by overriding.
    fn session_lock(&self, _session_id: &str, _branch: &str) -> Arc<tokio::sync::Mutex<()>> {
        Arc::new(tokio::sync::Mutex::new(()))
    }

    /// Lock that serializes **every branch** of a session.
    ///
    /// `chat()`, `record_tool_use()` and `gc()` take it first and then their
    /// branch lock (this order everywhere). `delete_session()` and
    /// `fork_session()` take it alone while rewriting the whole session —
    /// deleting clears *all* branches, so locking only the current branch would
    /// let an in-flight turn on another branch append after the deletion.
    /// Store-backed implementations share one lock per session across every
    /// manager over that store; the default returns a fresh lock per call (no
    /// cross-caller exclusion).
    fn session_wide_lock(&self, _session_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        Arc::new(tokio::sync::Mutex::new(()))
    }
}

/// In-memory [`EventStore`] — tests and single-process scenarios.
///
/// A `BTreeMap` keyed by `(session_id, branch, id)` gives ordered reads and
/// O(log n) idempotency checks. A single `tokio::Mutex` keeps
/// `append_batch`/`fork` atomic under concurrency.
pub struct MemoryEventStore {
    events: tokio::sync::Mutex<BTreeMap<(String, String, u64), SessionEvent>>,
    /// F-09: striped locks shared by *every* caller over this store, keyed by
    /// `(session_id, branch)`. Because the table lives here (not in each
    /// manager), two independently-constructed `EventSessionManager`s over the
    /// same store serialize their `chat()` sequences — see the trait doc.
    #[allow(clippy::type_complexity)]
    // `(String,String)` key → lock handle; read-only by clippy
    session_locks: std::sync::Mutex<HashMap<(String, String), Arc<tokio::sync::Mutex<()>>>>,
    /// Whole-session locks (branch-independent): delete/fork exclude in-flight
    /// turns on every branch, while chats hold their branch lock.
    session_wide_locks: std::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// FA-06 / F-10: pending-memory markers shared by every manager over this
    /// store (the historical manager-local map could not dedupe a retry sent to
    /// a different manager instance).
    pending_memory_turns: std::sync::Mutex<HashMap<String, PendingMemoryTurn>>,
}

impl MemoryEventStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self {
            events: tokio::sync::Mutex::new(BTreeMap::new()),
            session_locks: std::sync::Mutex::new(HashMap::new()),
            session_wide_locks: std::sync::Mutex::new(HashMap::new()),
            pending_memory_turns: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Number of events across all sessions/branches.
    pub async fn len(&self) -> usize {
        self.events.lock().await.len()
    }

    /// Whether the store holds no events.
    pub async fn is_empty(&self) -> bool {
        self.events.lock().await.is_empty()
    }
}

impl Default for MemoryEventStore {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MemoryEventStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryEventStore").finish_non_exhaustive()
    }
}

fn key_of(e: &SessionEvent) -> (String, String, u64) {
    (e.session_id.clone(), e.branch.clone(), e.id)
}

#[async_trait]
impl EventStore for MemoryEventStore {
    async fn append(&self, event: &SessionEvent) -> Result<(), SessionError> {
        let mut events = self.events.lock().await;
        // Idempotency: existing (session, branch, id) is a no-op success so a
        // crash between "persist" and "ack" can be replayed safely.
        events.entry(key_of(event)).or_insert_with(|| event.clone());
        Ok(())
    }

    async fn append_batch(&self, batch: &[SessionEvent]) -> Result<(), SessionError> {
        let mut events = self.events.lock().await;
        for event in batch {
            events.entry(key_of(event)).or_insert_with(|| event.clone());
        }
        Ok(())
    }

    async fn read(
        &self,
        session_id: &str,
        branch: &str,
        after: Option<u64>,
    ) -> Result<Vec<SessionEvent>, SessionError> {
        let events = self.events.lock().await;
        Ok(events
            .range(
                (
                    session_id.to_string(),
                    branch.to_string(),
                    after.unwrap_or(0) + 1,
                )..=(session_id.to_string(), branch.to_string(), u64::MAX),
            )
            // A (session, branch) prefix ends where the session/branch name
            // stops matching; the upper bound trick above would also catch
            // other branches of the same session with lexicographically
            // larger names, so filter explicitly.
            .filter(|((s, b, _), _)| s == session_id && b == branch)
            .map(|(_, e)| e.clone())
            .collect())
    }

    async fn read_turns_range(
        &self,
        session_id: &str,
        branch: &str,
        from_turn: u64,
        to_turn: u64,
    ) -> Result<Vec<SessionEvent>, SessionError> {
        let events = self.events.lock().await;
        Ok(events
            .range(
                (session_id.to_string(), branch.to_string(), 0)
                    ..=(session_id.to_string(), branch.to_string(), u64::MAX),
            )
            .filter(|((s, b, _), _)| s == session_id && b == branch)
            .map(|(_, e)| e)
            .filter(|e| e.turn_index >= from_turn && e.turn_index <= to_turn)
            .cloned()
            .collect())
    }

    async fn fork(
        &self,
        session_id: &str,
        src_branch: &str,
        dst_branch: &str,
        until_id: Option<u64>,
    ) -> Result<usize, SessionError> {
        let mut events = self.events.lock().await;
        let src: Vec<SessionEvent> = events
            .range(
                (session_id.to_string(), src_branch.to_string(), 0)
                    ..=(session_id.to_string(), src_branch.to_string(), u64::MAX),
            )
            .filter(|((s, b, _), _)| s == session_id && b == src_branch)
            .map(|(_, e)| e.clone())
            .collect();
        let mut copied = 0usize;
        for mut e in src {
            if let Some(until) = until_id {
                if e.id > until {
                    break;
                }
            }
            e.branch = dst_branch.to_string();
            let k = key_of(&e);
            if events.insert(k, e.clone()).is_none() {
                copied += 1;
            }
        }
        Ok(copied)
    }

    async fn latest_id(&self, session_id: &str, branch: &str) -> Result<u64, SessionError> {
        let events = self.events.lock().await;
        Ok(events
            .range(
                (session_id.to_string(), branch.to_string(), 0)
                    ..=(session_id.to_string(), branch.to_string(), u64::MAX),
            )
            .filter(|((s, b, _), _)| s == session_id && b == branch)
            .map(|((_, _, id), _)| *id)
            .next_back()
            .unwrap_or(0))
    }

    async fn clear_session(&self, session_id: &str) -> Result<(), SessionError> {
        let mut events = self.events.lock().await;
        // Collect affected keys first: BTreeMap keys are borrowed during
        // iteration, but removal needs an owned key.
        let keys: Vec<(String, String, u64)> = events
            .keys()
            .filter(|(s, _, _)| s == session_id)
            .cloned()
            .collect();
        for k in keys {
            events.remove(&k);
        }
        // Session teardown also drops its striped locks; the maps otherwise
        // grew one entry per session for the lifetime of the process.
        {
            let mut locks = self.session_locks.lock().unwrap_or_else(|e| e.into_inner());
            locks.retain(|(session, _), _| session.as_str() != session_id);
        }
        {
            let mut wide = self
                .session_wide_locks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            wide.remove(session_id);
        }
        // FA-06: the pending-memory marker must not outlive the session.
        self.pending_memory_turns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id);
        Ok(())
    }

    async fn load_pending_memory_turn(
        &self,
        session_id: &str,
    ) -> Result<Option<PendingMemoryTurn>, SessionError> {
        Ok(self
            .pending_memory_turns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session_id)
            .cloned())
    }

    async fn save_pending_memory_turn(
        &self,
        session_id: &str,
        turn: &PendingMemoryTurn,
    ) -> Result<(), SessionError> {
        self.pending_memory_turns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(session_id.to_string(), turn.clone());
        Ok(())
    }

    async fn clear_pending_memory_turn(&self, session_id: &str) -> Result<(), SessionError> {
        self.pending_memory_turns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id);
        Ok(())
    }

    async fn delete_before(
        &self,
        session_id: &str,
        branch: &str,
        before_id: u64,
    ) -> Result<(), SessionError> {
        // Id 0 prunes nothing (no event has `id < 0`).
        if before_id == 0 {
            return Ok(());
        }
        let mut events = self.events.lock().await;
        let upper = before_id - 1;
        // Collect owned keys first: BTreeMap keys are borrowed during
        // iteration, but removal needs an owned key.
        let keys: Vec<(String, String, u64)> = events
            .range(
                (session_id.to_string(), branch.to_string(), 0)
                    ..=(session_id.to_string(), branch.to_string(), upper),
            )
            .filter(|((s, b, _), event)| {
                s == session_id && b == branch && !retain_managed_turn_marker(event, before_id)
            })
            .map(|((s, b, id), _)| (s.clone(), b.clone(), *id))
            .collect();
        for k in keys {
            events.remove(&k);
        }
        Ok(())
    }

    fn session_lock(&self, session_id: &str, branch: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut map = self.session_locks.lock().unwrap_or_else(|e| e.into_inner());
        map.entry((session_id.to_string(), branch.to_string()))
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn session_wide_lock(&self, session_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut map = self
            .session_wide_locks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::model::EventPayload;

    fn ev(id: u64, turn: u64, payload: EventPayload) -> SessionEvent {
        SessionEvent::now(id, "s1", turn, "main", payload)
    }

    /// T1 append_read_roundtrip: read returns events id-ascending, equal content.
    #[tokio::test]
    async fn t1_append_read_roundtrip() {
        let store = MemoryEventStore::new();
        store
            .append(&ev(
                1,
                0,
                EventPayload::UserMessage {
                    content: "q".into(),
                },
            ))
            .await
            .unwrap();
        store
            .append(&ev(
                2,
                0,
                EventPayload::AssistantMessage {
                    content: "a".into(),
                },
            ))
            .await
            .unwrap();

        let read = store.read("s1", "main", None).await.unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[0].id, 1);
        assert_eq!(read[1].id, 2);
        assert_eq!(
            read[0].payload,
            EventPayload::UserMessage {
                content: "q".into()
            }
        );
    }

    /// T2 idempotent_append: same (session, branch, id) is a no-op success.
    #[tokio::test]
    async fn t2_idempotent_append() {
        let store = MemoryEventStore::new();
        let e = ev(
            1,
            0,
            EventPayload::UserMessage {
                content: "q".into(),
            },
        );
        store.append(&e).await.unwrap();
        store.append(&e).await.unwrap();
        assert_eq!(store.len().await, 1, "duplicate id must not duplicate");
        assert_eq!(store.latest_id("s1", "main").await.unwrap(), 1);
    }

    /// T7 crash_replay: a batch "half-written" (persisted before ack) can be
    /// replayed in full — duplicates are absorbed, ordering is intact.
    #[tokio::test]
    async fn t7_crash_replay() {
        let store = MemoryEventStore::new();
        let batch: Vec<SessionEvent> = (1..=5)
            .map(|i| {
                ev(
                    i,
                    0,
                    EventPayload::UserMessage {
                        content: format!("m{i}"),
                    },
                )
            })
            .collect();

        // Simulate: batch persisted up to id 3, then the process crashed
        // before acking; on restart the caller replays the whole batch.
        store.append_batch(&batch[..3]).await.unwrap();
        store.append_batch(&batch).await.unwrap();

        let read = store.read("s1", "main", None).await.unwrap();
        assert_eq!(read.len(), 5, "replay must not duplicate");
        let ids: Vec<u64> = read.iter().map(|e| e.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 5], "order preserved");
        assert_eq!(store.latest_id("s1", "main").await.unwrap(), 5);
    }

    /// Read `after` returns only strictly-later events (snapshot-then-tail).
    #[tokio::test]
    async fn read_after_excludes_prefix() {
        let store = MemoryEventStore::new();
        for i in 1..=4 {
            store
                .append(&ev(
                    i,
                    0,
                    EventPayload::UserMessage {
                        content: format!("m{i}"),
                    },
                ))
                .await
                .unwrap();
        }
        let tail = store.read("s1", "main", Some(2)).await.unwrap();
        let ids: Vec<u64> = tail.iter().map(|e| e.id).collect();
        assert_eq!(ids, vec![3, 4]);
    }

    /// Branches of the same session are isolated (read/fork/latest per branch).
    #[tokio::test]
    async fn branches_are_isolated() {
        let store = MemoryEventStore::new();
        store
            .append(&ev(
                1,
                0,
                EventPayload::UserMessage {
                    content: "main".into(),
                },
            ))
            .await
            .unwrap();
        let mut forked = ev(
            1,
            0,
            EventPayload::UserMessage {
                content: "main".into(),
            },
        );
        forked.branch = "b1".into();
        store.append(&forked).await.unwrap();

        assert_eq!(store.read("s1", "main", None).await.unwrap().len(), 1);
        assert_eq!(store.read("s1", "b1", None).await.unwrap().len(), 1);
        assert_eq!(store.latest_id("s1", "b1").await.unwrap(), 1);
    }

    /// Empty branch: latest_id is 0, read is empty.
    #[tokio::test]
    async fn empty_branch_defaults() {
        let store = MemoryEventStore::new();
        assert_eq!(store.latest_id("s1", "main").await.unwrap(), 0);
        assert!(store.read("s1", "main", None).await.unwrap().is_empty());
    }

    /// T5 fork_copies_prefix: dst gets src's events up to until_id; further
    /// appends on either branch do not affect the other.
    #[tokio::test]
    async fn t5_fork_copies_prefix() {
        let store = MemoryEventStore::new();
        for i in 1..=4 {
            store
                .append(&ev(
                    i,
                    0,
                    EventPayload::UserMessage {
                        content: format!("m{i}"),
                    },
                ))
                .await
                .unwrap();
        }
        let copied = store.fork("s1", "main", "b1", Some(2)).await.unwrap();
        assert_eq!(copied, 2);

        let src = store.read("s1", "main", None).await.unwrap();
        let dst = store.read("s1", "b1", None).await.unwrap();
        assert_eq!(dst.len(), 2);
        assert_eq!(dst[0].id, src[0].id, "fork preserves ids");
        assert_eq!(dst[1].id, src[1].id);
        assert_eq!(dst[0].branch, "b1");

        // Post-fork appends diverge independently.
        store
            .append(&SessionEvent::now(
                5,
                "s1",
                1,
                "b1",
                EventPayload::UserMessage {
                    content: "fork-only".into(),
                },
            ))
            .await
            .unwrap();
        assert_eq!(store.read("s1", "main", None).await.unwrap().len(), 4);
        assert_eq!(store.read("s1", "b1", None).await.unwrap().len(), 3);
    }

    /// H-bounded: delete_before physically removes a prefix; ids/latest_id stay
    /// monotonic so idempotent appends keep holding (§3.1).
    #[tokio::test]
    async fn delete_before_prunes_prefix_keeps_latest() {
        let store = MemoryEventStore::new();
        for i in 1..=6 {
            store
                .append(&ev(
                    i,
                    0,
                    EventPayload::UserMessage {
                        content: format!("m{i}"),
                    },
                ))
                .await
                .unwrap();
        }
        store.delete_before("s1", "main", 4).await.unwrap();

        let read = store.read("s1", "main", None).await.unwrap();
        assert_eq!(read.len(), 3, "the prefix id<4 is gone");
        assert_eq!(read[0].id, 4);
        assert_eq!(
            store.latest_id("s1", "main").await.unwrap(),
            6,
            "prefix pruning must not move latest_id"
        );

        // Id 0 is a no-op (nothing to prune below id 1).
        store.delete_before("s1", "main", 0).await.unwrap();
        assert_eq!(store.read("s1", "main", None).await.unwrap().len(), 3);

        // A different session is untouched by prefix pruning on "s1".
        store
            .append(&SessionEvent::now(
                1,
                "s2",
                0,
                "main",
                EventPayload::UserMessage {
                    content: "s2 m1".into(),
                },
            ))
            .await
            .unwrap();
        assert_eq!(store.read("s2", "main", None).await.unwrap().len(), 1);
    }

    /// fork with until_id = None copies everything; forking into an existing
    /// branch is idempotent (no double copy).
    #[tokio::test]
    async fn fork_all_and_idempotent_refork() {
        let store = MemoryEventStore::new();
        for i in 1..=3 {
            store
                .append(&ev(
                    i,
                    0,
                    EventPayload::UserMessage {
                        content: format!("m{i}"),
                    },
                ))
                .await
                .unwrap();
        }
        assert_eq!(store.fork("s1", "main", "b1", None).await.unwrap(), 3);
        assert_eq!(store.fork("s1", "main", "b1", None).await.unwrap(), 0);
        assert_eq!(store.read("s1", "b1", None).await.unwrap().len(), 3);
    }

    /// L252: read_turns_range slices the log by turn_index (inclusive), not by
    /// event id — callers get a conversation window without knowing event ids.
    #[tokio::test]
    async fn read_turns_range_slices_by_turn_index() {
        let store = MemoryEventStore::new();
        // Turn 0: two events; turn 1: one; turn 2: three.
        for (id, turn) in [(1, 0u64), (2, 0), (3, 1), (4, 2), (5, 2), (6, 2)] {
            store
                .append(&ev(
                    id,
                    turn,
                    EventPayload::UserMessage {
                        content: format!("t{turn}"),
                    },
                ))
                .await
                .unwrap();
        }

        let mid = store.read_turns_range("s1", "main", 1, 1).await.unwrap();
        assert_eq!(mid.len(), 1);
        assert_eq!(mid[0].id, 3);

        // Inclusive upper bound.
        let multi = store.read_turns_range("s1", "main", 0, 2).await.unwrap();
        assert_eq!(multi.len(), 6, "must span turns 0..=2 inclusive");

        // Empty window.
        let none = store.read_turns_range("s1", "main", 5, 9).await.unwrap();
        assert!(none.is_empty());

        // A different branch sees nothing (query scoped to the branch).
        assert!(store
            .read_turns_range("s1", "other", 0, 2)
            .await
            .unwrap()
            .is_empty());
    }

    /// F-09: the same `(session, branch)` yields the *same* lock to every caller,
    /// so two managers over this store mutually exclude each other; an unrelated
    /// session or branch gets its own lock (independent concurrency).
    #[test]
    fn session_lock_is_shared_across_callers() {
        let store = MemoryEventStore::new();
        let l1 = store.session_lock("s1", "main");
        let l2 = store.session_lock("s1", "main");
        assert!(
            Arc::ptr_eq(&l1, &l2),
            "same (session, branch) must share one lock"
        );
        let other_branch = store.session_lock("s1", "experiment");
        assert!(!Arc::ptr_eq(&l1, &other_branch));
        let other_session = store.session_lock("s2", "main");
        assert!(!Arc::ptr_eq(&l1, &other_session));
    }
}
