//! Session storage.
//!
//! Batch 1 ships an in-memory, bounded store. The trait is deliberately small
//! so a file/Postgres backend can be added without touching the HTTP layer.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use async_trait::async_trait;
use lc_schema::Message;
use tokio::sync::{Mutex, OwnedMutexGuard, RwLock};

/// Per-session serialization: one request at a time may run for a session id.
///
/// Without this, two concurrent requests both read the same history, call the
/// model, and append in completion order — the second answer never sees the
/// first request.
#[derive(Debug, Default)]
pub struct SessionLocks {
    inner: RwLock<HashMap<String, Arc<Mutex<()>>>>,
}

impl SessionLocks {
    /// Creates an empty lock registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquires the session's exclusive lock. The guard is held until dropped.
    pub async fn lock(&self, session_id: &str) -> OwnedMutexGuard<()> {
        let mut map = self.inner.write().await;
        // Drop unlocked entries so the registry does not grow forever.
        if map.len() > 4096 {
            map.retain(|_, lock| Arc::strong_count(lock) > 1);
        }
        let lock = map
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone();
        drop(map);
        lock.lock_owned().await
    }

    /// Number of tracked session locks (metrics/tests).
    pub async fn count(&self) -> usize {
        self.inner.read().await.len()
    }
}

/// Session storage errors.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// Invalid session id.
    #[error("invalid session id: {0}")]
    InvalidId(String),
    /// Backend failure.
    #[error("session backend error: {0}")]
    Backend(String),
}

/// Stores conversation history per session id.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Returns the stored history (empty when the session is unknown).
    async fn history(&self, session_id: &str) -> Result<Vec<Message>, SessionError>;

    /// Appends one user/assistant turn, creating the session if needed.
    async fn append_turn(
        &self,
        session_id: &str,
        user: Message,
        assistant: Message,
    ) -> Result<(), SessionError>;

    /// Drops a session.
    async fn clear(&self, session_id: &str) -> Result<(), SessionError>;

    /// Marks a session as used by an in-flight request. A store that evicts at
    /// capacity must not drop it: the request still needs to append its turn.
    async fn begin_request(&self, _session_id: &str) {}

    /// Releases the in-flight mark taken by [`begin_request`](Self::begin_request).
    async fn end_request(&self, _session_id: &str) {}

    /// Number of stored sessions (for metrics).
    async fn count(&self) -> usize;
}

fn validate_session_id(session_id: &str) -> Result<(), SessionError> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(SessionError::InvalidId(session_id.to_string()));
    }
    Ok(())
}

/// Bounded in-memory session store.
#[derive(Debug)]
pub struct MemorySessionStore {
    sessions: RwLock<HashMap<String, Vec<Message>>>,
    /// Insertion order for eviction (oldest first). Kept only for live sessions.
    order: RwLock<VecDeque<String>>,
    /// Sessions with an in-flight request, keyed by request count. Eviction
    /// skips them so a slow request does not lose its history.
    active: RwLock<HashMap<String, usize>>,
    max_messages: usize,
    max_sessions: usize,
}

/// Default session cap; keeps an unauthenticated client from growing the map
/// without bound via distinct session ids.
pub const DEFAULT_MAX_SESSIONS: usize = 1024;

impl MemorySessionStore {
    /// Creates a store retaining at most `max_messages` messages per session.
    ///
    /// The cap is rounded down to an even number so trimming always removes
    /// whole turns; a history never starts with an assistant message.
    pub fn new(max_messages: usize) -> Self {
        let max_messages = max_messages.max(2);
        let max_messages = max_messages - (max_messages % 2);
        Self {
            sessions: RwLock::new(HashMap::new()),
            order: RwLock::new(VecDeque::new()),
            active: RwLock::new(HashMap::new()),
            max_messages,
            max_sessions: DEFAULT_MAX_SESSIONS,
        }
    }

    /// Sets the maximum number of stored sessions (oldest is evicted first).
    pub fn with_max_sessions(mut self, max_sessions: usize) -> Self {
        self.max_sessions = max_sessions.max(1);
        self
    }
}

#[async_trait]
impl SessionStore for MemorySessionStore {
    async fn history(&self, session_id: &str) -> Result<Vec<Message>, SessionError> {
        validate_session_id(session_id)?;
        Ok(self
            .sessions
            .read()
            .await
            .get(session_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn append_turn(
        &self,
        session_id: &str,
        user: Message,
        assistant: Message,
    ) -> Result<(), SessionError> {
        validate_session_id(session_id)?;

        // Evict the oldest **idle** session before inserting a new one. A
        // session with an in-flight request must survive: evicting it drops the
        // history its request already read, and the append then recreates it
        // with only the new turn.
        let active = self.active.read().await;
        let mut order = self.order.write().await;
        let is_new = !self.sessions.read().await.contains_key(session_id);
        if is_new {
            while order.len() >= self.max_sessions {
                let Some(position) = order.iter().position(|id| !active.contains_key(id)) else {
                    return Err(SessionError::Backend(format!(
                        "session capacity reached ({}); no idle session is evictable",
                        self.max_sessions
                    )));
                };
                let oldest = order
                    .remove(position)
                    .expect("position was found in the same order deque");
                self.sessions.write().await.remove(&oldest);
            }
        }
        order.retain(|id| id != session_id);
        order.push_back(session_id.to_string());
        drop(order);
        drop(active);

        let mut sessions = self.sessions.write().await;
        let messages = sessions.entry(session_id.to_string()).or_default();
        messages.push(user);
        messages.push(assistant);

        // `max_messages` is even and turns are appended in pairs, so the drop
        // count is even and the history cannot start with an assistant message.
        if messages.len() > self.max_messages {
            let drop = messages.len() - self.max_messages;
            messages.drain(0..drop);
        }
        Ok(())
    }

    async fn begin_request(&self, session_id: &str) {
        *self
            .active
            .write()
            .await
            .entry(session_id.to_string())
            .or_insert(0) += 1;
    }

    async fn end_request(&self, session_id: &str) {
        let mut active = self.active.write().await;
        if let Some(count) = active.get_mut(session_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                active.remove(session_id);
            }
        }
    }

    async fn clear(&self, session_id: &str) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        // Same lock order as `append_turn` (order -> sessions) to avoid a
        // lock-order inversion.
        let mut order = self.order.write().await;
        order.retain(|id| id != session_id);
        self.sessions.write().await.remove(session_id);
        self.active.write().await.remove(session_id);
        Ok(())
    }

    async fn count(&self) -> usize {
        self.sessions.read().await.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn roundtrips_and_trims_history() {
        let store = MemorySessionStore::new(4);
        store
            .append_turn("s1", Message::human("u1"), Message::ai("a1"))
            .await
            .unwrap();
        store
            .append_turn("s1", Message::human("u2"), Message::ai("a2"))
            .await
            .unwrap();
        store
            .append_turn("s1", Message::human("u3"), Message::ai("a3"))
            .await
            .unwrap();

        let history = store.history("s1").await.unwrap();
        assert_eq!(history.len(), 4);
        assert_eq!(history[0].content, "u2");
        assert_eq!(history[3].content, "a3");
        assert_eq!(store.count().await, 1);
    }

    #[tokio::test]
    async fn unknown_session_is_empty_and_can_be_cleared() {
        let store = MemorySessionStore::new(10);
        assert!(store.history("missing").await.unwrap().is_empty());
        store
            .append_turn("missing", Message::human("u"), Message::ai("a"))
            .await
            .unwrap();
        store.clear("missing").await.unwrap();
        assert_eq!(store.count().await, 0);
    }

    #[tokio::test]
    async fn rejects_invalid_ids() {
        let store = MemorySessionStore::new(10);
        assert!(matches!(
            store.history("bad/id").await,
            Err(SessionError::InvalidId(_))
        ));
        assert!(matches!(
            store.history("").await,
            Err(SessionError::InvalidId(_))
        ));
    }

    #[tokio::test]
    async fn odd_message_cap_is_rounded_down_to_whole_turns() {
        let store = MemorySessionStore::new(3);
        store
            .append_turn("s", Message::human("u1"), Message::ai("a1"))
            .await
            .unwrap();
        store
            .append_turn("s", Message::human("u2"), Message::ai("a2"))
            .await
            .unwrap();

        let history = store.history("s").await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].content, "u2");
        assert_eq!(history[1].content, "a2");
    }

    #[tokio::test]
    async fn oldest_session_is_evicted_at_the_cap() {
        let store = MemorySessionStore::new(10).with_max_sessions(2);
        for id in ["s1", "s2", "s3"] {
            store
                .append_turn(id, Message::human("u"), Message::ai("a"))
                .await
                .unwrap();
        }

        assert_eq!(store.count().await, 2);
        assert!(store.history("s1").await.unwrap().is_empty());
        assert!(!store.history("s3").await.unwrap().is_empty());
    }
}
