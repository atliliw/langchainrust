//! Session storage.
//!
//! Batch 1 ships an in-memory, bounded store. The trait is deliberately small
//! so a file/Postgres backend can be added without touching the HTTP layer.

use std::collections::HashMap;

use async_trait::async_trait;
use lc_schema::Message;
use tokio::sync::RwLock;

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
    max_messages: usize,
}

impl MemorySessionStore {
    /// Creates a store retaining at most `max_messages` messages per session.
    pub fn new(max_messages: usize) -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            max_messages: max_messages.max(2),
        }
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
        let mut sessions = self.sessions.write().await;
        let messages = sessions.entry(session_id.to_string()).or_default();
        messages.push(user);
        messages.push(assistant);
        if messages.len() > self.max_messages {
            let drop = messages.len() - self.max_messages;
            messages.drain(0..drop);
        }
        Ok(())
    }

    async fn clear(&self, session_id: &str) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        self.sessions.write().await.remove(session_id);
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
}
