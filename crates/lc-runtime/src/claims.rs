//! Cross-instance atomic claims for externally visible actions (0.37.0).
//!
//! Trace actions and mid-flight input submissions claim a stable key in a
//! shared [`ClaimStore`] before performing any side effect. Only the instance
//! that acquired the claim executes; other instances observe `InProgress`
//! (conflict/retry) or `Completed` (idempotent duplicate). Claims solve local
//! concurrency only; external side effects still rely on remote idempotency or
//! verification contracts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// Default time after which an abandoned `InProgress` claim may be reclaimed.
pub const DEFAULT_CLAIM_TTL_MS: u64 = 300_000;

/// Claim status stored with a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimStatus {
    /// A holder is executing the action.
    InProgress,
    /// The action completed; `result` holds the recorded outcome.
    Completed,
}

/// One claim record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimRecord {
    /// Stable claim key.
    pub key: String,
    /// Holder identifier (instance/request).
    pub owner: String,
    /// Current status.
    pub status: ClaimStatus,
    /// Serialized outcome once completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
    /// Lease TTL for an in-progress claim (Unix ms).
    pub ttl_ms: u64,
}

/// Result of trying to claim a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaimOutcome {
    /// The caller now owns the in-progress claim and may execute the action.
    Acquired(ClaimRecord),
    /// Another live holder is executing the action.
    InProgress(ClaimRecord),
    /// The action already completed; `result` is available.
    Completed(ClaimRecord),
}

/// Claim store errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ClaimError {
    /// Storage failure.
    #[error("claim store error: {0}")]
    Store(String),
    /// Invalid key.
    #[error("invalid claim key: {0}")]
    InvalidKey(String),
}

/// Shared atomic claim store.
#[async_trait]
pub trait ClaimStore: Send + Sync {
    /// Attempts to acquire `key` for `owner` with a lease `ttl_ms`.
    async fn claim(&self, key: &str, owner: &str, ttl_ms: u64) -> Result<ClaimOutcome, ClaimError>;
    /// Marks an acquired claim completed and records its serialized result.
    async fn complete(&self, key: &str, result: &str) -> Result<(), ClaimError>;
    /// Releases an in-progress claim owned by `owner` (failed action).
    async fn release(&self, key: &str, owner: &str) -> Result<(), ClaimError>;
    /// Looks up a claim without acquiring it.
    async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError>;
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn claim_decision(
    existing: Option<ClaimRecord>,
    key: &str,
    owner: &str,
    ttl_ms: u64,
    now: u64,
) -> (ClaimOutcome, Option<ClaimRecord>) {
    if let Some(record) = existing {
        match record.status {
            ClaimStatus::Completed => return (ClaimOutcome::Completed(record), None),
            ClaimStatus::InProgress => {
                let expired = now >= record.updated_at_ms.saturating_add(record.ttl_ms);
                if !expired {
                    return (ClaimOutcome::InProgress(record), None);
                }
            }
        }
    }
    let record = ClaimRecord {
        key: key.to_string(),
        owner: owner.to_string(),
        status: ClaimStatus::InProgress,
        result: None,
        updated_at_ms: now,
        ttl_ms,
    };
    (ClaimOutcome::Acquired(record.clone()), Some(record))
}

/// Process-local claim store for tests and single-process applications.
#[derive(Debug, Default)]
pub struct MemoryClaimStore {
    records: Mutex<HashMap<String, ClaimRecord>>,
}

impl MemoryClaimStore {
    /// Creates an empty claim store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl ClaimStore for MemoryClaimStore {
    async fn claim(&self, key: &str, owner: &str, ttl_ms: u64) -> Result<ClaimOutcome, ClaimError> {
        if key.trim().is_empty() {
            return Err(ClaimError::InvalidKey(key.to_string()));
        }
        let mut records = self.records.lock().await;
        let (outcome, write) =
            claim_decision(records.get(key).cloned(), key, owner, ttl_ms, now_ms());
        if let Some(record) = write {
            records.insert(key.to_string(), record);
        }
        Ok(outcome)
    }

    async fn complete(&self, key: &str, result: &str) -> Result<(), ClaimError> {
        let mut records = self.records.lock().await;
        let Some(record) = records.get_mut(key) else {
            return Err(ClaimError::Store(format!("claim '{key}' not found")));
        };
        record.status = ClaimStatus::Completed;
        record.result = Some(result.to_string());
        record.updated_at_ms = now_ms();
        Ok(())
    }

    async fn release(&self, key: &str, owner: &str) -> Result<(), ClaimError> {
        let mut records = self.records.lock().await;
        if records
            .get(key)
            .is_some_and(|record| record.owner == owner && record.status == ClaimStatus::InProgress)
        {
            records.remove(key);
        }
        Ok(())
    }

    async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError> {
        Ok(self.records.lock().await.get(key).cloned())
    }
}

fn fnv_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// File-backed cross-process claim store (one JSON file per key).
#[derive(Debug, Clone)]
pub struct FileClaimStore {
    dir: Arc<PathBuf>,
}

impl FileClaimStore {
    /// Opens or creates the claim directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ClaimError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| ClaimError::Store(format!("{}: {error}", dir.display())))?;
        Ok(Self { dir: Arc::new(dir) })
    }

    /// Directory holding claim files.
    pub fn dir(&self) -> &Path {
        self.dir.as_ref()
    }

    fn path_for(&self, key: &str) -> Result<PathBuf, ClaimError> {
        if key.trim().is_empty() {
            return Err(ClaimError::InvalidKey(key.to_string()));
        }
        Ok(self.dir.join(format!("{}.json", fnv_hex(key.as_bytes()))))
    }

    fn read(path: &Path) -> Result<Option<ClaimRecord>, ClaimError> {
        match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| ClaimError::Store(error.to_string())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(ClaimError::Store(format!("{}: {error}", path.display()))),
        }
    }

    fn write(path: &Path, record: &ClaimRecord) -> Result<(), ClaimError> {
        let stamp = now_ms();
        let tmp = path.with_file_name(format!(
            ".{}.{}.{}.tmp",
            path.file_name().unwrap_or_default().to_string_lossy(),
            std::process::id(),
            stamp
        ));
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|error| ClaimError::Store(error.to_string()))?;
        std::fs::write(&tmp, bytes)
            .map_err(|error| ClaimError::Store(format!("{}: {error}", tmp.display())))?;
        std::fs::rename(&tmp, path)
            .map_err(|error| ClaimError::Store(format!("{}: {error}", path.display())))?;
        Ok(())
    }
}

#[async_trait]
impl ClaimStore for FileClaimStore {
    async fn claim(&self, key: &str, owner: &str, ttl_ms: u64) -> Result<ClaimOutcome, ClaimError> {
        let path = self.path_for(key)?;
        let _guard = crate::file_lock::acquire(&path)
            .await
            .map_err(ClaimError::Store)?;
        let existing = Self::read(&path)?;
        let (outcome, write) = claim_decision(existing, key, owner, ttl_ms, now_ms());
        if let Some(record) = write {
            Self::write(&path, &record)?;
        }
        Ok(outcome)
    }

    async fn complete(&self, key: &str, result: &str) -> Result<(), ClaimError> {
        let path = self.path_for(key)?;
        let _guard = crate::file_lock::acquire(&path)
            .await
            .map_err(ClaimError::Store)?;
        let mut record = Self::read(&path)?
            .ok_or_else(|| ClaimError::Store(format!("claim '{key}' not found")))?;
        record.status = ClaimStatus::Completed;
        record.result = Some(result.to_string());
        record.updated_at_ms = now_ms();
        Self::write(&path, &record)
    }

    async fn release(&self, key: &str, owner: &str) -> Result<(), ClaimError> {
        let path = self.path_for(key)?;
        let _guard = crate::file_lock::acquire(&path)
            .await
            .map_err(ClaimError::Store)?;
        if let Some(record) = Self::read(&path)? {
            if record.owner == owner && record.status == ClaimStatus::InProgress {
                match std::fs::remove_file(&path) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        return Err(ClaimError::Store(format!("{}: {error}", path.display())))
                    }
                }
            }
        }
        Ok(())
    }

    async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError> {
        let path = self.path_for(key)?;
        Self::read(&path)
    }
}

/// Convenience helper: wait-free duplicate check for an already-completed key.
pub async fn completed_result(
    store: &dyn ClaimStore,
    key: &str,
) -> Result<Option<String>, ClaimError> {
    Ok(store
        .lookup(key)
        .await?
        .and_then(|record| match record.status {
            ClaimStatus::Completed => record.result,
            ClaimStatus::InProgress => None,
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn memory_claim_is_exclusive_and_completes_idempotently() {
        let store = MemoryClaimStore::new();
        let first = store.claim("k", "a", DEFAULT_CLAIM_TTL_MS).await.unwrap();
        assert!(matches!(first, ClaimOutcome::Acquired(_)));
        let second = store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap();
        assert!(matches!(second, ClaimOutcome::InProgress(_)));
        store.complete("k", "done").await.unwrap();
        let completed = store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap();
        match completed {
            ClaimOutcome::Completed(record) => assert_eq!(record.result.as_deref(), Some("done")),
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn memory_claim_release_and_expiry_allow_reclaim() {
        let store = MemoryClaimStore::new();
        store.claim("k", "a", DEFAULT_CLAIM_TTL_MS).await.unwrap();
        store.release("k", "b").await.unwrap();
        // Wrong owner release is ignored.
        assert!(matches!(
            store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap(),
            ClaimOutcome::InProgress(_)
        ));
        store.release("k", "a").await.unwrap();
        assert!(matches!(
            store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap(),
            ClaimOutcome::Acquired(_)
        ));
        // Expired claim can be reclaimed.
        let store = MemoryClaimStore::new();
        store.claim("short", "a", 1).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert!(matches!(
            store.claim("short", "c", 1).await.unwrap(),
            ClaimOutcome::Acquired(_)
        ));
    }

    #[tokio::test]
    async fn two_file_claim_store_instances_share_exclusive_claims() {
        let dir = tempfile::tempdir().unwrap();
        let first = Arc::new(FileClaimStore::new(dir.path()).unwrap());
        let second = Arc::new(FileClaimStore::new(dir.path()).unwrap());
        let key = "input:run-1:req-1";
        let a = Arc::clone(&first);
        let b = Arc::clone(&second);
        let results = tokio::join!(
            async move { a.claim(key, "owner-a", DEFAULT_CLAIM_TTL_MS).await.unwrap() },
            async move { b.claim(key, "owner-b", DEFAULT_CLAIM_TTL_MS).await.unwrap() }
        );
        let acquired = [&results.0, &results.1]
            .iter()
            .filter(|outcome| matches!(outcome, ClaimOutcome::Acquired(_)))
            .count();
        assert_eq!(acquired, 1, "exactly one instance must acquire the claim");
        first.complete(key, "result-1").await.unwrap();
        match second
            .claim(key, "owner-c", DEFAULT_CLAIM_TTL_MS)
            .await
            .unwrap()
        {
            ClaimOutcome::Completed(record) => {
                assert_eq!(record.result.as_deref(), Some("result-1"))
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn invalid_keys_are_rejected() {
        let store = MemoryClaimStore::new();
        assert!(matches!(
            store.claim("  ", "a", 10).await,
            Err(ClaimError::InvalidKey(_))
        ));
        let dir = tempfile::tempdir().unwrap();
        let store = FileClaimStore::new(dir.path()).unwrap();
        assert!(matches!(
            store.claim("", "a", 10).await,
            Err(ClaimError::InvalidKey(_))
        ));
    }
}
