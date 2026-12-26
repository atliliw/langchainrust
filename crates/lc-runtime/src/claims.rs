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
    /// Unique per-acquisition token; complete/renew/release must present it so
    /// an old holder cannot mutate a claim reclaimed after lease expiry.
    #[serde(default)]
    pub token: String,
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
    /// The claim is held by another owner or in a state that forbids the update.
    #[error("claim conflict: {0}")]
    Conflict(String),
}

/// Shared atomic claim store.
#[async_trait]
pub trait ClaimStore: Send + Sync {
    /// Attempts to acquire `key` for `owner` with a lease `ttl_ms`.
    async fn claim(&self, key: &str, owner: &str, ttl_ms: u64) -> Result<ClaimOutcome, ClaimError>;
    /// Marks a claim acquired with `token` completed and records its result.
    ///
    /// Fails with [`ClaimError::Conflict`] when `token` does not match the
    /// current claim (including a claim reclaimed after lease expiry) or the
    /// claim is not in progress.
    async fn complete(&self, key: &str, token: &str, result: &str) -> Result<(), ClaimError>;
    /// Renews the lease of an in-progress claim acquired with `token`.
    ///
    /// Returns `false` when the token no longer owns the claim.
    async fn renew(&self, key: &str, token: &str, ttl_ms: u64) -> Result<bool, ClaimError>;
    /// Releases an in-progress claim acquired with `token` (failed action).
    async fn release(&self, key: &str, token: &str) -> Result<(), ClaimError>;
    /// Looks up a claim without acquiring it.
    async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError>;
    /// Whether this store is shared across processes/instances.
    fn is_shared(&self) -> bool {
        false
    }
    /// Removes completed claims older than `older_than_ms`, returning the count.
    async fn prune_completed(&self, _older_than_ms: u64) -> Result<usize, ClaimError> {
        Ok(0)
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn next_claim_token() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("{}-{nanos}-{seq}", std::process::id())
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
        token: next_claim_token(),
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

    async fn complete(&self, key: &str, token: &str, result: &str) -> Result<(), ClaimError> {
        let mut records = self.records.lock().await;
        let Some(record) = records.get_mut(key) else {
            return Err(ClaimError::Store(format!("claim '{key}' not found")));
        };
        if token.is_empty() || record.token != token {
            return Err(ClaimError::Conflict(format!(
                "claim '{key}' token is stale or owned by another holder"
            )));
        }
        if record.status == ClaimStatus::Completed {
            return Ok(());
        }
        record.status = ClaimStatus::Completed;
        record.result = Some(result.to_string());
        record.updated_at_ms = now_ms();
        Ok(())
    }

    async fn renew(&self, key: &str, token: &str, ttl_ms: u64) -> Result<bool, ClaimError> {
        let mut records = self.records.lock().await;
        let Some(record) = records.get_mut(key) else {
            return Ok(false);
        };
        if token.is_empty() || record.token != token || record.status != ClaimStatus::InProgress {
            return Ok(false);
        }
        record.updated_at_ms = now_ms();
        record.ttl_ms = ttl_ms;
        Ok(true)
    }

    async fn release(&self, key: &str, token: &str) -> Result<(), ClaimError> {
        let mut records = self.records.lock().await;
        if !token.is_empty()
            && records.get(key).is_some_and(|record| {
                record.token == token && record.status == ClaimStatus::InProgress
            })
        {
            records.remove(key);
        }
        Ok(())
    }

    async fn lookup(&self, key: &str) -> Result<Option<ClaimRecord>, ClaimError> {
        Ok(self.records.lock().await.get(key).cloned())
    }

    async fn prune_completed(&self, older_than_ms: u64) -> Result<usize, ClaimError> {
        let now = now_ms();
        let mut records = self.records.lock().await;
        let before = records.len();
        records.retain(|_, record| {
            record.status != ClaimStatus::Completed
                || now.saturating_sub(record.updated_at_ms) <= older_than_ms
        });
        Ok(before - records.len())
    }
}

fn fnv64(bytes: &[u8], mut hash: u64) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// 128-bit key digest (two independent FNV-1a seeds) used only as a bucket
/// name; records store the full key and collisions probe the next slot.
fn key_hash(bytes: &[u8]) -> String {
    let a = fnv64(bytes, 0xcbf2_9ce4_8422_2325);
    let b = fnv64(bytes, 0x8422_2325_cbf2_9ce4);
    format!("{a:016x}{b:016x}")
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

    fn validate_key(key: &str) -> Result<(), ClaimError> {
        if key.trim().is_empty() {
            return Err(ClaimError::InvalidKey(key.to_string()));
        }
        Ok(())
    }

    fn lock_path_for(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{}.claim", key_hash(key.as_bytes())))
    }

    fn slot_path(&self, key: &str, slot: usize) -> PathBuf {
        self.dir
            .join(format!("{}-{slot}.json", key_hash(key.as_bytes())))
    }

    /// Finds the slot containing `key`, or the first free slot for creation.
    fn find_slot(
        &self,
        key: &str,
    ) -> Result<(Option<(PathBuf, ClaimRecord)>, PathBuf), ClaimError> {
        let mut first_free: Option<PathBuf> = None;
        for slot in 0..64usize {
            let path = self.slot_path(key, slot);
            match Self::read(&path)? {
                Some(record) if record.key == key => {
                    return Ok((Some((path.clone(), record)), path))
                }
                Some(_) => continue,
                None => {
                    if first_free.is_none() {
                        first_free = Some(path);
                    }
                }
            }
        }
        if let Some(path) = first_free {
            return Ok((None, path));
        }
        Err(ClaimError::Store(format!(
            "claim key hash slots exhausted for '{key}'"
        )))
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
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)
                .map_err(|error| ClaimError::Store(format!("{}: {error}", tmp.display())))?;
            file.write_all(&bytes)
                .map_err(|error| ClaimError::Store(format!("{}: {error}", tmp.display())))?;
            file.sync_all()
                .map_err(|error| ClaimError::Store(format!("{}: {error}", tmp.display())))?;
        }
        std::fs::rename(&tmp, path)
            .map_err(|error| ClaimError::Store(format!("{}: {error}", path.display())))?;
        Ok(())
    }
}

#[async_trait]
impl ClaimStore for FileClaimStore {
    async fn claim(&self, key: &str, owner: &str, ttl_ms: u64) -> Result<ClaimOutcome, ClaimError> {
        Self::validate_key(key)?;
        let lock_target = self.lock_path_for(key);
        let _guard = crate::file_lock::acquire(&lock_target)
            .await
            .map_err(ClaimError::Store)?;
        let (existing, path) = self.find_slot(key)?;
        let (outcome, write) = claim_decision(
            existing.map(|(_, record)| record),
            key,
            owner,
            ttl_ms,
            now_ms(),
        );
        if let Some(record) = write {
            Self::write(&path, &record)?;
        }
        Ok(outcome)
    }

    async fn complete(&self, key: &str, token: &str, result: &str) -> Result<(), ClaimError> {
        Self::validate_key(key)?;
        let lock_target = self.lock_path_for(key);
        let _guard = crate::file_lock::acquire(&lock_target)
            .await
            .map_err(ClaimError::Store)?;
        let (found, _) = self.find_slot(key)?;
        let Some((path, mut record)) = found else {
            return Err(ClaimError::Store(format!("claim '{key}' not found")));
        };
        if token.is_empty() || record.token != token {
            return Err(ClaimError::Conflict(format!(
                "claim '{key}' token is stale or owned by another holder"
            )));
        }
        if record.status == ClaimStatus::Completed {
            return Ok(());
        }
        record.status = ClaimStatus::Completed;
        record.result = Some(result.to_string());
        record.updated_at_ms = now_ms();
        Self::write(&path, &record)
    }

    async fn renew(&self, key: &str, token: &str, ttl_ms: u64) -> Result<bool, ClaimError> {
        Self::validate_key(key)?;
        let lock_target = self.lock_path_for(key);
        let _guard = crate::file_lock::acquire(&lock_target)
            .await
            .map_err(ClaimError::Store)?;
        let (found, _) = self.find_slot(key)?;
        let Some((path, mut record)) = found else {
            return Ok(false);
        };
        if token.is_empty() || record.token != token || record.status != ClaimStatus::InProgress {
            return Ok(false);
        }
        record.updated_at_ms = now_ms();
        record.ttl_ms = ttl_ms;
        Self::write(&path, &record)?;
        Ok(true)
    }

    async fn release(&self, key: &str, token: &str) -> Result<(), ClaimError> {
        Self::validate_key(key)?;
        let lock_target = self.lock_path_for(key);
        let _guard = crate::file_lock::acquire(&lock_target)
            .await
            .map_err(ClaimError::Store)?;
        let (found, _) = self.find_slot(key)?;
        if let Some((path, record)) = found {
            if !token.is_empty()
                && record.token == token
                && record.status == ClaimStatus::InProgress
            {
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
        Self::validate_key(key)?;
        Ok(self.find_slot(key)?.0.map(|(_, record)| record))
    }

    fn is_shared(&self) -> bool {
        true
    }

    async fn prune_completed(&self, older_than_ms: u64) -> Result<usize, ClaimError> {
        let now = now_ms();
        let mut removed = 0usize;
        let entries = match std::fs::read_dir(self.dir.as_ref()) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(error) => return Err(ClaimError::Store(error.to_string())),
        };
        let paths: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension().and_then(|ext| ext.to_str()) == Some("json")
                    || (path.extension().and_then(|ext| ext.to_str()) == Some("tmp")
                        && path
                            .metadata()
                            .ok()
                            .and_then(|meta| meta.modified().ok())
                            .and_then(|modified| SystemTime::now().duration_since(modified).ok())
                            .is_some_and(|age| age.as_millis() as u64 > older_than_ms))
            })
            .collect();
        for path in paths {
            if path.extension().and_then(|ext| ext.to_str()) == Some("tmp") {
                // Stale temp files left by an interrupted write.
                match std::fs::remove_file(&path) {
                    Ok(()) => removed += 1,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        return Err(ClaimError::Store(format!("{}: {error}", path.display())))
                    }
                }
                continue;
            }
            let Some(initial) = Self::read(&path)? else {
                continue;
            };
            if initial.status != ClaimStatus::Completed
                || now.saturating_sub(initial.updated_at_ms) <= older_than_ms
            {
                continue;
            }
            // Serialize with claim/complete/release for this key, then re-read
            // so a newly acquired or renewed claim in the same slot is never
            // removed based on a stale observation.
            let lock_target = self.lock_path_for(&initial.key);
            let _guard = match crate::file_lock::acquire(&lock_target).await {
                Ok(guard) => guard,
                Err(error) => return Err(ClaimError::Store(error)),
            };
            let Some(current) = Self::read(&path)? else {
                continue;
            };
            if current.key != initial.key
                || current.status != ClaimStatus::Completed
                || now.saturating_sub(current.updated_at_ms) <= older_than_ms
            {
                continue;
            }
            match std::fs::remove_file(&path) {
                Ok(()) => removed += 1,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(ClaimError::Store(format!("{}: {error}", path.display())))
                }
            }
        }
        Ok(removed)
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

    fn acquired(outcome: ClaimOutcome) -> ClaimRecord {
        match outcome {
            ClaimOutcome::Acquired(record) => record,
            other => panic!("expected Acquired, got {other:?}"),
        }
    }

    const WAIT_DEADLINE: std::time::Duration = std::time::Duration::from_secs(5);
    const WAIT_POLL: std::time::Duration = std::time::Duration::from_millis(5);

    #[tokio::test]
    async fn memory_claim_is_exclusive_and_completes_idempotently() {
        let store = MemoryClaimStore::new();
        let first = acquired(store.claim("k", "a", DEFAULT_CLAIM_TTL_MS).await.unwrap());
        assert!(matches!(
            store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap(),
            ClaimOutcome::InProgress(_)
        ));
        store.complete("k", &first.token, "done").await.unwrap();
        let completed = store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap();
        match completed {
            ClaimOutcome::Completed(record) => assert_eq!(record.result.as_deref(), Some("done")),
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn memory_claim_release_and_expiry_allow_reclaim() {
        let store = MemoryClaimStore::new();
        let first = acquired(store.claim("k", "a", DEFAULT_CLAIM_TTL_MS).await.unwrap());
        // Wrong token release is ignored.
        store.release("k", "b").await.unwrap();
        assert!(matches!(
            store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap(),
            ClaimOutcome::InProgress(_)
        ));
        store.release("k", &first.token).await.unwrap();
        assert!(matches!(
            store.claim("k", "b", DEFAULT_CLAIM_TTL_MS).await.unwrap(),
            ClaimOutcome::Acquired(_)
        ));
        // Expired claim can be reclaimed.
        let store = MemoryClaimStore::new();
        let _ = acquired(store.claim("short", "a", 1).await.unwrap());
        let deadline = tokio::time::Instant::now() + WAIT_DEADLINE;
        loop {
            if matches!(
                store.claim("short", "c", 1).await.unwrap(),
                ClaimOutcome::Acquired(_)
            ) {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "expired claim was not reclaimed before deadline"
            );
            tokio::time::sleep(WAIT_POLL).await;
        }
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
        let winner = [&results.0, &results.1]
            .into_iter()
            .find_map(|outcome| match outcome {
                ClaimOutcome::Acquired(record) => Some(record.clone()),
                _ => None,
            })
            .expect("exactly one instance must acquire the claim");
        first
            .complete(key, &winner.token, "result-1")
            .await
            .unwrap();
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
    async fn stale_holder_cannot_complete_or_overwrite_reclaimed_claim() {
        let memory = Arc::new(MemoryClaimStore::new()) as Arc<dyn ClaimStore>;
        let dir = tempfile::tempdir().unwrap();
        let file = Arc::new(FileClaimStore::new(dir.path()).unwrap()) as Arc<dyn ClaimStore>;
        for store in [memory, file] {
            let old = acquired(store.claim("k", "old", 1).await.unwrap());
            // Same owner string is reused on purpose: the unique token, not
            // the owner string, fences the stale holder.
            let deadline = tokio::time::Instant::now() + WAIT_DEADLINE;
            let new = loop {
                match store.claim("k", "old", DEFAULT_CLAIM_TTL_MS).await.unwrap() {
                    ClaimOutcome::Acquired(record) => break record,
                    ClaimOutcome::InProgress(_) => {
                        assert!(
                            tokio::time::Instant::now() < deadline,
                            "expired claim was not reclaimable before deadline"
                        );
                        tokio::time::sleep(WAIT_POLL).await;
                    }
                    other => panic!("expected Acquired, got {other:?}"),
                }
            };
            assert_eq!(new.owner, "old");
            assert_ne!(old.token, new.token);
            let error = store
                .complete("k", &old.token, "late-result")
                .await
                .unwrap_err();
            assert!(matches!(error, ClaimError::Conflict(_)));
            assert!(!store.renew("k", &old.token, 500).await.unwrap());
            store.release("k", &old.token).await.unwrap();
            assert!(matches!(
                store.lookup("k").await.unwrap().unwrap().status,
                ClaimStatus::InProgress
            ));
            store.complete("k", &new.token, "new-result").await.unwrap();
            let record = store.lookup("k").await.unwrap().unwrap();
            assert_eq!(record.result.as_deref(), Some("new-result"));
            // A completed claim is idempotent for its token and conflicts for others.
            store.complete("k", &new.token, "again").await.unwrap();
            assert!(matches!(
                store.complete("k", &old.token, "x").await,
                Err(ClaimError::Conflict(_))
            ));
        }
    }

    #[tokio::test]
    async fn renew_extends_lease_only_for_the_token_holder() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileClaimStore::new(dir.path()).unwrap();
        let held = acquired(store.claim("k", "a", 30).await.unwrap());
        let before = store.lookup("k").await.unwrap().unwrap();
        assert!(!store.renew("k", "b", 5_000).await.unwrap());
        assert!(store.renew("k", &held.token, 5_000).await.unwrap());
        let after = store.lookup("k").await.unwrap().unwrap();
        assert_eq!(after.ttl_ms, 5_000);
        assert!(after.updated_at_ms >= before.updated_at_ms);
        // The renewed lease is live for its new TTL instead of the original 30ms.
        assert!(matches!(
            store.claim("k", "b", 5_000).await.unwrap(),
            ClaimOutcome::InProgress(_)
        ));
    }

    #[tokio::test]
    async fn long_and_special_keys_round_trip_and_completed_claims_prune() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileClaimStore::new(dir.path()).unwrap();
        let key = format!("trace:req:run with spaces/../:{}", "x".repeat(300));
        let held = acquired(store.claim(&key, "a", DEFAULT_CLAIM_TTL_MS).await.unwrap());
        store.complete(&key, &held.token, "ok").await.unwrap();
        assert_eq!(
            store.lookup(&key).await.unwrap().unwrap().result.as_deref(),
            Some("ok")
        );
        // Pruning requires a strictly positive age. Completion and pruning
        // can occur in the same clock tick on fast filesystems.
        assert_eq!(store.prune_completed(u64::MAX).await.unwrap(), 0);
        let (path, mut record) = store.find_slot(&key).unwrap().0.unwrap();
        record.updated_at_ms = 0;
        FileClaimStore::write(&path, &record).unwrap();
        assert_eq!(store.prune_completed(0).await.unwrap(), 1);
        assert!(store.lookup(&key).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn prune_does_not_remove_a_new_claim_acquired_after_observation() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FileClaimStore::new(dir.path()).unwrap());
        let held = acquired(store.claim("k", "a", 1).await.unwrap());
        store.complete("k", &held.token, "done").await.unwrap();
        // Expire/reclaim with a fresh in-progress claim while a concurrent prune
        // loops on the directory; pruning must never delete the new claim.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let pruner = {
            let store = Arc::clone(&store);
            let stop = Arc::clone(&stop);
            tokio::spawn(async move {
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    let _ = store.prune_completed(0).await;
                    tokio::task::yield_now().await;
                }
            })
        };
        let deadline = tokio::time::Instant::now() + WAIT_DEADLINE;
        loop {
            assert!(
                tokio::time::Instant::now() < deadline,
                "claim should have been reclaimed after prune"
            );
            match store.claim("k", "b", 60_000).await.unwrap() {
                ClaimOutcome::InProgress(_) | ClaimOutcome::Completed(_) => {
                    tokio::time::sleep(WAIT_POLL).await;
                }
                ClaimOutcome::Acquired(record) => {
                    // If a racing prune removed it, lookup returns None.
                    let current = store.lookup("k").await.unwrap();
                    assert!(
                        current.is_some_and(|value| value.token == record.token),
                        "new claim must survive concurrent pruning"
                    );
                    break;
                }
            }
        }
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        pruner.await.unwrap();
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
