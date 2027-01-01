//! Persisted, scope-bound memory consolidation for host-managed workers.

use crate::layered::{
    ConsolidationSummary, InjectionResult, KnowledgeEntry, LayeredMemory, LayeredMemoryError,
    MemoryScope, RunRecord,
};
use fs4::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const MAX_PENDING: usize = 128;
const MAX_BATCH_RECORDS: usize = 64;
const MAX_RECORD_BYTES: usize = 256 * 1024;
const MAX_STATE_BYTES: u64 = 64 * 1024 * 1024;

/// Errors from the on-disk consolidation worker.
#[derive(Debug, thiserror::Error)]
pub enum LayeredFileError {
    /// The state could not be opened or stored.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Invalid persisted state or serialization failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// The requested memory transition was refused.
    #[error(transparent)]
    Memory(#[from] LayeredMemoryError),
    /// Blocking worker ended unexpectedly.
    #[error(transparent)]
    Worker(#[from] tokio::task::JoinError),
    /// The operation does not match the store's scope.
    #[error("layered memory store scope mismatch")]
    Scope,
    /// The request exceeds a supported limit or has an invalid identifier.
    #[error("invalid or oversized layered memory submission")]
    InvalidBatch,
    /// The store reached its configured bounds.
    #[error("layered memory capacity reached")]
    Capacity,
    /// The batch id has already been used with different records.
    #[error("layered memory batch id conflicts with existing data")]
    Conflict,
    /// The persisted schema version is not supported.
    #[error("unsupported layered memory file format")]
    Version,
}

#[derive(Serialize, Deserialize)]
struct Batch {
    id: String,
    records: Vec<RunRecord>,
}

#[derive(Serialize, Deserialize)]
struct State {
    version: u8,
    scope: MemoryScope,
    memory: LayeredMemory,
    pending: VecDeque<Batch>,
    completed: BTreeMap<String, ConsolidationSummary>,
    // A legacy completion has no digest and retains its ID-only semantics.
    #[serde(default)]
    completed_digests: BTreeMap<String, String>,
}

fn batch_digest(records: &[RunRecord]) -> Result<String, LayeredFileError> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(records)?)
    ))
}

/// Persistent queue plus layered recall for exactly one host-authorized scope.
///
/// Open each scope in a trusted local directory. Writers use an OS file lock
/// and commit the queue and memory together with a same-directory rename.
/// Use a filesystem supporting exclusive file locking and atomic replacement.
#[derive(Debug, Clone)]
pub struct FileLayeredMemory {
    root: PathBuf,
    scope: MemoryScope,
}

impl FileLayeredMemory {
    /// Open or initialize a directory dedicated to a tenant or project.
    pub async fn open(
        root: impl AsRef<Path>,
        scope: MemoryScope,
    ) -> Result<Self, LayeredFileError> {
        if scope.tenant.trim().is_empty()
            || scope
                .project
                .as_deref()
                .is_some_and(|p| p.trim().is_empty())
        {
            return Err(LayeredFileError::Scope);
        }
        let root = root.as_ref().to_path_buf();
        let root = tokio::task::spawn_blocking(move || {
            fs::create_dir_all(&root)?;
            fs::canonicalize(root)
        })
        .await??;
        let store = Self { root, scope };
        store.access(true, |_| Ok(((), false))).await?;
        Ok(store)
    }

    /// Authorized scope used by this store.
    pub fn scope(&self) -> &MemoryScope {
        &self.scope
    }

    /// Durably queue an authorized consolidation batch.
    ///
    /// The host supplies the stable batch identifier. Pending and completed
    /// submissions must match the exact prior batch. Legacy completed batches
    /// without a digest still deduplicate by ID alone.
    pub async fn enqueue(
        &self,
        id: String,
        records: Vec<RunRecord>,
    ) -> Result<(), LayeredFileError> {
        if id.trim().is_empty()
            || id.len() > 256
            || records.is_empty()
            || records.len() > MAX_BATCH_RECORDS
            || records.iter().any(|r| {
                r.run_id.trim().is_empty()
                    || r.content.len() > MAX_RECORD_BYTES
                    || r.run_id.len() > 256
                    || r.topic.as_ref().is_some_and(|t| t.len() > 1024)
            })
        {
            return Err(LayeredFileError::InvalidBatch);
        }
        if records
            .iter()
            .any(|r| !r.authorized || r.scope != self.scope)
        {
            return Err(LayeredFileError::Scope);
        }
        self.transaction(move |state| {
            if state.completed.contains_key(&id) {
                if let Some(expected) = state.completed_digests.get(&id) {
                    if batch_digest(&records)? != *expected {
                        return Err(LayeredFileError::Conflict);
                    }
                }
                return Ok(((), false));
            }
            if let Some(batch) = state.pending.iter().find(|b| b.id == id) {
                return if batch.records == records {
                    Ok(((), false))
                } else {
                    Err(LayeredFileError::Conflict)
                };
            }
            if state.pending.len() >= MAX_PENDING {
                return Err(LayeredFileError::Capacity);
            }
            state.pending.push_back(Batch { id, records });
            Ok(((), true))
        })
        .await
    }

    /// Consolidate one batch and persist its receipt in the same transaction.
    pub async fn drain_one(&self) -> Result<Option<ConsolidationSummary>, LayeredFileError> {
        self.transaction(move |state| {
            let Some(batch) = state.pending.pop_front() else {
                return Ok((None, false));
            };
            let digest = batch_digest(&batch.records)?;
            let summary = state.memory.consolidate(batch.id, &batch.records);
            state
                .completed_digests
                .insert(summary.batch_id.clone(), digest);
            state
                .completed
                .insert(summary.batch_id.clone(), summary.clone());
            Ok((Some(summary), true))
        })
        .await
    }

    /// Run consolidation on a schedule. The host owns the worker's lifetime.
    ///
    /// The worker returns an error if a batch cannot be persisted, leaving
    /// that batch queued. Hosts may observe the error and restart the worker.
    pub async fn run(&self, interval: Duration) -> Result<(), LayeredFileError> {
        if interval.is_zero() {
            return Err(LayeredFileError::InvalidBatch);
        }
        let mut timer = tokio::time::interval(interval);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            timer.tick().await;
            self.drain_one().await?;
        }
    }

    /// Read a persisted consolidation receipt.
    pub async fn receipt(
        &self,
        id: String,
    ) -> Result<Option<ConsolidationSummary>, LayeredFileError> {
        self.transaction(move |state| Ok((state.completed.get(&id).cloned(), false)))
            .await
    }

    /// Read up to 100 entries for a trusted host to inspect and verify.
    ///
    /// Includes candidates and revoked entries for audit. These results are not
    /// the recall set used for model injection.
    pub async fn entries(&self, limit: usize) -> Result<Vec<KnowledgeEntry>, LayeredFileError> {
        self.transaction(move |state| {
            let entries = state
                .memory
                .entries()
                .take(limit.min(100))
                .cloned()
                .collect();
            Ok((entries, false))
        })
        .await
    }

    /// Activate a candidate after the trusted host has verified its evidence.
    pub async fn activate(&self, entry: String, verifier: String) -> Result<(), LayeredFileError> {
        if verifier.trim().is_empty() || verifier.len() > 256 {
            return Err(LayeredFileError::InvalidBatch);
        }
        self.transaction(move |state| {
            state.memory.activate(&entry, verifier)?;
            Ok(((), true))
        })
        .await
    }

    /// Read active, citation-bearing memory for a query.
    pub async fn recall(
        &self,
        query: String,
        budget: usize,
    ) -> Result<InjectionResult, LayeredFileError> {
        self.transaction(move |state| {
            let recall = state.memory.inject(&state.scope, &query, budget);
            Ok((recall, false))
        })
        .await
    }

    /// Expire a bounded number of old sources and invalidate derived entries.
    pub async fn expire_before(
        &self,
        before_ms: u64,
        limit: usize,
    ) -> Result<usize, LayeredFileError> {
        self.transaction(move |state| {
            let expired = state
                .memory
                .expire_runs(&state.scope, before_ms, limit.min(100));
            Ok((expired, expired > 0))
        })
        .await
    }

    /// Revoke a source and all its derived content under the store's scope.
    pub async fn revoke_source(&self, id: String) -> Result<(), LayeredFileError> {
        self.transaction(move |state| {
            state.memory.revoke_source(&id);
            Ok(((), true))
        })
        .await
    }

    async fn transaction<T: Send + 'static>(
        &self,
        update: impl FnOnce(&mut State) -> Result<(T, bool), LayeredFileError> + Send + 'static,
    ) -> Result<T, LayeredFileError> {
        self.access(false, update).await
    }

    async fn access<T: Send + 'static>(
        &self,
        initialize: bool,
        update: impl FnOnce(&mut State) -> Result<(T, bool), LayeredFileError> + Send + 'static,
    ) -> Result<T, LayeredFileError> {
        let store = self.clone();
        tokio::task::spawn_blocking(move || {
            let lock = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(store.root.join("layered.lock"))?;
            FileExt::lock(&lock)?;
            let path = store.root.join("layered.json");
            let mut created = false;
            let mut state = match File::open(&path) {
                Ok(file) => {
                    let mut data = Vec::new();
                    file.take(MAX_STATE_BYTES + 1).read_to_end(&mut data)?;
                    if data.len() as u64 > MAX_STATE_BYTES {
                        return Err(LayeredFileError::Capacity);
                    }
                    serde_json::from_slice::<State>(&data)?
                }
                Err(error) if initialize && error.kind() == std::io::ErrorKind::NotFound => {
                    created = true;
                    State {
                        version: 1,
                        scope: store.scope.clone(),
                        memory: LayeredMemory::new(),
                        pending: VecDeque::new(),
                        completed: BTreeMap::new(),
                        completed_digests: BTreeMap::new(),
                    }
                }
                Err(error) => return Err(error.into()),
            };
            if state.version != 1 {
                return Err(LayeredFileError::Version);
            }
            if state.scope != store.scope {
                return Err(LayeredFileError::Scope);
            }
            let (value, changed) = update(&mut state)?;
            if created || changed {
                let bytes = serde_json::to_vec(&state)?;
                if bytes.len() as u64 > MAX_STATE_BYTES {
                    return Err(LayeredFileError::Capacity);
                }
                let temporary = store
                    .root
                    .join(format!(".layered-{}.tmp", uuid::Uuid::new_v4()));
                let result = (|| -> Result<(), std::io::Error> {
                    let mut file = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&temporary)?;
                    file.write_all(&bytes)?;
                    file.sync_all()?;
                    drop(file);
                    fs::rename(&temporary, &path)?;
                    #[cfg(unix)]
                    File::open(&store.root)?.sync_all()?;
                    Ok(())
                })();
                if result.is_err() {
                    let _ = fs::remove_file(temporary);
                }
                result?;
            }
            Ok(value)
        })
        .await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn completed_batch_binds_payload_and_legacy_receipts_still_open() {
        let directory = tempfile::tempdir().unwrap();
        let scope = MemoryScope::tenant("t");
        let store = FileLayeredMemory::open(directory.path(), scope.clone())
            .await
            .unwrap();
        let mut record = RunRecord {
            run_id: "r".into(),
            scope: scope.clone(),
            topic: None,
            version: 1,
            content: "first".into(),
            authorized: true,
            updated_at_ms: 1,
        };
        store
            .enqueue("id".into(), vec![record.clone()])
            .await
            .unwrap();
        store.drain_one().await.unwrap();
        let store = FileLayeredMemory::open(directory.path(), scope.clone())
            .await
            .unwrap();
        store
            .enqueue("id".into(), vec![record.clone()])
            .await
            .unwrap();
        record.content = "different".into();
        assert!(matches!(
            store.enqueue("id".into(), vec![record.clone()]).await,
            Err(LayeredFileError::Conflict)
        ));
        let path = directory.path().join("layered.json");
        let mut legacy: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("completed_digests")
            .unwrap();
        fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let store = FileLayeredMemory::open(directory.path(), scope)
            .await
            .unwrap();
        store.enqueue("id".into(), vec![record]).await.unwrap();
        assert!(store.drain_one().await.unwrap().is_none());
        assert_eq!(store.entries(1).await.unwrap()[0].body, "first");
        fs::rename(&path, directory.path().join("missing.json")).unwrap();
        assert!(matches!(
            store.recall("first".into(), 1024).await,
            Err(LayeredFileError::Io(_))
        ));
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn pending_batch_survives_a_reopen_and_drains_once_across_workers() {
        let directory = tempfile::tempdir().unwrap();
        let scope = MemoryScope::tenant("tenant");
        let first = FileLayeredMemory::open(directory.path(), scope.clone())
            .await
            .unwrap();
        let record = RunRecord {
            run_id: "run".into(),
            scope: scope.clone(),
            topic: Some("topic".into()),
            version: 1,
            content: "verified observation".into(),
            authorized: true,
            updated_at_ms: 1,
        };
        first
            .enqueue("batch".into(), vec![record.clone()])
            .await
            .unwrap();
        let mut different = record;
        different.content = "changed data".into();
        assert!(matches!(
            first.enqueue("batch".into(), vec![different]).await,
            Err(LayeredFileError::Conflict)
        ));
        drop(first);
        let a = FileLayeredMemory::open(directory.path(), scope.clone())
            .await
            .unwrap();
        let b = FileLayeredMemory::open(directory.path(), scope)
            .await
            .unwrap();
        let (a_result, b_result) = tokio::join!(a.drain_one(), b.drain_one());
        assert_ne!(a_result.unwrap().is_some(), b_result.unwrap().is_some());
        let receipt = a.receipt("batch".into()).await.unwrap().unwrap();
        assert_eq!(receipt.created, 1);
        let candidate = a.entries(1).await.unwrap().pop().unwrap();
        a.activate(candidate.id, "verified-by-host".into())
            .await
            .unwrap();
        assert_eq!(
            b.recall("verified observation".into(), 8_192)
                .await
                .unwrap()
                .items
                .len(),
            1
        );
        b.revoke_source("run".into()).await.unwrap();
        assert!(a
            .recall("verified observation".into(), 8_192)
            .await
            .unwrap()
            .items
            .is_empty());
        assert!(matches!(
            FileLayeredMemory::open(directory.path(), MemoryScope::tenant("foreign")).await,
            Err(LayeredFileError::Scope)
        ));
    }
}
