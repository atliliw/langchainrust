//! Controlled experience memory (0.36.0).
//!
//! Experience is deliberately separate from conversational memory. A record is
//! a candidate until explicit validation and activation; only `Active` records
//! are returned for new work, and every state change is an explicit operation
//! with compare-and-swap on `revision`.
//!
//! Scope matching is exact: a record with a tenant/user/project/task value is
//! returned only for the identical context. Vector similarity never bypasses
//! this check. The file backend is single-process and single-machine; use the
//! memory backend in tests.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// Host-provided scope for an experience record or query.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperienceScope {
    /// Tenant id, when the host namespaces by tenant.
    pub tenant: Option<String>,
    /// User id.
    pub user: Option<String>,
    /// Project id.
    pub project: Option<String>,
    /// Task family or task id.
    pub task: Option<String>,
}

impl ExperienceScope {
    /// Returns `true` when every field is identical. Missing context never
    /// widens a match.
    pub fn matches(&self, required: &Self) -> bool {
        self == required
    }
}

/// Lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperienceState {
    /// Proposed, not verified.
    Candidate,
    /// Verified with explicit evidence.
    Validated,
    /// Allowed in default retrieval.
    Active,
    /// Known bad; retained for audit.
    Invalidated,
    /// Explicitly withdrawn; retained for audit.
    Revoked,
}

/// Where an experience came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceRef {
    /// A durable run.
    Run {
        /// Run id.
        run_id: String,
    },
    /// One journal event.
    Event {
        /// Run id.
        run_id: String,
        /// Sequence number.
        seq: u64,
    },
    /// A feedback record.
    Feedback {
        /// Feedback id.
        feedback_id: String,
    },
    /// Anything outside the framework.
    External {
        /// Caller-owned reference.
        reference: String,
    },
}

/// Verification evidence. The framework stores the reference; it does not judge
/// whether the evidence is true.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRef {
    /// Reference to a test, report, run, feedback record or external document.
    pub reference: String,
    /// Optional note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// One versioned experience record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceRecord {
    /// Stable id shared by all versions.
    pub id: String,
    /// Version, starting at 1.
    pub version: u64,
    /// CAS revision within this version.
    pub revision: u64,
    /// Experience text. Treat as untrusted data when injecting into a prompt.
    pub content: String,
    /// Exact retrieval scope.
    pub scope: ExperienceScope,
    /// Provenance.
    pub sources: Vec<SourceRef>,
    /// Verification evidence.
    pub evidence: Vec<EvidenceRef>,
    /// Lifecycle state.
    pub state: ExperienceState,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
    /// Reason for invalidation/revocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Request to create a candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperienceDraft {
    /// Experience text.
    pub content: String,
    /// Retrieval scope.
    pub scope: ExperienceScope,
    /// Provenance.
    pub sources: Vec<SourceRef>,
}

/// Experience storage failure.
#[derive(Debug, thiserror::Error)]
pub enum ExperienceError {
    /// No record with this id/version.
    #[error("experience not found: {0}")]
    NotFound(String),
    /// The record changed since `expected_revision`.
    #[error("experience revision conflict: expected {expected}, found {found}")]
    Conflict {
        /// Expected revision.
        expected: u64,
        /// Actual revision.
        found: u64,
    },
    /// The requested transition is not allowed from the current state.
    #[error("invalid experience transition: {0}")]
    InvalidTransition(String),
    /// Validation requires at least one evidence reference.
    #[error("experience cannot be validated without evidence")]
    MissingEvidence,
    /// Backend failure.
    #[error("experience store: {0}")]
    Backend(String),
}

/// Experience persistence and state-machine contract.
#[async_trait]
pub trait ExperienceStore: Send + Sync {
    /// Creates a new candidate (`version = 1`, `revision = 0`).
    async fn create_candidate(
        &self,
        draft: ExperienceDraft,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// Attaches evidence. Allowed in `Candidate` and `Validated`.
    async fn attach_evidence(
        &self,
        id: &str,
        version: u64,
        evidence: EvidenceRef,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// `Candidate -> Validated`, requiring evidence.
    async fn validate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// `Validated -> Active`.
    async fn activate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// Non-revoked -> `Invalidated`.
    async fn invalidate(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// Any non-revoked -> `Revoked`; revoked records stay for audit.
    async fn revoke(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// Creates the next version as a fresh `Candidate`; the previous version is
    /// left unchanged.
    async fn revise(
        &self,
        id: &str,
        from_version: u64,
        content: &str,
        scope: ExperienceScope,
        sources: Vec<SourceRef>,
    ) -> Result<ExperienceRecord, ExperienceError>;
    /// Loads one version.
    async fn get(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Option<ExperienceRecord>, ExperienceError>;
    /// Returns the version numbers for `id`, ascending.
    async fn versions(&self, id: &str) -> Result<Vec<u64>, ExperienceError>;
    /// Returns active records whose scope matches exactly.
    async fn query_active(
        &self,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError>;
}

/// Process-local store for tests and single-process applications.
#[derive(Default)]
pub struct MemoryExperienceStore {
    records: Mutex<HashMap<String, Vec<ExperienceRecord>>>,
}

impl MemoryExperienceStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    async fn mutate<F>(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
        apply: F,
    ) -> Result<ExperienceRecord, ExperienceError>
    where
        F: FnOnce(&mut ExperienceRecord) -> Result<(), ExperienceError>,
    {
        let mut records = self.records.lock().await;
        let versions = records
            .get_mut(id)
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{version}")))?;
        let record = versions
            .iter_mut()
            .find(|record| record.version == version)
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{version}")))?;
        if record.revision != expected_revision {
            return Err(ExperienceError::Conflict {
                expected: expected_revision,
                found: record.revision,
            });
        }
        apply(record)?;
        record.revision += 1;
        Ok(record.clone())
    }
}

#[async_trait]
impl ExperienceStore for MemoryExperienceStore {
    async fn create_candidate(
        &self,
        draft: ExperienceDraft,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let record = new_record(Uuid::now_v7().to_string(), 1, draft);
        self.records
            .lock()
            .await
            .entry(record.id.clone())
            .or_default()
            .push(record.clone());
        Ok(record)
    }

    async fn attach_evidence(
        &self,
        id: &str,
        version: u64,
        evidence: EvidenceRef,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if !matches!(
                record.state,
                ExperienceState::Candidate | ExperienceState::Validated
            ) {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot attach evidence in {:?}",
                    record.state
                )));
            }
            record.evidence.push(evidence);
            Ok(())
        })
        .await
    }

    async fn validate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if record.state != ExperienceState::Candidate {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot validate from {:?}",
                    record.state
                )));
            }
            if record.evidence.is_empty() {
                return Err(ExperienceError::MissingEvidence);
            }
            record.state = ExperienceState::Validated;
            Ok(())
        })
        .await
    }

    async fn activate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if record.state != ExperienceState::Validated {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot activate from {:?}",
                    record.state
                )));
            }
            record.state = ExperienceState::Active;
            Ok(())
        })
        .await
    }

    async fn invalidate(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let reason = reason.to_string();
        self.mutate(id, version, expected_revision, |record| {
            if record.state == ExperienceState::Revoked {
                return Err(ExperienceError::InvalidTransition(
                    "revoked records cannot be invalidated".to_string(),
                ));
            }
            record.state = ExperienceState::Invalidated;
            record.reason = Some(reason);
            Ok(())
        })
        .await
    }

    async fn revoke(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let reason = reason.to_string();
        self.mutate(id, version, expected_revision, |record| {
            if record.state == ExperienceState::Revoked {
                return Ok(());
            }
            record.state = ExperienceState::Revoked;
            record.reason = Some(reason);
            Ok(())
        })
        .await
    }

    async fn revise(
        &self,
        id: &str,
        from_version: u64,
        content: &str,
        scope: ExperienceScope,
        sources: Vec<SourceRef>,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let mut records = self.records.lock().await;
        let versions = records
            .get_mut(id)
            .ok_or_else(|| ExperienceError::NotFound(id.to_string()))?;
        let previous = versions
            .iter()
            .find(|record| record.version == from_version)
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{from_version}")))?;
        if previous.state == ExperienceState::Revoked {
            return Err(ExperienceError::InvalidTransition(
                "revoked experience cannot be revised".to_string(),
            ));
        }
        let version = versions
            .iter()
            .map(|record| record.version)
            .max()
            .unwrap_or(0)
            + 1;
        let record = new_record(
            id.to_string(),
            version,
            ExperienceDraft {
                content: content.to_string(),
                scope,
                sources,
            },
        );
        versions.push(record.clone());
        Ok(record)
    }

    async fn get(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        Ok(self.records.lock().await.get(id).and_then(|versions| {
            versions
                .iter()
                .find(|record| record.version == version)
                .cloned()
        }))
    }

    async fn versions(&self, id: &str) -> Result<Vec<u64>, ExperienceError> {
        Ok(self
            .records
            .lock()
            .await
            .get(id)
            .map(|versions| {
                let mut versions: Vec<u64> = versions.iter().map(|r| r.version).collect();
                versions.sort_unstable();
                versions
            })
            .unwrap_or_default())
    }

    async fn query_active(
        &self,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let records = self.records.lock().await;
        let mut matches: Vec<ExperienceRecord> = records
            .values()
            .flatten()
            .filter(|record| record.state == ExperienceState::Active)
            .filter(|record| record.scope.matches(scope))
            .cloned()
            .collect();
        sort_experience(&mut matches);
        matches.truncate(limit);
        Ok(matches)
    }
}

/// Single-process, single-machine file store.
///
/// One JSON file per `(id, version)`. Operations are serialized by an in-process
/// mutex; this backend does not provide cross-process CAS.
pub struct FileExperienceStore {
    dir: PathBuf,
    lock: Arc<Mutex<()>>,
}

fn directory_lock(dir: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<StdMutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let locks = LOCKS.get_or_init(|| StdMutex::new(HashMap::new()));
    let mut locks = locks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    locks.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = locks.get(dir).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(dir.to_path_buf(), Arc::downgrade(&lock));
    lock
}

impl FileExperienceStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ExperienceError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            ExperienceError::Backend(format!("create {}: {error}", dir.display()))
        })?;
        let dir = dir.canonicalize().map_err(|error| {
            ExperienceError::Backend(format!("canonicalize {}: {error}", dir.display()))
        })?;
        let lock = directory_lock(&dir);
        Ok(Self { dir, lock })
    }

    fn path(&self, id: &str, version: u64) -> PathBuf {
        self.dir.join(format!("{}-v{version}.json", encode_id(id)))
    }

    async fn read(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        read_record(&self.path(id, version)).await
    }

    async fn write(&self, record: &ExperienceRecord) -> Result<(), ExperienceError> {
        let path = self.path(&record.id, record.version);
        let tmp = self.dir.join(format!(
            ".{}-v{}.{}.tmp",
            encode_id(&record.id),
            record.version,
            unique_suffix()
        ));
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|error| ExperienceError::Backend(error.to_string()))?;
        tokio::fs::write(&tmp, &bytes).await.map_err(|error| {
            ExperienceError::Backend(format!("write {}: {error}", tmp.display()))
        })?;
        tokio::fs::rename(&tmp, &path).await.map_err(|error| {
            ExperienceError::Backend(format!("publish {}: {error}", path.display()))
        })
    }

    async fn mutate<F>(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
        apply: F,
    ) -> Result<ExperienceRecord, ExperienceError>
    where
        F: FnOnce(&mut ExperienceRecord) -> Result<(), ExperienceError>,
    {
        let _guard = self.lock.lock().await;
        let mut record = self
            .read(id, version)
            .await?
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{version}")))?;
        if record.revision != expected_revision {
            return Err(ExperienceError::Conflict {
                expected: expected_revision,
                found: record.revision,
            });
        }
        apply(&mut record)?;
        record.revision += 1;
        self.write(&record).await?;
        Ok(record)
    }
}

#[async_trait]
impl ExperienceStore for FileExperienceStore {
    async fn create_candidate(
        &self,
        draft: ExperienceDraft,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let _guard = self.lock.lock().await;
        let record = new_record(Uuid::now_v7().to_string(), 1, draft);
        self.write(&record).await?;
        Ok(record)
    }

    async fn attach_evidence(
        &self,
        id: &str,
        version: u64,
        evidence: EvidenceRef,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if !matches!(
                record.state,
                ExperienceState::Candidate | ExperienceState::Validated
            ) {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot attach evidence in {:?}",
                    record.state
                )));
            }
            record.evidence.push(evidence);
            Ok(())
        })
        .await
    }

    async fn validate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if record.state != ExperienceState::Candidate {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot validate from {:?}",
                    record.state
                )));
            }
            if record.evidence.is_empty() {
                return Err(ExperienceError::MissingEvidence);
            }
            record.state = ExperienceState::Validated;
            Ok(())
        })
        .await
    }

    async fn activate(
        &self,
        id: &str,
        version: u64,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        self.mutate(id, version, expected_revision, |record| {
            if record.state != ExperienceState::Validated {
                return Err(ExperienceError::InvalidTransition(format!(
                    "cannot activate from {:?}",
                    record.state
                )));
            }
            record.state = ExperienceState::Active;
            Ok(())
        })
        .await
    }

    async fn invalidate(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let reason = reason.to_string();
        self.mutate(id, version, expected_revision, |record| {
            if record.state == ExperienceState::Revoked {
                return Err(ExperienceError::InvalidTransition(
                    "revoked records cannot be invalidated".to_string(),
                ));
            }
            record.state = ExperienceState::Invalidated;
            record.reason = Some(reason);
            Ok(())
        })
        .await
    }

    async fn revoke(
        &self,
        id: &str,
        version: u64,
        reason: &str,
        expected_revision: u64,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let reason = reason.to_string();
        self.mutate(id, version, expected_revision, |record| {
            if record.state == ExperienceState::Revoked {
                return Ok(());
            }
            record.state = ExperienceState::Revoked;
            record.reason = Some(reason);
            Ok(())
        })
        .await
    }

    async fn revise(
        &self,
        id: &str,
        from_version: u64,
        content: &str,
        scope: ExperienceScope,
        sources: Vec<SourceRef>,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let _guard = self.lock.lock().await;
        let previous = self
            .read(id, from_version)
            .await?
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{from_version}")))?;
        if previous.state == ExperienceState::Revoked {
            return Err(ExperienceError::InvalidTransition(
                "revoked experience cannot be revised".to_string(),
            ));
        }
        let versions = self.versions(id).await?;
        let version = versions.into_iter().max().unwrap_or(0) + 1;
        let record = new_record(
            id.to_string(),
            version,
            ExperienceDraft {
                content: content.to_string(),
                scope,
                sources,
            },
        );
        self.write(&record).await?;
        Ok(record)
    }

    async fn get(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        self.read(id, version).await
    }

    async fn versions(&self, id: &str) -> Result<Vec<u64>, ExperienceError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let prefix = format!("{}-v", encode_id(id));
        let mut versions = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|error| ExperienceError::Backend(error.to_string()))?
        {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if let Some(rest) = name.strip_prefix(&prefix) {
                if let Some(version) = rest.strip_suffix(".json") {
                    if let Ok(version) = version.parse::<u64>() {
                        versions.push(version);
                    }
                }
            }
        }
        versions.sort_unstable();
        Ok(versions)
    }

    async fn query_active(
        &self,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut matches = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|error| ExperienceError::Backend(error.to_string()))?
        {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Some(record) = read_record(&path).await? {
                if record.state == ExperienceState::Active && record.scope.matches(scope) {
                    matches.push(record);
                }
            }
        }
        sort_experience(&mut matches);
        matches.truncate(limit);
        Ok(matches)
    }
}

fn new_record(id: String, version: u64, draft: ExperienceDraft) -> ExperienceRecord {
    ExperienceRecord {
        id,
        version,
        revision: 0,
        content: draft.content,
        scope: draft.scope,
        sources: draft.sources,
        evidence: Vec::new(),
        state: ExperienceState::Candidate,
        created_at_ms: now_ms(),
        reason: None,
    }
}

fn sort_experience(records: &mut [ExperienceRecord]) {
    records.sort_by(|left, right| {
        left.created_at_ms
            .cmp(&right.created_at_ms)
            .then_with(|| left.id.cmp(&right.id))
            .then_with(|| left.version.cmp(&right.version))
    });
}

async fn read_record(path: &Path) -> Result<Option<ExperienceRecord>, ExperienceError> {
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|error| {
            ExperienceError::Backend(format!("parse {}: {error}", path.display()))
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(ExperienceError::Backend(format!(
            "read {}: {error}",
            path.display()
        ))),
    }
}

fn encode_id(id: &str) -> String {
    let mut encoded = String::with_capacity(id.len() * 2);
    for byte in id.as_bytes() {
        use std::fmt::Write;
        let _ = write!(encoded, "{byte:02x}");
    }
    encoded
}

fn unique_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos}", std::process::id())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

// Keep the crate-level uuid dependency optional-free by using a tiny local
// generator instead of adding another public dependency surface.
struct Uuid;

impl Uuid {
    fn now_v7() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        format!("exp-{nanos:x}-{}", unique_suffix())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(project: &str) -> ExperienceScope {
        ExperienceScope {
            project: Some(project.to_string()),
            ..Default::default()
        }
    }

    async fn active(store: &dyn ExperienceStore, project: &str) -> ExperienceRecord {
        let record = store
            .create_candidate(ExperienceDraft {
                content: "pin Rust 1.85".to_string(),
                scope: scope(project),
                sources: vec![SourceRef::Run {
                    run_id: "run-1".to_string(),
                }],
            })
            .await
            .unwrap();
        store
            .attach_evidence(
                &record.id,
                record.version,
                EvidenceRef {
                    reference: "ci:msrv".to_string(),
                    note: None,
                },
                record.revision,
            )
            .await
            .unwrap();
        let validated = store
            .validate(&record.id, record.version, record.revision + 1)
            .await
            .unwrap();
        store
            .activate(&record.id, record.version, validated.revision)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn candidates_cannot_activate_without_validation() {
        let store = MemoryExperienceStore::new();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "x".to_string(),
                scope: scope("p"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        assert!(matches!(
            store
                .activate(&record.id, record.version, record.revision)
                .await,
            Err(ExperienceError::InvalidTransition(_))
        ));
        assert!(matches!(
            store
                .validate(&record.id, record.version, record.revision)
                .await,
            Err(ExperienceError::MissingEvidence)
        ));
    }

    #[tokio::test]
    async fn cas_rejects_stale_revision_and_scopes_are_exact() {
        let store = MemoryExperienceStore::new();
        let record = active(&store, "project-a").await;
        assert!(matches!(
            store
                .invalidate(&record.id, record.version, "stale", 0)
                .await,
            Err(ExperienceError::Conflict { .. })
        ));
        assert_eq!(
            store
                .query_active(&scope("project-a"), 10)
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(store
            .query_active(&scope("project-b"), 10)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .query_active(&ExperienceScope::default(), 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn revision_creates_a_new_candidate_and_revoke_persists() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path().join("experience")).unwrap();
        let record = active(&store, "project-a").await;
        let revision = store
            .revise(
                &record.id,
                record.version,
                "pin Rust 1.85 and test on it",
                scope("project-a"),
                record.sources.clone(),
            )
            .await
            .unwrap();
        assert_eq!(revision.version, record.version + 1);
        assert_eq!(revision.state, ExperienceState::Candidate);
        let old = store
            .get(&record.id, record.version)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(old.state, ExperienceState::Active);

        store
            .revoke(&record.id, record.version, "obsolete", old.revision)
            .await
            .unwrap();
        drop(store);
        let reopened = FileExperienceStore::new(dir.path().join("experience")).unwrap();
        assert_eq!(
            reopened
                .get(&record.id, record.version)
                .await
                .unwrap()
                .unwrap()
                .state,
            ExperienceState::Revoked
        );
        assert!(reopened
            .query_active(&scope("project-a"), 10)
            .await
            .unwrap()
            .iter()
            .all(|record| record.version != 1));
    }

    #[tokio::test]
    async fn separate_store_instances_share_the_revision_cas_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experience");
        let first = FileExperienceStore::new(&path).unwrap();
        let second = FileExperienceStore::new(&path).unwrap();
        let record = first
            .create_candidate(ExperienceDraft {
                content: "pin Rust 1.85".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let evidence = EvidenceRef {
            reference: "ci:msrv".to_string(),
            note: None,
        };
        let (left, right) = tokio::join!(
            first.attach_evidence(&record.id, 1, evidence.clone(), 0),
            second.attach_evidence(&record.id, 1, evidence, 0),
        );
        assert_ne!(left.is_ok(), right.is_ok());
        let errors: Vec<_> = [left, right].into_iter().filter_map(Result::err).collect();
        assert_eq!(errors.len(), 1);
        assert!(matches!(errors[0], ExperienceError::Conflict { .. }));
        let stored = first.get(&record.id, 1).await.unwrap().unwrap();
        assert_eq!(stored.revision, 1);
        assert_eq!(stored.evidence.len(), 1);
    }
}
