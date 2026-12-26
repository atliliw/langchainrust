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

/// Persisted experience schema version.
pub const EXPERIENCE_SCHEMA_VERSION: u32 = 1;

/// How far a recorded use progressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperienceUsageState {
    /// The request was prepared but not yet sent. It is auditable but does not
    /// count as a use.
    Prepared,
    /// The framework attempted to start the model request. Usage statistics
    /// count this state, but it does not prove the remote model received or
    /// completed anything.
    ///
    /// Writing this state and invoking the model are separate asynchronous
    /// operations. A timeout while the write is in flight, or a process crash
    /// between the write and the call, can leave `Started` for a request that
    /// never ran; a failed write can leave a request without `Started`.
    #[default]
    Started,
}

/// One recorded use of an experience version.
///
/// The framework does not infer usage: callers record it when they inject an
/// experience into a run; the offline experiment runner records case-level
/// uses of the validated group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperienceUsage {
    /// Experience id.
    pub experience_id: String,
    /// Experience version.
    pub version: u64,
    /// Run that used it, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Experiment or regression case that used it, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub case_id: Option<String>,
    /// Record time (Unix ms).
    pub used_at_ms: u64,
    /// Progress of this use. Records written before this field existed load as
    /// [`ExperienceUsageState::Started`].
    #[serde(default)]
    pub state: ExperienceUsageState,
}

impl ExperienceUsage {
    /// Records a run-level use.
    pub fn for_run(
        experience_id: impl Into<String>,
        version: u64,
        run_id: impl Into<String>,
    ) -> Self {
        Self {
            experience_id: experience_id.into(),
            version,
            run_id: Some(run_id.into()),
            case_id: None,
            used_at_ms: now_ms(),
            state: ExperienceUsageState::Started,
        }
    }

    /// Records a case-level use (experiment or regression).
    pub fn for_case(
        experience_id: impl Into<String>,
        version: u64,
        case_id: impl Into<String>,
    ) -> Self {
        Self {
            experience_id: experience_id.into(),
            version,
            run_id: None,
            case_id: Some(case_id.into()),
            used_at_ms: now_ms(),
            state: ExperienceUsageState::Started,
        }
    }

    /// Records a run-level prepared use.
    pub fn prepared_for_run(
        experience_id: impl Into<String>,
        version: u64,
        run_id: impl Into<String>,
    ) -> Self {
        Self {
            state: ExperienceUsageState::Prepared,
            ..Self::for_run(experience_id, version, run_id)
        }
    }

    /// Records a case-level prepared use.
    pub fn prepared_for_case(
        experience_id: impl Into<String>,
        version: u64,
        case_id: impl Into<String>,
    ) -> Self {
        Self {
            state: ExperienceUsageState::Prepared,
            ..Self::for_case(experience_id, version, case_id)
        }
    }

    /// Overrides the progress state.
    pub fn with_state(mut self, state: ExperienceUsageState) -> Self {
        self.state = state;
        self
    }
}

fn default_experience_schema_version() -> u32 {
    EXPERIENCE_SCHEMA_VERSION
}

/// One versioned experience record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceRecord {
    /// Schema version. Records written before 0.36.0 lack the field and load
    /// as version 1.
    #[serde(default = "default_experience_schema_version")]
    pub schema_version: u32,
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
    /// Records that one version was used by a run or case.
    ///
    /// Repeated identical uses (same experience/version/run/case) are stored
    /// once.
    async fn record_usage(&self, usage: ExperienceUsage) -> Result<(), ExperienceError>;
    /// Lists recorded uses for one version, oldest first.
    async fn usages(&self, id: &str, version: u64)
        -> Result<Vec<ExperienceUsage>, ExperienceError>;
    /// Lists every stored version, sorted by id then version.
    async fn list_all(&self) -> Result<Vec<ExperienceRecord>, ExperienceError>;
    /// Inserts a record without overwriting an existing id/version.
    ///
    /// Returns `true` when inserted and `false` when that version already
    /// exists. Used by import; normal lifecycle writes go through the
    /// transition methods.
    async fn import_record(&self, record: ExperienceRecord) -> Result<bool, ExperienceError>;

    /// Persists a source-team revocation marker.
    ///
    /// The default refuses, so a store that cannot keep the marker never
    /// silently accepts a revocation that would be forgotten. Backends that
    /// support sharing override this and
    /// [`is_share_revoked`](Self::is_share_revoked).
    async fn record_share_revocation(
        &self,
        _share_id: &str,
        _experience_id: &str,
        _version: u64,
        _recipient_scope: &ExperienceScope,
    ) -> Result<(), ExperienceError> {
        Err(ExperienceError::Backend(
            "this store does not persist share revocations".to_string(),
        ))
    }

    /// Returns whether a source-team revocation marker exists.
    ///
    /// Import checks this before creating a candidate, so a revocation that
    /// arrives before the record still blocks a later import.
    async fn is_share_revoked(
        &self,
        _share_id: &str,
        _experience_id: &str,
        _version: u64,
        _recipient_scope: &ExperienceScope,
    ) -> Result<bool, ExperienceError> {
        Ok(false)
    }

    /// Checks every inherited revocation and creates the candidate in one
    /// concurrency boundary.
    ///
    /// Returns `Ok(None)` when any source already revoked this version. The
    /// default is sequential; backends that can take a lock should override it
    /// so a concurrent revocation cannot slip between the check and the write.
    async fn import_shared_candidate(
        &self,
        revocations: &[ShareRevocationKey],
        draft: ExperienceDraft,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        for marker in revocations {
            if self
                .is_share_revoked(
                    &marker.share_id,
                    &marker.experience_id,
                    marker.version,
                    &draft.scope,
                )
                .await?
            {
                return Ok(None);
            }
        }
        self.create_candidate(draft).await.map(Some)
    }

    /// Persists revocations and revokes matching existing copies atomically.
    ///
    /// Returns one boolean per marker: whether at least one local copy was
    /// revoked by this call. The default is sequential; backends that can take
    /// a lock should override it so an import cannot create a copy between the
    /// marker write and the scan.
    async fn apply_share_revocations(
        &self,
        revocations: &[ShareRevocationKey],
        recipient_scope: &ExperienceScope,
    ) -> Result<Vec<bool>, ExperienceError> {
        let mut matched = vec![false; revocations.len()];
        for marker in revocations {
            self.record_share_revocation(
                &marker.share_id,
                &marker.experience_id,
                marker.version,
                recipient_scope,
            )
            .await?;
        }
        for (index, marker) in revocations.iter().enumerate() {
            let mut records = self.list_all().await?;
            for record in &mut records {
                if !record.scope.matches(recipient_scope)
                    || record.state == ExperienceState::Revoked
                {
                    continue;
                }
                if source_matches_revocation(record, marker) {
                    self.revoke(
                        &record.id,
                        record.version,
                        "source shared a revocation",
                        record.revision,
                    )
                    .await?;
                    matched[index] = true;
                }
            }
        }
        Ok(matched)
    }
}

/// One inherited `share:` source that may have been revoked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareRevocationKey {
    /// Share id used at export time.
    pub share_id: String,
    /// Exported experience id.
    pub experience_id: String,
    /// Exported version.
    pub version: u64,
}

fn source_matches_revocation(record: &ExperienceRecord, marker: &ShareRevocationKey) -> bool {
    let prefix = format!(
        "share:{}:{}:v{}:",
        marker.share_id, marker.experience_id, marker.version
    );
    record.sources.iter().any(|source| {
        matches!(source, SourceRef::External { reference } if reference.starts_with(&prefix))
    })
}

/// Process-local store for tests and single-process applications.
#[derive(Default)]
pub struct MemoryExperienceStore {
    records: Mutex<HashMap<String, Vec<ExperienceRecord>>>,
    usages: Mutex<HashMap<(String, u64), Vec<ExperienceUsage>>>,
    share_revocations: Mutex<HashMap<(String, String, u64), Vec<ExperienceScope>>>,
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
        let mut records = self.records.lock().await;
        let versions = records
            .get_mut(id)
            .ok_or_else(|| ExperienceError::NotFound(id.to_string()))?;
        let target = versions
            .iter()
            .position(|record| record.version == version)
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{version}")))?;
        if versions[target].revision != expected_revision {
            return Err(ExperienceError::Conflict {
                expected: expected_revision,
                found: versions[target].revision,
            });
        }
        if versions[target].state != ExperienceState::Validated {
            return Err(ExperienceError::InvalidTransition(format!(
                "cannot activate from {:?}",
                versions[target].state
            )));
        }
        // One active version per experience: activating a revision retires the
        // previous active version instead of returning both to callers.
        for (index, record) in versions.iter_mut().enumerate() {
            if index != target && record.state == ExperienceState::Active {
                record.state = ExperienceState::Invalidated;
                record.reason = Some(format!("superseded by version {version}"));
                record.revision += 1;
            }
        }
        let record = &mut versions[target];
        record.state = ExperienceState::Active;
        record.reason = None;
        record.revision += 1;
        Ok(record.clone())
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
        let latest = versions
            .iter()
            .map(|record| record.version)
            .max()
            .unwrap_or(0);
        if from_version != latest {
            return Err(ExperienceError::InvalidTransition(format!(
                "revise must start from the latest version (v{latest})"
            )));
        }
        let version = latest + 1;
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
        // Keep only the newest active version per experience id, even if old
        // data still contains multiple active versions.
        let mut latest: HashMap<String, ExperienceRecord> = HashMap::new();
        for record in records
            .values()
            .flatten()
            .filter(|record| record.state == ExperienceState::Active)
            .filter(|record| record.scope.matches(scope))
        {
            match latest.get(&record.id) {
                Some(existing) if existing.version >= record.version => {}
                _ => {
                    latest.insert(record.id.clone(), record.clone());
                }
            }
        }
        let mut matches: Vec<ExperienceRecord> = latest.into_values().collect();
        sort_experience(&mut matches);
        matches.truncate(limit);
        Ok(matches)
    }

    async fn record_usage(&self, usage: ExperienceUsage) -> Result<(), ExperienceError> {
        let mut usages = self.usages.lock().await;
        let entry = usages
            .entry((usage.experience_id.clone(), usage.version))
            .or_default();
        match entry
            .iter_mut()
            .find(|existing| existing.run_id == usage.run_id && existing.case_id == usage.case_id)
        {
            Some(existing) => {
                // Prepared -> Started is the only transition; never downgrade.
                if existing.state == ExperienceUsageState::Prepared
                    && usage.state == ExperienceUsageState::Started
                {
                    existing.state = ExperienceUsageState::Started;
                    existing.used_at_ms = usage.used_at_ms;
                }
            }
            None => entry.push(usage),
        }
        Ok(())
    }

    async fn usages(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Vec<ExperienceUsage>, ExperienceError> {
        let mut usages = self
            .usages
            .lock()
            .await
            .get(&(id.to_string(), version))
            .cloned()
            .unwrap_or_default();
        usages.sort_by_key(|usage| usage.used_at_ms);
        Ok(usages)
    }

    async fn list_all(&self) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let mut records: Vec<ExperienceRecord> = self
            .records
            .lock()
            .await
            .values()
            .flatten()
            .cloned()
            .collect();
        sort_experience(&mut records);
        Ok(records)
    }

    async fn import_record(&self, record: ExperienceRecord) -> Result<bool, ExperienceError> {
        let mut records = self.records.lock().await;
        let versions = records.entry(record.id.clone()).or_default();
        if versions
            .iter()
            .any(|existing| existing.version == record.version)
        {
            return Ok(false);
        }
        versions.push(record);
        Ok(true)
    }

    async fn record_share_revocation(
        &self,
        share_id: &str,
        experience_id: &str,
        version: u64,
        recipient_scope: &ExperienceScope,
    ) -> Result<(), ExperienceError> {
        let mut revocations = self.share_revocations.lock().await;
        let scopes = revocations
            .entry((share_id.to_string(), experience_id.to_string(), version))
            .or_default();
        if !scopes.contains(recipient_scope) {
            scopes.push(recipient_scope.clone());
        }
        Ok(())
    }

    async fn is_share_revoked(
        &self,
        share_id: &str,
        experience_id: &str,
        version: u64,
        recipient_scope: &ExperienceScope,
    ) -> Result<bool, ExperienceError> {
        Ok(self
            .share_revocations
            .lock()
            .await
            .get(&(share_id.to_string(), experience_id.to_string(), version))
            .is_some_and(|scopes| scopes.contains(recipient_scope)))
    }

    async fn import_shared_candidate(
        &self,
        revocations: &[ShareRevocationKey],
        draft: ExperienceDraft,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        // Hold the revocation set across the check and the write. Revocation
        // takes the same guard before scanning records, so either the copy is
        // created before the scan (and gets revoked) or the marker is seen
        // here (and the copy is refused).
        let revocations_guard = self.share_revocations.lock().await;
        for marker in revocations {
            let revoked = revocations_guard
                .get(&(
                    marker.share_id.clone(),
                    marker.experience_id.clone(),
                    marker.version,
                ))
                .is_some_and(|scopes| scopes.contains(&draft.scope));
            if revoked {
                return Ok(None);
            }
        }
        self.create_candidate(draft).await.map(Some)
    }

    async fn apply_share_revocations(
        &self,
        revocations: &[ShareRevocationKey],
        recipient_scope: &ExperienceScope,
    ) -> Result<Vec<bool>, ExperienceError> {
        let mut revocation_guard = self.share_revocations.lock().await;
        for marker in revocations {
            let scopes = revocation_guard
                .entry((
                    marker.share_id.clone(),
                    marker.experience_id.clone(),
                    marker.version,
                ))
                .or_default();
            if !scopes.contains(recipient_scope) {
                scopes.push(recipient_scope.clone());
            }
        }
        let mut matched = vec![false; revocations.len()];
        let mut records = self.records.lock().await;
        for (index, marker) in revocations.iter().enumerate() {
            for versions in records.values_mut() {
                for record in versions {
                    if !record.scope.matches(recipient_scope)
                        || record.state == ExperienceState::Revoked
                    {
                        continue;
                    }
                    if source_matches_revocation(record, marker) {
                        record.state = ExperienceState::Revoked;
                        record.reason = Some("source shared a revocation".to_string());
                        record.revision += 1;
                        matched[index] = true;
                    }
                }
            }
        }
        Ok(matched)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ShareRevocationMarker {
    share_id: String,
    experience_id: String,
    version: u64,
    /// Recipient scope this revocation applies to. Older markers without the
    /// field are treated as global for backward compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scope: Option<ExperienceScope>,
}

/// Single-process, single-machine file store.
///
/// One record per version is written through a fsynced temp file and rename.
/// Mutations are serialized by an in-process lock plus an OS file lock on
/// `.experience.lock`, giving single-machine multi-process CAS for cooperating
/// stores. Writers that bypass this API are not coordinated.
///
/// One JSON file per `(id, version)`. Cooperating processes share the directory
/// lock; non-cooperating writers are outside the guarantee.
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
        std::fs::create_dir_all(dir.join("usages")).map_err(|error| {
            ExperienceError::Backend(format!("create {}: {error}", dir.join("usages").display()))
        })?;
        let lock = directory_lock(&dir);
        Ok(Self { dir, lock })
    }

    fn path(&self, id: &str, version: u64) -> PathBuf {
        self.dir.join(format!("{}-v{version}.json", encode_id(id)))
    }

    fn usage_path(&self, id: &str, version: u64) -> PathBuf {
        self.dir
            .join("usages")
            .join(format!("{}-v{version}.jsonl", encode_id(id)))
    }

    /// Serializes a read-modify-write across processes sharing this directory.
    async fn lock_path(&self, name: &str) -> Result<std::fs::File, ExperienceError> {
        let path = self.dir.join(name);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| {
                ExperienceError::Backend(format!("open {}: {error}", path.display()))
            })?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(file),
                Err(fs4::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(ExperienceError::Backend(format!(
                            "timed out waiting for {name}"
                        )));
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                Err(fs4::TryLockError::Error(error)) => {
                    return Err(ExperienceError::Backend(format!(
                        "lock {}: {error}",
                        path.display()
                    )))
                }
            }
        }
    }

    async fn lock_file(&self) -> Result<std::fs::File, ExperienceError> {
        self.lock_path(".experience.lock").await
    }

    /// Serializes the two multi-step share operations: import's
    /// check-then-create and revocation's write-then-scan.
    async fn share_lock(&self) -> Result<std::fs::File, ExperienceError> {
        self.lock_path(".share.lock").await
    }

    async fn read(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        let record = read_record(&self.path(id, version))
            .await
            .map_err(|error| match error {
                ExperienceError::Backend(message) => {
                    ExperienceError::Backend(format!("read experience {id} v{version}: {message}"))
                }
                other => other,
            })?;
        match record {
            Some(record) => Ok(Some(self.apply_revocation_markers(record).await?)),
            None => Ok(None),
        }
    }

    /// Applies persisted revocation markers to a record read from disk.
    ///
    /// Revocation writes the marker before scanning copies. If the process
    /// dies between those steps, the copy is still `Active` on disk; this
    /// read-side check prevents it from being returned, activated or injected.
    async fn apply_revocation_markers(
        &self,
        mut record: ExperienceRecord,
    ) -> Result<ExperienceRecord, ExperienceError> {
        if record.state == ExperienceState::Revoked {
            return Ok(record);
        }
        for marker in self.revocation_markers().await? {
            // Old markers without a scope remain global; new markers only
            // affect the recipient team that applied the revocation.
            let scope_matches = marker
                .scope
                .as_ref()
                .is_none_or(|scope| scope == &record.scope);
            let key = ShareRevocationKey {
                share_id: marker.share_id,
                experience_id: marker.experience_id,
                version: marker.version,
            };
            if scope_matches && source_matches_revocation(&record, &key) {
                record.state = ExperienceState::Revoked;
                record.reason = Some("source shared a revocation".to_string());
                break;
            }
        }
        Ok(record)
    }

    /// Reads the marker file with one consistent torn-tail policy.
    async fn revocation_markers(&self) -> Result<Vec<ShareRevocationMarker>, ExperienceError> {
        let path = self.dir.join("share_revocations.jsonl");
        // Read bytes: a crash can leave half of a multi-byte UTF-8 character in
        // the tail, which `read_to_string` would reject before repair is even
        // attempted.
        let bytes = match tokio::fs::read(&path).await {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(ExperienceError::Backend(format!(
                    "read {}: {error}",
                    path.display()
                )))
            }
        };
        let ends_with_newline = bytes.last().is_none_or(|byte| *byte == b'\n');
        let mut segments: Vec<&[u8]> = bytes.split(|byte| *byte == b'\n').collect();
        if ends_with_newline {
            segments.pop();
        }
        let mut markers = Vec::with_capacity(segments.len());
        for (index, segment) in segments.iter().enumerate() {
            if segment.iter().all(|byte| byte.is_ascii_whitespace()) {
                continue;
            }
            match serde_json::from_slice::<ShareRevocationMarker>(segment) {
                Ok(marker) => markers.push(marker),
                // Only an unterminated final segment may be a torn append. A
                // malformed complete line (including invalid UTF-8) is
                // corruption and must fail closed instead of being skipped.
                Err(error) if !ends_with_newline && index + 1 == segments.len() => {
                    log::warn!(
                        target: "lc_memory::experience",
                        "ignoring a torn share revocation tail in {}: {error}",
                        path.display()
                    );
                    break;
                }
                Err(error) => {
                    return Err(ExperienceError::Backend(format!(
                        "parse {}: {error}",
                        path.display()
                    )))
                }
            }
        }
        Ok(markers)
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
        write_synced(&tmp, &bytes).await.map_err(|error| {
            ExperienceError::Backend(format!(
                "write experience {} v{} to {}: {error}",
                record.id,
                record.version,
                tmp.display()
            ))
        })?;
        tokio::fs::rename(&tmp, &path).await.map_err(|error| {
            ExperienceError::Backend(format!("publish {}: {error}", path.display()))
        })?;
        sync_parent_dir(&path)
            .await
            .map_err(|error| ExperienceError::Backend(format!("sync {}: {error}", path.display())))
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
        let _file_lock = self.lock_file().await?;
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

    async fn scan_versions(&self, id: &str) -> Result<Vec<u64>, ExperienceError> {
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
}

#[async_trait]
impl ExperienceStore for FileExperienceStore {
    async fn create_candidate(
        &self,
        draft: ExperienceDraft,
    ) -> Result<ExperienceRecord, ExperienceError> {
        let _guard = self.lock.lock().await;
        let _file_lock = self.lock_file().await?;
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
        if record.state != ExperienceState::Validated {
            return Err(ExperienceError::InvalidTransition(format!(
                "cannot activate from {:?}",
                record.state
            )));
        }
        for other in self.scan_versions(id).await? {
            if other == version {
                continue;
            }
            if let Some(mut previous) = self.read(id, other).await? {
                if previous.state == ExperienceState::Active {
                    previous.state = ExperienceState::Invalidated;
                    previous.reason = Some(format!("superseded by version {version}"));
                    previous.revision += 1;
                    self.write(&previous).await?;
                }
            }
        }
        record.state = ExperienceState::Active;
        record.reason = None;
        record.revision += 1;
        self.write(&record).await?;
        Ok(record)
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
        let _file_lock = self.lock_file().await?;
        let previous = self
            .read(id, from_version)
            .await?
            .ok_or_else(|| ExperienceError::NotFound(format!("{id} v{from_version}")))?;
        if previous.state == ExperienceState::Revoked {
            return Err(ExperienceError::InvalidTransition(
                "revoked experience cannot be revised".to_string(),
            ));
        }
        let versions = self.scan_versions(id).await?;
        let latest = versions.iter().copied().max().unwrap_or(0);
        if from_version != latest {
            return Err(ExperienceError::InvalidTransition(format!(
                "revise must start from the latest version (v{latest})"
            )));
        }
        let version = latest + 1;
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
        self.scan_versions(id).await
    }

    async fn query_active(
        &self,
        scope: &ExperienceScope,
        limit: usize,
    ) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut matches: HashMap<String, ExperienceRecord> = HashMap::new();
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
                let record = self.apply_revocation_markers(record).await?;
                if record.state == ExperienceState::Active && record.scope.matches(scope) {
                    match matches.get(&record.id) {
                        Some(existing) if existing.version >= record.version => {}
                        _ => {
                            matches.insert(record.id.clone(), record);
                        }
                    }
                }
            }
        }
        let mut matches: Vec<ExperienceRecord> = matches.into_values().collect();
        sort_experience(&mut matches);
        matches.truncate(limit);
        Ok(matches)
    }

    async fn record_usage(&self, usage: ExperienceUsage) -> Result<(), ExperienceError> {
        use tokio::io::AsyncWriteExt;

        let _guard = self.lock.lock().await;
        let _file_lock = self.lock_file().await?;
        let existing = self
            .read_usages(&usage.experience_id, usage.version)
            .await?;
        if let Some(item) = existing
            .iter()
            .find(|item| item.run_id == usage.run_id && item.case_id == usage.case_id)
        {
            // Append only the Prepared -> Started upgrade.
            if item.state != ExperienceUsageState::Prepared
                || usage.state != ExperienceUsageState::Started
            {
                return Ok(());
            }
        }
        let path = self.usage_path(&usage.experience_id, usage.version);
        let line = serde_json::to_string(&usage)
            .map_err(|error| ExperienceError::Backend(error.to_string()))?;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
            .map_err(|error| {
                ExperienceError::Backend(format!(
                    "open usage log {} for {} v{}: {error}",
                    path.display(),
                    usage.experience_id,
                    usage.version
                ))
            })?;
        file.write_all(line.as_bytes()).await.map_err(|error| {
            ExperienceError::Backend(format!(
                "append usage log {} for {} v{}: {error}",
                path.display(),
                usage.experience_id,
                usage.version
            ))
        })?;
        file.write_all(b"\n").await.map_err(|error| {
            ExperienceError::Backend(format!(
                "append usage log terminator {} for {} v{}: {error}",
                path.display(),
                usage.experience_id,
                usage.version
            ))
        })?;
        file.sync_all().await.map_err(|error| {
            ExperienceError::Backend(format!(
                "sync usage log {} for {} v{}: {error}",
                path.display(),
                usage.experience_id,
                usage.version
            ))
        })?;
        sync_parent_dir(&path).await.map_err(|error| {
            ExperienceError::Backend(format!("sync usage directory {}: {error}", path.display()))
        })
    }

    async fn usages(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Vec<ExperienceUsage>, ExperienceError> {
        self.read_usages(id, version).await
    }

    async fn list_all(&self) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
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
                records.push(self.apply_revocation_markers(record).await?);
            }
        }
        sort_experience(&mut records);
        Ok(records)
    }

    async fn import_record(&self, record: ExperienceRecord) -> Result<bool, ExperienceError> {
        let _guard = self.lock.lock().await;
        let _file_lock = self.lock_file().await?;
        let path = self.path(&record.id, record.version);
        if self.read(&record.id, record.version).await?.is_some() {
            return Ok(false);
        }
        let tmp = self.dir.join(format!(
            ".{}-v{}.{}.tmp",
            encode_id(&record.id),
            record.version,
            unique_suffix()
        ));
        let bytes = serde_json::to_vec_pretty(&record)
            .map_err(|error| ExperienceError::Backend(error.to_string()))?;
        write_synced(&tmp, &bytes).await.map_err(|error| {
            ExperienceError::Backend(format!(
                "write import {} for {} v{}: {error}",
                tmp.display(),
                record.id,
                record.version
            ))
        })?;
        let published = tokio::fs::hard_link(&tmp, &path).await;
        let _ = tokio::fs::remove_file(&tmp).await;
        match published {
            Ok(()) => {
                sync_parent_dir(&path).await.map_err(|error| {
                    ExperienceError::Backend(format!("sync imported {}: {error}", path.display()))
                })?;
                Ok(true)
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(error) => Err(ExperienceError::Backend(format!(
                "publish import {} for {} v{}: {error}",
                path.display(),
                record.id,
                record.version
            ))),
        }
    }

    async fn record_share_revocation(
        &self,
        share_id: &str,
        experience_id: &str,
        version: u64,
        recipient_scope: &ExperienceScope,
    ) -> Result<(), ExperienceError> {
        use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt, SeekFrom};

        let _guard = self.lock.lock().await;
        let _file_lock = self.lock_file().await?;
        if self
            .is_share_revoked_unlocked(share_id, experience_id, version, recipient_scope)
            .await?
        {
            return Ok(());
        }
        let path = self.dir.join("share_revocations.jsonl");
        let line = serde_json::to_string(&ShareRevocationMarker {
            share_id: share_id.to_string(),
            experience_id: experience_id.to_string(),
            version,
            scope: Some(recipient_scope.clone()),
        })
        .map_err(|error| ExperienceError::Backend(error.to_string()))?;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .await
            .map_err(|error| {
                ExperienceError::Backend(format!("open {}: {error}", path.display()))
            })?;
        // Repair the tail before appending. A complete JSON object without a
        // trailing newline is a valid, already-acknowledged marker: keep it and
        // add the separator. Only an unparseable fragment is truncated.
        let mut existing = Vec::new();
        file.read_to_end(&mut existing).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", path.display()))
        })?;
        let keep = existing
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map_or(0, |last| last + 1);
        let tail = &existing[keep..];
        let tail_is_complete =
            !tail.is_empty() && serde_json::from_slice::<ShareRevocationMarker>(tail).is_ok();
        if !tail.is_empty() && !tail_is_complete {
            file.set_len(keep as u64).await.map_err(|error| {
                ExperienceError::Backend(format!("truncate {}: {error}", path.display()))
            })?;
        }
        file.seek(SeekFrom::End(0)).await.map_err(|error| {
            ExperienceError::Backend(format!("seek {}: {error}", path.display()))
        })?;
        if tail_is_complete {
            file.write_all(b"\n").await.map_err(|error| {
                ExperienceError::Backend(format!("append newline {}: {error}", path.display()))
            })?;
        }
        file.write_all(format!("{line}\n").as_bytes())
            .await
            .map_err(|error| {
                ExperienceError::Backend(format!("append {}: {error}", path.display()))
            })?;
        file.sync_all()
            .await
            .map_err(|error| ExperienceError::Backend(format!("sync {}: {error}", path.display())))
    }

    async fn is_share_revoked(
        &self,
        share_id: &str,
        experience_id: &str,
        version: u64,
        recipient_scope: &ExperienceScope,
    ) -> Result<bool, ExperienceError> {
        let _guard = self.lock.lock().await;
        let _file_lock = self.lock_file().await?;
        self.is_share_revoked_unlocked(share_id, experience_id, version, recipient_scope)
            .await
    }

    async fn import_shared_candidate(
        &self,
        revocations: &[ShareRevocationKey],
        draft: ExperienceDraft,
    ) -> Result<Option<ExperienceRecord>, ExperienceError> {
        let _share_lock = self.share_lock().await?;
        for marker in revocations {
            if self
                .is_share_revoked(
                    &marker.share_id,
                    &marker.experience_id,
                    marker.version,
                    &draft.scope,
                )
                .await?
            {
                return Ok(None);
            }
        }
        self.create_candidate(draft).await.map(Some)
    }

    async fn apply_share_revocations(
        &self,
        revocations: &[ShareRevocationKey],
        recipient_scope: &ExperienceScope,
    ) -> Result<Vec<bool>, ExperienceError> {
        let _share_lock = self.share_lock().await?;
        for marker in revocations {
            self.record_share_revocation(
                &marker.share_id,
                &marker.experience_id,
                marker.version,
                recipient_scope,
            )
            .await?;
        }
        let mut matched = vec![false; revocations.len()];
        // Use raw records: the display path already downgrades marker-matched
        // copies to Revoked, but the scan must still count the match (and must
        // not mistake "already revoked on disk" for "not found").
        for record in self.list_all_raw().await? {
            if !record.scope.matches(recipient_scope) {
                continue;
            }
            let mut hit = false;
            for (index, marker) in revocations.iter().enumerate() {
                if source_matches_revocation(&record, marker) {
                    matched[index] = true;
                    hit = true;
                }
            }
            if hit && record.state != ExperienceState::Revoked {
                self.revoke(
                    &record.id,
                    record.version,
                    "source shared a revocation",
                    record.revision,
                )
                .await?;
            }
        }
        Ok(matched)
    }
}

impl FileExperienceStore {
    /// Reads the marker file without taking the store locks.
    ///
    /// Callers either hold both locks (`record_share_revocation`) or take them
    /// first (`is_share_revoked`), so a reader never observes a half-written
    /// append from a cooperating process.
    async fn is_share_revoked_unlocked(
        &self,
        share_id: &str,
        experience_id: &str,
        version: u64,
        recipient_scope: &ExperienceScope,
    ) -> Result<bool, ExperienceError> {
        for marker in self.revocation_markers().await? {
            if marker.share_id == share_id
                && marker.experience_id == experience_id
                && marker.version == version
                && marker
                    .scope
                    .as_ref()
                    .is_none_or(|scope| scope == recipient_scope)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Lists records without applying revocation markers.
    ///
    /// Used by the revocation scan itself: a marker written earlier makes the
    /// display path report `Revoked`, but the scan still needs the raw copy to
    /// record a match and to avoid bumping an already-revoked record.
    async fn list_all_raw(&self) -> Result<Vec<ExperienceRecord>, ExperienceError> {
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            ExperienceError::Backend(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut records = Vec::new();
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
                records.push(record);
            }
        }
        Ok(records)
    }
}

impl FileExperienceStore {
    async fn read_usages(
        &self,
        id: &str,
        version: u64,
    ) -> Result<Vec<ExperienceUsage>, ExperienceError> {
        let path = self.usage_path(id, version);
        let text = match tokio::fs::read_to_string(&path).await {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(ExperienceError::Backend(format!(
                    "read usage log {} for {id} v{version}: {error}",
                    path.display()
                )))
            }
        };
        let mut merged: HashMap<(Option<String>, Option<String>), ExperienceUsage> = HashMap::new();
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let usage: ExperienceUsage = serde_json::from_str(line).map_err(|error| {
                ExperienceError::Backend(format!(
                    "parse usage log {} line {} for {id} v{version}: {error}",
                    path.display(),
                    index + 1
                ))
            })?;
            let key = (usage.run_id.clone(), usage.case_id.clone());
            match merged.get(&key) {
                Some(existing)
                    if existing.state == ExperienceUsageState::Prepared
                        && usage.state == ExperienceUsageState::Started =>
                {
                    merged.insert(key, usage);
                }
                Some(_) => {}
                None => {
                    merged.insert(key, usage);
                }
            }
        }
        let mut usages: Vec<ExperienceUsage> = merged.into_values().collect();
        usages.sort_by_key(|usage| usage.used_at_ms);
        Ok(usages)
    }
}

/// Result of importing an experience JSONL file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExperienceImportSummary {
    /// New versions.
    pub inserted: usize,
    /// Identical versions that already existed.
    pub existing: usize,
    /// Same id/version with different content; the stored record is unchanged.
    pub conflicts: usize,
}

/// Serializes every stored version as one JSON object per line.
pub async fn export_experience_jsonl(
    store: &dyn ExperienceStore,
) -> Result<String, ExperienceError> {
    let mut output = String::new();
    for record in store.list_all().await? {
        let line = serde_json::to_string(&record)
            .map_err(|error| ExperienceError::Backend(error.to_string()))?;
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

/// Imports versions from JSONL without overwriting existing id/versions.
pub async fn import_experience_jsonl(
    store: &dyn ExperienceStore,
    jsonl: &str,
) -> Result<ExperienceImportSummary, ExperienceError> {
    let mut summary = ExperienceImportSummary::default();
    for (index, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: ExperienceRecord = serde_json::from_str(line).map_err(|error| {
            ExperienceError::Backend(format!("parse experience line {}: {error}", index + 1))
        })?;
        if record.schema_version > EXPERIENCE_SCHEMA_VERSION {
            return Err(ExperienceError::Backend(format!(
                "unsupported experience schema version {} on line {}",
                record.schema_version,
                index + 1
            )));
        }
        if let Some(existing) = store.get(&record.id, record.version).await? {
            if existing == record {
                summary.existing += 1;
            } else {
                summary.conflicts += 1;
            }
            continue;
        }
        if store.import_record(record).await? {
            summary.inserted += 1;
        } else {
            summary.existing += 1;
        }
    }
    Ok(summary)
}

fn new_record(id: String, version: u64, draft: ExperienceDraft) -> ExperienceRecord {
    ExperienceRecord {
        schema_version: EXPERIENCE_SCHEMA_VERSION,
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
        Ok(bytes) => {
            let record: ExperienceRecord = serde_json::from_slice(&bytes).map_err(|error| {
                ExperienceError::Backend(format!("parse {}: {error}", path.display()))
            })?;
            if record.schema_version > EXPERIENCE_SCHEMA_VERSION {
                return Err(ExperienceError::Backend(format!(
                    "unsupported experience schema version {} in {} (supported {})",
                    record.schema_version,
                    path.display(),
                    EXPERIENCE_SCHEMA_VERSION
                )));
            }
            Ok(Some(record))
        }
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
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!(
        "{}-{nanos}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

async fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;

    let mut file = tokio::fs::File::create(path).await?;
    file.write_all(bytes).await?;
    file.sync_all().await
}

async fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        if let Some(parent) = path.parent() {
            let directory = tokio::fs::File::open(parent).await?;
            directory.sync_all().await?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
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
    async fn activating_a_revision_retires_the_previous_active_version() {
        let store = MemoryExperienceStore::new();
        let v1 = active(&store, "project-a").await;
        let v2 = store
            .revise(
                &v1.id,
                v1.version,
                "pin Rust 1.90",
                scope("project-a"),
                Vec::new(),
            )
            .await
            .unwrap();
        let evidence = EvidenceRef {
            reference: "ci:msrv".to_string(),
            note: None,
        };
        let v2 = store
            .attach_evidence(&v2.id, v2.version, evidence, v2.revision)
            .await
            .unwrap();
        let v2 = store
            .validate(&v2.id, v2.version, v2.revision)
            .await
            .unwrap();
        let v2 = store
            .activate(&v2.id, v2.version, v2.revision)
            .await
            .unwrap();
        assert_eq!(v2.version, 2);

        let old = store.get(&v1.id, v1.version).await.unwrap().unwrap();
        assert_eq!(old.state, ExperienceState::Invalidated);
        assert!(old.reason.unwrap().contains("superseded"));

        let active_records = store.query_active(&scope("project-a"), 10).await.unwrap();
        assert_eq!(active_records.len(), 1);
        assert_eq!(active_records[0].version, 2);
    }

    #[tokio::test]
    async fn revise_requires_the_latest_version() {
        let store = MemoryExperienceStore::new();
        let v1 = active(&store, "project-a").await;
        store
            .revise(
                &v1.id,
                v1.version,
                "pin Rust 1.90",
                scope("project-a"),
                Vec::new(),
            )
            .await
            .unwrap();
        let error = store
            .revise(
                &v1.id,
                v1.version,
                "stale revision",
                scope("project-a"),
                Vec::new(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, ExperienceError::InvalidTransition(_)),
            "{error}"
        );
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

    const CROSS_PROCESS_DIR: &str = "LC_EXPERIENCE_CAS_CHILD_DIR";
    const CROSS_PROCESS_ID: &str = "LC_EXPERIENCE_CAS_CHILD_ID";
    const CROSS_PROCESS_PREFIX: &str = "LC_EXPERIENCE_CAS_CHILD_PREFIX";
    const CROSS_PROCESS_ACTION: &str = "LC_EXPERIENCE_CAS_CHILD_ACTION";

    /// Child half of `cross_process_writers_serialize_through_the_directory_lock`.
    /// The parent runs this test binary once per writer; a normal run without the
    /// environment marker is a no-op.
    #[test]
    fn cross_process_experience_writer() {
        let Some(dir) = std::env::var_os(CROSS_PROCESS_DIR) else {
            return;
        };
        let id = std::env::var(CROSS_PROCESS_ID).unwrap();
        let prefix = std::env::var(CROSS_PROCESS_PREFIX).unwrap();
        let action = std::env::var(CROSS_PROCESS_ACTION).unwrap_or_default();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let store = FileExperienceStore::new(dir).unwrap();
            match action.as_str() {
                "revoke" => loop {
                    let record = store.get(&id, 1).await.unwrap().unwrap();
                    match store
                        .revoke(&id, 1, &format!("{prefix}-revoke"), record.revision)
                        .await
                    {
                        Ok(_) => break,
                        Err(ExperienceError::Conflict { .. }) => continue,
                        Err(error) => panic!("cross-process revoke failed: {error}"),
                    }
                },
                "revise" => match store
                    .revise(
                        &id,
                        1,
                        &format!("{prefix}-content"),
                        scope("project-a"),
                        Vec::new(),
                    )
                    .await
                {
                    // Exactly one process revises v1; later processes see v2 as
                    // the latest version and must refuse to fork a stale copy.
                    Ok(_) | Err(ExperienceError::InvalidTransition(_)) => {}
                    Err(error) => panic!("cross-process revise failed: {error}"),
                },
                _ => {
                    for index in 0..20 {
                        let evidence = EvidenceRef {
                            reference: format!("{prefix}-{index}"),
                            note: None,
                        };
                        loop {
                            let record = store.get(&id, 1).await.unwrap().unwrap();
                            match store
                                .attach_evidence(&id, 1, evidence.clone(), record.revision)
                                .await
                            {
                                Ok(_) => break,
                                // Another process won the revision: reread and retry.
                                Err(ExperienceError::Conflict { .. }) => continue,
                                Err(error) => panic!("cross-process writer failed: {error}"),
                            }
                        }
                    }
                }
            }
        });
    }

    #[tokio::test]
    async fn cross_process_writers_serialize_through_the_directory_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experience");
        let store = FileExperienceStore::new(&path).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "cross-process CAS".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();

        let exe = std::env::current_exe().unwrap();
        let mut children = Vec::new();
        for writer in 0..4 {
            let child = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "experience::tests::cross_process_experience_writer",
                    "--test-threads=1",
                ])
                .env(CROSS_PROCESS_DIR, &path)
                .env(CROSS_PROCESS_ID, &record.id)
                .env(CROSS_PROCESS_PREFIX, format!("writer-{writer}"))
                .spawn()
                .unwrap();
            children.push(child);
        }
        for mut child in children {
            let status = child.wait().unwrap();
            assert!(status.success(), "a writer process failed: {status}");
        }

        let stored = store.get(&record.id, 1).await.unwrap().unwrap();
        assert_eq!(
            stored.evidence.len(),
            80,
            "every writer's evidence must land"
        );
        assert_eq!(
            stored.revision, 80,
            "revisions must advance exactly once per write"
        );
        let mut references: Vec<_> = stored
            .evidence
            .iter()
            .map(|evidence| evidence.reference.as_str())
            .collect();
        references.sort_unstable();
        references.dedup();
        assert_eq!(
            references.len(),
            80,
            "evidence must not be duplicated or lost"
        );
    }

    fn spawn_action_writers(path: &Path, id: &str, action: &str) -> Vec<std::process::Child> {
        let exe = std::env::current_exe().unwrap();
        (0..4)
            .map(|writer| {
                std::process::Command::new(&exe)
                    .args([
                        "--exact",
                        "experience::tests::cross_process_experience_writer",
                        "--test-threads=1",
                    ])
                    .env(CROSS_PROCESS_DIR, path)
                    .env(CROSS_PROCESS_ID, id)
                    .env(CROSS_PROCESS_PREFIX, format!("writer-{writer}"))
                    .env(CROSS_PROCESS_ACTION, action)
                    .spawn()
                    .unwrap()
            })
            .collect()
    }

    #[tokio::test]
    async fn cross_process_revoke_is_serialized_by_the_directory_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experience");
        let store = FileExperienceStore::new(&path).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "cross-process revoke".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();

        for mut child in spawn_action_writers(&path, &record.id, "revoke") {
            assert!(child.wait().unwrap().success(), "a revoker failed");
        }
        let stored = store.get(&record.id, 1).await.unwrap().unwrap();
        assert_eq!(stored.state, ExperienceState::Revoked);
        assert_eq!(
            stored.revision, 4,
            "every revoke call must be serialized; none may overwrite another"
        );
        let reason = stored.reason.expect("revoke reason");
        assert!(
            reason.starts_with("writer-") && reason.ends_with("-revoke"),
            "{reason}"
        );
    }

    #[tokio::test]
    async fn cross_process_revise_has_exactly_one_winner() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experience");
        let store = FileExperienceStore::new(&path).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "v1".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();

        for mut child in spawn_action_writers(&path, &record.id, "revise") {
            assert!(child.wait().unwrap().success(), "a reviser failed");
        }
        assert_eq!(store.versions(&record.id).await.unwrap(), vec![1, 2]);
        let second = store.get(&record.id, 2).await.unwrap().unwrap();
        assert!(
            second.content.starts_with("writer-") && second.content.ends_with("-content"),
            "{}",
            second.content
        );
        assert_eq!(second.state, ExperienceState::Candidate);
    }

    #[tokio::test]
    async fn share_revocation_markers_persist_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let first = FileExperienceStore::new(dir.path()).unwrap();
        let project = scope("project-a");
        first
            .record_share_revocation("share-1", "exp-1", 1, &project)
            .await
            .unwrap();
        // Recording the same marker twice must not fail or duplicate state.
        first
            .record_share_revocation("share-1", "exp-1", 1, &project)
            .await
            .unwrap();
        drop(first);

        let reopened = FileExperienceStore::new(dir.path()).unwrap();
        assert!(reopened
            .is_share_revoked("share-1", "exp-1", 1, &project)
            .await
            .unwrap());
        assert!(!reopened
            .is_share_revoked("share-1", "exp-1", 2, &project)
            .await
            .unwrap());
        assert!(!reopened
            .is_share_revoked("share-2", "exp-1", 1, &project)
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_crashed_revocation_scan_does_not_leave_an_active_copy() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path()).unwrap();
        let candidate = store
            .create_candidate(ExperienceDraft {
                content: "imported shared rule".to_string(),
                scope: scope("project-a"),
                sources: vec![SourceRef::External {
                    reference: "share:share-1:external-1:v1:r0".to_string(),
                }],
            })
            .await
            .unwrap();
        let with_evidence = store
            .attach_evidence(
                &candidate.id,
                candidate.version,
                EvidenceRef {
                    reference: "review:1".to_string(),
                    note: None,
                },
                candidate.revision,
            )
            .await
            .unwrap();
        let validated = store
            .validate(&candidate.id, candidate.version, with_evidence.revision)
            .await
            .unwrap();
        store
            .activate(&candidate.id, candidate.version, validated.revision)
            .await
            .unwrap();

        // Simulate a crash after the marker is durable but before the scan
        // revokes the existing copy.
        store
            .record_share_revocation("share-1", "external-1", 1, &scope("project-a"))
            .await
            .unwrap();
        drop(store);

        let reopened = FileExperienceStore::new(dir.path()).unwrap();
        let record = reopened.get(&candidate.id, 1).await.unwrap().unwrap();
        assert_eq!(record.state, ExperienceState::Revoked);
        assert!(reopened
            .query_active(&scope("project-a"), 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn revocation_markers_are_scoped_and_count_existing_copies() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path()).unwrap();
        let team_b = scope("team-b");
        let team_c = scope("team-c");
        let source = SourceRef::External {
            reference: "share:share-1:external-1:v1:r0".to_string(),
        };
        let draft = |scope: &ExperienceScope| ExperienceDraft {
            content: "same shared rule".to_string(),
            scope: scope.clone(),
            sources: vec![source.clone()],
        };
        let b = store
            .import_shared_candidate(&[], draft(&team_b))
            .await
            .unwrap()
            .expect("team B copy");
        let c = store
            .import_shared_candidate(&[], draft(&team_c))
            .await
            .unwrap()
            .expect("team C copy");

        // Marker written first (simulating an interrupted scan), then the scan
        // must still count the existing B copy even though reads already show
        // it as Revoked.
        store
            .record_share_revocation("share-1", "external-1", 1, &team_b)
            .await
            .unwrap();
        let matched = store
            .apply_share_revocations(
                &[ShareRevocationKey {
                    share_id: "share-1".to_string(),
                    experience_id: "external-1".to_string(),
                    version: 1,
                }],
                &team_b,
            )
            .await
            .unwrap();
        assert_eq!(
            matched,
            vec![true],
            "an existing copy must count as matched"
        );

        let b = store.get(&b.id, b.version).await.unwrap().unwrap();
        let c = store.get(&c.id, c.version).await.unwrap().unwrap();
        assert_eq!(b.state, ExperienceState::Revoked);
        assert_ne!(
            c.state,
            ExperienceState::Revoked,
            "a revocation for team B must not revoke team C's copy"
        );
        assert_eq!(c.state, ExperienceState::Candidate);
    }

    #[tokio::test]
    async fn torn_revocation_tail_is_consistent_and_repaired_before_append() {
        let dir = tempfile::tempdir().unwrap();
        let project = scope("project-a");
        let path = dir.path().join("share_revocations.jsonl");
        let valid = serde_json::json!({
            "share_id": "share-1",
            "experience_id": "external-1",
            "version": 1,
            "scope": project,
        });
        std::fs::write(&path, format!("{valid}\n{{\"share_id\":\"torn")).unwrap();

        let store = FileExperienceStore::new(dir.path()).unwrap();
        let draft = ExperienceDraft {
            content: "shared rule".to_string(),
            scope: project.clone(),
            sources: vec![SourceRef::External {
                reference: "share:share-1:external-1:v1:r0".to_string(),
            }],
        };
        let copy = store
            .import_shared_candidate(&[], draft)
            .await
            .unwrap()
            .expect("copy");
        let read = store.get(&copy.id, copy.version).await.unwrap().unwrap();
        assert_eq!(
            read.state,
            ExperienceState::Revoked,
            "the complete marker must apply even with a torn tail"
        );

        store
            .record_share_revocation("share-2", "external-2", 1, &project)
            .await
            .unwrap();
        assert!(store
            .is_share_revoked("share-1", "external-1", 1, &project)
            .await
            .unwrap());
        assert!(store
            .is_share_revoked("share-2", "external-2", 1, &project)
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn complete_tail_without_newline_is_preserved_before_append() {
        let dir = tempfile::tempdir().unwrap();
        let project = scope("project-a");
        let path = dir.path().join("share_revocations.jsonl");
        // A crash after writing a complete object but before the trailing
        // newline must not turn the acknowledged marker into a torn fragment.
        let first = serde_json::json!({
            "share_id": "share-1",
            "experience_id": "external-1",
            "version": 1,
            "scope": project,
        });
        std::fs::write(&path, serde_json::to_string(&first).unwrap()).unwrap();

        let store = FileExperienceStore::new(dir.path()).unwrap();
        assert!(store
            .is_share_revoked("share-1", "external-1", 1, &project)
            .await
            .unwrap());
        // Re-submitting the same revocation is idempotent.
        store
            .record_share_revocation("share-1", "external-1", 1, &project)
            .await
            .unwrap();
        // Appending a different marker must add the missing separator instead
        // of truncating the first line.
        store
            .record_share_revocation("share-2", "external-2", 1, &project)
            .await
            .unwrap();

        assert!(store
            .is_share_revoked("share-1", "external-1", 1, &project)
            .await
            .unwrap());
        assert!(store
            .is_share_revoked("share-2", "external-2", 1, &project)
            .await
            .unwrap());
        let lines = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            lines.lines().filter(|line| !line.trim().is_empty()).count(),
            2,
            "both complete markers must remain in the log"
        );
    }

    #[tokio::test]
    async fn partial_multibyte_tail_can_still_be_read_and_repaired() {
        let dir = tempfile::tempdir().unwrap();
        let project = scope("project-a");
        let path = dir.path().join("share_revocations.jsonl");
        let first = serde_json::json!({
            "share_id": "share-1",
            "experience_id": "external-1",
            "version": 1,
            "scope": project,
        });
        let mut bytes = serde_json::to_vec(&first).unwrap();
        bytes.push(b'\n');
        // First two bytes of the UTF-8 encoding of 中: a crash mid-character.
        bytes.extend_from_slice(&[0xE4, 0xB8]);
        std::fs::write(&path, bytes).unwrap();

        let store = FileExperienceStore::new(dir.path()).unwrap();
        assert!(store
            .is_share_revoked("share-1", "external-1", 1, &project)
            .await
            .unwrap());
        store
            .record_share_revocation("share-2", "external-2", 1, &project)
            .await
            .unwrap();
        assert!(store
            .is_share_revoked("share-1", "external-1", 1, &project)
            .await
            .unwrap());
        assert!(store
            .is_share_revoked("share-2", "external-2", 1, &project)
            .await
            .unwrap());
        let repaired = std::fs::read_to_string(&path).unwrap();
        assert_eq!(repaired.lines().count(), 2);
    }

    #[tokio::test]
    async fn records_carry_a_schema_version_and_old_records_default_to_one() {
        let store = MemoryExperienceStore::new();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "pin 1.85".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        assert_eq!(record.schema_version, EXPERIENCE_SCHEMA_VERSION);

        let mut value = serde_json::to_value(&record).unwrap();
        value.as_object_mut().unwrap().remove("schema_version");
        let legacy: ExperienceRecord = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.schema_version, 1);
    }

    #[tokio::test]
    async fn usage_records_are_deduplicated_and_survive_reopen_and_revoke() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path()).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "pin 1.85".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let run_use = ExperienceUsage::for_run(record.id.clone(), 1, "run-1");
        store.record_usage(run_use.clone()).await.unwrap();
        store.record_usage(run_use).await.unwrap();
        store
            .record_usage(ExperienceUsage::for_case(record.id.clone(), 1, "case-1"))
            .await
            .unwrap();
        let usages = store.usages(&record.id, 1).await.unwrap();
        assert_eq!(usages.len(), 2, "{usages:?}");
        assert!(usages
            .iter()
            .any(|usage| usage.run_id.as_deref() == Some("run-1")));
        assert!(usages
            .iter()
            .any(|usage| usage.case_id.as_deref() == Some("case-1")));

        let reopened = FileExperienceStore::new(dir.path()).unwrap();
        assert_eq!(reopened.usages(&record.id, 1).await.unwrap().len(), 2);

        let evidence = EvidenceRef {
            reference: "ci:msrv".to_string(),
            note: None,
        };
        let validated = reopened
            .attach_evidence(&record.id, 1, evidence, 0)
            .await
            .unwrap();
        let validated = reopened
            .validate(&record.id, 1, validated.revision)
            .await
            .unwrap();
        let active = reopened
            .activate(&record.id, 1, validated.revision)
            .await
            .unwrap();
        reopened
            .revoke(&record.id, 1, "done", active.revision)
            .await
            .unwrap();
        assert_eq!(
            reopened.usages(&record.id, 1).await.unwrap().len(),
            2,
            "usage history must survive revocation"
        );
    }

    #[tokio::test]
    async fn export_import_round_trip_is_idempotent_and_reports_conflicts() {
        let source = MemoryExperienceStore::new();
        let mut created = Vec::new();
        for suffix in ["a", "b"] {
            created.push(
                source
                    .create_candidate(ExperienceDraft {
                        content: format!("content for {suffix}"),
                        scope: scope("project-a"),
                        sources: Vec::new(),
                    })
                    .await
                    .unwrap(),
            );
        }
        let jsonl = export_experience_jsonl(&source).await.unwrap();
        assert_eq!(jsonl.lines().count(), 2);

        let dir = tempfile::tempdir().unwrap();
        let target = FileExperienceStore::new(dir.path()).unwrap();
        let summary = import_experience_jsonl(&target, &jsonl).await.unwrap();
        assert_eq!(summary.inserted, 2);
        assert_eq!(summary.existing, 0);
        assert_eq!(summary.conflicts, 0);
        assert_eq!(target.list_all().await.unwrap().len(), 2);

        let summary = import_experience_jsonl(&target, &jsonl).await.unwrap();
        assert_eq!(summary.inserted, 0);
        assert_eq!(summary.existing, 2);

        let first = jsonl.lines().next().unwrap();
        let original: ExperienceRecord = serde_json::from_str(first).unwrap();
        let mut value: serde_json::Value = serde_json::from_str(first).unwrap();
        value["content"] = serde_json::json!("changed content");
        let changed = serde_json::to_string(&value).unwrap();
        let summary = import_experience_jsonl(&target, &changed).await.unwrap();
        assert_eq!(summary.conflicts, 1);
        let stored = target
            .get(&original.id, original.version)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.content, original.content);
        assert_eq!(
            created
                .iter()
                .filter(|record| record.content == stored.content)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn backend_errors_include_the_record_context() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path()).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "pin 1.85".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let path = dir
            .path()
            .join(format!("{}-v1.json", encode_id(&record.id)));
        std::fs::write(&path, b"not json").unwrap();
        // The store reports the canonical directory, which may expand a Windows
        // short name or resolve a symlink in the temporary directory.
        let canonical_path = path.canonicalize().unwrap();
        let error = store.get(&record.id, 1).await.unwrap_err().to_string();
        assert!(error.contains(&record.id), "{error}");
        assert!(error.contains("v1"), "{error}");
        assert!(
            error.contains(&canonical_path.display().to_string()),
            "{error}"
        );
    }

    #[tokio::test]
    async fn file_store_rejects_future_schema_versions() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileExperienceStore::new(dir.path()).unwrap();
        let record = store
            .create_candidate(ExperienceDraft {
                content: "pin 1.85".to_string(),
                scope: scope("project-a"),
                sources: Vec::new(),
            })
            .await
            .unwrap();
        let path = dir
            .path()
            .join(format!("{}-v1.json", encode_id(&record.id)));
        let mut value = serde_json::to_value(&record).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .insert("schema_version".to_string(), serde_json::json!(999));
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = store.get(&record.id, 1).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unsupported experience schema version"),
            "{error}"
        );
    }
}
