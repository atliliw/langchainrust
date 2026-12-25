//! Remote operation intent, verification and takeover (0.37.0 F03).
//!
//! Local rollback never proves that an external operation did not happen. This
//! module persists the intent and a stable business operation id before sending
//! a request, records any remote handle as soon as it is received, and resolves
//! uncertain outcomes through the remote service's own verification contract.
//! A result that cannot be verified stays `Unknown`/`NeedsReview`; the manager
//! never guesses from local state alone.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// Persistent state of one remote operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteOperationState {
    /// Intent is durable; the request has not been sent.
    Prepared,
    /// The request may have reached the remote service; no handle is known.
    InFlight,
    /// A remote handle is recorded and can be queried.
    HandleRecorded,
    /// The remote service confirmed success.
    Succeeded,
    /// The remote service confirmed failure.
    Failed,
    /// Cancellation was requested but not confirmed.
    CancelPending,
    /// The remote service confirmed cancellation.
    Cancelled,
    /// The outcome could not be determined; a host must verify.
    Unknown,
    /// Automatic recovery is unsafe; a host/operator must decide.
    NeedsReview,
}

impl RemoteOperationState {
    /// Whether this state is terminal and no longer needs reconciliation.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// What the remote service supports for reconciliation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationCapability {
    /// Query by the remote task handle.
    pub query_by_handle: bool,
    /// Query by the stable business operation id.
    pub query_by_operation_id: bool,
    /// Re-sending the same operation id is safe (remote deduplicates).
    pub idempotent_resend: bool,
    /// Retention window for idempotent resend, when the service declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_window_ms: Option<u64>,
}

/// Inputs persisted before the first remote call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteOperationSpec {
    /// Stable business operation id.
    pub operation_id: String,
    /// Tenant/owner of the task.
    pub tenant: String,
    /// Remote service identity.
    pub service: String,
    /// Local run that initiated the operation.
    pub run_id: String,
    /// Normalized parameter digest; reused ids with a different digest fail.
    pub params_hash: String,
    /// Verification contract advertised for this service/operation.
    pub verification: VerificationCapability,
    /// Related operation id when an operator decided to start a new operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related_operation_id: Option<String>,
}

/// One persisted remote operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteOperationRecord {
    /// Stable business operation id.
    pub operation_id: String,
    /// Tenant/owner.
    pub tenant: String,
    /// Remote service identity.
    pub service: String,
    /// Local run id.
    pub run_id: String,
    /// Parameter digest.
    pub params_hash: String,
    /// Verification contract.
    pub verification: VerificationCapability,
    /// Remote handle, when the service returned one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<String>,
    /// Current state.
    pub state: RemoteOperationState,
    /// Current owner id (executor/process).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_id: Option<String>,
    /// Monotonic ownership generation.
    pub owner_fence: u64,
    /// Optimistic-concurrency revision.
    pub revision: u64,
    /// Observed success payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<String>,
    /// Failure/unknown detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// First attempt time (Unix ms).
    pub first_attempt_at_ms: u64,
    /// When cancellation was requested (Unix ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_requested_at_ms: Option<u64>,
    /// Related operation id, for a manually started new operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related_operation_id: Option<String>,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
}

/// Caller identity used for fenced writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationOwner {
    /// Executor/worker id.
    pub id: String,
    /// Monotonic ownership generation (new owners use a higher fence).
    pub fence: u64,
}

/// What the remote service can do with a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteSendOutcome {
    /// The service accepted the request, possibly without returning a handle.
    Accepted {
        /// Remote handle, when returned.
        handle: Option<String>,
    },
    /// The service definitely rejected the request.
    Rejected(String),
}

/// Result of querying a remote operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteQueryOutcome {
    /// Still running.
    Pending,
    /// Completed successfully.
    Succeeded(String),
    /// Completed with a definite failure.
    Failed(String),
    /// The service has no record of this operation.
    NotFound,
    /// The service cannot determine the outcome.
    Unknown(String),
}

/// Result of requesting cancellation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteCancelOutcome {
    /// Cancellation confirmed.
    Cancelled,
    /// Cancellation requested but not confirmed yet.
    Pending,
    /// The service cancelled or rejected the cancel request; verify final state.
    Unknown(String),
}

/// Remote service adapter used by [`RemoteOperations`].
#[async_trait]
pub trait RemoteOperationBackend: Send + Sync {
    /// Sends the original request. Implementations must use `record.operation_id`
    /// as the stable idempotency key.
    async fn send(&self, record: &RemoteOperationRecord) -> Result<RemoteSendOutcome, String>;
    /// Queries by remote handle.
    async fn query_by_handle(
        &self,
        record: &RemoteOperationRecord,
        handle: &str,
    ) -> Result<RemoteQueryOutcome, String>;
    /// Queries by the stable business operation id.
    async fn query_by_operation_id(
        &self,
        record: &RemoteOperationRecord,
    ) -> Result<RemoteQueryOutcome, String>;
    /// Requests cancellation.
    async fn cancel(&self, record: &RemoteOperationRecord) -> Result<RemoteCancelOutcome, String>;
}

/// Errors from the operation store/manager.
#[derive(Debug, thiserror::Error)]
pub enum RemoteOperationError {
    /// Store failure.
    #[error("remote operation store: {0}")]
    Store(String),
    /// Operation not found.
    #[error("remote operation not found: {0}")]
    NotFound(String),
    /// Revision/ownership conflict.
    #[error("remote operation conflict: {0}")]
    Conflict(String),
    /// A stale executor/owner attempted a write.
    #[error("remote operation owner is stale: {0}")]
    StaleOwner(String),
    /// Same operation id was reused with different parameters.
    #[error("remote operation '{0}' was reused with different parameters")]
    ParameterMismatch(String),
    /// Same operation id belongs to another tenant/service/run.
    #[error("remote operation forbidden: {0}")]
    Forbidden(String),
    /// Remote backend failure.
    #[error("remote operation backend: {0}")]
    Backend(String),
    /// The store does not implement the requested operation.
    #[error("remote operation store does not support {0}")]
    Unsupported(String),
}

/// Persistence contract for remote operations.
#[async_trait]
pub trait RemoteOperationStore: Send + Sync {
    /// Loads one record.
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError>;
    /// Creates a record, rejecting an existing id.
    async fn create(&self, record: RemoteOperationRecord) -> Result<(), RemoteOperationError>;
    /// Replaces a record only when its revision matches.
    async fn replace(
        &self,
        expected_revision: u64,
        record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError>;
    /// Replaces a record only when its revision, current owner and ownership
    /// fence all match. This is the fenced write used by the manager so a stale
    /// executor cannot overwrite a takeover. Implementations must check
    /// `expected_owner` and `expected_fence` atomically with `expected_revision`;
    /// the default fails closed instead of silently falling back to a
    /// revision-only write.
    async fn replace_if_owner(
        &self,
        _expected_revision: u64,
        _expected_owner: Option<&str>,
        _expected_fence: u64,
        _record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError> {
        Err(RemoteOperationError::Unsupported(
            "replace_if_owner (fenced store writes)".to_string(),
        ))
    }
    /// Lists every record.
    async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError>;
}

/// Process-local operation store for tests.
#[derive(Default)]
pub struct MemoryRemoteOperationStore {
    records: Mutex<HashMap<String, RemoteOperationRecord>>,
}

impl MemoryRemoteOperationStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl RemoteOperationStore for MemoryRemoteOperationStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
        Ok(self.records.lock().await.get(operation_id).cloned())
    }

    async fn create(&self, record: RemoteOperationRecord) -> Result<(), RemoteOperationError> {
        let mut records = self.records.lock().await;
        if records.contains_key(&record.operation_id) {
            return Err(RemoteOperationError::Conflict(format!(
                "operation '{}' already exists",
                record.operation_id
            )));
        }
        records.insert(record.operation_id.clone(), record);
        Ok(())
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError> {
        let mut records = self.records.lock().await;
        let Some(existing) = records.get_mut(&record.operation_id) else {
            return Err(RemoteOperationError::NotFound(record.operation_id));
        };
        if existing.revision != expected_revision {
            return Err(RemoteOperationError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        record.revision = expected_revision + 1;
        *existing = record;
        Ok(())
    }

    async fn replace_if_owner(
        &self,
        expected_revision: u64,
        expected_owner: Option<&str>,
        expected_fence: u64,
        mut record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError> {
        let mut records = self.records.lock().await;
        let Some(existing) = records.get_mut(&record.operation_id) else {
            return Err(RemoteOperationError::NotFound(record.operation_id));
        };
        if existing.owner_id.as_deref() != expected_owner || existing.owner_fence != expected_fence
        {
            return Err(RemoteOperationError::StaleOwner(format!(
                "operation '{}' is owned by {:?} fence {}, expected {:?} fence {}",
                record.operation_id,
                existing.owner_id,
                existing.owner_fence,
                expected_owner,
                expected_fence
            )));
        }
        if existing.revision != expected_revision {
            return Err(RemoteOperationError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        record.revision = expected_revision + 1;
        *existing = record;
        Ok(())
    }

    async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
        Ok(self.records.lock().await.values().cloned().collect())
    }
}

/// Single-machine file store: one immutable-revision JSON file per operation.
#[derive(Debug, Clone)]
pub struct FileRemoteOperationStore {
    dir: Arc<PathBuf>,
    lock: Arc<Mutex<()>>,
}

impl FileRemoteOperationStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, RemoteOperationError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            RemoteOperationError::Store(format!("create {}: {error}", dir.display()))
        })?;
        Ok(Self {
            dir: Arc::new(dir),
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn path(&self, operation_id: &str) -> Result<PathBuf, RemoteOperationError> {
        if operation_id.is_empty()
            || !operation_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "-_.".contains(character))
        {
            return Err(RemoteOperationError::Store(format!(
                "invalid operation id: {operation_id:?}"
            )));
        }
        Ok(self.dir.join(format!("{operation_id}.json")))
    }

    fn read_path(path: &Path) -> Result<RemoteOperationRecord, RemoteOperationError> {
        let bytes =
            std::fs::read(path).map_err(|error| RemoteOperationError::Store(error.to_string()))?;
        serde_json::from_slice(&bytes)
            .map_err(|error| RemoteOperationError::Store(error.to_string()))
    }

    fn write_path(path: &Path, record: &RemoteOperationRecord) -> Result<(), RemoteOperationError> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let tmp = path.with_file_name(format!(".{name}.{}.{stamp}.tmp", std::process::id()));
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|error| RemoteOperationError::Store(error.to_string()))?;
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)
                .map_err(|error| RemoteOperationError::Store(error.to_string()))?;
            file.write_all(&bytes)
                .map_err(|error| RemoteOperationError::Store(error.to_string()))?;
            file.sync_all()
                .map_err(|error| RemoteOperationError::Store(error.to_string()))?;
        }
        std::fs::rename(&tmp, path).map_err(|error| RemoteOperationError::Store(error.to_string()))
    }
}

#[async_trait]
impl RemoteOperationStore for FileRemoteOperationStore {
    async fn load(
        &self,
        operation_id: &str,
    ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
        let _guard = self.lock.lock().await;
        let path = self.path(operation_id)?;
        match Self::read_path(&path) {
            Ok(record) => Ok(Some(record)),
            Err(RemoteOperationError::Store(_)) if !path.exists() => Ok(None),
            Err(error) => Err(error),
        }
    }

    async fn create(&self, record: RemoteOperationRecord) -> Result<(), RemoteOperationError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&record.operation_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(RemoteOperationError::Store)?;
        if path.exists() {
            return Err(RemoteOperationError::Conflict(format!(
                "operation '{}' already exists",
                record.operation_id
            )));
        }
        Self::write_path(&path, &record)
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&record.operation_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(RemoteOperationError::Store)?;
        if !path.exists() {
            return Err(RemoteOperationError::NotFound(record.operation_id));
        }
        let existing = Self::read_path(&path)?;
        if existing.revision != expected_revision {
            return Err(RemoteOperationError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        record.revision = expected_revision + 1;
        Self::write_path(&path, &record)
    }

    async fn replace_if_owner(
        &self,
        expected_revision: u64,
        expected_owner: Option<&str>,
        expected_fence: u64,
        mut record: RemoteOperationRecord,
    ) -> Result<(), RemoteOperationError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&record.operation_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(RemoteOperationError::Store)?;
        if !path.exists() {
            return Err(RemoteOperationError::NotFound(record.operation_id));
        }
        let existing = Self::read_path(&path)?;
        if existing.owner_id.as_deref() != expected_owner || existing.owner_fence != expected_fence
        {
            return Err(RemoteOperationError::StaleOwner(format!(
                "operation '{}' is owned by {:?} fence {}, expected {:?} fence {}",
                record.operation_id,
                existing.owner_id,
                existing.owner_fence,
                expected_owner,
                expected_fence
            )));
        }
        if existing.revision != expected_revision {
            return Err(RemoteOperationError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        record.revision = expected_revision + 1;
        Self::write_path(&path, &record)
    }

    async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
        let _guard = self.lock.lock().await;
        let entries = match std::fs::read_dir(self.dir.as_ref()) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(RemoteOperationError::Store(error.to_string())),
        };
        let mut records = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
                records.push(Self::read_path(&path)?);
            }
        }
        Ok(records)
    }
}

/// Coordinates persistence, remote calls and recovery with ownership fencing.
pub struct RemoteOperations<S: RemoteOperationStore, B: RemoteOperationBackend> {
    store: Arc<S>,
    backend: Arc<B>,
}

impl<S: RemoteOperationStore, B: RemoteOperationBackend> RemoteOperations<S, B> {
    /// Creates a manager over a store and remote backend.
    pub fn new(store: Arc<S>, backend: Arc<B>) -> Self {
        Self { store, backend }
    }

    /// Persists intent, marks it in flight and sends the request.
    ///
    /// If a record with the same id exists, its parameter digest must match;
    /// otherwise the call is rejected before any remote request.
    pub async fn begin(
        &self,
        spec: RemoteOperationSpec,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        if let Some(existing) = self.store.load(&spec.operation_id).await? {
            if existing.tenant != spec.tenant
                || existing.service != spec.service
                || existing.run_id != spec.run_id
            {
                return Err(RemoteOperationError::Forbidden(format!(
                    "operation '{}' belongs to another tenant/service/run",
                    spec.operation_id
                )));
            }
            if existing.params_hash != spec.params_hash {
                return Err(RemoteOperationError::ParameterMismatch(spec.operation_id));
            }
            if existing.state.is_terminal() {
                return Ok(existing);
            }
            return self.recover(&spec.operation_id, owner).await;
        }
        let now = now_ms();
        let mut record = RemoteOperationRecord {
            operation_id: spec.operation_id,
            tenant: spec.tenant,
            service: spec.service,
            run_id: spec.run_id,
            params_hash: spec.params_hash,
            verification: spec.verification,
            handle: None,
            state: RemoteOperationState::Prepared,
            owner_id: Some(owner.id.clone()),
            owner_fence: owner.fence,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: now,
            cancel_requested_at_ms: None,
            related_operation_id: spec.related_operation_id,
            updated_at_ms: now,
        };
        self.store.create(record.clone()).await?;
        record.state = RemoteOperationState::InFlight;
        record.updated_at_ms = now_ms();
        // Persist `InFlight` with the fenced write *before* any remote call.
        // A custom store that does not implement fenced writes fails here
        // (Unsupported) without sending anything; the record stays `Prepared`.
        let record = self.save_owned(record, owner).await?;

        self.send_record(record, owner).await
    }

    /// Reconciles an unfinished operation after a crash or disconnect.
    ///
    /// A new executor may take over by passing a higher `owner.fence`.
    pub async fn recover(
        &self,
        operation_id: &str,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        let mut record = self
            .store
            .load(operation_id)
            .await?
            .ok_or_else(|| RemoteOperationError::NotFound(operation_id.to_string()))?;
        if record.state.is_terminal() {
            return Ok(record);
        }
        if let Some(current) = &record.owner_id {
            if owner.fence < record.owner_fence
                || (owner.fence == record.owner_fence && owner.id != *current)
            {
                return Err(RemoteOperationError::StaleOwner(format!(
                    "operation '{operation_id}' is owned by {current} fence {}",
                    record.owner_fence
                )));
            }
        }
        let ownership_changed = record.owner_id.as_deref() != Some(owner.id.as_str())
            || record.owner_fence != owner.fence;
        if ownership_changed {
            // Persist the takeover before any remote query/send using a fenced
            // write keyed on the previous owner/fence + revision. A custom
            // store that does not implement fenced writes fails closed here,
            // before this executor issues any external call.
            let previous_owner = record.owner_id.clone();
            let previous_fence = record.owner_fence;
            let expected = record.revision;
            record.owner_id = Some(owner.id.clone());
            record.owner_fence = owner.fence;
            record.updated_at_ms = now_ms();
            match self
                .store
                .replace_if_owner(
                    expected,
                    previous_owner.as_deref(),
                    previous_fence,
                    record.clone(),
                )
                .await
            {
                Ok(()) => record.revision = expected + 1,
                Err(RemoteOperationError::Conflict(_))
                | Err(RemoteOperationError::StaleOwner(_)) => {
                    return Err(RemoteOperationError::StaleOwner(format!(
                        "operation '{operation_id}' was taken over concurrently"
                    )));
                }
                Err(error) => return Err(error),
            }
        }

        // 0. Crashed after persisting intent but before sending: no external
        // call happened, so sending now is safe regardless of idempotency.
        // Persist `InFlight` before the send so a second crash after the remote
        // accepted the request cannot replay it as a fresh Prepared intent.
        if record.state == RemoteOperationState::Prepared {
            return self.mark_in_flight_and_send(record, owner).await;
        }

        // 1. A saved handle is the strongest proof; query it first.
        if let (Some(handle), true) = (record.handle.clone(), record.verification.query_by_handle) {
            match self.backend.query_by_handle(&record, &handle).await {
                Ok(RemoteQueryOutcome::NotFound) if record.verification.query_by_operation_id => {
                    // Fall through to the business-id query below.
                }
                Ok(outcome) => return self.apply_query(record, outcome, owner).await,
                Err(message) => {
                    record.error = Some(message);
                    record.updated_at_ms = now_ms();
                    return self.save_owned(record, owner).await;
                }
            }
        }
        // 2. No handle (or handle query unsupported): query by business id.
        if record.verification.query_by_operation_id {
            return match self.backend.query_by_operation_id(&record).await {
                Ok(RemoteQueryOutcome::NotFound) => self.retry_or_unknown(record, owner).await,
                Ok(outcome) => self.apply_query(record, outcome, owner).await,
                Err(message) => {
                    record.state = RemoteOperationState::Unknown;
                    record.error = Some(message);
                    record.updated_at_ms = now_ms();
                    self.save_owned(record, owner).await
                }
            };
        }
        // 3. No query capability: only an explicitly idempotent resend is safe.
        self.retry_or_unknown(record, owner).await
    }

    /// Requests cancellation. If the service does not confirm immediately,
    /// records `CancelPending`; later recovery checks the final state.
    pub async fn cancel(
        &self,
        operation_id: &str,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        let mut record = self.owned_record(operation_id, owner).await?;
        if record.state.is_terminal() {
            return Ok(record);
        }
        if record.state == RemoteOperationState::CancelPending
            && record.cancel_requested_at_ms.is_some()
        {
            // A concurrent or previous caller already persisted the cancel
            // intent; do not call the remote service a second time.
            return Ok(record);
        }
        let now = now_ms();
        record.cancel_requested_at_ms = Some(now);
        record.state = RemoteOperationState::CancelPending;
        record.updated_at_ms = now;
        let mut record = self.save_owned(record, owner).await?;
        match self.backend.cancel(&record).await {
            Ok(RemoteCancelOutcome::Cancelled) => {
                record.state = RemoteOperationState::Cancelled;
            }
            Ok(RemoteCancelOutcome::Pending) => {
                record.state = RemoteOperationState::CancelPending;
            }
            Ok(RemoteCancelOutcome::Unknown(message)) => {
                record.state = RemoteOperationState::CancelPending;
                record.error = Some(message);
            }
            Err(message) => {
                record.state = RemoteOperationState::CancelPending;
                record.error = Some(message);
            }
        }
        record.updated_at_ms = now_ms();
        self.save_owned(record, owner).await
    }

    /// Applies a host/operator decision for an unknown/review operation.
    ///
    /// `Succeeded`/`Failed` store the supplied evidence; `Unknown`/`NeedsReview`
    /// keep the operation blocked. Starting a *new* business operation must use
    /// [`begin`](Self::begin) with a fresh operation id and
    /// `related_operation_id`.
    pub async fn resolve(
        &self,
        operation_id: &str,
        owner: &OperationOwner,
        resolution: RemoteResolution,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        let mut record = self.owned_record(operation_id, owner).await?;
        let target = resolution_state(&resolution);
        if record.state.is_terminal() {
            if record.state == target {
                return Ok(record);
            }
            return Err(RemoteOperationError::Conflict(format!(
                "operation '{operation_id}' is already terminal ({:?}) and cannot be resolved to {target:?}",
                record.state
            )));
        }
        apply_resolution(&mut record, resolution);
        record.updated_at_ms = now_ms();
        self.save_owned(record, owner).await
    }

    /// Loads one record.
    pub async fn get(
        &self,
        operation_id: &str,
    ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
        self.store.load(operation_id).await
    }

    /// Loads one record, rejecting a record that belongs to another tenant.
    pub async fn get_for_tenant(
        &self,
        operation_id: &str,
        tenant: &str,
    ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
        match self.store.load(operation_id).await? {
            Some(record) if record.tenant != tenant => Err(RemoteOperationError::Forbidden(
                format!("operation '{operation_id}' belongs to another tenant"),
            )),
            other => Ok(other),
        }
    }

    /// Lists operations belonging to a run.
    pub async fn for_run(
        &self,
        run_id: &str,
    ) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
        let mut records: Vec<_> = self
            .store
            .list()
            .await?
            .into_iter()
            .filter(|record| record.run_id == run_id)
            .collect();
        records.sort_by(|left, right| left.operation_id.cmp(&right.operation_id));
        Ok(records)
    }

    /// Lists operations belonging to a run within one tenant.
    pub async fn for_run_in_tenant(
        &self,
        run_id: &str,
        tenant: &str,
    ) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
        let mut records: Vec<_> = self
            .store
            .list()
            .await?
            .into_iter()
            .filter(|record| record.run_id == run_id && record.tenant == tenant)
            .collect();
        records.sort_by(|left, right| left.operation_id.cmp(&right.operation_id));
        Ok(records)
    }

    async fn owned_record(
        &self,
        operation_id: &str,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        let record = self
            .store
            .load(operation_id)
            .await?
            .ok_or_else(|| RemoteOperationError::NotFound(operation_id.to_string()))?;
        let owner_matches = record
            .owner_id
            .as_deref()
            .is_some_and(|current| current == owner.id && record.owner_fence == owner.fence);
        if !owner_matches {
            return Err(RemoteOperationError::StaleOwner(format!(
                "operation '{operation_id}' is not owned by {} fence {}",
                owner.id, owner.fence
            )));
        }
        Ok(record)
    }

    async fn save_owned(
        &self,
        record: RemoteOperationRecord,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        if record.owner_id.as_deref() != Some(owner.id.as_str())
            || record.owner_fence != owner.fence
        {
            return Err(RemoteOperationError::StaleOwner(record.operation_id));
        }
        let expected = record.revision;
        self.store
            .replace_if_owner(
                expected,
                Some(owner.id.as_str()),
                owner.fence,
                record.clone(),
            )
            .await?;
        let mut saved = record;
        saved.revision = expected + 1;
        Ok(saved)
    }

    async fn apply_query(
        &self,
        mut record: RemoteOperationRecord,
        outcome: RemoteQueryOutcome,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        match outcome {
            RemoteQueryOutcome::Pending => {
                if record.state != RemoteOperationState::CancelPending {
                    record.state = RemoteOperationState::InFlight;
                }
                record.error = None;
            }
            RemoteQueryOutcome::Succeeded(observation) => {
                record.state = RemoteOperationState::Succeeded;
                record.observation = Some(observation);
                record.error = None;
            }
            RemoteQueryOutcome::Failed(reason) => {
                record.state = RemoteOperationState::Failed;
                record.error = Some(reason);
            }
            RemoteQueryOutcome::NotFound => {
                if record.state == RemoteOperationState::CancelPending
                    || record.cancel_requested_at_ms.is_some()
                {
                    record.state = RemoteOperationState::CancelPending;
                    record.error = Some(
                        "remote service has no record of this operation yet; cancellation is still unconfirmed"
                            .to_string(),
                    );
                } else {
                    record.state = RemoteOperationState::Unknown;
                    record.error =
                        Some("remote service has no record of this operation".to_string());
                }
            }
            RemoteQueryOutcome::Unknown(reason) => {
                record.state = RemoteOperationState::Unknown;
                record.error = Some(reason);
            }
        }
        record.updated_at_ms = now_ms();
        self.save_owned(record, owner).await
    }

    async fn retry_or_unknown(
        &self,
        mut record: RemoteOperationRecord,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        if record.cancel_requested_at_ms.is_some() {
            record.state = RemoteOperationState::CancelPending;
            record.error = Some(
                "cancellation was requested but the final remote state cannot be verified"
                    .to_string(),
            );
            record.updated_at_ms = now_ms();
            return self.save_owned(record, owner).await;
        }
        let resend_safe = record.verification.idempotent_resend
            && match record.verification.idempotency_window_ms {
                None => true,
                Some(window) => now_ms().saturating_sub(record.first_attempt_at_ms) <= window,
            };
        // Only a Prepared intent (handled before this helper) or an explicitly
        // Unknown outcome may transition into a fresh send. InFlight,
        // HandleRecorded, CancelPending and NeedsReview must never be resent
        // automatically: repeating recover must stay in NeedsReview until a
        // host explicitly decides how to proceed.
        let can_resend = resend_safe && record.state == RemoteOperationState::Unknown;
        if can_resend {
            self.mark_in_flight_and_send(record, owner).await
        } else {
            let was_review = record.state == RemoteOperationState::NeedsReview;
            record.state = RemoteOperationState::NeedsReview;
            record.error = Some(if was_review {
                "operation already needs host review; automatic resend is not allowed".to_string()
            } else if resend_safe {
                "operation is still in flight; query it again instead of resending".to_string()
            } else {
                "remote outcome cannot be queried and the operation cannot be safely resent"
                    .to_string()
            });
            record.updated_at_ms = now_ms();
            self.save_owned(record, owner).await
        }
    }

    async fn mark_in_flight_and_send(
        &self,
        mut record: RemoteOperationRecord,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        record.state = RemoteOperationState::InFlight;
        record.error = None;
        record.updated_at_ms = now_ms();
        let persisted = self.save_owned(record, owner).await?;
        self.send_record(persisted, owner).await
    }

    async fn send_record(
        &self,
        mut record: RemoteOperationRecord,
        owner: &OperationOwner,
    ) -> Result<RemoteOperationRecord, RemoteOperationError> {
        match self.backend.send(&record).await {
            Ok(RemoteSendOutcome::Accepted { handle }) => {
                record.handle = handle;
                record.state = if record.handle.is_some() {
                    RemoteOperationState::HandleRecorded
                } else {
                    RemoteOperationState::InFlight
                };
                record.error = None;
            }
            Ok(RemoteSendOutcome::Rejected(reason)) => {
                record.state = RemoteOperationState::Failed;
                record.error = Some(reason);
            }
            Err(message) => {
                record.state = RemoteOperationState::Unknown;
                record.error = Some(message);
            }
        }
        record.updated_at_ms = now_ms();
        self.save_owned(record, owner).await
    }
}

const MAX_HOST_RESOLUTION_ATTEMPTS: usize = 4;

/// Target state produced by a host resolution.
fn resolution_state(resolution: &RemoteResolution) -> RemoteOperationState {
    match resolution {
        RemoteResolution::Succeeded(_) => RemoteOperationState::Succeeded,
        RemoteResolution::Failed(_) => RemoteOperationState::Failed,
        RemoteResolution::Cancelled(_) => RemoteOperationState::Cancelled,
        RemoteResolution::Unknown(_) => RemoteOperationState::Unknown,
        RemoteResolution::NeedsReview(_) => RemoteOperationState::NeedsReview,
    }
}

/// Applies a host decision directly to the durable store without requiring the
/// caller to impersonate the current executor fence. The HTTP/trace layer must
/// authorize the host actor before calling this helper.
///
/// A terminal record is idempotent only when the requested resolution already
/// matches its final state; a conflicting resolution is an error instead of a
/// silent success. Concurrent writes are retried on revision conflicts.
pub async fn resolve_host_decision(
    store: &dyn RemoteOperationStore,
    operation_id: &str,
    resolution: RemoteResolution,
) -> Result<RemoteOperationRecord, RemoteOperationError> {
    let target = resolution_state(&resolution);
    let mut last_conflict: Option<String> = None;
    for attempt in 0..MAX_HOST_RESOLUTION_ATTEMPTS {
        let mut record = store
            .load(operation_id)
            .await?
            .ok_or_else(|| RemoteOperationError::NotFound(operation_id.to_string()))?;
        if record.state.is_terminal() {
            if record.state == target {
                return Ok(record);
            }
            return Err(RemoteOperationError::Conflict(format!(
                "operation '{operation_id}' is already terminal ({:?}) and cannot be resolved to {target:?}",
                record.state
            )));
        }
        apply_resolution(&mut record, resolution.clone());
        record.updated_at_ms = now_ms();
        let expected = record.revision;
        match store.replace(expected, record.clone()).await {
            Ok(()) => {
                record.revision = expected + 1;
                return Ok(record);
            }
            Err(RemoteOperationError::Conflict(message))
                if attempt + 1 < MAX_HOST_RESOLUTION_ATTEMPTS =>
            {
                last_conflict = Some(message);
            }
            Err(error) => return Err(error),
        }
    }
    Err(RemoteOperationError::Conflict(format!(
        "operation '{operation_id}' resolution conflicted after {MAX_HOST_RESOLUTION_ATTEMPTS} attempts: {}",
        last_conflict.unwrap_or_default()
    )))
}

fn apply_resolution(record: &mut RemoteOperationRecord, resolution: RemoteResolution) {
    match resolution {
        RemoteResolution::Succeeded(observation) => {
            record.state = RemoteOperationState::Succeeded;
            record.observation = Some(observation);
            record.error = None;
        }
        RemoteResolution::Failed(reason) => {
            record.state = RemoteOperationState::Failed;
            record.error = Some(reason);
        }
        RemoteResolution::Cancelled(reason) => {
            record.state = RemoteOperationState::Cancelled;
            record.observation = Some(reason);
            record.error = None;
        }
        RemoteResolution::Unknown(reason) => {
            record.state = RemoteOperationState::Unknown;
            record.error = Some(reason);
        }
        RemoteResolution::NeedsReview(reason) => {
            record.state = RemoteOperationState::NeedsReview;
            record.error = Some(reason);
        }
    }
}

/// Host/operator decision for an unresolved remote operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteResolution {
    /// Evidence proves the operation succeeded.
    Succeeded(String),
    /// Evidence proves the operation failed.
    Failed(String),
    /// Evidence proves the operation was cancelled.
    Cancelled(String),
    /// Still unknown; keep blocked.
    Unknown(String),
    /// Requires manual review before any retry.
    NeedsReview(String),
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct MockRemote {
        sends: AtomicUsize,
        queries: AtomicUsize,
        cancellations: AtomicUsize,
        /// When set, the next send is recorded remotely but returns an error
        /// (simulating a response lost after the service accepted the request).
        lose_send_response: std::sync::atomic::AtomicBool,
        /// Remote record keyed by operation id: None means not found.
        remote: Mutex<HashMap<String, RemoteQueryOutcome>>,
        cancel_pending: std::sync::atomic::AtomicBool,
    }

    #[async_trait]
    impl RemoteOperationBackend for MockRemote {
        async fn send(&self, record: &RemoteOperationRecord) -> Result<RemoteSendOutcome, String> {
            self.sends.fetch_add(1, Ordering::SeqCst);
            self.remote
                .lock()
                .await
                .insert(record.operation_id.clone(), RemoteQueryOutcome::Pending);
            if self.lose_send_response.load(Ordering::SeqCst) {
                return Err("connection reset after request".to_string());
            }
            Ok(RemoteSendOutcome::Accepted {
                handle: Some(format!("handle-{}", record.operation_id)),
            })
        }

        async fn query_by_handle(
            &self,
            _: &RemoteOperationRecord,
            _: &str,
        ) -> Result<RemoteQueryOutcome, String> {
            self.queries.fetch_add(1, Ordering::SeqCst);
            Ok(RemoteQueryOutcome::Succeeded("remote-ok".to_string()))
        }

        async fn query_by_operation_id(
            &self,
            record: &RemoteOperationRecord,
        ) -> Result<RemoteQueryOutcome, String> {
            self.queries.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .remote
                .lock()
                .await
                .get(&record.operation_id)
                .cloned()
                .unwrap_or(RemoteQueryOutcome::NotFound))
        }

        async fn cancel(&self, _: &RemoteOperationRecord) -> Result<RemoteCancelOutcome, String> {
            self.cancellations.fetch_add(1, Ordering::SeqCst);
            if self.cancel_pending.load(Ordering::SeqCst) {
                Ok(RemoteCancelOutcome::Pending)
            } else {
                Ok(RemoteCancelOutcome::Cancelled)
            }
        }
    }

    fn spec(operation_id: &str, capability: VerificationCapability) -> RemoteOperationSpec {
        RemoteOperationSpec {
            operation_id: operation_id.to_string(),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "hash-1".to_string(),
            verification: capability,
            related_operation_id: None,
        }
    }

    fn owner(id: &str, fence: u64) -> OperationOwner {
        OperationOwner {
            id: id.to_string(),
            fence,
        }
    }

    #[tokio::test]
    async fn saved_handle_is_queried_on_recovery_without_resending() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: true,
            query_by_operation_id: false,
            idempotent_resend: false,
            idempotency_window_ms: None,
        };
        let record = manager
            .begin(spec("op-1", capability), &owner("old", 1))
            .await
            .unwrap();
        assert_eq!(record.state, RemoteOperationState::HandleRecorded);
        // New executor with a higher fence takes over and queries the handle.
        let record = manager.recover("op-1", &owner("new", 2)).await.unwrap();
        assert_eq!(record.state, RemoteOperationState::Succeeded);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
        assert_eq!(backend.queries.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn lost_response_without_handle_is_verified_by_operation_id() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        backend.lose_send_response.store(true, Ordering::SeqCst);
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: false,
            query_by_operation_id: true,
            idempotent_resend: true,
            idempotency_window_ms: Some(60_000),
        };
        let record = manager
            .begin(spec("op-2", capability), &owner("old", 1))
            .await
            .unwrap();
        assert_eq!(record.state, RemoteOperationState::Unknown);
        backend.remote.lock().await.insert(
            "op-2".to_string(),
            RemoteQueryOutcome::Succeeded("remote-ok".to_string()),
        );
        let record = manager.recover("op-2", &owner("new", 2)).await.unwrap();
        assert_eq!(record.state, RemoteOperationState::Succeeded);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unverifiable_operation_stays_unknown_and_is_not_resent() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        backend.lose_send_response.store(true, Ordering::SeqCst);
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability::default();
        let record = manager
            .begin(spec("op-3", capability), &owner("old", 1))
            .await
            .unwrap();
        assert_eq!(record.state, RemoteOperationState::Unknown);
        let record = manager.recover("op-3", &owner("new", 2)).await.unwrap();
        assert_eq!(record.state, RemoteOperationState::NeedsReview);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn needs_review_is_not_resent_on_repeat_or_after_host_resolution() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: false,
            query_by_operation_id: false,
            idempotent_resend: true,
            idempotency_window_ms: None,
        };
        let now = now_ms();
        store
            .create(RemoteOperationRecord {
                operation_id: "op-review".to_string(),
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                params_hash: "hash-1".to_string(),
                verification: capability,
                handle: None,
                state: RemoteOperationState::InFlight,
                owner_id: Some("old".to_string()),
                owner_fence: 1,
                revision: 0,
                observation: None,
                error: None,
                first_attempt_at_ms: now.saturating_sub(1_000),
                cancel_requested_at_ms: None,
                related_operation_id: None,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        let first = manager
            .recover("op-review", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(first.state, RemoteOperationState::NeedsReview);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 0);
        // A second recover must not interpret NeedsReview as safe to resend.
        let second = manager
            .recover("op-review", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(second.state, RemoteOperationState::NeedsReview);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 0);
        // A host resolution to NeedsReview must keep it blocked as well.
        let resolved = crate::operations::resolve_host_decision(
            store.as_ref(),
            "op-review",
            RemoteResolution::NeedsReview("operator review".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(resolved.state, RemoteOperationState::NeedsReview);
        let third = manager
            .recover("op-review", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(third.state, RemoteOperationState::NeedsReview);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn crash_after_intent_before_send_is_sent_once_on_recovery() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let prepared = RemoteOperationRecord {
            operation_id: "op-prepared".to_string(),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "hash-1".to_string(),
            verification: VerificationCapability::default(),
            handle: None,
            state: RemoteOperationState::Prepared,
            owner_id: Some("old".to_string()),
            owner_fence: 1,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: now_ms(),
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: now_ms(),
        };
        store.create(prepared).await.unwrap();
        let record = manager
            .recover("op-prepared", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(record.state, RemoteOperationState::HandleRecorded);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stale_owner_cannot_overwrite_or_resolve() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: true,
            ..Default::default()
        };
        manager
            .begin(spec("op-4", capability), &owner("old", 1))
            .await
            .unwrap();
        manager.recover("op-4", &owner("new", 2)).await.unwrap();
        let error = manager
            .resolve(
                "op-4",
                &owner("old", 1),
                RemoteResolution::Failed("stale".into()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::StaleOwner(_)));
        let final_record = manager.get("op-4").await.unwrap().unwrap();
        assert_eq!(final_record.owner_id.as_deref(), Some("new"));
    }

    #[tokio::test]
    async fn pending_cancel_without_query_support_never_resends_original_operation() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        backend.cancel_pending.store(true, Ordering::SeqCst);
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let who = owner("worker", 1);
        manager
            .begin(
                spec("op-cancel-unverifiable", VerificationCapability::default()),
                &who,
            )
            .await
            .unwrap();
        let pending = manager
            .cancel("op-cancel-unverifiable", &who)
            .await
            .unwrap();
        assert_eq!(pending.state, RemoteOperationState::CancelPending);
        let recovered = manager
            .recover("op-cancel-unverifiable", &who)
            .await
            .unwrap();
        assert_eq!(recovered.state, RemoteOperationState::CancelPending);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
        assert!(recovered
            .error
            .as_deref()
            .is_some_and(|error| error.contains("cancellation")));
    }

    #[tokio::test]
    async fn cancel_timeout_stays_pending_until_final_state_is_queried() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        backend.cancel_pending.store(true, Ordering::SeqCst);
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: true,
            ..Default::default()
        };
        let who = owner("worker", 1);
        let first = manager.begin(spec("op-5", capability), &who).await.unwrap();
        let cancelled = manager.cancel("op-5", &who).await.unwrap();
        assert_eq!(cancelled.state, RemoteOperationState::CancelPending);
        assert!(cancelled.cancel_requested_at_ms.is_some());
        // The query outcome in the mock is success, so the final evidence
        // wins over the unconfirmed cancellation.
        let final_record = manager.recover("op-5", &who).await.unwrap();
        assert_eq!(final_record.state, RemoteOperationState::Succeeded);
        assert_eq!(first.handle.as_deref(), Some("handle-op-5"));
    }

    #[tokio::test]
    async fn prepared_recovery_persists_in_flight_before_sending() {
        struct ObservingBackend {
            store: Arc<MemoryRemoteOperationStore>,
            observed: Mutex<Option<RemoteOperationState>>,
        }

        #[async_trait]
        impl RemoteOperationBackend for ObservingBackend {
            async fn send(
                &self,
                record: &RemoteOperationRecord,
            ) -> Result<RemoteSendOutcome, String> {
                let persisted = self
                    .store
                    .load(&record.operation_id)
                    .await
                    .unwrap()
                    .unwrap();
                *self.observed.lock().await = Some(persisted.state);
                Ok(RemoteSendOutcome::Accepted { handle: None })
            }

            async fn query_by_handle(
                &self,
                _: &RemoteOperationRecord,
                _: &str,
            ) -> Result<RemoteQueryOutcome, String> {
                Ok(RemoteQueryOutcome::Pending)
            }

            async fn query_by_operation_id(
                &self,
                _: &RemoteOperationRecord,
            ) -> Result<RemoteQueryOutcome, String> {
                Ok(RemoteQueryOutcome::NotFound)
            }

            async fn cancel(
                &self,
                _: &RemoteOperationRecord,
            ) -> Result<RemoteCancelOutcome, String> {
                Ok(RemoteCancelOutcome::Pending)
            }
        }

        let store = Arc::new(MemoryRemoteOperationStore::new());
        let now = now_ms();
        store
            .create(RemoteOperationRecord {
                operation_id: "op-prepared-observed".to_string(),
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                params_hash: "hash-1".to_string(),
                verification: VerificationCapability::default(),
                handle: None,
                state: RemoteOperationState::Prepared,
                owner_id: Some("old".to_string()),
                owner_fence: 1,
                revision: 0,
                observation: None,
                error: None,
                first_attempt_at_ms: now,
                cancel_requested_at_ms: None,
                related_operation_id: None,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        let backend = Arc::new(ObservingBackend {
            store: Arc::clone(&store),
            observed: Mutex::new(None),
        });
        let manager = RemoteOperations::new(store, Arc::clone(&backend));
        let recovered = manager
            .recover("op-prepared-observed", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(recovered.state, RemoteOperationState::InFlight);
        assert_eq!(
            *backend.observed.lock().await,
            Some(RemoteOperationState::InFlight)
        );
    }

    #[tokio::test]
    async fn host_resolution_supports_confirmed_cancellation() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), backend);
        manager
            .begin(
                spec("op-host-cancel", VerificationCapability::default()),
                &owner("worker", 1),
            )
            .await
            .unwrap();
        let resolved = resolve_host_decision(
            store.as_ref(),
            "op-host-cancel",
            RemoteResolution::Cancelled("operator confirmed".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(resolved.state, RemoteOperationState::Cancelled);
    }

    #[tokio::test]
    async fn host_resolution_terminal_is_idempotent_only_for_the_same_state() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::new(MockRemote::default()));
        manager
            .begin(
                spec("op-terminal", VerificationCapability::default()),
                &owner("worker", 1),
            )
            .await
            .unwrap();
        let first = resolve_host_decision(
            store.as_ref(),
            "op-terminal",
            RemoteResolution::Cancelled("operator confirmed".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(first.state, RemoteOperationState::Cancelled);
        let revision = first.revision;

        // Same terminal state again is an idempotent no-op.
        let again = resolve_host_decision(
            store.as_ref(),
            "op-terminal",
            RemoteResolution::Cancelled("operator confirmed".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(again.state, RemoteOperationState::Cancelled);
        assert_eq!(again.revision, revision);

        // A different resolution must not pretend to succeed on a terminal record.
        let error = resolve_host_decision(
            store.as_ref(),
            "op-terminal",
            RemoteResolution::Failed("late failure report".to_string()),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Conflict(_)));
        assert!(error.to_string().contains("already terminal"));
        assert_eq!(
            store.load("op-terminal").await.unwrap().unwrap().state,
            RemoteOperationState::Cancelled
        );
    }

    struct ConflictOnceStore {
        inner: Arc<MemoryRemoteOperationStore>,
        fail_next_replace: std::sync::atomic::AtomicBool,
        replace_calls: AtomicUsize,
    }

    #[async_trait]
    impl RemoteOperationStore for ConflictOnceStore {
        async fn load(
            &self,
            operation_id: &str,
        ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
            self.inner.load(operation_id).await
        }
        async fn create(&self, record: RemoteOperationRecord) -> Result<(), RemoteOperationError> {
            self.inner.create(record).await
        }
        async fn replace(
            &self,
            expected_revision: u64,
            record: RemoteOperationRecord,
        ) -> Result<(), RemoteOperationError> {
            self.replace_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_next_replace.swap(false, Ordering::SeqCst) {
                return Err(RemoteOperationError::Conflict(
                    "simulated concurrent write".to_string(),
                ));
            }
            self.inner.replace(expected_revision, record).await
        }
        async fn replace_if_owner(
            &self,
            expected_revision: u64,
            expected_owner: Option<&str>,
            expected_fence: u64,
            record: RemoteOperationRecord,
        ) -> Result<(), RemoteOperationError> {
            self.inner
                .replace_if_owner(expected_revision, expected_owner, expected_fence, record)
                .await
        }
        async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
            self.inner.list().await
        }
    }

    #[tokio::test]
    async fn host_resolution_retries_after_revision_conflict() {
        let inner = Arc::new(MemoryRemoteOperationStore::new());
        let manager = RemoteOperations::new(Arc::clone(&inner), Arc::new(MockRemote::default()));
        manager
            .begin(
                spec("op-cas", VerificationCapability::default()),
                &owner("worker", 1),
            )
            .await
            .unwrap();
        let store = ConflictOnceStore {
            inner,
            fail_next_replace: std::sync::atomic::AtomicBool::new(true),
            replace_calls: AtomicUsize::new(0),
        };
        let resolved = resolve_host_decision(
            &store,
            "op-cas",
            RemoteResolution::Succeeded("verified remotely".to_string()),
        )
        .await
        .unwrap();
        assert_eq!(resolved.state, RemoteOperationState::Succeeded);
        assert_eq!(store.replace_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            store.load("op-cas").await.unwrap().unwrap().state,
            RemoteOperationState::Succeeded
        );
    }

    #[tokio::test]
    async fn file_store_survives_reopen_and_parameter_reuse_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FileRemoteOperationStore::new(dir.path()).unwrap());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(store, backend);
        let capability = VerificationCapability {
            query_by_handle: true,
            ..Default::default()
        };
        manager
            .begin(spec("op-6", capability.clone()), &owner("worker", 1))
            .await
            .unwrap();
        let reopened_store = Arc::new(FileRemoteOperationStore::new(dir.path()).unwrap());
        let reopened = RemoteOperations::new(reopened_store, Arc::new(MockRemote::default()));
        let loaded = reopened.get("op-6").await.unwrap().unwrap();
        assert_eq!(loaded.state, RemoteOperationState::HandleRecorded);
        let mut bad = spec("op-6", capability);
        bad.params_hash = "different".to_string();
        let error = reopened.begin(bad, &owner("worker", 2)).await.unwrap_err();
        assert!(matches!(error, RemoteOperationError::ParameterMismatch(_)));
    }

    #[tokio::test]
    async fn takeover_persists_fence_and_rejects_late_old_owner_store_write() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let capability = VerificationCapability {
            query_by_handle: true,
            ..Default::default()
        };
        manager
            .begin(spec("op-takeover", capability), &owner("old", 1))
            .await
            .unwrap();
        // New executor takes over and resolves through the saved handle.
        let taken = manager
            .recover("op-takeover", &owner("new", 2))
            .await
            .unwrap();
        assert_eq!(taken.state, RemoteOperationState::Succeeded);
        assert_eq!(taken.owner_id.as_deref(), Some("new"));
        assert_eq!(taken.owner_fence, 2);

        // A late write from the old owner using the current revision still
        // fails at the store because the persisted owner/fence changed.
        let mut stale = taken.clone();
        stale.observation = Some("late overwrite".to_string());
        let error = store
            .replace_if_owner(taken.revision, Some("old"), 1, stale)
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::StaleOwner(_)));
        // The old owner cannot resolve either.
        let error = manager
            .resolve(
                "op-takeover",
                &owner("old", 1),
                RemoteResolution::Failed("late".to_string()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::StaleOwner(_)));
    }

    #[tokio::test]
    async fn recover_takeover_uses_fenced_store_write_before_remote_calls() {
        struct RevisionOnlyDelegatingStore(Arc<MemoryRemoteOperationStore>);
        #[async_trait]
        impl RemoteOperationStore for RevisionOnlyDelegatingStore {
            async fn load(
                &self,
                operation_id: &str,
            ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
                self.0.load(operation_id).await
            }
            async fn create(
                &self,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                self.0.create(record).await
            }
            async fn replace(
                &self,
                expected_revision: u64,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                self.0.replace(expected_revision, record).await
            }
            async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
                self.0.list().await
            }
        }
        let inner = Arc::new(MemoryRemoteOperationStore::new());
        inner
            .create(RemoteOperationRecord {
                operation_id: "op-unfenced-takeover".to_string(),
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                params_hash: "hash".to_string(),
                verification: VerificationCapability {
                    query_by_handle: true,
                    ..Default::default()
                },
                handle: Some("handle-1".to_string()),
                state: RemoteOperationState::HandleRecorded,
                owner_id: Some("old".to_string()),
                owner_fence: 1,
                revision: 0,
                observation: None,
                error: None,
                first_attempt_at_ms: 0,
                cancel_requested_at_ms: None,
                related_operation_id: None,
                updated_at_ms: 0,
            })
            .await
            .unwrap();
        let store = Arc::new(RevisionOnlyDelegatingStore(Arc::clone(&inner)));
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(store, Arc::clone(&backend));
        let error = manager
            .recover("op-unfenced-takeover", &owner("new", 2))
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Unsupported(_)));
        // No remote query or send happened before the fenced takeover failed.
        assert_eq!(backend.queries.load(Ordering::SeqCst), 0);
        assert_eq!(backend.sends.load(Ordering::SeqCst), 0);
        let unchanged = inner.load("op-unfenced-takeover").await.unwrap().unwrap();
        assert_eq!(unchanged.owner_id.as_deref(), Some("old"));
        assert_eq!(unchanged.owner_fence, 1);
    }

    #[tokio::test]
    async fn recover_takeover_conflict_does_not_issue_remote_calls() {
        struct FencedConflictStore {
            inner: Arc<MemoryRemoteOperationStore>,
            fail_next: std::sync::atomic::AtomicBool,
        }
        #[async_trait]
        impl RemoteOperationStore for FencedConflictStore {
            async fn load(
                &self,
                operation_id: &str,
            ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
                self.inner.load(operation_id).await
            }
            async fn create(
                &self,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                self.inner.create(record).await
            }
            async fn replace(
                &self,
                expected_revision: u64,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                self.inner.replace(expected_revision, record).await
            }
            async fn replace_if_owner(
                &self,
                expected_revision: u64,
                expected_owner: Option<&str>,
                expected_fence: u64,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                if self.fail_next.swap(false, Ordering::SeqCst) {
                    return Err(RemoteOperationError::StaleOwner(
                        "simulated concurrent takeover".to_string(),
                    ));
                }
                self.inner
                    .replace_if_owner(expected_revision, expected_owner, expected_fence, record)
                    .await
            }
            async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
                self.inner.list().await
            }
        }
        let inner = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let capability = VerificationCapability {
            query_by_handle: true,
            ..Default::default()
        };
        let manager = RemoteOperations::new(Arc::clone(&inner), Arc::clone(&backend));
        manager
            .begin(spec("op-takeover-conflict", capability), &owner("old", 1))
            .await
            .unwrap();
        let queries_before = backend.queries.load(Ordering::SeqCst);
        let store = Arc::new(FencedConflictStore {
            inner: Arc::clone(&inner),
            fail_next: std::sync::atomic::AtomicBool::new(true),
        });
        let conflicted = RemoteOperations::new(store, Arc::clone(&backend));
        let error = conflicted
            .recover("op-takeover-conflict", &owner("new", 2))
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::StaleOwner(_)));
        assert_eq!(backend.queries.load(Ordering::SeqCst), queries_before);
        let unchanged = inner.load("op-takeover-conflict").await.unwrap().unwrap();
        assert_eq!(unchanged.owner_id.as_deref(), Some("old"));
        assert_eq!(unchanged.owner_fence, 1);
    }

    #[tokio::test]
    async fn concurrent_recover_sends_at_most_once() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let prepared = RemoteOperationRecord {
            operation_id: "op-concurrent-recover".to_string(),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "hash-1".to_string(),
            verification: VerificationCapability::default(),
            handle: None,
            state: RemoteOperationState::Prepared,
            owner_id: Some("old".to_string()),
            owner_fence: 1,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: now_ms(),
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: now_ms(),
        };
        store.create(prepared).await.unwrap();
        let first = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let second = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        let takeover_owner = owner("new", 2);
        let (a, b) = tokio::join!(
            first.recover("op-concurrent-recover", &takeover_owner),
            second.recover("op-concurrent-recover", &takeover_owner),
        );
        // At most one recovery wins the send; the other either loses the
        // takeover/state CAS or observes InFlight without resending.
        assert!(
            a.is_ok() || b.is_ok(),
            "one recovery should succeed: {a:?} / {b:?}"
        );
        assert_eq!(backend.sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancel_is_idempotent_and_query_not_found_keeps_cancel_pending() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        backend.cancel_pending.store(true, Ordering::SeqCst);
        let manager = RemoteOperations::new(Arc::clone(&store), Arc::clone(&backend));
        manager
            .begin(
                spec("op-cancel-once", VerificationCapability::default()),
                &owner("w", 1),
            )
            .await
            .unwrap();
        let first = manager
            .cancel("op-cancel-once", &owner("w", 1))
            .await
            .unwrap();
        assert_eq!(first.state, RemoteOperationState::CancelPending);
        let second = manager
            .cancel("op-cancel-once", &owner("w", 1))
            .await
            .unwrap();
        assert_eq!(second.state, RemoteOperationState::CancelPending);
        assert_eq!(backend.cancellations.load(Ordering::SeqCst), 1);

        // A handle query returning NotFound must not erase CancelPending.
        struct NotFoundBackend;
        #[async_trait]
        impl RemoteOperationBackend for NotFoundBackend {
            async fn send(&self, _: &RemoteOperationRecord) -> Result<RemoteSendOutcome, String> {
                Ok(RemoteSendOutcome::Accepted { handle: None })
            }
            async fn query_by_handle(
                &self,
                _: &RemoteOperationRecord,
                _: &str,
            ) -> Result<RemoteQueryOutcome, String> {
                Ok(RemoteQueryOutcome::NotFound)
            }
            async fn query_by_operation_id(
                &self,
                _: &RemoteOperationRecord,
            ) -> Result<RemoteQueryOutcome, String> {
                Ok(RemoteQueryOutcome::NotFound)
            }
            async fn cancel(
                &self,
                _: &RemoteOperationRecord,
            ) -> Result<RemoteCancelOutcome, String> {
                Ok(RemoteCancelOutcome::Pending)
            }
        }
        let store2 = Arc::new(MemoryRemoteOperationStore::new());
        let now = now_ms();
        store2
            .create(RemoteOperationRecord {
                operation_id: "op-cancel-nf".to_string(),
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                params_hash: "hash-1".to_string(),
                verification: VerificationCapability {
                    query_by_handle: true,
                    query_by_operation_id: true,
                    idempotent_resend: false,
                    idempotency_window_ms: None,
                },
                handle: Some("handle-1".to_string()),
                state: RemoteOperationState::CancelPending,
                owner_id: Some("w".to_string()),
                owner_fence: 1,
                revision: 0,
                observation: None,
                error: None,
                first_attempt_at_ms: now,
                cancel_requested_at_ms: Some(now),
                related_operation_id: None,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        let manager2 = RemoteOperations::new(Arc::clone(&store2), Arc::new(NotFoundBackend));
        let recovered = manager2
            .recover("op-cancel-nf", &owner("w", 1))
            .await
            .unwrap();
        assert_eq!(recovered.state, RemoteOperationState::CancelPending);
        assert!(recovered
            .error
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("cancel"));
    }

    #[tokio::test]
    async fn resolve_rejects_changing_a_terminal_state() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), backend);
        manager
            .begin(
                spec("op-resolve-terminal", VerificationCapability::default()),
                &owner("w", 1),
            )
            .await
            .unwrap();
        let first = manager
            .resolve(
                "op-resolve-terminal",
                &owner("w", 1),
                RemoteResolution::Succeeded("done".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(first.state, RemoteOperationState::Succeeded);
        // Same terminal state is idempotent.
        let same = manager
            .resolve(
                "op-resolve-terminal",
                &owner("w", 1),
                RemoteResolution::Succeeded("done again".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(same.state, RemoteOperationState::Succeeded);
        // A different terminal state is rejected.
        let error = manager
            .resolve(
                "op-resolve-terminal",
                &owner("w", 1),
                RemoteResolution::Failed("changed mind".to_string()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Conflict(_)));
        assert_eq!(
            store
                .load("op-resolve-terminal")
                .await
                .unwrap()
                .unwrap()
                .state,
            RemoteOperationState::Succeeded
        );
    }

    #[tokio::test]
    async fn tenant_aware_reads_reject_cross_tenant_access() {
        let store = Arc::new(MemoryRemoteOperationStore::new());
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(Arc::clone(&store), backend);
        manager
            .begin(
                spec("op-tenant", VerificationCapability::default()),
                &owner("w", 1),
            )
            .await
            .unwrap();
        assert!(manager
            .get_for_tenant("op-tenant", "team-a")
            .await
            .unwrap()
            .is_some());
        let error = manager
            .get_for_tenant("op-tenant", "team-b")
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Forbidden(_)));
        assert_eq!(
            manager
                .for_run_in_tenant("run-1", "team-a")
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(manager
            .for_run_in_tenant("run-1", "team-b")
            .await
            .unwrap()
            .is_empty());
        // The legacy no-tenant APIs keep working for single-tenant callers.
        assert!(manager.get("op-tenant").await.unwrap().is_some());
        assert_eq!(manager.for_run("run-1").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn file_store_replace_missing_record_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileRemoteOperationStore::new(dir.path()).unwrap();
        let mut record = RemoteOperationRecord {
            operation_id: "missing-op".to_string(),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "hash".to_string(),
            verification: VerificationCapability::default(),
            handle: None,
            state: RemoteOperationState::InFlight,
            owner_id: Some("w".to_string()),
            owner_fence: 1,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: 0,
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: 0,
        };
        let error = store.replace(0, record.clone()).await.unwrap_err();
        assert!(matches!(error, RemoteOperationError::NotFound(_)));
        record.operation_id = "missing-op-2".to_string();
        let error = store
            .replace_if_owner(0, Some("w"), 1, record)
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::NotFound(_)));
    }

    struct RevisionOnlyStore;

    #[async_trait]
    impl RemoteOperationStore for RevisionOnlyStore {
        async fn load(
            &self,
            _operation_id: &str,
        ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
            Ok(None)
        }
        async fn create(&self, _record: RemoteOperationRecord) -> Result<(), RemoteOperationError> {
            Ok(())
        }
        async fn replace(
            &self,
            _expected_revision: u64,
            _record: RemoteOperationRecord,
        ) -> Result<(), RemoteOperationError> {
            Ok(())
        }
        async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn custom_store_without_fenced_replace_fails_closed() {
        let store: Arc<dyn RemoteOperationStore> = Arc::new(RevisionOnlyStore);
        let record = RemoteOperationRecord {
            operation_id: "op-unfenced".to_string(),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            params_hash: "hash".to_string(),
            verification: VerificationCapability::default(),
            handle: None,
            state: RemoteOperationState::InFlight,
            owner_id: Some("w".to_string()),
            owner_fence: 1,
            revision: 0,
            observation: None,
            error: None,
            first_attempt_at_ms: 0,
            cancel_requested_at_ms: None,
            related_operation_id: None,
            updated_at_ms: 0,
        };
        assert!(store.replace(0, record.clone()).await.is_ok());
        let error = store
            .replace_if_owner(0, Some("w"), 1, record)
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Unsupported(_)));
    }

    #[tokio::test]
    async fn begin_fails_closed_before_remote_send_when_store_lacks_fenced_writes() {
        struct TrackingRevisionOnlyStore {
            records: Mutex<HashMap<String, RemoteOperationRecord>>,
        }
        #[async_trait]
        impl RemoteOperationStore for TrackingRevisionOnlyStore {
            async fn load(
                &self,
                operation_id: &str,
            ) -> Result<Option<RemoteOperationRecord>, RemoteOperationError> {
                Ok(self.records.lock().await.get(operation_id).cloned())
            }
            async fn create(
                &self,
                record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                self.records
                    .lock()
                    .await
                    .insert(record.operation_id.clone(), record);
                Ok(())
            }
            async fn replace(
                &self,
                expected_revision: u64,
                mut record: RemoteOperationRecord,
            ) -> Result<(), RemoteOperationError> {
                let mut records = self.records.lock().await;
                let existing = records
                    .get_mut(&record.operation_id)
                    .ok_or_else(|| RemoteOperationError::NotFound(record.operation_id.clone()))?;
                if existing.revision != expected_revision {
                    return Err(RemoteOperationError::Conflict(format!(
                        "expected revision {expected_revision}, found {}",
                        existing.revision
                    )));
                }
                record.revision = expected_revision + 1;
                *existing = record;
                Ok(())
            }
            async fn list(&self) -> Result<Vec<RemoteOperationRecord>, RemoteOperationError> {
                Ok(self.records.lock().await.values().cloned().collect())
            }
        }

        let store = Arc::new(TrackingRevisionOnlyStore {
            records: Mutex::new(HashMap::new()),
        });
        let backend = Arc::new(MockRemote::default());
        let manager = RemoteOperations::new(store.clone(), backend.clone());
        let error = manager
            .begin(
                spec("op-unfenced-begin", VerificationCapability::default()),
                &owner("worker-1", 1),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, RemoteOperationError::Unsupported(_)));
        assert_eq!(
            backend.sends.load(Ordering::SeqCst),
            0,
            "no remote request may be sent when the fenced store write is unsupported"
        );
        let stored = store.records.lock().await;
        let record = stored.get("op-unfenced-begin").expect("record created");
        assert_eq!(
            record.state,
            RemoteOperationState::Prepared,
            "the record must not be left InFlight after the pre-send fence fails"
        );
    }
}
