//! Durable bindings for MCP Tasks and mid-flight input (0.37.0 F02).
//!
//! A task binding keeps the server identity, tenant, remote task id and local
//! step/attempt so a restarted process can resume polling and answer
//! `input_required` requests without creating the remote task twice. Input
//! request ids are deduplicated before any `tasks/update` call.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Mutex;

/// Task lifecycle used by the binding coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTaskState {
    /// Bound locally, creation not confirmed yet.
    Queued,
    /// Remote task is running.
    Running,
    /// Remote task asked for additional input.
    InputRequired,
    /// Remote task completed.
    Completed,
    /// Remote task failed.
    Failed,
    /// Cancellation confirmed.
    Cancelled,
    /// Creation/update outcome unknown; verify before retrying.
    Unknown,
}

/// One input request reported by the remote task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpInputRequest {
    /// Request id.
    pub request_id: String,
    /// Prompt shown to the user.
    pub prompt: String,
    /// Optional JSON schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
}

/// Persistent claim marker for an in-flight input or cancel operation.
///
/// Written with a CAS before the remote call so two coordinators sharing a
/// store cannot both send the same remote side effect. `failed` marks an
/// ambiguous response loss: a later caller reconciles with the remote first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpInFlightClaim {
    /// Unique claim id (owner instance + time + counter).
    pub claim_id: String,
    /// Claim time (Unix ms).
    pub claimed_at_ms: u64,
    /// The owning coordinator reported a remote error; reconcile before retry.
    #[serde(default)]
    pub failed: bool,
}

/// Durable local binding for one remote MCP task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTaskBinding {
    /// Latest minimum delay requested by the remote (milliseconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poll_interval_ms: Option<u64>,
    /// Absolute time after which remote retention cannot be assumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    /// Local task id (also the stable create idempotency key).
    pub task_id: String,
    /// Remote task id returned by the server when it differs from `task_id`.
    ///
    /// Optional for compatibility with records persisted before 0.37.1; when
    /// present, polling/update/cancel address the remote task with this id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_task_id: Option<String>,
    /// Tenant that owns the task.
    pub tenant: String,
    /// Remote MCP server identity.
    pub service: String,
    /// Local run that started the task.
    pub run_id: String,
    /// Local step/attempt that started the task.
    pub step: usize,
    /// Attempt number of the local step.
    pub attempt: u32,
    /// Optional checkpoint reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_ref: Option<String>,
    /// Current state.
    pub state: McpTaskState,
    /// Open input requests.
    #[serde(default)]
    pub input_requests: Vec<McpInputRequest>,
    /// Request ids already successfully submitted (dedupe on retry/restart).
    #[serde(default)]
    pub answered_requests: HashSet<String>,
    /// Canonical answer digests, committed atomically with input claims.
    /// Kept after completion so retries can be checked across restarts.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub input_digests: HashMap<String, String>,
    /// Input request claims currently being submitted (keyed by request id).
    #[serde(default)]
    pub in_flight_inputs: HashMap<String, McpInFlightClaim>,
    /// Cancellation claim currently being submitted, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_claim: Option<McpInFlightClaim>,
    /// Creation claim currently being submitted, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub create_claim: Option<McpInFlightClaim>,
    /// Remote result, when completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Failure/unknown detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Revision for optimistic concurrency.
    pub revision: u64,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
}

impl McpTaskBinding {
    fn check_input_digest(&self, id: &str, digest: &str) -> Result<(), McpTaskError> {
        match self.input_digests.get(id) {
            Some(saved) if saved != digest => Err(McpTaskError::Conflict(format!(
                "input '{id}' was submitted with a different value"
            ))),
            None if self.answered_requests.contains(id) => Err(McpTaskError::Conflict(format!(
                "cannot verify a legacy answer for input '{id}'"
            ))),
            _ => Ok(()),
        }
    }

    /// Remote id to address in `tasks/get|update|cancel` (falls back to the
    /// local idempotency key for legacy records).
    pub fn remote_id(&self) -> &str {
        self.remote_task_id.as_deref().unwrap_or(&self.task_id)
    }
}

/// Remote task snapshot returned by a client adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpRemoteTask {
    /// Latest minimum delay requested by the remote (milliseconds).
    pub poll_interval_ms: Option<u64>,
    /// Absolute time after which remote retention cannot be assumed.
    pub expires_at_ms: Option<u64>,
    /// Remote task id returned by the server, when it differs from the local
    /// idempotency key.
    pub remote_task_id: Option<String>,
    /// Remote state.
    pub state: McpTaskState,
    /// Open input requests.
    pub input_requests: Vec<McpInputRequest>,
    /// Result when completed.
    pub result: Option<String>,
    /// Failure/unknown detail.
    pub error: Option<String>,
}

/// Remote MCP Tasks adapter.
///
/// `create_task` must use `binding.task_id` as the idempotency key.
/// `get_task`, `update_task_input` and `cancel_task` must address
/// `binding.remote_id()` (the server-assigned task id when present).
#[async_trait]
pub trait McpTaskClient: Send + Sync {
    /// Stable configuration digest for managed workers. Implementations
    /// without a durable identity may still use the standalone coordinator.
    fn managed_identity(&self) -> Option<String> {
        None
    }
    /// Validate an answer before acquiring a durable side-effect claim.
    fn validate_input(
        &self,
        _binding: &McpTaskBinding,
        _id: &str,
        _value: &Value,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Whether a pending answer key proves an earlier update was not processed.
    fn pending_proves_unsent(&self) -> bool {
        true
    }
    /// Creates a remote task; must use `binding.task_id` as the idempotency key.
    async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String>;
    /// Polls the remote task.
    async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String>;
    /// Sends one input response through `tasks/update`.
    async fn update_task_input(
        &self,
        binding: &McpTaskBinding,
        request_id: &str,
        value: &Value,
    ) -> Result<McpRemoteTask, String>;
    /// Requests cancellation.
    async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String>;
}

/// Store errors.
#[derive(Debug, thiserror::Error)]
pub enum McpTaskError {
    /// Store failure.
    #[error("mcp task store: {0}")]
    Store(String),
    /// Task not found for this tenant.
    #[error("mcp task not found: {0}")]
    NotFound(String),
    /// Ownership/tenant violation.
    #[error("mcp task forbidden: {0}")]
    Forbidden(String),
    /// Unknown input request id.
    #[error("mcp input request not found: {0}")]
    UnknownRequest(String),
    /// Revision conflict.
    #[error("mcp task conflict: {0}")]
    Conflict(String),
    /// Another coordinator currently owns the input/cancel operation.
    #[error("mcp task operation in progress: {0}")]
    InProgress(String),
    /// The input request is no longer pending on the remote task.
    #[error("mcp input request is no longer pending: {0}")]
    RequestNotPending(String),
    /// The caller lost its persisted claim to another coordinator (or it
    /// expired and was taken over).
    #[error("mcp task claim is stale: {0}")]
    StaleClaim(String),
    /// Remote client failure.
    #[error("mcp task client: {0}")]
    Client(String),
}

/// Persistence contract for task bindings.
#[async_trait]
pub trait McpTaskStore: Send + Sync {
    /// Stable configuration digest for managed workers. Implementations
    /// without a durable identity may still use the standalone coordinator.
    fn managed_identity(&self) -> Option<String> {
        None
    }
    /// Loads a binding.
    async fn load(&self, task_id: &str) -> Result<Option<McpTaskBinding>, McpTaskError>;
    /// Creates a binding.
    async fn create(&self, binding: McpTaskBinding) -> Result<(), McpTaskError>;
    /// Replaces a binding when the revision matches.
    async fn replace(
        &self,
        expected_revision: u64,
        binding: McpTaskBinding,
    ) -> Result<(), McpTaskError>;
}

/// In-memory task store.
#[derive(Default)]
pub struct MemoryMcpTaskStore {
    records: Mutex<HashMap<String, McpTaskBinding>>,
}

impl MemoryMcpTaskStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl McpTaskStore for MemoryMcpTaskStore {
    async fn load(&self, task_id: &str) -> Result<Option<McpTaskBinding>, McpTaskError> {
        Ok(self.records.lock().await.get(task_id).cloned())
    }

    async fn create(&self, binding: McpTaskBinding) -> Result<(), McpTaskError> {
        let mut records = self.records.lock().await;
        if records.contains_key(&binding.task_id) {
            return Err(McpTaskError::Conflict(format!(
                "task '{}' already exists",
                binding.task_id
            )));
        }
        records.insert(binding.task_id.clone(), binding);
        Ok(())
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut binding: McpTaskBinding,
    ) -> Result<(), McpTaskError> {
        let mut records = self.records.lock().await;
        let Some(existing) = records.get_mut(&binding.task_id) else {
            return Err(McpTaskError::NotFound(binding.task_id));
        };
        if existing.revision != expected_revision {
            return Err(McpTaskError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        binding.revision = expected_revision + 1;
        *existing = binding;
        Ok(())
    }
}

/// Single-machine file task store.
#[derive(Debug, Clone)]
pub struct FileMcpTaskStore {
    dir: Arc<PathBuf>,
    lock: Arc<Mutex<()>>,
}

impl FileMcpTaskStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, McpTaskError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| McpTaskError::Store(format!("create {}: {error}", dir.display())))?;
        Ok(Self {
            dir: Arc::new(dir),
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn path(&self, task_id: &str) -> Result<PathBuf, McpTaskError> {
        if task_id.is_empty()
            || !task_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "-_.".contains(character))
        {
            return Err(McpTaskError::Store(format!("invalid task id: {task_id:?}")));
        }
        Ok(self.dir.join(format!("{task_id}.json")))
    }

    fn read_path(path: &Path) -> Result<McpTaskBinding, McpTaskError> {
        let bytes = std::fs::read(path).map_err(|error| McpTaskError::Store(error.to_string()))?;
        serde_json::from_slice(&bytes).map_err(|error| McpTaskError::Store(error.to_string()))
    }

    fn write_path(path: &Path, binding: &McpTaskBinding) -> Result<(), McpTaskError> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let tmp = path.with_file_name(format!(".{name}.{}.{stamp}.tmp", std::process::id()));
        let bytes = serde_json::to_vec_pretty(binding)
            .map_err(|error| McpTaskError::Store(error.to_string()))?;
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)
                .map_err(|error| McpTaskError::Store(error.to_string()))?;
            file.write_all(&bytes)
                .map_err(|error| McpTaskError::Store(error.to_string()))?;
            file.sync_all()
                .map_err(|error| McpTaskError::Store(error.to_string()))?;
        }
        std::fs::rename(&tmp, path).map_err(|error| McpTaskError::Store(error.to_string()))
    }
}

#[async_trait]
impl McpTaskStore for FileMcpTaskStore {
    fn managed_identity(&self) -> Option<String> {
        use sha2::{Digest, Sha256};
        let dir = self.dir.canonicalize().ok()?;
        Some(format!(
            "{:x}",
            Sha256::digest(dir.as_os_str().as_encoded_bytes())
        ))
    }

    async fn load(&self, task_id: &str) -> Result<Option<McpTaskBinding>, McpTaskError> {
        let _guard = self.lock.lock().await;
        let path = self.path(task_id)?;
        if !path.exists() {
            return Ok(None);
        }
        Self::read_path(&path).map(Some)
    }

    async fn create(&self, binding: McpTaskBinding) -> Result<(), McpTaskError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&binding.task_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(McpTaskError::Store)?;
        if path.exists() {
            return Err(McpTaskError::Conflict(format!(
                "task '{}' already exists",
                binding.task_id
            )));
        }
        Self::write_path(&path, &binding)
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut binding: McpTaskBinding,
    ) -> Result<(), McpTaskError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&binding.task_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(McpTaskError::Store)?;
        if !path.exists() {
            return Err(McpTaskError::NotFound(binding.task_id));
        }
        let existing = Self::read_path(&path)?;
        if existing.revision != expected_revision {
            return Err(McpTaskError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        binding.revision = expected_revision + 1;
        Self::write_path(&path, &binding)
    }
}

/// Coordinates remote MCP tasks with durable local bindings.
///
/// Cross-instance safety comes from store CAS claims (`in_flight_inputs` and
/// `cancel_claim`) written before any remote side effect. Per-task locks
/// serialize local callers without stalling unrelated HTTP operations.
pub struct McpTaskCoordinator<S: McpTaskStore, C: McpTaskClient> {
    store: Arc<S>,
    client: Arc<C>,
    operation_locks: Mutex<HashMap<String, std::sync::Weak<Mutex<()>>>>,
    claim_ttl_ms: u64,
    claim_counter: AtomicU64,
}

const DEFAULT_CLAIM_TTL_MS: u64 = 30_000;
const MAX_CAS_ATTEMPTS: usize = 4;

#[derive(Debug, Clone)]
enum ClaimSlot {
    Input(String),
    Cancel,
    Create,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputClaimOutcome {
    Claimed,
    AlreadyAnswered,
    Terminal,
    NotPending,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelClaimOutcome {
    Claimed,
    Terminal,
}

fn is_claim_active(claim: &McpInFlightClaim, now: u64, ttl_ms: u64) -> bool {
    !claim.failed && now.saturating_sub(claim.claimed_at_ms) < ttl_ms
}

impl<S: McpTaskStore + 'static, C: McpTaskClient> McpTaskCoordinator<S, C> {
    #[cfg(feature = "managed")]
    pub(crate) fn managed_identity(&self) -> Option<(String, String)> {
        Some((
            self.store.managed_identity()?,
            self.client.managed_identity()?,
        ))
    }

    /// Creates a coordinator.
    pub fn new(store: Arc<S>, client: Arc<C>) -> Self {
        Self {
            store,
            client,
            operation_locks: Mutex::new(HashMap::new()),
            claim_ttl_ms: DEFAULT_CLAIM_TTL_MS,
            claim_counter: AtomicU64::new(0),
        }
    }

    async fn lock_task(&self, task_id: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let lock = {
            let mut locks = self.operation_locks.lock().await;
            // Prune only when the table would grow. A scan per request
            // would make a burst of independent starts quadratic.
            if locks.len() == locks.capacity() {
                locks.retain(|_, lock| lock.strong_count() != 0);
            }
            let slot = locks.entry(task_id.to_owned()).or_default();
            slot.upgrade().unwrap_or_else(|| {
                let lock = Arc::new(Mutex::new(()));
                *slot = Arc::downgrade(&lock);
                lock
            })
        };
        lock.lock_owned().await
    }

    /// Overrides how long an unfinished claim blocks other coordinators before
    /// it is considered stale and eligible for remote reconciliation.
    pub fn with_claim_ttl(mut self, ttl: std::time::Duration) -> Self {
        self.claim_ttl_ms = ttl.as_millis() as u64;
        self
    }

    fn next_claim_id(&self) -> String {
        let sequence = self.claim_counter.fetch_add(1, Ordering::SeqCst);
        format!("{}:{}:{sequence}", std::process::id(), now_ms())
    }

    fn spawn_claim_heartbeat(
        &self,
        task_id: &str,
        slot: ClaimSlot,
        claim_id: &str,
    ) -> (
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    )
    where
        S: 'static,
    {
        let store = Arc::clone(&self.store);
        let task_id = task_id.to_string();
        let claim_id = claim_id.to_string();
        let interval_ms = (self.claim_ttl_ms / 3).max(50);
        let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(interval_ms));
            ticker.tick().await; // consume the immediate first tick
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    _ = ticker.tick() => {
                        let mut attempts = 0usize;
                        loop {
                            let Ok(Some(mut binding)) = store.load(&task_id).await else { break };
                            if binding.state.is_terminal() {
                                break;
                            }
                            let now = now_ms();
                            let matched = match &slot {
                                ClaimSlot::Input(id) => binding
                                    .in_flight_inputs
                                    .get_mut(id)
                                    .filter(|claim| claim.claim_id == claim_id)
                                    .map(|claim| claim.claimed_at_ms = now)
                                    .is_some(),
                                ClaimSlot::Cancel => binding
                                    .cancel_claim
                                    .as_mut()
                                    .filter(|claim| claim.claim_id == claim_id)
                                    .map(|claim| claim.claimed_at_ms = now)
                                    .is_some(),
                                ClaimSlot::Create => binding
                                    .create_claim
                                    .as_mut()
                                    .filter(|claim| claim.claim_id == claim_id)
                                    .map(|claim| claim.claimed_at_ms = now)
                                    .is_some(),
                            };
                            if !matched {
                                break;
                            }
                            binding.updated_at_ms = now;
                            let expected = binding.revision;
                            match store.replace(expected, binding).await {
                                Ok(()) => break,
                                Err(McpTaskError::Conflict(_)) if attempts < MAX_CAS_ATTEMPTS => {
                                    attempts += 1;
                                }
                                _ => break,
                            }
                        }
                    }
                }
            }
        });
        (stop_tx, handle)
    }

    /// Explicit host retry for an unresolved creation (`Unknown` without a
    /// persisted remote id). It first queries the remote contract and only
    /// then performs an idempotent create retry using the stable local task id.
    pub async fn retry_create(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
        run_id: &str,
        step: usize,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.lock_task(task_id).await;
        let binding = self.owned(task_id, tenant, service).await?;
        let binding = self.check_existing_owner(binding, task_id, tenant, service, run_id, step)?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        match self.client.get_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(query_error) => {
                if binding.remote_task_id.is_some() {
                    return Err(McpTaskError::Client(query_error));
                }
                self.create_after_failed_query(binding, query_error).await
            }
        }
    }

    async fn create_after_failed_query(
        &self,
        binding: McpTaskBinding,
        query_error: String,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let task_id = binding.task_id.clone();
        let (claimed, claim) = match self.claim_create(&task_id, binding.revision).await {
            Ok(pair) => pair,
            Err(McpTaskError::InProgress(_)) => {
                return self.wait_for_create_resolution(&task_id).await
            }
            Err(error) => return Err(error),
        };
        let (stop_tx, heartbeat) =
            self.spawn_claim_heartbeat(&task_id, ClaimSlot::Create, &claim.claim_id);
        let create_result = self.client.create_task(&claimed).await;
        let _ = stop_tx.send(());
        let _ = heartbeat.await;
        match create_result {
            Ok(remote) => {
                self.apply_remote_fenced(claimed, remote, None, None, Some(&claim.claim_id))
                    .await
            }
            Err(create_error) => {
                let message = format!(
                    "create outcome unresolved: query failed ({query_error}); create retry failed ({create_error})"
                );
                let claim_id = claim.claim_id.clone();
                let (saved, applied) = self
                    .mutate_binding_try(&task_id, |current| {
                        if current
                            .create_claim
                            .as_ref()
                            .is_some_and(|claim| claim.claim_id == claim_id)
                        {
                            if !current.state.is_terminal() {
                                current.state = McpTaskState::Unknown;
                                current.error = Some(message.clone());
                            }
                            current.create_claim = None;
                            Ok(true)
                        } else {
                            Ok(false)
                        }
                    })
                    .await?;
                if applied {
                    Ok(saved)
                } else {
                    Err(McpTaskError::StaleClaim(
                        "creation claim was taken over by another coordinator".to_string(),
                    ))
                }
            }
        }
    }

    /// Binds and creates a remote task, or resumes the existing binding.
    ///
    /// A binding that already exists for the same tenant/service/run is never
    /// created again for an active task. An ambiguous create is reconciled by
    /// query only. The host can explicitly retry after verifying the outcome.
    pub async fn start(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
        run_id: &str,
        step: usize,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.lock_task(task_id).await;
        if let Some(existing) = self.store.load(task_id).await? {
            let existing =
                self.check_existing_owner(existing, task_id, tenant, service, run_id, step)?;
            return self.resume_existing(existing).await;
        }
        let now = now_ms();
        let claim = McpInFlightClaim {
            claim_id: self.next_claim_id(),
            claimed_at_ms: now,
            failed: false,
        };
        let binding = McpTaskBinding {
            poll_interval_ms: None,
            expires_at_ms: None,
            task_id: task_id.to_string(),
            remote_task_id: None,
            tenant: tenant.to_string(),
            service: service.to_string(),
            run_id: run_id.to_string(),
            step,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Queued,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
            input_digests: HashMap::new(),
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
            create_claim: Some(claim.clone()),
            result: None,
            error: None,
            revision: 0,
            created_at_ms: now,
            updated_at_ms: now,
        };
        match self.store.create(binding.clone()).await {
            Ok(()) => {}
            Err(McpTaskError::Conflict(_)) => {
                // Another process/coordinator created the binding between our
                // load and create. Reuse it only for the same ownership tuple.
                let existing = self.store.load(task_id).await?.ok_or_else(|| {
                    McpTaskError::Conflict(format!(
                        "task '{task_id}' creation conflicted and the binding disappeared"
                    ))
                })?;
                let existing =
                    self.check_existing_owner(existing, task_id, tenant, service, run_id, step)?;
                return self.resume_existing(existing).await;
            }
            Err(error) => return Err(error),
        }
        self.create_with_claim(binding, claim).await
    }

    /// Waits briefly for another coordinator's active creation claim to settle,
    /// returning the latest binding once the claim clears or state changes.
    async fn wait_for_create_resolution(
        &self,
        task_id: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let deadline = now_ms().saturating_add(self.claim_ttl_ms.max(50));
        loop {
            let latest = self
                .store
                .load(task_id)
                .await?
                .ok_or_else(|| McpTaskError::NotFound(task_id.to_string()))?;
            let active = latest
                .create_claim
                .as_ref()
                .is_some_and(|claim| is_claim_active(claim, now_ms(), self.claim_ttl_ms));
            if !active || latest.state != McpTaskState::Queued {
                return Ok(latest);
            }
            if now_ms() >= deadline {
                return Err(McpTaskError::InProgress(format!(
                    "task '{task_id}' creation is already in progress"
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    async fn claim_create(
        &self,
        task_id: &str,
        expected_revision: u64,
    ) -> Result<(McpTaskBinding, McpInFlightClaim), McpTaskError> {
        let claim = McpInFlightClaim {
            claim_id: self.next_claim_id(),
            claimed_at_ms: now_ms(),
            failed: false,
        };
        let claim_for_cas = claim.clone();
        let ttl = self.claim_ttl_ms;
        let (binding, ()) = self
            .mutate_binding_try(task_id, |current| {
                // A different coordinator may have finished creation while
                // the caller was querying the remote or waiting for the CAS.
                if current.revision != expected_revision
                    || current.remote_task_id.is_some()
                    || !matches!(current.state, McpTaskState::Queued | McpTaskState::Unknown)
                {
                    return Err(McpTaskError::InProgress(format!(
                        "task '{task_id}' changed before creation"
                    )));
                }
                if let Some(existing) = &current.create_claim {
                    if is_claim_active(existing, now_ms(), ttl) {
                        return Err(McpTaskError::InProgress(format!(
                            "task '{task_id}' creation is already in progress"
                        )));
                    }
                }
                current.create_claim = Some(claim_for_cas.clone());
                Ok(())
            })
            .await?;
        Ok((binding, claim))
    }

    async fn create_with_claim(
        &self,
        claimed: McpTaskBinding,
        claim: McpInFlightClaim,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let task_id = claimed.task_id.clone();
        let (stop_tx, heartbeat) =
            self.spawn_claim_heartbeat(&task_id, ClaimSlot::Create, &claim.claim_id);
        let create_result = self.client.create_task(&claimed).await;
        let _ = stop_tx.send(());
        let _ = heartbeat.await;
        match create_result {
            Ok(remote) => {
                self.apply_remote_fenced(claimed, remote, None, None, Some(&claim.claim_id))
                    .await
            }
            Err(message) => {
                let claim_id = claim.claim_id.clone();
                let (saved, applied) = self
                    .mutate_binding_try(&task_id, |current| {
                        if current
                            .create_claim
                            .as_ref()
                            .is_some_and(|claim| claim.claim_id == claim_id)
                        {
                            if !current.state.is_terminal() {
                                current.state = McpTaskState::Unknown;
                                current.error = Some(message.clone());
                            }
                            current.create_claim = None;
                            Ok(true)
                        } else {
                            Ok(false)
                        }
                    })
                    .await?;
                if applied {
                    Ok(saved)
                } else {
                    Err(McpTaskError::StaleClaim(
                        "creation claim was taken over by another coordinator".to_string(),
                    ))
                }
            }
        }
    }

    async fn resume_existing(
        &self,
        binding: McpTaskBinding,
    ) -> Result<McpTaskBinding, McpTaskError> {
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        let task_id = binding.task_id.clone();
        if binding
            .create_claim
            .as_ref()
            .is_some_and(|claim| is_claim_active(claim, now_ms(), self.claim_ttl_ms))
        {
            return self.wait_for_create_resolution(&task_id).await;
        }
        if binding.remote_task_id.is_some()
            || !matches!(binding.state, McpTaskState::Queued | McpTaskState::Unknown)
        {
            return Ok(binding);
        }
        match self.client.get_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(query_error) => {
                // Even a queued task may already have been accepted remotely.
                let message = format!(
                    "create outcome unresolved: remote query failed ({query_error}); waiting for verification"
                );
                self.mutate_binding(&task_id, |current| {
                    if current.revision == binding.revision {
                        current.state = McpTaskState::Unknown;
                        current.error = Some(message.clone());
                    }
                })
                .await
            }
        }
    }

    fn check_existing_owner(
        &self,
        existing: McpTaskBinding,
        task_id: &str,
        tenant: &str,
        service: &str,
        run_id: &str,
        step: usize,
    ) -> Result<McpTaskBinding, McpTaskError> {
        if existing.tenant != tenant
            || existing.service != service
            || existing.run_id != run_id
            || existing.step != step
        {
            return Err(McpTaskError::Forbidden(format!(
                "task '{task_id}' belongs to another tenant/service/run/step"
            )));
        }
        Ok(existing)
    }

    /// Polls a task and applies remote state; tenant and service must match.
    pub async fn refresh(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.lock_task(task_id).await;
        let binding = self.owned(task_id, tenant, service).await?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        match self.client.get_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(message) => {
                // A failed, superseded read is not evidence against the
                // winner. In particular it must not move updated_at_ms.
                let mut failed = binding;
                failed.error = Some(message.clone());
                failed.updated_at_ms = now_ms();
                match self.store.replace(failed.revision, failed).await {
                    Ok(()) => Err(McpTaskError::Client(message)),
                    Err(McpTaskError::Conflict(_)) => self.owned(task_id, tenant, service).await,
                    Err(error) => Err(error),
                }
            }
        }
    }

    /// Validate the supplied answer without allocating a side-effect claim.
    /// The submission path rechecks against the current stored request.
    pub fn validate_answer(
        &self,
        binding: &McpTaskBinding,
        id: &str,
        value: &Value,
    ) -> Result<(), McpTaskError> {
        self.client
            .validate_input(binding, id, value)
            .map_err(McpTaskError::Client)
    }

    /// Retries with the same answer reuse the binding. A changed answer or an
    /// unverifiable legacy answer returns a conflict without another update.
    ///
    /// Before any remote call this method claims the request id in the shared
    /// store with CAS. Only the winning coordinator may call `tasks/update`;
    /// a concurrent coordinator receives [`McpTaskError::InProgress`]. Every
    /// completion/failure write verifies the persisted `claim_id`, so a stale
    /// claimant that lost its TTL can never overwrite the new holder.
    pub async fn submit_input(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
        request_id: &str,
        value: &Value,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.lock_task(task_id).await;
        let mut binding = self.owned(task_id, tenant, service).await?;
        let digest = lc_agents::governance::arguments_digest(value);
        let now = now_ms();
        let ttl = self.claim_ttl_ms;
        if binding
            .in_flight_inputs
            .get(request_id)
            .is_some_and(|claim| is_claim_active(claim, now, ttl))
        {
            return Err(McpTaskError::InProgress(format!(
                "input request '{request_id}' is already being submitted"
            )));
        }
        binding.check_input_digest(request_id, &digest)?;
        if binding.state.is_terminal() || binding.answered_requests.contains(request_id) {
            return Ok(binding);
        }

        // A claim for this exact request id means a previous attempt was made
        // (or is currently active). Do not let an unrelated historical error
        // (for example a failed cancel or refresh) mark an unsent input as
        // answered.
        if let Some(claim) = binding.in_flight_inputs.get(request_id).cloned() {
            let old_claim_id = claim.claim_id.clone();
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    if refreshed.state.is_terminal() {
                        let (_, matched) = self
                            .mutate_binding_try(task_id, |current| {
                                let matched = current
                                    .in_flight_inputs
                                    .get(request_id)
                                    .is_some_and(|claim| claim.claim_id == old_claim_id);
                                if matched {
                                    current.in_flight_inputs.remove(request_id);
                                }
                                Ok(matched)
                            })
                            .await?;
                        if !matched {
                            return Err(McpTaskError::StaleClaim(format!(
                                "input claim for '{request_id}' was taken over"
                            )));
                        }
                        return Err(McpTaskError::RequestNotPending(format!(
                            "task reached {:?}; input '{request_id}' acceptance cannot be confirmed",
                            refreshed.state
                        )));
                    }
                    let still_pending = refreshed.state == McpTaskState::InputRequired
                        && refreshed
                            .input_requests
                            .iter()
                            .any(|request| request.request_id == request_id);
                    if !still_pending {
                        let was_failed = claim.failed;
                        let (saved, matched) = self
                            .mutate_binding_try(task_id, |current| {
                                let matched = current
                                    .in_flight_inputs
                                    .get(request_id)
                                    .is_some_and(|claim| claim.claim_id == old_claim_id);
                                if matched {
                                    if was_failed {
                                        // The previous attempt may have reached
                                        // the remote: treat the past request as
                                        // accepted, but never for an unsent one.
                                        current.answered_requests.insert(request_id.to_string());
                                        current.error = None;
                                    }
                                    current.in_flight_inputs.remove(request_id);
                                }
                                Ok(matched)
                            })
                            .await?;
                        if !matched {
                            return Err(McpTaskError::StaleClaim(format!(
                                "input claim for '{request_id}' was taken over"
                            )));
                        }
                        if was_failed {
                            return Ok(saved);
                        }
                        return Err(McpTaskError::RequestNotPending(request_id.to_string()));
                    }
                    if !self.client.pending_proves_unsent() {
                        return Err(McpTaskError::InProgress(
                            "previous update remains unconfirmed".into(),
                        ));
                    }
                    binding = refreshed;
                }
                Err(message) => {
                    let (_, matched) = self
                        .mutate_binding_try(task_id, |current| {
                            let matched = current
                                .in_flight_inputs
                                .get(request_id)
                                .is_some_and(|claim| claim.claim_id == old_claim_id);
                            if matched {
                                current.error = Some(message.clone());
                                if let Some(claim) = current.in_flight_inputs.get_mut(request_id) {
                                    claim.failed = true;
                                }
                            }
                            Ok(matched)
                        })
                        .await?;
                    if !matched {
                        return Err(McpTaskError::StaleClaim(format!(
                            "input claim for '{request_id}' was taken over"
                        )));
                    }
                    return Err(McpTaskError::Client(message));
                }
            }
        } else if binding.error.is_some() {
            // An error from another operation (refresh/cancel/start): verify
            // whether the request is still pending, but never claim it was
            // answered because it was never sent.
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    let still_pending = refreshed.state == McpTaskState::InputRequired
                        && refreshed
                            .input_requests
                            .iter()
                            .any(|request| request.request_id == request_id);
                    if !still_pending {
                        return Err(McpTaskError::RequestNotPending(request_id.to_string()));
                    }
                    binding = refreshed;
                }
                Err(message) => {
                    let _ = self
                        .mutate_binding(task_id, |current| {
                            if !current.state.is_terminal() {
                                current.error = Some(message.clone());
                            }
                        })
                        .await?;
                    return Err(McpTaskError::Client(message));
                }
            }
        }

        if !binding
            .input_requests
            .iter()
            .any(|request| request.request_id == request_id)
        {
            return Err(McpTaskError::UnknownRequest(request_id.to_string()));
        }

        // Atomic persistent claim: CAS guarantees only one coordinator wins.
        let claim = McpInFlightClaim {
            claim_id: self.next_claim_id(),
            claimed_at_ms: now_ms(),
            failed: false,
        };
        let claim_for_cas = claim.clone();
        self.validate_answer(&binding, request_id, value)?;
        let request_key = request_id.to_string();
        let (claimed, outcome) = self
            .mutate_binding_try(task_id, |current| {
                current.check_input_digest(&request_key, &digest)?;
                if current.state.is_terminal() {
                    return Ok(InputClaimOutcome::Terminal);
                }
                if current.answered_requests.contains(&request_key) {
                    return Ok(InputClaimOutcome::AlreadyAnswered);
                }
                if let Some(existing) = current.in_flight_inputs.get(&request_key) {
                    if is_claim_active(existing, now_ms(), ttl) {
                        return Err(McpTaskError::InProgress(format!(
                            "input request '{request_key}' is already being submitted"
                        )));
                    }
                }
                if !current
                    .input_requests
                    .iter()
                    .any(|request| request.request_id == request_key)
                {
                    return Ok(InputClaimOutcome::NotPending);
                }
                current
                    .input_digests
                    .insert(request_key.clone(), digest.clone());
                current
                    .in_flight_inputs
                    .insert(request_key.clone(), claim_for_cas.clone());
                current.error = None;
                Ok(InputClaimOutcome::Claimed)
            })
            .await?;
        match outcome {
            InputClaimOutcome::Claimed => {}
            InputClaimOutcome::AlreadyAnswered | InputClaimOutcome::Terminal => return Ok(claimed),
            InputClaimOutcome::NotPending => {
                return Err(McpTaskError::RequestNotPending(request_id.to_string()))
            }
        }

        let (stop_tx, heartbeat) = self.spawn_claim_heartbeat(
            task_id,
            ClaimSlot::Input(request_id.to_string()),
            &claim.claim_id,
        );
        let remote_result = self
            .client
            .update_task_input(&claimed, request_id, value)
            .await;
        let _ = stop_tx.send(());
        let _ = heartbeat.await;
        match remote_result {
            Ok(remote) => {
                self.apply_remote_fenced(
                    claimed,
                    remote,
                    Some((request_id, &claim.claim_id)),
                    None,
                    None,
                )
                .await
            }
            Err(message) => {
                let claim_id = claim.claim_id.clone();
                let (_, matched) = self
                    .mutate_binding_try(task_id, |current| {
                        let matched = current
                            .in_flight_inputs
                            .get(request_id)
                            .is_some_and(|claim| claim.claim_id == claim_id);
                        if matched {
                            current.error = Some(message.clone());
                            if let Some(claim) = current.in_flight_inputs.get_mut(request_id) {
                                claim.failed = true;
                            }
                        }
                        Ok(matched)
                    })
                    .await?;
                if !matched {
                    return Err(McpTaskError::StaleClaim(format!(
                        "input claim for '{request_id}' was taken over"
                    )));
                }
                Err(McpTaskError::Client(message))
            }
        }
    }

    /// Requests remote cancellation.
    ///
    /// Cancellation intent and the claim are persisted atomically before the
    /// remote call. Two coordinators sharing the store cannot both call
    /// `cancel_task`; an ambiguous failure stays `Unknown` and the next caller
    /// reconciles via `tasks/get` before retrying.
    pub async fn cancel(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        self.cancel_inner(task_id, tenant, service, false).await
    }

    /// Managed cancellation must never reissue an ambiguous request, even
    /// for a provider that normally allows retries after its claim expires.
    #[cfg(feature = "managed")]
    pub(crate) async fn cancel_once(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        self.cancel_inner(task_id, tenant, service, true).await
    }

    async fn cancel_inner(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
        once: bool,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.lock_task(task_id).await;
        let binding = self.owned(task_id, tenant, service).await?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        let ttl = self.claim_ttl_ms;
        if let Some(claim) = binding.cancel_claim.clone() {
            if once || !self.client.pending_proves_unsent() {
                if binding
                    .updated_at_ms
                    .saturating_add(binding.poll_interval_ms.unwrap_or(0))
                    > now_ms()
                {
                    return Ok(binding);
                }
                let remote = self
                    .client
                    .get_task(&binding)
                    .await
                    .map_err(McpTaskError::Client)?;
                return self.apply_remote(binding, remote).await;
            }
            if is_claim_active(&claim, now_ms(), ttl) {
                return Err(McpTaskError::InProgress(format!(
                    "cancellation for task '{task_id}' is already in progress"
                )));
            }
            let old_claim_id = claim.claim_id.clone();
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    if refreshed.state.is_terminal() {
                        let _ = self
                            .mutate_binding(task_id, |current| {
                                if current
                                    .cancel_claim
                                    .as_ref()
                                    .is_some_and(|claim| claim.claim_id == old_claim_id)
                                {
                                    current.cancel_claim = None;
                                }
                            })
                            .await?;
                        return Ok(refreshed);
                    }
                }
                Err(message) => {
                    let (_, matched) = self
                        .mutate_binding_try(task_id, |current| {
                            let matched = current
                                .cancel_claim
                                .as_ref()
                                .is_some_and(|claim| claim.claim_id == old_claim_id);
                            if matched {
                                current.error = Some(message.clone());
                                if let Some(claim) = current.cancel_claim.as_mut() {
                                    claim.failed = true;
                                }
                            }
                            Ok(matched)
                        })
                        .await?;
                    if !matched {
                        return Err(McpTaskError::StaleClaim(format!(
                            "cancel claim for task '{task_id}' was taken over"
                        )));
                    }
                    return Err(McpTaskError::Client(message));
                }
            }
        }
        let claim = McpInFlightClaim {
            claim_id: self.next_claim_id(),
            claimed_at_ms: now_ms(),
            failed: false,
        };
        let claim_for_cas = claim.clone();
        let (pending, outcome) = self
            .mutate_binding_try(task_id, |current| {
                if current.state.is_terminal() {
                    return Ok(CancelClaimOutcome::Terminal);
                }
                if let Some(existing) = &current.cancel_claim {
                    if once
                        || !self.client.pending_proves_unsent()
                        || is_claim_active(existing, now_ms(), ttl)
                    {
                        return Err(McpTaskError::InProgress(format!(
                            "cancellation for task '{task_id}' is already in progress"
                        )));
                    }
                }
                current.state = McpTaskState::Unknown;
                current.error =
                    Some("cancellation requested; outcome not yet confirmed".to_string());
                current.cancel_claim = Some(claim_for_cas.clone());
                Ok(CancelClaimOutcome::Claimed)
            })
            .await?;
        if outcome == CancelClaimOutcome::Terminal {
            return Ok(pending);
        }
        let (stop_tx, heartbeat) =
            self.spawn_claim_heartbeat(task_id, ClaimSlot::Cancel, &claim.claim_id);
        let cancel_result = self.client.cancel_task(&pending).await;
        let _ = stop_tx.send(());
        let _ = heartbeat.await;
        match cancel_result {
            Ok(remote) => {
                self.apply_remote_fenced(pending, remote, None, Some((&claim.claim_id, once)), None)
                    .await
            }
            Err(message) => {
                // Cancellation is not confirmed: stay Unknown (never pretend
                // the remote operation was cancelled).
                let claim_id = claim.claim_id.clone();
                let (_, matched) = self
                    .mutate_binding_try(task_id, |current| {
                        let matched = current
                            .cancel_claim
                            .as_ref()
                            .is_some_and(|claim| claim.claim_id == claim_id);
                        if matched {
                            if !current.state.is_terminal() {
                                current.error = Some(message.clone());
                            }
                            if let Some(claim) = current.cancel_claim.as_mut() {
                                claim.failed = true;
                            }
                        }
                        Ok(matched)
                    })
                    .await?;
                if !matched {
                    return Err(McpTaskError::StaleClaim(format!(
                        "cancel claim for task '{task_id}' was taken over"
                    )));
                }
                Err(McpTaskError::Client(message))
            }
        }
    }

    /// Loads the latest binding, applies `mutate`, and replaces it with CAS
    /// retry. Re-applying `mutate` to the latest revision preserves fields
    /// written by concurrent coordinators.
    async fn mutate_binding<F>(
        &self,
        task_id: &str,
        mut mutate: F,
    ) -> Result<McpTaskBinding, McpTaskError>
    where
        F: FnMut(&mut McpTaskBinding) + Send,
    {
        let (saved, ()) = self
            .mutate_binding_try(task_id, |binding| {
                mutate(binding);
                Ok(())
            })
            .await?;
        Ok(saved)
    }

    /// Like [`Self::mutate_binding`], but the mutation may fail (for example a
    /// claim refused because another coordinator owns it). A retry on CAS
    /// conflict reloads the latest record and re-runs the closure, so claim
    /// checks observe the winning writer's claim.
    async fn mutate_binding_try<F, T>(
        &self,
        task_id: &str,
        mut mutate: F,
    ) -> Result<(McpTaskBinding, T), McpTaskError>
    where
        F: FnMut(&mut McpTaskBinding) -> Result<T, McpTaskError> + Send,
    {
        let mut attempts = 0usize;
        loop {
            let mut binding = self
                .store
                .load(task_id)
                .await?
                .ok_or_else(|| McpTaskError::NotFound(task_id.to_string()))?;
            let outcome = mutate(&mut binding)?;
            binding.updated_at_ms = now_ms();
            let expected = binding.revision;
            let candidate = binding.clone();
            match self.store.replace(expected, candidate.clone()).await {
                Ok(()) => {
                    let mut saved = candidate;
                    saved.revision = expected + 1;
                    return Ok((saved, outcome));
                }
                Err(McpTaskError::Conflict(_)) if attempts < MAX_CAS_ATTEMPTS => {
                    attempts += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Loads a binding after checking its tenant and service.
    pub async fn get(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
    ) -> Result<Option<McpTaskBinding>, McpTaskError> {
        let record = self.store.load(task_id).await?;
        match record {
            Some(binding) if binding.tenant != tenant || binding.service != service => {
                Err(McpTaskError::Forbidden(format!(
                    "task '{task_id}' belongs to another tenant/service"
                )))
            }
            other => Ok(other),
        }
    }

    async fn owned(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let binding = self
            .store
            .load(task_id)
            .await?
            .ok_or_else(|| McpTaskError::NotFound(task_id.to_string()))?;
        if binding.tenant != tenant || binding.service != service {
            return Err(McpTaskError::Forbidden(format!(
                "task '{task_id}' belongs to another tenant/service"
            )));
        }
        Ok(binding)
    }

    async fn apply_remote(
        &self,
        binding: McpTaskBinding,
        remote: McpRemoteTask,
    ) -> Result<McpTaskBinding, McpTaskError> {
        self.apply_remote_fenced(binding, remote, None, None, None)
            .await
    }

    /// Applies a remote snapshot with optional persisted-claim fences.
    ///
    /// `input_fence` = `(request_id, claim_id)`: on success marks the request
    /// answered and clears its in-flight claim only when the stored claim still
    /// matches. `cancel_fence` / `create_fence` clear the matching claim on
    /// success. If another coordinator took over (claim id changed or claim
    /// removed) the stale claimant receives [`McpTaskError::StaleClaim`] and
    /// must not overwrite the new state.
    async fn mark_fence_failed(
        &self,
        task_id: &str,
        input_fence: Option<(&str, &str)>,
        cancel_fence: Option<&str>,
        create_fence: Option<&str>,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let (saved, ()) = self
            .mutate_binding_try(task_id, |current| {
                if let Some((request_id, claim_id)) = input_fence {
                    if let Some(claim) = current.in_flight_inputs.get_mut(request_id) {
                        if claim.claim_id == claim_id {
                            claim.failed = true;
                        }
                    }
                }
                if let Some(claim_id) = cancel_fence {
                    if let Some(claim) = current.cancel_claim.as_mut() {
                        if claim.claim_id == claim_id {
                            claim.failed = true;
                        }
                    }
                }
                if let Some(claim_id) = create_fence {
                    if let Some(claim) = current.create_claim.as_mut() {
                        if claim.claim_id == claim_id {
                            claim.failed = true;
                        }
                    }
                }
                Ok(())
            })
            .await?;
        Ok(saved)
    }

    async fn apply_remote_fenced(
        &self,
        mut binding: McpTaskBinding,
        mut remote: McpRemoteTask,
        input_fence: Option<(&str, &str)>,
        cancel_fence: Option<(&str, bool)>,
        create_fence: Option<&str>,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let preserve_cancel = cancel_fence.is_some_and(|(_, once)| once);
        let cancel_fence = cancel_fence.map(|(id, _)| id);
        let mut attempts = 0usize;
        let mut carried_answered: HashSet<String> = HashSet::new();
        let fenced = input_fence.is_some() || cancel_fence.is_some() || create_fence.is_some();
        loop {
            // Check every CAS attempt, including responses from custom clients.
            if create_fence.is_none()
                && remote
                    .remote_task_id
                    .as_deref()
                    .is_some_and(|id| id != binding.remote_id())
            {
                return Err(McpTaskError::Client("remote task identity changed".into()));
            }
            // If the durable record is already terminal (for example another
            // coordinator refreshed to Completed while our CAS raced), never
            // downgrade it by replaying a stale remote snapshot. Only clear
            // any claim that still belongs to this caller, then return latest.
            if binding.state.is_terminal() {
                let mut candidate = binding.clone();
                let mut changed = false;
                if let Some((request_id, claim_id)) = input_fence {
                    if candidate
                        .in_flight_inputs
                        .get(request_id)
                        .is_some_and(|claim| claim.claim_id == claim_id)
                    {
                        candidate.in_flight_inputs.remove(request_id);
                        changed = true;
                    }
                }
                if let Some(claim_id) = cancel_fence {
                    if candidate
                        .cancel_claim
                        .as_ref()
                        .is_some_and(|claim| claim.claim_id == claim_id)
                    {
                        candidate.cancel_claim = None;
                        changed = true;
                    }
                }
                if let Some(claim_id) = create_fence {
                    if candidate
                        .create_claim
                        .as_ref()
                        .is_some_and(|claim| claim.claim_id == claim_id)
                    {
                        candidate.create_claim = None;
                        changed = true;
                    }
                }
                // Preserve answered markers accumulated by an earlier CAS
                // conflict even when the durable record turned terminal in the
                // meantime, and drop any matching in-flight claims.
                for request_id in &carried_answered {
                    if candidate.answered_requests.insert(request_id.clone()) {
                        changed = true;
                    }
                }
                let answered: Vec<String> = candidate.answered_requests.iter().cloned().collect();
                for request_id in answered {
                    if candidate.in_flight_inputs.remove(&request_id).is_some() {
                        changed = true;
                    }
                }
                if !changed {
                    return Ok(binding);
                }
                candidate.updated_at_ms = now_ms();
                let expected = candidate.revision;
                match self.store.replace(expected, candidate.clone()).await {
                    Ok(()) => {
                        let mut saved = candidate;
                        saved.revision = expected + 1;
                        return Ok(saved);
                    }
                    Err(McpTaskError::Conflict(_)) if attempts < MAX_CAS_ATTEMPTS => {
                        binding = self
                            .store
                            .load(&binding.task_id)
                            .await?
                            .ok_or_else(|| McpTaskError::NotFound(binding.task_id.clone()))?;
                        attempts += 1;
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            }

            // Non-terminal: verify fences against the record we are about to
            // CAS from.
            if let Some((request_id, claim_id)) = input_fence {
                if binding
                    .in_flight_inputs
                    .get(request_id)
                    .is_none_or(|claim| claim.claim_id != claim_id)
                {
                    return Err(McpTaskError::StaleClaim(format!(
                        "input claim for '{request_id}' was taken over"
                    )));
                }
            }
            if let Some(claim_id) = cancel_fence {
                if binding
                    .cancel_claim
                    .as_ref()
                    .is_none_or(|claim| claim.claim_id != claim_id)
                {
                    return Err(McpTaskError::StaleClaim(
                        "cancel claim was taken over".to_string(),
                    ));
                }
            }
            if let Some(claim_id) = create_fence {
                if binding
                    .create_claim
                    .as_ref()
                    .is_none_or(|claim| claim.claim_id != claim_id)
                {
                    return Err(McpTaskError::StaleClaim(
                        "creation claim was taken over".to_string(),
                    ));
                }
            }

            let before_apply = binding.clone();
            binding.poll_interval_ms = remote.poll_interval_ms.or(binding.poll_interval_ms);
            binding.expires_at_ms = remote.expires_at_ms.or(binding.expires_at_ms);
            binding.state = remote.state;
            binding.input_requests = remote.input_requests.clone();
            binding.result = remote.result.clone();
            binding.error = remote.error.clone();
            if let Some(remote_id) = remote.remote_task_id.clone() {
                binding.remote_task_id = Some(remote_id);
            }
            if let Some((request_id, _)) = input_fence {
                binding.answered_requests.insert(request_id.to_string());
                binding.in_flight_inputs.remove(request_id);
            }
            // An acknowledgment confirms receipt, not cancellation. Keep the
            // durable intent until terminal evidence for managed cancellation
            // and eventually consistent peers. Preserve legacy direct retries.
            if cancel_fence.is_some() && !preserve_cancel && self.client.pending_proves_unsent() {
                binding.cancel_claim = None;
            }
            if create_fence.is_some() {
                binding.create_claim = None;
            }
            if remote.state.is_terminal() {
                binding.cancel_claim = None;
            }
            binding
                .answered_requests
                .extend(carried_answered.iter().cloned());
            let answered: Vec<String> = binding.answered_requests.iter().cloned().collect();
            for request_id in answered {
                binding.in_flight_inputs.remove(&request_id);
            }
            binding.updated_at_ms = now_ms();
            let expected = binding.revision;
            let candidate = binding.clone();
            match self.store.replace(expected, candidate.clone()).await {
                Ok(()) => {
                    let mut saved = candidate;
                    saved.revision = expected + 1;
                    return Ok(saved);
                }
                Err(McpTaskError::Conflict(_)) if attempts < MAX_CAS_ATTEMPTS => {
                    let latest = self
                        .store
                        .load(&candidate.task_id)
                        .await?
                        .ok_or_else(|| McpTaskError::NotFound(candidate.task_id.clone()))?;
                    carried_answered.extend(candidate.answered_requests.iter().cloned());
                    if latest.state.is_terminal() {
                        // Let the terminal branch clear our claim (if it is
                        // still ours) without applying the stale snapshot.
                        binding = latest;
                        attempts += 1;
                        continue;
                    }
                    // A stale read must not undo a newer poll floor, TTL or
                    // Retry-After. Returning the durable winner avoids issuing
                    // an immediate extra tasks/get during the new interval.
                    let schedule_changed = latest.poll_interval_ms != before_apply.poll_interval_ms
                        || latest.expires_at_ms != before_apply.expires_at_ms;
                    let payload_changed = latest.state != before_apply.state
                        || latest.input_requests != before_apply.input_requests
                        || latest.result != before_apply.result
                        || latest.error != before_apply.error
                        || latest.remote_task_id != before_apply.remote_task_id;
                    // Equal visible fields do not prove that no newer
                    // observation was recorded. A read owns no action claim.
                    if !fenced && latest.revision != before_apply.revision {
                        return Ok(latest);
                    }
                    if schedule_changed {
                        // A fenced acknowledgement still has to settle its
                        // claim. Never restore the schedule it started with.
                        remote.poll_interval_ms = latest.poll_interval_ms;
                        remote.expires_at_ms = latest.expires_at_ms;
                    }
                    if payload_changed
                        && create_fence.is_none()
                        && (schedule_changed
                            || latest
                                .error
                                .as_deref()
                                .is_some_and(|error| error.starts_with(THROTTLED))
                            || latest.poll_interval_ms.is_some_and(|ms| {
                                latest.updated_at_ms.saturating_add(ms) > now_ms()
                            })
                            || latest.expires_at_ms.is_some_and(|ms| ms <= now_ms()))
                    {
                        // Retain the winning snapshot and settle the matching
                        // intent on the next CAS. The worker reconciles later.
                        remote = McpRemoteTask {
                            remote_task_id: latest.remote_task_id.clone(),
                            poll_interval_ms: latest.poll_interval_ms,
                            expires_at_ms: latest.expires_at_ms,
                            state: latest.state,
                            input_requests: latest.input_requests.clone(),
                            result: latest.result.clone(),
                            error: latest.error.clone(),
                        };
                    } else if payload_changed {
                        match self.client.get_task(&latest).await {
                            Ok(fresh) => remote = fresh,
                            Err(error) => {
                                // Outcome is uncertain; mark our claim failed so
                                // a retry/reconciliation is not blocked until TTL.
                                let _ = self
                                    .mark_fence_failed(
                                        &binding.task_id,
                                        input_fence,
                                        cancel_fence,
                                        create_fence,
                                    )
                                    .await;
                                return Err(McpTaskError::Client(format!(
                                    "CAS conflict while saving task; re-query failed: {error}"
                                )));
                            }
                        }
                    }
                    binding = latest;
                    attempts += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

/// Maximum accepted HTTP response body size for task RPC calls.
const MAX_MCP_TASK_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Production JSON-RPC/HTTP client for the MCP Tasks extension (2026-07-28).
///
/// It targets a stateless HTTP MCP endpoint (`POST` JSON-RPC 2.0) and:
/// - creates tasks through a configured tool (`tools/call`), accepting the
///   2026-07-28 task shape or a synchronous tool result. Legacy task
///   envelopes require explicit opt-in;
/// - polls `tasks/get`, submits `tasks/update` with `inputResponses`, and calls
///   `tasks/cancel`, always addressing the persisted `remote_task_id` when
///   present (falling back to the local idempotency key for legacy records);
/// - maps unknown wire states to [`McpTaskState::Unknown`] instead of guessing.
///
/// Only the 2026-07-28 Tasks path is promised for new interop; the legacy
/// response parser is kept for existing providers.
pub struct HttpMcpTaskClient {
    endpoint: String,
    bearer_token: Option<String>,
    http: reqwest::Client,
    legacy: bool,
    create_tool: Option<String>,
    create_arguments: Value,
    transport_identity: Option<String>,
    request_id: AtomicU64,
}

impl HttpMcpTaskClient {
    /// Creates a client for an MCP HTTP endpoint.
    pub fn new(endpoint: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            // Never follow redirects: a bearer token must not be forwarded to
            // another host.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_default();
        Self {
            endpoint: endpoint.into(),
            bearer_token: None,
            http,
            legacy: false,
            create_tool: None,
            create_arguments: Value::Object(Default::default()),
            transport_identity: Some("default".into()),
            request_id: AtomicU64::new(0),
        }
    }

    /// Select legacy id/array requests explicitly. Never retries a mutation
    /// under another protocol on a decode error.
    pub fn with_legacy_wire(mut self) -> Self {
        self.legacy = true;
        self
    }

    fn address(&self, binding: &McpTaskBinding) -> Value {
        if self.legacy {
            serde_json::json!({"id": binding.remote_id()})
        } else {
            serde_json::json!({"taskId": binding.remote_id()})
        }
    }

    /// Adds a bearer token sent with every request.
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// Configures the `tools/call` tool and arguments used to create a task.
    pub fn with_create_tool(mut self, tool: impl Into<String>, arguments: Value) -> Self {
        self.create_tool = Some(tool.into());
        self.create_arguments = arguments;
        self
    }

    /// Overrides the HTTP client (for example to configure timeouts).
    pub fn with_http_client(mut self, http: reqwest::Client) -> Self {
        self.http = http;
        self.transport_identity = None;
        self
    }

    /// Bind opaque custom transport settings to an authorization profile.
    /// Call after with_http_client. Change the profile whenever routing,
    /// identity or default headers change. Never supply a secret here.
    pub fn with_transport_identity(mut self, profile: impl Into<String>) -> Self {
        let profile = profile.into();
        self.transport_identity = (!profile.trim().is_empty()).then(|| format!("custom:{profile}"));
        self
    }

    fn validate_endpoint(&self) -> Result<(), String> {
        let parsed = reqwest::Url::parse(&self.endpoint)
            .map_err(|error| format!("invalid MCP endpoint URL: {error}"))?;
        let is_loopback = match parsed.host_str() {
            Some(host) => {
                let lower = host.trim_matches(['[', ']']).to_ascii_lowercase();
                matches!(
                    lower.as_str(),
                    "localhost" | "localhost." | "127.0.0.1" | "::1"
                )
            }
            None => false,
        };
        if parsed.scheme() != "https" && !(parsed.scheme() == "http" && is_loopback) {
            return Err(format!(
                "MCP task client endpoint must use HTTPS (or loopback http), got '{}'",
                parsed.scheme()
            ));
        }
        Ok(())
    }

    fn request_meta(&self, binding: Option<&McpTaskBinding>) -> Value {
        let mut meta = serde_json::json!({
            "protocolVersion": "2026-07-28",
            "clientInfo": {
                "name": "langchainrust-mcp-task-client",
                "version": env!("CARGO_PKG_VERSION"),
            },
        });
        if let Some(binding) = binding {
            meta["tenantId"] = Value::String(binding.tenant.clone());
            meta["service"] = Value::String(binding.service.clone());
            meta["taskId"] = Value::String(binding.task_id.clone());
        }
        meta
    }

    async fn rpc(
        &self,
        method: &str,
        params: Value,
        binding: Option<&McpTaskBinding>,
    ) -> Result<Value, String> {
        self.validate_endpoint()?;
        let id = self.request_id.fetch_add(1, Ordering::SeqCst) + 1;
        let mut params = params;
        if !self.legacy {
            params["_meta"]["io.modelcontextprotocol/clientCapabilities"] = serde_json::json!({"extensions":{"io.modelcontextprotocol/tasks":{}},"elicitation":{"form":{}}});
            params["_meta"]["io.modelcontextprotocol/protocolVersion"] = "2026-07-28".into();
            params["_meta"]["io.modelcontextprotocol/clientInfo"] =
                self.request_meta(binding)["clientInfo"].clone();
        }
        let mut body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
            "_meta": self.request_meta(binding),
        });
        if !self.legacy {
            body.as_object_mut().unwrap().remove("_meta");
        }
        let mut request = self
            .http
            .post(&self.endpoint)
            .header("Content-Type", "application/json")
            .header("Mcp-Method", method)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2026-07-28")
            .json(&body);
        if self.legacy {
            request = request.header("Mcp-Name", "mcp");
        } else if method == "tools/call" {
            request = request.header("Mcp-Name", self.create_tool.as_deref().unwrap_or("mcp"));
        } else if let Some(binding) = binding {
            // The Tasks extension requires Mcp-Name to mirror params.taskId
            // for every task-addressed method on the modern HTTP wire.
            request = request.header("Mcp-Name", binding.remote_id());
        }
        if let Some(token) = &self.bearer_token {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .map_err(|error| format!("MCP HTTP request failed: {error}"))?;
        let status = response.status();
        if matches!(status.as_u16(), 429 | 503) {
            if let Some(until) = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| retry_deadline(v, now_ms()))
            {
                return Err(format!("{THROTTLED}{until}"));
            }
        }
        if status.as_u16() == 401 {
            return Err("MCP unauthorized: token rejected by server".to_string());
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut body_bytes = Vec::new();
        let mut sse = content_type.contains("text/event-stream");
        let mut rpc = SseRpc::default();
        let mut start = 0;
        let mut matched = None;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| format!("MCP HTTP read failed: {error}"))?;
            if body_bytes.len().saturating_add(chunk.len()) > MAX_MCP_TASK_RESPONSE_BYTES {
                return Err(format!(
                    "MCP HTTP response exceeds {MAX_MCP_TASK_RESPONSE_BYTES} bytes"
                ));
            }
            body_bytes.extend_from_slice(&chunk);
            if status.is_success() {
                // Keep accepting peers which omit the SSE content type. Do not
                // rescan the whole body on each small network read.
                while body_bytes.get(start).is_some_and(u8::is_ascii_whitespace) {
                    start += 1;
                }
                sse |= body_bytes[start..].starts_with(b"data:");
                if sse {
                    matched = rpc.read(&body_bytes, id, self.legacy)?;
                    if matched.is_some() {
                        break;
                    }
                }
            }
        }
        if !status.is_success() {
            let preview: String = String::from_utf8_lossy(&body_bytes)
                .chars()
                .take(512)
                .collect();
            return Err(format!("MCP HTTP {status}: {preview}"));
        }
        let value = if sse {
            matched.ok_or_else(|| {
                format!("MCP SSE response did not contain a complete JSON-RPC response for id {id}")
            })?
        } else {
            serde_json::from_slice::<Value>(&body_bytes)
                .map_err(|error| format!("MCP response is not JSON: {error}"))?
        };
        if !self.legacy && (value["jsonrpc"] != "2.0" || value["id"].as_u64() != Some(id)) {
            return Err("invalid JSON-RPC version or response id".into());
        }
        if let Some(received_id) = value.get("id") {
            let matches = received_id.as_u64() == Some(id)
                || received_id.as_str() == Some(id.to_string().as_str());
            if !matches {
                return Err(format!(
                    "MCP response id mismatch: sent {id}, got {received_id}"
                ));
            }
        }
        if let Some(error) = value.get("error").filter(|v| !self.legacy || !v.is_null()) {
            let code = error.get("code").and_then(Value::as_i64).unwrap_or(0);
            return Err(format!("MCP error ({code}): {error}"));
        }
        value
            .get("result")
            .cloned()
            .ok_or_else(|| "MCP response has no result".to_string())
    }
}

// The client trait returns String. Keep the local throttle marker distinct
// from untrusted HTTP bodies and remote JSON-RPC error messages.
const THROTTLED: &str = "MCP HTTP throttled until ms: ";
#[cfg(feature = "managed")]
pub(crate) fn throttle_until(message: &str) -> Option<u64> {
    message.strip_prefix(THROTTLED)?.parse().ok()
}
fn retry_deadline(value: &str, now: u64) -> Option<u64> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(
            now.saturating_add(seconds.saturating_mul(1000))
                .min(i64::MAX as u64),
        );
    }
    chrono::DateTime::parse_from_rfc2822(value)
        .ok()?
        .timestamp_millis()
        .try_into()
        .ok()
}

// The caller bounds the complete response, including comments and ignored
// events. Offsets refer to that buffer, so arbitrary UTF-8 and CRLF splits
// between transport chunks need no reparsing.
#[derive(Default)]
struct SseRpc {
    cursor: usize,
    start: usize,
    data: String,
}

impl SseRpc {
    fn read(&mut self, bytes: &[u8], id: u64, legacy: bool) -> Result<Option<Value>, String> {
        while self.cursor < bytes.len() {
            let end = self.cursor;
            self.cursor += 1;
            match bytes[end] {
                b'\n' if end > 0 && bytes[end - 1] == b'\r' => {
                    self.start = self.cursor;
                    continue;
                }
                b'\r' | b'\n' => {}
                _ => continue,
            }
            let line = std::str::from_utf8(&bytes[self.start..end])
                .map_err(|_| "invalid UTF-8 in MCP SSE response")?;
            let line = if self.start == 0 {
                line.trim_start_matches('\u{feff}')
            } else {
                line
            };
            self.start = self.cursor;
            if line.is_empty() {
                if self.data.is_empty() {
                    continue;
                }
                let parsed = serde_json::from_str::<Value>(&self.data);
                self.data.clear();
                if let Ok(value) = parsed {
                    let matches = value["id"].as_u64() == Some(id)
                        || (legacy && value["id"].as_str() == Some(id.to_string().as_str()));
                    if matches && (value.get("result").is_some() || value.get("error").is_some()) {
                        return Ok(Some(value));
                    }
                }
            } else if let Some(data) = line.strip_prefix("data:") {
                self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
                self.data.push('\n');
            }
        }
        Ok(None)
    }
}

fn parse_mcp_task_state(status: &str) -> McpTaskState {
    match status {
        "queued" | "pending" | "submitted" | "TASK_STATE_SUBMITTED" => McpTaskState::Queued,
        "running" | "working" | "in_progress" | "TASK_STATE_WORKING" => McpTaskState::Running,
        "input_required" | "input-required" | "TASK_STATE_INPUT_REQUIRED" => {
            McpTaskState::InputRequired
        }
        "completed" | "TASK_STATE_COMPLETED" => McpTaskState::Completed,
        "failed" | "TASK_STATE_FAILED" => McpTaskState::Failed,
        "cancelled" | "canceled" | "TASK_STATE_CANCELED" | "TASK_STATE_CANCELLED" => {
            McpTaskState::Cancelled
        }
        _ => McpTaskState::Unknown,
    }
}

fn check_echoed_identity(value: &Value, binding: &McpTaskBinding) -> Result<(), String> {
    for field in ["taskId", "id"] {
        if value
            .get(field)
            .is_some_and(|v| v.as_str() != Some(binding.remote_id()))
        {
            return Err("MCP response belongs to another task".into());
        }
    }
    if value
        .get("isError")
        .is_some_and(|flag| flag.as_bool() != Some(false))
    {
        return Err("MCP operation returned an error".into());
    }
    Ok(())
}

fn require_ack(value: &Value, binding: &McpTaskBinding) -> Result<(), String> {
    check_echoed_identity(value, binding)?;
    if value["resultType"] == "complete"
        && value.get("status").is_none()
        && value.get("task").is_none()
    {
        Ok(())
    } else {
        Err("expected an MCP completion acknowledgement".into())
    }
}

fn validate_form_response(binding: &McpTaskBinding, id: &str, value: &Value) -> Result<(), String> {
    let schema = binding
        .input_requests
        .iter()
        .find(|q| q.request_id == id)
        .and_then(|q| q.schema.as_ref())
        .ok_or("unknown form request")?;
    if !value
        .as_object()
        .is_some_and(|m| m.keys().all(|k| matches!(k.as_str(), "action" | "content")))
    {
        return Err("unexpected input response fields".into());
    }
    match value["action"].as_str() {
        Some("decline" | "cancel") if value.get("content").is_none() => return Ok(()),
        Some("accept") => {}
        _ => return Err("explicit elicitation action required".into()),
    }
    let content = value["content"]
        .as_object()
        .ok_or("expected form content")?;
    let fields = schema["properties"]
        .as_object()
        .ok_or("invalid form properties")?;
    if let Some(required) = schema.get("required") {
        for key in required.as_array().ok_or("invalid required fields")? {
            if !content.contains_key(key.as_str().ok_or("invalid field name")?) {
                return Err("required form field missing".into());
            }
        }
    }
    for (key, answer) in content {
        let field = fields.get(key).ok_or("unrequested form field")?;
        let valid = match field["type"].as_str() {
            Some("boolean") => answer.is_boolean(),
            Some("integer") => answer.is_i64() || answer.is_u64(),
            Some("number") => answer.is_number(),
            Some("string") => answer.is_string(),
            _ => false,
        };
        if !valid
            || field
                .get("enum")
                .is_some_and(|v| v.as_array().is_none_or(|list| !list.contains(answer)))
        {
            return Err("unsupported or invalid elicitation field".into());
        }
        if let Some(text) = answer.as_str() {
            let size = text.chars().count() as u64;
            if field["minLength"].as_u64().is_some_and(|v| size < v)
                || field["maxLength"].as_u64().is_some_and(|v| size > v)
            {
                return Err("elicitation field length violation".into());
            }
        }
        if let Some(n) = answer.as_f64() {
            if field["minimum"].as_f64().is_some_and(|v| n < v)
                || field["maximum"].as_f64().is_some_and(|v| n > v)
            {
                return Err("elicitation field range violation".into());
            }
        }
    }
    Ok(())
}

fn parse_input_requests(value: Option<&Value>) -> Result<Vec<McpInputRequest>, String> {
    let Some(value) = value else {
        return Ok(vec![]);
    };
    if let Some(items) = value.as_array() {
        return items
            .iter()
            .map(|item| {
                let request_id = item
                    .get("requestId")
                    .or_else(|| item.get("request_id"))
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .ok_or("invalid legacy request id")?
                    .to_string();
                Ok(McpInputRequest {
                    request_id,
                    prompt: item["prompt"].as_str().unwrap_or_default().into(),
                    schema: item.get("schema").filter(|v| !v.is_null()).cloned(),
                })
            })
            .collect();
    }
    value
        .as_object()
        .ok_or("expected keyed inputRequests")?
        .iter()
        .map(|(id, item)| {
            let params = &item["params"];
            if id.is_empty()
                || item["method"] != "elicitation/create"
                || params.get("mode").is_some_and(|m| m != "form")
            {
                return Err("unsupported task input method or mode".into());
            }
            let schema = &params["requestedSchema"];
            if schema["type"] != "object" || !schema["properties"].is_object() {
                return Err("invalid elicitation form schema".into());
            }
            Ok(McpInputRequest {
                request_id: id.clone(),
                prompt: params["message"]
                    .as_str()
                    .ok_or("missing elicitation message")?
                    .to_string(),
                schema: Some(schema.clone()),
            })
        })
        .collect()
}

fn checked_snapshot(
    result: &Value,
    binding: &McpTaskBinding,
    legacy: bool,
) -> Result<McpRemoteTask, String> {
    if !legacy
        && (result.get("taskId").and_then(Value::as_str) != Some(binding.remote_id())
            || result.get("inputRequests").is_some_and(|v| !v.is_object()))
    {
        return Err("invalid taskId or inputRequests in task snapshot".into());
    }
    check_echoed_identity(result, binding)?;
    let remote = remote_task_from_value(result, legacy)?;
    if remote
        .remote_task_id
        .as_deref()
        .is_some_and(|id| id != binding.remote_id())
    {
        return Err("remote task identity changed".into());
    }
    Ok(remote)
}

fn acknowledged(binding: &McpTaskBinding, request_id: Option<&str>) -> McpRemoteTask {
    let input_requests: Vec<_> = binding
        .input_requests
        .iter()
        .filter(|q| Some(q.request_id.as_str()) != request_id)
        .cloned()
        .collect();
    McpRemoteTask {
        remote_task_id: binding.remote_task_id.clone(),
        poll_interval_ms: binding.poll_interval_ms,
        expires_at_ms: binding.expires_at_ms,
        state: if input_requests.is_empty() {
            McpTaskState::Running
        } else {
            McpTaskState::InputRequired
        },
        input_requests,
        result: None,
        error: None,
    }
}

fn remote_task_from_value(envelope: &Value, legacy: bool) -> Result<McpRemoteTask, String> {
    let value = envelope
        .get("task")
        .filter(|task| task.is_object())
        .unwrap_or(envelope);
    if value.get("taskId").is_some() && value.get("id").is_some() && value["id"] != value["taskId"]
    {
        return Err("conflicting remote task ids".into());
    }
    let remote_task_id = value
        .get("taskId")
        .or_else(|| value.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let status = value.get("status");
    let state_text = status
        .and_then(|status| status.get("state"))
        .and_then(Value::as_str)
        .or_else(|| status.and_then(Value::as_str))
        .or_else(|| value.get("state").and_then(Value::as_str))
        .ok_or_else(|| "MCP task response is missing status".to_string())?;
    let requests = status
        .and_then(|status| {
            status
                .get("inputRequests")
                .or_else(|| status.get("input_requests"))
        })
        .or_else(|| value.get("inputRequests"))
        .or_else(|| value.get("input_requests"));
    // Older servers may emit null for absent optional fields.
    let requests = requests.filter(|v| !legacy || !v.is_null());
    if !legacy && requests.is_some_and(|v| !v.is_object()) {
        return Err("inputRequests must be keyed by request id".into());
    }
    let input_requests = parse_input_requests(requests)?;
    if parse_mcp_task_state(state_text) == McpTaskState::InputRequired && input_requests.is_empty()
    {
        return Err("input_required without a supported input request".into());
    }
    let poll_interval_ms = value
        .get("pollIntervalMs")
        .filter(|v| !legacy || !v.is_null())
        .map(|v| v.as_u64().ok_or("invalid pollIntervalMs"))
        .transpose()?;
    let expires_at_ms = match value.get("ttlMs") {
        None | Some(Value::Null) => None,
        Some(ttl) => {
            let at = chrono::DateTime::parse_from_rfc3339(
                value["createdAt"].as_str().ok_or("missing createdAt")?,
            )
            .map_err(|_| "invalid createdAt")?
            .timestamp_millis();
            Some(
                u64::try_from(at)
                    .map_err(|_| "negative createdAt")?
                    .saturating_add(ttl.as_u64().ok_or("invalid ttlMs")?),
            )
        }
    };
    let raw_result = value
        .get("result")
        .or_else(|| envelope.get("result"))
        .or_else(|| value.get("extensions")?.get("result"))
        .filter(|result| !result.is_null());
    let tool_failed = raw_result
        .and_then(|result| result.get("isError"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let error = status
        .and_then(|status| status.get("reason"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| match value.get("error") {
            Some(Value::String(message)) => Some(message.clone()),
            Some(Value::Null) | None => None,
            Some(error) => Some(error.to_string()),
        })
        .or_else(|| tool_failed.then(|| "MCP tool returned isError=true".to_string()));
    // Keep the persisted string schema and preserve all structured evidence.
    let result = raw_result.map(|result| match result {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    });
    Ok(McpRemoteTask {
        poll_interval_ms,
        expires_at_ms,
        remote_task_id,
        state: parse_mcp_task_state(state_text),
        input_requests,
        result,
        error,
    })
}

#[async_trait]
impl McpTaskClient for HttpMcpTaskClient {
    fn managed_identity(&self) -> Option<String> {
        use sha2::{Digest, Sha256};
        let contract = serde_json::to_vec(&(
            "http-mcp-v1",
            self.transport_identity.as_deref()?,
            &self.endpoint,
            self.legacy,
            &self.create_tool,
            &self.create_arguments,
            &self.bearer_token,
        ))
        .ok()?;
        Some(format!("{:x}", Sha256::digest(contract)))
    }

    fn validate_input(
        &self,
        binding: &McpTaskBinding,
        id: &str,
        value: &Value,
    ) -> Result<(), String> {
        if self.legacy {
            Ok(())
        } else {
            validate_form_response(binding, id, value)
        }
    }
    fn pending_proves_unsent(&self) -> bool {
        false
    }
    async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
        let tool = self.create_tool.as_ref().ok_or_else(|| {
            "HttpMcpTaskClient has no create tool configured; call with_create_tool(...)"
                .to_string()
        })?;
        let result = self
            .rpc(
                "tools/call",
                serde_json::json!({
                    "name": tool,
                    "arguments": self.create_arguments.clone(),
                    "_meta": {
                        "taskId": binding.task_id,
                        "idempotencyKey": binding.task_id,
                    },
                }),
                Some(binding),
            )
            .await?;
        // A failed tool envelope cannot create a live task, even when
        // structuredContent happens to look like a valid task handle.
        if result["isError"] == true {
            return Ok(McpRemoteTask {
                state: McpTaskState::Failed,
                remote_task_id: None,
                poll_interval_ms: None,
                expires_at_ms: None,
                input_requests: vec![],
                result: Some(result.to_string()),
                error: Some("synchronous tool returned isError=true".into()),
            });
        }
        // The 2026-07-28 extension puts the task fields at the top level.
        // Retain the former nested response for deployed preview peers. Two
        // task representations in one result are ambiguous and fail closed.
        if result.get("resultType").and_then(Value::as_str) == Some("task") {
            let task = match result.get("task") {
                Some(nested)
                    if nested.is_object()
                        && result.get("taskId").is_none()
                        && result.get("status").is_none() =>
                {
                    nested
                }
                Some(_) => return Err("ambiguous task result".into()),
                None => &result,
            };
            task.get("taskId")
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| "task result is missing taskId".to_string())?;
            task.get("status")
                .and_then(Value::as_str)
                .ok_or_else(|| "task result is missing string status".to_string())?;
            if !self.legacy && task.get("inputRequests").is_some_and(|v| !v.is_object()) {
                return Err("inputRequests must be keyed by request id".into());
            }
            return remote_task_from_value(&result, self.legacy);
        }
        // A legacy task handle can be wrapped in a normal tool envelope.
        // Only explicit compatibility mode interprets this structured payload.
        if self.legacy && result.get("resultType").is_none() {
            for candidate in [&result, &result["structuredContent"]] {
                if candidate
                    .pointer("/status/state")
                    .is_some_and(Value::is_string)
                    && candidate
                        .get("id")
                        .or_else(|| candidate.get("taskId"))
                        .and_then(Value::as_str)
                        .is_some_and(|id| !id.trim().is_empty())
                {
                    return remote_task_from_value(candidate, true);
                }
            }
        }
        if result.get("content").is_some_and(Value::is_array)
            && result.get("resultType").is_none_or(|t| t == "complete")
        {
            return Ok(McpRemoteTask {
                poll_interval_ms: None,
                expires_at_ms: None,
                remote_task_id: None,
                state: McpTaskState::Completed,
                input_requests: vec![],
                result: Some(result.to_string()),
                error: None,
            });
        }
        if !self.legacy {
            return Err("tools/call returned neither a task nor a synchronous tool result".into());
        }
        // Legacy provider shape: {id, status: {state}}; a plain synchronous
        // tool result without a task status is rejected.
        let structured = if result.get("status").is_some() {
            &result
        } else if let Some(structured) = result.get("structuredContent") {
            structured
        } else {
            return Err(
                "tools/call completed synchronously without a task handle (resultType=task missing)"
                    .to_string(),
            );
        };
        let has_legacy_status = structured
            .get("status")
            .and_then(|status| status.get("state"))
            .and_then(Value::as_str)
            .is_some();
        if !has_legacy_status {
            return Err(
                "tools/call did not return a task handle (missing legacy status.state)".to_string(),
            );
        }
        remote_task_from_value(structured, true)
    }

    async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
        let result = self
            .rpc("tasks/get", self.address(binding), Some(binding))
            .await?;
        checked_snapshot(&result, binding, self.legacy)
    }

    async fn update_task_input(
        &self,
        binding: &McpTaskBinding,
        request_id: &str,
        value: &Value,
    ) -> Result<McpRemoteTask, String> {
        let mut params = self.address(binding);
        params["inputResponses"] = if self.legacy {
            serde_json::json!([{"requestId":request_id,"value":value}])
        } else {
            validate_form_response(binding, request_id, value)?;
            serde_json::json!({(request_id):value})
        };
        let result = self.rpc("tasks/update", params, Some(binding)).await?;
        if !self.legacy {
            require_ack(&result, binding)?;
            return Ok(acknowledged(binding, Some(request_id)));
        }
        checked_snapshot(&result, binding, true)
    }

    async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
        let result = self
            .rpc("tasks/cancel", self.address(binding), Some(binding))
            .await?;
        if !self.legacy {
            require_ack(&result, binding)?;
            return Ok(acknowledged(binding, None));
        }
        check_echoed_identity(&result, binding)?;
        // Legacy providers can return the updated task or cancellation state.
        let looks_like_task = result.get("task").is_some()
            || result.get("status").is_some()
            || result.get("status").and_then(Value::as_str).is_some()
            || result.get("taskId").is_some()
            || result.get("resultType").and_then(Value::as_str) == Some("task");
        if looks_like_task {
            return checked_snapshot(&result, binding, true);
        }
        // A boolean acknowledgement is not an independently observed
        // cancellation. Preserve uncertainty when the status query fails.
        self.get_task(binding).await
    }
}

impl McpTaskState {
    /// Whether the task no longer needs polling.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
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

    struct MockClient {
        creates: AtomicUsize,
        updates: AtomicUsize,
        cancels: AtomicUsize,
        fail_update: std::sync::atomic::AtomicBool,
        accept_then_fail_update: std::sync::atomic::AtomicBool,
        fail_cancel: std::sync::atomic::AtomicBool,
        fail_get: std::sync::atomic::AtomicBool,
        state: Mutex<McpRemoteTask>,
    }

    impl MockClient {
        fn new() -> Self {
            Self {
                creates: AtomicUsize::new(0),
                updates: AtomicUsize::new(0),
                cancels: AtomicUsize::new(0),
                fail_update: std::sync::atomic::AtomicBool::new(false),
                accept_then_fail_update: std::sync::atomic::AtomicBool::new(false),
                fail_cancel: std::sync::atomic::AtomicBool::new(false),
                fail_get: std::sync::atomic::AtomicBool::new(false),
                state: Mutex::new(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: None,
                    state: McpTaskState::InputRequired,
                    input_requests: vec![McpInputRequest {
                        request_id: "q1".to_string(),
                        prompt: "which scope?".to_string(),
                        schema: None,
                    }],
                    result: None,
                    error: None,
                }),
            }
        }
    }

    #[async_trait]
    impl McpTaskClient for MockClient {
        async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.creates.fetch_add(1, Ordering::SeqCst);
            Ok(self.state.lock().await.clone())
        }
        async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            if self.fail_get.swap(false, Ordering::SeqCst) {
                return Err("remote get failed".to_string());
            }
            Ok(self.state.lock().await.clone())
        }
        async fn update_task_input(
            &self,
            _: &McpTaskBinding,
            _: &str,
            _: &Value,
        ) -> Result<McpRemoteTask, String> {
            self.updates.fetch_add(1, Ordering::SeqCst);
            if self.accept_then_fail_update.swap(false, Ordering::SeqCst) {
                // Remote accepted the input, but the response was lost.
                let mut state = self.state.lock().await;
                state.state = McpTaskState::Running;
                state.input_requests.clear();
                return Err("connection reset after remote accepted input".to_string());
            }
            if self.fail_update.swap(false, Ordering::SeqCst) {
                return Err("remote update rejected".to_string());
            }
            let mut state = self.state.lock().await;
            state.state = McpTaskState::Running;
            state.input_requests.clear();
            Ok(state.clone())
        }
        async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.cancels.fetch_add(1, Ordering::SeqCst);
            if self.fail_cancel.swap(false, Ordering::SeqCst) {
                return Err("cancel response lost".to_string());
            }
            let mut state = self.state.lock().await;
            state.state = McpTaskState::Cancelled;
            state.input_requests.clear();
            Ok(state.clone())
        }
    }

    #[tokio::test]
    async fn queued_remote_handle_survives_query_failure_and_stale_create_claim() {
        let client = Arc::new(MockClient::new());
        {
            let mut remote = client.state.lock().await;
            remote.remote_task_id = Some("remote-queued".to_string());
            remote.state = McpTaskState::Queued;
            remote.input_requests.clear();
        }
        let store = Arc::new(MemoryMcpTaskStore::new());
        let first = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        let second = McpTaskCoordinator::new(store, Arc::clone(&client));
        let start = first
            .start("q", "tenant", "checker", "run", 0)
            .await
            .unwrap();
        client.fail_get.store(true, Ordering::SeqCst);
        let resumed = second
            .start("q", "tenant", "checker", "run", 0)
            .await
            .unwrap();
        assert_eq!(resumed.remote_id(), "remote-queued");
        assert!(second.claim_create("q", start.revision).await.is_err());
        assert!(second.claim_create("q", 0).await.is_err());
        assert_eq!(client.creates.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn upgrade_037_reopens_legacy_file_and_refreshes_without_creation() {
        use axum::{routing::post, Json, Router};
        use serde_json::json;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("local.json");
        // Actual 0.37 layout, deliberately independent of the current serializer.
        let old = json!({
            "task_id":"local", "remote_task_id":"peer-7", "tenant":"team",
            "service":"svc", "run_id":"run", "step":2, "attempt":1,
            "state":"running", "input_requests":[], "answered_requests":["q1"],
            "in_flight_inputs":{}, "revision":5, "created_at_ms":1, "updated_at_ms":2
        });
        std::fs::write(&path, old.to_string()).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let app = Router::new().route(
                "/",
                post(|Json(req): Json<Value>| async move {
                    assert_eq!(req["method"], "tasks/get");
                    assert_eq!(req["params"]["id"], "peer-7");
                    Json(json!({"jsonrpc":"2.0", "id":req["id"], "error":null,
                    "result":{"id":"peer-7","status":{"state":"completed","inputRequests":null},
                              "pollIntervalMs":null,"result":"done","error":null}}))
                }),
            );
            axum::serve(listener, app).await.unwrap();
        });
        let coordinator = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::new(HttpMcpTaskClient::new(url).with_legacy_wire()),
        );
        let old = coordinator
            .start("local", "team", "svc", "run", 2)
            .await
            .unwrap();
        assert_eq!((old.poll_interval_ms, old.expires_at_ms), (None, None));
        let updated = coordinator.refresh("local", "team", "svc").await.unwrap();
        server.abort();
        let _ = server.await;
        assert_eq!(updated.state, McpTaskState::Completed);
        assert_eq!(updated.result.as_deref(), Some("done"));
        assert_eq!(updated.error, None);
        assert!(updated.answered_requests.contains("q1"));
        assert_eq!(updated.revision, 6);
        let reopened = FileMcpTaskStore::new(dir.path()).unwrap();
        assert_eq!(reopened.load("local").await.unwrap(), Some(updated));
    }

    #[test]
    fn upgrade_037_keeps_error_text_and_requires_real_input_requests() {
        use serde_json::json;
        for legacy in [false, true] {
            let task = json!({"status":"failed","error":"rejected"});
            assert_eq!(
                remote_task_from_value(&task, legacy)
                    .unwrap()
                    .error
                    .as_deref(),
                Some("rejected")
            );
            let task = json!({"status":"completed","error":null,"result":{"isError":true}});
            assert!(remote_task_from_value(&task, legacy)
                .unwrap()
                .error
                .is_some());
            let task = json!({"status":"input_required","inputRequests":null});
            assert!(remote_task_from_value(&task, legacy).is_err());
        }
        let task = json!({"status":"running","inputRequests":null});
        assert!(remote_task_from_value(&task, false).is_err());
        assert!(remote_task_from_value(&task, true).is_ok());
    }

    #[test]
    fn completed_task_preserves_structured_tool_errors_and_evidence() {
        for failed in [true, false] {
            let result = serde_json::json!({
                "isError": failed,
                "content": [{"type": "text", "text": "diagnostic"}],
                "structuredContent": {"report": 42}
            });
            let task = serde_json::json!({
                "taskId": "remote", "status": "completed", "result": result
            });
            let wrapped = serde_json::json!({"resultType": "task", "task": task});
            for response in [&task, &wrapped] {
                let remote = remote_task_from_value(response, false).unwrap();
                assert_eq!(remote.state, McpTaskState::Completed);
                assert_eq!(remote.error.is_some(), failed);
                let stored: Value = serde_json::from_str(&remote.result.unwrap()).unwrap();
                assert_eq!(stored, result);
            }
        }
    }

    #[tokio::test]
    async fn restart_resumes_same_task_and_answers_input_once() {
        let dir = tempfile::tempdir().unwrap();
        let client = Arc::new(MockClient::new());
        let store = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let first = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        let started = first
            .start("task-1", "team-a", "checker", "run-1", 2)
            .await
            .unwrap();
        assert_eq!(started.state, McpTaskState::InputRequired);
        assert_eq!(client.creates.load(Ordering::SeqCst), 1);

        // Simulated restart: new coordinator/store over the same directory.
        let reopened = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        let resumed = reopened
            .start("task-1", "team-a", "checker", "run-1", 2)
            .await
            .unwrap();
        assert_eq!(resumed.task_id, "task-1");
        assert_eq!(
            client.creates.load(Ordering::SeqCst),
            1,
            "restart must not create a second remote task"
        );
        let answered = reopened
            .submit_input(
                "task-1",
                "team-a",
                "checker",
                "q1",
                &Value::String("full".into()),
            )
            .await
            .unwrap();
        assert_eq!(answered.state, McpTaskState::Running);
        assert!(answered.answered_requests.contains("q1"));
        let reopened = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        let conflict = reopened
            .submit_input(
                "task-1",
                "team-a",
                "checker",
                "q1",
                &Value::String("different".into()),
            )
            .await;
        assert!(matches!(conflict, Err(McpTaskError::Conflict(_))));
        // Duplicate response (retry or repeat click) is idempotent.
        let duplicate = reopened
            .submit_input(
                "task-1",
                "team-a",
                "checker",
                "q1",
                &Value::String("full".into()),
            )
            .await
            .unwrap();
        assert_eq!(duplicate.state, McpTaskState::Running);
        assert_eq!(client.updates.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn failed_remote_input_update_is_reported_and_retryable() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-fail", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        client.fail_update.store(true, Ordering::SeqCst);
        let error = coordinator
            .submit_input(
                "task-fail",
                "team-a",
                "checker",
                "q1",
                &Value::String("answer".into()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        let saved = coordinator
            .get("task-fail", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert!(!saved.answered_requests.contains("q1"));
        assert!(saved.error.is_some());

        let retried = coordinator
            .submit_input(
                "task-fail",
                "team-a",
                "checker",
                "q1",
                &Value::String("answer".into()),
            )
            .await
            .unwrap();
        assert!(retried.answered_requests.contains("q1"));
        assert_eq!(client.updates.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn task_binding_cannot_be_reused_by_another_run_or_step() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(store, client);
        coordinator
            .start("task-bind", "team-a", "checker", "run-1", 1)
            .await
            .unwrap();
        assert!(matches!(
            coordinator
                .start("task-bind", "team-a", "checker", "run-2", 1)
                .await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator
                .start("task-bind", "team-a", "checker", "run-1", 2)
                .await,
            Err(McpTaskError::Forbidden(_))
        ));
    }

    #[tokio::test]
    async fn tenant_mismatch_and_unknown_request_are_rejected() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(store, client);
        coordinator
            .start("task-2", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert!(matches!(
            coordinator.refresh("task-2", "team-b", "checker").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator.get("task-2", "team-b", "checker").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator
                .submit_input("task-2", "team-a", "checker", "wrong", &Value::Null)
                .await,
            Err(McpTaskError::UnknownRequest(_))
        ));
    }

    #[tokio::test]
    async fn lost_create_response_stays_unknown_and_refresh_finds_the_task() {
        struct LostCreate(Arc<MockClient>);
        #[async_trait]
        impl McpTaskClient for LostCreate {
            async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                let _ = self.0.create_task(binding).await;
                Err("connection reset".to_string())
            }
            async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.0.get_task(binding).await
            }
            async fn update_task_input(
                &self,
                binding: &McpTaskBinding,
                request_id: &str,
                value: &Value,
            ) -> Result<McpRemoteTask, String> {
                self.0.update_task_input(binding, request_id, value).await
            }
            async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.0.cancel_task(binding).await
            }
        }
        let inner = Arc::new(MockClient::new());
        let client = Arc::new(LostCreate(Arc::clone(&inner)));
        let coordinator = McpTaskCoordinator::new(Arc::new(MemoryMcpTaskStore::new()), client);
        let started = coordinator
            .start("task-3", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(started.state, McpTaskState::Unknown);
        let refreshed = coordinator
            .refresh("task-3", "team-a", "checker")
            .await
            .unwrap();
        assert_eq!(refreshed.state, McpTaskState::InputRequired);
        assert_eq!(inner.creates.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn concurrent_coordinators_start_creates_remote_task_once() {
        let dir = tempfile::tempdir().unwrap();
        let client = Arc::new(MockClient::new());
        let store_a = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let store_b = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let coordinator_a = McpTaskCoordinator::new(store_a, Arc::clone(&client));
        let coordinator_b = McpTaskCoordinator::new(store_b, Arc::clone(&client));
        let (started_a, started_b) = tokio::join!(
            coordinator_a.start("task-race", "team-a", "checker", "run-1", 3),
            coordinator_b.start("task-race", "team-a", "checker", "run-1", 3),
        );
        let binding_a = started_a.unwrap();
        let binding_b = started_b.unwrap();
        assert_eq!(binding_a.task_id, "task-race");
        assert_eq!(binding_b.task_id, "task-race");
        assert_eq!(
            client.creates.load(Ordering::SeqCst),
            1,
            "only the winning coordinator may call create_task"
        );
        // A different ownership tuple still cannot reuse the binding.
        assert!(matches!(
            coordinator_b
                .start("task-race", "team-b", "checker", "run-1", 3)
                .await,
            Err(McpTaskError::Forbidden(_))
        ));
    }

    #[tokio::test]
    async fn lost_input_response_is_reconciled_without_resending_update() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-lost", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        client.accept_then_fail_update.store(true, Ordering::SeqCst);
        let error = coordinator
            .submit_input(
                "task-lost",
                "team-a",
                "checker",
                "q1",
                &Value::String("scope".into()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        assert_eq!(client.updates.load(Ordering::SeqCst), 1);
        let saved = coordinator
            .get("task-lost", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert!(!saved.answered_requests.contains("q1"));
        assert!(saved.error.is_some());

        let changed = coordinator
            .submit_input(
                "task-lost",
                "team-a",
                "checker",
                "q1",
                &Value::String("changed".into()),
            )
            .await;
        assert!(matches!(changed, Err(McpTaskError::Conflict(_))));
        // The remote accepted the input; reconciliation sees it is no longer
        // pending and must not send tasks/update again.
        let reconciled = coordinator
            .submit_input(
                "task-lost",
                "team-a",
                "checker",
                "q1",
                &Value::String("scope".into()),
            )
            .await
            .unwrap();
        assert!(reconciled.answered_requests.contains("q1"));
        assert_eq!(reconciled.state, McpTaskState::Running);
        assert!(reconciled.error.is_none());
        assert_eq!(
            client.updates.load(Ordering::SeqCst),
            1,
            "reconciled input must not be submitted twice"
        );
    }

    #[tokio::test]
    async fn cancel_error_stays_unknown_and_does_not_pretend_cancelled() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-cancel", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        client.fail_cancel.store(true, Ordering::SeqCst);
        let error = coordinator
            .cancel("task-cancel", "team-a", "checker")
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        let saved = coordinator
            .get("task-cancel", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(saved.state, McpTaskState::Unknown);
        assert!(saved
            .error
            .as_deref()
            .is_some_and(|error| error.contains("cancel response lost")));
        assert_ne!(saved.state, McpTaskState::Cancelled);

        let cancelled = coordinator
            .cancel("task-cancel", "team-a", "checker")
            .await
            .unwrap();
        assert_eq!(cancelled.state, McpTaskState::Cancelled);
        assert_eq!(client.cancels.load(Ordering::SeqCst), 2);
    }

    struct ConflictOnceStore {
        inner: MemoryMcpTaskStore,
        conflict_next_replace: std::sync::atomic::AtomicBool,
    }

    #[async_trait]
    impl McpTaskStore for ConflictOnceStore {
        async fn load(&self, task_id: &str) -> Result<Option<McpTaskBinding>, McpTaskError> {
            self.inner.load(task_id).await
        }
        async fn create(&self, binding: McpTaskBinding) -> Result<(), McpTaskError> {
            self.inner.create(binding).await
        }
        async fn replace(
            &self,
            expected_revision: u64,
            binding: McpTaskBinding,
        ) -> Result<(), McpTaskError> {
            if self.conflict_next_replace.swap(false, Ordering::SeqCst) {
                return Err(McpTaskError::Conflict(
                    "simulated concurrent write".to_string(),
                ));
            }
            self.inner.replace(expected_revision, binding).await
        }
    }

    #[tokio::test]
    async fn cas_conflict_is_retried_on_cancel_intent() {
        let store = Arc::new(ConflictOnceStore {
            inner: MemoryMcpTaskStore::new(),
            conflict_next_replace: std::sync::atomic::AtomicBool::new(false),
        });
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-cas", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        store.conflict_next_replace.store(true, Ordering::SeqCst);
        let cancelled = coordinator
            .cancel("task-cas", "team-a", "checker")
            .await
            .unwrap();
        assert_eq!(cancelled.state, McpTaskState::Cancelled);
        assert_eq!(client.cancels.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn concurrent_coordinators_submit_input_calls_remote_update_once() {
        let dir = tempfile::tempdir().unwrap();
        let client = Arc::new(MockClient::new());
        let store_a = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let store_b = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let coordinator_a = McpTaskCoordinator::new(store_a, Arc::clone(&client));
        let coordinator_b = McpTaskCoordinator::new(store_b, Arc::clone(&client));
        coordinator_a
            .start("task-dupe", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let value = Value::String("full".into());
        let (first, second) = tokio::join!(
            coordinator_a.submit_input("task-dupe", "team-a", "checker", "q1", &value),
            coordinator_b.submit_input("task-dupe", "team-a", "checker", "q1", &value),
        );
        assert!(
            first.is_ok() || second.is_ok(),
            "at least one coordinator must succeed: {first:?} / {second:?}"
        );
        if let Err(error) = &first {
            assert!(
                matches!(error, McpTaskError::InProgress(_)),
                "unexpected: {error}"
            );
        }
        if let Err(error) = &second {
            assert!(
                matches!(error, McpTaskError::InProgress(_)),
                "unexpected: {error}"
            );
        }
        assert_eq!(
            client.updates.load(Ordering::SeqCst),
            1,
            "only the coordinator holding the persistent claim may call tasks/update"
        );
        let saved = coordinator_a
            .get("task-dupe", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert!(saved.answered_requests.contains("q1"));
        assert!(!saved.in_flight_inputs.contains_key("q1"));
    }

    #[tokio::test]
    async fn active_claim_blocks_until_stale_then_reconciles() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-claim", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let mut binding = store.load("task-claim").await.unwrap().unwrap();
        binding.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "holder-1".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = binding.revision;
        store.replace(revision, binding).await.unwrap();

        let error = coordinator
            .submit_input(
                "task-claim",
                "team-a",
                "checker",
                "q1",
                &Value::String("x".into()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::InProgress(_)));
        assert_eq!(client.updates.load(Ordering::SeqCst), 0);

        let stale = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client))
            .with_claim_ttl(std::time::Duration::ZERO);
        let answered = stale
            .submit_input(
                "task-claim",
                "team-a",
                "checker",
                "q1",
                &Value::String("x".into()),
            )
            .await
            .unwrap();
        assert!(answered.answered_requests.contains("q1"));
        assert_eq!(client.updates.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unrelated_error_does_not_mark_unsent_input_answered() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-err", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        client.fail_get.store(true, Ordering::SeqCst);
        assert!(matches!(
            coordinator.refresh("task-err", "team-a", "checker").await,
            Err(McpTaskError::Client(_))
        ));
        {
            let mut state = client.state.lock().await;
            state.state = McpTaskState::Completed;
            state.input_requests.clear();
        }
        let error = coordinator
            .submit_input(
                "task-err",
                "team-a",
                "checker",
                "q1",
                &Value::String("x".into()),
            )
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::RequestNotPending(_)));
        let saved = coordinator
            .get("task-err", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert!(
            !saved.answered_requests.contains("q1"),
            "an input that was never sent must not be recorded as answered"
        );
        assert_eq!(client.updates.load(Ordering::SeqCst), 0);
    }

    struct RemoteIdClient {
        inner: Arc<MockClient>,
        seen_remote_ids: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl McpTaskClient for RemoteIdClient {
        async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            let mut remote = self.inner.create_task(binding).await?;
            remote.remote_task_id = Some("remote-99".to_string());
            Ok(remote)
        }
        async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.seen_remote_ids
                .lock()
                .await
                .push(binding.remote_id().to_string());
            self.inner.get_task(binding).await
        }
        async fn update_task_input(
            &self,
            binding: &McpTaskBinding,
            request_id: &str,
            value: &Value,
        ) -> Result<McpRemoteTask, String> {
            self.seen_remote_ids
                .lock()
                .await
                .push(binding.remote_id().to_string());
            self.inner
                .update_task_input(binding, request_id, value)
                .await
        }
        async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.seen_remote_ids
                .lock()
                .await
                .push(binding.remote_id().to_string());
            self.inner.cancel_task(binding).await
        }
    }

    #[tokio::test]
    async fn remote_task_id_is_persisted_and_addressed_by_followup_calls() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(MockClient::new());
        let client = Arc::new(RemoteIdClient {
            inner,
            seen_remote_ids: Mutex::new(Vec::new()),
        });
        let store = Arc::new(FileMcpTaskStore::new(dir.path()).unwrap());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        let started = coordinator
            .start("local-1", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(started.task_id, "local-1");
        assert_eq!(started.remote_task_id.as_deref(), Some("remote-99"));
        coordinator
            .refresh("local-1", "team-a", "checker")
            .await
            .unwrap();
        coordinator
            .submit_input(
                "local-1",
                "team-a",
                "checker",
                "q1",
                &Value::String("x".into()),
            )
            .await
            .unwrap();
        coordinator
            .cancel("local-1", "team-a", "checker")
            .await
            .unwrap();
        let seen = client.seen_remote_ids.lock().await.clone();
        assert!(!seen.is_empty());
        assert!(
            seen.iter().all(|id| id == "remote-99"),
            "seen ids: {seen:?}"
        );
        let reopened = FileMcpTaskStore::new(dir.path()).unwrap();
        let binding = reopened.load("local-1").await.unwrap().unwrap();
        assert_eq!(binding.remote_task_id.as_deref(), Some("remote-99"));
    }

    #[tokio::test]
    async fn queued_binding_recovers_and_unknown_create_reconciles() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let now = now_ms();
        store
            .create(McpTaskBinding {
                poll_interval_ms: None,
                expires_at_ms: None,
                task_id: "task-queued".to_string(),
                remote_task_id: None,
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                step: 0,
                attempt: 1,
                checkpoint_ref: None,
                state: McpTaskState::Queued,
                input_requests: Vec::new(),
                answered_requests: HashSet::new(),
                input_digests: HashMap::new(),
                in_flight_inputs: HashMap::new(),
                cancel_claim: None,
                create_claim: None,
                result: None,
                error: None,
                revision: 0,
                created_at_ms: now,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        struct NotFoundUntilCreated {
            inner: Arc<MockClient>,
            created: std::sync::atomic::AtomicBool,
        }
        #[async_trait]
        impl McpTaskClient for NotFoundUntilCreated {
            async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                let remote = self.inner.create_task(binding).await?;
                self.created.store(true, Ordering::SeqCst);
                Ok(remote)
            }
            async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                if !self.created.load(Ordering::SeqCst) {
                    return Err("task not found".to_string());
                }
                self.inner.get_task(binding).await
            }
            async fn update_task_input(
                &self,
                binding: &McpTaskBinding,
                request_id: &str,
                value: &Value,
            ) -> Result<McpRemoteTask, String> {
                self.inner
                    .update_task_input(binding, request_id, value)
                    .await
            }
            async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.inner.cancel_task(binding).await
            }
        }
        let inner_client = Arc::new(MockClient::new());
        let retry_client = Arc::new(NotFoundUntilCreated {
            inner: Arc::clone(&inner_client),
            created: std::sync::atomic::AtomicBool::new(false),
        });
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), retry_client);
        let started = coordinator
            .start("task-queued", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(started.state, McpTaskState::Unknown);
        assert_eq!(inner_client.creates.load(Ordering::SeqCst), 0);
        let started = coordinator
            .retry_create("task-queued", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(started.state, McpTaskState::InputRequired);
        assert_eq!(inner_client.creates.load(Ordering::SeqCst), 1);

        let lost_store = Arc::new(MemoryMcpTaskStore::new());
        struct LostCreateAgain(Arc<MockClient>);
        #[async_trait]
        impl McpTaskClient for LostCreateAgain {
            async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                let _ = self.0.create_task(binding).await;
                Err("response lost".to_string())
            }
            async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.0.get_task(binding).await
            }
            async fn update_task_input(
                &self,
                binding: &McpTaskBinding,
                request_id: &str,
                value: &Value,
            ) -> Result<McpRemoteTask, String> {
                self.0.update_task_input(binding, request_id, value).await
            }
            async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.0.cancel_task(binding).await
            }
        }
        let lost_inner = Arc::new(MockClient::new());
        let lost_client = Arc::new(LostCreateAgain(Arc::clone(&lost_inner)));
        let lost = McpTaskCoordinator::new(Arc::clone(&lost_store), lost_client);
        let first = lost
            .start("task-lost-create", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(first.state, McpTaskState::Unknown);
        assert_eq!(lost_inner.creates.load(Ordering::SeqCst), 1);
        let resumed = lost
            .start("task-lost-create", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(resumed.state, McpTaskState::InputRequired);
        assert_eq!(
            lost_inner.creates.load(Ordering::SeqCst),
            1,
            "reconcile via task query must not create a second remote task"
        );
    }

    #[tokio::test]
    async fn concurrent_cancel_calls_remote_cancel_once() {
        let dir = tempfile::tempdir().unwrap();
        let client = Arc::new(MockClient::new());
        let coordinator_a = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        let coordinator_b = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        coordinator_a
            .start("task-cancel-race", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let (first, second) = tokio::join!(
            coordinator_a.cancel("task-cancel-race", "team-a", "checker"),
            coordinator_b.cancel("task-cancel-race", "team-a", "checker"),
        );
        assert!(first.is_ok() || second.is_ok());
        if let Err(error) = &first {
            assert!(
                matches!(error, McpTaskError::InProgress(_)),
                "unexpected: {error}"
            );
        }
        if let Err(error) = &second {
            assert!(
                matches!(error, McpTaskError::InProgress(_)),
                "unexpected: {error}"
            );
        }
        assert_eq!(client.cancels.load(Ordering::SeqCst), 1);
        let saved = coordinator_a
            .get("task-cancel-race", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(saved.state, McpTaskState::Cancelled);
        assert!(saved.cancel_claim.is_none());
    }

    #[tokio::test]
    async fn http_client_handles_modern_and_legacy_task_protocols() {
        use axum::extract::State;
        use axum::routing::post;
        use axum::{Json, Router};

        #[derive(Clone)]
        struct MockState {
            cancelled: Arc<std::sync::atomic::AtomicBool>,
            calls: Arc<Mutex<Vec<(String, Value)>>>,
        }

        async fn rpc_handler(
            State(state): State<MockState>,
            Json(body): Json<Value>,
        ) -> Json<Value> {
            let id = body.get("id").cloned().unwrap_or(Value::from(1));
            let method = body
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let params = body.get("params").cloned().unwrap_or(Value::Null);
            state
                .calls
                .lock()
                .await
                .push((method.clone(), params.clone()));
            let result = match method.as_str() {
                "tools/call" => {
                    let name = params
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if name == "legacy_task" {
                        serde_json::json!({
                            "id": "legacy-1",
                            "status": {"state": "running"}
                        })
                    } else if name == "sync_tool" {
                        serde_json::json!({"content": [{"type": "text", "text": "done"}]})
                    } else {
                        serde_json::json!({
                            "resultType": "task",
                            "task": {
                                "taskId": "remote-abc",
                                "status": "input_required",
                                "inputRequests": [{"request_id": "q1", "prompt": "scope?"}]
                            }
                        })
                    }
                }
                "tasks/get" => {
                    if state.cancelled.load(Ordering::SeqCst) {
                        serde_json::json!({
                            "id": "remote-abc",
                            "status": {"state": "cancelled"},
                            "type": "task"
                        })
                    } else {
                        serde_json::json!({
                            "id": "remote-abc",
                            "status": {
                                "state": "input_required",
                                "inputRequests": [{"request_id": "q1", "prompt": "scope?"}]
                            },
                            "type": "task"
                        })
                    }
                }
                "tasks/update" => {
                    let id_ok = params.get("id").and_then(Value::as_str) == Some("remote-abc");
                    let response_ok = params
                        .get("inputResponses")
                        .and_then(Value::as_array)
                        .and_then(|items| items.first())
                        .and_then(|item| item.get("requestId"))
                        .and_then(Value::as_str)
                        == Some("q1");
                    serde_json::json!({
                        "id": if id_ok { "remote-abc" } else { "wrong-id" },
                        "status": {"state": if response_ok { "completed" } else { "failed" }},
                        "result": "accepted"
                    })
                }
                "tasks/cancel" => {
                    let id_ok = params.get("id").and_then(Value::as_str) == Some("remote-abc");
                    if id_ok {
                        state.cancelled.store(true, Ordering::SeqCst);
                    }
                    serde_json::json!({"cancelled": id_ok})
                }
                _ => serde_json::json!({}),
            };
            Json(serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result}))
        }

        let state = MockState {
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            calls: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/mcp", post(rpc_handler))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let endpoint = format!("http://{addr}/mcp");

        let client = HttpMcpTaskClient::new(endpoint)
            .with_legacy_wire()
            .with_create_tool("start_task", serde_json::json!({"scope": "A"}));
        let now = now_ms();
        let binding = McpTaskBinding {
            poll_interval_ms: None,
            expires_at_ms: None,
            task_id: "local-1".to_string(),
            remote_task_id: None,
            tenant: "team-a".to_string(),
            service: "mcp-demo".to_string(),
            run_id: "run-1".to_string(),
            step: 0,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Queued,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
            input_digests: HashMap::new(),
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
            create_claim: None,
            result: None,
            error: None,
            revision: 0,
            created_at_ms: now,
            updated_at_ms: now,
        };
        let created = client.create_task(&binding).await.unwrap();
        assert_eq!(created.remote_task_id.as_deref(), Some("remote-abc"));
        assert_eq!(created.state, McpTaskState::InputRequired);
        assert_eq!(created.input_requests.len(), 1);
        assert_eq!(created.input_requests[0].request_id, "q1");

        let mut bound = binding.clone();
        bound.remote_task_id = Some("remote-abc".to_string());
        let polled = client.get_task(&bound).await.unwrap();
        assert_eq!(polled.state, McpTaskState::InputRequired);
        let updated = client
            .update_task_input(&bound, "q1", &Value::String("full".into()))
            .await
            .unwrap();
        assert_eq!(updated.state, McpTaskState::Completed);
        assert_eq!(updated.result.as_deref(), Some("accepted"));
        let cancelled = client.cancel_task(&bound).await.unwrap();
        assert_eq!(cancelled.state, McpTaskState::Cancelled);

        let legacy_client = HttpMcpTaskClient::new(format!("http://{addr}/mcp"))
            .with_legacy_wire()
            .with_create_tool("legacy_task", serde_json::json!({}));
        let legacy = legacy_client.create_task(&binding).await.unwrap();
        assert_eq!(legacy.remote_task_id.as_deref(), Some("legacy-1"));
        assert_eq!(legacy.state, McpTaskState::Running);
        let sync_client = HttpMcpTaskClient::new(format!("http://{addr}/mcp"))
            .with_create_tool("sync_tool", serde_json::json!({}));
        assert_eq!(
            sync_client.create_task(&binding).await.unwrap().state,
            McpTaskState::Completed
        );

        let calls = state.calls.lock().await;
        let tool_call = calls
            .iter()
            .find(|(method, _)| method == "tools/call")
            .expect("tools/call recorded");
        assert_eq!(
            tool_call.1["_meta"]["taskId"].as_str(),
            Some("local-1"),
            "create must carry the local idempotency key"
        );
        let update_call = calls
            .iter()
            .find(|(method, _)| method == "tasks/update")
            .expect("tasks/update recorded");
        assert_eq!(update_call.1["id"].as_str(), Some("remote-abc"));
        assert_eq!(
            update_call.1["inputResponses"][0]["requestId"].as_str(),
            Some("q1"),
            "legacy tasks/update uses camelCase requestId"
        );
    }

    #[tokio::test]
    async fn same_tenant_other_service_is_rejected_on_all_operations() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-svc", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert!(matches!(
            coordinator.refresh("task-svc", "team-a", "other").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator.get("task-svc", "team-a", "other").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator
                .submit_input("task-svc", "team-a", "other", "q1", &Value::Null)
                .await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator.cancel("task-svc", "team-a", "other").await,
            Err(McpTaskError::Forbidden(_))
        ));
        // Same service still works.
        let saved = coordinator
            .get("task-svc", "team-a", "checker")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(saved.service, "checker");
        assert_eq!(client.updates.load(Ordering::SeqCst), 0);
        assert_eq!(client.cancels.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn stale_claim_cannot_complete_or_mark_failed_after_takeover() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-fence", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        // Simulate an old claimant holding claim-id "old".
        let mut binding = store.load("task-fence").await.unwrap().unwrap();
        binding.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "old".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = binding.revision;
        store.replace(revision, binding.clone()).await.unwrap();
        let old_claimant_view = store.load("task-fence").await.unwrap().unwrap();
        // Another coordinator takes over with a new claim id.
        let mut taken = old_claimant_view.clone();
        taken.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "new-holder".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = old_claimant_view.revision;
        store.replace(revision, taken).await.unwrap();

        let error = coordinator
            .apply_remote_fenced(
                old_claimant_view,
                McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: None,
                    state: McpTaskState::Running,
                    input_requests: Vec::new(),
                    result: Some("stale".to_string()),
                    error: None,
                },
                Some(("q1", "old")),
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, McpTaskError::StaleClaim(_)),
            "got {error:?}"
        );
        let saved = store.load("task-fence").await.unwrap().unwrap();
        assert_eq!(saved.state, McpTaskState::InputRequired);
        assert_eq!(
            saved
                .in_flight_inputs
                .get("q1")
                .map(|claim| claim.claim_id.as_str()),
            Some("new-holder")
        );
        assert!(!saved.answered_requests.contains("q1"));
    }

    #[tokio::test]
    async fn old_claimant_late_failure_does_not_mark_new_claim_failed() {
        let store = Arc::new(MemoryMcpTaskStore::new());
        struct SlowClient {
            entered: Arc<tokio::sync::Notify>,
            release: Arc<tokio::sync::Notify>,
        }
        #[async_trait]
        impl McpTaskClient for SlowClient {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: None,
                    state: McpTaskState::InputRequired,
                    input_requests: vec![McpInputRequest {
                        request_id: "q1".to_string(),
                        prompt: "which scope?".to_string(),
                        schema: None,
                    }],
                    result: None,
                    error: None,
                })
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: None,
                    state: McpTaskState::InputRequired,
                    input_requests: vec![McpInputRequest {
                        request_id: "q1".to_string(),
                        prompt: "which scope?".to_string(),
                        schema: None,
                    }],
                    result: None,
                    error: None,
                })
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                self.entered.notify_one();
                self.release.notified().await;
                Err("late remote error".to_string())
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let entered2 = Arc::new(tokio::sync::Notify::new());
        let release2 = Arc::new(tokio::sync::Notify::new());
        let client2 = Arc::new(SlowClient {
            entered: Arc::clone(&entered2),
            release: Arc::clone(&release2),
        });
        let coordinator2 = Arc::new(McpTaskCoordinator::new(Arc::clone(&store), client2));
        coordinator2
            .start("task-late", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let sub = {
            let coordinator2 = Arc::clone(&coordinator2);
            tokio::spawn(async move {
                coordinator2
                    .submit_input("task-late", "team-a", "checker", "q1", &Value::Null)
                    .await
            })
        };
        // Wait until the update is in flight, then simulate takeover.
        entered2.notified().await;
        let mut binding = store.load("task-late").await.unwrap().unwrap();
        binding.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "new-holder".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = binding.revision;
        store.replace(revision, binding).await.unwrap();
        release2.notify_one();
        let result = sub.await.unwrap();
        assert!(
            matches!(result, Err(McpTaskError::StaleClaim(_))),
            "late claimant must get StaleClaim: {result:?}"
        );
        let saved = store.load("task-late").await.unwrap().unwrap();
        let claim = saved.in_flight_inputs.get("q1").unwrap();
        assert_eq!(claim.claim_id, "new-holder");
        assert!(!claim.failed);
        assert!(!saved.answered_requests.contains("q1"));
    }

    #[tokio::test]
    async fn concurrent_start_with_failing_query_creates_remote_task_once() {
        struct SlowCreateClient {
            creates: AtomicUsize,
            get_fails: std::sync::atomic::AtomicBool,
        }
        #[async_trait]
        impl McpTaskClient for SlowCreateClient {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.creates.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                Ok(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: Some("remote-1".to_string()),
                    state: McpTaskState::InputRequired,
                    input_requests: Vec::new(),
                    result: None,
                    error: None,
                })
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                if self.get_fails.load(Ordering::SeqCst) {
                    Err("task not found".to_string())
                } else {
                    Ok(McpRemoteTask {
                        poll_interval_ms: None,
                        expires_at_ms: None,
                        remote_task_id: Some("remote-1".to_string()),
                        state: McpTaskState::InputRequired,
                        input_requests: Vec::new(),
                        result: None,
                        error: None,
                    })
                }
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let client = Arc::new(SlowCreateClient {
            creates: AtomicUsize::new(0),
            get_fails: std::sync::atomic::AtomicBool::new(true),
        });
        let a = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        let b = McpTaskCoordinator::new(
            Arc::new(FileMcpTaskStore::new(dir.path()).unwrap()),
            Arc::clone(&client),
        );
        let (ra, rb) = tokio::join!(
            a.start("task-slow", "team-a", "checker", "run-1", 0),
            b.start("task-slow", "team-a", "checker", "run-1", 0),
        );
        assert_eq!(client.creates.load(Ordering::SeqCst), 1);
        assert_eq!(ra.unwrap().state, McpTaskState::InputRequired);
        assert_eq!(rb.unwrap().state, McpTaskState::InputRequired);
    }

    #[tokio::test]
    async fn unknown_binding_with_failing_query_does_not_blindly_recreate() {
        struct AlwaysFailCreate(AtomicUsize);
        #[async_trait]
        impl McpTaskClient for AlwaysFailCreate {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Err("response lost".to_string())
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("query timed out".to_string())
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let client = Arc::new(AlwaysFailCreate(AtomicUsize::new(0)));
        let coordinator =
            McpTaskCoordinator::new(Arc::new(MemoryMcpTaskStore::new()), Arc::clone(&client));
        let first = coordinator
            .start("task-unknown", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(first.state, McpTaskState::Unknown);
        assert_eq!(client.0.load(Ordering::SeqCst), 1);
        let second = coordinator
            .start("task-unknown", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(second.state, McpTaskState::Unknown);
        assert!(
            second
                .error
                .as_deref()
                .is_some_and(|error| error.contains("waiting for verification")),
            "unexpected error: {:?}",
            second.error
        );
        assert_eq!(
            client.0.load(Ordering::SeqCst),
            1,
            "unknown creation must not blindly retry create when query fails"
        );
    }

    #[tokio::test]
    async fn file_store_replace_missing_record_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileMcpTaskStore::new(dir.path()).unwrap();
        let binding = McpTaskBinding {
            poll_interval_ms: None,
            expires_at_ms: None,
            task_id: "missing".to_string(),
            remote_task_id: None,
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            step: 0,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Queued,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
            input_digests: HashMap::new(),
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
            create_claim: None,
            result: None,
            error: None,
            revision: 0,
            created_at_ms: 0,
            updated_at_ms: 0,
        };
        assert!(matches!(
            store.replace(0, binding).await,
            Err(McpTaskError::NotFound(_))
        ));
    }
    #[tokio::test]
    async fn http_client_stateless_headers_meta_sse_redirect_timeout_and_cancel_shape() {
        use axum::extract::State;
        use axum::http::{header, HeaderMap, StatusCode};
        use axum::response::{IntoResponse, Response};
        use axum::routing::post;
        use axum::{Json, Router};
        use std::sync::atomic::AtomicUsize;

        type RecordedCall = (String, String, String, Value);

        #[derive(Clone, Default)]
        struct Rec {
            calls: Arc<Mutex<Vec<RecordedCall>>>,
            target_hits: Arc<AtomicUsize>,
            slow: bool,
            unauthorized: bool,
        }
        async fn mcp(
            State(rec): State<Rec>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> Response {
            if rec.unauthorized {
                return StatusCode::UNAUTHORIZED.into_response();
            }
            if rec.slow {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
            let method = body
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let id = body.get("id").cloned().unwrap_or(Value::from(1));
            let header_value = |name: &str| {
                headers
                    .get(name)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_string()
            };
            rec.calls.lock().await.push((
                method.clone(),
                header_value("mcp-method"),
                header_value("mcp-name"),
                body.get("_meta").cloned().unwrap_or(Value::Null),
            ));
            if method == "tasks/get" {
                let envelope = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "taskId": "remote-9",
                        "status": "completed",
                        "result": "ok"
                    }
                });
                return (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    format!("event: message\ndata: {envelope}\n\n"),
                )
                    .into_response();
            }
            let result = match method.as_str() {
                "tasks/update" => serde_json::json!({
                    "taskId": "remote-9",
                    "status": "completed",
                    "result": "updated"
                }),
                "tasks/cancel" => serde_json::json!({
                    "taskId": "remote-9",
                    "status": "cancelled"
                }),
                _ => serde_json::json!({"taskId": "remote-9", "status": "running"}),
            };
            Json(serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result})).into_response()
        }
        async fn redirect(State(rec): State<Rec>) -> Response {
            let _ = rec.target_hits.fetch_add(0, Ordering::SeqCst);
            (
                StatusCode::FOUND,
                [(header::LOCATION, "/target")],
                "redirect",
            )
                .into_response()
        }
        async fn target(State(rec): State<Rec>) -> Json<Value> {
            rec.target_hits.fetch_add(1, Ordering::SeqCst);
            Json(serde_json::json!({"leaked": true}))
        }
        let rec = Rec::default();
        let app = Router::new()
            .route("/mcp", post(mcp))
            .route("/redirect", post(redirect))
            .route("/target", post(target))
            .with_state(rec.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://{addr}");
        let client = HttpMcpTaskClient::new(format!("{base}/mcp"))
            .with_legacy_wire()
            .with_bearer_token("tok");
        let now = now_ms();
        let mut binding = McpTaskBinding {
            poll_interval_ms: None,
            expires_at_ms: None,
            task_id: "local-9".to_string(),
            remote_task_id: Some("remote-9".to_string()),
            tenant: "team-a".to_string(),
            service: "checker".to_string(),
            run_id: "run-1".to_string(),
            step: 0,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Running,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
            input_digests: HashMap::new(),
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
            create_claim: None,
            result: None,
            error: None,
            revision: 0,
            created_at_ms: now,
            updated_at_ms: now,
        };
        // SSE response parsing.
        let polled = client.get_task(&binding).await.unwrap();
        assert_eq!(polled.state, McpTaskState::Completed);
        assert_eq!(polled.result.as_deref(), Some("ok"));
        // update uses requestId and completes.
        let updated = client
            .update_task_input(&binding, "q1", &Value::String("x".into()))
            .await
            .unwrap();
        assert_eq!(updated.state, McpTaskState::Completed);
        // cancel response carrying a direct Task object.
        let cancelled = client.cancel_task(&binding).await.unwrap();
        assert_eq!(cancelled.state, McpTaskState::Cancelled);

        let calls = rec.calls.lock().await.clone();
        assert!(calls.len() >= 3);
        for (method, header_method, header_name, meta) in &calls {
            assert_eq!(header_method, method, "Mcp-Method header must match body");
            assert_eq!(header_name, "mcp");
            assert_eq!(meta["protocolVersion"].as_str(), Some("2026-07-28"));
            assert_eq!(meta["tenantId"].as_str(), Some("team-a"));
            assert_eq!(meta["service"].as_str(), Some("checker"));
        }

        // Redirects are never followed; the bearer token never reaches /target.
        let redirect_client = HttpMcpTaskClient::new(format!("{base}/redirect"));
        assert!(redirect_client.get_task(&binding).await.is_err());
        assert_eq!(rec.target_hits.load(Ordering::SeqCst), 0);

        // Timeout is enforced.
        let slow = Rec {
            slow: true,
            ..Rec::default()
        };
        let app_slow = Router::new().route("/mcp", post(mcp)).with_state(slow);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app_slow).await;
        });
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(50))
            .build()
            .unwrap();
        let slow_client =
            HttpMcpTaskClient::new(format!("http://{slow_addr}/mcp")).with_http_client(http);
        assert!(slow_client.get_task(&binding).await.is_err());

        // 401 mapping.
        let unauth = Rec {
            unauthorized: true,
            ..Rec::default()
        };
        let app_unauth = Router::new().route("/mcp", post(mcp)).with_state(unauth);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let unauth_addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app_unauth).await;
        });
        let unauth_client = HttpMcpTaskClient::new(format!("http://{unauth_addr}/mcp"));
        let error = unauth_client.get_task(&binding).await.unwrap_err();
        assert!(error.contains("unauthorized"), "unexpected error: {error}");

        // Non-HTTPS non-loopback endpoints are rejected before any request.
        let insecure = HttpMcpTaskClient::new("http://example.invalid/mcp");
        let error = insecure.get_task(&binding).await.unwrap_err();
        assert!(error.contains("HTTPS"), "unexpected error: {error}");
        let _ = &mut binding;
    }
    fn input_required_remote() -> McpRemoteTask {
        McpRemoteTask {
            poll_interval_ms: None,
            expires_at_ms: None,
            remote_task_id: None,
            state: McpTaskState::InputRequired,
            input_requests: vec![McpInputRequest {
                request_id: "q1".to_string(),
                prompt: "which scope?".to_string(),
                schema: None,
            }],
            result: None,
            error: None,
        }
    }

    #[tokio::test]
    async fn fenced_apply_conflict_does_not_downgrade_terminal_state() {
        struct RaceClient {
            store: Arc<MemoryMcpTaskStore>,
        }
        #[async_trait]
        impl McpTaskClient for RaceClient {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(input_required_remote())
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(input_required_remote())
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                // Simulate another coordinator finishing the task and writing
                // Completed while our remote call was in flight.
                let mut latest = self.store.load("race-terminal").await.unwrap().unwrap();
                latest.state = McpTaskState::Completed;
                latest.result = Some("final result".to_string());
                latest.input_requests.clear();
                let revision = latest.revision;
                self.store.replace(revision, latest).await.unwrap();
                // Our remote response is stale: still InputRequired.
                Ok(input_required_remote())
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(RaceClient {
            store: Arc::clone(&store),
        });
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), client);
        coordinator
            .start("race-terminal", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let saved = coordinator
            .submit_input(
                "race-terminal",
                "team-a",
                "checker",
                "q1",
                &Value::String("x".into()),
            )
            .await
            .expect("terminal latest must be preserved, not downgraded");
        assert_eq!(saved.state, McpTaskState::Completed);
        assert_eq!(saved.result.as_deref(), Some("final result"));
        assert!(saved.in_flight_inputs.is_empty());
        let stored = store.load("race-terminal").await.unwrap().unwrap();
        assert_eq!(stored.state, McpTaskState::Completed);
        assert_eq!(stored.result.as_deref(), Some("final result"));
    }

    #[tokio::test]
    async fn slow_remote_input_renews_claim_beyond_ttl() {
        struct SlowInputClient {
            updates: AtomicUsize,
            started: tokio::sync::Notify,
            release: tokio::sync::Notify,
        }
        #[async_trait]
        impl McpTaskClient for SlowInputClient {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(input_required_remote())
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Ok(input_required_remote())
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                self.updates.fetch_add(1, Ordering::SeqCst);
                self.started.notify_one();
                self.release.notified().await;
                Ok(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: None,
                    state: McpTaskState::Completed,
                    input_requests: Vec::new(),
                    result: Some("done".to_string()),
                    error: None,
                })
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let store = Arc::new(MemoryMcpTaskStore::new());
        let client = Arc::new(SlowInputClient {
            updates: AtomicUsize::new(0),
            started: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
        });
        let ttl = std::time::Duration::from_millis(120);
        let first = Arc::new(
            McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client)).with_claim_ttl(ttl),
        );
        let second = Arc::new(
            McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client)).with_claim_ttl(ttl),
        );
        first
            .start("slow-claim", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let submit = {
            let first = Arc::clone(&first);
            tokio::spawn(async move {
                first
                    .submit_input(
                        "slow-claim",
                        "team-a",
                        "checker",
                        "q1",
                        &Value::String("x".into()),
                    )
                    .await
            })
        };
        // The remote update is held open by a gate, so the runner cannot
        // finish; wait until the heartbeat observably advances claimed_at_ms.
        client.started.notified().await;
        let initial = store
            .load("slow-claim")
            .await
            .unwrap()
            .unwrap()
            .in_flight_inputs
            .get("q1")
            .unwrap()
            .claimed_at_ms;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let current = store
                .load("slow-claim")
                .await
                .unwrap()
                .unwrap()
                .in_flight_inputs
                .get("q1")
                .map(|claim| claim.claimed_at_ms)
                .unwrap_or(0);
            if current > initial {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "heartbeat did not renew the claim before deadline"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let contender = second
            .submit_input(
                "slow-claim",
                "team-a",
                "checker",
                "q1",
                &Value::String("y".into()),
            )
            .await;
        assert!(
            matches!(contender, Err(McpTaskError::InProgress(_))),
            "renewed claim must block takeover: {contender:?}"
        );
        client.release.notify_one();
        let saved = submit.await.unwrap().expect("first submit succeeds");
        assert_eq!(saved.state, McpTaskState::Completed);
        assert_eq!(client.updates.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn explicit_retry_create_recovers_unknown_without_remote_id() {
        struct RecoverCreateClient {
            creates: AtomicUsize,
            query_fails: std::sync::atomic::AtomicBool,
        }
        #[async_trait]
        impl McpTaskClient for RecoverCreateClient {
            async fn create_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                self.creates.fetch_add(1, Ordering::SeqCst);
                Ok(McpRemoteTask {
                    poll_interval_ms: None,
                    expires_at_ms: None,
                    remote_task_id: Some("remote-recovered".to_string()),
                    state: McpTaskState::Running,
                    input_requests: Vec::new(),
                    result: None,
                    error: None,
                })
            }
            async fn get_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                if self.query_fails.load(Ordering::SeqCst) {
                    Err("not visible yet".to_string())
                } else {
                    Ok(McpRemoteTask {
                        poll_interval_ms: None,
                        expires_at_ms: None,
                        remote_task_id: Some("remote-recovered".to_string()),
                        state: McpTaskState::Running,
                        input_requests: Vec::new(),
                        result: None,
                        error: None,
                    })
                }
            }
            async fn update_task_input(
                &self,
                _: &McpTaskBinding,
                _: &str,
                _: &Value,
            ) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
            async fn cancel_task(&self, _: &McpTaskBinding) -> Result<McpRemoteTask, String> {
                Err("not used".to_string())
            }
        }
        let store = Arc::new(MemoryMcpTaskStore::new());
        let now = now_ms();
        store
            .create(McpTaskBinding {
                poll_interval_ms: None,
                expires_at_ms: None,
                task_id: "unknown-1".to_string(),
                remote_task_id: None,
                tenant: "team-a".to_string(),
                service: "checker".to_string(),
                run_id: "run-1".to_string(),
                step: 0,
                attempt: 1,
                checkpoint_ref: None,
                state: McpTaskState::Unknown,
                input_requests: Vec::new(),
                answered_requests: HashSet::new(),
                input_digests: HashMap::new(),
                in_flight_inputs: HashMap::new(),
                cancel_claim: None,
                create_claim: None,
                result: None,
                error: Some("create outcome unresolved".to_string()),
                revision: 0,
                created_at_ms: now,
                updated_at_ms: now,
            })
            .await
            .unwrap();
        let client = Arc::new(RecoverCreateClient {
            creates: AtomicUsize::new(0),
            query_fails: std::sync::atomic::AtomicBool::new(true),
        });
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        // Normal start keeps Unknown (does not blindly recreate).
        let started = coordinator
            .start("unknown-1", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(started.state, McpTaskState::Unknown);
        assert_eq!(client.creates.load(Ordering::SeqCst), 0);
        // Explicit host retry queries, then performs the idempotent create.
        let retried = coordinator
            .retry_create("unknown-1", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        assert_eq!(retried.state, McpTaskState::Running);
        assert_eq!(retried.remote_task_id.as_deref(), Some("remote-recovered"));
        assert_eq!(client.creates.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn sse_parser_handles_multiline_data_and_event_ids() {
        let text = ": ping\nid: evt-1\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\ndata: \"id\":7,\"result\":{\"ok\":true}}\n\n";
        let parsed = SseRpc::default()
            .read(text.as_bytes(), 7, false)
            .unwrap()
            .unwrap();
        assert_eq!(parsed["result"]["ok"], serde_json::json!(true));
        let string_id = "data: {\"jsonrpc\":\"2.0\",\"id\":\"9\",\"result\":{\"v\":1}}\n\n";
        let parsed = SseRpc::default()
            .read(string_id.as_bytes(), 9, true)
            .unwrap()
            .unwrap();
        assert_eq!(parsed["result"]["v"], serde_json::json!(1));
    }

    #[test]
    fn sse_frames_survive_byte_splits_and_ignore_unrelated_responses() {
        let frames = concat!(
            ": heartbeat\r\n\r\n",
            "data: {\"id\":7,\"method\":\"ping\"}\r\r",
            "data: {\"id\":42,\"result\":false}\n\n",
            "data: {\"id\":\"7\",\"result\":false}\r\n\r\n",
            "data: {\"id\":7,\r\ndata: \"result\":\"café\"}\r\n\r",
        )
        .as_bytes();
        let mut rpc = SseRpc::default();
        for n in 0..frames.len() {
            assert!(rpc.read(&frames[..n], 7, false).unwrap().is_none());
        }
        assert_eq!(
            rpc.read(frames, 7, false).unwrap().unwrap()["result"],
            "café"
        );
    }

    #[tokio::test]
    async fn start_completes_before_sse_eof_while_another_task_is_locked() {
        use axum::{body::Body, http::header, routing::post, Json, Router};
        use futures_util::stream;
        use std::{convert::Infallible, time::Duration};

        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = HttpMcpTaskClient::new(format!("http://{}", socket.local_addr().unwrap()))
            .with_create_tool("check", serde_json::json!({}));
        let server = tokio::spawn(async move {
            let app = Router::new().route(
                "/",
                post(|Json(req): Json<Value>| async move {
                    let reply = serde_json::json!({
                        "id":req["id"], "jsonrpc":"2.0",
                        "result":{"resultType":"task","task":{"taskId":"A","status":"working"}}
                    });
                    let chunks = stream::iter([
                        Ok::<_, Infallible>(format!("data: {reply}\n")),
                        Ok("\n".to_owned()),
                    ])
                    .chain(stream::pending());
                    (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(chunks),
                    )
                }),
            );
            axum::serve(socket, app).await.unwrap();
        });
        let coordinator =
            McpTaskCoordinator::new(Arc::new(MemoryMcpTaskStore::new()), Arc::new(client));
        let _busy = coordinator.lock_task("busy").await;
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            coordinator.start("local", "org", "svc", "run", 0),
        )
        .await;
        server.abort();
        assert_eq!(
            result.expect("must not wait for EOF").unwrap().remote_id(),
            "A"
        );
    }

    #[test]
    fn task_parser_unwraps_task_result_wrappers() {
        let wrapped = serde_json::json!({
            "resultType": "task",
            "task": {
                "taskId": "remote-7",
                "status": "input_required",
                "inputRequests": [{"requestId": "q1", "prompt": "scope?"}]
            }
        });
        let remote = remote_task_from_value(&wrapped, true).unwrap();
        assert_eq!(remote.remote_task_id.as_deref(), Some("remote-7"));
        assert_eq!(remote.state, McpTaskState::InputRequired);
        assert_eq!(remote.input_requests[0].request_id, "q1");

        let nested =
            serde_json::json!({"task": {"id": "remote-8", "status": {"state": "completed"}}});
        let remote = remote_task_from_value(&nested, true).unwrap();
        assert_eq!(remote.remote_task_id.as_deref(), Some("remote-8"));
        assert_eq!(remote.state, McpTaskState::Completed);
    }

    #[tokio::test]
    async fn http_client_rejects_oversized_response_body() {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
            let big = "x".repeat(MAX_MCP_TASK_RESPONSE_BYTES + 64);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                big.len(),
                big
            );
            let _ = sock.write_all(response.as_bytes()).await;
        });
        let client = HttpMcpTaskClient::new(format!("http://{addr}/mcp")).with_legacy_wire();
        let binding = McpTaskBinding {
            poll_interval_ms: None,
            expires_at_ms: None,
            task_id: "t".to_string(),
            remote_task_id: None,
            tenant: "team-a".to_string(),
            service: "svc".to_string(),
            run_id: "r".to_string(),
            step: 0,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Running,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
            input_digests: HashMap::new(),
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
            create_claim: None,
            result: None,
            error: None,
            revision: 0,
            created_at_ms: 0,
            updated_at_ms: 0,
        };
        let error = client.get_task(&binding).await.unwrap_err();
        assert!(error.contains("exceeds"), "unexpected error: {error}");
        server.await.unwrap();
    }
    #[tokio::test]
    async fn fenced_terminal_conflict_preserves_answered_and_clears_claim() {
        let store = Arc::new(ConflictOnceStore {
            inner: MemoryMcpTaskStore::new(),
            conflict_next_replace: std::sync::atomic::AtomicBool::new(false),
        });
        let client = Arc::new(MockClient::new());
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-term", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let mut with_claim = store.load("task-term").await.unwrap().unwrap();
        with_claim.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "mine".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = with_claim.revision;
        store.replace(revision, with_claim).await.unwrap();
        let seeded = store.load("task-term").await.unwrap().unwrap();
        let stale = seeded.clone();

        // Another coordinator finishes the task while our input claim is active.
        let mut terminal = seeded;
        terminal.state = McpTaskState::Completed;
        terminal.result = Some("done".to_string());
        store.replace(terminal.revision, terminal).await.unwrap();
        store.conflict_next_replace.store(true, Ordering::SeqCst);

        let remote = McpRemoteTask {
            poll_interval_ms: None,
            expires_at_ms: None,
            remote_task_id: None,
            state: McpTaskState::InputRequired,
            input_requests: stale.input_requests.clone(),
            result: None,
            error: None,
        };
        let saved = coordinator
            .apply_remote_fenced(stale, remote, Some(("q1", "mine")), None, None)
            .await
            .unwrap();
        assert_eq!(saved.state, McpTaskState::Completed);
        assert_eq!(saved.result.as_deref(), Some("done"));
        assert!(saved.answered_requests.contains("q1"));
        assert!(!saved.in_flight_inputs.contains_key("q1"));
    }

    struct FailingGetClient {
        inner: MockClient,
    }

    #[async_trait]
    impl McpTaskClient for FailingGetClient {
        async fn create_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.inner.create_task(binding).await
        }
        async fn get_task(&self, _binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            Err("remote unavailable".to_string())
        }
        async fn update_task_input(
            &self,
            binding: &McpTaskBinding,
            request_id: &str,
            value: &Value,
        ) -> Result<McpRemoteTask, String> {
            self.inner
                .update_task_input(binding, request_id, value)
                .await
        }
        async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
            self.inner.cancel_task(binding).await
        }
    }

    #[tokio::test]
    async fn fenced_conflict_requery_failure_marks_claim_failed() {
        let store = Arc::new(ConflictOnceStore {
            inner: MemoryMcpTaskStore::new(),
            conflict_next_replace: std::sync::atomic::AtomicBool::new(false),
        });
        let client = Arc::new(FailingGetClient {
            inner: MockClient::new(),
        });
        let coordinator = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client));
        coordinator
            .start("task-requery", "team-a", "checker", "run-1", 0)
            .await
            .unwrap();
        let mut with_claim = store.load("task-requery").await.unwrap().unwrap();
        with_claim.in_flight_inputs.insert(
            "q1".to_string(),
            McpInFlightClaim {
                claim_id: "mine".to_string(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        let revision = with_claim.revision;
        store.replace(revision, with_claim).await.unwrap();
        let seeded = store.load("task-requery").await.unwrap().unwrap();
        let stale = seeded.clone();

        // Latest durable record changes its remote-visible state while our CAS
        // races; re-querying the remote then fails.
        let mut latest = seeded;
        latest.state = McpTaskState::Running;
        store.replace(latest.revision, latest).await.unwrap();
        store.conflict_next_replace.store(true, Ordering::SeqCst);
        let remote = McpRemoteTask {
            poll_interval_ms: None,
            expires_at_ms: None,
            remote_task_id: None,
            state: McpTaskState::Completed,
            input_requests: Vec::new(),
            result: Some("done".to_string()),
            error: None,
        };
        let error = coordinator
            .apply_remote_fenced(stale, remote, Some(("q1", "mine")), None, None)
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        let saved = store.load("task-requery").await.unwrap().unwrap();
        assert!(saved
            .in_flight_inputs
            .get("q1")
            .is_some_and(|claim| claim.failed));
        assert_eq!(saved.state, McpTaskState::Running);
    }
}

#[cfg(test)]
mod response_identity_tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use serde_json::json;

    #[tokio::test]
    async fn acknowledged_input_settles_without_replacing_a_newer_schedule() {
        let coordinator = fixture("strict").await;
        let mut claimed = coordinator
            .start("k", "org", "svc", "run", 0)
            .await
            .unwrap();
        claimed.in_flight_inputs.insert(
            "q".into(),
            McpInFlightClaim {
                claim_id: "claim".into(),
                claimed_at_ms: now_ms(),
                failed: false,
            },
        );
        coordinator
            .store
            .replace(claimed.revision, claimed)
            .await
            .unwrap();
        let before = coordinator.get("k", "org", "svc").await.unwrap().unwrap();
        let ack = acknowledged(&before, Some("q"));
        let mut fresh = before.clone();
        fresh.poll_interval_ms = Some(60_000);
        fresh.expires_at_ms = Some(now_ms() + 3_600_000);
        let deadline = fresh.expires_at_ms;
        coordinator
            .store
            .replace(fresh.revision, fresh)
            .await
            .unwrap();
        let saved = coordinator
            .apply_remote_fenced(before, ack, Some(("q", "claim")), None, None)
            .await
            .unwrap();
        assert!(saved.answered_requests.contains("q"));
        assert!(!saved.in_flight_inputs.contains_key("q"));
        assert_eq!(saved.poll_interval_ms, Some(60_000));
        assert_eq!(saved.expires_at_ms, deadline);
    }

    #[tokio::test]
    async fn delayed_refresh_cannot_roll_back_a_new_schedule() {
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::Notify;
        use tokio::time::{timeout, Duration};
        // Vary each field independently as well as both at once. The late
        // response has exactly the same state, task ID and result payload.
        for (interval, ttl) in [
            (60_000u64, 3_600_000u64),
            (60_000, 120_000),
            (200, 3_600_000),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let calls = Arc::new(AtomicUsize::new(0));
            let early = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let peer = {
                let calls = calls.clone();
                let early = early.clone();
                let release = release.clone();
                move |Json(req): Json<Value>| {
                    let calls = calls.clone();
                    let early = early.clone();
                    let release = release.clone();
                    async move {
                        let n = calls.fetch_add(1, Ordering::SeqCst);
                        if n == 1 {
                            early.notify_one();
                            release.notified().await;
                        }
                        let task = json!({
                            "taskId":"A", "status":"working","createdAt":"2026-12-29T22:00:00Z",
                            "ttlMs": if n<2 {120_000} else {ttl},
                            "pollIntervalMs": if n<2 {200} else {interval}
                        });
                        let result = if n == 0 {
                            json!({"resultType":"task","task":task})
                        } else {
                            task
                        };
                        Json(json!({"jsonrpc":"2.0","id":req["id"],"result":result}))
                    }
                }
            };
            let server = tokio::spawn(async move {
                axum::serve(listener, Router::new().route("/", post(peer)))
                    .await
                    .unwrap()
            });
            let tmp = tempfile::tempdir().unwrap();
            let coord = || {
                McpTaskCoordinator::new(
                    Arc::new(FileMcpTaskStore::new(tmp.path()).unwrap()),
                    Arc::new(HttpMcpTaskClient::new(&url).with_create_tool("check", json!({}))),
                )
            };
            let a = coord();
            let b = coord();
            let initial = a.start("k", "org", "svc", "run", 0).await.unwrap();
            let slow = tokio::spawn(async move { a.refresh("k", "org", "svc").await.unwrap() });
            timeout(Duration::from_secs(10), early.notified())
                .await
                .unwrap();
            let winner = b.refresh("k", "org", "svc").await.unwrap();
            release.notify_one();
            let returned = timeout(Duration::from_secs(10), slow)
                .await
                .unwrap()
                .unwrap();
            let reopened = coord().get("k", "org", "svc").await.unwrap().unwrap();
            assert_eq!(winner.poll_interval_ms, Some(interval));
            assert_eq!(
                winner.expires_at_ms.unwrap(),
                initial.expires_at_ms.unwrap() - 120_000 + ttl
            );
            for snapshot in [returned, reopened] {
                assert_eq!(snapshot.revision, winner.revision);
                assert_eq!(snapshot.poll_interval_ms, winner.poll_interval_ms);
                assert_eq!(snapshot.expires_at_ms, winner.expires_at_ms);
                assert_eq!(snapshot.updated_at_ms, winner.updated_at_ms);
            }
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            server.abort();
        }
    }

    async fn endpoint(Json(r): Json<Value>) -> Json<Value> {
        let result = match r["method"].as_str().unwrap() {
            "tools/call" => match r["params"]["name"].as_str().unwrap() {
                "legacy" => {
                    json!({"content":[],"structuredContent":{"id":"A","status":{"state":"working"}}})
                }
                "error" => {
                    json!({"content":[],"isError":true,"structuredContent":{"id":"A","status":{"state":"working"}}})
                }
                _ => {
                    json!({"resultType":"task","task":{"taskId":"A","status":"input_required","inputRequests":{"q":{"method":"elicitation/create","params":{"message":"approve?","requestedSchema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}}})
                }
            },
            "tasks/update" => json!({"resultType":"complete","taskId":"B"}),
            "tasks/cancel" if r["params"].get("id").is_some() => {
                json!({"id":"B","status":{"state":"cancelled"}})
            }
            "tasks/cancel" => json!({"resultType":"complete","taskId":"B"}),
            "tasks/get" => json!({"taskId":"A","status":"working"}),
            _ => panic!("unexpected request"),
        };
        Json(json!({"jsonrpc":"2.0","id":r["id"],"result":result}))
    }
    async fn fixture(tool: &str) -> McpTaskCoordinator<MemoryMcpTaskStore, HttpMcpTaskClient> {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(socket, Router::new().route("/", post(endpoint)))
                .await
                .unwrap()
        });
        let client = HttpMcpTaskClient::new(url).with_create_tool(tool, json!({}));
        let client = if tool == "strict" {
            client
        } else {
            client.with_legacy_wire()
        };
        McpTaskCoordinator::new(Arc::new(MemoryMcpTaskStore::new()), Arc::new(client))
    }
    #[tokio::test]
    async fn cancellation_never_retargets_the_binding() {
        for mode in ["strict", "legacy"] {
            let c = fixture(mode).await;
            let original = c.start("k", "org", "svc", "run", 0).await.unwrap();
            assert_eq!(original.remote_id(), "A");
            assert!(matches!(
                c.cancel("k", "org", "svc").await,
                Err(McpTaskError::Client(_))
            ));
            let saved = c.get("k", "org", "svc").await.unwrap().unwrap();
            assert_eq!(saved.remote_id(), "A");
            assert_ne!(saved.state, McpTaskState::Cancelled);
            let refreshed = c.refresh("k", "org", "svc").await.unwrap();
            assert_eq!(refreshed.remote_id(), "A");
            assert_eq!(refreshed.state, McpTaskState::Running);
        }
    }
    #[tokio::test]
    async fn legacy_error_cannot_become_live_handle() {
        let c = fixture("error").await;
        let b = c.start("k", "org", "svc", "run", 0).await.unwrap();
        assert_eq!(b.state, McpTaskState::Failed);
        assert!(b.remote_task_id.is_none());
    }
    #[tokio::test]
    async fn conflicting_ack_cannot_consume_question() {
        let c = fixture("strict").await;
        let b = c.start("k", "org", "svc", "run", 0).await.unwrap();
        assert_eq!(b.state, McpTaskState::InputRequired);
        let result = c
            .submit_input(
                "k",
                "org",
                "svc",
                "q",
                &json!({"action":"accept","content":{"ok":true}}),
            )
            .await;
        assert!(matches!(result, Err(McpTaskError::Client(_))));
        let b = c.get("k", "org", "svc").await.unwrap().unwrap();
        assert_eq!(b.remote_id(), "A");
        assert!(b.in_flight_inputs["q"].failed);
        assert!(!b.answered_requests.contains("q"));
    }
}
