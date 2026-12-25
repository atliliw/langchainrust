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
    /// Input request claims currently being submitted (keyed by request id).
    #[serde(default)]
    pub in_flight_inputs: HashMap<String, McpInFlightClaim>,
    /// Cancellation claim currently being submitted, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_claim: Option<McpInFlightClaim>,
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
    /// Remote id to address in `tasks/get|update|cancel` (falls back to the
    /// local idempotency key for legacy records).
    pub fn remote_id(&self) -> &str {
        self.remote_task_id.as_deref().unwrap_or(&self.task_id)
    }
}

/// Remote task snapshot returned by a client adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpRemoteTask {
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
    /// Remote client failure.
    #[error("mcp task client: {0}")]
    Client(String),
}

/// Persistence contract for task bindings.
#[async_trait]
pub trait McpTaskStore: Send + Sync {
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
/// `cancel_claim`) written before any remote side effect; `operation_lock` is
/// only an in-process fast path.
pub struct McpTaskCoordinator<S: McpTaskStore, C: McpTaskClient> {
    store: Arc<S>,
    client: Arc<C>,
    operation_lock: Mutex<()>,
    claim_ttl_ms: u64,
    claim_counter: AtomicU64,
}

const DEFAULT_CLAIM_TTL_MS: u64 = 30_000;
const MAX_CAS_ATTEMPTS: usize = 4;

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

impl<S: McpTaskStore, C: McpTaskClient> McpTaskCoordinator<S, C> {
    /// Creates a coordinator.
    pub fn new(store: Arc<S>, client: Arc<C>) -> Self {
        Self {
            store,
            client,
            operation_lock: Mutex::new(()),
            claim_ttl_ms: DEFAULT_CLAIM_TTL_MS,
            claim_counter: AtomicU64::new(0),
        }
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

    /// Binds and creates a remote task, or resumes the existing binding.
    ///
    /// A binding that already exists for the same tenant/service/run is never
    /// created again for an active task. A crash window left `Queued` or an
    /// unverified `Unknown` without a remote id is reconciled with the remote
    /// (query, then idempotent create retry) instead of staying stuck forever.
    pub async fn start(
        &self,
        task_id: &str,
        tenant: &str,
        service: &str,
        run_id: &str,
        step: usize,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.operation_lock.lock().await;
        if let Some(existing) = self.store.load(task_id).await? {
            let existing =
                self.check_existing_owner(existing, task_id, tenant, service, run_id, step)?;
            return self.resume_existing(existing).await;
        }
        let now = now_ms();
        let binding = McpTaskBinding {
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
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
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
        self.create_or_mark_unknown(binding).await
    }

    async fn resume_existing(
        &self,
        binding: McpTaskBinding,
    ) -> Result<McpTaskBinding, McpTaskError> {
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        let needs_creation = binding.state == McpTaskState::Queued
            || (binding.state == McpTaskState::Unknown && binding.remote_task_id.is_none());
        if !needs_creation {
            return Ok(binding);
        }
        let task_id = binding.task_id.clone();
        match self.client.get_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(query_error) => match self.client.create_task(&binding).await {
                Ok(remote) => self.apply_remote(binding, remote).await,
                Err(create_error) => {
                    let message = format!(
                        "create outcome unresolved: query failed ({query_error}); create retry failed ({create_error})"
                    );
                    self.mutate_binding(&task_id, |current| {
                        if !current.state.is_terminal() {
                            current.state = McpTaskState::Unknown;
                            current.error = Some(message.clone());
                        }
                    })
                    .await
                }
            },
        }
    }

    async fn create_or_mark_unknown(
        &self,
        binding: McpTaskBinding,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let task_id = binding.task_id.clone();
        match self.client.create_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(message) => {
                // The remote task may exist even though the response was lost.
                // Keep the stable task id; a later refresh/start must verify it.
                self.mutate_binding(&task_id, |current| {
                    if !current.state.is_terminal() {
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

    /// Polls a task and applies remote state; tenant must match the binding.
    pub async fn refresh(
        &self,
        task_id: &str,
        tenant: &str,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.operation_lock.lock().await;
        let binding = self.owned(task_id, tenant).await?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        match self.client.get_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(message) => {
                let _ = self
                    .mutate_binding(task_id, |current| {
                        if !current.state.is_terminal() {
                            current.error = Some(message.clone());
                        }
                    })
                    .await?;
                Err(McpTaskError::Client(message))
            }
        }
    }

    /// Sends one input response. A duplicate request id returns the current
    /// binding without calling `tasks/update` again.
    ///
    /// Before any remote call this method claims the request id in the shared
    /// store with CAS. Only the winning coordinator may call `tasks/update`;
    /// a concurrent coordinator receives [`McpTaskError::InProgress`]. After
    /// an ambiguous response loss the claim is marked failed and a later
    /// caller reconciles with `tasks/get` before deciding whether to resend.
    pub async fn submit_input(
        &self,
        task_id: &str,
        tenant: &str,
        request_id: &str,
        value: &Value,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.operation_lock.lock().await;
        let mut binding = self.owned(task_id, tenant).await?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        if binding.answered_requests.contains(request_id) {
            return Ok(binding);
        }
        let now = now_ms();
        let ttl = self.claim_ttl_ms;

        // A claim for this exact request id means a previous attempt was made
        // (or is currently active). Do not let an unrelated historical error
        // (for example a failed cancel or refresh) mark an unsent input as
        // answered.
        if let Some(claim) = binding.in_flight_inputs.get(request_id).cloned() {
            if is_claim_active(&claim, now, ttl) {
                return Err(McpTaskError::InProgress(format!(
                    "input request '{request_id}' is already being submitted"
                )));
            }
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    if refreshed.state.is_terminal() {
                        let _ = self
                            .mutate_binding(task_id, |current| {
                                current.in_flight_inputs.remove(request_id);
                            })
                            .await;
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
                        // The previous attempt moved the task past the input
                        // request (for example Running with no open requests).
                        return self
                            .mutate_binding(task_id, |current| {
                                current.answered_requests.insert(request_id.to_string());
                                current.in_flight_inputs.remove(request_id);
                                current.error = None;
                            })
                            .await;
                    }
                    binding = refreshed;
                }
                Err(message) => {
                    let _ = self
                        .mutate_binding(task_id, |current| {
                            current.error = Some(message.clone());
                            if let Some(claim) = current.in_flight_inputs.get_mut(request_id) {
                                claim.failed = true;
                            }
                        })
                        .await?;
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
        let request_key = request_id.to_string();
        let (claimed, outcome) = self
            .mutate_binding_try(task_id, |current| {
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

        match self
            .client
            .update_task_input(&claimed, request_id, value)
            .await
        {
            Ok(remote) => {
                let mut next = claimed;
                next.answered_requests.insert(request_id.to_string());
                next.in_flight_inputs.remove(request_id);
                next.error = None;
                self.apply_remote(next, remote).await
            }
            Err(message) => {
                let _ = self
                    .mutate_binding(task_id, |current| {
                        current.error = Some(message.clone());
                        if let Some(claim) = current.in_flight_inputs.get_mut(request_id) {
                            claim.failed = true;
                        } else {
                            current.in_flight_inputs.insert(
                                request_id.to_string(),
                                McpInFlightClaim {
                                    claim_id: format!("failed:{}", now_ms()),
                                    claimed_at_ms: now_ms(),
                                    failed: true,
                                },
                            );
                        }
                    })
                    .await?;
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
    ) -> Result<McpTaskBinding, McpTaskError> {
        let _guard = self.operation_lock.lock().await;
        let binding = self.owned(task_id, tenant).await?;
        if binding.state.is_terminal() {
            return Ok(binding);
        }
        let ttl = self.claim_ttl_ms;
        if let Some(claim) = binding.cancel_claim.clone() {
            if is_claim_active(&claim, now_ms(), ttl) {
                return Err(McpTaskError::InProgress(format!(
                    "cancellation for task '{task_id}' is already in progress"
                )));
            }
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    if refreshed.state.is_terminal() {
                        return Ok(refreshed);
                    }
                }
                Err(message) => {
                    let _ = self
                        .mutate_binding(task_id, |current| {
                            current.error = Some(message.clone());
                            if let Some(claim) = current.cancel_claim.as_mut() {
                                claim.failed = true;
                            }
                        })
                        .await?;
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
                    if is_claim_active(existing, now_ms(), ttl) {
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
        match self.client.cancel_task(&pending).await {
            Ok(remote) => {
                let mut next = pending;
                next.cancel_claim = None;
                self.apply_remote(next, remote).await
            }
            Err(message) => {
                // Cancellation is not confirmed: stay Unknown (never pretend
                // the remote operation was cancelled).
                let _ = self
                    .mutate_binding(task_id, |current| {
                        if !current.state.is_terminal() {
                            current.error = Some(message.clone());
                        }
                        if let Some(claim) = current.cancel_claim.as_mut() {
                            claim.failed = true;
                        }
                    })
                    .await?;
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

    /// Loads a binding after checking its tenant.
    pub async fn get(
        &self,
        task_id: &str,
        tenant: &str,
    ) -> Result<Option<McpTaskBinding>, McpTaskError> {
        let record = self.store.load(task_id).await?;
        match record {
            Some(binding) if binding.tenant != tenant => Err(McpTaskError::Forbidden(format!(
                "task '{task_id}' belongs to another tenant"
            ))),
            other => Ok(other),
        }
    }

    async fn owned(&self, task_id: &str, tenant: &str) -> Result<McpTaskBinding, McpTaskError> {
        let binding = self
            .store
            .load(task_id)
            .await?
            .ok_or_else(|| McpTaskError::NotFound(task_id.to_string()))?;
        if binding.tenant != tenant {
            return Err(McpTaskError::Forbidden(format!(
                "task '{task_id}' belongs to another tenant"
            )));
        }
        Ok(binding)
    }

    async fn apply_remote(
        &self,
        mut binding: McpTaskBinding,
        remote: McpRemoteTask,
    ) -> Result<McpTaskBinding, McpTaskError> {
        let mut attempts = 0usize;
        let mut carried_answered: HashSet<String> = HashSet::new();
        let remote_id = remote.remote_task_id.clone();
        loop {
            binding.state = remote.state;
            binding.input_requests = remote.input_requests.clone();
            binding.result = remote.result.clone();
            binding.error = remote.error.clone();
            if remote_id.is_some() {
                binding.remote_task_id = remote_id.clone();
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
                    if latest.state.is_terminal() {
                        return Ok(latest);
                    }
                    carried_answered.extend(candidate.answered_requests.iter().cloned());
                    binding = latest;
                    attempts += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

/// Production JSON-RPC/HTTP client for the MCP Tasks extension (2026-07-28).
///
/// It targets a stateless HTTP MCP endpoint (`POST` JSON-RPC 2.0) and:
/// - creates tasks through a configured tool (`tools/call`), accepting the
///   2026-07-28 `resultType: "task"` + `task.taskId` shape and the legacy
///   `id` + `status.state` shape (a normal synchronous tool result is an error,
///   never mistaken for a task handle);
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
    create_tool: Option<String>,
    create_arguments: Value,
    request_id: AtomicU64,
}

impl HttpMcpTaskClient {
    /// Creates a client for an MCP HTTP endpoint.
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            bearer_token: None,
            http: reqwest::Client::new(),
            create_tool: None,
            create_arguments: Value::Object(Default::default()),
            request_id: AtomicU64::new(0),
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
        self
    }

    async fn rpc(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.request_id.fetch_add(1, Ordering::SeqCst) + 1;
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut request = self.http.post(&self.endpoint).json(&body);
        if let Some(token) = &self.bearer_token {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .map_err(|error| format!("MCP HTTP request failed: {error}"))?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|error| format!("MCP HTTP read failed: {error}"))?;
        if !status.is_success() {
            return Err(format!("MCP HTTP {status}: {text}"));
        }
        let value: Value = serde_json::from_str(&text)
            .map_err(|error| format!("MCP response is not JSON: {error}"))?;
        if let Some(error) = value.get("error") {
            return Err(format!("MCP error: {error}"));
        }
        value
            .get("result")
            .cloned()
            .ok_or_else(|| "MCP response has no result".to_string())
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

fn parse_input_requests(value: Option<&Value>) -> Vec<McpInputRequest> {
    let Some(items) = value.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let request_id = item
                .get("request_id")
                .or_else(|| item.get("requestId"))
                .and_then(Value::as_str)?
                .to_string();
            let prompt = item
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let schema = item
                .get("schema")
                .filter(|schema| !schema.is_null())
                .cloned();
            Some(McpInputRequest {
                request_id,
                prompt,
                schema,
            })
        })
        .collect()
}

fn remote_task_from_value(value: &Value) -> Result<McpRemoteTask, String> {
    let remote_task_id = value
        .get("id")
        .or_else(|| value.get("taskId"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let status = value.get("status");
    let state_text = status
        .and_then(|status| status.get("state"))
        .and_then(Value::as_str)
        .or_else(|| status.and_then(Value::as_str))
        .or_else(|| value.get("state").and_then(Value::as_str))
        .ok_or_else(|| "MCP task response is missing status".to_string())?;
    let input_requests = parse_input_requests(
        status
            .and_then(|status| {
                status
                    .get("inputRequests")
                    .or_else(|| status.get("input_requests"))
            })
            .or_else(|| value.get("inputRequests"))
            .or_else(|| value.get("input_requests")),
    );
    let error = status
        .and_then(|status| status.get("reason"))
        .and_then(Value::as_str)
        .or_else(|| value.get("error").and_then(Value::as_str))
        .map(str::to_string);
    let result = value
        .get("result")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .get("extensions")
                .and_then(|extensions| extensions.get("result"))
                .and_then(Value::as_str)
        })
        .map(str::to_string);
    Ok(McpRemoteTask {
        remote_task_id,
        state: parse_mcp_task_state(state_text),
        input_requests,
        result,
        error,
    })
}

#[async_trait]
impl McpTaskClient for HttpMcpTaskClient {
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
            )
            .await?;
        // 2026-07-28: resultType + task.taskId + string status.
        if result.get("resultType").and_then(Value::as_str) == Some("task") {
            let task = result
                .get("task")
                .ok_or_else(|| "task result is missing `task`".to_string())?;
            let remote_id = task
                .get("taskId")
                .and_then(Value::as_str)
                .ok_or_else(|| "task result is missing `task.taskId`".to_string())?
                .to_string();
            let status = task
                .get("status")
                .and_then(Value::as_str)
                .ok_or_else(|| "task result is missing string status".to_string())?;
            let input_requests = parse_input_requests(
                task.get("inputRequests")
                    .or_else(|| task.get("input_requests")),
            );
            return Ok(McpRemoteTask {
                remote_task_id: Some(remote_id),
                state: parse_mcp_task_state(status),
                input_requests,
                result: task
                    .get("result")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                error: None,
            });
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
        remote_task_from_value(structured)
    }

    async fn get_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
        let result = self
            .rpc(
                "tasks/get",
                serde_json::json!({ "id": binding.remote_id() }),
            )
            .await?;
        remote_task_from_value(&result)
    }

    async fn update_task_input(
        &self,
        binding: &McpTaskBinding,
        request_id: &str,
        value: &Value,
    ) -> Result<McpRemoteTask, String> {
        let result = self
            .rpc(
                "tasks/update",
                serde_json::json!({
                    "id": binding.remote_id(),
                    "inputResponses": [{
                        "request_id": request_id,
                        "value": value,
                    }],
                }),
            )
            .await?;
        remote_task_from_value(&result)
    }

    async fn cancel_task(&self, binding: &McpTaskBinding) -> Result<McpRemoteTask, String> {
        let result = self
            .rpc(
                "tasks/cancel",
                serde_json::json!({ "id": binding.remote_id() }),
            )
            .await?;
        let cancelled = result
            .get("cancelled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        match self.get_task(binding).await {
            Ok(remote) => Ok(remote),
            Err(error) => {
                if cancelled {
                    Ok(McpRemoteTask {
                        remote_task_id: Some(binding.remote_id().to_string()),
                        state: McpTaskState::Cancelled,
                        input_requests: Vec::new(),
                        result: None,
                        error: None,
                    })
                } else {
                    Err(error)
                }
            }
        }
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
            .submit_input("task-1", "team-a", "q1", &Value::String("full".into()))
            .await
            .unwrap();
        assert_eq!(answered.state, McpTaskState::Running);
        assert!(answered.answered_requests.contains("q1"));
        // Duplicate response (retry or repeat click) is idempotent.
        let duplicate = reopened
            .submit_input("task-1", "team-a", "q1", &Value::String("full".into()))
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
            .submit_input("task-fail", "team-a", "q1", &Value::String("answer".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        let saved = coordinator
            .get("task-fail", "team-a")
            .await
            .unwrap()
            .unwrap();
        assert!(!saved.answered_requests.contains("q1"));
        assert!(saved.error.is_some());

        let retried = coordinator
            .submit_input("task-fail", "team-a", "q1", &Value::String("answer".into()))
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
            coordinator.refresh("task-2", "team-b").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator.get("task-2", "team-b").await,
            Err(McpTaskError::Forbidden(_))
        ));
        assert!(matches!(
            coordinator
                .submit_input("task-2", "team-a", "wrong", &Value::Null)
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
        let refreshed = coordinator.refresh("task-3", "team-a").await.unwrap();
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
            .submit_input("task-lost", "team-a", "q1", &Value::String("scope".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        assert_eq!(client.updates.load(Ordering::SeqCst), 1);
        let saved = coordinator
            .get("task-lost", "team-a")
            .await
            .unwrap()
            .unwrap();
        assert!(!saved.answered_requests.contains("q1"));
        assert!(saved.error.is_some());

        // The remote accepted the input; reconciliation sees it is no longer
        // pending and must not send tasks/update again.
        let reconciled = coordinator
            .submit_input("task-lost", "team-a", "q1", &Value::String("scope".into()))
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
            .cancel("task-cancel", "team-a")
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::Client(_)));
        let saved = coordinator
            .get("task-cancel", "team-a")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(saved.state, McpTaskState::Unknown);
        assert!(saved
            .error
            .as_deref()
            .is_some_and(|error| error.contains("cancel response lost")));
        assert_ne!(saved.state, McpTaskState::Cancelled);

        let cancelled = coordinator.cancel("task-cancel", "team-a").await.unwrap();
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
        let cancelled = coordinator.cancel("task-cas", "team-a").await.unwrap();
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
            coordinator_a.submit_input("task-dupe", "team-a", "q1", &value),
            coordinator_b.submit_input("task-dupe", "team-a", "q1", &value),
        );
        assert!(
            matches!(first, Ok(_)) || matches!(second, Ok(_)),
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
            .get("task-dupe", "team-a")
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
            .submit_input("task-claim", "team-a", "q1", &Value::String("x".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::InProgress(_)));
        assert_eq!(client.updates.load(Ordering::SeqCst), 0);

        let stale = McpTaskCoordinator::new(Arc::clone(&store), Arc::clone(&client))
            .with_claim_ttl(std::time::Duration::ZERO);
        let answered = stale
            .submit_input("task-claim", "team-a", "q1", &Value::String("x".into()))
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
            coordinator.refresh("task-err", "team-a").await,
            Err(McpTaskError::Client(_))
        ));
        {
            let mut state = client.state.lock().await;
            state.state = McpTaskState::Completed;
            state.input_requests.clear();
        }
        let error = coordinator
            .submit_input("task-err", "team-a", "q1", &Value::String("x".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, McpTaskError::RequestNotPending(_)));
        let saved = coordinator
            .get("task-err", "team-a")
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
        coordinator.refresh("local-1", "team-a").await.unwrap();
        coordinator
            .submit_input("local-1", "team-a", "q1", &Value::String("x".into()))
            .await
            .unwrap();
        coordinator.cancel("local-1", "team-a").await.unwrap();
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
                in_flight_inputs: HashMap::new(),
                cancel_claim: None,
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
            coordinator_a.cancel("task-cancel-race", "team-a"),
            coordinator_b.cancel("task-cancel-race", "team-a"),
        );
        assert!(matches!(first, Ok(_)) || matches!(second, Ok(_)));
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
            .get("task-cancel-race", "team-a")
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
                        .and_then(|item| item.get("request_id"))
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
            .with_create_tool("start_task", serde_json::json!({"scope": "A"}));
        let now = now_ms();
        let binding = McpTaskBinding {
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
            in_flight_inputs: HashMap::new(),
            cancel_claim: None,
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
            .with_create_tool("legacy_task", serde_json::json!({}));
        let legacy = legacy_client.create_task(&binding).await.unwrap();
        assert_eq!(legacy.remote_task_id.as_deref(), Some("legacy-1"));
        assert_eq!(legacy.state, McpTaskState::Running);
        let sync_client = HttpMcpTaskClient::new(format!("http://{addr}/mcp"))
            .with_create_tool("sync_tool", serde_json::json!({}));
        assert!(sync_client.create_task(&binding).await.is_err());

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
    }
}
