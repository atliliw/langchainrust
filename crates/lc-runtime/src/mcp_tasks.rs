//! Durable bindings for MCP Tasks and mid-flight input (0.37.0 F02).
//!
//! A task binding keeps the server identity, tenant, remote task id and local
//! step/attempt so a restarted process can resume polling and answer
//! `input_required` requests without creating the remote task twice. Input
//! request ids are deduplicated before any `tasks/update` call.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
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

/// Durable local binding for one remote MCP task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTaskBinding {
    /// Remote task id (also the stable create idempotency key).
    pub task_id: String,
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

/// Remote task snapshot returned by a client adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpRemoteTask {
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
pub struct McpTaskCoordinator<S: McpTaskStore, C: McpTaskClient> {
    store: Arc<S>,
    client: Arc<C>,
    operation_lock: Mutex<()>,
}

impl<S: McpTaskStore, C: McpTaskClient> McpTaskCoordinator<S, C> {
    /// Creates a coordinator.
    pub fn new(store: Arc<S>, client: Arc<C>) -> Self {
        Self {
            store,
            client,
            operation_lock: Mutex::new(()),
        }
    }

    /// Binds and creates a remote task, or resumes the existing binding.
    ///
    /// A binding that already exists for the same tenant/service/run is never
    /// created again; the remote task is polled instead.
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
            return self.check_existing_owner(existing, task_id, tenant, service, run_id, step);
        }
        let now = now_ms();
        let binding = McpTaskBinding {
            task_id: task_id.to_string(),
            tenant: tenant.to_string(),
            service: service.to_string(),
            run_id: run_id.to_string(),
            step,
            attempt: 1,
            checkpoint_ref: None,
            state: McpTaskState::Queued,
            input_requests: Vec::new(),
            answered_requests: HashSet::new(),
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
                return self.check_existing_owner(existing, task_id, tenant, service, run_id, step);
            }
            Err(error) => return Err(error),
        }
        match self.client.create_task(&binding).await {
            Ok(remote) => self.apply_remote(binding, remote).await,
            Err(message) => {
                // The remote task may exist even though the response was lost.
                // Keep the stable task id; a later refresh must verify it.
                let saved = self
                    .mutate_binding(task_id, |current| {
                        if !current.state.is_terminal() {
                            current.state = McpTaskState::Unknown;
                            current.error = Some(message.clone());
                        }
                    })
                    .await?;
                Ok(saved)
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
        if !binding
            .input_requests
            .iter()
            .any(|request| request.request_id == request_id)
        {
            return Err(McpTaskError::UnknownRequest(request_id.to_string()));
        }
        // A previous update failed ambiguously (the remote may have accepted
        // it before the response was lost). Reconcile against the remote state
        // before sending `tasks/update` again.
        if binding.error.is_some() {
            match self.client.get_task(&binding).await {
                Ok(remote) => {
                    let refreshed = self.apply_remote(binding.clone(), remote).await?;
                    let still_pending = refreshed.state == McpTaskState::InputRequired
                        && refreshed
                            .input_requests
                            .iter()
                            .any(|request| request.request_id == request_id);
                    if !still_pending {
                        let saved = self
                            .mutate_binding(task_id, |current| {
                                current.answered_requests.insert(request_id.to_string());
                                current.error = None;
                            })
                            .await?;
                        return Ok(saved);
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
        match self
            .client
            .update_task_input(&binding, request_id, value)
            .await
        {
            Ok(remote) => {
                let mut next = binding;
                next.answered_requests.insert(request_id.to_string());
                next.error = None;
                self.apply_remote(next, remote).await
            }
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

    /// Requests remote cancellation.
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
        // Persist an uncertain cancellation intent before the remote call so
        // a crash after acceptance cannot look like the cancel never happened.
        let pending = self
            .mutate_binding(task_id, |current| {
                if !current.state.is_terminal() {
                    current.state = McpTaskState::Unknown;
                    current.error =
                        Some("cancellation requested; outcome not yet confirmed".to_string());
                }
            })
            .await?;
        if pending.state.is_terminal() {
            return Ok(pending);
        }
        match self.client.cancel_task(&pending).await {
            Ok(remote) => self.apply_remote(pending, remote).await,
            Err(message) => {
                // Cancellation is not confirmed: stay Unknown (never pretend
                // the remote operation was cancelled).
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

    /// Loads the latest binding, applies `mutate`, and replaces it with CAS
    /// retry. Re-applying `mutate` to the latest revision preserves fields
    /// written by concurrent coordinators (for example `answered_requests`).
    async fn mutate_binding<F>(
        &self,
        task_id: &str,
        mut mutate: F,
    ) -> Result<McpTaskBinding, McpTaskError>
    where
        F: FnMut(&mut McpTaskBinding) + Send,
    {
        const MAX_CAS_ATTEMPTS: usize = 4;
        let mut attempts = 0usize;
        loop {
            let mut binding = self
                .store
                .load(task_id)
                .await?
                .ok_or_else(|| McpTaskError::NotFound(task_id.to_string()))?;
            mutate(&mut binding);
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
        const MAX_CAS_ATTEMPTS: usize = 4;
        let mut attempts = 0usize;
        loop {
            binding.state = remote.state;
            binding.input_requests = remote.input_requests.clone();
            binding.result = remote.result.clone();
            binding.error = remote.error.clone();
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
                    let mut merged = latest;
                    merged
                        .answered_requests
                        .extend(candidate.answered_requests.into_iter());
                    binding = merged;
                    attempts += 1;
                }
                Err(error) => return Err(error),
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
                state: Mutex::new(McpRemoteTask {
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
}
