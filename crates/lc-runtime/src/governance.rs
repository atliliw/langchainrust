//! Dynamic approvals, execution permissions and credential isolation (0.37.0 F04).
//!
//! Approvals bind tenant, subject, action, parameter digest, resource/policy
//! versions and expiry. Consumption is bound to a stable operation id so a
//! duplicate click or retry returns the original state instead of approving a
//! second side effect. Credentials are never persisted: the broker stores only
//! opaque references and asks a host resolver for a short-lived secret at the
//! moment of use.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// Approval lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalState {
    /// Waiting for a decision.
    Pending,
    /// Approved but not consumed by an operation yet.
    Approved,
    /// Denied by the approver.
    Denied,
    /// The approval's lease expired before use.
    Expired,
    /// The resource or policy version changed after approval.
    Invalidated,
    /// Consumed by one operation id.
    Consumed,
}

/// Decision recorded on an approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalVerdict {
    /// Approve.
    Allow,
    /// Deny.
    Deny,
}

/// Approval snapshot bound to one concrete action and resource version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalSnapshot {
    /// Unique approval id.
    pub approval_id: String,
    /// Tenant/owner.
    pub tenant: String,
    /// Subject requesting the action.
    pub subject: String,
    /// Owning run, when the host associates the approval with one task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Tool/action name.
    pub action: String,
    /// Normalized argument digest. Changing arguments invalidates the approval.
    pub params_hash: String,
    /// Resource identity (for example a path or remote resource id).
    pub resource_id: String,
    /// Resource version at approval time.
    pub resource_version: String,
    /// Policy version at approval time.
    pub policy_version: String,
    /// Operation id this approval is intended for.
    pub operation_id: String,
    /// Expiry (Unix ms).
    pub expires_at_ms: u64,
    /// Current state.
    pub state: ApprovalState,
    /// Recorded verdict, when decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<ApprovalVerdict>,
    /// Approver identity, when decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
    /// Operation id that consumed the approval, when consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_by_operation_id: Option<String>,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
    /// Optimistic-concurrency revision.
    pub revision: u64,
}

/// Current facts checked when consuming an approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalContext {
    /// Tenant performing the action.
    pub tenant: String,
    /// Subject performing the action.
    pub subject: String,
    /// Action/tool name.
    pub action: String,
    /// Current normalized argument digest.
    pub params_hash: String,
    /// Current resource id.
    pub resource_id: String,
    /// Current resource version.
    pub resource_version: String,
    /// Current policy version.
    pub policy_version: String,
    /// Now (Unix ms).
    pub now_ms: u64,
    /// Run that owns this operation, when the snapshot is bound to a run.
    pub run_id: Option<String>,
}

/// Approval errors.
#[derive(Debug, thiserror::Error)]
pub enum ApprovalError {
    /// Store failure.
    #[error("approval store: {0}")]
    Store(String),
    /// Approval not found.
    #[error("approval not found: {0}")]
    NotFound(String),
    /// Revision conflict.
    #[error("approval conflict: {0}")]
    Conflict(String),
    /// The approval is no longer valid for this request.
    #[error("approval invalid: {0}")]
    Invalid(String),
    /// The approval expired.
    #[error("approval '{0}' expired")]
    Expired(String),
    /// The approval was already consumed by another operation.
    #[error("approval '{approval_id}' was consumed by operation '{operation_id}'")]
    AlreadyConsumed {
        /// Approval id.
        approval_id: String,
        /// Operation that consumed it.
        operation_id: String,
    },
    /// The approval has not been approved yet.
    #[error("approval '{0}' is not approved")]
    NotApproved(String),
}

/// Persistence contract for approval snapshots.
#[async_trait]
pub trait ApprovalStore: Send + Sync {
    /// Loads one approval.
    async fn load(&self, approval_id: &str) -> Result<Option<ApprovalSnapshot>, ApprovalError>;
    /// Creates a new approval.
    async fn create(&self, snapshot: ApprovalSnapshot) -> Result<(), ApprovalError>;
    /// Replaces an approval when its revision matches.
    async fn replace(
        &self,
        expected_revision: u64,
        snapshot: ApprovalSnapshot,
    ) -> Result<(), ApprovalError>;
    /// Lists all approvals.
    async fn list(&self) -> Result<Vec<ApprovalSnapshot>, ApprovalError>;
}

/// Process-local approval store.
#[derive(Default)]
pub struct MemoryApprovalStore {
    records: Mutex<HashMap<String, ApprovalSnapshot>>,
}

impl MemoryApprovalStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl ApprovalStore for MemoryApprovalStore {
    async fn load(&self, approval_id: &str) -> Result<Option<ApprovalSnapshot>, ApprovalError> {
        Ok(self.records.lock().await.get(approval_id).cloned())
    }

    async fn create(&self, snapshot: ApprovalSnapshot) -> Result<(), ApprovalError> {
        let mut records = self.records.lock().await;
        if records.contains_key(&snapshot.approval_id) {
            return Err(ApprovalError::Conflict(format!(
                "approval '{}' already exists",
                snapshot.approval_id
            )));
        }
        records.insert(snapshot.approval_id.clone(), snapshot);
        Ok(())
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut snapshot: ApprovalSnapshot,
    ) -> Result<(), ApprovalError> {
        let mut records = self.records.lock().await;
        let Some(existing) = records.get_mut(&snapshot.approval_id) else {
            return Err(ApprovalError::NotFound(snapshot.approval_id));
        };
        if existing.revision != expected_revision {
            return Err(ApprovalError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        snapshot.revision = expected_revision + 1;
        *existing = snapshot;
        Ok(())
    }

    async fn list(&self) -> Result<Vec<ApprovalSnapshot>, ApprovalError> {
        Ok(self.records.lock().await.values().cloned().collect())
    }
}

/// Single-machine file store for approvals.
#[derive(Debug, Clone)]
pub struct FileApprovalStore {
    dir: Arc<PathBuf>,
    lock: Arc<Mutex<()>>,
}

impl FileApprovalStore {
    /// Opens or creates the directory.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ApprovalError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| ApprovalError::Store(format!("create {}: {error}", dir.display())))?;
        Ok(Self {
            dir: Arc::new(dir),
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn path(&self, approval_id: &str) -> Result<PathBuf, ApprovalError> {
        if approval_id.is_empty()
            || !approval_id
                .chars()
                .all(|character| character.is_ascii_alphanumeric() || "-_.".contains(character))
        {
            return Err(ApprovalError::Store(format!(
                "invalid approval id: {approval_id:?}"
            )));
        }
        Ok(self.dir.join(format!("{approval_id}.json")))
    }

    fn read_path(path: &Path) -> Result<ApprovalSnapshot, ApprovalError> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(ApprovalError::NotFound(path.display().to_string()));
            }
            Err(error) => {
                return Err(ApprovalError::Store(format!(
                    "read approval {}: {error}",
                    path.display()
                )));
            }
        };
        serde_json::from_slice(&bytes).map_err(|error| {
            ApprovalError::Store(format!("invalid approval file {}: {error}", path.display()))
        })
    }

    fn write_path(path: &Path, snapshot: &ApprovalSnapshot) -> Result<(), ApprovalError> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let tmp = path.with_file_name(format!(".{name}.{}.{stamp}.tmp", std::process::id()));
        let bytes = serde_json::to_vec_pretty(snapshot)
            .map_err(|error| ApprovalError::Store(error.to_string()))?;
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)
                .map_err(|error| ApprovalError::Store(error.to_string()))?;
            file.write_all(&bytes)
                .map_err(|error| ApprovalError::Store(error.to_string()))?;
            file.sync_all()
                .map_err(|error| ApprovalError::Store(error.to_string()))?;
        }
        std::fs::rename(&tmp, path).map_err(|error| ApprovalError::Store(error.to_string()))
    }
}

#[async_trait]
impl ApprovalStore for FileApprovalStore {
    async fn load(&self, approval_id: &str) -> Result<Option<ApprovalSnapshot>, ApprovalError> {
        let _guard = self.lock.lock().await;
        let path = self.path(approval_id)?;
        if !path.exists() {
            return Ok(None);
        }
        match Self::read_path(&path) {
            Ok(record) => Ok(Some(record)),
            Err(ApprovalError::NotFound(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    async fn create(&self, snapshot: ApprovalSnapshot) -> Result<(), ApprovalError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&snapshot.approval_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(ApprovalError::Store)?;
        if path.exists() {
            return Err(ApprovalError::Conflict(format!(
                "approval '{}' already exists",
                snapshot.approval_id
            )));
        }
        Self::write_path(&path, &snapshot)
    }

    async fn replace(
        &self,
        expected_revision: u64,
        mut snapshot: ApprovalSnapshot,
    ) -> Result<(), ApprovalError> {
        let _guard = self.lock.lock().await;
        let path = self.path(&snapshot.approval_id)?;
        let _file_guard = crate::file_lock::acquire(&path)
            .await
            .map_err(ApprovalError::Store)?;
        if !path.exists() {
            return Err(ApprovalError::NotFound(snapshot.approval_id));
        }
        let existing = Self::read_path(&path)?;
        if existing.revision != expected_revision {
            return Err(ApprovalError::Conflict(format!(
                "expected revision {expected_revision}, found {}",
                existing.revision
            )));
        }
        snapshot.revision = expected_revision + 1;
        Self::write_path(&path, &snapshot)
    }

    async fn list(&self) -> Result<Vec<ApprovalSnapshot>, ApprovalError> {
        let _guard = self.lock.lock().await;
        let entries = match std::fs::read_dir(self.dir.as_ref()) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(ApprovalError::Store(error.to_string())),
        };
        let mut records = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
                match Self::read_path(&path) {
                    Ok(record) => records.push(record),
                    // A file removed between read_dir and read is skipped; a
                    // corrupt file reports its path instead of failing blindly.
                    Err(ApprovalError::NotFound(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(records)
    }
}

/// Dynamic approval manager with version/expiry checks and operation binding.
pub struct DynamicApprovals<S: ApprovalStore + ?Sized> {
    store: Arc<S>,
}

impl<S: ApprovalStore + ?Sized> DynamicApprovals<S> {
    /// Creates a manager over a store.
    pub fn new(store: Arc<S>) -> Self {
        Self { store }
    }

    /// Persists a pending approval snapshot.
    pub async fn request(
        &self,
        mut snapshot: ApprovalSnapshot,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        let now = now_ms();
        snapshot.state = ApprovalState::Pending;
        snapshot.verdict = None;
        snapshot.decided_by = None;
        snapshot.consumed_by_operation_id = None;
        snapshot.revision = 0;
        snapshot.created_at_ms = now;
        snapshot.updated_at_ms = now;
        self.store.create(snapshot.clone()).await?;
        Ok(snapshot)
    }

    /// Records a human decision. Only a pending, unexpired approval can be
    /// decided; a duplicate decision returns a conflict instead of changing it.
    ///
    /// This compatibility entry point does not filter by tenant; multi-tenant
    /// hosts should use [`Self::decide_for_tenant`].
    pub async fn decide(
        &self,
        approval_id: &str,
        verdict: ApprovalVerdict,
        actor: &str,
        now_ms: u64,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        self.decide_scoped(None, approval_id, verdict, actor, now_ms)
            .await
    }

    /// Records a decision for an approval that must belong to `tenant`.
    ///
    /// A missing approval and an approval owned by another tenant both return
    /// `NotFound`, so cross-tenant probes do not learn whether the id exists.
    pub async fn decide_for_tenant(
        &self,
        tenant: &str,
        approval_id: &str,
        verdict: ApprovalVerdict,
        actor: &str,
        now_ms: u64,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        self.decide_scoped(Some(tenant), approval_id, verdict, actor, now_ms)
            .await
    }

    async fn decide_scoped(
        &self,
        tenant: Option<&str>,
        approval_id: &str,
        verdict: ApprovalVerdict,
        actor: &str,
        now_ms: u64,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        if actor.trim().is_empty() {
            return Err(ApprovalError::Invalid(
                "approver actor must not be empty".to_string(),
            ));
        }
        let mut record = self
            .store
            .load(approval_id)
            .await?
            .ok_or_else(|| ApprovalError::NotFound(approval_id.to_string()))?;
        if let Some(tenant) = tenant {
            if record.tenant != tenant {
                return Err(ApprovalError::NotFound(approval_id.to_string()));
            }
        }
        if record.state == ApprovalState::Pending && record.expires_at_ms <= now_ms {
            record.state = ApprovalState::Expired;
            record.updated_at_ms = now_ms;
            let revision = record.revision;
            self.store.replace(revision, record).await?;
            return Err(ApprovalError::Expired(approval_id.to_string()));
        }
        if record.state != ApprovalState::Pending {
            return Err(ApprovalError::Conflict(format!(
                "approval '{approval_id}' is {:?}",
                record.state
            )));
        }
        record.verdict = Some(verdict);
        record.decided_by = Some(actor.to_string());
        record.state = match verdict {
            ApprovalVerdict::Allow => ApprovalState::Approved,
            ApprovalVerdict::Deny => ApprovalState::Denied,
        };
        record.updated_at_ms = now_ms;
        let revision = record.revision;
        self.store.replace(revision, record.clone()).await?;
        record.revision += 1;
        Ok(record)
    }

    /// Consumes an approval for one operation after re-checking every binding.
    ///
    /// Re-using the same operation id is idempotent and returns the consumed
    /// record; another operation id is rejected. Concurrent consumption of the
    /// same operation id retries after a CAS conflict and still returns the
    /// consumed record idempotently.
    pub async fn authorize_operation(
        &self,
        approval_id: &str,
        operation_id: &str,
        context: &ApprovalContext,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        const MAX_CAS_ATTEMPTS: usize = 5;
        for attempt in 0..MAX_CAS_ATTEMPTS {
            let mut record = self
                .store
                .load(approval_id)
                .await?
                .ok_or_else(|| ApprovalError::NotFound(approval_id.to_string()))?;

            let identity_matches = record.tenant == context.tenant
                && record.subject == context.subject
                && record.action == context.action
                && record.params_hash == context.params_hash
                && record.resource_id == context.resource_id
                && record.operation_id == operation_id;
            let versions_match = record.resource_version == context.resource_version
                && record.policy_version == context.policy_version;
            let run_matches = match &record.run_id {
                Some(expected) => context.run_id.as_deref() == Some(expected.as_str()),
                None => true,
            };

            if record.state == ApprovalState::Consumed {
                // Validate the full binding before revealing whether the
                // approval has expired, so a different tenant/subject or
                // run/operation cannot probe the expiry state of an approval.
                return match record.consumed_by_operation_id.as_deref() {
                    Some(same) if same == operation_id => {
                        // Replays are idempotent only for the exact binding that
                        // consumed the approval. A different tenant, subject,
                        // argument digest, resource, version or run must never
                        // receive the old success.
                        if !identity_matches || !versions_match || !run_matches {
                            Err(ApprovalError::Invalid(
                                "consumed approval does not match tenant/subject/action/parameters/resource/version/policy/run/operation"
                                    .to_string(),
                            ))
                        } else if record.expires_at_ms <= context.now_ms {
                            Err(ApprovalError::Expired(approval_id.to_string()))
                        } else {
                            Ok(record)
                        }
                    }
                    Some(other) => Err(ApprovalError::AlreadyConsumed {
                        approval_id: approval_id.to_string(),
                        operation_id: other.to_string(),
                    }),
                    None => Err(ApprovalError::Invalid(
                        "consumed approval has no operation id".to_string(),
                    )),
                };
            }
            if record.state != ApprovalState::Approved {
                return Err(if record.state == ApprovalState::Pending {
                    ApprovalError::NotApproved(approval_id.to_string())
                } else {
                    ApprovalError::Invalid(format!(
                        "approval '{approval_id}' is {:?}",
                        record.state
                    ))
                });
            }
            if record.expires_at_ms <= context.now_ms {
                record.state = ApprovalState::Expired;
                record.updated_at_ms = context.now_ms;
                let revision = record.revision;
                match self.store.replace(revision, record).await {
                    Ok(()) => return Err(ApprovalError::Expired(approval_id.to_string())),
                    Err(ApprovalError::Conflict(_)) if attempt + 1 < MAX_CAS_ATTEMPTS => continue,
                    Err(error) => return Err(error),
                }
            }
            if !identity_matches || !run_matches {
                return Err(ApprovalError::Invalid(
                    "approval does not match tenant/subject/action/parameters/resource/run/operation"
                        .to_string(),
                ));
            }
            if !versions_match {
                record.state = ApprovalState::Invalidated;
                record.updated_at_ms = context.now_ms;
                let revision = record.revision;
                match self.store.replace(revision, record).await {
                    Ok(()) => {
                        return Err(ApprovalError::Invalid(
                            "resource or policy version changed after approval".to_string(),
                        ))
                    }
                    Err(ApprovalError::Conflict(_)) if attempt + 1 < MAX_CAS_ATTEMPTS => continue,
                    Err(error) => return Err(error),
                }
            }
            record.state = ApprovalState::Consumed;
            record.consumed_by_operation_id = Some(operation_id.to_string());
            record.updated_at_ms = context.now_ms;
            let revision = record.revision;
            match self.store.replace(revision, record.clone()).await {
                Ok(()) => {
                    record.revision += 1;
                    return Ok(record);
                }
                Err(ApprovalError::Conflict(_)) if attempt + 1 < MAX_CAS_ATTEMPTS => continue,
                Err(error) => return Err(error),
            }
        }
        Err(ApprovalError::Conflict(format!(
            "approval '{approval_id}' changed concurrently; retry authorization"
        )))
    }

    /// Invalidates all pending/approved snapshots whose resource version no
    /// longer matches the current one.
    ///
    /// Each record is updated with a bounded CAS retry loop so one concurrent
    /// writer does not abort invalidation of the remaining approvals.
    pub async fn invalidate_resource(
        &self,
        tenant: &str,
        resource_id: &str,
        current_version: &str,
        now_ms: u64,
    ) -> Result<usize, ApprovalError> {
        const MAX_CAS_ATTEMPTS: usize = 4;
        let mut count = 0usize;
        let candidates = self.store.list().await?;
        for candidate in candidates {
            if candidate.tenant != tenant
                || candidate.resource_id != resource_id
                || !matches!(
                    candidate.state,
                    ApprovalState::Pending | ApprovalState::Approved
                )
                || candidate.resource_version == current_version
            {
                continue;
            }
            for attempt in 0..MAX_CAS_ATTEMPTS {
                let Some(mut current) = self.store.load(&candidate.approval_id).await? else {
                    break;
                };
                if current.tenant != tenant
                    || current.resource_id != resource_id
                    || !matches!(
                        current.state,
                        ApprovalState::Pending | ApprovalState::Approved
                    )
                    || current.resource_version == current_version
                {
                    break;
                }
                current.state = ApprovalState::Invalidated;
                current.updated_at_ms = now_ms;
                let revision = current.revision;
                match self.store.replace(revision, current).await {
                    Ok(()) => {
                        count += 1;
                        break;
                    }
                    Err(ApprovalError::Conflict(_)) if attempt + 1 < MAX_CAS_ATTEMPTS => continue,
                    Err(ApprovalError::Conflict(detail)) => {
                        return Err(ApprovalError::Conflict(format!(
                            "invalidated {count} approval(s) before concurrent conflict: {detail}"
                        )))
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(count)
    }

    /// Loads a snapshot visible to `tenant`; other tenants are reported as
    /// missing so cross-tenant probes do not reveal record existence.
    pub async fn get_for_tenant(
        &self,
        tenant: &str,
        approval_id: &str,
    ) -> Result<Option<ApprovalSnapshot>, ApprovalError> {
        Ok(self
            .store
            .load(approval_id)
            .await?
            .filter(|record| record.tenant == tenant))
    }

    /// Loads a snapshot.
    pub async fn get(&self, approval_id: &str) -> Result<Option<ApprovalSnapshot>, ApprovalError> {
        self.store.load(approval_id).await
    }
}

/// Execution permission scope for tools, paths, network, scripts and self-modify.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionPolicy {
    allowed_tools: HashSet<String>,
    allowed_roots: Vec<PathBuf>,
    allow_network: bool,
    allow_scripts: bool,
    allow_self_modify: bool,
}

impl ExecutionPolicy {
    /// Deny-all policy: no tools, paths, network, scripts or self-modification.
    pub fn deny_all() -> Self {
        Self::default()
    }

    /// Allows one tool name.
    pub fn allow_tool(mut self, name: impl Into<String>) -> Self {
        self.allowed_tools.insert(name.into());
        self
    }

    /// Allows file access under one root directory.
    pub fn allow_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.allowed_roots.push(root.into());
        self
    }

    /// Allows network egress.
    pub fn allow_network(mut self) -> Self {
        self.allow_network = true;
        self
    }

    /// Allows script execution (still requires an isolation capability at the
    /// execution boundary).
    pub fn allow_scripts(mut self) -> Self {
        self.allow_scripts = true;
        self
    }

    /// Allows tool actions that modify the agent's own configuration.
    pub fn allow_self_modify(mut self) -> Self {
        self.allow_self_modify = true;
        self
    }

    /// Checks whether a tool is allowed.
    pub fn authorize_tool(&self, name: &str) -> Result<(), String> {
        if self.allowed_tools.contains(name) {
            Ok(())
        } else {
            Err(format!(
                "tool '{name}' is not allowed by the execution policy"
            ))
        }
    }

    /// Checks whether a path stays inside an allowed root.
    ///
    /// Allowed roots and the target (or its nearest existing ancestor) are
    /// canonicalized before comparison, so a symlink inside an allowed root
    /// cannot be used to escape it. `..` components are rejected before any
    /// filesystem access. A policy with no resolvable root fails closed.
    pub fn authorize_path(&self, path: &Path) -> Result<(), String> {
        if path
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(format!(
                "path '{}' contains '..' and is rejected",
                path.display()
            ));
        }
        let candidate = resolve_canonical(path)
            .map_err(|error| format!("cannot resolve path '{}': {error}", path.display()))?;
        let mut canonical_roots = Vec::new();
        for root in &self.allowed_roots {
            if let Ok(canonical) = resolve_canonical(root) {
                canonical_roots.push(canonical);
            }
        }
        if canonical_roots.is_empty() {
            return Err(format!(
                "path '{}' cannot be authorized: no resolvable allowed root is configured",
                path.display()
            ));
        }
        if canonical_roots
            .iter()
            .any(|root| candidate.starts_with(root))
        {
            Ok(())
        } else {
            Err(format!(
                "path '{}' resolves outside the allowed roots",
                path.display()
            ))
        }
    }

    /// Checks network permission.
    pub fn authorize_network(&self) -> Result<(), String> {
        if self.allow_network {
            Ok(())
        } else {
            Err("network access is not allowed by the execution policy".to_string())
        }
    }

    /// Checks script permission. `sandboxed` must be true; policy alone never
    /// turns a bare process into an OS sandbox.
    pub fn authorize_scripts(&self, sandboxed: bool) -> Result<(), String> {
        if !self.allow_scripts {
            return Err("script execution is not allowed by the execution policy".to_string());
        }
        if !sandboxed {
            return Err(
                "script execution requires an isolation capability; a plain process is not a sandbox"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Checks self-modification permission.
    pub fn authorize_self_modify(&self) -> Result<(), String> {
        if self.allow_self_modify {
            Ok(())
        } else {
            Err("self-modification is not allowed by the execution policy".to_string())
        }
    }

    /// Intersects a parent policy with a delegated sub-task policy.
    ///
    /// Capabilities must be allowed by both sides; a sub-task can only narrow
    /// the parent's permissions.
    pub fn intersect(&self, delegated: &ExecutionPolicy) -> ExecutionPolicy {
        let allowed_tools = self
            .allowed_tools
            .intersection(&delegated.allowed_tools)
            .cloned()
            .collect();
        // Canonicalize both sides before intersecting roots so a delegated
        // root that is a symlink to a directory outside the parent root is
        // rejected instead of enlarging the parent policy. Unresolvable roots
        // are dropped (fail-closed).
        let parent_canonical: Vec<PathBuf> = self
            .allowed_roots
            .iter()
            .filter_map(|root| resolve_canonical(root).ok())
            .collect();
        let allowed_roots = delegated
            .allowed_roots
            .iter()
            .filter(|other| {
                if other
                    .components()
                    .any(|component| matches!(component, Component::ParentDir))
                {
                    return false;
                }
                match resolve_canonical(other) {
                    Ok(canonical) => parent_canonical
                        .iter()
                        .any(|parent| canonical.starts_with(parent)),
                    Err(_) => false,
                }
            })
            .cloned()
            .collect();
        ExecutionPolicy {
            allowed_tools,
            allowed_roots,
            allow_network: self.allow_network && delegated.allow_network,
            allow_scripts: self.allow_scripts && delegated.allow_scripts,
            allow_self_modify: self.allow_self_modify && delegated.allow_self_modify,
        }
    }
}

fn path_entry_exists(path: &Path) -> bool {
    // `Path::exists` follows symlinks and returns false for a broken link.
    // Treat the link itself as present so a later `canonicalize` failure is
    // rejected instead of silently treating the path as a fresh file.
    std::fs::symlink_metadata(path).is_ok()
}

/// Resolves a path to a canonical absolute path, including nonexistent tails.
///
/// Existing paths are canonicalized directly (following symlinks). For paths
/// that do not exist yet, the nearest existing ancestor is canonicalized and
/// the remaining normal components are appended, so a symlinked ancestor
/// inside an allowed root still resolves to its real location. Broken symlinks
/// and `..` components are rejected.
fn resolve_canonical(path: &Path) -> Result<PathBuf, String> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!("path '{}' contains '..'", path.display()));
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| format!("cannot read current directory: {error}"))?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(format!("path '{}' contains '..'", path.display()));
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    if path_entry_exists(&normalized) {
        return normalized
            .canonicalize()
            .map_err(|error| format!("cannot resolve '{}': {error}", normalized.display()));
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut current = normalized.as_path();
    loop {
        if path_entry_exists(current) {
            let mut resolved = current
                .canonicalize()
                .map_err(|error| format!("cannot resolve '{}': {error}", current.display()))?;
            for part in tail.iter().rev() {
                resolved.push(part);
            }
            return Ok(resolved);
        }
        let Some(parent) = current.parent() else {
            return Err(format!(
                "cannot resolve an existing ancestor of '{}'",
                normalized.display()
            ));
        };
        if let Some(name) = current.file_name() {
            tail.push(name.to_os_string());
        }
        current = parent;
    }
}

/// Opaque credential reference persisted in records/logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialReference {
    /// Opaque reference id.
    pub id: String,
    /// Optional tenant that owns this reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    /// Optional owner/subject that owns this reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// Target service this reference is scoped to.
    pub service: String,
    /// Allowed scopes.
    pub scopes: Vec<String>,
    /// Optional expiry (Unix ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    /// Human-readable label; never a secret.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Secret returned by a host resolver. `Debug` never prints the secret.
#[derive(Clone)]
pub struct ResolvedCredential {
    /// Opaque reference id.
    pub reference_id: String,
    /// Short-lived secret value.
    pub secret: String,
    /// Expiry (Unix ms), when the resolver returns one.
    pub expires_at_ms: Option<u64>,
}

impl std::fmt::Debug for ResolvedCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolvedCredential")
            .field("reference_id", &self.reference_id)
            .field("secret", &"[REDACTED]")
            .field("expires_at_ms", &self.expires_at_ms)
            .finish()
    }
}

impl ResolvedCredential {
    /// Whether the credential is expired at `now_ms`.
    pub fn is_expired(&self, now_ms: u64) -> bool {
        self.expires_at_ms.is_some_and(|expires| expires <= now_ms)
    }
}

/// Host credential resolver (OAuth exchange, API-key lookup, vault read).
#[async_trait]
pub trait CredentialResolver: Send + Sync {
    /// Exchanges/reads a short-lived secret for one operation.
    async fn resolve(
        &self,
        reference: &CredentialReference,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, String>;
}

/// Credential errors.
#[derive(Debug, thiserror::Error)]
pub enum CredentialError {
    /// Reference not registered or not scoped to this service/scope.
    #[error("credential reference rejected: {0}")]
    Rejected(String),
    /// Reference or resolved credential is expired.
    #[error("credential expired: {0}")]
    Expired(String),
    /// Host resolver failed.
    #[error("credential resolver: {0}")]
    Resolver(String),
}

/// Credential broker: stores only references, resolves short-lived secrets on
/// demand and never serializes secrets.
pub struct CredentialBroker<R: CredentialResolver> {
    resolver: Arc<R>,
    references: Mutex<HashMap<String, CredentialReference>>,
}

impl<R: CredentialResolver> CredentialBroker<R> {
    /// Creates an empty broker over a host resolver.
    pub fn new(resolver: Arc<R>) -> Self {
        Self {
            resolver,
            references: Mutex::new(HashMap::new()),
        }
    }

    /// Registers an opaque reference; the secret itself is never stored.
    pub async fn register(&self, reference: CredentialReference) {
        self.references
            .lock()
            .await
            .insert(reference.id.clone(), reference);
    }

    /// Resolves a secret for one operation after checking service, scope and
    /// expiry. The reference is re-read from the broker; callers should
    /// re-authorize after resume before calling this.
    ///
    /// Compatibility entry point for unscoped (legacy) references. Scoped
    /// references (with `tenant_id`/`owner`) require
    /// [`Self::resolve_for_operation_for_tenant`].
    pub async fn resolve_for_operation(
        &self,
        reference_id: &str,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, CredentialError> {
        self.resolve_scoped(
            reference_id,
            None,
            target_service,
            operation_id,
            required_scope,
            now_ms,
        )
        .await
    }

    /// Resolves a secret for one operation after verifying that the reference
    /// (when scoped) belongs to `tenant_id`/`subject`.
    #[allow(clippy::too_many_arguments)]
    pub async fn resolve_for_operation_for_tenant(
        &self,
        reference_id: &str,
        tenant_id: &str,
        subject: &str,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, CredentialError> {
        self.resolve_scoped(
            reference_id,
            Some((tenant_id, subject)),
            target_service,
            operation_id,
            required_scope,
            now_ms,
        )
        .await
    }

    async fn resolve_scoped(
        &self,
        reference_id: &str,
        scope: Option<(&str, &str)>,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, CredentialError> {
        let reference = self
            .references
            .lock()
            .await
            .get(reference_id)
            .cloned()
            .ok_or_else(|| {
                CredentialError::Rejected(format!("unknown reference '{reference_id}'"))
            })?;
        match scope {
            Some((tenant_id, subject)) => {
                if reference
                    .tenant_id
                    .as_deref()
                    .is_some_and(|owner_tenant| owner_tenant != tenant_id)
                {
                    return Err(CredentialError::Rejected(format!(
                        "reference '{reference_id}' belongs to another tenant"
                    )));
                }
                if reference
                    .owner
                    .as_deref()
                    .is_some_and(|owner| owner != subject)
                {
                    return Err(CredentialError::Rejected(format!(
                        "reference '{reference_id}' belongs to another owner"
                    )));
                }
            }
            None => {
                if reference.tenant_id.is_some() || reference.owner.is_some() {
                    return Err(CredentialError::Rejected(format!(
                        "reference '{reference_id}' requires tenant/owner scoped resolution"
                    )));
                }
            }
        }
        if reference.service != target_service {
            return Err(CredentialError::Rejected(format!(
                "reference '{reference_id}' is scoped to '{}', not '{target_service}'",
                reference.service
            )));
        }
        if !reference.scopes.iter().any(|scope| scope == required_scope) {
            return Err(CredentialError::Rejected(format!(
                "reference '{reference_id}' does not allow scope '{required_scope}'"
            )));
        }
        if reference
            .expires_at_ms
            .is_some_and(|expires| expires <= now_ms)
        {
            return Err(CredentialError::Expired(reference_id.to_string()));
        }
        let resolved = self
            .resolver
            .resolve(
                &reference,
                target_service,
                operation_id,
                required_scope,
                now_ms,
            )
            .await
            .map_err(CredentialError::Resolver)?;
        if resolved.reference_id != reference_id {
            return Err(CredentialError::Rejected(format!(
                "resolver returned credential for reference '{}', expected '{reference_id}'",
                resolved.reference_id
            )));
        }
        if resolved.secret.trim().is_empty() {
            return Err(CredentialError::Rejected(format!(
                "resolver returned an empty secret for reference '{reference_id}'"
            )));
        }
        if resolved.is_expired(now_ms) {
            return Err(CredentialError::Expired(reference_id.to_string()));
        }
        Ok(resolved)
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

    fn snapshot(id: &str, expires_at_ms: u64) -> ApprovalSnapshot {
        ApprovalSnapshot {
            approval_id: id.to_string(),
            tenant: "team-a".to_string(),
            subject: "user-1".to_string(),
            run_id: Some("run-1".to_string()),
            action: "publish_report".to_string(),
            params_hash: "params-a".to_string(),
            resource_id: "report-a".to_string(),
            resource_version: "v1".to_string(),
            policy_version: "p1".to_string(),
            operation_id: "op-1".to_string(),
            expires_at_ms,
            state: ApprovalState::Pending,
            verdict: None,
            decided_by: None,
            consumed_by_operation_id: None,
            created_at_ms: 0,
            updated_at_ms: 0,
            revision: 0,
        }
    }

    fn context(now: u64) -> ApprovalContext {
        ApprovalContext {
            tenant: "team-a".to_string(),
            subject: "user-1".to_string(),
            action: "publish_report".to_string(),
            params_hash: "params-a".to_string(),
            resource_id: "report-a".to_string(),
            resource_version: "v1".to_string(),
            policy_version: "p1".to_string(),
            now_ms: now,
            run_id: Some("run-1".to_string()),
        }
    }

    #[tokio::test]
    async fn approval_is_consumed_once_and_duplicate_operation_is_idempotent() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals.request(snapshot("ap-1", 10_000)).await.unwrap();
        approvals
            .decide("ap-1", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        let first = approvals
            .authorize_operation("ap-1", "op-1", &context(200))
            .await
            .unwrap();
        assert_eq!(first.state, ApprovalState::Consumed);
        let again = approvals
            .authorize_operation("ap-1", "op-1", &context(201))
            .await
            .unwrap();
        assert_eq!(again.state, ApprovalState::Consumed);
        let error = approvals
            .authorize_operation("ap-1", "op-2", &context(202))
            .await
            .unwrap_err();
        assert!(matches!(error, ApprovalError::AlreadyConsumed { .. }));
    }

    #[tokio::test]
    async fn consumed_approval_replay_requires_the_same_binding_and_version() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals
            .request(snapshot("ap-replay", 10_000))
            .await
            .unwrap();
        approvals
            .decide("ap-replay", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        approvals
            .authorize_operation("ap-replay", "op-1", &context(200))
            .await
            .unwrap();

        let mut changed = context(201);
        changed.params_hash = "params-b".to_string();
        assert!(matches!(
            approvals
                .authorize_operation("ap-replay", "op-1", &changed)
                .await,
            Err(ApprovalError::Invalid(_))
        ));

        let mut changed_version = context(202);
        changed_version.resource_version = "v2".to_string();
        assert!(matches!(
            approvals
                .authorize_operation("ap-replay", "op-1", &changed_version)
                .await,
            Err(ApprovalError::Invalid(_))
        ));
    }

    #[tokio::test]
    async fn consumed_replay_checks_binding_and_run_before_expiry() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals.request(snapshot("ap-run", 10_000)).await.unwrap();
        approvals
            .decide("ap-run", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        approvals
            .authorize_operation("ap-run", "op-1", &context(200))
            .await
            .unwrap();

        // Wrong run after expiry must be rejected as invalid, not reveal expiry.
        let mut wrong_run_expired = context(20_000);
        wrong_run_expired.run_id = Some("run-2".to_string());
        assert!(matches!(
            approvals
                .authorize_operation("ap-run", "op-1", &wrong_run_expired)
                .await,
            Err(ApprovalError::Invalid(_))
        ));
        // Missing run id also does not match a run-bound snapshot.
        let mut missing_run = context(20_000);
        missing_run.run_id = None;
        assert!(matches!(
            approvals
                .authorize_operation("ap-run", "op-1", &missing_run)
                .await,
            Err(ApprovalError::Invalid(_))
        ));
        // Exact same binding now expired is idempotently rejected as expired.
        assert!(matches!(
            approvals
                .authorize_operation("ap-run", "op-1", &context(20_000))
                .await,
            Err(ApprovalError::Expired(_))
        ));

        // First consumption also enforces run binding and leaves the snapshot
        // unconsumed on mismatch.
        approvals
            .request(snapshot("ap-run-2", 10_000))
            .await
            .unwrap();
        approvals
            .decide("ap-run-2", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        let mut wrong_run = context(200);
        wrong_run.run_id = Some("run-2".to_string());
        assert!(matches!(
            approvals
                .authorize_operation("ap-run-2", "op-1", &wrong_run)
                .await,
            Err(ApprovalError::Invalid(_))
        ));
        assert_eq!(
            approvals.get("ap-run-2").await.unwrap().unwrap().state,
            ApprovalState::Approved
        );
    }

    #[tokio::test]
    async fn resource_version_change_invalidates_approval() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals.request(snapshot("ap-2", 10_000)).await.unwrap();
        approvals
            .decide("ap-2", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        let mut changed = context(200);
        changed.resource_version = "v2".to_string();
        let error = approvals
            .authorize_operation("ap-2", "op-1", &changed)
            .await
            .unwrap_err();
        assert!(matches!(error, ApprovalError::Invalid(_)));
        let record = approvals.get("ap-2").await.unwrap().unwrap();
        assert_eq!(record.state, ApprovalState::Invalidated);
        // A pending approval for an old resource version is also invalidated.
        let mut old = snapshot("ap-3", 10_000);
        old.operation_id = "op-3".to_string();
        approvals.request(old).await.unwrap();
        let count = approvals
            .invalidate_resource("team-a", "report-a", "v3", 300)
            .await
            .unwrap();
        assert_eq!(count, 1);
        let record = approvals.get("ap-3").await.unwrap().unwrap();
        assert_eq!(record.state, ApprovalState::Invalidated);
    }

    #[tokio::test]
    async fn expired_or_mismatched_approval_is_rejected() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals.request(snapshot("ap-4", 100)).await.unwrap();
        let error = approvals
            .decide("ap-4", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap_err();
        assert!(matches!(error, ApprovalError::Expired(_)));
        approvals.request(snapshot("ap-5", 10_000)).await.unwrap();
        approvals
            .decide("ap-5", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        let mut wrong_params = context(200);
        wrong_params.params_hash = "params-b".to_string();
        let error = approvals
            .authorize_operation("ap-5", "op-1", &wrong_params)
            .await
            .unwrap_err();
        assert!(matches!(error, ApprovalError::Invalid(_)));
    }

    #[test]
    fn execution_policy_intersects_and_rejects_path_escape() {
        let parent = ExecutionPolicy::deny_all()
            .allow_tool("read")
            .allow_tool("write")
            .allow_root("/workspace")
            .allow_network()
            .allow_scripts();
        let delegated = ExecutionPolicy::deny_all()
            .allow_tool("read")
            .allow_root("/workspace/sub")
            .allow_scripts();
        let effective = parent.intersect(&delegated);
        assert!(effective.authorize_tool("read").is_ok());
        assert!(effective.authorize_tool("write").is_err());
        assert!(effective
            .authorize_path(Path::new("/workspace/sub/file"))
            .is_ok());
        assert!(effective
            .authorize_path(Path::new("/workspace/other"))
            .is_err());
        assert!(effective.authorize_network().is_err());
        // Scripts allowed, but a bare process is not an OS sandbox.
        assert!(effective.authorize_scripts(false).is_err());
        assert!(effective.authorize_scripts(true).is_ok());
        assert!(effective
            .authorize_path(Path::new("/workspace/sub/../escape"))
            .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn execution_policy_rejects_nonexistent_target_through_symlinked_parent() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let link = root.path().join("link");
        std::os::unix::fs::symlink(outside.path(), &link).unwrap();
        let broken = root.path().join("broken");
        std::os::unix::fs::symlink(outside.path().join("missing.txt"), &broken).unwrap();
        let policy = ExecutionPolicy::deny_all().allow_root(root.path());
        assert!(policy.authorize_path(&root.path().join("ok.txt")).is_ok());
        assert!(policy.authorize_path(&link.join("escape.txt")).is_err());
        assert!(policy.authorize_path(&broken).is_err());
        assert!(policy.authorize_path(&broken.join("escape.txt")).is_err());
    }

    #[derive(Default)]
    struct MockResolver {
        calls: AtomicUsize,
        secret: String,
    }

    #[async_trait]
    impl CredentialResolver for MockResolver {
        async fn resolve(
            &self,
            reference: &CredentialReference,
            _: &str,
            operation_id: &str,
            _: &str,
            _: u64,
        ) -> Result<ResolvedCredential, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ResolvedCredential {
                reference_id: reference.id.clone(),
                secret: format!("{}:{operation_id}", self.secret),
                expires_at_ms: Some(10_000),
            })
        }
    }

    #[tokio::test]
    async fn credential_broker_checks_scope_and_redacts_debug_output() {
        let secret = "UNIQUE-TEST-SECRET-9f3c".to_string();
        let resolver = Arc::new(MockResolver {
            calls: AtomicUsize::new(0),
            secret: secret.clone(),
        });
        let broker = CredentialBroker::new(Arc::clone(&resolver));
        broker
            .register(CredentialReference {
                id: "ref-1".to_string(),
                tenant_id: None,
                owner: None,
                service: "checker".to_string(),
                scopes: vec!["read".to_string()],
                expires_at_ms: Some(10_000),
                description: Some("checker token".to_string()),
            })
            .await;
        let resolved = broker
            .resolve_for_operation("ref-1", "checker", "op-1", "read", 100)
            .await
            .unwrap();
        assert!(resolved.secret.contains(&secret));
        assert!(!format!("{resolved:?}").contains(&secret));
        assert!(broker
            .resolve_for_operation("ref-1", "other-service", "op-1", "read", 100)
            .await
            .is_err());
        assert!(broker
            .resolve_for_operation("ref-1", "checker", "op-1", "write", 100)
            .await
            .is_err());
        assert!(broker
            .resolve_for_operation("ref-1", "checker", "op-1", "read", 20_000)
            .await
            .is_err());
        assert_eq!(resolver.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn file_approval_store_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FileApprovalStore::new(dir.path()).unwrap());
        let approvals = DynamicApprovals::new(store);
        approvals
            .request(snapshot("ap-file", 10_000))
            .await
            .unwrap();
        approvals
            .decide("ap-file", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        let reopened = DynamicApprovals::new(Arc::new(FileApprovalStore::new(dir.path()).unwrap()));
        let record = reopened.get("ap-file").await.unwrap().unwrap();
        assert_eq!(record.state, ApprovalState::Approved);
        let consumed = reopened
            .authorize_operation("ap-file", "op-1", &context(200))
            .await
            .unwrap();
        assert_eq!(consumed.state, ApprovalState::Consumed);
    }

    #[test]
    fn execution_policy_fails_closed_and_rejects_dotdot_escape() {
        let empty = ExecutionPolicy::deny_all().allow_tool("read");
        assert!(empty.authorize_path(Path::new("/workspace/file")).is_err());
        let policy = ExecutionPolicy::deny_all().allow_root("/workspace");
        assert!(policy
            .authorize_path(Path::new("/workspace/../escape"))
            .is_err());
        assert!(policy.authorize_path(Path::new("../escape")).is_err());
        // A nonexistent root still resolves lexically under its existing
        // ancestor, while paths outside it are rejected.
        let nonexistent_root = PathBuf::from("/nonexistent-root-for-policy-test");
        let scoped = ExecutionPolicy::deny_all().allow_root(&nonexistent_root);
        assert!(scoped
            .authorize_path(&nonexistent_root.join("a/b.txt"))
            .is_ok());
        assert!(scoped
            .authorize_path(Path::new("/definitely-outside-root/file"))
            .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn execution_policy_intersect_rejects_symlinked_delegated_root() {
        let parent = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let link = parent.path().join("link");
        std::os::unix::fs::symlink(outside.path(), &link).unwrap();
        let parent_policy = ExecutionPolicy::deny_all().allow_root(parent.path());
        let delegated = ExecutionPolicy::deny_all()
            .allow_root(parent.path().join("sub"))
            .allow_root(link.clone());
        let effective = parent_policy.intersect(&delegated);
        assert!(effective
            .authorize_path(&parent.path().join("sub/file.txt"))
            .is_ok());
        assert!(effective.authorize_path(&link.join("secret.txt")).is_err());
        assert!(effective
            .authorize_path(&outside.path().join("secret.txt"))
            .is_err());
    }

    #[tokio::test]
    async fn approval_reads_and_decisions_are_tenant_scoped() {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(store);
        approvals
            .request(snapshot("ap-tenant", 10_000))
            .await
            .unwrap();
        assert!(approvals
            .get_for_tenant("team-a", "ap-tenant")
            .await
            .unwrap()
            .is_some());
        assert!(approvals
            .get_for_tenant("team-b", "ap-tenant")
            .await
            .unwrap()
            .is_none());
        assert!(matches!(
            approvals
                .decide_for_tenant(
                    "team-b",
                    "ap-tenant",
                    ApprovalVerdict::Allow,
                    "intruder",
                    100
                )
                .await,
            Err(ApprovalError::NotFound(_))
        ));
        assert!(matches!(
            approvals
                .decide_for_tenant("team-a", "ap-tenant", ApprovalVerdict::Allow, "  ", 100)
                .await,
            Err(ApprovalError::Invalid(_))
        ));
        let decided = approvals
            .decide_for_tenant(
                "team-a",
                "ap-tenant",
                ApprovalVerdict::Allow,
                "approver",
                100,
            )
            .await
            .unwrap();
        assert_eq!(decided.state, ApprovalState::Approved);
    }

    struct ConflictOnceStore {
        inner: MemoryApprovalStore,
        conflict_next: std::sync::atomic::AtomicBool,
    }

    impl ConflictOnceStore {
        fn new() -> Self {
            Self {
                inner: MemoryApprovalStore::new(),
                conflict_next: std::sync::atomic::AtomicBool::new(false),
            }
        }

        fn arm(&self) {
            self.conflict_next.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl ApprovalStore for ConflictOnceStore {
        async fn load(&self, approval_id: &str) -> Result<Option<ApprovalSnapshot>, ApprovalError> {
            self.inner.load(approval_id).await
        }
        async fn create(&self, snapshot: ApprovalSnapshot) -> Result<(), ApprovalError> {
            self.inner.create(snapshot).await
        }
        async fn replace(
            &self,
            expected_revision: u64,
            snapshot: ApprovalSnapshot,
        ) -> Result<(), ApprovalError> {
            if self.conflict_next.swap(false, Ordering::SeqCst) {
                return Err(ApprovalError::Conflict(
                    "simulated concurrent write".to_string(),
                ));
            }
            self.inner.replace(expected_revision, snapshot).await
        }
        async fn list(&self) -> Result<Vec<ApprovalSnapshot>, ApprovalError> {
            self.inner.list().await
        }
    }

    #[tokio::test]
    async fn concurrent_same_operation_authorization_retries_and_is_idempotent() {
        let store = Arc::new(ConflictOnceStore::new());
        let approvals = DynamicApprovals::new(Arc::clone(&store));
        approvals.request(snapshot("ap-cas", 10_000)).await.unwrap();
        approvals
            .decide("ap-cas", ApprovalVerdict::Allow, "approver", 100)
            .await
            .unwrap();
        store.arm();
        let consumed = approvals
            .authorize_operation("ap-cas", "op-1", &context(200))
            .await
            .unwrap();
        assert_eq!(consumed.state, ApprovalState::Consumed);
        let again = approvals
            .authorize_operation("ap-cas", "op-1", &context(201))
            .await
            .unwrap();
        assert_eq!(again.state, ApprovalState::Consumed);
        let other = approvals
            .authorize_operation("ap-cas", "op-2", &context(202))
            .await
            .unwrap_err();
        assert!(matches!(other, ApprovalError::AlreadyConsumed { .. }));
    }

    #[tokio::test]
    async fn invalidate_resource_retries_cas_conflicts() {
        let store = Arc::new(ConflictOnceStore::new());
        let approvals = DynamicApprovals::new(Arc::clone(&store));
        approvals.request(snapshot("ap-inv", 10_000)).await.unwrap();
        store.arm();
        let count = approvals
            .invalidate_resource("team-a", "report-a", "v2", 300)
            .await
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(
            approvals.get("ap-inv").await.unwrap().unwrap().state,
            ApprovalState::Invalidated
        );
    }

    struct WrongOutputResolver {
        reference_id: String,
        secret: String,
    }

    #[async_trait]
    impl CredentialResolver for WrongOutputResolver {
        async fn resolve(
            &self,
            _reference: &CredentialReference,
            _: &str,
            _: &str,
            _: &str,
            _: u64,
        ) -> Result<ResolvedCredential, String> {
            Ok(ResolvedCredential {
                reference_id: self.reference_id.clone(),
                secret: self.secret.clone(),
                expires_at_ms: Some(10_000),
            })
        }
    }

    #[tokio::test]
    async fn credential_broker_enforces_tenant_scope_and_resolver_binding() {
        let resolver = Arc::new(WrongOutputResolver {
            reference_id: "ref-1".to_string(),
            secret: "secret-value".to_string(),
        });
        let broker = CredentialBroker::new(Arc::clone(&resolver));
        broker
            .register(CredentialReference {
                id: "ref-1".to_string(),
                tenant_id: Some("team-a".to_string()),
                owner: Some("user-1".to_string()),
                service: "checker".to_string(),
                scopes: vec!["read".to_string()],
                expires_at_ms: Some(10_000),
                description: None,
            })
            .await;
        // Legacy unscoped resolution is refused for a scoped reference.
        assert!(matches!(
            broker
                .resolve_for_operation("ref-1", "checker", "op-1", "read", 100)
                .await,
            Err(CredentialError::Rejected(_))
        ));
        assert!(matches!(
            broker
                .resolve_for_operation_for_tenant(
                    "ref-1", "team-b", "user-1", "checker", "op-1", "read", 100
                )
                .await,
            Err(CredentialError::Rejected(_))
        ));
        assert!(matches!(
            broker
                .resolve_for_operation_for_tenant(
                    "ref-1", "team-a", "user-2", "checker", "op-1", "read", 100
                )
                .await,
            Err(CredentialError::Rejected(_))
        ));
        let ok = broker
            .resolve_for_operation_for_tenant(
                "ref-1", "team-a", "user-1", "checker", "op-1", "read", 100,
            )
            .await
            .unwrap();
        assert_eq!(ok.reference_id, "ref-1");

        // Resolver returning a different reference id is rejected.
        let wrong = CredentialBroker::new(Arc::new(WrongOutputResolver {
            reference_id: "ref-other".to_string(),
            secret: "secret-value".to_string(),
        }));
        wrong
            .register(CredentialReference {
                id: "ref-1".to_string(),
                tenant_id: None,
                owner: None,
                service: "checker".to_string(),
                scopes: vec!["read".to_string()],
                expires_at_ms: Some(10_000),
                description: None,
            })
            .await;
        assert!(matches!(
            wrong
                .resolve_for_operation("ref-1", "checker", "op-1", "read", 100)
                .await,
            Err(CredentialError::Rejected(_))
        ));

        // Resolver returning an empty secret is rejected.
        let empty = CredentialBroker::new(Arc::new(WrongOutputResolver {
            reference_id: "ref-1".to_string(),
            secret: "   ".to_string(),
        }));
        empty
            .register(CredentialReference {
                id: "ref-1".to_string(),
                tenant_id: None,
                owner: None,
                service: "checker".to_string(),
                scopes: vec!["read".to_string()],
                expires_at_ms: Some(10_000),
                description: None,
            })
            .await;
        assert!(matches!(
            empty
                .resolve_for_operation("ref-1", "checker", "op-1", "read", 100)
                .await,
            Err(CredentialError::Rejected(_))
        ));
    }

    #[tokio::test]
    async fn file_approval_store_reports_missing_replace_and_corrupt_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileApprovalStore::new(dir.path()).unwrap();
        let mut missing = snapshot("ap-missing", 10_000);
        missing.revision = 0;
        assert!(matches!(
            store.replace(0, missing).await,
            Err(ApprovalError::NotFound(_))
        ));
        std::fs::write(dir.path().join("ap-corrupt.json"), b"{not-json").unwrap();
        let error = store.list().await.unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("ap-corrupt.json"),
            "unexpected error: {message}"
        );
    }
    #[tokio::test]
    async fn consumed_approval_replay_rejects_after_expiry() {
        use std::sync::Arc;
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(Arc::clone(&store));
        let now = 1_000u64;
        approvals
            .request(ApprovalSnapshot {
                approval_id: "ap-exp-irrelevant".to_string(),
                tenant: "t".to_string(),
                subject: "u".to_string(),
                run_id: None,
                action: "a".to_string(),
                params_hash: "h".to_string(),
                resource_id: "r".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "op-1".to_string(),
                expires_at_ms: now + 100,
                state: ApprovalState::Pending,
                verdict: None,
                decided_by: None,
                consumed_by_operation_id: None,
                created_at_ms: now,
                updated_at_ms: now,
                revision: 0,
            })
            .await
            .unwrap();
        approvals
            .decide("ap-exp-irrelevant", ApprovalVerdict::Allow, "u", now)
            .await
            .unwrap();
        let context = ApprovalContext {
            tenant: "t".to_string(),
            subject: "u".to_string(),
            action: "a".to_string(),
            params_hash: "h".to_string(),
            resource_id: "r".to_string(),
            resource_version: "v1".to_string(),
            policy_version: "p1".to_string(),
            now_ms: now + 50,
            run_id: None,
        };
        approvals
            .authorize_operation("ap-exp-irrelevant", "op-1", &context)
            .await
            .unwrap();
        let mut late = context.clone();
        late.now_ms = now + 200;
        assert!(matches!(
            approvals
                .authorize_operation("ap-exp-irrelevant", "op-1", &late)
                .await,
            Err(ApprovalError::Expired(_))
        ));
    }
}
