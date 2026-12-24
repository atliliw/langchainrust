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
        let bytes = std::fs::read(path).map_err(|error| ApprovalError::Store(error.to_string()))?;
        serde_json::from_slice(&bytes).map_err(|error| ApprovalError::Store(error.to_string()))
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
        Self::read_path(&path).map(Some)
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
                records.push(Self::read_path(&path)?);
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
    pub async fn decide(
        &self,
        approval_id: &str,
        verdict: ApprovalVerdict,
        actor: &str,
        now_ms: u64,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
        let mut record = self
            .store
            .load(approval_id)
            .await?
            .ok_or_else(|| ApprovalError::NotFound(approval_id.to_string()))?;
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
    /// record; another operation id is rejected.
    pub async fn authorize_operation(
        &self,
        approval_id: &str,
        operation_id: &str,
        context: &ApprovalContext,
    ) -> Result<ApprovalSnapshot, ApprovalError> {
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

        if record.state == ApprovalState::Consumed {
            return match record.consumed_by_operation_id.as_deref() {
                Some(same) if same == operation_id => {
                    // Replays are idempotent only for the exact binding that
                    // consumed the approval. A different tenant, subject,
                    // argument digest, resource or version must never receive
                    // the old success.
                    if !identity_matches || !versions_match {
                        Err(ApprovalError::Invalid(
                            "consumed approval does not match tenant/subject/action/parameters/resource/version/policy/operation"
                                .to_string(),
                        ))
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
                ApprovalError::Invalid(format!("approval '{approval_id}' is {:?}", record.state))
            });
        }
        if record.expires_at_ms <= context.now_ms {
            record.state = ApprovalState::Expired;
            record.updated_at_ms = context.now_ms;
            let revision = record.revision;
            self.store.replace(revision, record).await?;
            return Err(ApprovalError::Expired(approval_id.to_string()));
        }
        if !identity_matches {
            return Err(ApprovalError::Invalid(
                "approval does not match tenant/subject/action/parameters/resource/operation"
                    .to_string(),
            ));
        }
        if !versions_match {
            record.state = ApprovalState::Invalidated;
            record.updated_at_ms = context.now_ms;
            let revision = record.revision;
            self.store.replace(revision, record).await?;
            return Err(ApprovalError::Invalid(
                "resource or policy version changed after approval".to_string(),
            ));
        }
        record.state = ApprovalState::Consumed;
        record.consumed_by_operation_id = Some(operation_id.to_string());
        record.updated_at_ms = context.now_ms;
        let revision = record.revision;
        self.store.replace(revision, record.clone()).await?;
        record.revision += 1;
        Ok(record)
    }

    /// Invalidates all pending/approved snapshots whose resource version no
    /// longer matches the current one.
    pub async fn invalidate_resource(
        &self,
        tenant: &str,
        resource_id: &str,
        current_version: &str,
        now_ms: u64,
    ) -> Result<usize, ApprovalError> {
        let mut count = 0;
        for mut record in self.store.list().await? {
            if record.tenant != tenant
                || record.resource_id != resource_id
                || !matches!(
                    record.state,
                    ApprovalState::Pending | ApprovalState::Approved
                )
                || record.resource_version == current_version
            {
                continue;
            }
            record.state = ApprovalState::Invalidated;
            record.updated_at_ms = now_ms;
            let revision = record.revision;
            self.store.replace(revision, record).await?;
            count += 1;
        }
        Ok(count)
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
    /// Symlinks are resolved when the path exists; `..` components are rejected
    /// before any filesystem access.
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
        let normalized = normalize_path(path);
        let matching_roots: Vec<&PathBuf> = self
            .allowed_roots
            .iter()
            .filter(|root| normalized.starts_with(normalize_path(root)))
            .collect();
        if matching_roots.is_empty() {
            return Err(format!(
                "path '{}' is outside the allowed roots",
                path.display()
            ));
        }

        // Resolve the nearest existing ancestor, not only an existing target:
        // `/allowed/link/new.txt` must be rejected when `link` points outside
        // the allowed root even though `new.txt` does not exist yet.
        let mut canonical_roots = Vec::new();
        for root in &matching_roots {
            let anchor = if path_entry_exists(root) {
                Some(root.as_path())
            } else {
                nearest_existing_ancestor(root)
            };
            let Some(anchor) = anchor else {
                continue;
            };
            let canonical = anchor.canonicalize().map_err(|error| {
                format!("cannot resolve allowed root '{}': {error}", root.display())
            })?;
            canonical_roots.push(canonical);
        }
        if !canonical_roots.is_empty() {
            let Some(ancestor) = nearest_existing_ancestor(path) else {
                return Err(format!(
                    "cannot resolve an existing ancestor of '{}'",
                    path.display()
                ));
            };
            let canonical = ancestor
                .canonicalize()
                .map_err(|error| format!("cannot resolve '{}': {error}", ancestor.display()))?;
            if !canonical_roots
                .iter()
                .any(|root| canonical.starts_with(root))
            {
                return Err(format!(
                    "path '{}' resolves outside the allowed roots",
                    path.display()
                ));
            }
        }
        Ok(())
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
        let allowed_roots = self
            .allowed_roots
            .iter()
            .flat_map(|root| {
                delegated
                    .allowed_roots
                    .iter()
                    .filter(move |other| normalize_path(other).starts_with(normalize_path(root)))
                    .cloned()
            })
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

fn nearest_existing_ancestor(path: &Path) -> Option<&Path> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        if path_entry_exists(candidate) {
            return Some(candidate);
        }
        current = candidate.parent();
    }
    None
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// Opaque credential reference persisted in records/logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialReference {
    /// Opaque reference id.
    pub id: String,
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
    pub async fn resolve_for_operation(
        &self,
        reference_id: &str,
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
}
