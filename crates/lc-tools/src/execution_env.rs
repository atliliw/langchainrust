//! Replaceable execution environments (0.37.0 F09).
//!
//! Task decisions are kept separate from the environment that executes them.
//! [`ExecutionEnvironment`] covers resource preparation, command execution,
//! status/reconnect, release and workspace manifests. Two implementations are
//! provided:
//!
//! - [`LocalExecutionEnvironment`]: a plain subprocess with a dedicated work
//!   directory. It is convenience, **not** an OS sandbox, and its declared
//!   capabilities say so.
//! - [`RemoteExecutionEnvironment`]: delegates to a remote service through
//!   [`RemoteEnvironmentTransport`]; [`HttpRemoteEnvironmentTransport`] is the
//!   JSON-over-HTTP adapter.
//!
//! [`EnvironmentManager`] stores session records *outside* the environment
//! (memory or a file directory), so history remains readable after the
//! environment is destroyed. Releasing is idempotent and failed releases stay
//! listed as pending cleanup; rebuilding or migrating verifies the recorded
//! workspace manifest and tool-state version before continuing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

/// Capabilities declared by an execution environment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentCapabilities {
    /// The environment provides file isolation beyond a working directory.
    pub file_isolation: bool,
    /// The environment can restrict network egress.
    pub network_control: bool,
    /// The environment enforces resource limits.
    pub resource_limits: bool,
    /// The environment can snapshot/export its workspace.
    pub snapshots: bool,
}

/// Capabilities a task requires from its execution environment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentRequirements {
    /// Requires file isolation.
    pub file_isolation: bool,
    /// Requires network egress control.
    pub network_control: bool,
    /// Requires enforced resource limits.
    pub resource_limits: bool,
    /// Requires workspace snapshots for migration.
    pub snapshots: bool,
}

impl EnvironmentRequirements {
    /// Returns the names of requirements not satisfied by it.
    pub fn missing(&self, capabilities: &EnvironmentCapabilities) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.file_isolation && !capabilities.file_isolation {
            missing.push("file_isolation");
        }
        if self.network_control && !capabilities.network_control {
            missing.push("network_control");
        }
        if self.resource_limits && !capabilities.resource_limits {
            missing.push("resource_limits");
        }
        if self.snapshots && !capabilities.snapshots {
            missing.push("snapshots");
        }
        missing
    }
}

/// Specification used to prepare an environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentSpec {
    /// Human-readable environment name.
    pub name: String,
    /// Required capabilities.
    pub requirements: EnvironmentRequirements,
}

impl EnvironmentSpec {
    /// Creates a spec with no special requirements.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            requirements: EnvironmentRequirements::default(),
        }
    }

    /// Sets the required capabilities.
    pub fn with_requirements(mut self, requirements: EnvironmentRequirements) -> Self {
        self.requirements = requirements;
        self
    }
}

/// Handle returned by preparing an environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentHandle {
    /// Environment instance id.
    pub env_id: String,
    /// Environment kind (for example `local` or `remote`).
    pub kind: String,
    /// Workspace path or remote workspace reference, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_path: Option<String>,
    /// Capabilities actually declared by this environment.
    pub capabilities: EnvironmentCapabilities,
}

/// Command executed inside an environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentCommand {
    /// Program to execute.
    pub program: String,
    /// Program arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional timeout in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

impl EnvironmentCommand {
    /// Creates a command.
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            timeout_ms: None,
        }
    }

    /// Appends an argument.
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Sets the timeout.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }
}

/// Result of one command execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Process exit code.
    pub exit_code: i32,
    /// Wall-clock execution time in milliseconds.
    pub elapsed_ms: u64,
}

/// Observed environment state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentState {
    /// Prepared and reachable.
    Ready,
    /// Released/cleaned up.
    Released,
    /// The environment cannot be reached.
    Unreachable,
    /// The environment no longer exists.
    Destroyed,
}

/// Status reported by an environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentStatus {
    /// Environment state.
    pub state: EnvironmentState,
    /// Workspace version reported by the environment, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_version: Option<String>,
    /// Tool-state version reported by the environment, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_state_version: Option<String>,
    /// Optional detail (for example why the environment is unreachable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Manifest of the workspace contents and tool state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceManifest {
    /// Digest over the sorted file map.
    pub workspace_version: String,
    /// Relative path -> content digest.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// Tool-state version, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_state_version: Option<String>,
}

impl WorkspaceManifest {
    /// Whether two manifests describe the same workspace and tool state.
    pub fn matches(&self, other: &Self) -> bool {
        self.workspace_version == other.workspace_version
            && self.files == other.files
            && self.tool_state_version == other.tool_state_version
    }
}

/// Execution environment adapter.
#[async_trait]
pub trait ExecutionEnvironment: Send + Sync {
    /// Environment kind label.
    fn kind(&self) -> &str;
    /// Capabilities declared by this environment.
    fn capabilities(&self) -> EnvironmentCapabilities;
    /// Prepares a new environment instance.
    async fn prepare(&self, spec: &EnvironmentSpec) -> Result<EnvironmentHandle, EnvironmentError>;
    /// Executes a command inside the environment.
    async fn execute(
        &self,
        handle: &EnvironmentHandle,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, EnvironmentError>;
    /// Queries current state.
    async fn status(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError>;
    /// Reconnects to an existing environment and verifies reachability.
    async fn reconnect(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError>;
    /// Releases resources. Must be safe to call repeatedly.
    async fn release(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError>;
    /// Returns the workspace manifest.
    async fn manifest(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<WorkspaceManifest, EnvironmentError>;
}

/// Errors returned by execution environment operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EnvironmentError {
    /// Local filesystem I/O failure.
    #[error("environment I/O error: {0}")]
    Io(String),
    /// Command exceeded its timeout.
    #[error("command timed out after {0}ms")]
    Timeout(u64),
    /// The environment does not satisfy the required capabilities.
    #[error("environment '{kind}' lacks required capability: {missing}")]
    UnsupportedCapability {
        /// Environment kind.
        kind: String,
        /// Missing capability names.
        missing: String,
    },
    /// Remote transport or protocol failure.
    #[error("remote environment error: {0}")]
    Remote(String),
    /// Session record was not found.
    #[error("environment session '{0}' not found")]
    SessionNotFound(String),
    /// Session is not active and cannot execute commands.
    #[error("environment session '{session_id}' is {state:?}")]
    SessionNotActive {
        /// Session id.
        session_id: String,
        /// Current state.
        state: SessionState,
    },
    /// Rebuild/reconnect/migration discovered a state mismatch.
    #[error("environment state mismatch: {0}")]
    StateMismatch(String),
    /// Release failed and the environment is still pending cleanup.
    #[error("environment cleanup pending: {0}")]
    CleanupPending(String),
    /// Session store failure.
    #[error("environment session store error: {0}")]
    Store(String),
    /// Invalid session id.
    #[error("invalid environment session id: {0}")]
    InvalidSessionId(String),
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

// ---------------------------------------------------------------------------
// Local implementation
// ---------------------------------------------------------------------------

/// Local subprocess environment with a dedicated working directory.
///
/// This is not an OS sandbox: commands run as the current user with the
/// current network. Its declared capabilities reflect that
/// (`file_isolation = false`, `network_control = false`,
/// `resource_limits = false`). Only the workspace manifest (`snapshots`) is
/// supported.
#[derive(Debug, Clone)]
pub struct LocalExecutionEnvironment {
    root: PathBuf,
    counter: Arc<AtomicU64>,
}

impl LocalExecutionEnvironment {
    /// Creates a local environment whose workspaces live under `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            counter: Arc::new(AtomicU64::new(0)),
        }
    }

    fn checked_workspace_dir(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<PathBuf, EnvironmentError> {
        let workspace = handle
            .workspace_path
            .as_ref()
            .map(PathBuf::from)
            .ok_or_else(|| EnvironmentError::Io("local handle has no workspace".to_string()))?;
        let root = match self.root.canonicalize() {
            Ok(root) => root,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if std::fs::symlink_metadata(&workspace).is_ok() {
                    return Err(EnvironmentError::Io(format!(
                        "environment root '{}' is missing while workspace '{}' still exists",
                        self.root.display(),
                        workspace.display()
                    )));
                }
                return Ok(workspace);
            }
            Err(error) => {
                return Err(EnvironmentError::Io(format!(
                    "{}: {error}",
                    self.root.display()
                )))
            }
        };
        let existing = if workspace.exists() {
            workspace.clone()
        } else {
            nearest_existing_ancestor_path(&workspace).ok_or_else(|| {
                EnvironmentError::Io(format!(
                    "cannot resolve an existing ancestor of '{}'",
                    workspace.display()
                ))
            })?
        };
        let canonical = existing
            .canonicalize()
            .map_err(|error| EnvironmentError::Io(format!("{}: {error}", existing.display())))?;
        if !canonical.starts_with(&root) {
            return Err(EnvironmentError::Io(format!(
                "workspace '{}' resolves outside the environment root '{}'",
                workspace.display(),
                self.root.display()
            )));
        }
        Ok(workspace)
    }
}

fn nearest_existing_ancestor_path(path: &Path) -> Option<PathBuf> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        if std::fs::symlink_metadata(candidate).is_ok() {
            return Some(candidate.to_path_buf());
        }
        current = candidate.parent();
    }
    None
}

fn collect_manifest(workspace: &Path) -> Result<WorkspaceManifest, EnvironmentError> {
    fn visit(
        base: &Path,
        dir: &Path,
        files: &mut BTreeMap<String, String>,
    ) -> Result<(), EnvironmentError> {
        let entries = std::fs::read_dir(dir)
            .map_err(|error| EnvironmentError::Io(format!("{}: {error}", dir.display())))?;
        for entry in entries {
            let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|error| EnvironmentError::Io(format!("{}: {error}", path.display())))?;
            let relative = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if file_type.is_dir() {
                visit(base, &path, files)?;
            } else if file_type.is_file() {
                let bytes = std::fs::read(&path).map_err(|error| {
                    EnvironmentError::Io(format!("{}: {error}", path.display()))
                })?;
                files.insert(relative, sha256_hex(&bytes));
            } else if file_type.is_symlink() {
                // Record the link target without following it. Following a
                // symlink can escape the workspace or recurse forever on a
                // directory cycle.
                let target = std::fs::read_link(&path).map_err(|error| {
                    EnvironmentError::Io(format!("{}: {error}", path.display()))
                })?;
                files.insert(
                    relative,
                    format!("symlink:{}", target.to_string_lossy().replace('\\', "/")),
                );
            }
        }
        Ok(())
    }
    let mut files = BTreeMap::new();
    if workspace.exists() {
        visit(workspace, workspace, &mut files)?;
    }
    let mut version_input = String::new();
    for (path, digest) in &files {
        version_input.push_str(path);
        version_input.push(':');
        version_input.push_str(digest);
        version_input.push('\n');
    }
    Ok(WorkspaceManifest {
        workspace_version: sha256_hex(version_input.as_bytes()),
        files,
        tool_state_version: None,
    })
}

#[async_trait]
impl ExecutionEnvironment for LocalExecutionEnvironment {
    fn kind(&self) -> &str {
        "local"
    }

    fn capabilities(&self) -> EnvironmentCapabilities {
        EnvironmentCapabilities {
            file_isolation: false,
            network_control: false,
            resource_limits: false,
            snapshots: true,
        }
    }

    async fn prepare(&self, spec: &EnvironmentSpec) -> Result<EnvironmentHandle, EnvironmentError> {
        let capabilities = self.capabilities();
        let missing = spec.requirements.missing(&capabilities);
        if !missing.is_empty() {
            return Err(EnvironmentError::UnsupportedCapability {
                kind: self.kind().to_string(),
                missing: missing.join(", "),
            });
        }
        std::fs::create_dir_all(&self.root)
            .map_err(|error| EnvironmentError::Io(format!("{}: {error}", self.root.display())))?;
        let (sequence, dir) = loop {
            let sequence = self.counter.fetch_add(1, Ordering::SeqCst);
            let dir = self.root.join(format!(
                "env-{}-{sequence}-{}",
                std::process::id(),
                now_ms()
            ));
            match std::fs::create_dir(&dir) {
                Ok(()) => break (sequence, dir),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(EnvironmentError::Io(format!("{}: {error}", dir.display())))
                }
            }
        };
        Ok(EnvironmentHandle {
            env_id: format!("local-{sequence}"),
            kind: self.kind().to_string(),
            workspace_path: Some(dir.to_string_lossy().into_owned()),
            capabilities: self.capabilities(),
        })
    }

    async fn execute(
        &self,
        handle: &EnvironmentHandle,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, EnvironmentError> {
        let workspace = self.checked_workspace_dir(handle)?;
        let started = Instant::now();
        let timeout_ms = command.timeout_ms.unwrap_or(30_000);
        let child = tokio::process::Command::new(&command.program)
            .args(&command.args)
            .current_dir(&workspace)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|error| EnvironmentError::Io(format!("spawn {}: {error}", command.program)))?;
        let output =
            tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output())
                .await
                .map_err(|_| EnvironmentError::Timeout(timeout_ms))?
                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        Ok(CommandOutput {
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            exit_code: output.status.code().unwrap_or(-1),
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    async fn status(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        let exists = self
            .checked_workspace_dir(handle)
            .is_ok_and(|dir| dir.exists());
        Ok(EnvironmentStatus {
            state: if exists {
                EnvironmentState::Ready
            } else {
                EnvironmentState::Released
            },
            workspace_version: None,
            tool_state_version: None,
            detail: None,
        })
    }

    async fn reconnect(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        self.status(handle).await
    }

    async fn release(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
        let workspace = self.checked_workspace_dir(handle)?;
        match std::fs::remove_dir_all(&workspace) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(EnvironmentError::Io(format!(
                "{}: {error}",
                workspace.display()
            ))),
        }
    }

    async fn manifest(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<WorkspaceManifest, EnvironmentError> {
        let workspace = self.checked_workspace_dir(handle)?;
        collect_manifest(&workspace)
    }
}

// ---------------------------------------------------------------------------
// Remote adapter
// ---------------------------------------------------------------------------

/// Environment returned by a remote transport after preparation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteEnvironment {
    /// Remote environment id.
    pub remote_id: String,
    /// Optional workspace reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_path: Option<String>,
    /// Capabilities declared by the remote service.
    pub capabilities: EnvironmentCapabilities,
}

/// Transport used by [`RemoteExecutionEnvironment`].
#[async_trait]
pub trait RemoteEnvironmentTransport: Send + Sync {
    /// Capabilities declared by the remote service.
    fn declared_capabilities(&self) -> EnvironmentCapabilities;
    /// Prepares a remote environment.
    async fn prepare(&self, spec: &EnvironmentSpec) -> Result<RemoteEnvironment, String>;
    /// Executes a command.
    async fn execute(
        &self,
        remote_id: &str,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, String>;
    /// Queries status.
    async fn status(&self, remote_id: &str) -> Result<EnvironmentStatus, String>;
    /// Reconnects and verifies reachability.
    async fn reconnect(&self, remote_id: &str) -> Result<EnvironmentStatus, String>;
    /// Releases the remote environment.
    async fn release(&self, remote_id: &str) -> Result<(), String>;
    /// Returns the workspace manifest.
    async fn manifest(&self, remote_id: &str) -> Result<WorkspaceManifest, String>;
}

/// Remote execution environment backed by a transport adapter.
pub struct RemoteExecutionEnvironment<T: RemoteEnvironmentTransport> {
    transport: T,
    kind_label: String,
}

impl<T: RemoteEnvironmentTransport> RemoteExecutionEnvironment<T> {
    /// Wraps a transport as an execution environment.
    pub fn new(transport: T, kind: impl Into<String>) -> Self {
        Self {
            transport,
            kind_label: kind.into(),
        }
    }

    /// Returns the transport for inspection/tests.
    pub fn transport(&self) -> &T {
        &self.transport
    }
}

#[async_trait]
impl<T: RemoteEnvironmentTransport> ExecutionEnvironment for RemoteExecutionEnvironment<T> {
    fn kind(&self) -> &str {
        &self.kind_label
    }

    fn capabilities(&self) -> EnvironmentCapabilities {
        self.transport.declared_capabilities()
    }

    async fn prepare(&self, spec: &EnvironmentSpec) -> Result<EnvironmentHandle, EnvironmentError> {
        let remote = self
            .transport
            .prepare(spec)
            .await
            .map_err(EnvironmentError::Remote)?;
        Ok(EnvironmentHandle {
            env_id: remote.remote_id,
            kind: self.kind_label.clone(),
            workspace_path: remote.workspace_path,
            capabilities: remote.capabilities,
        })
    }

    async fn execute(
        &self,
        handle: &EnvironmentHandle,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, EnvironmentError> {
        self.transport
            .execute(&handle.env_id, command)
            .await
            .map_err(EnvironmentError::Remote)
    }

    async fn status(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        self.transport
            .status(&handle.env_id)
            .await
            .map_err(EnvironmentError::Remote)
    }

    async fn reconnect(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        self.transport
            .reconnect(&handle.env_id)
            .await
            .map_err(EnvironmentError::Remote)
    }

    async fn release(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
        self.transport
            .release(&handle.env_id)
            .await
            .map_err(EnvironmentError::Remote)
    }

    async fn manifest(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<WorkspaceManifest, EnvironmentError> {
        self.transport
            .manifest(&handle.env_id)
            .await
            .map_err(EnvironmentError::Remote)
    }
}

/// JSON-over-HTTP transport for a remote environment service.
///
/// Wire contract:
/// - `POST {base}/environments` with an [`EnvironmentSpec`] -> [`RemoteEnvironment`]
/// - `POST {base}/environments/{id}/execute` with an [`EnvironmentCommand`] -> [`CommandOutput`]
/// - `GET  {base}/environments/{id}/status` -> [`EnvironmentStatus`]
/// - `POST {base}/environments/{id}/reconnect` -> [`EnvironmentStatus`]
/// - `POST {base}/environments/{id}/release` -> 2xx
/// - `GET  {base}/environments/{id}/manifest` -> [`WorkspaceManifest`]
#[derive(Debug, Clone)]
pub struct HttpRemoteEnvironmentTransport {
    base_url: String,
    bearer_token: Option<String>,
    client: reqwest::Client,
    capabilities: EnvironmentCapabilities,
}

impl HttpRemoteEnvironmentTransport {
    /// Creates a transport for `base_url`.
    pub fn new(base_url: impl Into<String>, capabilities: EnvironmentCapabilities) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            bearer_token: None,
            client: reqwest::Client::new(),
            capabilities,
        }
    }

    /// Adds a bearer token sent with every request.
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let builder = self
            .client
            .request(method, format!("{}{path}", self.base_url));
        match &self.bearer_token {
            Some(token) => builder.bearer_auth(token),
            None => builder,
        }
    }

    async fn decode<T: serde::de::DeserializeOwned>(
        response: reqwest::Response,
    ) -> Result<T, String> {
        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|error| format!("read response: {error}"))?;
        if !status.is_success() {
            return Err(format!("remote returned {status}: {body}"));
        }
        serde_json::from_str(&body).map_err(|error| format!("decode response: {error}"))
    }
}

#[async_trait]
impl RemoteEnvironmentTransport for HttpRemoteEnvironmentTransport {
    fn declared_capabilities(&self) -> EnvironmentCapabilities {
        self.capabilities
    }

    async fn prepare(&self, spec: &EnvironmentSpec) -> Result<RemoteEnvironment, String> {
        let response = self
            .request(reqwest::Method::POST, "/environments")
            .json(spec)
            .send()
            .await
            .map_err(|error| error.to_string())?;
        Self::decode(response).await
    }

    async fn execute(
        &self,
        remote_id: &str,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, String> {
        let id = urlencoding::encode(remote_id);
        let response = self
            .request(
                reqwest::Method::POST,
                &format!("/environments/{id}/execute"),
            )
            .json(command)
            .send()
            .await
            .map_err(|error| error.to_string())?;
        Self::decode(response).await
    }

    async fn status(&self, remote_id: &str) -> Result<EnvironmentStatus, String> {
        let id = urlencoding::encode(remote_id);
        let response = self
            .request(reqwest::Method::GET, &format!("/environments/{id}/status"))
            .send()
            .await
            .map_err(|error| error.to_string())?;
        Self::decode(response).await
    }

    async fn reconnect(&self, remote_id: &str) -> Result<EnvironmentStatus, String> {
        let id = urlencoding::encode(remote_id);
        let response = self
            .request(
                reqwest::Method::POST,
                &format!("/environments/{id}/reconnect"),
            )
            .send()
            .await
            .map_err(|error| error.to_string())?;
        Self::decode(response).await
    }

    async fn release(&self, remote_id: &str) -> Result<(), String> {
        let id = urlencoding::encode(remote_id);
        let response = self
            .request(
                reqwest::Method::POST,
                &format!("/environments/{id}/release"),
            )
            .send()
            .await
            .map_err(|error| error.to_string())?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(format!("remote returned {status}: {body}"));
        }
        Ok(())
    }

    async fn manifest(&self, remote_id: &str) -> Result<WorkspaceManifest, String> {
        let id = urlencoding::encode(remote_id);
        let response = self
            .request(
                reqwest::Method::GET,
                &format!("/environments/{id}/manifest"),
            )
            .send()
            .await
            .map_err(|error| error.to_string())?;
        Self::decode(response).await
    }
}

// ---------------------------------------------------------------------------
// Session records and manager
// ---------------------------------------------------------------------------

/// Lifecycle state of an environment session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    /// Prepared and usable.
    Active,
    /// The environment disappeared or was destroyed externally.
    Destroyed,
    /// Released cleanly.
    Released,
    /// A release attempt failed; cleanup must be retried.
    CleanupPending,
}

/// One session event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionEventKind {
    /// Environment prepared.
    Prepared,
    /// Command executed.
    Executed {
        /// Program name.
        program: String,
        /// Exit code.
        exit_code: i32,
    },
    /// Environment reconnected.
    Reconnected,
    /// Environment marked destroyed.
    Destroyed,
    /// Environment rebuilt and verified.
    Rebuilt,
    /// Environment released.
    Released,
    /// Release failed and cleanup became pending.
    ReleaseFailed {
        /// Failure detail.
        detail: String,
    },
    /// Tool-state version recorded.
    ToolStateRecorded {
        /// Tool-state version.
        version: String,
    },
    /// Migration check ran.
    MigrationChecked {
        /// Whether migration was allowed.
        migratable: bool,
    },
}

/// Session event with timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionEvent {
    /// Event time (Unix ms).
    pub at_ms: u64,
    /// Event payload.
    pub kind: SessionEventKind,
}

/// Durable record of one environment session, stored outside the environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentSession {
    /// Session id.
    pub session_id: String,
    /// Run that owns the session.
    pub run_id: String,
    /// Environment name from the spec.
    pub spec_name: String,
    /// Capabilities required by the session.
    pub requirements: EnvironmentRequirements,
    /// Current handle.
    pub handle: EnvironmentHandle,
    /// Lifecycle state.
    pub state: SessionState,
    /// Last recorded workspace manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_manifest: Option<WorkspaceManifest>,
    /// Recorded tool-state version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_state_version: Option<String>,
    /// Last cleanup failure detail, while pending cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_error: Option<String>,
    /// Ordered session history.
    #[serde(default)]
    pub events: Vec<SessionEvent>,
    /// Creation time (Unix ms).
    pub created_at_ms: u64,
    /// Last update time (Unix ms).
    pub updated_at_ms: u64,
}

impl EnvironmentSession {
    fn push_event(&mut self, kind: SessionEventKind) {
        self.updated_at_ms = now_ms();
        self.events.push(SessionEvent {
            at_ms: self.updated_at_ms,
            kind,
        });
    }
}

/// Storage for environment session records outside the environment.
#[async_trait]
pub trait EnvironmentSessionStore: Send + Sync {
    /// Saves a session record.
    async fn save(&self, session: &EnvironmentSession) -> Result<(), EnvironmentError>;
    /// Loads a session record.
    async fn get(&self, session_id: &str) -> Result<Option<EnvironmentSession>, EnvironmentError>;
    /// Lists all session records.
    async fn list(&self) -> Result<Vec<EnvironmentSession>, EnvironmentError>;
}

/// In-memory session store.
#[derive(Debug, Default)]
pub struct MemoryEnvironmentSessionStore {
    sessions: Mutex<BTreeMap<String, EnvironmentSession>>,
}

impl MemoryEnvironmentSessionStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl EnvironmentSessionStore for MemoryEnvironmentSessionStore {
    async fn save(&self, session: &EnvironmentSession) -> Result<(), EnvironmentError> {
        self.sessions
            .lock()
            .await
            .insert(session.session_id.clone(), session.clone());
        Ok(())
    }

    async fn get(&self, session_id: &str) -> Result<Option<EnvironmentSession>, EnvironmentError> {
        Ok(self.sessions.lock().await.get(session_id).cloned())
    }

    async fn list(&self) -> Result<Vec<EnvironmentSession>, EnvironmentError> {
        Ok(self.sessions.lock().await.values().cloned().collect())
    }
}

/// File-backed session store (one JSON file per session).
#[derive(Debug, Clone)]
pub struct FileEnvironmentSessionStore {
    dir: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl FileEnvironmentSessionStore {
    /// Opens or creates a store under `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, EnvironmentError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| EnvironmentError::Store(format!("{}: {error}", dir.display())))?;
        Ok(Self {
            dir,
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn path_for(&self, session_id: &str) -> Result<PathBuf, EnvironmentError> {
        if session_id.is_empty()
            || !session_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(EnvironmentError::InvalidSessionId(session_id.to_string()));
        }
        Ok(self.dir.join(format!("{session_id}.json")))
    }
}

#[async_trait]
impl EnvironmentSessionStore for FileEnvironmentSessionStore {
    async fn save(&self, session: &EnvironmentSession) -> Result<(), EnvironmentError> {
        let _guard = self.lock.lock().await;
        let path = self.path_for(&session.session_id)?;
        let json = serde_json::to_vec_pretty(session)
            .map_err(|error| EnvironmentError::Store(error.to_string()))?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let temp = self.dir.join(format!(
            ".{}.{}.{}.tmp",
            std::process::id(),
            session.session_id,
            stamp
        ));
        std::fs::write(&temp, json)
            .map_err(|error| EnvironmentError::Store(format!("{}: {error}", temp.display())))?;
        std::fs::rename(&temp, &path)
            .map_err(|error| EnvironmentError::Store(format!("{}: {error}", path.display())))?;
        Ok(())
    }

    async fn get(&self, session_id: &str) -> Result<Option<EnvironmentSession>, EnvironmentError> {
        let _guard = self.lock.lock().await;
        let path = self.path_for(session_id)?;
        match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| EnvironmentError::Store(error.to_string())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(EnvironmentError::Store(format!(
                "{}: {error}",
                path.display()
            ))),
        }
    }

    async fn list(&self) -> Result<Vec<EnvironmentSession>, EnvironmentError> {
        let _guard = self.lock.lock().await;
        let mut sessions = Vec::new();
        let entries = std::fs::read_dir(&self.dir)
            .map_err(|error| EnvironmentError::Store(error.to_string()))?;
        for entry in entries {
            let entry = entry.map_err(|error| EnvironmentError::Store(error.to_string()))?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let bytes =
                std::fs::read(&path).map_err(|error| EnvironmentError::Store(error.to_string()))?;
            let session: EnvironmentSession = serde_json::from_slice(&bytes)
                .map_err(|error| EnvironmentError::Store(error.to_string()))?;
            sessions.push(session);
        }
        sessions.sort_by(|a, b| a.session_id.cmp(&b.session_id));
        Ok(sessions)
    }
}

/// Result of a migration readiness check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationCheck {
    /// Whether the session can migrate to the target capabilities.
    pub migratable: bool,
    /// Reasons blocking migration.
    pub blockers: Vec<String>,
    /// Checks the caller must perform/verify after migration.
    pub required_checks: Vec<String>,
}

/// Manages environment sessions and keeps their records outside the environment.
pub struct EnvironmentManager {
    store: Arc<dyn EnvironmentSessionStore>,
    counter: AtomicU64,
}

impl EnvironmentManager {
    /// Creates a manager over a session store.
    pub fn new(store: Arc<dyn EnvironmentSessionStore>) -> Self {
        Self {
            store,
            counter: AtomicU64::new(0),
        }
    }

    /// Returns the session store.
    pub fn store(&self) -> Arc<dyn EnvironmentSessionStore> {
        Arc::clone(&self.store)
    }

    fn next_session_id(&self) -> String {
        let sequence = self.counter.fetch_add(1, Ordering::SeqCst);
        format!("envsess-{sequence}-{}", now_ms())
    }

    async fn load(&self, session_id: &str) -> Result<EnvironmentSession, EnvironmentError> {
        self.store
            .get(session_id)
            .await?
            .ok_or_else(|| EnvironmentError::SessionNotFound(session_id.to_string()))
    }

    /// Prepares an environment and records the session outside it.
    pub async fn prepare(
        &self,
        env: &dyn ExecutionEnvironment,
        run_id: impl Into<String>,
        spec: EnvironmentSpec,
    ) -> Result<EnvironmentSession, EnvironmentError> {
        let capabilities = env.capabilities();
        let missing = spec.requirements.missing(&capabilities);
        if !missing.is_empty() {
            return Err(EnvironmentError::UnsupportedCapability {
                kind: env.kind().to_string(),
                missing: missing.join(", "),
            });
        }
        let handle = env.prepare(&spec).await?;
        let manifest = env.manifest(&handle).await.ok();
        let mut session = EnvironmentSession {
            session_id: self.next_session_id(),
            run_id: run_id.into(),
            spec_name: spec.name.clone(),
            requirements: spec.requirements,
            handle,
            state: SessionState::Active,
            workspace_manifest: manifest,
            tool_state_version: None,
            cleanup_error: None,
            events: Vec::new(),
            created_at_ms: now_ms(),
            updated_at_ms: now_ms(),
        };
        session.push_event(SessionEventKind::Prepared);
        if let Err(error) = self.store.save(&session).await {
            let _ = env.release(&session.handle).await;
            return Err(error);
        }
        Ok(session)
    }

    /// Records the host's tool-state version for the session.
    pub async fn record_tool_state(
        &self,
        session_id: &str,
        tool_state_version: impl Into<String>,
    ) -> Result<(), EnvironmentError> {
        let mut session = self.load(session_id).await?;
        let version = tool_state_version.into();
        session.tool_state_version = Some(version.clone());
        session.push_event(SessionEventKind::ToolStateRecorded { version });
        self.store.save(&session).await
    }

    /// Executes a command in the session's environment and refreshes its
    /// recorded manifest.
    pub async fn execute(
        &self,
        env: &dyn ExecutionEnvironment,
        session_id: &str,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, EnvironmentError> {
        let mut session = self.load(session_id).await?;
        if session.state != SessionState::Active {
            return Err(EnvironmentError::SessionNotActive {
                session_id: session_id.to_string(),
                state: session.state,
            });
        }
        let output = env.execute(&session.handle, command).await?;
        session.push_event(SessionEventKind::Executed {
            program: command.program.clone(),
            exit_code: output.exit_code,
        });
        if let Ok(manifest) = env.manifest(&session.handle).await {
            session.workspace_manifest = Some(manifest);
        }
        self.store.save(&session).await?;
        Ok(output)
    }

    /// Reconnects to an existing environment and verifies the recorded state.
    pub async fn reconnect(
        &self,
        env: &dyn ExecutionEnvironment,
        session_id: &str,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        let mut session = self.load(session_id).await?;
        if matches!(
            session.state,
            SessionState::Released | SessionState::CleanupPending
        ) {
            return Err(EnvironmentError::SessionNotActive {
                session_id: session_id.to_string(),
                state: session.state,
            });
        }
        let status = env.reconnect(&session.handle).await?;
        if status.state == EnvironmentState::Destroyed {
            session.state = SessionState::Destroyed;
            session.push_event(SessionEventKind::Destroyed);
            self.store.save(&session).await?;
            return Ok(status);
        }
        if status.state != EnvironmentState::Ready {
            return Err(EnvironmentError::StateMismatch(format!(
                "environment is {:?}",
                status.state
            )));
        }
        if let Some(expected) = &session.workspace_manifest {
            let live = env.manifest(&session.handle).await?;
            if expected.files != live.files || expected.workspace_version != live.workspace_version
            {
                return Err(EnvironmentError::StateMismatch(
                    "workspace manifest does not match the confirmed snapshot".to_string(),
                ));
            }
        }
        if let Some(recorded) = &session.tool_state_version {
            match status.tool_state_version.as_deref() {
                Some(current) if current == recorded => {}
                Some(current) => {
                    return Err(EnvironmentError::StateMismatch(format!(
                        "tool state version mismatch: recorded '{recorded}', environment '{current}'"
                    )));
                }
                None => {
                    return Err(EnvironmentError::StateMismatch(format!(
                        "tool state version is missing; recorded '{recorded}'"
                    )));
                }
            }
        }
        session.state = SessionState::Active;
        session.push_event(SessionEventKind::Reconnected);
        self.store.save(&session).await?;
        Ok(status)
    }

    /// Marks a session's environment as destroyed (for example after a
    /// timeout or external teardown). History stays readable.
    pub async fn mark_destroyed(&self, session_id: &str) -> Result<(), EnvironmentError> {
        let mut session = self.load(session_id).await?;
        session.state = SessionState::Destroyed;
        session.push_event(SessionEventKind::Destroyed);
        self.store.save(&session).await
    }

    /// Rebuilds a destroyed environment and resumes only if the new workspace
    /// manifest and the recorded tool-state version match.
    pub async fn rebuild_and_resume(
        &self,
        env: &dyn ExecutionEnvironment,
        session_id: &str,
    ) -> Result<EnvironmentSession, EnvironmentError> {
        let mut session = self.load(session_id).await?;
        if session.state != SessionState::Destroyed {
            return Err(EnvironmentError::StateMismatch(format!(
                "session is {:?}, not destroyed",
                session.state
            )));
        }
        let Some(expected_manifest) = session.workspace_manifest.clone() else {
            return Err(EnvironmentError::StateMismatch(
                "no recorded workspace manifest; cannot verify rebuilt workspace".to_string(),
            ));
        };
        let Some(recorded_tool_state) = session.tool_state_version.clone() else {
            return Err(EnvironmentError::StateMismatch(
                "no recorded tool-state version; cannot verify rebuilt tool state".to_string(),
            ));
        };
        let spec =
            EnvironmentSpec::new(session.spec_name.clone()).with_requirements(session.requirements);
        let new_handle = env.prepare(&spec).await?;
        let live_manifest = env.manifest(&new_handle).await?;
        if !expected_manifest.matches(&live_manifest) {
            let _ = env.release(&new_handle).await;
            return Err(EnvironmentError::StateMismatch(
                "rebuilt workspace manifest does not match the recorded manifest".to_string(),
            ));
        }
        match live_manifest.tool_state_version.as_deref() {
            Some(current) if current == recorded_tool_state => {}
            Some(current) => {
                let _ = env.release(&new_handle).await;
                return Err(EnvironmentError::StateMismatch(format!(
                    "rebuilt tool state version '{current}' does not match '{recorded_tool_state}'"
                )));
            }
            None => {
                let _ = env.release(&new_handle).await;
                return Err(EnvironmentError::StateMismatch(format!(
                    "rebuilt tool state version is missing; recorded '{recorded_tool_state}'"
                )));
            }
        }
        session.handle = new_handle;
        session.state = SessionState::Active;
        session.push_event(SessionEventKind::Rebuilt);
        self.store.save(&session).await?;
        Ok(session)
    }

    /// Releases the session's environment. Idempotent: releasing an already
    /// released session is a no-op. A failed release leaves the session in
    /// `CleanupPending` so it is not forgotten.
    pub async fn release(
        &self,
        env: &dyn ExecutionEnvironment,
        session_id: &str,
    ) -> Result<(), EnvironmentError> {
        let mut session = self.load(session_id).await?;
        if session.state == SessionState::Released {
            return Ok(());
        }
        match env.release(&session.handle).await {
            Ok(()) => {
                session.state = SessionState::Released;
                session.cleanup_error = None;
                session.push_event(SessionEventKind::Released);
                self.store.save(&session).await?;
                Ok(())
            }
            Err(error) => {
                let detail = error.to_string();
                session.state = SessionState::CleanupPending;
                session.cleanup_error = Some(detail.clone());
                session.push_event(SessionEventKind::ReleaseFailed {
                    detail: detail.clone(),
                });
                self.store.save(&session).await?;
                Err(EnvironmentError::CleanupPending(detail))
            }
        }
    }

    /// Lists sessions whose cleanup is still pending.
    pub async fn pending_cleanup(&self) -> Result<Vec<EnvironmentSession>, EnvironmentError> {
        Ok(self
            .store
            .list()
            .await?
            .into_iter()
            .filter(|session| session.state == SessionState::CleanupPending)
            .collect())
    }

    /// Returns a session's recorded history regardless of environment state.
    pub async fn history(&self, session_id: &str) -> Result<EnvironmentSession, EnvironmentError> {
        self.load(session_id).await
    }

    /// Checks whether a session can migrate to an environment with
    /// `target_capabilities`.
    pub async fn check_migration(
        &self,
        session_id: &str,
        target_capabilities: &EnvironmentCapabilities,
    ) -> Result<MigrationCheck, EnvironmentError> {
        let mut session = self.load(session_id).await?;
        let mut blockers = Vec::new();
        for missing in session.requirements.missing(target_capabilities) {
            blockers.push(format!(
                "target environment lacks required capability: {missing}"
            ));
        }
        if session.state == SessionState::CleanupPending {
            blockers.push(format!(
                "source environment cleanup is pending: {}",
                session.cleanup_error.as_deref().unwrap_or("unknown error")
            ));
        }
        if session.state == SessionState::Released {
            blockers.push("source environment has already been released".to_string());
        }
        if session.workspace_manifest.is_none() {
            blockers.push(
                "workspace manifest is missing; migration cannot verify the workspace".to_string(),
            );
        }
        if session.tool_state_version.is_none() {
            blockers.push(
                "tool state version is missing; migration cannot verify tool state".to_string(),
            );
        }
        if session.state == SessionState::Destroyed && !session.handle.capabilities.snapshots {
            blockers
                .push("source environment cannot export a snapshot after destruction".to_string());
        }
        let migratable = blockers.is_empty();
        session.push_event(SessionEventKind::MigrationChecked { migratable });
        self.store.save(&session).await?;
        Ok(MigrationCheck {
            migratable,
            blockers,
            required_checks: vec![
                "workspace manifest matches after migration".to_string(),
                "tool state version matches after migration".to_string(),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_command(text: &str) -> EnvironmentCommand {
        if cfg!(windows) {
            EnvironmentCommand::new("cmd")
                .arg("/C")
                .arg(format!("echo {text}"))
        } else {
            EnvironmentCommand::new("sh")
                .arg("-c")
                .arg(format!("echo {text}"))
        }
    }

    fn local_env(dir: &Path) -> LocalExecutionEnvironment {
        LocalExecutionEnvironment::new(dir.join("envs"))
    }

    #[tokio::test]
    async fn local_prepare_execute_release_and_history_survive_destroy() {
        let dir = tempfile::tempdir().unwrap();
        let env = local_env(dir.path());
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("demo"))
            .await
            .unwrap();
        let output = manager
            .execute(&env, &session.session_id, &echo_command("hello"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(output.stdout.contains("hello"));

        // Write a file in the workspace so the manifest is non-trivial.
        let workspace = session.handle.workspace_path.clone().unwrap();
        std::fs::write(Path::new(&workspace).join("notes.txt"), b"pinned").unwrap();

        manager.release(&env, &session.session_id).await.unwrap();
        assert!(!Path::new(&workspace).exists());
        // Duplicate release is a no-op.
        manager.release(&env, &session.session_id).await.unwrap();
        let history = manager.history(&session.session_id).await.unwrap();
        assert_eq!(history.state, SessionState::Released);
        assert!(history
            .events
            .iter()
            .any(|event| matches!(event.kind, SessionEventKind::Executed { .. })));
        assert!(manager.pending_cleanup().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn local_env_does_not_claim_os_sandbox_capabilities() {
        let dir = tempfile::tempdir().unwrap();
        let env = local_env(dir.path());
        let caps = env.capabilities();
        assert!(!caps.file_isolation);
        assert!(!caps.network_control);
        assert!(!caps.resource_limits);
        assert!(caps.snapshots);
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let requirements = EnvironmentRequirements {
            network_control: true,
            ..EnvironmentRequirements::default()
        };
        let error = manager
            .prepare(
                &env,
                "run-1",
                EnvironmentSpec::new("restricted").with_requirements(requirements),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            EnvironmentError::UnsupportedCapability { .. }
        ));
    }

    /// Wraps a real environment and lets the test fail a release once.
    struct FlakyReleaseEnv {
        inner: LocalExecutionEnvironment,
        fail_release: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl ExecutionEnvironment for FlakyReleaseEnv {
        fn kind(&self) -> &str {
            self.inner.kind()
        }
        fn capabilities(&self) -> EnvironmentCapabilities {
            self.inner.capabilities()
        }
        async fn prepare(
            &self,
            spec: &EnvironmentSpec,
        ) -> Result<EnvironmentHandle, EnvironmentError> {
            self.inner.prepare(spec).await
        }
        async fn execute(
            &self,
            handle: &EnvironmentHandle,
            command: &EnvironmentCommand,
        ) -> Result<CommandOutput, EnvironmentError> {
            self.inner.execute(handle, command).await
        }
        async fn status(
            &self,
            handle: &EnvironmentHandle,
        ) -> Result<EnvironmentStatus, EnvironmentError> {
            self.inner.status(handle).await
        }
        async fn reconnect(
            &self,
            handle: &EnvironmentHandle,
        ) -> Result<EnvironmentStatus, EnvironmentError> {
            self.inner.reconnect(handle).await
        }
        async fn release(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
            if self.fail_release.swap(false, Ordering::SeqCst) {
                return Err(EnvironmentError::Remote("temporary failure".to_string()));
            }
            self.inner.release(handle).await
        }
        async fn manifest(
            &self,
            handle: &EnvironmentHandle,
        ) -> Result<WorkspaceManifest, EnvironmentError> {
            self.inner.manifest(handle).await
        }
    }

    #[tokio::test]
    async fn failed_release_is_tracked_as_pending_cleanup_and_retry_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let env = FlakyReleaseEnv {
            inner: local_env(dir.path()),
            fail_release: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        };
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("demo"))
            .await
            .unwrap();
        let error = manager
            .release(&env, &session.session_id)
            .await
            .unwrap_err();
        assert!(matches!(error, EnvironmentError::CleanupPending(_)));
        let history = manager.history(&session.session_id).await.unwrap();
        assert_eq!(history.state, SessionState::CleanupPending);
        assert_eq!(manager.pending_cleanup().await.unwrap().len(), 1);

        // Retry succeeds and clears the pending list.
        manager.release(&env, &session.session_id).await.unwrap();
        assert!(manager.pending_cleanup().await.unwrap().is_empty());
        assert_eq!(
            manager.history(&session.session_id).await.unwrap().state,
            SessionState::Released
        );
    }

    #[tokio::test]
    async fn rebuild_requires_matching_workspace_manifest_and_tool_state() {
        let dir = tempfile::tempdir().unwrap();
        let env = local_env(dir.path());
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("demo"))
            .await
            .unwrap();
        let workspace = session.handle.workspace_path.clone().unwrap();
        manager
            .execute(&env, &session.session_id, &echo_command("build"))
            .await
            .unwrap();
        std::fs::write(Path::new(&workspace).join("artifact.txt"), b"v1").unwrap();
        // Refresh the recorded manifest via a second command execution.
        manager
            .execute(&env, &session.session_id, &echo_command("ok"))
            .await
            .unwrap();
        manager
            .record_tool_state(&session.session_id, "tools-v1")
            .await
            .unwrap();

        // Destroy the workspace; history stays readable.
        std::fs::remove_dir_all(&workspace).unwrap();
        manager.mark_destroyed(&session.session_id).await.unwrap();
        let history = manager.history(&session.session_id).await.unwrap();
        assert_eq!(history.state, SessionState::Destroyed);
        assert!(history.workspace_manifest.is_some());

        // A fresh workspace does not match the recorded manifest, so rebuild
        // refuses to resume and releases the new environment.
        let mismatch = manager
            .rebuild_and_resume(&env, &session.session_id)
            .await
            .unwrap_err();
        assert!(matches!(mismatch, EnvironmentError::StateMismatch(_)));
        assert_eq!(
            manager.history(&session.session_id).await.unwrap().state,
            SessionState::Destroyed
        );
    }

    #[tokio::test]
    async fn migration_check_lists_blockers_explicitly() {
        let dir = tempfile::tempdir().unwrap();
        let env = local_env(dir.path());
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let requirements = EnvironmentRequirements {
            network_control: true,
            ..EnvironmentRequirements::default()
        };
        let strict = EnvironmentSpec::new("strict").with_requirements(requirements);
        // Local env lacks network_control, so use a fake env declaring all caps.
        struct FullCapsEnv(LocalExecutionEnvironment);
        #[async_trait]
        impl ExecutionEnvironment for FullCapsEnv {
            fn kind(&self) -> &str {
                "remote"
            }
            fn capabilities(&self) -> EnvironmentCapabilities {
                EnvironmentCapabilities {
                    file_isolation: true,
                    network_control: true,
                    resource_limits: true,
                    snapshots: true,
                }
            }
            async fn prepare(
                &self,
                spec: &EnvironmentSpec,
            ) -> Result<EnvironmentHandle, EnvironmentError> {
                let inner_spec = EnvironmentSpec::new(spec.name.clone());
                let mut handle = self.0.prepare(&inner_spec).await?;
                handle.kind = "remote".to_string();
                handle.capabilities = self.capabilities();
                Ok(handle)
            }
            async fn execute(
                &self,
                handle: &EnvironmentHandle,
                command: &EnvironmentCommand,
            ) -> Result<CommandOutput, EnvironmentError> {
                self.0.execute(handle, command).await
            }
            async fn status(
                &self,
                handle: &EnvironmentHandle,
            ) -> Result<EnvironmentStatus, EnvironmentError> {
                self.0.status(handle).await
            }
            async fn reconnect(
                &self,
                handle: &EnvironmentHandle,
            ) -> Result<EnvironmentStatus, EnvironmentError> {
                self.0.reconnect(handle).await
            }
            async fn release(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
                self.0.release(handle).await
            }
            async fn manifest(
                &self,
                handle: &EnvironmentHandle,
            ) -> Result<WorkspaceManifest, EnvironmentError> {
                self.0.manifest(handle).await
            }
        }
        let full = FullCapsEnv(local_env(dir.path()));
        let session = manager.prepare(&full, "run-1", strict).await.unwrap();
        // Missing tool-state version blocks migration.
        let check = manager
            .check_migration(&session.session_id, &full.capabilities())
            .await
            .unwrap();
        assert!(!check.migratable);
        assert!(check.blockers.iter().any(|b| b.contains("tool state")));

        manager
            .record_tool_state(&session.session_id, "tools-v1")
            .await
            .unwrap();
        // Target lacking network_control is blocked.
        let local_caps = env.capabilities();
        let check = manager
            .check_migration(&session.session_id, &local_caps)
            .await
            .unwrap();
        assert!(!check.migratable);
        assert!(check.blockers.iter().any(|b| b.contains("network_control")));
        // Full target passes.
        let check = manager
            .check_migration(&session.session_id, &full.capabilities())
            .await
            .unwrap();
        assert!(check.migratable);
        assert_eq!(check.required_checks.len(), 2);

        manager.release(&full, &session.session_id).await.unwrap();
        let check = manager
            .check_migration(&session.session_id, &full.capabilities())
            .await
            .unwrap();
        assert!(!check.migratable);
        assert!(check.blockers.iter().any(|b| b.contains("released")));
    }

    #[tokio::test]
    async fn remote_adapter_delegates_through_transport() {
        #[derive(Default)]
        struct FakeTransport {
            released: std::sync::atomic::AtomicBool,
            prepared: std::sync::atomic::AtomicBool,
            manifest: Mutex<Option<WorkspaceManifest>>,
        }
        #[async_trait]
        impl RemoteEnvironmentTransport for FakeTransport {
            fn declared_capabilities(&self) -> EnvironmentCapabilities {
                EnvironmentCapabilities {
                    file_isolation: true,
                    network_control: true,
                    resource_limits: true,
                    snapshots: true,
                }
            }
            async fn prepare(&self, _spec: &EnvironmentSpec) -> Result<RemoteEnvironment, String> {
                self.prepared.store(true, Ordering::SeqCst);
                *self.manifest.lock().await = Some(WorkspaceManifest {
                    workspace_version: "w1".to_string(),
                    files: BTreeMap::from([("a.txt".to_string(), "d1".to_string())]),
                    tool_state_version: Some("tools-v1".to_string()),
                });
                Ok(RemoteEnvironment {
                    remote_id: "remote-1".to_string(),
                    workspace_path: Some("/remote/ws".to_string()),
                    capabilities: self.declared_capabilities(),
                })
            }
            async fn execute(
                &self,
                _id: &str,
                _command: &EnvironmentCommand,
            ) -> Result<CommandOutput, String> {
                Ok(CommandOutput {
                    stdout: "remote ok".to_string(),
                    stderr: String::new(),
                    exit_code: 0,
                    elapsed_ms: 1,
                })
            }
            async fn status(&self, _id: &str) -> Result<EnvironmentStatus, String> {
                Ok(EnvironmentStatus {
                    state: EnvironmentState::Ready,
                    workspace_version: Some("w1".to_string()),
                    tool_state_version: Some("tools-v1".to_string()),
                    detail: None,
                })
            }
            async fn reconnect(&self, _id: &str) -> Result<EnvironmentStatus, String> {
                self.status("remote-1").await
            }
            async fn release(&self, _id: &str) -> Result<(), String> {
                self.released.store(true, Ordering::SeqCst);
                Ok(())
            }
            async fn manifest(&self, _id: &str) -> Result<WorkspaceManifest, String> {
                self.manifest
                    .lock()
                    .await
                    .clone()
                    .ok_or_else(|| "no manifest".to_string())
            }
        }

        let transport = FakeTransport::default();
        let env = RemoteExecutionEnvironment::new(transport, "remote");
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let spec = EnvironmentSpec::new("remote-demo").with_requirements(EnvironmentRequirements {
            network_control: true,
            ..EnvironmentRequirements::default()
        });
        let session = manager.prepare(&env, "run-1", spec).await.unwrap();
        assert_eq!(session.handle.env_id, "remote-1");
        let output = manager
            .execute(
                &env,
                &session.session_id,
                &EnvironmentCommand::new("anything"),
            )
            .await
            .unwrap();
        assert_eq!(output.stdout, "remote ok");
        manager.release(&env, &session.session_id).await.unwrap();
        assert!(env.transport().released.load(Ordering::SeqCst));
        assert!(env.transport().prepared.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn file_session_store_round_trips_and_rejects_bad_ids() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileEnvironmentSessionStore::new(dir.path()).unwrap();
        let env = local_env(dir.path());
        let manager = EnvironmentManager::new(Arc::new(store));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("demo"))
            .await
            .unwrap();
        let loaded = manager.history(&session.session_id).await.unwrap();
        assert_eq!(loaded.session_id, session.session_id);
        assert!(matches!(
            manager.store().get("../escape").await,
            Err(EnvironmentError::InvalidSessionId(_))
        ));
    }

    /// Simulates an environment that can be rebuilt with identical workspace
    /// contents (a reproducible fresh environment).
    struct RebuildableEnv {
        root: PathBuf,
    }

    #[async_trait]
    impl ExecutionEnvironment for RebuildableEnv {
        fn kind(&self) -> &str {
            "rebuildable"
        }
        fn capabilities(&self) -> EnvironmentCapabilities {
            EnvironmentCapabilities {
                file_isolation: true,
                network_control: true,
                resource_limits: true,
                snapshots: true,
            }
        }
        async fn prepare(
            &self,
            _spec: &EnvironmentSpec,
        ) -> Result<EnvironmentHandle, EnvironmentError> {
            std::fs::create_dir_all(&self.root)
                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
            let artifact = self.root.join("artifact.txt");
            if !artifact.exists() {
                std::fs::write(&artifact, b"v1")
                    .map_err(|error| EnvironmentError::Io(error.to_string()))?;
            }
            Ok(EnvironmentHandle {
                env_id: "rebuild-1".to_string(),
                kind: self.kind().to_string(),
                workspace_path: Some(self.root.to_string_lossy().into_owned()),
                capabilities: self.capabilities(),
            })
        }
        async fn execute(
            &self,
            _handle: &EnvironmentHandle,
            _command: &EnvironmentCommand,
        ) -> Result<CommandOutput, EnvironmentError> {
            Ok(CommandOutput {
                stdout: "ok".to_string(),
                stderr: String::new(),
                exit_code: 0,
                elapsed_ms: 1,
            })
        }
        async fn status(
            &self,
            _handle: &EnvironmentHandle,
        ) -> Result<EnvironmentStatus, EnvironmentError> {
            let exists = self.root.exists();
            Ok(EnvironmentStatus {
                state: if exists {
                    EnvironmentState::Ready
                } else {
                    EnvironmentState::Destroyed
                },
                workspace_version: None,
                tool_state_version: None,
                detail: None,
            })
        }
        async fn reconnect(
            &self,
            handle: &EnvironmentHandle,
        ) -> Result<EnvironmentStatus, EnvironmentError> {
            self.status(handle).await
        }
        async fn release(&self, _handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
            match std::fs::remove_dir_all(&self.root) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(EnvironmentError::Io(error.to_string())),
            }
        }
        async fn manifest(
            &self,
            _handle: &EnvironmentHandle,
        ) -> Result<WorkspaceManifest, EnvironmentError> {
            let mut manifest = collect_manifest(&self.root)?;
            manifest.tool_state_version = Some("tools-v1".to_string());
            Ok(manifest)
        }
    }

    #[tokio::test]
    async fn reconnect_rejects_missing_recorded_tool_state() {
        let dir = tempfile::tempdir().unwrap();
        let env = RebuildableEnv {
            root: dir.path().join("workspace"),
        };
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("rebuildable"))
            .await
            .unwrap();
        manager
            .record_tool_state(&session.session_id, "tools-v1")
            .await
            .unwrap();
        let error = manager
            .reconnect(&env, &session.session_id)
            .await
            .unwrap_err();
        assert!(
            matches!(error, EnvironmentError::StateMismatch(_)),
            "missing tool state must block reconnect: {error}"
        );
    }

    #[tokio::test]
    async fn local_release_rejects_handle_outside_environment_root() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let marker = outside.path().join("keep.txt");
        std::fs::write(&marker, b"keep").unwrap();
        let env = LocalExecutionEnvironment::new(root.path().join("managed"));
        std::fs::create_dir_all(root.path().join("managed")).unwrap();
        let forged = EnvironmentHandle {
            env_id: "local-0".to_string(),
            kind: "local".to_string(),
            workspace_path: Some(outside.path().to_string_lossy().into_owned()),
            capabilities: env.capabilities(),
        };
        assert!(env.release(&forged).await.is_err());
        assert!(marker.exists());
    }

    #[tokio::test]
    async fn rebuild_succeeds_after_destroy_only_with_matching_manifest_and_tool_state() {
        let dir = tempfile::tempdir().unwrap();
        let env = RebuildableEnv {
            root: dir.path().join("workspace"),
        };
        let manager = EnvironmentManager::new(Arc::new(MemoryEnvironmentSessionStore::new()));
        let session = manager
            .prepare(&env, "run-1", EnvironmentSpec::new("rebuildable"))
            .await
            .unwrap();
        manager
            .execute(&env, &session.session_id, &EnvironmentCommand::new("noop"))
            .await
            .unwrap();
        manager
            .record_tool_state(&session.session_id, "tools-v1")
            .await
            .unwrap();

        // Disconnect: reconnect discovers the destroyed environment and records it.
        std::fs::remove_dir_all(dir.path().join("workspace")).unwrap();
        let status = manager.reconnect(&env, &session.session_id).await.unwrap();
        assert_eq!(status.state, EnvironmentState::Destroyed);
        let history = manager.history(&session.session_id).await.unwrap();
        assert_eq!(history.state, SessionState::Destroyed);
        assert!(history
            .events
            .iter()
            .any(|event| matches!(event.kind, SessionEventKind::Destroyed)));

        // Rebuild produces the same workspace manifest and tool-state version,
        // so the session resumes as Active.
        let resumed = manager
            .rebuild_and_resume(&env, &session.session_id)
            .await
            .unwrap();
        assert_eq!(resumed.state, SessionState::Active);
        assert!(resumed
            .events
            .iter()
            .any(|event| matches!(event.kind, SessionEventKind::Rebuilt)));
        let output = manager
            .execute(&env, &session.session_id, &EnvironmentCommand::new("again"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);

        // A rebuilt workspace whose manifest differs is refused.
        std::fs::remove_dir_all(dir.path().join("workspace")).unwrap();
        manager.mark_destroyed(&session.session_id).await.unwrap();
        let changed = RebuildableEnv {
            root: dir.path().join("workspace-different"),
        };
        std::fs::create_dir_all(&changed.root).unwrap();
        std::fs::write(changed.root.join("artifact.txt"), b"different").unwrap();
        let error = manager
            .rebuild_and_resume(&changed, &session.session_id)
            .await
            .unwrap_err();
        assert!(matches!(error, EnvironmentError::StateMismatch(_)));
        assert_eq!(
            manager.history(&session.session_id).await.unwrap().state,
            SessionState::Destroyed
        );
        // The rejected new environment was released.
        assert!(!changed.root.exists());
    }
}
