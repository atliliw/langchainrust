//! Managed local workspace snapshots for checkpoint branches (0.36.0).
//!
//! Executor-coordinated capture waits for all invocations using that executor
//! to reach a stop boundary before copying a managed directory into an
//! immutable snapshot. The adapter restores it into a new directory for a branch.
//! The caller must exclude independent workspace and checkpoint writers; the
//! executor's in-process coordination cannot control other processes.
//!
//! Coordination covers only executors that declare the same workspace. An
//! executor that never declares it — including one without a run checkpointer,
//! which cannot declare a workspace today — bypasses the lock and is outside
//! this guarantee. The adapter also cannot verify where a tool writes: ordinary
//! execution does not rebind tools, so tools must keep their writes inside the
//! declared directory.
//!
//! This is not a security sandbox: it rejects paths outside its root and
//! symbolic links, but it does not isolate processes or provide OS-level
//! confinement.

use std::path::{Path, PathBuf};

use crate::executor::AgentRunState;
use serde::{Deserialize, Serialize};

/// Snapshot storage usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnapshotStorageUsage {
    /// Number of content-addressed objects.
    pub objects: usize,
    /// Total object bytes.
    pub object_bytes: u64,
    /// Number of snapshots.
    pub snapshots: usize,
}

/// Snapshot capture policy.
#[derive(Debug, Clone, Copy, Default)]
pub struct SnapshotPolicy {
    /// Reject capture when the workspace contains more bytes than this.
    pub max_bytes: Option<u64>,
}

impl SnapshotPolicy {
    /// Sets the workspace size limit.
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = Some(max_bytes);
        self
    }
}

/// External state captured for one tool (for example an in-memory test database).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolStateEntry {
    /// Tool name.
    pub tool: String,
    /// Tool-defined JSON state.
    pub state: serde_json::Value,
}

/// One captured environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentSnapshot {
    /// Snapshot id.
    pub id: String,
    /// Run it was captured from.
    pub run_id: String,
    /// Journal sequence at which it was captured.
    pub seq: u64,
    /// Checkpoint iteration captured at the same step boundary, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_iteration: Option<usize>,
    /// Hash of the exact serialized checkpoint state captured at this boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    /// Capture time (Unix ms).
    pub created_at_ms: u64,
    /// Application policy/version label.
    pub policy_version: String,
    /// Relative workspace path inside the snapshot.
    pub workspace: String,
    /// Content hash of the captured workspace, when recorded by 0.36.0+.
    /// Restore recomputes it and refuses a snapshot whose files changed after
    /// capture. Manifests without it are refused: snapshots are new in 0.36,
    /// so there is no pre-hash format to stay compatible with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    /// Caller-declared tool-state artifact names (legacy, informational).
    #[serde(default)]
    pub tool_state: Vec<String>,
    /// External state captured from each stateful tool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_states: Vec<ToolStateEntry>,
}

/// Snapshot failure.
#[derive(Debug, thiserror::Error)]
pub enum EnvironmentError {
    /// Filesystem failure.
    #[error("environment: {0}")]
    Io(String),
    /// A path escaped the adapter root or was a symlink.
    #[error("environment path rejected: {0}")]
    Path(String),
    /// Snapshot not found.
    #[error("environment snapshot not found: {0}")]
    NotFound(String),
    /// The target directory already exists.
    #[error("branch target already exists: {0}")]
    Exists(String),
}

/// Stable content hash used to verify that a workspace still matches a saved
/// checkpoint boundary.
pub(crate) fn workspace_content_hash(root: &Path) -> Result<String, EnvironmentError> {
    fn walk(
        root: &Path,
        current: &Path,
        entries: &mut Vec<(String, String)>,
    ) -> Result<(), EnvironmentError> {
        for entry in
            std::fs::read_dir(current).map_err(|error| EnvironmentError::Io(error.to_string()))?
        {
            let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path)
                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
            let relative = path
                .strip_prefix(root)
                .map_err(|error| EnvironmentError::Path(error.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            if metadata.file_type().is_symlink() {
                // Hashing is used for the checkpoint boundary; a symlink in the
                // workspace must not fail an ordinary run. Snapshots still reject
                // symlinks when copying (they cannot be represented safely).
                let target = std::fs::read_link(&path)
                    .map_err(|error| EnvironmentError::Io(error.to_string()))?;
                entries.push((relative, format!("link:{}", target.to_string_lossy())));
            } else if metadata.is_dir() {
                entries.push((relative, "directory".to_string()));
                walk(root, &path, entries)?;
            } else if metadata.is_file() {
                entries.push((relative, hash_file(&path)?));
            } else {
                // Sockets, FIFOs and platform-specific entries are recorded as an
                // opaque marker instead of failing the checkpoint boundary.
                entries.push((relative, "special".to_string()));
            }
        }
        Ok(())
    }

    let root = root
        .canonicalize()
        .map_err(|error| EnvironmentError::Io(error.to_string()))?;
    let mut entries = Vec::new();
    walk(&root, &root, &mut entries)?;
    entries.sort();
    let serialized =
        serde_json::to_string(&entries).map_err(|error| EnvironmentError::Io(error.to_string()))?;
    Ok(lc_shared::decision::content_hash(&serialized))
}

/// Managed local working-directory adapter.
pub struct LocalWorkspaceAdapter {
    root: PathBuf,
}

impl LocalWorkspaceAdapter {
    /// Creates the adapter root.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, EnvironmentError> {
        let root = root.into();
        std::fs::create_dir_all(root.join("snapshots"))
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let root = root
            .canonicalize()
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        Ok(Self { root })
    }

    /// Captures `workdir` (which must be inside the adapter root).
    pub fn capture(
        &self,
        run_id: &str,
        seq: u64,
        policy_version: &str,
        workdir: &Path,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        self.capture_inner(
            run_id,
            seq,
            None,
            None,
            policy_version,
            workdir,
            Vec::new(),
            SnapshotPolicy::default(),
        )
    }

    /// Captures with an explicit size policy.
    pub fn capture_with_policy(
        &self,
        run_id: &str,
        seq: u64,
        policy_version: &str,
        workdir: &Path,
        policy: SnapshotPolicy,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        self.capture_inner(
            run_id,
            seq,
            None,
            None,
            policy_version,
            workdir,
            Vec::new(),
            policy,
        )
    }

    /// Captures a workspace together with external tool state.
    pub fn capture_with_tool_state(
        &self,
        run_id: &str,
        seq: u64,
        policy_version: &str,
        workdir: &Path,
        tool_states: Vec<ToolStateEntry>,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        self.capture_inner(
            run_id,
            seq,
            None,
            None,
            policy_version,
            workdir,
            tool_states,
            SnapshotPolicy::default(),
        )
    }

    /// Captures a workspace and records the current checkpoint identity.
    /// Called by `AgentExecutor::capture_environment_snapshot` while it holds
    /// the exclusive execution-boundary guard.
    pub(crate) fn capture_for_checkpoint(
        &self,
        checkpoint: &AgentRunState,
        seq: u64,
        policy_version: &str,
        workdir: &Path,
        tool_states: Vec<ToolStateEntry>,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        let run_id = checkpoint
            .run_id
            .as_deref()
            .ok_or_else(|| EnvironmentError::Path("checkpoint has no stable run id".to_string()))?;
        if !crate::durable::is_valid_run_id(run_id) {
            return Err(EnvironmentError::Path(
                "checkpoint run id is invalid".to_string(),
            ));
        }
        if !checkpoint.pending_actions.is_empty() {
            return Err(EnvironmentError::Path(
                "cannot capture a branch while checkpoint actions are pending".to_string(),
            ));
        }
        let checkpoint_id = checkpoint
            .stable_checkpoint_id()
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        self.capture_inner(
            run_id,
            seq,
            Some(checkpoint.iteration),
            Some(checkpoint_id),
            policy_version,
            workdir,
            tool_states,
            SnapshotPolicy::default(),
        )
    }

    #[allow(clippy::too_many_arguments)] // Each parameter is a distinct snapshot identity input.
    fn capture_inner(
        &self,
        run_id: &str,
        seq: u64,
        checkpoint_iteration: Option<usize>,
        checkpoint_id: Option<String>,
        policy_version: &str,
        workdir: &Path,
        tool_states: Vec<ToolStateEntry>,
        policy: SnapshotPolicy,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        let workdir = self.ensure_inside(workdir)?;
        if let Some(max_bytes) = policy.max_bytes {
            let bytes = tree_size(&workdir)?;
            if bytes > max_bytes {
                return Err(EnvironmentError::Path(format!(
                    "workspace is {bytes} bytes, above the snapshot limit of {max_bytes}"
                )));
            }
        }
        let id = format!("{}-{seq}-{}", encode_id(run_id), unique_suffix());
        let snapshot_dir = self.root.join("snapshots").join(encode_id(&id));
        let workspace = snapshot_dir.join("workspace");
        // Capturing the adapter root would create the snapshot inside the source
        // and copy it into itself. Refuse before creating any directory.
        if workspace.starts_with(&workdir) {
            return Err(EnvironmentError::Path(format!(
                "snapshot destination {} is inside the captured workspace {}",
                workspace.display(),
                workdir.display()
            )));
        }
        // Serialize publication with garbage collection (in this process and
        // across cooperating processes). Without this, GC can observe an object
        // that is published but not yet linked into a snapshot workspace, and
        // delete it between the two steps.
        let _root_lock = self.lock_root()?;
        let source_before = workspace_content_hash(&workdir)?;
        std::fs::create_dir_all(&snapshot_dir)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        copy_tree_dedup(&workdir, &workspace, &self.root.join("objects"))?;
        let source_after = workspace_content_hash(&workdir)?;
        if source_before != source_after {
            let _ = std::fs::remove_dir_all(&snapshot_dir);
            return Err(EnvironmentError::Path(
                "workspace changed while the snapshot was being captured".to_string(),
            ));
        }
        let content_hash = Some(workspace_content_hash(&workspace)?);
        let snapshot = EnvironmentSnapshot {
            id,
            run_id: run_id.to_string(),
            seq,
            checkpoint_iteration,
            checkpoint_id,
            created_at_ms: now_ms(),
            policy_version: policy_version.to_string(),
            workspace: "workspace".to_string(),
            content_hash,
            tool_state: Vec::new(),
            tool_states,
        };
        let manifest = serde_json::to_vec_pretty(&snapshot)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        std::fs::write(snapshot_dir.join("snapshot.json"), manifest)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        Ok(snapshot)
    }

    /// Restores a snapshot into a new, empty destination directory.
    pub fn restore(
        &self,
        snapshot: &EnvironmentSnapshot,
        destination: &Path,
    ) -> Result<(), EnvironmentError> {
        let stored = self.load(&snapshot.id)?;
        if stored != *snapshot {
            return Err(EnvironmentError::Path(
                "snapshot metadata does not match the stored manifest".to_string(),
            ));
        }
        if snapshot.workspace != "workspace" {
            return Err(EnvironmentError::Path(
                "snapshot workspace must be the managed workspace directory".to_string(),
            ));
        }
        let snapshot_dir = self
            .root
            .join("snapshots")
            .join(encode_id(&snapshot.id))
            .canonicalize()
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let workspace = snapshot_dir.join("workspace");
        let metadata = std::fs::symlink_metadata(&workspace).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                EnvironmentError::NotFound(snapshot.id.clone())
            } else {
                EnvironmentError::Io(error.to_string())
            }
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(EnvironmentError::Path(format!(
                "snapshot workspace is not a managed directory: {}",
                workspace.display()
            )));
        }
        let canonical_workspace = workspace
            .canonicalize()
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if !canonical_workspace.starts_with(&snapshot_dir) {
            return Err(EnvironmentError::Path(format!(
                "{} is outside snapshot {}",
                canonical_workspace.display(),
                snapshot_dir.display()
            )));
        }
        let Some(expected) = &stored.content_hash else {
            return Err(EnvironmentError::Path(format!(
                "snapshot {} has no content hash; recapture it before restoring",
                snapshot.id
            )));
        };
        let actual = workspace_content_hash(&canonical_workspace)?;
        if actual != *expected {
            return Err(EnvironmentError::Path(format!(
                "snapshot {} workspace content does not match its manifest",
                snapshot.id
            )));
        }
        if destination.exists() {
            return Err(EnvironmentError::Exists(destination.display().to_string()));
        }
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        }
        std::fs::create_dir(destination).map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                EnvironmentError::Exists(destination.display().to_string())
            } else {
                EnvironmentError::Io(error.to_string())
            }
        })?;
        if let Err(error) = copy_tree(&canonical_workspace, destination) {
            let _ = std::fs::remove_dir_all(destination);
            return Err(error);
        }
        Ok(())
    }

    /// Loads a snapshot manifest.
    pub fn load(&self, id: &str) -> Result<EnvironmentSnapshot, EnvironmentError> {
        let path = self
            .root
            .join("snapshots")
            .join(encode_id(id))
            .join("snapshot.json");
        let bytes = std::fs::read(&path).map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => EnvironmentError::NotFound(id.to_string()),
            _ => EnvironmentError::Io(error.to_string()),
        })?;
        serde_json::from_slice(&bytes).map_err(|error| EnvironmentError::Io(error.to_string()))
    }

    /// Reports object/snapshot counts and object bytes for capacity planning.
    ///
    /// Every directory under `snapshots/` counts, including an interrupted
    /// capture that never wrote `snapshot.json`; such a directory has to be
    /// removed by the operator before the count reflects published snapshots.
    pub fn storage_usage(&self) -> Result<SnapshotStorageUsage, EnvironmentError> {
        let mut usage = SnapshotStorageUsage::default();
        let objects = self.root.join("objects");
        if let Ok(entries) = std::fs::read_dir(&objects) {
            for entry in entries.flatten() {
                let metadata = entry.metadata().map_err(|error| {
                    EnvironmentError::Io(format!("{}: {error}", entry.path().display()))
                })?;
                if metadata.is_file() && !entry.file_name().to_string_lossy().starts_with('.') {
                    usage.objects += 1;
                    usage.object_bytes = usage.object_bytes.saturating_add(metadata.len());
                }
            }
        }
        let snapshots = self.root.join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            usage.snapshots = entries
                .flatten()
                .filter(|entry| entry.path().is_dir())
                .count();
        }
        Ok(usage)
    }

    /// Removes content-addressed objects that no snapshot workspace references.
    ///
    /// Snapshots are immutable; deleting a snapshot directory (outside this
    /// adapter) makes its exclusive objects collectable. Returns the number of
    /// removed objects.
    pub fn garbage_collect_objects(&self) -> Result<usize, EnvironmentError> {
        let _root_lock = self.lock_root()?;
        let mut referenced = std::collections::HashSet::new();
        let snapshots = self.root.join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            for entry in entries.flatten() {
                let workspace = entry.path().join("workspace");
                if !workspace.is_dir() {
                    continue;
                }
                collect_object_keys(&workspace, &mut referenced)?;
            }
        }
        let objects = self.root.join("objects");
        let mut removed = 0;
        if let Ok(entries) = std::fs::read_dir(&objects) {
            let entries: Vec<_> = entries.flatten().collect();
            for entry in entries {
                let name = entry.file_name();
                if name.to_string_lossy().starts_with('.') {
                    continue;
                }
                if !referenced.contains(name.to_string_lossy().as_ref()) {
                    std::fs::remove_file(entry.path())
                        .map_err(|error| EnvironmentError::Io(error.to_string()))?;
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }

    /// Takes the adapter-wide snapshot lock shared by capture and GC.
    ///
    /// The returned file releases the lock on drop. Waiting is bounded so a
    /// crashed holder cannot stall the process forever; the OS releases the
    /// lock when the holding process exits.
    fn lock_root(&self) -> Result<std::fs::File, EnvironmentError> {
        let path = self.root.join(".snapshot.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| EnvironmentError::Io(format!("open {}: {error}", path.display())))?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(file),
                Err(fs4::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(EnvironmentError::Io(
                            "timed out waiting for the snapshot directory lock".to_string(),
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(fs4::TryLockError::Error(error)) => {
                    return Err(EnvironmentError::Io(format!(
                        "lock {}: {error}",
                        path.display()
                    )))
                }
            }
        }
    }

    fn ensure_inside(&self, path: &Path) -> Result<PathBuf, EnvironmentError> {
        let canonical = path
            .canonicalize()
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if !canonical.starts_with(&self.root) {
            return Err(EnvironmentError::Path(format!(
                "{} is outside {}",
                canonical.display(),
                self.root.display()
            )));
        }
        Ok(canonical)
    }
}

/// Streams a file into the same FNV-1a fingerprint used by `content_hash`
/// without loading the whole file into memory.
fn hash_file(path: &Path) -> Result<String, EnvironmentError> {
    use std::io::Read;

    let mut file = std::fs::File::open(path)
        .map_err(|error| EnvironmentError::Io(format!("{}: {error}", path.display())))?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| EnvironmentError::Io(format!("{}: {error}", path.display())))?;
        if read == 0 {
            break;
        }
        for byte in &buffer[..read] {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}

fn collect_object_keys(
    root: &Path,
    keys: &mut std::collections::HashSet<String>,
) -> Result<(), EnvironmentError> {
    for entry in std::fs::read_dir(root)
        .map_err(|error| EnvironmentError::Io(format!("{}: {error}", root.display())))?
    {
        let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if metadata.is_dir() {
            collect_object_keys(&path, keys)?;
        } else if metadata.is_file() {
            let hash = hash_file(&path)?;
            keys.insert(format!("{}-{}", hash.replace(':', "-"), metadata.len()));
        }
    }
    Ok(())
}

fn tree_size(root: &Path) -> Result<u64, EnvironmentError> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(root)
        .map_err(|error| EnvironmentError::Io(format!("{}: {error}", root.display())))?
    {
        let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if metadata.file_type().is_symlink() {
            continue;
        }
        if metadata.is_dir() {
            total = total.saturating_add(tree_size(&path)?);
        } else if metadata.is_file() {
            total = total.saturating_add(metadata.len());
        }
    }
    Ok(total)
}

/// Copies a tree while storing each file once in a content-addressed object
/// directory. Identical files across snapshots share one object via hard links;
/// if hard links are unavailable the snapshot still falls back to a copy.
fn copy_tree_dedup(
    source: &Path,
    destination: &Path,
    objects: &Path,
) -> Result<(), EnvironmentError> {
    if destination.starts_with(source) {
        return Err(EnvironmentError::Path(format!(
            "cannot copy {} into itself ({})",
            source.display(),
            destination.display()
        )));
    }
    std::fs::create_dir_all(destination)
        .map_err(|error| EnvironmentError::Io(error.to_string()))?;
    std::fs::create_dir_all(objects).map_err(|error| EnvironmentError::Io(error.to_string()))?;
    for entry in
        std::fs::read_dir(source).map_err(|error| EnvironmentError::Io(error.to_string()))?
    {
        let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if metadata.file_type().is_symlink() {
            return Err(EnvironmentError::Path(format!(
                "symbolic link rejected: {}",
                path.display()
            )));
        }
        let target = destination.join(entry.file_name());
        if metadata.is_dir() {
            copy_tree_dedup(&path, &target, objects)?;
        } else if metadata.is_file() {
            let hash = hash_file(&path)?;
            // Include the size so two different byte streams that collide on
            // the non-cryptographic FNV value cannot share an object.
            let object = objects.join(format!("{}-{}", hash.replace(':', "-"), metadata.len()));
            if !object.exists() {
                let tmp = objects.join(format!(".{}.tmp", unique_suffix()));
                std::fs::copy(&path, &tmp)
                    .map_err(|error| EnvironmentError::Io(error.to_string()))?;
                let mut published = false;
                for attempt in 0..100 {
                    match std::fs::hard_link(&tmp, &object) {
                        Ok(()) => {
                            published = true;
                            break;
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                            // Another concurrent capture published the same object.
                            published = true;
                            break;
                        }
                        Err(error)
                            if error.kind() == std::io::ErrorKind::PermissionDenied
                                || error.raw_os_error() == Some(32) =>
                        {
                            // Windows sharing violation while another capture is
                            // publishing the same object; retry briefly.
                            if object.exists() {
                                published = true;
                                break;
                            }
                            if attempt == 99 {
                                let _ = std::fs::remove_file(&tmp);
                                return Err(EnvironmentError::Io(format!(
                                    "publish object {}: {error}",
                                    object.display()
                                )));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(_) => {
                            // Filesystems without hard links: publish with a rename.
                            if object.exists() {
                                published = true;
                                break;
                            }
                            std::fs::rename(&tmp, &object)
                                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
                            published = true;
                            break;
                        }
                    }
                }
                let _ = std::fs::remove_file(&tmp);
                if !published {
                    return Err(EnvironmentError::Io(format!(
                        "could not publish snapshot object {}",
                        object.display()
                    )));
                }
            }
            if std::fs::hard_link(&object, &target).is_err() {
                std::fs::copy(&path, &target)
                    .map_err(|error| EnvironmentError::Io(error.to_string()))?;
            }
        }
    }
    Ok(())
}

fn copy_tree(source: &Path, destination: &Path) -> Result<(), EnvironmentError> {
    // Defense in depth: never walk into the destination as part of the source.
    if destination.starts_with(source) {
        return Err(EnvironmentError::Path(format!(
            "cannot copy {} into itself ({})",
            source.display(),
            destination.display()
        )));
    }
    std::fs::create_dir_all(destination)
        .map_err(|error| EnvironmentError::Io(error.to_string()))?;
    for entry in
        std::fs::read_dir(source).map_err(|error| EnvironmentError::Io(error.to_string()))?
    {
        let entry = entry.map_err(|error| EnvironmentError::Io(error.to_string()))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        if meta.file_type().is_symlink() {
            return Err(EnvironmentError::Path(format!(
                "symbolic link rejected: {}",
                path.display()
            )));
        }
        let target = destination.join(entry.file_name());
        if meta.is_dir() {
            copy_tree(&path, &target)?;
        } else if meta.is_file() {
            std::fs::copy(&path, &target)
                .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        }
    }
    Ok(())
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

/// Creates an isolated branch checkpoint state.
///
/// The source state must not be completed. The returned state carries the new
/// run id and can be saved under a distinct thread id; the source checkpoint is
/// unchanged.
pub fn branch_state(
    source: &crate::executor::AgentRunState,
    new_run_id: &str,
) -> Result<crate::executor::AgentRunState, EnvironmentError> {
    if source.completed {
        return Err(EnvironmentError::Path(
            "completed checkpoints cannot be branched".to_string(),
        ));
    }
    if !crate::durable::is_valid_run_id(new_run_id)
        || new_run_id == source.run_id.as_deref().unwrap_or("")
    {
        return Err(EnvironmentError::Path(
            "branch needs a distinct run id containing only ASCII letters, digits, '-' or '_'"
                .to_string(),
        ));
    }
    let mut branch = source.clone();
    branch.parent_run_id = source.run_id.clone();
    branch.source_checkpoint_id = source.stable_checkpoint_id().ok();
    branch.run_id = Some(new_run_id.to_string());
    branch.completed = false;
    Ok(branch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(root: &Path, name: &str) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        std::fs::write(dir.join("src/lib.rs"), "pub fn x() {}").unwrap();
        dir
    }

    #[cfg(unix)]
    #[test]
    fn workspace_hash_tolerates_symlinks_but_snapshots_reject_them() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = workspace(managed.as_path(), "work");
        std::os::unix::fs::symlink("src/lib.rs", source.join("link")).unwrap();

        assert!(
            workspace_content_hash(&source).is_ok(),
            "the checkpoint boundary hash must tolerate symlinks"
        );
        assert!(
            matches!(
                adapter.capture("run-1", 0, "p", &source),
                Err(EnvironmentError::Path(_))
            ),
            "a snapshot copy still cannot represent a symlink"
        );
    }

    #[test]
    fn capture_and_restore_two_isolated_branches() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source = workspace(root.path().join("managed").as_path(), "work");
        let snapshot = adapter.capture("run-1", 7, "policy-v1", &source).unwrap();
        assert_eq!(snapshot.run_id, "run-1");
        assert_eq!(snapshot.seq, 7);

        let branch_a = root.path().join("managed/branch-a");
        let branch_b = root.path().join("managed/branch-b");
        adapter.restore(&snapshot, &branch_a).unwrap();
        adapter.restore(&snapshot, &branch_b).unwrap();
        std::fs::write(branch_a.join("src/lib.rs"), "changed").unwrap();
        assert_eq!(
            std::fs::read_to_string(branch_b.join("src/lib.rs")).unwrap(),
            "pub fn x() {}"
        );
        assert!(adapter.restore(&snapshot, &branch_a).is_err());
    }

    #[test]
    fn paths_outside_the_root_and_symlinks_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let outside = workspace(root.path(), "outside");
        assert!(matches!(
            adapter.capture("run-1", 0, "p", &outside),
            Err(EnvironmentError::Path(_))
        ));

        let inside = root.path().join("managed/linked");
        std::fs::create_dir_all(&inside).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.path().join("outside"), inside.join("link")).unwrap();
        #[cfg(unix)]
        assert!(matches!(
            adapter.capture("run-1", 0, "p", &inside),
            Err(EnvironmentError::Path(_))
        ));
    }

    #[test]
    fn capture_rejects_a_snapshot_inside_the_source_workspace() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        // The adapter root itself is a legal "@inside" path, but capturing it
        // would put the snapshot under the source and recurse into itself.
        let error = adapter.capture("run-1", 0, "p", &managed).unwrap_err();
        assert!(matches!(error, EnvironmentError::Path(_)), "{error}");
        assert!(
            error.to_string().contains("inside the captured workspace"),
            "{error}"
        );
        assert!(
            !managed
                .join("snapshots")
                .read_dir()
                .unwrap()
                .any(|entry| entry.is_ok()),
            "the rejected capture must not create a snapshot directory"
        );
    }

    #[test]
    fn restore_rejects_a_tampered_snapshot_workspace() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = workspace(managed.as_path(), "work");
        let snapshot = adapter.capture("run-1", 1, "p", &source).unwrap();
        assert!(snapshot.content_hash.is_some());

        let snapshot_dir = std::fs::read_dir(managed.join("snapshots"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        std::fs::write(snapshot_dir.join("workspace/src/lib.rs"), "tampered").unwrap();

        let destination = managed.join("branch");
        let error = adapter.restore(&snapshot, &destination).unwrap_err();
        assert!(
            error.to_string().contains("does not match its manifest"),
            "{error}"
        );
        assert!(
            !destination.exists(),
            "a rejected restore must not create the destination"
        );
    }

    #[test]
    fn restore_rejects_a_manifest_without_a_content_hash() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = workspace(managed.as_path(), "work");
        let snapshot = adapter.capture("run-1", 1, "p", &source).unwrap();

        let snapshot_dir = std::fs::read_dir(managed.join("snapshots"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let manifest_path = snapshot_dir.join("snapshot.json");
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        value.as_object_mut().unwrap().remove("content_hash");
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();

        let mut legacy = snapshot;
        legacy.content_hash = None;
        let destination = managed.join("branch");
        let error = adapter.restore(&legacy, &destination).unwrap_err();
        assert!(error.to_string().contains("no content hash"), "{error}");
        assert!(!destination.exists());
    }

    #[test]
    fn capture_deduplicates_files_and_enforces_the_size_limit() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = workspace(&managed, "work");
        std::fs::write(source.join("a.txt"), b"same content").unwrap();
        std::fs::write(source.join("b.txt"), b"same content").unwrap();
        let snapshot = adapter.capture("run-1", 1, "p", &source).unwrap();
        let objects: Vec<_> = std::fs::read_dir(managed.join("objects"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_file())
            .collect();
        assert_eq!(
            objects.len(),
            3,
            "two identical files share one object plus Cargo.toml and src/lib.rs"
        );

        let second = adapter.capture("run-1", 2, "p", &source).unwrap();
        let objects: Vec<_> = std::fs::read_dir(managed.join("objects"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_file())
            .collect();
        assert_eq!(objects.len(), 3, "later captures reuse all objects");

        let restored = managed.join("restored");
        adapter.restore(&snapshot, &restored).unwrap();
        assert_eq!(
            std::fs::read(restored.join("a.txt")).unwrap(),
            b"same content"
        );
        assert_eq!(
            std::fs::read(restored.join("b.txt")).unwrap(),
            b"same content"
        );
        assert!(adapter
            .restore(&second, &managed.join("restored-2"))
            .is_ok());

        let error = adapter
            .capture_with_policy(
                "run-1",
                3,
                "p",
                &source,
                SnapshotPolicy::default().with_max_bytes(1),
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("above the snapshot limit"),
            "{error}"
        );
    }

    #[test]
    fn concurrent_captures_share_objects_without_corruption() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = std::sync::Arc::new(LocalWorkspaceAdapter::new(&managed).unwrap());
        let source = managed.join("work");
        std::fs::create_dir_all(&source).unwrap();
        for index in 0..20 {
            std::fs::write(
                source.join(format!("file-{index}.txt")),
                format!("content-{index}"),
            )
            .unwrap();
        }
        let handles: Vec<_> = (0..8)
            .map(|index| {
                let adapter = std::sync::Arc::clone(&adapter);
                let source = source.clone();
                std::thread::spawn(move || {
                    adapter
                        .capture(&format!("run-{index}"), 0, "p", &source)
                        .unwrap()
                })
            })
            .collect();
        let snapshots: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let usage = adapter.storage_usage().unwrap();
        assert_eq!(usage.snapshots, 8);
        assert_eq!(usage.objects, 20, "no duplicate or partial objects");
        for (index, snapshot) in snapshots.iter().enumerate() {
            let destination = managed.join(format!("restored-{index}"));
            adapter.restore(snapshot, &destination).unwrap();
            assert_eq!(
                std::fs::read_to_string(destination.join("file-7.txt")).unwrap(),
                "content-7"
            );
        }
    }

    #[test]
    fn garbage_collection_removes_only_unreferenced_objects() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = managed.join("work");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("only-a.txt"), "a").unwrap();
        let first = adapter.capture("run-1", 0, "p", &source).unwrap();
        std::fs::write(source.join("only-a.txt"), "b").unwrap();
        let second = adapter.capture("run-1", 1, "p", &source).unwrap();

        std::fs::remove_dir_all(managed.join("snapshots").join(encode_id(&first.id))).unwrap();
        let removed = adapter.garbage_collect_objects().unwrap();
        assert!(removed >= 1, "the exclusive first object should be removed");
        let restored = managed.join("restored");
        adapter.restore(&second, &restored).unwrap();
        assert_eq!(
            std::fs::read_to_string(restored.join("only-a.txt")).unwrap(),
            "b"
        );
    }

    #[test]
    fn garbage_collection_does_not_corrupt_concurrent_captures() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = std::sync::Arc::new(LocalWorkspaceAdapter::new(&managed).unwrap());
        let source = managed.join("work");
        std::fs::create_dir_all(&source).unwrap();
        for index in 0..10 {
            std::fs::write(
                source.join(format!("file-{index}.txt")),
                format!("content-{index}"),
            )
            .unwrap();
        }

        let mut writers = Vec::new();
        for writer in 0..4 {
            let adapter = std::sync::Arc::clone(&adapter);
            let source = source.clone();
            writers.push(std::thread::spawn(move || {
                for seq in 0..5 {
                    adapter
                        .capture(&format!("run-{writer}"), seq, "p", &source)
                        .unwrap();
                }
            }));
        }
        let collector = {
            let adapter = std::sync::Arc::clone(&adapter);
            std::thread::spawn(move || {
                for _ in 0..10 {
                    adapter.garbage_collect_objects().unwrap();
                }
            })
        };
        for writer in writers {
            writer.join().unwrap();
        }
        collector.join().unwrap();

        let usage = adapter.storage_usage().unwrap();
        assert_eq!(usage.snapshots, 20, "no capture may be lost to GC");
        assert_eq!(usage.objects, 10, "every live object must survive");
        let snapshots = managed.join("snapshots");
        for entry in std::fs::read_dir(&snapshots).unwrap().flatten() {
            // The directory name is the encoded snapshot id; decode by reading
            // the manifest instead of re-encoding the directory name.
            let manifest = std::fs::read(entry.path().join("snapshot.json")).unwrap();
            let snapshot: EnvironmentSnapshot = serde_json::from_slice(&manifest).unwrap();
            let destination = managed.join(format!("restored-{}", snapshot.id));
            adapter.restore(&snapshot, &destination).unwrap();
            assert_eq!(
                std::fs::read_to_string(destination.join("file-3.txt")).unwrap(),
                "content-3"
            );
        }
    }

    #[test]
    fn capture_rejects_a_workspace_changed_by_an_external_writer() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = std::sync::Arc::new(LocalWorkspaceAdapter::new(&managed).unwrap());
        let source = managed.join("work");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("file.txt"), "initial").unwrap();
        let writer = {
            let source = source.clone();
            std::thread::spawn(move || {
                for counter in 0..100u64 {
                    // New files avoid Windows sharing violations with the
                    // concurrent capture and still change the workspace hash.
                    std::fs::write(
                        source.join(format!("writer-{counter}.txt")),
                        counter.to_string(),
                    )
                    .unwrap();
                }
            })
        };
        let mut outcomes = Vec::new();
        for index in 0..20 {
            outcomes.push(adapter.capture(&format!("run-{index}"), 0, "p", &source));
        }
        writer.join().unwrap();
        for (index, outcome) in outcomes.into_iter().enumerate() {
            match outcome {
                Ok(snapshot) => {
                    let destination = managed.join(format!("restored-{index}"));
                    adapter.restore(&snapshot, &destination).unwrap();
                }
                Err(error) => {
                    assert!(
                        error.to_string().contains("changed while the snapshot")
                            || error.to_string().contains("content does not match"),
                        "{error}"
                    );
                }
            }
        }
    }

    #[test]
    fn snapshot_benchmark_reports_scale() {
        let root = tempfile::tempdir().unwrap();
        let managed = root.path().join("managed");
        let adapter = LocalWorkspaceAdapter::new(&managed).unwrap();
        let source = managed.join("work");
        std::fs::create_dir_all(&source).unwrap();
        let payload = vec![b'x'; 4096];
        for index in 0..200 {
            std::fs::write(source.join(format!("file-{index}.bin")), &payload).unwrap();
        }
        let started = std::time::Instant::now();
        let snapshot = adapter.capture("bench", 0, "bench", &source).unwrap();
        let elapsed = started.elapsed();
        let usage = adapter.storage_usage().unwrap();
        eprintln!(
            "[snapshot-benchmark] files=200 bytes=819200 elapsed_ms={} objects={} object_bytes={}",
            elapsed.as_millis(),
            usage.objects,
            usage.object_bytes
        );
        assert_eq!(usage.objects, 1, "identical files share one object");
        assert!(usage.object_bytes <= 819_200);
        let destination = managed.join("restored");
        adapter.restore(&snapshot, &destination).unwrap();
        assert_eq!(
            std::fs::read(destination.join("file-199.bin"))
                .unwrap()
                .len(),
            4096
        );
    }

    #[test]
    fn restore_rejects_modified_snapshot_workspace_path() {
        let root = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(root.path().join("managed")).unwrap();
        let source = workspace(root.path().join("managed").as_path(), "work");
        let snapshot = adapter.capture("run-1", 1, "p", &source).unwrap();
        let destination = root.path().join("managed/branch");
        let mut forged = snapshot.clone();
        forged.workspace = "../../work".to_string();
        assert!(matches!(
            adapter.restore(&forged, &destination),
            Err(EnvironmentError::Path(_))
        ));
        assert!(!destination.exists());
    }
}
