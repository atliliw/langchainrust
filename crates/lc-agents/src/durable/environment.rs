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

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::executor::AgentRunState;
use serde::{Deserialize, Serialize};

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
    /// Caller-declared tool-state artifact names.
    #[serde(default)]
    pub tool_state: Vec<String>,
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
            if metadata.file_type().is_symlink() {
                return Err(EnvironmentError::Path(format!(
                    "symbolic link rejected: {}",
                    path.display()
                )));
            }
            let relative = path
                .strip_prefix(root)
                .map_err(|error| EnvironmentError::Path(error.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            if metadata.is_dir() {
                entries.push((relative, "directory".to_string()));
                walk(root, &path, entries)?;
            } else if metadata.is_file() {
                let bytes = std::fs::read(&path)
                    .map_err(|error| EnvironmentError::Io(error.to_string()))?;
                let mut encoded = String::with_capacity(bytes.len() * 2);
                for byte in &bytes {
                    let _ = write!(encoded, "{byte:02x}");
                }
                entries.push((relative, lc_shared::decision::content_hash(&encoded)));
            } else {
                return Err(EnvironmentError::Path(format!(
                    "unsupported workspace entry: {}",
                    path.display()
                )));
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
        self.capture_inner(run_id, seq, None, None, policy_version, workdir)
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
        )
    }

    fn capture_inner(
        &self,
        run_id: &str,
        seq: u64,
        checkpoint_iteration: Option<usize>,
        checkpoint_id: Option<String>,
        policy_version: &str,
        workdir: &Path,
    ) -> Result<EnvironmentSnapshot, EnvironmentError> {
        let workdir = self.ensure_inside(workdir)?;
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
        std::fs::create_dir_all(&snapshot_dir)
            .map_err(|error| EnvironmentError::Io(error.to_string()))?;
        copy_tree(&workdir, &workspace)?;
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
