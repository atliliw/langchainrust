//! Version-bound Docker workspaces. Merges produce a new workspace.
use super::*;
use std::collections::BTreeSet;

/// A persisted reference to a regular-file snapshot of a Docker workspace.
/// Hosts must keep this reference in trusted, authorized storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceSnapshot {
    id: String,
    version: String,
}

impl WorkspaceSnapshot {
    /// The content version of the captured workspace.
    pub fn version(&self) -> &str {
        &self.version
    }
}

impl DockerExecutionEnvironment {
    /// Captures a version into a separate directory that is never mounted for
    /// commands. The working directory is left untouched.
    pub async fn snapshot_workspace(
        &self,
        source: &EnvironmentHandle,
        expected_version: &str,
    ) -> Result<WorkspaceSnapshot, EnvironmentError> {
        let (_source_lock, root) = self.lock(source)?;
        self.require_idle(&source.env_id).await?;
        let manifest = checked_version(&root, expected_version)?;
        let parent = self.snapshot_root()?;
        loop {
            let counter = self.counter.fetch_add(1, Ordering::Relaxed);
            let id = format!("snap-{}-{counter}-{}", std::process::id(), now_ns());
            let copy = parent.join(&id);
            let _lock = self.lock_snapshot(&id)?;
            match std::fs::create_dir(&copy) {
                Ok(()) => {
                    if let Err(error) = copy_snapshot(&root, &copy, &manifest) {
                        let _ = std::fs::remove_dir_all(&copy);
                        return Err(error);
                    }
                    return Ok(WorkspaceSnapshot {
                        id,
                        version: manifest.workspace_version,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(io(error)),
            }
        }
    }

    /// Creates a new workspace from a snapshot. It does not overwrite a live
    /// workspace. The host may switch its recorded handle after verifying it.
    pub fn restore_workspace(
        &self,
        snapshot: &WorkspaceSnapshot,
    ) -> Result<EnvironmentHandle, EnvironmentError> {
        let _lock = self.lock_snapshot(&snapshot.id)?;
        let path = self.snapshot_root()?.join(&snapshot.id);
        let manifest = checked_version(&path, &snapshot.version)?;
        self.materialize(|destination| copy_snapshot(&path, destination, &manifest))
    }

    /// Releases a saved snapshot after checking the supplied version. Existing
    /// workspaces restored from the snapshot remain independent.
    pub fn discard_snapshot(&self, snapshot: &WorkspaceSnapshot) -> Result<(), EnvironmentError> {
        let _lock = self.lock_snapshot(&snapshot.id)?;
        let path = self.snapshot_root()?.join(&snapshot.id);
        match std::fs::symlink_metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(io(error)),
            Ok(_) => {}
        }
        checked_version(&path, &snapshot.version)?;
        std::fs::remove_dir_all(path).map_err(io)
    }

    /// Merges independent regular-file changes against a recorded base.
    /// Divergent edits to the same path and file/directory collisions are
    /// rejected. The inputs remain intact on success and on failure.
    pub async fn merge_workspaces(
        &self,
        base: &WorkspaceSnapshot,
        left: &EnvironmentHandle,
        left_version: &str,
        right: &EnvironmentHandle,
        right_version: &str,
    ) -> Result<EnvironmentHandle, EnvironmentError> {
        if left.env_id == right.env_id {
            return Err(EnvironmentError::Conflict(
                "merge inputs must be independent".into(),
            ));
        }
        let _base_lock = self.lock_snapshot(&base.id)?;
        let base_path = self.snapshot_root()?.join(&base.id);
        let (_left_lock, left_path) = self.lock(left)?;
        let (_right_lock, right_path) = self.lock(right)?;
        self.require_idle(&left.env_id).await?;
        self.require_idle(&right.env_id).await?;
        let base_manifest = checked_version(&base_path, &base.version)?;
        let left_manifest = checked_version(&left_path, left_version)?;
        let right_manifest = checked_version(&right_path, right_version)?;
        self.materialize(|destination| {
            merge_file_versions(
                &base_manifest,
                (&left_path, &left_manifest),
                (&right_path, &right_manifest),
                destination,
            )?;
            checked_version(&base_path, &base.version)?;
            checked_version(&left_path, left_version)?;
            checked_version(&right_path, right_version)?;
            Ok(())
        })
    }

    fn materialize(
        &self,
        f: impl FnOnce(&Path) -> Result<(), EnvironmentError>,
    ) -> Result<EnvironmentHandle, EnvironmentError> {
        let handle = self.allocate()?;
        let (_lock, path) = self.lock(&handle)?;
        match f(&path) {
            Ok(()) => Ok(handle),
            Err(error) => {
                let _ = std::fs::remove_dir_all(path);
                Err(error)
            }
        }
    }

    fn snapshot_root(&self) -> Result<PathBuf, EnvironmentError> {
        let path = self.root.join(".snapshots");
        std::fs::create_dir_all(&path).map_err(io)?;
        if !std::fs::symlink_metadata(&path).map_err(io)?.is_dir()
            || path.canonicalize().map_err(io)? != path
        {
            return Err(EnvironmentError::StateMismatch(
                "invalid snapshot root".into(),
            ));
        }
        Ok(path)
    }

    fn lock_snapshot(&self, id: &str) -> Result<File, EnvironmentError> {
        if id.len() > 96
            || !id.strip_prefix("snap-").is_some_and(|tail| {
                !tail.is_empty()
                    && tail
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || byte == b'-')
            })
        {
            return Err(EnvironmentError::InvalidSessionId(id.into()));
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join(".locks").join(id))
            .map_err(io)?;
        match FileExt::try_lock(&file) {
            Ok(()) => Ok(file),
            Err(TryLockError::WouldBlock) => Err(EnvironmentError::SessionBusy(id.into())),
            Err(TryLockError::Error(error)) => Err(io(error)),
        }
    }
}

fn checked_version(path: &Path, version: &str) -> Result<WorkspaceManifest, EnvironmentError> {
    let manifest = manifest_checked(path)?;
    if manifest.workspace_version != version {
        return Err(EnvironmentError::Conflict(
            "workspace content version changed".into(),
        ));
    }
    Ok(manifest)
}

fn merge_file_versions(
    base: &WorkspaceManifest,
    left: (&Path, &WorkspaceManifest),
    right: (&Path, &WorkspaceManifest),
    destination: &Path,
) -> Result<(), EnvironmentError> {
    let paths = base
        .files
        .keys()
        .chain(left.1.files.keys())
        .chain(right.1.files.keys())
        .collect::<BTreeSet<_>>();
    let mut merged = BTreeMap::new();
    for name in paths {
        let base_digest = base.files.get(name);
        let left_digest = left.1.files.get(name);
        let right_digest = right.1.files.get(name);
        let (root, selected) = if left_digest == right_digest || right_digest == base_digest {
            (left.0, left_digest)
        } else if left_digest == base_digest {
            (right.0, right_digest)
        } else {
            return Err(EnvironmentError::Conflict(format!(
                "both workspaces changed {name}"
            )));
        };
        if let Some(digest) = selected {
            merged.insert(name.clone(), (root, digest.clone()));
        }
    }
    for name in merged.keys() {
        if name
            .match_indices('/')
            .any(|(index, _)| merged.contains_key(&name[..index]))
        {
            return Err(EnvironmentError::Conflict(format!(
                "file/directory collision at {name}"
            )));
        }
    }

    let mut total = 0;
    for (name, (root, digest)) in &merged {
        let bytes = read_file(root, name, digest)?;
        total += bytes.len() as u64;
        if total > COPY_LIMIT_BYTES {
            return Err(EnvironmentError::PayloadTooLarge(
                "merged workspace exceeds 128 MiB".into(),
            ));
        }
        write_snapshot_file(root, destination, name, bytes)?;
    }
    let expected = merged
        .into_iter()
        .map(|(name, (_, digest))| (name, digest))
        .collect();
    if manifest_checked(destination)?.files != expected {
        return Err(EnvironmentError::Conflict(
            "merged workspace content changed".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (tempfile::TempDir, DockerExecutionEnvironment) {
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let env = DockerExecutionEnvironment::new(
            dir.path(),
            std::env::current_exe().unwrap(),
            "unix:///docker.sock",
            format!("sha256:{}", "a".repeat(64)),
            1000,
            1000,
        )
        .unwrap();
        (dir, env)
    }

    #[test]
    fn snapshot_restores_to_a_new_version_without_overwriting_active_work() {
        let (_root, env) = setup();
        let snapshot_root = env.snapshot_root().unwrap();
        let id = "snap-1-1";
        let saved = snapshot_root.join(id);
        std::fs::create_dir(&saved).unwrap();
        std::fs::write(saved.join("answer.txt"), "base").unwrap();
        let snapshot = WorkspaceSnapshot {
            id: id.into(),
            version: manifest_checked(&saved).unwrap().workspace_version,
        };
        let first = env.restore_workspace(&snapshot).unwrap();
        let second = env.restore_workspace(&snapshot).unwrap();
        let first = PathBuf::from(first.workspace_path.unwrap());
        let second = PathBuf::from(second.workspace_path.unwrap());
        std::fs::write(first.join("answer.txt"), "branch").unwrap();
        assert_eq!(
            std::fs::read_to_string(second.join("answer.txt")).unwrap(),
            "base"
        );
        assert_eq!(
            std::fs::read_to_string(saved.join("answer.txt")).unwrap(),
            "base"
        );
        let mut wrong = snapshot.clone();
        wrong.version = "wrong".into();
        assert!(env.restore_workspace(&wrong).is_err());
        assert!(env.discard_snapshot(&wrong).is_err());
        env.discard_snapshot(&snapshot).unwrap();
        env.discard_snapshot(&snapshot).unwrap();
        assert_eq!(
            std::fs::read_to_string(first.join("answer.txt")).unwrap(),
            "branch"
        );
    }

    #[test]
    fn merge_carries_independent_changes_and_rejects_divergence_without_overwrite() {
        let (_root, env) = setup();
        let roots = [0, 1, 2, 3].map(|_| {
            let handle = env.allocate().unwrap();
            PathBuf::from(handle.workspace_path.unwrap())
        });
        let [base, left, right, destination] = roots;
        std::fs::write(base.join("delete"), "old").unwrap();
        std::fs::write(base.join("shared"), "old").unwrap();
        std::fs::write(left.join("shared"), "new").unwrap();
        std::fs::write(right.join("shared"), "new").unwrap();
        std::fs::write(left.join("left"), "added").unwrap();
        std::fs::write(right.join("right"), "added").unwrap();
        std::fs::write(right.join("delete"), "old").unwrap();
        let b = manifest_checked(&base).unwrap();
        let l = manifest_checked(&left).unwrap();
        let r = manifest_checked(&right).unwrap();
        merge_file_versions(&b, (&left, &l), (&right, &r), &destination).unwrap();
        assert!(!destination.join("delete").exists());
        assert_eq!(
            std::fs::read_to_string(destination.join("shared")).unwrap(),
            "new"
        );
        assert!(destination.join("left").exists() && destination.join("right").exists());
        std::fs::write(right.join("shared"), "other").unwrap();
        let r = manifest_checked(&right).unwrap();
        assert!(matches!(
            merge_file_versions(&b, (&left, &l), (&right, &r), &destination),
            Err(EnvironmentError::Conflict(_))
        ));
        assert_eq!(
            std::fs::read_to_string(destination.join("shared")).unwrap(),
            "new"
        );
    }
}
