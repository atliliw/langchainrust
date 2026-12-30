//! Local Docker adapter for isolated and resumable execution workspaces.
use super::*;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::process::Stdio;

#[path = "execution_env_docker_versions.rs"]
mod versions;
pub use versions::WorkspaceSnapshot;

const REQUEST_LIMIT_MS: u64 = 120_000;
const PROBE_LIMIT_MS: u64 = 10_000;
const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const COPY_LIMIT_BYTES: u64 = 128 * 1024 * 1024;

/// Isolates each command in a disposable Linux container and keeps the dedicated
/// workspace on the local host. The Docker executable, local daemon, immutable
/// image and workspace root are trusted operator configuration. Use a private
/// root on a local filesystem. Never mount untrusted host files into that root.
/// Desktop callers must enable file sharing for the configured root.
/// Interrupted commands may have changed the workspace before they stopped.
#[derive(Clone, Debug)]
pub struct DockerExecutionEnvironment {
    root: PathBuf,
    executable: PathBuf,
    daemon: String,
    image_id: String,
    user: String,
    counter: Arc<AtomicU64>,
}

/// Immutable artifact reference suitable for attaching to a run record.
/// The host remains responsible for persisting this reference and checking
/// that the requesting principal has access to the workspace before reading it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceArtifact {
    /// Environment id of the workspace containing the artifact.
    pub environment_id: String,
    /// Canonical forward-slash relative path.
    pub path: String,
    /// Content version of the complete workspace.
    pub workspace_version: String,
    /// SHA-256 digest of the artifact bytes.
    pub digest: String,
}

impl DockerExecutionEnvironment {
    /// Sets up an adapter with a local Unix/named-pipe daemon and a preloaded
    /// Linux image identified by its content id. UID and GID must be nonzero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        root: impl Into<PathBuf>,
        executable: impl Into<PathBuf>,
        daemon: impl Into<String>,
        image_id: impl Into<String>,
        uid: u32,
        gid: u32,
    ) -> Result<Self, EnvironmentError> {
        let executable = executable.into();
        let daemon = daemon.into();
        let image_id = image_id.into();
        if !executable.is_absolute()
            || !(daemon.starts_with("unix:///") || daemon.starts_with("npipe:////./pipe/"))
            || daemon.chars().any(char::is_control)
            || !image_id.strip_prefix("sha256:").is_some_and(|id| {
                id.len() == 64 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            })
            || uid == 0
            || gid == 0
        {
            return Err(EnvironmentError::Io(
                "Docker requires an absolute executable, local daemon, immutable image ID and non-root UID/GID".into(),
            ));
        }
        let root = root.into();
        let root = root.canonicalize().map_err(io)?;
        if !root.is_dir() || root.parent().is_none() {
            return Err(EnvironmentError::Io("invalid Docker workspace root".into()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = root.metadata().map_err(io)?.permissions().mode();
            if mode & 0o077 != 0 {
                return Err(EnvironmentError::Io(
                    "Docker workspace root must be private (mode 0700)".into(),
                ));
            }
        }
        // Only mount strings that cannot change Docker's comma-delimited mount
        // fields. A Docker Desktop operator must allow access to the root.
        mount_spec(&root)?;
        std::fs::create_dir_all(root.join(".locks")).map_err(io)?;
        let profile_file = root.join(".locks").join("profile");
        let mut profile = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(profile_file)
            .map_err(io)?;
        match FileExt::try_lock(&profile) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(EnvironmentError::SessionBusy(
                    "workspace deployment profile".into(),
                ))
            }
            Err(TryLockError::Error(error)) => return Err(io(error)),
        }
        use std::io::Write as _;
        let expected = format!("docker-workspace-v1\n{daemon}\n{image_id}\n{uid}:{gid}\n");
        let mut saved = String::new();
        Read::by_ref(&mut profile)
            .take(8192)
            .read_to_string(&mut saved)
            .map_err(io)?;
        if saved.is_empty() {
            profile.write_all(expected.as_bytes()).map_err(io)?;
            profile.sync_all().map_err(io)?;
        } else if saved != expected {
            return Err(EnvironmentError::StateMismatch(
                "Docker workspace deployment profile changed".into(),
            ));
        }
        Ok(Self {
            root,
            executable,
            daemon,
            image_id,
            user: format!("{uid}:{gid}"),
            counter: Arc::new(AtomicU64::new(0)),
        })
    }

    fn allocate(&self) -> Result<EnvironmentHandle, EnvironmentError> {
        loop {
            let counter = self.counter.fetch_add(1, Ordering::Relaxed);
            let id = format!("lcw-{}-{counter}-{}", std::process::id(), now_ns());
            let path = self.root.join(&id);
            match std::fs::create_dir(&path) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        // The parent directory is private to the operator. Mounts
                        // require write access for the unprivileged container user.
                        if let Err(error) =
                            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o777))
                        {
                            let _ = std::fs::remove_dir(&path);
                            return Err(io(error));
                        }
                    }
                    return Ok(EnvironmentHandle {
                        env_id: id,
                        kind: self.kind().into(),
                        workspace_path: path.to_str().map(str::to_owned),
                        capabilities: self.capabilities(),
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(io(error)),
            }
        }
    }

    fn lock(&self, handle: &EnvironmentHandle) -> Result<(File, PathBuf), EnvironmentError> {
        let id = handle.env_id.as_str();
        if handle.kind != self.kind()
            || !id.starts_with("lcw-")
            || id.len() > 96
            || !id[4..].bytes().all(|ch| ch.is_ascii_digit() || ch == b'-')
        {
            return Err(EnvironmentError::InvalidSessionId(id.into()));
        }
        let path = self.root.join(id);
        if Some(path.as_path()) != handle.workspace_path.as_deref().map(Path::new) {
            return Err(EnvironmentError::StateMismatch(
                "workspace path changed".into(),
            ));
        }
        let lock_file = self.root.join(".locks").join(id);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_file)
            .map_err(io)?;
        match FileExt::try_lock(&file) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(EnvironmentError::SessionBusy(id.into())),
            Err(TryLockError::Error(error)) => return Err(io(error)),
        }
        match std::fs::symlink_metadata(&path) {
            Ok(metadata)
                if metadata.file_type().is_dir() && path.canonicalize().map_err(io)? == path => {}
            Ok(_) => {
                return Err(EnvironmentError::StateMismatch(
                    "workspace is an indirect path".into(),
                ))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io(error)),
        }
        Ok((file, path))
    }

    fn docker(&self) -> tokio::process::Command {
        let mut command = tokio::process::Command::new(&self.executable);
        command
            .env_remove("DOCKER_CONTEXT")
            .env_remove("DOCKER_HOST")
            .env_remove("DOCKER_TLS_VERIFY")
            .env_remove("DOCKER_CERT_PATH")
            .args(["--host", &self.daemon])
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    async fn probe(&self) -> Result<(), EnvironmentError> {
        let mut command = self.docker();
        command.args(["image", "inspect", "--format", "{{.Os}}", &self.image_id]);
        let output = bounded_output(command, PROBE_LIMIT_MS).await?;
        if !output.status.success() || output.stdout.trim() != "linux" {
            return Err(EnvironmentError::Remote(
                "configured Linux image is not available on the local daemon".into(),
            ));
        }
        Ok(())
    }

    async fn remove_container(&self, id: &str) -> Result<(), EnvironmentError> {
        let mut command = self.docker();
        command.args(["container", "rm", "-f", id]);
        let output = bounded_output(command, PROBE_LIMIT_MS).await?;
        if output.status.success() || output.stderr.contains("No such container") {
            Ok(())
        } else {
            Err(EnvironmentError::CleanupPending(id.into()))
        }
    }

    async fn require_idle(&self, id: &str) -> Result<(), EnvironmentError> {
        let mut command = self.docker();
        command.args([
            "container",
            "ls",
            "-aq",
            "--filter",
            &format!("name=^/{id}$"),
        ]);
        let output = bounded_output(command, PROBE_LIMIT_MS).await?;
        if !output.status.success() {
            return Err(EnvironmentError::Remote(
                "cannot query local Docker daemon".into(),
            ));
        }
        if !output.stdout.trim().is_empty() {
            return Err(EnvironmentError::CleanupPending(id.into()));
        }
        Ok(())
    }

    /// Stops a recorded orphan after the operator has assessed the outcome of
    /// interrupted work. Does not replay the command or delete workspace files.
    pub async fn stop_orphan(&self, handle: &EnvironmentHandle) -> Result<(), EnvironmentError> {
        let (_lock, _) = self.lock(handle)?;
        self.remove_container(&handle.env_id).await
    }

    /// Forks a workspace at an operator-approved base version. Files are copied
    /// by value, so in-workspace hard links become independent files. A failed
    /// fork keeps the original intact.
    pub async fn fork(
        &self,
        handle: &EnvironmentHandle,
        expected_version: &str,
    ) -> Result<EnvironmentHandle, EnvironmentError> {
        let (_lock, source) = self.lock(handle)?;
        self.require_idle(&handle.env_id).await?;
        let manifest = manifest_checked(&source)?;
        if manifest.workspace_version != expected_version {
            return Err(EnvironmentError::Conflict("fork base changed".into()));
        }
        let branch = self.allocate()?;
        let (_, target) = self.lock(&branch)?;
        let result = copy_snapshot(&source, &target, &manifest);
        if result.is_err() {
            let _ = std::fs::remove_dir_all(&target);
        }
        result.map(|()| branch)
    }

    /// Captures a version-bound artifact reference from an idle workspace.
    pub async fn capture_artifact(
        &self,
        handle: &EnvironmentHandle,
        path: &str,
    ) -> Result<WorkspaceArtifact, EnvironmentError> {
        let (_lock, workspace) = self.lock(handle)?;
        self.require_idle(&handle.env_id).await?;
        let manifest = manifest_checked(&workspace)?;
        let normalized = artifact_path(path)?;
        let digest = manifest.files.get(&normalized).ok_or_else(|| {
            EnvironmentError::StateMismatch("artifact is missing from the workspace".into())
        })?;
        if digest.starts_with("symlink:") {
            return Err(EnvironmentError::StateMismatch(
                "artifact is a symbolic link".into(),
            ));
        }
        Ok(WorkspaceArtifact {
            environment_id: handle.env_id.clone(),
            path: normalized,
            workspace_version: manifest.workspace_version,
            digest: digest.clone(),
        })
    }

    /// Reads bytes only when the trusted artifact reference still matches both
    /// the workspace version and the bytes. A changed artifact returns a conflict.
    pub async fn read_artifact(
        &self,
        handle: &EnvironmentHandle,
        artifact: &WorkspaceArtifact,
    ) -> Result<Vec<u8>, EnvironmentError> {
        let (_lock, workspace) = self.lock(handle)?;
        self.require_idle(&handle.env_id).await?;
        read_bound_artifact(&workspace, &handle.env_id, artifact)
    }
}

#[async_trait]
impl ExecutionEnvironment for DockerExecutionEnvironment {
    fn kind(&self) -> &str {
        "docker"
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
        self.probe().await?;
        self.allocate()
    }

    async fn execute(
        &self,
        handle: &EnvironmentHandle,
        command: &EnvironmentCommand,
    ) -> Result<CommandOutput, EnvironmentError> {
        let timeout = command.timeout_ms.unwrap_or(30_000);
        if command.program.trim().is_empty()
            || command.program.starts_with('-')
            || timeout == 0
            || timeout > REQUEST_LIMIT_MS
        {
            return Err(EnvironmentError::Io(
                "invalid container command or timeout".into(),
            ));
        }
        let (_lock, path) = self.lock(handle)?;
        if !path.is_dir() {
            return Err(EnvironmentError::SessionNotFound(handle.env_id.clone()));
        }
        self.require_idle(&handle.env_id).await?;
        workspace_files(&path)?;
        let mut cli = self.docker();
        cli.args([
            "container",
            "run",
            "--rm",
            "--pull=never",
            "--name",
            &handle.env_id,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--log-driver=none",
            "--pids-limit=128",
            "--memory=512m",
            "--memory-swap=512m",
            "--cpus=1",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--user",
            &self.user,
            "--mount",
            &mount_spec(&path)?,
            "--workdir=/workspace",
            "--entrypoint",
            &command.program,
            &self.image_id,
        ])
        .args(&command.args);
        let start = Instant::now();
        match bounded_output(cli, timeout).await {
            Ok(output) => Ok(CommandOutput {
                stdout: output.stdout,
                stderr: output.stderr,
                exit_code: output.status.code().unwrap_or(-1),
                elapsed_ms: start.elapsed().as_millis() as u64,
            }),
            Err(error) => {
                self.remove_container(&handle.env_id).await?;
                Err(error)
            }
        }
    }

    async fn status(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<EnvironmentStatus, EnvironmentError> {
        let (_lock, path) = self.lock(handle)?;
        if !path.is_dir() {
            return Ok(EnvironmentStatus {
                state: EnvironmentState::Destroyed,
                workspace_version: None,
                tool_state_version: None,
                detail: None,
            });
        }
        self.require_idle(&handle.env_id).await?;
        self.probe().await?;
        Ok(EnvironmentStatus {
            state: EnvironmentState::Ready,
            workspace_version: Some(manifest_checked(&path)?.workspace_version),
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
        let (_lock, path) = self.lock(handle)?;
        self.remove_container(&handle.env_id).await?;
        match std::fs::remove_dir_all(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(io(error)),
        }
    }

    async fn manifest(
        &self,
        handle: &EnvironmentHandle,
    ) -> Result<WorkspaceManifest, EnvironmentError> {
        let (_lock, path) = self.lock(handle)?;
        self.require_idle(&handle.env_id).await?;
        manifest_checked(&path)
    }
}

fn io(error: std::io::Error) -> EnvironmentError {
    EnvironmentError::Io(error.to_string())
}

fn mount_spec(path: &Path) -> Result<String, EnvironmentError> {
    let path = path
        .to_str()
        .ok_or_else(|| EnvironmentError::Io("workspace is not a UTF-8 Docker mount".into()))?;
    #[cfg(windows)]
    let path = path.strip_prefix(r"\\?\").unwrap_or(path);
    if path.starts_with(r"\\")
        || path.starts_with(r"UNC\")
        || path
            .chars()
            .any(|ch| matches!(ch, ',' | '"') || ch.is_control())
    {
        return Err(EnvironmentError::Io(
            "workspace path cannot be represented as a local Docker mount".into(),
        ));
    }
    Ok(format!(
        "type=bind,source={path},target=/workspace,bind-recursive=disabled"
    ))
}

fn artifact_path(path: &str) -> Result<String, EnvironmentError> {
    if path.len() > 4096
        || path.split('/').any(|s| {
            s.is_empty()
                || matches!(s, "." | "..")
                || s.ends_with(['.', ' '])
                || s.chars().any(|ch| {
                    matches!(ch, '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*') || ch.is_control()
                })
        })
    {
        return Err(EnvironmentError::Io(
            "artifact path must be relative and portable".into(),
        ));
    }
    Ok(path.into())
}

fn workspace_files(root: &Path) -> Result<Vec<(String, PathBuf)>, EnvironmentError> {
    if !root.is_dir() || root.canonicalize().map_err(io)? != root {
        return Err(EnvironmentError::Io(
            "workspace is missing or indirect".into(),
        ));
    }
    fn walk(
        root: &Path,
        directory: &Path,
        depth: usize,
        entries: &mut usize,
        result: &mut Vec<(String, PathBuf)>,
    ) -> Result<(), EnvironmentError> {
        if depth > 64 {
            return Err(EnvironmentError::PayloadTooLarge(
                "workspace directory depth exceeds 64".into(),
            ));
        }
        for entry in std::fs::read_dir(directory).map_err(io)? {
            *entries += 1;
            if *entries > MAX_MANIFEST_FILES {
                return Err(EnvironmentError::PayloadTooLarge(
                    "workspace has too many entries".into(),
                ));
            }
            let entry = entry.map_err(io)?;
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path).map_err(io)?;
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                if metadata.file_attributes() & 0x0400 != 0 {
                    return Err(EnvironmentError::StateMismatch(
                        "workspace contains an indirect entry".into(),
                    ));
                }
            }
            let relative = path
                .strip_prefix(root)
                .ok()
                .and_then(|name| name.to_str())
                .ok_or_else(|| {
                    EnvironmentError::Io("workspace path is not portable UTF-8".into())
                })?;
            #[cfg(windows)]
            let relative = relative.replace('\\', "/");
            #[cfg(windows)]
            let relative = relative.as_str();
            let relative = artifact_path(relative)?;
            if metadata.file_type().is_dir() {
                if path.canonicalize().map_err(io)? != path {
                    return Err(EnvironmentError::StateMismatch(
                        "workspace contains an indirect directory".into(),
                    ));
                }
                walk(root, &path, depth + 1, entries, result)?;
            } else if metadata.file_type().is_file() {
                result.push((relative, path));
            } else {
                return Err(EnvironmentError::StateMismatch(
                    "workspace contains a link or special file".into(),
                ));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    let mut entries = 0;
    walk(root, root, 0, &mut entries, &mut files)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut links = BTreeMap::<_, (u64, u64)>::new();
        for (_, path) in &files {
            let metadata = std::fs::symlink_metadata(path).map_err(io)?;
            let entry = links
                .entry((metadata.dev(), metadata.ino()))
                .or_insert((metadata.nlink(), 0));
            entry.1 += 1;
        }
        if links.values().any(|(total, internal)| total != internal) {
            return Err(EnvironmentError::StateMismatch(
                "workspace contains a file hard-linked outside the workspace".into(),
            ));
        }
    }
    Ok(files)
}

fn manifest_checked(root: &Path) -> Result<WorkspaceManifest, EnvironmentError> {
    let mut files = BTreeMap::new();
    let mut total = 0u64;
    for (name, path) in workspace_files(root)? {
        let bytes = bounded_regular_file(&path)?;
        total += bytes.len() as u64;
        if total > COPY_LIMIT_BYTES {
            return Err(EnvironmentError::PayloadTooLarge(
                "workspace snapshot exceeds 128 MiB".into(),
            ));
        }
        files.insert(name, sha256_hex(&bytes));
    }
    let mut version_input = String::new();
    use std::fmt::Write as _;
    for (name, digest) in &files {
        let _ = writeln!(version_input, "{name}:{digest}");
    }
    Ok(WorkspaceManifest {
        workspace_version: sha256_hex(version_input.as_bytes()),
        files,
        tool_state_version: None,
    })
}

fn read_bound_artifact(
    root: &Path,
    id: &str,
    artifact: &WorkspaceArtifact,
) -> Result<Vec<u8>, EnvironmentError> {
    let relative = artifact_path(&artifact.path)?;
    let before = manifest_checked(root)?;
    if artifact.environment_id != id
        || before.workspace_version != artifact.workspace_version
        || before.files.get(&relative) != Some(&artifact.digest)
        || artifact.digest.starts_with("symlink:")
    {
        return Err(EnvironmentError::Conflict(
            "artifact version does not match".into(),
        ));
    }
    read_file(root, &relative, &artifact.digest)
}

fn read_file(root: &Path, path: &str, digest: &str) -> Result<Vec<u8>, EnvironmentError> {
    let path = root.join(artifact_path(path)?);
    let data = bounded_regular_file(&path)?;
    if sha256_hex(&data) != digest {
        return Err(EnvironmentError::Conflict(
            "artifact contents changed".into(),
        ));
    }
    Ok(data)
}

fn bounded_regular_file(path: &Path) -> Result<Vec<u8>, EnvironmentError> {
    if !std::fs::symlink_metadata(path)
        .map_err(io)?
        .file_type()
        .is_file()
        || path.canonicalize().map_err(io)? != path
    {
        return Err(EnvironmentError::StateMismatch(
            "artifact path is indirect or not a file".into(),
        ));
    }
    let mut data = Vec::new();
    File::open(path)
        .map_err(io)?
        .take(MAX_MANIFEST_FILE_BYTES + 1)
        .read_to_end(&mut data)
        .map_err(io)?;
    if data.len() as u64 > MAX_MANIFEST_FILE_BYTES {
        return Err(EnvironmentError::PayloadTooLarge(
            "workspace file exceeds 16 MiB".into(),
        ));
    }
    Ok(data)
}

fn copy_snapshot(
    source: &Path,
    destination: &Path,
    manifest: &WorkspaceManifest,
) -> Result<(), EnvironmentError> {
    let mut total = 0;
    for (name, digest) in &manifest.files {
        let bytes = read_file(source, name, digest)?;
        total += bytes.len() as u64;
        if total > COPY_LIMIT_BYTES {
            return Err(EnvironmentError::PayloadTooLarge(
                "workspace snapshot exceeds 128 MiB".into(),
            ));
        }
        write_snapshot_file(source, destination, name, bytes)?;
    }
    if !manifest.workspace_matches(&manifest_checked(destination)?)
        || !manifest.workspace_matches(&manifest_checked(source)?)
    {
        return Err(EnvironmentError::Conflict(
            "workspace changed during fork".into(),
        ));
    }
    Ok(())
}

fn write_snapshot_file(
    source: &Path,
    destination: &Path,
    name: &str,
    bytes: Vec<u8>,
) -> Result<(), EnvironmentError> {
    let target = destination.join(artifact_path(name)?);
    let directory = target.parent().unwrap_or(destination);
    std::fs::create_dir_all(directory).map_err(io)?;
    std::fs::write(&target, bytes).map_err(io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Preserve the executable bits of the copied file.
        let source_mode = source
            .join(name)
            .metadata()
            .map_err(io)?
            .permissions()
            .mode();
        for parent in directory.ancestors().take_while(|p| *p != destination) {
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o777)).map_err(io)?;
        }
        std::fs::set_permissions(
            target,
            std::fs::Permissions::from_mode(0o666 | source_mode & 0o111),
        )
        .map_err(io)?;
    }
    #[cfg(not(unix))]
    let _ = source;
    Ok(())
}

struct Output {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

async fn drain_output(mut stream: impl AsyncReadExt + Unpin) -> std::io::Result<String> {
    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    let mut truncated = false;
    loop {
        let size = stream.read(&mut buf).await?;
        if size == 0 {
            break;
        }
        let keep = size.min(MAX_OUTPUT_BYTES - bytes.len());
        truncated |= size != keep;
        bytes.extend_from_slice(&buf[..keep]);
    }
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    if truncated {
        text.push_str("\n[output truncated]");
    }
    Ok(text)
}

async fn bounded_output(
    mut command: tokio::process::Command,
    timeout: u64,
) -> Result<Output, EnvironmentError> {
    let mut child = command.spawn().map_err(io)?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| EnvironmentError::Io("missing stdout".into()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| EnvironmentError::Io("missing stderr".into()))?;
    match tokio::time::timeout(Duration::from_millis(timeout), async {
        tokio::try_join!(child.wait(), drain_output(stdout), drain_output(stderr))
    })
    .await
    {
        Ok(Ok((status, stdout, stderr))) => Ok(Output {
            status,
            stdout,
            stderr,
        }),
        Ok(Err(error)) => {
            let _ = child.kill().await;
            Err(io(error))
        }
        Err(_) => {
            let _ = child.kill().await;
            Err(EnvironmentError::Timeout(timeout))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn environment(
        root: &Path,
        digest: char,
    ) -> Result<DockerExecutionEnvironment, EnvironmentError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        DockerExecutionEnvironment::new(
            root,
            std::env::current_exe().unwrap(),
            "unix:///docker.sock",
            format!("sha256:{}", digest.to_string().repeat(64)),
            65532,
            65532,
        )
    }

    #[test]
    fn persistent_workspace_checks_profile_and_concurrent_access() {
        let dir = tempfile::tempdir().unwrap();
        let env = environment(dir.path(), 'a').unwrap();
        let handle = env.allocate().unwrap();
        let same = environment(dir.path(), 'a').unwrap();
        let (lease, original) = same.lock(&handle).unwrap();
        assert!(matches!(
            env.lock(&handle),
            Err(EnvironmentError::SessionBusy(_))
        ));
        let other = env.allocate().unwrap();
        let mut forged = handle.clone();
        forged.workspace_path = other.workspace_path;
        assert!(env.lock(&forged).is_err());
        assert!(environment(dir.path(), 'b').is_err());
        drop(lease);
        assert_eq!(env.lock(&handle).unwrap().1, original);
    }

    #[test]
    fn artifact_is_bound_to_workspace_identity_version_and_digest() {
        let dir = tempfile::tempdir().unwrap();
        let env = environment(dir.path(), 'a').unwrap();
        let handle = env.allocate().unwrap();
        let (_lock, path) = env.lock(&handle).unwrap();
        std::fs::write(path.join("result"), "first").unwrap();
        let manifest = manifest_checked(&path).unwrap();
        let artifact = WorkspaceArtifact {
            environment_id: handle.env_id.clone(),
            path: "result".into(),
            workspace_version: manifest.workspace_version,
            digest: manifest.files["result"].clone(),
        };
        assert_eq!(
            read_bound_artifact(&path, &handle.env_id, &artifact).unwrap(),
            b"first"
        );
        assert!(read_bound_artifact(&path, "other", &artifact).is_err());
        let mut forged = artifact.clone();
        for path_text in [
            "../result",
            "/result",
            "test:result",
            "test\\result",
            "test//result",
        ] {
            forged.path = path_text.into();
            assert!(read_bound_artifact(&path, &handle.env_id, &forged).is_err());
        }
        std::fs::write(path.join("result"), "second").unwrap();
        assert!(read_bound_artifact(&path, &handle.env_id, &artifact).is_err());
    }

    #[test]
    fn fork_copy_preserves_parent_and_detects_source_changes() {
        let dir = tempfile::tempdir().unwrap();
        let env = environment(dir.path(), 'a').unwrap();
        let original = env.allocate().unwrap();
        let fork = env.allocate().unwrap();
        let (_lease, source) = env.lock(&original).unwrap();
        let (_lease, target) = env.lock(&fork).unwrap();
        std::fs::write(source.join("out"), "base").unwrap();
        let base = manifest_checked(&source).unwrap();
        copy_snapshot(&source, &target, &base).unwrap();
        std::fs::write(target.join("out"), "branch").unwrap();
        assert_eq!(std::fs::read_to_string(source.join("out")).unwrap(), "base");
        std::fs::write(source.join("out"), "new parent").unwrap();
        assert!(copy_snapshot(&source, &target, &base).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn workspace_rejects_linked_entries() {
        let dir = tempfile::tempdir().unwrap();
        let env = environment(dir.path(), 'a').unwrap();
        let handle = env.allocate().unwrap();
        let (_lock, path) = env.lock(&handle).unwrap();
        let outside = dir.path().join("secret");
        std::fs::write(&outside, "private").unwrap();
        std::os::unix::fs::symlink(&outside, path.join("linked")).unwrap();
        assert!(matches!(
            manifest_checked(&path),
            Err(EnvironmentError::StateMismatch(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn workspace_allows_internal_hardlinks_but_rejects_external_links() {
        let dir = tempfile::tempdir().unwrap();
        let env = environment(dir.path(), 'a').unwrap();
        let handle = env.allocate().unwrap();
        let (_lock, path) = env.lock(&handle).unwrap();
        std::fs::write(path.join("source"), "internal").unwrap();
        std::fs::hard_link(path.join("source"), path.join("duplicate")).unwrap();
        assert_eq!(manifest_checked(&path).unwrap().files.len(), 2);
        std::fs::hard_link(path.join("source"), dir.path().join("outside")).unwrap();
        assert!(matches!(
            manifest_checked(&path),
            Err(EnvironmentError::StateMismatch(_))
        ));
    }

    #[tokio::test]
    #[ignore = "requires local Linux Docker daemon and a preloaded busybox image ID"]
    async fn linux_container_workspace_survives_adapter_reopen() {
        let root = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        let open = || {
            DockerExecutionEnvironment::new(
                root.path(),
                std::env::var("LC_TEST_DOCKER").unwrap(),
                std::env::var("LC_TEST_DOCKER_HOST").unwrap(),
                std::env::var("LC_TEST_DOCKER_IMAGE").unwrap(),
                65532,
                65532,
            )
            .unwrap()
        };
        let env = open();
        let handle = env
            .prepare(&EnvironmentSpec::new("integration"))
            .await
            .unwrap();
        let result = env
            .execute(
                &handle,
                &EnvironmentCommand::new("/bin/sh")
                    .arg("-c")
                    .arg("id -u; test ! -w /etc || exit 4; printf result > output.txt"),
            )
            .await
            .unwrap();
        assert_eq!(result.exit_code, 0, "{}", result.stderr);
        assert_eq!(result.stdout.trim(), "65532");
        let artifact = env.capture_artifact(&handle, "output.txt").await.unwrap();
        let snapshot = env
            .snapshot_workspace(&handle, &artifact.workspace_version)
            .await
            .unwrap();
        let fork = env
            .fork(&handle, &artifact.workspace_version)
            .await
            .unwrap();
        drop(env);
        let reopened = open();
        assert_eq!(
            reopened.reconnect(&handle).await.unwrap().state,
            EnvironmentState::Ready
        );
        assert_eq!(
            reopened.read_artifact(&handle, &artifact).await.unwrap(),
            b"result"
        );
        assert!(reopened.read_artifact(&fork, &artifact).await.is_err());
        let restored = reopened.restore_workspace(&snapshot).unwrap();
        assert_eq!(
            reopened
                .manifest(&restored)
                .await
                .unwrap()
                .workspace_version,
            snapshot.version()
        );

        for (branch, command) in [
            (&handle, "printf left > left.txt"),
            (&fork, "printf right > right.txt"),
        ] {
            let output = reopened
                .execute(
                    branch,
                    &EnvironmentCommand::new("/bin/sh").arg("-c").arg(command),
                )
                .await
                .unwrap();
            assert_eq!(output.exit_code, 0, "{}", output.stderr);
        }
        let left = reopened.manifest(&handle).await.unwrap().workspace_version;
        let right = reopened.manifest(&fork).await.unwrap().workspace_version;
        let merged = reopened
            .merge_workspaces(&snapshot, &handle, &left, &fork, &right)
            .await
            .unwrap();
        let result = reopened
            .execute(
                &merged,
                &EnvironmentCommand::new("/bin/sh")
                    .arg("-c")
                    .arg("test ! -w /etc && cat output.txt left.txt right.txt"),
            )
            .await
            .unwrap();
        assert_eq!(result.exit_code, 0, "{}", result.stderr);
        assert_eq!(result.stdout, "resultleftright");
        assert!(!reopened
            .manifest(&handle)
            .await
            .unwrap()
            .files
            .contains_key("right.txt"));
        assert!(!reopened
            .manifest(&fork)
            .await
            .unwrap()
            .files
            .contains_key("left.txt"));
        reopened.discard_snapshot(&snapshot).unwrap();
        for work in [&merged, &restored, &fork, &handle] {
            reopened.release(work).await.unwrap();
        }
    }
}
