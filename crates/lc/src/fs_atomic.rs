//! Durable local-file publication helpers for the 0.36 record stores.
//!
//! Each helper writes a temporary file, flushes it to stable storage and
//! publishes it under the final name. On Unix the parent directory is also
//! flushed so the new name survives a crash. Windows has no portable directory
//! flush; NTFS journals metadata for the rename/hard-link instead.

use std::path::Path;

/// Writes `bytes` to `path` and waits for the contents to reach stable storage.
pub(crate) async fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;

    let mut file = tokio::fs::File::create(path).await?;
    file.write_all(bytes).await?;
    file.sync_all().await
}

/// Flushes the directory that contains `path` so a newly published name is
/// durable. This is a no-op on platforms without directory handles.
pub(crate) async fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        if let Some(parent) = path.parent() {
            let directory = tokio::fs::File::open(parent).await?;
            directory.sync_all().await?;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Publishes `tmp` as `path` without replacing an existing file.
///
/// Returns `true` when `tmp` became `path`, and `false` when `path` already
/// existed. The caller removes `tmp` in both cases.
pub(crate) async fn publish_no_replace(tmp: &Path, path: &Path) -> std::io::Result<bool> {
    match tokio::fs::hard_link(tmp, path).await {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => {
            // Filesystems without hard links still fail closed: a publish
            // error is only treated as "already exists" when the final name is
            // actually present.
            if tokio::fs::metadata(path).await.is_ok() {
                Ok(false)
            } else {
                Err(error)
            }
        }
    }
}
