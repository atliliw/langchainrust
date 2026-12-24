//! Small cross-process lock helper for file-backed CAS stores.
//!
//! Uses an OS advisory lock (`fs4`) on a sibling lock file. The lock is
//! released by the operating system when the guard is dropped or the process
//! exits, so a crashed holder never leaves a stale lock that another process
//! has to steal. There is no age-based lock-file removal: a long-running
//! holder keeps exclusive access for as long as it lives.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use fs4::{FileExt, TryLockError};

const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(12);
const RETRY_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Debug)]
pub(crate) struct FileLockGuard {
    file: std::fs::File,
    #[allow(dead_code)]
    path: PathBuf,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    path.with_file_name(format!(
        ".{}.lock",
        path.file_name().unwrap_or_default().to_string_lossy()
    ))
}

pub(crate) async fn acquire(path: &Path) -> Result<FileLockGuard, String> {
    acquire_with_timeout(path, ACQUIRE_TIMEOUT).await
}

async fn acquire_with_timeout(path: &Path, timeout: Duration) -> Result<FileLockGuard, String> {
    let lock_path = lock_path_for(path);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| format!("open lock {}: {error}", lock_path.display()))?;
    let deadline = Instant::now() + timeout;
    loop {
        match FileExt::try_lock(&file) {
            Ok(()) => {
                return Ok(FileLockGuard {
                    file,
                    path: lock_path,
                })
            }
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "timed out after {timeout:?} waiting for lock {}",
                        lock_path.display()
                    ));
                }
                tokio::time::sleep(RETRY_INTERVAL).await;
            }
            Err(TryLockError::Error(error)) => {
                return Err(format!("lock {}: {error}", lock_path.display()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lock_waits_for_the_current_holder_to_release() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("record.json");
        let holder = acquire(&target).await.unwrap();
        let contender_path = target.clone();
        let contender = tokio::spawn(async move { acquire(&contender_path).await });
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(!contender.is_finished());
        drop(holder);
        let next = contender.await.unwrap().unwrap();
        drop(next);
    }

    #[tokio::test]
    async fn lock_times_out_while_another_holder_is_active() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("record.json");
        let _holder = acquire(&target).await.unwrap();
        let started = Instant::now();
        let error = acquire_with_timeout(&target, Duration::from_millis(80))
            .await
            .expect_err("a held lock must not be stolen on timeout");
        assert!(error.contains("timed out"), "unexpected error: {error}");
        assert!(started.elapsed() >= Duration::from_millis(70));
    }

    #[tokio::test]
    async fn concurrent_holders_are_serialized_and_lock_file_is_reusable() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let target = Arc::new(dir.path().join("record.json"));
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let target = Arc::clone(&target);
            let active = Arc::clone(&active);
            let max_active = Arc::clone(&max_active);
            tasks.push(tokio::spawn(async move {
                let _guard = acquire(&target).await.unwrap();
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_active.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                active.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
        // The lock file is reused after release and can be acquired again.
        let again = acquire(&target).await.unwrap();
        drop(again);
    }
}
