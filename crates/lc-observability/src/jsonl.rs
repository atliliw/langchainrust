// lc-observability/src/jsonl.rs
//! JSON-lines file sink.

use lc_core::observability::{MetricsSink, ObsError, ObsEvent};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

const LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const LOCK_RETRY: Duration = Duration::from_millis(5);

/// Appends each event as a single JSON line to a file (one record per line —
/// tail-able, `jq`-parseable, replayable). The file is opened once in append mode
/// at construction.
///
/// Concurrent exports from this instance serialize through a mutex. Writers in
/// other instances/processes appending to the same file are coordinated with an
/// OS advisory lock on a sibling `<path>.lock` file (the same `flock`/`LockFileEx`
/// approach as the JSON-lines ledger). The lock is held for the whole record
/// write, and the record (JSON plus its terminating newline) is handed to a
/// single `write_all`, so two writers can never interleave a payload and a
/// newline on one line.
pub struct JsonLinesSink {
    file: tokio::sync::Mutex<tokio::fs::File>,
    /// Held open for the sink's lifetime so the advisory lock targets one stable
    /// file description; the OS releases it if the process exits.
    lock_file: std::fs::File,
    lock_path: PathBuf,
}

/// Releases the advisory record lock on drop, including on an early `?` return.
struct LockGuard<'a>(&'a std::fs::File);

impl Drop for LockGuard<'_> {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(self.0);
    }
}

fn sibling_lock_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".lock");
    PathBuf::from(name)
}

impl JsonLinesSink {
    /// Opens (creating if needed) the output file in append mode.
    pub async fn new(path: impl AsRef<Path>) -> Result<Self, ObsError> {
        let path = path.as_ref();
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .await
            .map_err(|e| ObsError::Transport(format!("jsonl: open {}: {e}", path.display())))?;
        let lock_path = sibling_lock_path(path);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| {
                ObsError::Transport(format!("jsonl: open lock {}: {e}", lock_path.display()))
            })?;
        Ok(Self {
            file: tokio::sync::Mutex::new(file),
            lock_file,
            lock_path,
        })
    }

    /// Acquires the cross-process advisory lock, retrying until [`LOCK_TIMEOUT`].
    async fn acquire_lock(&self) -> Result<LockGuard<'_>, ObsError> {
        let deadline = Instant::now() + LOCK_TIMEOUT;
        loop {
            match fs4::FileExt::try_lock(&self.lock_file) {
                Ok(()) => return Ok(LockGuard(&self.lock_file)),
                Err(fs4::TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        return Err(ObsError::Transport(format!(
                            "jsonl: timed out waiting for lock {}",
                            self.lock_path.display()
                        )));
                    }
                    tokio::time::sleep(LOCK_RETRY).await;
                }
                Err(fs4::TryLockError::Error(e)) => {
                    return Err(ObsError::Transport(format!(
                        "jsonl: acquire lock {}: {e}",
                        self.lock_path.display()
                    )))
                }
            }
        }
    }
}

#[async_trait::async_trait]
impl MetricsSink for JsonLinesSink {
    async fn export(&self, event: &ObsEvent) -> Result<(), ObsError> {
        let mut record =
            serde_json::to_string(event).map_err(|e| ObsError::Encode(e.to_string()))?;
        // Terminate the record before writing so payload + newline go out together.
        record.push('\n');

        let mut file = self.file.lock().await;
        let _lock = self.acquire_lock().await?;
        file.write_all(record.as_bytes())
            .await
            .map_err(|e| ObsError::Transport(format!("jsonl: write: {e}")))?;
        file.flush()
            .await
            .map_err(|e| ObsError::Transport(format!("jsonl: flush: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::language_models::TokenUsage;
    use lc_core::observability::{AgentMetrics, TokenUsageEvent};
    use std::sync::Arc;
    use std::time::Duration;

    fn token_event() -> ObsEvent {
        ObsEvent::TokenUsage(TokenUsageEvent {
            usage: TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                ..TokenUsage::default()
            },
            trace_id: None,
            provider: None,
            model: None,
        })
    }

    #[tokio::test]
    async fn jsonl_appends_one_record_per_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obs.jsonl");
        let sink = JsonLinesSink::new(&path).await.unwrap();

        sink.export(&token_event()).await.unwrap();
        sink.export(&ObsEvent::AgentMetrics(AgentMetrics {
            trace_id: None,
            llm_calls: 2,
            cache_hits: 0,
            tool_calls: 1,
            compactions: 0,
            total_tokens: Some(15),
            duration: Duration::from_millis(10),
        }))
        .await
        .unwrap();

        let content = tokio::fs::read_to_string(&path).await.unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2, "one JSON line per event");
        let v0: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v0["kind"], "token_usage");
        assert_eq!(v0["total_tokens"], 15);
        let v1: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(v1["kind"], "agent_metrics");
        assert_eq!(v1["tool_calls"], 1);
    }

    #[tokio::test]
    async fn jsonl_append_preserves_existing_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obs.jsonl");
        tokio::fs::write(&path, "existing\n").await.unwrap();

        let sink = JsonLinesSink::new(&path).await.unwrap();
        sink.export(&token_event()).await.unwrap();

        let content = tokio::fs::read_to_string(&path).await.unwrap();
        assert_eq!(content.lines().count(), 2, "must not truncate the file");
    }

    /// FA-149: two independent sinks appending to the same file must not splice
    /// one writer's payload onto another writer's newline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn jsonl_concurrent_instances_never_interleave_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("obs.jsonl");
        let first = Arc::new(JsonLinesSink::new(&path).await.unwrap());
        let second = Arc::new(JsonLinesSink::new(&path).await.unwrap());

        let mut handles = Vec::new();
        for index in 0..50 {
            let sink = if index % 2 == 0 {
                Arc::clone(&first)
            } else {
                Arc::clone(&second)
            };
            handles.push(tokio::spawn(async move {
                sink.export(&token_event()).await.unwrap();
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        let content = tokio::fs::read_to_string(&path).await.unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 50, "one complete record per export");
        for (index, line) in lines.iter().enumerate() {
            serde_json::from_str::<serde_json::Value>(line).unwrap_or_else(|error| {
                panic!("record {index} is not valid JSONL: {error}: {line:?}")
            });
        }
        assert!(content.ends_with('\n'), "every record must be terminated");
    }
}
