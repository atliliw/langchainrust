//! JSON-lines decision ledger.
//!
//! One file per run (`<run_id>.jsonl`), one [`DecisionEvent`] per line. Append
//! is idempotent on `(run_id, seq)` across instances and processes, flushes
//! and syncs each record, and repairs a half-written trailing line before
//! writing the next one. Append holds a per-run OS advisory lock, and the
//! idempotency set is refreshed whenever another process has changed the file,
//! so several processes may write the same directory concurrently.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};

use async_trait::async_trait;
use lc_core::decision::{now_ms, DecisionEvent, LedgerError, RunLedger};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio::sync::Mutex;

/// Append-only ledger writing one JSONL file per run.
#[derive(Debug)]
pub struct JsonLinesLedger {
    dir: PathBuf,
    state: Arc<Mutex<LedgerState>>,
}

fn shared_state(dir: &Path) -> Arc<Mutex<LedgerState>> {
    static STATES: OnceLock<StdMutex<HashMap<PathBuf, Weak<Mutex<LedgerState>>>>> = OnceLock::new();
    let states = STATES.get_or_init(|| StdMutex::new(HashMap::new()));
    let mut states = states.lock().unwrap_or_else(|error| error.into_inner());
    states.retain(|_, state| state.strong_count() > 0);
    if let Some(state) = states.get(dir).and_then(Weak::upgrade) {
        return state;
    }
    let state = Arc::new(Mutex::new(LedgerState::default()));
    states.insert(dir.to_path_buf(), Arc::downgrade(&state));
    state
}

#[derive(Debug, Default)]
struct LedgerState {
    /// Runs whose existing file has been scanned into `seen`.
    loaded_runs: HashSet<String>,
    /// Idempotency keys already present on disk.
    seen: HashSet<(String, u64)>,
    /// File size observed when `seen` was last rebuilt. A different size means
    /// another process appended, so the set must be refreshed.
    run_sizes: HashMap<String, u64>,
}

impl JsonLinesLedger {
    /// Opens (creating if needed) the ledger directory.
    pub async fn new(dir: impl Into<PathBuf>) -> Result<Self, LedgerError> {
        let dir = dir.into();
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|error| LedgerError::Io(format!("create {}: {error}", dir.display())))?;
        let dir = tokio::fs::canonicalize(&dir)
            .await
            .map_err(|error| LedgerError::Io(format!("canonicalize ledger directory: {error}")))?;
        let state = shared_state(&dir);
        Ok(Self { dir, state })
    }

    /// Directory holding the per-run files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn file_path(&self, run_id: &str) -> PathBuf {
        self.dir.join(format!("{run_id}.jsonl"))
    }
}

fn validate_run_id(run_id: &str) -> Result<(), LedgerError> {
    if run_id.is_empty()
        || run_id.len() > 128
        || run_id == "."
        || run_id == ".."
        || !run_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(LedgerError::InvalidRunId(run_id.to_string()));
    }
    Ok(())
}

async fn read_events(path: &Path) -> Result<Vec<DecisionEvent>, LedgerError> {
    // Read bytes, not a String: a crash while writing a multi-byte character
    // leaves an invalid UTF-8 tail, and `read_to_string` would then reject the
    // whole file even though every complete line before it is valid.
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(LedgerError::Io(format!("read {}: {error}", path.display()))),
    };
    // Only a torn *final* line (no terminating newline) may be skipped. A
    // complete record that fails to parse is corruption; silently dropping it
    // made callers believe the ledger was complete when an event was missing.
    //
    // Decide from THIS snapshot of the bytes, not by re-reading the file: a
    // concurrent append between the two reads could add the newline after we
    // captured the torn tail, turning a recoverable tail into a false
    // "corrupt record" error.
    let complete_tail = bytes.is_empty() || bytes.last() == Some(&b'\n');

    let mut events = Vec::new();
    let mut lines = bytes.split(|byte| *byte == b'\n').peekable();
    while let Some(line) = lines.next() {
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        match serde_json::from_slice::<DecisionEvent>(line) {
            Ok(event) => events.push(event),
            Err(error) => {
                let is_last = lines.peek().is_none();
                if is_last && !complete_tail {
                    continue;
                }
                return Err(LedgerError::Backend(format!(
                    "corrupt ledger record in {}: {error}",
                    path.display()
                )));
            }
        }
    }
    Ok(events)
}

async fn ends_with_newline(path: &Path) -> Result<bool, LedgerError> {
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|error| LedgerError::Io(format!("open {}: {error}", path.display())))?;
    let len = file
        .metadata()
        .await
        .map_err(|error| LedgerError::Io(format!("stat {}: {error}", path.display())))?
        .len();
    if len == 0 {
        return Ok(true);
    }
    file.seek(std::io::SeekFrom::End(-1))
        .await
        .map_err(|error| LedgerError::Io(format!("seek {}: {error}", path.display())))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)
        .await
        .map_err(|error| LedgerError::Io(format!("read {}: {error}", path.display())))?;
    Ok(last[0] == b'\n')
}

/// Reads the final bytes after the last newline (the unterminated tail).
async fn read_unterminated_tail(path: &Path) -> Result<Vec<u8>, LedgerError> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|error| LedgerError::Io(format!("read {}: {error}", path.display())))?;
    let start = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map(|index| index + 1)
        .unwrap_or(0);
    Ok(bytes[start..].to_vec())
}

/// Cross-process lock backed by an OS advisory record lock (`flock` on Unix,
/// `LockFileEx` on Windows).
///
/// Used both for sequence allocation and for appending: the OS releases the
/// lock when the holder exits, so a crashed writer cannot leave a stale lock
/// that blocks later runs.
struct LedgerLock {
    file: std::fs::File,
}

impl Drop for LedgerLock {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

const LEDGER_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const LEDGER_LOCK_RETRY: std::time::Duration = std::time::Duration::from_millis(5);

async fn acquire_ledger_lock(lock_path: &Path) -> Result<LedgerLock, LedgerError> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|error| {
            LedgerError::Io(format!("open ledger lock {}: {error}", lock_path.display()))
        })?;
    let deadline = std::time::Instant::now() + LEDGER_LOCK_TIMEOUT;

    loop {
        match fs4::FileExt::try_lock(&file) {
            Ok(()) => return Ok(LedgerLock { file }),
            Err(fs4::TryLockError::WouldBlock) => {
                if std::time::Instant::now() >= deadline {
                    return Err(LedgerError::Io(format!(
                        "timed out waiting for ledger lock {}",
                        lock_path.display()
                    )));
                }
                tokio::time::sleep(LEDGER_LOCK_RETRY).await;
            }
            Err(fs4::TryLockError::Error(error)) => {
                return Err(LedgerError::Io(format!(
                    "acquire ledger lock {}: {error}",
                    lock_path.display()
                )))
            }
        }
    }
}

fn sibling_lock_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".lock");
    PathBuf::from(name)
}

#[async_trait]
impl RunLedger for JsonLinesLedger {
    async fn next_sequence(&self, run_id: &str, floor: u64) -> Result<u64, LedgerError> {
        validate_run_id(run_id)?;
        let counter = self.dir.join(format!("{run_id}.seq"));
        let _lock = acquire_ledger_lock(&sibling_lock_path(&counter)).await?;

        let stored = match tokio::fs::read_to_string(&counter).await {
            Ok(text) => text.trim().parse::<u64>().unwrap_or(0),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
            Err(error) => {
                return Err(LedgerError::Io(format!(
                    "read sequence {}: {error}",
                    counter.display()
                )))
            }
        };
        let next = stored.max(floor).saturating_add(1);

        // Write-then-rename so a crash cannot leave a truncated counter that
        // would let a later process reuse an already allocated number.
        let tmp = self.dir.join(format!(
            "{run_id}.seq.tmp.{}-{}",
            std::process::id(),
            now_ms()
        ));
        tokio::fs::write(&tmp, next.to_string())
            .await
            .map_err(|error| {
                LedgerError::Io(format!("write sequence {}: {error}", tmp.display()))
            })?;
        tokio::fs::rename(&tmp, &counter).await.map_err(|error| {
            LedgerError::Io(format!("commit sequence {}: {error}", counter.display()))
        })?;
        Ok(next)
    }

    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError> {
        let run_id = event.run_id.as_str();
        validate_run_id(run_id)?;

        let path = self.file_path(run_id);
        // Serialize the duplicate check and the write across processes; the
        // OS releases the lock if a writer crashes.
        let _lock = acquire_ledger_lock(&sibling_lock_path(&path)).await?;

        let mut state = self.state.lock().await;
        let on_disk_size = tokio::fs::metadata(&path)
            .await
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        if !state.loaded_runs.contains(run_id)
            || state.run_sizes.get(run_id).copied() != Some(on_disk_size)
        {
            // Another process may have appended since this instance cached the
            // run: rebuild this run's idempotency set before the duplicate
            // check, otherwise the same `(run_id, seq)` would be written twice.
            state.seen.retain(|(run, _)| run != run_id);
            for stored in read_events(&path).await? {
                state.seen.insert((stored.run_id, stored.seq));
            }
            state.loaded_runs.insert(run_id.to_string());
            state.run_sizes.insert(run_id.to_string(), on_disk_size);
        }

        let key = (event.run_id.clone(), event.seq);
        if state.seen.contains(&key) {
            log::warn!(
                target: "lc_observability::ledger",
                "dropping duplicate decision event (run_id={}, seq={}); another writer assigned the same sequence",
                event.run_id, event.seq
            );
            return Ok(());
        }

        let line = serde_json::to_string(event)
            .map_err(|error| LedgerError::Serialization(error.to_string()))?;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .await
            .map_err(|error| LedgerError::Io(format!("open {}: {error}", path.display())))?;

        let mut appended = line.len() as u64 + 1;
        let mut base_size = on_disk_size;
        // Repair a half-written trailing line before appending the next record.
        // Keep a complete JSON event that merely lacks its newline; DROP a torn
        // fragment instead of terminating it — otherwise the next load would see
        // a newline-terminated corrupt record and (correctly) fail the run.
        if !ends_with_newline(&path).await? {
            let tail = read_unterminated_tail(&path).await?;
            if serde_json::from_slice::<DecisionEvent>(&tail).is_ok() {
                // The handle was opened with its cursor at offset zero. Seek to EOF
                // first: otherwise the terminator overwrites the first byte of the
                // complete record instead of appending after it.
                file.seek(std::io::SeekFrom::End(0))
                    .await
                    .map_err(|error| {
                        LedgerError::Io(format!("seek {}: {error}", path.display()))
                    })?;
                file.write_all(b"\n").await.map_err(|error| {
                    LedgerError::Io(format!("write {}: {error}", path.display()))
                })?;
                appended += 1;
            } else {
                file.set_len(base_size - tail.len() as u64)
                    .await
                    .map_err(|error| {
                        LedgerError::Io(format!("truncate torn tail {}: {error}", path.display()))
                    })?;
                base_size -= tail.len() as u64;
            }
        }
        // Explicit end-of-file seek: the handle is not in append mode (so
        // `set_len` works on Windows too), and the repair step may have moved it.
        file.seek(std::io::SeekFrom::End(0))
            .await
            .map_err(|error| LedgerError::Io(format!("seek {}: {error}", path.display())))?;
        file.write_all(line.as_bytes())
            .await
            .map_err(|error| LedgerError::Io(format!("write {}: {error}", path.display())))?;
        file.write_all(b"\n")
            .await
            .map_err(|error| LedgerError::Io(format!("write {}: {error}", path.display())))?;
        file.flush()
            .await
            .map_err(|error| LedgerError::Io(format!("flush {}: {error}", path.display())))?;
        file.sync_all()
            .await
            .map_err(|error| LedgerError::Io(format!("sync {}: {error}", path.display())))?;

        state.seen.insert(key);
        state
            .run_sizes
            .insert(run_id.to_string(), base_size + appended);
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Vec<DecisionEvent>, LedgerError> {
        validate_run_id(run_id)?;
        let mut events = read_events(&self.file_path(run_id)).await?;
        events.retain(|event| event.run_id == run_id);
        events.sort_by_key(|event| event.seq);
        events.dedup_by_key(|event| event.seq);
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::decision::DecisionKind;

    fn event(run_id: &str, seq: u64) -> DecisionEvent {
        DecisionEvent::new(DecisionKind::Route)
            .run_id(run_id)
            .seq(seq)
            .to("worker")
    }

    #[tokio::test]
    async fn appends_and_loads_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();

        ledger.append(&event("run-1", 2)).await.unwrap();
        ledger.append(&event("run-1", 1)).await.unwrap();

        let events = ledger.load("run-1").await.unwrap();
        assert_eq!(
            events.iter().map(|event| event.seq).collect::<Vec<_>>(),
            [1, 2]
        );
    }

    #[tokio::test]
    async fn duplicate_run_and_seq_is_a_no_op() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();

        ledger.append(&event("run-1", 1)).await.unwrap();
        ledger.append(&event("run-1", 1)).await.unwrap();

        let raw = tokio::fs::read_to_string(dir.path().join("run-1.jsonl"))
            .await
            .unwrap();
        assert_eq!(raw.lines().count(), 1);
        assert_eq!(ledger.load("run-1").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rejects_unsafe_run_ids() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();

        for run_id in ["", "..", "a/b", "a\\b", "../escape"] {
            let error = ledger.append(&event(run_id, 1)).await.unwrap_err();
            assert!(matches!(error, LedgerError::InvalidRunId(_)));
        }
    }

    /// A complete final record lacking its newline must be terminated without
    /// overwriting its first byte (the repair handle starts at offset zero).
    #[tokio::test]
    async fn complete_trailing_record_without_newline_is_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run-1.jsonl");
        let first = serde_json::to_vec(&event("run-1", 1)).unwrap();
        tokio::fs::write(&path, &first).await.unwrap();

        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();
        ledger.append(&event("run-1", 2)).await.unwrap();

        let events = ledger.load("run-1").await.unwrap();
        assert_eq!(
            events.iter().map(|event| event.seq).collect::<Vec<_>>(),
            [1, 2]
        );
        let raw = tokio::fs::read_to_string(&path).await.unwrap();
        assert_eq!(raw.lines().count(), 2, "raw ledger was corrupted: {raw:?}");
    }

    #[tokio::test]
    async fn skips_a_half_written_trailing_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run-1.jsonl");
        tokio::fs::write(&path, "{\"run_id\":\"run-1\",\"seq\":1")
            .await
            .unwrap();

        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();
        ledger.append(&event("run-1", 2)).await.unwrap();

        let events = ledger.load("run-1").await.unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].seq, 2);
    }

    /// A COMPLETE (newline-terminated) corrupt record is corruption, not a
    /// recoverable torn tail: the load must fail instead of returning a ledger
    /// that silently lacks an event.
    #[tokio::test]
    async fn corrupt_complete_record_fails_the_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run-1.jsonl");
        tokio::fs::write(&path, "not-json\n").await.unwrap();

        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();
        let error = ledger.load("run-1").await.unwrap_err();
        assert!(matches!(error, LedgerError::Backend(_)), "{error:?}");
    }
}

#[cfg(test)]
mod utf8_tests {
    use super::*;
    use lc_core::decision::{DecisionEvent, DecisionKind};

    fn event(run_id: &str, seq: u64) -> DecisionEvent {
        DecisionEvent::new(DecisionKind::Route)
            .run_id(run_id)
            .seq(seq)
            .to("worker")
    }

    #[tokio::test]
    async fn complete_lines_survive_an_invalid_utf8_tail() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();

        let valid = serde_json::to_vec(
            &DecisionEvent::new(DecisionKind::Route)
                .run_id("run")
                .seq(1)
                .to("a"),
        )
        .unwrap();
        let mut bytes = valid;
        bytes.push(b'\n');
        bytes.extend_from_slice(b"{\"run_id\":\"run\",\"seq\":2,\"to\":\"");
        bytes.push(0xFF);
        tokio::fs::write(ledger.file_path("run"), bytes)
            .await
            .unwrap();

        let events = ledger.load("run").await.unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].seq, 1);
    }

    #[tokio::test]
    async fn two_instances_append_to_the_same_run() {
        let dir = tempfile::tempdir().unwrap();
        let first = JsonLinesLedger::new(dir.path()).await.unwrap();
        let second = JsonLinesLedger::new(dir.path()).await.unwrap();

        first.append(&event("run-1", 1)).await.unwrap();
        second.append(&event("run-1", 2)).await.unwrap();
        // Duplicate check must still hold after the second instance writes.
        second.append(&event("run-1", 1)).await.unwrap();

        let events = first.load("run-1").await.unwrap();
        assert_eq!(
            events.iter().map(|event| event.seq).collect::<Vec<_>>(),
            [1, 2]
        );
    }

    #[tokio::test]
    async fn sequences_are_monotonic_and_respect_persisted_floors() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = JsonLinesLedger::new(dir.path()).await.unwrap();

        assert_eq!(ledger.next_sequence("run", 0).await.unwrap(), 1);
        assert_eq!(ledger.next_sequence("run", 0).await.unwrap(), 2);
        assert_eq!(ledger.next_sequence("run", 50).await.unwrap(), 51);

        // A second instance uses the same on-disk counter.
        let reopened = JsonLinesLedger::new(dir.path()).await.unwrap();
        assert_eq!(reopened.next_sequence("run", 0).await.unwrap(), 52);
    }
}
