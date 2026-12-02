//! JSON-lines decision ledger.
//!
//! One file per run (`<run_id>.jsonl`), one [`DecisionEvent`] per line. Append
//! is idempotent on `(run_id, seq)` across instances in this process, flushes
//! and syncs each record, and repairs a half-written trailing line before
//! writing the next one. Separate processes must not write the same directory
//! concurrently. Loading skips unparsable lines instead of failing the run.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};

use async_trait::async_trait;
use lc_core::decision::{DecisionEvent, LedgerError, RunLedger};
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
    let text = match tokio::fs::read_to_string(path).await {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(LedgerError::Io(format!("read {}: {error}", path.display()))),
    };

    let mut events = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // A half-written trailing line or an unknown future schema is skipped
        // rather than failing the whole run.
        if let Ok(event) = serde_json::from_str::<DecisionEvent>(line) {
            events.push(event);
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

#[async_trait]
impl RunLedger for JsonLinesLedger {
    async fn append(&self, event: &DecisionEvent) -> Result<(), LedgerError> {
        let run_id = event.run_id.as_str();
        validate_run_id(run_id)?;

        let mut state = self.state.lock().await;
        if !state.loaded_runs.contains(run_id) {
            let path = self.file_path(run_id);
            for stored in read_events(&path).await? {
                state.seen.insert((stored.run_id, stored.seq));
            }
            state.loaded_runs.insert(run_id.to_string());
        }

        let key = (event.run_id.clone(), event.seq);
        if state.seen.contains(&key) {
            return Ok(());
        }

        let line = serde_json::to_string(event)
            .map_err(|error| LedgerError::Serialization(error.to_string()))?;
        let path = self.file_path(run_id);
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
            .map_err(|error| LedgerError::Io(format!("open {}: {error}", path.display())))?;

        // Repair a half-written trailing line before appending the next record.
        if !ends_with_newline(&path).await? {
            file.write_all(b"\n")
                .await
                .map_err(|error| LedgerError::Io(format!("write {}: {error}", path.display())))?;
        }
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
}
