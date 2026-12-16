//! Built-in [`RunJournal`] backends: process-local memory and one JSONL file
//! per run.

use super::failpoint::{hit, Failpoint, FailpointError, SharedFailpoints};
use super::{RunEvent, RunEventDraft, RunJournal, RunSummary};
use async_trait::async_trait;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// Process-local journal for tests and single-process runs.
///
/// Nothing survives a process restart; use [`FileRunJournal`] when the run
/// must be recovered after a crash.
pub struct MemoryRunJournal {
    runs: Mutex<HashMap<String, Vec<RunEvent>>>,
    failpoints: SharedFailpoints,
    id: u64,
}

impl Default for MemoryRunJournal {
    fn default() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            runs: Mutex::new(HashMap::new()),
            failpoints: None,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl MemoryRunJournal {
    /// Creates an empty journal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a test failpoint hook.
    pub fn with_failpoints(
        mut self,
        hook: std::sync::Arc<dyn super::failpoint::FailpointHook>,
    ) -> Self {
        self.failpoints = Some(hook);
        self
    }

    fn runs(&self) -> std::sync::MutexGuard<'_, HashMap<String, Vec<RunEvent>>> {
        self.runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[async_trait]
impl RunJournal for MemoryRunJournal {
    fn store_id(&self) -> String {
        format!("memory:{}", self.id)
    }

    async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let mut event = draft.into_event(0);
        let mut runs = self.runs();
        let events = runs.entry(event.run_id.clone()).or_default();
        // `seq` must stay monotonic even after `prune` removed earlier events;
        // `len()` would reuse a sequence that is still present.
        event.seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
        events.push(event.clone());
        drop(runs);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(event)
    }

    async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, super::JournalError> {
        Ok(self.runs().get(run_id).cloned().unwrap_or_default())
    }

    async fn append_if_no_terminal(
        &self,
        draft: RunEventDraft,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let mut event = draft.into_event(0);
        let mut runs = self.runs();
        let events = runs.entry(event.run_id.clone()).or_default();
        if events
            .iter()
            .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        event.seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
        events.push(event.clone());
        drop(runs);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }

    async fn append_fenced(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let mut event = draft.into_event(0);
        let mut runs = self.runs();
        let events = runs.entry(event.run_id.clone()).or_default();
        if super::latest_claim(events).map(|(current, _)| current) != Some(fence)
            || super::latest_claim(events).is_some_and(|(_, expires)| expires <= super::now_ms())
            || events
                .iter()
                .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        event.seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
        events.push(event.clone());
        drop(runs);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }

    async fn append_claim(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let mut event = draft.into_event(0);
        let mut runs = self.runs();
        let events = runs.entry(event.run_id.clone()).or_default();
        let new_expiry = match &event.event {
            super::RunEventKind::RunClaimed { expires_at_ms, .. } => *expires_at_ms,
            _ => 0,
        };
        let latest = super::latest_claim(events);
        let accepted = match latest {
            None => true,
            Some((current, current_expiry)) => {
                fence > current || (fence == current && new_expiry >= current_expiry)
            }
        };
        if !accepted
            || events
                .iter()
                .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        event.seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
        events.push(event.clone());
        drop(runs);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }

    async fn append_fenced_pair(
        &self,
        marker: RunEventDraft,
        event: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let mut marker = marker.into_event(0);
        let mut event = event.into_event(0);
        let mut runs = self.runs();
        let events = runs.entry(event.run_id.clone()).or_default();
        if !matches!(
            super::latest_claim(events),
            Some((current, expires)) if current == fence && expires > super::now_ms()
        ) || events
            .iter()
            .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        let marker_seq = events.last().map(|event| event.seq + 1).unwrap_or(0);
        marker.seq = marker_seq;
        event.seq = marker_seq + 1;
        events.push(marker);
        events.push(event.clone());
        drop(runs);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }

    async fn list_runs(&self) -> Result<Vec<RunSummary>, super::JournalError> {
        let runs = self.runs();
        let mut summaries: Vec<RunSummary> = runs
            .iter()
            .filter_map(|(run_id, events)| RunSummary::from_events(run_id, events))
            .collect();
        summaries.sort_by_key(|summary| summary.started_at_ms);
        Ok(summaries)
    }

    async fn prune(&self, run_id: &str, keep: usize) -> Result<(), super::JournalError> {
        let mut runs = self.runs();
        if let Some(events) = runs.get_mut(run_id) {
            let retained = super::retain_events(std::mem::take(events), keep);
            *events = retained;
        }
        Ok(())
    }
}

fn failpoint_error(error: FailpointError) -> super::JournalError {
    super::JournalError::Backend(error.to_string())
}

/// One JSONL file per run, with a cross-process advisory lock around the
/// read-modify-append window.
///
/// This is the single-machine durable backend. It cannot coordinate writers on
/// different hosts; a distributed backend implements [`RunJournal`] directly.
pub struct FileRunJournal {
    dir: PathBuf,
    failpoints: SharedFailpoints,
}

impl FileRunJournal {
    /// Creates the directory if needed.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, super::JournalError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|error| {
            super::JournalError::Io(format!("create {}: {error}", dir.display()))
        })?;
        Ok(Self {
            dir,
            failpoints: None,
        })
    }

    /// Attaches a test failpoint hook.
    pub fn with_failpoints(
        mut self,
        hook: std::sync::Arc<dyn super::failpoint::FailpointHook>,
    ) -> Self {
        self.failpoints = Some(hook);
        self
    }

    fn path(&self, run_id: &str) -> Result<PathBuf, super::JournalError> {
        if run_id.is_empty()
            || !run_id.chars().all(|character| {
                character.is_ascii_alphanumeric() || character == '-' || character == '_'
            })
        {
            return Err(super::JournalError::Backend(format!(
                "invalid run id for a file journal: {run_id:?}"
            )));
        }
        Ok(self.dir.join(format!("{run_id}.jsonl")))
    }

    async fn lock(&self) -> Result<std::fs::File, super::JournalError> {
        let path = self.dir.join(".lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|error| {
                super::JournalError::Io(format!("open lock {}: {error}", path.display()))
            })?;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            match fs4::FileExt::try_lock(&file) {
                Ok(()) => return Ok(file),
                Err(fs4::TryLockError::WouldBlock) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(super::JournalError::Backend(format!(
                            "timed out waiting for journal lock {}",
                            path.display()
                        )));
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(fs4::TryLockError::Error(error)) => {
                    return Err(super::JournalError::Io(format!(
                        "lock {}: {error}",
                        path.display()
                    )));
                }
            }
        }
    }

    async fn read_path(&self, path: &Path) -> Result<Vec<RunEvent>, super::JournalError> {
        let bytes = match tokio::fs::read(path).await {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(super::JournalError::Io(format!(
                    "read {}: {error}",
                    path.display()
                )));
            }
        };
        let text = String::from_utf8_lossy(&bytes);
        let ends_with_newline = text.ends_with('\n');
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        let mut events = Vec::with_capacity(lines.len());
        for (index, line) in lines.iter().enumerate() {
            match serde_json::from_str::<RunEvent>(line) {
                Ok(event) => events.push(event),
                // Only a trailing fragment **without** a newline is a torn
                // write. A newline-terminated corrupt line is data corruption,
                // not an interrupted append, and must be reported.
                Err(_) if index + 1 == lines.len() && !ends_with_newline => break,
                Err(error) => {
                    return Err(super::JournalError::Serde(format!(
                        "parse {} line {}: {error}",
                        path.display(),
                        index + 1
                    )));
                }
            }
        }
        Ok(events)
    }

    /// Makes the tail safe for an append after a crashed writer.
    ///
    /// A torn fragment usually has no trailing newline; appending directly
    /// would glue the next event onto it. If the fragment is a complete event
    /// missing only its newline, keep it and add the newline; otherwise truncate
    /// it back to the previous complete line.
    async fn ensure_append_boundary(&self, path: &Path) -> Result<(), super::JournalError> {
        let bytes = match tokio::fs::read(path).await {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(super::JournalError::Io(format!(
                    "read {}: {error}",
                    path.display()
                )));
            }
        };
        if bytes.is_empty() || bytes.last() == Some(&b'\n') {
            return Ok(());
        }

        let boundary = bytes
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map(|index| index + 1);
        let tail = &bytes[boundary.unwrap_or(0)..];
        if serde_json::from_slice::<RunEvent>(tail).is_ok() {
            use tokio::io::AsyncWriteExt;
            let mut file = tokio::fs::OpenOptions::new()
                .append(true)
                .open(path)
                .await
                .map_err(|error| {
                    super::JournalError::Io(format!("open {}: {error}", path.display()))
                })?;
            file.write_all(b"\n").await.map_err(|error| {
                super::JournalError::Io(format!("append newline {}: {error}", path.display()))
            })?;
            file.flush().await.map_err(|error| {
                super::JournalError::Io(format!("flush {}: {error}", path.display()))
            })?;
            // Durability for power loss: flush only reaches the OS cache.
            file.sync_all().await.map_err(|error| {
                super::JournalError::Io(format!("fsync {}: {error}", path.display()))
            })?;
            return Ok(());
        }

        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|error| {
                super::JournalError::Io(format!("open {}: {error}", path.display()))
            })?;
        file.set_len(boundary.unwrap_or(0) as u64)
            .map_err(|error| {
                super::JournalError::Io(format!("truncate {}: {error}", path.display()))
            })?;
        Ok(())
    }
}

impl FileRunJournal {
    async fn append_inner(
        &self,
        draft: RunEventDraft,
        require_no_terminal: bool,
        fence: Option<u64>,
        newer_fence: bool,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let path = self.path(&draft.run_id)?;
        let _lock = self.lock().await?;
        self.ensure_append_boundary(&path).await?;
        let existing = self.read_path(&path).await?;
        if require_no_terminal
            && existing
                .iter()
                .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        if let Some(fence) = fence {
            let latest = super::latest_claim(&existing);
            let new_expiry = match &draft.event {
                super::RunEventKind::RunClaimed { expires_at_ms, .. } => *expires_at_ms,
                _ => 0,
            };
            let accepted = if newer_fence {
                match latest {
                    None => true,
                    Some((current, current_expiry)) => {
                        fence > current || (fence == current && new_expiry >= current_expiry)
                    }
                }
            } else {
                matches!(latest, Some((current, expires)) if current == fence && expires > super::now_ms())
            };
            if !accepted {
                return Ok(None);
            }
        }
        let seq = existing.last().map(|event| event.seq + 1).unwrap_or(0);
        let event = draft.into_event(seq);

        let mut line = serde_json::to_vec(&event)
            .map_err(|error| super::JournalError::Serde(error.to_string()))?;
        line.push(b'\n');
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
            .map_err(|error| {
                super::JournalError::Io(format!("open {}: {error}", path.display()))
            })?;
        use tokio::io::AsyncWriteExt;
        file.write_all(&line).await.map_err(|error| {
            super::JournalError::Io(format!("append {}: {error}", path.display()))
        })?;
        file.flush().await.map_err(|error| {
            super::JournalError::Io(format!("flush {}: {error}", path.display()))
        })?;
        file.sync_all().await.map_err(|error| {
            super::JournalError::Io(format!("fsync {}: {error}", path.display()))
        })?;
        drop(file);

        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }
}

#[async_trait]
impl RunJournal for FileRunJournal {
    fn store_id(&self) -> String {
        // Canonicalize so two handles opened with different relative paths
        // still compare equal.
        let dir = self.dir.canonicalize().unwrap_or_else(|_| self.dir.clone());
        format!("file:{}", dir.display())
    }

    async fn append(&self, draft: RunEventDraft) -> Result<RunEvent, super::JournalError> {
        self.append_inner(draft, false, None, false)
            .await?
            .ok_or_else(|| super::JournalError::Backend("append unexpectedly skipped".to_string()))
    }

    async fn append_if_no_terminal(
        &self,
        draft: RunEventDraft,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        self.append_inner(draft, true, None, false).await
    }

    async fn append_fenced(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        self.append_inner(draft, true, Some(fence), false).await
    }

    async fn append_claim(
        &self,
        draft: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        self.append_inner(draft, true, Some(fence), true).await
    }

    async fn append_fenced_pair(
        &self,
        marker: RunEventDraft,
        event: RunEventDraft,
        fence: u64,
    ) -> Result<Option<RunEvent>, super::JournalError> {
        hit(&self.failpoints, Failpoint::JournalAppendBeforeWrite).map_err(failpoint_error)?;
        let path = self.path(&event.run_id)?;
        let _lock = self.lock().await?;
        self.ensure_append_boundary(&path).await?;
        let existing = self.read_path(&path).await?;
        if !matches!(
            super::latest_claim(&existing),
            Some((current, expires)) if current == fence && expires > super::now_ms()
        ) || existing
            .iter()
            .any(|event| super::is_terminal_kind(&event.event))
        {
            return Ok(None);
        }
        let marker_seq = existing.last().map(|event| event.seq + 1).unwrap_or(0);
        let mut marker = marker.into_event(marker_seq);
        let mut event = event.into_event(marker_seq + 1);
        marker.seq = marker_seq;
        event.seq = marker_seq + 1;
        let mut bytes = Vec::new();
        for item in [&marker, &event] {
            let mut line = serde_json::to_vec(item)
                .map_err(|error| super::JournalError::Serde(error.to_string()))?;
            line.push(b'\n');
            bytes.extend_from_slice(&line);
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await
            .map_err(|error| {
                super::JournalError::Io(format!("open {}: {error}", path.display()))
            })?;
        use tokio::io::AsyncWriteExt;
        file.write_all(&bytes).await.map_err(|error| {
            super::JournalError::Io(format!("append {}: {error}", path.display()))
        })?;
        file.flush().await.map_err(|error| {
            super::JournalError::Io(format!("flush {}: {error}", path.display()))
        })?;
        file.sync_all().await.map_err(|error| {
            super::JournalError::Io(format!("fsync {}: {error}", path.display()))
        })?;
        drop(file);
        hit(&self.failpoints, Failpoint::JournalAppendAfterWrite).map_err(failpoint_error)?;
        Ok(Some(event))
    }

    async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, super::JournalError> {
        let path = self.path(run_id)?;
        let _lock = self.lock().await?;
        self.read_path(&path).await
    }

    async fn list_runs(&self) -> Result<Vec<RunSummary>, super::JournalError> {
        let _lock = self.lock().await?;
        let mut entries = tokio::fs::read_dir(&self.dir).await.map_err(|error| {
            super::JournalError::Io(format!("read {}: {error}", self.dir.display()))
        })?;
        let mut summaries = Vec::new();
        while let Some(entry) = entries.next_entry().await.map_err(|error| {
            super::JournalError::Io(format!("read {}: {error}", self.dir.display()))
        })? {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("jsonl") {
                continue;
            }
            let run_id = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or_default()
                .to_string();
            let events = self.read_path(&path).await?;
            if let Some(summary) = RunSummary::from_events(&run_id, &events) {
                summaries.push(summary);
            }
        }
        summaries.sort_by_key(|summary| summary.started_at_ms);
        Ok(summaries)
    }

    async fn prune(&self, run_id: &str, keep: usize) -> Result<(), super::JournalError> {
        let path = self.path(run_id)?;
        let _lock = self.lock().await?;
        let events = self.read_path(&path).await?;
        let original_len = events.len();
        let events = super::retain_events(events, keep);
        if events.len() == original_len {
            return Ok(());
        }
        let tmp = self
            .dir
            .join(format!(".{}.{}.tmp", run_id, uuid::Uuid::new_v4().simple()));
        let mut bytes = Vec::new();
        for event in &events {
            let mut line = serde_json::to_vec(event)
                .map_err(|error| super::JournalError::Serde(error.to_string()))?;
            line.push(b'\n');
            bytes.extend_from_slice(&line);
        }
        tokio::fs::write(&tmp, &bytes).await.map_err(|error| {
            super::JournalError::Io(format!("write {}: {error}", tmp.display()))
        })?;
        tokio::fs::OpenOptions::new()
            .write(true)
            .open(&tmp)
            .await
            .map_err(|error| super::JournalError::Io(format!("open {}: {error}", tmp.display())))?
            .sync_all()
            .await
            .map_err(|error| {
                super::JournalError::Io(format!("fsync {}: {error}", tmp.display()))
            })?;
        tokio::fs::rename(&tmp, &path).await.map_err(|error| {
            super::JournalError::Io(format!("publish {}: {error}", path.display()))
        })?;
        Ok(())
    }
}
