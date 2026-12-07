//! Durable transcript stores for [`GroupChat`](super::GroupChat) (C3).
//!
//! A [`GroupChatTranscriptStore`] persists each [`GroupMessage`] under a caller
//! supplied `run_id`, so a restarted process can reload the roundtable and keep
//! speaking from the round after the last recorded one instead of starting over.
//!
//! Two implementations ship with the crate:
//!
//! - [`FileGroupChatTranscriptStore`] — one JSONL file per run id. The run id is
//!   hex-encoded before it becomes a file name (so any string, including `/`,
//!   `..` or non-ASCII, is safe); every append is flushed with `sync_all`; a
//!   re-appended `(round, speaker)` is a no-op; and a half-written trailing line
//!   is skipped on load and repaired before the next append.
//! - [`MemoryGroupChatTranscriptStore`] — process-local, for tests and for
//!   callers that only need resume within one process.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_agents::orchestration::{FileGroupChatTranscriptStore, GroupChat};
//! use std::sync::Arc;
//!
//! let store = Arc::new(FileGroupChatTranscriptStore::new("./transcripts")?);
//! let chat = GroupChat::new(participants, config)?
//!     .with_transcript_store(store, "brief-2026-11-27");
//! ```

use std::collections::HashMap;
use std::fmt;
use std::fs::OpenOptions;
use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::GroupMessage;
use crate::orchestrator::GroupChatError;

/// Durable storage for a [`GroupChat`](super::GroupChat) transcript.
///
/// Implementations are shared across threads (`Send + Sync`) and are addressed by
/// `run_id`: the same id reloads the same conversation. `append` must be
/// idempotent per `(round, speaker)` so a retry after a crash — or a resumed run
/// that re-derives a message — never duplicates a line.
pub trait GroupChatTranscriptStore: Send + Sync {
    /// Loads every message recorded for `run_id`, oldest first.
    ///
    /// An unknown run id yields an empty vector, not an error.
    fn load(&self, run_id: &str) -> Result<Vec<GroupMessage>, GroupChatError>;

    /// Appends one message. Appending a `(round, speaker)` pair that is already
    /// stored is a no-op.
    fn append(&self, run_id: &str, message: &GroupMessage) -> Result<(), GroupChatError>;

    /// Removes the conversation for `run_id`. Clearing an unknown run id is a
    /// no-op.
    fn clear(&self, run_id: &str) -> Result<(), GroupChatError>;
}

fn store_error(action: &str, path: &Path, error: impl fmt::Display) -> GroupChatError {
    GroupChatError::TranscriptStore(format!("{action} {}: {error}", path.display()))
}

/// OS advisory lock on `<transcript>.lock`.
///
/// The struct's process-local mutex only serializes one store instance; several
/// instances (or processes) pointing at one directory would all read "not
/// present" and append the same message. The OS lock makes the read-check-write
/// window atomic across them and is released automatically on crash.
struct TranscriptFileLock {
    file: std::fs::File,
}

impl Drop for TranscriptFileLock {
    fn drop(&mut self) {
        let _ = fs4::FileExt::unlock(&self.file);
    }
}

const TRANSCRIPT_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const TRANSCRIPT_LOCK_RETRY: Duration = Duration::from_millis(2);

fn acquire_transcript_lock(path: &Path) -> Result<TranscriptFileLock, GroupChatError> {
    let mut lock_name = path.as_os_str().to_os_string();
    lock_name.push(".lock");
    let lock_path = PathBuf::from(lock_name);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| store_error("open lock", &lock_path, error))?;
    let deadline = Instant::now() + TRANSCRIPT_LOCK_TIMEOUT;
    loop {
        match fs4::FileExt::try_lock(&file) {
            Ok(()) => return Ok(TranscriptFileLock { file }),
            Err(fs4::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(GroupChatError::TranscriptStore(format!(
                        "timed out waiting for transcript lock {}",
                        lock_path.display()
                    )));
                }
                std::thread::sleep(TRANSCRIPT_LOCK_RETRY);
            }
            Err(fs4::TryLockError::Error(error)) => {
                return Err(store_error("lock", &lock_path, error))
            }
        }
    }
}

/// Hex-encodes a run id into a filesystem-safe file name stem.
fn encode_run_id(run_id: &str) -> String {
    let mut encoded = String::with_capacity(run_id.len() * 2);
    for byte in run_id.as_bytes() {
        encoded.push_str(&format!("{byte:02x}"));
    }
    encoded
}

/// Parses a JSONL body.
///
/// Every newline-terminated record must be valid UTF-8 and valid JSON; a
/// corrupt complete record is an error rather than a silently dropped turn.
/// Only the unterminated bytes after the final newline may be a torn record left
/// by a crashed writer, and only those are discarded.
fn parse_messages(bytes: &[u8]) -> Result<Vec<GroupMessage>, GroupChatError> {
    let (complete, tail) = match bytes.iter().rposition(|&byte| byte == b'\n') {
        Some(end) => (&bytes[..=end], &bytes[end + 1..]),
        None => (&bytes[..0], bytes),
    };
    let text = std::str::from_utf8(complete).map_err(|error| {
        GroupChatError::TranscriptStore(format!(
            "transcript is not valid UTF-8 in a complete record: {error}"
        ))
    })?;

    let mut messages = Vec::new();
    for line in text.split('\n') {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let message = serde_json::from_str::<GroupMessage>(line).map_err(|error| {
            GroupChatError::TranscriptStore(format!(
                "malformed transcript record {line:?}: {error}"
            ))
        })?;
        messages.push(message);
    }

    if !tail.is_empty() {
        log::warn!(
            target: "lc_agents::group_chat",
            "dropping unterminated trailing transcript record ({} byte(s))",
            tail.len()
        );
    }
    Ok(messages)
}

/// Reads a transcript file as raw bytes; a missing file reads as `None`.
///
/// Decoding is deferred to [`parse_messages`] so a torn trailing fragment can be
/// dropped without accepting lossy conversions of complete records.
fn read_content(path: &Path) -> Result<Option<Vec<u8>>, GroupChatError> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(store_error("read", path, error)),
    }
}

/// JSONL transcript store: one `<hex(run_id)>.jsonl` file per run.
///
/// Appends are serialized with a process-local lock, written with a single
/// `write_all`, and flushed with `sync_all` before returning. A torn trailing line
/// left by a crashed writer is ignored by [`load`](GroupChatTranscriptStore::load)
/// and truncated before the next append, so it can never become a malformed
/// complete record.
#[derive(Debug)]
pub struct FileGroupChatTranscriptStore {
    dir: PathBuf,
    lock: Mutex<()>,
}

impl FileGroupChatTranscriptStore {
    /// Creates the store, creating `dir` (recursively) if it does not exist.
    ///
    /// # Errors
    /// [`GroupChatError::TranscriptStore`] when the directory cannot be created.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, GroupChatError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|error| store_error("create directory", &dir, error))?;
        Ok(Self {
            dir,
            lock: Mutex::new(()),
        })
    }

    /// Root directory holding the JSONL files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// File backing `run_id` (whether or not it exists yet).
    ///
    /// The stem is the hex encoding of the UTF-8 bytes of `run_id`, so the path is
    /// safe for ids containing separators or non-ASCII text.
    pub fn path(&self, run_id: &str) -> PathBuf {
        self.dir.join(format!("{}.jsonl", encode_run_id(run_id)))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl GroupChatTranscriptStore for FileGroupChatTranscriptStore {
    fn load(&self, run_id: &str) -> Result<Vec<GroupMessage>, GroupChatError> {
        let _guard = self.lock();
        let path = self.path(run_id);
        match read_content(&path)? {
            Some(bytes) => parse_messages(&bytes),
            None => Ok(Vec::new()),
        }
    }

    fn append(&self, run_id: &str, message: &GroupMessage) -> Result<(), GroupChatError> {
        let path = self.path(run_id);
        let _file_guard = acquire_transcript_lock(&path)?;
        let _guard = self.lock();
        let existing = read_content(&path)?;

        if let Some(bytes) = &existing {
            let duplicate = parse_messages(bytes)?
                .iter()
                .any(|stored| stored.round == message.round && stored.speaker == message.speaker);
            if duplicate {
                return Ok(());
            }
        }

        let line = serde_json::to_string(message)
            .map_err(|error| store_error("serialize transcript message for", &path, error))?;
        let mut body = String::with_capacity(line.len() + 1);
        body.push_str(&line);
        body.push('\n');

        // Append mode opens with FILE_APPEND_DATA only on Windows, which makes
        // `set_len` fail with access denied. Open read/write instead: the
        // transcript lock plus the in-process mutex serialize writers, and the
        // explicit seek-to-end below restores append semantics.
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| store_error("open", &path, error))?;
        // A torn tail has no trailing newline. Truncate it before appending:
        // leaving it in place would turn the fragment into a malformed complete
        // record once the new line follows it, and strict loading would reject
        // the whole file.
        if let Some(bytes) = existing.as_deref() {
            if !bytes.is_empty() && !bytes.ends_with(b"\n") {
                let keep = bytes
                    .iter()
                    .rposition(|&byte| byte == b'\n')
                    .map_or(0, |end| end + 1);
                file.set_len(keep as u64)
                    .map_err(|error| store_error("truncate torn tail", &path, error))?;
            }
        }
        file.seek(SeekFrom::End(0))
            .map_err(|error| store_error("seek", &path, error))?;
        file.write_all(body.as_bytes())
            .map_err(|error| store_error("write", &path, error))?;
        file.sync_all()
            .map_err(|error| store_error("sync", &path, error))
    }

    fn clear(&self, run_id: &str) -> Result<(), GroupChatError> {
        let path = self.path(run_id);
        let _file_guard = acquire_transcript_lock(&path)?;
        let _guard = self.lock();
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(store_error("remove", &path, error)),
        }
    }
}

/// Process-local transcript store backed by a `HashMap`.
///
/// Intended for tests and single-process resume; nothing is written to disk.
#[derive(Debug, Default)]
pub struct MemoryGroupChatTranscriptStore {
    runs: Mutex<HashMap<String, Vec<GroupMessage>>>,
}

impl MemoryGroupChatTranscriptStore {
    /// Creates an empty in-memory store.
    pub fn new() -> Self {
        Self::default()
    }

    fn runs(&self) -> std::sync::MutexGuard<'_, HashMap<String, Vec<GroupMessage>>> {
        self.runs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl GroupChatTranscriptStore for MemoryGroupChatTranscriptStore {
    fn load(&self, run_id: &str) -> Result<Vec<GroupMessage>, GroupChatError> {
        Ok(self.runs().get(run_id).cloned().unwrap_or_default())
    }

    fn append(&self, run_id: &str, message: &GroupMessage) -> Result<(), GroupChatError> {
        let mut runs = self.runs();
        let messages = runs.entry(run_id.to_string()).or_default();
        let duplicate = messages
            .iter()
            .any(|stored| stored.round == message.round && stored.speaker == message.speaker);
        if !duplicate {
            messages.push(message.clone());
        }
        Ok(())
    }

    fn clear(&self, run_id: &str) -> Result<(), GroupChatError> {
        self.runs().remove(run_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(round: usize, speaker: &str, content: &str) -> GroupMessage {
        GroupMessage {
            round,
            speaker: speaker.to_string(),
            content: content.to_string(),
            kind: crate::orchestrator::GroupMessageKind::Speak,
        }
    }

    #[test]
    fn memory_store_is_idempotent_per_round_and_speaker() {
        let store = MemoryGroupChatTranscriptStore::new();
        assert!(store.load("run").unwrap().is_empty());

        let first = message(1, "A", "hello");
        store.append("run", &first).unwrap();
        store.append("run", &first).unwrap();
        // Same round, different speaker is a distinct turn.
        store.append("run", &message(1, "B", "hi")).unwrap();

        assert_eq!(
            store.load("run").unwrap(),
            vec![first, message(1, "B", "hi")]
        );
        // Runs are isolated.
        assert!(store.load("other").unwrap().is_empty());

        store.clear("run").unwrap();
        assert!(store.load("run").unwrap().is_empty());
        store.clear("run").unwrap();
    }

    #[test]
    fn file_store_round_trip_is_idempotent_and_torn_line_tolerant() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();

        let first = message(1, "A", "hello");
        let second = message(2, "B", "world");
        store.append("run/1", &first).unwrap();
        store.append("run/1", &first).unwrap();
        store.append("run/1", &second).unwrap();

        let path = store.path("run/1");
        // Hex of b"run/1", so the separator never reaches the file system.
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            "72756e2f31.jsonl"
        );
        assert_eq!(
            store.load("run/1").unwrap(),
            vec![first.clone(), second.clone()]
        );

        // Simulate a crash mid-append: a fragment with no trailing newline.
        {
            let mut file = OpenOptions::new().append(true).open(&path).unwrap();
            file.write_all(b"{\"round\":3,\"spea").unwrap();
        }
        assert_eq!(
            store.load("run/1").unwrap(),
            vec![first.clone(), second.clone()]
        );

        // The next append starts on a fresh line and stays readable.
        let third = message(3, "A", "third");
        store.append("run/1", &third).unwrap();
        assert_eq!(store.load("run/1").unwrap(), vec![first, second, third]);

        store.clear("run/1").unwrap();
        assert!(store.load("run/1").unwrap().is_empty());
        store.clear("run/1").unwrap();
    }

    #[test]
    fn malformed_complete_record_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        let path = store.path("run");
        std::fs::write(
            &path,
            b"{\"round\":1,\"speaker\":\"A\",\"content\":\"ok\"}\n\
              {\"round\":2,\"oops\":true}\n",
        )
        .unwrap();

        let message = store.load("run").unwrap_err().to_string();
        assert!(message.contains("malformed transcript record"), "{message}");
    }

    #[test]
    fn invalid_utf8_complete_record_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        let path = store.path("run");
        std::fs::write(
            &path,
            b"{\"round\":1,\"speaker\":\"A\",\"content\":\"ok\"}\n\
              {\"round\":2,\"speaker\":\"B\",\"content\":\"\xff\"}\n",
        )
        .unwrap();

        let message = store.load("run").unwrap_err().to_string();
        assert!(message.contains("valid UTF-8"), "{message}");
    }

    #[test]
    fn torn_trailing_record_is_dropped_without_losing_complete_records() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        let path = store.path("run");
        // The first line is complete; the second is a crash fragment with invalid
        // UTF-8 and no terminating newline.
        std::fs::write(
            &path,
            b"{\"round\":1,\"speaker\":\"A\",\"content\":\"ok\"}\n\
              {\"round\":2,\"speaker\":\"B\",\"cont\xff",
        )
        .unwrap();

        assert_eq!(store.load("run").unwrap(), vec![message(1, "A", "ok")]);
    }

    #[test]
    fn legacy_records_infer_failure_placeholders() {
        use crate::orchestrator::GroupMessageKind;

        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        let path = store.path("run");
        // Records written before `kind` existed: no `"kind"` field at all.
        std::fs::write(
            &path,
            b"{\"round\":1,\"speaker\":\"A\",\"content\":\"real output\"}\n\
              {\"round\":2,\"speaker\":\"B\",\"content\":\"[worker failed: B: boom]\"}\n",
        )
        .unwrap();

        let loaded = store.load("run").unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].kind, GroupMessageKind::Speak);
        assert_eq!(loaded[1].kind, GroupMessageKind::Failure);
    }

    #[test]
    fn terminal_record_serializes_its_kind() {
        use crate::orchestrator::GroupMessageKind;

        let dir = tempfile::tempdir().unwrap();
        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        let terminal = GroupMessage {
            round: 2,
            speaker: "\u{0}group_chat:router".to_string(),
            content: "final answer".to_string(),
            kind: GroupMessageKind::Finish,
        };
        store.append("run", &terminal).unwrap();

        assert_eq!(store.load("run").unwrap(), vec![terminal]);
    }
}

#[cfg(test)]
mod concurrency_tests {
    use super::*;

    #[test]
    fn concurrent_instances_append_the_same_message_once() {
        let dir = tempfile::tempdir().unwrap();
        let message = GroupMessage {
            round: 1,
            speaker: "alice".to_string(),
            content: "hello".to_string(),
            kind: crate::orchestrator::GroupMessageKind::Speak,
        };

        let handles: Vec<_> = (0..12)
            .map(|_| {
                let dir = dir.path().to_path_buf();
                let message = message.clone();
                std::thread::spawn(move || {
                    let store = FileGroupChatTranscriptStore::new(dir).unwrap();
                    store.append("run-1", &message).unwrap();
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }

        let store = FileGroupChatTranscriptStore::new(dir.path()).unwrap();
        assert_eq!(store.load("run-1").unwrap().len(), 1);
    }
}
