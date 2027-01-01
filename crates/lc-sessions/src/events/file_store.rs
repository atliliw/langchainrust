//! Durable, file-backed [`EventStore`].
//!
//! Layout: one JSONL file per `(session_id, branch)` under
//! `<root>/<hex(session_id)>/<hex(branch)>.jsonl`, plus an advisory lock file
//! at `<root>/<hex(session_id)>/<hex(branch)>.lock`. Components are
//! hex-encoded so an arbitrary session/branch name can never escape the root
//! directory (no `/`, `..`, or platform separators).
//!
//! ## Multi-process safety (C2)
//!
//! Every *mutating* operation (`append`, `append_batch`, `delete_before`,
//! `fork`'s writes into the destination branch) takes an **exclusive advisory
//! lock** on the per-`(session, branch)` lock file for the whole
//! read-modify-write window. Locking granularity is one lock per
//! `(session_id, branch)` pair: different branches and different sessions
//! never contend. The lock is an OS advisory record lock (via [`fs4`]: `flock`
//! on Unix, `LockFileEx` on Windows), so it is honoured across processes, not
//! just across `FileEventStore` instances in one process.
//!
//! `append` under the lock is `lock → read the branch → skip an already
//! present id → append line → sync_data → unlock`. That makes the
//! latest-id check and the write atomic with respect to any other process
//! appending to the same branch. Reads (`read`, `read_turns_range`,
//! `latest_id`) stay lock-free: they observe either the old file or a
//! prefix-complete append, and a torn trailing line is ignored.
//!
//! Session manager operations additionally hold a session-wide advisory lock
//! across model calls, commits, forks and deletion. Direct `EventStore` mutation
//! calls do not acquire this manager-level guard automatically.
//!
//! Bounded waits: lock acquisition retries with a deadline
//! (`LOCK_TIMEOUT`) instead of blocking forever; a timeout surfaces as
//! [`SessionError::StoreError`]. The blocking lock + file IO run inside
//! [`tokio::task::spawn_blocking`], so the async runtime is never blocked.
//!
//! Writes remain append-only (`OpenOptions::append` + `sync_data`), and each
//! event id is written once: `append` skips ids already present at or below
//! the current latest id, which makes a crash replay idempotent. A torn
//! trailing line (crash mid-write) is ignored on read instead of failing the
//! whole session.
//!
//! Limits (documented intentionally):
//! - `delete_before` rewrites the file (compaction is rare); ordinary appends
//!   never rewrite.
//! - `clear_session` removes the whole session directory without taking every
//!   branch lock; it is a teardown operation and should not race live writers.
//! - Lock files are deliberately never deleted: removing a lock file while
//!   another process waits on it would let a later creator lock a different
//!   inode and break mutual exclusion. They are empty and tiny.
//! - `latest_id` then `append` as two *separate* calls is a snapshot followed
//!   by a write: `append` re-reads the true latest under the lock, so no
//!   corruption occurs, but an id computed from a stale `latest_id` may be
//!   skipped as already-present. Cross-process `EventSessionManager::chat`
//!   turns therefore need a shared database-backed store (or one writer
//!   process per session); direct event appends are safe.
//! - Advisory locks require all writers to cooperate (same store type) and a
//!   filesystem with working record locks; NFS setups vary by mount options.

use super::model::SessionEvent;
use super::store::{EventStore, PendingMemoryTurn};
use crate::store::SessionError;
use async_trait::async_trait;
use fs4::{FileExt, TryLockError};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

type SessionBranch = (String, String);

// Keep the public marker and existing JSON readable. A cursor distinguishes a
// committed batch from an identical question and answer in an earlier turn.
#[derive(serde::Serialize, serde::Deserialize)]
struct FilePendingTurn {
    #[serde(flatten)]
    turn: PendingMemoryTurn,
    #[serde(default)]
    after_id: Option<u64>,
}

type SessionLocks = StdMutex<HashMap<SessionBranch, Weak<Mutex<()>>>>;

type SharedLocks = StdMutex<HashMap<(PathBuf, String, Option<String>), Weak<Mutex<()>>>>;
static SHARED_SESSION_LOCKS: OnceLock<SharedLocks> = OnceLock::new();

fn shared_session_lock(root: &Path, session_id: &str, branch: Option<&str>) -> Arc<Mutex<()>> {
    let root = std::fs::canonicalize(root)
        .or_else(|_| std::path::absolute(root))
        .unwrap_or_else(|_| root.to_path_buf());
    let mut locks = SHARED_SESSION_LOCKS
        .get_or_init(|| StdMutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if locks.len() > 2048 {
        locks.retain(|_, lock| lock.strong_count() > 0);
    }
    let key = (root, session_id.to_string(), branch.map(str::to_string));
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    lock
}

/// Maximum time to wait for another process to release a branch lock.
const LOCK_TIMEOUT: Duration = Duration::from_secs(10);
/// How long to sleep between non-blocking lock attempts.
const LOCK_RETRY: Duration = Duration::from_millis(5);

/// Monotonic suffix keeping compaction temp files distinct across processes
/// and concurrent compactions of the same branch are already excluded by the
/// branch lock.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// File-backed event store. Construct with [`FileEventStore::new`].
///
/// Safe to share across tasks and across processes (see the module docs for
/// the lock protocol).
pub struct FileEventStore {
    root: PathBuf,
    /// F-09: striped locks exposed via [`EventStore::session_lock`], shared by
    /// every manager over this store. These serialize a manager's
    /// `chat()`/`record_tool_use()` sequence in-process; they are *separate*
    /// from the internal IO locks so a manager holding one can still call
    /// `append` without deadlocking.
    /// Whole-session locks (branch-independent): delete/fork exclude in-flight
    /// turns on every branch.
    /// In-process fast-path locks around each mutating store operation. These
    /// avoid making two local tasks in the same process contend on the OS
    /// file lock; cross-process correctness comes from the lock file itself.
    io_locks: SessionLocks,
}

impl FileEventStore {
    /// Creates a store rooted at `root` (created lazily on first write).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            io_locks: StdMutex::new(HashMap::new()),
        }
    }

    /// The directory this store writes to.
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }

    fn component(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len() * 2);
        for byte in raw.as_bytes() {
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }

    fn path(&self, session_id: &str, branch: &str) -> PathBuf {
        self.root
            .join(Self::component(session_id))
            .join(format!("{}.jsonl", Self::component(branch)))
    }

    fn lock_path(&self, session_id: &str, branch: &str) -> PathBuf {
        self.root
            .join(Self::component(session_id))
            .join(format!("{}.lock", Self::component(branch)))
    }

    /// FA-06: per-session `chat()` pending-memory marker. It lives in the
    /// (non-branch) session directory, so a manager retrying on any branch sees
    /// the same marker and `clear_session` removes it with the session.
    fn pending_memory_turn_path(&self, session_id: &str) -> PathBuf {
        self.root
            .join(Self::component(session_id))
            .join("pending-memory.json")
    }

    fn session_lock_for(&self, session_id: &str, branch: &str) -> Arc<Mutex<()>> {
        shared_session_lock(&self.root, session_id, Some(branch))
    }

    fn io_lock_for(&self, session_id: &str, branch: &str) -> Arc<Mutex<()>> {
        let mut locks = self.io_locks.lock().unwrap_or_else(|e| e.into_inner());
        // A long-running host may archive sessions without deleting them.
        // Keep active locks shared, but periodically release idle keys.
        if locks.len() > 2048 {
            locks.retain(|_, lock| lock.strong_count() > 0);
        }
        let key = (session_id.to_owned(), branch.to_owned());
        if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
            return lock;
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(key, Arc::downgrade(&lock));
        lock
    }

    async fn read_all(
        &self,
        session_id: &str,
        branch: &str,
    ) -> Result<Vec<SessionEvent>, SessionError> {
        let path = self.path(session_id, branch);
        tokio::task::spawn_blocking(move || read_events_file(&path))
            .await
            .map_err(|error| SessionError::StoreError(format!("read task join: {error}")))?
    }

    /// Append a group of events that all belong to the same
    /// `(session_id, branch)`, holding that branch's IO gate and file lock.
    async fn append_group(
        &self,
        key: &SessionBranch,
        events: Vec<SessionEvent>,
    ) -> Result<(), SessionError> {
        if events.is_empty() {
            return Ok(());
        }
        let (session_id, branch) = key;
        let io_lock = self.io_lock_for(session_id, branch);
        let _guard = io_lock.lock().await;
        let data_path = self.path(session_id, branch);
        let lock_path = self.lock_path(session_id, branch);
        tokio::task::spawn_blocking(move || append_group_blocking(&data_path, &lock_path, &events))
            .await
            .map_err(|error| SessionError::StoreError(format!("append task join: {error}")))?
    }
}

/// How a branch file's tail must be repaired before the next append.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TailFix {
    /// File is empty or ends with `\n`; write straight through.
    None,
    /// Last line is valid JSON but lacks the trailing newline.
    Newline,
    /// Last line is a torn write; truncate the file to this byte offset.
    Truncate(u64),
}

/// Parses one JSONL line.
///
/// A line is either a single historical event object or a JSON array written
/// for an atomic multi-event batch (FA-22). A torn array line fails both parses,
/// so the whole batch is discarded by the tail-repair path instead of exposing
/// a prefix of it.
fn parse_event_line(line: &[u8]) -> Result<Vec<SessionEvent>, serde_json::Error> {
    match serde_json::from_slice::<SessionEvent>(line) {
        Ok(event) => Ok(vec![event]),
        // Report the single-event error when the line is not a batch either.
        Err(single_error) => {
            serde_json::from_slice::<Vec<SessionEvent>>(line).map_err(|_| single_error)
        }
    }
}

/// Reads a branch file and reports how its tail must be repaired before an
/// append. A missing file is an empty branch; only the trailing torn line is
/// tolerated.
fn read_events_with_tail(path: &Path) -> Result<(Vec<SessionEvent>, TailFix), SessionError> {
    // Byte-oriented: a crash while writing a multi-byte character leaves an
    // invalid UTF-8 tail. `read_to_string` would reject the whole file, losing
    // every complete line before it.
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), TailFix::None))
        }
        Err(error) => {
            return Err(SessionError::StoreError(format!(
                "read {}: {error}",
                path.display()
            )))
        }
    };

    let mut events = Vec::new();
    let mut torn = false;
    let len = bytes.len();
    let mut start = 0usize;

    while start < len {
        let newline = bytes[start..].iter().position(|byte| *byte == b'\n');
        let end = newline.map(|offset| start + offset).unwrap_or(len);
        let line = &bytes[start..end];
        let is_last = end == len;

        if !line.iter().all(|byte| byte.is_ascii_whitespace()) {
            match parse_event_line(line) {
                Ok(parsed) => events.extend(parsed),
                // A crash during an append can leave a torn final line. Ignore
                // only the trailing one; corruption in the middle is an error.
                Err(error) if is_last => {
                    torn = true;
                    log::warn!(
                        target: "lc_sessions::events::file_store",
                        "ignoring torn trailing event in {}: {error}",
                        path.display()
                    );
                }
                Err(error) => {
                    return Err(SessionError::StoreError(format!(
                        "parse {}: {error}",
                        path.display()
                    )))
                }
            }
        }

        if is_last {
            break;
        }
        start = end + 1;
    }
    events.sort_by_key(|event| event.id);

    let tail = if bytes.is_empty() || bytes.last() == Some(&b'\n') {
        TailFix::None
    } else if torn {
        // Drop the torn bytes, keeping every complete line.
        let keep = bytes
            .iter()
            .rposition(|byte| *byte == b'\n')
            .map(|position| position as u64 + 1)
            .unwrap_or(0);
        TailFix::Truncate(keep)
    } else {
        // Valid final event without a newline: add a separator so the next
        // event does not concatenate onto it.
        TailFix::Newline
    };
    Ok((events, tail))
}

/// Reads and parses one branch file (lock-free).
fn read_events_file(path: &Path) -> Result<Vec<SessionEvent>, SessionError> {
    Ok(read_events_with_tail(path)?.0)
}

fn open_lock_file(path: &Path) -> Result<std::fs::File, SessionError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| {
            SessionError::StoreError(format!("create {}: {error}", parent.display()))
        })?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|error| SessionError::StoreError(format!("open lock {}: {error}", path.display())))
}

/// Acquires an exclusive advisory lock, polling until `LOCK_TIMEOUT`.
fn lock_exclusive(file: &std::fs::File, path: &Path) -> Result<(), SessionError> {
    let deadline = Instant::now() + LOCK_TIMEOUT;
    loop {
        match FileExt::try_lock(file) {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(SessionError::StoreError(format!(
                        "timed out after {LOCK_TIMEOUT:?} waiting for branch lock {}",
                        path.display()
                    )));
                }
                std::thread::sleep(LOCK_RETRY);
            }
            Err(TryLockError::Error(error)) => {
                return Err(SessionError::StoreError(format!(
                    "lock {}: {error}",
                    path.display()
                )))
            }
        }
    }
}

/// Writes events as JSONL lines, appending and syncing once.
///
/// FA-22: a multi-event batch is serialized as **one JSON array line**, so the
/// unit of durability is the whole batch. A crash mid-write leaves a torn final
/// line that the reader discards in full — it can never expose only the first
/// (e.g. user) event of a pair. A single event keeps the historical one-object
/// per-line format, so existing files remain readable and single appends keep
/// their line granularity.
///
/// `leading_newline` is set when the existing file's final (valid) line lost
/// its terminating newline, so the first appended event starts on its own
/// line instead of concatenating onto it.
fn write_events_append(
    path: &Path,
    events: &[SessionEvent],
    leading_newline: bool,
) -> Result<(), SessionError> {
    if events.is_empty() {
        return Ok(());
    }
    let mut body = String::new();
    if leading_newline {
        body.push('\n');
    }
    if events.len() == 1 {
        body.push_str(
            &serde_json::to_string(&events[0])
                .map_err(|error| SessionError::StoreError(format!("serialize event: {error}")))?,
        );
        body.push('\n');
    } else {
        body.push_str(&serde_json::to_string(events).map_err(|error| {
            SessionError::StoreError(format!("serialize event batch: {error}"))
        })?);
        body.push('\n');
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| SessionError::StoreError(format!("open {}: {error}", path.display())))?;
    file.write_all(body.as_bytes())
        .map_err(|error| SessionError::StoreError(format!("append {}: {error}", path.display())))?;
    file.sync_data()
        .map_err(|error| SessionError::StoreError(format!("sync {}: {error}", path.display())))?;
    Ok(())
}

/// Repairs a torn/missing-newline tail, then appends under the held lock.
fn repair_tail(path: &Path, fix: TailFix) -> Result<bool, SessionError> {
    match fix {
        TailFix::None => Ok(false),
        TailFix::Newline => Ok(true),
        TailFix::Truncate(keep) => {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .open(path)
                .map_err(|error| {
                    SessionError::StoreError(format!("open {}: {error}", path.display()))
                })?;
            file.set_len(keep).map_err(|error| {
                SessionError::StoreError(format!("truncate {}: {error}", path.display()))
            })?;
            file.sync_data().map_err(|error| {
                SessionError::StoreError(format!("sync {}: {error}", path.display()))
            })?;
            Ok(false)
        }
    }
}

fn unique_tmp_path(path: &Path) -> PathBuf {
    let serial = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.with_extension(format!("jsonl.{}.{serial}.tmp", std::process::id()))
}

/// Unique temp path for the per-session pending-memory marker.
fn pending_memory_tmp_path(path: &Path) -> PathBuf {
    let serial = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.with_extension(format!("json.{}.{serial}.tmp", std::process::id()))
}

/// Replaces the branch file with `events` (compaction), atomically via rename.
fn rewrite_events(path: &Path, events: &[SessionEvent]) -> Result<(), SessionError> {
    let mut body = String::new();
    for event in events {
        body.push_str(
            &serde_json::to_string(event)
                .map_err(|error| SessionError::StoreError(format!("serialize event: {error}")))?,
        );
        body.push('\n');
    }
    let tmp = unique_tmp_path(path);
    std::fs::write(&tmp, body)
        .map_err(|error| SessionError::StoreError(format!("write {}: {error}", tmp.display())))?;
    std::fs::rename(&tmp, path)
        .map_err(|error| SessionError::StoreError(format!("rename {}: {error}", path.display())))
}

/// Appends under an already-held branch lock: reads the true latest id,
/// repairs a torn/missing-newline tail, then writes the idempotent suffix.
/// Returns the number of events written.
fn append_locked(data_path: &Path, events: &[SessionEvent]) -> Result<usize, SessionError> {
    let (existing, tail) = read_events_with_tail(data_path)?;
    let mut latest = existing.last().map(|event| event.id).unwrap_or(0);
    let mut to_write = Vec::new();
    for event in events {
        // Idempotency: an id already covered by the log is a no-op.
        if event.id <= latest {
            continue;
        }
        latest = event.id;
        to_write.push(event.clone());
    }
    if to_write.is_empty() {
        return Ok(0);
    }
    let leading_newline = repair_tail(data_path, tail)?;
    write_events_append(data_path, &to_write, leading_newline)?;
    Ok(to_write.len())
}

/// The locked append body. `latest` is read *under the branch lock*, so the
/// idempotency check and the append are atomic across processes.
fn append_group_blocking(
    data_path: &Path,
    lock_path: &Path,
    events: &[SessionEvent],
) -> Result<(), SessionError> {
    if events.is_empty() {
        return Ok(());
    }
    let lock_file = open_lock_file(lock_path)?;
    lock_exclusive(&lock_file, lock_path)?;
    let result = append_locked(data_path, events).map(|_| ());
    // Release as soon as the read-modify-write window ends (drop would also
    // release it). Ignore unlock errors: the operation result is what matters.
    let _ = FileExt::unlock(&lock_file);
    result
}

fn delete_before_blocking(
    data_path: &Path,
    lock_path: &Path,
    before_id: u64,
) -> Result<(), SessionError> {
    if before_id == 0 {
        return Ok(());
    }
    let lock_file = open_lock_file(lock_path)?;
    lock_exclusive(&lock_file, lock_path)?;
    let result: Result<(), SessionError> = {
        let mut events = read_events_file(data_path)?;
        let before = events.len();
        events.retain(|event| {
            event.id >= before_id || super::store::retain_managed_turn_marker(event, before_id)
        });
        if events.len() != before {
            rewrite_events(data_path, &events)?;
        }
        Ok(())
    };
    let _ = FileExt::unlock(&lock_file);
    result
}

fn fork_blocking(
    src_path: &Path,
    dst_path: &Path,
    dst_lock_path: &Path,
    dst_branch: &str,
    until_id: Option<u64>,
) -> Result<usize, SessionError> {
    // Source reads stay lock-free; only the destination writes take the lock.
    let source = read_events_file(src_path)?;

    let lock_file = open_lock_file(dst_lock_path)?;
    lock_exclusive(&lock_file, dst_lock_path)?;
    let result: Result<usize, SessionError> = {
        let mut candidates = Vec::new();
        for mut event in source {
            if let Some(until) = until_id {
                if event.id > until {
                    break;
                }
            }
            event.branch = dst_branch.to_string();
            candidates.push(event);
        }
        // `append_locked` re-reads the destination latest under the lock and
        // applies the same idempotency rule as a direct append.
        append_locked(dst_path, &candidates)
    };
    let _ = FileExt::unlock(&lock_file);
    result
}

#[async_trait]
impl EventStore for FileEventStore {
    async fn lock_session_operation(
        &self,
        session_id: &str,
    ) -> Result<Box<dyn Send>, SessionError> {
        // Reject before a manager can modify checkpoints or create lock files.
        validate_session_id(session_id)?;
        let local = self.session_wide_lock(session_id).lock_owned().await;
        // This lock is outside the removable session directory and is never
        // unlinked, so all processes continue locking the same file.
        let path = self
            .root
            .join(".session-locks")
            .join(format!("{}.lock", Self::component(session_id)));
        let file = tokio::task::spawn_blocking(move || open_lock_file(&path))
            .await
            .map_err(|e| SessionError::StoreError(format!("session lock task: {e}")))??;
        loop {
            match FileExt::try_lock(&file) {
                Ok(()) => break,
                Err(TryLockError::WouldBlock) => tokio::time::sleep(LOCK_RETRY).await,
                Err(TryLockError::Error(e)) => {
                    return Err(SessionError::StoreError(format!("session lock: {e}")))
                }
            }
        }
        Ok(Box::new((local, file)))
    }
    async fn append(&self, event: &SessionEvent) -> Result<(), SessionError> {
        validate_session_id(&event.session_id)?;
        let key = (event.session_id.clone(), event.branch.clone());
        self.append_group(&key, vec![event.clone()]).await
    }

    async fn append_batch(&self, batch: &[SessionEvent]) -> Result<(), SessionError> {
        // Group events by branch (first-seen order) so a {user, assistant}
        // pair takes the branch lock once, not twice.
        let mut groups: Vec<(SessionBranch, Vec<SessionEvent>)> = Vec::new();
        for event in batch {
            validate_session_id(&event.session_id)?;
            match groups
                .iter()
                .position(|((s, b), _)| s == &event.session_id && b == &event.branch)
            {
                Some(index) => groups[index].1.push(event.clone()),
                None => groups.push((
                    (event.session_id.clone(), event.branch.clone()),
                    vec![event.clone()],
                )),
            }
        }
        for (key, events) in groups {
            self.append_group(&key, events).await?;
        }
        Ok(())
    }

    async fn load_pending_memory_turn(
        &self,
        session_id: &str,
    ) -> Result<Option<PendingMemoryTurn>, SessionError> {
        validate_session_id(session_id)?;
        let path = self.pending_memory_turn_path(session_id);
        let marker: Option<FilePendingTurn> =
            tokio::task::spawn_blocking(move || match std::fs::read(&path) {
                Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|error| {
                    SessionError::StoreError(format!("parse {}: {error}", path.display()))
                }),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(error) => Err(SessionError::StoreError(format!(
                    "read {}: {error}",
                    path.display()
                ))),
            })
            .await
            .map_err(|error| {
                SessionError::StoreError(format!("pending-memory read task: {error}"))
            })??;
        let Some(marker) = marker else {
            return Ok(None);
        };
        if let Some(cursor) = marker.after_id {
            use super::model::EventPayload;
            let events = self
                .read(session_id, &marker.turn.branch, Some(cursor))
                .await?;
            // The batch can be durable even if the process died before clearing
            // its marker. Treat the log as authoritative. Do not unlink a marker
            // from a read path that may run outside a manager's session lock.
            if events.windows(2).any(|pair| {
                pair[0].turn_index == pair[1].turn_index
                    && matches!((&pair[0].payload, &pair[1].payload),
                        (EventPayload::UserMessage { content: input },
                         EventPayload::AssistantMessage { content: output })
                            if input == &marker.turn.input && output == &marker.turn.output)
            }) {
                return Ok(None);
            }
        }
        Ok(Some(marker.turn))
    }

    async fn save_pending_memory_turn(
        &self,
        session_id: &str,
        turn: &PendingMemoryTurn,
    ) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        let path = self.pending_memory_turn_path(session_id);
        let log = self.path(session_id, &turn.branch);
        let turn = turn.clone();
        tokio::task::spawn_blocking(move || {
            let cursor = read_events_file(&log)?.last().map_or(0, |event| event.id);
            let marker = FilePendingTurn {
                turn,
                after_id: Some(cursor),
            };
            let bytes = serde_json::to_vec(&marker).map_err(|error| {
                SessionError::StoreError(format!("serialize pending turn: {error}"))
            })?;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    SessionError::StoreError(format!("create {}: {error}", parent.display()))
                })?;
            }
            let tmp = pending_memory_tmp_path(&path);
            std::fs::write(&tmp, &bytes).map_err(|error| {
                SessionError::StoreError(format!("write {}: {error}", tmp.display()))
            })?;
            std::fs::rename(&tmp, &path).map_err(|error| {
                SessionError::StoreError(format!("rename {}: {error}", path.display()))
            })
        })
        .await
        .map_err(|error| SessionError::StoreError(format!("pending-memory write task: {error}")))?
    }

    async fn clear_pending_memory_turn(&self, session_id: &str) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        let path = self.pending_memory_turn_path(session_id);
        tokio::task::spawn_blocking(move || match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(SessionError::StoreError(format!(
                "remove {}: {error}",
                path.display()
            ))),
        })
        .await
        .map_err(|error| SessionError::StoreError(format!("pending-memory clear task: {error}")))?
    }

    async fn read(
        &self,
        session_id: &str,
        branch: &str,
        after: Option<u64>,
    ) -> Result<Vec<SessionEvent>, SessionError> {
        validate_session_id(session_id)?;
        let after = after.unwrap_or(0);
        Ok(self
            .read_all(session_id, branch)
            .await?
            .into_iter()
            .filter(|event| event.id > after)
            .collect())
    }

    async fn read_turns_range(
        &self,
        session_id: &str,
        branch: &str,
        from_turn: u64,
        to_turn: u64,
    ) -> Result<Vec<SessionEvent>, SessionError> {
        validate_session_id(session_id)?;
        Ok(self
            .read_all(session_id, branch)
            .await?
            .into_iter()
            .filter(|event| event.turn_index >= from_turn && event.turn_index <= to_turn)
            .collect())
    }

    async fn fork(
        &self,
        session_id: &str,
        src_branch: &str,
        dst_branch: &str,
        until_id: Option<u64>,
    ) -> Result<usize, SessionError> {
        validate_session_id(session_id)?;
        let io_lock = self.io_lock_for(session_id, dst_branch);
        let _guard = io_lock.lock().await;
        let src_path = self.path(session_id, src_branch);
        let dst_path = self.path(session_id, dst_branch);
        let dst_lock_path = self.lock_path(session_id, dst_branch);
        let dst_branch = dst_branch.to_string();
        tokio::task::spawn_blocking(move || {
            fork_blocking(&src_path, &dst_path, &dst_lock_path, &dst_branch, until_id)
        })
        .await
        .map_err(|error| SessionError::StoreError(format!("fork task join: {error}")))?
    }

    async fn latest_id(&self, session_id: &str, branch: &str) -> Result<u64, SessionError> {
        validate_session_id(session_id)?;
        // Read-only and lock-free: a snapshot of the highest present id. The
        // append path re-reads this under the branch lock, so a stale value
        // here can never corrupt the log.
        let path = self.path(session_id, branch);
        tokio::task::spawn_blocking(move || {
            read_events_file(&path).map(|events| events.last().map(|event| event.id).unwrap_or(0))
        })
        .await
        .map_err(|error| SessionError::StoreError(format!("latest task join: {error}")))?
    }

    async fn clear_session(&self, session_id: &str) -> Result<(), SessionError> {
        // The empty string hex-encodes to an empty path component. Joining it
        // would otherwise target the store root, including unrelated sessions.
        validate_session_id(session_id)?;
        let path = self.root.join(Self::component(session_id));
        match tokio::fs::remove_dir_all(&path).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(SessionError::StoreError(format!(
                    "remove {}: {error}",
                    path.display()
                )))
            }
        }
        // Drop this session's in-process IO locks; the table otherwise grew
        // one entry per session for the lifetime of the process.
        {
            let mut locks = self.io_locks.lock().unwrap_or_else(|e| e.into_inner());
            locks.retain(|(session, _), lock| {
                session.as_str() != session_id || lock.strong_count() > 0
            });
        }
        Ok(())
    }

    async fn delete_before(
        &self,
        session_id: &str,
        branch: &str,
        before_id: u64,
    ) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        if before_id == 0 {
            return Ok(());
        }
        let io_lock = self.io_lock_for(session_id, branch);
        let _guard = io_lock.lock().await;
        let data_path = self.path(session_id, branch);
        let lock_path = self.lock_path(session_id, branch);
        tokio::task::spawn_blocking(move || {
            delete_before_blocking(&data_path, &lock_path, before_id)
        })
        .await
        .map_err(|error| SessionError::StoreError(format!("delete task join: {error}")))?
    }

    fn session_lock(&self, session_id: &str, branch: &str) -> Arc<Mutex<()>> {
        self.session_lock_for(session_id, branch)
    }

    fn session_wide_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        shared_session_lock(&self.root, session_id, None)
    }
}

fn validate_session_id(id: &str) -> Result<(), SessionError> {
    if id.is_empty() {
        return Err(SessionError::StoreError("empty session ID".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::model::EventPayload;
    use std::collections::HashSet;
    use tokio::io::AsyncWriteExt;

    fn event(id: u64, session: &str, branch: &str, turn: u64) -> SessionEvent {
        SessionEvent::now(
            id,
            session,
            turn,
            branch,
            EventPayload::UserMessage {
                content: format!("message {id}"),
            },
        )
    }

    fn temp_root() -> PathBuf {
        std::env::temp_dir().join(format!("lc-events-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn session_delivery_prunes_idle_locks_without_splitting_active_writers() {
        let store = FileEventStore::new(temp_root());
        let active = store.io_lock_for("active", "main");
        for index in 0..4096 {
            drop(store.io_lock_for(&index.to_string(), "main"));
        }
        assert!(Arc::ptr_eq(&active, &store.io_lock_for("active", "main")));
        assert!(store.io_locks.lock().unwrap().len() <= 2048);
    }

    #[tokio::test]
    async fn session_delivery_empty_session_id_preserves_other_sessions() {
        let root = temp_root();
        let store = Arc::new(FileEventStore::new(&root));
        let manager = crate::EventSessionManager::new(store.clone());
        let first = manager.create_session().await.unwrap();
        let second = manager.create_session().await.unwrap();
        assert!(manager.delete_session("").await.is_err());
        assert!(store.clear_session("").await.is_err());
        assert!(store.append(&event(1, "", "main", 0)).await.is_err());
        assert!(manager.history(&first).await.is_ok());
        assert!(manager.history(&second).await.is_ok());
        manager.delete_session(&first).await.unwrap();
        assert!(manager.history(&second).await.is_ok());
        tokio::fs::remove_dir_all(root).await.unwrap();
    }

    #[tokio::test]
    async fn persists_across_instances_and_is_idempotent() {
        let root = temp_root();
        let first = FileEventStore::new(&root);
        first.append(&event(1, "s1", "main", 0)).await.unwrap();
        first.append(&event(2, "s1", "main", 1)).await.unwrap();
        // Replay of an existing id is a no-op.
        first.append(&event(2, "s1", "main", 1)).await.unwrap();

        let second = FileEventStore::new(&root);
        let events = second.read("s1", "main", None).await.unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(second.latest_id("s1", "main").await.unwrap(), 2);
        assert_eq!(
            second
                .read_turns_range("s1", "main", 1, 1)
                .await
                .unwrap()
                .len(),
            1
        );

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[tokio::test]
    async fn fork_and_delete_before() {
        let root = temp_root();
        let store = FileEventStore::new(&root);
        store.append(&event(1, "s1", "main", 0)).await.unwrap();
        store.append(&event(2, "s1", "main", 1)).await.unwrap();
        store.append(&event(3, "s1", "main", 2)).await.unwrap();

        assert_eq!(
            store.fork("s1", "main", "branch-a", Some(2)).await.unwrap(),
            2
        );
        let forked = store.read("s1", "branch-a", None).await.unwrap();
        assert_eq!(forked.len(), 2);
        assert!(forked.iter().all(|event| event.branch == "branch-a"));

        store.delete_before("s1", "main", 3).await.unwrap();
        let remaining = store.read("s1", "main", None).await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, 3);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[tokio::test]
    async fn torn_trailing_line_is_ignored() {
        let root = temp_root();
        let store = FileEventStore::new(&root);
        store.append(&event(1, "s1", "main", 0)).await.unwrap();

        let path = store.path("s1", "main");
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .unwrap();
        file.write_all(b"{\"id\":2,\"torn\":").await.unwrap();
        file.sync_data().await.unwrap();

        let reopened = FileEventStore::new(&root);
        let events = reopened.read("s1", "main", None).await.unwrap();
        assert_eq!(events.len(), 1);

        // A later append must repair the torn tail (truncate it) instead of
        // concatenating the next event onto the partial bytes.
        reopened.append(&event(2, "s1", "main", 1)).await.unwrap();
        let after_repair = FileEventStore::new(&root)
            .read("s1", "main", None)
            .await
            .unwrap();
        assert_eq!(after_repair.len(), 2);
        assert_eq!(after_repair[1].id, 2);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    /// C2: two independent store instances (simulating two processes over the
    /// same directory) append the same 100 ids concurrently. The branch lock
    /// plus idempotent append must leave every id present exactly once.
    #[tokio::test]
    async fn concurrent_instances_append_all_ids_exactly_once() {
        let root = temp_root();
        let first = Arc::new(FileEventStore::new(&root));
        let second = Arc::new(FileEventStore::new(&root));

        let mut handles = Vec::new();
        for store in [first.clone(), second.clone()] {
            handles.push(tokio::spawn(async move {
                for id in 1..=100u64 {
                    store.append(&event(id, "s1", "main", id)).await.unwrap();
                }
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        // Reopen: neither instance's in-memory state is consulted.
        let reopened = FileEventStore::new(&root);
        let events = reopened.read("s1", "main", None).await.unwrap();
        let ids: HashSet<u64> = events.iter().map(|event| event.id).collect();
        assert_eq!(events.len(), 100, "no duplicated or lost events");
        assert_eq!(ids.len(), 100, "every id present exactly once");
        assert_eq!(ids, (1..=100u64).collect::<HashSet<_>>());
        assert_eq!(reopened.latest_id("s1", "main").await.unwrap(), 100);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    /// FA-22: a multi-event batch lands as one JSON array line, so a torn write
    /// is discarded as a whole instead of exposing only the first event (e.g. an
    /// orphan user message without its assistant reply).
    #[tokio::test]
    async fn batch_is_one_array_line_and_roundtrips() {
        let root = temp_root();
        let store = FileEventStore::new(&root);
        let batch = vec![event(1, "s1", "main", 0), event(2, "s1", "main", 0)];
        store.append_batch(&batch).await.unwrap();

        let path = store.path("s1", "main");
        let contents = std::fs::read_to_string(&path).unwrap();
        let non_empty_lines: Vec<&str> = contents
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        assert_eq!(
            non_empty_lines.len(),
            1,
            "a batch must be written as one line, got {contents:?}"
        );
        assert!(
            non_empty_lines[0].trim_start().starts_with('['),
            "batch line must be a JSON array, got {contents:?}"
        );

        let read = FileEventStore::new(&root)
            .read("s1", "main", None)
            .await
            .unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[0].id, 1);
        assert_eq!(read[1].id, 2);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    /// FA-22: a crash after only part of a batch line reached the file must not
    /// expose the complete first event. The torn array line is dropped in full
    /// and a later retry of the same ids appends cleanly.
    #[tokio::test]
    async fn torn_batch_line_leaves_no_orphan_event() {
        let root = temp_root();
        let store = FileEventStore::new(&root);
        store.append(&event(1, "s1", "main", 0)).await.unwrap();

        // Simulate a partial write of a two-event array line.
        let path = store.path("s1", "main");
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .unwrap();
        file.write_all(b"[{\"id\":2,\"session_id\":\"s1\",\"turn_index\":0,\"branch\":\"main\",")
            .await
            .unwrap();
        file.sync_data().await.unwrap();
        drop(file);

        // Only the complete single event is visible; no orphan user event.
        let reopened = FileEventStore::new(&root);
        let events = reopened.read("s1", "main", None).await.unwrap();
        assert_eq!(
            events.len(),
            1,
            "torn batch must not expose a partial event"
        );
        assert_eq!(events[0].id, 1);
        assert_eq!(reopened.latest_id("s1", "main").await.unwrap(), 1);

        // The retry can reuse ids 2 and 3; the torn tail is repaired first.
        reopened
            .append_batch(&[event(2, "s1", "main", 0), event(3, "s1", "main", 0)])
            .await
            .unwrap();
        let after = FileEventStore::new(&root)
            .read("s1", "main", None)
            .await
            .unwrap();
        let ids: Vec<u64> = after.iter().map(|event| event.id).collect();
        assert_eq!(ids, vec![1, 2, 3]);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }

    #[tokio::test]
    async fn session_delivery_recovers_committed_memory_batch_after_reopen() {
        let root = temp_root();
        let store = FileEventStore::new(&root);
        let turn = PendingMemoryTurn {
            branch: "main".into(),
            input: "question".into(),
            output: "answer".into(),
        };
        let pair = |id: u64| {
            [
                SessionEvent::now(
                    id,
                    "s",
                    id,
                    "main",
                    EventPayload::UserMessage {
                        content: turn.input.clone(),
                    },
                ),
                SessionEvent::now(
                    id + 1,
                    "s",
                    id,
                    "main",
                    EventPayload::AssistantMessage {
                        content: turn.output.clone(),
                    },
                ),
            ]
        };
        store.append_batch(&pair(1)).await.unwrap();
        store.save_pending_memory_turn("s", &turn).await.unwrap();
        // The previous identical pair must not satisfy the new pending turn.
        assert_eq!(
            store.load_pending_memory_turn("s").await.unwrap().as_ref(),
            Some(&turn)
        );
        store.append_batch(&pair(3)).await.unwrap();
        // Simulate a crash before clearing the marker.
        let reopened = Arc::new(FileEventStore::new(&root));
        let manager = crate::EventSessionManager::new(reopened.clone());
        assert!(reopened
            .load_pending_memory_turn("s")
            .await
            .unwrap()
            .is_none());
        // A managed projection can compact the log before the next chat.
        // Pruning the committed pair must not resurrect its old marker.
        crate::EventSessionManager::new(reopened.clone())
            .with_auto_compaction(crate::AutoCompaction::new(1).unwrap())
            .record_confirmed_turn("s", "delivery", "managed".into(), "done".into())
            .await
            .unwrap();
        assert!(!reopened.pending_memory_turn_path("s").exists());
        assert!(reopened
            .load_pending_memory_turn("s")
            .await
            .unwrap()
            .is_none());
        manager
            .run_turn("s", "new".into(), |_| async { Ok("reply".into()) })
            .await
            .unwrap();
        assert_eq!(
            manager.history("s").await.unwrap().last().unwrap().content,
            "reply"
        );
        // Old markers have no cursor and must remain pending until retried.
        std::fs::write(
            reopened.pending_memory_turn_path("s"),
            serde_json::to_vec(&turn).unwrap(),
        )
        .unwrap();
        assert_eq!(
            reopened.load_pending_memory_turn("s").await.unwrap(),
            Some(turn)
        );
        tokio::fs::remove_dir_all(root).await.unwrap();
    }

    /// FA-06: the pending-memory marker is persisted, so it is visible to a
    /// second store instance (shared retry dedupe) and survives a manager
    /// restart. Clearing is instance-independent too.
    #[tokio::test]
    async fn pending_memory_marker_is_shared_across_instances() {
        let root = temp_root();
        let first = FileEventStore::new(&root);
        let turn = PendingMemoryTurn {
            branch: "main".to_string(),
            input: "question".to_string(),
            output: "answer".to_string(),
        };
        first.save_pending_memory_turn("s1", &turn).await.unwrap();

        let second = FileEventStore::new(&root);
        assert_eq!(
            second.load_pending_memory_turn("s1").await.unwrap(),
            Some(turn)
        );
        second.clear_pending_memory_turn("s1").await.unwrap();
        assert!(first
            .load_pending_memory_turn("s1")
            .await
            .unwrap()
            .is_none());

        let _ = tokio::fs::remove_dir_all(&root).await;
    }
}
