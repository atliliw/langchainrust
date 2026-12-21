// lc-agents/src/resume.rs
//! Cross-process resume (§4.2 approval/budget gate): suspend-state persistence + recovery.
//!
//! The approval gate's [`ApprovalHandler`](crate::approval::ApprovalHandler)
//! `approve` is purely async — suspending a future to wait for an approval
//! signal works naturally within one process, but **a process death loses the
//! suspension point**: if the process is killed while waiting for approval, the
//! signal never arrives and the agent loop cannot continue. This module
//! serializes "the tool call awaiting approval + the context needed to resume
//! the agent loop" to disk, so a restarted process resumes from the checkpoint
//! instead of replaying the whole conversation.
//!
//! Division of labor:
//!
//! - [`PendingApproval`]: the pending tool + a snapshot of inputs /
//!   intermediate steps / iteration / budget totals, `Serialize + Deserialize`.
//! - [`ResumeStore`]: checkpoint persistence interface.
//! - [`FileResumeStore`]: disk implementation (JSON + atomic write), for real
//!   cross-process recovery.
//! - [`MemoryResumeStore`]: in-memory implementation, for tests / single-process
//!   demos.
//!
//! # Delivery semantics: at-least-once, not exactly-once
//!
//! [`FileResumeStore::claim_pending`] guarantees that at most one process
//! *claims* a checkpoint at a time: `pending.json` is renamed to a
//! uniquely-named `claimed.<uuid>.json`, and only one renamer can win. If the
//! owner dies before finalizing the decision, a later process may **reclaim**
//! the stale claim after `claim_ttl` (default 5 minutes) elapses.
//!
//! The journal (`journal/<hex>.started` / `journal/<hex>.done`) lets a resumer
//! skip a tool whose observation was already recorded. However, the `done`
//! marker is written **after** the tool executes. If a process executes a
//! side-effecting tool and then crashes before writing `done`, a reclaiming
//! process will execute that tool a second time. Cross-process resume is
//! therefore **at-least-once**, not exactly-once, for side-effecting tools:
//! callers should make such tools idempotent or pass an idempotency key derived
//! from [`PendingApproval::tool_id`].
//!
//! # Fail-closed claims
//!
//! A resumed run can execute further tools and then fail before it can persist
//! its post-approval progress into the claim. Simply retaining the claim would
//! only delay a replay until `claim_ttl` expires. [`FileResumeStore`] therefore
//! writes a durable `claimed.<id>.json.blocked` sidecar marker
//! ([`ResumeStore::block_claim`]): a blocked claim is never reclaimed by TTL,
//! but [`ResumeStore::load_pending`] still returns it for operator inspection.
//! The block is lifted by the clear path ([`ResumeStore::clear_pending`] /
//! [`ResumeStore::finish_pending_owned`]), which also removes the marker.
//!
//! Framework integration point (see `executor/agent_loop.rs::execute_tool_inner`):
//! before each tool call enters the approval gate to wait for approval, the
//! [`PendingApproval`] is written to the store; it is cleared once the approval
//! decision is finalized. On a crash the checkpoint stays on disk; a new process
//! inspects it via [`AgentExecutor::pending_approval`](crate::AgentExecutor::pending_approval)
//! and resumes via
//! [`AgentExecutor::resume`](crate::AgentExecutor::resume).
//!
//! Recovery (process B):
//!
//! ```rust,ignore
//! // Process B: rebuild the same executor as process A (same agent / tools / store dir).
//! let store = Arc::new(FileResumeStore::new("/var/checkpoints/app")?);
//! let executor = AgentExecutor::new(agent, tools)
//!     .with_resume_store(store)
//!     .with_approval(handler);
//!
//! if let Some(pending) = executor.pending_approval().await? {
//!     // Show the operator pending.tool_name / pending.arguments and collect the decision.
//!     let answer = executor.resume(decision).await?;
//! }
//! ```

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use tokio::io::AsyncWriteExt;

use crate::types::AgentStep;

/// Default age after which an abandoned claim may be reclaimed by another process.
const DEFAULT_CLAIM_TTL: Duration = Duration::from_secs(5 * 60);
/// Default age after which journal entries (started / done markers) are garbage-collected.
const DEFAULT_JOURNAL_TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// Pending-checkpoint file name.
const PENDING_FILE: &str = "pending.json";
/// Journal subdirectory name.
const JOURNAL_DIR: &str = "journal";
/// Prefix of the unique per-claim file names (`claimed.<uuid>.json`).
const CLAIMED_PREFIX: &str = "claimed.";
/// Suffix of claim file names.
const CLAIMED_SUFFIX: &str = ".json";
/// Suffix appended to a claim file name to mark it fail-closed. A marker file
/// `claimed.<id>.json.blocked` makes the claim permanently non-reclaimable:
/// `claim_with_path` refuses to take it over, while `load_pending` still
/// surfaces it so an operator can inspect and clear it.
const BLOCKED_SUFFIX: &str = ".blocked";

/// Refreshes a claim file's mtime to "now".
///
/// `rename` preserves the source file's mtime. Without this touch:
/// - a claim created from an old `pending.json` can look stale immediately;
/// - a reclaimed stale claim keeps its old mtime and can be stolen again by
///   the next process.
///
/// Both outcomes defeat the single-owner TTL, so refresh after every successful
/// claim rename.
/// Encodes bytes as lowercase hex without allocating one `String` per byte.
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn refresh_claim_mtime(path: &Path) -> std::io::Result<()> {
    let file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.set_modified(SystemTime::now())
}

/// Cross-process resume error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ResumeError {
    /// Filesystem I/O error (create dir / read / write / delete).
    #[error("resume store I/O error: {0}")]
    Io(String),
    /// Checkpoint serialization / deserialization error.
    #[error("resume store serialization error: {0}")]
    Serialize(String),
}

/// The tool call awaiting approval + the context snapshot needed to resume the agent loop.
///
/// The framework persists it inside `execute_tool`, **before** calling the
/// approval handler (at that point the sync hooks have finished and `tool_name` /
/// `arguments` are the final values the approval actually sees); it is cleared
/// once the approval decision is finalized. On a process crash the checkpoint
/// stays on disk; a new process loads it and re-enters the approval flow (or
/// resumes directly with the given decision) instead of replaying the completed
/// intermediate steps from scratch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApproval {
    /// Tool name awaiting approval (final value after sync hooks).
    pub tool_name: String,
    /// Tool arguments awaiting approval (JSON; final value after sync hooks).
    pub arguments: serde_json::Value,
    /// Tool call id (function-calling style; empty string if none).
    pub tool_id: String,
    /// Input variables to resume the agent loop (prompt variables, including `input`).
    pub inputs: HashMap<String, String>,
    /// Completed intermediate steps (all prior tool actions + observations). Recovery continues from here without replaying.
    pub steps: Vec<AgentStep>,
    /// Iteration number at suspension. Recovery continues from this iteration so the iteration budget stays unbroken.
    pub iteration: usize,
    /// Budget: tool calls consumed so far (including the pending tool).
    pub tool_calls_consumed: usize,
    /// Budget: LLM tokens consumed (None if the agent does not report).
    pub tokens_consumed: Option<usize>,
    /// Logical run id reused across checkpoint/approval recovery.
    ///
    /// Separate from `trace_id`: two independent runs may share one trace, but
    /// must never share reliable-operation ids. Old checkpoints without this
    /// field fall back to `trace_id` (legacy behavior).
    #[serde(default)]
    pub run_id: Option<String>,
    /// Original run trace_id (reused after recovery to keep tracing continuous).
    pub trace_id: Option<String>,
    /// When true, the recorded tool has already executed (and is journaled);
    /// a retry must continue directly from [`steps`](Self::steps) and
    /// [`iteration`](Self::iteration) instead of executing it again.
    ///
    /// Set when a resumed run fails after completing further tools: the latest
    /// run-checkpoint progress is folded back into this approval before it is
    /// released, so a retry does not replay side effects.
    #[serde(default)]
    pub skip_tool: bool,
    /// Tool-call IDs whose observations had already been applied before the
    /// approval was persisted, including operations whose steps were removed by
    /// context compaction. Recovery unions this with the retained steps so a
    /// second interruption cannot re-apply the compacted operations.
    #[serde(default)]
    pub applied_tool_calls: Vec<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct JournalObservation {
    pub observation: String,
    pub executed: bool,
}

pub(crate) fn scoped_journal_key(trace_id: Option<&str>, tool_id: &str) -> Option<String> {
    let trace_id = trace_id.filter(|id| !id.is_empty())?;
    if tool_id.is_empty() {
        return None;
    }
    Some(lc_shared::decision::content_hash(
        &serde_json::json!([trace_id, tool_id]).to_string(),
    ))
}

/// Checkpoint storage interface.
///
/// The framework calls [`save_pending`](Self::save_pending) /
/// [`clear_pending`](Self::clear_pending) around the approval handler; a new
/// process reads the checkpoint via [`load_pending`](Self::load_pending).
/// Implementations must be `Send + Sync` (shared across tasks / processes).
#[async_trait]
pub trait ResumeStore: Send + Sync {
    /// Persists a pending-approval checkpoint.
    async fn save_pending(&self, pending: &PendingApproval) -> Result<(), ResumeError>;
    /// Reads the current checkpoint; returns `None` if absent.
    async fn load_pending(&self) -> Result<Option<PendingApproval>, ResumeError>;
    /// Clears the checkpoint (decision finalized / checkpoint claimed). Treats absence as success.
    async fn clear_pending(&self) -> Result<(), ResumeError>;

    /// Atomically claims the checkpoint for this resumer.
    ///
    /// The default implementation is load-then-clear (NOT atomic); persistent
    /// stores should override it with a rename/CAS so two processes cannot both
    /// claim the same approval. [`FileResumeStore`] renames `pending.json` to a
    /// uniquely-named `claimed.<uuid>.json` (exactly one process wins) and
    /// keeps the claimed file until the decision is finalized, so a crash after
    /// the claim does not lose the approval. A claim older than the store's
    /// `claim_ttl` may be reclaimed by another process; `Ok(None)` therefore
    /// means either "no checkpoint" or "another process owns a fresh claim".
    async fn claim_pending(&self) -> Result<Option<PendingApproval>, ResumeError> {
        let pending = self.load_pending().await?;
        if pending.is_some() {
            self.clear_pending().await?;
        }
        Ok(pending)
    }

    /// Saves an approval and returns an opaque token for its eventual cleanup.
    async fn save_pending_owned(
        &self,
        pending: &PendingApproval,
    ) -> Result<Option<String>, ResumeError> {
        self.save_pending(pending).await?;
        Ok(None)
    }

    /// Claims an approval and returns an opaque token identifying the claim.
    ///
    /// The default is load-then-clear. A custom store that overrides this
    /// method must also override [`release_claim_owned`](Self::release_claim_owned):
    /// the default release is a no-op, so a load-then-clear claim cannot be
    /// restored after a pre-execution failure.
    async fn claim_pending_owned(
        &self,
    ) -> Result<Option<(PendingApproval, Option<String>)>, ResumeError> {
        Ok(self.claim_pending().await?.map(|pending| (pending, None)))
    }

    /// Completes the approval identified by the token returned by this store.
    /// The default preserves legacy global-clear behavior; stores supporting
    /// concurrent approvals must override all three ownership methods.
    async fn finish_pending_owned(&self, _token: Option<&str>) -> Result<(), ResumeError> {
        self.clear_pending().await
    }

    /// Releases an in-process claim after an execution failure. Persistent stores
    /// may retain the claim for later recovery according to their lease policy.
    async fn release_claim(&self) -> Result<(), ResumeError> {
        Ok(())
    }

    /// Releases a specific claim after the resumed run failed, so the same
    /// approval can be retried without waiting for `claim_ttl`.
    ///
    /// The default falls back to [`release_claim`](Self::release_claim).
    async fn release_claim_owned(&self, _token: Option<&str>) -> Result<(), ResumeError> {
        self.release_claim().await
    }

    /// Replaces the content of a claimed approval, preserving its token.
    ///
    /// Used to fold the latest run-checkpoint progress into the approval before
    /// releasing it for a retry, so the retry does not replay tools that already
    /// ran. The default does nothing; callers must treat a no-op as "progress
    /// not recorded".
    async fn update_claim(
        &self,
        _token: Option<&str>,
        _pending: &PendingApproval,
    ) -> Result<(), ResumeError> {
        Ok(())
    }

    /// Marks a claimed approval as fail-closed (poisoned): a later resume must
    /// not silently reclaim and replay it, even after the claim TTL expires.
    ///
    /// A failed resumed run that cannot persist its post-approval progress calls
    /// this before leaving the claim in place. Persistent stores must make the
    /// block durable so TTL reclaim cannot undo it; the block is removed only by
    /// the store's clear path (`clear_pending` / `finish_pending_owned`).
    /// [`load_pending`](Self::load_pending) should still surface a blocked
    /// approval for operator inspection. The default is a no-op (in-memory
    /// stores have no TTL reclaim, so a retained claim already stays put).
    async fn block_claim(&self, _token: Option<&str>, _reason: &str) -> Result<(), ResumeError> {
        Ok(())
    }

    /// Renews the lease on a claimed approval while the resumed run executes.
    ///
    /// Returns `Ok(false)` when the claim no longer exists (another process
    /// reclaimed it), which the heartbeat turns into cancellation of the
    /// resumed run. Without renewal, a run longer than the store's claim TTL
    /// can be reclaimed and executed twice. The default returns `Ok(true)`
    /// (in-memory stores have no cross-process lease).
    async fn renew_claim(&self, _token: Option<&str>) -> Result<bool, ResumeError> {
        Ok(true)
    }

    /// How often the resumer should renew its claim, if at all.
    fn claim_renew_interval(&self) -> Option<Duration> {
        None
    }

    /// Records that the claimed tool call is about to execute.
    ///
    /// Used together with [`mark_completed`](Self::mark_completed) to make
    /// resume skip a tool whose side effect already ran. The default is a
    /// no-op (stores that cannot journal keep at-least-once semantics).
    async fn mark_started(&self, _tool_id: &str) -> Result<(), ResumeError> {
        Ok(())
    }

    /// Records the observation of a completed tool call, keyed by `tool_id`.
    async fn mark_completed(&self, _tool_id: &str, _observation: &str) -> Result<(), ResumeError> {
        Ok(())
    }

    /// Returns the recorded observation for `tool_id`, if the tool already ran.
    async fn completed_observation(&self, _tool_id: &str) -> Result<Option<String>, ResumeError> {
        Ok(None)
    }
}

/// Disk checkpoint storage: JSON persistence + atomic write, safe for
/// concurrent cross-process resume.
///
/// Publishes each complete checkpoint from a unique temporary file without
/// replacing an existing pending approval.
///
/// Claims are exclusive: a claim renames `pending.json` to a unique
/// `claimed.<uuid>.json`; rename gives exactly one winner. If the claiming
/// process dies before finalizing, the claim becomes reclaimable once its
/// mtime is older than [`claim_ttl`](FileResumeStore::with_claim_ttl), and a
/// later process can take it over by renaming it to a new unique name.
/// Journal markers are garbage-collected after
/// [`journal_ttl`](FileResumeStore::with_journal_ttl).
///
/// Multiple processes/executors may share the same directory; each claim has a
/// unique name, and the journal is keyed by tool id. Delivery is
/// **at-least-once** for side-effecting tools (see the module docs).
pub struct FileResumeStore {
    dir: PathBuf,
    claim_ttl: Duration,
    journal_ttl: Duration,
}

impl FileResumeStore {
    /// Creates a checkpoint store; auto-creates the directory (and parents) if missing.
    ///
    /// Defaults: `claim_ttl` = 5 minutes, `journal_ttl` = 7 days.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ResumeError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| ResumeError::Io(format!("create dir {}: {}", dir.display(), e)))?;
        Ok(Self {
            dir,
            claim_ttl: DEFAULT_CLAIM_TTL,
            journal_ttl: DEFAULT_JOURNAL_TTL,
        })
    }

    /// Overrides how long a claim may sit untouched before another process is
    /// allowed to reclaim it.
    ///
    /// Must exceed the longest plausible tool execution (including approval
    /// wait): reclaiming a claim whose process is still running can lead to a
    /// second execution of the same tool.
    pub fn with_claim_ttl(mut self, claim_ttl: Duration) -> Self {
        self.claim_ttl = claim_ttl;
        self
    }

    /// Overrides how long journal (`started` / `done`) entries are retained
    /// before garbage collection. Default 7 days.
    pub fn with_journal_ttl(mut self, journal_ttl: Duration) -> Self {
        self.journal_ttl = journal_ttl;
        self
    }

    fn pending_path(&self) -> PathBuf {
        self.dir.join(PENDING_FILE)
    }

    fn pending_tmp_path(&self) -> PathBuf {
        self.dir.join("pending.json.tmp")
    }

    fn journal_dir(&self) -> PathBuf {
        self.dir.join(JOURNAL_DIR)
    }

    /// A fresh, unique claim destination. Unique names avoid rename-over-existing
    /// failures (notably on Windows) and make every claim single-winner.
    fn new_claimed_path(&self) -> PathBuf {
        self.dir.join(format!(
            "{CLAIMED_PREFIX}{}{CLAIMED_SUFFIX}",
            uuid::Uuid::new_v4().simple()
        ))
    }

    fn is_claimed_name(name: &str) -> bool {
        name.starts_with(CLAIMED_PREFIX) && name.ends_with(CLAIMED_SUFFIX)
    }

    /// Sidecar marker path for a claim (`claimed.<id>.json.blocked`).
    fn blocked_marker_path(claim: &Path) -> PathBuf {
        let mut name = claim
            .file_name()
            .map(|name| name.to_os_string())
            .unwrap_or_default();
        name.push(BLOCKED_SUFFIX);
        claim.with_file_name(name)
    }

    /// Whether `claim` has been marked fail-closed. The existence of the marker
    /// is authoritative; its content is operator-facing context only.
    fn is_claim_blocked(claim: &Path) -> bool {
        Self::blocked_marker_path(claim).exists()
    }

    /// Lists `*.blocked` marker files (including orphans whose claim was
    /// removed) so the clear path can remove them.
    async fn list_blocked_markers(&self) -> Result<Vec<PathBuf>, ResumeError> {
        let mut reader = match tokio::fs::read_dir(&self.dir).await {
            Ok(reader) => reader,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(ResumeError::Io(format!(
                    "read dir {}: {}",
                    self.dir.display(),
                    e
                )));
            }
        };
        let mut markers = Vec::new();
        while let Some(entry) = reader
            .next_entry()
            .await
            .map_err(|e| ResumeError::Io(format!("read dir {}: {}", self.dir.display(), e)))?
        {
            let name = entry.file_name().to_string_lossy().into_owned();
            if Self::is_claimed_name(&name) || !name.ends_with(BLOCKED_SUFFIX) {
                continue;
            }
            if name.starts_with(CLAIMED_PREFIX) {
                markers.push(entry.path());
            }
        }
        Ok(markers)
    }

    fn journal_path(&self, tool_id: &str, suffix: &str) -> PathBuf {
        let key = if tool_id.is_empty() {
            "anonymous".to_string()
        } else {
            hex_encode(tool_id.as_bytes())
        };
        self.journal_dir().join(format!("{key}.{suffix}"))
    }

    /// Lists `claimed.*.json` files with their modification times.
    async fn list_claimed_files(&self) -> Result<Vec<(PathBuf, SystemTime)>, ResumeError> {
        let mut reader = match tokio::fs::read_dir(&self.dir).await {
            Ok(reader) => reader,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(ResumeError::Io(format!(
                    "read dir {}: {}",
                    self.dir.display(),
                    e
                )));
            }
        };
        let mut claims = Vec::new();
        while let Some(entry) = reader
            .next_entry()
            .await
            .map_err(|e| ResumeError::Io(format!("read dir {}: {}", self.dir.display(), e)))?
        {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !Self::is_claimed_name(&name) {
                continue;
            }
            let metadata = match entry.metadata().await {
                Ok(metadata) => metadata,
                // The claim was finalized/removed between read_dir and metadata.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(ResumeError::Io(format!(
                        "stat {}: {}",
                        entry.path().display(),
                        e
                    )));
                }
            };
            let modified = metadata
                .modified()
                .map_err(|e| ResumeError::Io(format!("mtime {}: {}", entry.path().display(), e)))?;
            claims.push((entry.path(), modified));
        }
        Ok(claims)
    }

    /// Returns the newest claim (by mtime, ties broken by path) if any.
    /// Garbage-collects journal entries older than `journal_ttl`.
    async fn gc_journal(&self) -> Result<(), ResumeError> {
        let dir = self.journal_dir();
        let mut reader = match tokio::fs::read_dir(&dir).await {
            Ok(reader) => reader,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => {
                return Err(ResumeError::Io(format!(
                    "read dir {}: {}",
                    dir.display(),
                    e
                )));
            }
        };
        let now = SystemTime::now();
        while let Some(entry) = reader
            .next_entry()
            .await
            .map_err(|e| ResumeError::Io(format!("read dir {}: {}", dir.display(), e)))?
        {
            let metadata = match entry.metadata().await {
                Ok(metadata) => metadata,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(ResumeError::Io(format!(
                        "stat {}: {}",
                        entry.path().display(),
                        e
                    )));
                }
            };
            if !metadata.is_file() {
                continue;
            }
            let modified = match metadata.modified() {
                Ok(modified) => modified,
                Err(e) => {
                    return Err(ResumeError::Io(format!(
                        "mtime {}: {}",
                        entry.path().display(),
                        e
                    )));
                }
            };
            let expired = now
                .duration_since(modified)
                .map(|age| age > self.journal_ttl)
                // A future mtime (clock skew) is treated as fresh: never evict.
                .unwrap_or(false);
            if !expired {
                continue;
            }
            match tokio::fs::remove_file(entry.path()).await {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    // GC is best-effort maintenance; never fail the primary operation.
                    log::warn!(
                        "resume journal GC could not remove {:?}: {}",
                        entry.path(),
                        e
                    );
                }
            }
        }
        Ok(())
    }

    /// Best-effort GC used on the write paths (`save_pending` / `claim_pending`).
    async fn gc_journal_best_effort(&self) {
        if let Err(e) = self.gc_journal().await {
            log::warn!("resume journal GC failed: {e}");
        }
    }

    async fn ensure_journal_dir(&self) -> Result<(), ResumeError> {
        let dir = self.journal_dir();
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|e| ResumeError::Io(format!("create {}: {}", dir.display(), e)))
    }

    async fn read_pending_file(&self, path: &Path) -> Result<Option<PendingApproval>, ResumeError> {
        let bytes = match tokio::fs::read(path).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(ResumeError::Io(format!("read {}: {}", path.display(), e)));
            }
        };
        let pending = serde_json::from_slice(&bytes)
            .map_err(|e| ResumeError::Serialize(format!("parse {}: {}", path.display(), e)))?;
        Ok(Some(pending))
    }
}

impl FileResumeStore {
    async fn ownership_lock(&self) -> Result<std::fs::File, ResumeError> {
        use fs4::{FileExt, TryLockError};
        let path = self.dir.join(".ownership.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| ResumeError::Io(format!("open {}: {e}", path.display())))?;
        loop {
            match FileExt::try_lock(&file) {
                Ok(()) => return Ok(file),
                Err(TryLockError::WouldBlock) => tokio::time::sleep(Duration::from_millis(5)).await,
                Err(TryLockError::Error(e)) => {
                    return Err(ResumeError::Io(format!("lock {}: {e}", path.display())))
                }
            }
        }
    }
}

#[async_trait]
impl ResumeStore for FileResumeStore {
    async fn save_pending(&self, pending: &PendingApproval) -> Result<(), ResumeError> {
        let _guard = self.ownership_lock().await?;
        self.gc_journal_best_effort().await;
        let bytes = serde_json::to_vec_pretty(pending)
            .map_err(|e| ResumeError::Serialize(e.to_string()))?;
        let tmp = self
            .dir
            .join(format!("pending.{}.tmp", uuid::Uuid::new_v4().simple()));
        tokio::fs::write(&tmp, &bytes)
            .await
            .map_err(|e| ResumeError::Io(format!("write {}: {}", tmp.display(), e)))?;
        // A hard link publishes a complete file only if the pending slot is empty.
        // Never replace an unrelated approval already occupying that slot.
        let published = tokio::fs::hard_link(&tmp, self.pending_path()).await;
        let _ = tokio::fs::remove_file(&tmp).await;
        published.map_err(|e| ResumeError::Io(format!("publish pending approval: {e}")))?;
        Ok(())
    }

    async fn load_pending(&self) -> Result<Option<PendingApproval>, ResumeError> {
        if let Some(pending) = self.read_pending_file(&self.pending_path()).await? {
            return Ok(Some(pending));
        }
        let claims = self.list_claimed_files().await?;
        if claims.is_empty() {
            return Ok(None);
        }
        // No pending checkpoint. Pick the SAME candidate `claim_with_path`
        // would reclaim: the oldest stale claim. An operator who inspects
        // `pending_approval()` and then calls `resume()` must review the
        // approval that will actually execute. Blocked (fail-closed) claims are
        // never reclaimed, so they are considered only after every reclaimable
        // stale claim; surfacing them last still lets an operator inspect and
        // clear a poisoned approval. Only when every claim is fresh (nothing is
        // resumable) fall back to the newest claim for inspection.
        let now = SystemTime::now();
        let is_stale = |modified: SystemTime| {
            now.duration_since(modified)
                .map(|age| age > self.claim_ttl)
                // A future mtime (clock skew) is treated as fresh.
                .unwrap_or(false)
        };
        let oldest_stale = |blocked: bool| {
            claims
                .iter()
                .filter(|(path, modified)| {
                    is_stale(*modified) && Self::is_claim_blocked(path) == blocked
                })
                .min_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        };
        let selected = oldest_stale(false)
            .or_else(|| oldest_stale(true))
            .or_else(|| {
                claims
                    .iter()
                    .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            });
        match selected {
            Some((path, _)) => self.read_pending_file(path).await,
            None => Ok(None),
        }
    }

    async fn clear_pending(&self) -> Result<(), ResumeError> {
        let _guard = self.ownership_lock().await?;
        // Remove the pending checkpoint, any half-written temp, every claim
        // regardless of which process created it, and the fail-closed markers
        // that keep blocked claims from being reclaimed.
        let mut paths = vec![self.pending_path(), self.pending_tmp_path()];
        paths.extend(
            self.list_claimed_files()
                .await?
                .into_iter()
                .map(|(path, _)| path),
        );
        paths.extend(self.list_blocked_markers().await?);
        for path in paths {
            match tokio::fs::remove_file(&path).await {
                Ok(()) => {}
                // Checkpoint already absent: idempotent clear, treated as success.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(ResumeError::Io(format!("remove {}: {}", path.display(), e)));
                }
            }
        }
        Ok(())
    }

    async fn claim_pending(&self) -> Result<Option<PendingApproval>, ResumeError> {
        let _guard = self.ownership_lock().await?;
        Ok(self.claim_with_path().await?.map(|(pending, _)| pending))
    }

    async fn save_pending_owned(
        &self,
        pending: &PendingApproval,
    ) -> Result<Option<String>, ResumeError> {
        let _guard = self.ownership_lock().await?;
        let owner = uuid::Uuid::new_v4().to_string();
        let mut value =
            serde_json::to_value(pending).map_err(|e| ResumeError::Serialize(e.to_string()))?;
        value
            .as_object_mut()
            .expect("pending approval is an object")
            .insert("_lc_owner".into(), owner.clone().into());
        let bytes =
            serde_json::to_vec(&value).map_err(|e| ResumeError::Serialize(e.to_string()))?;
        let tmp = self
            .dir
            .join(format!("pending.{}.tmp", uuid::Uuid::new_v4().simple()));
        tokio::fs::write(&tmp, bytes)
            .await
            .map_err(|e| ResumeError::Io(e.to_string()))?;
        let result = tokio::fs::hard_link(&tmp, self.pending_path()).await;
        let _ = tokio::fs::remove_file(&tmp).await;
        result.map_err(|e| ResumeError::Io(format!("publish pending approval: {e}")))?;
        Ok(Some(format!("pending:{owner}")))
    }

    async fn claim_pending_owned(
        &self,
    ) -> Result<Option<(PendingApproval, Option<String>)>, ResumeError> {
        let _guard = self.ownership_lock().await?;
        Ok(self.claim_with_path().await?.map(|(pending, path)| {
            let filename = path
                .file_name()
                .expect("claim has a filename")
                .to_string_lossy();
            (pending, Some(format!("claim:{filename}")))
        }))
    }

    fn claim_renew_interval(&self) -> Option<Duration> {
        // Renew at one third of the lease so scheduling jitter or a slow
        // filesystem cannot let a live run look stale. The old `max(ttl/3, 1s)`
        // floor exceeded the TTL whenever callers configured a short lease
        // (<= 1s), so the first renewal could arrive after another process was
        // already allowed to reclaim the claim.
        if self.claim_ttl.is_zero() {
            // No lease to renew (every claim is immediately stale by config).
            return None;
        }
        let third = self.claim_ttl / 3;
        if third.is_zero() {
            // Sub-3ns TTLs are not meaningfully supported, but a zero interval
            // would panic the timer; keep it strictly smaller than the TTL.
            return Some(std::cmp::min(Duration::from_nanos(1), self.claim_ttl));
        }
        Some(third)
    }

    async fn renew_claim(&self, token: Option<&str>) -> Result<bool, ResumeError> {
        let Some(token) = token else {
            return Ok(true);
        };
        let Some(filename) = token.strip_prefix("claim:") else {
            return Ok(true);
        };
        // Serialize with `claim_with_path`'s stale-check + reclaim: without the
        // same ownership lock, a reclaimer could read an old mtime, the owner
        // refresh it, and the reclaimer still take the claim — leaving two
        // executors for one approval.
        let _guard = self.ownership_lock().await?;
        let path = self.dir.join(filename);
        match refresh_claim_mtime(&path) {
            Ok(()) => Ok(true),
            // The claim was reclaimed or retired: the caller must stop.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(ResumeError::Io(format!(
                "renew claim {}: {error}",
                path.display()
            ))),
        }
    }

    async fn update_claim(
        &self,
        token: Option<&str>,
        pending: &PendingApproval,
    ) -> Result<(), ResumeError> {
        let Some(token) = token else {
            return Ok(());
        };
        let Some(filename) = token.strip_prefix("claim:") else {
            return Ok(());
        };
        let _guard = self.ownership_lock().await?;
        let path = self.dir.join(filename);
        let bytes = serde_json::to_vec(pending)
            .map_err(|error| ResumeError::Serialize(format!("serialize claim: {error}")))?;
        let tmp = self
            .dir
            .join(format!("{filename}.{}.tmp", uuid::Uuid::new_v4().simple()));
        tokio::fs::write(&tmp, bytes)
            .await
            .map_err(|error| ResumeError::Io(format!("write {}: {error}", tmp.display())))?;
        if let Err(error) = tokio::fs::rename(&tmp, &path).await {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(ResumeError::Io(format!(
                "update claim {}: {error}",
                path.display()
            )));
        }
        Ok(())
    }

    async fn block_claim(&self, token: Option<&str>, reason: &str) -> Result<(), ResumeError> {
        let Some(filename) = token.and_then(|token| token.strip_prefix("claim:")) else {
            return Ok(());
        };
        if !Self::is_claimed_name(filename) || filename.contains(['/', '\\']) {
            return Ok(());
        }
        let _guard = self.ownership_lock().await?;
        let claim = self.dir.join(filename);
        if !claim.exists() {
            // The claim was already finalized/cleared: nothing to block.
            return Ok(());
        }
        let marker = Self::blocked_marker_path(&claim);
        if marker.exists() {
            return Ok(());
        }
        let tmp = self.dir.join(format!(
            "{filename}.blocked.{}.tmp",
            uuid::Uuid::new_v4().simple()
        ));
        tokio::fs::write(&tmp, reason.as_bytes())
            .await
            .map_err(|error| ResumeError::Io(format!("write {}: {error}", tmp.display())))?;
        match tokio::fs::rename(&tmp, &marker).await {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                // A concurrent blocker already published the marker.
                if marker.exists() {
                    Ok(())
                } else {
                    Err(ResumeError::Io(format!(
                        "publish blocked marker {}: {error}",
                        marker.display()
                    )))
                }
            }
        }
    }

    async fn release_claim_owned(&self, token: Option<&str>) -> Result<(), ResumeError> {
        let Some(token) = token else {
            return Ok(());
        };
        let Some(filename) = token.strip_prefix("claim:") else {
            return Ok(());
        };
        let _guard = self.ownership_lock().await?;
        let claim = self.dir.join(filename);
        let pending = self.pending_path();
        if pending.exists() {
            // Another approval already owns the pending slot. Keep this claim;
            // it becomes reclaimable when its lease expires rather than being
            // silently discarded.
            log::warn!(
                target: "lc_agents::resume",
                "cannot restore failed approval {}: pending.json is occupied",
                claim.display()
            );
            return Ok(());
        }
        match tokio::fs::rename(&claim, &pending).await {
            Ok(()) => Ok(()),
            // Already finished/cleared concurrently.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(ResumeError::Io(format!(
                "release claim {}: {error}",
                claim.display()
            ))),
        }
    }

    async fn finish_pending_owned(&self, token: Option<&str>) -> Result<(), ResumeError> {
        let _guard = self.ownership_lock().await?;
        let token =
            token.ok_or_else(|| ResumeError::Io("missing approval ownership token".into()))?;
        let path = if let Some(owner) = token.strip_prefix("pending:") {
            let path = self.pending_path();
            let bytes = match tokio::fs::read(&path).await {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(ResumeError::Io(e.to_string())),
            };
            let value: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|e| ResumeError::Serialize(e.to_string()))?;
            if value.get("_lc_owner").and_then(|v| v.as_str()) != Some(owner) {
                return Ok(());
            }
            path
        } else if let Some(name) = token.strip_prefix("claim:") {
            if !Self::is_claimed_name(name) || name.contains(['/', '\\']) {
                return Err(ResumeError::Io("invalid claim token".into()));
            }
            self.dir.join(name)
        } else {
            return Err(ResumeError::Io("invalid approval ownership token".into()));
        };
        // A blocked claim's sidecar marker must be cleared with the claim, or a
        // future orphan-marker sweep/clear would miss it.
        let blocked_marker = Self::blocked_marker_path(&path);
        match tokio::fs::remove_file(&path).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(ResumeError::Io(format!("remove {}: {e}", path.display()))),
        }
        if blocked_marker != path {
            match tokio::fs::remove_file(&blocked_marker).await {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(ResumeError::Io(format!(
                        "remove {}: {e}",
                        blocked_marker.display()
                    )));
                }
            }
        }
        Ok(())
    }

    async fn mark_started(&self, tool_id: &str) -> Result<(), ResumeError> {
        self.ensure_journal_dir().await?;
        let path = self.journal_path(tool_id, "started");
        // Marker content is empty and idempotent, so concurrent writers are safe.
        tokio::fs::write(&path, b"")
            .await
            .map_err(|e| ResumeError::Io(format!("write {}: {}", path.display(), e)))
    }

    async fn mark_completed(&self, tool_id: &str, observation: &str) -> Result<(), ResumeError> {
        self.ensure_journal_dir().await?;
        let path = self.journal_path(tool_id, "done");
        // Unique temp name: concurrent writers for the same tool id never share
        // a partial file. Sync before rename so the published marker is durable.
        let tmp = self.journal_path(
            tool_id,
            &format!("done.{}.tmp", uuid::Uuid::new_v4().simple()),
        );
        let write_result = async {
            let mut file = tokio::fs::File::create(&tmp)
                .await
                .map_err(|e| ResumeError::Io(format!("create {}: {}", tmp.display(), e)))?;
            file.write_all(observation.as_bytes())
                .await
                .map_err(|e| ResumeError::Io(format!("write {}: {}", tmp.display(), e)))?;
            file.sync_data()
                .await
                .map_err(|e| ResumeError::Io(format!("sync {}: {}", tmp.display(), e)))?;
            Ok::<(), ResumeError>(())
        }
        .await;
        if let Err(e) = write_result {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(e);
        }
        match tokio::fs::rename(&tmp, &path).await {
            Ok(()) => Ok(()),
            Err(rename_err) => {
                // A concurrent writer may already have published the same
                // `done` marker (or Windows may refuse to replace an open file).
                // If the destination exists, completion is recorded.
                let published = tokio::fs::metadata(&path).await.is_ok();
                let _ = tokio::fs::remove_file(&tmp).await;
                if published {
                    Ok(())
                } else {
                    Err(ResumeError::Io(format!(
                        "rename {}: {}",
                        path.display(),
                        rename_err
                    )))
                }
            }
        }
    }

    async fn completed_observation(&self, tool_id: &str) -> Result<Option<String>, ResumeError> {
        let path = self.journal_path(tool_id, "done");
        match tokio::fs::read_to_string(&path).await {
            Ok(observation) => Ok(Some(observation)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(ResumeError::Io(format!("read {}: {}", path.display(), e))),
        }
    }
}

impl FileResumeStore {
    async fn claim_with_path(&self) -> Result<Option<(PendingApproval, PathBuf)>, ResumeError> {
        self.gc_journal_best_effort().await;

        // Fast path: atomically move `pending.json` to a unique claim name.
        // Rename has exactly one winner, and a unique destination avoids
        // rename-over-existing failures on Windows when two processes race.
        let claimed_path = self.new_claimed_path();
        match tokio::fs::rename(self.pending_path(), &claimed_path).await {
            Ok(()) => {
                match refresh_claim_mtime(&claimed_path) {
                    Ok(()) => {}
                    // The claim was stale before we refreshed its mtime and
                    // another process reclaimed it first: we lost the race.
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(None);
                    }
                    Err(error) => {
                        return Err(ResumeError::Io(format!(
                            "touch claim {}: {error}",
                            claimed_path.display()
                        )));
                    }
                }
                return Ok(self
                    .read_pending_file(&claimed_path)
                    .await?
                    .map(|p| (p, claimed_path)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(ResumeError::Io(format!(
                    "claim {}: {}",
                    self.pending_path().display(),
                    e
                )));
            }
        }

        // No pending checkpoint. A claim is either fresh (owned by a live
        // process) or stale (its process died before finalizing). If any fresh
        // claim exists, another process owns the checkpoint -> Ok(None). Only
        // when every claim is stale do we reclaim, and we deterministically pick
        // a single source so that even with several stale files at most one
        // reclaimer can win the rename.
        let claims = self.list_claimed_files().await?;
        if claims.is_empty() {
            return Ok(None);
        }
        // A fresh claim belongs to a live process: skip it. Expired claims are reaped
        // regardless of how many fresh ones exist — one active approval must not block
        // recovery of another crashed run in the same shared directory.
        let now = SystemTime::now();
        let is_stale = |modified: SystemTime| {
            now.duration_since(modified)
                .map(|age| age > self.claim_ttl)
                // A future mtime (clock skew) is treated as fresh.
                .unwrap_or(false)
        };
        let mut stale: Vec<&(PathBuf, SystemTime)> = claims
            .iter()
            // A blocked claim is fail-closed on purpose: TTL expiry must not
            // make it reclaimable, or a later resume could replay the tool.
            .filter(|(path, modified)| is_stale(*modified) && !Self::is_claim_blocked(path))
            .collect();
        if stale.is_empty() {
            return Ok(None);
        }

        stale.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let source = stale[0].0.clone();
        let reclaimed_path = self.new_claimed_path();
        match tokio::fs::rename(&source, &reclaimed_path).await {
            Ok(()) => {
                match refresh_claim_mtime(&reclaimed_path) {
                    Ok(()) => Ok(self
                        .read_pending_file(&reclaimed_path)
                        .await?
                        .map(|p| (p, reclaimed_path))),
                    // Another reclaimer moved the file between our rename and
                    // touch; at most one process must win.
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(error) => Err(ResumeError::Io(format!(
                        "touch claim {}: {error}",
                        reclaimed_path.display()
                    ))),
                }
            }
            // Another process reclaimed the same source first.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(ResumeError::Io(format!(
                "reclaim {}: {}",
                source.display(),
                e
            ))),
        }
    }
}

/// In-memory checkpoint store (for tests / single-process demos; not persistent across process death).
#[derive(Default)]
pub struct MemoryResumeStore {
    pending: tokio::sync::Mutex<Option<PendingApproval>>,
    completed: tokio::sync::Mutex<HashMap<String, String>>,
    claimed: std::sync::atomic::AtomicBool,
}

impl MemoryResumeStore {
    /// Creates an empty in-memory checkpoint store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl ResumeStore for MemoryResumeStore {
    async fn save_pending(&self, pending: &PendingApproval) -> Result<(), ResumeError> {
        let mut current = self.pending.lock().await;
        if current.is_some() {
            return Err(ResumeError::Io("pending approval slot is occupied".into()));
        }
        *current = Some(pending.clone());
        Ok(())
    }

    async fn load_pending(&self) -> Result<Option<PendingApproval>, ResumeError> {
        Ok(self.pending.lock().await.clone())
    }

    async fn clear_pending(&self) -> Result<(), ResumeError> {
        *self.pending.lock().await = None;
        self.claimed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    async fn claim_pending(&self) -> Result<Option<PendingApproval>, ResumeError> {
        let pending = self.pending.lock().await;
        if pending.is_none() || self.claimed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Ok(None);
        }
        Ok(pending.clone())
    }

    async fn update_claim(
        &self,
        _token: Option<&str>,
        pending: &PendingApproval,
    ) -> Result<(), ResumeError> {
        // The in-process claim has no filename token; the pending slot is the
        // only durable-enough record and `release_claim` unclaims it.
        *self.pending.lock().await = Some(pending.clone());
        Ok(())
    }

    async fn release_claim(&self) -> Result<(), ResumeError> {
        self.claimed
            .store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    async fn mark_completed(&self, tool_id: &str, observation: &str) -> Result<(), ResumeError> {
        self.completed
            .lock()
            .await
            .insert(tool_id.to_string(), observation.to_string());
        Ok(())
    }

    async fn completed_observation(&self, tool_id: &str) -> Result<Option<String>, ResumeError> {
        Ok(self.completed.lock().await.get(tool_id).cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentAction, ToolInput};

    fn sample_pending() -> PendingApproval {
        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "compute".to_string());
        PendingApproval {
            tool_name: "calculator".to_string(),
            arguments: serde_json::json!({"expression": "2 + 3"}),
            tool_id: "call_1".to_string(),
            inputs,
            steps: vec![AgentStep::new(
                AgentAction {
                    tool: "other".to_string(),
                    tool_input: ToolInput::String {
                        value: "x".to_string(),
                    },
                    log: String::new(),
                    tool_call_id: None,
                    server_executed: false,
                },
                "obs".to_string(),
            )],
            iteration: 3,
            tool_calls_consumed: 4,
            tokens_consumed: Some(128),
            run_id: None,
            trace_id: Some("trace-1".to_string()),
            skip_tool: false,
            applied_tool_calls: Vec::new(),
        }
    }

    #[test]
    fn journal_keys_are_scoped_by_trace_and_tool() {
        assert_ne!(
            scoped_journal_key(Some("run-a"), "call"),
            scoped_journal_key(Some("run-b"), "call")
        );
        assert!(scoped_journal_key(None, "call").is_none());
        assert!(scoped_journal_key(Some("run"), "").is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_pending_saves_do_not_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let first = FileResumeStore::new(dir.path()).unwrap();
        let second = FileResumeStore::new(dir.path()).unwrap();
        let mut a = sample_pending();
        let mut b = sample_pending();
        a.tool_name = "first".into();
        b.tool_name = "second".into();
        let (a_result, b_result) = tokio::join!(first.save_pending(&a), second.save_pending(&b));
        assert_ne!(a_result.is_ok(), b_result.is_ok());
        let saved = first.load_pending().await.unwrap().unwrap();
        assert_eq!(
            saved.tool_name,
            if a_result.is_ok() { "first" } else { "second" }
        );
    }

    #[tokio::test]
    async fn finishing_a_claim_does_not_remove_another_pending_approval() {
        let dir = tempfile::tempdir().unwrap();
        let first = FileResumeStore::new(dir.path()).unwrap();
        let second = FileResumeStore::new(dir.path()).unwrap();
        let mut a = sample_pending();
        let mut b = sample_pending();
        a.tool_name = "first".into();
        b.tool_name = "second".into();
        let saved_token = first.save_pending_owned(&a).await.unwrap();
        let (_, claim_token) = second.claim_pending_owned().await.unwrap().unwrap();
        first.save_pending_owned(&b).await.unwrap();
        first
            .finish_pending_owned(saved_token.as_deref())
            .await
            .unwrap();
        second
            .finish_pending_owned(claim_token.as_deref())
            .await
            .unwrap();
        assert_eq!(
            first.load_pending().await.unwrap().unwrap().tool_name,
            "second"
        );
    }

    #[tokio::test]
    async fn finishing_one_claim_preserves_another_claim() {
        let dir = tempfile::tempdir().unwrap();
        let first = FileResumeStore::new(dir.path()).unwrap();
        let second = FileResumeStore::new(dir.path()).unwrap();
        let mut a = sample_pending();
        let mut b = sample_pending();
        a.tool_name = "first".into();
        b.tool_name = "second".into();
        first.save_pending_owned(&a).await.unwrap();
        let (_, a_token) = first.claim_pending_owned().await.unwrap().unwrap();
        second.save_pending_owned(&b).await.unwrap();
        let (_, b_token) = second.claim_pending_owned().await.unwrap().unwrap();
        first
            .finish_pending_owned(a_token.as_deref())
            .await
            .unwrap();
        assert_eq!(
            second.load_pending().await.unwrap().unwrap().tool_name,
            "second"
        );
        second
            .finish_pending_owned(b_token.as_deref())
            .await
            .unwrap();
        assert!(first.load_pending().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn old_claim_token_cannot_remove_a_reclaimed_approval() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(Duration::from_secs(1));
        store.save_pending_owned(&sample_pending()).await.unwrap();
        let (_, old_token) = store.claim_pending_owned().await.unwrap().unwrap();
        let name = old_token
            .as_deref()
            .unwrap()
            .strip_prefix("claim:")
            .unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(dir.path().join(name))
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(10))
            .unwrap();
        let (_, new_token) = store.claim_pending_owned().await.unwrap().unwrap();
        store
            .finish_pending_owned(old_token.as_deref())
            .await
            .unwrap();
        assert!(store.load_pending().await.unwrap().is_some());
        store
            .finish_pending_owned(new_token.as_deref())
            .await
            .unwrap();
        assert!(store.load_pending().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_file_store_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();

        // Empty directory: no checkpoint.
        assert!(store.load_pending().await.unwrap().is_none());

        let pending = sample_pending();
        store.save_pending(&pending).await.unwrap();
        let loaded = store.load_pending().await.unwrap().unwrap();
        assert_eq!(loaded.tool_name, "calculator");
        assert_eq!(loaded.arguments, serde_json::json!({"expression": "2 + 3"}));
        assert_eq!(loaded.iteration, 3);
        assert_eq!(loaded.tool_calls_consumed, 4);
        assert_eq!(loaded.tokens_consumed, Some(128));
        assert_eq!(loaded.inputs.get("input").unwrap(), "compute");
        assert_eq!(loaded.steps.len(), 1);
        assert_eq!(loaded.trace_id.as_deref(), Some("trace-1"));

        store.clear_pending().await.unwrap();
        assert!(store.load_pending().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_file_store_clear_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();
        // clear with no checkpoint does not error (idempotent).
        store.clear_pending().await.unwrap();
        store.clear_pending().await.unwrap();
    }

    #[tokio::test]
    async fn test_file_store_atomic_no_tmp_left() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();
        store.save_pending(&sample_pending()).await.unwrap();

        // Atomic write: no .tmp leftover after a successful save.
        let entries: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert!(
            !entries.iter().any(|n| n == "pending.json.tmp"),
            "tmp file should be renamed away, got {entries:?}"
        );
        assert!(entries.contains(&"pending.json".to_string()));
    }

    #[tokio::test]
    async fn memory_claim_can_be_released_for_retry() {
        let store = MemoryResumeStore::new();
        store.save_pending(&sample_pending()).await.unwrap();
        assert!(store.claim_pending().await.unwrap().is_some());
        assert!(store.claim_pending().await.unwrap().is_none());
        store.release_claim().await.unwrap();
        assert!(store.claim_pending().await.unwrap().is_some());
        store.clear_pending().await.unwrap();
        assert!(store.claim_pending().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_memory_store_roundtrip() {
        let store = MemoryResumeStore::new();
        assert!(store.load_pending().await.unwrap().is_none());

        store.save_pending(&sample_pending()).await.unwrap();
        assert!(store.load_pending().await.unwrap().is_some());

        store.clear_pending().await.unwrap();
        assert!(store.load_pending().await.unwrap().is_none());
    }

    #[test]
    fn test_pending_approval_serde_roundtrip() {
        let pending = sample_pending();
        let bytes = serde_json::to_vec(&pending).unwrap();
        let back: PendingApproval = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back.tool_name, pending.tool_name);
        assert_eq!(back.arguments, pending.arguments);
        assert_eq!(back.steps.len(), pending.steps.len());
        assert_eq!(back.trace_id, pending.trace_id);
    }

    #[test]
    fn test_resume_error_display() {
        let e = ResumeError::Io("disk full".to_string());
        assert!(e.to_string().contains("disk full"));
        let e = ResumeError::Serialize("bad json".to_string());
        assert!(e.to_string().contains("bad json"));
    }

    /// Convenience assertion: `FileResumeStore::new` auto-creates the directory.
    #[tokio::test]
    async fn test_file_store_creates_dir() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a").join("b");
        let store = FileResumeStore::new(&nested).unwrap();
        assert!(nested.is_dir());
        assert!(store.load_pending().await.is_ok());
    }

    /// The renewal interval must stay strictly inside the lease window; a fixed
    /// 1s floor used to exceed short claim TTLs, letting another process reclaim
    /// a live run before its first renewal.
    #[test]
    fn renew_interval_is_strictly_shorter_than_claim_ttl() {
        for ttl in [
            Duration::from_millis(30),
            Duration::from_millis(900),
            Duration::from_secs(5),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let store = FileResumeStore::new(dir.path())
                .unwrap()
                .with_claim_ttl(ttl);
            let interval = store.claim_renew_interval().expect("heartbeat enabled");
            assert!(!interval.is_zero(), "ttl {ttl:?} produced a zero interval");
            assert!(
                interval < ttl,
                "interval {interval:?} must be shorter than ttl {ttl:?}"
            );
        }
    }

    /// Folding post-approval progress into the claim before releasing it must
    /// survive the release (claim -> pending) and skip the already-run tool.
    #[tokio::test]
    async fn released_claim_carries_updated_progress() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();
        store.save_pending(&sample_pending()).await.unwrap();
        let (mut pending, token) = store.claim_pending_owned().await.unwrap().unwrap();
        pending.skip_tool = true;
        pending.iteration = 9;
        store
            .update_claim(token.as_deref(), &pending)
            .await
            .unwrap();
        store.release_claim_owned(token.as_deref()).await.unwrap();

        let loaded = store.load_pending().await.unwrap().unwrap();
        assert!(loaded.skip_tool, "progress marker must survive the release");
        assert_eq!(loaded.iteration, 9);
    }

    /// Two independent stores over the same directory race to claim one
    /// checkpoint: rename semantics must give exactly one winner.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_file_store_concurrent_claim_exactly_one_winner() {
        let dir = tempfile::tempdir().unwrap();
        let store_a = FileResumeStore::new(dir.path()).unwrap();
        let store_b = FileResumeStore::new(dir.path()).unwrap();
        store_a.save_pending(&sample_pending()).await.unwrap();

        let claim_a = tokio::spawn(async move { store_a.claim_pending().await.unwrap().is_some() });
        let claim_b = tokio::spawn(async move { store_b.claim_pending().await.unwrap().is_some() });
        let (a, b) = (claim_a.await.unwrap(), claim_b.await.unwrap());
        assert!(
            a ^ b,
            "exactly one process must win the claim (a={a}, b={b})"
        );
    }

    /// FA-02: a claim that a failed resumed run could not advance is marked
    /// fail-closed. Even past the claim TTL it must not be reclaimed (which
    /// would replay the tool), yet `load_pending` still surfaces it for an
    /// operator, and `clear_pending` removes both the claim and its marker.
    #[tokio::test]
    async fn blocked_claim_is_never_reclaimed_but_stays_inspectable() {
        let dir = tempfile::tempdir().unwrap();
        let ttl = Duration::from_secs(1);
        let store = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        store.save_pending(&sample_pending()).await.unwrap();
        let (_, token) = store.claim_pending_owned().await.unwrap().unwrap();
        store
            .block_claim(token.as_deref(), "post-approval progress unavailable")
            .await
            .unwrap();

        // Age the claim past the TTL so, without the block, it would be stolen.
        let filename = token.as_deref().unwrap().strip_prefix("claim:").unwrap();
        let claim_path = dir.path().join(filename);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&claim_path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(10))
            .unwrap();
        assert!(
            FileResumeStore::blocked_marker_path(&claim_path).exists(),
            "block marker must be durable"
        );

        let reclaimer = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        assert!(
            reclaimer.claim_pending().await.unwrap().is_none(),
            "a blocked claim must never be reclaimed"
        );
        // The blocked approval remains readable for operator inspection.
        let inspected = reclaimer.load_pending().await.unwrap().unwrap();
        assert_eq!(inspected.tool_name, "calculator");

        // `clear_pending` is the operator path that lifts the block.
        reclaimer.clear_pending().await.unwrap();
        assert!(reclaimer.load_pending().await.unwrap().is_none());
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !names
                .iter()
                .any(|name| name.starts_with("claimed.") || name.ends_with(".blocked")),
            "clear_pending must remove the blocked claim and its marker, got {names:?}"
        );
    }

    /// A fresh claim belongs to its owner; once stale (older than `claim_ttl`)
    /// another process may reclaim it, and the reclaimed claim is fresh again.
    #[tokio::test]
    async fn test_file_store_stale_claim_is_reclaimed() {
        let dir = tempfile::tempdir().unwrap();
        // Keep the TTL comfortably above the time between claim and check;
        // 10 ms was flaky on loaded CI machines (the second claim could look
        // stale before the first process checked it).
        let ttl = Duration::from_secs(1);
        let first = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        let second = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        first.save_pending(&sample_pending()).await.unwrap();

        assert!(first.claim_pending().await.unwrap().is_some());
        // Fresh claim: the second process must not steal it.
        assert!(second.claim_pending().await.unwrap().is_none());

        // Make the first claim deterministically stale instead of sleeping:
        // filesystem mtime resolution made the old short-TTL test flaky.
        let claimed_path = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("claimed.") && name.ends_with(".json"))
            })
            .expect("first claim file");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&claimed_path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(10))
            .unwrap();

        // Stale claim: the second process may reclaim it.
        assert!(second.claim_pending().await.unwrap().is_some());
        // The reclaimed claim is fresh again, so it is not stolen twice.
        assert!(first.claim_pending().await.unwrap().is_none());
    }

    /// Child half of `a_crashed_claim_holder_does_not_strand_the_approval`:
    /// claims the approval and exits without finalizing it, like a process
    /// killed after taking the lease.
    #[tokio::test]
    async fn claim_holder_child_claims_then_exits() {
        let Ok(dir) = std::env::var("LC_CLAIM_HOLDER_CHILD_DIR") else {
            return;
        };
        let store = FileResumeStore::new(dir).unwrap();
        assert!(
            store.claim_pending().await.unwrap().is_some(),
            "the child must win the claim"
        );
    }

    #[tokio::test]
    async fn a_crashed_claim_holder_does_not_strand_the_approval() {
        let dir = tempfile::tempdir().unwrap();
        let owner = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(Duration::from_secs(1));
        owner.save_pending(&sample_pending()).await.unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "resume::tests::claim_holder_child_claims_then_exits",
                "--nocapture",
            ])
            .env("LC_CLAIM_HOLDER_CHILD_DIR", dir.path())
            .status()
            .unwrap();
        assert!(status.success(), "claim holder failed: {status}");

        // The dead owner's claim is still fresh and must not be stolen yet.
        assert!(owner.claim_pending().await.unwrap().is_none());
        let claimed_path = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("claimed.") && name.ends_with(".json"))
            })
            .expect("the child's claim file");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&claimed_path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(10))
            .unwrap();

        // After the lease expires, a new process reclaims the same approval
        // instead of it being stranded behind a dead owner.
        let recovered = owner.claim_pending().await.unwrap();
        assert!(
            recovered.is_some(),
            "a crashed claim holder must not strand the approval forever"
        );
        assert_eq!(recovered.unwrap().tool_id, "call_1");
    }

    /// A fresh claim for one approval must not block reclaiming a DIFFERENT
    /// expired claim in the same shared directory.
    #[tokio::test]
    async fn test_fresh_claim_does_not_block_other_stale_claims() {
        let dir = tempfile::tempdir().unwrap();
        let ttl = Duration::from_secs(1);
        let owner = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        owner.save_pending(&sample_pending()).await.unwrap();
        assert!(owner.claim_pending().await.unwrap().is_some());

        // Duplicate the freshly claimed payload into a second, aged claim file.
        let fresh_path = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("claimed.") && name.ends_with(".json"))
            })
            .expect("fresh claim file");
        let stale_path = dir.path().join("claimed.stale.json");
        std::fs::copy(&fresh_path, &stale_path).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&stale_path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(10))
            .unwrap();

        let reaper = FileResumeStore::new(dir.path())
            .unwrap()
            .with_claim_ttl(ttl);
        assert!(
            reaper.claim_pending().await.unwrap().is_some(),
            "a stale claim must be reclaimable even while another claim is fresh"
        );
    }

    /// `clear_pending` removes `pending.json`, its temp file, and every
    /// `claimed.*.json` regardless of which process created it.
    #[tokio::test]
    async fn test_file_store_clear_removes_all_claimed_files() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();
        store.save_pending(&sample_pending()).await.unwrap();
        assert!(store.claim_pending().await.unwrap().is_some());

        // Simulate a second abandoned claim from another process.
        std::fs::write(dir.path().join("claimed.manual.json"), b"{}").unwrap();

        store.clear_pending().await.unwrap();

        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !names
                .iter()
                .any(|n| n.starts_with("claimed.") && n.ends_with(".json")),
            "clear_pending must remove every claimed file, got {names:?}"
        );
        assert!(
            !names
                .iter()
                .any(|n| n == "pending.json" || n == "pending.json.tmp"),
            "clear_pending must remove the pending checkpoint and temp, got {names:?}"
        );
    }

    /// `load_pending` falls back to the newest claimed file when no pending
    /// checkpoint exists.
    #[tokio::test]
    async fn test_file_store_load_pending_reads_newest_claim() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path()).unwrap();

        store.save_pending(&sample_pending()).await.unwrap();
        assert!(store.claim_pending().await.unwrap().is_some());

        // Ensure the second checkpoint's mtime is strictly newer.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let mut newest = sample_pending();
        newest.tool_name = "newest".to_string();
        store.save_pending(&newest).await.unwrap();
        let claimed = store.claim_pending().await.unwrap().unwrap();
        assert_eq!(claimed.tool_name, "newest");

        let loaded = store.load_pending().await.unwrap().unwrap();
        assert_eq!(loaded.tool_name, "newest");
    }

    /// Journal GC deletes entries older than `journal_ttl` on the write paths.
    #[tokio::test]
    async fn test_journal_gc_removes_expired_entries() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileResumeStore::new(dir.path())
            .unwrap()
            .with_journal_ttl(Duration::from_millis(10));
        store.mark_started("call_1").await.unwrap();
        store.mark_completed("call_1", "observation").await.unwrap();
        assert_eq!(
            store
                .completed_observation("call_1")
                .await
                .unwrap()
                .as_deref(),
            Some("observation")
        );

        // Trigger GC via `save_pending` after the entries age past the TTL.
        tokio::time::sleep(Duration::from_millis(100)).await;
        store.save_pending(&sample_pending()).await.unwrap();

        let journal = dir.path().join("journal");
        let remaining = match std::fs::read_dir(&journal) {
            Ok(reader) => reader.count(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(e) => panic!("read journal dir: {e}"),
        };
        assert_eq!(remaining, 0, "expired journal entries should be gone");
        assert!(store
            .completed_observation("call_1")
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn concurrent_claims_only_one_resumer_wins() {
        use std::sync::Arc;

        async fn assert_single_winner(store: Arc<dyn ResumeStore>) {
            store.save_pending(&sample_pending()).await.unwrap();
            let left = Arc::clone(&store);
            let right = Arc::clone(&store);
            let (left, right) =
                tokio::join!(left.claim_pending_owned(), right.claim_pending_owned());
            let winners = [left, right]
                .iter()
                .filter(|result| matches!(result, Ok(Some(_))))
                .count();
            assert_eq!(winners, 1, "exactly one claim must win");
        }

        assert_single_winner(Arc::new(MemoryResumeStore::new())).await;
        let dir = tempfile::tempdir().unwrap();
        let store: Arc<dyn ResumeStore> =
            Arc::new(FileResumeStore::new(dir.path().join("resume")).unwrap());
        assert_single_winner(store).await;
    }
}
