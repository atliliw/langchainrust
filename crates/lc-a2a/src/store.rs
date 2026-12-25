//! Task persistence abstraction (P1-1).
//!
//! `A2AServer` talks to tasks exclusively through the [`TaskStore`] trait, so
//! the in-memory [`InMemoryTaskStore`] shipped here can be swapped for any
//! backend (database, Redis, file) without touching server logic.
//!
//! The trait intentionally returns owned snapshots: every read produces a
//! fresh [`StoredTask`] copy, so background workers and handlers never share
//! mutable references across `.await` points.

use std::collections::HashMap;
use std::fs::OpenOptions as StdOpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use fs4::{FileExt, TryLockError};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::protocol::{A2ATask, A2ATaskResult, TaskFilter};

/// A task snapshot stored by the server.
///
/// Wraps the protocol-visible [`A2ATask`] with server-only bookkeeping: the
/// terminal `result`/`error` payloads and `created_at`/`updated_at` timestamps
/// used for TTL expiry and LRU eviction (P1-2).
#[derive(Debug, Clone)]
pub struct StoredTask {
    /// The protocol-visible task.
    pub task: A2ATask,
    /// Result of the task (present when the task completed).
    pub result: Option<A2ATaskResult>,
    /// Error message (present when the task failed).
    pub error: Option<String>,
    /// W3C-style trace id carried on the request that created this task (P1-5).
    ///
    /// Server-only bookkeeping so a distributed trace can be correlated with a
    /// task after creation; the protocol-visible task itself does not expose it.
    pub trace_id: Option<String>,
    /// The `skillId` this task was routed by on creation (P2-4 / B1 0.26.0).
    ///
    /// Server-only bookkeeping so a `tasks/send {taskId, message}` continuation
    /// returns to the *same* skill route the task started on, instead of
    /// silently falling back to the default chain. The protocol-visible task
    /// does not expose it.
    pub skill_id: Option<String>,
    /// Client-chosen subscription id from `tasks/sendSubscribe` (`params.id`).
    ///
    /// Kept so reconnect/resubscribe and notification routing can retain the
    /// original subscription handle even when a separate `contextId` is set.
    pub subscription_id: Option<String>,
    /// When the task was created.
    pub created_at: Instant,
    /// When the task was last modified.
    pub updated_at: Instant,
}

impl StoredTask {
    /// Wrap a task into a fresh stored snapshot.
    pub fn new(task: A2ATask) -> Self {
        let now = Instant::now();
        Self {
            task,
            result: None,
            error: None,
            trace_id: None,
            skill_id: None,
            subscription_id: None,
            created_at: now,
            updated_at: now,
        }
    }

    /// Attach the client subscription id from `tasks/sendSubscribe`.
    pub fn with_subscription_id(mut self, subscription_id: Option<impl Into<String>>) -> Self {
        self.subscription_id = subscription_id.map(Into::into);
        self
    }

    /// Attach the trace id that created this task (P1-5).
    pub fn with_trace_id(mut self, trace_id: impl Into<String>) -> Self {
        self.trace_id = Some(trace_id.into());
        self
    }

    /// Attach the `skillId` this task was routed by on creation (B1).
    pub fn with_skill_id(mut self, skill_id: Option<impl Into<String>>) -> Self {
        self.skill_id = skill_id.map(Into::into);
        self
    }

    /// Mark the task as modified (bumps `updated_at`).
    pub fn touch(&mut self) {
        self.updated_at = Instant::now();
    }

    /// Age of this snapshot, measured from its last modification.
    pub fn age(&self) -> Duration {
        self.updated_at.elapsed()
    }
}

/// Error returned by a [`TaskStore`] backend.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StoreError {
    /// The backend is temporarily unavailable (e.g. connection loss).
    #[error("task store unavailable: {0}")]
    Unavailable(String),
    /// The store has reached its configured capacity.
    #[error("task store capacity exceeded: {0}")]
    CapacityExceeded(String),
}

/// Whether an existing task may be replaced by `update` on a workflow re-run.
///
/// The existing task must already be terminal (an active task is never
/// overwritten by the same workflow id), and ownership must match exactly:
/// owner and optional tenant id both equal. A legacy open task (no owner, no
/// tenant) is claimable only by another tenant-less caller, so multi-tenant
/// callers cannot take over legacy tasks without an explicit migration.
fn claimable_for_rerun(existing: &A2ATask, update: &A2ATask) -> bool {
    if !existing.status.is_terminal() {
        return false;
    }
    match (&existing.owner, &update.owner) {
        (Some(actual), Some(candidate)) => {
            candidate == actual && existing.tenant_id == update.tenant_id
        }
        (None, Some(_)) => existing.tenant_id.is_none() && update.tenant_id.is_none(),
        (None, None) => existing.tenant_id.is_none(),
        (Some(_), None) => false,
    }
}

/// Task persistence backend (P1-1).
///
/// The four operations mirror the A2A `tasks/*` surface: create/update
/// ([`upsert`](TaskStore::upsert)), read ([`get`](TaskStore::get)),
/// enumerate ([`list`](TaskStore::list)) and remove
/// ([`delete`](TaskStore::delete)). Implementations must be cheap under
/// concurrent access; the server does not hold the returned snapshot across
/// `.await` boundaries.
#[async_trait]
pub trait TaskStore: Send + Sync {
    /// Insert a new task or replace an existing one.
    async fn upsert(&self, stored: StoredTask) -> Result<(), StoreError>;

    /// F4 (runWorkflow CAS): atomically create `update` for `task_id`, or
    /// replace the existing task, **only when the caller may claim it** — a
    /// task with no owner is open to any caller, a task with an owner may be
    /// re-run only by that same owner (`update.task.owner` is the resolved
    /// caller identity). Returns `true` when the write was applied, `false`
    /// when the existing task belongs to a different caller.
    ///
    /// The default implementation is a racy `get` + `upsert` fallback; backends
    /// that can must override it with a truly atomic compare-and-set so the
    /// cross-tenant overwrite window is closed (a caller whose ownership was
    /// checked can no longer clobber a competing writer's task in between).
    async fn upsert_claimed(&self, task_id: &str, update: StoredTask) -> Result<bool, StoreError> {
        match self.get(task_id).await? {
            Some(current) => {
                if claimable_for_rerun(&current.task, &update.task) {
                    self.upsert(update).await?;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            None => {
                self.upsert(update).await?;
                Ok(true)
            }
        }
    }

    /// Atomically replace the stored task only when its current ownership
    /// matches `expected_owner`/`expected_tenant` (used by administrator
    /// ownership migration). Returns `false` when the task is missing or its
    /// ownership changed concurrently.
    async fn compare_and_update_ownership(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        match self.get(task_id).await? {
            Some(current)
                if current.task.owner.as_deref() == expected_owner
                    && current.task.tenant_id.as_deref() == expected_tenant =>
            {
                self.upsert(update).await?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Atomically migrates ownership of the latest stored snapshot.
    ///
    /// Unlike `get` + `upsert`, this only rewrites the owner/tenant on the
    /// current record under the backend's write lock, so a concurrent
    /// completion, artifact append or cancellation that landed after the
    /// caller's read is preserved instead of being rolled back. The existing
    /// ownership must still match `expected_owner`/`expected_tenant`; returns
    /// `None` when the task is missing or ownership changed concurrently.
    async fn migrate_task_owner(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        principal: &lc_core::Principal,
    ) -> Result<Option<StoredTask>, StoreError> {
        let Some(current) = self.get(task_id).await? else {
            return Ok(None);
        };
        if current.task.owner.as_deref() != expected_owner
            || current.task.tenant_id.as_deref() != expected_tenant
        {
            return Ok(None);
        }
        let mut updated = current;
        updated.task = updated
            .task
            .clone()
            .with_owner(principal.subject.clone())
            .with_tenant_id(principal.tenant_id.clone());
        updated.touch();
        self.upsert(updated.clone()).await?;
        Ok(Some(updated))
    }

    /// Fetch a task snapshot by id, or `None` if absent.
    async fn get(&self, task_id: &str) -> Result<Option<StoredTask>, StoreError>;

    /// List task snapshots matching `filter`, ordered by creation (oldest first).
    async fn list(&self, filter: &TaskFilter) -> Result<Vec<StoredTask>, StoreError>;

    /// Delete a task by id. Returns `true` if a task was actually removed.
    async fn delete(&self, task_id: &str) -> Result<bool, StoreError>;

    /// Atomically replace the stored task for `task_id` when the currently
    /// stored status may transition to the update's status (per
    /// `TaskStatus::can_transition_to`). Returns `true` when the update was
    /// applied.
    ///
    /// 0.22.0 audit fix: this closes the check-then-act window where a
    /// handler read a task, validated its status, and wrote it back — a
    /// concurrent writer (e.g. `tasks/cancel` racing the chain completing)
    /// could overwrite the other's terminal state in between.
    ///
    /// # Concurrency contract
    ///
    /// The default implementation below is a **non-atomic** `get` + `upsert`
    /// fallback kept only for simple single-writer/legacy stores. Any backend
    /// that may serve concurrent workers (`tasks/cancel` vs completion,
    /// concurrent continuations, multiple server instances) **must override
    /// this method** with an atomic compare-and-update (the bundled
    /// [`InMemoryTaskStore`] and [`FileTaskStore`] do). Leaving the default in
    /// such a deployment reintroduces the check-then-act race.
    async fn compare_and_update(
        &self,
        task_id: &str,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        match self.get(task_id).await? {
            Some(current) if current.task.status.can_transition_to(&update.task.status) => {
                self.upsert(update).await?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Default maximum number of tasks stored before LRU eviction of terminal
/// tasks (FA-69: live tasks are never evicted and may cause temporary
/// overflow).
pub const DEFAULT_MAX_TASKS: usize = 10_000;

/// In-memory [`TaskStore`] backed by a `RwLock<HashMap>`.
///
/// When at capacity and a *new* task id is inserted, the least recently
/// updated **terminal** task is evicted (LRU). Re-inserting an existing id
/// never evicts.
///
/// FA-69: live (non-terminal) tasks are never evicted — a running task's worker
/// may still need to persist its result, which would otherwise be lost after
/// the chain already produced side effects. If every stored task is live, the
/// store temporarily exceeds `max_tasks` rather than discarding work; capacity
/// is reclaimed as soon as a task reaches a terminal state.
///
/// This is the default backend used by `A2AServer`.
#[derive(Debug, Clone)]
pub struct InMemoryTaskStore {
    inner: Arc<RwLock<HashMap<String, StoredTask>>>,
    max_tasks: usize,
}

impl InMemoryTaskStore {
    /// Create a store with the default capacity ([`DEFAULT_MAX_TASKS`]).
    pub fn new() -> Self {
        Self::with_max_tasks(DEFAULT_MAX_TASKS)
    }

    /// Create a store with an explicit capacity cap.
    ///
    /// The cap is a soft bound: it is never enforced by evicting a live
    /// (non-terminal) task. See [`InMemoryTaskStore`] for the FA-69 rationale.
    pub fn with_max_tasks(max_tasks: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(HashMap::new())),
            max_tasks,
        }
    }

    /// Core insert under a held write lock, shared by `upsert` and
    /// `upsert_claimed`: capacity check, LRU eviction of a *terminal* task for
    /// a new id, then insert. Re-inserting an existing id never evicts.
    ///
    /// FA-69: only terminal tasks are eviction candidates. When every stored
    /// task is still live the insert overflows the configured capacity rather
    /// than deleting a running task (whose worker may still write a result);
    /// overflow is logged once per insert at debug level.
    fn insert_locked(
        &self,
        guard: &mut tokio::sync::RwLockWriteGuard<'_, HashMap<String, StoredTask>>,
        stored: StoredTask,
    ) {
        let inserting_new = !guard.contains_key(&stored.task.id);
        if inserting_new && self.max_tasks > 0 && guard.len() >= self.max_tasks {
            // Oldest-by-updated *terminal* task wins the LRU slot. Running tasks
            // are never candidates: their worker may still persist an outcome.
            let oldest_terminal = guard
                .iter()
                .filter(|(_, t)| t.task.status.is_terminal())
                .min_by_key(|(_, t)| t.updated_at)
                .map(|(k, _)| k.clone());
            match oldest_terminal {
                Some(key) => {
                    guard.remove(&key);
                }
                None => {
                    debug_assert!(guard.values().all(|t| !t.task.status.is_terminal()));
                    log::debug!(
                        "in-memory task store at capacity ({}) with no terminal task to evict; \
                         allowing temporary overflow rather than dropping a running task",
                        self.max_tasks
                    );
                }
            }
        }
        guard.insert(stored.task.id.clone(), stored);
    }
}

impl Default for InMemoryTaskStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl TaskStore for InMemoryTaskStore {
    async fn upsert(&self, stored: StoredTask) -> Result<(), StoreError> {
        // Atomic section: capacity check, LRU eviction and insert share one
        // write lock, so concurrent upserts cannot race the eviction decision
        // (the previous check-then-act released the lock between the steps).
        // FA-69: only terminal tasks are evicted, so `max_tasks` is a soft cap
        // that live tasks may temporarily exceed.
        let mut guard = self.inner.write().await;
        self.insert_locked(&mut guard, stored);
        Ok(())
    }

    async fn upsert_claimed(&self, task_id: &str, update: StoredTask) -> Result<bool, StoreError> {
        // Single write lock over the ownership check and the insert: a
        // concurrent cross-tenant writer can no longer slip a task in between
        // our `get` and our `upsert` (F4 TOCTOU close — mirrors `caller_owns`).
        let mut guard = self.inner.write().await;
        let claimable = match guard.get(task_id) {
            Some(current) => claimable_for_rerun(&current.task, &update.task),
            // Absent: freely create.
            None => true,
        };
        if !claimable {
            return Ok(false);
        }
        self.insert_locked(&mut guard, update);
        Ok(true)
    }

    async fn compare_and_update_ownership(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        let mut guard = self.inner.write().await;
        let Some(current) = guard.get(task_id) else {
            return Ok(false);
        };
        if current.task.owner.as_deref() != expected_owner
            || current.task.tenant_id.as_deref() != expected_tenant
        {
            return Ok(false);
        }
        self.insert_locked(&mut guard, update);
        Ok(true)
    }

    async fn migrate_task_owner(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        principal: &lc_core::Principal,
    ) -> Result<Option<StoredTask>, StoreError> {
        let mut guard = self.inner.write().await;
        let Some(current) = guard.get(task_id) else {
            return Ok(None);
        };
        if current.task.owner.as_deref() != expected_owner
            || current.task.tenant_id.as_deref() != expected_tenant
        {
            return Ok(None);
        }
        let mut updated = current.clone();
        updated.task = updated
            .task
            .clone()
            .with_owner(principal.subject.clone())
            .with_tenant_id(principal.tenant_id.clone());
        updated.touch();
        let result = updated.clone();
        self.insert_locked(&mut guard, updated);
        Ok(Some(result))
    }

    async fn get(&self, task_id: &str) -> Result<Option<StoredTask>, StoreError> {
        Ok(self.inner.read().await.get(task_id).cloned())
    }

    async fn list(&self, filter: &TaskFilter) -> Result<Vec<StoredTask>, StoreError> {
        let guard = self.inner.read().await;
        let mut out: Vec<StoredTask> = guard
            .values()
            .filter(|t| filter.matches(&t.task))
            .cloned()
            .collect();
        // Deterministic order: oldest created first.
        out.sort_by_key(|t| t.created_at);
        Ok(out)
    }

    async fn delete(&self, task_id: &str) -> Result<bool, StoreError> {
        Ok(self.inner.write().await.remove(task_id).is_some())
    }

    async fn compare_and_update(
        &self,
        task_id: &str,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        // Single write lock over the read-validate-write sequence: a
        // concurrent writer (e.g. `tasks/cancel` vs. the chain completing)
        // can no longer flip the status between our check and our write
        // (0.22.0 audit fix).
        let mut guard = self.inner.write().await;
        match guard.get(task_id) {
            Some(current) if current.task.status.can_transition_to(&update.task.status) => {
                guard.insert(task_id.to_string(), update);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Shared convenience: create a fresh in-memory store wrapped for trait use.
pub fn in_memory_store() -> Arc<dyn TaskStore> {
    Arc::new(InMemoryTaskStore::new())
}

/// On-disk [`TaskStore`] holding one JSON file per task (PROTO-02).
///
/// Each task id is hex-encoded into the file name, so an id containing `..`,
/// path separators, or any other filesystem metacharacter can never escape the
/// configured root directory. Writes are atomic (`tmp` file + `rename`), so a
/// reader never observes a half-written snapshot.
///
/// ## Multi-process safety (C2)
///
/// Mutating operations (`upsert`, `upsert_claimed`, `compare_and_update`,
/// `delete`) run the whole read-modify-write window under an **exclusive
/// advisory lock** on a per-task lock file at
/// `<root>/.locks/<hex(task_id)>.lock` (via [`fs4`]: `flock` on Unix,
/// `LockFileEx` on Windows). Compare-and-set is therefore genuinely atomic
/// across processes: two writers racing a status transition cannot both
/// observe the old snapshot. `get`/`list` stay lock-free; a reader sees either
/// the previous snapshot or the new one because the final write is a rename.
///
/// Locking granularity is one lock per task id, so unrelated tasks never
/// contend across processes. Inside one process a store-wide async mutex is
/// kept as a cheap fast path; cross-process correctness comes from the lock
/// file. Lock acquisition is bounded (`LOCK_TIMEOUT`); a timeout is returned
/// as [`StoreError::Unavailable`] instead of hanging. The blocking lock and
/// file IO run in [`tokio::task::spawn_blocking`].
///
/// `StoredTask` carries monotonic [`Instant`]s, which are not serializable;
/// the persisted form records wall-clock milliseconds and reconstructs the
/// elapsed age on load. This preserves TTL/LRU behavior across process
/// restarts to within the clock resolution.
///
/// Lock files are intentionally never deleted (deleting one while another
/// process waits on it would break mutual exclusion); they are empty and
/// ignored by [`TaskStore::list`]. Advisory locks require all writers to
/// cooperate and a filesystem with working record locks (NFS behavior depends
/// on mount options).
#[derive(Debug, Clone)]
pub struct FileTaskStore {
    root: PathBuf,
    /// In-process fast path over every mutation. Correctness across processes
    /// comes from the per-task lock file, not this mutex.
    write_lock: Arc<tokio::sync::Mutex<()>>,
}

/// Maximum time to wait for another process to release a task lock.
const LOCK_TIMEOUT: Duration = Duration::from_secs(10);
/// How long to sleep between non-blocking lock attempts.
const LOCK_RETRY: Duration = Duration::from_millis(5);

impl FileTaskStore {
    /// Creates a store rooted at `root`. The directory is created lazily on
    /// the first write, so construction cannot fail.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            write_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// The configured root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path of the advisory lock file for `task_id`.
    fn lock_path(&self, task_id: &str) -> PathBuf {
        self.root
            .join(".locks")
            .join(format!("{}.lock", hex_encode(task_id)))
    }

    /// Creates the root directory if needed (idempotent).
    async fn ensure_root(&self) -> Result<(), StoreError> {
        tokio::fs::create_dir_all(&self.root)
            .await
            .map_err(|e| StoreError::Unavailable(format!("create {}: {e}", self.root.display())))
    }

    /// Runs `op` while holding both the in-process fast-path mutex and the
    /// cross-process per-task advisory lock. The blocking part runs on the
    /// blocking pool so the async runtime is never stalled.
    async fn run_locked<T, F>(&self, task_id: String, op: F) -> Result<T, StoreError>
    where
        T: Send + 'static,
        F: FnOnce(&Path) -> Result<T, StoreError> + Send + 'static,
    {
        self.ensure_root().await?;
        let _guard = self.write_lock.lock().await;
        let root = self.root.clone();
        let lock_path = self.lock_path(&task_id);
        tokio::task::spawn_blocking(move || {
            let lock_file = open_lock_file(&lock_path)?;
            lock_exclusive(&lock_file, &lock_path)?;
            let result = op(&root);
            // Release as soon as the read-modify-write window ends (drop
            // would also release it). Ignore unlock errors.
            let _ = FileExt::unlock(&lock_file);
            result
        })
        .await
        .map_err(|e| StoreError::Unavailable(format!("task store join: {e}")))?
    }
}

fn open_lock_file(path: &Path) -> Result<std::fs::File, StoreError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| StoreError::Unavailable(format!("create {}: {e}", parent.display())))?;
    }
    StdOpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| StoreError::Unavailable(format!("open lock {}: {e}", path.display())))
}

/// Acquires an exclusive advisory lock, polling until `LOCK_TIMEOUT`.
fn lock_exclusive(file: &std::fs::File, path: &Path) -> Result<(), StoreError> {
    let deadline = Instant::now() + LOCK_TIMEOUT;
    loop {
        match FileExt::try_lock(file) {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(StoreError::Unavailable(format!(
                        "timed out after {LOCK_TIMEOUT:?} waiting for task lock {}",
                        path.display()
                    )));
                }
                std::thread::sleep(LOCK_RETRY);
            }
            Err(TryLockError::Error(e)) => {
                return Err(StoreError::Unavailable(format!(
                    "lock {}: {e}",
                    path.display()
                )))
            }
        }
    }
}

/// Reads one task snapshot synchronously (callers hold the task lock for
/// mutating paths; `get`/`list` call it without the lock).
fn read_snapshot(root: &Path, task_id: &str) -> Result<Option<StoredTask>, StoreError> {
    let path = root.join(format!("{}.json", hex_encode(task_id)));
    match std::fs::read(&path) {
        Ok(bytes) => {
            let persisted: PersistedTask = serde_json::from_slice(&bytes)
                .map_err(|e| StoreError::Unavailable(format!("decode {}: {e}", path.display())))?;
            Ok(Some(persisted.into_stored()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(StoreError::Unavailable(format!(
            "read {}: {e}",
            path.display()
        ))),
    }
}

/// Writes one task snapshot atomically (tmp file + rename).
fn write_snapshot(root: &Path, task_id: &str, stored: &StoredTask) -> Result<(), StoreError> {
    let path = root.join(format!("{}.json", hex_encode(task_id)));
    let bytes = serde_json::to_vec(&PersistedTask::from_stored(stored))
        .map_err(|e| StoreError::Unavailable(format!("encode task: {e}")))?;
    let tmp = root.join(format!(
        ".{}.{}.{}.tmp",
        hex_encode(task_id),
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, bytes)
        .map_err(|e| StoreError::Unavailable(format!("write {}: {e}", tmp.display())))?;
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(StoreError::Unavailable(format!(
            "rename {}: {e}",
            path.display()
        )));
    }
    Ok(())
}

/// Serializable projection of [`StoredTask`] (the trailing timestamps are
/// wall-clock milliseconds because `Instant` has no serializable epoch).
#[derive(Debug, Serialize, Deserialize)]
struct PersistedTask {
    task: A2ATask,
    #[serde(default)]
    result: Option<A2ATaskResult>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    trace_id: Option<String>,
    #[serde(default)]
    skill_id: Option<String>,
    #[serde(default)]
    subscription_id: Option<String>,
    created_at_unix_ms: u64,
    updated_at_unix_ms: u64,
}

impl PersistedTask {
    fn from_stored(stored: &StoredTask) -> Self {
        Self {
            task: stored.task.clone(),
            result: stored.result.clone(),
            error: stored.error.clone(),
            trace_id: stored.trace_id.clone(),
            skill_id: stored.skill_id.clone(),
            subscription_id: stored.subscription_id.clone(),
            created_at_unix_ms: instant_to_unix_ms(stored.created_at),
            updated_at_unix_ms: instant_to_unix_ms(stored.updated_at),
        }
    }

    fn into_stored(self) -> StoredTask {
        StoredTask {
            task: self.task,
            result: self.result,
            error: self.error,
            trace_id: self.trace_id,
            skill_id: self.skill_id,
            subscription_id: self.subscription_id,
            created_at: instant_from_unix_ms(self.created_at_unix_ms),
            updated_at: instant_from_unix_ms(self.updated_at_unix_ms),
        }
    }
}

/// Milliseconds since the Unix epoch (0 if the clock is before it).
fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Converts an `Instant` to wall-clock milliseconds by subtracting its age
/// from "now".
fn instant_to_unix_ms(instant: Instant) -> u64 {
    unix_now_ms().saturating_sub(instant.elapsed().as_millis() as u64)
}

/// Reconstructs an `Instant` whose age matches the persisted timestamp.
fn instant_from_unix_ms(ms: u64) -> Instant {
    let age = Duration::from_millis(unix_now_ms().saturating_sub(ms));
    Instant::now().checked_sub(age).unwrap_or_else(Instant::now)
}

/// Lowercase hex encoding used for file names (the alphabet `[0-9a-f]` is
/// filesystem-safe by construction, which is what blocks path traversal).
fn hex_encode(value: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(value.len() * 2);
    for byte in value.as_bytes() {
        // Writing into a String cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Monotonic suffix so concurrent writes to the same task use distinct temp
/// files (the rename itself is what makes the final write atomic).
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[async_trait]
impl TaskStore for FileTaskStore {
    async fn upsert(&self, stored: StoredTask) -> Result<(), StoreError> {
        let task_id = stored.task.id.clone();
        self.run_locked(task_id.clone(), move |root| {
            write_snapshot(root, &task_id, &stored)
        })
        .await
    }

    async fn upsert_claimed(&self, task_id: &str, update: StoredTask) -> Result<bool, StoreError> {
        // Cross-process atomic: the ownership check and the write share the
        // per-task lock, so two claimers cannot both observe a claimable
        // snapshot (F4 TOCTOU close).
        let id = task_id.to_string();
        self.run_locked(task_id.to_string(), move |root| {
            let claimable = match read_snapshot(root, &id)? {
                Some(current) => claimable_for_rerun(&current.task, &update.task),
                None => true,
            };
            if !claimable {
                return Ok(false);
            }
            write_snapshot(root, &id, &update)?;
            Ok(true)
        })
        .await
    }

    async fn compare_and_update_ownership(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        let id = task_id.to_string();
        let expected_owner = expected_owner.map(str::to_string);
        let expected_tenant = expected_tenant.map(str::to_string);
        self.run_locked(task_id.to_string(), move |root| {
            let Some(current) = read_snapshot(root, &id)? else {
                return Ok(false);
            };
            if current.task.owner != expected_owner || current.task.tenant_id != expected_tenant {
                return Ok(false);
            }
            write_snapshot(root, &id, &update)?;
            Ok(true)
        })
        .await
    }

    async fn migrate_task_owner(
        &self,
        task_id: &str,
        expected_owner: Option<&str>,
        expected_tenant: Option<&str>,
        principal: &lc_core::Principal,
    ) -> Result<Option<StoredTask>, StoreError> {
        let id = task_id.to_string();
        let expected_owner = expected_owner.map(str::to_string);
        let expected_tenant = expected_tenant.map(str::to_string);
        let principal = principal.clone();
        self.run_locked(task_id.to_string(), move |root| {
            let Some(current) = read_snapshot(root, &id)? else {
                return Ok(None);
            };
            if current.task.owner != expected_owner || current.task.tenant_id != expected_tenant {
                return Ok(None);
            }
            let mut updated = current;
            updated.task = updated
                .task
                .clone()
                .with_owner(principal.subject.clone())
                .with_tenant_id(principal.tenant_id.clone());
            updated.touch();
            let result = updated.clone();
            write_snapshot(root, &id, &updated)?;
            Ok(Some(result))
        })
        .await
    }

    async fn get(&self, task_id: &str) -> Result<Option<StoredTask>, StoreError> {
        // Lock-free: the writer swaps the file in with an atomic rename, so a
        // reader sees either the previous snapshot or the new one.
        let root = self.root.clone();
        let id = task_id.to_string();
        tokio::task::spawn_blocking(move || read_snapshot(&root, &id))
            .await
            .map_err(|e| StoreError::Unavailable(format!("task store join: {e}")))?
    }

    async fn list(&self, filter: &TaskFilter) -> Result<Vec<StoredTask>, StoreError> {
        let mut entries = match tokio::fs::read_dir(&self.root).await {
            Ok(entries) => entries,
            // No directory yet means no tasks, not a backend failure.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(StoreError::Unavailable(format!(
                    "read_dir {}: {e}",
                    self.root.display()
                )))
            }
        };

        let mut out = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .map_err(|e| StoreError::Unavailable(format!("read_dir: {e}")))?
        {
            let path = entry.path();
            // Skip temp files and anything that is not a persisted snapshot.
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            match tokio::fs::read(&path).await {
                Ok(bytes) => match serde_json::from_slice::<PersistedTask>(&bytes) {
                    Ok(persisted) => {
                        let stored = persisted.into_stored();
                        if filter.matches(&stored.task) {
                            out.push(stored);
                        }
                    }
                    Err(e) => {
                        // One corrupt file must not hide every other task; skip
                        // it but leave a diagnostic trail.
                        log::warn!("skipping malformed task file {}: {e}", path.display());
                    }
                },
                // Concurrent delete between read_dir and read.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    return Err(StoreError::Unavailable(format!(
                        "read {}: {e}",
                        path.display()
                    )))
                }
            }
        }

        // Deterministic order: oldest created first, id as tie-break.
        out.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.task.id.cmp(&b.task.id))
        });
        Ok(out)
    }

    async fn delete(&self, task_id: &str) -> Result<bool, StoreError> {
        // The lock file itself is intentionally kept (see the type docs), so a
        // later create/delete of the same id stays mutually exclusive.
        let id = task_id.to_string();
        self.run_locked(task_id.to_string(), move |root| {
            let path = root.join(format!("{}.json", hex_encode(&id)));
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(e) => Err(StoreError::Unavailable(format!(
                    "delete {}: {e}",
                    path.display()
                ))),
            }
        })
        .await
    }

    async fn compare_and_update(
        &self,
        task_id: &str,
        update: StoredTask,
    ) -> Result<bool, StoreError> {
        // Cross-process atomic: read-validate-write all happen under the
        // per-task lock (0.22.0 audit fix, now also across processes).
        let id = task_id.to_string();
        self.run_locked(task_id.to_string(), move |root| {
            match read_snapshot(root, &id)? {
                Some(current) if current.task.status.can_transition_to(&update.task.status) => {
                    write_snapshot(root, &id, &update)?;
                    Ok(true)
                }
                _ => Ok(false),
            }
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{A2AMessage, TaskStatus};

    fn sample_task(id: &str, status: TaskStatus) -> A2ATask {
        A2ATask::new(id, A2AMessage::user("hi")).with_status(status)
    }

    #[tokio::test]
    async fn upsert_get_roundtrip() {
        let store = InMemoryTaskStore::new();
        let mut stored = StoredTask::new(sample_task("t1", TaskStatus::Working));
        stored.result = Some(A2ATaskResult::new("done"));
        store.upsert(stored).await.unwrap();

        let got = store.get("t1").await.unwrap().expect("task present");
        assert_eq!(got.task.id, "t1");
        assert_eq!(got.result.as_ref().unwrap().output, "done");
        assert_eq!(got.task.status, TaskStatus::Working);
        assert_eq!(got.created_at, got.updated_at);
    }

    #[tokio::test]
    async fn upsert_updates_existing_in_place() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Submitted)))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Completed)))
            .await
            .unwrap();

        let got = store.get("t1").await.unwrap().unwrap();
        assert_eq!(got.task.status, TaskStatus::Completed);
    }

    #[tokio::test]
    async fn get_missing_returns_none() {
        let store = InMemoryTaskStore::new();
        assert!(store.get("nope").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn list_filters_by_owner_and_status() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(
                sample_task("t1", TaskStatus::Working).with_owner("a"),
            ))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(
                sample_task("t2", TaskStatus::Completed).with_owner("a"),
            ))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(
                sample_task("t3", TaskStatus::Working).with_owner("b"),
            ))
            .await
            .unwrap();

        let all = store.list(&TaskFilter::new()).await.unwrap();
        assert_eq!(all.len(), 3);

        let only_a = store
            .list(&TaskFilter::new().with_owner("a"))
            .await
            .unwrap();
        assert_eq!(only_a.len(), 2);

        let a_working = store
            .list(
                &TaskFilter::new()
                    .with_owner("a")
                    .with_statuses(vec![TaskStatus::Working]),
            )
            .await
            .unwrap();
        assert_eq!(a_working.len(), 1);
        assert_eq!(a_working[0].task.id, "t1");
    }

    #[tokio::test]
    async fn delete_removes_and_reports() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Submitted)))
            .await
            .unwrap();

        assert!(store.delete("t1").await.unwrap());
        assert!(!store.delete("t1").await.unwrap());
        assert!(store.get("t1").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn evicts_oldest_terminal_when_full() {
        let store = InMemoryTaskStore::with_max_tasks(2);
        // t1 is terminal, so it is the only legal eviction candidate.
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Completed)))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(sample_task("t2", TaskStatus::Submitted)))
            .await
            .unwrap();
        // t3 is new → evicts the oldest terminal task (t1).
        store
            .upsert(StoredTask::new(sample_task("t3", TaskStatus::Submitted)))
            .await
            .unwrap();

        assert!(store.get("t1").await.unwrap().is_none());
        assert!(store.get("t2").await.unwrap().is_some());
        assert!(store.get("t3").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn eviction_prefers_a_terminal_task_even_when_a_live_task_is_older() {
        // FA-69: LRU is applied only among terminal tasks. A newer completed
        // task is evicted instead of an older task whose chain may still run.
        let store = InMemoryTaskStore::with_max_tasks(2);
        store
            .upsert(StoredTask::new(sample_task(
                "live-old",
                TaskStatus::Working,
            )))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(sample_task(
                "done-new",
                TaskStatus::Completed,
            )))
            .await
            .unwrap();

        store
            .upsert(StoredTask::new(sample_task(
                "incoming",
                TaskStatus::Submitted,
            )))
            .await
            .unwrap();

        assert!(
            store.get("live-old").await.unwrap().is_some(),
            "a running task must never be evicted"
        );
        assert!(store.get("done-new").await.unwrap().is_none());
        assert!(store.get("incoming").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn capacity_overflows_rather_than_discarding_running_tasks() {
        // FA-69: if every stored task is live there is nothing safe to evict,
        // so the store temporarily exceeds its soft cap instead of losing
        // work whose side effects may already have happened.
        let store = InMemoryTaskStore::with_max_tasks(2);
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Working)))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(sample_task("t2", TaskStatus::Submitted)))
            .await
            .unwrap();
        store
            .upsert(StoredTask::new(sample_task("t3", TaskStatus::Submitted)))
            .await
            .unwrap();

        let all = store.list(&TaskFilter::new()).await.unwrap();
        assert_eq!(
            all.len(),
            3,
            "live tasks overflow rather than being evicted"
        );
        assert!(store.get("t1").await.unwrap().is_some());
        assert!(store.get("t2").await.unwrap().is_some());
        assert!(store.get("t3").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn touch_bumps_updated_at() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Submitted)))
            .await
            .unwrap();
        let mut stored = store.get("t1").await.unwrap().unwrap();
        stored.touch();
        assert!(stored.updated_at >= stored.created_at);
    }

    #[tokio::test]
    async fn store_is_clone_shareable() {
        let store = InMemoryTaskStore::new();
        let clone = store.clone();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Submitted)))
            .await
            .unwrap();
        assert!(clone.get("t1").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn compare_and_update_rejects_stale_status() {
        // 0.22.0 audit fix: a writer holding a stale snapshot must not
        // clobber a terminal state written concurrently.
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Working)))
            .await
            .unwrap();
        let mut stale = store.get("t1").await.unwrap().unwrap();

        // Concurrent writer flips the task to Cancelled first.
        let mut cancelled = store.get("t1").await.unwrap().unwrap();
        cancelled.task.status = TaskStatus::Cancelled;
        cancelled.touch();
        store.upsert(cancelled).await.unwrap();

        stale.task.status = TaskStatus::Completed;
        stale.touch();
        assert!(!store.compare_and_update("t1", stale).await.unwrap());
        assert_eq!(
            store.get("t1").await.unwrap().unwrap().task.status,
            TaskStatus::Cancelled
        );
    }

    #[tokio::test]
    async fn compare_and_update_applies_valid_transition() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Working)))
            .await
            .unwrap();
        let mut done = store.get("t1").await.unwrap().unwrap();
        done.task.status = TaskStatus::Completed;
        done.touch();
        assert!(store.compare_and_update("t1", done).await.unwrap());
        assert_eq!(
            store.get("t1").await.unwrap().unwrap().task.status,
            TaskStatus::Completed
        );
    }

    #[tokio::test]
    async fn compare_and_update_missing_task_is_noop() {
        let store = InMemoryTaskStore::new();
        let update = StoredTask::new(sample_task("ghost", TaskStatus::Completed));
        assert!(!store.compare_and_update("ghost", update).await.unwrap());
        assert!(store.get("ghost").await.unwrap().is_none());
    }

    // ---- F4: upsert_claimed CAS (cross-tenant overwrite gate) ----

    #[tokio::test]
    async fn upsert_claimed_creates_when_absent() {
        let store = InMemoryTaskStore::new();
        let update = StoredTask::new(sample_task("t1", TaskStatus::Working).with_owner("a"));
        assert!(store.upsert_claimed("t1", update).await.unwrap());
        assert_eq!(
            store
                .get("t1")
                .await
                .unwrap()
                .unwrap()
                .task
                .owner
                .as_deref(),
            Some("a")
        );
    }

    #[tokio::test]
    async fn upsert_claimed_allows_same_owner_rerun_after_terminal() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(
                sample_task("t1", TaskStatus::Completed).with_owner("a"),
            ))
            .await
            .unwrap();
        let rerun = StoredTask::new(sample_task("t1", TaskStatus::Working).with_owner("a"));
        assert!(store.upsert_claimed("t1", rerun).await.unwrap());
    }

    #[tokio::test]
    async fn upsert_claimed_rejects_active_same_owner_workflow_rerun() {
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(
                sample_task("t1", TaskStatus::Working).with_owner("a"),
            ))
            .await
            .unwrap();
        let rerun = StoredTask::new(sample_task("t1", TaskStatus::Working).with_owner("a"));
        assert!(!store.upsert_claimed("t1", rerun).await.unwrap());
    }

    #[tokio::test]
    async fn upsert_claimed_rejects_different_owner() {
        // F4 TOCTOU: a competing tenant must not clobber the existing task.
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(
                sample_task("t1", TaskStatus::Completed).with_owner("a"),
            ))
            .await
            .unwrap();
        let b = StoredTask::new(sample_task("t1", TaskStatus::Working).with_owner("b"));
        assert!(!store.upsert_claimed("t1", b).await.unwrap());
        // The existing owner's task is untouched.
        assert_eq!(
            store
                .get("t1")
                .await
                .unwrap()
                .unwrap()
                .task
                .owner
                .as_deref(),
            Some("a")
        );
    }

    #[tokio::test]
    async fn upsert_claimed_requires_exact_tenant_and_blocks_legacy_takeover() {
        let store = InMemoryTaskStore::new();
        let legacy = StoredTask::new(sample_task("t1", TaskStatus::Completed).with_owner("a"));
        store.upsert(legacy).await.unwrap();
        // A tenant-bound caller must not claim a legacy tenant-less task.
        let tenant_caller = StoredTask::new(
            sample_task("t1", TaskStatus::Working)
                .with_owner("a")
                .with_tenant_id("tenant-a"),
        );
        assert!(!store.upsert_claimed("t1", tenant_caller).await.unwrap());

        // Same owner, wrong tenant on a tenant-scoped task is rejected.
        store
            .upsert(StoredTask::new(
                sample_task("t2", TaskStatus::Completed)
                    .with_owner("a")
                    .with_tenant_id("tenant-a"),
            ))
            .await
            .unwrap();
        let wrong_tenant = StoredTask::new(
            sample_task("t2", TaskStatus::Working)
                .with_owner("a")
                .with_tenant_id("tenant-b"),
        );
        assert!(!store.upsert_claimed("t2", wrong_tenant).await.unwrap());
        let same_tenant = StoredTask::new(
            sample_task("t2", TaskStatus::Working)
                .with_owner("a")
                .with_tenant_id("tenant-a"),
        );
        assert!(store.upsert_claimed("t2", same_tenant).await.unwrap());
    }

    #[tokio::test]
    async fn upsert_claimed_open_task_claimable_only_by_tenant_less_caller() {
        // A legacy open task is open only to legacy (tenant-less) callers; a
        // tenant-bound caller needs an explicit migration.
        let store = InMemoryTaskStore::new();
        store
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Completed)))
            .await
            .unwrap();
        let tenant_caller = StoredTask::new(
            sample_task("t1", TaskStatus::Working)
                .with_owner("c")
                .with_tenant_id("tenant-a"),
        );
        assert!(!store.upsert_claimed("t1", tenant_caller).await.unwrap());
        let legacy = StoredTask::new(sample_task("t1", TaskStatus::Working).with_owner("c"));
        assert!(store.upsert_claimed("t1", legacy).await.unwrap());
        assert_eq!(
            store
                .get("t1")
                .await
                .unwrap()
                .unwrap()
                .task
                .owner
                .as_deref(),
            Some("c")
        );
    }

    /// C2: two independent `FileTaskStore` instances (simulating two
    /// processes over the same directory) race a compare-and-update on the
    /// same task. The per-task lock must make exactly one win: the loser
    /// observes the terminal state written by the winner and rejects its own
    /// transition. No lost update.
    #[tokio::test]
    async fn file_store_cas_is_atomic_across_instances() {
        let root = std::env::temp_dir().join(format!("lc-a2a-store-{}", uuid::Uuid::new_v4()));
        let first = FileTaskStore::new(&root);
        let second = FileTaskStore::new(&root);
        first
            .upsert(StoredTask::new(sample_task("t1", TaskStatus::Working)))
            .await
            .unwrap();

        let mut a = StoredTask::new(sample_task("t1", TaskStatus::Completed));
        a.touch();
        let mut b = StoredTask::new(sample_task("t1", TaskStatus::Completed));
        b.touch();

        let (a, b) = tokio::join!(
            tokio::spawn(async move { first.compare_and_update("t1", a).await.unwrap() }),
            tokio::spawn(async move { second.compare_and_update("t1", b).await.unwrap() }),
        );
        let won = [a.unwrap(), b.unwrap()];
        assert_eq!(
            won.iter().filter(|applied| **applied).count(),
            1,
            "exactly one CAS must win; the other must observe the terminal state"
        );

        // Reopen: the directory is the only shared state between instances.
        let reopened = FileTaskStore::new(&root);
        let got = reopened.get("t1").await.unwrap().expect("task present");
        assert_eq!(got.task.status, TaskStatus::Completed);

        let _ = tokio::fs::remove_dir_all(&root).await;
    }
}
