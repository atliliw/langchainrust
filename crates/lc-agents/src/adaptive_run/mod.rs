//! Evidence-driven, bounded decisions for one tenant and one run.
//!
//! A trusted host owns a run, authenticates callers and constructs its allowed
//! methods, model catalog and access-filtered inputs. Mutations use short
//! transactions. No lock is held across model or tool calls. The file backend
//! uses a private local directory per run and supports independent processes on
//! one host. Keep it outside agent workspaces. Run synchronous file operations
//! on a blocking thread when using slow storage.
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
mod dispatch;
pub use dispatch::*;
mod planning;
mod routing;
pub use planning::*;
pub use routing::*;

/// An adaptive run operation failed before committing.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid input or incompatible persisted state.
    #[error("invalid adaptive run: {0}")]
    Invalid(&'static str),
    /// Stale version, attempt, resource or duplicate call ID.
    #[error("adaptive run version or operation conflict")]
    Conflict,
    /// Policy forbids dispatch.
    #[error("adaptive action requires new authorization or reconciliation")]
    Blocked,
    /// Limit reached.
    #[error("adaptive run budget exhausted")]
    Budget,
    /// No model satisfies all hard constraints.
    #[error("no eligible model for required context and policy")]
    NoModel,
    /// Provider may have accepted a call. Reconcile before retrying.
    #[error("provider outcome unconfirmed")]
    Unconfirmed,
    /// Local storage failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Invalid persistent document.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}
/// Result of an adaptive operation.
pub type Result<T> = std::result::Result<T, Error>;

/// Shared, immutable limits covering all attempts and branches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Maximum total monetary cost in integer minor units.
    pub cost: u64,
    /// Currency and unit, e.g. USD-micro.
    pub currency: String,
    /// Maximum input and output tokens.
    pub tokens: u64,
    /// Maximum model invocations, including retries.
    pub calls: usize,
    /// Maximum number of structural plan changes.
    pub replans: usize,
    /// Total safe retries.
    pub retries: usize,
    /// Simultaneous child steps.
    pub concurrency: usize,
    /// Cumulative child dispatches.
    pub dispatches: usize,
    /// Maximum steps across the run.
    pub steps: usize,
    /// Optional absolute deadline in Unix milliseconds.
    pub deadline_ms: Option<u64>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cost: 1_000_000,
            currency: "USD-micro".into(),
            tokens: 100_000,
            calls: 100,
            replans: 2,
            retries: 2,
            concurrency: 4,
            dispatches: 128,
            steps: 64,
            deadline_ms: None,
        }
    }
}

/// Optimistic control fence. Replanning never edits the host's goal version.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Revision {
    /// Host goal/policy revision.
    pub goal: u64,
    /// Plan revision.
    pub plan: u64,
}

#[derive(Clone, Serialize, Deserialize)]
struct State {
    schema: u8,
    tenant: String,
    run: String,
    limits: Limits,
    revision: Revision,
    cancelled: bool,
    frozen: bool,
    steps: BTreeMap<String, Step>,
    done: BTreeMap<String, String>,
    #[serde(default)]
    missing: BTreeSet<String>,
    blocked: BTreeMap<String, Decision>,
    // Ordinary approvals expire when the step or an upstream fact changes.
    // Receipt reconciliation uses verified_pending instead.
    #[serde(default)]
    approval_inputs: BTreeMap<String, BTreeMap<String, u64>>,
    // The external effect is confirmed, but its inputs were invalidated.
    #[serde(default)]
    verified_pending: BTreeMap<String, String>,
    #[serde(default)]
    terminal_receipts: BTreeMap<String, Option<String>>,
    #[serde(default)]
    reported_tokens: BTreeMap<usize, u64>,
    #[serde(default)]
    direct_inputs: BTreeMap<String, (Revision, BTreeMap<String, u64>)>,
    issues: BTreeSet<String>,
    decisions: Vec<PlanChange>,
    retries: usize,
    ledger: BTreeMap<String, Reservation>,
    dispatches: usize,
    #[serde(default)]
    extended_leases: BTreeSet<usize>,
    active: BTreeMap<String, Branch>,
    resources: BTreeMap<String, u64>,
    #[serde(default)]
    managed: ManagedBinding,
}

enum Backend {
    Memory(Mutex<State>),
    File(PathBuf),
}

/// Cloneable handle. All branches share one transaction boundary.
#[derive(Clone)]
pub struct AdaptiveRun {
    backend: Arc<Backend>,
    cancellation: lc_core::runnables::CancellationToken,
    tenant: String,
    run: String,
}

impl State {
    fn new(tenant: &str, run: &str, limits: Limits, steps: Vec<Step>) -> Result<Self> {
        if tenant.is_empty()
            || run.is_empty()
            || limits.currency.is_empty()
            || limits.concurrency == 0
            || steps.is_empty()
            || steps.len() > limits.steps
        {
            return Err(Error::Invalid("identity, step count or limits"));
        }
        let mut map = BTreeMap::new();
        for step in steps {
            if map.insert(step.id.clone(), step).is_some() {
                return Err(Error::Invalid("duplicate step"));
            }
        }
        planning::validate(&map)?;
        Ok(Self {
            schema: 1,
            tenant: tenant.into(),
            run: run.into(),
            limits,
            steps: map,
            revision: Revision::default(),
            cancelled: false,
            frozen: false,
            done: BTreeMap::new(),
            missing: BTreeSet::new(),
            blocked: BTreeMap::new(),
            approval_inputs: BTreeMap::new(),
            verified_pending: BTreeMap::new(),
            terminal_receipts: BTreeMap::new(),
            reported_tokens: BTreeMap::new(),
            direct_inputs: BTreeMap::new(),
            issues: BTreeSet::new(),
            decisions: Vec::new(),
            retries: 0,
            ledger: BTreeMap::new(),
            dispatches: 0,
            extended_leases: BTreeSet::new(),
            active: BTreeMap::new(),
            resources: BTreeMap::new(),
            managed: ManagedBinding::default(),
        })
    }
    fn check(&self, revision: Revision) -> Result<()> {
        if self.revision != revision {
            return Err(Error::Conflict);
        }
        if self.cancelled
            || self.frozen
            || self
                .limits
                .deadline_ms
                .is_some_and(|ms| chrono::Utc::now().timestamp_millis() as u64 >= ms)
        {
            return Err(Error::Blocked);
        }
        Ok(())
    }
}

impl AdaptiveRun {
    /// Create an in-memory run.
    pub fn memory(tenant: &str, run: &str, limits: Limits, steps: Vec<Step>) -> Result<Self> {
        let state = State::new(tenant, run, limits, steps)?;
        Ok(Self {
            cancellation: Default::default(),
            backend: Arc::new(Backend::Memory(Mutex::new(state))),
            tenant: tenant.into(),
            run: run.into(),
        })
    }
    /// Create a durable run in a new or empty trusted directory.
    /// Existing state is never replaced by the caller's initial limits.
    pub fn create(
        dir: impl AsRef<Path>,
        tenant: &str,
        run: &str,
        limits: Limits,
        steps: Vec<Step>,
    ) -> Result<Self> {
        let state = State::new(tenant, run, limits, steps)?;
        fs::create_dir_all(&dir)?;
        let path = dir.as_ref().canonicalize()?;
        let _lock = lock(&path)?;
        if path.join("state.json").try_exists()? {
            return Err(Error::Conflict);
        }
        save(&path, &state)?;
        Self::at(path, tenant, run)
    }
    /// Reopen a durable run, retaining outstanding charges and attempt fences.
    pub fn open(dir: impl AsRef<Path>, tenant: &str, run: &str) -> Result<Self> {
        let handle = Self::at(dir.as_ref().canonicalize()?, tenant, run)?;
        // Some preview checkpoints could contain a completed consumer
        // without its parent. Never dispatch from such a partial snapshot.
        handle.read(|s| {
            if s.done.keys().any(|id| {
                s.steps.get(id).is_none_or(|step| {
                    step.dependencies
                        .iter()
                        .any(|parent| !s.done.contains_key(parent))
                })
            }) {
                return Err(Error::Invalid("completed step has missing inputs"));
            }
            Ok(())
        })?;
        Ok(handle)
    }
    fn at(path: PathBuf, tenant: &str, run: &str) -> Result<Self> {
        Ok(Self {
            cancellation: Default::default(),
            backend: Arc::new(Backend::File(path)),
            tenant: tenant.into(),
            run: run.into(),
        })
    }
    fn read<T>(&self, f: impl FnOnce(&State) -> Result<T>) -> Result<T> {
        // Watchers inspect the ledger frequently. Only write transactions
        // need the full rollback copy of the in-memory history.
        if let Backend::Memory(state) = self.backend.as_ref() {
            let guard = state.lock().map_err(|_| Error::Blocked)?;
            return f(&guard);
        }
        self.transaction(false, |s| f(s))
    }
    fn edit<T>(&self, f: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
        self.transaction(true, f)
    }
    fn transaction<T>(&self, write: bool, f: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
        match &*self.backend {
            Backend::Memory(m) => {
                let mut guard = m.lock().map_err(|_| Error::Blocked)?;
                let mut state = guard.clone();
                let result = f(&mut state)?;
                if write {
                    *guard = state;
                }
                Ok(result)
            }
            Backend::File(dir) => {
                let _lock = lock(dir)?;
                let mut state: State =
                    serde_json::from_reader(fs::File::open(dir.join("state.json"))?)?;
                if state.schema != 1 || state.tenant != self.tenant || state.run != self.run {
                    return Err(Error::Blocked);
                }
                let result = f(&mut state)?;
                if write {
                    save(dir, &state)?;
                }
                Ok(result)
            }
        }
    }
    /// Current control fence.
    pub fn revision(&self) -> Result<Revision> {
        self.read(|s| Ok(s.revision))
    }
    /// Whether the parent has permanently stopped future dispatch.
    pub fn is_cancelled(&self) -> Result<bool> {
        self.read(|state| Ok(state.cancelled))
    }
    /// Permanently stop dispatch. Provider receipts remain reconcilable.
    pub fn cancel(&self) -> Result<()> {
        self.edit(|s| {
            s.cancelled = true;
            Ok(())
        })?;
        self.cancellation.cancel();
        Ok(())
    }
}

fn lock(path: &Path) -> Result<fs::File> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.join("run.lock"))?;
    fs4::FileExt::lock(&file)?;
    Ok(file)
}
fn save(path: &Path, state: &State) -> Result<()> {
    let tmp = path.join("pending.json");
    {
        let file = fs::File::create(&tmp)?;
        serde_json::to_writer(&file, state)?;
        file.sync_all()?;
    }
    fs::rename(tmp, path.join("state.json"))?;
    #[cfg(unix)]
    fs::File::open(path)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
