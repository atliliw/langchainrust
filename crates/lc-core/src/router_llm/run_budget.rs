//! Optional shared admission ledger. Dropping a dispatched hold leaves it
//! unresolved until the host explicitly reconciles the provider receipt.
use super::{ModelPrice, RouterError, StreamChunk, StreamUsageTracker, TokenUsage};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use fs4::{FileExt, TryLockError};
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
};

#[derive(Default, Debug, serde::Serialize, serde::Deserialize)]
struct Ledger {
    sequence: u64,
    spent: u64,
    #[serde(deserialize_with = "read_reservations")]
    holds: BTreeMap<u64, u64>,
    #[serde(deserialize_with = "read_reservations")]
    unknown: BTreeMap<u64, u64>,
}

// A normal BTreeMap deserializer silently replaces amounts on duplicate keys.
fn read_reservations<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<u64, u64>, D::Error> {
    struct Reservations;
    impl<'de> serde::de::Visitor<'de> for Reservations {
        type Value = BTreeMap<u64, u64>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("unique run budget reservations")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut entries = BTreeMap::new();
            while let Some((id, amount)) = map.next_entry::<u64, u64>()? {
                if entries.insert(id, amount).is_some() {
                    return Err(serde::de::Error::custom("duplicate budget reservation"));
                }
            }
            Ok(entries)
        }
    }
    deserializer.deserialize_map(Reservations)
}

#[derive(Debug)]
enum Storage {
    Memory(Mutex<Ledger>),
    Shared(PathBuf),
}

/// Share one scope across parent, children and retries. Use open_shared across
/// workers on a trusted local filesystem with file locks and atomic rename.
#[derive(Debug)]
pub struct RunBudget {
    limit: u64,
    storage: Storage,
}

fn micros(usd: f64) -> Result<u64, String> {
    if !usd.is_finite() || usd < 0.0 || usd * 1e6 >= u64::MAX as f64 {
        return Err("invalid USD amount".into());
    }
    Ok((usd * 1e6).ceil() as u64)
}

fn lock_file(path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

fn save(root: &Path, limit: u64, state: &Ledger) -> std::io::Result<()> {
    let tmp = root.join("budget.pending");
    let file = File::create(&tmp)?;
    serde_json::to_writer(&file, &(1u32, limit, state))?;
    file.sync_all()?;
    drop(file);
    fs::rename(tmp, root.join("budget.json"))?;
    #[cfg(unix)]
    File::open(root)?.sync_all()?;
    Ok(())
}

#[derive(Debug)]
struct Lease {
    file: Option<File>,
    path: PathBuf,
}
impl Drop for Lease {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}
fn lease_path(root: &Path, id: u64) -> PathBuf {
    root.join(format!("budget-{id}.lease"))
}
fn io_error(error: std::io::Error) -> String {
    error.to_string()
}

impl RunBudget {
    /// Process-local ledger. Use one Arc per independent workload.
    pub fn new(limit_usd: f64) -> Result<Self, String> {
        micros(limit_usd)?;
        Ok(Self {
            limit: (limit_usd * 1e6).floor() as u64,
            storage: Storage::Memory(Mutex::default()),
        })
    }

    /// Open or initialize a dedicated budget directory. All workers must use
    /// the same ceiling. Leave this directory outside writable tool workspaces.
    pub fn open_shared(directory: impl AsRef<Path>, limit_usd: f64) -> Result<Self, String> {
        let mut budget = Self::new(limit_usd)?;
        fs::create_dir_all(directory.as_ref()).map_err(io_error)?;
        let root = directory.as_ref().canonicalize().map_err(io_error)?;
        {
            let guard = lock_file(&root.join("budget.lock")).map_err(io_error)?;
            FileExt::lock(&guard).map_err(io_error)?;
            if !root.join("budget.json").try_exists().map_err(io_error)? {
                if guard.metadata().map_err(io_error)?.len() != 0 {
                    return Err("shared budget ledger is missing".into());
                }
                save(&root, budget.limit, &Ledger::default()).map_err(io_error)?;
            }
            guard.set_len(1).map_err(io_error)?;
            guard.sync_all().map_err(io_error)?;
        }
        budget.storage = Storage::Shared(root);
        budget.try_spent_usd()?;
        Ok(budget)
    }

    fn transaction<T>(
        &self,
        write: bool,
        change: impl FnOnce(&mut Ledger) -> Result<T, String>,
    ) -> Result<T, String> {
        let root = match &self.storage {
            Storage::Memory(state) => {
                let mut guard = state.lock().map_err(|_| "budget unavailable")?;
                return change(&mut guard);
            }
            Storage::Shared(root) => root,
        };
        let guard = lock_file(&root.join("budget.lock")).map_err(io_error)?;
        FileExt::lock(&guard).map_err(io_error)?;
        let file = File::open(root.join("budget.json")).map_err(io_error)?;
        let (schema, limit, mut state): (u32, u64, Ledger) =
            serde_json::from_reader(file).map_err(|err| err.to_string())?;
        if schema != 1 || limit != self.limit {
            return Err("incompatible shared budget or ceiling".into());
        }
        // Validate before touching lease files or rewriting recovered state.
        // A provider overrun can legitimately put spent above the limit.
        if state
            .holds
            .iter()
            .chain(&state.unknown)
            .any(|(&id, &amount)| id == 0 || id > state.sequence || amount > limit)
            || state.holds.keys().any(|id| state.unknown.contains_key(id))
        {
            return Err("inconsistent shared budget reservations".into());
        }
        // A live owner retains a kernel lock until settlement. Crashes release it,
        // but never release the money without an independently verified receipt.
        let mut recovered = false;
        for id in state.holds.keys().copied().collect::<Vec<_>>() {
            let path = lease_path(root, id);
            let file = lock_file(&path).map_err(io_error)?;
            match FileExt::try_lock(&file) {
                Ok(()) => {
                    if let Some(amount) = state.holds.remove(&id) {
                        state.unknown.insert(id, amount);
                    }
                    recovered = true;
                    drop(file);
                    let _ = fs::remove_file(path);
                }
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(e)) => return Err(io_error(e)),
            }
        }
        let result = change(&mut state);
        if recovered || (write && result.is_ok()) {
            save(root, self.limit, &state).map_err(io_error)?;
        }
        result
    }

    /// Atomically reserve the maximum call cost before dispatch.
    pub fn reserve_cost(self: &Arc<Self>, usd: f64) -> Result<CostHold, String> {
        let amount = micros(usd)?;
        let (id, lease) = self.transaction(true, |s| {
            if !s.unknown.is_empty() {
                return Err("reconcile outstanding provider usage before dispatch".into());
            }
            let total = s
                .holds
                .values()
                .try_fold(s.spent, |sum, x| sum.checked_add(*x))
                .and_then(|sum| sum.checked_add(amount))
                .ok_or("cost overflow")?;
            if total > self.limit {
                return Err("run budget exceeded".into());
            }
            let id = s
                .sequence
                .checked_add(1)
                .ok_or("request sequence exhausted")?;
            let lease = if let Storage::Shared(root) = &self.storage {
                let path = lease_path(root, id);
                let file = lock_file(&path).map_err(io_error)?;
                FileExt::try_lock(&file).map_err(|e| e.to_string())?;
                Some(Lease {
                    file: Some(file),
                    path,
                })
            } else {
                None
            };
            s.sequence = id;
            s.holds.insert(id, amount);
            Ok((id, lease))
        })?;
        Ok(CostHold {
            budget: self.clone(),
            observation: crate::observability::measurement::ReservationScope::capture(),
            id,
            lease,
            settled: false,
        })
    }
    /// Read outstanding call IDs and reserved USD, reporting any storage failure.
    pub fn try_pending(&self) -> Result<Vec<(u64, f64)>, String> {
        self.transaction(false, |s| {
            Ok(s.unknown
                .iter()
                .map(|(id, n)| (*id, *n as f64 / 1e6))
                .collect())
        })
    }
    /// Pending operations. Use try_pending for fallible storage.
    pub fn pending(&self) -> Vec<(u64, f64)> {
        self.try_pending().expect("budget unavailable")
    }
    /// Read confirmed spend from the authoritative ledger.
    pub fn try_spent_usd(&self) -> Result<f64, String> {
        self.transaction(false, |s| Ok(s.spent as f64 / 1e6))
    }
    /// Confirmed spend. Use try_spent_usd for fallible storage.
    pub fn spent_usd(&self) -> f64 {
        self.try_spent_usd().expect("budget unavailable")
    }
    /// Reconcile an interrupted or unreported call exactly once.
    pub fn reconcile(&self, id: u64, usd: f64) -> Result<(), String> {
        let amount = micros(usd)?;
        self.transaction(true, |s| {
            s.unknown
                .remove(&id)
                .ok_or("no pending call with this ID")?;
            s.spent = s.spent.saturating_add(amount);
            Ok(())
        })
    }
}

/// A single in-flight reservation. Missing receipts block further attempts.
#[derive(Debug)]
pub struct CostHold {
    budget: Arc<RunBudget>,
    observation: crate::observability::measurement::ReservationScope,
    id: u64,
    lease: Option<Lease>,
    settled: bool,
}
impl CostHold {
    /// Correlation ID for the provider receipt.
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Record actual cost even when the provider overran the reservation.
    pub fn settle(mut self, usd: f64) -> Result<(), String> {
        let amount = micros(usd)?;
        let reserved = self.budget.transaction(true, |s| {
            let reserved = s.holds.remove(&self.id).ok_or("missing reservation")?;
            s.spent = s.spent.saturating_add(amount);
            Ok(reserved)
        })?;
        self.settled = true;
        self.observation.finish(Some(amount));
        if amount > reserved {
            return Err("provider exceeded its reserved cost".into());
        }
        Ok(())
    }
}
impl Drop for CostHold {
    fn drop(&mut self) {
        if !self.settled {
            self.observation.finish(None);
            let _ = self.budget.transaction(true, |s| {
                if let Some(amount) = s.holds.remove(&self.id) {
                    s.unknown.insert(self.id, amount);
                }
                Ok(())
            });
        }
        drop(self.lease.take());
    }
}

pub(super) struct Meter {
    hold: CostHold,
    price: ModelPrice,
    usage: StreamUsageTracker,
    cost: f64,
    finished: bool,
    incomplete: bool,
}
impl Meter {
    pub(super) fn new(hold: CostHold, price: ModelPrice) -> Self {
        Self {
            hold,
            price,
            usage: StreamUsageTracker::default(),
            cost: 0.,
            finished: false,
            incomplete: false,
        }
    }
    pub(super) fn observe(&mut self, chunk: &StreamChunk) {
        self.finished |= chunk.finish_reason.is_some();
        if let Some(u) = &chunk.token_usage {
            self.incomplete |= u.total_tokens > u.prompt_tokens.saturating_add(u.completion_tokens);
            let (input, output, _) =
                self.usage
                    .observe((u.prompt_tokens, u.completion_tokens, u.total_tokens));
            self.cost += self.price.cost_of(input, output);
        }
    }
    pub(super) fn finish(self) -> Result<(), RouterError> {
        let measured = self
            .usage
            .last
            .is_some_and(|(input, output, _)| input != 0 || output != 0);
        if self.finished && !self.incomplete && measured {
            self.hold.settle(self.cost).map_err(RouterError::Internal)?;
        }
        Ok(())
    }
    pub(super) fn complete(self, usage: Option<TokenUsage>) -> Result<(), RouterError> {
        if let UsageStatus::Reported(u) = UsageStatus::from_response(usage, true) {
            // Several adapters deserialize missing counts as an all-zero usage block.
            if (u.prompt_tokens == 0 && u.completion_tokens == 0)
                || u.total_tokens > u.prompt_tokens.saturating_add(u.completion_tokens)
            {
                return Ok(());
            }
            self.hold
                .settle(self.price.cost_of(u.prompt_tokens, u.completion_tokens))
                .map_err(RouterError::Internal)?;
        }
        Ok(())
    }
}
/// Completeness of a model call's usage needed for billing reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsageStatus {
    /// The provider returned usage and the response completed.
    Reported(TokenUsage),
    /// The call completed without usage.
    Unreported,
    /// The response did not complete. Reconcile any received usage before billing.
    Incomplete(Option<TokenUsage>),
}

impl UsageStatus {
    /// Preserve missing usage and distinguish stream completion from transport EOF.
    pub fn from_response(usage: Option<TokenUsage>, completed: bool) -> Self {
        match (completed, usage) {
            (true, Some(usage)) => Self::Reported(usage),
            (true, None) => Self::Unreported,
            (false, usage) => Self::Incomplete(usage),
        }
    }

    /// Usage eligible for normal settlement, including provider cache counters.
    pub fn settleable(&self) -> Option<&TokenUsage> {
        match self {
            Self::Reported(usage) => Some(usage),
            Self::Unreported | Self::Incomplete(_) => None,
        }
    }
}
