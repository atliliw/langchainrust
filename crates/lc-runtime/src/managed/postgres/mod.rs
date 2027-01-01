//! Native PostgreSQL backend for resumable managed tasks.
//!
//! Each transition commits the run, journal and related records together.
//! Pool configuration, including TLS and credentials, belongs to the host.
//! Enable `managed-postgres-tls` and configure certificate verification for
//! remote databases.
use super::{
    prepare_next, valid, Action, Command, Event, Hint, ManagedTask, Next, Permit, PreparedNext,
    Receipt, State, Step, StepStore, COMMAND_BYTES,
};
use crate::{
    evidence::{EvidenceConclusion, EvidenceReport},
    quality::{EvidenceWindow, WaitEvent},
    runs::{RunOutcome, RunService},
};
use lc_agents::durable::{DurablePolicy, RunEvent};
use lc_core::Principal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
pub use sqlx::PgPool;
use sqlx::{postgres::PgRow, Postgres, Row, Transaction};
use std::{sync::Arc, time::Duration};

mod cancellation;
mod control;
mod http;
pub use http::router;
mod migration;
mod operations;
mod projection;
pub use projection::PendingTurn;
mod schedules;
mod worker;

const RUN_ID_BYTES: usize = 96;

type Tx<'a> = Transaction<'a, Postgres>;

/// Failure reported by the PostgreSQL service.
#[derive(Debug, thiserror::Error)]
pub enum PostgresError {
    /// The database rejected a statement or transaction.
    #[error("managed PostgreSQL storage error")]
    Storage(#[from] sqlx::Error),
    /// A stored checkpoint or event could not be decoded.
    #[error("managed PostgreSQL data error")]
    Data(#[from] serde_json::Error),
    /// A required value was missing or invalid.
    #[error("{0}")]
    Input(&'static str),
    /// The caller must reload the run or operation before retrying.
    #[error("{0}")]
    Conflict(&'static str),
    /// A run is absent or belongs to another principal.
    #[error("managed run not found")]
    NotFound,
    /// This worker can no longer mutate the run.
    #[error("managed lease expired or replaced")]
    LostLease,
    /// The host's callback could not proceed.
    #[error("{0}")]
    Task(String),
}

type Result<T> = std::result::Result<T, PostgresError>;

/// Persisted phase of a managed run.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Accepted and ready to claim.
    Queued,
    /// Admitted to a worker with an expiring claim.
    Leased,
    /// A timer, event, human answer or manual hold is outstanding.
    Waiting,
    /// The answer and evidence committed.
    Succeeded,
    /// The step failed without unresolved external operations.
    Failed,
    /// Dispatch was stopped by a control command.
    Cancelled,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Leased => "leased",
            Self::Waiting => "waiting",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "queued" => Ok(Self::Queued),
            "leased" => Ok(Self::Leased),
            "waiting" => Ok(Self::Waiting),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(PostgresError::Conflict("unknown managed phase")),
        }
    }

    fn terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// Authorized run state. Worker checkpoints are intentionally omitted.
#[derive(Debug, Serialize, Deserialize)]
pub struct RunView {
    /// Stable run identity.
    pub run_id: String,
    /// Version required to restore the run.
    pub definition_version: String,
    /// Current phase.
    pub phase: Phase,
    /// Current control revision.
    pub revision: u64,
    /// Revision last observed at a worker boundary.
    pub applied_revision: u64,
    /// Current wait generation.
    pub generation: u64,
    /// The active event or question key, if any.
    pub wait_key: Option<String>,
    /// Other question keys that accept answers at this generation.
    #[serde(default)]
    pub alternate_keys: Vec<String>,
    /// Whether a human answer is pending.
    pub awaiting_answer: bool,
    /// Whether any outstanding operation needs reconciliation.
    pub verifying: bool,
    /// Redacted answer or final error.
    pub outcome: Option<String>,
}

impl RunView {
    /// Build a command against the displayed revision. Keep its ID and body
    /// unchanged when retrying the same submission.
    pub fn command(&self, id: impl Into<String>, action: Action) -> Command {
        Command {
            id: id.into(),
            expected: self.revision,
            action,
        }
    }

    /// Bind a response to the displayed question and generation. The service
    /// checks the revision and deadline again when accepting the command.
    pub fn answer(
        &self,
        id: impl Into<String>,
        key: &str,
        value: Value,
    ) -> std::result::Result<Command, String> {
        if !self.awaiting_answer
            || !(self.wait_key.as_deref() == Some(key)
                || self.alternate_keys.iter().any(|other| other == key))
        {
            return Err("question is not pending in this view".into());
        }
        Ok(self.command(
            id,
            Action::Answer {
                generation: self.generation,
                key: key.into(),
                value,
            },
        ))
    }
}

/// Transactional PostgreSQL service scoped to a namespace and task family.
///
/// Workers must register the same dispatch identity for any shared definition
/// version. Workers only claim runs assigned to their own version.
#[derive(Clone)]
pub struct PostgresService {
    store: PgStore,
    task: Arc<dyn ManagedTask>,
    definition: String,
    worker: String,
    policy: Arc<DurablePolicy>,
    lease: Duration,
}

#[derive(Clone)]
pub(super) struct PgStore {
    pool: PgPool,
    namespace: String,
    family: String,
}

#[derive(Debug)]
struct Lease {
    worker: String,
    until: i64,
}

struct Run {
    id: String,
    tenant: String,
    actor: String,
    definition: String,
    input: String,
    phase: Phase,
    state: State,
    fence: i64,
    next_seq: i64,
    lease: Option<Lease>,
    outcome: Option<String>,
}

fn decode_state(raw: &str) -> serde_json::Result<State> {
    let mut state: State = serde_json::from_str(raw)?;
    // PostgreSQL latches and clears the question key together with its value.
    // The key distinguishes an explicit JSON null from an unanswered wait,
    // including rows written before this decoder was introduced.
    if state.answer_key.is_some() && state.answer.is_none() {
        state.answer = Some(Value::Null);
    }
    Ok(state)
}

fn decode(row: &PgRow) -> Result<Run> {
    let worker: Option<String> = row.try_get("worker")?;
    let until: Option<i64> = row.try_get("lease_until")?;
    Ok(Run {
        id: row.try_get("run_id")?,
        tenant: row.try_get("tenant")?,
        actor: row.try_get("actor")?,
        definition: row.try_get("definition")?,
        input: row.try_get("input")?,
        phase: Phase::parse(row.try_get("phase")?)?,
        state: decode_state(row.try_get("state")?)?,
        fence: row.try_get("fence")?,
        next_seq: row.try_get("next_seq")?,
        lease: worker
            .zip(until)
            .map(|(worker, until)| Lease { worker, until }),
        outcome: row.try_get("outcome")?,
    })
}

fn owner(run: &Run, who: &Principal) -> Result<()> {
    if who.tenant_id == run.tenant && who.subject == run.actor {
        Ok(())
    } else {
        Err(PostgresError::NotFound)
    }
}

async fn db_now(tx: &mut Tx<'_>) -> Result<i64> {
    Ok(
        sqlx::query_scalar("SELECT (extract(epoch FROM clock_timestamp()) * 1000)::BIGINT")
            .fetch_one(&mut **tx)
            .await?,
    )
}

fn lease_matches(run: &Run, fence: u64, worker: Option<&str>, at: i64) -> bool {
    run.phase == Phase::Leased
        && u64::try_from(run.fence) == Ok(fence)
        && run
            .lease
            .as_ref()
            .is_some_and(|lease| lease.until > at && worker.is_none_or(|name| name == lease.worker))
}

fn wait_deadline(state: &State, now: u64) -> bool {
    state
        .wait
        .as_ref()
        .and_then(|w| w.deadline)
        .is_some_and(|due| due <= now)
}

fn wake_at(state: &State, now: i64) -> Option<i64> {
    if state.held || !state.waiting {
        return None;
    }
    if state.answer.is_some() || state.signalled {
        return Some(now);
    }
    state
        .wait
        .as_ref()
        .and_then(|w| w.due.into_iter().chain(w.deadline).min())
        .and_then(|at| i64::try_from(at).ok())
}

fn number(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| PostgresError::Input("managed value exceeds signed storage"))
}

fn new_worker_id() -> Result<String> {
    use std::fmt::Write as _;
    let mut random = [0; 16];
    getrandom::fill(&mut random)
        .map_err(|_| PostgresError::Input("worker identity unavailable"))?;
    let mut id = String::with_capacity(32);
    for byte in random {
        write!(id, "{byte:02x}").map_err(|_| PostgresError::Input("invalid worker identity"))?;
    }
    Ok(id)
}

fn diagnostic(name: &str, payload: Value) -> Event {
    Event::Custom {
        name: name.into(),
        payload,
    }
}

impl PgStore {
    pub(super) async fn observation_time(&self) -> Result<u64> {
        let mut tx = self.pool.begin().await?;
        let at = db_now(&mut tx).await?;
        tx.commit().await?;
        Ok(at as u64)
    }

    async fn lock(&self, tx: &mut Tx<'_>, id: &str) -> Result<Run> {
        let row = sqlx::query(
            "SELECT * FROM lc_managed_runs
            WHERE namespace=$1 AND family=$2 AND run_id=$3 FOR UPDATE",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(id)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or(PostgresError::NotFound)?;
        decode(&row)
    }

    async fn event(
        &self,
        tx: &mut Tx<'_>,
        run: &mut Run,
        at: i64,
        kind: Event,
        scheduling: bool,
    ) -> Result<()> {
        let seq = run.next_seq;
        run.next_seq = seq
            .checked_add(1)
            .ok_or(PostgresError::Conflict("journal sequence exhausted"))?;
        let row = RunEvent {
            run_id: run.id.clone(),
            root_run_id: run.id.clone(),
            parent_run_id: None,
            seq: seq as u64,
            at_ms: at as u64,
            event: kind,
        };
        sqlx::query(
            "INSERT INTO lc_managed_events(namespace,family,run_id,seq,scheduling,data)
             VALUES ($1,$2,$3,$4,$5,$6)",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(&run.id)
        .bind(seq)
        .bind(scheduling)
        .bind(serde_json::to_string(&row)?)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }

    async fn save(&self, tx: &mut Tx<'_>, run: &Run, at: i64) -> Result<()> {
        let (worker, until) = run.lease.as_ref().map_or((None, None), |lease| {
            (Some(lease.worker.as_str()), Some(lease.until))
        });
        let wake = if run.phase == Phase::Waiting {
            wake_at(&run.state, at)
        } else {
            None
        };
        let state = serde_json::to_string(&run.state)?;
        if state.len() > super::STATE_BYTES {
            return Err(PostgresError::Input("managed state exceeds the byte limit"));
        }
        sqlx::query(
            "UPDATE lc_managed_runs SET definition=$4, phase=$5, wake_ms=$6,
             lease_until=$7, worker=$8, fence=$9, next_seq=$10, state=$11, outcome=$12,
             enqueued_at=CASE WHEN phase<>$5 AND $5='queued' THEN $13 ELSE enqueued_at END
             WHERE namespace=$1 AND family=$2 AND run_id=$3",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(&run.id)
        .bind(&run.definition)
        .bind(run.phase.name())
        .bind(wake)
        .bind(until)
        .bind(worker)
        .bind(run.fence)
        .bind(run.next_seq)
        .bind(state)
        .bind(&run.outcome)
        .bind(at)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }

    async fn archive_timeline(&self, tx: &mut Tx<'_>, run: &mut Run) -> Result<()> {
        if let Some(timeline) = run.state.timeline.take() {
            sqlx::query(
                "INSERT INTO lc_managed_timelines(namespace,family,run_id,generation,data)
                VALUES ($1,$2,$3,$4,$5)",
            )
            .bind(&self.namespace)
            .bind(&self.family)
            .bind(&run.id)
            .bind(number(run.state.generation)?)
            .bind(serde_json::to_string(&timeline)?)
            .execute(&mut **tx)
            .await?;
        }
        Ok(())
    }

    async fn unresolved(&self, tx: &mut Tx<'_>, id: &str) -> Result<Vec<String>> {
        Ok(sqlx::query_scalar(
            "SELECT key FROM lc_managed_operations
            WHERE namespace=$1 AND family=$2 AND run_id=$3 AND receipt IS NULL ORDER BY key",
        )
        .bind(&self.namespace)
        .bind(&self.family)
        .bind(id)
        .fetch_all(&mut **tx)
        .await?)
    }
}
