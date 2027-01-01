//! Opt-in, single-host durable tasks. Use a dedicated SQLite file for workers
//! running the same task implementation. No network call holds a transaction.
pub use crate::quality::{EvidenceWindow, RecoveredContext, WaitEvent, WaitTimeline};
use crate::runs::RunRunner;
pub use crate::runs::{RunError, RunOutcome, RunService};
use async_trait::async_trait;
use hmac::{Hmac, Mac};
use lc_agents::durable::{RunEvent, RunEventKind as Event, SqliteRunJournal, SqliteRunScheduler};
pub use lc_core::Principal;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub mod backend;
/// Claude Code integration for managed runs.
pub mod claude_code;
mod client_view;
pub mod correction;
mod definition_migration;
mod inbox_page;
#[cfg(feature = "managed-postgres")]
pub mod postgres;
mod schedules;
pub use schedules::{DailyRecurrence, MissedRuns, Schedule, ScheduleSpec};

type Db<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn valid(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 256 && !s.chars().any(char::is_control)
}

/// A resumable step implementation. Treat callbacks as hints; recheck the source.
#[async_trait]
pub trait ManagedTask: Send + Sync + 'static {
    /// Optional immutable contract binding all workers sharing a database.
    /// Return a stable digest, never raw credentials or sensitive arguments.
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        Ok(None)
    }
    /// Optional stable digest identifying the authorized session projection sink.
    /// A value enables durable post-commit delivery on PostgreSQL.
    fn projection_target(&self) -> Option<String> {
        None
    }
    /// Reject unsupported controls before accepting a new revision.
    fn validate_action(&self, _action: &Action) -> Result<(), String> {
        Ok(())
    }
    /// Send a single best-effort cancellation after the local terminal commit.
    async fn cancel_remote(&self, _run_id: &str, _tenant: Option<&str>) -> Result<String, String> {
        Ok("local-only".into())
    }
    /// Reconcile with reads; send only if durable state proves no prior attempt.
    async fn reconcile_cancel(
        &self,
        _run_id: &str,
        _tenant: Option<&str>,
    ) -> Result<String, String> {
        Ok("unknown".into())
    }
    /// Restore trusted context before each continuation. Hosts that persist
    /// handoffs should use Step::recover to validate the journal and artifacts.
    async fn recover_context(
        &self,
        _step: &Step,
    ) -> Result<Option<crate::quality::RecoveredContext>, String> {
        Ok(None)
    }
    /// Obtain evidence outside the transaction. Configured windows are
    /// rechecked at commit. Tasks without business criteria need no window.
    async fn completion_evidence(
        &self,
        _step: &Step,
        _output: &str,
    ) -> Result<Option<crate::quality::EvidenceWindow>, String> {
        Ok(None)
    }
    /// Evaluate a candidate before publication. A correction may return a durable wait.
    async fn assess_candidate(
        &self,
        step: &Step,
        output: String,
    ) -> Result<(Next, Option<crate::quality::EvidenceWindow>), String> {
        let evidence = self.completion_evidence(step, &output).await?;
        Ok((Next::Done(output), evidence))
    }
    /// Perform one step, never sleep to wait for another system.
    async fn step(&self, ctx: Step) -> Result<Next, String>;
}

// A synchronous host validator may wait for another command or connection.
// Keep it off the runtime workers that must complete those operations.
async fn validate_control(task: Arc<dyn ManagedTask>, action: Action) -> Result<(), String> {
    tokio::task::spawn_blocking(move || task.validate_action(&action))
        .await
        .map_err(|_| "managed control validation interrupted".to_owned())?
}

/// Result of one step.
pub enum Next {
    /// Commit an answer for the current control revision.
    Done(String),
    /// Persist a checkpoint and release the worker.
    Wait(Wait),
}
/// Durable condition. Source and key identify a notification or question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wait {
    /// Other questions answerable at this revision, in any order.
    #[serde(default)]
    pub alternate_keys: Vec<String>,
    /// Event key or question identifier.
    pub key: String,
    /// None for human input or a timer.
    pub source: Option<String>,
    /// Absolute earliest timer wake.
    pub due: Option<u64>,
    /// Absolute final deadline in Unix milliseconds.
    pub deadline: Option<u64>,
    /// Application-owned recoverable state.
    pub checkpoint: Value,
}
impl Wait {
    /// Wait for an authorized human answer.
    pub fn question(key: impl Into<String>, checkpoint: Value) -> Self {
        Self {
            key: key.into(),
            alternate_keys: Vec::new(),
            source: None,
            due: None,
            deadline: None,
            checkpoint,
        }
    }
    /// Schedule a check without holding the worker.
    pub fn timer(delay_ms: u64, checkpoint: Value) -> Self {
        Self {
            due: Some(now().saturating_add(delay_ms)),
            ..Self::question("timer", checkpoint)
        }
    }
    /// Accept a hint from a named service, with a fallback timer.
    pub fn event(
        source: impl Into<String>,
        key: impl Into<String>,
        fallback_ms: u64,
        checkpoint: Value,
    ) -> Self {
        Self {
            source: Some(source.into()),
            key: key.into(),
            ..Self::timer(fallback_ms, checkpoint)
        }
    }
    /// Set an absolute deadline.
    pub fn until(mut self, deadline: u64) -> Self {
        self.deadline = Some(deadline);
        self
    }
}
/// Application view of an execution attempt.
#[derive(Clone)]
pub struct Step {
    /// Validated continuation context, shared by stream and invoke.
    pub recovered: Option<crate::quality::RecoveredContext>,
    /// Last journal event before admitting this step.
    pub journal_seq: u64,
    // Last non-scheduling event. Only a contiguous suffix of claims and
    // automatic wakes may extend a saved journal snapshot during admission.
    recovery_floor: u64,
    /// Persistent identifier.
    pub run_id: String,
    /// Verified owner tenant if present.
    pub tenant: Option<String>,
    /// Initial request.
    pub input: String,
    /// Control revision at dispatch.
    pub version: u64,
    /// Next wait generation (use for early callbacks).
    pub generation: u64,
    /// Last durable step state.
    pub checkpoint: Value,
    /// Latest active instructions.
    pub instructions: Vec<String>,
    /// Answer to the preceding question. Explicit JSON null is Some(Value::Null).
    pub answer: Option<Value>,
    /// Exact question answered by this input.
    pub answer_key: Option<String>,
    /// Deadline reached. Verify before deciding whether to continue.
    pub expired: bool,
    store: StepStore,
    fence: u64,
    binding: StepBinding,
}
// An application can adjust its step input, but not the authority carried by a
// dispatch token. Fence numbers are per run, so they are not sufficient alone.
#[derive(Clone)]
struct StepBinding {
    run: String,
    tenant: Option<String>,
    revision: u64,
    generation: u64,
    journal_seq: u64,
}

#[derive(Clone)]
enum StepStore {
    External(Arc<dyn backend::Attempt>),
    Sqlite(Store),
    #[cfg(feature = "managed-postgres")]
    Postgres(postgres::PgStore),
}

impl StepStore {
    async fn tx<T: Send + 'static>(
        &self,
        request: impl FnOnce(&Connection) -> Db<T> + Send + 'static,
    ) -> Result<T, String> {
        match self {
            Self::Sqlite(store) => store.tx(request).await,
            Self::External(_) => Err("SQLite transaction on a custom backend".into()),
            #[cfg(feature = "managed-postgres")]
            Self::Postgres(_) => Err("managed operation lacks a PostgreSQL implementation".into()),
        }
    }
}

/// Durable result of reserving an external operation.
#[derive(Debug, PartialEq, Eq)]
pub enum Permit {
    /// First reservation. Send with this stable operation ID.
    Send,
    /// Prior attempt may have sent it. Query the destination before proceeding.
    Unknown,
    /// Previously confirmed receipt.
    Confirmed(Value),
}
/// Control action, independent of any external operation's actual outcome.
#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    /// Add an instruction, without granting permissions.
    Append {
        /// Instruction text.
        text: String,
    },
    /// Replace earlier instructions.
    Revise {
        /// Current goal.
        text: String,
    },
    /// Answer a specific outstanding question at its current revision.
    Answer {
        /// Waiting generation from the view that displayed this question.
        generation: u64,
        /// Question identity.
        key: String,
        /// Application input.
        value: Value,
    },
    /// Block new dispatch until explicitly continued.
    Pause,
    /// Remove a manual hold; does not bypass the original wait.
    Continue,
    /// Stop local dispatch.
    Cancel,
}
/// Optimistic, idempotent command.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Command {
    /// Unique within the run.
    pub id: String,
    /// Expected control revision.
    pub expected: u64,
    /// Requested transition.
    pub action: Action,
}
impl Command {
    // Use the same admission envelope in both native stores and custom workers.
    // Reject oversized and unreadable nested answers before changing a revision.
    fn validated_body(&self) -> Result<Vec<u8>, &'static str> {
        if !valid(&self.id) {
            return Err("invalid managed command");
        }
        match &self.action {
            Action::Append { text } | Action::Revise { text } if text.trim().is_empty() => {
                return Err("empty instruction")
            }
            Action::Answer { key, .. } if !valid(key) => return Err("invalid question key"),
            _ => {}
        }
        let bytes = serde_json::to_vec(self).map_err(|_| "invalid managed command")?;
        if bytes.len() > COMMAND_BYTES {
            return Err("invalid or oversize command");
        }
        if matches!(self.action, Action::Answer { .. }) {
            serde_json::from_slice::<Command>(&bytes).map_err(|_| "unreadable answer")?;
        }
        Ok(bytes)
    }
}
/// Acknowledgement of durable acceptance.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Receipt {
    /// Caller-provided ID.
    pub id: String,
    /// Committed revision.
    pub version: u64,
    /// True if an attempt was leased or an operation was awaiting confirmation.
    pub in_flight: bool,
    /// Whether the command took effect at a worker boundary.
    pub status: String,
}

impl Receipt {
    // Explicit dispositions survive later revisions and cancellation.
    fn at_boundary(mut self, applied: u64, cancelled: bool) -> Self {
        if self.status == "accepted" {
            if self.version <= applied {
                self.status = "observed".into();
            } else if cancelled {
                self.status = "cancelled".into();
            }
        }
        self
    }
}
#[derive(Default, Serialize, Deserialize)]
struct State {
    // Reserve callback generations on dispatch, not on successful completion.
    // Abandoned lease attempts must never donate early callbacks to a retry.
    #[serde(default)]
    dispatched: u64,
    #[serde(default)]
    answer_id: Option<String>,
    #[serde(default)]
    answer_key: Option<String>,
    #[serde(default)]
    verifying: bool,
    #[serde(default)]
    timeline: Option<WaitTimeline>,
    #[serde(default)]
    signalled: bool,
    version: u64,
    applied: u64,
    generation: u64,
    held: bool,
    waiting: bool,
    wait: Option<Wait>,
    answer: Option<Value>,
    instructions: Vec<String>,
    expired: bool,
}
impl State {
    fn accepts_answer(&self, generation: u64, key: &str, at: u64) -> bool {
        self.waiting
            && self.generation == generation
            && self.answer.is_none()
            && self.wait.as_ref().is_some_and(|w| {
                w.source.is_none()
                    && w.due.is_none()
                    && (w.key == key || w.alternate_keys.iter().any(|other| other == key))
                    && w.deadline.is_none_or(|deadline| deadline > at)
            })
    }
}
/// Redacted control state. Contains no checkpoint body or credentials.
#[derive(Debug, Serialize, Deserialize)]
pub struct View {
    /// Current accepted revision.
    pub version: u64,
    /// Last revision observed by the worker.
    pub applied: u64,
    /// Last registered wait generation.
    pub generation: u64,
    /// Manual hold.
    pub held: bool,
    /// A signal or answer is latched while the worker is on hold.
    #[serde(default)]
    pub input_ready: bool,
    /// A managed question still requires a user response.
    #[serde(default)]
    pub awaiting_answer: bool,
    /// An attempted completion was blocked by unresolved external effects.
    #[serde(default)]
    pub verifying: bool,
    /// Logical operation keys with unconfirmed outcomes.
    #[serde(default)]
    pub unresolved_operations: Vec<String>,
    /// Queue state.
    pub status: String,
    /// Pending event or question.
    pub key: Option<String>,
    /// Additional outstanding question keys at this generation.
    #[serde(default)]
    pub alternate_keys: Vec<String>,
    /// Earliest scheduled check, if any.
    pub due: Option<u64>,
    /// Recent commands, newest first.
    pub receipts: Vec<Receipt>,
    /// Independent remote cancellation state, if locally cancelled.
    pub remote_cancel: Option<String>,
}
/// Suggested next step for an authorized operator. Submit controls against
/// the displayed revision and check the result before acting again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RecoveryAction {
    /// Let the active worker or scheduled wake make progress.
    Observe,
    /// Check independent evidence for the outstanding keys. Never resend on uncertainty.
    VerifyOperations,
    /// Submit a reply using the displayed question key and generation.
    Answer,
    /// Explicitly continue if authorized to release this hold.
    Continue,
    /// Inspect the outcome and any remote cancellation status.
    Terminal,
}
impl View {
    /// Choose a safe action without parsing errors. Even cancelled runs may
    /// still have external operations requiring independent verification.
    pub fn recovery_action(&self) -> RecoveryAction {
        if matches!(self.status.as_str(), "leased" | "queued") {
            RecoveryAction::Observe
        } else if !self.unresolved_operations.is_empty() {
            RecoveryAction::VerifyOperations
        } else if matches!(self.status.as_str(), "completed" | "cancelled") {
            RecoveryAction::Terminal
        } else if self.awaiting_answer {
            RecoveryAction::Answer
        } else if self.held {
            RecoveryAction::Continue
        } else {
            RecoveryAction::Observe
        }
    }

    /// Build a command against the displayed revision. Keep its ID and body
    /// unchanged when retrying the same submission.
    pub fn command(&self, id: impl Into<String>, action: Action) -> Command {
        Command {
            id: id.into(),
            expected: self.version,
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
            || !(self.key.as_deref() == Some(key)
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
#[derive(Clone)]
pub(crate) struct Store(
    PathBuf,
    Arc<dyn ManagedTask>,
    Arc<std::sync::RwLock<Arc<lc_agents::durable::DurablePolicy>>>,
    Arc<crate::metrics::Metrics>,
    Option<String>,
);
impl Store {
    pub(crate) fn set_policy(&self, policy: Arc<lc_agents::durable::DurablePolicy>) {
        *self.2.write().unwrap_or_else(|e| e.into_inner()) = policy;
    }
}
impl Store {
    async fn tx<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Connection) -> Db<T> + Send + 'static,
    ) -> Result<T, String> {
        let path = self.0.clone();
        tokio::task::spawn_blocking(move || -> Db<T> {
            let mut db = Connection::open(path)?;
            db.busy_timeout(Duration::from_secs(5))?;
            let t = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let value = f(&t)?;
            t.commit()?;
            Ok(value)
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
    }
}
fn state(db: &Connection, id: &str) -> Db<State> {
    let body: Option<String> = db
        .query_row("SELECT data FROM managed_state WHERE run=?", [id], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(match body {
        Some(body) => {
            let mut state: State = serde_json::from_str(&body)?;
            // Option<Value> maps both None and Some(Null) to JSON null.
            // The durable command ID and key are latched atomically with the
            // answer and cleared together, including in pre-upgrade records.
            if state.answer_id.is_some() && state.answer_key.is_some() && state.answer.is_none() {
                state.answer = Some(Value::Null);
            }
            state
        }
        None => State::default(),
    })
}
const STATE_BYTES: usize = 2 * 1024 * 1024;
const COMMAND_BYTES: usize = 64 * 1024;
// User data must leave space for claim, notification, control and verification
// markers. A full checkpoint must never prevent recording the recovery hold.
const TRANSITION_BYTES: usize = 4096;

fn save(db: &Connection, id: &str, s: &State) -> Db<()> {
    save_reserved(db, id, s, 0)
}

fn save_reserved(db: &Connection, id: &str, s: &State, reserve: usize) -> Db<()> {
    let wait = s.wait.as_ref().filter(|_| s.waiting && !s.held);
    let due = wait.and_then(|w| w.due.into_iter().chain(w.deadline).min());
    let data = serde_json::to_string(s)?;
    if data.len() > STATE_BYTES - reserve {
        return Err("checkpoint/control state exceeds 2 MiB".into());
    }
    // A directly constructed answer may exceed the JSON decoder's nesting
    // limit even when its serialized size fits. Reject the command atomically.
    if s.answer.is_some() && reserve > 0 {
        serde_json::from_str::<State>(&data).map_err(|_| "unreadable answer")?;
    }
    db.execute("INSERT INTO managed_state(run,data,due) VALUES(?,?,?) ON CONFLICT(run) DO UPDATE SET data=excluded.data,due=excluded.due",params![id,data,due])?;
    Ok(())
}
fn status(db: &Connection, id: &str) -> Db<String> {
    Ok(db.query_row(
        "SELECT status FROM managed_run_queue WHERE run_id=?",
        [id],
        |r| r.get(0),
    )?)
}
fn event(db: &Connection, id: &str, kind: Event) -> Db<()> {
    let (seq,root,parent):(u64,String,Option<String>)=db.query_row("SELECT seq+1,root_run_id,parent_run_id FROM run_events WHERE run_id=? ORDER BY seq DESC LIMIT 1",[id],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?))).optional()?.unwrap_or((0,id.into(),None));
    let e = RunEvent {
        run_id: id.into(),
        root_run_id: root,
        parent_run_id: parent,
        seq,
        at_ms: now(),
        event: kind,
    };
    db.execute("INSERT INTO run_events(run_id,seq,at_ms,root_run_id,parent_run_id,data) VALUES(?,?,?,?,?,?)",params![id,seq,e.at_ms,e.root_run_id,e.parent_run_id,serde_json::to_string(&e)?])?;
    Ok(())
}
fn admit_queue(
    db: &Connection,
    id: &str,
    input: &str,
    context: Option<&str>,
    version: Option<&str>,
    at: u64,
) -> Db<()> {
    event(
        db,
        id,
        Event::Custom {
            name: "managed_admitted".into(),
            payload: serde_json::json!({"definition_version": version}),
        },
    )?;
    db.execute(
        "INSERT INTO managed_run_queue(run_id,input,enqueued_at_ms,status,context,definition_version)
         VALUES(?1,?2,?3,'queued',?4,?5)",
        params![id, input, at, context, version],
    )?;
    Ok(())
}

fn transition(db: &Connection, id: &str, to: &str) -> Db<()> {
    db.execute(
        "UPDATE managed_run_queue SET status=?1,worker=NULL,expires_at_ms=NULL,
        enqueued_at_ms=CASE WHEN ?1='queued' THEN ?3 ELSE enqueued_at_ms END WHERE run_id=?2",
        params![to, id, now()],
    )?;
    Ok(())
}
fn owned(db: &Connection, id: &str, fence: u64) -> Db<()> {
    if !db.query_row("SELECT EXISTS(SELECT 1 FROM managed_run_queue WHERE run_id=? AND fence=? AND status='leased' AND expires_at_ms>?)",params![id,fence,now()],|r|r.get::<_,bool>(0))?{return Err("lease expired or revoked".into())}
    Ok(())
}
fn milestone(s: &mut State, event: WaitEvent) {
    if let Some(t) = &mut s.timeline {
        let at = now().max(t.events.last().map_or(0, |x| x.0));
        t.events.push((at, None, event));
    }
}
fn past_deadline(s: &State) -> bool {
    s.wait
        .as_ref()
        .and_then(|w| w.deadline)
        .is_some_and(|t| t <= now())
}
fn check(db: &Connection, id: &str, s: &mut State) -> Db<()> {
    check_at(db, id, s, now())
}

// Sample the wall clock once for the entire transition. A clock jump
// between inbox lookups cannot change the verdict for the same delivery.
fn check_at(db: &Connection, id: &str, s: &mut State, at_ms: u64) -> Db<()> {
    if status(db, id)? != "paused" {
        return Ok(());
    }
    if let Some(w) = s.wait.as_ref().filter(|_| s.waiting) {
        let expired = w.deadline.is_some_and(|n| n <= at_ms);
        let hint=db.query_row("SELECT EXISTS(SELECT 1 FROM managed_inbox WHERE run=? AND generation=? AND source=? AND key=? AND expires>?)",params![id,s.generation,w.source,w.key,at_ms],|r|r.get::<_,bool>(0))?;
        let due = w.due;
        if hint && !s.signalled {
            let source_time:Option<u64>=db.query_row(
                "SELECT source_ms FROM managed_inbox WHERE run=? AND generation=? AND source=? AND key=? AND expires>? ORDER BY rowid LIMIT 1",
                params![id,s.generation,w.source,w.key,at_ms],|r|r.get(0)).optional()?.flatten();
            milestone(s, WaitEvent::Notification);
            if let Some(last) = s.timeline.as_mut().and_then(|t| t.events.last_mut()) {
                last.1 = source_time;
            }
            s.signalled = true;
        }
        if !expired && !s.signalled && s.answer.is_none() && due.is_none_or(|t| t > at_ms) {
            return Ok(());
        }
        if s.timeline
            .as_ref()
            .is_some_and(|t| !t.events.iter().any(|e| e.2 == WaitEvent::Ready))
        {
            // Timers may mature while scheduling is manually suspended.
            // Use the actual due instant, not the time of the resume command.
            let due_at = due
                .into_iter()
                .chain(s.wait.as_ref().and_then(|w| w.deadline))
                .min();
            if let (Some(t), Some(d)) = (&mut s.timeline, due_at.filter(|d| *d <= at_ms)) {
                let at = t.events.first().map_or(d, |e| e.0.max(d));
                let index = t.events.partition_point(|e| e.0 <= at);
                t.events.insert(index, (at, None, WaitEvent::Ready));
            } else {
                milestone(s, WaitEvent::Ready);
            }
        }
        if s.held {
            return Ok(());
        }
        s.signalled = false;
        s.expired = expired;
        s.waiting = false;
        db.execute(
            "DELETE FROM managed_inbox WHERE run=? AND generation<=?",
            params![id, s.generation],
        )?;
    }
    if s.held {
        return Ok(());
    }
    event(
        db,
        id,
        Event::RunResumed {
            reason: format!("condition satisfied at generation {}", s.generation),
        },
    )?;
    transition(db, id, "queued")?;
    Ok(())
}
impl Store {
    pub(crate) async fn completion_report(
        &self,
        run: &str,
    ) -> Result<Option<crate::evidence::EvidenceReport>, String> {
        let run = run.to_owned();
        self.tx(move |db| {
            let data: Option<String> = db
                .query_row(
                    "SELECT data FROM managed_reports WHERE run=?",
                    [&run],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(data.map(|v| serde_json::from_str(&v)).transpose()?)
        })
        .await
    }

    pub(crate) async fn trace_with_waits(
        &self,
        mut view: crate::trace::TraceView,
    ) -> Result<crate::trace::TraceView, String> {
        // Trace assembly may scan many generations. Never hold the
        // immediate writer transaction while reading or sorting the trace.
        let path = self.0.clone();
        tokio::task::spawn_blocking(move || -> Db<_> {
            let db = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            db.busy_timeout(Duration::from_secs(5))?;
            let mut query =
                db.prepare("SELECT data FROM managed_timelines WHERE run=? ORDER BY generation")?;
            let mut rows = query.query([&view.run_id])?;
            while let Some(row) = rows.next()? {
                let timeline: WaitTimeline = serde_json::from_str(row.get_ref(0)?.as_str()?)?;
                timeline.extend_trace(&mut view)?;
            }
            view.entries.sort_by_key(|e| e.at_ms.unwrap_or(u64::MAX));
            Ok(view)
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
    }

    pub(crate) async fn wake(&self, multi_tenant: bool) -> Result<bool, String> {
        let version = self.4.clone();
        self.tx(move |db|{
            let at = now();
            let mut q=db.prepare("SELECT run FROM managed_state WHERE due<=? ORDER BY due,run LIMIT 64")?;
            let ids=q.query_map([at],|r|r.get::<_,String>(0))?.collect::<Result<Vec<_>,_>>()?;
            for id in ids{
                let mut s=state(db,&id)?;
                check(db,&id,&mut s)?;
                save(db,&id,&s)?;
            }
            db.execute("DELETE FROM managed_inbox WHERE rowid IN (SELECT rowid FROM managed_inbox WHERE expires<=? LIMIT 128)",[now()])?;
            schedules::admit(db, version.as_deref(), multi_tenant, at)?;
            Ok(db.query_row(
                "SELECT EXISTS(SELECT 1 FROM managed_cancel c JOIN managed_run_queue q ON q.run_id=c.run
                  WHERE c.due<=?1 AND q.definition_version IS ?2)",
                params![at, version],
                |row| row.get(0),
            )?)
        }).await
    }
    /// Admit queue and ownership records in the same database transaction.
    pub(crate) async fn enqueue_owned(
        &self,
        id: String,
        input: String,
        context: Option<String>,
        owner: Option<lc_core::RunOwnership>,
    ) -> Result<(), RunError> {
        use crate::identity::{
            ownership_from_events, ownership_payload, RUN_OWNERSHIP_ABORTED_EVENT,
            RUN_OWNERSHIP_EVENT,
        };
        if !lc_agents::durable::is_valid_run_id(&id) {
            return Err(RunError::Scheduler(format!("invalid run id: {id:?}")));
        }
        if owner
            .as_ref()
            .is_some_and(|o| o.tenant_id.trim().is_empty() || o.owner.trim().is_empty())
        {
            return Err(RunError::Configuration(
                "tenant_id and owner must not be empty".into(),
            ));
        }
        let version = self.4.clone();
        self.tx(move |db| {
            let mut query = db.prepare("SELECT data FROM run_events WHERE run_id=? ORDER BY seq")?;
            let events = query
                .query_map([&id], |row| row.get::<_, String>(0))?
                .map(|row| -> Db<_> { Ok(serde_json::from_str::<RunEvent>(&row?)?) })
                .collect::<Db<Vec<_>>>()?;
            let existing = ownership_from_events(&events);
            let already_queued: bool = db.query_row(
                "SELECT EXISTS(SELECT 1 FROM managed_run_queue WHERE run_id=?)",
                [&id], |row| row.get(0),
            )?;
            let stateful = events.iter().any(|e| !matches!(
                &e.event,
                Event::Custom {name, ..} if name == RUN_OWNERSHIP_EVENT || name == RUN_OWNERSHIP_ABORTED_EVENT)
            );
            if existing.as_ref().is_some_and(|e| Some(e) != owner.as_ref()) {
                return Ok(Err(RunError::Forbidden(format!("run '{id}' is owned by another principal"))));
            }
            if existing.is_none() && owner.is_some() && (already_queued || stateful) {
                return Ok(Err(RunError::Forbidden(format!("run '{id}' has no persisted owner (legacy)"))));
            }
            // A journal added by a legacy writer does not grant execution
            // authority inside a managed database, even with an explicit ID.
            if already_queued || stateful {
                return Ok(Err(RunError::Duplicate(id)));
            }
            if let (Some(owner), None) = (owner, existing) {
                event(db, &id, Event::Custom {
                    name: RUN_OWNERSHIP_EVENT.into(),
                    payload: ownership_payload(&owner),
                })?;
            }
            admit_queue(db, &id, &input, context.as_deref(), version.as_deref(), now())?;
            Ok(Ok(()))
        }).await.map_err(RunError::Scheduler)?
    }
}

impl RunService {
    // Convenience controls target the current revision atomically. They must
    // use the same transactional ownership fence as a versioned command.
    pub(crate) async fn managed_control(
        &self,
        id: &str,
        who: Option<&Principal>,
        action: Action,
    ) -> Result<(), RunError> {
        let store = self.managed_store()?;
        let cancelling = matches!(action, Action::Cancel);
        let (version, replay) = self
            .control_tx(id, who, move |db, id| {
                Ok((
                    read_definition_version(db, id)?,
                    cancelling && status(db, id)? == "cancelled",
                ))
            })
            .await?;
        if version != store.4 {
            return Err(RunError::Configuration(
                "control requires this run's definition version".into(),
            ));
        }
        if replay {
            return Ok(());
        }
        validate_control(store.1.clone(), action.clone())
            .await
            .map_err(RunError::Configuration)?;
        self.control_tx(id, who, move |db, id| {
            if read_definition_version(db, id)? != version {
                return Err("control requires this run's definition version".into());
            }
            // A concurrent cancellation may have committed during validation.
            // Keep its receipt and remote-cancel claim intact.
            if cancelling && status(db, id)? == "cancelled" {
                return Ok(());
            }
            let s = state(db, id)?;
            apply(
                db,
                id,
                Command {
                    id: format!("internal-{}", s.version),
                    expected: s.version,
                    action,
                },
            )?;
            Ok(())
        })
        .await
    }
}

fn discard_answer(db: &Connection, id: &str, s: &mut State, status: &str) -> Db<()> {
    s.answer = None;
    s.answer_key = None;
    if let Some(command) = s.answer_id.take() {
        db.execute("UPDATE managed_commands SET receipt=json_set(receipt,'$.status',?) WHERE run=? AND id=? AND version>?",params![status,id,command,s.applied])?;
    }
    Ok(())
}
fn unresolved(db: &Connection, id: &str) -> Db<Vec<String>> {
    let mut q =
        db.prepare("SELECT key FROM managed_ops WHERE run=? AND receipt IS NULL ORDER BY key")?;
    let keys = q.query_map([id], |r| r.get(0))?.collect::<Result<_, _>>()?;
    Ok(keys)
}
// A durable receipt must be readable by the worker that takes over.
fn encode_receipt(key: &str, receipt: &Value) -> Result<String, &'static str> {
    if !valid(key) || receipt.is_null() {
        return Err("invalid operation key or missing receipt");
    }
    let encoded = serde_json::to_string(receipt).map_err(|_| "invalid operation receipt")?;
    if encoded.len() > 1_048_576 {
        return Err("oversized operation receipt");
    }
    serde_json::from_str::<Value>(&encoded).map_err(|_| "unreadable operation receipt")?;
    Ok(encoded)
}
fn record_receipt(db: &Connection, id: &str, key: &str, receipt: &Value) -> Db<()> {
    let encoded = encode_receipt(key, receipt)?;
    let existing: Option<String> = db
        .query_row(
            "SELECT receipt FROM managed_ops WHERE run=? AND key=?",
            params![id, key],
            |row| row.get(0),
        )
        .optional()?
        .ok_or("operation was never reserved")?;
    if let Some(saved) = existing {
        if serde_json::from_str::<Value>(&saved)? != *receipt {
            return Err("operation receipt was already committed".into());
        }
    } else {
        db.execute(
            "UPDATE managed_ops SET receipt=?1 WHERE run=?2 AND key=?3",
            params![encoded, id, key],
        )?;
    }
    Ok(())
}
fn replay_command(db: &Connection, id: &str, c: &Command, hash: &str) -> Db<Option<Receipt>> {
    if let Some((old, r)) = db
        .query_row(
            "SELECT hash,receipt FROM managed_commands WHERE run=? AND id=?",
            params![id, c.id],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        )
        .optional()?
    {
        if old != hash {
            return Err("command id reused with different content".into());
        }
        let receipt: Receipt = serde_json::from_str(&r)?;
        return Ok(Some(receipt.at_boundary(
            state(db, id)?.applied,
            status(db, id)? == "cancelled",
        )));
    }
    Ok(None)
}
fn apply(db: &Connection, id: &str, c: Command) -> Db<Receipt> {
    let hash = format!("{:x}", Sha256::digest(c.validated_body()?));
    if let Some(receipt) = replay_command(db, id, &c, &hash)? {
        return Ok(receipt);
    }
    let mut s = state(db, id)?;
    if c.expected != s.version {
        return Err(format!("revision conflict; current revision {}", s.version).into());
    }
    let q = status(db, id)?;
    if matches!(q.as_str(), "cancelled" | "completed") {
        return Err("run already terminal".into());
    }
    let pending = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM managed_ops WHERE run=? AND receipt IS NULL)",
        [id],
        |r| r.get(0),
    )?;
    let in_flight = pending || q == "leased";
    s.version = s
        .version
        .checked_add(1)
        .ok_or("control revision exhausted")?;
    let kind = match &c.action {
        Action::Append { .. } => "append",
        Action::Revise { .. } => "revise",
        Action::Answer { .. } => "answer",
        Action::Pause => "pause",
        Action::Continue => "continue",
        Action::Cancel => "cancel",
    };
    event(
        db,
        id,
        Event::Custom {
            name: "managed_control".into(),
            payload: serde_json::json!({"version":s.version,"action":kind,"in_flight":in_flight}),
        },
    )?;
    let mut immediate = false;
    match c.action {
        Action::Append { text } => s.instructions.push(text),
        Action::Revise { text } => {
            let revision = s.version;
            milestone(&mut s, WaitEvent::Revised(revision));
            db.execute("UPDATE managed_commands SET receipt=json_set(receipt,'$.status','superseded') WHERE run=? AND version>? AND id IN (SELECT id FROM managed_edits WHERE run=?)", params![id,s.applied,id])?;
            // Replan a pending external wait or an already answered question.
            // Preserve unanswered prompts so a host may refine the goal first.
            if s.waiting
                && (s.answer.is_some()
                    || s.wait
                        .as_ref()
                        .is_some_and(|w| w.source.is_some() || w.due.is_some()))
            {
                if s.timeline
                    .as_ref()
                    .is_some_and(|t| !t.events.iter().any(|e| e.2 == WaitEvent::Ready))
                {
                    milestone(&mut s, WaitEvent::Ready);
                }
                s.waiting = false;
                s.signalled = false;
            }
            // A prior wait may have already matured before this edit.
            // Preserve the checkpoint but never expire the replacement goal.
            if !s.waiting {
                s.expired = false;
                if let Some(wait) = &mut s.wait {
                    wait.deadline = None;
                }
            }
            // An arrival may precede the first dispatch. Its generation
            // belongs to the previous goal even if no worker ever claimed it.
            let early: Option<u64> = db.query_row(
                "SELECT max(generation) FROM managed_inbox WHERE run=?",
                [id],
                |r| r.get(0),
            )?;
            if let Some(g) = early {
                s.dispatched = s.dispatched.max(g);
                db.execute("DELETE FROM managed_inbox WHERE run=?", [id])?;
            }
            discard_answer(db, id, &mut s, "superseded")?;
            s.instructions = vec![text];
        }
        Action::Answer {
            generation,
            key,
            value,
        } => {
            if !s.accepts_answer(generation, &key, now()) {
                return Err("no matching open question".into());
            }
            s.answer_id = Some(c.id.clone());
            s.answer_key = Some(key);
            s.answer = Some(value);
        }
        Action::Pause => {
            if s.held {
                return Err("run already on manual hold".into());
            }
            milestone(&mut s, WaitEvent::Pause);
            s.held = true;
            immediate = true;
            if q == "queued" {
                event(
                    db,
                    id,
                    Event::RunPaused {
                        reason: "manual hold".into(),
                    },
                )?;
                transition(db, id, "paused")?;
            }
        }
        Action::Continue => {
            if !s.held {
                return Err("run is not on manual hold".into());
            }
            if s.verifying && pending {
                return Err("verify outstanding operations before continuing".into());
            }
            s.verifying = false;
            milestone(&mut s, WaitEvent::Resume);
            s.held = false;
            immediate = true;
        }
        Action::Cancel => {
            milestone(&mut s, WaitEvent::Cancel);
            if let Some(t) = s.timeline.take() {
                db.execute(
                    "INSERT INTO managed_timelines(run,generation,data) VALUES(?,?,?)",
                    params![id, s.generation, serde_json::to_string(&t)?],
                )?;
            }
            immediate = true;
            s.waiting = false;
            s.held = false;
            event(
                db,
                id,
                Event::RunCancelled {
                    reason: "cancelled by caller".into(),
                },
            )?;
            transition(db, id, "cancelled")?;
            db.execute(
                "INSERT INTO managed_cancel(run,state,due,attempt) VALUES(?,'requested',0,0)",
                [id],
            )?;
        }
    }
    check(db, id, &mut s)?;
    if matches!(kind, "append" | "revise" | "answer" | "pause") {
        save_reserved(db, id, &s, TRANSITION_BYTES)?;
    } else {
        save(db, id, &s)?;
    }
    let receipt = Receipt {
        id: c.id,
        version: s.version,
        in_flight,
        status: if immediate { "applied" } else { "accepted" }.into(),
    };
    db.execute(
        "INSERT INTO managed_commands(run,id,hash,receipt,version) VALUES(?,?,?,?,?)",
        params![
            id,
            receipt.id,
            hash,
            serde_json::to_string(&receipt)?,
            s.version
        ],
    )?;
    if matches!(kind, "append" | "revise") {
        db.execute(
            "INSERT INTO managed_edits(run,id) VALUES(?,?)",
            params![id, receipt.id],
        )?;
    }
    Ok(receipt)
}
impl RunService {
    /// Bound session projection target of this service's registered task.
    pub fn projection_target(&self) -> Result<Option<String>, RunError> {
        Ok(self.managed_store()?.1.projection_target())
    }

    /// Recover the applied controls for an authorized, completed SQLite run.
    /// The same input redaction and truncation policy as the journal is applied.
    pub async fn completed_controls(
        &self,
        id: &str,
        principal: &Principal,
    ) -> Result<(u64, Option<String>), RunError> {
        self.authorize_run(id, Some(principal)).await?;
        if !self
            .run_ownership(id)
            .await?
            .is_some_and(|owner| owner.is_owned_by(principal))
        {
            return Err(RunError::Forbidden(
                "completed controls require the run owner".into(),
            ));
        }
        let store = self.managed_store()?;
        let policy = store
            .2
            .read()
            .unwrap_or_else(|err| err.into_inner())
            .clone();
        let id = id.to_owned();
        let definition = store.4.clone();
        let (version, controls) = store
            .tx(move |db| {
                if read_definition_version(db, &id)? != definition {
                    return Err("run belongs to another managed definition".into());
                }
                if status(db, &id)? != "completed" {
                    return Err("managed run has not completed".into());
                }
                let applied = state(db, &id)?;
                if applied.version != applied.applied {
                    return Err("run has unapplied instructions".into());
                }
                if applied.instructions.is_empty() && applied.answer.is_none() {
                    return Ok((applied.version, None));
                }
                let input = serde_json::json!({
                    "revision": applied.version,
                    "instructions": applied.instructions,
                    "answer": applied.answer,
                    "question": applied.answer_key
                })
                .to_string();
                Ok((applied.version, Some(input)))
            })
            .await
            .map_err(RunError::Scheduler)?;
        let Some(input) = controls else {
            return Ok((version, None));
        };
        let event = Event::RunStarted {
            input,
            agent: None,
            fork_of: None,
        };
        if !policy.should_record(&event) {
            return Err(RunError::Forbidden("input recording is disabled".into()));
        }
        let Event::RunStarted { input, .. } = policy.sanitize(event) else {
            return Err(RunError::Forbidden("input redaction failed".into()));
        };
        Ok((version, Some(input)))
    }
}
impl RunService {
    fn managed_store(&self) -> Result<&Store, RunError> {
        self.managed
            .as_ref()
            .ok_or_else(|| RunError::Configuration("managed mode not enabled".into()))
    }

    // Legacy runs can acquire an owner while a request is in flight. Query the
    // authoritative ownership transitions inside the same transaction as the
    // read or mutation. No full tool transcript is needed for authorization.
    async fn control_tx<T: Send + 'static>(
        &self,
        id: &str,
        who: Option<&Principal>,
        action: impl FnOnce(&Connection, &str) -> Db<T> + Send + 'static,
    ) -> Result<T, RunError> {
        let multi = self.is_multi_tenant();
        if multi && who.is_none() {
            return Err(RunError::Forbidden("authentication required".into()));
        }
        let who = who.cloned();
        let id = id.to_owned();
        self.managed_store()?
            .tx(move |db| {
                let exists: bool = db.query_row(
                    "SELECT EXISTS(SELECT 1 FROM managed_run_queue WHERE run_id=?)",
                    [&id],
                    |row| row.get(0),
                )?;
                if !exists {
                    return Ok(Err(RunError::NotFound(id)));
                }
                let mut query = db.prepare(
                "SELECT data FROM run_events WHERE run_id=? AND json_extract(data,'$.event.name')
                 IN ('run_ownership','run_ownership_aborted') ORDER BY seq",
            )?;
                let events = query
                    .query_map([&id], |row| row.get::<_, String>(0))?
                    .map(|row| -> Db<_> { Ok(serde_json::from_str::<RunEvent>(&row?)?) })
                    .collect::<Db<Vec<_>>>()?;
                let allowed = match crate::identity::ownership_from_events(&events) {
                    Some(owner) => who.as_ref().is_some_and(|p| owner.is_owned_by(p)),
                    None => !multi,
                };
                if !allowed {
                    return Ok(Err(RunError::Forbidden("run access denied".into())));
                }
                Ok(Ok(action(db, &id)?))
            })
            .await
            .map_err(RunError::Scheduler)?
    }
    /// Claim one cancellation. After a crash or an uncertain response, query
    /// the service unless the binding proves no send was attempted.
    pub async fn reconcile_cancellation(&self) -> Result<bool, RunError> {
        self.managed_store()?.reconcile_one().await
    }
}
impl Store {
    pub(crate) async fn reconcile_one(&self) -> Result<bool, RunError> {
        let store = self;
        let version = store.4.clone();
        let item = store
            .tx(move |db| {
                let row: Option<(String, u32)> = db
                    .query_row(
                        "SELECT c.run,c.attempt FROM managed_cancel c JOIN managed_run_queue q ON q.run_id=c.run
                         WHERE c.due<=?1 AND q.definition_version IS ?2 ORDER BY c.due,c.run LIMIT 1",
                        params![now(), version],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                let Some((id, attempt)) = row else {
                    return Ok(None);
                };
                db.execute(
                    "UPDATE managed_cancel SET state='pending',due=?,attempt=attempt+1 WHERE run=?",
                    params![now() + 30_000, id],
                )?;
                let tenant = delivery_tenant(db, &id)?;
                Ok(Some((id, attempt, tenant)))
            })
            .await
            .map_err(RunError::Scheduler)?;
        let Some((id, attempt, tenant)) = item else {
            return Ok(false);
        };
        let work = async {
            if attempt == 0 {
                store.1.cancel_remote(&id, tenant.as_deref()).await
            } else {
                store.1.reconcile_cancel(&id, tenant.as_deref()).await
            }
        };
        let result = tokio::time::timeout(Duration::from_secs(10), work)
            .await
            .ok()
            .and_then(Result::ok);
        let state = match result.as_deref() {
            Some(
                v @ ("cancelled" | "completed" | "failed" | "local-only" | "pending" | "queued"
                | "input_required" | "running" | "unbound"),
            ) => v.to_owned(),
            _ => "unknown".to_owned(),
        };
        let due = (matches!(
            state.as_str(),
            "unknown" | "pending" | "queued" | "input_required" | "running" | "unbound"
        ) && attempt < 10)
            .then(|| now() + 1000u64 * (1 << attempt.min(6)));
        store
            .tx(move |db| {
                db.execute(
                    "UPDATE managed_cancel SET state=?,due=? WHERE run=? AND attempt=?",
                    params![state, due, id, attempt + 1],
                )?;
                Ok(())
            })
            .await
            .map_err(RunError::Scheduler)?;
        Ok(true)
    }
}
impl RunService {
    /// Process-local counters; replay never increments them.
    pub fn managed_metrics(&self) -> Option<Arc<crate::metrics::Metrics>> {
        self.managed.as_ref().map(|store| store.3.clone())
    }
    /// Read one committed continuation without exposing checkpoint data.
    pub async fn wait_timeline(
        &self,
        id: &str,
        who: Option<&Principal>,
        generation: u64,
    ) -> Result<Option<WaitTimeline>, RunError> {
        self.control_tx(id, who, move |db, id| {
            let data: Option<String> = db
                .query_row(
                    "SELECT data FROM managed_timelines WHERE run=? AND generation=?",
                    params![id, generation],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(data.map(|x| serde_json::from_str(&x)).transpose()?)
        })
        .await
    }
    /// Attach an independently verified receipt to an existing operation.
    /// Trusted host API only, never use unverified client input. Confirmation
    /// cannot issue a new send permit. Explicitly continue after verification.
    pub async fn confirm_operation(
        &self,
        id: &str,
        who: Option<&Principal>,
        key: &str,
        receipt: Value,
    ) -> Result<(), RunError> {
        let key = key.to_owned();
        self.control_tx(id, who, move |db, id| {
            let mut s = state(db, id)?;
            if !matches!(status(db, id)?.as_str(), "paused" | "cancelled") {
                return Err("operation verification requires a stopped worker".into());
            }
            let missing = unresolved(db, id)?.contains(&key);
            record_receipt(db, id, &key, &receipt)?;
            if missing {
                if s.verifying && unresolved(db, id)?.is_empty() {
                    s.verifying = false;
                    save(db, id, &s)?;
                }
                event(
                    db,
                    id,
                    Event::Custom {
                        name: "managed_operation_verified".into(),
                        payload: serde_json::json!({"version":s.version,"key":key}),
                    },
                )?;
            }
            Ok(())
        })
        .await
    }
    /// Submit an authorized, versioned control command.
    pub async fn command(
        &self,
        id: &str,
        who: Option<&Principal>,
        command: Command,
    ) -> Result<Receipt, RunError> {
        if command.id.starts_with("internal-") {
            return Err(RunError::Configuration("reserved command id".into()));
        }
        let store = self.managed_store()?;
        let saved = command.clone();
        let expected_version = store.4.clone();
        let (version, replay) = self
            .control_tx(id, who, move |db, id| {
                let version = read_definition_version(db, id)?;
                let replay = if version == expected_version {
                    let hash = format!("{:x}", Sha256::digest(saved.validated_body()?));
                    replay_command(db, id, &saved, &hash)?
                } else {
                    None
                };
                Ok((version, replay))
            })
            .await?;
        if version != store.4 {
            return Err(RunError::Configuration(
                "control must reach a worker configured for the run definition".into(),
            ));
        }
        if let Some(receipt) = replay {
            return Ok(receipt);
        }
        // Host validation can block. Never hold the database writer lock
        // across it. The commit rechecks ownership, definition and replay.
        validate_control(store.1.clone(), command.action.clone())
            .await
            .map_err(RunError::Configuration)?;
        self.control_tx(id, who, move |db, id| {
            if read_definition_version(db, id)? != version {
                return Err("run definition changed during control admission".into());
            }
            apply(db, id, command)
        })
        .await
    }
    /// Observe a local terminal state without holding an execution slot.
    /// Uses bounded polling of the local queue, never calls the remote service.
    pub async fn wait_for_terminal(
        &self,
        id: &str,
        who: Option<&Principal>,
        timeout: Duration,
    ) -> Result<Vec<RunEvent>, RunError> {
        self.authorize_run(id, who).await?;
        let store = self.managed_store()?;
        tokio::time::timeout(timeout, async {
            loop {
                let key = id.to_owned();
                let done = store
                    .tx(move |db| {
                        Ok(matches!(
                            status(db, &key)?.as_str(),
                            "completed" | "cancelled"
                        ))
                    })
                    .await
                    .map_err(RunError::Scheduler)?;
                if done {
                    return self.events_as(id, who).await;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .map_err(|_| RunError::Scheduler("observer timeout; task remains active".into()))?
    }
    /// Query control state without resuming the task.
    pub async fn managed_view(&self, id: &str, who: Option<&Principal>) -> Result<View, RunError> {
        self.control_tx(id, who, |db, id| read_view(db, id.to_owned()))
            .await
    }
    /// Receive an HMAC-SHA256 signed hint. The host supplies a secret from its
    /// trusted source registry, never from the incoming request. Sign raw JSON.
    pub async fn signed_hint(
        &self,
        who: Option<&Principal>,
        source: &str,
        secret: &[u8],
        body: &[u8],
        signature: &[u8],
    ) -> Result<bool, RunError> {
        if body.len() > 4096 || secret.len() < 32 {
            return Err(RunError::Forbidden("invalid callback configuration".into()));
        }
        let mut mac = Hmac::<Sha256>::new_from_slice(secret)
            .map_err(|_| RunError::Forbidden("callback key".into()))?;
        mac.update(body);
        mac.verify_slice(signature)
            .map_err(|_| RunError::Forbidden("invalid callback signature".into()))?;
        let hint: Hint =
            serde_json::from_slice(body).map_err(|_| RunError::Forbidden("invalid hint".into()))?;
        if hint.source != source || now().abs_diff(hint.at_ms) > 300_000 {
            return Err(RunError::Forbidden(
                "unexpected callback source or time".into(),
            ));
        }
        self.notify_hint(who, hint).await
    }
    /// Notify from an already trusted host. Network receivers should call
    /// [Self::signed_hint]. Hints cannot supply results or answer questions.
    pub async fn notify_hint(&self, who: Option<&Principal>, hint: Hint) -> Result<bool, RunError> {
        let id = hint.run.clone();
        self.control_tx(&id, who, move |db, _| accept_hint(db, hint))
            .await
    }
}
fn read_view(db: &Connection, id: String) -> Db<View> {
    let s = state(db, &id)?;
    let status = status(db, &id)?;
    let mut stmt = db.prepare(
        "SELECT receipt FROM managed_commands WHERE run=? ORDER BY version DESC LIMIT 64",
    )?;
    let mut receipts = Vec::new();
    for r in stmt.query_map([&id], |r| r.get::<_, String>(0))? {
        receipts.push(serde_json::from_str(&r?)?);
    }
    let remote_cancel = db
        .query_row("SELECT state FROM managed_cancel WHERE run=?", [&id], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(control_view(
        s,
        status,
        receipts,
        unresolved(db, &id)?,
        remote_cancel,
        now(),
    ))
}

fn control_view(
    s: State,
    status: String,
    receipts: Vec<Receipt>,
    unresolved_operations: Vec<String>,
    remote_cancel: Option<String>,
    at: u64,
) -> View {
    let wait = s.wait.filter(|_| s.waiting);
    let receipts = receipts
        .into_iter()
        .map(|receipt| receipt.at_boundary(s.applied, status == "cancelled"))
        .collect();
    View {
        verifying: s.verifying,
        unresolved_operations,
        input_ready: s.waiting && (s.signalled || s.answer.is_some()),
        awaiting_answer: status == "paused"
            && s.answer.is_none()
            && wait.as_ref().is_some_and(|w| {
                w.due.is_none()
                    && w.source.is_none()
                    && w.deadline.is_none_or(|deadline| deadline > at)
            }),
        remote_cancel,
        version: s.version,
        applied: s.applied,
        generation: s.generation,
        held: s.held,
        status,
        key: wait.as_ref().map(|w| w.key.clone()),
        alternate_keys: wait
            .as_ref()
            .map(|w| w.alternate_keys.clone())
            .unwrap_or_default(),
        due: wait.and_then(|w| w.due.into_iter().chain(w.deadline).min()),
        receipts,
    }
}
struct JournalBoundary {
    tenant: Option<String>,
    journal_seq: u64,
    recovery_floor: u64,
}

// Validate the actual prefix in order. Retain only owner transitions rather
// than materializing the entire tool transcript on every resumed step.
fn journal_boundary(db: &Connection, id: &str, generation: u64) -> Db<JournalBoundary> {
    use crate::identity::{
        ownership_from_events, RUN_OWNERSHIP_ABORTED_EVENT, RUN_OWNERSHIP_EVENT,
    };
    let mut q = db.prepare("SELECT seq,data FROM run_events WHERE run_id=? ORDER BY seq")?;
    let mut identity = Vec::new();
    let mut next = 0u64;
    let mut recovery_floor = 0;
    let wake = format!("condition satisfied at generation {generation}");
    let mut rows = q.query([id])?;
    while let Some(row) = rows.next()? {
        let seq: u64 = row.get(0)?;
        let entry: RunEvent = serde_json::from_str(row.get_ref(1)?.as_str()?)?;
        if seq != next || entry.seq != seq || entry.run_id != id {
            return Err("inconsistent managed journal".into());
        }
        next += 1;
        match &entry.event {
            Event::RunClaimed { .. } => {}
            Event::RunResumed { reason } if reason == &wake => {}
            _ => recovery_floor = seq,
        }
        if matches!(&entry.event, Event::Custom { name, .. }
            if name == RUN_OWNERSHIP_EVENT || name == RUN_OWNERSHIP_ABORTED_EVENT)
        {
            identity.push(entry);
        }
    }
    Ok(JournalBoundary {
        tenant: ownership_from_events(&identity).map(|o| o.tenant_id),
        journal_seq: next.saturating_sub(1),
        recovery_floor,
    })
}

fn delivery_tenant(db: &Connection, id: &str) -> Db<Option<String>> {
    Ok(journal_boundary(db, id, 0)?.tenant)
}
fn accept_hint(db: &Connection, hint: Hint) -> Db<bool> {
    let id = &hint.run;
    if hint.generation == 0 || !valid(&hint.source) || !valid(&hint.key) || !valid(&hint.id) {
        return Err("invalid hint".into());
    }
    let mut s = state(db, id)?;
    let queue = status(db, id)?;
    if matches!(queue.as_str(), "completed" | "cancelled") {
        return Ok(false);
    }
    // The enclosing immediate transaction serializes cross-worker claims.
    // Include pre-upgrade deliveries, without merging distinct tenants.
    let mut q =
        db.prepare("SELECT run,generation,key FROM managed_deliveries WHERE source=? AND id=?")?;
    for entry in q.query_map(params![hint.source, hint.id], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, u64>(1)?,
            r.get::<_, String>(2)?,
        ))
    })? {
        let (run, generation, key) = entry?;
        if run != *id && delivery_tenant(db, &run)? != delivery_tenant(db, id)? {
            continue;
        }
        if run != *id || generation != hint.generation || key != hint.key {
            return Err("conflicting callback id".into());
        }
        if generation == s.generation {
            // A redelivered callback must not grow the checkpoint without bound.
            if let Some((_, _, entry)) = s.timeline.as_mut().and_then(|t| {
                t.events.iter_mut().find(|(_, _, e)| {
                    matches!(
                        e,
                        WaitEvent::DuplicateNotification | WaitEvent::RepeatedNotifications(_)
                    )
                })
            }) {
                *entry = match *entry {
                    WaitEvent::RepeatedNotifications(n) => {
                        WaitEvent::RepeatedNotifications(n.saturating_add(1))
                    }
                    _ => WaitEvent::RepeatedNotifications(2),
                };
            } else {
                milestone(&mut s, WaitEvent::DuplicateNotification);
            }
            save(db, id, &s)?;
        }
        return Ok(false);
    }
    if hint.generation == s.generation {
        if !s.waiting {
            return Ok(false);
        }
        if !s
            .wait
            .as_ref()
            .is_some_and(|w| w.source.as_ref() == Some(&hint.source) && w.key == hint.key)
        {
            return Err("wrong event binding".into());
        }
    } else {
        if queue == "leased" && s.dispatched > s.generation && s.applied != s.version {
            return Ok(false);
        }
        let expected = if queue == "leased" && s.dispatched > s.generation {
            s.dispatched
        } else {
            s.generation.max(s.dispatched) + 1
        };
        if hint.generation != expected {
            return Ok(false);
        }
    }
    if db.query_row(
        "SELECT count(*) FROM managed_inbox WHERE run=? AND source=? AND expires>?",
        params![id, hint.source, now()],
        |r| r.get::<_, usize>(0),
    )? >= 64
    {
        return Err("inbox source limit exceeded".into());
    }
    if db.query_row(
        "SELECT count(*) FROM managed_inbox WHERE run=? AND expires>?",
        params![id, now()],
        |r| r.get::<_, usize>(0),
    )? >= 128
    {
        return Err("inbox full".into());
    }
    db.execute(
        "INSERT INTO managed_deliveries VALUES(?,?,?,?,?)",
        params![id, hint.source, hint.id, hint.generation, hint.key],
    )?;
    db.execute(
        "INSERT INTO managed_inbox(run,source,id,generation,key,expires,source_ms) VALUES(?,?,?,?,?,?,?)",
        params![
            id,
            hint.source,
            hint.id,
            hint.generation,
            hint.key,
            now() + 600_000,
            i64::try_from(hint.at_ms).ok()
        ],
    )?;
    check(db, id, &mut s)?;
    save(db, id, &s)?;
    Ok(true)
}
/// A callback identifies a condition, never the outcome.
#[derive(Clone, Serialize, Deserialize)]
pub struct Hint {
    /// Run identifier.
    pub run: String,
    /// Registered service.
    pub source: String,
    /// Source event identifier.
    pub id: String,
    /// Correlation key.
    pub key: String,
    /// Attempt-specific generation.
    pub generation: u64,
    /// Signed send time.
    pub at_ms: u64,
}
impl Step {
    fn binding_intact(&self) -> bool {
        self.binding.run == self.run_id
            && self.binding.tenant == self.tenant
            && self.binding.revision == self.version
            && self.binding.generation == self.generation
            && self.binding.journal_seq == self.journal_seq
    }

    fn check_binding(&self) -> Result<(), String> {
        if self.binding_intact() {
            Ok(())
        } else {
            Err("managed step authority cannot be reassigned".into())
        }
    }

    /// Attach a provider receipt to this continuation, in host minor units.
    pub async fn record_model_cost(&self, cost: u64) -> Result<(), String> {
        self.account(WaitEvent::Model(cost)).await
    }
    /// Record cumulative independent ledger counts and the cap for this wait.
    pub async fn record_ledger(
        &self,
        expected: usize,
        actual: usize,
        cap: Option<u64>,
    ) -> Result<(), String> {
        self.account(WaitEvent::Ledger {
            expected,
            actual,
            cap,
        })
        .await
    }
    async fn account(&self, entry: WaitEvent) -> Result<(), String> {
        self.check_binding()?;
        if let StepStore::External(backend) = &self.store {
            return backend.account(entry).await;
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .account(&self.run_id, self.fence, self.version, entry, false)
                .await
                .map_err(|e| e.to_string());
        }
        let (id, fence) = (self.run_id.clone(), self.fence);
        self.store
            .tx(move |db| {
                owned(db, &id, fence)?;
                let mut s = state(db, &id)?;
                if s.timeline.is_none() {
                    return Err("no active continuation".into());
                }
                milestone(&mut s, entry);
                save_reserved(db, &id, &s, TRANSITION_BYTES)
            })
            .await
    }
    /// Record a read-only reconciliation attempt before contacting the peer.
    pub async fn record_poll(&self) -> Result<(), String> {
        self.check_binding()?;
        if let StepStore::External(backend) = &self.store {
            return backend.account(WaitEvent::Poll).await;
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .account(
                    &self.run_id,
                    self.fence,
                    self.version,
                    WaitEvent::Poll,
                    true,
                )
                .await
                .map_err(|e| e.to_string());
        }
        let (id, version, fence) = (self.run_id.clone(), self.version, self.fence);
        self.store
            .tx(move |db| {
                owned(db, &id, fence)?;
                let mut s = state(db, &id)?;
                if s.version != version || s.held || past_deadline(&s) {
                    return Err("stale poll".into());
                }
                milestone(&mut s, WaitEvent::Poll);
                save_reserved(db, &id, &s, TRANSITION_BYTES)
            })
            .await
    }
    /// Recheck control revision and ownership before any new dispatch.
    pub async fn current(&self) -> Result<bool, String> {
        if !self.binding_intact() {
            return Ok(false);
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .current_for_dispatch(&self.run_id, self.fence, self.version, true)
                .await
                .map_err(|e| e.to_string());
        }
        let path = match &self.store {
            StepStore::External(backend) => return backend.current().await,
            StepStore::Sqlite(store) => store.0.clone(),
            #[cfg(feature = "managed-postgres")]
            StepStore::Postgres(_) => unreachable!("handled above"),
        };
        let (id, fence, version) = (self.run_id.clone(), self.fence, self.version);
        tokio::task::spawn_blocking(move || -> Db<bool> {
            let mut db =
                Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
            db.busy_timeout(Duration::from_secs(5))?;
            let tx = db.transaction()?;
            let s = state(&tx, &id)?;
            let leased: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM managed_run_queue
                 WHERE run_id=?1 AND fence=?2 AND status='leased' AND expires_at_ms>?3)",
                params![id, fence, now()],
                |row| row.get(0),
            )?;
            Ok(leased && !s.held && !past_deadline(&s) && s.version == version)
        })
        .await
        .map_err(|err| err.to_string())?
        .map_err(|err| err.to_string())
    }
    /// Wait until this dispatch is no longer allowed to produce results.
    ///
    /// This follows the durable control state across workers. A caller can
    /// race it against a model stream or use it to trigger connector-specific
    /// cancellation. Dropping this future has no effect on the run. Stopping
    /// local consumption cannot retract an operation already sent externally.
    pub async fn wait_until_invalidated(&self) -> Result<(), String> {
        if !self.binding_intact() {
            return Ok(());
        }
        if let StepStore::Sqlite(store) = &self.store {
            return client_view::watch_sqlite(
                store.0.clone(),
                self.run_id.clone(),
                self.fence,
                self.version,
            )
            .await;
        }
        let mut ticks = tokio::time::interval(Duration::from_millis(50));
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticks.tick().await;
            if !self.current().await? {
                return Ok(());
            }
        }
    }

    /// Reserve a logical operation *after* host approval and budget checks.
    /// The host must enforce the same resource version at the destination.
    pub async fn reserve(&self, key: &str, parameters: &Value) -> Result<Permit, String> {
        self.check_binding()?;
        if !valid(key) {
            return Err("invalid operation".into());
        }
        let (id, fence, version, key) = (
            self.run_id.clone(),
            self.fence,
            self.version,
            key.to_owned(),
        );
        let hash = format!("{:x}", Sha256::digest(parameters.to_string().as_bytes()));
        if let StepStore::External(backend) = &self.store {
            return backend.reserve(&key, &hash).await;
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .reserve(&id, fence, version, &key, &hash)
                .await
                .map_err(|e| e.to_string());
        }
        self.store
            .tx(move |db| {
                owned(db, &id, fence)?;
                let s = state(db, &id)?;
                if s.version != version || s.held {
                    return Err("control changed before dispatch".into());
                }
                let won = db.execute(
                    "INSERT OR IGNORE INTO managed_ops(run,key,hash) VALUES(?,?,?)",
                    params![id, key, hash],
                )?;
                if won == 1 {
                    if past_deadline(&s) {
                        return Err("deadline elapsed".into());
                    }
                    return Ok(Permit::Send);
                }
                let (old, r): (String, Option<String>) = db.query_row(
                    "SELECT hash,receipt FROM managed_ops WHERE run=? AND key=?",
                    params![id, key],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?;
                if old != hash {
                    return Err("operation payload changed".into());
                }
                Ok(match r {
                    Some(v) => Permit::Confirmed(serde_json::from_str(&v)?),
                    None => Permit::Unknown,
                })
            })
            .await
    }
    /// Return the logical keys that still need independent verification.
    pub async fn unresolved_operations(&self) -> Result<Vec<String>, String> {
        self.check_binding()?;
        if let StepStore::External(backend) = &self.store {
            return backend.unresolved().await;
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .unresolved_for_step(&self.run_id, self.fence)
                .await
                .map_err(|e| e.to_string());
        }
        let (id, fence) = (self.run_id.clone(), self.fence);
        self.store
            .tx(move |db| {
                owned(db, &id, fence)?;
                unresolved(db, &id)
            })
            .await
    }
    /// Record a verified remote receipt; reusing the key cannot send twice.
    pub async fn confirm(&self, key: &str, receipt: Value) -> Result<(), String> {
        self.check_binding()?;
        if let StepStore::External(backend) = &self.store {
            encode_receipt(key, &receipt)?;
            return backend.confirm(key, receipt).await;
        }
        #[cfg(feature = "managed-postgres")]
        if let StepStore::Postgres(store) = &self.store {
            return store
                .confirm_for_step(&self.run_id, self.fence, key, receipt)
                .await
                .map_err(|e| e.to_string());
        }
        let (id, key, fence) = (self.run_id.clone(), key.to_owned(), self.fence);
        self.store
            .tx(move |db| {
                owned(db, &id, fence)?;
                record_receipt(db, &id, &key, &receipt)
            })
            .await
    }
}

// Validate the exact next checkpoint before consuming the previous timeline.
// Keeping the prior state intact lets rejected waits use the same failure and
// unresolved-operation path as an error returned directly by the worker.
enum PreparedNext {
    Done(String),
    Wait(Box<State>),
}

fn prepare_next(id: &str, state: &State, next: Next) -> Result<PreparedNext, String> {
    let wait = match next {
        Next::Done(output) => return Ok(PreparedNext::Done(output)),
        Next::Wait(wait) => wait,
    };
    let mut keys = std::collections::BTreeSet::new();
    if !valid(&wait.key)
        || (!wait.alternate_keys.is_empty() && (wait.due.is_some() || wait.source.is_some()))
        || wait
            .alternate_keys
            .iter()
            .any(|k| !valid(k) || *k == wait.key || !keys.insert(k))
        || wait.source.as_deref().is_some_and(|v| !valid(v))
        || wait.due.is_some_and(|d| d > i64::MAX as u64)
        || wait.deadline.is_some_and(|d| d > i64::MAX as u64)
        || serde_json::to_vec(&wait).map_err(|_| "invalid wait")?.len() > 1_048_576
    {
        return Err("invalid or oversize wait".into());
    }
    let proposed = Box::new(State {
        version: state.version,
        applied: state.applied,
        instructions: state.instructions.clone(),
        dispatched: state.dispatched,
        generation: state.dispatched,
        timeline: Some(WaitTimeline {
            key: (
                id.to_owned(),
                "managed".into(),
                wait.key.clone(),
                state.dispatched,
            ),
            events: vec![(now(), None, WaitEvent::Waiting)],
        }),
        wait: Some(wait),
        waiting: true,
        ..State::default()
    });
    let data = serde_json::to_vec(&proposed).map_err(|_| "invalid checkpoint")?;
    if data.len() > STATE_BYTES - TRANSITION_BYTES {
        return Err("checkpoint/control state exceeds 2 MiB including transition headroom".into());
    }
    // Value constructed by a task can exceed the decoder's nesting limit.
    // Reject it before writing an unreadable checkpoint.
    serde_json::from_slice::<State>(&data).map_err(|_| "unreadable checkpoint")?;
    Ok(PreparedNext::Wait(proposed))
}

// A heartbeat may race a blocking SQLite commit after the callback returns.
// The receipt and the queue transition share the same transaction. Only the
// exact worker and fence that committed can treat a missed renewal as success.
fn mark_commit(db: &Connection, id: &str, fence: u64) -> Db<()> {
    let changed = db.execute(
        "INSERT OR REPLACE INTO managed_commits(run,worker,fence)
         SELECT run_id,worker,fence FROM managed_run_queue
         WHERE run_id=? AND fence=? AND status='leased' AND worker IS NOT NULL",
        params![id, fence],
    )?;
    if changed != 1 {
        return Err("worker no longer owns the managed claim".into());
    }
    Ok(())
}

impl Store {
    pub(crate) async fn committed_by(
        &self,
        run: &str,
        worker: &str,
        fence: u64,
    ) -> Result<bool, RunError> {
        let (run, worker) = (run.to_owned(), worker.to_owned());
        self.tx(move |db| {
            Ok(db.query_row(
                "SELECT EXISTS(SELECT 1 FROM managed_commits WHERE run=? AND worker=? AND fence=?)",
                params![run, worker, fence],
                |r| r.get(0),
            )?)
        })
        .await
        .map_err(RunError::Scheduler)
    }
}

struct Runner {
    store: Store,
}
#[async_trait]
impl RunRunner for Runner {
    async fn run(&self, _: &str, _: &str) -> Result<String, String> {
        Err("managed tasks require a fenced worker".into())
    }
    async fn run_outcome_fenced_with_context(
        &self,
        id: &str,
        input: &str,
        context: Option<&str>,
        fence: u64,
    ) -> Result<RunOutcome, String> {
        let run = id.to_owned();
        let input = match context {
            Some(c) => format!("{c}\n{input}"),
            None => input.to_owned(),
        };
        let store = self.store.clone();
        let step = self
            .store
            .tx(move |db| {
                owned(db, &run, fence)?;
                let mut s = state(db, &run)?;
                if s.held {
                    mark_commit(db, &run, fence)?;
                    event(
                        db,
                        &run,
                        Event::RunPaused {
                            reason: "manual hold".into(),
                        },
                    )?;
                    transition(db, &run, "paused")?;
                    return Ok(None);
                }
                let JournalBoundary {
                    tenant,
                    journal_seq,
                    recovery_floor,
                } = journal_boundary(db, &run, s.generation)?;
                milestone(&mut s, WaitEvent::Claim);
                s.expired |= past_deadline(&s);
                if s.expired {
                    discard_answer(db, &run, &mut s, "expired")?;
                }
                s.dispatched = s
                    .dispatched
                    .max(s.generation)
                    .checked_add(1)
                    .ok_or("generation exhausted")?;
                db.execute(
                    "DELETE FROM managed_inbox WHERE run=? AND generation<?",
                    params![run, s.dispatched],
                )?;
                let continuation = s.wait.is_some();
                save(db, &run, &s)?;
                Ok(Some((
                    continuation,
                    Step {
                        binding: StepBinding {
                            run: run.clone(),
                            tenant: tenant.clone(),
                            revision: s.version,
                            generation: s.dispatched,
                            journal_seq,
                        },
                        recovered: None,
                        recovery_floor,
                        journal_seq,
                        run_id: run,
                        input,
                        tenant,
                        version: s.version,
                        generation: s.dispatched,
                        checkpoint: s.wait.map(|w| w.checkpoint).unwrap_or_default(),
                        instructions: s.instructions,
                        answer: s.answer,
                        answer_key: s.answer_key,
                        expired: s.expired,
                        store: StepStore::Sqlite(store),
                        fence,
                    },
                )))
            })
            .await?;
        let Some((continuation, mut step)) = step else {
            return Ok(RunOutcome::Paused {
                reason: "manual hold".into(),
            });
        };
        let version = step.version;
        let mut evidence = None;
        let task = &self.store.1;
        let result = async {
            if continuation {
                step.recovered = task.recover_context(&step).await?;
            }
            // Recovery may perform I/O. Admit the user callback only after
            // rechecking ownership, controls and the deadline in one transaction.
            let run=step.run_id.clone();
            step.expired=self.store.tx(move|db|{
                owned(db,&run,fence)?;
                let mut s=state(db,&run)?;
                if s.version!=version || s.held {return Err("control changed during recovery".into())}
                s.expired |= past_deadline(&s);
                if s.expired {discard_answer(db,&run,&mut s,"expired")?;}
                if s.applied!=s.version {
                    event(db,&run,Event::Custom{name:"managed_control_observed".into(),payload:serde_json::json!({"version":s.version,"generation":s.generation})})?;
                    s.applied=s.version;
                }
                save(db,&run,&s)?;
                Ok(s.expired)
            }).await?;
            if step.expired {step.answer=None;step.answer_key=None;}
            let next = task.step(step.clone()).await?;
            if let Next::Done(output) = next {
                let run=step.run_id.clone();
                self.store.tx(move|db|{
                    owned(db,&run,fence)?;
                    let s=state(db,&run)?;
                    if s.version!=version || s.held {return Err("control changed before verification".into())}
                    Ok(())
                }).await?;
                let (decision, window) = task.assess_candidate(&step, output).await?;
                evidence = window;
                return Ok(decision);
            }
            Ok::<_, String>(next)
        }
        .await;
        let policy = self
            .store
            .2
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let id = id.to_owned();
        let (outcome, measurement) = self
            .store
            .tx(move |db| {
                let mut measurement = None;
                let outcome = (|| -> Db<RunOutcome> {
                    if status(db, &id)? == "cancelled" {
                        db.execute(
                            "UPDATE managed_cancel SET due=? WHERE run=? AND state='unbound'",
                            params![now(), id],
                        )?;
                        return Ok(RunOutcome::Cancelled {
                            reason: "cancelled".into(),
                        });
                    }
                    owned(db, &id, fence)?;
                    mark_commit(db,&id,fence)?;
                    let mut s = state(db, &id)?;
                    if s.version != version || s.held {
                        let reason = "control revision changed".to_string();
                        event(
                            db,
                            &id,
                            Event::RunPaused {
                                reason: reason.clone(),
                            },
                        )?;
                        transition(db, &id, "paused")?;
                        check(db, &id, &mut s)?;
                        save(db, &id, &s)?;
                        return Ok(RunOutcome::Paused { reason });
                    }
                    let result = result.and_then(|next| prepare_next(&id, &s, next));
                    if !matches!(&result, Ok(PreparedNext::Wait(_))) && !unresolved(db, &id)?.is_empty() {
                        if result.is_err() {
                            milestone(&mut s, WaitEvent::Failed);
                        }
                        s.verifying = true;
                        s.held = true;
                        let reason =
                            "outcome unknown: verify outstanding operations before continuing"
                                .to_owned();
                        event(
                            db,
                            &id,
                            Event::RunPaused {
                                reason: reason.clone(),
                            },
                        )?;
                        milestone(&mut s, WaitEvent::Pause);
                        transition(db, &id, "paused")?;
                        save(db, &id, &s)?;
                        return Ok(RunOutcome::Paused { reason });
                    }
                    // Persist the verdict from the very same observation instant
                    // as the final publication check, including negative verdicts.
                    let verification = if let Some(window) = evidence.as_ref() {
                        let at = now();
                        Some(match window.completion_assessment(&id,version,at) {
                            Err(reason) => Err(reason),
                            Ok(assessment) => {
                                let report = RunService::sanitize_evidence_report(&policy,assessment.report);
                                db.execute("INSERT INTO managed_reports(run,assessed_at,data) VALUES(?,?,?)",
                                    params![id,at,serde_json::to_string(&report)?])?;
                                if report.conclusion == crate::evidence::EvidenceConclusion::Verified {
                                    Ok(())
                                } else {
                                    Err("required evidence missing, stale or unsuccessful".into())
                                }
                            }
                        })
                    } else { None };
                    if let Some(ref verdict) = verification {
                        milestone(&mut s, WaitEvent::Verified(verdict.is_ok()));
                    } else if result.is_err() {
                        milestone(&mut s, WaitEvent::Failed);
                    }
                    milestone(&mut s, WaitEvent::Advance);
                    if let Some(t) = s.timeline.take() {
                        db.execute(
                            "INSERT INTO managed_timelines(run,generation,data) VALUES(?,?,?)",
                            params![id, s.generation, serde_json::to_string(&t)?],
                        )?;
                        measurement = t.measure_recorded().ok();
                    }
                    match result {
                        Ok(PreparedNext::Wait(mut s)) => {
                            let reason = format!("waiting at generation {}", s.generation);
                            event(
                                db,
                                &id,
                                Event::RunPaused {
                                    reason: reason.clone(),
                                },
                            )?;
                            transition(db, &id, "paused")?;
                            check(db, &id, &mut s)?;
                            save(db, &id, &s)?;
                            Ok(RunOutcome::Paused { reason })
                        }
                        Ok(PreparedNext::Done(output)) => {
                            if let Some(Err(error)) = verification {
                                return finish_error(db, &id, error);
                            }
                            event(
                                db,
                                &id,
                                policy.sanitize(Event::RunFinished {
                                    output: output.clone(),
                                    tool_calls: 0,
                                    tokens: None,
                                }),
                            )?;
                            transition(db, &id, "completed")?;
                            Ok(RunOutcome::Succeeded { output })
                        }
                        Err(error) => {
                            let Event::RunFailed { error } =
                                policy.sanitize(Event::RunFailed { error })
                            else {
                                return Err("invalid error redaction".into());
                            };
                            finish_error(db, &id, error)
                        }
                    }
                })()?;
                Ok((outcome, measurement))
            })
            .await?;
        if let Some(m) = measurement {
            self.store.3.record_wait(&m);
        }
        Ok(outcome)
    }
}
fn finish_error(db: &Connection, id: &str, error: String) -> Db<RunOutcome> {
    event(
        db,
        id,
        Event::RunFailed {
            error: error.clone(),
        },
    )?;
    transition(db, id, "completed")?;
    Ok(RunOutcome::Failed { error })
}
fn read_definition_version(db: &Connection, id: &str) -> Db<Option<String>> {
    Ok(db.query_row(
        "SELECT definition_version FROM managed_run_queue WHERE run_id=?",
        [id],
        |row| row.get(0),
    )?)
}

impl RunService {
    /// Returns the definition a managed run was admitted under.
    pub async fn run_definition_version(
        &self,
        id: &str,
        principal: Option<&Principal>,
    ) -> Result<Option<String>, RunError> {
        self.control_tx(id, principal, read_definition_version)
            .await
    }
}

/// Open a worker for an immutable managed definition version.
/// Use a dedicated versioned database. Keep old workers available until runs
/// admitted under those definitions finish.
pub fn open_versioned<T: ManagedTask>(
    path: impl AsRef<Path>,
    task: T,
    family: &str,
    version: &str,
    capacity: usize,
) -> Result<RunService, String> {
    if !valid(family) || !valid(version) {
        return Err("invalid managed definition family or version".into());
    }
    open_persistent(path, task, capacity, Some((family, version)), false)
}

/// Explicitly register an existing unversioned database as the initial
/// version of a definition family. Stop old workers and back up the file
/// before calling this method. The task must use the existing dispatch contract.
pub fn adopt_unversioned<T: ManagedTask>(
    path: impl AsRef<Path>,
    task: T,
    family: &str,
    version: &str,
    capacity: usize,
) -> Result<RunService, String> {
    if !valid(family) || !valid(version) {
        return Err("invalid managed definition family or version".into());
    }
    open_persistent(path, task, capacity, Some((family, version)), true)
}

/// Open a persistent managed service. Use a dedicated local file, not an
/// in-memory SQLite URL. All processes must use this same managed mode.
pub fn open<T: ManagedTask>(path: impl AsRef<Path>, task: T) -> Result<RunService, String> {
    open_with_capacity(path, task, 16_384)
}

/// Configure the maximum number of nonterminal tasks shared by all workers.
/// Reopening an existing database requires the same capacity.
pub fn open_with_capacity<T: ManagedTask>(
    path: impl AsRef<Path>,
    task: T,
    capacity: usize,
) -> Result<RunService, String> {
    open_persistent(path, task, capacity, None, false)
}

fn open_persistent<T: ManagedTask>(
    path: impl AsRef<Path>,
    task: T,
    capacity: usize,
    definition: Option<(&str, &str)>,
    adopt_legacy: bool,
) -> Result<RunService, String> {
    if capacity == 0 || capacity > 1_000_000 {
        return Err("queue.capacity: expected 1..=1000000".into());
    }
    let path = path.as_ref();
    if path.as_os_str().is_empty()
        || path == Path::new(":memory:")
        || path.to_string_lossy().starts_with("file:")
    {
        return Err("storage.path: use a persistent local SQLite file".into());
    }
    let journal = SqliteRunJournal::new(path).map_err(|e| format!("storage.journal: {e}"))?;
    let mut identity = std::any::type_name::<T>().to_owned();
    if let Some(contract) = task.dispatch_identity()? {
        identity.push_str(&format!("#v1:{:x}", Sha256::digest(contract)));
    }
    SqliteRunScheduler::new(path).map_err(|e| format!("storage.queue: {e}"))?;
    let scheduler =
        SqliteRunScheduler::new_managed(path).map_err(|e| format!("storage.queue: {e}"))?;
    let definition_version = definition.map(|(_, version)| version.to_owned());
    let scheduler = if let Some((family, version)) = definition {
        let shared = format!("managed-definition-family#{:x}", Sha256::digest(family));
        initialize(
            path,
            &shared,
            capacity,
            Some((version, &identity)),
            adopt_legacy,
        )
        .map_err(|e| format!("storage.managed: {e}"))?;
        scheduler.for_definition_version(version.to_owned())
    } else {
        initialize(path, &identity, capacity, None, false)
            .map_err(|e| format!("storage.managed: {e}"))?;
        scheduler
    };
    let store = Store(
        path.to_owned(),
        Arc::new(task),
        Default::default(),
        Default::default(),
        definition_version,
    );
    let runner = Runner {
        store: store.clone(),
    };
    let mut service = RunService::try_new(Arc::new(journal), Arc::new(scheduler), Arc::new(runner))
        .map_err(|e| e.to_string())?;
    service.managed = Some(store);
    Ok(service)
}
fn initialize(
    path: &Path,
    task_name: &str,
    capacity: usize,
    definition: Option<(&str, &str)>,
    adopt_legacy: bool,
) -> Db<()> {
    let mut db = Connection::open(path)?;
    db.busy_timeout(Duration::from_secs(5))?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let configured: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='managed_task')",
        [],
        |r| r.get(0),
    )?;
    if !configured
        && tx.query_row("SELECT EXISTS(SELECT 1 FROM run_queue) OR EXISTS(SELECT 1 FROM run_events) OR EXISTS(SELECT 1 FROM managed_run_queue)", [], |r| {
            r.get::<_, bool>(0)
        })?
    {
        return Err("existing queue: use a dedicated managed database".into());
    }
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS managed_task(slot INTEGER PRIMARY KEY, name TEXT NOT NULL);",
    )?;
    tx.execute(
        "INSERT OR IGNORE INTO managed_task VALUES(1,?)",
        [task_name],
    )?;
    let persisted_task: String =
        tx.query_row("SELECT name FROM managed_task WHERE slot=1", [], |r| {
            r.get(0)
        })?;
    let adopted_version = if persisted_task == task_name {
        None
    } else if let Some((version, _)) =
        definition.filter(|(_, legacy)| adopt_legacy && *legacy == persisted_task)
    {
        let busy: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM managed_run_queue WHERE status='leased' AND expires_at_ms > ?)
              OR EXISTS(SELECT 1 FROM run_queue WHERE status='leased' AND expires_at_ms > ?)",
            params![now(), now()],
            |row| row.get(0),
        )?;
        if busy {
            return Err(
                "stop old workers and wait for active leases before adopting a definition".into(),
            );
        }
        tx.execute("UPDATE managed_task SET name=? WHERE slot=1", [task_name])?;
        Some(version)
    } else {
        return Err("task type or dispatch contract differs from the configured worker".into());
    };
    if !configured {
        tx.execute_batch(
            "CREATE TABLE managed_schema(version INTEGER PRIMARY KEY);
                          INSERT INTO managed_schema VALUES(2);",
        )?;
    }
    let version = tx.query_row(
        "SELECT CASE WHEN count(*)=1 THEN min(version) ELSE -1 END FROM managed_schema",
        [],
        |r| r.get::<_, i64>(0),
    )?;
    match version {
        1 => {
            // A previous managed preview used the legacy queue. Move only
            // identified managed databases, atomically, with old workers stopped.
            tx.execute_batch("DROP TRIGGER IF EXISTS managed_admission;
                DROP INDEX IF EXISTS managed_queue_order;
                INSERT INTO managed_run_queue(run_id,input,agent,enqueued_at_ms,status,worker,expires_at_ms,fence,context)
                SELECT run_id,input,agent,enqueued_at_ms,status,worker,expires_at_ms,fence,context FROM run_queue;
                DELETE FROM run_queue;
                UPDATE managed_schema SET version=2;")?;
        }
        2 => (),
        _ => return Err("unsupported schema".into()),
    }
    tx.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS reject_legacy_enqueue BEFORE INSERT ON run_queue
        BEGIN SELECT RAISE(ABORT, 'dedicated managed database'); END;",
    )?;
    tx.execute_batch("CREATE TABLE IF NOT EXISTS managed_state(run TEXT PRIMARY KEY,data TEXT NOT NULL,due INTEGER);
    CREATE INDEX IF NOT EXISTS managed_due ON managed_state(due,run) WHERE due IS NOT NULL;
    CREATE INDEX IF NOT EXISTS managed_owner_events_v1 ON run_events(run_id,seq)
        WHERE json_extract(data,'$.event.name') IN ('run_ownership','run_ownership_aborted');
    CREATE TABLE IF NOT EXISTS managed_commands(run TEXT,id TEXT,hash TEXT,receipt TEXT,version INTEGER,PRIMARY KEY(run,id));
    CREATE INDEX IF NOT EXISTS managed_versions ON managed_commands(run,version);
    CREATE TABLE IF NOT EXISTS managed_cancel(run TEXT PRIMARY KEY,state TEXT NOT NULL,due INTEGER,attempt INTEGER NOT NULL);
    CREATE INDEX IF NOT EXISTS managed_cancel_due ON managed_cancel(due);
    CREATE TABLE IF NOT EXISTS managed_ops(run TEXT,key TEXT,hash TEXT,receipt TEXT,PRIMARY KEY(run,key));
    CREATE TABLE IF NOT EXISTS managed_inbox(run TEXT,source TEXT,id TEXT,generation INTEGER,key TEXT,expires INTEGER,PRIMARY KEY(run,source,id));
    CREATE TABLE IF NOT EXISTS managed_reports(run TEXT PRIMARY KEY, assessed_at INTEGER NOT NULL, data TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS managed_commits(run TEXT PRIMARY KEY,worker TEXT NOT NULL,fence INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS managed_timelines(run TEXT,generation INTEGER,data TEXT,PRIMARY KEY(run,generation));
    CREATE TABLE IF NOT EXISTS managed_edits(run TEXT,id TEXT,PRIMARY KEY(run,id));
    CREATE TABLE IF NOT EXISTS managed_deliveries(run TEXT,source TEXT,id TEXT,generation INTEGER,key TEXT,PRIMARY KEY(run,source,id));
    CREATE INDEX IF NOT EXISTS managed_delivery_lookup ON managed_deliveries(source,id);
    INSERT OR IGNORE INTO managed_deliveries SELECT run,source,id,generation,key FROM managed_inbox;
    CREATE INDEX IF NOT EXISTS managed_expiry ON managed_inbox(expires);")?;
    if !tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_table_info('managed_inbox') WHERE name='source_ms')",
        [],
        |r| r.get::<_, bool>(0),
    )? {
        tx.execute("ALTER TABLE managed_inbox ADD COLUMN source_ms INTEGER", [])?;
    }
    let lanes_missing = !tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='managed_lanes')",
        [],
        |row| row.get::<_, bool>(0),
    )?;
    // Scheduling hints only. Authorization still reads the ownership
    // journal. Serve the least recently claimed tenant, FIFO within a tenant.
    tx.execute_batch("CREATE TABLE IF NOT EXISTS managed_lanes(run TEXT PRIMARY KEY, tenant TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS managed_turns(tenant TEXT PRIMARY KEY, turn INTEGER NOT NULL UNIQUE);
        CREATE VIEW IF NOT EXISTS managed_ready AS
            SELECT q.*,q.rowid AS position,coalesce(t.turn,0) AS last_turn
            FROM managed_run_queue q LEFT JOIN managed_lanes l ON q.run_id=l.run
            LEFT JOIN managed_turns t ON coalesce(l.tenant,'')=t.tenant;
        CREATE TRIGGER IF NOT EXISTS managed_lane AFTER INSERT ON managed_run_queue
        BEGIN
            INSERT INTO managed_lanes(run,tenant)
                VALUES(NEW.run_id,coalesce((SELECT json_extract(data,'$.event.payload.tenant_id')
                FROM run_events WHERE run_id=NEW.run_id AND json_extract(data,'$.event.kind')='custom'
                AND json_extract(data,'$.event.name') IN ('run_ownership','run_ownership_aborted')
                ORDER BY seq DESC LIMIT 1),''));
        END;
        CREATE TRIGGER IF NOT EXISTS managed_next_turn AFTER UPDATE OF status ON managed_run_queue
        WHEN NEW.status='leased'
        BEGIN
            INSERT INTO managed_turns(tenant,turn)
            VALUES(coalesce((SELECT tenant FROM managed_lanes WHERE run=NEW.run_id),''),
                   (SELECT coalesce(max(turn),0)+1 FROM managed_turns))
            ON CONFLICT(tenant) DO UPDATE SET turn=excluded.turn;
        END;")?;
    if version == 1 || lanes_missing {
        let mut q = tx.prepare(
            "SELECT run_id FROM managed_run_queue WHERE status IN ('queued','paused','leased')",
        )?;
        for id in q.query_map([], |r| r.get::<_, String>(0))? {
            let id = id?;
            let lane = delivery_tenant(&tx, &id)?.unwrap_or_default();
            tx.execute(
                "INSERT OR REPLACE INTO managed_lanes VALUES(?,?)",
                params![id, lane],
            )?;
        }
    }
    tx.execute_batch("CREATE TABLE IF NOT EXISTS managed_capacity(slot INTEGER PRIMARY KEY, max_pending INTEGER NOT NULL);
    CREATE INDEX IF NOT EXISTS managed_queue_order ON managed_run_queue(status,enqueued_at_ms);
    CREATE TRIGGER IF NOT EXISTS managed_admission BEFORE INSERT ON managed_run_queue
    WHEN NEW.status IN ('queued','paused','leased') AND NOT EXISTS(SELECT 1 FROM managed_run_queue WHERE run_id=NEW.run_id)
    AND (SELECT COUNT(*) FROM managed_run_queue WHERE status IN ('queued','paused','leased')) >= (SELECT max_pending FROM managed_capacity WHERE slot=1)
    BEGIN SELECT RAISE(ABORT, 'managed queue full'); END;")?;
    tx.execute(
        "INSERT OR IGNORE INTO managed_capacity VALUES(1,?)",
        [capacity],
    )?;
    if tx.query_row(
        "SELECT max_pending FROM managed_capacity WHERE slot=1",
        [],
        |r| r.get::<_, usize>(0),
    )? != capacity
    {
        return Err("queue.capacity: workers must agree on admission limit".into());
    }
    let has_definitions: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('managed_run_queue')
         WHERE name='definition_version')",
        [],
        |r| r.get(0),
    )?;
    if !has_definitions {
        tx.execute(
            "ALTER TABLE managed_run_queue ADD COLUMN definition_version TEXT",
            [],
        )?;
    }
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS managed_definitions(
        version TEXT PRIMARY KEY, identity TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS managed_queue_definition
        ON managed_run_queue(definition_version,status,enqueued_at_ms);",
    )?;
    if let Some((version, identity)) = definition {
        tx.execute(
            "INSERT INTO managed_definitions VALUES(?1,?2) ON CONFLICT(version) DO NOTHING",
            params![version, identity],
        )?;
        let persisted: String = tx.query_row(
            "SELECT identity FROM managed_definitions WHERE version=?",
            [version],
            |r| r.get(0),
        )?;
        if persisted != identity {
            return Err(
                "definition version already registered with a different dispatch contract".into(),
            );
        }
    }
    schedules::initialize(&tx)?;
    inbox_page::initialize(&tx)?;
    if let Some(version) = adopted_version {
        tx.execute(
            "UPDATE managed_run_queue SET definition_version=? WHERE definition_version IS NULL",
            [version],
        )?;
        tx.execute(
            "UPDATE managed_schedules SET definition_version=? WHERE definition_version IS NULL",
            [version],
        )?;
    }
    tx.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS managed_definition_admission
        BEFORE INSERT ON managed_run_queue
        WHEN ((SELECT name FROM managed_task WHERE slot=1) LIKE 'managed-definition-family#%'
          AND (NEW.definition_version IS NULL OR NOT EXISTS(
            SELECT 1 FROM managed_definitions WHERE version=NEW.definition_version)))
        BEGIN SELECT RAISE(ABORT, 'registered definition version required'); END;",
    )?;
    tx.commit()?;
    Ok(())
}

use lc_agents::{
    executor::TaskConstraint,
    governance::{ToolGovernanceDecision, ToolGovernanceRequest, ToolGovernor},
    AgentExecutor, AgentStreamEvent,
};

struct RevisionGuard(Step);
#[async_trait]
impl ToolGovernor for RevisionGuard {
    async fn authorize(&self, _: &ToolGovernanceRequest) -> Result<ToolGovernanceDecision, String> {
        Ok(if self.0.current().await? {
            ToolGovernanceDecision::Allow
        } else {
            ToolGovernanceDecision::Pause {
                reason: "control version or ownership changed".into(),
            }
        })
    }
}
impl Step {
    /// Recover a trusted handoff at the admitted journal head or before a
    /// contiguous suffix of automatic wakes and lease claims. New controls,
    /// business events or a newer checkpoint invalidate an older handoff.
    pub fn recover(
        &self,
        input: crate::quality::RecoveryInput<'_>,
        saved: &crate::progress::HandoffRecord,
        read: impl FnMut(&crate::progress::ArtifactRef) -> Option<Vec<u8>>,
        redact: impl FnMut(&str) -> String,
    ) -> Result<crate::quality::RecoveredContext, crate::quality::RecoveryError> {
        if !self.binding_intact()
            || input.run_id != self.run_id
            || input.revision != self.version
            || input.journal_seq != self.journal_seq
        {
            return Err(crate::quality::RecoveryError::Stale);
        }
        let seq = saved
            .source_last_seq
            .ok_or(crate::quality::RecoveryError::Stale)?;
        if !(self.recovery_floor..=self.journal_seq).contains(&seq)
            || seq.checked_add(1) != Some(saved.source_event_count as u64)
        {
            return Err(crate::quality::RecoveryError::Stale);
        }
        // Keep the snapshot provenance at the actual saved position. Direct
        // RecoveryInput::rebuild callers still require exact equality.
        crate::quality::RecoveryInput {
            journal_seq: seq,
            ..input
        }
        .rebuild(saved, read, redact)
    }
    /// Bind restored context to an adaptive step as mandatory, untrusted data.
    /// The host supplies a conservative token bound including message framing.
    pub fn adaptive_context(
        &self,
        tenant: &str,
        step: &str,
        tokens: u64,
    ) -> Result<Option<lc_agents::adaptive_run::ContextItem>, String> {
        self.check_binding()?;
        if tenant.trim().is_empty()
            || step.trim().is_empty()
            || tokens == 0
            || self.tenant.as_deref().is_some_and(|owner| owner != tenant)
        {
            return Err("invalid recovery scope or token bound".into());
        }
        Ok(self.recovered.as_ref().map(|context| {
            let source = format!(
                "recovered-{:x}",
                Sha256::digest(
                    format!(
                        "{}:{}:{}:{}",
                        self.run_id, self.version, self.journal_seq, context.context
                    )
                    .as_bytes()
                )
            );
            lc_agents::adaptive_run::ContextItem::required(
                tenant,
                &source,
                &context.context,
                tokens,
            )
            .for_step(step)
        }))
    }
    fn model_input(&self) -> String {
        match &self.recovered {
            Some(context) => {
                serde_json::json!({"task": self.input,"recovered_context":context.context})
                    .to_string()
            }
            None => self.input.clone(),
        }
    }
    /// Run one isolated agent step. A newer revision invalidates the result
    /// and blocks further local tool dispatch until the next step attempt.
    /// External writes still require operation-specific idempotency.
    pub async fn invoke(&self, agent: &AgentExecutor) -> Result<String, String> {
        let scoped = self.scoped(agent).await?;
        tokio::select! {
            biased;
            changed = self.wait_until_invalidated() => {
                changed?;
                Err("superseded invocation".into())
            }
            result = scoped.invoke(self.model_input()) => {
                if !self.current().await? {
                    return Err("superseded invocation".into());
                }
                result.map_err(|e| e.to_string())
            }
        }
    }
    /// Stream version-tagged events to a host. Already delivered text cannot
    /// be withdrawn. A revision change interrupts consumption of old output.
    pub async fn stream(
        &self,
        agent: &AgentExecutor,
        mut emit: impl FnMut(u64, &AgentStreamEvent) + Send,
    ) -> Result<String, String> {
        use futures_util::StreamExt;
        let scoped = self.scoped(agent).await?;
        let mut events = scoped.stream(self.model_input());
        let invalidated = self.wait_until_invalidated();
        tokio::pin!(invalidated);
        loop {
            let item = tokio::select! {
                biased;
                changed = &mut invalidated => {
                    changed?;
                    return Err("superseded output".into());
                }
                item = events.next() => item,
            };
            let Some(item) = item else {
                return Err("stream ended without final answer".into());
            };
            let e = item.map_err(|e| e.to_string())?;
            if !self.current().await? {
                return Err("superseded output".into());
            }
            emit(self.version, &e);
            match e {
                AgentStreamEvent::FinalAnswer { content } => return Ok(content),
                AgentStreamEvent::Error { message } => return Err(message),
                _ => {}
            }
        }
    }
    async fn scoped(&self, agent: &AgentExecutor) -> Result<AgentExecutor, String> {
        if !self.current().await? {
            return Err("stale invocation".into());
        }
        let extra = (!self.instructions.is_empty()).then(|| {
            TaskConstraint::new(
                "managed_revision",
                self.version,
                self.run_id.clone(),
                "managed-command",
                self.instructions.join("\n"),
            )
        });
        let scoped = agent.guarded_for_task(Arc::new(RevisionGuard(self.clone())), extra)?;
        Ok(scoped.with_effect_ledger(Arc::new(ManagedEffects(self.clone()))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Fixture(Arc<AtomicUsize>);
    #[async_trait]
    impl ManagedTask for Fixture {
        async fn step(&self, c: Step) -> Result<Next, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            if !c.checkpoint.is_null() {
                return Ok(Next::Done(
                    json!([c.instructions, c.answer, c.expired]).to_string(),
                ));
            }
            match c.input.as_str() {
                "question" => Ok(Next::Wait(Wait::question("q", json!(1)))),
                "event" => Ok(Next::Wait(Wait::event("ci", "build", 60000, json!(1)))),
                "deadline" => Ok(Next::Wait(
                    Wait::question("late", json!(1)).until(now() - 1),
                )),
                _ => Ok(Next::Done(c.input)),
            }
        }
    }
    fn fixture() -> (tempfile::TempDir, RunService, Arc<AtomicUsize>) {
        let d = tempfile::tempdir().unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let r = open(d.path().join("db"), Fixture(count.clone())).unwrap();
        (d, r, count)
    }
    fn hint() -> Hint {
        Hint {
            run: "a".into(),
            source: "ci".into(),
            key: "build".into(),
            generation: 1,
            id: "e".into(),
            at_ms: now(),
        }
    }
    fn cmd(expected: u64, action: Action) -> Command {
        Command {
            id: format!("c{expected}"),
            expected,
            action,
        }
    }
    async fn start(r: &RunService, input: &str) {
        r.submit_with_id("a".into(), input.into()).await.unwrap();
        assert_eq!(r.process_one().await.unwrap().as_deref(), Some("a"));
    }
    #[tokio::test]
    async fn managed_commit_receipt_requires_the_claiming_worker_and_fence() {
        for input in ["question", "finished"] {
            let (_dir, service, _) = fixture();
            start(&service, input).await;
            let (worker, fence) = service
                .events("a")
                .await
                .unwrap()
                .into_iter()
                .rev()
                .find_map(|event| match event.event {
                    Event::RunClaimed { worker, fence, .. } => Some((worker, fence)),
                    _ => None,
                })
                .unwrap();
            let store = service.managed_store().unwrap();
            assert!(store.committed_by("a", &worker, fence).await.unwrap());
            assert!(!store.committed_by("a", "different", fence).await.unwrap());
            assert!(!store.committed_by("a", &worker, fence + 1).await.unwrap());
            assert!(!store.committed_by("b", &worker, fence).await.unwrap());
        }
    }
    #[tokio::test]
    async fn clock_jumps_admit_one_due_wake_and_no_catchup_burst() {
        let (_dir, service, _) = fixture();
        start(&service, "question").await;
        service.managed_store().unwrap().tx(|db|{
            let mut s=state(db,"a")?;
            let due=now()+60_000;
            s.wait.as_mut().unwrap().due=Some(due);
            for t in [due-1, due-30_000, due-1] {
                check_at(db,"a",&mut s,t)?;
                assert!(s.waiting);
                assert_eq!(status(db,"a")?,"paused");
            }
            for t in [due+3_600_000, due+7_200_000,due-1] {
                check_at(db,"a",&mut s,t)?;
                assert_eq!(status(db,"a")?,"queued");
            }
            assert_eq!(s.timeline.as_ref().unwrap().events.iter()
                .filter(|e|e.2==WaitEvent::Ready).count(),1);
            assert_eq!(db.query_row("SELECT count(*) FROM run_events WHERE run_id='a' AND json_extract(data,'$.event.kind')='run_resumed'",[],|r| r.get::<_,i64>(0))?,1);
            save(db,"a",&s)
        }).await.unwrap();
    }

    #[tokio::test]
    async fn early_callback_quota_reserves_space_for_other_sources() {
        let (_dir, service, _) = fixture();
        service
            .submit_with_id("a".into(), "event".into())
            .await
            .unwrap();
        service
            .managed_store()
            .unwrap()
            .tx(|db| {
                for i in 0..64 {
                    let mut h = hint();
                    h.id = i.to_string();
                    assert!(accept_hint(db, h)?);
                }
                assert!(accept_hint(db, hint()).is_err());
                let mut other = hint();
                other.source = "backup".into();
                assert!(accept_hint(db, other)?);
                Ok(())
            })
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn t01_t06_wait_releases_slot_and_answer_survives_reopen() {
        let (d, r, c) = fixture();
        start(&r, "question").await;
        let short = r.submit("short".into()).await.unwrap();
        assert_eq!(r.process_one().await.unwrap(), Some(short));
        assert!(r.process_one().await.unwrap().is_none());
        assert_eq!(c.load(Ordering::SeqCst), 2);
        let edit = cmd(0, Action::Revise { text: "new".into() });
        let receipt = r.command("a", None, edit.clone()).await.unwrap();
        assert_eq!(receipt, r.command("a", None, edit).await.unwrap());
        assert!(r.command("a", None, cmd(0, Action::Cancel)).await.is_err());
        drop(r);
        let r = open(d.path().join("db"), Fixture(c.clone())).unwrap();
        r.recover_unfinished().await.unwrap();
        assert!(r.process_one().await.unwrap().is_none());
        assert!(r
            .command(
                "a",
                None,
                cmd(
                    1,
                    Action::Answer {
                        generation: 1,
                        key: "wrong".into(),
                        value: json!(1)
                    }
                )
            )
            .await
            .is_err());
        let answer = cmd(
            1,
            Action::Answer {
                generation: 1,
                key: "q".into(),
                value: json!("yes"),
            },
        );
        r.command("a", None, answer.clone()).await.unwrap();
        r.command("a", None, answer).await.unwrap();
        r.process_one().await.unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 3);
        assert!(r.events("a").await.unwrap().iter().any(|e|matches!(&e.event,Event::RunFinished{output,..} if output==&json!([["new"],"yes",false]).to_string())));
    }
    #[tokio::test]
    async fn t02_t04_early_event_two_workers_advance_once() {
        let (d, r, c) = fixture();
        r.submit_with_id("a".into(), "event".into()).await.unwrap();
        assert!(r.notify_hint(None, hint()).await.unwrap());
        assert!(!r.notify_hint(None, hint()).await.unwrap());
        r.process_one().await.unwrap();
        let other = open(d.path().join("db"), Fixture(c.clone())).unwrap();
        let (one, two) = tokio::join!(r.process_one(), other.process_one());
        assert_ne!(one.unwrap().is_some(), two.unwrap().is_some());
        assert_eq!(c.load(Ordering::SeqCst), 2);
        assert!(!r.notify_hint(None, hint()).await.unwrap());
    }
    #[tokio::test]
    async fn t04_signed_callback_ownership_and_duplicate() {
        let (_d, r, _) = fixture();
        let r = r.with_multi_tenant(true);
        let p = Principal::new("a", "alice");
        r.submit_with_id_as(&p, "a".into(), "event".into())
            .await
            .unwrap();
        r.process_one().await.unwrap();
        let body = serde_json::to_vec(&hint()).unwrap();
        let secret = [4; 32];
        let mut h = Hmac::<Sha256>::new_from_slice(&secret).unwrap();
        h.update(&body);
        let sig = h.finalize().into_bytes();
        let stale = serde_json::to_vec(&Hint {
            at_ms: now() - 301_000,
            ..hint()
        })
        .unwrap();
        let mut old = Hmac::<Sha256>::new_from_slice(&secret).unwrap();
        old.update(&stale);
        assert!(r
            .signed_hint(
                Some(&p),
                "ci",
                &secret,
                &stale,
                &old.finalize().into_bytes()
            )
            .await
            .is_err());
        assert!(r
            .signed_hint(Some(&p), "ci", &secret, &[0; 4097], &sig)
            .await
            .is_err());
        let foreign = Principal::new("b", "alice");
        assert!(r
            .signed_hint(Some(&foreign), "ci", &secret, &body, &sig)
            .await
            .is_err());
        assert!(r
            .signed_hint(Some(&p), "ci", &secret, &body, &[0; 32])
            .await
            .is_err());
        assert!(r
            .signed_hint(Some(&p), "ci", &secret, &body, &sig)
            .await
            .unwrap());
        assert!(!r
            .signed_hint(Some(&p), "ci", &secret, &body, &sig)
            .await
            .unwrap());
    }
    #[tokio::test]
    async fn t05_deadline_flag_is_durable() {
        let (_d, r, _) = fixture();
        start(&r, "deadline").await;
        r.process_one().await.unwrap();
        assert!(r
            .events("a")
            .await
            .unwrap()
            .iter()
            .any(|e| matches!(&e.event,Event::RunFinished{output,..} if output.contains("true"))));
    }
    #[tokio::test]
    async fn t09_manual_hold_latches_and_cancel_wins() {
        for cancel in [false, true] {
            let (_d, r, c) = fixture();
            start(&r, "event").await;
            r.pause("a").await.unwrap();
            assert!(r.notify_hint(None, hint()).await.unwrap());
            assert!(r.managed_view("a", None).await.unwrap().input_ready);
            assert!(r.process_one().await.unwrap().is_none());
            if cancel {
                r.cancel("a").await.unwrap();
                assert!(r.resume("a").await.is_err());
                assert!(!r.notify_hint(None, hint()).await.unwrap());
            } else {
                r.resume("a").await.unwrap()
            }
            r.process_one().await.unwrap();
            assert_eq!(c.load(Ordering::SeqCst), if cancel { 1 } else { 2 });
        }
    }
    struct VerifiedTask;
    #[async_trait]
    impl ManagedTask for VerifiedTask {
        async fn recover_context(
            &self,
            step: &Step,
        ) -> Result<Option<crate::quality::RecoveredContext>, String> {
            assert!(step.journal_seq > 0);
            Ok(Some(crate::quality::RecoveredContext {
                context: "restored".into(),
                omitted: vec![],
            }))
        }
        async fn step(&self, step: Step) -> Result<Next, String> {
            if step.generation == 1 {
                return Ok(Next::Wait(Wait::timer(0, json!(1))));
            }
            assert!(step.model_input().contains("restored"));
            let item = step.adaptive_context("tenant", "review", 20)?.unwrap();
            assert!(item.required && !item.system);
            assert_eq!(item.step.as_deref(), Some("review"));
            Ok(Next::Done("must not publish".into()))
        }
        async fn completion_evidence(
            &self,
            step: &Step,
            _: &str,
        ) -> Result<Option<crate::quality::EvidenceWindow>, String> {
            crate::quality::EvidenceWindow::new(
                &step.run_id,
                step.version,
                now() + 60000,
                vec![crate::quality::Criterion {
                    id: "required".into(),
                    source: "host".into(),
                    resource: "order".into(),
                    verifier: "v1".into(),
                    required: true,
                    ttl_ms: 1000,
                }],
            )
            .map(Some)
        }
    }
    #[tokio::test]
    async fn resumed_context_evidence_and_metrics_survive_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let reopen = || open(dir.path().join("db"), VerifiedTask).unwrap();
        start(&reopen(), "input").await;
        let service = reopen();
        service.process_one().await.unwrap();
        let events = service.events("a").await.unwrap();
        assert!(
            matches!(&events.last().unwrap().event,Event::RunFailed{error} if error.contains("evidence"))
        );
        let metrics = service.managed_metrics().unwrap();
        assert!(metrics.render(0).contains("lc_wait_samples_total 1"));
        let t = reopen().wait_timeline("a", None, 1).await.unwrap().unwrap();
        assert_eq!(
            t.measure_recorded().unwrap().blockers,
            ["business verification failed"]
        );
        assert!(metrics.render(0).contains("lc_wait_blocked_total 1"));
        assert!(metrics.render(0).contains("lc_wait_samples_total 1"));
    }
    struct Gate(tokio::sync::mpsc::Sender<Step>, Arc<tokio::sync::Notify>);
    #[async_trait]
    impl ManagedTask for Gate {
        async fn step(&self, c: Step) -> Result<Next, String> {
            if c.version > 0 {
                assert_eq!(c.reserve("old", &json!(1)).await?, Permit::Unknown);
                c.confirm("old", json!("found")).await?;
                assert_eq!(
                    c.reserve("old", &json!(1)).await?,
                    Permit::Confirmed(json!("found"))
                );
                return Ok(Next::Done("edited".into()));
            }
            assert_eq!(c.reserve("old", &json!(1)).await?, Permit::Send);
            self.0.send(c).await.unwrap();
            self.1.notified().await;
            Ok(Next::Done("stale".into()))
        }
    }
    #[tokio::test]
    async fn t08_t10_t11_edit_fences_stale_action_and_result() {
        let d = tempfile::tempdir().unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let gate = Arc::new(tokio::sync::Notify::new());
        let r = Arc::new(open(d.path().join("db"), Gate(tx, gate.clone())).unwrap());
        r.submit_with_id("a".into(), "x".into()).await.unwrap();
        let worker = r.clone();
        let h = tokio::spawn(async move { worker.process_one().await });
        let c = tokio::time::timeout(Duration::from_secs(10), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(
            r.command(
                "a",
                None,
                cmd(
                    0,
                    Action::Append {
                        text: "stop".into()
                    }
                )
            )
            .await
            .unwrap()
            .in_flight
        );
        assert!(!c.current().await.unwrap());
        assert!(c.reserve("late", &json!(2)).await.is_err());
        gate.notify_one();
        h.await.unwrap().unwrap();
        r.process_one().await.unwrap();
        assert!(r
            .events("a")
            .await
            .unwrap()
            .iter()
            .any(|e| matches!(&e.event,Event::RunFinished{output,..} if output=="edited")));
    }
}

#[cfg(test)]
mod integration {
    use super::*;
    use lc_agents::{AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent};
    use lc_core::runnables::RunnableConfig;
    use std::collections::HashMap;
    use tokio::sync::Notify;
    struct Delayed(Arc<Notify>, Arc<Notify>);
    #[async_trait]
    impl BaseAgent for Delayed {
        async fn plan(
            &self,
            steps: &[AgentStep],
            _: &HashMap<String, String>,
            _: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            if steps.is_empty() {
                self.0.notify_one();
                self.1.notified().await;
                return Ok(AgentOutput::Finish(AgentFinish::new("obsolete", "")));
            }
            assert!(serde_json::to_string(steps).unwrap().contains("revised"));
            Ok(AgentOutput::Finish(AgentFinish::new("ok", "")))
        }
    }
    struct Agent(AgentExecutor, bool);
    #[async_trait]
    impl ManagedTask for Agent {
        async fn step(&self, c: Step) -> Result<Next, String> {
            if self.1 {
                c.stream(&self.0, |_, _| {}).await.map(Next::Done)
            } else {
                c.invoke(&self.0).await.map(Next::Done)
            }
        }
    }
    #[tokio::test]
    async fn t08_control_http_replans_regular_and_stream() {
        use axum::{body::Body, http::Request};
        use tower::ServiceExt;
        for streaming in [false, true] {
            let d = tempfile::tempdir().unwrap();
            let (began, go) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
            let agent = AgentExecutor::new(Arc::new(Delayed(began.clone(), go.clone())), vec![]);
            let r = Arc::new(open(d.path().join("db"), Agent(agent, streaming)).unwrap());
            r.submit_with_id("edit".into(), "input".into())
                .await
                .unwrap();
            let worker = r.clone();
            let handle = tokio::spawn(async move { worker.process_one().await });
            tokio::time::timeout(Duration::from_secs(15), began.notified())
                .await
                .unwrap();
            let response=crate::runs::router(r.clone()).oneshot(Request::post("/v1/runs/edit/control").header("Content-Type","application/json").body(Body::from(r#"{"id":"rev","expected":0,"action":{"type":"revise","text":"revised"}}"#)).unwrap()).await.unwrap();
            assert_eq!(response.status(), 200);
            // Keep the stale provider silent: the streaming worker must
            // return promptly without waiting for an obsolete upstream event.
            if !streaming {
                go.notify_one();
            }
            tokio::time::timeout(Duration::from_secs(10), handle)
                .await
                .expect("superseded worker did not stop")
                .unwrap()
                .unwrap();
            tokio::time::timeout(Duration::from_secs(15), r.process_one())
                .await
                .unwrap()
                .unwrap();
            let events = r.events("edit").await.unwrap();
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event,Event::RunFinished{output,..} if output=="ok")),
                "{events:?}"
            );
            let outputs: Vec<_> = events
                .iter()
                .filter_map(|e| match &e.event {
                    Event::RunFinished { output, .. } => Some(output.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(outputs, ["ok"]);
            assert_eq!(r.managed_view("edit", None).await.unwrap().applied, 1);
        }
    }
}

#[cfg(test)]
mod limits {
    use super::*;
    struct Empty;
    #[async_trait]
    impl ManagedTask for Empty {
        async fn step(&self, _: Step) -> Result<Next, String> {
            Ok(Next::Done(String::new()))
        }
    }
    #[tokio::test]
    async fn managed_preview_upgrade_preserves_work_and_is_repeatable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preview");
        let preview = open(&path, Empty).unwrap();
        preview
            .submit_with_id("job".into(), "hello".into())
            .await
            .unwrap();
        drop(preview);
        let db = Connection::open(&path).unwrap();
        db.execute_batch(
            "BEGIN IMMEDIATE;
            DROP TRIGGER reject_legacy_enqueue;
            DROP VIEW managed_ready;
            DROP TABLE managed_lanes;
            DROP TABLE managed_turns;
            INSERT INTO run_queue SELECT run_id,input,agent,enqueued_at_ms,status,worker,expires_at_ms,fence,context FROM managed_run_queue;
            DROP TABLE managed_run_queue;
            UPDATE managed_schema SET version=1;
            COMMIT;",
        )
        .unwrap();
        // A failure before commit must leave the original row and version intact.
        assert!(open_with_capacity(&path, Empty, 1).is_err());
        assert_eq!(
            db.query_row("SELECT count(*) FROM run_queue", [], |r| r.get::<_, i64>(0))
                .unwrap(),
            1
        );
        assert_eq!(
            db.query_row("SELECT version FROM managed_schema", [], |r| r
                .get::<_, i64>(0))
                .unwrap(),
            1
        );
        drop(open(&path, Empty).unwrap());
        let current = open(&path, Empty).unwrap();
        assert_eq!(
            db.query_row("SELECT count(*) FROM run_queue", [], |r| r.get::<_, i64>(0))
                .unwrap(),
            0
        );
        assert_eq!(current.process_one().await.unwrap().as_deref(), Some("job"));
        assert!(current.process_one().await.unwrap().is_none());
    }
    #[tokio::test]
    async fn t18_t19_t29_capacity_migration_and_admission() {
        assert!(open(":memory:", Empty).is_err());
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("queue.sqlite");
        let r = open_with_capacity(&path, Empty, 1).unwrap();
        assert!(open_with_capacity(&path, Empty, 2).is_err());
        r.submit("one".into()).await.unwrap();
        assert!(r.submit("two".into()).await.is_err());
        r.process_one().await.unwrap();
        r.submit("three".into()).await.unwrap();
        let orphan = d.path().join("journal-only.sqlite");
        SqliteRunJournal::new(&orphan).unwrap();
        Connection::open(&orphan).unwrap().execute(
            "INSERT INTO run_events(run_id,seq,at_ms,root_run_id,data) VALUES('old',0,0,'old','{}')", []
        ).unwrap();
        assert!(open(&orphan, Empty).is_err());
        let legacy = d.path().join("legacy.sqlite");
        let _scheduler = SqliteRunScheduler::new(&legacy).unwrap();
        let db = Connection::open(&legacy).unwrap();
        db.execute("INSERT INTO run_queue(run_id,input,enqueued_at_ms,status) VALUES('old','work',1,'paused')",[]).unwrap();
        assert!(open(&legacy, Empty).is_err());
        assert_eq!(
            db.query_row("SELECT status FROM run_queue WHERE run_id='old'", [], |r| r
                .get::<_, String>(0))
                .unwrap(),
            "paused"
        );
    }
}

#[cfg(test)]
mod remote_cancel_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Pending(Arc<AtomicUsize>);
    #[async_trait]
    impl ManagedTask for Pending {
        async fn cancel_remote(&self, _: &str, _: Option<&str>) -> Result<String, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err("lost response".into())
        }
        async fn reconcile_cancel(&self, _: &str, _: Option<&str>) -> Result<String, String> {
            Ok("completed".into())
        }
        async fn step(&self, _: Step) -> Result<Next, String> {
            Ok(Next::Wait(Wait::question("q", Value::Null)))
        }
    }
    #[tokio::test]
    async fn t07_cancel_is_durable_and_ambiguous_send_is_never_retried() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("q");
        let sends = Arc::new(AtomicUsize::new(0));
        let first = open(&path, Pending(sends.clone())).unwrap();
        let id = first.submit("check".into()).await.unwrap();
        first.process_one().await.unwrap();
        first.cancel(&id).await.unwrap();
        let other = open(&path, Pending(sends.clone())).unwrap();
        let (a, b) = tokio::join!(
            first.reconcile_cancellation(),
            other.reconcile_cancellation()
        );
        assert_ne!(a.unwrap(), b.unwrap());
        assert_eq!(
            first
                .managed_view(&id, None)
                .await
                .unwrap()
                .remote_cancel
                .as_deref(),
            Some("unknown")
        );
        drop(first);
        Connection::open(&path)
            .unwrap()
            .execute("UPDATE managed_cancel SET due=0", [])
            .unwrap();
        other.reconcile_cancellation().await.unwrap();
        let v = other.managed_view(&id, None).await.unwrap();
        assert_eq!(v.status, "cancelled");
        assert_eq!(v.remote_cancel.as_deref(), Some("completed"));
        assert_eq!(sends.load(Ordering::SeqCst), 1);
    }
}

struct ManagedEffects(Step);

#[async_trait]
impl lc_agents::executor::EffectLedger for ManagedEffects {
    async fn reserve(
        &self,
        key: &str,
        parameters: &Value,
    ) -> Result<lc_agents::executor::EffectPermit, String> {
        use lc_agents::executor::EffectPermit;
        match self.0.reserve(key, parameters).await? {
            Permit::Send => Ok(EffectPermit::Send),
            Permit::Unknown => Ok(EffectPermit::Unknown),
            Permit::Confirmed(receipt) => receipt
                .get("output")
                .and_then(Value::as_str)
                .map(|s| EffectPermit::Confirmed(s.to_owned()))
                .ok_or_else(|| "invalid tool effect receipt".into()),
        }
    }
    async fn confirm(&self, key: &str, output: &str) -> Result<(), String> {
        self.0
            .confirm(key, serde_json::json!({"output":output}))
            .await
    }
}
