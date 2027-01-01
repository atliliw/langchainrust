//! Adapter boundary for custom managed storage. A claim owns a fenced attempt.
//! Implementations must check tenant, lease, revision and cancellation inside
//! each mutation, and commit the transition and its journal entry atomically.
use super::{Command, ManagedTask, Next, Permit, Receipt, Step, StepBinding, StepStore};
use crate::quality::{EvidenceWindow, WaitEvent};
use async_trait::async_trait;
use lc_core::Principal;
use serde_json::Value;
use std::{sync::Arc, time::Duration};

/// Durable state supplied by the store, never by the prompt.
#[derive(Default)]
pub struct Claim {
    /// Stable run identifier.
    pub run_id: String,
    /// Authenticated tenant.
    pub tenant: Option<String>,
    /// Original request.
    pub input: String,
    /// Current control revision.
    pub revision: u64,
    /// Unique monotonic attempt generation.
    pub generation: u64,
    /// Latest journal sequence.
    pub sequence: u64,
    /// Last non-scheduling journal event.
    pub recovery_floor: u64,
    /// Last committed continuation.
    pub checkpoint: Value,
    /// True even for a continuation carrying a JSON null checkpoint.
    pub continuation: bool,
    /// Effective user instructions.
    pub instructions: Vec<String>,
    /// Validated question key and answer.
    pub answer: Option<(String, Value)>,
    /// Whether the wait deadline elapsed.
    pub expired: bool,
}

/// A fenced final decision. The store must recheck evidence freshness at commit.
pub enum Transition {
    /// Persist the wait and release the lease.
    Wait(super::Wait),
    /// Publish only if evidence is still valid and no operations are unresolved.
    Complete(String, Option<EvidenceWindow>),
    /// Fail without publishing a candidate.
    Failed(String),
    /// Suspend until uncertain operations have been reconciled.
    Verify(Vec<String>),
}

/// Bound to one claim. A store may use opaque fencing tokens internally.
#[async_trait]
pub trait Attempt: Send + Sync {
    /// Storage clock used for evidence.
    async fn now_ms(&self) -> Result<u64, String>;
    /// Check lease and current controls.
    async fn current(&self) -> Result<bool, String>;
    /// Renew only this claim. Return an error on lost ownership.
    async fn renew(&self) -> Result<(), String>;
    /// Reserve under the run, checking the digest even for existing receipts.
    async fn reserve(&self, key: &str, digest: &str) -> Result<Permit, String>;
    /// Persist an immutable receipt.
    async fn confirm(&self, key: &str, receipt: Value) -> Result<(), String>;
    /// List unconfirmed effects for this run.
    async fn unresolved(&self) -> Result<Vec<String>, String>;
    /// Record one cost or wait event.
    async fn account(&self, event: WaitEvent) -> Result<(), String>;
    /// The worker renews until this call starts. Fence the commit inside the transaction.
    /// Atomically commit or discard superseded output and release this claim.
    async fn finish(&self, decision: Transition) -> Result<(), String>;
}

/// Atomic managed backend. Each instance is scoped to one task definition.
#[async_trait]
pub trait ManagedBackend: Send + Sync {
    /// Fail before dispatch if the stored contract or required features differ.
    async fn bind(&self, identity: Option<&str>, required: &[&str]) -> Result<(), String>;
    /// Admit with a stable ID, checking ownership on duplicates.
    async fn submit(&self, who: &Principal, id: &str, input: &str) -> Result<(), String>;
    /// Atomically apply an authorized, versioned, idempotent command.
    /// A replay must preserve supersession, expiry and cancellation status
    /// even when a later revision has been observed. Check question identity,
    /// generation and deadline against stored state in this transaction.
    async fn command(&self, who: &Principal, id: &str, command: Command)
        -> Result<Receipt, String>;
    /// Return a lease and renewal period, or None if idle.
    async fn claim(&self) -> Result<Option<(Claim, Arc<dyn Attempt>, Duration)>, String>;
}

/// Drives public ManagedTask implementations without SQLite-specific construction.
pub struct BackendWorker<B, T> {
    backend: B,
    task: Arc<T>,
}

impl<B: ManagedBackend, T: ManagedTask> BackendWorker<B, T> {
    /// Validate the task contract and host-required optional capabilities.
    pub async fn open(backend: B, task: T, required: &[&str]) -> Result<Self, String> {
        backend
            .bind(task.dispatch_identity()?.as_deref(), required)
            .await?;
        Ok(Self {
            backend,
            task: Arc::new(task),
        })
    }
    /// Submit an authenticated task.
    pub async fn submit(&self, who: &Principal, id: &str, input: &str) -> Result<(), String> {
        if !lc_agents::durable::is_valid_run_id(id)
            || !super::valid(&who.tenant_id)
            || !super::valid(&who.subject)
            || input.trim().is_empty()
            || input.len() > super::COMMAND_BYTES
        {
            return Err("invalid managed admission".into());
        }
        self.backend.submit(who, id, input).await
    }
    /// Apply a control after task-specific validation.
    pub async fn command(
        &self,
        who: &Principal,
        id: &str,
        command: Command,
    ) -> Result<Receipt, String> {
        if !lc_agents::durable::is_valid_run_id(id)
            || !super::valid(&who.tenant_id)
            || !super::valid(&who.subject)
            || command.id.starts_with("internal-")
            || command.validated_body().is_err()
        {
            return Err("invalid managed command".into());
        }
        super::validate_control(self.task.clone(), command.action.clone()).await?;
        self.backend.command(who, id, command).await
    }
    /// Execute one fenced step, keeping renewal independent of task I/O.
    pub async fn process_one(&self) -> Result<Option<String>, String> {
        let Some((claim, attempt, period)) = self.backend.claim().await? else {
            return Ok(None);
        };
        if period.is_zero()
            || claim.recovery_floor > claim.sequence
            || claim.generation == 0
            || !lc_agents::durable::is_valid_run_id(&claim.run_id)
            || claim
                .tenant
                .as_deref()
                .is_some_and(|tenant| !super::valid(tenant))
            || claim.input.trim().is_empty()
            || claim.input.len() > super::COMMAND_BYTES
        {
            return Err("invalid backend claim".into());
        }
        let id = claim.run_id.clone();
        let (answer_key, answer) = if claim.expired {
            (None, None)
        } else {
            claim
                .answer
                .map(|(k, v)| (Some(k), Some(v)))
                .unwrap_or_default()
        };
        let mut step = Step {
            binding: StepBinding {
                run: id.clone(),
                tenant: claim.tenant.clone(),
                revision: claim.revision,
                generation: claim.generation,
                journal_seq: claim.sequence,
            },
            run_id: claim.run_id,
            tenant: claim.tenant,
            input: claim.input,
            version: claim.revision,
            generation: claim.generation,
            journal_seq: claim.sequence,
            recovery_floor: claim.recovery_floor,
            checkpoint: claim.checkpoint,
            instructions: claim.instructions,
            answer,
            answer_key,
            expired: claim.expired,
            recovered: None,
            store: StepStore::External(attempt.clone()),
            fence: claim.generation,
        };
        let heartbeat = async {
            loop {
                tokio::time::sleep(period).await;
                if let Err(error) = attempt.renew().await {
                    return error;
                }
            }
        };
        // Storage reads during assessment may span several renewal periods.
        // Never race a potentially irreversible finish against a lost heartbeat.
        let prepare = async {
            if claim.continuation && !attempt.current().await? {
                return Err("stale claim before recovery".to_owned());
            }
            let work = async {
                if claim.continuation {
                    step.recovered = self.task.recover_context(&step).await?;
                }
                if !step.current().await? {
                    return Err("stale claim".to_owned());
                }
                let result = self.task.step(step.clone()).await?;
                if !step.current().await? {
                    return Err("superseded step".into());
                }
                match result {
                    Next::Wait(wait) => Ok((Next::Wait(wait), None)),
                    Next::Done(output) => self.task.assess_candidate(&step, output).await,
                }
            };
            let result = work.await;
            prepare_transition(&step, attempt.as_ref(), result).await
        };
        let decision = tokio::select! {
            result = prepare => result?,
            error = heartbeat => return Err(error),
        };
        attempt.finish(decision).await?;
        Ok(Some(id))
    }
}

async fn prepare_transition(
    step: &Step,
    attempt: &dyn Attempt,
    result: Result<(Next, Option<EvidenceWindow>), String>,
) -> Result<Transition, String> {
    let terminal = match result {
        Ok((Next::Wait(wait), _)) => {
            let state = super::State {
                version: step.version,
                applied: step.version,
                dispatched: step.generation,
                instructions: step.instructions.clone(),
                ..Default::default()
            };
            match super::prepare_next(&step.run_id, &state, Next::Wait(wait.clone())) {
                Ok(_) => return Ok(Transition::Wait(wait)),
                Err(reason) => Err(reason),
            }
        }
        Ok((Next::Done(output), window)) => Ok((output, window)),
        Err(reason) => Err(reason),
    };
    let pending = attempt.unresolved().await?;
    if !pending.is_empty() {
        return Ok(Transition::Verify(pending));
    }
    match terminal {
        Ok((output, window)) => {
            if let Some(evidence) = &window {
                let now = attempt.now_ms().await?;
                if let Err(reason) = evidence.verify_completion(&step.run_id, step.version, now) {
                    return Ok(Transition::Failed(reason));
                }
            }
            Ok(Transition::Complete(output, window))
        }
        Err(reason) => Ok(Transition::Failed(reason)),
    }
}
