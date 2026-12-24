//! Run scheduling port and its in-process implementation.
//!
//! The framework owns the *contract*, not a distributed queue. A shared queue
//! (Postgres, Redis, SQS, ...) implements [`RunScheduler`] in an optional
//! adapter crate; the default build only ships [`InProcessScheduler`].

use super::failpoint::{hit, Failpoint, SharedFailpoints};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// One queued run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunRequest {
    /// Stable run id the worker will execute.
    pub run_id: String,
    /// Task input.
    pub input: String,
    /// Optional agent/worker class name.
    pub agent: Option<String>,
    /// Fencing generation of the current lease. `claim` increments it; a worker
    /// that stalls past its lease can no longer complete or pause the run.
    pub fence: u64,
    /// Lease expiry granted by the scheduler (Unix ms); 0 when not leased.
    /// The journal claim uses this exact value, not a recomputed one.
    pub expires_at_ms: u64,
    /// Enqueue time (Unix ms).
    pub enqueued_at_ms: u64,
    /// Optional bounded context (for example a rendered handoff) shown to the
    /// runner before the task input. Kept out of the journal `RunStarted.input`
    /// so the recorded goal stays the original task.
    pub context: Option<String>,
}

impl RunRequest {
    /// Creates a request stamped with the current time.
    pub fn new(run_id: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            input: input.into(),
            agent: None,
            fence: 0,
            expires_at_ms: 0,
            enqueued_at_ms: now_ms(),
            context: None,
        }
    }

    /// Attaches bounded context for the runner (not part of the recorded task
    /// input, and never a grant of permissions).
    pub fn with_context(mut self, context: Option<String>) -> Self {
        self.context = context;
        self
    }

    /// Sets the fencing generation (used when recovery seeds a fresh queue
    /// from a persistent journal).
    pub fn with_fence(mut self, fence: u64) -> Self {
        self.fence = fence;
        self
    }

    /// Sets the agent/worker class name.
    pub fn with_agent(mut self, agent: impl Into<String>) -> Self {
        self.agent = Some(agent.into());
        self
    }
}

/// Current state of a queued run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunRequestStatus {
    /// Waiting for a worker.
    Queued,
    /// Leased by a worker until the contained Unix-ms deadline.
    Leased {
        /// Worker that holds the lease.
        worker: String,
        /// Lease expiry (Unix ms).
        expires_at_ms: u64,
    },
    /// Finished successfully.
    Completed,
    /// Paused until an external condition changes; not claimable.
    Paused,
    /// Cancelled by the caller.
    Cancelled,
}

/// Scheduler failure.
#[derive(Debug, thiserror::Error)]
pub enum SchedulerError {
    /// Backend failure.
    #[error("run scheduler: {0}")]
    Backend(String),
    /// The request does not exist.
    #[error("run not found: {0}")]
    NotFound(String),
    /// Another worker holds a live lease.
    #[error("run {run_id} is leased by another worker")]
    Leased {
        /// Run id.
        run_id: String,
    },
}

/// Queue contract for durable runs.
///
/// # Implementing a backend
///
/// The framework ships [`InProcessScheduler`] and (with the `sqlite-store`
/// feature) `SqliteRunScheduler`. A shared queue is application infrastructure:
/// implement this trait against the queue you already operate. `claim` must be
/// atomic across workers (a conditional update or an equivalent lock), leases
/// must expire, and `heartbeat` must only extend a lease still owned by the same
/// worker. The lease only decides who may advance the local run; it does not
/// de-duplicate external side effects.
#[async_trait]
pub trait RunScheduler: Send + Sync {
    /// Enqueues a run. Re-enqueuing a completed or cancelled run is a no-op.
    async fn enqueue(&self, request: RunRequest) -> Result<(), SchedulerError>;
    /// Enqueues a run only when the id does not exist. Returns `true` when this
    /// call inserted it; implementations must make the check atomic.
    async fn enqueue_if_absent(&self, request: RunRequest) -> Result<bool, SchedulerError> {
        let _ = request;
        Err(SchedulerError::Backend(
            "this scheduler does not implement atomic insert".to_string(),
        ))
    }
    /// Claims the oldest run whose lease is free or expired.
    async fn claim(
        &self,
        worker: &str,
        lease: Duration,
    ) -> Result<Option<RunRequest>, SchedulerError>;
    /// Extends the lease. Returns the new expiry when `worker` still owns an
    /// unexpired lease with `fence`; `None` otherwise.
    async fn heartbeat(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
        lease: Duration,
    ) -> Result<Option<u64>, SchedulerError>;
    /// Marks a run completed.
    async fn complete(&self, run_id: &str) -> Result<(), SchedulerError>;
    /// Marks a run completed only while `worker` still holds its lease.
    ///
    /// Backends that do not model ownership keep the old behavior; durable
    /// backends should reject a stale worker instead of overwriting the new
    /// owner's state.
    async fn complete_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let _ = (worker, fence);
        self.complete(run_id).await
    }
    /// Marks a run paused while `worker` still holds an unexpired lease with
    /// the given fencing generation.
    async fn pause_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let _ = (run_id, worker, fence);
        Err(SchedulerError::Backend(
            "pausing is not supported by this scheduler".to_string(),
        ))
    }
    /// Pauses a queued run before a worker claims it.
    ///
    /// A leased run cannot be paused here because another worker owns it; the
    /// service asks the runner to request a cooperative pause at its next
    /// boundary instead.
    async fn pause(&self, run_id: &str) -> Result<(), SchedulerError> {
        let _ = run_id;
        Err(SchedulerError::Backend(
            "pausing queued runs is not supported by this scheduler".to_string(),
        ))
    }
    /// Moves a paused run back to the queue.
    async fn resume(&self, run_id: &str) -> Result<(), SchedulerError> {
        let _ = run_id;
        Err(SchedulerError::Backend(
            "resume is not supported by this scheduler".to_string(),
        ))
    }
    /// Cancels a run (even while leased).
    async fn cancel(&self, run_id: &str) -> Result<(), SchedulerError>;
    /// Returns the current state.
    async fn status(&self, run_id: &str) -> Result<Option<RunRequestStatus>, SchedulerError>;
    /// Returns the stored request (input and fence), when the backend keeps it.
    async fn request(&self, run_id: &str) -> Result<Option<RunRequest>, SchedulerError> {
        let _ = run_id;
        Err(SchedulerError::Backend(
            "this scheduler does not expose queued requests".to_string(),
        ))
    }
}

/// In-process scheduler for tests and single-process workers.
#[derive(Default)]
pub struct InProcessScheduler {
    entries: Mutex<HashMap<String, (RunRequest, RunRequestStatus)>>,
    failpoints: SharedFailpoints,
}

impl InProcessScheduler {
    /// Creates an empty scheduler.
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

    fn entries(
        &self,
    ) -> std::sync::MutexGuard<'_, HashMap<String, (RunRequest, RunRequestStatus)>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[async_trait]
impl RunScheduler for InProcessScheduler {
    async fn enqueue(&self, request: RunRequest) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        match entries.get_mut(&request.run_id) {
            Some((stored, status @ RunRequestStatus::Paused)) => {
                // Recovery/resume re-enqueues a paused run.
                stored.fence = stored.fence.max(request.fence);
                *status = RunRequestStatus::Queued;
                return Ok(());
            }
            Some((stored, RunRequestStatus::Queued | RunRequestStatus::Leased { .. })) => {
                // A restarted queue may need to catch up with the journal's
                // fencing generation.
                stored.fence = stored.fence.max(request.fence);
                return Ok(());
            }
            Some((_, RunRequestStatus::Completed | RunRequestStatus::Cancelled)) => return Ok(()),
            None => {}
        }
        entries.insert(request.run_id.clone(), (request, RunRequestStatus::Queued));
        Ok(())
    }

    async fn enqueue_if_absent(&self, request: RunRequest) -> Result<bool, SchedulerError> {
        let mut entries = self.entries();
        if entries.contains_key(&request.run_id) {
            return Ok(false);
        }
        entries.insert(request.run_id.clone(), (request, RunRequestStatus::Queued));
        Ok(true)
    }

    async fn claim(
        &self,
        worker: &str,
        lease: Duration,
    ) -> Result<Option<RunRequest>, SchedulerError> {
        hit(&self.failpoints, Failpoint::SchedulerClaim)
            .map_err(|error| SchedulerError::Backend(error.to_string()))?;
        let now = now_ms();
        let mut entries = self.entries();
        let mut chosen: Option<String> = None;
        for (run_id, (request, status)) in entries.iter() {
            let claimable = match status {
                RunRequestStatus::Queued => true,
                RunRequestStatus::Leased { expires_at_ms, .. } => *expires_at_ms <= now,
                RunRequestStatus::Completed
                | RunRequestStatus::Cancelled
                | RunRequestStatus::Paused => false,
            };
            if claimable {
                match &chosen {
                    Some(current) => {
                        let current_request = &entries[current].0;
                        if request.enqueued_at_ms < current_request.enqueued_at_ms {
                            chosen = Some(run_id.clone());
                        }
                    }
                    None => chosen = Some(run_id.clone()),
                }
            }
        }
        let Some(run_id) = chosen else {
            return Ok(None);
        };
        let entry = entries.get_mut(&run_id).expect("chosen run exists");
        entry.0.fence = entry.0.fence.saturating_add(1);
        entry.0.expires_at_ms = now.saturating_add(lease.as_millis() as u64);
        entry.1 = RunRequestStatus::Leased {
            worker: worker.to_string(),
            expires_at_ms: entry.0.expires_at_ms,
        };
        Ok(Some(entry.0.clone()))
    }

    async fn heartbeat(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
        lease: Duration,
    ) -> Result<Option<u64>, SchedulerError> {
        hit(&self.failpoints, Failpoint::SchedulerHeartbeat)
            .map_err(|error| SchedulerError::Backend(error.to_string()))?;
        let now = now_ms();
        let mut entries = self.entries();
        let Some((request, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Leased {
                worker: owner,
                expires_at_ms,
            } if owner == worker && request.fence == fence && *expires_at_ms > now => {
                let renewed = now.saturating_add(lease.as_millis() as u64);
                request.expires_at_ms = renewed;
                *expires_at_ms = renewed;
                Ok(Some(renewed))
            }
            _ => Ok(None),
        }
    }

    async fn complete(&self, run_id: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        *status = RunRequestStatus::Completed;
        Ok(())
    }

    async fn complete_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let now = now_ms();
        let mut entries = self.entries();
        let Some((request, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Leased {
                worker: owner,
                expires_at_ms,
            } if owner == worker && request.fence == fence && *expires_at_ms > now => {
                *status = RunRequestStatus::Completed;
                Ok(())
            }
            // Idempotent: already completed.
            RunRequestStatus::Completed => Ok(()),
            RunRequestStatus::Leased { .. } => Err(SchedulerError::Leased {
                run_id: run_id.to_string(),
            }),
            RunRequestStatus::Paused | RunRequestStatus::Cancelled => Err(SchedulerError::Backend(
                format!("run '{run_id}' is not leased by this worker"),
            )),
            RunRequestStatus::Queued => Err(SchedulerError::Backend(format!(
                "run '{run_id}' is queued, not leased"
            ))),
        }
    }

    async fn pause_owned(
        &self,
        run_id: &str,
        worker: &str,
        fence: u64,
    ) -> Result<(), SchedulerError> {
        let now = now_ms();
        let mut entries = self.entries();
        let Some((request, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Leased {
                worker: owner,
                expires_at_ms,
            } if owner == worker && request.fence == fence && *expires_at_ms > now => {
                *status = RunRequestStatus::Paused;
                Ok(())
            }
            RunRequestStatus::Paused => Ok(()),
            RunRequestStatus::Leased { .. } => Err(SchedulerError::Leased {
                run_id: run_id.to_string(),
            }),
            RunRequestStatus::Completed | RunRequestStatus::Cancelled => Err(
                SchedulerError::Backend(format!("run '{run_id}' is already terminal")),
            ),
            RunRequestStatus::Queued => Err(SchedulerError::Backend(format!(
                "run '{run_id}' is queued, not leased"
            ))),
        }
    }

    async fn pause(&self, run_id: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Queued | RunRequestStatus::Paused => {
                *status = RunRequestStatus::Paused;
                Ok(())
            }
            RunRequestStatus::Leased { .. } => Err(SchedulerError::Leased {
                run_id: run_id.to_string(),
            }),
            RunRequestStatus::Completed | RunRequestStatus::Cancelled => Err(
                SchedulerError::Backend(format!("run '{run_id}' is already terminal")),
            ),
        }
    }

    async fn resume(&self, run_id: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Paused => {
                *status = RunRequestStatus::Queued;
                Ok(())
            }
            _ => Err(SchedulerError::Backend(format!(
                "run '{run_id}' is not paused"
            ))),
        }
    }

    async fn cancel(&self, run_id: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        // Terminal states are never overwritten.
        match status {
            RunRequestStatus::Completed | RunRequestStatus::Cancelled => Ok(()),
            _ => {
                *status = RunRequestStatus::Cancelled;
                Ok(())
            }
        }
    }

    async fn status(&self, run_id: &str) -> Result<Option<RunRequestStatus>, SchedulerError> {
        Ok(self.entries().get(run_id).map(|(_, status)| status.clone()))
    }

    async fn request(&self, run_id: &str) -> Result<Option<RunRequest>, SchedulerError> {
        Ok(self
            .entries()
            .get(run_id)
            .map(|(request, _)| request.clone()))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}
