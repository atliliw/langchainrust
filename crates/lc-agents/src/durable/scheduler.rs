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
    /// Enqueue time (Unix ms).
    pub enqueued_at_ms: u64,
}

impl RunRequest {
    /// Creates a request stamped with the current time.
    pub fn new(run_id: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            input: input.into(),
            agent: None,
            enqueued_at_ms: now_ms(),
        }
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
    /// Claims the oldest run whose lease is free or expired.
    async fn claim(
        &self,
        worker: &str,
        lease: Duration,
    ) -> Result<Option<RunRequest>, SchedulerError>;
    /// Extends the lease. Returns `false` when `worker` no longer owns it.
    async fn heartbeat(
        &self,
        run_id: &str,
        worker: &str,
        lease: Duration,
    ) -> Result<bool, SchedulerError>;
    /// Marks a run completed.
    async fn complete(&self, run_id: &str) -> Result<(), SchedulerError>;
    /// Marks a run completed only while `worker` still holds its lease.
    ///
    /// Backends that do not model ownership keep the old behavior; durable
    /// backends should reject a stale worker instead of overwriting the new
    /// owner's state.
    async fn complete_owned(&self, run_id: &str, worker: &str) -> Result<(), SchedulerError> {
        let _ = worker;
        self.complete(run_id).await
    }
    /// Cancels a run (even while leased).
    async fn cancel(&self, run_id: &str) -> Result<(), SchedulerError>;
    /// Returns the current state.
    async fn status(&self, run_id: &str) -> Result<Option<RunRequestStatus>, SchedulerError>;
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
        match entries.get(&request.run_id) {
            Some((_, RunRequestStatus::Completed | RunRequestStatus::Cancelled)) => return Ok(()),
            Some(_) => return Ok(()),
            None => {}
        }
        entries.insert(request.run_id.clone(), (request, RunRequestStatus::Queued));
        Ok(())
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
                RunRequestStatus::Completed | RunRequestStatus::Cancelled => false,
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
        entry.1 = RunRequestStatus::Leased {
            worker: worker.to_string(),
            expires_at_ms: now.saturating_add(lease.as_millis() as u64),
        };
        Ok(Some(entry.0.clone()))
    }

    async fn heartbeat(
        &self,
        run_id: &str,
        worker: &str,
        lease: Duration,
    ) -> Result<bool, SchedulerError> {
        hit(&self.failpoints, Failpoint::SchedulerHeartbeat)
            .map_err(|error| SchedulerError::Backend(error.to_string()))?;
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        match status {
            RunRequestStatus::Leased {
                worker: owner,
                expires_at_ms,
            } if owner == worker => {
                *expires_at_ms = now_ms().saturating_add(lease.as_millis() as u64);
                Ok(true)
            }
            _ => Ok(false),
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

    async fn complete_owned(&self, run_id: &str, worker: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        if matches!(
            status,
            RunRequestStatus::Leased { worker: owner, .. } if owner != worker
        ) {
            return Err(SchedulerError::Leased {
                run_id: run_id.to_string(),
            });
        }
        *status = RunRequestStatus::Completed;
        Ok(())
    }

    async fn cancel(&self, run_id: &str) -> Result<(), SchedulerError> {
        let mut entries = self.entries();
        let Some((_, status)) = entries.get_mut(run_id) else {
            return Err(SchedulerError::NotFound(run_id.to_string()));
        };
        *status = RunRequestStatus::Cancelled;
        Ok(())
    }

    async fn status(&self, run_id: &str) -> Result<Option<RunRequestStatus>, SchedulerError> {
        Ok(self.entries().get(run_id).map(|(_, status)| status.clone()))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}
