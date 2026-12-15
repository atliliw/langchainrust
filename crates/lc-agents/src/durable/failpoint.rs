//! Deterministic failure injection for durable runs.
//!
//! Production builds attach no hook: every call is a no-op. Tests attach a
//! [`FailpointHook`] and fail a chosen transition to prove the executor fails
//! closed (no tool runs after a journal/checkpoint write fails).

use std::sync::Arc;

/// A transition that can be made to fail on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Failpoint {
    /// Before a journal record is written.
    JournalAppendBeforeWrite,
    /// After a journal record has been written but before the caller learns it
    /// succeeded (models a lost acknowledgement).
    JournalAppendAfterWrite,
    /// While claiming a queued run.
    SchedulerClaim,
    /// While renewing a run lease.
    SchedulerHeartbeat,
}

/// Error returned by an injected failure.
#[derive(Debug, thiserror::Error)]
#[error("injected failure at {0:?}")]
pub struct FailpointError(pub Failpoint);

/// Test hook consulted at durable-run transitions.
pub trait FailpointHook: Send + Sync {
    /// Returns an error to fail the transition.
    fn hit(&self, point: Failpoint) -> Result<(), FailpointError>;
}

/// The production hook: never fails.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoFailpoints;

impl FailpointHook for NoFailpoints {
    fn hit(&self, _point: Failpoint) -> Result<(), FailpointError> {
        Ok(())
    }
}

pub(crate) type SharedFailpoints = Option<Arc<dyn FailpointHook>>;

pub(crate) fn hit(points: &SharedFailpoints, point: Failpoint) -> Result<(), FailpointError> {
    match points {
        Some(hook) => hook.hit(point),
        None => Ok(()),
    }
}
