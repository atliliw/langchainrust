//! Run-level governor shared by orchestrators (AGENT-09, partial).
//!
//! Each worker already owns its own budget/hooks, but a `Supervisor` or
//! `GroupChat` can multiply an unbounded number of worker runs. `RunGovernor`
//! gives the top-level run one deadline and one cancellation signal that every
//! orchestration round checks before starting more work.
//!
//! Token/cost aggregation across workers is **not** implemented here: workers
//! report usage through their own executors, and this governor deliberately
//! does not guess from text length.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lc_core::runnables::CancellationToken;

use crate::AgentError;

/// Run-level deadline + cancellation shared across an orchestration tree.
#[derive(Debug, Clone)]
pub struct RunGovernor {
    deadline: Option<Instant>,
    cancel: Option<CancellationToken>,
    max_total_tokens: Option<usize>,
    used_tokens: Arc<AtomicUsize>,
    max_total_cost_usd: Option<f64>,
    /// Cumulative cost stored as `f64` bits. Integer micro-dollars rounded every
    /// sub-micro charge to zero, letting a run exceed its budget unnoticed.
    used_cost_bits: Arc<AtomicU64>,
}

impl RunGovernor {
    /// Creates a governor with no deadline and no cancellation signal.
    pub fn new() -> Self {
        Self {
            deadline: None,
            cancel: None,
            max_total_tokens: None,
            used_tokens: Arc::new(AtomicUsize::new(0)),
            max_total_cost_usd: None,
            used_cost_bits: Arc::new(AtomicU64::new(0.0_f64.to_bits())),
        }
    }

    /// Sets a wall-clock deadline relative to now.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.deadline = Some(Instant::now() + timeout);
        self
    }

    /// Sets an absolute deadline.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Attaches a cancellation token (shared with worker executors).
    pub fn with_cancellation(mut self, token: CancellationToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Caps the aggregate token usage across every worker of this run.
    pub fn with_max_total_tokens(mut self, max_tokens: usize) -> Self {
        self.max_total_tokens = Some(max_tokens);
        self
    }

    /// Caps the aggregate USD spend across every worker of this run.
    pub fn with_max_total_cost_usd(mut self, max_cost_usd: f64) -> Self {
        self.max_total_cost_usd = Some(max_cost_usd);
        self
    }

    /// Records exact token usage reported by a worker.
    pub fn record_tokens(&self, tokens: usize) {
        self.used_tokens.fetch_add(tokens, Ordering::SeqCst);
    }

    /// Records a coarse token estimate for adapters that only have text
    /// (`chars / 4`, minimum 1). This is an aggregate guard, not billing.
    pub fn record_estimated_tokens(&self, chars: usize) {
        self.record_tokens((chars / 4).max(1));
    }

    /// Records exact USD spend reported by a worker.
    ///
    /// The accumulator is an `f64` stored in an atomic word: adding each charge
    /// as a whole number of micro-dollars dropped sub-micro charges, so many
    /// small calls could exceed the budget while the governor still read zero.
    pub fn record_cost_usd(&self, cost_usd: f64) {
        if !cost_usd.is_finite() || cost_usd <= 0.0 {
            return;
        }
        let mut current = self.used_cost_bits.load(Ordering::SeqCst);
        loop {
            let next = (f64::from_bits(current) + cost_usd).to_bits();
            match self.used_cost_bits.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    /// Aggregate tokens recorded so far.
    pub fn used_tokens(&self) -> usize {
        self.used_tokens.load(Ordering::SeqCst)
    }

    /// Aggregate USD recorded so far.
    pub fn used_cost_usd(&self) -> f64 {
        f64::from_bits(self.used_cost_bits.load(Ordering::SeqCst))
    }

    /// True when the deadline has passed or cancellation was signalled.
    pub fn is_exhausted(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
            || self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
    }

    /// Returns an error when the run must stop.
    pub fn check(&self) -> Result<(), AgentError> {
        if self
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(AgentError::Other("run cancelled by governor".to_string()));
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(AgentError::Other("run deadline exceeded".to_string()));
        }
        if let Some(max) = self.max_total_tokens {
            if self.used_tokens() >= max {
                return Err(AgentError::Other(format!(
                    "run token budget exceeded ({}/{max})",
                    self.used_tokens()
                )));
            }
        }
        if let Some(max) = self.max_total_cost_usd {
            if self.used_cost_usd() >= max {
                return Err(AgentError::Other(format!(
                    "run cost budget exceeded (${:.4}/${max:.4})",
                    self.used_cost_usd()
                )));
            }
        }
        Ok(())
    }
}

impl Default for RunGovernor {
    fn default() -> Self {
        Self::new()
    }
}

/// Convenience: an `Arc` governor for sharing through a `RunContext`.
pub fn governor(timeout: Duration) -> Arc<RunGovernor> {
    Arc::new(RunGovernor::new().with_timeout(timeout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_and_cancellation() {
        let token = CancellationToken::new();
        let gov = RunGovernor::new().with_cancellation(token.clone());
        assert!(!gov.is_exhausted());
        token.cancel();
        assert!(gov.is_exhausted());
        assert!(gov.check().is_err());

        let expired = RunGovernor::new().with_deadline(Instant::now() - Duration::from_secs(1));
        assert!(expired.is_exhausted());
    }

    #[test]
    fn sub_micro_costs_accumulate_and_trip_the_budget() {
        let governor = RunGovernor::new().with_max_total_cost_usd(0.000005);
        for _ in 0..5 {
            governor.record_cost_usd(0.000002);
        }
        assert!((governor.used_cost_usd() - 0.00001).abs() < 1e-12);
        assert!(
            governor.check().is_err(),
            "accumulated spend exceeds the cap"
        );
    }
}
