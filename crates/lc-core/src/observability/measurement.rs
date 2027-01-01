//! Per-invocation observations. Never use a global before/after budget delta.
use crate::language_models::TokenUsage;
use std::{
    future::Future,
    sync::{Arc, Mutex},
};

/// Observed planning usage and independent budget receipts in one async scope.
/// Counts include inline repairs. Spawned tasks must report their own scope.
/// Never add a price-book estimate to the corresponding ledger settlement.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct InvocationUsage {
    /// Planning attempts, including attempts without usage.
    pub plans: usize,
    /// Attempts without a usable provider breakdown.
    pub unmetered: usize,
    /// Input tokens from measured attempts.
    pub prompt_tokens: usize,
    /// Generated tokens from measured attempts.
    pub completion_tokens: usize,
    /// Actual cost settled by RunBudget in this scope, in millionths of USD.
    pub settled_micros: Option<u64>,
    /// Reservations still outstanding or dropped without a receipt at snapshot time.
    pub pending: usize,
}
tokio::task_local! {
    static CURRENT: Arc<Mutex<InvocationUsage>>;
}

/// Measure a single future, isolated even when two invocations share one executor.
pub async fn measure_invocation<F: Future>(future: F) -> (F::Output, InvocationUsage) {
    CURRENT
        .scope(Default::default(), async move {
            let result = future.await;
            (
                result,
                CURRENT.with(|v| v.lock().unwrap_or_else(|e| e.into_inner()).clone()),
            )
        })
        .await
}

#[doc(hidden)]
pub fn inherit_measurement<F: Future>(future: F) -> impl Future<Output = F::Output> {
    let scope = CURRENT.try_with(Arc::clone).ok();
    async move {
        match scope {
            Some(scope) => CURRENT.scope(scope, future).await,
            None => future.await,
        }
    }
}

#[doc(hidden)]
pub fn start_plan() {
    let _ = CURRENT.try_with(|cell| {
        let mut m = cell.lock().unwrap_or_else(|e| e.into_inner());
        m.plans += 1;
        m.unmetered += 1;
    });
}

#[doc(hidden)]
pub fn additional_attempt(first: Option<&TokenUsage>, second: Option<&TokenUsage>) {
    // The executor observes the combined token counts once. Its normal
    // observation credits one measured call if either half is known.
    let _ = CURRENT.try_with(|cell| {
        let mut m = cell.lock().unwrap_or_else(|e| e.into_inner());
        m.plans += 1;
        if [first, second]
            .iter()
            .any(|u| u.is_none_or(|u| u.prompt_tokens == 0 && u.completion_tokens == 0))
        {
            m.unmetered += 1;
        }
    });
}

#[doc(hidden)]
pub fn observe_plan(usage: Option<&TokenUsage>) {
    let _ = CURRENT.try_with(|cell| {
        let mut m = cell.lock().unwrap_or_else(|e| e.into_inner());
        match usage {
            Some(u) if u.prompt_tokens > 0 || u.completion_tokens > 0 => {
                m.unmetered = m.unmetered.saturating_sub(1);
                m.prompt_tokens = m.prompt_tokens.saturating_add(u.prompt_tokens);
                m.completion_tokens = m.completion_tokens.saturating_add(u.completion_tokens);
            }
            _ => {}
        }
    });
}

/// Attach the observation to the reservation, even if its stream is polled
/// by a different task. Never charge the task which happens to drop it.
#[derive(Debug)]
pub(crate) struct ReservationScope(Option<Arc<Mutex<InvocationUsage>>>);

impl ReservationScope {
    pub(crate) fn capture() -> Self {
        Self(
            CURRENT
                .try_with(|scope| {
                    scope.lock().unwrap_or_else(|e| e.into_inner()).pending += 1;
                    scope.clone()
                })
                .ok(),
        )
    }

    pub(crate) fn finish(&self, amount: Option<u64>) {
        let record = |scope: &Arc<Mutex<InvocationUsage>>| {
            let mut m = scope.lock().unwrap_or_else(|e| e.into_inner());
            if self.0.is_some() {
                m.pending -= 1;
            }
            if let Some(v) = amount {
                m.settled_micros = Some(m.settled_micros.unwrap_or_default().saturating_add(v));
            } else {
                m.pending += 1;
            }
        };
        if let Some(owner) = &self.0 {
            record(owner);
        } else {
            let _ = CURRENT.try_with(record);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router_llm::RunBudget;
    use std::sync::Arc;
    #[tokio::test]
    async fn d14_inherited_stream_counts_inline_repair_and_unmetered_attempt() {
        let (_, m) = measure_invocation(async {
            tokio::spawn(inherit_measurement(async {
                start_plan();
                observe_plan(Some(&TokenUsage {
                    prompt_tokens: 10,
                    completion_tokens: 4,
                    total_tokens: 14,
                    ..Default::default()
                }));
                start_plan();
            }))
            .await
            .unwrap();
        })
        .await;
        assert_eq!(
            (m.plans, m.unmetered, m.prompt_tokens, m.completion_tokens),
            (2, 1, 10, 4)
        );
    }

    #[tokio::test]
    async fn d14_transfer_preserves_the_original_reservation_scope() {
        let budget = Arc::new(RunBudget::new(1.0).unwrap());
        let (other, owner) = measure_invocation(async {
            let hold = budget.reserve_cost(0.5).unwrap();
            measure_invocation(async move { hold.settle(0.25).unwrap() })
                .await
                .1
        })
        .await;
        assert_eq!(owner.settled_micros, Some(250000));
        assert_eq!(owner.pending, 0);
        assert_eq!(other.settled_micros, None);
        let (pending, report) =
            measure_invocation(async { budget.reserve_cost(0.25).unwrap() }).await;
        assert_eq!(report.pending, 1);
        let (_, unrelated) = measure_invocation(async move { drop(pending) }).await;
        assert_eq!(unrelated.pending, 0);
        assert_eq!(budget.pending().len(), 1);
    }

    #[tokio::test]
    async fn d14_measurements_are_isolated_and_unknown_is_not_free() {
        let budget = Arc::new(RunBudget::new(2.0).unwrap());
        let a = budget.reserve_cost(0.5).unwrap();
        let b = budget.reserve_cost(0.5).unwrap();
        let ((_, left), (_, right)) = tokio::join!(
            measure_invocation(async {
                tokio::task::yield_now().await;
                a.settle(0.25).unwrap()
            }),
            measure_invocation(async {
                start_plan();
                observe_plan(None);
                drop(b)
            })
        );
        assert_eq!(
            (left.settled_micros, left.pending, left.plans),
            (Some(250000), 0, 0)
        );
        assert_eq!(
            (right.settled_micros, right.pending, right.unmetered),
            (None, 1, 1)
        );
        assert_eq!(budget.pending().len(), 1);
    }
}
