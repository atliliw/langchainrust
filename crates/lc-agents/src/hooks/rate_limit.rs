// lc-agents/src/hooks/rate_limit.rs
//! TokenBudgetHook — LLM token budget / quota rate limiting (P2-9).
//!
//! Checks cumulative usage in `on_before_completion` (before every LLM call): if
//! the token budget or the call-count quota is exceeded it returns `Reject`,
//! which [`crate::base::AgentExecutor`] turns into an error that aborts the run;
//! `on_after_completion` accumulates the real token usage.

use async_trait::async_trait;
use lc_core::token_counter::{CharRatioCounter, TokenCounter};
use lc_schema::Message;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{
    AgentHook, CompletionAction, CompletionContext, CompletionId, CompletionResult, HookError,
};

/// Mutable accounting kept behind one mutex.
///
/// FA-106: the call-quota check + increment and the token-budget check +
/// reservation must be a single atomic decision. Separate atomics let two
/// concurrent completions both observe the same `calls` / `tokens_used` value
/// and both pass, exceeding the configured quota or double-spending the same
/// remaining budget.
struct BudgetState {
    /// Confirmed token usage from completed calls (plus the reserved estimate
    /// for calls whose provider reported no usage).
    tokens_used: usize,
    /// Number of admitted LLM calls.
    calls: usize,
    /// Sum of estimates reserved by calls that are still in flight.
    reserved_tokens: usize,
    /// Per-request token reservations awaiting completion.
    reservations: HashMap<CompletionId, usize>,
}

impl BudgetState {
    /// Releases the reservation belonging to `request_id`.
    fn take_reservation(&mut self, request_id: CompletionId) -> Option<usize> {
        self.reservations.remove(&request_id)
    }
}

/// Pre-call rate-limiting hook based on a token budget + call quota.
///
/// - `budget`: cumulative token cap for the whole run. `on_before_completion`
///   atomically pre-checks "confirmed usage + in-flight reservations +
///   estimated input", returning `Reject` when exceeded; `on_after_completion`
///   releases the reservation and accumulates the real usage.
/// - `max_calls`: optional maximum number of LLM calls.
/// - Without a custom counter, input is estimated with
///   [`CharRatioCounter::new(4)`](CharRatioCounter) (characters / 4).
///
/// # Concurrency
///
/// Check-and-reserve runs under one mutex, so concurrent calls sharing this
/// hook cannot both be admitted against the same remaining quota/budget.
/// Each admitted call reserves its input estimate; the reservation is
/// released when the completion reports usage (the real cost replaces it) or
/// consumed as an estimate when the provider reports no usage.
///
/// # Example
///
/// ```rust,ignore
/// use lc_agents::hooks::TokenBudgetHook;
///
/// let executor = AgentExecutor::new(agent, tools)
///     .hook(TokenBudgetHook::new(10_000).with_max_calls(20));
/// ```
pub struct TokenBudgetHook {
    /// Token budget cap.
    budget: usize,
    /// Optional maximum number of LLM calls.
    max_calls: Option<usize>,
    /// Atomic check/reserve/account state (FA-106).
    state: Mutex<BudgetState>,
    /// Precise counter (optional; defaults to characters/4 estimation).
    counter: Option<Arc<dyn TokenCounter>>,
}

impl TokenBudgetHook {
    /// Creates a token-budget hook. `budget` is the cumulative token cap for the whole run.
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            max_calls: None,
            state: Mutex::new(BudgetState {
                tokens_used: 0,
                calls: 0,
                reserved_tokens: 0,
                reservations: HashMap::new(),
            }),
            counter: None,
        }
    }

    /// Locks the accounting state, recovering from a poisoned mutex.
    ///
    /// Hook accounting is plain integers; a panic elsewhere while the lock was
    /// held leaves the counters internally consistent, so recovering is safe.
    fn lock_state(&self) -> MutexGuard<'_, BudgetState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Sets the maximum number of LLM calls.
    pub fn with_max_calls(mut self, max_calls: usize) -> Self {
        self.max_calls = Some(max_calls);
        self
    }

    /// Uses a precise token counter instead of character-ratio estimation.
    pub fn with_counter(mut self, counter: Arc<dyn TokenCounter>) -> Self {
        self.counter = Some(counter);
        self
    }

    /// Token budget cap.
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Cumulative token usage: confirmed usage plus the reserved estimate for
    /// calls whose provider reported no usage.
    pub fn tokens_used(&self) -> usize {
        self.lock_state().tokens_used
    }

    /// Number of admitted LLM calls so far.
    pub fn calls(&self) -> usize {
        self.lock_state().calls
    }

    /// Tokens reserved by calls that are still in flight.
    pub fn reserved(&self) -> usize {
        self.lock_state().reserved_tokens
    }

    /// Remaining token budget (floored at 0).
    ///
    /// In-flight reservations are subtracted, so concurrent calls see the
    /// budget actually available to them rather than the same stale value.
    pub fn remaining(&self) -> usize {
        let state = self.lock_state();
        self.budget
            .saturating_sub(state.tokens_used.saturating_add(state.reserved_tokens))
    }

    /// Estimates the token count of a message list: custom counter first, otherwise characters/4.
    fn estimate_messages(&self, messages: &[Message]) -> usize {
        match &self.counter {
            Some(c) => c.count_messages(messages) as usize,
            None => CharRatioCounter::new(4).count_messages(messages) as usize,
        }
    }
}

#[async_trait]
impl AgentHook for TokenBudgetHook {
    fn on_before_completion(&self, ctx: &mut CompletionContext) -> CompletionAction {
        // Estimate before locking: it only reads immutable configuration.
        let estimate = self.estimate_messages(&ctx.messages);

        // FA-106: quota check + increment + budget reservation are one critical
        // section. Two concurrent completions can no longer both read a stale
        // `calls` / `tokens_used` and both be admitted.
        let mut state = self.lock_state();

        // Call quota.
        if let Some(max) = self.max_calls {
            if state.calls >= max {
                return CompletionAction::Reject {
                    reason: format!("LLM call quota exceeded: max_calls={max}"),
                };
            }
        }

        // Token-budget pre-check: confirmed usage + in-flight reservations +
        // estimated input.
        let used = state.tokens_used;
        let reserved = state.reserved_tokens;
        let committed = used.saturating_add(reserved);
        if committed.saturating_add(estimate) > self.budget {
            return CompletionAction::Reject {
                reason: format!(
                    "token budget exceeded: budget={}, used={used}, reserved={reserved}, estimate={estimate}",
                    self.budget
                ),
            };
        }

        // Admit: count the call and reserve its estimated cost while it runs.
        state.calls += 1;
        state.reserved_tokens = reserved.saturating_add(estimate);
        state.reservations.insert(ctx.request_id, estimate);
        CompletionAction::Continue
    }

    fn on_completion_cancelled(&self, request_id: CompletionId) {
        let mut state = self.lock_state();
        // Only roll back state if this request actually reserved. A request
        // rejected before reaching this hook must not touch another request.
        if let Some(reservation) = state.take_reservation(request_id) {
            state.reserved_tokens = state.reserved_tokens.saturating_sub(reservation);
            state.calls = state.calls.saturating_sub(1);
        }
    }

    fn on_after_completion(&self, ctx: &mut CompletionResult) -> Result<(), HookError> {
        let mut state = self.lock_state();
        // Release exactly this request's reservation; concurrent requests have
        // their own ids and cannot steal each other's quota.
        let reservation = state.take_reservation(ctx.request_id).unwrap_or(0);
        state.reserved_tokens = state.reserved_tokens.saturating_sub(reservation);

        match &ctx.tokens_used {
            Some(usage) => {
                // Known cost: replace the estimate with the real usage. This is
                // the refund path — any unused reservation is released.
                state.tokens_used = state.tokens_used.saturating_add(usage.total_tokens);
            }
            None => {
                // Unknown cost: consume the reserved estimate so an unreported
                // completion cannot silently free budget for later calls.
                state.tokens_used = state.tokens_used.saturating_add(reservation);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::language_models::TokenUsage;

    fn completion_ctx(text: &str) -> CompletionContext {
        CompletionContext {
            request_id: CompletionId::next(),
            messages: vec![Message::human(text.to_string())],
            model: "mock".to_string(),
            metadata: std::collections::HashMap::new(),
        }
    }

    #[test]
    fn test_allows_within_budget() {
        let hook = TokenBudgetHook::new(1_000);
        assert!(matches!(
            hook.on_before_completion(&mut completion_ctx("short")),
            CompletionAction::Continue
        ));
        assert_eq!(hook.calls(), 1);
    }

    #[test]
    fn test_cancellation_releases_an_admitted_reservation() {
        use crate::hooks::AgentHook;

        let hook = TokenBudgetHook::new(1_000);
        let mut ctx = completion_ctx("abcdefghij");
        assert!(matches!(
            hook.on_before_completion(&mut ctx),
            CompletionAction::Continue
        ));
        assert!(hook.reserved() > 0);
        assert_eq!(hook.calls(), 1);
        hook.on_completion_cancelled(ctx.request_id);
        assert_eq!(
            hook.reserved(),
            0,
            "a request that never ran must not strand quota"
        );
        assert_eq!(
            hook.calls(),
            0,
            "a cancelled request must not consume quota"
        );
    }

    #[test]
    fn test_cancelling_one_request_cannot_release_another_reservation() {
        let hook = TokenBudgetHook::new(1_000);
        let mut first = completion_ctx("first request");
        assert!(matches!(
            hook.on_before_completion(&mut first),
            CompletionAction::Continue
        ));
        let reserved = hook.reserved();
        assert!(reserved > 0);

        // A second request is rejected by an earlier hook, so it never reaches
        // this hook. Cancelling it must not touch the first request.
        let rejected_id = CompletionId::next();
        hook.on_completion_cancelled(rejected_id);
        assert_eq!(hook.reserved(), reserved);
        assert_eq!(hook.calls(), 1);

        hook.on_completion_cancelled(first.request_id);
        assert_eq!(hook.reserved(), 0);
        assert_eq!(hook.calls(), 0);
    }

    #[test]
    fn test_rejects_when_estimated_over_budget() {
        // Zero budget: any input (including message overhead) exceeds it.
        let hook = TokenBudgetHook::new(0);
        assert!(matches!(
            hook.on_before_completion(&mut completion_ctx("x")),
            CompletionAction::Reject { .. }
        ));
    }

    #[test]
    fn test_accumulates_real_usage_after_completion() {
        let hook = TokenBudgetHook::new(1_000);
        let mut result = CompletionResult {
            request_id: CompletionId::next(),
            message: Message::ai("hi"),
            tokens_used: Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
                ..TokenUsage::default()
            }),
        };
        hook.on_after_completion(&mut result).unwrap();
        assert_eq!(hook.tokens_used(), 30);
        assert_eq!(hook.remaining(), 970);
    }

    #[test]
    fn test_max_calls_quota() {
        let hook = TokenBudgetHook::new(1_000).with_max_calls(2);
        assert!(matches!(
            hook.on_before_completion(&mut completion_ctx("a")),
            CompletionAction::Continue
        ));
        assert!(matches!(
            hook.on_before_completion(&mut completion_ctx("b")),
            CompletionAction::Continue
        ));
        // The third call exceeds the quota.
        let action = hook.on_before_completion(&mut completion_ctx("c"));
        match action {
            CompletionAction::Reject { reason } => assert!(reason.contains("quota"), "{reason}"),
            other => panic!("expected Reject, got {:?}", other),
        }
        assert_eq!(hook.calls(), 2);
    }

    #[test]
    fn test_rejects_after_real_usage_exceeds_budget() {
        let hook = TokenBudgetHook::new(100);
        // Real usage is already 90; adding the input estimate (>10) exceeds it.
        let mut result = CompletionResult {
            request_id: CompletionId::next(),
            message: Message::ai("hi"),
            tokens_used: Some(TokenUsage {
                prompt_tokens: 0,
                completion_tokens: 90,
                total_tokens: 90,
                ..TokenUsage::default()
            }),
        };
        hook.on_after_completion(&mut result).unwrap();
        let action = hook.on_before_completion(&mut completion_ctx("a long enough message"));
        match action {
            CompletionAction::Reject { reason } => {
                assert!(reason.contains("budget"), "{reason}")
            }
            other => panic!("expected Reject, got {:?}", other),
        }
    }

    /// FA-106: concurrent check+increment must never admit more than `max_calls`.
    #[test]
    fn test_concurrent_calls_never_exceed_max_calls() {
        use std::sync::{Arc, Barrier};

        const THREADS: usize = 32;
        const MAX_CALLS: usize = 8;

        let hook = Arc::new(TokenBudgetHook::new(usize::MAX).with_max_calls(MAX_CALLS));
        let barrier = Arc::new(Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let hook = hook.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let mut ctx = completion_ctx("concurrent");
                    barrier.wait();
                    matches!(
                        hook.on_before_completion(&mut ctx),
                        CompletionAction::Continue
                    )
                })
            })
            .collect();

        let admitted = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|admitted| *admitted)
            .count();
        assert_eq!(admitted, MAX_CALLS, "quota must be enforced atomically");
        assert_eq!(hook.calls(), MAX_CALLS);
    }

    /// FA-106: two concurrent calls whose estimates each fit the budget alone
    /// must not both be admitted — the second sees the first's reservation.
    #[test]
    fn test_concurrent_calls_cannot_both_use_the_same_budget() {
        use std::sync::{Arc, Barrier};

        let estimate = TokenBudgetHook::new(usize::MAX)
            .estimate_messages(&completion_ctx("abcdefghij").messages);
        assert!(estimate > 0);

        // Budget fits exactly one call's estimate.
        let hook = Arc::new(TokenBudgetHook::new(estimate));
        let barrier = Arc::new(Barrier::new(2));
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let hook = hook.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    let mut ctx = completion_ctx("abcdefghij");
                    barrier.wait();
                    matches!(
                        hook.on_before_completion(&mut ctx),
                        CompletionAction::Continue
                    )
                })
            })
            .collect();

        let admitted = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|admitted| *admitted)
            .count();
        assert_eq!(
            admitted, 1,
            "one budget unit must not admit two concurrent calls"
        );
        assert_eq!(hook.reserved(), estimate);
    }

    /// FA-106: a reported completion cost releases its reservation, replacing
    /// the estimate with the actual usage (refund of the unused remainder).
    #[test]
    fn test_reservation_is_refunded_when_actual_usage_is_known() {
        let hook = TokenBudgetHook::new(1_000);
        let mut ctx = completion_ctx("abcdefghij");
        assert!(matches!(
            hook.on_before_completion(&mut ctx),
            CompletionAction::Continue
        ));
        let estimate = hook.reserved();
        assert!(estimate > 0);
        assert_eq!(hook.remaining(), 1_000 - estimate);

        let mut result = CompletionResult {
            request_id: ctx.request_id,
            message: Message::ai("hi"),
            tokens_used: Some(TokenUsage {
                prompt_tokens: 2,
                completion_tokens: 1,
                total_tokens: 3,
                ..TokenUsage::default()
            }),
        };
        hook.on_after_completion(&mut result).unwrap();

        assert_eq!(hook.reserved(), 0, "in-flight reservation must be released");
        assert_eq!(hook.tokens_used(), 3, "only the real usage is counted");
        assert_eq!(hook.remaining(), 997);
    }

    /// A completion releases only its own reservation, even when a larger
    /// request is still in flight.
    #[test]
    fn test_out_of_order_completion_releases_only_its_own_reservation() {
        let hook = TokenBudgetHook::new(10_000);
        let long = "a".repeat(100);
        let mut big_ctx = completion_ctx(&long);
        assert!(matches!(
            hook.on_before_completion(&mut big_ctx),
            CompletionAction::Continue
        ));
        let big = hook.reserved();

        let mut small_ctx = completion_ctx("ab");
        assert!(matches!(
            hook.on_before_completion(&mut small_ctx),
            CompletionAction::Continue
        ));
        let total = hook.reserved();
        let small = total - big;
        assert!(small < big);

        let mut big_result = CompletionResult {
            request_id: big_ctx.request_id,
            message: Message::ai("hi"),
            tokens_used: Some(TokenUsage {
                prompt_tokens: big,
                completion_tokens: 0,
                total_tokens: big,
                ..TokenUsage::default()
            }),
        };
        hook.on_after_completion(&mut big_result).unwrap();
        assert_eq!(
            hook.reserved(),
            small,
            "only the completed request's reservation is released"
        );

        let mut small_result = CompletionResult {
            request_id: small_ctx.request_id,
            message: Message::ai("hi"),
            tokens_used: Some(TokenUsage {
                prompt_tokens: small,
                completion_tokens: 0,
                total_tokens: small,
                ..TokenUsage::default()
            }),
        };
        hook.on_after_completion(&mut small_result).unwrap();
        assert_eq!(hook.reserved(), 0);
    }

    /// FA-106: when the provider reports no usage, the reserved estimate is
    /// consumed instead of silently freeing budget for later calls.
    #[test]
    fn test_unreported_usage_consumes_reserved_estimate() {
        let hook = TokenBudgetHook::new(1_000);
        let mut ctx = completion_ctx("abcdefghij");
        assert!(matches!(
            hook.on_before_completion(&mut ctx),
            CompletionAction::Continue
        ));
        let estimate = hook.reserved();

        let mut result = CompletionResult {
            request_id: ctx.request_id,
            message: Message::ai("hi"),
            tokens_used: None,
        };
        hook.on_after_completion(&mut result).unwrap();

        assert_eq!(hook.reserved(), 0);
        assert_eq!(hook.tokens_used(), estimate);
    }
}
