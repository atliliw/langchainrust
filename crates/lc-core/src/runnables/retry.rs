// lc-core/src/runnables/retry.rs
//! RunnableRetry - retry a Runnable with exponential backoff.
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_core::runnables::{RetryConfig, RetryOn, RunnableExt};
//! use std::time::Duration;
//!
//! let chain = prompt.pipe(llm).pipe(parser)
//!     .with_retry(RetryConfig {
//!         max_retries: 3,
//!         initial_delay: Duration::from_millis(500),
//!         max_delay: Duration::from_secs(10),
//!         backoff_multiplier: 2.0,
//!         retry_on: RetryOn::TransientErrors,
//!     });
//! ```

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};

use super::any::RunnableAny;
use super::config::RunnableConfig;
use super::error::LcelError;
use super::runnable_trait::Runnable;

/// Determines which errors should trigger a retry.
#[derive(Clone)]
pub enum RetryOn {
    /// Retry on any error.
    AllErrors,
    /// Retry only on transient errors (rate limits, timeouts, server errors).
    /// Specifically: HTTP 429, 500, 502, 503, 504 and timeout errors.
    TransientErrors,
    /// Retry only when a custom predicate returns true.
    Custom(Arc<dyn Fn(&str) -> bool + Send + Sync>),
}

impl std::fmt::Debug for RetryOn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllErrors => write!(f, "AllErrors"),
            Self::TransientErrors => write!(f, "TransientErrors"),
            Self::Custom(_) => write!(f, "Custom(<closure>)"),
        }
    }
}

/// Configuration for retry behavior.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts (not counting the initial call).
    pub max_retries: usize,

    /// Initial delay before the first retry.
    pub initial_delay: Duration,

    /// Maximum delay between retries (caps exponential growth).
    pub max_delay: Duration,

    /// Multiplier applied to the delay after each attempt.
    /// A value of 2.0 means each retry waits twice as long as the previous.
    pub backoff_multiplier: f64,

    /// Which errors should trigger a retry.
    pub retry_on: RetryOn,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(10),
            backoff_multiplier: 2.0,
            retry_on: RetryOn::TransientErrors,
        }
    }
}

impl RetryConfig {
    /// Creates a new RetryConfig with the specified max retries and defaults for other fields.
    pub fn new(max_retries: usize) -> Self {
        Self {
            max_retries,
            ..Default::default()
        }
    }

    /// Sets the initial delay.
    pub fn with_initial_delay(mut self, delay: Duration) -> Self {
        self.initial_delay = delay;
        self
    }

    /// Sets the maximum delay.
    pub fn with_max_delay(mut self, delay: Duration) -> Self {
        self.max_delay = delay;
        self
    }

    /// Sets the backoff multiplier.
    pub fn with_backoff_multiplier(mut self, multiplier: f64) -> Self {
        self.backoff_multiplier = multiplier;
        self
    }

    /// Sets which errors should trigger a retry.
    pub fn with_retry_on(mut self, retry_on: RetryOn) -> Self {
        self.retry_on = retry_on;
        self
    }

    /// Validate the configuration at construction time.
    ///
    /// A non-finite or non-positive `backoff_multiplier` used to propagate
    /// all the way into `Duration::from_secs_f64` (a panic) or silently
    /// collapse retries to zero delay via the runtime clamp. Likewise an
    /// `initial_delay` above `max_delay` makes the cap meaningless. Both are
    /// rejected here so misconfiguration fails fast before the first call.
    pub fn validate(&self) -> Result<(), String> {
        if !self.backoff_multiplier.is_finite() || self.backoff_multiplier <= 0.0 {
            return Err(format!(
                "backoff_multiplier must be a finite, positive number, got {}",
                self.backoff_multiplier
            ));
        }
        if self.max_delay < self.initial_delay {
            return Err(format!(
                "max_delay ({:?}) must be at least initial_delay ({:?})",
                self.max_delay, self.initial_delay
            ));
        }
        Ok(())
    }

    /// Checks if an error should trigger a retry.
    fn should_retry(&self, error: &str) -> bool {
        match &self.retry_on {
            RetryOn::AllErrors => true,
            RetryOn::TransientErrors => is_transient_error(error),
            RetryOn::Custom(predicate) => predicate(error),
        }
    }

    /// Calculates the delay for a given attempt number (0-based).
    fn delay_for_attempt(&self, attempt: usize) -> Duration {
        let multiplier = self.backoff_multiplier.powi(attempt as i32);
        // Clamp to non-negative: a negative multiplier would produce a negative
        // duration and `Duration::from_secs_f64` panics.
        let delay = (self.initial_delay.as_secs_f64() * multiplier).max(0.0);
        let delay = delay.min(self.max_delay.as_secs_f64()).max(0.0);
        Duration::from_secs_f64(delay)
    }
}

/// The error returned when a retry loop observes cancellation.
fn cancelled_error() -> LcelError {
    LcelError::Other("Operation cancelled".to_string())
}

/// Sleep for `delay`, waking early when the config's cancellation token fires.
///
/// A plain `tokio::time::sleep` would keep the retry loop parked for the whole
/// backoff even after the caller cancelled. Selecting against
/// [`CancellationToken::cancelled`](super::cancellation::CancellationToken::cancelled)
/// makes the wait cancellation-aware; the caller still re-checks the token
/// after the sleep because `select!` can pick the timer when both are ready.
async fn sleep_or_cancel(
    delay: Duration,
    config: Option<&RunnableConfig>,
) -> Result<(), LcelError> {
    match config.and_then(|c| c.cancellation_token.as_ref()) {
        Some(token) => {
            tokio::select! {
                _ = tokio::time::sleep(delay) => Ok(()),
                _ = token.cancelled() => Err(cancelled_error()),
            }
        }
        None => {
            tokio::time::sleep(delay).await;
            Ok(())
        }
    }
}

/// Check if an error looks like a transient (retriable) error.
///
/// `LcelError` is type-erased to a string by the time it reaches a retry
/// policy, so the request method (and therefore idempotency) is not available
/// here. Method-aware safety for POST status retries is enforced at the HTTP
/// client ([`crate::http::HttpClient`]), which is the only layer that knows
/// whether a request was dispatched.
fn is_transient_error(error: &str) -> bool {
    let error_lower = error.to_lowercase();

    // Status codes are classified with the shared HTTP retry set instead of a
    // duplicated string list. Matched as **whole tokens** (B3): a bare
    // `contains("500")` misclassifies "5000 tokens" or "1.500ms" as a 500
    // error. `split` on non-alphanumerics keeps "500" recognisable whether it
    // appears bare, bracketed ("[500]"), or status-adjacent text.
    if error_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter_map(|token| token.parse::<u16>().ok())
        .any(crate::http::is_retryable_status_code)
    {
        return true;
    }

    // Non-status transient phrases (no numeric status to classify).
    let transient_patterns = [
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "timeout",
        "timed out",
        "connection reset",
        "connection refused",
        "temporary failure",
        "service unavailable",
        "internal server error",
        "overloaded",
        "capacity",
    ];

    for pattern in &transient_patterns {
        if error_lower.contains(pattern) {
            return true;
        }
    }

    false
}

/// A Runnable wrapper that retries the inner Runnable on failure.
pub struct RunnableRetry<I: Send + Sync + 'static, O: Send + Sync + 'static> {
    runnable: Arc<dyn RunnableAny>,
    retry_config: RetryConfig,
    _marker: std::marker::PhantomData<(I, O)>,
}

impl<I: Send + Sync + 'static, O: Send + Sync + 'static> RunnableRetry<I, O> {
    /// Creates a new RunnableRetry from a boxed RunnableAny.
    ///
    /// Fails at construction when `retry_config` is invalid (see
    /// [`RetryConfig::validate`]) instead of panicking on the first retry.
    pub fn new(runnable: Box<dyn RunnableAny>, retry_config: RetryConfig) -> Result<Self, String> {
        retry_config.validate()?;
        Ok(Self {
            runnable: Arc::from(runnable),
            retry_config,
            _marker: std::marker::PhantomData,
        })
    }
}

#[async_trait]
impl<I: Send + Sync + 'static, O: Send + Sync + 'static> Runnable<I, O> for RunnableRetry<I, O>
where
    I: Clone,
{
    type Error = LcelError;

    async fn invoke(&self, input: I, config: Option<RunnableConfig>) -> Result<O, Self::Error> {
        // Check cancellation before starting
        if config.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err(cancelled_error());
        }

        let mut last_error = None;

        for attempt in 0..=self.retry_config.max_retries {
            // Check cancellation before each attempt (including the first).
            if config.as_ref().is_some_and(|c| c.is_cancelled()) {
                return Err(cancelled_error());
            }

            // Delay before retry (not on first attempt). The wait aborts as soon
            // as the cancellation token fires, and the flag is re-checked after
            // the sleep so a cancel racing the timer can never start another
            // attempt.
            if attempt > 0 {
                let delay = self.retry_config.delay_for_attempt(attempt - 1);
                sleep_or_cancel(delay, config.as_ref()).await?;
                if config.as_ref().is_some_and(|c| c.is_cancelled()) {
                    return Err(cancelled_error());
                }
            }

            match self
                .runnable
                .invoke_any(Box::new(input.clone()), config.clone())
                .await
            {
                Ok(result) => {
                    return result.downcast::<O>().map(|boxed| *boxed).map_err(|_| {
                        LcelError::Other("Type mismatch in retry result".to_string())
                    });
                }
                Err(e) => {
                    let error_str = e.to_string();
                    if attempt < self.retry_config.max_retries
                        && self.retry_config.should_retry(&error_str)
                    {
                        last_error = Some(e);
                        continue;
                    }
                    return Err(e);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            LcelError::Other("Retry exhausted with no error recorded".to_string())
        }))
    }

    async fn stream(
        &self,
        input: I,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<O, Self::Error>> + Send>>, Self::Error> {
        // For stream, we retry the stream setup (construction), not individual tokens.
        // Once the stream is established, token-level errors propagate normally.
        let mut last_error = None;

        for attempt in 0..=self.retry_config.max_retries {
            // Check cancellation before each attempt, including the very first:
            // a stream whose token is already cancelled must not be started.
            if config.as_ref().is_some_and(|c| c.is_cancelled()) {
                return Err(cancelled_error());
            }

            if attempt > 0 {
                let delay = self.retry_config.delay_for_attempt(attempt - 1);
                sleep_or_cancel(delay, config.as_ref()).await?;
                if config.as_ref().is_some_and(|c| c.is_cancelled()) {
                    return Err(cancelled_error());
                }
            }

            match self
                .runnable
                .stream_any(Box::new(input.clone()), config.clone())
                .await
            {
                Ok(stream) => {
                    // Convert the type-erased stream to a typed stream
                    let typed_stream = stream.map(|result| {
                        result.and_then(|boxed| {
                            boxed.downcast::<O>().map(|b| *b).map_err(|_| {
                                LcelError::Other("Type mismatch in retry stream".to_string())
                            })
                        })
                    });
                    return Ok(Box::pin(typed_stream));
                }
                Err(e) => {
                    let error_str = e.to_string();
                    if attempt < self.retry_config.max_retries
                        && self.retry_config.should_retry(&error_str)
                    {
                        last_error = Some(e);
                        continue;
                    }
                    return Err(e);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            LcelError::Other("Retry exhausted with no error recorded".to_string())
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runnables::{CancellationToken, RunnableConfig, RunnableExt, RunnableLambda};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_retry_config_default() {
        let config = RetryConfig::default();
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.initial_delay, Duration::from_millis(500));
        assert_eq!(config.max_delay, Duration::from_secs(10));
        assert!((config.backoff_multiplier - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_delay_for_attempt() {
        let config = RetryConfig::default();
        assert_eq!(config.delay_for_attempt(0), Duration::from_millis(500));
        assert_eq!(config.delay_for_attempt(1), Duration::from_secs(1));
        assert_eq!(config.delay_for_attempt(2), Duration::from_secs(2));
        // Should be capped at max_delay
        assert_eq!(config.delay_for_attempt(10), Duration::from_secs(10));
    }

    #[test]
    fn test_is_transient_error() {
        assert!(is_transient_error("HTTP 429: Too Many Requests"));
        assert!(is_transient_error("HTTP 503: Service Unavailable"));
        assert!(is_transient_error("rate limit exceeded"));
        assert!(is_transient_error("Connection timeout"));
        assert!(is_transient_error("internal server error"));

        assert!(!is_transient_error("HTTP 401: Unauthorized"));
        assert!(!is_transient_error("HTTP 403: Forbidden"));
        assert!(!is_transient_error("invalid API key"));
        assert!(!is_transient_error("model not found"));
    }

    #[test]
    fn transient_classification_uses_the_shared_http_status_set() {
        // ERROR-01: statuses come from `lc_core::http`, so 408 is included and
        // 501/505 stay non-retriable. Whole-token matching still avoids the
        // "5000 tokens" false positive.
        assert!(is_transient_error("HTTP 408: Request Timeout"));
        assert!(is_transient_error("[503] upstream unavailable"));
        assert!(!is_transient_error("HTTP 501: Not Implemented"));
        assert!(!is_transient_error("HTTP 505: Version Not Supported"));
        assert!(!is_transient_error("generated 5000 tokens"));
    }

    #[tokio::test]
    async fn test_retry_succeeds_on_second_attempt() {
        let call_count = Arc::new(AtomicUsize::new(0));
        let count_clone = call_count.clone();

        let runnable = RunnableLambda::new_async(move |_: i32| {
            let count = count_clone.clone();
            async move {
                let n = count.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Err(LcelError::Other(
                        "HTTP 503: Service Unavailable".to_string(),
                    ))
                } else {
                    Ok(42)
                }
            }
        });

        let retry = runnable.with_retry(RetryConfig::new(2)).unwrap();
        let result: Result<i32, _> = retry.invoke(1, None).await;
        assert_eq!(result.unwrap(), 42);
        assert_eq!(call_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_retry_exhausts_all_attempts() {
        let call_count = Arc::new(AtomicUsize::new(0));
        let count_clone = call_count.clone();

        let runnable = RunnableLambda::new_async(move |_: i32| {
            let count = count_clone.clone();
            async move {
                count.fetch_add(1, Ordering::SeqCst);
                Err(LcelError::Other(
                    "HTTP 503: Service Unavailable".to_string(),
                ))
            }
        });

        let retry = runnable.with_retry(RetryConfig::new(2)).unwrap();
        let result: Result<i32, _> = retry.invoke(1, None).await;
        assert!(result.is_err());
        assert_eq!(call_count.load(Ordering::SeqCst), 3); // 1 initial + 2 retries
    }

    #[tokio::test]
    async fn test_retry_non_retriable_error_fails_immediately() {
        let call_count = Arc::new(AtomicUsize::new(0));
        let count_clone = call_count.clone();

        let runnable = RunnableLambda::new_async(move |_: i32| {
            let count = count_clone.clone();
            async move {
                count.fetch_add(1, Ordering::SeqCst);
                Err(LcelError::Other("HTTP 401: Unauthorized".to_string()))
            }
        });

        let retry = runnable.with_retry(RetryConfig::new(3)).unwrap();
        let result: Result<i32, _> = retry.invoke(1, None).await;
        assert!(result.is_err());
        assert_eq!(call_count.load(Ordering::SeqCst), 1); // No retry for 401
    }

    #[tokio::test]
    async fn test_retry_succeeds_on_first_attempt() {
        let runnable = RunnableLambda::new_sync(|x: i32| x * 2);
        let retry = runnable.with_retry(RetryConfig::new(3)).unwrap();
        let result: Result<i32, _> = retry.invoke(5, None).await;
        assert_eq!(result.unwrap(), 10);
    }

    #[tokio::test]
    async fn test_retry_respects_cancellation() {
        let token = CancellationToken::new();
        token.cancel();

        let runnable = RunnableLambda::new_sync(|x: i32| x * 2);
        let retry = runnable.with_retry(RetryConfig::new(3)).unwrap();

        let config = RunnableConfig::new().with_cancellation_token(token);
        let result: Result<i32, _> = retry.invoke(5, Some(config)).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("cancelled"));
    }

    // ---- FA-91: cancellation during backoff ----

    /// Cancelling during the backoff sleep must abort the wait promptly and
    /// must not start another attempt (previously the sleep ran to completion
    /// and the wrapped runnable was invoked again).
    #[tokio::test]
    async fn retry_invoke_stops_when_cancelled_during_backoff() {
        use std::time::Instant;

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = calls.clone();
        let runnable = RunnableLambda::new_async(move |_: i32| {
            let calls = calls_clone.clone();
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Err::<i32, LcelError>(LcelError::Other(
                    "HTTP 503: Service Unavailable".to_string(),
                ))
            }
        });

        let token = CancellationToken::new();
        let canceller = token.clone();
        let _canceller_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            canceller.cancel();
        });

        let retry = runnable
            .with_retry(
                RetryConfig::new(3)
                    .with_initial_delay(Duration::from_secs(5))
                    .with_max_delay(Duration::from_secs(5)),
            )
            .unwrap();
        let config = RunnableConfig::new().with_cancellation_token(token);

        let start = Instant::now();
        let result: Result<i32, _> = retry.invoke(1, Some(config)).await;
        let elapsed = start.elapsed();

        assert!(result.is_err());
        assert!(
            result.unwrap_err().to_string().contains("cancelled"),
            "expected a cancellation error"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "no retry after cancel");
        assert!(
            elapsed < Duration::from_secs(2),
            "backoff must wake on cancellation, waited {elapsed:?}"
        );
    }

    /// A stream whose token is already cancelled must not even start the first
    /// attempt (the old `stream` only checked `attempt > 0`).
    #[tokio::test]
    async fn retry_stream_refuses_to_start_when_already_cancelled() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = calls.clone();
        let runnable = RunnableLambda::new_async(move |_: i32| {
            let calls = calls_clone.clone();
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok::<i32, LcelError>(42)
            }
        });

        let token = CancellationToken::new();
        token.cancel();
        let retry = runnable.with_retry(RetryConfig::new(2)).unwrap();
        let config = RunnableConfig::new().with_cancellation_token(token);

        let result = retry.stream(1, Some(config)).await;
        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0, "no attempt may start");
    }

    // ---- 0.25.0: constructor-time validation ----

    #[test]
    fn validate_accepts_default_config() {
        assert!(RetryConfig::default().validate().is_ok());
    }

    #[test]
    fn validate_rejects_non_positive_or_non_finite_multiplier() {
        for bad in [0.0, -1.0, -2.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = RetryConfig::default().with_backoff_multiplier(bad);
            assert!(
                cfg.validate().is_err(),
                "multiplier {bad} must be rejected at construction"
            );
        }
    }

    #[test]
    fn validate_rejects_delay_bounds_inverted() {
        let cfg = RetryConfig::default()
            .with_initial_delay(Duration::from_secs(30))
            .with_max_delay(Duration::from_millis(100));
        assert!(cfg.validate().is_err());
    }

    #[tokio::test]
    async fn with_retry_rejects_invalid_config_before_running() {
        let runnable = RunnableLambda::new_sync(|x: i32| x * 2);
        // The negative multiplier that used to panic inside
        // `Duration::from_secs_f64` is now a construction error.
        let result = runnable.with_retry(RetryConfig::default().with_backoff_multiplier(-1.0));
        assert!(result.is_err());
    }
}
