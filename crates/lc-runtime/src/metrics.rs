//! Minimal Prometheus metrics.

use std::sync::atomic::{AtomicU64, Ordering};

use lc_core::language_models::TokenUsage;

/// Process-local counters rendered by `GET /metrics`.
#[derive(Debug, Default)]
pub struct Metrics {
    requests_total: AtomicU64,
    chat_requests_total: AtomicU64,
    stream_requests_total: AtomicU64,
    errors_total: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    wait_samples: AtomicU64,
    wait_pause_ms: AtomicU64,
    wait_duplicates: AtomicU64,
    wait_model_cost: AtomicU64,
    wait_external_ms: AtomicU64,
    wait_ledger_checked: AtomicU64,

    wait_idle_calls: AtomicU64,
    wait_polls: AtomicU64,
    wait_queue_ms: AtomicU64,
    wait_blocked: AtomicU64,
}

impl Metrics {
    /// Records one HTTP request handled by the chat route.
    pub fn record_chat(&self, streaming: bool) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.chat_requests_total.fetch_add(1, Ordering::Relaxed);
        if streaming {
            self.stream_requests_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records one failed request.
    pub fn record_error(&self) {
        self.errors_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Records token usage reported by the backend.
    pub fn record_usage(&self, usage: Option<&TokenUsage>) {
        if let Some(usage) = usage {
            self.prompt_tokens_total
                .fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
            self.completion_tokens_total
                .fetch_add(usage.completion_tokens as u64, Ordering::Relaxed);
        }
    }

    /// Record one newly completed wait. Call once at ingestion, never during
    /// replay. No run identifiers or user content become metric labels.
    pub fn record_wait(&self, sample: &crate::quality::WaitMetrics) {
        self.wait_samples.fetch_add(1, Ordering::Relaxed);
        self.wait_idle_calls
            .fetch_add(sample.idle_calls as u64, Ordering::Relaxed);
        self.wait_polls
            .fetch_add(sample.polls as u64, Ordering::Relaxed);
        self.wait_queue_ms
            .fetch_add(sample.queue_ms, Ordering::Relaxed);
        self.wait_pause_ms
            .fetch_add(sample.pause_ms, Ordering::Relaxed);
        self.wait_duplicates
            .fetch_add(sample.duplicate_notifications as u64, Ordering::Relaxed);
        self.wait_model_cost
            .fetch_add(sample.cost, Ordering::Relaxed);
        self.wait_external_ms
            .fetch_add(sample.external_ms, Ordering::Relaxed);
        self.wait_ledger_checked
            .fetch_add(sample.ledger_checked as u64, Ordering::Relaxed);
        if !sample.blockers.is_empty() {
            self.wait_blocked.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Renders the Prometheus text exposition format.
    pub fn render(&self, active_sessions: usize) -> String {
        format!(
            "# HELP lc_requests_total HTTP requests handled.\n\
             # TYPE lc_requests_total counter\n\
             lc_requests_total {}\n\
             # HELP lc_chat_requests_total Chat completion requests.\n\
             # TYPE lc_chat_requests_total counter\n\
             lc_chat_requests_total {}\n\
             # HELP lc_stream_requests_total Streaming chat requests.\n\
             # TYPE lc_stream_requests_total counter\n\
             lc_stream_requests_total {}\n\
             # HELP lc_errors_total Failed requests.\n\
             # TYPE lc_errors_total counter\n\
             lc_errors_total {}\n\
             # HELP lc_tokens_total Tokens reported by providers.\n\
             # TYPE lc_tokens_total counter\n\
             lc_tokens_total{{direction=\"prompt\"}} {}\n\
             lc_tokens_total{{direction=\"completion\"}} {}\n\
             # HELP lc_active_sessions Sessions currently stored.\n\
             # TYPE lc_active_sessions gauge\n\
             lc_active_sessions {}\n\
             # TYPE lc_wait_samples_total counter\n\
             lc_wait_samples_total {}\n\
             # TYPE lc_wait_idle_calls_total counter\n\
             lc_wait_idle_calls_total {}\n\
             # TYPE lc_wait_polls_total counter\n\
             lc_wait_polls_total {}\n\
             # TYPE lc_wait_queue_milliseconds_total counter\n\
             lc_wait_queue_milliseconds_total {}\n\
             # TYPE lc_wait_pause_milliseconds_total counter\n\
             lc_wait_pause_milliseconds_total {}\n\
             # TYPE lc_wait_duplicate_notifications_total counter\n\
             lc_wait_duplicate_notifications_total {}\n\
             # TYPE lc_wait_model_cost_total counter\n\
             lc_wait_model_cost_total {}\n\
             # TYPE lc_wait_external_milliseconds_total counter\n\
             lc_wait_external_milliseconds_total {}\n\
             # TYPE lc_wait_ledger_checked_total counter\n\
             lc_wait_ledger_checked_total {}\n\
             # TYPE lc_wait_blocked_total counter\n\
             lc_wait_blocked_total {}\n",
            self.requests_total.load(Ordering::Relaxed),
            self.chat_requests_total.load(Ordering::Relaxed),
            self.stream_requests_total.load(Ordering::Relaxed),
            self.errors_total.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.completion_tokens_total.load(Ordering::Relaxed),
            active_sessions,
            self.wait_samples.load(Ordering::Relaxed),
            self.wait_idle_calls.load(Ordering::Relaxed),
            self.wait_polls.load(Ordering::Relaxed),
            self.wait_queue_ms.load(Ordering::Relaxed),
            self.wait_pause_ms.load(Ordering::Relaxed),
            self.wait_duplicates.load(Ordering::Relaxed),
            self.wait_model_cost.load(Ordering::Relaxed),
            self.wait_external_ms.load(Ordering::Relaxed),
            self.wait_ledger_checked.load(Ordering::Relaxed),
            self.wait_blocked.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_counters_and_gauge() {
        let metrics = Metrics::default();
        metrics.record_chat(true);
        metrics.record_error();
        metrics.record_usage(Some(&TokenUsage {
            prompt_tokens: 3,
            completion_tokens: 5,
            total_tokens: 8,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        }));
        let text = metrics.render(2);
        assert!(text.contains("lc_chat_requests_total 1"));
        assert!(text.contains("lc_stream_requests_total 1"));
        assert!(text.contains("lc_errors_total 1"));
        assert!(text.contains("lc_tokens_total{direction=\"prompt\"} 3"));
        assert!(text.contains("lc_active_sessions 2"));
    }
}
