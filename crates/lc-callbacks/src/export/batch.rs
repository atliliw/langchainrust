//! Batched export pipeline: accumulate events, deliver in batches, park what
//! cannot be delivered on a local disk queue.
//!
//! The pipeline is deliberately sink-agnostic ([`BatchSink`]) so the Langfuse
//! and LangSmith exporters share one retry/backoff/buffer implementation
//! instead of each growing its own.
//!
//! # Delivery contract
//!
//! * [`BatchExporter::record`] only appends to the in-memory pending batch — it
//!   never touches the network, so it is safe to call from a synchronous
//!   context (see [`BatchExporter::trace_flush_callback`]).
//! * [`BatchExporter::flush`] delivers the pending batch through the sink with
//!   bounded retry/backoff. A delivery that still fails is **not** an error the
//!   caller has to handle: the batch is parked on the [`EdgeBuffer`] and the
//!   outcome reports [`FlushOutcome::Buffered`]. Observability must never fail
//!   the run it observes.
//! * [`BatchExporter::replay`] re-sends buffered batches oldest-first and stops
//!   at the first failure, leaving the remaining batches queued so FIFO order
//!   survives a partial recovery.
//! * A partial batch is also drained by a background interval timer started on
//!   the first [`BatchExporter::record`] (when a Tokio runtime is active), so
//!   an idle exporter does not strand its tail waiting for another call.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::tracing::backend::TraceFlushCallback;
use crate::tracing::span::TraceNode;

use super::edge_buffer::EdgeBuffer;

/// Default number of events accumulated before a batch is delivered.
pub const DEFAULT_BATCH_SIZE: usize = 64;

/// Default maximum age of a below-`batch_size` batch before it is delivered
/// anyway.
///
/// Without this bound the last `< batch_size` events of a process would sit in
/// memory forever: `flush` only delivered a full batch, so a quiet exporter
/// (fewer than one batch per lifetime) lost its tail on exit. Two seconds keeps
/// the request rate low for busy exporters while guaranteeing a partial batch
/// drains shortly after the activity stops.
pub const DEFAULT_FLUSH_INTERVAL: Duration = Duration::from_secs(2);

/// Kind tag used by [`trace_event`] for a completed trace tree.
pub const TRACE_EVENT_KIND: &str = "trace";

/// Failure from a [`BatchSink`] or from the local edge buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExportError {
    /// Transport failure, timeout, 429 or 5xx — worth another attempt.
    Retryable(String),
    /// Contract error (4xx): retrying repeats the same failure verbatim, so the
    /// batch is dropped rather than parked.
    Fatal(String),
    /// Local edge-buffer failure (disk full, unreadable directory, …).
    Io(String),
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Retryable(msg) => write!(f, "retryable export error: {msg}"),
            Self::Fatal(msg) => write!(f, "fatal export error: {msg}"),
            Self::Io(msg) => write!(f, "export buffer error: {msg}"),
        }
    }
}

impl std::error::Error for ExportError {}

/// One exportable event handed to a [`BatchSink`].
///
/// The envelope (kind / id / timestamp) is shared by every sink; `body` is the
/// sink-specific payload. [`EdgeBuffer`] serializes events verbatim, so a
/// buffered batch replays into exactly the request that failed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportEvent {
    /// Sink-specific event type, e.g. `"trace-create"` (Langfuse ingestion) or
    /// `"run-create"` (LangSmith batch endpoint).
    pub kind: String,
    /// Stable event id; sinks use it as their dedup/upsert key.
    pub id: String,
    /// RFC 3339 timestamp the event was produced at.
    pub timestamp: String,
    /// Sink-specific JSON body.
    pub body: serde_json::Value,
}

impl ExportEvent {
    /// Build an event stamped with the current time.
    pub fn now(kind: impl Into<String>, id: impl Into<String>, body: serde_json::Value) -> Self {
        Self::at(kind, id, chrono::Utc::now().to_rfc3339(), body)
    }

    /// Build an event with an explicit timestamp.
    pub fn at(
        kind: impl Into<String>,
        id: impl Into<String>,
        timestamp: impl Into<String>,
        body: serde_json::Value,
    ) -> Self {
        Self {
            kind: kind.into(),
            id: id.into(),
            timestamp: timestamp.into(),
            body,
        }
    }
}

/// Destination that accepts a batch of events in one call.
#[async_trait]
pub trait BatchSink: Send + Sync {
    /// Deliver one batch.
    ///
    /// Returning [`ExportError::Retryable`] lets [`BatchExporter`] retry with
    /// backoff; [`ExportError::Fatal`] stops the attempt loop immediately.
    async fn send_batch(&self, batch: &[ExportEvent]) -> Result<(), ExportError>;

    /// Short sink name used in log lines.
    fn name(&self) -> &str;
}

/// Bounded retry/backoff applied to one batch before it is parked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Total attempts, first try included. Clamped to at least 1.
    pub max_attempts: usize,
    /// Base backoff in milliseconds, doubled each attempt (`0` disables the
    /// sleep, which is what the offline tests use).
    pub backoff_base_ms: u64,
}

impl RetryPolicy {
    /// Build a policy.
    pub const fn new(max_attempts: usize, backoff_base_ms: u64) -> Self {
        Self {
            max_attempts,
            backoff_base_ms,
        }
    }

    /// Exponential backoff for `attempt` (0-based), saturating instead of
    /// overflowing on a large attempt count.
    fn delay_for(&self, attempt: usize) -> Duration {
        Duration::from_millis(self.backoff_base_ms.saturating_mul(1u64 << attempt.min(16)))
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::new(3, 150)
    }
}

/// What a [`BatchExporter::flush`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FlushOutcome {
    /// Nothing was pending, so no request was made.
    Empty,
    /// The pending batch was still below `batch_size` and younger than the
    /// flush interval; nothing was sent yet.
    Pending {
        /// Events waiting in the in-memory batch.
        queued: usize,
    },
    /// The batch was delivered.
    Sent(usize),
    /// The sink stayed unreachable; the events were parked on the edge buffer.
    Buffered {
        /// Number of parked events.
        events: usize,
        /// Last delivery error.
        error: String,
    },
    /// The sink rejected the batch permanently (4xx); the events were dropped.
    Dropped {
        /// Number of dropped events.
        events: usize,
        /// Delivery error.
        error: String,
    },
}

/// Mutable delivery state shared between the exporter and its background
/// interval timer.
struct BatchState {
    pending: Vec<ExportEvent>,
    /// When the last delivery was attempted; a partial batch older than
    /// `flush_interval` is no longer held back.
    last_flush_at: Instant,
}

/// Accumulates events and delivers them in batches through a [`BatchSink`].
///
/// See the module docs for the delivery contract.
pub struct BatchExporter {
    sink: Arc<dyn BatchSink>,
    buffer: Arc<EdgeBuffer>,
    policy: RetryPolicy,
    batch_size: usize,
    /// Maximum age of a partial batch before it is sent anyway.
    flush_interval: Duration,
    state: Arc<Mutex<BatchState>>,
    /// Set once the background interval timer has been spawned.
    timer_started: AtomicBool,
    /// Signals the timer task to exit when the exporter is dropped.
    timer_stop: Arc<AtomicBool>,
    /// Wakes the timer task so it can observe `timer_stop` immediately.
    timer_wake: Arc<tokio::sync::Notify>,
}

impl BatchExporter {
    /// Build an exporter with the given batch size and retry policy.
    pub fn new(
        sink: Arc<dyn BatchSink>,
        buffer: Arc<EdgeBuffer>,
        batch_size: usize,
        policy: RetryPolicy,
    ) -> Self {
        Self {
            sink,
            buffer,
            policy,
            batch_size: batch_size.max(1),
            flush_interval: DEFAULT_FLUSH_INTERVAL,
            state: Arc::new(Mutex::new(BatchState {
                pending: Vec::new(),
                last_flush_at: Instant::now(),
            })),
            timer_started: AtomicBool::new(false),
            timer_stop: Arc::new(AtomicBool::new(false)),
            timer_wake: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Build an exporter with [`DEFAULT_BATCH_SIZE`] and [`RetryPolicy::default`].
    pub fn with_defaults(sink: Arc<dyn BatchSink>, buffer: Arc<EdgeBuffer>) -> Self {
        Self::new(sink, buffer, DEFAULT_BATCH_SIZE, RetryPolicy::default())
    }

    /// Overrides how long a below-`batch_size` batch may sit in memory before
    /// [`flush`](BatchExporter::flush) sends it anyway.
    ///
    /// Defaults to [`DEFAULT_FLUSH_INTERVAL`]; a zero interval makes every
    /// flush send whatever is pending immediately.
    pub fn with_flush_interval(mut self, interval: Duration) -> Self {
        self.flush_interval = interval;
        self
    }

    /// Name of the underlying sink.
    pub fn sink_name(&self) -> &str {
        self.sink.name()
    }

    /// Number of events needed to trigger a delivery.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Events currently waiting in the in-memory batch.
    pub fn pending_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending
            .len()
    }

    /// Batches currently parked on the on-disk edge buffer.
    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    /// Append one event without doing any I/O.
    ///
    /// Returns `true` when a delivery is due: either the batch reached
    /// `batch_size`, or the pending partial batch has been waiting longer than
    /// the flush interval. The time check keeps a low-traffic exporter from
    /// holding its tail indefinitely (the caller is expected to flush on
    /// `true`).
    ///
    /// This also starts the background interval timer on first use, so an idle
    /// partial batch is delivered even when no further `record`/`flush` call
    /// ever arrives.
    pub fn record(&self, event: ExportEvent) -> bool {
        let full = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            state.pending.push(event);
            state.pending.len() >= self.batch_size
        };
        self.ensure_timer();
        full || self.flush_due()
    }

    /// Spawn the interval timer once, when a Tokio runtime is available.
    ///
    /// The timer only exists to drain a below-`batch_size` batch that no later
    /// `record`/`flush` call would otherwise touch. A full batch still flushes
    /// through `enqueue`/`trace_flush_callback` as before.
    fn ensure_timer(&self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            // Construction/recording outside a runtime: a later record from a
            // runtime thread will start the timer instead.
            return;
        };
        // Claim the spawn exactly once; two concurrent `record` calls must not
        // start two timers.
        if self
            .timer_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let sink = Arc::clone(&self.sink);
        let buffer = Arc::clone(&self.buffer);
        let state = Arc::clone(&self.state);
        let stop = Arc::clone(&self.timer_stop);
        let wake = Arc::clone(&self.timer_wake);
        let policy = self.policy;
        let batch_size = self.batch_size;
        let flush_interval = self.flush_interval;

        runtime.spawn(async move {
            // `tokio::time::interval` panics on a zero period; a zero interval
            // means "flush immediately", so a 1ms wake-up is close enough.
            let period = if flush_interval.is_zero() {
                Duration::from_millis(1)
            } else {
                flush_interval
            };
            let mut ticker = tokio::time::interval(period);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {}
                    _ = wake.notified() => {}
                }
                if stop.load(Ordering::Acquire) {
                    break;
                }
                match flush_state(
                    sink.as_ref(),
                    buffer.as_ref(),
                    policy,
                    batch_size,
                    flush_interval,
                    &state,
                )
                .await
                {
                    Ok(_) => {}
                    Err(err) => log::warn!("scheduled export flush failed: {err}"),
                }
            }
        });
    }

    /// Whether a partial batch has outlived the flush interval.
    fn flush_due(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_flush_at
            .elapsed()
            >= self.flush_interval
    }

    /// Append an event and deliver the batch when it is full or aged out.
    ///
    /// On a successful delivery the on-disk backlog is drained too, so a remote
    /// that just came back is caught up without an explicit [`replay`] call.
    ///
    /// [`replay`]: BatchExporter::replay
    pub async fn enqueue(&self, event: ExportEvent) -> Result<FlushOutcome, ExportError> {
        if !self.record(event) {
            return Ok(FlushOutcome::Pending {
                queued: self.pending_len(),
            });
        }
        let outcome = self.flush().await?;
        if matches!(outcome, FlushOutcome::Sent(_)) {
            self.replay().await?;
        }
        Ok(outcome)
    }

    /// Deliver the pending batch when it is full **or old enough**.
    ///
    /// A below-threshold batch is normally kept pending (reported
    /// [`FlushOutcome::Pending`]) so a batching sink is not hammered with a
    /// request per event. Once the batch has been waiting for at least the
    /// flush interval ([`with_flush_interval`](BatchExporter::with_flush_interval),
    /// 2s by default) it is delivered partial instead, so the tail is never
    /// stranded across a process exit.
    ///
    /// A still-failing delivery is parked on the edge buffer and reported as
    /// [`FlushOutcome::Buffered`]; only a local buffer failure is an `Err`.
    pub async fn flush(&self) -> Result<FlushOutcome, ExportError> {
        flush_state(
            self.sink.as_ref(),
            self.buffer.as_ref(),
            self.policy,
            self.batch_size,
            self.flush_interval,
            &self.state,
        )
        .await
    }

    /// Re-send parked batches oldest-first.
    ///
    /// Stops at the first batch that still fails (the rest stay queued, keeping
    /// FIFO order intact). Returns how many batches were delivered.
    pub async fn replay(&self) -> Result<usize, ExportError> {
        let mut replayed = 0usize;
        for (path, batch) in self.buffer.batches()? {
            match self.deliver(&batch).await {
                Ok(()) => {
                    self.buffer.remove(&path)?;
                    replayed += 1;
                }
                Err(ExportError::Fatal(msg)) => {
                    log::error!(
                        "dropping permanently-rejected buffered batch {}: {msg}",
                        path.display()
                    );
                    self.buffer.remove(&path)?;
                }
                Err(err) => {
                    log::warn!(
                        "export replay stopped at {} after {replayed} batch(es): {err}",
                        path.display()
                    );
                    break;
                }
            }
        }
        Ok(replayed)
    }

    /// Deliver one batch with bounded retry/backoff.
    async fn deliver(&self, batch: &[ExportEvent]) -> Result<(), ExportError> {
        deliver_batch(self.sink.as_ref(), self.policy, batch).await
    }

    /// Build a synchronous trace-flush callback that feeds this exporter.
    ///
    /// The callback is handed to
    /// [`InMemoryTracingBackend::add_trace_flush_callback`] and is invoked once
    /// per completed trace. It only *records* the serialized trace (no I/O, so
    /// span teardown never blocks); when that record makes a delivery due (a
    /// full batch, or a partial batch older than the flush interval) the
    /// delivery is handed to the current tokio runtime. With no runtime active
    /// the batch stays pending until something calls
    /// [`flush`](BatchExporter::flush) (or [`Drop`] runs inside a runtime).
    ///
    /// [`InMemoryTracingBackend::add_trace_flush_callback`]:
    /// crate::tracing::InMemoryTracingBackend::add_trace_flush_callback
    pub fn trace_flush_callback(self: &Arc<Self>) -> TraceFlushCallback {
        let exporter = Arc::clone(self);
        Arc::new(move |node: &TraceNode| {
            if !exporter.record(trace_event(node)) {
                return Ok(());
            }
            match tokio::runtime::Handle::try_current() {
                Ok(handle) => {
                    let exporter = Arc::clone(&exporter);
                    handle.spawn(async move {
                        match exporter.flush().await {
                            Ok(FlushOutcome::Sent(_)) => {
                                if let Err(err) = exporter.replay().await {
                                    log::warn!("trace batch replay failed: {err}");
                                }
                            }
                            Ok(_) => {}
                            Err(err) => log::warn!("trace batch flush failed: {err}"),
                        }
                    });
                }
                Err(_) => log::warn!(
                    "trace batch for {} is due but no tokio runtime is active; it stays pending",
                    node.span.id
                ),
            }
            Ok(())
        })
    }
}

impl Drop for BatchExporter {
    /// Best-effort final drain of a partial batch.
    ///
    /// The exporter may be dropped without an explicit `flush` (for example
    /// when a long-lived process exits while fewer than `batch_size` traces
    /// are pending). When a Tokio runtime is active the pending events are
    /// handed to a spawned task that delivers them once and parks them on the
    /// edge buffer if the sink is still unreachable. With no runtime nothing
    /// can be driven asynchronously, so the events are left unexported and the
    /// loss is logged rather than panicking from `drop`.
    fn drop(&mut self) {
        // Ask the interval timer to stop, and wake it so it does not linger for
        // another period. `notify_one` also stores a permit if the task is
        // between iterations, so the stop is observed on its next poll.
        self.timer_stop.store(true, Ordering::Release);
        self.timer_wake.notify_one();

        let pending = match self.state.lock() {
            Ok(mut state) => std::mem::take(&mut state.pending),
            Err(poisoned) => std::mem::take(&mut poisoned.into_inner().pending),
        };
        if pending.is_empty() {
            return;
        }
        let events = pending.len();
        let handle = match tokio::runtime::Handle::try_current() {
            Ok(handle) => handle,
            Err(_) => {
                log::warn!(
                    "export to {} dropped with {events} pending event(s) and no tokio runtime; \
                     nothing could be flushed",
                    self.sink.name()
                );
                return;
            }
        };

        let sink = Arc::clone(&self.sink);
        let buffer = Arc::clone(&self.buffer);
        let policy = self.policy;
        let name = self.sink.name().to_string();
        handle.spawn(async move {
            match deliver_batch(sink.as_ref(), policy, &pending).await {
                Ok(()) => {}
                Err(err @ ExportError::Fatal(_)) => {
                    log::error!("export to {name} rejected {events} final event(s): {err}");
                }
                Err(err) => {
                    if let Err(park_err) = buffer.push(&pending) {
                        log::error!(
                            "export to {name} failed ({err}) and the {events} final event(s) \
                             could not be parked: {park_err}"
                        );
                    } else {
                        log::warn!(
                            "export to {name} failed ({err}); parked {events} final event(s) in {}",
                            buffer.dir().display()
                        );
                    }
                }
            }
        });
    }
}

/// Deliver the shared pending batch when it is full or aged out.
///
/// Shared by [`BatchExporter::flush`] and the background interval timer, so
/// both paths make the same decision and cannot double-deliver: the batch is
/// removed under the state lock, and whichever caller takes an empty batch
/// reports [`FlushOutcome::Empty`] instead of sending it again.
async fn flush_state(
    sink: &dyn BatchSink,
    buffer: &EdgeBuffer,
    policy: RetryPolicy,
    batch_size: usize,
    flush_interval: Duration,
    state: &Mutex<BatchState>,
) -> Result<FlushOutcome, ExportError> {
    let batch = {
        let mut state = state.lock().unwrap_or_else(|p| p.into_inner());
        let queued = state.pending.len();
        if queued == 0 {
            return Ok(FlushOutcome::Empty);
        }
        let due = state.last_flush_at.elapsed() >= flush_interval;
        if queued < batch_size && !due {
            return Ok(FlushOutcome::Pending { queued });
        }
        state.last_flush_at = Instant::now();
        std::mem::take(&mut state.pending)
    };
    // Another flusher may have taken the batch between the check and the take.
    if batch.is_empty() {
        return Ok(FlushOutcome::Empty);
    }

    let events = batch.len();
    match deliver_batch(sink, policy, &batch).await {
        Ok(()) => Ok(FlushOutcome::Sent(events)),
        Err(err @ ExportError::Fatal(_)) => {
            // A contract error (bad key, bad payload) will never succeed on
            // replay either, so parking it would wedge the queue head.
            log::error!(
                "export to {} rejected {events} event(s) permanently: {err}; dropping the batch",
                sink.name()
            );
            Ok(FlushOutcome::Dropped {
                events,
                error: err.to_string(),
            })
        }
        Err(err) => {
            if let Err(buffer_err) = buffer.push(&batch) {
                // The sink failed and the disk queue is unwritable: put the
                // events back in front of anything recorded while this batch
                // was in flight, so a later flush can retry them in order.
                {
                    let mut state = state.lock().unwrap_or_else(|p| p.into_inner());
                    let mut restored = batch;
                    restored.append(&mut state.pending);
                    state.pending = restored;
                }
                log::error!(
                    "export to {} failed ({err}) and {events} event(s) could not be parked \
                     ({buffer_err}); restored them to the in-memory batch",
                    sink.name()
                );
                return Err(buffer_err);
            }
            log::warn!(
                "export to {} failed ({err}); parked {events} event(s) in {}",
                sink.name(),
                buffer.dir().display()
            );
            Ok(FlushOutcome::Buffered {
                events,
                error: err.to_string(),
            })
        }
    }
}

/// Deliver one batch with bounded retry/backoff.
///
/// Free-standing (rather than a `BatchExporter` method) so [`Drop`] can move
/// the owned sink/buffer/policy into a `'static` task without borrowing the
/// exporter being dropped.
async fn deliver_batch(
    sink: &dyn BatchSink,
    policy: RetryPolicy,
    batch: &[ExportEvent],
) -> Result<(), ExportError> {
    let attempts = policy.max_attempts.max(1);
    let mut last = ExportError::Retryable("no attempt was made".to_string());
    for attempt in 0..attempts {
        match sink.send_batch(batch).await {
            Ok(()) => return Ok(()),
            Err(err @ ExportError::Fatal(_)) => return Err(err),
            Err(err) => {
                last = err;
                if attempt + 1 < attempts {
                    let delay = policy.delay_for(attempt);
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                }
            }
        }
    }
    Err(last)
}

/// Serialize a completed trace tree into one export event.
///
/// The body carries the root span plus the flattened span set, so a sink can
/// either replay the whole trace or index the individual spans.
pub fn trace_event(node: &TraceNode) -> ExportEvent {
    let spans = node.flatten();
    let timestamp = node
        .span
        .end_time
        .clone()
        .unwrap_or_else(|| chrono::Utc::now().to_rfc3339());
    ExportEvent::at(
        TRACE_EVENT_KIND,
        node.span.id.clone(),
        timestamp,
        serde_json::json!({
            "root": &node.span,
            "span_count": spans.len(),
            "spans": spans,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracing::span::{make_span, SpanKind};

    /// Sink that records every batch it is asked to deliver and fails on
    /// demand.
    struct RecordingSink {
        batches: Mutex<Vec<Vec<ExportEvent>>>,
        attempts: Mutex<usize>,
        /// Per-attempt script: `Err` entries are returned in order; once the
        /// script is exhausted the sink succeeds.
        failures: Mutex<Vec<ExportError>>,
    }

    impl RecordingSink {
        fn new(failures: Vec<ExportError>) -> Arc<Self> {
            Arc::new(Self {
                batches: Mutex::new(Vec::new()),
                attempts: Mutex::new(0),
                failures: Mutex::new(failures),
            })
        }

        fn batches(&self) -> Vec<Vec<ExportEvent>> {
            self.batches
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        }

        fn attempts(&self) -> usize {
            *self.attempts.lock().unwrap_or_else(|p| p.into_inner())
        }
    }

    #[async_trait]
    impl BatchSink for RecordingSink {
        async fn send_batch(&self, batch: &[ExportEvent]) -> Result<(), ExportError> {
            *self.attempts.lock().unwrap_or_else(|p| p.into_inner()) += 1;
            let mut failures = self.failures.lock().unwrap_or_else(|p| p.into_inner());
            if !failures.is_empty() {
                let err = failures.remove(0);
                // A Fatal script entry is sticky: every later attempt fails too.
                if matches!(err, ExportError::Fatal(_)) {
                    failures.push(err.clone());
                }
                return Err(err);
            }
            drop(failures);
            self.batches
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(batch.to_vec());
            Ok(())
        }

        fn name(&self) -> &str {
            "recording"
        }
    }

    fn exporter(
        sink: Arc<RecordingSink>,
        dir: &std::path::Path,
        size: usize,
    ) -> Arc<BatchExporter> {
        let buffer = Arc::new(EdgeBuffer::open(dir, 16).unwrap());
        Arc::new(BatchExporter::new(
            sink,
            buffer,
            size,
            // Zero backoff keeps the retry tests instant.
            RetryPolicy::new(3, 0),
        ))
    }

    fn event(id: &str) -> ExportEvent {
        ExportEvent::at("test", id, "2026-01-01T00:00:00Z", serde_json::json!({}))
    }

    #[tokio::test]
    async fn sends_only_once_the_batch_is_full() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 3);

        exporter.enqueue(event("a")).await.unwrap();
        exporter.enqueue(event("b")).await.unwrap();
        assert!(
            sink.batches().is_empty(),
            "a partial batch must not hit the network"
        );
        assert_eq!(exporter.pending_len(), 2);

        let outcome = exporter.enqueue(event("c")).await.unwrap();
        assert_eq!(outcome, FlushOutcome::Sent(3));
        assert_eq!(exporter.pending_len(), 0, "a delivered batch is cleared");

        let batches = sink.batches();
        assert_eq!(batches.len(), 1);
        let ids: Vec<&str> = batches[0].iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b", "c"], "batch keeps enqueue order");
    }

    #[tokio::test]
    async fn retries_a_transient_failure_then_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![
            ExportError::Retryable("connect refused".into()),
            ExportError::Retryable("503".into()),
        ]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);

        let outcome = exporter.enqueue(event("a")).await.unwrap();

        assert_eq!(outcome, FlushOutcome::Sent(1));
        assert_eq!(sink.attempts(), 3, "first try plus two retries");
        assert_eq!(exporter.buffer_len(), 0, "nothing parked after recovery");
    }

    #[tokio::test]
    async fn caps_attempts_on_a_persistent_transient_failure() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
        ]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);

        exporter.enqueue(event("a")).await.unwrap();

        assert_eq!(sink.attempts(), 3, "the retry cap bounds the attempts");
    }

    #[tokio::test]
    async fn a_fatal_failure_is_not_retried_and_not_parked() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![ExportError::Fatal("HTTP 401".into())]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);

        let outcome = exporter.enqueue(event("a")).await.unwrap();

        assert!(
            matches!(outcome, FlushOutcome::Dropped { events: 1, .. }),
            "got {outcome:?}"
        );
        assert_eq!(sink.attempts(), 1, "4xx is a contract error, not a blip");
        assert_eq!(
            exporter.buffer_len(),
            0,
            "a permanently-rejected batch must not wedge the queue"
        );
    }

    #[tokio::test]
    async fn an_unreachable_sink_parks_the_batch_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
        ]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);

        let outcome = exporter.enqueue(event("a")).await.unwrap();

        assert!(
            matches!(outcome, FlushOutcome::Buffered { events: 1, .. }),
            "got {outcome:?}"
        );
        assert_eq!(
            exporter.buffer_len(),
            1,
            "the batch landed on the disk queue"
        );
        assert!(sink.batches().is_empty());
    }

    #[tokio::test]
    async fn replay_redelivers_parked_batches_in_fifo_order() {
        let dir = tempfile::tempdir().unwrap();
        // Every attempt fails for the first two batches, then the sink recovers.
        let sink = RecordingSink::new(vec![
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
            ExportError::Retryable("down".into()),
        ]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);

        exporter.enqueue(event("first")).await.unwrap();
        exporter.enqueue(event("second")).await.unwrap();
        assert_eq!(exporter.buffer_len(), 2, "both batches parked");
        assert!(sink.batches().is_empty(), "nothing delivered while down");

        // Remote recovers.
        let replayed = exporter.replay().await.unwrap();

        assert_eq!(replayed, 2);
        assert_eq!(exporter.buffer_len(), 0, "the queue drained");
        let ids: Vec<String> = sink
            .batches()
            .iter()
            .map(|batch| batch[0].id.clone())
            .collect();
        assert_eq!(ids, vec!["first", "second"], "FIFO order is preserved");
    }

    #[tokio::test]
    async fn replay_stops_at_the_first_still_failing_batch() {
        let dir = tempfile::tempdir().unwrap();
        // Six failures park the two batches; three more make the first replay
        // attempt fail as well.
        let mut failures = Vec::new();
        for _ in 0..9 {
            failures.push(ExportError::Retryable("down".into()));
        }
        let sink = RecordingSink::new(failures);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 1);
        exporter.enqueue(event("first")).await.unwrap();
        exporter.enqueue(event("second")).await.unwrap();

        // The remote is still down: replay must not drop the backlog.
        let replayed = exporter.replay().await.unwrap();

        assert_eq!(replayed, 0);
        assert_eq!(exporter.buffer_len(), 2, "the queue is untouched");
    }

    #[tokio::test]
    async fn flush_keeps_a_below_size_batch_pending_until_it_fills() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        let exporter = exporter(Arc::clone(&sink), dir.path(), 4);

        // A below-threshold batch is kept pending, not pushed out partial.
        exporter.record(event("a"));
        let outcome = exporter.flush().await.unwrap();
        assert_eq!(outcome, FlushOutcome::Pending { queued: 1 });
        assert!(sink.batches().is_empty());

        // It keeps accumulating in-memory across records and flushes.
        exporter.record(event("b"));
        let outcome = exporter.enqueue(event("c")).await.unwrap();
        assert_eq!(outcome, FlushOutcome::Pending { queued: 3 });
        assert!(sink.batches().is_empty());

        // Filling the batch triggers delivery of the whole 4 in order.
        let outcome = exporter.enqueue(event("d")).await.unwrap();
        assert_eq!(outcome, FlushOutcome::Sent(4));
        let batches = sink.batches();
        let ids: Vec<&str> = batches[0].iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn trace_event_carries_the_root_and_the_flattened_span_set() {
        let root = make_span("root".into(), None, "agent", SpanKind::Agent);
        let mut child = make_span("child".into(), Some("root".into()), "llm", SpanKind::Llm);
        child.end_time = Some("2026-01-01T00:00:01Z".into());
        let mut root_ended = root.clone();
        root_ended.end_time = Some("2026-01-01T00:00:02Z".into());

        let node = TraceNode {
            span: root_ended,
            children: vec![TraceNode {
                span: child,
                children: vec![],
            }],
        };

        let event = trace_event(&node);

        assert_eq!(event.kind, TRACE_EVENT_KIND);
        assert_eq!(event.id, "root");
        assert_eq!(event.timestamp, "2026-01-01T00:00:02Z");
        assert_eq!(event.body["span_count"], 2);
        assert_eq!(event.body["root"]["id"], "root");
        assert_eq!(event.body["spans"][0]["id"], "root");
        assert_eq!(event.body["spans"][1]["id"], "child");
    }

    #[tokio::test]
    async fn partial_batch_flushes_once_the_interval_elapses() {
        // OBS-01: below `batch_size` traffic must not sit in memory forever.
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        let buffer = Arc::new(EdgeBuffer::open(dir.path(), 16).unwrap());
        let exporter = BatchExporter::new(
            Arc::clone(&sink) as Arc<dyn BatchSink>,
            buffer,
            8,
            RetryPolicy::new(1, 0),
        )
        .with_flush_interval(Duration::from_millis(10));

        exporter.record(event("a"));
        assert_eq!(
            exporter.flush().await.unwrap(),
            FlushOutcome::Pending { queued: 1 }
        );

        tokio::time::sleep(Duration::from_millis(25)).await;
        // The background timer may already have delivered the aged batch; an
        // explicit flush then reports Empty. Either way it is sent exactly once.
        let outcome = exporter.flush().await.unwrap();
        assert!(
            matches!(outcome, FlushOutcome::Sent(1) | FlushOutcome::Empty),
            "got {outcome:?}"
        );
        assert_eq!(sink.batches().len(), 1, "the aged partial batch was sent");
    }

    #[tokio::test]
    async fn background_timer_flushes_an_idle_partial_batch_once() {
        // FA-17: with no further record/enqueue/flush call, a below-size batch
        // must still be delivered after the flush interval.
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        let buffer = Arc::new(EdgeBuffer::open(dir.path(), 16).unwrap());
        let exporter = Arc::new(
            BatchExporter::new(
                Arc::clone(&sink) as Arc<dyn BatchSink>,
                buffer,
                8,
                RetryPolicy::new(1, 0),
            )
            .with_flush_interval(Duration::from_millis(20)),
        );

        // Only `record` — no `enqueue` or explicit `flush` follows.
        exporter.record(event("a"));
        assert!(sink.batches().is_empty(), "partial batch is held initially");

        tokio::time::sleep(Duration::from_millis(250)).await;
        assert_eq!(
            sink.batches().len(),
            1,
            "the timer delivered the idle batch"
        );
        assert_eq!(exporter.pending_len(), 0);

        // Another period must not re-send an empty batch.
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(sink.batches().len(), 1, "no double flush");
    }

    #[tokio::test]
    async fn a_failed_buffer_write_restores_the_pending_batch() {
        // FA-20: sink delivery failed AND the disk queue was unwritable; the
        // events must return to memory so a later flush can retry them.
        let dir = tempfile::tempdir().unwrap();
        let buffer_dir = dir.path().join("buffer");
        let buffer = EdgeBuffer::open(buffer_dir.as_path(), 16).unwrap();
        // Removing the directory makes `EdgeBuffer::push`'s file write fail.
        std::fs::remove_dir_all(&buffer_dir).unwrap();

        let sink = RecordingSink::new(vec![ExportError::Retryable("down".into())]);
        let state = Mutex::new(BatchState {
            pending: vec![event("a")],
            last_flush_at: Instant::now(),
        });

        let outcome = flush_state(
            sink.as_ref(),
            &buffer,
            RetryPolicy::new(1, 0),
            1,
            Duration::from_secs(3600),
            &state,
        )
        .await;
        assert!(
            matches!(outcome, Err(ExportError::Io(_))),
            "got {outcome:?}"
        );
        {
            let state = state.lock().unwrap();
            assert_eq!(state.pending.len(), 1, "the batch was restored");
            assert_eq!(state.pending[0].id, "a");
        }

        // The sink has recovered: the restored batch is deliverable.
        let outcome = flush_state(
            sink.as_ref(),
            &buffer,
            RetryPolicy::new(1, 0),
            1,
            Duration::from_secs(3600),
            &state,
        )
        .await;
        assert_eq!(outcome, Ok(FlushOutcome::Sent(1)));
        assert_eq!(sink.batches().len(), 1);
        assert_eq!(state.lock().unwrap().pending.len(), 0);
    }

    #[tokio::test]
    async fn drop_best_effort_flushes_a_pending_batch() {
        // OBS-01: exiting with fewer than `batch_size` events must not strand
        // them. Drop is synchronous, so it hands the tail to the runtime.
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        let buffer = Arc::new(EdgeBuffer::open(dir.path(), 16).unwrap());
        let exporter = BatchExporter::new(
            Arc::clone(&sink) as Arc<dyn BatchSink>,
            buffer,
            8,
            RetryPolicy::new(1, 0),
        );

        exporter.record(event("a"));
        exporter.record(event("b"));
        drop(exporter);

        // The drop-spawned delivery runs as a task; give it a moment.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let batches = sink.batches();
        assert_eq!(batches.len(), 1, "Drop must deliver the pending tail");
        assert_eq!(batches[0].len(), 2);
    }

    #[tokio::test]
    async fn trace_flush_callback_records_a_trace_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let sink = RecordingSink::new(vec![]);
        // A batch of 8 never fills on a single trace, so the callback only records.
        let exporter = exporter(Arc::clone(&sink), dir.path(), 8);
        let callback = exporter.trace_flush_callback();

        let root = make_span("root".into(), None, "agent", SpanKind::Agent);
        let node = TraceNode {
            span: root,
            children: vec![],
        };
        callback(&node).expect("the bridge callback never fails");

        assert_eq!(exporter.pending_len(), 1);
        assert!(sink.batches().is_empty());
    }
}
