//! Close streaming LLM runs on every terminal path.
//!
//! Providers used to emit `on_llm_start` and `on_llm_new_token` but never
//! `on_llm_end` / `on_llm_error` on the streaming path. Any handler that keeps
//! per-run state (notably [`lc_callbacks::OtelHandler`], which holds a
//! `BoxedSpan` keyed by run id) therefore leaked on every streamed call and
//! never exported a span.
//!
//! [`finalize_stream`] wraps a provider stream and guarantees exactly one
//! terminal callback:
//!
//! - normal end (`None`) → `on_llm_end` with the accumulated text;
//! - an item error → `on_llm_error`;
//! - the consumer dropping the stream → `on_llm_error("stream dropped …")`.
//!
//! Callbacks are async, while `Stream::poll_next` is not, so terminal
//! callbacks are dispatched on the current Tokio runtime. When no runtime is
//! available (e.g. a `futures_executor::block_on` test) the callbacks are
//! skipped rather than panicking.

use futures_util::{Future, Stream};
use lc_callbacks::{CallbackManager, RunTree};
use lc_core::language_models::StreamChunk;
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

type ChunkStream<E> = Pin<Box<dyn Stream<Item = Result<StreamChunk, E>> + Send>>;

/// Wraps a provider stream so its LLM run is closed exactly once.
pub(crate) fn finalize_stream<E>(
    inner: ChunkStream<E>,
    run: RunTree,
    callbacks: Option<Arc<CallbackManager>>,
    cancel: Option<lc_core::runnables::CancellationToken>,
) -> ChunkStream<E>
where
    E: fmt::Display + Send + 'static,
{
    let cancel_fut = cancel.clone().map(|token| {
        Box::pin(async move { token.cancelled().await }) as Pin<Box<dyn Future<Output = ()> + Send>>
    });
    Box::pin(FinalizeStream {
        inner,
        run,
        callbacks,
        cancel,
        cancel_fut,
        text: Arc::new(Mutex::new(String::new())),
        finished: Arc::new(AtomicBool::new(false)),
    })
}

enum Outcome {
    Completed,
    Failed(String),
    Dropped,
}

struct FinalizeStream<E> {
    inner: ChunkStream<E>,
    run: RunTree,
    callbacks: Option<Arc<CallbackManager>>,
    cancel: Option<lc_core::runnables::CancellationToken>,
    cancel_fut: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    text: Arc<Mutex<String>>,
    finished: Arc<AtomicBool>,
}

impl<E> FinalizeStream<E> {
    fn finish(&self, outcome: Outcome) {
        // Exactly once: a normal `None` is followed by `Drop`, and an error
        // item is followed by `None`/`Drop` when the consumer keeps polling.
        if self.finished.swap(true, Ordering::SeqCst) {
            return;
        }
        let Some(callbacks) = self.callbacks.clone() else {
            return;
        };
        let run = self.run.clone();
        let text = self.text.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            // No runtime: tracing is best-effort here, but never panic from a
            // stream poll/drop path.
            return;
        };
        handle.spawn(async move {
            for handler in callbacks.handlers() {
                match &outcome {
                    Outcome::Completed => handler.on_llm_end(&run, &text).await,
                    Outcome::Failed(message) => handler.on_llm_error(&run, message).await,
                    Outcome::Dropped => {
                        handler
                            .on_llm_error(&run, "stream dropped before completion")
                            .await
                    }
                }
            }
        });
    }
}

impl<E> Stream for FinalizeStream<E>
where
    E: fmt::Display + Send + 'static,
{
    type Item = Result<StreamChunk, E>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this
            .cancel
            .as_ref()
            .is_some_and(|token| token.is_cancelled())
        {
            this.finish(Outcome::Failed("stream cancelled by caller".to_string()));
            return Poll::Ready(None);
        }
        // Register interest in the cancellation notification so a consumer
        // parked on a silent stream is woken immediately by `cancel()`.
        if let Some(cancel_fut) = this.cancel_fut.as_mut() {
            if cancel_fut.as_mut().poll(cx).is_ready() {
                this.finish(Outcome::Failed("stream cancelled by caller".to_string()));
                return Poll::Ready(None);
            }
        }
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.text.is_empty() {
                    this.text
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push_str(&chunk.text);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.finish(Outcome::Failed(error.to_string()));
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.finish(Outcome::Completed);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<E> Drop for FinalizeStream<E> {
    fn drop(&mut self) {
        self.finish(Outcome::Dropped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::StreamExt;
    use lc_callbacks::{CallbackHandler, RunType};
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    struct TestError;

    impl fmt::Display for TestError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("boom")
        }
    }

    #[derive(Default)]
    struct Counting {
        ends: AtomicUsize,
        errors: AtomicUsize,
    }

    #[async_trait]
    impl CallbackHandler for Counting {
        async fn on_run_start(&self, _run: &RunTree) {}
        async fn on_run_end(&self, _run: &RunTree) {}
        async fn on_run_error(&self, _run: &RunTree, _error: &str) {}

        async fn on_llm_end(&self, _run: &RunTree, _response: &str) {
            self.ends.fetch_add(1, Ordering::SeqCst);
        }

        async fn on_llm_error(&self, _run: &RunTree, _error: &str) {
            self.errors.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn run() -> RunTree {
        RunTree::new("test", RunType::Llm, serde_json::json!({}))
    }

    fn manager(counter: &Arc<Counting>) -> Arc<CallbackManager> {
        Arc::new(CallbackManager::new().add_handler(counter.clone()))
    }

    async fn settle() {
        // The terminal callback is spawned; give it a chance to run.
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    #[tokio::test]
    async fn ends_run_on_normal_completion() {
        let counter = Arc::new(Counting::default());
        let inner = futures_util::stream::iter(vec![Ok::<_, TestError>(StreamChunk::new("hi"))]);
        let mut stream = finalize_stream(Box::pin(inner), run(), Some(manager(&counter)), None);
        while stream.next().await.is_some() {}
        drop(stream);
        settle().await;

        assert_eq!(counter.ends.load(Ordering::SeqCst), 1);
        assert_eq!(counter.errors.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn reports_error_once() {
        let counter = Arc::new(Counting::default());
        let inner = futures_util::stream::iter(vec![Err::<StreamChunk, _>(TestError)]);
        let mut stream = finalize_stream(Box::pin(inner), run(), Some(manager(&counter)), None);
        assert!(stream.next().await.unwrap().is_err());
        while stream.next().await.is_some() {}
        drop(stream);
        settle().await;

        assert_eq!(counter.errors.load(Ordering::SeqCst), 1);
        assert_eq!(counter.ends.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn closes_run_when_consumer_drops_stream() {
        let counter = Arc::new(Counting::default());
        let inner = futures_util::stream::pending::<Result<StreamChunk, TestError>>();
        let stream = finalize_stream(Box::pin(inner), run(), Some(manager(&counter)), None);
        drop(stream);
        settle().await;

        assert_eq!(counter.errors.load(Ordering::SeqCst), 1);
        assert_eq!(counter.ends.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn cancellation_ends_stream_and_reports_error() {
        let counter = Arc::new(Counting::default());
        let token = lc_core::runnables::CancellationToken::new();
        token.cancel();
        let inner = futures_util::stream::pending::<Result<StreamChunk, TestError>>();
        let mut stream =
            finalize_stream(Box::pin(inner), run(), Some(manager(&counter)), Some(token));

        assert!(stream.next().await.is_none());
        drop(stream);
        settle().await;

        assert_eq!(counter.errors.load(Ordering::SeqCst), 1);
        assert_eq!(counter.ends.load(Ordering::SeqCst), 0);
    }
}
