// src/core/runnables/runnable_trait.rs
//! Runnable trait - foundation of LCEL (LangChain Expression Language).
//!
//! Every LangChain component implements Runnable, enabling
//! chaining, composition, and interoperability.

use super::RunnableConfig;
use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use lc_callbacks::{CallbackHandler, RunTree};
use serde_json::Value;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use uuid::Uuid;

/// Safety cap for the default `batch` concurrency. Without an explicit
/// `max_concurrency`, batching 1,000 inputs used to launch 1,000 concurrent
/// LLM/tool calls (provider rate-limit storm / file-descriptor exhaustion).
const DEFAULT_BATCH_CONCURRENCY: usize = 64;

/// One event produced by [`Runnable::astream_events`].
///
/// `Output` carries the runnable's own output chunks; every other variant is
/// bridged from the callback system (LLM tokens/ends, chain/tool/retriever
/// lifecycle). This is the Rust counterpart of LangChain's `astream_events`.
#[derive(Debug, Clone)]
pub enum RunnableEvent<O> {
    /// The top-level runnable started.
    ChainStart {
        /// Run id (shared with the callback run tree).
        run_id: Uuid,
        /// Runnable type name.
        name: String,
    },
    /// The top-level runnable completed.
    ChainEnd {
        /// Run id.
        run_id: Uuid,
    },
    /// The top-level runnable failed.
    ChainError {
        /// Run id.
        run_id: Uuid,
        /// Error message.
        error: String,
    },
    /// A chain/component started (nested chains when the component dispatches).
    ChainStepStart {
        /// Run id.
        run_id: Uuid,
        /// Run name.
        name: String,
        /// Inputs as JSON.
        inputs: Value,
    },
    /// A chain/component completed.
    ChainStepEnd {
        /// Run id.
        run_id: Uuid,
        /// Outputs as JSON.
        outputs: Value,
    },
    /// A chain/component failed.
    ChainStepError {
        /// Run id.
        run_id: Uuid,
        /// Error message.
        error: String,
    },
    /// An LLM call started.
    LlmStart {
        /// Run id.
        run_id: Uuid,
    },
    /// An LLM produced a token.
    LlmToken {
        /// Run id.
        run_id: Uuid,
        /// Token text.
        token: String,
    },
    /// An LLM call completed.
    LlmEnd {
        /// Run id.
        run_id: Uuid,
        /// Aggregated response text.
        output: String,
    },
    /// An LLM call failed.
    LlmError {
        /// Run id.
        run_id: Uuid,
        /// Error message.
        error: String,
    },
    /// A tool started.
    ToolStart {
        /// Run id.
        run_id: Uuid,
        /// Tool name.
        name: String,
        /// Tool input.
        input: String,
    },
    /// A tool completed.
    ToolEnd {
        /// Run id.
        run_id: Uuid,
        /// Tool output.
        output: String,
    },
    /// A tool failed.
    ToolError {
        /// Run id.
        run_id: Uuid,
        /// Error message.
        error: String,
    },
    /// A retriever started.
    RetrieverStart {
        /// Run id.
        run_id: Uuid,
        /// Query.
        query: String,
    },
    /// A retriever completed.
    RetrieverEnd {
        /// Run id.
        run_id: Uuid,
        /// Retrieved documents as JSON.
        documents: Vec<Value>,
    },
    /// A retriever failed.
    RetrieverError {
        /// Run id.
        run_id: Uuid,
        /// Error message.
        error: String,
    },
    /// The runnable's own output chunk.
    Output(O),
}

/// Boxed stream returned by [`Runnable::astream_events`].
pub type RunnableEventStream<'a, O, E> =
    Pin<Box<dyn Stream<Item = Result<RunnableEvent<O>, E>> + Send + 'a>>;

/// Bridges callback events into a `RunnableEvent` channel.
///
/// FA-105: the channel is unbounded on purpose. `astream_events` awaits the
/// wrapped runnable's `stream` setup *before* it starts polling this receiver,
/// so a bounded channel would deadlock as soon as the wrapped runnable emits
/// more lifecycle events during setup than the channel can hold: the producer
/// blocks on capacity while the consumer is not yet draining. An unbounded
/// channel keeps delivery non-blocking; the event count is intrinsically
/// bounded by the wrapped run, and the receiver still drains everything (in
/// order) before the terminal `ChainEnd`.
struct EventCollector<O, E> {
    tx: tokio::sync::mpsc::UnboundedSender<Result<RunnableEvent<O>, E>>,
    _marker: PhantomData<fn() -> (O, E)>,
}

impl<O, E> EventCollector<O, E>
where
    O: Send + 'static,
    E: Send + 'static,
{
    async fn send(&self, event: RunnableEvent<O>) {
        // Non-blocking: see the type-level note above.
        let _ = self.tx.send(Ok(event));
    }
}

#[async_trait]
impl<O, E> CallbackHandler for EventCollector<O, E>
where
    O: Send + 'static,
    E: Send + 'static,
{
    async fn on_run_start(&self, _run: &RunTree) {}
    async fn on_run_end(&self, _run: &RunTree) {}
    async fn on_run_error(&self, _run: &RunTree, _error: &str) {}

    async fn on_llm_start(&self, run: &RunTree, _messages: &[lc_schema::Message]) {
        self.send(RunnableEvent::LlmStart { run_id: run.id }).await;
    }

    async fn on_llm_new_token(&self, run: &RunTree, token: &str) {
        self.send(RunnableEvent::LlmToken {
            run_id: run.id,
            token: token.to_string(),
        })
        .await;
    }

    async fn on_llm_end(&self, run: &RunTree, response: &str) {
        self.send(RunnableEvent::LlmEnd {
            run_id: run.id,
            output: response.to_string(),
        })
        .await;
    }

    async fn on_llm_error(&self, run: &RunTree, error: &str) {
        self.send(RunnableEvent::LlmError {
            run_id: run.id,
            error: error.to_string(),
        })
        .await;
    }

    async fn on_chain_start(&self, run: &RunTree, inputs: &Value) {
        self.send(RunnableEvent::ChainStepStart {
            run_id: run.id,
            name: run.name.clone(),
            inputs: inputs.clone(),
        })
        .await;
    }

    async fn on_chain_end(&self, run: &RunTree, outputs: &Value) {
        self.send(RunnableEvent::ChainStepEnd {
            run_id: run.id,
            outputs: outputs.clone(),
        })
        .await;
    }

    async fn on_chain_error(&self, run: &RunTree, error: &str) {
        self.send(RunnableEvent::ChainStepError {
            run_id: run.id,
            error: error.to_string(),
        })
        .await;
    }

    async fn on_tool_start(&self, run: &RunTree, tool_name: &str, input: &str) {
        self.send(RunnableEvent::ToolStart {
            run_id: run.id,
            name: tool_name.to_string(),
            input: input.to_string(),
        })
        .await;
    }

    async fn on_tool_end(&self, run: &RunTree, output: &str) {
        self.send(RunnableEvent::ToolEnd {
            run_id: run.id,
            output: output.to_string(),
        })
        .await;
    }

    async fn on_tool_error(&self, run: &RunTree, error: &str) {
        self.send(RunnableEvent::ToolError {
            run_id: run.id,
            error: error.to_string(),
        })
        .await;
    }

    async fn on_retriever_start(&self, run: &RunTree, query: &str) {
        self.send(RunnableEvent::RetrieverStart {
            run_id: run.id,
            query: query.to_string(),
        })
        .await;
    }

    async fn on_retriever_end(&self, run: &RunTree, documents: &[Value]) {
        self.send(RunnableEvent::RetrieverEnd {
            run_id: run.id,
            documents: documents.to_vec(),
        })
        .await;
    }

    async fn on_retriever_error(&self, run: &RunTree, error: &str) {
        self.send(RunnableEvent::RetrieverError {
            run_id: run.id,
            error: error.to_string(),
        })
        .await;
    }
}

/// Base trait for all LangChain components.
///
/// This trait defines the core interface every component must implement:
/// - Single execution via `invoke`
/// - Batch processing via `batch`
/// - Streaming output via `stream`
/// - Stream-to-stream transformation via `transform`
///
/// # Example
/// ```no_run
/// use lc_core::runnables::Runnable;
/// use lc_core::runnables::RunnableConfig;
/// use async_trait::async_trait;
///
/// // Define a simple Runnable: add one
/// struct AddOne;
///
/// #[async_trait]
/// impl Runnable<i32, i32> for AddOne {
///     type Error = std::convert::Infallible;
///
///     async fn invoke(&self, input: i32, _config: Option<RunnableConfig>) -> Result<i32, Self::Error> {
///         Ok(input + 1)
///     }
/// }
/// ```
#[async_trait]
pub trait Runnable<Input: Send + Sync + 'static, Output: Send + Sync + 'static>:
    Send + Sync
{
    /// Error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Transforms single input to output.
    ///
    /// This is the primary method for single execution.
    ///
    /// # Arguments
    /// * `input` - Input to process.
    /// * `config` - Optional execution configuration.
    ///
    /// # Returns
    /// Execution result.
    async fn invoke(
        &self,
        input: Input,
        config: Option<RunnableConfig>,
    ) -> Result<Output, Self::Error>;

    /// Batch processing - transforms multiple inputs to outputs.
    ///
    /// Default implementation processes inputs concurrently with a bounded
    /// concurrency: `config.max_concurrency` items run at once (defaults to
    /// all inputs), and results are returned in input order regardless of
    /// completion order (`buffered`, not `buffer_unordered`). Override for
    /// provider-level batch optimization.
    ///
    /// # Arguments
    /// * `inputs` - Input vector.
    /// * `config` - Optional batch configuration.
    ///
    /// # Returns
    /// Result vector, ordered as the inputs.
    async fn batch(
        &self,
        inputs: Vec<Input>,
        config: Option<RunnableConfig>,
    ) -> Result<Vec<Output>, Self::Error> {
        use futures_util::StreamExt;

        // Concurrency cap: `max_concurrency`, clamped to at least 1 so an
        // explicit `Some(0)` (or an empty input list) cannot panic `buffered`.
        let limit = config
            .as_ref()
            .and_then(|c| c.max_concurrency)
            .unwrap_or_else(|| inputs.len().min(DEFAULT_BATCH_CONCURRENCY))
            .max(1);

        let expected = inputs.len();
        let mut stream = futures_util::stream::iter(inputs)
            .map(|input| {
                let config = config.clone();
                async move { self.invoke(input, config).await }
            })
            .buffered(limit);

        // 0.26.0 §3.2: consume one result at a time and short-circuit on the
        // first error. The old `collect::<Vec<_>>()` kept going until *every*
        // input finished — a fast failure could not stop slow/sibling LLM or
        // tool calls, contradicting the documented "short-circuit" semantics
        // and LangChain Core's behavior. Returning here drops the stream,
        // cancelling the still-pending invocations and saving their cost+latency.
        // Results keep input order otherwise (`buffered`, not unordered).
        let mut results = Vec::with_capacity(expected);
        while let Some(result) = stream.next().await {
            results.push(result?);
        }
        Ok(results)
    }

    /// Batch processing that returns results in *completion* order.
    ///
    /// Rust counterpart of Python LCEL's `batch_as_completed`: each input is
    /// driven through the full chain via `invoke` independently, with
    /// concurrency bounded by `config.max_concurrency` (defaults to all
    /// inputs). The result is a `Vec<(usize, Output)>` ordered by *completion*
    /// time, where the `usize` is the original index in `inputs`.
    ///
    /// Short-circuits on the first error (like `batch`): if any input fails,
    /// the error is returned immediately and the remaining results are
    /// dropped.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let results = chain.batch_as_completed(inputs, None).await?;
    /// // 最快完成的那项在 results[0],其下标标识它在 inputs 里的位置
    /// for (index, output) in results {
    ///     println!("inputs[{index}] -> {output}");
    /// }
    /// ```
    async fn batch_as_completed(
        &self,
        inputs: Vec<Input>,
        config: Option<RunnableConfig>,
    ) -> Result<Vec<(usize, Output)>, Self::Error> {
        use futures_util::StreamExt;

        let limit = config
            .as_ref()
            .and_then(|c| c.max_concurrency)
            .unwrap_or_else(|| inputs.len().min(DEFAULT_BATCH_CONCURRENCY))
            .max(1);

        let expected = inputs.len();
        let mut stream = futures_util::stream::iter(inputs.into_iter().enumerate())
            .map(|(index, input)| {
                let config = config.clone();
                async move {
                    self.invoke(input, config)
                        .await
                        .map(|output| (index, output))
                }
            })
            .buffer_unordered(limit);

        // 0.26.0 §3.2: same short-circuit fix as `batch` — consume in
        // completion order, returning on the first error (which drops the
        // stream and cancels still-pending invokes).
        let mut results = Vec::with_capacity(expected);
        while let Some(result) = stream.next().await {
            results.push(result?);
        }
        Ok(results)
    }

    /// Streaming output - for real-time responses (LLM, etc).
    ///
    /// Enables real-time stream processing of output,
    /// suitable for chat models, token generation, etc.
    ///
    /// # Arguments
    /// * `input` - Input to process.
    /// * `config` - Optional configuration.
    ///
    /// # Returns
    /// Output stream.
    ///
    /// # Default Implementation
    /// Wraps invoke result as single-element stream.
    /// Types supporting true streaming should override.
    async fn stream(
        &self,
        input: Input,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Output, Self::Error>> + Send>>, Self::Error> {
        // Default: wrap invoke result as single-element stream
        // All Runables automatically get stream capability
        // Types with true streaming (like LLM) should override
        let result = self.invoke(input, config).await?;
        let stream = futures_util::stream::once(async move { Ok(result) });
        Ok(Box::pin(stream))
    }

    /// Stream-to-stream transformation - the core of LCEL streaming.
    ///
    /// Takes an input stream and produces an output stream, enabling
    /// pipeline streaming without buffering intermediate results.
    ///
    /// # Default Implementation
    /// Drives each input item through `stream` **lazily**: as soon as an input
    /// item arrives it is immediately run through `stream` and its output
    /// yielded, before pulling the next input item. This is the LangChain
    /// default `transform` semantics — downstream receives output incrementally
    /// instead of waiting for the entire input stream to finish, and an
    /// infinite/long-lived upstream never accumulates unboundedly in memory.
    /// A step that overrides `stream` (e.g. an LLM) yields a real token stream
    /// per item; a step using the default `stream` maps elementwise via
    /// `invoke`. Components that want aggregation (e.g. incremental parsers)
    /// should override this method.
    ///
    /// # Arguments
    /// * `input` - Input stream to transform.
    /// * `config` - Optional execution configuration.
    ///
    /// # Returns
    /// Output stream.
    async fn transform(
        &self,
        input: Pin<Box<dyn Stream<Item = Result<Input, Self::Error>> + Send>>,
        config: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Output, Self::Error>> + Send + '_>>, Self::Error>
    {
        // Note: the `+ '_` on the returned `dyn Stream` allows the default lazy
        // implementation to borrow `&self` across the stream's lifetime. Existing
        // implementations that return `'static` streams remain valid (they simply
        // outlive the required bound).
        use futures_util::StreamExt;

        let config = config.clone();
        let stream = async_stream::stream! {
            let mut input = input;
            loop {
                let item = match input.next().await {
                    Some(Ok(item)) => item,
                    Some(Err(e)) => {
                        yield Err(e);
                        return;
                    }
                    None => return,
                };
                // Run the current item through `stream` and drain it to the
                // output before pulling the next input item (lazy elementwise).
                let inner = match self.stream(item, config.clone()).await {
                    Ok(s) => s,
                    Err(e) => {
                        yield Err(e);
                        return;
                    }
                };
                futures_util::pin_mut!(inner);
                while let Some(res) = inner.next().await {
                    yield res;
                }
            }
        };
        Ok(Box::pin(stream))
    }

    /// Streams typed events for this runnable and everything it composes.
    ///
    /// This is the Rust counterpart of LangChain's `astream_events`: the
    /// returned stream interleaves the runnable's own [`RunnableEvent::Output`]
    /// chunks with callback-derived events (LLM token/end, chain/tool/retriever
    /// lifecycle). Callback events are delivered live through an internal
    /// bridge handler that is added to a copy of the caller's
    /// [`RunnableConfig`]; existing handlers keep receiving their events.
    ///
    /// The top-level run is framed by [`RunnableEvent::ChainStart`] /
    /// [`RunnableEvent::ChainEnd`] (or `ChainError`), so a consumer always sees
    /// a complete envelope even when it ignores the inner events.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use futures_util::StreamExt;
    /// let mut events = chain.astream_events("hi".to_string(), None);
    /// while let Some(event) = events.next().await {
    ///     println!("{event:?}");
    /// }
    /// ```
    fn astream_events(
        &self,
        input: Input,
        config: Option<RunnableConfig>,
    ) -> RunnableEventStream<'_, Output, Self::Error>
    where
        Self: Sized,
    {
        let mut config = config.unwrap_or_default();
        // FA-105: unbounded, because callback delivery can outpace (or precede)
        // the receiver polling during `stream` setup — see `EventCollector`.
        let (tx, mut rx) =
            tokio::sync::mpsc::unbounded_channel::<Result<RunnableEvent<Output>, Self::Error>>();
        let collector = Arc::new(EventCollector::<Output, Self::Error> {
            tx: tx.clone(),
            _marker: PhantomData,
        });
        let base = config.callbacks.clone().unwrap_or_default();
        config.callbacks = Some(Arc::new(base.with_handler(collector)));
        // Only the bridge handler (inside `config`) holds a sender from here on;
        // the channel closes once the inner stream drops it, which lets the
        // final drain terminate.
        drop(tx);
        let root_id = Uuid::new_v4();
        let name = std::any::type_name::<Self>().to_string();

        let stream = async_stream::stream! {
            yield Ok(RunnableEvent::ChainStart {
                run_id: root_id,
                name,
            });

            let mut inner = match self.stream(input, Some(config)).await {
                Ok(inner) => inner,
                Err(error) => {
                    yield Ok(RunnableEvent::ChainError {
                        run_id: root_id,
                        error: error.to_string(),
                    });
                    yield Err(error);
                    return;
                }
            };

            loop {
                tokio::select! {
                    biased;
                    item = inner.next() => match item {
                        Some(Ok(output)) => yield Ok(RunnableEvent::Output(output)),
                        Some(Err(error)) => {
                            yield Ok(RunnableEvent::ChainError {
                                run_id: root_id,
                                error: error.to_string(),
                            });
                            yield Err(error);
                            return;
                        }
                        None => break,
                    },
                    event = rx.recv() => {
                        if let Some(event) = event {
                            yield event;
                        }
                    }
                }
            }

            // Drop the inner stream first so its callback-manager clone (and any
            // run-finalizer task) releases the sender; then drain every pending
            // callback event before closing the chain envelope.
            drop(inner);
            while let Some(event) = rx.recv().await {
                yield event;
            }
            yield Ok(RunnableEvent::ChainEnd { run_id: root_id });
        };
        Box::pin(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use lc_callbacks::RunType;

    struct TestRunnable;

    #[async_trait]
    impl Runnable<String, String> for TestRunnable {
        type Error = std::convert::Infallible;

        async fn invoke(
            &self,
            input: String,
            _config: Option<RunnableConfig>,
        ) -> Result<String, Self::Error> {
            Ok(format!("processed: {}", input))
        }
    }

    #[tokio::test]
    async fn test_default_stream_returns_single_element() {
        let runnable = TestRunnable;
        let mut stream = runnable.stream("test".to_string(), None).await.unwrap();

        let first = stream.next().await;
        assert!(first.is_some());
        assert_eq!(first.unwrap().unwrap(), "processed: test");

        let second = stream.next().await;
        assert!(second.is_none());
    }

    #[tokio::test]
    async fn test_invoke_matches_stream_result() {
        let runnable = TestRunnable;

        let invoke_result = runnable.invoke("hello".to_string(), None).await.unwrap();
        let mut stream = runnable.stream("hello".to_string(), None).await.unwrap();
        let stream_result = stream.next().await.unwrap().unwrap();

        assert_eq!(invoke_result, stream_result);
    }

    #[tokio::test]
    async fn test_default_transform_maps_elementwise() {
        let runnable = TestRunnable;
        let input_stream = Box::pin(futures_util::stream::iter(vec![
            Ok("first".to_string()),
            Ok("second".to_string()),
            Ok("third".to_string()),
        ]))
            as Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>>;

        let mut output_stream = runnable.transform(input_stream, None).await.unwrap();

        // Default transform maps each item through invoke (elementwise).
        let mut results = Vec::new();
        while let Some(item) = output_stream.next().await {
            results.push(item.unwrap());
        }
        assert_eq!(
            results,
            vec![
                "processed: first".to_string(),
                "processed: second".to_string(),
                "processed: third".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn test_default_transform_empty_input() {
        let runnable = TestRunnable;
        let input_stream = Box::pin(futures_util::stream::empty::<
            Result<String, std::convert::Infallible>,
        >())
            as Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>>;

        let mut output_stream = runnable.transform(input_stream, None).await.unwrap();

        // Empty input → empty output
        assert!(output_stream.next().await.is_none());
    }

    #[tokio::test]
    async fn test_default_batch_preserves_order() {
        let runnable = TestRunnable;
        let results = runnable
            .batch(
                vec!["a".to_string(), "b".to_string(), "c".to_string()],
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            results,
            vec![
                "processed: a".to_string(),
                "processed: b".to_string(),
                "processed: c".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn test_default_batch_respects_max_concurrency() {
        let runnable = TestRunnable;
        let config = RunnableConfig::new().with_max_concurrency(1);
        let results = runnable
            .batch(
                vec!["x".to_string(), "y".to_string(), "z".to_string()],
                Some(config),
            )
            .await
            .unwrap();
        assert_eq!(
            results,
            vec![
                "processed: x".to_string(),
                "processed: y".to_string(),
                "processed: z".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn test_default_batch_empty_input() {
        let runnable = TestRunnable;
        let results = runnable.batch(vec![], None).await.unwrap();
        assert!(results.is_empty());
    }

    /// 带延迟的 Runnable:"slow" 明显慢于其他,用于验证完成顺序 ≠ 输入顺序。
    struct Delayed;

    #[async_trait]
    impl Runnable<&'static str, usize> for Delayed {
        type Error = std::convert::Infallible;

        async fn invoke(
            &self,
            input: &'static str,
            _config: Option<RunnableConfig>,
        ) -> Result<usize, Self::Error> {
            match input {
                "slow" => {
                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                    Ok(10)
                }
                _ => {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    Ok(1)
                }
            }
        }
    }

    #[tokio::test]
    async fn test_batch_as_completed_returns_completion_order() {
        let results = Delayed
            .batch_as_completed(vec!["slow", "fast"], None)
            .await
            .unwrap();
        // 快的那项先完成 → results[0] 的下标应是 1("fast")
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1, "完成最快的应带原始下标 1");
        assert_eq!(results[0].1, 1);
        assert_eq!(results[1].0, 0);
        assert_eq!(results[1].1, 10);
    }

    #[tokio::test]
    async fn test_batch_as_completed_respects_max_concurrency() {
        let config = RunnableConfig::new().with_max_concurrency(1);
        let results = Delayed
            .batch_as_completed(vec!["fast", "slow"], Some(config))
            .await
            .unwrap();
        // 并发上限 1 → 串行,完成顺序 = 输入顺序
        assert_eq!(results, vec![(0, 1), (1, 10)]);
    }

    #[tokio::test]
    async fn test_batch_as_completed_empty_input() {
        let runnable = TestRunnable;
        let results = runnable.batch_as_completed(vec![], None).await.unwrap();
        assert!(results.is_empty());
    }

    /// 默认 `transform` 必须惰性:下游收到第一条输出时,上游流尚未产完。
    /// 若仍按旧的"攒齐整条流"实现,本测试会在 `assert!(!produced_last..)` 处失败。
    #[tokio::test]
    async fn default_transform_is_lazy_incremental() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let produced_last = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&produced_last);

        // 上游:产出 3 条,产完最后一条才置位 flag。
        let src = async_stream::stream! {
            yield Ok("first".to_string());
            yield Ok("second".to_string());
            yield Ok("third".to_string());
            flag.store(true, Ordering::SeqCst);
        };
        let input_stream = Box::pin(src)
            as Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>>;

        let runnable = TestRunnable;
        let mut output_stream = runnable.transform(input_stream, None).await.unwrap();

        // 首条输出到达时,上游尚未产完(惰性逐条拼接,而非攒齐整条流)。
        let first = output_stream.next().await.unwrap().unwrap();
        assert_eq!(first, "processed: first");
        assert!(
            !produced_last.load(Ordering::SeqCst),
            "transform 不应在上游流结束前就攒齐整条输入"
        );

        // 消费剩余全部,此时上游 flag 应已置位(输出序列完整、无丢失)。
        while output_stream.next().await.is_some() {}
        assert!(produced_last.load(Ordering::SeqCst));
    }

    /// A runnable that dispatches LLM callbacks from its `stream` implementation,
    /// mimicking what a real provider does.
    struct CallbackRunnable;

    #[async_trait]
    impl Runnable<String, String> for CallbackRunnable {
        type Error = std::convert::Infallible;

        async fn invoke(
            &self,
            input: String,
            _config: Option<RunnableConfig>,
        ) -> Result<String, Self::Error> {
            Ok(input)
        }

        async fn stream(
            &self,
            input: String,
            config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<String, Self::Error>> + Send>>, Self::Error>
        {
            if let Some(callbacks) = config.as_ref().and_then(|c| c.callbacks.clone()) {
                let run = RunTree::new("llm", RunType::Llm, serde_json::json!({}));
                for handler in callbacks.handlers() {
                    handler.on_llm_start(&run, &[]).await;
                    handler.on_llm_new_token(&run, &input).await;
                    handler.on_llm_end(&run, &input).await;
                }
            }
            Ok(Box::pin(futures_util::stream::once(
                async move { Ok(input) },
            )))
        }
    }

    #[tokio::test]
    async fn astream_events_emits_chain_llm_and_output_events() {
        let mut events = CallbackRunnable.astream_events("hi".to_string(), None);
        let mut kinds = Vec::new();
        let mut saw_token = false;

        while let Some(event) = events.next().await {
            match event.unwrap() {
                RunnableEvent::ChainStart { .. } => kinds.push("chain_start"),
                RunnableEvent::LlmStart { .. } => kinds.push("llm_start"),
                RunnableEvent::LlmToken { token, .. } => {
                    assert_eq!(token, "hi");
                    saw_token = true;
                    kinds.push("token");
                }
                RunnableEvent::LlmEnd { .. } => kinds.push("llm_end"),
                RunnableEvent::Output(output) => {
                    assert_eq!(output, "hi");
                    kinds.push("output");
                }
                RunnableEvent::ChainEnd { .. } => kinds.push("chain_end"),
                _ => {}
            }
        }

        assert!(saw_token, "expected an LLM token event: {kinds:?}");
        assert_eq!(kinds.first(), Some(&"chain_start"));
        assert_eq!(kinds.last(), Some(&"chain_end"));
        assert!(kinds.contains(&"llm_start"), "{kinds:?}");
        assert!(kinds.contains(&"llm_end"), "{kinds:?}");
        assert!(kinds.contains(&"output"), "{kinds:?}");
    }

    /// A runnable that emits far more callback events during `stream` setup than
    /// the old bounded event channel (128) could hold.
    struct FloodingRunnable;

    #[async_trait]
    impl Runnable<String, String> for FloodingRunnable {
        type Error = std::convert::Infallible;

        async fn invoke(
            &self,
            input: String,
            _config: Option<RunnableConfig>,
        ) -> Result<String, Self::Error> {
            Ok(input)
        }

        async fn stream(
            &self,
            input: String,
            config: Option<RunnableConfig>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<String, Self::Error>> + Send>>, Self::Error>
        {
            if let Some(callbacks) = config.as_ref().and_then(|c| c.callbacks.clone()) {
                let run = RunTree::new("flood", RunType::Chain, serde_json::json!({}));
                for index in 0..200 {
                    let inputs = serde_json::json!({ "index": index });
                    for handler in callbacks.handlers() {
                        handler.on_chain_start(&run, &inputs).await;
                    }
                }
            }
            Ok(Box::pin(futures_util::stream::once(
                async move { Ok(input) },
            )))
        }
    }

    /// FA-105: >128 callback events emitted while `stream` setup is still being
    /// awaited used to deadlock the bounded bridge channel (the producer blocked
    /// on capacity, the consumer had not begun polling `rx`). The unbounded
    /// channel must deliver all of them and still terminate with `ChainEnd`.
    #[tokio::test]
    async fn astream_events_delivers_setup_events_beyond_old_channel_capacity() {
        use std::time::Duration;

        let drain = async {
            let mut events = FloodingRunnable.astream_events("hi".to_string(), None);
            let mut count = 0usize;
            while let Some(event) = events.next().await {
                event.unwrap();
                count += 1;
            }
            count
        };
        let count = tokio::time::timeout(Duration::from_secs(5), drain)
            .await
            .expect("astream_events deadlocked during wrapped-runnable stream setup");
        // 200 setup events + ChainStart + Output + ChainEnd.
        assert!(
            count >= 200,
            "expected all setup events to be delivered, got {count}"
        );
    }
}
