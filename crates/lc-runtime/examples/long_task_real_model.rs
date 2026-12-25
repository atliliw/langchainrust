//! Optional real-model long-task demo (0.37.0 F06).
//!
//! This example is separate from the keyless `long_running_task` walkthrough:
//! its metrics come from a real provider and must not be compared with the
//! simulated example.
//!
//! Environment:
//! - `OPENAI_API_KEY` (optional `OPENAI_BASE_URL`, `OPENAI_MODEL`) or
//!   `ANTHROPIC_API_KEY` (optional `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`).
//!   Other provider variables are not used by this budget-enforced demo.
//! - `LC_DEMO_MAX_CALLS` — maximum model calls in this demo (default 1).
//! - `LC_DEMO_MAX_TOKENS` — cumulative token budget (default 2000).
//! - `LC_DEMO_REQUEST_MAX_TOKENS` — provider request output cap (`max_tokens`,
//!   default 256) applied to the provider config.
//! - `LC_DEMO_TIMEOUT_MS` — per-call/stream timeout in milliseconds (default 30000).
//! - `LC_DEMO_INPUT_PRICE_PER_M` and `LC_DEMO_OUTPUT_PRICE_PER_M` — optional
//!   host-supplied prices per million input/output tokens used only to
//!   *estimate* cost.
//!
//! Budgets enforced by the framework wrapper:
//! - call count and cumulative tokens before each call; cumulative tokens are
//!   updated from provider-reported usage (prompt + completion tokens);
//! - request output cap via provider config `max_tokens`;
//! - timeout around complete and around stream consumption;
//! - the stream path also counts usage and enforces the same token budget.
//!
//! Cost source: provider-reported token usage. If both price variables are
//! absent, cost is reported as **unknown**. Estimates are marked as estimates;
//! the vendor bill is authoritative and supplier-side hard limits are not
//! promised. Run: `cargo run -p lc-runtime --example long_task_real_model`.
//! If no supported provider environment variable is set, the example prints
//! the required variables and exits successfully.

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};

use lc_agents::ChatBackend;
use lc_core::language_models::{LLMResult, StreamChunk, TokenUsage};
use lc_providers::{AnthropicConfig, LLMClient, OpenAIConfig};
use lc_runtime::{
    BackendRunner, CheckStatus, EvidenceCheck, EvidenceReport, ExecutionState, ModelBackend,
    RunService,
};
use lc_schema::Message;

/// Framework-controlled budget for the real-model demo.
#[derive(Debug, Clone)]
struct DemoBudget {
    max_calls: u64,
    max_tokens: u64,
    timeout: Duration,
}

#[derive(Debug, Default)]
struct UsageCounters {
    calls: AtomicU64,
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
}

impl UsageCounters {
    fn total_tokens(&self) -> u64 {
        self.input_tokens.load(Ordering::SeqCst) + self.output_tokens.load(Ordering::SeqCst)
    }
}

fn split_usage(usage: &TokenUsage) -> (u64, u64) {
    let input = usage.prompt_tokens as u64;
    let output = usage.completion_tokens as u64;
    if input == 0 && output == 0 {
        (0, usage.total_tokens as u64)
    } else {
        (input, output)
    }
}

/// Wraps a real model backend with framework-controlled budgets.
struct BudgetedBackend {
    inner: Arc<dyn ChatBackend>,
    budget: DemoBudget,
    counters: Arc<UsageCounters>,
}

impl BudgetedBackend {
    fn new(inner: Arc<dyn ChatBackend>, budget: DemoBudget) -> Self {
        Self {
            inner,
            budget,
            counters: Arc::new(UsageCounters::default()),
        }
    }

    fn check_before_call(&self) -> Result<(), String> {
        let calls = self.counters.calls.load(Ordering::SeqCst);
        if calls >= self.budget.max_calls {
            return Err(format!(
                "call budget exhausted: {calls} >= {}",
                self.budget.max_calls
            ));
        }
        if self.counters.total_tokens() >= self.budget.max_tokens {
            return Err(format!(
                "token budget exhausted: {} >= {}",
                self.counters.total_tokens(),
                self.budget.max_tokens
            ));
        }
        Ok(())
    }

    fn start_call(&self) -> Result<(), String> {
        self.check_before_call()?;
        self.counters.calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn record_usage(&self, usage: &TokenUsage) -> Result<(), String> {
        let (input, output) = split_usage(usage);
        self.counters
            .input_tokens
            .fetch_add(input, Ordering::SeqCst);
        self.counters
            .output_tokens
            .fetch_add(output, Ordering::SeqCst);
        let total = self.counters.total_tokens();
        if total > self.budget.max_tokens {
            return Err(format!(
                "token budget exceeded: {total} > {}",
                self.budget.max_tokens
            ));
        }
        Ok(())
    }
}

#[async_trait]
impl ChatBackend for BudgetedBackend {
    fn ready(&self) -> Result<(), String> {
        self.inner.ready()
    }

    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        self.start_call()?;
        let result = tokio::time::timeout(self.budget.timeout, self.inner.complete(messages))
            .await
            .map_err(|_| {
                format!(
                    "model call timed out after {}ms",
                    self.budget.timeout.as_millis()
                )
            })??;
        if let Some(usage) = &result.token_usage {
            self.record_usage(usage)?;
        }
        Ok(result)
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String> {
        self.start_call()?;
        let inner = tokio::time::timeout(self.budget.timeout, self.inner.stream_chat(messages))
            .await
            .map_err(|_| {
                format!(
                    "model stream setup timed out after {}ms",
                    self.budget.timeout.as_millis()
                )
            })??;
        let deadline = tokio::time::Instant::now() + self.budget.timeout;
        let counters = Arc::clone(&self.counters);
        let max_tokens = self.budget.max_tokens;
        let timeout_ms = self.budget.timeout.as_millis();
        let stream = futures_util::stream::unfold(
            (inner, deadline, counters, false),
            move |(mut stream, deadline, counters, done)| async move {
                if done {
                    return None;
                }
                let item = match tokio::time::timeout_at(deadline, stream.next()).await {
                    Err(_) => {
                        let error = format!("model stream timed out after {timeout_ms}ms");
                        return Some((Err(error), (stream, deadline, counters, true)));
                    }
                    Ok(item) => item,
                };
                let next_done = item.is_none();
                let result = match item {
                    None => return None,
                    Some(Err(error)) => Err(error),
                    Some(Ok(chunk)) => {
                        if let Some(usage) = &chunk.token_usage {
                            let (input, output) = split_usage(usage);
                            counters.input_tokens.fetch_add(input, Ordering::SeqCst);
                            counters.output_tokens.fetch_add(output, Ordering::SeqCst);
                            let total = counters.total_tokens();
                            if total > max_tokens {
                                Err(format!("token budget exceeded: {total} > {max_tokens}"))
                            } else {
                                Ok(chunk)
                            }
                        } else {
                            Ok(chunk)
                        }
                    }
                };
                Some((result, (stream, deadline, counters, next_done)))
            },
        );
        Ok(Box::pin(stream))
    }
}

fn read_u64_env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn read_price_env(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
}

fn build_client(request_max_tokens: u64) -> Option<(&'static str, LLMClient)> {
    if std::env::var("OPENAI_API_KEY").is_ok() {
        let mut config = OpenAIConfig::from_env_result().ok()?;
        config.max_tokens = Some(request_max_tokens as usize);
        return Some(("openai", LLMClient::openai(config)));
    }
    if std::env::var("ANTHROPIC_API_KEY").is_ok() {
        let mut config = AnthropicConfig::from_env_result().ok()?;
        config.max_tokens = request_max_tokens as usize;
        return Some(("anthropic", LLMClient::anthropic(config)));
    }
    None
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let max_calls = read_u64_env("LC_DEMO_MAX_CALLS", 1).max(1);
    let max_tokens = read_u64_env("LC_DEMO_MAX_TOKENS", 2000).max(1);
    let request_max_tokens = read_u64_env("LC_DEMO_REQUEST_MAX_TOKENS", 256)
        .max(1)
        .min(max_tokens);
    let timeout_ms = read_u64_env("LC_DEMO_TIMEOUT_MS", 30_000).max(1);
    let input_price = read_price_env("LC_DEMO_INPUT_PRICE_PER_M");
    let output_price = read_price_env("LC_DEMO_OUTPUT_PRICE_PER_M");

    let Some((provider, client)) = build_client(request_max_tokens) else {
        println!("No supported provider environment detected; skipping real-model demo.");
        println!(
            "Set OPENAI_API_KEY (optional OPENAI_BASE_URL/OPENAI_MODEL) or ANTHROPIC_API_KEY \
             (optional ANTHROPIC_BASE_URL/ANTHROPIC_MODEL) and re-run."
        );
        return Ok(());
    };

    println!("=== Real-model demo (separate metrics from keyless examples) ===");
    println!(
        "environment: provider={provider}; budgets: max_calls={max_calls}, max_tokens={max_tokens}, \
         request_max_tokens={request_max_tokens}, timeout_ms={timeout_ms}"
    );
    match (input_price, output_price) {
        (Some(input), Some(output)) => println!(
            "cost source: provider usage estimated with host prices (input ${input}/M, output ${output}/M); vendor bill is authoritative"
        ),
        _ => println!(
            "cost source: unknown (set both LC_DEMO_INPUT_PRICE_PER_M and LC_DEMO_OUTPUT_PRICE_PER_M to estimate); vendor bill is authoritative"
        ),
    }

    let budget = DemoBudget {
        max_calls,
        max_tokens,
        timeout: Duration::from_millis(timeout_ms),
    };
    let inner: Arc<dyn ChatBackend> = Arc::new(ModelBackend::new(client.into_inner()));
    let backend = Arc::new(BudgetedBackend::new(inner, budget));
    let runner = Arc::new(BackendRunner::new(Arc::clone(&backend)));
    let service = RunService::new(
        Arc::new(lc_agents::durable::MemoryRunJournal::new()),
        Arc::new(lc_agents::durable::InProcessScheduler::new()),
        runner,
    );
    let run_id = "real-model-demo".to_string();
    service
        .submit_with_id(
            run_id.clone(),
            "Answer in one short sentence: what does a verifiable delivery report contain?"
                .to_string(),
        )
        .await?;
    service.process_one().await?;

    let progress = service
        .progress(&run_id)
        .await?
        .expect("progress after processing");
    let output = progress.output.clone().unwrap_or_default();
    let calls = backend.counters.calls.load(Ordering::SeqCst);
    let input_tokens = backend.counters.input_tokens.load(Ordering::SeqCst);
    let output_tokens = backend.counters.output_tokens.load(Ordering::SeqCst);
    let total_tokens = backend.counters.total_tokens();
    println!("phase: {:?}", progress.phase);
    if let Some(error) = &progress.error {
        println!("error: {error}");
    }
    println!("output: {}", output.trim());
    println!(
        "usage: calls={calls}/{max_calls} input_tokens={input_tokens} output_tokens={output_tokens} total_tokens={total_tokens}/{max_tokens}"
    );
    match (input_price, output_price) {
        (Some(input), Some(output)) => {
            let estimate = input_tokens as f64 / 1_000_000.0 * input
                + output_tokens as f64 / 1_000_000.0 * output;
            println!(
                "estimated cost (host prices, estimate only; vendor bill authoritative): ${estimate:.6}"
            );
        }
        _ => println!("estimated cost: unknown"),
    }

    // Deterministic business check on the captured output.
    let completed_without_error =
        progress.phase == lc_runtime::TaskPhase::Succeeded && !output.trim().is_empty();
    let check = if completed_without_error {
        EvidenceCheck::passed("non-empty-answer", "demo-verifier-v1", "real-model-demo")
            .with_evidence(format!(
                "provider usage: {total_tokens} tokens in {calls} call(s)"
            ))
    } else {
        EvidenceCheck::failed(
            "non-empty-answer",
            "demo-verifier-v1",
            "real-model-demo",
            progress
                .error
                .clone()
                .unwrap_or_else(|| "provider returned an empty answer".to_string()),
        )
    };
    let conclusion = if check.status == CheckStatus::Passed {
        CheckStatus::Passed
    } else {
        CheckStatus::Failed
    };
    assert_eq!(check.status, conclusion);
    let report = EvidenceReport::assemble(
        &run_id,
        "real-model-demo",
        None,
        if completed_without_error {
            ExecutionState::Confirmed
        } else {
            ExecutionState::Failed
        },
        progress.error.clone(),
        vec![check],
    );
    service.save_evidence_report(&report).await?;
    let stored = service
        .evidence_report(&run_id)
        .await?
        .expect("stored report");
    println!("evidence conclusion: {:?}", stored.conclusion);
    println!(
        "Real-model demo complete (framework budgets enforced; estimates are not vendor bills)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        usage: TokenUsage,
        delay: Duration,
        stream_usage: Option<TokenUsage>,
    }

    fn usage(input: u64, output: u64) -> TokenUsage {
        TokenUsage {
            prompt_tokens: input as usize,
            completion_tokens: output as usize,
            total_tokens: (input + output) as usize,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        }
    }

    #[async_trait]
    impl ChatBackend for MockBackend {
        fn ready(&self) -> Result<(), String> {
            Ok(())
        }

        async fn complete(&self, _messages: Vec<Message>) -> Result<LLMResult, String> {
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            Ok(LLMResult {
                content: "ok".to_string(),
                model: "mock".to_string(),
                token_usage: Some(self.usage.clone()),
                tool_calls: None,
                thinking_content: None,
                finish_reason: None,
            })
        }

        async fn stream_chat(
            &self,
            _messages: Vec<Message>,
        ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, String>> + Send>>, String>
        {
            let chunks = vec![
                Ok(StreamChunk {
                    text: "ok".to_string(),
                    ..StreamChunk::default()
                }),
                Ok(StreamChunk {
                    token_usage: self.stream_usage.clone(),
                    ..StreamChunk::default()
                }),
            ];
            Ok(Box::pin(futures_util::stream::iter(chunks)))
        }
    }

    fn budget(max_calls: u64, max_tokens: u64, timeout_ms: u64) -> DemoBudget {
        DemoBudget {
            max_calls,
            max_tokens,
            timeout: Duration::from_millis(timeout_ms),
        }
    }

    #[tokio::test]
    async fn call_count_budget_is_enforced() {
        let mock = Arc::new(MockBackend {
            usage: usage(1, 1),
            delay: Duration::ZERO,
            stream_usage: None,
        });
        let backend = BudgetedBackend::new(mock, budget(1, 100, 1000));
        assert!(backend.complete(vec![]).await.is_ok());
        let error = backend.complete(vec![]).await.unwrap_err();
        assert!(error.contains("call budget exhausted"), "{error}");
        assert_eq!(backend.counters.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn timeout_and_token_budget_are_enforced() {
        let slow = Arc::new(MockBackend {
            usage: usage(1, 1),
            delay: Duration::from_millis(80),
            stream_usage: None,
        });
        let backend = BudgetedBackend::new(slow, budget(1, 100, 20));
        let error = backend.complete(vec![]).await.unwrap_err();
        assert!(error.contains("timed out"), "{error}");

        let over = Arc::new(MockBackend {
            usage: usage(8, 5),
            delay: Duration::ZERO,
            stream_usage: None,
        });
        let backend = BudgetedBackend::new(over, budget(1, 10, 1000));
        let error = backend.complete(vec![]).await.unwrap_err();
        assert!(error.contains("token budget exceeded"), "{error}");
        assert_eq!(backend.counters.total_tokens(), 13);

        let second = BudgetedBackend::new(
            Arc::new(MockBackend {
                usage: usage(4, 4),
                delay: Duration::ZERO,
                stream_usage: None,
            }),
            budget(1, 8, 1000),
        );
        assert!(second.complete(vec![]).await.is_ok());
        let error = second.complete(vec![]).await.unwrap_err();
        assert!(error.contains("budget exhausted"), "{error}");
    }

    #[tokio::test]
    async fn stream_path_counts_usage_and_enforces_budget() {
        let mock = Arc::new(MockBackend {
            usage: usage(0, 0),
            delay: Duration::ZERO,
            stream_usage: Some(usage(6, 6)),
        });
        let backend = BudgetedBackend::new(mock.clone(), budget(1, 20, 1000));
        let mut stream = backend.stream_chat(vec![]).await.unwrap();
        let mut items = Vec::new();
        while let Some(item) = stream.next().await {
            items.push(item);
        }
        assert!(items.iter().all(Result::is_ok));
        assert_eq!(backend.counters.total_tokens(), 12);

        let backend = BudgetedBackend::new(mock, budget(1, 10, 1000));
        let mut stream = backend.stream_chat(vec![]).await.unwrap();
        let first = stream.next().await.unwrap();
        assert!(first.is_ok());
        let second = stream.next().await.unwrap();
        assert!(
            matches!(&second, Err(error) if error.contains("token budget exceeded")),
            "unexpected stream result: {second:?}"
        );
    }
}
