//! Optional real-model long-task demo (0.37.0 F06).
//!
//! This example is separate from the keyless `long_running_task` walkthrough:
//! its metrics come from a real provider and must not be compared with the
//! simulated example.
//!
//! Environment (any provider supported by `LLMClient::from_env`):
//! - `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, ...);
//!   optional `OPENAI_BASE_URL` / `OPENAI_MODEL` etc. follow the provider config.
//! - `LC_DEMO_MAX_TOKENS` — cumulative token budget for this demo (default 2000).
//! - `LC_DEMO_INPUT_PRICE_PER_M` and `LC_DEMO_OUTPUT_PRICE_PER_M` — optional
//!   host-supplied prices per million tokens used only to *estimate* cost.
//!
//! Cost source: token usage reported by the provider. If the two optional price
//! variables are absent, cost is reported as **unknown**; the vendor bill is
//! authoritative. The token budget is enforced by the wrapper before/after each
//! call and is not a provider-side per-request cap.
//!
//! Run: `cargo run -p lc-runtime --example long_task_real_model`
//! If no provider environment variable is set, the example prints the required
//! variables and exits successfully.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;

use lc_agents::ChatBackend;
use lc_core::language_models::{LLMResult, StreamChunk};
use lc_providers::LLMClient;
use lc_runtime::{
    BackendRunner, CheckStatus, EvidenceCheck, EvidenceReport, ExecutionState, ModelBackend,
    RunService,
};
use lc_schema::Message;

/// Wraps the real model backend with a simple cumulative token budget.
struct BudgetedBackend {
    inner: ModelBackend,
    max_tokens: u64,
    spent_tokens: AtomicU64,
}

#[async_trait]
impl ChatBackend for BudgetedBackend {
    fn ready(&self) -> Result<(), String> {
        self.inner.ready()
    }

    async fn complete(&self, messages: Vec<Message>) -> Result<LLMResult, String> {
        let spent = self.spent_tokens.load(Ordering::SeqCst);
        if spent >= self.max_tokens {
            return Err(format!(
                "token budget exhausted: {spent} >= {}",
                self.max_tokens
            ));
        }
        let result = self.inner.complete(messages).await?;
        let used = result
            .token_usage
            .as_ref()
            .map(|usage| usage.total_tokens as u64)
            .unwrap_or(0);
        self.spent_tokens.fetch_add(used, Ordering::SeqCst);
        Ok(result)
    }

    async fn stream_chat(
        &self,
        messages: Vec<Message>,
    ) -> Result<
        std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<StreamChunk, String>> + Send>>,
        String,
    > {
        self.inner.stream_chat(messages).await
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = match LLMClient::from_env() {
        Ok(client) => client,
        Err(error) => {
            println!("No provider environment detected; skipping real-model demo.");
            println!("{error}");
            println!(
                "Set OPENAI_API_KEY (or another supported provider variable) and re-run to execute."
            );
            return Ok(());
        }
    };
    let max_tokens: u64 = std::env::var("LC_DEMO_MAX_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2000);
    let input_price: Option<f64> = std::env::var("LC_DEMO_INPUT_PRICE_PER_M")
        .ok()
        .and_then(|value| value.parse().ok());
    let output_price: Option<f64> = std::env::var("LC_DEMO_OUTPUT_PRICE_PER_M")
        .ok()
        .and_then(|value| value.parse().ok());

    println!("=== Real-model demo (separate metrics from keyless examples) ===");
    println!(
        "environment: provider detected via env (LLMClient::from_env); token budget: {max_tokens}"
    );
    match (input_price, output_price) {
        (Some(input), Some(output)) => println!(
            "cost source: host-supplied estimate (input ${input}/M, output ${output}/M); vendor bill is authoritative"
        ),
        _ => println!(
            "cost source: unknown (set LC_DEMO_INPUT_PRICE_PER_M and LC_DEMO_OUTPUT_PRICE_PER_M to estimate); vendor bill is authoritative"
        ),
    }

    let backend = Arc::new(BudgetedBackend {
        inner: ModelBackend::new(client.into_inner()),
        max_tokens,
        spent_tokens: AtomicU64::new(0),
    });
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
    let spent = backend.spent_tokens.load(Ordering::SeqCst);
    let usage = service.events(&run_id).await.ok().and_then(|events| {
        events.iter().rev().find_map(|event| match &event.event {
            lc_agents::durable::RunEventKind::RunFinished { tokens, .. } => *tokens,
            _ => None,
        })
    });
    println!("phase: {:?}", progress.phase);
    println!("output: {}", output.trim());
    println!("usage: spent_tokens={spent} reported_tokens={:?}", usage);
    if let (Some(input), Some(output_price)) = (input_price, output_price) {
        // Tokens are reported as a total here; without a provider split the
        // estimate uses the output price for all tokens and is labelled as such.
        let estimate = spent as f64 / 1_000_000.0 * output_price;
        println!(
            "estimated cost (all tokens at output price {output_price}/M; input price {input}/M unused without split): ${estimate:.6}"
        );
    } else {
        println!("estimated cost: unknown");
    }

    // Deterministic business check on the captured output.
    let check = if output.trim().is_empty() {
        EvidenceCheck::failed(
            "non-empty-answer",
            "demo-verifier-v1",
            "real-model-demo",
            "provider returned an empty answer",
        )
    } else {
        EvidenceCheck::passed("non-empty-answer", "demo-verifier-v1", "real-model-demo")
            .with_evidence(format!("provider usage: {spent} tokens"))
    };
    let conclusion = if output.trim().is_empty() {
        CheckStatus::Failed
    } else {
        CheckStatus::Passed
    };
    assert_eq!(check.status, conclusion);
    let report = EvidenceReport::assemble(
        &run_id,
        "real-model-demo",
        None,
        if output.trim().is_empty() {
            ExecutionState::Failed
        } else {
            ExecutionState::Confirmed
        },
        None,
        vec![check],
    );
    service.save_evidence_report(&report).await?;
    let stored = service
        .evidence_report(&run_id)
        .await?
        .expect("stored report");
    println!("evidence conclusion: {:?}", stored.conclusion);
    println!("Real-model demo complete.");
    Ok(())
}
