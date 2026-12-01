//! Framework-overhead benchmark: hand-written plan/act loop vs [`AgentExecutor`].
//!
//! The model and the tool are mocks with zero I/O, so the measured time is the
//! framework's own bookkeeping (step construction, tool lookup, hook dispatch,
//! tracing spans, cache checks, retries, ...). Each sample runs one complete
//! agent run with 1 or 8 tool calls and the report prints the median
//! wall-clock time per run in microseconds.
//!
//! Build in release mode for meaningful numbers:
//!
//! ```bash
//! cargo run --release --manifest-path benchmarks/Cargo.toml
//! ```
//!
//! The crate is intentionally outside the root workspace (see the root
//! `Cargo.toml` `exclude` list) so it never enters `cargo test --workspace`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lc_agents::types::{AgentAction, AgentFinish, AgentOutput, AgentStep, ToolInput};
use lc_agents::{AgentError, AgentExecutor, BaseAgent};
use lc_core::runnables::RunnableConfig;
use lc_core::tools::{BaseTool, ToolError};

/// Name of the mock tool registered on the executor.
const TOOL_NAME: &str = "echo";
/// Input handed to the mock tool on every call.
const TOOL_INPUT: &str = "ping";
/// Measured runs for the single-tool-call case.
const ITERATIONS_SINGLE: usize = 5_000;
/// Measured runs for the eight-tool-call case.
const ITERATIONS_MULTI: usize = 2_000;
/// Unmeasured runs used to warm caches and branch predictors.
const WARMUP_ITERATIONS: usize = 200;

/// Stateless tool that echoes its input (no I/O, no allocation beyond the input).
struct EchoTool;

#[async_trait]
impl BaseTool for EchoTool {
    fn name(&self) -> &str {
        TOOL_NAME
    }

    fn description(&self) -> &str {
        "Echo the input back unchanged (benchmark mock)."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        Ok(input)
    }
}

/// Deterministic, zero-latency planner: emits `tool_calls` actions, then finishes.
struct MockAgent {
    tool_calls: usize,
}

#[async_trait]
impl BaseAgent for MockAgent {
    async fn plan(
        &self,
        intermediate_steps: &[AgentStep],
        _inputs: &HashMap<String, String>,
        _config: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        if intermediate_steps.len() < self.tool_calls {
            Ok(AgentOutput::Action(AgentAction {
                tool: TOOL_NAME.to_string(),
                tool_input: ToolInput::String {
                    value: TOOL_INPUT.to_string(),
                },
                log: String::new(),
                tool_call_id: None,
                server_executed: false,
            }))
        } else {
            Ok(AgentOutput::Finish(AgentFinish::new("done", String::new())))
        }
    }
}

/// One row of the report.
struct Row {
    label: &'static str,
    runs: usize,
    tool_calls: usize,
    median_us: f64,
}

/// Baseline: the same plan -> act -> observe loop, written by hand.
///
/// It calls the very same [`BaseAgent::plan`] and [`BaseTool::run`], but skips
/// every executor feature (tool index, hooks, spans, policies, caches, ...).
async fn handwritten_run(
    agent: &dyn BaseAgent,
    tool: &dyn BaseTool,
    input: &str,
) -> Result<usize, AgentError> {
    let mut inputs = HashMap::new();
    inputs.insert("input".to_string(), input.to_string());

    let mut steps: Vec<AgentStep> = Vec::new();
    loop {
        match agent.plan(&steps, &inputs, None).await? {
            AgentOutput::Action(action) => {
                let observation = tool
                    .run(action.tool_input.to_string())
                    .await
                    .map_err(|e| AgentError::Other(e.to_string()))?;
                steps.push(AgentStep::new(action, observation));
            }
            AgentOutput::Actions(actions) => {
                for action in actions {
                    let observation = tool
                        .run(action.tool_input.to_string())
                        .await
                        .map_err(|e| AgentError::Other(e.to_string()))?;
                    steps.push(AgentStep::new(action, observation));
                }
            }
            AgentOutput::Finish(finish) => {
                return Ok(finish.output().unwrap_or_default().len());
            }
        }
    }
}

/// Measures the hand-written loop, returning (median µs/run, checksum).
async fn bench_handwritten(tool_calls: usize, iterations: usize) -> (f64, usize) {
    let agent = MockAgent { tool_calls };
    let tool = EchoTool;

    for _ in 0..WARMUP_ITERATIONS {
        handwritten_run(&agent, &tool, "benchmark")
            .await
            .expect("hand-written loop failed during warmup");
    }

    let mut samples = Vec::with_capacity(iterations);
    let mut checksum = 0usize;
    for _ in 0..iterations {
        let start = Instant::now();
        let output_len = handwritten_run(&agent, &tool, "benchmark")
            .await
            .expect("hand-written loop failed");
        samples.push(start.elapsed());
        checksum = checksum.wrapping_add(output_len);
    }

    (median_micros(samples), checksum)
}

/// Measures [`AgentExecutor::invoke`], returning (median µs/run, checksum).
async fn bench_executor(tool_calls: usize, iterations: usize) -> (f64, usize) {
    let agent: Arc<dyn BaseAgent> = Arc::new(MockAgent { tool_calls });
    let tools: Vec<Arc<dyn BaseTool>> = vec![Arc::new(EchoTool) as Arc<dyn BaseTool>];
    let executor =
        AgentExecutor::new(agent, tools).with_max_iterations(tool_calls.saturating_add(2));

    for _ in 0..WARMUP_ITERATIONS {
        executor
            .invoke("benchmark".to_string())
            .await
            .expect("executor failed during warmup");
    }

    let mut samples = Vec::with_capacity(iterations);
    let mut checksum = 0usize;
    for _ in 0..iterations {
        let start = Instant::now();
        let output = executor
            .invoke("benchmark".to_string())
            .await
            .expect("executor failed");
        samples.push(start.elapsed());
        checksum = checksum.wrapping_add(output.len());
    }

    (median_micros(samples), checksum)
}

/// Median of the samples, in microseconds.
fn median_micros(mut samples: Vec<Duration>) -> f64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    let median = if samples.len() % 2 == 0 {
        (samples[mid - 1] + samples[mid]) / 2
    } else {
        samples[mid]
    };
    median.as_secs_f64() * 1_000_000.0
}

fn print_report(rows: &[Row]) {
    println!("Framework overhead benchmark (mock model + mock tool, zero I/O)");
    println!();
    println!(
        "{:<38} {:>8} {:>15} {:>22}",
        "operation", "runs", "median µs/run", "median µs/tool-call"
    );
    println!("{}", "-".repeat(86));
    for row in rows {
        println!(
            "{:<38} {:>8} {:>15.3} {:>22.3}",
            row.label,
            row.runs,
            row.median_us,
            row.median_us / row.tool_calls as f64
        );
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut rows: Vec<Row> = Vec::new();
    let mut checksums: Vec<usize> = Vec::new();

    for (tool_calls, iterations) in [(1usize, ITERATIONS_SINGLE), (8usize, ITERATIONS_MULTI)] {
        let (handwritten_us, handwritten_checksum) =
            bench_handwritten(tool_calls, iterations).await;
        let (executor_us, executor_checksum) = bench_executor(tool_calls, iterations).await;

        checksums.push(handwritten_checksum);
        checksums.push(executor_checksum);

        let handwritten_label = match tool_calls {
            1 => "hand-written loop, 1 tool call",
            _ => "hand-written loop, 8 tool calls",
        };
        let executor_label = match tool_calls {
            1 => "AgentExecutor, 1 tool call",
            _ => "AgentExecutor, 8 tool calls",
        };

        rows.push(Row {
            label: handwritten_label,
            runs: iterations,
            tool_calls,
            median_us: handwritten_us,
        });
        rows.push(Row {
            label: executor_label,
            runs: iterations,
            tool_calls,
            median_us: executor_us,
        });
    }

    print_report(&rows);

    println!();
    for pair in rows.chunks(2) {
        let (baseline, executor) = (&pair[0], &pair[1]);
        let delta = executor.median_us - baseline.median_us;
        let ratio = if baseline.median_us > 0.0 {
            executor.median_us / baseline.median_us
        } else {
            f64::INFINITY
        };
        println!(
            "{}: executor overhead {:+.3} µs/run ({:.2}x of the hand-written loop)",
            executor.label, delta, ratio
        );
    }

    // Both paths execute the same plan; equal checksums prove the comparison
    // measured equivalent work rather than a silently short-circuited loop.
    let all_equal = checksums
        .chunks(2)
        .all(|pair| pair.len() == 2 && pair[0] == pair[1]);
    println!();
    println!(
        "checksum parity: {}",
        if all_equal {
            "ok (both paths produced the same output)"
        } else {
            "MISMATCH (the two paths did different work)"
        }
    );
    if !all_equal {
        std::process::exit(1);
    }
}
