# Evaluation

LangChainRust provides 10 built-in evaluators and an LLM-as-judge for quantifying prompt and model changes.

## Evaluators

| Evaluator | Type | Description |
|-----------|------|-------------|
| `ExactMatch` | String | Returns 1.0 for exact match, 0.0 otherwise |
| `StringDistance` | String | Levenshtein distance normalized to 0.0-1.0 |
| `ContainsKeyword` | Rule | Checks for keyword presence (any or all) |
| `RegexMatch` | Rule | Matches against a regex pattern |
| `LengthCheck` | Rule | Validates output length within min/max bounds |
| `Bleu` | NLP | BLEU score with character-level Chinese support |
| `EmbeddingSimilarity` | Semantic | Cosine similarity of embeddings mapped to 0.0-1.0 |
| `LLMAsJudge` | LLM | LLM scores predictions on a configurable rubric |
| `Faithfulness` | LLM | Verifies claims against reference context |
| `PairwiseJudge` | LLM | Compares two predictions with position-bias mitigation |

## Core Types

```rust
pub struct Score { pub value: f64, pub label: Option<String> }  // 0.0-1.0
pub struct Example {
    pub input: String,
    pub reference: String,
    pub contexts: Vec<String>,  // retrieved RAG contexts, rank order; [] for non-RAG tasks
}
pub struct Dataset { pub examples: Vec<Example> }
// Report 携带原文 + 汇总(均值/标准差)+ 失败清单,可反序列化(落盘二次分析)
pub struct Report {
    pub per_example: Vec<ExampleReport>,          // 每条含 input/reference/prediction 原文
    pub summary: HashMap<String, ScoreSummary>,   // 每个评测器: mean / std / count
    pub failures: Vec<FailureRecord>,             // 逐条容错记录(为空 = 全部成功)
}
pub struct ExampleReport {
    pub index: usize,
    pub input: String,
    pub reference: String,
    pub prediction: String,
    pub scores: HashMap<String, Score>,
}
pub struct ScoreSummary { pub mean: f64, pub std: f64, pub count: usize }
```

## Agent trajectory evaluation

Trajectory evaluation scores the recorded tool calls as well as an optional
final answer. The caller supplies the steps and expectations; this evaluator
does not collect them from an agent or decision ledger automatically.

```rust
use langchainrust::evaluation::{
    ToolExpectation, Trajectory, TrajectoryEvaluator, TrajectoryStep,
};
use serde_json::json;

let trajectory = Trajectory {
    steps: vec![TrajectoryStep::new("search", json!({"query": "Rust"}))],
    expected: vec![ToolExpectation::new("search").with_argument("query", json!("Rust"))],
    final_answer: "Found it".into(),
    reference_answer: Some("Found it".into()),
};
let score = TrajectoryEvaluator::new().evaluate(&trajectory);
assert!(score.passed);
```

The result reports tool precision, recall and F1, required-argument accuracy,
step efficiency, optional answer match, weighted `score` and `passed`. Default
weights are `0.4 / 0.3 / 0.2 / 0.1` for tool F1, arguments, efficiency and
answer; when no reference answer is supplied, the other weights are
renormalized. The default pass threshold is `0.8`, and passing also requires
all expected tools and required arguments to match. Expected and actual calls
are matched by tool and arguments rather than requiring the same order. This
metric does not itself measure token cost, latency or factual correctness.

## Agent task evaluation (offline)

`AgentTaskRunner` evaluates one Agent run per task, not just a single text
prediction. A task has a stable `case_id`, input, optional expected answer,
answer assertions, expected tool calls, and expected sources. The report keeps
per-task results, aggregate metrics, failures, and a baseline comparison keyed
by `case_id`.

```rust
use langchainrust::evaluation::{
    AgentAssertion, AgentRunResult, AgentTask, AgentTaskDataset, AgentTaskRunner,
    AgentToolEvent, AgentToolStatus, ScriptedAgent, ToolExpectation,
};
use serde_json::json;

let dataset = AgentTaskDataset::new(vec![
    AgentTask::new("case-1", "2+2?")
        .with_expected_answer("4")
        .with_assertion(AgentAssertion::Contains { text: "4".into() })
        .with_expected_tool(
            ToolExpectation::new("calculator").with_argument("expression", json!("2+2")),
        )
        .with_expected_source("doc-1"),
])
.with_dataset_version("v1");

let mut agent = ScriptedAgent::new();
agent.insert(
    "case-1",
    AgentRunResult::completed("4")
        .with_tool_events(vec![AgentToolEvent::new(
            "call-1",
            "calculator",
            json!({"expression": "2+2"}),
            AgentToolStatus::Ok,
        )])
        .with_sources(vec!["doc-1".into()]),
);

let report = AgentTaskRunner::new().run(&dataset, &agent).await?;
assert_eq!(report.summary.pass_rate, 1.0);
```

The first version is intentionally executor-agnostic:

- `ScriptedAgent` returns prebuilt results for tests and offline examples;
- `lc-testkit::ReplayAgent` is answer-only: it replays one chat response per
  task and leaves `tool_events` empty rather than guessing tools from text;
- `lc-testkit::ExecutorAgent` wraps a real `AgentExecutor` built with a
  `ToolRecorder` hook and records tool events from execution, not from the
  final answer. It covers the non-streaming `invoke` path; streaming tool
  events still require the executor's call-level event surface.

Unknown token/cost/duration values stay `None`; they are never defaulted to
zero. A task that did not execute is never counted as passed. Reports with a
different `dataset_version` or `environment` are marked incomparable by
`compare_agent_reports` instead of being diffed silently.

Run the offline example:

```bash
cargo run -p lc-evaluation --example agent_task
```

## Batch Evaluation

```rust
use langchainrust::{EvalRunner, ExactMatch, StringDistance, Dataset, Example, Evaluator};

let dataset = Dataset::new(vec![
    Example::new("2+2?", "4"),
    Example::new("Capital of France?", "Paris"),
]);

let runner = EvalRunner::new(vec![
    Box::new(ExactMatch),
    Box::new(StringDistance),
]);

let report = runner.run(&dataset, &predictor).await?;
// report.summary: {"exact_match": ScoreSummary { mean: 0.5, .. }, "string_distance": { .. }}
// 单条 predict / 打分失败不中断整批,记入 report.failures(P1-3)
```

## Individual Evaluators

```rust
use langchainrust::{ContainsKeyword, RegexMatch, LengthCheck, Bleu, LLMAsJudge, Faithfulness};

// Rule-based
let eval = ContainsKeyword::new(vec!["Rust".into()]).all_required(true);
let score = eval.eval("What language?", "Rust is great", "").await?;

let eval = RegexMatch::new(r"\d+")?;
let score = eval.eval("Calculate", "The answer is 42", "").await?;

let eval = LengthCheck::new().min(10).max(100);

// BLEU
let eval = Bleu::new().with_char_level(true); // for Chinese

// LLM-as-judge
let eval = LLMAsJudge::new(judge_llm)
    .with_rubric("Score accuracy on a scale of 0-10")
    .with_max_score(10);

// Faithfulness (hallucination detection)
let eval = Faithfulness::new(judge_llm)
    .with_llm_split(true)  // LLM-based claim splitting
    .with_empty_score(0.0);
```

## Pairwise Comparison

```rust
use langchainrust::{PairwiseJudge, Verdict};

let judge = PairwiseJudge::new(llm).with_rubric("Which answer is more accurate?");
let verdict = judge.compare("What is X?", "Answer A", "Answer B").await?;
// Verdict::AWins, BWins, or Tie
```

`PairwiseJudge` 也实现了 `PairwiseEvaluator` trait(P1-1),可以直接进 `EvalRunner`
统一报告:成对评测器以 `(prediction, reference)` 作为 A/B 两个候选(竞技场用法把待比
答案放进 reference 槽),得分 1.0 = prediction 优、0.5 = 平局、0.0 = reference 优:

```rust
let runner = EvalRunner::new(vec![/* 单点评测器 */])
    .with_pairwise(vec![Box::new(judge)]);
let report = runner.run(&dataset, &predictor).await?;
```

## Trace → Golden → Regression Gate

Offline datasets go stale; the companion `lc-testkit` crate closes the loop from
**production traces** to a checked-in golden set to a CI regression gate. It is a
direct/dev dependency (`lc-testkit = "0.33"`) rather than part of the facade.

The mapping from a recorded model exchange to one `Example` is fixed:

- `input` ← the **last** human message in the recorded request history (agent-loop
  re-requests still carry the real user turn there);
- `reference` ← the recorded assistant text;
- `contexts` ← non-empty tool-result messages in order, so RAGAS-style context
  precision/recall evaluators can score retrieval too.

Agent loops record several exchanges per user turn, including pure tool-call responses
with empty text — `is_scoring_candidate` filters those out (`GoldenError` names the row
that has no human message or empty reference).

```rust,ignore
// One recording file (from RecordingProvider) -> golden JSONL checked into the repo.
let exchanges = read_exchanges("traces/recorded.jsonl")?;
let scored: Vec<_> = exchanges.iter().filter(|e| is_scoring_candidate(e)).cloned().collect();
let dataset = golden_dataset(&scored)?;
write_golden_jsonl(&dataset, "eval/golden.jsonl")?;

// Fully offline smoke/baseline run: a FIFO ReplayPredictor over the same file
// reproduces every recorded reference exactly — zero network, no API key.
let (dataset, replay) = replay_golden_from_file("traces/recorded.jsonl", ReplayStrategy::Fifo)?;
let report = EvalRunner::new(vec![Box::new(ExactMatch)])
    .run(&dataset, &replay)
    .await?;
```

For the real regression run, load the checked-in JSONL (`Dataset::from_jsonl`) with a
predictor wrapping the **new** prompt/model, then compare the two reports:

```rust
use langchainrust::{compare_reports, Report};

// baseline = serialized Report from the known-good build (Report round-trips JSON).
let cmp = compare_reports(&baseline, &candidate, 0.02);
assert!(!cmp.is_regressed(), "regressed:\n{}", cmp.to_table());
```

A metric regresses when its mean drops by strictly more than the tolerance —
`delta < -tolerance`, so a boundary move of exactly `-0.02` still passes. `ReportComparison`
also lists per-evaluator `MetricDelta`s plus `added` / `dropped` evaluator names, so a
candidate that silently stops running an evaluator is visible in the same table.

## Verifier / Best-of-N

A judge answers "is this good?"; a verifier answers "how strongly does this satisfy the
criteria?" with a score fine-grained enough to compare candidates.

```rust
use langchainrust::evaluation::{best_of_n, LogprobVerifier};

let verifier = LogprobVerifier::new(openai_chat)  // requires a logprob-capable provider
    .with_max_score(9)
    .with_top_logprobs(5);

let candidates = vec![candidate_a, candidate_b, candidate_c];
let result = best_of_n(&verifier, "task description", &candidates).await?;
```

`LogprobVerifier` expands the first score-bearing token into its `top_logprobs`
distribution and takes the expectation instead of the argmax. For providers without
logprobs (Anthropic, most local servers), `JudgeVerifier` parses a single integer and
reports `confidence = 0.25` so callers do not over-trust it.

## Judge Reliability

Judge output needs position-bias and chance correction before it can gate a release:

```rust
use langchainrust::evaluation::{
    cohen_kappa, order_swap_consistent, reliability_report, same_family, Verdict,
};

// A winner must survive both A/B and B/A.
let winner = order_swap_consistent(Verdict::AWins, Verdict::BWins); // AWins

// Chance-corrected agreement.
let kappa = cohen_kappa(&[true, false, true], &[true, false, false]);

// Same-family self-preference risk.
assert!(same_family("gpt-5", "gpt-4o"));
assert!(!same_family("gpt-5", "claude-3"));

let report = reliability_report(&original, &swapped);
```

`cohen_kappa` returns `None` for empty, mismatched or degenerate (single-label)
samples. `reliability_report` aggregates `agreement`, `kappa` and `ties`.

## Hallucination spans (token-level confidence)

`HallucinationSpanEvaluator` inspects an answer's own token logprobs and merges
consecutive low-probability tokens into spans. It is a confidence signal, not a
fact check.

```toml
[dependencies]
langchainrust = { version = "0.33", features = ["hallucination-spans"] }
```

```rust
use langchainrust::evaluation::HallucinationSpanEvaluator;

let evaluator = HallucinationSpanEvaluator::new()
    .with_threshold(0.5)
    .with_max_spans(8);

// From a logprob-capable provider:
let score = evaluator.evaluate(&logprob_result)?;

// Or from raw tokens:
let report = evaluator.detect(&token_logprobs);
for span in report.spans {
    println!("{span:?}");
}
```

`evaluate` returns a `Score`; `detect` returns a `SpanReport` whose `spans` are
`FlaggedSpan` values (re-exported from `llm-token-visualizer`). Token-level
evaluation is cheap — no second model call.

This also powers `RAGPipeline::query_with_confidence`:

```rust
let result = pipeline.query_with_confidence("What changed?").await?;
if let Some(confidence) = &result.confidence {
    println!("mean_prob={:.3}", confidence.mean_prob);
    println!("perplexity={:.3}", confidence.perplexity);
}
```

Configure a logprob-capable model with `RAGPipelineBuilder::logprob_llm`.
Without one, the regular model generates an answer and confidence is `None`.
If the configured model returns no logprobs, the pipeline returns an error
instead of fabricating a verdict. See [Answer Confidence](./rag.md#answer-confidence).

## Cost and token accounting

```rust
use langchainrust::evaluation::{OverallCost, Price, PriceBook, TokenUsage};

let mut book = PriceBook::default_set();
book.set(
    "my-model",
    Price { input_per_1m: 2.5, output_per_1m: 10.0 },   // USD per 1M tokens
);

let usage = TokenUsage {
    prompt_tokens: 1_200,
    completion_tokens: 300,
    model: Some("my-model".into()),
};
let cost = book.estimate(&usage);

let mut total = OverallCost::default();
total.accumulate(&usage, &book);
```

Prices are **USD per 1M tokens** (`PriceBook::estimate` requires
`usage.model`), and `estimate` returns `None` for an unknown model — unknown
models must not be silently priced at zero if a budget depends on the number.
- `OverallCost` accumulates per run and carries per-model breakdowns.
- For live per-call accounting, use `CostTracker` (see
  [Observability](./observability.md#cost-accounting)).

## Verifiers / best-of-N

`LogprobVerifier` and `JudgeVerifier` score candidate answers so an
`AgentExecutor` can pick the best one.

```rust
use langchainrust::evaluation::{JudgeVerifier, LogprobVerifier};

let verifier = LogprobVerifier::new(logprob_llm)
    .with_max_score(10)
    .with_top_logprobs(5);

let judge_verifier = JudgeVerifier::new(llm)
    .with_max_score(10);
```

`VerificationScore::normalized()` maps the score to `[0, 1]` so verifiers with
different scales compose. Use logprob verifiers when the model supports them
(deterministic, cheap); use a judge when only a larger model can assess quality.

## Evaluation checklist

- [ ] Answer-level metrics (exact/contains/RAGAS/faithfulness) for every path.
- [ ] Trajectory-level metrics for agents (tool choice, steps, cost) — not yet
  in `lc-evaluation`; assert them in tests via tool-side effects.
- [ ] Judge reliability: run A/B and B/A, report kappa.
- [ ] Confidence: enable `hallucination-spans` and record mean probability.
- [ ] Cost: attach `CostTracker`; fail the run on a budget breach.
- [ ] Regression: golden dataset from recorded traces, gated in CI.
