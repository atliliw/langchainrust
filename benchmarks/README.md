# langchainrust-benchmarks

Framework-overhead harness: a hand-written plan/act loop versus `AgentExecutor`,
both driven by mock models and a mock tool with **zero I/O**. Whatever time is
measured is the framework's own bookkeeping — step construction, tool lookup,
hook dispatch, tracing spans, cache checks, retries.

## Run

```bash
cargo run --release --manifest-path benchmarks/Cargo.toml
```

Release mode is required for meaningful numbers. The harness is its own
workspace root and is excluded from the root workspace, so it never enters
`cargo test --workspace`.

## What it reports

- Median wall-clock time per complete agent run, in microseconds.
- Two workloads: **1 tool call** (5,000 measured runs) and **8 tool calls**
  (2,000 measured runs).
- Both the hand-written loop and `AgentExecutor` get the same mock model and
  tool, and the first 200 runs of each are warm-up (not measured).

## Interpreting results

- These are **relative** numbers on one machine, not an absolute latency claim.
  Compare the two columns from the same run, not across machines.
- The mock model returns immediately, so the difference isolates framework
  overhead rather than provider or network cost.
- Changes to hooks, tracing, caching, retries, or tool lookup should show up
  here; run before and after a change and compare medians.
- Record the CPU, OS, Rust version, and whether `CARGO_INCREMENTAL` was off when
  publishing numbers.
