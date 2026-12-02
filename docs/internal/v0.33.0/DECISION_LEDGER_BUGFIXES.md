# Decision Ledger Bug Fixes

Review date: 2026-12-02

This file records the functional issues found in the v0.33.0 decision-ledger
implementation and the fixes to make in this pass.

## Planned fixes

| Priority | Issue | Planned behavior |
|---|---|---|
| High | Reopening a graph or creating separate graph/agent contexts for the same `run_id` can reuse sequence numbers. The persistent backends then treat new records as duplicates and silently discard them. | Initialize sequence counters from persisted events when a run starts. Document that independently active contexts must use distinct run ids because this API does not expose a shared allocator. |
| High | JSONL idempotency state is local to one `JsonLinesLedger` instance. Separate instances can race on the same run file and append duplicate `(run_id, seq)` records. | Share writer state and locking across instances in-process; document that separate processes must not concurrently write the same JSONL directory. |
| Medium | A LangGraph interrupt with a checkpointer returns before recording an event; without a checkpointer, a normal suspension is recorded as `Error`. | Record suspension consistently as a non-error event and preserve the existing interrupt result/checkpoint behavior. |
| Medium | Several orchestrators return errors via `?` without writing an `Error` event (including Plan-Execute, Reflexion, SelfDiscover, and ReWOO paths). | Record the error before returning while preserving the original error value and public behavior. |
| Low | Some call sites compute content hashes whenever a context exists, even if that context has no ledger. | Keep event construction and hashing lazy until a ledger is attached. |
| Low | `lc ledger explain` says a run ended without errors whenever no `Error` event is present, even for a partial ledger. | Describe only what the event log proves: whether an error event was recorded. |

## Verification

After implementation, inspect the final diff and run the relevant formatting and
compile checks. Do not run the test suite unless separately requested.

Formatting check: `cargo fmt --all -- --check` passed.
Compile check: affected workspace crates with both ledger database features
passed `cargo check`.
Tests: not run.

## Status

- [x] Review findings captured
- [x] Sequence recovery and collision documentation
- [x] JSONL writer coordination across in-process instances
- [x] LangGraph interrupt event classification
- [x] Missing orchestrator error events
- [x] Lazy hashing paths
- [x] CLI explanation wording
- [x] Final static review

## Remaining limits

- Independent contexts do not share a live sequence allocator. Use distinct
  run ids when they may write concurrently.
- JSONL write coordination is process-local. Cross-process concurrent writers
  to one directory remain unsupported; use SQLite or Postgres for that setup.
