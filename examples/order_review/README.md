# Offline order review

After approval the example reopens the database, calls Step::recover from the managed recovery hook and checks the persisted handoff before continuing.

Run this independent consumer from the repository root with Rust 1.85.

```sh
cargo run --manifest-path examples/order_review/Cargo.toml
```

A loopback HTTP peer serves deterministic MCP tools for both data sources. No external accounts or model keys are required. The example records model cost and read-only ledger counts on the final continuation. Cargo may fetch dependencies on the first build. Add `--offline` if those dependencies are cached.

The example opens a temporary SQLite database, submits a review and changes the scope while waiting. It closes the service and reopens it before answering the first question. A changed snapshot forces a second approval. A missing column causes a switch to an authorized read-only backup. Two branches share a one-unit budget. The scope check runs locally when the classification branch has reserved the available unit.

The console reports one JSON object per run. The first run and a candidate-only run must withhold the list because the classifier includes a pending refund. A paired offline replay checks the original failure, a counterexample and a holdout. The host explicitly approves the correction. The third run must return just A1. Store B must never see the correction. Revocation should restore the original failing result without publishing an incorrect report.

The runtime, file-backed queue, revision checks, planning, budget, evidence reports and experience lifecycle are library components. The MCP export, ledger, classifications, branch work, host authorization and user answers are deterministic fixtures. Service reopen runs within one process. Each trial has its own database and an in-memory learning store shared by the trials. The example does not attest external protocol compatibility, measure actual model quality, or charge a provider.

In a deployment, bind feedback to authenticated principals and event IDs. Supply authorized artifact readers, scrub fixture text before capture, supervise offline replay in an environment without external write credentials, and require independent approval of the reviewed record and its scores. Persist the regression case, dispatch receipts and evidence in authorized storage. Audit writes and provider requests are separate operations, so reconcile any missing receipt before retrying.
