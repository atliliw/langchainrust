#!/usr/bin/env bash
# Targeted local regression entry point. No paid providers or publishing.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
cargo test -p lc-runtime --features managed,artifacts --lib --test managed_fairness --test managed_controls --test managed_timeline --test managed_dispatch --test managed_recovery --test managed_publication --test managed_wait_failures --test managed_schedule_versions
# Run separately on a host able to admit the initial claim in 500 ms.
if [[ "${RUN_SHORT_LEASE:-0}" == "1" ]]; then
  cargo test -p lc-runtime --features managed --test managed_wait_failures -- --ignored --exact combined_checkpoint_limit_short_lease_stress
fi
cargo test -p lc-agents --no-default-features --features sqlite-store --lib durable::sqlite::
cargo test -p lc-agents --no-default-features --lib -- adaptive_run:: plan_execute::
cargo test -p langchainrust --no-default-features --features feedback,experience,regression --lib -- learning:: experience_candidates:: experience_runtime:: regression:: feedback::
cargo test -p langchainrust --features managed-agent,experience,a2a --test managed_application
cargo test -p lc-a2a --features axum --lib client::delegation::
cargo test -p lc-mcp --lib task
cargo test -p lc-tools --features remote-skills --lib remote_skills::
cargo run --manifest-path examples/managed_start/Cargo.toml
cargo run --manifest-path examples/managed_start/Cargo.toml --example answer
cargo run -p lc-runtime --features managed --example release_watch
cargo run --manifest-path examples/order_review/Cargo.toml
if [[ "${RUN_PACKAGE_SMOKE:-0}" == "1" ]]; then
  python3 scripts/check-managed-consumer.py
fi
# Keep fairness, overload and crash assertions in the normal smoke path.
cargo run -p lc-runtime --features managed --example managed_capacity -- 20 10 1 fixture
if [[ "${RUN_CAPACITY:-0}" == "1" ]]; then
  for n in 1000 10000; do
    cargo run --release -p lc-runtime --features managed --example managed_capacity -- "$n" 1 5 "${CAPACITY_MODE:-live}"
  done
fi
# Optional acceptance checks use independently provisioned local services.
if [[ -n "${LC_TEST_POSTGRES_URL:-}" ]]; then
  cargo test -p lc-runtime --features managed-postgres --test managed_postgres --test managed_postgres_http -- --ignored
fi
if [[ -n "${MCP_TASKS_SDK_HOME:-}" ]]; then
  cargo test -p lc-runtime --features managed --test mcp_tasks_official_sdk -- --ignored
fi
