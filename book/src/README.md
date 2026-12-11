# LangChainRust

Production-grade Rust agents with crash-safe tool execution. A 25-crate
pure-Rust workspace with one public facade: agents, RAG / BM25 / hybrid
retrieval, LangGraph, MCP, A2A, guardrails, evaluation, and a production
runtime.

## Start here

- [0.35.0 Upgrade & Operations](migration/v0.34-to-v0.35.md) — SQLite operation store, A2A v1 interop, and recovery verification
- [Quick Start](quick-start.md) — a working agent in 5 minutes (Rust or Python)
- [Installation](installation.md) — versions, feature flags, MSRV
- [CLI (`lc`)](cli.md) — scaffold, run, serve, evaluate
- [Agents](agents.md) — function calling, ReAct, planning, subagents
- [RAG & Retrieval](rag.md) — hybrid search, RAPTOR, GraphRAG, confidence
- [MCP Protocol](mcp.md) — client, server, 2026-07-28 compliance
- [A2A Protocol](a2a.md) — discovery, federation, trust, push
- [Production Runtime](runtime.md) — HTTP service skeleton, sessions, auth and metrics
- [Security](security.md) — SSRF, secrets, sandboxes, trust
- [Observability](observability.md) — metrics sinks, cost, circuit breaking
- [Testing](testing.md) — record/replay, golden datasets, HTTP mock
- [Core HTTP & Shared Utilities](core-utils.md) — bounded HTTP, structured judge, tolerant JSON
- [Evaluation](evaluation.md) — evaluators, verifiers, regression gates

## Why this framework

- **Pure Rust** — one binary, no Python runtime
- **Production-first** — durable execution, approvals, budgets, guardrails, audit
- **Protocol-complete** — MCP, A2A, and an OpenAI-compatible endpoint
- **Verifiable** — evaluators, verifiers, regression gates
