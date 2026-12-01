# Cross-framework overhead benchmark (layer 1 + 2)

Reproducible comparison of **framework overhead**, not model latency.

- langchainrust `0.32.0` (path)
- rig-core `0.44.0`
- swiftide `0.32.1`

All frameworks talk to the same local OpenAI-compatible stub
(`127.0.0.1`, no network, no API key). Toolchain:
`1.97.0-x86_64-pc-windows-gnu`, `--release`.

## Methodology

- **Stub**: one axum route `POST /v1/chat/completions`. It returns a fixed
  completion, or a calculator `tool_call` when the request carries tools and
  the expected number of tool results has not been reached.
- **Warmup**: chat 50 iterations, agents 20, RAG 20.
- **Measured**: chat 500 iterations, agent-1 200, agent-5 100, RAG 200.
- **Reported**: p50, p95, mean in microseconds (framework-side wall clock).
- **Workloads**:
  - `chat`: one chat completion.
  - `agent-1-tool`: agent + one calculator call.
  - `agent-5-tools`: agent + five calculator calls.
  - `rag-100-docs`: 100 documents, BM25 top-5, one completion.

### Version / platform caveats

- rig-core 0.47.1 and swiftide 0.34.0 both require rustc 1.97.1; the machine's
  installed toolchain is 1.93. rig-core **0.44.0** (MSRV 1.95) and swiftide
  **0.32.1** were pinned because they compile with the available 1.97.0 GNU
  toolchain. Numbers are valid for those pinned versions, not the latest.
- swiftide-core 0.32.1 unconditionally imports `std::os::unix::ffi::OsStrExt`
  and therefore does not build on Windows. `vendor/swiftide-core` is a
  one-hunk compile fix (`as_encoded_bytes()` instead of `as_bytes()`); no
  behavior change.
- swiftide 0.32.1 requires `async-openai 0.30.0`; it is pinned because the
  loose `>=0.29.6` requirement otherwise resolves to an incompatible 0.41.
- rig-core 0.44 no longer exposes the agent abstraction (`rig` facade only);
  its agent/RAG workloads are reported as N/A rather than faking a loop.
  swiftide's agent/RAG pipelines are out of scope for this first version.

## Layer 1 — runtime overhead (release, Windows, µs)

<!-- LAYER1 -->
| framework | workload | p50 | p95 | mean | n |
|---|---|---:|---:|---:|---:|
| langchainrust | chat | 81 | 168 | 97 | 500 |
| rig-core | chat | 124 | 251 | 147 | 500 |
| swiftide | chat | 89 | 174 | 106 | 500 |
| langchainrust | agent-1-tool | 296 | 468 | 324 | 200 |
| langchainrust | agent-5-tools | 1,065 | 1,626 | 1,140 | 100 |
| langchainrust | rag-100-docs | 103 | 170 | 116 | 200 |
| rig-core | agent-1-tool / agent-5-tools / rag | N/A | N/A | N/A | — |
| swiftide | agent-1-tool / agent-5-tools / rag | N/A | N/A | N/A | — |

**Reading the table**

- These are **framework-side** microsecond costs; a real provider call is
  seconds, so do not present them as end-to-end speed.
- `chat` is the only apples-to-apples row across all three.
- Agent/RAG rows show langchainrust's own overhead (`agent-5-tools` is roughly
  3.6× `agent-1-tool`, i.e. per-tool cost dominates).
- N/A means the pinned version does not expose the same abstraction in the
  crate that builds here; it is not a performance claim.

## Layer 2 — cold build, binary size, dependency count

Each framework has its own minimal probe crate under `frameworks/`, built once
in a fresh `CARGO_TARGET_DIR` (true cold build, same 1.97.0 GNU toolchain):

| framework | cold release build | binary | dependency count |
|---|---:|---:|---:|
| langchainrust | 152 s | 24,252,124 B (23.1 MiB) | 292 |
| rig-core 0.44 | 115 s | 19,900,168 B (19.0 MiB) | 194 |
| swiftide 0.32.1 | 86 s | 18,096,250 B (17.3 MiB) | 292 |

**Do not read this as "rig is leaner".** The probes exercise different
surfaces:

- the langchainrust probe links the facade's **default build** (agents, RAG,
  sessions, evaluation, tools, LangGraph), not just a chat client;
- the rig probe links only `rig-core` completion;
- the swiftide probe links only the `openai` integration.

A like-for-like size comparison needs matching feature surfaces (e.g.
`langchainrust --no-default-features`), which is a follow-up measurement.

## Reproduce

```bash
# Layer 1 (release, local stub)
RUSTUP_TOOLCHAIN=1.97.0-x86_64-pc-windows-gnu \
  CARGO_TARGET_DIR=/d/rt-bench cargo run --release

# Layer 2
./measure_build.sh
```
