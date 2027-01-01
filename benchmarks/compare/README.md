# Local framework overhead comparison for LangChainRust 0.38.0

The harness pins the local facade to 0.38.0, rig-core to 0.44.0, Swiftide to
0.32.1 and async-openai to 0.30.0. This independent workspace needs a Rust
toolchain compatible with those dependencies, separate from the framework MSRV.
The vendored swiftide-core patch replaces a Unix-only byte conversion for Windows.

## Reproduce

Run inside this directory with a dedicated temporary target on a volume
with sufficient space. The first build may fetch dependencies. For repeated
measurements keep the generated lockfile and use Cargo's --locked option.
Use a current stable toolchain for the external comparison.

```sh
# Once per fresh checkout. Swiftide permits a second, incompatible async-openai
# even with the direct version pin. Unify the transitive copy if present.
cargo +stable generate-lockfile
cargo +stable tree -d | grep '^async-openai '
# If the second version is 0.43.0, use this command (adjust to match tree).
cargo +stable update -p async-openai@0.43.0 --precise 0.30.0
# Smoke run. No provider credentials or paid model calls.
LC_BENCH_WARMUP=1 LC_BENCH_SAMPLES=3 cargo +stable run --release --locked
# Measure with the defaults. Keep stderr with the results.
cargo +stable run --release --locked > samples.csv 2> environment.log
```

The executable reports dependency versions from its own lockfile, OS,
architecture, available CPUs, debug assertions and a runtime compiler probe.
Record the selected compiler and hardware independently when publishing.
Do not compare debug builds with release builds. Repeat runs on an idle host.

## What a row means

- All three clients send the same question to an ephemeral loopback HTTP
  server. Chat requests return a fixed answer. Tool-proposal requests carry
  a calculator declaration with a required expression. The harness validates
  the decoded name and argument for every client. Both rows require exactly
  one request per sample. Tool proposal measures a single model turn only.
- Only LangChainRust runs the end-to-end one-tool and five-tool loops and
  the 100-document BM25 retrieval workload. The stub verifies the expected
  model request count via the harness. These rows have no competitor ranking.
- Samples include request construction, local HTTP, response decoding,
  and answer checks. Client creation and indexing happen before timing.
  The local fixture does not measure model latency or answer quality.
- Warmup and measured iterations default to 50/500 for chat and proposal,
  20/200 for one tool and RAG, and 20/100 for five tools. Each override
  accepts 1 through 100000. CSV latency units are microseconds. Percentiles
  use nearest rank. A small sample only verifies that the harness works.

## Historical results for 0.32.0 only

These archived measurements predate the added proposal workload and revised
timing boundaries. They must not be presented as 0.38.0 performance results.
Historical toolchain was 1.97.0 GNU on Windows. The optional measure_build.sh
script measures separate minimal build probes.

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
