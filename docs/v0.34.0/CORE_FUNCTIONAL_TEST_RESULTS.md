# Core functional test results

## Follow-up after fixes

The Agent library suite now passes 562 tests, the session library suite passes 132 tests, and the Bedrock-enabled provider suite passes 355 tests with one ignored. This includes the previously failing Windows transcript repair and the four prior test failures. The session index computation now excludes metadata, and the Bedrock fixture includes the asserted header.

The browser CDP suite had 18 passes, one failure and one ignored test. `per_hop_interception_sends_failrequest_for_private` observed an empty mock decision list. The mock sends the load event before it receives the decision, so the immediate assertion can race the mock task; this failure alone does not establish that the request was allowed. Re-running that individual test was blocked by access denied on the configured Cargo target lock.

For Chrome launched by `ChromeLauncher`, a new local resolving proxy validates and connects to a pinned address. This has not been verified with a real Chrome/DNS-rebinding setup. Externally managed Chrome attached through CDP remains subject to post-connect detection and is not protected by that proxy.

Offline library tests on Windows, 2026-12-07. These results cover the current working tree and do not establish correctness of untested features or real external services.

| Area | Command | Result |
| --- | --- | --- |
| Agent and tool execution | `cargo test -p lc-agents --lib --offline` (as part of a multi-package run) | 559 passed, 3 failed |
| Model providers | `cargo test -p lc-providers --lib --offline --quiet` | 318 passed, 1 ignored |
| Bedrock feature | `cargo test -p lc-providers --features bedrock --lib --offline --quiet` | 354 passed, 1 failed, 1 ignored |
| RAG | `cargo test -p lc-rag --lib --offline --quiet` | 447 passed |
| Local vector stores | `cargo test -p lc-vector-stores --lib --offline --quiet` | 155 passed, 1 ignored |
| Sessions | `cargo test -p lc-sessions --lib --offline --quiet` | 130 passed, 1 failed |
| LangGraph | `cargo test -p lc-langgraph --lib --offline --quiet` | 114 passed |
| LangGraph SQLite checkpoints | `cargo test -p lc-langgraph --features checkpoint-sqlite --lib --offline --quiet` | 127 passed |

## Confirmed functional bug

- `group_chat_store::tests::file_store_round_trip_is_idempotent_and_torn_line_tolerant` fails on Windows with access denied when repairing a partial last line. The file is opened append-only before `set_len`; repair and the subsequent append fail. This affects recovery of a damaged file-backed group chat log.

## Test failures and conditional limitations

- Two Agent resume tests expect the pending approval to be removed after a resumed run fails. The implementation retains and blocks the claim when durable progress is unavailable, to avoid replaying a potentially executed tool. The tests conflict with the current fail-closed behavior; recovery may require operator intervention. The failures alone do not demonstrate replay or lost data.
- The session atomic-batch test expects the first chat turn to have index 0, but session creation metadata is included when computing the next index, producing 1. Both messages share the same index. Confirm the public indexing contract and update the implementation or test accordingly; this failure does not demonstrate a non-atomic write.
- The Bedrock frame test asserts `:message-type = event` but its constructed headers omit `:message-type`. This is a test fixture failure, not evidence of a provider failure.
- Browser DNS-rebinding protection checks the resolved address and later checks the connected peer, but does not pin Chrome's connection to the checked address. A private request may already have been sent before the peer check. This previously documented security risk is based on source inspection and was not dynamically tested here.

No live model, Redis, PostgreSQL, browser, or cloud service was exercised. Ignored tests were not run. Runtime and release workflows were outside this review.
