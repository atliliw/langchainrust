# langchainrust Developer Experience Improvement Plan

2026-12-02 · Initial status: six items pending implementation. P1 addresses issues that can lead to incorrect decisions or results; P2 addresses barriers to adoption and the experience of waiting for responses. The target behaviors below are implementation proposals. A checked item has passed acceptance testing.

## Implementation Order

- [x] **P1 Evaluation scorer validation.** Deliver first to prevent reports from being labeled with the wrong algorithm.
- [x] **P1 Multi-turn Agent conversations.** Establish how messages are passed so streaming can reuse the same approach.
- [x] **P1 Budget controls for unpriced models.** Can be developed in parallel with multi-turn conversations.
- [x] **P2 Offline evaluation.** Reuse the evaluation command after scorer validation is in place.
- [x] **P2 Scaffold parameter validation.** Can be delivered independently.
- [x] **P2 Agent streaming responses.** Integrate with the same execution path after multi-turn messages pass acceptance testing.

## 1. Evaluation Scorer Validation

Currently, `lc eval --scorer distnace` performs exact matching but writes the misspelled name to the report. When comparing experiments, teams cannot tell from the report which scoring method was actually used. [Parameter definition](../crates/lc-cli/src/main.rs) · [Scoring implementation](../crates/lc-cli/src/eval.rs)

**Target behavior:** The command accepts only implemented algorithms, and the report takes its name from the scorer actually used. Omitting the parameter continues to select `exact`.

**Acceptance:** Run `exact` and `distance` on the same pair of similar but unequal strings and check the scores and algorithm names in the reports. With `distnace`, the command exits with a nonzero status before calling the model, lists valid options, and preserves any existing report file.

**Delivery record:** The scorer parameter is validated as an enum, and the report uses the actual scorer's name. `cargo +1.100.0 test -p langchainrust-cli` passed, covering both algorithms, invalid options, and protection of an existing report.

## 2. Multi-turn Agent Conversations

`lc serve --backend agent` passes only the last user message to the executor. Even when clients submit history using the chat protocol, a follow-up may lose the context it refers to. [Server adapter](../crates/lc-cli/src/serve.rs)

**Target behavior:** Pass the conversation history in the current request in order, preserving supported roles, content, and tool-call associations. When the executor cannot represent a message, return a parameter error identifying that message. The client supplies history with each request.

**Acceptance:** Send three messages: “The budget is 300 yuan,” an assistant acknowledgment, and “What was the budget?” Use a test model that records its input to assert that the roles, order, and amount are preserved. Send a separate request and confirm it does not inherit the previous request's budget. Retain the existing single-turn test case.

**Delivery record:** Request-scoped structured messages reach the function-calling executor, including tool-call associations; invalid wire messages identify their index. Recorded-model tests cover ordered history, isolation, and tool messages, and CLI tests pass. The unrelated `resume::tests::test_file_store_stale_claim_is_reclaimed` test failed in the full Agent suite and on rerun.

## 3. Budget Controls for Unpriced Models

Cost tracking currently treats unknown prices as zero. Teams using a paid service through a custom model name with a USD budget enabled may see accumulated costs below their actual spend. [Cost tracking](../crates/lc-core/src/cost.rs)

**Target behavior:** Distinguish a known zero price from an unknown price. When a USD budget is enabled, the recommended behavior is to return an error before the first call to an unpriced model, identifying the model and explaining how to add pricing. When no USD budget is enabled, allow calls to continue and mark unpriced usage in cost results. Release notes should remind teams using custom model aliases to check their pricing configuration.

**Acceptance:** Use a counting test model to cover both regular and streaming calls. With unknown pricing and a budget enabled, the upstream call count is zero; an explicitly configured zero price allows the call; a positive price is applied to usage and counted against the budget; with the budget disabled, unpriced usage is identifiable in results. Check both run-level and session-level totals.

**Delivery record:** USD-budgeted function-calling agents require a shared tracker and configured model price before normal or streaming calls; zero prices remain valid. Cost records and run/session summaries identify unpriced calls. Counting-model, cost aggregation, and budget tests cover the paths, including streamed usage without provider token counts.

## 4. Offline Evaluation

The evaluation command initializes OpenAI configuration before checking each line for `actual`. Teams with existing predictions must therefore provide model credentials just to recalculate scores. [Evaluation flow](../crates/lc-cli/src/eval.rs)

**Target behavior:** Score existing `actual` values directly. Initialize and reuse a model only when a record lacks a prediction. If initialization fails, report the dataset line number and explain both remedies: add `actual` or configure credentials.

**Acceptance:** With the API key removed, evaluate a dataset whose records all contain `actual`; confirm the report is complete and the model call count is zero. For a mixed dataset, check that missing credentials produce the line number of the first record without a prediction; with a test model configured, calls are made only for records missing predictions.

**Delivery record:** Model initialization is deferred until a prediction is missing. CLI tests cover credential-free offline evaluation, line-specific errors, and a mixed dataset against a local counting HTTP model.

## 5. Scaffold Parameter Validation

`lc init` accepts a provider parameter, but the generated code, environment variables, and startup instructions all point to OpenAI. A misspelled template name also produces the default Agent project. [Scaffold generation](../crates/lc-cli/src/init.rs)

**Target behavior:** Initially expose only the implemented OpenAI scaffold and accept the `chat`, `agent`, and `rag` templates. Validate options before creating the directory, and print the actual template and provider after successful generation. When adding providers later, also supply construction code, example environment variables, and run instructions.

**Acceptance:** Generate each of the three valid templates and check the generated entry point and environment variables. For a new path, pass `--template agnet` or the unsupported `--provider ollama`; the command must list valid options, exit with a nonzero status, and leave the target path nonexistent. Omitting both parameters must still generate an OpenAI Agent project.

**Delivery record:** CLI and scaffold validation reject unsupported options before directory creation and identify the selected template and provider. CLI tests cover all three templates, invalid values, and defaults.

## 6. Agent Streaming Responses

The Agent backend waits for the complete answer and then sends the entire text as one chunk. Even with streaming enabled, clients cannot display a long answer until it is finished. [Streaming adapter](../crates/lc-cli/src/serve.rs)

**Target behavior:** Once the model begins generating a displayable final answer, send text to the client incrementally, using the same context as multi-turn requests. Content produced by tool calls and intermediate reasoning must follow the existing rules for external output.

**Acceptance:** Have a test model emit a first chunk, then wait for a test signal before emitting a second. The client must read the first chunk before the signal is released, then receive the second chunk and completion event in order. Also test a failure midstream and confirm the client can identify an abnormal termination; ordinary non-streaming requests must still return the complete answer.

**Delivery record:** The Agent backend forwards public text incrementally using request-scoped history, suppresses tool events and separate thinking fields, and emits an error without a success marker on stream failure. A delayed test model verifies the first chunk arrives before the second is released; adapter and SSE tests cover ordering, errors, and non-streaming responses. Public model text emitted before a tool call is also streamed, as in the existing Agent stream API; JSON tool mode remains buffered.

## Delivery Records

As each item is completed, check it off in the implementation order and record the change commit, acceptance cases run, and results at the end of its section. Update CLI help or the relevant usage guide alongside user-visible changes. All six items can be validated with local test models without relying on live responses from a paid service.
