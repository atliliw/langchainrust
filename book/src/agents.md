# Agents

Agents are autonomous systems that use LLMs to decide which actions to take.

## Agent Types

| Agent | Description | Use Case |
|-------|-------------|----------|
| ReActAgent | Reason + Act loop | General-purpose tasks |
| FunctionCallingAgent | Native tool calling | OpenAI/Anthropic tools |
| PlanExecuteAgent | Plan → Execute → Replan | Complex multi-step tasks |
| CRAG | Self-correcting RAG | Retrieval with quality control |
| AdaptiveRAG | Adaptive retrieval routing | Different retrieval strategies |
| DeepResearch | Multi-round research | Comprehensive reports |
| `Supervisor` (orchestrator) | Runtime routing to named sub-agents | One objective, several specialist agents |
| `ReflexionAgent` (orchestrator) | Act → evaluate → self-reflect → retry | Tasks improved by failure feedback |
| `GroupChat` (orchestrator) | Multi-round roundtable with a shared transcript | Role-play, debate, iterative refinement |
| `TreeOfThoughts` (orchestrator) | Breadth-first thought search with beam pruning | Planning with several competing paths |
| `Swarm` (orchestrator) | Decentralized handoff between peer agents | No central router; peers decide who is next |
| `SelfDiscoverAgent` (orchestrator) | Compose a reasoning structure, then solve | Problems that need a task-specific plan of attack |
| `ReWooAgent` (orchestrator) | Plan a tool DAG once, execute, then solve | Multi-tool tasks where observations are bulky |
| `LatsAgent` (orchestrator) | MCTS action search against an environment | Multi-step tool tasks that need backtracking |

## Basic Usage

```rust
use langchainrust::agents::{ReActAgent, AgentExecutor, BaseAgent};

let agent = ReActAgent::new(llm, prompt_template);
let executor = AgentExecutor::new(Arc::new(agent), tools)
    .with_max_iterations(10);

let result = executor.invoke("What is 2+2?".to_string()).await?;
```

## JSON Tool Mode

`FunctionCallingAgent` normally relies on provider-native `tool_calls`. When the
model has no native tool calling, keep the same agent and switch the protocol:

```rust
use langchainrust::ToolCallingMode;

let agent = FunctionCallingAgent::new(llm, tools.clone(), None)
    .with_tool_mode(ToolCallingMode::Json);
```

JSON mode embeds the tool names, descriptions and JSON Schemas in the system
prompt and requires exactly one object per reply:

```json
{"tool": "calculator", "input": {"expression": "2+3"}}
{"final": "5"}
```

The executor still runs tools and feeds the observation back as
`Observation: ...`. A reply that is not valid JSON gets one repair round with
the original reply and the protocol reminder replayed; a second failure is an
error. `plan_stream` buffers the protocol and only forwards the final answer,
so protocol JSON never reaches the caller's token stream. If the provider
returns native `tool_calls` anyway, they are still preferred.

When a provider declares `tools: false` and the capability policy is
`ToolsFallback::JsonMode`, the agent switches to `ToolCallingMode::Json`
automatically, so dropping the `tools` request field does not leave the model
without tools. An explicit `with_tool_mode(...)` call still wins.

## Supervisor: Dynamic Sub-Agent Routing

Where `SequentialPipeline` runs a fixed stage list and `FanOutFanIn` broadcasts to
everyone, the `Supervisor` asks a router model **once per round** which named worker
should handle the next subtask — or whether the job is done. Each worker is a complete
independent agent behind the `Orchestrator` trait (its own executor, budget, hooks);
the worker's answer is fed back into the router's scratchpad, so the next routing
decision is based on what earlier workers actually produced.

```rust
use langchainrust::{
    Supervisor, TaskAdapter, Orchestrator, RunContext, AgentTask,
};
use std::sync::Arc;

// Any String -> String Orchestrator (an AgentExecutor, another pipeline, ...)
// becomes a worker through TaskAdapter (it receives an AgentTask, returns String).
let researcher: Arc<dyn Orchestrator<Input = AgentTask, Output = String>> =
    Arc::new(TaskAdapter::new(Arc::new(research_executor)));
let writer = Arc::new(TaskAdapter::new(Arc::new(writer_executor)));

let supervisor = Supervisor::new(
    router_llm,                                   // String -> String; prompt it to return
    vec![                                         // {"next":"<worker>","task":"..."} or
        ("researcher".to_string(), researcher),   // {"next":"FINISH","answer":"..."}
        ("writer".to_string(), writer),
    ],
    8,                                            // max delegation rounds
);

let answer = supervisor
    .run_with_context(
        AgentTask::new("Write a one-page brief on reranking in RAG"),
        &RunContext::new_random(),
    )
    .await?;
```

This is exactly **one level** of sub-agent recursion: workers are leaf orchestrators
and cannot themselves delegate. Routing is bounded by `max_rounds` (`.with_max_rounds`
adjusts it later; values below 1 clamp to 1) — if the model never emits
`SUPERVISOR_FINISH`, the run errors instead of looping forever. Decisions parse as JSON
first, with a `<<<NEXT>>>` delimiter fallback (`parse_supervisor_decision`), so weaker
models still work with an envelope prompt (`supervisor_envelope`).

## Reflexion: Learn From Failed Attempts

`ReflexionAgent` runs a three-role loop: an **actor** produces an answer, an
**evaluator** judges it (JSON verdict), and on failure a **reflector** turns the
feedback into a concise lesson. Every later attempt receives the accumulated
reflections, so the actor does not repeat the same mistake.

```rust
use langchainrust::{RunContext, ReflexionAgent, ReflexionConfig};
use std::sync::Arc;

let reflexion = ReflexionAgent::new(
    actor,       // Arc<dyn Orchestrator<Input = AgentTask, Output = String>>
    evaluator,   // {"passed": true} or {"passed": false, "feedback": "..."}
    reflector,   // turns feedback into one actionable lesson
    ReflexionConfig::new(3),
);

let result = reflexion
    .run_detailed("What is the capital of France?", &RunContext::new_random())
    .await?;
println!("success={} rounds={}", result.success, result.rounds());
```

`ReflexionResult` keeps every attempt (`answer`, `passed`, `score`, `feedback`,
`reflection`), so callers can inspect why the loop converged or gave up. The
loop is bounded by `max_attempts` (clamped to at least 1); when the budget is
exhausted it returns the last attempt with `success = false`.
`Orchestrator::run_with_context` returns just the final answer.

## Tree of Thoughts: Search Over Reasoning Paths

`TreeOfThoughts` asks a **generator** for `breadth` candidate next thoughts,
scores each with an **evaluator**, and keeps only the `beam_width` best states
per depth. The remaining tree is bounded by `max_nodes` (default 64), so a wide
search cannot explode.

```rust
use langchainrust::{RunContext, TotConfig, TreeOfThoughts};

let tot = TreeOfThoughts::new(
    generator,  // {"thoughts": ["...", "..."]}
    evaluator,  // {"score": 0.0..=1.0}
    TotConfig::new(3, 3, 2), // breadth, depth, beam_width
);

let result = tot.run_detailed("Plan the trip", &RunContext::new_random()).await?;
println!("best path: {:?}", result.best_path);
```

`TotResult` keeps the best leaf (`answer`), its root-to-leaf `best_path`, every
explored `states`, and the number of `nodes` evaluated. Unparseable generator or
evaluator replies are errors rather than silently dropped branches.

## Swarm: Decentralized Handoff

`Supervisor` centralizes routing. `Swarm` has no router: the active agent either
answers or hands control to one of the agents it is allowed to reach. Context
variables (`{"currency":"EUR"}`) travel with the handoff, so the next agent does
not need the whole conversation replayed.

```rust
use langchainrust::{RunContext, Swarm, SwarmAgent, SwarmConfig};
use std::sync::Arc;

let swarm = Swarm::new(
    vec![
        SwarmAgent::new("Triage", triage).handoff_to("Billing"),
        SwarmAgent::new("Billing", billing),
    ],
    SwarmConfig::new("Triage").with_max_handoffs(4),
)?;

let result = swarm.run_detailed("I was charged twice", &RunContext::new_random()).await?;
println!("{} answered: {}", result.agent, result.answer);
```

Replies are JSON (`{"handoff":"Billing","context":{...}}`) with a
`<<<HANDOFF>>>Billing<<<END_HANDOFF>>>` fallback. Construction validates unique
names, the entry agent, and every handoff target. A target outside the current
agent's allowlist is `SwarmError::HandoffNotAllowed`; `max_handoffs` bounds a
ping-pong; a failing agent keeps its `name` and `round` in the error.

## Self-Discover: Compose Then Solve

`SelfDiscoverAgent` first asks a **composer** to adapt atomic reasoning modules
(decomposition, critical thinking, verification, ...) into task-specific
structures, then runs a **solver** on the first structure.

```rust
use langchainrust::{RunContext, SelfDiscoverAgent, SelfDiscoverConfig};

let discover = SelfDiscoverAgent::new(composer, solver, SelfDiscoverConfig::new(3));
let result = discover.run_detailed("Break down the trip cost", &RunContext::new_random()).await?;
println!("structure={} answer={}", result.used_structure.name, result.answer);
```

The composer replies `{"structures":[{"name":"...","steps":["..."]}]}`
(delimiter fallback: `<<<STRUCTURE>>>{json}<<<END_STRUCTURE>>>`). The result keeps
every proposed structure (capped by `max_structures`) plus the one that ran.
Output that contains no usable structure is an explicit error.

## ReWOO: One-Shot Tool DAG

ReAct injects one observation per turn. `ReWooAgent` splits the work: a
**planner** emits the whole tool DAG once, an executor runs it (independent
steps in parallel, `#E1` references substituted), and a **solver** sees every
observation a single time.

```rust
use langchainrust::{ReWooAgent, ReWooConfig, ReWooToolExecutor, RunContext};

let rewoo = ReWooAgent::new(planner, solver, tools, ReWooConfig::default().with_max_retries(1));
let result = rewoo.run_detailed("Twice the population of Paris?", &RunContext::new_random()).await?;
```

Tool access goes through the `ReWooToolExecutor` trait, so any tool registry can
back it. Plans are validated before execution: empty plans, duplicate ids,
unknown dependencies, and cycles are rejected; a failed step reports its id,
tool, and attempt count, and can be retried `max_retries` times.

## LATS: MCTS Over Actions

`LatsAgent` applies Monte Carlo tree search to actions instead of thoughts. Each
iteration selects a node by UCT, expands it with candidate actions, simulates a
greedy rollout, and backpropagates the value. Dead ends are recorded, not
returned: the best terminal-success path wins, and when nothing succeeded the
highest-average node is returned so the dead ends stay inspectable.

```rust
use langchainrust::{LatsAgent, LatsConfig, LatsEnvironment, RunContext};

let lats = LatsAgent::new(
    expander,       // {"actions": ["...", "..."]}
    evaluator,      // {"score": 0.0..=1.0} for non-terminal rollouts
    environment,    // Arc<dyn LatsEnvironment>
    LatsConfig::new(8, 4, 2), // iterations, depth, children
);
let result = lats.run_detailed("Reach count 3", &RunContext::new_random()).await?;
println!("success={} path={:?}", result.success, result.best_path);
```

The environment contract is crucial: `step(path, action)` derives its state from
the **action path**, not from mutable shared state. Search replays prefixes and
explores siblings, so an environment that keeps side effects between calls would
leak state across branches; implementations that must touch real systems should
snapshot/restore or make actions idempotent.

## Choosing a Multi-Agent Pattern

| Scenario | Use |
|---|---|
| Fixed pipeline | `SequentialPipeline` |
| Dynamically pick a specialist | `Supervisor` |
| Parallel perspectives / voting | `FanOutFanIn` |
| Explicit handover to an expert | `HandoffManager` |
| Sub-task needs an isolated context | `SubagentTool` |
| Cross-process / cross-service | A2A |
| Complex state graph | `LangGraph` |
| Multi-round roundtable / role-play | `GroupChat` |
| Explore several reasoning paths, then take the best | `TreeOfThoughts` |
| Peers hand control to each other without a router | `Swarm` |
| The right reasoning shape is task-specific | `SelfDiscoverAgent` |
| Many tools, and observations should not be re-injected every turn | `ReWooAgent` |
| Actions change the world, and dead ends must be undone | `LatsAgent` |

## GroupChat: Multi-Round Roundtable

`Supervisor` keeps prior results in a private scratchpad and asks a router who acts
next. `GroupChat` is the conversational counterpart: every participant sees the
**whole transcript**, and one participant speaks per round. That is what makes it
fit debates, role-play, and iterative refinement where later speakers must react to
earlier ones rather than just receive a subtask.

```rust
use langchainrust::{
    AgentTask, GroupChat, GroupChatConfig, GroupParticipant, Orchestrator,
    RunContext, SpeakerSelector, Termination,
};
use std::sync::Arc;

// Any leaf agent behind the Orchestrator trait (TaskAdapter wraps an AgentExecutor).
let planner: Arc<dyn Orchestrator<Input = AgentTask, Output = String>> =
    Arc::new(TaskAdapter::new(Arc::new(planner_executor)));

let chat = GroupChat::new(
    vec![
        GroupParticipant::new("Planner", planner).with_role("break the objective into steps"),
        GroupParticipant::new("Researcher", researcher).with_role("supply facts"),
        GroupParticipant::new("Critic", critic).with_role("find weaknesses"),
        GroupParticipant::new("Writer", writer).with_role("write the final answer"),
    ],
    GroupChatConfig {
        max_rounds: 6,
        selector: SpeakerSelector::RoundRobin,
        termination: Termination::MaxRounds,
    },
)?;

let result = chat
    .run_detailed(AgentTask::new("Should we add a reranker?"), &RunContext::new_random())
    .await?;

for message in &result.transcript {
    println!("[round {}] {}: {}", message.round, message.speaker, message.content);
}
println!("{}", result.answer);
```

**Speaker selection**

- `SpeakerSelector::RoundRobin` — registration order, wrapping around.
- `SpeakerSelector::Keyword(vec![("security".into(), "Critic".into())])` — the first
  rule matching the last message (or the objective before round 1) wins; no match
  falls back to round-robin for that turn.
- `SpeakerSelector::Llm(router)` — the router sees the objective, participant names
  and roles, the round, and the transcript. It answers with
  `{"next":"Researcher"}` or `{"next":"FINISH","answer":"..."}`. A `<<<NEXT>>>...`
  delimiter form is accepted as a fallback (`parse_group_chat_decision`); an
  unparseable reply is an error (`SelectorFailed`), never a silent round-robin.

**Termination** — first condition to fire wins:

- `max_rounds` always bounds the discussion (values below 1 clamp to 1);
- a router `FINISH` always ends it;
- `Termination::Consensus { threshold }` additionally stops when
  `consensus_score` reaches the threshold. The first version is deliberately
  embedding-free: a standalone `PASS` marker in the latest message scores `1.0`,
  otherwise identical last two messages score `1.0`, and everything else `0.0`.

**Durable transcript (C3)**

A roundtable can outlive the process that started it. Attach a transcript store
and a run id; every message is appended as soon as it is produced, and a restarted
`GroupChat` over the same store resumes at `max(round) + 1` instead of starting
over:

```rust
use langchainrust::{FileGroupChatTranscriptStore, GroupChat};
use std::sync::Arc;

let store = Arc::new(FileGroupChatTranscriptStore::new("./transcripts")?);
let chat = GroupChat::new(participants, config)?
    .with_transcript_store(store, "brief-2026-11-27");
```

A later process rebuilds its participants and configuration, reopens the same
store, and passes the same run id; it continues from the next round:

```rust
let resumed = GroupChat::new(participants, config)?
    .with_transcript_store(store, "brief-2026-11-27");
```

- `FileGroupChatTranscriptStore` writes one JSONL file per run (the run id is
  hex-encoded, so `/`, `..` or non-ASCII ids are filesystem-safe), syncs after
  each append, treats a re-appended `(round, speaker)` as a no-op, and tolerates a
  torn trailing line left by a crashed writer.
- `MemoryGroupChatTranscriptStore` is the process-local variant for tests.
- `max_rounds` is a **global** cap: a resumed run whose transcript already used
  every round returns that transcript without calling another worker. `rounds` on
  the result counts the whole transcript, prior runs included.
- Without a store, the transcript stays in memory exactly as before.

Any `GroupChatTranscriptStore` implementation (`load` / `append` / `clear`) can be
plugged in for a database or object store.

**Failure degradation**

By default a failing worker no longer aborts the discussion. GroupChat appends a
`[worker failed: <speaker>: <error>]` message to the transcript and moves on, so
the selector — the keyword selector in particular — can route around an unhealthy
participant:

```rust
SpeakerSelector::Keyword(vec![
    ("[worker failed:".into(), "Critic".into()),
    ("security".into(), "Critic".into()),
])
```

- `GroupChat::with_fail_fast(true)` restores the old behavior of returning
  `GroupChatError::WorkerFailed { speaker, round, source }` on the first failure.
- If every participant has failed at least once and no message was ever produced,
  the run still returns `WorkerFailed` rather than a transcript of placeholders.
- Unknown speaker names remain structured `UnknownSpeaker` errors.

Like `Supervisor`, each worker runs its own full lifecycle (budget, cost,
approval); `GroupChat` only composes them. For a runnable offline demo, see
`crates/lc/examples/agent/group_chat.rs` (`agent_group_chat`).

## Subagent: Context Isolation

The orchestrators above share one message history: a worker sees everything the
parent saw. For long tasks that is the bottleneck — every tool observation and
failed attempt stays in the parent context. `SubagentTool` takes the other
approach: each call builds a fresh child `AgentExecutor` with an empty history,
passes only the `task` text, and returns only `{status, summary}`.

```rust
use std::sync::Arc;
use langchainrust::{AgentExecutor, SubagentConfig, SubagentTool};

// The factory owns the child's tools, budget and approval handler.
let factory = Arc::new(|depth: usize| {
    Ok(Arc::new(AgentExecutor::new(Arc::new(child_agent), child_tools)))
});

let tool = SubagentTool::new(
    SubagentConfig::new("researcher", "Delegate a self-contained research sub-task")
        .with_max_depth(2),
    factory,
);

let parent = AgentExecutor::new(parent_agent, vec![Arc::new(tool)]);
let answer = parent
    .invoke("Summarize the latest RAG reranking work".to_string())
    .await?;
```

Invariants:

| Invariant | Meaning |
|---|---|
| Context isolation | The child starts empty and receives only `task` |
| Summary only | The return value is `{status, summary}`; no `intermediate_steps` |
| Depth cap | `depth >= max_depth` returns `ToolError::ExecutionFailed` |
| No privilege escalation | Tool subset / budget / approval are fixed by the factory |

The factory receives `depth + 1`, so a recursive subagent can wire
`SubagentTool::with_depth(depth)` itself; without that wiring `max_depth` cannot fire.

When `SubagentConfig::with_max_tool_calls` or `with_max_tokens` is set, the child
executor must declare a `BudgetConfig` cap that is no looser than the subagent
limit. The parent checks this before delegating and refuses a missing or looser
budget, so the limit is enforced before the first tool starts rather than after
the child has already spent past it.

`require_isolated_workspace()` needs `with_parent_workspace(...)`: the tool
canonicalizes both directories, rejects equal and nested/containing paths, and
reserves the child path in a process-wide table so two in-flight calls cannot
share it, even through different tool instances. A cancellation token is raced
against the child call: cancelling during execution cancels the child's token,
records `ChildStatus::Unknown` in the parent journal, and returns without
waiting for the child to finish.

`RoleConfig` resolves a role through a host `RoleModelFactory`, builds that
provider model, and merges the role's token/cost/deadline limits into the
executor budget (`RoleConfig::executor_for`) using the stricter value.
`max_tokens` is a run-level cumulative budget based on reported usage;
`request_max_tokens` asks the factory to set the provider's per-request output
cap; `deadline_ms` also bounds a single model call with a timeout. An unknown
role or factory failure is an error, not a silent fallback.

## Parallel Tool Calls

When a model emits several tool calls in one turn, the executor runs them **concurrently**
— bounded by a semaphore (default cap 8) rather than spawned unbounded:

```rust
let executor = AgentExecutor::new(agent, tools)
    .with_max_concurrency(4);   // at most 4 in-flight tool calls per turn
```

Observations are zipped back to their actions in the model's call order (not completion
order), so multi-tool turns are deterministic; the same guarantee holds under streaming.

## Hooks

Add lifecycle hooks for approval, content filtering, and logging:

```rust
use langchainrust::agents::hooks::{ApprovalHook, ContentFilterHook, LoggingHook};

let executor = AgentExecutor::new(agent, tools)
    .hook(ApprovalHook::new())                              // Require approval
    .hook(ContentFilterHook::new(vec!["secret".into()]))    // Filter words
    .hook(LoggingHook::new());                               // Log events
```

## Streaming

```rust
let stream = executor.stream(input);
while let Some(event) = stream.next().await {
    match event? {
        AgentStreamEvent::ToolStart { name, input } => { /* ... */ }
        AgentStreamEvent::ToolEnd { name, output } => { /* ... */ }
        AgentStreamEvent::FinalAnswer { content } => { /* ... */ }
        AgentStreamEvent::PipelineStep { step, detail } => { /* ... */ }
        AgentStreamEvent::Error { message } => { /* ... */ }
    }
}
```

## Cancellation

```rust
use langchainrust::core::runnables::CancellationToken;

let token = CancellationToken::new();
tokio::spawn(async move {
    tokio::time::sleep(Duration::from_secs(30)).await;
    token.cancel();
});

let result = executor.invoke_with_config(input, Some(
    RunnableConfig::new().with_cancellation_token(token)
)).await;
```

## Plan-and-Execute

Plan first, then execute the steps, optionally replanning on failure. Use it
when the task decomposes cleanly and you want an inspectable plan before
side effects happen.

```rust
use std::sync::Arc;
use langchainrust::agents::plan_execute::PlanExecuteAgent;

let agent = PlanExecuteAgent::new(llm, tools)
    .with_max_replans(2);          // replan at most twice

let answer = agent.run("Build and verify a release checklist").await?;
```

- The planner emits a `Plan` of `PlanStep`s; each step has a `StepStatus`.
- `with_agent_factory` lets you control how each step is executed.
- `run_with_config` carries tracing/cancellation.

## Deep Research

A multi-round research loop: plan sub-topics, search each one, collect sources,
synthesize a report with citations.

```rust
use langchainrust::agents::{Citation, DeepResearchAgent};

let researcher = DeepResearchAgent::new(llm)
    .with_searcher(Box::new(search_tool))   // any BaseTool that returns text
    .with_max_rounds(3)
    .with_max_subtopics(6)
    .with_max_source_tokens(20_000);

let report = researcher.research("State of Rust LLM frameworks").await?;
println!("{}", report.markdown);
for citation in &report.citations {
    println!(
        "- [{}] {} ({})",
        citation.index,
        citation.source,
        citation.url.as_deref().unwrap_or("-"),
    );
}
```

`research_with_config` and `stream_research` expose tracing and incremental
output. A report without a searcher degrades to model-only synthesis; wire a
search tool when factual grounding matters.

## Handoffs

Decentralized control transfer between named agents. Each agent can hand a
request to another, carrying context, with a bounded depth.

```rust
use std::sync::Arc;
use langchainrust::agents::handoffs::{HandoffManager, Handoff};

let manager = HandoffManager::new().with_max_handoff_depth(3);
manager.register_agent("triage", Arc::new(triage_executor))?;
manager.register_agent("billing", Arc::new(billing_executor))?;
manager.set_primary("triage")?;

let answer = manager.run("I was charged twice".into()).await?;

// Or expose handoffs as tools so an agent can call them:
let tools = Arc::new(manager).handoff_tools();
```

`Handoff` carries the target agent and `HandoffContext`; `history()` returns
every `HandoffRecord` for auditing. Use Handoffs for peer routing; use
[Supervisor](#supervisor-dynamic-sub-agent-routing) when one coordinator should
own the decision.

## Adaptive RAG

Route each query to one of three strategies: answer directly, single retrieval,
or multi-query retrieval.

```rust
use langchainrust::agents::{AdaptiveRAG, RagDecision};

let rag = AdaptiveRAG::new(llm, retriever)
    .with_retrieve_k(4)
    .with_multi_query_count(3);

let result = rag.invoke("What is the capital of France?").await?;
match result.decision {
    RagDecision::NoRetrieval => { /* answered from model knowledge */ }
    RagDecision::SingleSearch => { /* one retrieval pass */ }
    RagDecision::MultiQuery => { /* merged multi-angle retrieval */ }
}
```

This saves retrieval cost for general-knowledge questions and improves recall
for complex ones. The decision is model-driven but constrained to the three
branches.

## Corrective RAG (CRAG)

Retrieve, grade the documents, and correct when the evidence is weak: rewrite
the query and optionally fall back to web search before generating.

```rust
use langchainrust::agents::CorrectiveRAGAgent;

let crag = CorrectiveRAGAgent::new(llm, retriever)
    .with_grade_threshold(0.6)
    .with_retrieve_k(4)
    .with_hallucination_check(true)
    .with_web_fallback(Box::new(search_tool));

let result = crag.invoke("What changed in the latest release?").await?;
println!("{}", result.answer);
println!("grounded: {}", result.grounded);
```

`CRAGResult` exposes the answer, whether it was grounded, the grading outcome,
and the query rewrites. Use it when stale or thin retrieval is a known failure
mode.

## Choosing between the retrieval agents

| Need | Agent |
|---|---|
| Decide whether to retrieve at all | `AdaptiveRAG` |
| Repair weak retrieval | `CorrectiveRAGAgent` |
| Multi-hop research with citations | `DeepResearchAgent` |
| Many parallel angles | `MultiQueryRetriever` (RAG layer) |
| Iterative query refinement | `IterativeRetriever` (RAG layer) |

## Reliable tool execution

Tools that declare `ToolReliability::Idempotent` or `Recoverable` can use an
operation store to record their state and reconcile an interrupted call. Attach
an operation store with `AgentExecutor::with_operation_store` and configure a
run checkpointer and thread ID for `invoke` or `stream`. For process-restart
recovery, use persistent stores: the memory implementations do not survive
process termination. Reliable calls also require a stable tool-call ID.

Stores:

- `MemoryToolOperationStore` is process-local and intended for tests.
- `FileToolOperationStore` is durable on one machine; its `fs4` lock is not a
  multi-host protocol. It fsyncs the temp file before rename and (on Unix) the
  directory afterwards, so a successful save survives power loss.
- `SqliteToolOperationStore` (`lc-agents/sqlite-store`, facade
  `sqlite-operation-store`) uses WAL + immediate transactions and supports
  multiple local processes sharing one database. It is not a multi-instance
  backend across hosts.
- A shared backend is implementation work for the application: implement
  `ToolOperationStore` against the store you already run when processes span
  hosts.

An idempotent tool must honor the operation ID and its external service's
deduplication contract; a recoverable tool implements `recover_operation`.
If the outcome cannot be established, execution stops for the caller to
resolve. The framework cannot guarantee exactly-once effects for an external
service that supplies neither deduplication nor a reliable status query.

If the provider **expires** its idempotency key (common for payment and
messaging APIs), declare the retention window:

```rust
fn idempotency_window(&self) -> Option<std::time::Duration> {
    Some(std::time::Duration::from_secs(24 * 60 * 60))
}
```

The deadline (`first attempt + window − margin`, margin is 10% of the window,
capped at 5 minutes) is computed and stored on the operation when the first
attempt starts. Recovery compares `now` against that stored deadline, so a later
config or tool change cannot stretch or shrink a key that was already sent. An
idempotent retry is refused when the deadline has passed, when a record has no
stored deadline although the tool declares a window (pre-deadline records), or
when the clock moved backwards. A refused retry leaves the operation `Unknown`;
it is never sent with an expired key.

The streaming path persists the same run checkpoints as `invoke`; a restarted
stream on the same thread reconciles operation records by `run_id` instead of
re-planning. Recovered steps are folded into the model context but are not
re-emitted as `Text` or `ToolStart` events. Without a checkpointer and thread
ID, reliable tools still fail closed on both paths. Custom operation stores
must implement `operations_for_run` including completed records; the default
returns an error so recovery cannot silently miss them. Tool inputs and
outputs may be persisted, so configure storage access and redaction
appropriately. Output hooks run again when a raw stored result is recovered;
hooks should be deterministic and safe to repeat.

## Durable runs (0.35.0)

Reliable tools protect one side effect. A durable run records the whole run:
planning decisions, tool calls, applied steps, approvals and child runs, all
under one stable `run_id`. The journal is an append-only event log; state can
be rebuilt from it, so a run can be resumed, replayed, forked and compared.

```rust
use std::sync::Arc;
use langchainrust::{AgentExecutor, DurablePolicy, FileRunJournal};

let journal = Arc::new(FileRunJournal::new("./runs")?);
let executor = AgentExecutor::new(agent, tools)
    .with_durable_journal(journal.clone())
    .with_durable_run_id("order-42")
    .with_durable_policy(DurablePolicy::default());
```

A checkpoint carries the run's stable id. Any id accepted by
`is_valid_run_id` (`[A-Za-z0-9_-]+`, including runtime ids such as `order-42`)
can be resumed; the id is matched against reliable-operation records.

`RunHandle` reads the journal:

```rust
use langchainrust::RunHandle;

let run = RunHandle::new(journal.clone(), "order-42");
let events = run.events().await?;          // what happened
let replayed = run.replay().await?;        // rebuild without calling a model or tool
let forked = run.fork(8).await?;           // branch from step 8
let diff = run.diff(&other).await?;        // first divergence
```

### Lease fencing

When a runtime owns the run, every claim is recorded as `RunClaimed { worker,
fence, expires_at_ms }`, using the expiry the scheduler granted. Writes that
must belong to the live lease (`RunStarted`, plans, tool events, pause and the
terminal event) use `append_fenced`; a stale worker — one whose lease expired,
whose claim was renewed away, or whose fence was superseded — gets `None` and
must stop instead of overwriting the new worker's result. The heartbeat renews
the claim expiry; `RunClaimed` renewals are annotations and do not change a
paused run back to running. A claim-only journal (crash before `RunStarted`) is
recoverable from the persisted queue input, and the start event is written on
the next attempt. A pause is only reflected in the queue after the journal has
a `RunPaused` event. Integrity markers are written atomically with their target
event (`append_fenced_pair`), so a rejected fence leaves neither. Standalone
library executors have no queue and use fence 0, keeping the
conditional-terminal guarantee.

Custom `RunJournal` backends must implement `append_claim` and `append_fenced`
atomically; the defaults fail closed. `RunService::try_new` also checks that the
runner and service use the same journal `store_id`.

### Policies

The framework fixes two guarantees: write the intent before the side effect,
and never guess an unknown outcome. Everything else is configurable through
`DurablePolicy`:

- `RecordPolicy`: record plans, tool events, steps, approvals and child runs
  independently; lifecycle events are always recorded.
- `UnknownPolicy`: `Pause` (default), `Fail`, or `Callback` with an
  `UnknownHandler`.
- `Redactor`: sanitize inputs, observations, errors, outputs, tasks and custom
  payloads.
- `RetentionPolicy`: truncate payloads and prune old events after the terminal
  event (run identity, the true terminal state and the last
  `RecoveryDataIncomplete` marker are preserved).
- `RunEventKind::Custom` / `RunHandle::append_custom`: user-defined events.

### Multi-agent runs

A delegated worker becomes a child run. `SubagentTool::with_durable_parent`
and `RunContext::with_durable_parent` record `ChildSpawned` / `ChildFinished`;
the child id keeps its own journal and parent link. Recovery walks the tree:
completed children are reused, running children are resumed, and children that
never started are launched.

Use `FileRunJournal` for single-machine durability and `SqliteRunJournal` for
single-machine multi-process durability. The journal and scheduler are ports:
implement `RunJournal` / `RunScheduler` against the shared store you already
operate if runs must span hosts. No database or queue client is part of the
default build.

## Decision Ledger

Orchestrators make decisions that used to live only in local variables: which
worker to route to, whom to hand control to, who speaks next. Attach a
`RunLedger` to the run context and those decisions are recorded in one uniform
format.

```rust
use std::sync::Arc;
use langchainrust::{DecisionKind, MemoryLedger, RunLedger};
use langchainrust::agents::RunContext;

let ledger = Arc::new(MemoryLedger::new());
let ctx = RunContext::new("trace-1").with_ledger(ledger.clone());

supervisor.run_with_context(task, &ctx).await?;

let events = ledger.load("trace-1").await?;
for event in events {
    println!(
        "{} {:?} {:?} -> {:?}",
        event.seq, event.kind, event.from, event.to
    );
}
```

The ledger is wired into these orchestration patterns:

| Orchestrator | Events |
|---|---|
| `Supervisor` | `Route`, `Stage`, `Finish`, `Error` |
| `Swarm` | `Handoff`, `Finish`, `Error` |
| `GroupChat` | `Select`, `Speak`, `Finish`, `Error` |
| `HandoffManager` | `Handoff`, `Finish`, `Error` |
| `SubagentTool` | `Handoff` (spawn), `Stage` (return), `Error` |
| `FanOutFanIn` / `SequentialPipeline` | `FanOut`, `Stage`, `Finish`, `Error` |
| `PlanExecute` / `ReWOO` / `SelfDiscover` | `Plan`, `Stage`, `Finish`, `Error` |
| `Reflexion` | `Attempt`, `Finish`, `Error` |
| `DeepResearch` | `Plan`, `Stage`, `Finish` |
| `AdaptiveRAG` / `CorrectiveRAGAgent` | final `Plan`, `Finish`, `Error` summary |
| `TreeOfThoughts` / `LATS` | one summary `Plan` + `Finish` |
| LangGraph | `Stage` per completed node, `Interrupt` for suspended nodes, `Error` for failures |

### Properties

- **Opt-in.** Without `with_ledger`, `record_with` returns immediately: no event
  is constructed, no prompt is hashed, behavior is unchanged.
- **Automatic.** Once attached, orchestrators record at their decision points;
  you do not add per-step logging.
- **Hashed by default.** Events carry `input_hash` / `output_hash`
  (`content_hash`, FNV-1a 64), not prompt text.
- **Best-effort.** A ledger write failure logs a warning and does not abort the
  run.
- **Tree-shaped.** Nested calls receive `parent_step_id`, so a Supervisor →
  worker → subagent run can be reconstructed as a tree.
- **Idempotent.** `(run_id, seq)` is the key; duplicate appends are no-ops.
- **Sequence ownership.** Contexts and graph executors in one process share a
  per-run allocator. Use a distinct run id for independent concurrent runs;
  sequence allocation is not coordinated across processes.

### Persistent ledger

Enable the facade's `observability` feature and use `JsonLinesLedger`:

```rust
# #[cfg(feature = "observability")]
# async fn demo() -> Result<(), Box<dyn std::error::Error>> {
use std::sync::Arc;
use langchainrust::JsonLinesLedger;

let ledger = Arc::new(JsonLinesLedger::new("./runs").await?);
# Ok(()) }
```

One file per run (`<run_id>.jsonl`), one event per line. Loading skips a
half-written trailing line instead of failing the run. Appends use a per-run
advisory file lock across instances and processes. The sequence allocator is
process-local: concurrent processes must not independently allocate decisions
for the same run id, even though the file writes themselves are synchronized.

Database backends use the same `RunLedger` contract:

```rust
# #[cfg(feature = "ledger-sqlite")]
# fn sqlite() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::SqliteLedger;
let ledger = std::sync::Arc::new(SqliteLedger::open("./runs.db")?);
# Ok(()) }
```

```rust
# #[cfg(feature = "ledger-postgres")]
# async fn postgres() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::PostgresLedger;
let ledger = std::sync::Arc::new(PostgresLedger::connect("postgres://…").await?);
# Ok(()) }
```

### Payload policy

Built-in patterns record hashes and do not attach full payloads. Custom events
can attach payloads directly; `record_payloads` preserves those payloads when
enabled (the default strips them):

```rust
use langchainrust::agents::DecisionPolicy;

let ctx = RunContext::new("trace-1")
    .with_ledger(ledger)
    .with_decision_policy(DecisionPolicy {
        record_payloads: true,
        ..DecisionPolicy::default()
    });
```

`record_payloads` off (the default) strips `input_payload` / `output_payload`
from every custom event. Built-in orchestrators treat ledger write failures as
best-effort and log a warning. Call `RunContext::record_checked` directly when
the calling code must propagate a ledger write error.

### Scope

Built-in orchestration patterns are wired at their decision points. Search-style
patterns (`TreeOfThoughts`, `LATS`) record one summary event — nodes explored,
best path, iterations — rather than every internal state, because a single run
can explore hundreds of nodes. `AdaptiveRAG` / `CorrectiveRAGAgent` record only
their final decision summary; internal retrieval and grading stages are not
recorded.

Print a run's chain:

```bash
lc ledger show run-123 --dir ./runs
```

