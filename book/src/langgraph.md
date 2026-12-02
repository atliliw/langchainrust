# LangGraph

LangGraph provides graph-based orchestration for stateful, long-running LLM workflows with conditional routing, subgraphs, parallel execution, dynamic in-node interrupt/resume human-in-the-loop, and checkpoint state history with fork-based time travel.

## Core Concepts

| Concept | Type | Description |
|---------|------|-------------|
| `StateGraph<S>` | Builder | Define nodes, edges, and reducers on state `S` |
| `GraphBuilder<S>` | Builder | Fluent (consuming) variant of `StateGraph` |
| `CompiledGraph<S>` | Runtime | Compiled, executable graph |
| `GraphNode<S>` | Trait | Node execution: `async fn execute(&self, state, config) -> NodeResult<S>` |
| `ConditionalEdge<S>` | Trait | Dynamic routing: `async fn route(&self, state) -> String` |
| `Reducer<S>` | Trait | State merge strategy: `fn reduce(&self, current, update) -> S` |
| `Checkpointer<S>` | Trait | State persistence: `save`, `load`, `list`, `delete`, `snapshots` |
| `SubgraphNode<S, SubS>` | Node | Embed a `CompiledGraph<SubS>` inside a parent graph |
| `InterruptibleNode<S>` | Node | Resume-aware node: the closure receives `resume: Option<&Value>` (`None` on first pass, `Some(decision)` after a human answers) |
| `CheckpointInfo<S>` | Record | One history entry: `id`, `timestamp`, `seq`, `recursion_count`, `state` |
| `StreamEvent<S>` | Enum | `Start`, `EnterNode`, `NodeComplete`, `StateUpdate`, `NodeInterrupt`, `Resumed`, `End` |

## Basic Graph

```rust
use langchainrust::{
    StateGraph, GraphBuilder, StateSchema, StateUpdate,
    AgentState, START, END,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
struct MyState { messages: Vec<String>, count: usize }
impl StateSchema for MyState {}

let mut graph = StateGraph::<MyState>::new();
graph.add_node_fn("process", |state: MyState| {
    Ok(StateUpdate::full(MyState {
        messages: state.messages.clone(),
        count: state.count + 1,
    }))
});
graph.add_edge(START, "process");
graph.add_edge("process", END);

let compiled = graph.compile()?;
let result = compiled.invoke(MyState { messages: vec![], count: 0 }).await?;
```

## Conditional Routing & Human-in-the-Loop

```rust
use langchainrust::{GraphBuilder, FunctionRouter, AgentState, StateUpdate, START, END};
use std::collections::HashMap;

let compiled = GraphBuilder::<AgentState>::new()
    .add_node_fn("entry", |s| Ok(StateUpdate::full(s.clone())))
    .add_node_fn("short", |s| { /* ... */ })
    .add_node_fn("long", |s| { /* ... */ })
    .add_node_fn("review", |s| { /* ... */ })
    .add_edge(START, "entry")
    .add_conditional_edges("entry", "router",
        HashMap::from([("short".into(), "short".into()), ("long".into(), "long".into())]),
        None)
    .add_edge("short", "review")
    .add_edge("long", "review")
    .add_edge("review", END)
    .set_conditional_router("router", FunctionRouter::new(|s: &AgentState| {
        if s.input.len() < 10 { "short" } else { "long" }.to_string()
    }))
    .compile()?
    .with_interrupt_before(vec!["review".to_string()]);  // HITL

// First invoke returns ExecutionInterrupted
// Resume with: compiled.create_resume_execution("review") ... compiled.resume(execution).await?
```

The static list fixes stopping points *before launch*. When the decision depends on
runtime data ("this action would spend money — ask a human"), use a dynamic in-node
interrupt instead.

## Dynamic interrupt() + resume (human-in-the-loop)

`InterruptibleNode` wraps a closure that is called **twice** per interrupt. On the
first pass `resume` is `None`; the node does its pre-side-effect work and suspends
itself by returning `GraphError::InterruptRequest { payload }`. After a human
answers, `resume_with_value` re-enters the same node with the answer and the closure
runs again with `resume = Some(decision)` — branch on it so the side effect that was
approved happens once, on the resumed pass only.

```rust
use langchainrust::{
    GraphBuilder, InterruptibleNode, AgentState, StateUpdate,
    GraphError, GraphNode, START, END, ThreadSafeMemoryCheckpointer,
};
use serde_json::json;

let approve = InterruptibleNode::new("charge", |state, resume| {
    let output = state.output.clone().unwrap_or_default();
    Box::pin(async move {
        match resume {
            // First pass: suspend, hand the approval context to the outside world.
            None => Err(GraphError::InterruptRequest {
                payload: json!({ "kind": "tool_approval", "command": output }),
            }),
            // Resumed with the human's decision: perform the side effect once.
            Some(decision) => {
                let mut next = state.clone();
                next.set_output(format!("decision={decision}, charged"));
                Ok(StateUpdate::full(next))
            }
        }
    })
});

let compiled = GraphBuilder::<AgentState>::new()
    .add_node(approve)                       // InterruptibleNode implements GraphNode
    .add_edge(START, "charge")
    .add_edge("charge", END)
    .compile()?
    // A checkpointer is mandatory: the interrupt payload is persisted into the
    // checkpoint, so even a process restart can resume instead of replaying.
    .with_checkpointer(ThreadSafeMemoryCheckpointer::new());

// First run suspends. The error carries the node name + payload.
let err = compiled.invoke(AgentState::new("charge $99")).await.unwrap_err();
// GraphError::DynamicInterrupt { node, payload } surfaces the suspended node.

// A human answers; the SAME node is re-entered with the value. Nothing before the
// interrupt is replayed, and the recursion budget carries over.
let invocation = compiled
    .resume_with_value("charge", json!({ "approved": true }))
    .await?;
println!("{}", invocation.final_state.output.as_deref().unwrap_or(""));
```

Key semantics:

- **One persistence system.** The interrupt payload lives in the graph checkpoint
  (memory / file / SQLite / Postgres / Redis). A brand-new process over the same
  checkpoint directory can call `resume_with_value`.
- **Side effects run once.** Keep any first-pass work that must not repeat inside
  the `None` branch; the `Some(decision)` branch is the only place effects fire.
- **Cascading approvals.** Resuming one node can immediately suspend at the next
  interrupt — each resume returns the next `DynamicInterrupt` until the graph
  reaches `END`.
- **Streaming.** A suspended node emits `StreamEvent::NodeInterrupt(name, payload)`
  and the resumed pass emits `StreamEvent::Resumed(name, decision)`; pre-interrupt
  events are not replayed.

When agents run on the graph, `lc_agents::graph_approval::ApprovalGate` builds
exactly this pattern: an agent tool approval is an interrupt payload, and
`ApprovalDecision` (`Allow` / `Deny { reason }` / `Modify { arguments, note }`) is
the resume value — Deny skips the tool with no side effect.

## Checkpointer & Subgraphs

```rust
use langchainrust::{ThreadSafeMemoryCheckpointer, SubgraphBuilder, START, END};

// Checkpointer for state persistence
let checkpointer = ThreadSafeMemoryCheckpointer::<AgentState>::new();
let compiled = graph.compile()?.with_checkpointer(checkpointer);

// Subgraph composition
let subgraph = GraphBuilder::<AgentState>::new()
    .add_node_fn("sub_process", |s| Ok(StateUpdate::full(s.clone())))
    .add_edge(START, "sub_process")
    .add_edge("sub_process", END)
    .compile()?;

let parent = GraphBuilder::<AgentState>::new()
    .add_subgraph_same_state("subworkflow", subgraph)
    .add_edge(START, "subworkflow")
    .add_edge("subworkflow", END)
    .compile()?;
```

### Checkpointer backends

| Backend | Constructor | Feature | Notes |
|---|---|---|---|
| `MemoryCheckpointer<S>` | `new()` | — | Single-thread, in-process |
| `ThreadSafeMemoryCheckpointer<S>` | `new()` | — | Multi-thread, in-process (recommended default) |
| `FileCheckpointer<S>` | `new(dir)` | — | One file per thread; survives restart |
| `SqliteCheckpointer` | `SqliteCheckpointer::new(path, thread_id)` | `checkpoint-sqlite` | Bundled SQLite, WAL |
| `PostgresCheckpointer` | `PostgresCheckpointer::connect(url, thread_id).await?` | `checkpoint-postgres` | Shared production store |
| `RedisCheckpointer` | `RedisCheckpointer::connect(url, thread_id).await?` | `checkpoint-redis` | Lua compare-and-swap |
| `TerritoryCheckpointer` | wraps another checkpointer | — | Prefixes a subgraph's thread namespace |
| `RetainingCheckpointer` | wraps another checkpointer | — | Keeps historical snapshots for time travel |

```rust
# #[cfg(feature = "checkpoint-sqlite")]
# fn sqlite() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::SqliteCheckpointer;

let checkpointer = SqliteCheckpointer::new("./agent.db", "thread-42")?;
# Ok(()) }
```

```rust
# #[cfg(feature = "checkpoint-postgres")]
# async fn postgres() -> Result<(), Box<dyn std::error::Error>> {
use langchainrust::PostgresCheckpointer;

let checkpointer = PostgresCheckpointer::connect(
    "postgres://postgres:postgres@localhost/app",
    "thread-42",
).await?;
# Ok(()) }
```

The durable backends also expose per-call thread methods
(`save_for_thread` / `load_for_thread` / `list_for_thread` / `last_for_thread` /
`snapshots_for_thread` / `delete_for_thread` / `clear_for_thread`), so one
instance can serve many sessions. Writes are optimistic: a stale write returns
`GraphError::CheckpointVersionConflict` instead of last-write-wins.

### Decision ledger

Attach the same ledger used by agent orchestrators to record one `Stage` event
per node execution:

```rust
use std::sync::Arc;
use langchainrust::JsonLinesLedger;

let ledger = Arc::new(JsonLinesLedger::new("./runs").await?);
let graph = graph
    .compile()?
    .with_decision_ledger(ledger, "run-123");
```

A failing node records an `Error`; a node requesting external input records an
`Interrupt` and keeps the existing suspend/resume behavior. The sequence resumes
after the last persisted event for this run. The `lc ledger show run-123`
displays events written under that `run_id`. Give a graph its own run id if an
agent context independently records events: their sequence counters are
separate, and overlapping `(run_id, seq)` keys are treated as duplicate appends.

## State History & Time Travel

Every checkpointed step is also a *snapshot*. `get_state_history` lists them, oldest
first, and `fork_from` branches the run off any one of them.

```rust
use langchainrust::CheckpointInfo;

// Run a graph with a checkpointer, then inspect where it has been.
let history: Vec<CheckpointInfo<AgentState>> = compiled.get_state_history()?;
for cp in &history {
    println!("seq={} ts={} recursion={} id={}", cp.seq, cp.timestamp, cp.recursion_count, cp.id);
    let state_at_that_point: &AgentState = &cp.state;
}

// Replay a "what if": branch off an old snapshot and re-run forward from a
// chosen node. Pass Some(state) to edit history (e.g. fix a bad tool output);
// None replays the snapshot's state as-is.
let forked = compiled
    .fork_from(&history[2].id, "analyze", Some(corrected_state))
    .await?;
println!("forked answer: {}", forked.final_state.output.as_deref().unwrap_or(""));
```

The fork is a **new checkpoint lineage** — it never mutates the original run, so you
can keep the production timeline and explore alternatives side by side. Execution is
forward-only from the chosen node: nodes *before* the fork point do not run again
(their side effects are assumed already applied). If you need a true re-execution
including those effects, fork from an earlier snapshot. Forks compose with interrupts:
if the branched path suspends, resume it with `resume_with_value` exactly like any
other run.

## Parallel & Streaming

```rust
// Fan-out / fan-in
graph.add_fan_out("entry", vec!["branch_a".into(), "branch_b".into()]);
graph.add_fan_in(vec!["branch_a".into(), "branch_b".into()], "merge");

// Streaming
let stream = compiled.stream(state);
while let Some(event) = stream.next().await {
    match event? {
        StreamEvent::EnterNode(name, state) => { /* ... */ }
        StreamEvent::NodeComplete(name, update) => { /* ... */ }
        StreamEvent::End(final_state) => { /* ... */ }
        _ => {}
    }
}

// Visualization
println!("{}", compiled.visualize_ascii());
println!("{}", compiled.visualize_mermaid());
```

## Prebuilt Agent Graphs

Three presets assemble ordinary `StateGraph`s — they are not a separate agent
runtime, so they checkpoint, stream, and compose like any hand-built graph.
Models and tools are behind small traits, which keeps the graphs offline-testable.

```rust
use langchainrust::{
    create_react_agent, create_supervisor, create_swarm,
    ReactPresetConfig, ReactPresetState, SupervisorPresetConfig,
    SupervisorPresetState, SwarmPresetConfig, SwarmPresetState,
};

// ReAct: model → tools → model … until Finish.
let graph = create_react_agent(decider, tools, ReactPresetConfig::new(8))?;
let result = graph.invoke(ReactPresetState::new("what is 2+2?")).await?;

// Supervisor: one router assigns instructions to named workers.
let graph = create_supervisor(router, workers, SupervisorPresetConfig::new(8))?;
let result = graph.invoke(SupervisorPresetState::new("objective")).await?;

// Swarm: peers hand control to each other; no central router.
let graph = create_swarm(agents, SwarmPresetConfig::new("Triage", 8))?;
let result = graph.invoke(SwarmPresetState::new("objective", "Triage")).await?;
```

Behavior notes:

- ReAct feeds tool errors and unknown tool names back as observations (the model
  can recover); a model failure aborts the run. `max_iterations` bounds tool rounds.
- Supervisor rejects an empty worker map and the reserved name `supervisor`;
  routing to an unknown worker is a `GraphError::RoutingError`.
- Swarm rejects a missing entry and unknown handoff targets; `max_handoffs`
  stops a ping-pong. Worker/agent names are validated at graph build time.

## Streaming Modes

`stream_with_modes` selects the LangGraph event families. Errors are never
filtered; asking for a mode twice does not duplicate events.

```rust
use langchainrust::{ModeStreamEvent, StreamMode};

let events = compiled
    .stream_modes_collected(
        state,
        &[
            StreamMode::Values,   // full state: Start / StateUpdate / End
            StreamMode::Updates,  // per-node output
            StreamMode::Messages, // token deltas from node StreamWriters
            StreamMode::Custom,   // application events
        ],
    )
    .await?;
```

`stream_mode(input, mode)` is the single-mode convenience. A node that emits
tokens and then returns has its queued events drained before the node is marked
complete, so `Messages` / `Custom` events are not lost to a `select!` race.

## Send / Map-Reduce

`Send` fans out a **runtime-decided** number of branches. The router runs after
its source node; each branch receives a copy of the state with its `Send::input`
JSON object merged on top, and results are reduced in send declaration order, so
the merge is deterministic regardless of completion order.

```rust
use langchainrust::{Send, SendRouter, StateGraph};

struct FanOut;
#[async_trait]
impl SendRouter<MapState> for FanOut {
    async fn routes(&self, state: &MapState) -> GraphResult<Vec<Send>> {
        Ok(state.items.iter()
            .map(|item| Send::new("map").with_input(json!({"item": item})))
            .collect())
    }
    fn declared_targets(&self) -> Vec<String> { vec!["map".into()] }
}

graph.add_send("dispatch", "reduce", FanOut);
```

`declared_targets` is only used by static validation (reachability / cycle
checks); runtime targets are validated against the node registry. The fan-out
concurrency bound (`with_max_concurrency`) applies; results still fold in send
order. Append-style reducers expect **deltas**: a reduce node that returns the
already-merged vector unchanged will append it again.

## Visualization (C4)

`visualize` renders the same graph for different consumers; node ids are
sanitized for Mermaid (labels keep the original name), and nodes that wrap a
nested graph render as a `subgraph`/`cluster` listing the nested nodes.

```rust
use langchainrust::GraphFormat;

compiled.visualize(GraphFormat::Ascii);     // terminal
compiled.visualize(GraphFormat::Mermaid);   // ```mermaid graph TD
compiled.visualize(GraphFormat::Graphviz);  // digraph G { ... }
compiled.visualize(GraphFormat::Json);      // structural JSON
```

Conditional edges render with their router/route label plus a dashed default
edge; fan-out and fan-in edges are labelled. `visualize_graphviz()` is also
available directly.

## Graph-as-Tool (C5)

`GraphTool` wraps a `CompiledGraph` as a `BaseTool`, so a ReAct or
function-calling agent can invoke a whole graph as one function.

```rust
use langchainrust::{BaseTool, GraphTool};

let tool: Arc<dyn BaseTool> = Arc::new(GraphTool::for_agent_state(
    "research_graph",
    "Run the research graph. Input: objective string.",
    graph,
));
```

`GraphTool::for_agent_state` accepts a JSON string or `{"input": "..."}` and
returns the graph's `output` (falling back to rendered messages). For other
state types use `GraphTool::new` with explicit JSON→state and state→text
mappers. The graph runs through `invoke`; a suspension surfaces as a tool error
unless the caller drives resume separately.

## Unified Command & Time Travel (C6)

`interrupt(payload)` is the node-side convenience for
`GraphError::InterruptRequest`. Outside the graph, `Command` is the single entry
point for the two control operations:

```rust
use langchainrust::{interrupt, Command};

// inside a node
return Err(interrupt(json!({"question": "approve?"})));

// resume an interrupted node (optionally pin the exact checkpoint)
let result = compiled
    .invoke_command(
        Command::resume("approval", json!({"answer": "yes"}))
            .with_checkpoint(payload["__checkpoint_id"].as_str().unwrap()),
    )
    .await?;

// time travel: fork from an old checkpoint, optionally replacing the state
let forked = compiled
    .invoke_command(
        Command::fork(checkpoint_id, "finish")
            .with_state(serde_json::to_value(AgentState::new("forked"))?),
    )
    .await?;
```

A `Command` must carry exactly one of `resume` / `fork`; both or neither is an
error. The underlying `resume_with_value`, `resume_from_interrupt`,
`get_state_history`, and `fork_from` remain available for finer control.

## Remote Graph (C5)

`RemoteGraphClient` and `handle_invoke` split client and server without binding
either to an HTTP framework. The wire format is
`{"state": ...}` → `{"state": ..., "recursion_count": N}`.

```rust
use langchainrust::{handle_invoke, RemoteGraphClient, RemoteGraphTransport};

// Server side (wire into axum/actix/hyper):
let body = handle_invoke(&graph, &request_body).await?;

// Client side: implement the transport, or use HttpRemoteGraphTransport
// (feature `remote-graph`) for reqwest.
let client = RemoteGraphClient::new(transport, "https://graph.example");
let (state, recursion) = client.invoke(&state).await?;
```

Only state and the recursion count cross the wire; steps/checkpoints stay on
the server. The reqwest transport is optional so the default build stays
network-free.
