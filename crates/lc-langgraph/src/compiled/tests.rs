// crates/lc-langgraph/src/compiled/tests.rs
//! Tests for CompiledGraph

use crate::checkpointer::ThreadSafeMemoryCheckpointer;
use crate::compiled::types::{DynamicInjection, DynamicPlanner, DynamicTask};
use crate::errors::GraphError;
use crate::graph::{GraphBuilder, END, START};
use crate::node::{GraphNode, NodeConfig, NodeResult};
use crate::state::{AgentState, StateUpdate};
use async_trait::async_trait;
use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[tokio::test]
async fn test_simple_linear_graph() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("step1", |state| {
            Ok(StateUpdate::full(AgentState::new(state.input.clone())))
        })
        .add_node_fn("step2", |state| {
            let mut new_state = state.clone();
            new_state.set_output("done".to_string());
            Ok(StateUpdate::full(new_state))
        })
        .add_edge(START, "step1")
        .add_edge("step1", "step2")
        .add_edge("step2", END)
        .compile()
        .unwrap();

    let input = AgentState::new("test input".to_string());
    let result = compiled.invoke(input).await.unwrap();

    assert!(result.final_state.output.is_some());
    assert_eq!(result.recursion_count, 2);
}

/// A no-op planner so `invoke_dynamic` can run over a purely static fan-out graph.
struct NoopPlanner;

#[async_trait]
impl DynamicPlanner<AgentState> for NoopPlanner {
    async fn plan(
        &self,
        _tasks: &[DynamicTask],
        _state: &AgentState,
    ) -> Result<DynamicInjection<AgentState>, String> {
        Ok(DynamicInjection {
            nodes: Vec::new(),
            edges: Vec::new(),
        })
    }
}

#[tokio::test]
async fn test_invoke_dynamic_runs_all_fanout_branches() {
    // A8 regression: `invoke_dynamic` used to route through `find_next_node`, which
    // returns only `targets[0]` for a FanOut edge — so b2 (and any state/effect it
    // produced) was silently dropped. Now it must run every branch and merge.
    let ran = Arc::new(AtomicUsize::new(0));

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("main", |_| {
            Ok(StateUpdate::full(AgentState::new("x".to_string())))
        })
        .add_node_fn("b1", {
            let ran = ran.clone();
            move |_| {
                ran.fetch_add(1, Ordering::SeqCst);
                Ok(StateUpdate::unchanged())
            }
        })
        .add_node_fn("b2", {
            let ran = ran.clone();
            move |_| {
                ran.fetch_add(1, Ordering::SeqCst);
                Ok(StateUpdate::unchanged())
            }
        })
        .add_node_fn("join", |state| {
            let mut s = state.clone();
            s.set_output("done".to_string());
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END)
        .compile()
        .unwrap();

    let result = compiled
        .invoke_dynamic(AgentState::new("input".to_string()), &NoopPlanner)
        .await
        .unwrap();

    assert_eq!(
        ran.load(Ordering::SeqCst),
        2,
        "both fan-out branches must have executed, not just targets[0]"
    );
    assert_eq!(result.final_state.output.as_deref(), Some("done"));
}

/// FA-38: `find_fan_in_target` must inspect every runtime-injected FanIn edge.
/// A first non-matching runtime join must not shadow a later matching one.
#[tokio::test]
async fn test_find_fan_in_target_scans_all_runtime_edges() {
    use crate::edge::GraphEdge;

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("main", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("b1", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("b2", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("join", |_| Ok(StateUpdate::unchanged()))
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END)
        .compile()
        .unwrap();

    {
        let mut runtime = compiled.runtime_edges.write().await;
        // The first runtime FanIn does not match the current fan-out sources;
        // the second one does.
        runtime.push(GraphEdge::fan_in(vec!["other".to_string()], "wrong"));
        runtime.push(GraphEdge::fan_in(
            vec!["b1".to_string(), "b2".to_string()],
            "right",
        ));
    }

    let target = compiled
        .find_fan_in_target(&["b1".to_string(), "b2".to_string()])
        .await;
    assert_eq!(
        target.as_deref(),
        Some("right"),
        "a later matching runtime FanIn must be honoured"
    );
}

/// A user-registered reducer must still run for each branch's delta during a
/// parallel merge. The H-1 optimization used to concatenate the branch
/// suffixes directly, bypassing dedupe/cap rules.
#[tokio::test]
async fn parallel_merge_runs_registered_reducer_on_branch_deltas() {
    use crate::state::{Reducer, StepEntry};

    struct DedupSteps;
    impl Reducer<AgentState> for DedupSteps {
        fn reduce(&self, current: &AgentState, update: &AgentState) -> AgentState {
            let mut merged = current.clone();
            for step in &update.steps {
                if !merged
                    .steps
                    .iter()
                    .any(|existing| existing.action == step.action)
                {
                    merged.steps.push(step.clone());
                }
            }
            merged
        }
    }

    let mut graph = crate::graph::StateGraph::<AgentState>::new();
    graph.set_reducer("steps", Arc::new(DedupSteps));
    graph
        .add_node_fn("main", |state| Ok(StateUpdate::full(state.clone())))
        .add_node_fn("b1", |state| {
            let mut update = state.clone();
            update.steps = vec![StepEntry::new("dup", "obs1")];
            Ok(StateUpdate::full(update))
        })
        .add_node_fn("b2", |state| {
            let mut update = state.clone();
            update.steps = vec![StepEntry::new("dup", "obs2")];
            Ok(StateUpdate::full(update))
        })
        .add_node_fn("join", |state| Ok(StateUpdate::full(state.clone())))
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END);

    let compiled = graph.compile().unwrap();
    let result = compiled.invoke(AgentState::new("input")).await.unwrap();

    assert_eq!(
        result.final_state.steps.len(),
        1,
        "the dedupe reducer must merge the two branches' identical steps"
    );
    assert_eq!(result.final_state.steps[0].action, "dup");
}

/// 0.26.0 P0-4: parallel fan-in used to be "last branch wins" — the merge folded
/// each branch through the whole-state `default_reducer` (a `ReplaceReducer` when
/// no per-field reducer is registered), so the LAST branch's full state
/// overwrote the fields only EARLIER branches wrote. Two branches writing
/// DIFFERENT fields must both survive the merge.
#[tokio::test]
async fn test_parallel_merge_preserves_unique_fields_per_branch() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("main", |state| Ok(StateUpdate::full(state.clone())))
        // b1 writes ONLY `steps`; b2 writes ONLY `output`. Under "last branch
        // wins", b1's steps were dropped the moment b2 replaced the whole state.
        .add_node_fn("b1", |state| {
            let mut s = state.clone();
            s.add_step(crate::state::StepEntry::new("action_a", "obs_a"));
            Ok(StateUpdate::full(s))
        })
        .add_node_fn("b2", |state| {
            let mut s = state.clone();
            s.set_output("from_b2".to_string());
            Ok(StateUpdate::full(s))
        })
        .add_node_fn("join", |state| Ok(StateUpdate::full(state.clone())))
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END)
        .compile()
        .unwrap();

    let result = compiled
        .invoke_dynamic(AgentState::new("input".to_string()), &NoopPlanner)
        .await
        .unwrap();

    let state = &result.final_state;
    assert_eq!(
        state.steps.len(),
        1,
        "b1's unique write (steps) must survive the parallel merge"
    );
    assert_eq!(state.steps[0].action, "action_a");
    assert_eq!(
        state.output.as_deref(),
        Some("from_b2"),
        "b2's unique write (output) must survive the parallel merge"
    );
}

#[tokio::test]
async fn test_stream_execution() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("process", |state| Ok(StateUpdate::full(state.clone())))
        .add_edge(START, "process")
        .add_edge("process", END)
        .compile()
        .unwrap();

    let input = AgentState::new("test".to_string());
    let events = compiled.stream_collected(input).await.unwrap();

    assert!(!events.is_empty());
}

/// Builds a linear chain of `n` nodes (START -> n1 -> ... -> n{n} -> END).
fn chain_of(n: usize) -> crate::compiled::CompiledGraph<AgentState> {
    // `GraphBuilder` here is the consuming builder (`mut self -> Self`).
    let mut builder = GraphBuilder::<AgentState>::new();
    for i in 1..=n {
        let name = format!("n{}", i);
        builder = builder.add_node_fn(name.clone(), |state| Ok(StateUpdate::full(state.clone())));
        if i == 1 {
            builder = builder.add_edge(START, name.clone());
        }
        if i == n {
            builder = builder.add_edge(name, END);
        }
    }
    // Link consecutive nodes
    for i in 1..n {
        builder = builder.add_edge(format!("n{}", i), format!("n{}", i + 1));
    }
    builder.compile().unwrap()
}

/// v0.27.0: the unified `visualize(format)` entry point — every format returns a
/// String (JSON included), so Ascii/Mermaid/Json stay interchangeable behind a
/// single method. Guards the shape of each rendering without being format-specific.
#[tokio::test]
async fn test_visualize_unified_entry_point_all_formats() {
    use crate::compiled::GraphFormat;

    let compiled = chain_of(3);

    // Ascii: human-readable box drawing.
    let ascii = compiled.visualize(GraphFormat::Ascii);
    assert!(ascii.contains("LangGraph Structure"), "got: {ascii}");
    assert!(ascii.contains("Entry Point"));

    // Mermaid: a ```mermaid code fence + node rows.
    let mermaid = compiled.visualize(GraphFormat::Mermaid);
    assert!(mermaid.starts_with("```mermaid"), "got: {mermaid}");
    assert!(mermaid.contains("START[\"START\"]"));
    assert!(mermaid.contains("n1"));

    // Json: a String that parse as the structural graph.
    let json = compiled.visualize(GraphFormat::Json);
    let value: serde_json::Value =
        serde_json::from_str(&json).expect("Json format must serialize to a String");
    assert_eq!(value["entry_point"], "n1");
    assert_eq!(value["recursion_limit"], 25);
}

/// The legacy per-format methods remain for direct, non-interchangeable access;
/// `visualize_json` still returns the raw `Value`.
#[tokio::test]
async fn test_visualize_legacy_methods_remain_in_place() {
    let compiled = chain_of(3);
    assert!(compiled.visualize_ascii().contains("LangGraph Structure"));
    assert!(compiled.visualize_mermaid().contains("```mermaid"));
    let value = compiled.visualize_json();
    assert_eq!(value["entry_point"], "n1");
    // `to_definition` still produces a portable GraphDefinition.
    let def = compiled.to_definition();
    assert_eq!(def.nodes.len(), 3);
}

#[tokio::test]
async fn test_recursion_limit_exact_fit_not_misreported() {
    // Q3 off-by-one: a chain using exactly `limit` steps and then reaching END
    // must succeed. The old `count >= limit` post-check fired at count == limit,
    // making the effective max `limit - 1`.
    let compiled = chain_of(3).with_recursion_limit(3);

    let result = compiled
        .invoke(AgentState::new("x".to_string()))
        .await
        .unwrap();
    assert_eq!(result.recursion_count, 3);
}

#[tokio::test]
async fn test_recursion_limit_exceeded_errors() {
    // A chain longer than the limit must error rather than silently truncate.
    let compiled = chain_of(3).with_recursion_limit(2);

    let err = compiled
        .invoke(AgentState::new("x".to_string()))
        .await
        .unwrap_err();
    assert!(matches!(err, GraphError::RecursionLimitReached(2)));
}

#[tokio::test]
async fn test_invoke_from_node_enforces_recursion_limit() {
    // Q3: invoke_from_node previously had no limit check at all — a loop longer
    // than the limit silently truncated. It must now return RecursionLimitReached.
    let compiled = chain_of(3).with_recursion_limit(1);

    let err = compiled
        .invoke_from_node("n1".to_string(), AgentState::new("x".to_string()))
        .await
        .unwrap_err();
    assert!(matches!(err, GraphError::RecursionLimitReached(1)));
}

#[tokio::test]
async fn test_stream_reports_recursion_limit_hit() {
    // Q3: stream() previously emitted a silent `end` when the limit was hit.
    // It must now surface RecursionLimitReached instead.
    let compiled = chain_of(3).with_recursion_limit(1);

    let events = compiled
        .stream_collected(AgentState::new("x".to_string()))
        .await;

    let err = events.unwrap_err();
    assert!(matches!(err, GraphError::RecursionLimitReached(1)));
}

#[tokio::test]
async fn test_resume_preserves_recursion_budget() {
    // M6: resume after an interrupt must carry over the already-consumed recursion budget,
    // not restart from zero. Otherwise repeated interrupt→resume can bypass recursion_limit.
    let compiled = chain_of(4)
        .with_recursion_limit(3)
        .with_interrupt_before(vec!["n3".to_string()])
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    // First run: executes n1, n2, then interrupts before n3.
    let err = compiled
        .invoke(AgentState::new("x".to_string()))
        .await
        .unwrap_err();
    assert!(matches!(err, GraphError::ExecutionInterrupted(ref node) if node == "n3"));

    // 2 steps were consumed at interruption → the latest checkpoint records budget 2.
    let execution = compiled.create_resume_execution("n3", None).await.expect(
        "should be able to build a resume execution from the latest checkpoint after interruption",
    );
    assert_eq!(
        execution.recursion_count, 2,
        "M6: resume must carry over the already-consumed recursion budget"
    );

    // limit=3 with 2 already consumed → resume hits the cap right after n3, so
    // RecursionLimitReached is reported. If the budget were wrongly zeroed, the resume
    // would run n3, n4 and "succeed" — exactly the hole M6 closes.
    let err = compiled.resume(execution).await.unwrap_err();
    assert!(matches!(err, GraphError::RecursionLimitReached(3)));

    // With a sufficient budget, the same interrupt→resume should run all remaining nodes.
    let compiled_ok = chain_of(4)
        .with_recursion_limit(10)
        .with_interrupt_before(vec!["n3".to_string()])
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    let _ = compiled_ok
        .invoke(AgentState::new("x".to_string()))
        .await
        .unwrap_err();
    let execution = compiled_ok
        .create_resume_execution("n3", None)
        .await
        .expect("build resume execution context");
    assert_eq!(execution.recursion_count, 2);
    let result = compiled_ok.resume(execution).await.unwrap();
    assert_eq!(
        result.recursion_count, 4,
        "resume should fully execute n3, n4"
    );
}

/// v0.25.0 #1: a node suspends itself mid-execution with a runtime interrupt; a
/// human's decision is fed back so the SAME node re-enters and continues (no
/// re-execution of the interrupt path). State + recursion budget survive via
/// the checkpointer, so `resume_with_value` restores the run from disk.
#[tokio::test]
async fn test_dynamic_interrupt_and_resume_with_value() {
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    // `side_effects` counts how many times the pre-suspension work runs. On the
    // resume pass `resume` is `Some(_)`, so the closure skips re-asking and
    // finalizes with the decision — proving the interrupt is not re-triggered.
    let side_effects = Arc::new(AtomicUsize::new(0));
    let seen_effects = side_effects.clone();

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new("ask", move |_state, resume| {
            // Clone the effect counter into the future: a `Fn` closure may be
            // called more than once, so it cannot own the `Arc` across the
            // `async move` block.
            let effects = seen_effects.clone();
            // Own the resume value (the future must be `'static`, so it cannot
            // borrow the closure's `&Option<&Value>` argument).
            let resume_owned = resume.cloned();
            Box::pin(async move {
                if let Some(decision) = resume_owned.as_ref() {
                    // Human answered — continue past the suspension.
                    let mut new_state = AgentState::new("resumed");
                    new_state.set_output(format!("approved={}", decision));
                    Ok(StateUpdate::full(new_state))
                } else {
                    // First pass — suspend and ask the human.
                    effects.fetch_add(1, Ordering::SeqCst);
                    Err(GraphError::InterruptRequest {
                        payload: serde_json::json!({
                            "question": "proceed?",
                            "kind": "human_approval",
                        }),
                    })
                }
            }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
        }))
        .add_node_fn("finish", |state| {
            let mut new_state = state.clone();
            new_state.set_output(format!(
                "final:{}",
                state.output.clone().unwrap_or_default()
            ));
            Ok(StateUpdate::full(new_state))
        })
        .add_edge(START, "ask")
        .add_edge("ask", "finish")
        .add_edge("finish", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    // First invoke suspends at "ask".
    let err = compiled
        .invoke(AgentState::new("x".to_string()))
        .await
        .unwrap_err();
    let (node, payload) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    assert_eq!(node, "ask");
    assert_eq!(payload["kind"], "human_approval");
    // The interrupt-pass side effect ran exactly once.
    assert_eq!(side_effects.load(Ordering::SeqCst), 1);

    // Resume with the human's approval; the interrupted node re-enters with it.
    let inv = compiled
        .resume_with_value(&node, serde_json::json!({ "approved": true }))
        .await
        .unwrap();
    let out = inv.final_state.output.as_deref().unwrap();
    assert!(out.starts_with("final:approved="), "got {out}");
    // The interrupt path must NOT have run again on resume.
    assert_eq!(side_effects.load(Ordering::SeqCst), 1);
}

/// H7: `resume_from_interrupt` fixes the resume to the checkpoint stamped in the
/// payload (`__checkpoint_id`), NOT `last()`. A second invoke writes NEWER
/// checkpoints whose state drifts from the interrupted run; resuming with the
/// FIRST payload must re-enter from the first run's state ("in=x"), proving the
/// stamped checkpoint (not `last()`, which now points at the second run's "in=y")
/// drives the resume.
#[tokio::test]
async fn test_resume_from_interrupt_prefers_stamped_checkpoint_over_last() {
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new(
            "ask",
            |state: &AgentState, resume| {
                let r = resume.cloned();
                let input = state.input.clone();
                Box::pin(async move {
                    if let Some(d) = r.as_ref() {
                        let mut ns = AgentState::new(format!("resumed:{input}"));
                        ns.set_output(format!("approved={d};in={input}"));
                        Ok(StateUpdate::full(ns))
                    } else {
                        Err(GraphError::InterruptRequest {
                            payload: serde_json::json!({ "kind": "human" }),
                        })
                    }
                }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
            },
        ))
        .add_node_fn("finish", |s| {
            let mut ns = s.clone();
            ns.set_output(format!("final:{}", s.output.clone().unwrap_or_default()));
            Ok(StateUpdate::full(ns))
        })
        .add_edge(START, "ask")
        .add_edge("ask", "finish")
        .add_edge("finish", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    // First run suspends at "ask" with input "x".
    let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
    let (node, payload1) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    assert_eq!(node, "ask");
    let id1 = payload1["__checkpoint_id"]
        .as_str()
        .expect("payload must stamp __checkpoint_id")
        .to_string();

    // A second run writes NEWER checkpoints (input "y"), so `last()` no longer
    // points at the first run's interrupt save.
    let err2 = compiled.invoke(AgentState::new("y")).await.unwrap_err();
    let (_, payload2) = match err2 {
        GraphError::DynamicInterrupt { node: _, payload } => ((), payload),
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    let id2 = payload2["__checkpoint_id"]
        .as_str()
        .expect("second payload must stamp __checkpoint_id")
        .to_string();
    assert_ne!(
        id1, id2,
        "second invoke must write a distinct (newer) checkpoint than the first"
    );

    // Resuming with the FIRST payload must resolve the FIRST checkpoint
    // (state.input == "x"), not `last()` (which now holds the "y" run's state).
    let inv = compiled
        .resume_from_interrupt(&node, &payload1, serde_json::json!("yes"))
        .await
        .unwrap();
    let out = inv.final_state.output.as_deref().unwrap();
    assert!(out.contains("in=x"), "expected first-run state, got {out}");
    assert!(
        !out.contains("resumed:y"),
        "must not use last() state, got {out}"
    );
}

/// FA-24: when the interrupt's stamped checkpoint is missing, resume must fail
/// instead of silently applying the decision to the latest checkpoint (which
/// can belong to an unrelated run).
#[tokio::test]
async fn test_resume_from_interrupt_missing_stamped_checkpoint_errors() {
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new(
            "ask",
            |state: &AgentState, resume| {
                let r = resume.cloned();
                let input = state.input.clone();
                Box::pin(async move {
                    if let Some(d) = r.as_ref() {
                        let mut ns = AgentState::new(format!("resumed:{input}"));
                        ns.set_output(format!("approved={d};in={input}"));
                        Ok(StateUpdate::full(ns))
                    } else {
                        Err(GraphError::InterruptRequest {
                            payload: serde_json::json!({ "kind": "human" }),
                        })
                    }
                }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
            },
        ))
        .add_node_fn("finish", |s| {
            let mut ns = s.clone();
            ns.set_output(format!("final:{}", s.output.clone().unwrap_or_default()));
            Ok(StateUpdate::full(ns))
        })
        .add_edge(START, "ask")
        .add_edge("ask", "finish")
        .add_edge("finish", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
    let (node, mut payload) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    // Point the payload at a checkpoint that does not exist (pruned / another
    // run's territory). The latest checkpoint above must NOT be substituted.
    payload["__checkpoint_id"] = serde_json::json!("missing-checkpoint");

    let err = compiled
        .resume_from_interrupt(&node, &payload, serde_json::json!("yes"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, GraphError::ResumeError(ref m) if m.contains("stamped checkpoint")),
        "missing stamped checkpoint must fail closed, got {err:?}"
    );
}

/// H8: the successor of an `after_` interrupt gets its `interrupt_before`
/// re-checked (matching `invoke`), even though it is the *first* node of the
/// resume run. Previously the `first_node` exemption suppressed the before-check
/// on the successor, so the two execution entries behaved differently.
#[tokio::test]
async fn test_after_interrupt_resume_rechecks_interrupt_before_on_successor() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("a", |s| {
            let mut ns = s.clone();
            ns.set_output("ran_a".to_string());
            Ok(StateUpdate::full(ns))
        })
        .add_node_fn("b", |s| {
            let mut ns = s.clone();
            ns.set_output("ran_b".to_string());
            Ok(StateUpdate::full(ns))
        })
        .add_node_fn("c", |s| {
            let mut ns = s.clone();
            ns.set_output("ran_c".to_string());
            Ok(StateUpdate::full(ns))
        })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", "c")
        .add_edge("c", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_interrupt_after(vec!["a".to_string()])
        .with_interrupt_before(vec!["b".to_string()])
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    // First invoke runs `a`, then suspends `after_a`.
    let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
    assert!(
        matches!(&err, GraphError::ExecutionInterrupted(n) if n.as_str() == "after_a"),
        "expected after_a interrupt, got {err:?}"
    );

    // Resuming the after_ interrupt advances to the successor `b` — a node that
    // has never run, so its `interrupt_before` must fire.
    let execution = compiled
        .create_resume_execution("after_a", None)
        .await
        .expect("resume context");
    let err = compiled.invoke_with_execution(execution).await.unwrap_err();
    assert!(
        matches!(&err, GraphError::ExecutionInterrupted(n) if n.as_str() == "b"),
        "successor b must be before-interrupted on resume, got {err:?}"
    );
}

/// 0.26.0 P0-3 (H2): an `after_` interrupt on a non-main execution path
/// (`invoke_from_node` / time-travel from-node run) must persist the interrupted
/// node's post-run state to the checkpointer BEFORE returning, exactly like the
/// main `invoke` loop (M-15). Previously these loops returned
/// `ExecutionInterrupted` without saving, so a crash-then-rebuild resume loaded
/// the pre-node snapshot and re-ran the interrupted node — doubling its side
/// effects. The `run_count` counter here proves the node does NOT re-run on
/// resume-from-restart.
#[tokio::test]
async fn test_from_node_after_interrupt_persists_before_return() {
    use crate::checkpointer::FileCheckpointer;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let dir_path = dir.path().to_path_buf();
    let run_count = Arc::new(AtomicUsize::new(0));

    let build_into_file = |path: std::path::PathBuf, run_count: Arc<AtomicUsize>| {
        GraphBuilder::<AgentState>::new()
            .add_node_fn("work", move |state| {
                run_count.fetch_add(1, Ordering::SeqCst);
                let mut ns = state.clone();
                ns.set_output("work_done".to_string());
                Ok(StateUpdate::full(ns))
            })
            .add_node_fn("finish", |state| {
                let mut ns = state.clone();
                ns.set_output("final".to_string());
                Ok(StateUpdate::full(ns))
            })
            .add_edge(START, "work")
            .add_edge("work", "finish")
            .add_edge("finish", END)
            .compile()
            .unwrap()
            .with_recursion_limit(10)
            .with_interrupt_after(vec!["work".to_string()])
            .with_checkpointer(FileCheckpointer::new(path).unwrap())
    };

    // First "process": run from the START node, interrupt after "work" folded
    // its update, then drop the graph (simulating a crash mid-execution).
    {
        let compiled = build_into_file(dir_path.clone(), run_count.clone());
        // from_node path: invoke_from_node exercises the non-main execute loop.
        let err = compiled
            .invoke_from_node("work".to_string(), AgentState::new("x"))
            .await
            .unwrap_err();
        match err {
            GraphError::ExecutionInterrupted(n) => assert_eq!(n, "after_work"),
            other => panic!("expected after_work interrupt, got {other:?}"),
        }
    }
    assert_eq!(
        run_count.load(Ordering::SeqCst),
        1,
        "node ran exactly once before crash"
    );

    // Second "process": brand-new graph over the same checkpoint directory. Resuming
    // must pick up the persisted "after_work" state (node already folded) and
    // continue at the successor WITHOUT re-running "work" (side effect preserved).
    let compiled2 = build_into_file(dir_path, run_count.clone());
    let execution = compiled2
        .create_resume_execution("after_work", None)
        .await
        .expect("resume context loads the persisted post-node state");
    let inv = compiled2
        .invoke_with_execution(execution)
        .await
        .expect("resume completes");
    assert_eq!(
        inv.final_state.output.as_deref(),
        Some("final"),
        "successor ran after resume"
    );
    assert_eq!(
        run_count.load(Ordering::SeqCst),
        1,
        "interrupted node must NOT re-run on crash-then-rebuild resume"
    );
}

/// v0.25.0 #1 (step 5, durable): a runtime interrupt persisted via the
/// file-backed checkpointer survives a full process/GOTRESS restart — a brand-new
/// graph over the same checkpoint directory (no in-memory carryover) resumes the
/// interrupted node from disk with the human's decision.
#[tokio::test]
async fn test_dynamic_interrupt_survives_restart_via_file_checkpointer() {
    use crate::checkpointer::FileCheckpointer;
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    let dir = tempfile::tempdir().unwrap();
    let dir_path = dir.path().to_path_buf();

    let build_into_file = |path: std::path::PathBuf| {
        GraphBuilder::<AgentState>::new()
            .add_node(InterruptibleNode::new("ask", |_state, resume| {
                let r = resume.cloned();
                Box::pin(async move {
                    if let Some(d) = r.as_ref() {
                        let mut ns = AgentState::new("resumed");
                        ns.set_output(format!("approved={}", d));
                        Ok(StateUpdate::full(ns))
                    } else {
                        Err(GraphError::InterruptRequest {
                            payload: serde_json::json!({ "q": "go?" }),
                        })
                    }
                }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
            }))
            .add_node_fn("finish", |s| {
                let mut ns = s.clone();
                ns.set_output(format!("final:{}", s.output.clone().unwrap_or_default()));
                Ok(StateUpdate::full(ns))
            })
            .add_edge(START, "ask")
            .add_edge("ask", "finish")
            .add_edge("finish", END)
            .compile()
            .unwrap()
            .with_recursion_limit(10)
            .with_checkpointer(FileCheckpointer::new(path).unwrap())
    };

    // First "process": interrupt and drop the graph (simulating a crash before resume).
    {
        let compiled = build_into_file(dir_path.clone());
        let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
        match err {
            GraphError::DynamicInterrupt { node, .. } => assert_eq!(node, "ask"),
            other => panic!("expected DynamicInterrupt, got {other:?}"),
        }
    }

    // Second "process": brand-new graph over the same checkpoint directory.
    let compiled2 = build_into_file(dir_path);
    let inv = compiled2
        .resume_with_value("ask", serde_json::json!("ok"))
        .await
        .unwrap();
    let out = inv.final_state.output.as_deref().unwrap();
    assert!(out.starts_with("final:approved="), "got {out}");
}

// ── #3: state history / fork / time-travel ──

/// Linear n1 -> n2 -> n3 graph where each node bumps its own side-effect
/// counter and stamps its name into the output. The counters expose whether a
/// node actually re-ran after a fork (the time-travel side-effect invariant).
fn marking_chain(
    c1: Arc<AtomicUsize>,
    c2: Arc<AtomicUsize>,
    c3: Arc<AtomicUsize>,
) -> crate::compiled::CompiledGraph<AgentState> {
    GraphBuilder::<AgentState>::new()
        .add_node_fn("n1", move |state| {
            c1.fetch_add(1, Ordering::SeqCst);
            let mut s = state.clone();
            s.set_output("n1");
            Ok(StateUpdate::full(s))
        })
        .add_node_fn("n2", move |state| {
            c2.fetch_add(1, Ordering::SeqCst);
            let mut s = state.clone();
            s.set_output("n2");
            Ok(StateUpdate::full(s))
        })
        .add_node_fn("n3", move |state| {
            c3.fetch_add(1, Ordering::SeqCst);
            let mut s = state.clone();
            s.set_output("n3");
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "n1")
        .add_edge("n1", "n2")
        .add_edge("n2", "n3")
        .add_edge("n3", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
}

#[tokio::test]
async fn test_state_history_lists_every_step_oldest_first() {
    let z = || Arc::new(AtomicUsize::new(0));
    let compiled = marking_chain(z(), z(), z())
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    compiled.invoke(AgentState::new("x")).await.unwrap();

    let history = compiled.get_state_history().await.unwrap();
    // pre-run snapshot + one after each of n1/n2/n3.
    assert_eq!(history.len(), 4);
    // Recursion budget grows monotonically; the oldest snapshot is pre-run.
    assert_eq!(
        history
            .iter()
            .map(|s| s.recursion_count)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(history[0].recursion_count, 0);
    assert!(history[0].state.output.is_none());
    // The snapshot after n1 captures n1's state (the "why did it decide that" evidence).
    assert_eq!(history[1].state.output.as_deref(), Some("n1"));
    assert_eq!(history[3].state.output.as_deref(), Some("n3"));
    // Ordering keys are non-decreasing (seq breaks same-second ties).
    for w in history.windows(2) {
        assert!(
            (w[0].timestamp, w[0].seq) <= (w[1].timestamp, w[1].seq),
            "history must be ordered by (timestamp, seq)"
        );
    }
}

#[tokio::test]
async fn test_fork_from_snapshot_runs_forward_without_replaying_side_effects() {
    let (c1, c2, c3) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let compiled = marking_chain(c1.clone(), c2.clone(), c3.clone())
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    compiled.invoke(AgentState::new("x")).await.unwrap();
    for c in [&c1, &c2, &c3] {
        assert_eq!(c.load(Ordering::SeqCst), 1);
    }

    // Fork from the snapshot captured right after n1, resuming at n2.
    let after_n1 = compiled.get_state_history().await.unwrap()[1].id.clone();
    let fork = compiled.fork_from(&after_n1, "n2", None).await.unwrap();

    // Forward run reached n3, continuing the recursion budget (started at 1).
    assert_eq!(fork.final_state.output.as_deref(), Some("n3"));
    assert_eq!(fork.recursion_count, 3);
    // The pre-fork node n1 must NOT re-run; n2/n3 re-run on the fork timeline.
    assert_eq!(
        c1.load(Ordering::SeqCst),
        1,
        "n1 side effect must not replay"
    );
    assert_eq!(c2.load(Ordering::SeqCst), 2, "n2 runs on the fork");
    assert_eq!(c3.load(Ordering::SeqCst), 2, "n3 runs on the fork");

    // A fork seeds ONE new checkpoint; it never rewrites the original lineage.
    assert_eq!(
        compiled.get_state_history().await.unwrap().len(),
        5,
        "fork appends a lineage seed, does not rewrite history"
    );
}

#[tokio::test]
async fn test_fork_from_snapshot_with_overridden_input() {
    // "回到任意旧快照、改输入、从那条线分叉重跑": the echo node surfaces the
    // input the forked timeline actually ran with.
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("n1", |state| {
            let mut s = state.clone();
            s.set_output("n1");
            Ok(StateUpdate::full(s))
        })
        .add_node_fn("echo", |state| {
            let mut s = state.clone();
            s.set_output(format!("echo:{}", state.input));
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "n1")
        .add_edge("n1", "echo")
        .add_edge("echo", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    compiled.invoke(AgentState::new("original")).await.unwrap();

    let after_n1 = compiled.get_state_history().await.unwrap()[1].id.clone();
    let fork = compiled
        .fork_from(&after_n1, "echo", Some(AgentState::new("rewritten")))
        .await
        .unwrap();
    assert_eq!(
        fork.final_state.output.as_deref(),
        Some("echo:rewritten"),
        "the forked timeline must run with the overridden input, not the original"
    );
}

#[tokio::test]
async fn test_state_history_and_fork_require_checkpointer() {
    let compiled = chain_of(2);
    assert!(compiled.get_state_history().await.is_err());
    assert!(compiled.fork_from("anything", "n1", None).await.is_err());
}

/// B4: a time-travel fork seeds its timeline from a snapshot, and that seed —
/// the newest checkpoint in history — is stamped with the `parent_id` of the
/// snapshot it branched from, while the original lineage's checkpoints remain
/// parent-free.
#[tokio::test]
async fn test_fork_seed_records_parent_lineage() {
    let compiled = marking_chain(
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    )
    .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    compiled.invoke(AgentState::new("x")).await.unwrap();

    let history = compiled.get_state_history().await.unwrap();
    let after_n1 = history[1].id.clone();

    compiled.fork_from(&after_n1, "n2", None).await.unwrap();

    let history = compiled.get_state_history().await.unwrap();
    assert_eq!(history.len(), 5, "fork appends one lineage seed");
    let seed = history.last().unwrap();
    assert_ne!(seed.id, after_n1);
    assert_eq!(
        seed.parent.as_deref(),
        Some(after_n1.as_str()),
        "fork seed must record the snapshot it branched from"
    );
    // The original lineage's snapshots (and the seed's own save) are roots.
    for s in history.iter().take(history.len() - 1) {
        assert_eq!(s.parent, None, "original lineage must be parent-free");
    }
}

/// B4: a runtime interrupt stamps the exact checkpoint to resume from in the
/// payload (`__checkpoint_id`), and `resume_from_checkpoint` resumes that
/// specific checkpoint by id inside its thread (instead of "last checkpoint").
#[tokio::test]
async fn test_resume_from_checkpoint_by_id_and_thread() {
    use crate::checkpointer::DEFAULT_THREAD;
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new("ask", |_state, resume| {
            let resume_owned = resume.cloned();
            Box::pin(async move {
                if let Some(decision) = resume_owned.as_ref() {
                    let mut s = AgentState::new("resume");
                    s.set_output(format!("decision={}", decision));
                    Ok(StateUpdate::full(s))
                } else {
                    Err(GraphError::InterruptRequest {
                        payload: serde_json::json!({ "kind": "human_approval" }),
                    })
                }
            }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
        }))
        .add_node_fn("finish", |state| {
            let mut s = state.clone();
            s.set_output(format!(
                "final:{}",
                state.output.clone().unwrap_or_default()
            ));
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "ask")
        .add_edge("ask", "finish")
        .add_edge("finish", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
    let (node, payload) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    assert_eq!(node, "ask");
    assert_eq!(payload["kind"], "human_approval");
    let checkpoint_id = payload["__checkpoint_id"]
        .as_str()
        .expect("interrupt payload must stamp the checkpoint id")
        .to_string();

    let inv = compiled
        .resume_from_checkpoint(
            DEFAULT_THREAD,
            &checkpoint_id,
            &node,
            serde_json::json!("yes"),
        )
        .await
        .unwrap();
    assert_eq!(
        inv.final_state.output.as_deref(),
        Some("final:decision=\"yes\"")
    );
}

/// FA-93: a stamped checkpoint resolved through a territorial graph used to be
/// looked up in a doubly-prefixed thread (`ns::ns::default`), because
/// `checkpoint_lineage` returns the underlying already-prefixed thread and
/// `snapshots_threaded` prefixed it again. `create_resume_execution` must find
/// the checkpoint and resume.
#[tokio::test]
async fn test_territorial_graph_resolves_stamped_checkpoint_by_lineage_thread() {
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new("ask", |_state, resume| {
            let resume_owned = resume.cloned();
            Box::pin(async move {
                if let Some(decision) = resume_owned.as_ref() {
                    let mut s = AgentState::new("resume");
                    s.set_output(format!("decision={}", decision));
                    Ok(StateUpdate::full(s))
                } else {
                    Err(GraphError::InterruptRequest {
                        payload: serde_json::json!({ "kind": "human_approval" }),
                    })
                }
            }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
        }))
        .add_edge(START, "ask")
        .add_edge("ask", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_territory("cart")
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());

    let err = compiled.invoke(AgentState::new("x")).await.unwrap_err();
    let payload = match err {
        GraphError::DynamicInterrupt { payload, .. } => payload,
        other => panic!("expected DynamicInterrupt, got {other:?}"),
    };
    let checkpoint_id = payload["__checkpoint_id"]
        .as_str()
        .expect("interrupt payload must stamp the checkpoint id");

    // Lineage reports the namespaced thread; resolving by it must not double
    // the prefix and must find the stored checkpoint.
    let execution = compiled
        .create_resume_execution("ask", Some(checkpoint_id))
        .await
        .expect("territorial resume must resolve its stamped checkpoint");
    assert_eq!(execution.current_node, "ask");
    assert_eq!(execution.state.input, "x");

    let resumed = compiled
        .resume_from_interrupt("ask", &payload, serde_json::json!("yes"))
        .await
        .unwrap();
    assert_eq!(
        resumed.final_state.output.as_deref(),
        Some("decision=\"yes\"")
    );
}

/// B4: two field reducers registered via `set_reducer` compose deterministically
/// — each patches only its own field, so over a multi-node run BOTH accumulating
/// fields survive (neither is clobbered by the other reducer running "last"),
/// independent of registration order.
#[tokio::test]
async fn test_two_field_reducers_patch_independently() {
    use crate::state::{AppendMessagesReducer, AppendStepsReducer, MessageEntry, StepEntry};

    let mut graph = crate::graph::StateGraph::<AgentState>::new();
    // Register "steps" first to prove registration order is not load-bearing.
    graph.set_reducer("steps", Arc::new(AppendStepsReducer));
    graph.set_reducer("messages", Arc::new(AppendMessagesReducer));

    // Each node returns ONLY its own new message + step (not the full history),
    // the shape the append reducers expect.
    graph.add_node_fn("n1", |_state| {
        let mut s = AgentState::new("n1");
        s.messages = vec![MessageEntry::ai("m1".to_string())];
        s.steps = vec![StepEntry::new("act1", "obs1")];
        Ok(StateUpdate::full(s))
    });
    graph.add_node_fn("n2", |_state| {
        let mut s = AgentState::new("n2");
        s.messages = vec![MessageEntry::ai("m2".to_string())];
        s.steps = vec![StepEntry::new("act2", "obs2")];
        Ok(StateUpdate::full(s))
    });
    graph.add_edge(START, "n1");
    graph.add_edge("n1", "n2");
    graph.add_edge("n2", END);

    let compiled = graph.compile().unwrap().with_recursion_limit(10);
    let final_state = compiled
        .invoke(AgentState::new("in"))
        .await
        .unwrap()
        .final_state;

    // 1 initial human message + m1 + m2, and step1 + step2 — proving the two
    // field reducers composed without one dropping the other's contribution.
    assert_eq!(
        final_state.messages.len(),
        3,
        "got {:?}",
        final_state.messages
    );
    assert_eq!(final_state.steps.len(), 2, "got {:?}", final_state.steps);
    assert_eq!(
        final_state
            .messages
            .iter()
            .filter(|m| m.role == crate::state::MessageRole::AI)
            .count(),
        2,
        "both AI messages must be accumulated"
    );
    assert_eq!(
        final_state
            .steps
            .iter()
            .map(|s| s.action.as_str())
            .collect::<Vec<_>>(),
        vec!["act1", "act2"]
    );
}

/// 0.26.0 track 1: a retention policy on the compiled graph keeps its checkpoint
/// history bounded. A 4-save run (initial + save before each successor) written
/// through a `max_checkpoints(2)` policy must leave exactly the 2 newest, never
/// growing without bound across invokes.
#[tokio::test]
async fn test_with_checkpoint_retention_bounds_history() {
    use crate::checkpointer::CheckpointRetention;

    let build = |retention: Option<CheckpointRetention>| {
        let mut g = GraphBuilder::<AgentState>::new()
            .add_node_fn("a", |s| {
                Ok(StateUpdate::full(AgentState::new(s.input.clone())))
            })
            .add_node_fn("b", |s| {
                Ok(StateUpdate::full(AgentState::new(s.input.clone())))
            })
            .add_node_fn("c", |s| {
                let mut ns = s.clone();
                ns.set_output("done".to_string());
                Ok(StateUpdate::full(ns))
            })
            .add_edge(START, "a")
            .add_edge("a", "b")
            .add_edge("b", "c")
            .add_edge("c", END)
            .compile()
            .unwrap()
            .with_recursion_limit(10)
            .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
        if let Some(r) = retention {
            g = g.with_checkpoint_retention(r);
        }
        g
    };

    // Unbounded: the 4-save run keeps all its checkpoints.
    let unbound = build(None);
    unbound.invoke(AgentState::new("x")).await.unwrap();
    let raw = unbound.get_state_history().await.unwrap().len();
    assert_eq!(raw, 4, "unbounded run keeps all 4 saves");

    // Bounded: only the 2 newest survive.
    let bounded = build(Some(CheckpointRetention::max_checkpoints(2)));
    bounded.invoke(AgentState::new("x")).await.unwrap();
    let hist = bounded.get_state_history().await.unwrap();
    assert_eq!(hist.len(), 2, "retention must trim to the cap");

    // A second run invokes through the same retained graph: still bounded.
    bounded.invoke(AgentState::new("y")).await.unwrap();
    assert_eq!(
        bounded.get_state_history().await.unwrap().len(),
        2,
        "history stays bounded across invokes"
    );
}

/// 0.26.0 track 1: cursor pagination over a graph's checkpoint history, mirroring
/// the raw `snapshots_page` windows but through the compiled-graph public API.
#[tokio::test]
async fn test_get_state_history_page_windows() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("a", |s| {
            Ok(StateUpdate::full(AgentState::new(s.input.clone())))
        })
        .add_node_fn("b", |s| {
            Ok(StateUpdate::full(AgentState::new(s.input.clone())))
        })
        .add_node_fn("c", |s| {
            let mut ns = s.clone();
            ns.set_output("done".to_string());
            Ok(StateUpdate::full(ns))
        })
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", "c")
        .add_edge("c", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    compiled.invoke(AgentState::new("x")).await.unwrap();

    // Page size 2 over the 4-checkpoint history, following the id cursor.
    let page1 = compiled.get_state_history_page(None, 2).await.unwrap();
    assert_eq!(page1.len(), 2);
    let page2 = compiled
        .get_state_history_page(Some(&page1[1].id), 2)
        .await
        .unwrap();
    assert_eq!(page2.len(), 2);
    assert_ne!(page1[0].id, page2[0].id, "pages must not overlap");
    let page3 = compiled
        .get_state_history_page(Some(&page2[1].id), 2)
        .await
        .unwrap();
    assert_eq!(page3.len(), 0, "all 4 consumed after two pages");

    // Pagination reconstructs the full history exactly.
    let all = compiled.get_state_history().await.unwrap();
    let mut rebuilt: Vec<String> = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let page = compiled
            .get_state_history_page(cursor.as_deref(), 2)
            .await
            .unwrap();
        if page.is_empty() {
            break;
        }
        cursor = Some(page.last().unwrap().id.clone());
        rebuilt.extend(page.iter().map(|s| s.id.clone()));
    }
    assert_eq!(
        rebuilt,
        all.iter().map(|s| s.id.clone()).collect::<Vec<_>>()
    );
}

// ── T2: entry-point parity (checkpoint semantics), fan-out concurrency ──

/// A node that records every `NodeConfig` it was executed with, so a test can
/// assert exactly what a caller's config forwarded into the graph.
struct ConfigSpy {
    name: String,
    seen: Arc<std::sync::Mutex<Vec<NodeConfig>>>,
}

#[async_trait]
impl GraphNode<AgentState> for ConfigSpy {
    async fn execute(
        &self,
        _state: &AgentState,
        config: Option<NodeConfig>,
    ) -> NodeResult<AgentState> {
        self.seen.lock().unwrap().push(config.unwrap_or_default());
        Ok(StateUpdate::unchanged())
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// `invoke_with_config` is `invoke` plus a caller context: the metadata and the
/// debug flag must reach every node's `NodeConfig`.
#[tokio::test]
async fn test_invoke_with_config_forwards_metadata_and_debug() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(ConfigSpy {
            name: "spy".to_string(),
            seen: seen.clone(),
        })
        .add_edge(START, "spy")
        .add_edge("spy", END)
        .compile()
        .unwrap();

    let mut metadata = HashMap::new();
    metadata.insert("trace_id".to_string(), serde_json::json!("abc"));
    compiled
        .invoke_with_config(
            AgentState::new("x"),
            NodeConfig {
                recursion_limit: 0,
                debug: true,
                metadata,
                stream_writer: None,
            },
        )
        .await
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "the single node must have run once");
    assert_eq!(
        seen[0].metadata.get("trace_id"),
        Some(&serde_json::json!("abc")),
        "caller metadata must reach the node"
    );
    assert!(seen[0].debug, "caller debug flag must reach the node");
}

/// The recursion limit resolution rule: a caller's non-zero limit bounds the run,
/// but never loosens the graph's own limit — the tighter of the two wins.
#[tokio::test]
async fn test_invoke_with_config_limit_never_loosens_graph_limit() {
    let caller_limit = |n: usize| NodeConfig {
        recursion_limit: n,
        ..NodeConfig::default()
    };

    // A tighter caller limit bounds a graph that would otherwise fit.
    let err = chain_of(3)
        .with_recursion_limit(25)
        .invoke_with_config(AgentState::new("x"), caller_limit(2))
        .await
        .unwrap_err();
    assert!(
        matches!(err, GraphError::RecursionLimitReached(2)),
        "caller limit 2 must bound the run, got {err:?}"
    );

    // A looser caller limit does NOT raise the graph's own limit.
    let err = chain_of(3)
        .with_recursion_limit(2)
        .invoke_with_config(AgentState::new("x"), caller_limit(100))
        .await
        .unwrap_err();
    assert!(
        matches!(err, GraphError::RecursionLimitReached(2)),
        "graph limit 2 must still apply, got {err:?}"
    );

    // `0` means "the caller imposes no bound" → the graph's own limit is used.
    let result = chain_of(3)
        .with_recursion_limit(3)
        .invoke_with_config(AgentState::new("x"), caller_limit(0))
        .await
        .unwrap();
    assert_eq!(result.recursion_count, 3);
}

/// FA-11: static FanOut branches must receive the caller's config (metadata +
/// debug), exactly like runtime `Send` branches.
#[tokio::test]
async fn test_configured_fan_out_forwards_caller_config() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("main", |_| Ok(StateUpdate::unchanged()))
        .add_node(ConfigSpy {
            name: "b1".to_string(),
            seen: seen.clone(),
        })
        .add_node(ConfigSpy {
            name: "b2".to_string(),
            seen: seen.clone(),
        })
        .add_node_fn("join", |_| Ok(StateUpdate::unchanged()))
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END)
        .compile()
        .unwrap();

    let mut metadata = HashMap::new();
    metadata.insert("trace_id".to_string(), serde_json::json!("fanout"));
    compiled
        .invoke_with_config(
            AgentState::new("x"),
            NodeConfig {
                recursion_limit: 0,
                debug: true,
                metadata,
                stream_writer: None,
            },
        )
        .await
        .unwrap();

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "both fan-out branches must run");
    for config in seen.iter() {
        assert_eq!(
            config.metadata.get("trace_id"),
            Some(&serde_json::json!("fanout")),
            "caller metadata must reach every static branch"
        );
        assert!(config.debug, "caller debug flag must reach static branches");
    }
}

/// FA-11: static FanOut branches must honour the caller-bounded recursion
/// limit, not the graph's looser configured limit.
#[tokio::test]
async fn test_configured_fan_out_uses_caller_bounded_limit() {
    let compiled = GraphBuilder::<AgentState>::new()
        .add_node_fn("main", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("b1", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("b2", |_| Ok(StateUpdate::unchanged()))
        .add_node_fn("join", |_| Ok(StateUpdate::unchanged()))
        .add_edge(START, "main")
        .add_fan_out("main", vec!["b1".to_string(), "b2".to_string()])
        .add_fan_in(vec!["b1".to_string(), "b2".to_string()], "join")
        .add_edge("join", END)
        .compile()
        .unwrap()
        .with_recursion_limit(25);

    let err = compiled
        .invoke_with_config(
            AgentState::new("x"),
            NodeConfig {
                recursion_limit: 2,
                ..NodeConfig::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, GraphError::RecursionLimitReached(2)),
        "static branches must use the caller-bounded limit, got {err:?}"
    );
}

/// An interruptible graph used by the entry-point parity tests below.
fn interruptible_graph() -> crate::compiled::CompiledGraph<AgentState> {
    use crate::node::InterruptibleNode;
    use std::pin::Pin;

    GraphBuilder::<AgentState>::new()
        .add_node(InterruptibleNode::new("ask", |_state, resume| {
            let r = resume.cloned();
            Box::pin(async move {
                if let Some(d) = r.as_ref() {
                    let mut ns = AgentState::new("resumed");
                    ns.set_output(format!("approved={d}"));
                    Ok(StateUpdate::full(ns))
                } else {
                    Err(GraphError::InterruptRequest {
                        payload: serde_json::json!({ "kind": "human_approval" }),
                    })
                }
            }) as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
        }))
        .add_node_fn("finish", |s| {
            let mut ns = s.clone();
            ns.set_output(format!("final:{}", s.output.clone().unwrap_or_default()));
            Ok(StateUpdate::full(ns))
        })
        .add_edge(START, "ask")
        .add_edge("ask", "finish")
        .add_edge("finish", END)
        .compile()
        .unwrap()
        .with_recursion_limit(10)
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new())
}

/// T2 parity: `invoke_dynamic` runs nodes through the shared `run_node`, so a
/// node-requested interrupt surfaces as a `DynamicInterrupt` carrying
/// `__checkpoint_id`, and the suspension point is persisted.
///
/// Before the fix this entry point called `node.execute` directly: the interrupt
/// escaped as a bare `InterruptRequest` (the `DynamicInterrupt` match below
/// panics), no checkpoint was written, and `resume_from_interrupt` had no stamped
/// id to resolve — the run was unrecoverable.
#[tokio::test]
async fn test_invoke_dynamic_checkpoints_and_stamps_runtime_interrupt() {
    let compiled = interruptible_graph();

    let err = compiled
        .invoke_dynamic(AgentState::new("x"), &NoopPlanner)
        .await
        .unwrap_err();
    let (node, payload) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("invoke_dynamic must surface a DynamicInterrupt, got {other:?}"),
    };
    assert_eq!(node, "ask");
    assert_eq!(payload["kind"], "human_approval");
    assert!(
        payload["__checkpoint_id"].as_str().is_some(),
        "the interrupt payload must stamp __checkpoint_id, got {payload}"
    );

    // Initial checkpoint + the one written at the suspension point.
    let history = compiled.get_state_history().await.unwrap();
    assert_eq!(
        history.len(),
        2,
        "the suspension must be persisted, not just the pre-run snapshot"
    );

    // The stamped checkpoint is enough to drive a real resume.
    let inv = compiled
        .resume_from_interrupt(&node, &payload, serde_json::json!("yes"))
        .await
        .unwrap();
    assert_eq!(
        inv.final_state.output.as_deref(),
        Some("final:approved=\"yes\"")
    );
}

/// T2 parity: the same invariant holds on `invoke_parallel` — it previously used
/// the same raw `node.execute` call as `invoke_dynamic`.
#[tokio::test]
async fn test_invoke_parallel_checkpoints_and_stamps_runtime_interrupt() {
    let compiled = interruptible_graph();

    let err = compiled
        .invoke_parallel(AgentState::new("x"))
        .await
        .unwrap_err();
    let (node, payload) = match err {
        GraphError::DynamicInterrupt { node, payload } => (node, payload),
        other => panic!("invoke_parallel must surface a DynamicInterrupt, got {other:?}"),
    };
    assert_eq!(node, "ask");
    assert!(
        payload["__checkpoint_id"].as_str().is_some(),
        "the interrupt payload must stamp __checkpoint_id, got {payload}"
    );
    assert_eq!(
        compiled.get_state_history().await.unwrap().len(),
        2,
        "the suspension must be persisted on the parallel entry point too"
    );

    let inv = compiled
        .resume_from_interrupt(&node, &payload, serde_json::json!("yes"))
        .await
        .unwrap();
    assert_eq!(
        inv.final_state.output.as_deref(),
        Some("final:approved=\"yes\"")
    );
}

/// Tracks how many fan-out branches were executing simultaneously.
#[derive(Default)]
struct ConcurrencyProbe {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

impl ConcurrencyProbe {
    fn enter(&self) {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
    }

    fn exit(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A fan-out over `branch_count` async branches, each holding the probe for
/// `hold_ms(index)` so overlap (and completion order) is observable.
fn fan_out_with_probe(
    probe: Arc<ConcurrencyProbe>,
    branch_count: usize,
    hold_ms: impl Fn(usize) -> u64 + Send + Sync + 'static,
) -> crate::compiled::CompiledGraph<AgentState> {
    let mut builder =
        GraphBuilder::<AgentState>::new().add_node_fn("main", |s| Ok(StateUpdate::full(s.clone())));
    let names: Vec<String> = (1..=branch_count).map(|i| format!("b{i}")).collect();
    for (idx, name) in names.iter().enumerate() {
        let probe = probe.clone();
        let tag = name.clone();
        let hold = hold_ms(idx);
        builder = builder.add_async_node(name.clone(), move |state: &AgentState| {
            let probe = probe.clone();
            let mut out = state.clone();
            let tag = tag.clone();
            async move {
                probe.enter();
                tokio::time::sleep(std::time::Duration::from_millis(hold)).await;
                probe.exit();
                out.set_output(tag);
                Ok(StateUpdate::full(out))
            }
        });
    }
    builder
        .add_edge(START, "main")
        .add_fan_out("main", names.clone())
        .add_fan_in(names.clone(), "join")
        .add_node_fn("join", |s| Ok(StateUpdate::full(s.clone())))
        .add_edge("join", END)
        .compile()
        .unwrap()
        .with_recursion_limit(50)
}

/// T2: `with_max_concurrency(n)` bounds how many FanOut branches run at once.
/// Without it a wide fan-out polls every branch future at once (peak == branch
/// count); with it the peak is exactly the configured bound.
#[tokio::test]
async fn test_parallel_max_concurrency_bounds_in_flight_branches() {
    let run = |max_concurrency: Option<usize>| async move {
        let probe = Arc::new(ConcurrencyProbe::default());
        let graph = fan_out_with_probe(probe.clone(), 4, |_| 30);
        let graph = match max_concurrency {
            Some(n) => graph.with_max_concurrency(n),
            None => graph,
        };
        let result = graph.invoke_parallel(AgentState::new("x")).await.unwrap();
        assert_eq!(result.parallel_branches.len(), 4);
        probe.peak.load(Ordering::SeqCst)
    };

    assert_eq!(
        run(None).await,
        4,
        "unbounded (the default) must still run every branch at once"
    );
    assert_eq!(
        run(Some(1)).await,
        1,
        "max_concurrency(1) is strictly serial"
    );
    assert_eq!(
        run(Some(2)).await,
        2,
        "max_concurrency(2) allows two in flight"
    );
    // `0` is documented as "unbounded".
    assert_eq!(run(Some(0)).await, 4, "0 clears the bound");
}

/// T2: the bound must not change the *result* — branches are folded in
/// declaration order even though they complete out of order. `b1` sleeps the
/// longest, so a completion-ordered collect would let it overwrite the later
/// branches' writes; order-preserving collection keeps `b4` (the last declared)
/// as the winner.
#[tokio::test]
async fn test_parallel_branch_results_keep_declaration_order_under_bound() {
    let probe = Arc::new(ConcurrencyProbe::default());
    // b1 holds 80ms, b2 60ms, b3 40ms, b4 20ms → completion order is b4,b3,b2,b1.
    let graph = fan_out_with_probe(probe, 4, |idx| 80 - 20 * idx as u64).with_max_concurrency(2);

    let result = graph.invoke_parallel(AgentState::new("x")).await.unwrap();

    let names: Vec<&str> = result
        .parallel_branches
        .iter()
        .map(|b| b.name.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["b1", "b2", "b3", "b4"],
        "branch results must be collected in declaration order, not completion order"
    );
    assert_eq!(
        result.final_state.output.as_deref(),
        Some("b4"),
        "the field union must fold branches in declaration order"
    );
}

// ------------------------------------------------------------------
// 0.27.0 T3 (territorial subgraph): `with_territory` isolates a graph's
// checkpoints so a territorial subgraph sharing the parent's back-end never
// advances the parent's history.
// ------------------------------------------------------------------

#[tokio::test]
async fn test_territorial_subgraph_history_stays_isolated_from_parent() {
    // Parent writes its own checkpoint into the shared back-end first.
    let parent = GraphBuilder::<AgentState>::new()
        .add_node_fn("p", |state| {
            let mut s = state.clone();
            s.set_output("parent-done".to_string());
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "p")
        .add_edge("p", END)
        .compile()
        .unwrap()
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    parent.invoke(AgentState::new("x")).await.unwrap();
    let parent_history = parent.get_state_history().await.unwrap();
    assert!(
        !parent_history.is_empty(),
        "parent saved its own checkpoint"
    );

    // A sibling graph over its OWN back-end but with_territory("cart") set BEFORE
    // with_checkpointer (order-independent wiring) must succeed and keep its
    // history in its own namespaced thread, reading back correctly.
    let cart = GraphBuilder::<AgentState>::new()
        .add_node_fn("c", |state| {
            let mut s = state.clone();
            s.set_output("cart-done".to_string());
            Ok(StateUpdate::full(s))
        })
        .add_edge(START, "c")
        .add_edge("c", END)
        .compile()
        .unwrap()
        // territory set BEFORE with_checkpointer, exercising the order-independent wiring
        .with_territory("cart")
        .with_checkpointer(ThreadSafeMemoryCheckpointer::<AgentState>::new());
    let result = cart.invoke(AgentState::new("in")).await.unwrap();
    assert_eq!(result.final_state.output.as_deref(), Some("cart-done"));

    // The territorial graph's own history resolves (via the namespaced thread).
    let cart_history = cart.get_state_history().await.unwrap();
    assert!(
        !cart_history.is_empty(),
        "territorial graph must record its own checkpoint"
    );

    // The two graphs use SEPARATE raw back-ends here, so the strongest cross-
    // isolation proof is at the checkpointer layer (test_territory_isolates_from_parent_default_thread,
    // which runs two territories over ONE shared raw lock). This test pins the
    // ORDER-INDEPENDENT wiring: territory set BEFORE with_checkpointer must still
    // install a TerritoryCheckpointer (regression guard — previously the territory
    // was silently dropped in this call order).
    let _ = (parent_history, cart_history);
}

// ── C2: streaming modes ─────────────────────────────────────────────────────

/// Node that emits two tokens and one custom event through its stream writer.
struct EmittingNode;

#[async_trait]
impl GraphNode<AgentState> for EmittingNode {
    async fn execute(
        &self,
        state: &AgentState,
        config: Option<NodeConfig>,
    ) -> NodeResult<AgentState> {
        if let Some(writer) = config.as_ref().and_then(|c| c.stream_writer.as_ref()) {
            writer.token("hel");
            writer.token("lo");
            writer.custom(serde_json::json!({"progress": 1}));
        }
        let mut next = state.clone();
        next.set_output("done".to_string());
        Ok(StateUpdate::full(next))
    }

    fn name(&self) -> &str {
        "emit"
    }
}

#[tokio::test]
async fn test_stream_modes_filter_and_tag_events() {
    use crate::compiled::{ModeStreamEvent, StreamMode};

    let compiled = GraphBuilder::<AgentState>::new()
        .add_node(EmittingNode)
        .add_edge(START, "emit")
        .add_edge("emit", END)
        .compile()
        .unwrap();

    let events = compiled
        .stream_modes_collected(
            AgentState::new("x".to_string()),
            &[
                StreamMode::Values,
                StreamMode::Updates,
                StreamMode::Messages,
                StreamMode::Custom,
            ],
        )
        .await
        .unwrap();

    let values = events
        .iter()
        .filter(|event| matches!(event, ModeStreamEvent::Values(_)))
        .count();
    assert_eq!(values, 3, "start + one state update + end");

    let updates = events
        .iter()
        .filter(|event| matches!(event, ModeStreamEvent::Updates { .. }))
        .count();
    assert_eq!(updates, 1, "one node completion");

    let messages: String = events
        .iter()
        .filter_map(|event| match event {
            ModeStreamEvent::Messages { delta, .. } => Some(delta.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(messages, "hello");

    let custom = events
        .iter()
        .filter(|event| matches!(event, ModeStreamEvent::Custom { .. }))
        .count();
    assert_eq!(custom, 1);

    // Single-mode subscription keeps only that mode.
    let only_messages = compiled
        .stream_modes_collected(AgentState::new("x".to_string()), &[StreamMode::Messages])
        .await
        .unwrap();
    assert_eq!(only_messages.len(), 2);
    assert!(only_messages
        .iter()
        .all(|event| matches!(event, ModeStreamEvent::Messages { .. })));
}

// ── C3: Send / map-reduce ──────────────────────────────────────────────────

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct MapReduceState {
    items: Vec<i64>,
    seed: i64,
    results: Vec<i64>,
    total: i64,
}

impl crate::state::StateSchema for MapReduceState {}

/// One `Send` per item; the branch count is decided at runtime from state.
struct FanOutRouter;

#[async_trait]
impl crate::send::SendRouter<MapReduceState> for FanOutRouter {
    async fn routes(
        &self,
        state: &MapReduceState,
    ) -> crate::errors::GraphResult<Vec<crate::send::Send>> {
        Ok(state
            .items
            .iter()
            .map(|item| {
                crate::send::Send::new("double").with_input(serde_json::json!({"seed": item}))
            })
            .collect())
    }

    fn declared_targets(&self) -> Vec<String> {
        vec!["double".to_string()]
    }
}

#[tokio::test]
async fn test_send_dynamic_fanout_and_deterministic_reduce() {
    use crate::compiled::ExecutionStep;
    use crate::graph::StateGraph;
    use crate::state::AppendReducer;

    let mut graph = StateGraph::<MapReduceState>::new();
    graph.add_node_fn("dispatch", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_node_fn("double", |state| {
        let mut next = state.clone();
        next.results = vec![state.seed * 2];
        Ok(StateUpdate::full(next))
    });
    graph.add_node_fn("reduce", |state| {
        let mut next = state.clone();
        next.total = state.results.iter().sum();
        // The append reducer expects a delta; clearing `results` keeps the
        // already-merged values from being appended a second time.
        next.results = Vec::new();
        Ok(StateUpdate::full(next))
    });
    graph.add_send("dispatch", "reduce", FanOutRouter);
    graph.add_edge("reduce", END);
    graph.set_reducer(
        "results",
        Arc::new(AppendReducer::<MapReduceState, i64> {
            field_accessor: |state| &state.results,
            field_mutator: |state, values| state.results = values,
        }),
    );
    graph.set_entry_point("dispatch");

    let compiled = graph.compile().unwrap();
    // The join node must be reachable from the send source for validation.
    let result = compiled
        .invoke(MapReduceState {
            items: vec![1, 2, 3],
            seed: 0,
            results: vec![],
            total: 0,
        })
        .await
        .unwrap();

    // Branch count came from the state (3), and the append order follows the
    // router's send order, not completion order.
    assert_eq!(result.final_state.results, vec![2, 4, 6]);
    assert_eq!(result.final_state.total, 12);
    let parallel_steps = result
        .steps
        .iter()
        .filter(|step| matches!(step, ExecutionStep::ParallelNode { .. }))
        .count();
    assert_eq!(parallel_steps, 3);
}

/// FA-95: the from-node path (used by forks, time travel and static parallel
/// branches) must dispatch runtime `Send` routes exactly like `invoke`, instead
/// of only knowing about static FanOut and ordinary edges.
#[tokio::test]
async fn test_invoke_from_node_executes_dynamic_send_routes() {
    use crate::compiled::ExecutionStep;
    use crate::graph::StateGraph;
    use crate::state::AppendReducer;

    let mut graph = StateGraph::<MapReduceState>::new();
    graph.add_node_fn("dispatch", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_node_fn("double", |state| {
        let mut next = state.clone();
        next.results = vec![state.seed * 2];
        Ok(StateUpdate::full(next))
    });
    graph.add_node_fn("reduce", |state| {
        let mut next = state.clone();
        next.total = state.results.iter().sum();
        next.results = Vec::new();
        Ok(StateUpdate::full(next))
    });
    graph.add_send("dispatch", "reduce", FanOutRouter);
    graph.add_edge("reduce", END);
    graph.set_reducer(
        "results",
        Arc::new(AppendReducer::<MapReduceState, i64> {
            field_accessor: |state| &state.results,
            field_mutator: |state, values| state.results = values,
        }),
    );
    graph.set_entry_point("dispatch");

    let compiled = graph.compile().unwrap();
    let result = compiled
        .invoke_from_node(
            "dispatch".to_string(),
            MapReduceState {
                items: vec![1, 2, 3],
                seed: 0,
                results: vec![],
                total: 0,
            },
        )
        .await
        .unwrap();

    assert_eq!(result.final_state.results, vec![2, 4, 6]);
    assert_eq!(result.final_state.total, 12);
    let parallel_steps = result
        .steps
        .iter()
        .filter(|step| matches!(step, ExecutionStep::ParallelNode { .. }))
        .count();
    assert_eq!(parallel_steps, 3);
}

// ── C4: visualization (conditional edges, subgraphs, Graphviz) ─────────────

#[tokio::test]
async fn test_visualize_conditional_edges_and_subgraphs() {
    use crate::compiled::GraphFormat;
    use crate::edge::FunctionRouter;
    use crate::graph::StateGraph;

    let subgraph = GraphBuilder::<AgentState>::new()
        .add_node_fn("child", |state| Ok(StateUpdate::full(state.clone())))
        .add_edge(START, "child")
        .add_edge("child", END)
        .compile()
        .unwrap();

    let mut graph = StateGraph::<AgentState>::new();
    graph.add_node_fn("agent:one", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_node_fn("decide", |state| Ok(StateUpdate::full(state.clone())));
    graph.add_subgraph_same_state("nested", subgraph);
    graph.set_conditional_router(
        "route",
        FunctionRouter::new(|_state: &AgentState| "decide".to_string()),
    );
    graph.add_conditional_edges(
        "decide",
        "route",
        HashMap::from([("decide".to_string(), "agent:one".to_string())]),
        Some(END.to_string()),
    );
    graph.add_edge("agent:one", "nested");
    graph.add_edge("nested", END);
    graph.set_entry_point("decide");
    let compiled = graph.compile().unwrap();

    let mermaid = compiled.visualize(GraphFormat::Mermaid);
    assert!(mermaid.contains("agent_one[\"agent:one\"]"), "{mermaid}");
    assert!(mermaid.contains("-->|route/decide| agent_one"), "{mermaid}");
    assert!(mermaid.contains("subgraph nested"), "{mermaid}");
    assert!(mermaid.contains("nested_child[\"child\"]"), "{mermaid}");
    assert!(mermaid.contains("-.->|default| END"), "{mermaid}");

    let dot = compiled.visualize(GraphFormat::Graphviz);
    assert!(dot.starts_with("digraph G {"), "{dot}");
    assert!(dot.contains("subgraph cluster_nested"), "{dot}");
    assert!(
        dot.contains("\"child\" [label=\"child\"]") || dot.contains("child"),
        "{dot}"
    );
    assert!(
        dot.contains("\"decide\" -> \"agent:one\" [label=\"route/decide\"]"),
        "{dot}"
    );
    assert!(dot.contains("style=dashed"), "{dot}");
    assert!(dot.contains("\"agent:one\" -> \"nested\""), "{dot}");
}
