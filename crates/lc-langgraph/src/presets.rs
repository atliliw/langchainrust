//! Prebuilt agent graphs (C1): ReAct, Supervisor, and Swarm as `StateGraph`s.
//!
//! These are thin graph *assemblies*, not a second agent runtime: every preset
//! is a plain [`CompiledGraph`] made of ordinary nodes,
//! conditional edges, and (for supervisor/swarm) one node per peer. They are
//! therefore inspectable, checkpointable, and composable like hand-built graphs.
//!
//! All three keep their model and tool dependencies behind small traits, so the
//! graph itself is offline-testable and provider-agnostic.
//!
//! - [`create_react_agent`] — reason → tool → observe → reason until `Finish`.
//! - [`create_supervisor`] — one router assigns objectives to named workers.
//! - [`create_swarm`] — peers hand control to each other without a router.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::compiled::CompiledGraph;
use crate::edge::FunctionRouter;
use crate::errors::{GraphError, GraphResult};
use crate::graph::{StateGraph, END};
use crate::state::{StateSchema, StateUpdate};

// ── ReAct ──────────────────────────────────────────────────────────────────

/// One pending tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactToolCall {
    /// Tool name.
    pub tool: String,
    /// Tool input.
    pub input: String,
}

/// State of a [`create_react_agent`] graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReactPresetState {
    /// What the agent is trying to do.
    pub objective: String,
    /// Human-readable trace: model actions and tool observations.
    pub scratchpad: Vec<String>,
    /// Tool call the `tools` node should run next.
    pub pending_tool: Option<ReactToolCall>,
    /// Final answer; set by `Finish`.
    pub answer: Option<String>,
    /// Tool rounds consumed.
    pub iterations: usize,
}

impl ReactPresetState {
    /// Starts a run with an objective and an empty scratchpad.
    pub fn new(objective: impl Into<String>) -> Self {
        Self {
            objective: objective.into(),
            scratchpad: Vec::new(),
            pending_tool: None,
            answer: None,
            iterations: 0,
        }
    }
}

impl StateSchema for ReactPresetState {}

/// What the model wants to do next.
#[derive(Debug, Clone, PartialEq)]
pub enum ReactDecision {
    /// Call a tool.
    Call {
        /// Tool name.
        tool: String,
        /// Tool input.
        input: String,
    },
    /// Stop with an answer.
    Finish {
        /// Final answer.
        answer: String,
    },
}

/// Model step for [`create_react_agent`].
#[async_trait]
pub trait ReactDecider: std::marker::Send + Sync {
    /// Decides the next action from the current scratchpad.
    async fn decide(&self, state: &ReactPresetState) -> GraphResult<ReactDecision>;
}

/// Tool available to a ReAct preset.
#[async_trait]
pub trait ReactTool: std::marker::Send + Sync {
    /// Runs the tool.
    async fn call(&self, input: &str) -> GraphResult<String>;
}

/// ReAct preset limits.
#[derive(Debug, Clone, Copy)]
pub struct ReactPresetConfig {
    /// Maximum tool rounds before the graph stops (at least 1).
    pub max_iterations: usize,
}

impl ReactPresetConfig {
    /// Creates a config, clamping to at least one round.
    pub fn new(max_iterations: usize) -> Self {
        Self {
            max_iterations: max_iterations.max(1),
        }
    }
}

impl Default for ReactPresetConfig {
    fn default() -> Self {
        Self::new(8)
    }
}

/// Builds a ReAct agent graph: `agent → tools → agent → … → END`.
///
/// Tool errors are fed back to the model as an observation instead of aborting
/// the run, matching `AgentExecutor` behavior; an unknown tool name is reported
/// the same way. The model itself failing aborts the run.
pub fn create_react_agent(
    decider: Arc<dyn ReactDecider>,
    tools: HashMap<String, Arc<dyn ReactTool>>,
    config: ReactPresetConfig,
) -> GraphResult<CompiledGraph<ReactPresetState>> {
    let max_iterations = config.max_iterations.max(1);
    let mut graph = StateGraph::<ReactPresetState>::new();

    let agent_decider = decider;
    graph.add_async_node("agent", move |state: &ReactPresetState| {
        let decider = agent_decider.clone();
        let mut next = state.clone();
        async move {
            match decider.decide(&next).await? {
                ReactDecision::Call { tool, input } => {
                    if next.iterations >= max_iterations {
                        next.pending_tool = None;
                        next.answer = Some("Reached the maximum number of iterations.".to_string());
                    } else {
                        next.scratchpad.push(format!("Action: {tool} [{input}]"));
                        next.pending_tool = Some(ReactToolCall { tool, input });
                        next.iterations += 1;
                    }
                }
                ReactDecision::Finish { answer } => {
                    next.pending_tool = None;
                    next.answer = Some(answer);
                }
            }
            Ok(StateUpdate::full(next))
        }
    });

    let tool_node_tools = tools;
    graph.add_async_node("tools", move |state: &ReactPresetState| {
        let tools = tool_node_tools.clone();
        let mut next = state.clone();
        async move {
            if let Some(call) = next.pending_tool.take() {
                let observation = match tools.get(&call.tool) {
                    Some(tool) => match tool.call(&call.input).await {
                        Ok(output) => output,
                        Err(error) => format!("error: {error}"),
                    },
                    None => format!("error: unknown tool '{}'", call.tool),
                };
                next.scratchpad
                    .push(format!("Observation({}): {observation}", call.tool));
            }
            Ok(StateUpdate::full(next))
        }
    });

    graph.set_conditional_router(
        "react_route",
        FunctionRouter::new(|state: &ReactPresetState| {
            if state.pending_tool.is_some() {
                "tools".to_string()
            } else {
                "finish".to_string()
            }
        }),
    );
    graph.add_conditional_edges(
        "agent",
        "react_route",
        HashMap::from([
            ("tools".to_string(), "tools".to_string()),
            ("finish".to_string(), END.to_string()),
        ]),
        Some(END.to_string()),
    );
    graph.add_edge("tools", "agent");
    graph.set_entry_point("agent");

    Ok(graph
        .compile()?
        .with_recursion_limit(max_iterations.saturating_mul(2).saturating_add(4)))
}

// ── Supervisor ─────────────────────────────────────────────────────────────

/// State of a [`create_supervisor`] graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupervisorPresetState {
    /// Shared objective.
    pub objective: String,
    /// Shared scratchpad: assignments and worker outputs.
    pub scratchpad: Vec<String>,
    /// Worker selected for the next step.
    pub pending_worker: Option<String>,
    /// Instruction handed to that worker.
    pub pending_instruction: Option<String>,
    /// Final answer; set by the router.
    pub answer: Option<String>,
    /// Worker assignments consumed.
    pub rounds: usize,
}

impl SupervisorPresetState {
    /// Starts a run with an objective.
    pub fn new(objective: impl Into<String>) -> Self {
        Self {
            objective: objective.into(),
            scratchpad: Vec::new(),
            pending_worker: None,
            pending_instruction: None,
            answer: None,
            rounds: 0,
        }
    }
}

impl StateSchema for SupervisorPresetState {}

/// Router decision.
#[derive(Debug, Clone, PartialEq)]
pub enum SupervisorRoute {
    /// Assign an instruction to a named worker.
    Worker {
        /// Worker name.
        name: String,
        /// Instruction for the worker.
        instruction: String,
    },
    /// Stop with the final answer.
    Finish {
        /// Final answer.
        answer: String,
    },
}

/// Supervisor model.
#[async_trait]
pub trait SupervisorDecider: std::marker::Send + Sync {
    /// Picks the next worker (or finishes). `workers` is sorted.
    async fn route(
        &self,
        state: &SupervisorPresetState,
        workers: &[String],
    ) -> GraphResult<SupervisorRoute>;
}

/// Named worker.
#[async_trait]
pub trait SupervisorWorker: std::marker::Send + Sync {
    /// Runs one assignment and returns its output.
    async fn run(&self, instruction: &str, scratchpad: &[String]) -> GraphResult<String>;
}

/// Supervisor preset limits.
#[derive(Debug, Clone, Copy)]
pub struct SupervisorPresetConfig {
    /// Maximum worker assignments (at least 1).
    pub max_rounds: usize,
}

impl SupervisorPresetConfig {
    /// Creates a config, clamping to at least one round.
    pub fn new(max_rounds: usize) -> Self {
        Self {
            max_rounds: max_rounds.max(1),
        }
    }
}

impl Default for SupervisorPresetConfig {
    fn default() -> Self {
        Self::new(8)
    }
}

/// Builds a supervisor graph: `supervisor → worker → supervisor → … → END`.
///
/// An empty worker map, or a worker named `supervisor`, is rejected at build
/// time. Routing to an unknown worker is a [`GraphError::RoutingError`].
pub fn create_supervisor(
    decider: Arc<dyn SupervisorDecider>,
    workers: HashMap<String, Arc<dyn SupervisorWorker>>,
    config: SupervisorPresetConfig,
) -> GraphResult<CompiledGraph<SupervisorPresetState>> {
    if workers.is_empty() {
        return Err(GraphError::ValidationError(
            "create_supervisor requires at least one worker".to_string(),
        ));
    }
    if workers.contains_key("supervisor") {
        return Err(GraphError::ValidationError(
            "worker name 'supervisor' is reserved".to_string(),
        ));
    }

    let max_rounds = config.max_rounds.max(1);
    let worker_names: Vec<String> = {
        let mut names: Vec<String> = workers.keys().cloned().collect();
        names.sort();
        names
    };

    let mut graph = StateGraph::<SupervisorPresetState>::new();

    let known_workers = worker_names.clone();
    graph.add_async_node("supervisor", move |state: &SupervisorPresetState| {
        let decider = decider.clone();
        let names = known_workers.clone();
        let mut next = state.clone();
        async move {
            if next.rounds >= max_rounds {
                next.pending_worker = None;
                next.pending_instruction = None;
                next.answer = Some(format!(
                    "Reached the maximum number of rounds ({max_rounds})."
                ));
                return Ok(StateUpdate::full(next));
            }
            match decider.route(&next, &names).await? {
                SupervisorRoute::Worker { name, instruction } => {
                    if !names.contains(&name) {
                        return Err(GraphError::RoutingError(format!(
                            "unknown supervisor worker '{name}'"
                        )));
                    }
                    next.scratchpad
                        .push(format!("Supervisor → {name}: {instruction}"));
                    next.pending_worker = Some(name);
                    next.pending_instruction = Some(instruction);
                    next.rounds += 1;
                }
                SupervisorRoute::Finish { answer } => {
                    next.pending_worker = None;
                    next.pending_instruction = None;
                    next.answer = Some(answer);
                }
            }
            Ok(StateUpdate::full(next))
        }
    });

    let mut targets = HashMap::new();
    for name in &worker_names {
        let worker = workers
            .get(name)
            .expect("worker name came from the map")
            .clone();
        let node_name = name.clone();
        let worker_name = name.clone();
        graph.add_async_node(name.clone(), move |state: &SupervisorPresetState| {
            let worker = worker.clone();
            let mut next = state.clone();
            let worker_name = worker_name.clone();
            async move {
                let instruction = next.pending_instruction.take().unwrap_or_default();
                let output = worker.run(&instruction, &next.scratchpad).await?;
                next.scratchpad.push(format!("{worker_name}: {output}"));
                next.pending_worker = None;
                Ok(StateUpdate::full(next))
            }
        });
        targets.insert(name.clone(), node_name);
    }
    targets.insert("finish".to_string(), END.to_string());

    graph.set_conditional_router(
        "supervisor_route",
        FunctionRouter::new(|state: &SupervisorPresetState| {
            if state.pending_worker.is_some() && state.answer.is_none() {
                state.pending_worker.clone().unwrap_or_default()
            } else {
                "finish".to_string()
            }
        }),
    );
    graph.add_conditional_edges(
        "supervisor",
        "supervisor_route",
        targets,
        Some(END.to_string()),
    );
    for name in &worker_names {
        graph.add_edge(name.clone(), "supervisor");
    }
    graph.set_entry_point("supervisor");

    Ok(graph
        .compile()?
        .with_recursion_limit(max_rounds.saturating_mul(2).saturating_add(4)))
}

// ── Swarm ──────────────────────────────────────────────────────────────────

/// State of a [`create_swarm`] graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmPresetState {
    /// Shared objective.
    pub objective: String,
    /// Shared scratchpad.
    pub scratchpad: Vec<String>,
    /// Agent currently acting.
    pub current: String,
    /// Agent selected for the next turn.
    pub pending_handoff: Option<String>,
    /// Final answer; set when an agent finishes.
    pub answer: Option<String>,
    /// Handoffs consumed.
    pub handoffs: usize,
}

impl SwarmPresetState {
    /// Starts a run at `entry`.
    pub fn new(objective: impl Into<String>, entry: impl Into<String>) -> Self {
        Self {
            objective: objective.into(),
            scratchpad: Vec::new(),
            current: entry.into(),
            pending_handoff: None,
            answer: None,
            handoffs: 0,
        }
    }
}

impl StateSchema for SwarmPresetState {}

/// What a swarm peer decided.
#[derive(Debug, Clone, PartialEq)]
pub enum SwarmPresetDecision {
    /// Hand control to another peer.
    Handoff {
        /// Target peer.
        to: String,
        /// Message for that peer.
        message: String,
    },
    /// Stop with an answer.
    Finish {
        /// Final answer.
        answer: String,
    },
}

/// One swarm peer.
#[async_trait]
pub trait SwarmPresetAgent: std::marker::Send + Sync {
    /// Acts on the current state.
    async fn act(&self, state: &SwarmPresetState) -> GraphResult<SwarmPresetDecision>;
}

/// Swarm preset configuration.
#[derive(Debug, Clone)]
pub struct SwarmPresetConfig {
    /// Agent that receives the objective first.
    pub entry: String,
    /// Maximum handoffs before the graph stops (at least 1).
    pub max_handoffs: usize,
}

impl SwarmPresetConfig {
    /// Creates a config, clamping to at least one handoff.
    pub fn new(entry: impl Into<String>, max_handoffs: usize) -> Self {
        Self {
            entry: entry.into(),
            max_handoffs: max_handoffs.max(1),
        }
    }
}

/// Builds a swarm graph: one node per peer, each able to route to any peer or
/// `END`.
///
/// A missing entry, an empty agent map, or reserved names (`__start__`,
/// `__end__`) are rejected at build time; an unknown handoff target is a
/// [`GraphError::RoutingError`].
pub fn create_swarm(
    agents: HashMap<String, Arc<dyn SwarmPresetAgent>>,
    config: SwarmPresetConfig,
) -> GraphResult<CompiledGraph<SwarmPresetState>> {
    if agents.is_empty() {
        return Err(GraphError::ValidationError(
            "create_swarm requires at least one agent".to_string(),
        ));
    }
    if !agents.contains_key(&config.entry) {
        return Err(GraphError::ValidationError(format!(
            "swarm entry '{}' not found",
            config.entry
        )));
    }
    for name in agents.keys() {
        if name == crate::START || name == END {
            return Err(GraphError::ValidationError(format!(
                "agent name '{name}' is reserved"
            )));
        }
    }

    let max_handoffs = config.max_handoffs.max(1);
    let mut graph = StateGraph::<SwarmPresetState>::new();
    let names: Vec<String> = {
        let mut names: Vec<String> = agents.keys().cloned().collect();
        names.sort();
        names
    };

    let mut targets = HashMap::new();
    for name in &names {
        targets.insert(name.clone(), name.clone());
    }
    targets.insert("finish".to_string(), END.to_string());

    for (name, agent) in &agents {
        let agent = agent.clone();
        let node_name = name.clone();
        let known = names.clone();
        let node_label = node_name.clone();
        graph.add_async_node(node_name.clone(), move |state: &SwarmPresetState| {
            let agent = agent.clone();
            let known = known.clone();
            let node_label = node_label.clone();
            let mut next = state.clone();
            async move {
                match agent.act(&next).await? {
                    SwarmPresetDecision::Handoff { to, message } => {
                        if !known.contains(&to) {
                            return Err(GraphError::RoutingError(format!(
                                "unknown swarm handoff target '{to}'"
                            )));
                        }
                        if next.handoffs >= max_handoffs {
                            next.pending_handoff = None;
                            next.answer = Some(format!(
                                "Reached the maximum number of handoffs ({max_handoffs})."
                            ));
                        } else {
                            next.scratchpad
                                .push(format!("{node_label} → {to}: {message}"));
                            next.pending_handoff = Some(to.clone());
                            next.current = to;
                            next.handoffs += 1;
                        }
                    }
                    SwarmPresetDecision::Finish { answer } => {
                        next.pending_handoff = None;
                        next.answer = Some(answer);
                    }
                }
                Ok(StateUpdate::full(next))
            }
        });

        let router_name = format!("swarm_route_{node_name}");
        graph.set_conditional_router(
            router_name.clone(),
            FunctionRouter::new(|state: &SwarmPresetState| {
                if state.answer.is_some() {
                    "finish".to_string()
                } else {
                    state
                        .pending_handoff
                        .clone()
                        .unwrap_or_else(|| "finish".to_string())
                }
            }),
        );
        graph.add_conditional_edges(
            node_name,
            router_name,
            targets.clone(),
            Some(END.to_string()),
        );
    }

    graph.set_entry_point(config.entry);
    Ok(graph
        .compile()?
        .with_recursion_limit(max_handoffs.saturating_mul(2).saturating_add(4)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // ── ReAct mocks ──

    struct ScriptedDecider {
        decisions: Mutex<Vec<ReactDecision>>,
    }

    impl ScriptedDecider {
        fn new(decisions: Vec<ReactDecision>) -> Arc<Self> {
            Arc::new(Self {
                decisions: Mutex::new(decisions.into_iter().rev().collect()),
            })
        }
    }

    #[async_trait]
    impl ReactDecider for ScriptedDecider {
        async fn decide(&self, _state: &ReactPresetState) -> GraphResult<ReactDecision> {
            self.decisions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .ok_or_else(|| GraphError::ExecutionError("decisions exhausted".to_string()))
        }
    }

    struct FixedTool {
        output: String,
        calls: Mutex<Vec<String>>,
    }

    impl FixedTool {
        fn new(output: &str) -> Arc<Self> {
            Arc::new(Self {
                output: output.to_string(),
                calls: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl ReactTool for FixedTool {
        async fn call(&self, input: &str) -> GraphResult<String> {
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(input.to_string());
            Ok(self.output.clone())
        }
    }

    #[tokio::test]
    async fn react_preset_runs_tool_then_finishes() {
        let decider = ScriptedDecider::new(vec![
            ReactDecision::Call {
                tool: "calc".to_string(),
                input: "2+2".to_string(),
            },
            ReactDecision::Finish {
                answer: "4".to_string(),
            },
        ]);
        let tool = FixedTool::new("4");
        let graph = create_react_agent(
            decider,
            HashMap::from([("calc".to_string(), tool.clone() as Arc<dyn ReactTool>)]),
            ReactPresetConfig::new(4),
        )
        .unwrap();

        let result = graph
            .invoke(ReactPresetState::new("what is 2+2"))
            .await
            .unwrap();
        assert_eq!(result.final_state.answer.as_deref(), Some("4"));
        assert_eq!(result.final_state.iterations, 1);
        assert_eq!(
            result.final_state.scratchpad,
            vec!["Action: calc [2+2]", "Observation(calc): 4"]
        );
        assert_eq!(tool.calls.lock().unwrap().as_slice(), ["2+2"]);
    }

    #[tokio::test]
    async fn react_preset_stops_at_max_iterations() {
        let decider = ScriptedDecider::new(vec![
            ReactDecision::Call {
                tool: "calc".to_string(),
                input: "1".to_string(),
            },
            ReactDecision::Call {
                tool: "calc".to_string(),
                input: "2".to_string(),
            },
            ReactDecision::Call {
                tool: "calc".to_string(),
                input: "3".to_string(),
            },
        ]);
        let graph = create_react_agent(
            decider,
            HashMap::from([(
                "calc".to_string(),
                FixedTool::new("ok") as Arc<dyn ReactTool>,
            )]),
            ReactPresetConfig::new(2),
        )
        .unwrap();

        let result = graph.invoke(ReactPresetState::new("loop")).await.unwrap();
        assert_eq!(result.final_state.iterations, 2);
        assert_eq!(
            result.final_state.answer.as_deref(),
            Some("Reached the maximum number of iterations.")
        );
    }

    #[tokio::test]
    async fn react_preset_feeds_unknown_tool_back_as_observation() {
        let decider = ScriptedDecider::new(vec![
            ReactDecision::Call {
                tool: "missing".to_string(),
                input: "x".to_string(),
            },
            ReactDecision::Finish {
                answer: "done".to_string(),
            },
        ]);
        let graph =
            create_react_agent(decider, HashMap::new(), ReactPresetConfig::default()).unwrap();

        let result = graph.invoke(ReactPresetState::new("goal")).await.unwrap();
        assert!(result
            .final_state
            .scratchpad
            .iter()
            .any(|line| line.contains("unknown tool 'missing'")));
        assert_eq!(result.final_state.answer.as_deref(), Some("done"));
    }

    // ── Supervisor mocks ──

    struct ScriptedRouter {
        routes: Mutex<Vec<SupervisorRoute>>,
    }

    impl ScriptedRouter {
        fn new(routes: Vec<SupervisorRoute>) -> Arc<Self> {
            Arc::new(Self {
                routes: Mutex::new(routes.into_iter().rev().collect()),
            })
        }
    }

    #[async_trait]
    impl SupervisorDecider for ScriptedRouter {
        async fn route(
            &self,
            _state: &SupervisorPresetState,
            _workers: &[String],
        ) -> GraphResult<SupervisorRoute> {
            self.routes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .ok_or_else(|| GraphError::ExecutionError("routes exhausted".to_string()))
        }
    }

    struct EchoWorker;

    #[async_trait]
    impl SupervisorWorker for EchoWorker {
        async fn run(&self, instruction: &str, _scratchpad: &[String]) -> GraphResult<String> {
            Ok(format!("handled: {instruction}"))
        }
    }

    #[tokio::test]
    async fn supervisor_preset_routes_to_worker_then_finishes() {
        let decider = ScriptedRouter::new(vec![
            SupervisorRoute::Worker {
                name: "math".to_string(),
                instruction: "compute 6*7".to_string(),
            },
            SupervisorRoute::Finish {
                answer: "42".to_string(),
            },
        ]);
        let graph = create_supervisor(
            decider,
            HashMap::from([(
                "math".to_string(),
                Arc::new(EchoWorker) as Arc<dyn SupervisorWorker>,
            )]),
            SupervisorPresetConfig::new(4),
        )
        .unwrap();

        let result = graph
            .invoke(SupervisorPresetState::new("answer"))
            .await
            .unwrap();
        assert_eq!(result.final_state.answer.as_deref(), Some("42"));
        assert_eq!(result.final_state.rounds, 1);
        assert!(result
            .final_state
            .scratchpad
            .iter()
            .any(|line| line.contains("math: handled: compute 6*7")));
    }

    #[tokio::test]
    async fn supervisor_preset_rejects_unknown_worker() {
        let decider = ScriptedRouter::new(vec![SupervisorRoute::Worker {
            name: "nope".to_string(),
            instruction: "x".to_string(),
        }]);
        let graph = create_supervisor(
            decider,
            HashMap::from([(
                "math".to_string(),
                Arc::new(EchoWorker) as Arc<dyn SupervisorWorker>,
            )]),
            SupervisorPresetConfig::default(),
        )
        .unwrap();

        let error = graph
            .invoke(SupervisorPresetState::new("goal"))
            .await
            .unwrap_err();
        assert!(matches!(error, GraphError::RoutingError(_)), "{error}");
    }

    // ── Swarm mocks ──

    struct ScriptedAgent {
        decisions: Mutex<Vec<SwarmPresetDecision>>,
    }

    impl ScriptedAgent {
        fn new(decisions: Vec<SwarmPresetDecision>) -> Arc<Self> {
            Arc::new(Self {
                decisions: Mutex::new(decisions.into_iter().rev().collect()),
            })
        }
    }

    #[async_trait]
    impl SwarmPresetAgent for ScriptedAgent {
        async fn act(&self, _state: &SwarmPresetState) -> GraphResult<SwarmPresetDecision> {
            self.decisions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .ok_or_else(|| GraphError::ExecutionError("decisions exhausted".to_string()))
        }
    }

    #[tokio::test]
    async fn swarm_preset_handoff_chain_finishes() {
        let a = ScriptedAgent::new(vec![SwarmPresetDecision::Handoff {
            to: "B".to_string(),
            message: "take over".to_string(),
        }]);
        let b = ScriptedAgent::new(vec![SwarmPresetDecision::Finish {
            answer: "from B".to_string(),
        }]);
        let graph = create_swarm(
            HashMap::from([
                ("A".to_string(), a as Arc<dyn SwarmPresetAgent>),
                ("B".to_string(), b as Arc<dyn SwarmPresetAgent>),
            ]),
            SwarmPresetConfig::new("A", 4),
        )
        .unwrap();

        let result = graph
            .invoke(SwarmPresetState::new("goal", "A"))
            .await
            .unwrap();
        assert_eq!(result.final_state.answer.as_deref(), Some("from B"));
        assert_eq!(result.final_state.handoffs, 1);
        assert_eq!(result.final_state.current, "B");
    }

    #[tokio::test]
    async fn swarm_preset_rejects_unknown_target() {
        let a = ScriptedAgent::new(vec![SwarmPresetDecision::Handoff {
            to: "missing".to_string(),
            message: "x".to_string(),
        }]);
        let graph = create_swarm(
            HashMap::from([("A".to_string(), a as Arc<dyn SwarmPresetAgent>)]),
            SwarmPresetConfig::new("A", 4),
        )
        .unwrap();

        let error = graph
            .invoke(SwarmPresetState::new("goal", "A"))
            .await
            .unwrap_err();
        assert!(matches!(error, GraphError::RoutingError(_)), "{error}");
    }

    #[tokio::test]
    async fn swarm_preset_bounds_handoffs() {
        let a = ScriptedAgent::new(vec![
            SwarmPresetDecision::Handoff {
                to: "B".to_string(),
                message: "one".to_string(),
            },
            SwarmPresetDecision::Handoff {
                to: "B".to_string(),
                message: "two".to_string(),
            },
        ]);
        let b = ScriptedAgent::new(vec![
            SwarmPresetDecision::Handoff {
                to: "A".to_string(),
                message: "back".to_string(),
            },
            SwarmPresetDecision::Handoff {
                to: "A".to_string(),
                message: "again".to_string(),
            },
        ]);
        let graph = create_swarm(
            HashMap::from([
                ("A".to_string(), a as Arc<dyn SwarmPresetAgent>),
                ("B".to_string(), b as Arc<dyn SwarmPresetAgent>),
            ]),
            SwarmPresetConfig::new("A", 2),
        )
        .unwrap();

        let result = graph
            .invoke(SwarmPresetState::new("goal", "A"))
            .await
            .unwrap();
        assert_eq!(result.final_state.handoffs, 2);
        assert_eq!(
            result.final_state.answer.as_deref(),
            Some("Reached the maximum number of handoffs (2).")
        );
    }
}
