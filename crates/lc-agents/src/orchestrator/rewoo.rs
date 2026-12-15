//! ReWOO orchestrator (A6): plan a tool DAG once, execute it, then solve.
//!
//! ReAct interleaves one tool call per model turn, so every observation is
//! re-injected into the context. ReWOO separates the concerns:
//!
//! 1. a **planner** emits the whole tool call graph in one shot, with variable
//!    references (`#E1`) instead of observations;
//! 2. an **executor** runs the graph — independent steps run in parallel, and a
//!    step may be retried before the whole run fails;
//! 3. a **solver** sees the objective, the plan, and every observation once.
//!
//! Plan shape:
//!
//! ```json
//! {"steps":[{"id":"E1","tool":"search","input":"rust","depends_on":[]},
//!           {"id":"E2","tool":"summarize","input":"#E1","depends_on":["E1"]}]}
//! ```

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::future::join_all;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// One planned tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReWooStep {
    /// Step id referenced as `#<id>` by later steps (`"E1"`).
    pub id: String,
    /// Tool name handed to the executor.
    pub tool: String,
    /// Tool input; may reference earlier outputs via `#E1`.
    pub input: String,
    /// Steps that must finish first.
    #[serde(default)]
    pub depends_on: Vec<String>,
}

/// A complete tool DAG.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReWooPlan {
    /// Steps in declaration order.
    #[serde(default)]
    pub steps: Vec<ReWooStep>,
}

impl ReWooPlan {
    /// Checks non-emptiness, unique ids, known dependencies, and acyclicity.
    pub fn validate(&self) -> Result<(), ReWooError> {
        if self.steps.is_empty() {
            return Err(ReWooError::EmptyPlan);
        }
        let mut ids: HashSet<&str> = HashSet::new();
        for step in &self.steps {
            if step.id.trim().is_empty() {
                return Err(ReWooError::InvalidStep("step id is empty".to_string()));
            }
            if !ids.insert(step.id.as_str()) {
                return Err(ReWooError::DuplicateStep(step.id.clone()));
            }
        }
        for step in &self.steps {
            for dependency in &step.depends_on {
                if dependency == &step.id {
                    return Err(ReWooError::Cycle(vec![step.id.clone()]));
                }
                if !ids.contains(dependency.as_str()) {
                    return Err(ReWooError::UnknownDependency {
                        step: step.id.clone(),
                        dependency: dependency.clone(),
                    });
                }
            }
        }
        // Kahn's algorithm: anything left after peeling is a cycle.
        let mut remaining: Vec<&ReWooStep> = self.steps.iter().collect();
        let mut done: HashSet<&str> = HashSet::new();
        loop {
            let (ready, blocked): (Vec<&ReWooStep>, Vec<&ReWooStep>) =
                remaining.into_iter().partition(|step| {
                    step.depends_on
                        .iter()
                        .all(|dep| done.contains(dep.as_str()))
                });
            if ready.is_empty() {
                if blocked.is_empty() {
                    return Ok(());
                }
                return Err(ReWooError::Cycle(
                    blocked.iter().map(|step| step.id.clone()).collect(),
                ));
            }
            for step in ready {
                done.insert(step.id.as_str());
            }
            remaining = blocked;
        }
    }
}

/// ReWOO configuration.
#[derive(Debug, Clone)]
pub struct ReWooConfig {
    /// Retries after the first failed attempt of one step (may be 0).
    pub max_retries: usize,
    /// Tool names offered to the planner (prompt only).
    pub tools: Vec<String>,
}

impl Default for ReWooConfig {
    fn default() -> Self {
        Self {
            max_retries: 1,
            tools: Vec::new(),
        }
    }
}

impl ReWooConfig {
    /// Sets the per-step retry budget.
    pub fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Sets the tool names advertised to the planner.
    pub fn with_tools(mut self, tools: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tools = tools.into_iter().map(Into::into).collect();
        self
    }
}

/// One executed step.
#[derive(Debug, Clone, PartialEq)]
pub struct ReWooObservation {
    /// Step id.
    pub step: String,
    /// Tool name.
    pub tool: String,
    /// Input after `#E1` substitution.
    pub input: String,
    /// Tool output.
    pub output: String,
    /// Attempts used (1 = first try).
    pub attempts: usize,
}

/// ReWOO outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct ReWooResult {
    /// Final answer from the solver.
    pub answer: String,
    /// Plan that was executed.
    pub plan: ReWooPlan,
    /// Observations in execution order.
    pub observations: Vec<ReWooObservation>,
}

/// Tools available to the executor.
#[async_trait]
pub trait ReWooToolExecutor: Send + Sync {
    /// Runs one tool call.
    async fn execute(
        &self,
        tool: &str,
        input: &str,
        ctx: &RunContext,
    ) -> Result<String, AgentError>;
}

/// Plan validation and execution errors.
#[derive(Debug, thiserror::Error)]
pub enum ReWooError {
    /// The planner produced markup that is not a plan.
    #[error("ReWOO: unparseable plan: {0}")]
    UnparseablePlan(String),
    /// A plan with no steps.
    #[error("ReWOO: plan has no steps")]
    EmptyPlan,
    /// A step has no id.
    #[error("ReWOO: invalid step: {0}")]
    InvalidStep(String),
    /// Two steps share an id.
    #[error("ReWOO: duplicate step id: {0}")]
    DuplicateStep(String),
    /// A dependency was never declared.
    #[error("ReWOO: step {step} depends on unknown step {dependency}")]
    UnknownDependency {
        /// Depending step.
        step: String,
        /// Missing dependency.
        dependency: String,
    },
    /// The dependency graph has a cycle.
    #[error("ReWOO: dependency cycle among steps {0:?}")]
    Cycle(Vec<String>),
    /// A tool failed after every retry.
    #[error("ReWOO: step {step} (tool {tool}) failed after {attempts} attempt(s): {source}")]
    StepFailed {
        /// Step id.
        step: String,
        /// Tool name.
        tool: String,
        /// Attempts used.
        attempts: usize,
        /// Underlying error.
        source: AgentError,
    },
}

impl From<ReWooError> for AgentError {
    fn from(error: ReWooError) -> Self {
        AgentError::Other(error.to_string())
    }
}

/// Builds the planner envelope.
pub fn rewoo_plan_envelope(objective: &str, tools: &[String]) -> String {
    json!({
        "objective": objective,
        "tools": tools,
        "instruction": "Produce the complete tool DAG in one shot. \
                        Each step is {\"id\":\"E1\",\"tool\":\"...\",\"input\":\"...\",\"depends_on\":[]}. \
                        Reference an earlier output with #E1 inside input. \
                        Reply with {\"steps\":[...]}.",
    })
    .to_string()
}

/// Parses a planner reply: JSON (`{"steps":[...]}` or a bare array), then
/// `<<<STEP>>>{json}<<<END_STEP>>>` blocks.
pub fn parse_rewoo_plan(text: &str) -> Option<ReWooPlan> {
    let trimmed = text.trim();
    if let Ok(plan) = serde_json::from_str::<ReWooPlan>(trimmed) {
        if !plan.steps.is_empty() {
            return Some(plan);
        }
    }
    if let Ok(steps) = serde_json::from_str::<Vec<ReWooStep>>(trimmed) {
        if !steps.is_empty() {
            return Some(ReWooPlan { steps });
        }
    }

    let mut steps = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<<STEP>>>") {
        let after = &rest[start + "<<<STEP>>>".len()..];
        let end = after.find("<<<END_STEP>>>")?;
        if let Ok(step) = serde_json::from_str::<ReWooStep>(after[..end].trim()) {
            steps.push(step);
        }
        rest = &after[end + "<<<END_STEP>>>".len()..];
    }
    if steps.is_empty() {
        None
    } else {
        Some(ReWooPlan { steps })
    }
}

/// Builds the solver envelope with the objective, plan, and observations.
pub fn rewoo_solve_envelope(
    objective: &str,
    plan: &ReWooPlan,
    observations: &[ReWooObservation],
) -> String {
    let observations: Vec<Value> = observations
        .iter()
        .map(|observation| {
            json!({
                "step": observation.step,
                "tool": observation.tool,
                "input": observation.input,
                "output": observation.output,
            })
        })
        .collect();
    json!({
        "objective": objective,
        "plan": plan,
        "observations": observations,
        "instruction": "Using the observations, answer the objective. Reply with the final answer.",
    })
    .to_string()
}

/// Replaces `#<id>` references in one deterministic left-to-right pass.
///
/// Matching runs against the original input only: inserted output is copied to
/// the result and never rescanned, so an observation containing `#E1` cannot be
/// expanded again. Among references that match at the same position the longest
/// token wins (`#E10` is not corrupted by `#E1`), and ties are broken
/// lexicographically so HashMap iteration order never affects the result.
fn substitute_references(input: &str, outputs: &HashMap<String, String>) -> String {
    if outputs.is_empty() || !input.contains('#') {
        return input.to_string();
    }

    let mut references: Vec<(String, &str)> = outputs
        .iter()
        .map(|(id, output)| (format!("#{id}"), output.as_str()))
        .collect();
    references.sort_by(|left, right| {
        right
            .0
            .len()
            .cmp(&left.0.len())
            .then_with(|| left.0.cmp(&right.0))
    });

    let mut resolved = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(hash) = rest.find('#') {
        resolved.push_str(&rest[..hash]);
        let candidate = &rest[hash..];
        match references
            .iter()
            .find(|(token, _)| candidate.starts_with(token.as_str()))
        {
            Some((token, output)) => {
                resolved.push_str(output);
                rest = &candidate[token.len()..];
            }
            None => {
                resolved.push('#');
                rest = &candidate[1..];
            }
        }
    }
    resolved.push_str(rest);
    resolved
}

/// ReWOO orchestrator (A6).
pub struct ReWooAgent {
    planner: Agent,
    solver: Agent,
    executor: Arc<dyn ReWooToolExecutor>,
    config: ReWooConfig,
}

impl ReWooAgent {
    /// Builds the orchestrator.
    pub fn new(
        planner: Agent,
        solver: Agent,
        executor: Arc<dyn ReWooToolExecutor>,
        config: ReWooConfig,
    ) -> Self {
        Self {
            planner,
            solver,
            executor,
            config,
        }
    }

    /// Active configuration.
    pub fn config(&self) -> &ReWooConfig {
        &self.config
    }

    /// Plans, executes the DAG, then solves.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<ReWooResult, AgentError> {
        ctx.check_governor()?;
        let envelope = rewoo_plan_envelope(objective, &self.config.tools);
        let response = match ctx
            .run_child_string("planner", envelope.clone(), || {
                self.planner.run_with_context(AgentTask::new(envelope), ctx)
            })
            .await
        {
            Ok(response) => response,
            Err(error) => {
                let message = format!("ReWOO planner failed: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("ReWOO")
                        .error(message)
                })
                .await;
                return Err(error);
            }
        };
        let plan = match parse_rewoo_plan(&response) {
            Some(plan) => plan,
            None => {
                let message = format!("ReWOO: unparseable plan: {response}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("ReWOO")
                        .error(message.clone())
                })
                .await;
                return Err(ReWooError::UnparseablePlan(response).into());
            }
        };
        if let Err(error) = plan.validate() {
            let message = error.to_string();
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Error)
                    .orchestrator("ReWOO")
                    .error(message)
            })
            .await;
            return Err(error.into());
        }
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Plan)
                .orchestrator("ReWOO")
                .to(format!("{} steps", plan.steps.len()))
                .task(objective.to_string())
                .output_hash(content_hash(&response))
        })
        .await;

        let mut outputs: HashMap<String, String> = HashMap::new();
        let mut observations: Vec<ReWooObservation> = Vec::new();
        let mut pending: Vec<usize> = (0..plan.steps.len()).collect();

        while !pending.is_empty() {
            ctx.check_governor()?;
            let ready: Vec<usize> = pending
                .iter()
                .copied()
                .filter(|&index| {
                    plan.steps[index]
                        .depends_on
                        .iter()
                        .all(|dependency| outputs.contains_key(dependency))
                })
                .collect();
            if ready.is_empty() {
                let blocked = pending
                    .iter()
                    .map(|&index| plan.steps[index].id.clone())
                    .collect();
                let message = format!("ReWOO: plan contains a cycle at {blocked:?}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("ReWOO")
                        .error(message)
                })
                .await;
                return Err(ReWooError::Cycle(blocked).into());
            }

            let runs = ready.iter().map(|&index| {
                let step = plan.steps[index].clone();
                let input = substitute_references(&step.input, &outputs);
                async move {
                    let observation = self.run_step(&step, &input, ctx).await?;
                    Ok::<_, AgentError>((index, observation))
                }
            });
            let mut finished: Vec<(usize, ReWooObservation)> =
                match join_all(runs).await.into_iter().collect::<Result<_, _>>() {
                    Ok(finished) => finished,
                    Err(error) => {
                        let message = format!("ReWOO tool execution failed: {error}");
                        ctx.record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("ReWOO")
                                .error(message)
                        })
                        .await;
                        return Err(error);
                    }
                };
            finished.sort_by_key(|(index, _)| *index);

            for (index, observation) in finished {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Stage)
                        .orchestrator("ReWOO")
                        .from(observation.tool.clone())
                        .to(observation.step.clone())
                        .output_hash(content_hash(&observation.output))
                })
                .await;
                outputs.insert(observation.step.clone(), observation.output.clone());
                observations.push(observation);
                pending.retain(|&pending_index| pending_index != index);
            }
        }

        ctx.check_governor()?;
        let solve_envelope = rewoo_solve_envelope(objective, &plan, &observations);
        let answer = match ctx
            .run_child_string("solver", solve_envelope.clone(), || {
                self.solver
                    .run_with_context(AgentTask::new(solve_envelope), ctx)
            })
            .await
        {
            Ok(answer) => answer,
            Err(error) => {
                let message = format!("ReWOO solver failed: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("ReWOO")
                        .error(message)
                })
                .await;
                return Err(error);
            }
        };
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Finish)
                .orchestrator("ReWOO")
                .output_hash(content_hash(&answer))
        })
        .await;

        Ok(ReWooResult {
            answer,
            plan,
            observations,
        })
    }

    async fn run_step(
        &self,
        step: &ReWooStep,
        input: &str,
        ctx: &RunContext,
    ) -> Result<ReWooObservation, AgentError> {
        let attempts_allowed = self.config.max_retries.saturating_add(1);
        let mut last_error = None;
        for attempt in 1..=attempts_allowed {
            match self.executor.execute(&step.tool, input, ctx).await {
                Ok(output) => {
                    return Ok(ReWooObservation {
                        step: step.id.clone(),
                        tool: step.tool.clone(),
                        input: input.to_string(),
                        output,
                        attempts: attempt,
                    });
                }
                Err(error) => {
                    log::debug!(
                        target: "lc_agents::rewoo",
                        "step {} attempt {}/{} failed: {}",
                        step.id,
                        attempt,
                        attempts_allowed,
                        error
                    );
                    last_error = Some(error);
                }
            }
        }
        Err(ReWooError::StepFailed {
            step: step.id.clone(),
            tool: step.tool.clone(),
            attempts: attempts_allowed,
            source: last_error.unwrap_or_else(|| AgentError::Other("no attempt ran".to_string())),
        }
        .into())
    }
}

#[async_trait]
impl Orchestrator for ReWooAgent {
    type Input = String;
    type Output = String;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        Ok(self.run_detailed(&input, ctx).await?.answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Scripted {
        replies: Mutex<Vec<String>>,
        seen: Mutex<Vec<String>>,
    }

    impl Scripted {
        fn new(replies: Vec<&str>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(replies.into_iter().map(str::to_string).rev().collect()),
                seen: Mutex::new(Vec::new()),
            })
        }

        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    #[async_trait]
    impl Orchestrator for Scripted {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            task: Self::Input,
            _ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            self.seen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(task.objective);
            self.replies
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .ok_or_else(|| AgentError::Other("script exhausted".to_string()))
        }
    }

    /// Offline tool: returns `out:<tool>:<input>`; can fail the first N calls.
    struct MapTools {
        calls: Mutex<Vec<(String, String)>>,
        failures_left: Mutex<usize>,
    }

    impl MapTools {
        fn new(failures: usize) -> Arc<Self> {
            Arc::new(Self {
                calls: Mutex::new(Vec::new()),
                failures_left: Mutex::new(failures),
            })
        }

        fn calls(&self) -> Vec<(String, String)> {
            self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    #[async_trait]
    impl ReWooToolExecutor for MapTools {
        async fn execute(
            &self,
            tool: &str,
            input: &str,
            _ctx: &RunContext,
        ) -> Result<String, AgentError> {
            let mut failures = self.failures_left.lock().unwrap_or_else(|e| e.into_inner());
            if *failures > 0 {
                *failures -= 1;
                return Err(AgentError::Other("transient".to_string()));
            }
            drop(failures);
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((tool.to_string(), input.to_string()));
            Ok(format!("out:{tool}:{input}"))
        }
    }

    fn ctx() -> RunContext {
        RunContext::new("rewoo-trace")
    }

    #[tokio::test]
    async fn dag_dependencies_run_in_order_and_parallel_roots() {
        let planner = Scripted::new(vec![
            r##"{"steps":[
                 {"id":"E1","tool":"search","input":"rust","depends_on":[]},
                 {"id":"E2","tool":"fetch","input":"tokens","depends_on":[]},
                 {"id":"E3","tool":"summary","input":"#E1 + #E2","depends_on":["E1","E2"]}
               ]}"##,
        ]);
        let solver = Scripted::new(vec!["answer"]);
        let tools = MapTools::new(0);
        let rewoo = ReWooAgent::new(planner, solver, tools.clone(), ReWooConfig::default());

        let result = rewoo.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.answer, "answer");
        assert_eq!(result.observations.len(), 3);
        assert_eq!(result.observations[0].step, "E1");
        assert_eq!(result.observations[1].step, "E2");
        assert_eq!(result.observations[2].step, "E3");
        // `#E1` / `#E2` were substituted before the dependent tool ran.
        assert_eq!(
            result.observations[2].input,
            "out:search:rust + out:fetch:tokens"
        );
    }

    #[tokio::test]
    async fn durable_parent_records_planner_and_solver_child_runs() {
        let planner = Scripted::new(vec![
            r##"{"steps":[{"id":"E1","tool":"search","input":"rust","depends_on":[]}]}"##,
        ]);
        let solver = Scripted::new(vec!["answer"]);
        let rewoo = ReWooAgent::new(planner, solver, MapTools::new(0), ReWooConfig::default());

        let journal: Arc<dyn crate::durable::RunJournal> =
            Arc::new(crate::durable::MemoryRunJournal::new());
        let parent = crate::durable::RunHandle::new(Arc::clone(&journal), "rewoo-parent");
        parent
            .append(crate::durable::RunEventKind::RunStarted {
                input: "goal".to_string(),
                agent: Some("rewoo".to_string()),
                fork_of: None,
            })
            .await
            .unwrap();
        let ctx = RunContext::new("rewoo-trace").with_durable_parent(parent.clone());

        let result = rewoo.run_detailed("goal", &ctx).await.unwrap();
        assert_eq!(result.answer, "answer");

        let events = parent.events().await.unwrap();
        let names: Vec<String> = events
            .iter()
            .filter_map(|event| match &event.event {
                crate::durable::RunEventKind::ChildSpawned { agent, .. } => Some(agent.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(names, vec!["planner", "solver"]);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(
                    event.event,
                    crate::durable::RunEventKind::ChildFinished { .. }
                ))
                .count(),
            2
        );
    }

    #[tokio::test]
    async fn dependent_step_waits_for_its_dependency() {
        let planner = Scripted::new(vec![
            r##"{"steps":[
                 {"id":"A","tool":"first","input":"x","depends_on":[]},
                 {"id":"B","tool":"second","input":"#A","depends_on":["A"]}
               ]}"##,
        ]);
        let solver = Scripted::new(vec!["done"]);
        let tools = MapTools::new(0);
        let rewoo = ReWooAgent::new(planner, solver, tools.clone(), ReWooConfig::default());

        rewoo.run_detailed("goal", &ctx()).await.unwrap();
        let calls = tools.calls();
        assert_eq!(calls[0].0, "first");
        assert_eq!(calls[1], ("second".to_string(), "out:first:x".to_string()));
    }

    #[tokio::test]
    async fn transient_tool_failure_is_retried() {
        let planner = Scripted::new(vec![
            r#"{"steps":[{"id":"E1","tool":"flaky","input":"x"}]}"#,
        ]);
        let solver = Scripted::new(vec!["answer"]);
        let tools = MapTools::new(1);
        let rewoo = ReWooAgent::new(
            planner,
            solver,
            tools,
            ReWooConfig::default().with_max_retries(1),
        );

        let result = rewoo.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.observations[0].attempts, 2);
    }

    #[tokio::test]
    async fn exhausted_retries_report_step_and_tool() {
        let planner = Scripted::new(vec![
            r#"{"steps":[{"id":"E1","tool":"broken","input":"x"}]}"#,
        ]);
        let solver = Scripted::new(vec!["unused"]);
        let tools = MapTools::new(10);
        let rewoo = ReWooAgent::new(
            planner,
            solver,
            tools,
            ReWooConfig::default().with_max_retries(2),
        );

        let err = rewoo.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("step E1 (tool broken) failed after 3"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn solver_sees_every_observation() {
        let planner = Scripted::new(vec![
            r#"{"steps":[{"id":"E1","tool":"lookup","input":"Paris"}]}"#,
        ]);
        let solver = Scripted::new(vec!["answer"]);
        let tools = MapTools::new(0);
        let rewoo = ReWooAgent::new(planner, solver.clone(), tools, ReWooConfig::default());

        rewoo.run_detailed("goal", &ctx()).await.unwrap();
        let prompts = solver.seen();
        assert!(prompts[0].contains("out:lookup:Paris"), "{}", prompts[0]);
    }

    #[tokio::test]
    async fn unparseable_plan_is_an_error() {
        let planner = Scripted::new(vec!["no plan"]);
        let solver = Scripted::new(vec!["unused"]);
        let rewoo = ReWooAgent::new(planner, solver, MapTools::new(0), ReWooConfig::default());

        let err = rewoo.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("unparseable plan"), "{err}");
    }

    #[test]
    fn delimiter_steps_are_parsed() {
        let plan = parse_rewoo_plan(
            r##"<<<STEP>>>{"id":"E1","tool":"t","input":"i"}<<<END_STEP>>>
               <<<STEP>>>{"id":"E2","tool":"u","input":"#E1","depends_on":["E1"]}<<<END_STEP>>>"##,
        )
        .unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].depends_on, vec!["E1"]);
    }

    #[test]
    fn invalid_plans_are_rejected() {
        let duplicate = ReWooPlan {
            steps: vec![
                ReWooStep {
                    id: "E1".into(),
                    tool: "a".into(),
                    input: "x".into(),
                    depends_on: vec![],
                },
                ReWooStep {
                    id: "E1".into(),
                    tool: "b".into(),
                    input: "y".into(),
                    depends_on: vec![],
                },
            ],
        };
        assert!(matches!(
            duplicate.validate(),
            Err(ReWooError::DuplicateStep(_))
        ));

        let unknown = ReWooPlan {
            steps: vec![ReWooStep {
                id: "E1".into(),
                tool: "a".into(),
                input: "x".into(),
                depends_on: vec!["missing".into()],
            }],
        };
        assert!(matches!(
            unknown.validate(),
            Err(ReWooError::UnknownDependency { .. })
        ));

        let cycle = ReWooPlan {
            steps: vec![
                ReWooStep {
                    id: "A".into(),
                    tool: "a".into(),
                    input: "x".into(),
                    depends_on: vec!["B".into()],
                },
                ReWooStep {
                    id: "B".into(),
                    tool: "b".into(),
                    input: "y".into(),
                    depends_on: vec!["A".into()],
                },
            ],
        };
        assert!(matches!(cycle.validate(), Err(ReWooError::Cycle(_))));

        assert!(matches!(
            ReWooPlan::default().validate(),
            Err(ReWooError::EmptyPlan)
        ));
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let planner = Scripted::new(vec![r#"{"steps":[{"id":"E1","tool":"t","input":"x"}]}"#]);
        let solver = Scripted::new(vec!["answer"]);
        let rewoo = ReWooAgent::new(planner, solver, MapTools::new(0), ReWooConfig::default());

        let answer = rewoo
            .run_with_context("goal".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "answer");
    }

    #[test]
    fn reference_substitution_is_longest_first_and_never_rescans() {
        let mut outputs = HashMap::new();
        outputs.insert("E1".to_string(), "one".to_string());
        outputs.insert("E10".to_string(), "ten".to_string());
        // Inserted output that itself looks like a reference must not be expanded.
        outputs.insert("E2".to_string(), "#E1".to_string());

        assert_eq!(
            substitute_references("#E10 then #E1 then #E2 then #missing", &outputs),
            "ten then one then #E1 then #missing"
        );
    }

    #[test]
    fn reference_substitution_ignores_hashmap_iteration_order() {
        // Fresh maps use fresh RandomState seeds and therefore may iterate in a
        // different order; the result must not change.
        for _ in 0..8 {
            let mut outputs = HashMap::new();
            outputs.insert("E1".to_string(), "one".to_string());
            outputs.insert("E10".to_string(), "ten".to_string());
            assert_eq!(
                substitute_references("#E10+#E1", &outputs),
                "ten+one",
                "substitution must be deterministic"
            );
        }
    }
}
