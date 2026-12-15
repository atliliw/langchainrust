//! LATS orchestrator (A3): Language Agent Tree Search.
//!
//! Tree of Thoughts searches *thoughts*; LATS searches *actions* against an
//! environment. Each iteration does the four MCTS phases:
//!
//! 1. **select** — descend from the root by UCT until a leaf, a terminal state,
//!    or the depth cap;
//! 2. **expand** — ask the expander for candidate actions and run each through
//!    [`LatsEnvironment`];
//! 3. **simulate** — greedily roll out from the new node until the environment
//!    reports `done` or the depth cap;
//! 4. **backpropagate** — add the rollout value to every ancestor.
//!
//! The best terminal-success path wins; when no rollout succeeded, the
//! highest-average node is returned so callers can inspect the dead ends.

use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::Arc;

use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};

use super::{Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// LATS configuration.
#[derive(Debug, Clone)]
pub struct LatsConfig {
    /// MCTS iterations (at least 1).
    pub iterations: usize,
    /// Maximum tree / rollout depth (at least 1).
    pub depth: usize,
    /// Candidate actions per expansion (at least 1).
    pub children: usize,
    /// UCT exploration constant.
    pub exploration: f32,
}

impl LatsConfig {
    /// Creates a configuration; `exploration` defaults to `sqrt(2)`.
    pub fn new(iterations: usize, depth: usize, children: usize) -> Self {
        Self {
            iterations: iterations.max(1),
            depth: depth.max(1),
            children: children.max(1),
            exploration: std::f32::consts::SQRT_2,
        }
    }

    /// Sets the UCT exploration constant (non-negative).
    pub fn with_exploration(mut self, exploration: f32) -> Self {
        self.exploration = exploration.max(0.0);
        self
    }
}

impl Default for LatsConfig {
    fn default() -> Self {
        Self::new(8, 4, 2)
    }
}

/// One action plus the environment's reply.
#[derive(Debug, Clone, PartialEq)]
pub struct LatsStep {
    /// Action sent to the environment.
    pub action: String,
    /// Observation returned by the environment.
    pub observation: String,
}

/// Environment reply to one action.
#[derive(Debug, Clone, PartialEq)]
pub struct LatsStepResult {
    /// What happened.
    pub observation: String,
    /// Whether the episode ended.
    pub done: bool,
    /// Whether the episode ended in success (ignored when `done` is false).
    pub success: bool,
}

/// Environment the agent acts in (tools, a simulator, a live system).
///
/// The environment is a **function of the action path**: `path` is every action
/// and observation from the root to the decision point, and `action` is the new
/// one. Search explores sibling branches and replays prefixes, so an
/// implementation that mutates shared external state must make the relevant
/// state derivable from `path` (or snapshot/restore around `step`); otherwise
/// rollouts observe each other's side effects.
#[async_trait]
pub trait LatsEnvironment: Send + Sync {
    /// Applies `action` after `path` and reports the outcome.
    async fn step(
        &self,
        path: &[LatsStep],
        action: &str,
        ctx: &RunContext,
    ) -> Result<LatsStepResult, AgentError>;
}

/// One searched node.
#[derive(Debug, Clone, PartialEq)]
pub struct LatsNode {
    /// Node id (root is 0).
    pub id: usize,
    /// Parent id (`None` for the root).
    pub parent: Option<usize>,
    /// Depth from the root.
    pub depth: usize,
    /// Action that reached this node (empty for the root).
    pub action: String,
    /// Observation after the action (empty for the root).
    pub observation: String,
    /// MCTS visit count.
    pub visits: usize,
    /// Accumulated rollout value.
    pub value: f32,
    /// The environment ended the episode here.
    pub terminal: bool,
    /// The terminal episode succeeded.
    pub success: bool,
}

/// Search outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct LatsResult {
    /// Best available result: the last observation, or the last action when the
    /// environment returned no observation.
    pub answer: String,
    /// Actions and observations from the root to the best node.
    pub best_path: Vec<LatsStep>,
    /// Whether the best node is a terminal success.
    pub success: bool,
    /// Iterations actually run.
    pub iterations: usize,
    /// Every explored node, root first.
    pub nodes: Vec<LatsNode>,
}

/// Builds the expander envelope with the current action path.
pub fn lats_expand_envelope(objective: &str, path: &[LatsStep], breadth: usize) -> String {
    json!({
        "objective": objective,
        "path": path.iter().map(|step| json!({
            "action": step.action,
            "observation": step.observation,
        })).collect::<Vec<Value>>(),
        "instruction": format!(
            "Propose {breadth} distinct next action(s) for the environment. \
             Reply with {{\"actions\":[\"...\"]}}."
        ),
    })
    .to_string()
}

/// Builds the state-value envelope used for non-terminal rollouts.
pub fn lats_evaluate_envelope(objective: &str, path: &[LatsStep]) -> String {
    json!({
        "objective": objective,
        "path": path.iter().map(|step| json!({
            "action": step.action,
            "observation": step.observation,
        })).collect::<Vec<Value>>(),
        "instruction": "Score progress toward the objective from 0.0 to 1.0. \
                        Reply with {\"score\":0.0}.",
    })
    .to_string()
}

/// Parses expander output: JSON `{"actions":[...]}`, then repeated
/// `<<<ACTION>>>...<<<END_ACTION>>>` blocks.
pub fn parse_lats_actions(text: &str) -> Option<Vec<String>> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(items) = value.get("actions").and_then(Value::as_array) {
            let actions: Vec<String> = items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|action| !action.is_empty())
                .map(str::to_string)
                .collect();
            if !actions.is_empty() {
                return Some(actions);
            }
        }
    }

    let mut actions = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<<ACTION>>>") {
        let after = &rest[start + "<<<ACTION>>>".len()..];
        let end = after.find("<<<END_ACTION>>>")?;
        let action = after[..end].trim();
        if !action.is_empty() {
            actions.push(action.to_string());
        }
        rest = &after[end + "<<<END_ACTION>>>".len()..];
    }
    if actions.is_empty() {
        None
    } else {
        Some(actions)
    }
}

fn parse_score(text: &str) -> Option<f32> {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(score) = value.get("score").and_then(Value::as_f64) {
            return Some(score.clamp(0.0, 1.0) as f32);
        }
    }
    trimmed
        .parse::<f32>()
        .ok()
        .map(|score| score.clamp(0.0, 1.0))
}

fn path_of(nodes: &[LatsNode], mut id: usize) -> Vec<LatsStep> {
    let mut path = Vec::new();
    while let Some(node) = nodes.get(id) {
        if node.parent.is_none() {
            break;
        }
        path.push(LatsStep {
            action: node.action.clone(),
            observation: node.observation.clone(),
        });
        match node.parent {
            Some(parent) => id = parent,
            None => break,
        }
    }
    path.reverse();
    path
}

fn uct(nodes: &[LatsNode], parent_visits: usize, child: usize, exploration: f32) -> f32 {
    let node = &nodes[child];
    if node.visits == 0 {
        return f32::INFINITY;
    }
    let average = node.value / node.visits as f32;
    let bonus = exploration * ((parent_visits.max(1) as f32).ln() / node.visits as f32).sqrt();
    average + bonus
}

/// Outcome of one simulated rollout.
struct Rollout {
    /// Value used for backpropagation (1.0 for a terminal success).
    value: f32,
    /// Root-to-terminal path when the rollout ended in success, even though the
    /// terminal node itself was never added to the search tree.
    success_path: Option<Vec<LatsStep>>,
}

/// Language Agent Tree Search orchestrator (A3).
pub struct LatsAgent {
    expander: Agent,
    evaluator: Agent,
    environment: Arc<dyn LatsEnvironment>,
    config: LatsConfig,
}

impl LatsAgent {
    /// Builds the orchestrator.
    pub fn new(
        expander: Agent,
        evaluator: Agent,
        environment: Arc<dyn LatsEnvironment>,
        config: LatsConfig,
    ) -> Self {
        Self {
            expander,
            evaluator,
            environment,
            config,
        }
    }

    /// Active configuration.
    pub fn config(&self) -> &LatsConfig {
        &self.config
    }

    /// Runs the search and returns the best path.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<LatsResult, AgentError> {
        let outcome: Result<LatsResult, AgentError> = async {
            let mut nodes = vec![LatsNode {
                id: 0,
                parent: None,
                depth: 0,
                action: String::new(),
                observation: String::new(),
                visits: 0,
                value: 0.0,
                terminal: false,
                success: false,
            }];

            let mut successful_rollout: Option<Vec<LatsStep>> = None;

            for _ in 0..self.config.iterations {
                ctx.check_governor()?;
                // 1. Select.
                let mut current = 0usize;
                loop {
                    let node = &nodes[current];
                    if node.terminal || node.depth >= self.config.depth {
                        break;
                    }
                    let children: Vec<usize> = nodes
                        .iter()
                        .filter(|candidate| candidate.parent == Some(current))
                        .map(|candidate| candidate.id)
                        .collect();
                    if children.is_empty() {
                        break;
                    }
                    let parent_visits = node.visits.max(1);
                    current = *children
                        .iter()
                        .max_by(|left, right| {
                            uct(&nodes, parent_visits, **left, self.config.exploration)
                                .partial_cmp(&uct(
                                    &nodes,
                                    parent_visits,
                                    **right,
                                    self.config.exploration,
                                ))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap_or(&current);
                }

                // 2. Expand.
                let mut expanded: Vec<usize> = Vec::new();
                let can_expand = {
                    let node = &nodes[current];
                    !node.terminal && node.depth < self.config.depth
                };
                if can_expand {
                    let child_depth = nodes[current].depth + 1;
                    let path = path_of(&nodes, current);
                    let envelope = lats_expand_envelope(objective, &path, self.config.children);
                    let response = ctx
                        .run_child_string("expander", envelope.clone(), || {
                            self.expander
                                .run_with_context(AgentTask::new(envelope), ctx)
                        })
                        .await?;
                    let actions = parse_lats_actions(&response).ok_or_else(|| {
                        AgentError::Other(format!(
                            "LATS: unparseable actions at node {current}: {response}"
                        ))
                    })?;
                    for action in actions.into_iter().take(self.config.children) {
                        let outcome = self.environment.step(&path, &action, ctx).await?;
                        let id = nodes.len();
                        nodes.push(LatsNode {
                            id,
                            parent: Some(current),
                            depth: child_depth,
                            action,
                            observation: outcome.observation,
                            visits: 0,
                            value: 0.0,
                            terminal: outcome.done,
                            success: outcome.done && outcome.success,
                        });
                        expanded.push(id);
                    }
                }

                // 3. Simulate from the new node (or the selected one when the
                //    expansion produced nothing).
                let start = expanded.first().copied().unwrap_or(current);
                let rollout = self.rollout(objective, &nodes, start, ctx).await?;
                // A successful terminal reached by simulation is a real answer
                // even if that exact path is never expanded into the tree.
                if successful_rollout.is_none() {
                    successful_rollout = rollout.success_path;
                }
                let value = rollout.value;

                // 4. Backpropagate.
                let mut cursor = Some(start);
                while let Some(id) = cursor {
                    nodes[id].visits += 1;
                    nodes[id].value += value;
                    cursor = nodes[id].parent;
                }
            }

            let result = self.best_result(&nodes, successful_rollout.as_deref())?;
            Ok(result)
        }
        .await;

        // A failed search still made decisions; record the failure so the run
        // ledger never ends without an outcome event.
        match outcome {
            Ok(result) => {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Plan)
                        .orchestrator("LATS")
                        .to(format!("{} nodes", result.nodes.len()))
                        .reason(format!(
                            "iterations={} best_path={} success={}",
                            result.iterations,
                            result.best_path.len(),
                            result.success
                        ))
                        .output_hash(content_hash(&result.answer))
                })
                .await;
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Finish)
                        .orchestrator("LATS")
                        .output_hash(content_hash(&result.answer))
                })
                .await;
                Ok(result)
            }
            Err(error) => {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("LATS")
                        .error(error.to_string())
                })
                .await;
                Err(error)
            }
        }
    }

    async fn rollout(
        &self,
        objective: &str,
        nodes: &[LatsNode],
        start: usize,
        ctx: &RunContext,
    ) -> Result<Rollout, AgentError> {
        let mut path = path_of(nodes, start);
        if nodes[start].terminal {
            return Ok(Rollout {
                value: if nodes[start].success { 1.0 } else { 0.0 },
                success_path: nodes[start].success.then_some(path),
            });
        }

        let mut remaining = self.config.depth.saturating_sub(nodes[start].depth);
        while remaining > 0 {
            let envelope = lats_expand_envelope(objective, &path, 1);
            let response = ctx
                .run_child_string("expander", envelope.clone(), || {
                    self.expander
                        .run_with_context(AgentTask::new(envelope), ctx)
                })
                .await?;
            let action = parse_lats_actions(&response)
                .and_then(|actions| actions.into_iter().next())
                .ok_or_else(|| {
                    AgentError::Other(format!("LATS: unparseable rollout actions: {response}"))
                })?;
            let outcome = self.environment.step(&path, &action, ctx).await?;
            path.push(LatsStep {
                action,
                observation: outcome.observation,
            });
            if outcome.done {
                return Ok(Rollout {
                    value: if outcome.success { 1.0 } else { 0.0 },
                    success_path: outcome.success.then_some(path),
                });
            }
            remaining -= 1;
        }

        let evaluate_envelope = lats_evaluate_envelope(objective, &path);
        let response = ctx
            .run_child_string("evaluator", evaluate_envelope.clone(), || {
                self.evaluator
                    .run_with_context(AgentTask::new(evaluate_envelope), ctx)
            })
            .await?;
        let value = parse_score(&response)
            .ok_or_else(|| AgentError::Other(format!("LATS: unparseable score: {response}")))?;
        Ok(Rollout {
            value,
            success_path: None,
        })
    }

    fn best_result(
        &self,
        nodes: &[LatsNode],
        successful_rollout: Option<&[LatsStep]>,
    ) -> Result<LatsResult, AgentError> {
        let average = |node: &LatsNode| {
            if node.visits == 0 {
                0.0
            } else {
                node.value / node.visits as f32
            }
        };
        let best = nodes
            .iter()
            .filter(|node| node.parent.is_some())
            .max_by(|left, right| {
                left.success
                    .cmp(&right.success)
                    .then_with(|| {
                        average(left)
                            .partial_cmp(&average(right))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| left.depth.cmp(&right.depth))
            });

        // Prefer a tree node that ended in success (stable tree selection), then
        // a successful simulated rollout, then the best dead-end node for
        // inspection.
        let (best_path, success) = match (best, successful_rollout) {
            (Some(best), _) if best.success => (path_of(nodes, best.id), true),
            (_, Some(path)) => (path.to_vec(), true),
            (Some(best), None) => (path_of(nodes, best.id), false),
            (None, None) => {
                return Err(AgentError::Other(
                    "LATS: no actions were explored".to_string(),
                ))
            }
        };
        let answer = best_path
            .last()
            .map(|step| {
                if step.observation.is_empty() {
                    step.action.clone()
                } else {
                    step.observation.clone()
                }
            })
            .unwrap_or_default();

        Ok(LatsResult {
            answer,
            best_path,
            success,
            iterations: self.config.iterations,
            nodes: nodes.to_vec(),
        })
    }
}

#[async_trait]
impl Orchestrator for LatsAgent {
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
    }

    impl Scripted {
        fn new(replies: Vec<&str>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(replies.into_iter().map(str::to_string).rev().collect()),
            })
        }
    }

    #[async_trait]
    impl Orchestrator for Scripted {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            _task: Self::Input,
            _ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            self.replies
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .ok_or_else(|| AgentError::Other("script exhausted".to_string()))
        }
    }

    /// Deterministic expander: two options at the root, `add1` afterwards.
    struct CountingExpander;

    impl CountingExpander {
        fn new() -> Arc<Self> {
            Arc::new(Self)
        }
    }

    #[async_trait]
    impl Orchestrator for CountingExpander {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            task: Self::Input,
            _ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            if task.objective.contains("\"path\":[]") {
                Ok(r#"{"actions":["wrong","add1"]}"#.to_string())
            } else {
                Ok(r#"{"actions":["add1"]}"#.to_string())
            }
        }
    }

    /// Counts `add1` along the path; reaching 3 succeeds, `wrong` fails.
    struct CounterEnv;

    impl CounterEnv {
        fn new() -> Arc<Self> {
            Arc::new(Self)
        }
    }

    #[async_trait]
    impl LatsEnvironment for CounterEnv {
        async fn step(
            &self,
            path: &[LatsStep],
            action: &str,
            _ctx: &RunContext,
        ) -> Result<LatsStepResult, AgentError> {
            match action {
                "add1" => {
                    let count = path.iter().filter(|step| step.action == "add1").count() + 1;
                    Ok(LatsStepResult {
                        observation: format!("count={count}"),
                        done: count >= 3,
                        success: count >= 3,
                    })
                }
                "wrong" => Ok(LatsStepResult {
                    observation: "dead end".to_string(),
                    done: true,
                    success: false,
                }),
                other => Err(AgentError::Other(format!("unknown action {other}"))),
            }
        }
    }

    struct PartialEvaluator;

    #[async_trait]
    impl Orchestrator for PartialEvaluator {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            task: Self::Input,
            _ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            // Progress = largest count seen in the path.
            let count = task
                .objective
                .split("count=")
                .skip(1)
                .filter_map(|rest| rest.parse::<usize>().ok())
                .max()
                .unwrap_or(0);
            Ok(format!("{{\"score\":{}}}", count as f32 / 3.0))
        }
    }

    fn ctx() -> RunContext {
        RunContext::new("lats-trace")
    }

    #[tokio::test]
    async fn finds_a_successful_tool_sequence() {
        let expander = CountingExpander::new();
        let lats = LatsAgent::new(
            expander,
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(6, 4, 2),
        );

        let result = lats.run_detailed("reach count 3", &ctx()).await.unwrap();
        assert!(result.success);
        assert_eq!(result.best_path.len(), 3);
        assert!(result.best_path.iter().all(|step| step.action == "add1"));
        assert_eq!(result.answer, "count=3");
    }

    #[tokio::test]
    async fn backtracks_from_a_dead_end() {
        let expander = CountingExpander::new();
        let lats = LatsAgent::new(
            expander,
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(4, 4, 2),
        );

        let result = lats.run_detailed("reach count 3", &ctx()).await.unwrap();
        // The first expanded branch is `wrong`; search still succeeds via `add1`.
        assert!(result.success);
        assert!(!result.best_path.iter().any(|step| step.action == "wrong"));
        assert!(result.nodes.iter().any(|node| node.action == "wrong"));
    }

    #[tokio::test]
    async fn unparseable_actions_are_an_error() {
        let expander = Scripted::new(vec!["no actions"]);
        let lats = LatsAgent::new(
            expander,
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(2, 2, 1),
        );

        let err = lats.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("unparseable actions"), "{err}");
    }

    #[tokio::test]
    async fn successful_rollout_path_is_returned_even_if_not_expanded() {
        // One iteration expands only depth 1; the rollout reaches count 3 at
        // depth 3, so that terminal node never enters `nodes`.
        let expander = Scripted::new(vec![
            r#"{"actions":["add1"]}"#,
            r#"{"actions":["add1"]}"#,
            r#"{"actions":["add1"]}"#,
        ]);
        let lats = LatsAgent::new(
            expander,
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(1, 3, 1),
        );

        let result = lats.run_detailed("reach count 3", &ctx()).await.unwrap();
        assert!(result.success);
        assert_eq!(result.best_path.len(), 3);
        assert_eq!(result.answer, "count=3");
        // The success came from the rollout, not from an expanded tree node.
        assert!(result.nodes.iter().all(|node| !node.success));
        assert!(result.nodes.iter().all(|node| node.depth <= 1));
    }

    #[tokio::test]
    async fn depth_caps_the_search() {
        let expander = CountingExpander::new();
        let lats = LatsAgent::new(
            expander.clone(),
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(5, 1, 1),
        );

        let result = lats.run_detailed("reach count 3", &ctx()).await.unwrap();
        assert!(!result.success);
        assert!(result.best_path.len() <= 1);
        assert!(result.nodes.iter().all(|node| node.depth <= 1));
    }

    #[test]
    fn delimiter_actions_are_parsed() {
        assert_eq!(
            parse_lats_actions(
                "<<<ACTION>>>first<<<END_ACTION>>><<<ACTION>>>second<<<END_ACTION>>>"
            ),
            Some(vec!["first".to_string(), "second".to_string()])
        );
        assert_eq!(parse_lats_actions("nope"), None);
        assert_eq!(parse_lats_actions(r#"{"actions":[]}"#), None);
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_last_observation() {
        let expander = CountingExpander::new();
        let lats = LatsAgent::new(
            expander,
            Arc::new(PartialEvaluator),
            CounterEnv::new(),
            LatsConfig::new(6, 4, 2),
        );

        let answer = lats
            .run_with_context("reach count 3".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "count=3");
    }
}
