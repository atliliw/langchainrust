//! Tree of Thoughts orchestrator (A2): breadth-first thought search with a
//! value model and beam pruning.
//!
//! Each expansion asks a **generator** for `breadth` candidate next thoughts;
//! a separate **evaluator** scores every candidate. The search keeps only the
//! `beam_width` highest-scoring states at each depth, so a wide-but-shallow
//! search does not explode into an unbounded tree. The result is the best
//! scored leaf, its root-to-leaf thought path, and the explored states.

use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::Arc;

use super::{Orchestrator, RunContext};
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};

use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// Tree-of-Thoughts configuration.
#[derive(Debug, Clone)]
pub struct TotConfig {
    /// Candidate thoughts generated per expansion (at least 1).
    pub breadth: usize,
    /// Maximum search depth (at least 1).
    pub depth: usize,
    /// States kept per depth (at least 1).
    pub beam_width: usize,
    /// Hard cap on total states (excluding the root), to bound cost.
    pub max_nodes: usize,
}

impl TotConfig {
    /// Creates a configuration with sane clamps.
    pub fn new(breadth: usize, depth: usize, beam_width: usize) -> Self {
        Self {
            breadth: breadth.max(1),
            depth: depth.max(1),
            beam_width: beam_width.max(1),
            max_nodes: 64,
        }
    }

    /// Sets the hard state cap.
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.max(1);
        self
    }
}

impl Default for TotConfig {
    fn default() -> Self {
        Self::new(3, 3, 2)
    }
}

/// One thought node.
#[derive(Debug, Clone, PartialEq)]
pub struct ThoughtState {
    /// Node id (root is 0).
    pub id: usize,
    /// Parent node id (`None` for the root).
    pub parent: Option<usize>,
    /// Thought text (empty for the root).
    pub content: String,
    /// Value-model score in `0.0..=1.0`.
    pub score: Option<f32>,
}

/// Search outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct TotResult {
    /// Best leaf's thought text.
    pub answer: String,
    /// Root-to-leaf thought path (excluding the empty root).
    pub best_path: Vec<String>,
    /// Every explored state, root first.
    pub states: Vec<ThoughtState>,
    /// Number of non-root states evaluated.
    pub nodes: usize,
}

/// Builds the generator envelope for one state path.
pub fn tot_generate_envelope(objective: &str, path: &[String], breadth: usize) -> String {
    json!({
        "objective": objective,
        "path": path,
        "instruction": format!(
            "Propose {breadth} distinct next thoughts. Reply with \
             {{\"thoughts\":[\"...\", \"...\"]}}."
        ),
    })
    .to_string()
}

/// Builds the evaluator envelope for one candidate thought.
pub fn tot_evaluate_envelope(objective: &str, path: &[String], thought: &str) -> String {
    json!({
        "objective": objective,
        "path": path,
        "thought": thought,
        "instruction": "Score how promising this partial solution is, from 0.0 to 1.0. \
                        Reply with {\"score\": 0.0}.",
    })
    .to_string()
}

/// Parses a generator response: JSON `{"thoughts":[...]}` first, then
/// repeated `<<<THOUGHT>>>...<<<END_THOUGHT>>>` delimiters.
pub fn parse_thoughts(text: &str) -> Option<Vec<String>> {
    let text = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        if let Some(items) = value.get("thoughts").and_then(Value::as_array) {
            let thoughts: Vec<String> = items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|thought| !thought.is_empty())
                .map(str::to_string)
                .collect();
            if !thoughts.is_empty() {
                return Some(thoughts);
            }
        }
    }

    let mut thoughts = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<<<THOUGHT>>>") {
        let after = &rest[start + "<<<THOUGHT>>>".len()..];
        let end = after.find("<<<END_THOUGHT>>>")?;
        let thought = after[..end].trim();
        if !thought.is_empty() {
            thoughts.push(thought.to_string());
        }
        rest = &after[end + "<<<END_THOUGHT>>>".len()..];
    }
    if thoughts.is_empty() {
        None
    } else {
        Some(thoughts)
    }
}

/// Parses an evaluator response: JSON `{"score":0.0}` or a bare number.
pub fn parse_tot_score(text: &str) -> Option<f32> {
    let text = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        if let Some(score) = value.get("score").and_then(Value::as_f64) {
            return Some(score.clamp(0.0, 1.0) as f32);
        }
    }
    text.parse::<f32>().ok().map(|score| score.clamp(0.0, 1.0))
}

/// Tree-of-Thoughts orchestrator (A2).
pub struct TreeOfThoughts {
    generator: Agent,
    evaluator: Agent,
    config: TotConfig,
}

impl TreeOfThoughts {
    /// Builds the orchestrator.
    pub fn new(generator: Agent, evaluator: Agent, config: TotConfig) -> Self {
        Self {
            generator,
            evaluator,
            config,
        }
    }

    /// Active configuration.
    pub fn config(&self) -> &TotConfig {
        &self.config
    }

    /// Runs breadth-first search and returns the best leaf.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<TotResult, AgentError> {
        let outcome: Result<TotResult, AgentError> = async {
            let mut states: Vec<ThoughtState> = vec![ThoughtState {
                id: 0,
                parent: None,
                content: String::new(),
                score: None,
            }];
            let mut next_id = 1usize;
            let mut frontier: Vec<usize> = vec![0];

            for depth in 0..self.config.depth {
                ctx.check_governor()?;
                if frontier.is_empty() || next_id.saturating_sub(1) >= self.config.max_nodes {
                    break;
                }

                // Highest-scoring states first; the root has no score.
                frontier.sort_by(|left, right| {
                    score_of(&states, *right)
                        .partial_cmp(&score_of(&states, *left))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                frontier.truncate(self.config.beam_width);

                let mut children: Vec<usize> = Vec::new();
                for state_id in &frontier {
                    let path = self.path_of(&states, *state_id);
                    let envelope = tot_generate_envelope(objective, &path, self.config.breadth);
                    let response = ctx
                        .run_child_string(
                            format!("generator-depth-{depth}"),
                            envelope.clone(),
                            || {
                                self.generator
                                    .run_with_context(AgentTask::new(envelope), ctx)
                            },
                        )
                        .await?;
                    let thoughts = parse_thoughts(&response).ok_or_else(|| {
                        AgentError::Other(format!(
                            "TreeOfThoughts: unparseable thoughts at depth {depth}: {response}"
                        ))
                    })?;

                    for thought in thoughts.into_iter().take(self.config.breadth) {
                        if next_id.saturating_sub(1) >= self.config.max_nodes {
                            break;
                        }
                        let evaluation = tot_evaluate_envelope(objective, &path, &thought);
                        let score_text = ctx
                            .run_child_string(
                                format!("evaluator-depth-{depth}"),
                                evaluation.clone(),
                                || {
                                    self.evaluator
                                        .run_with_context(AgentTask::new(evaluation), ctx)
                                },
                            )
                            .await?;
                        let score = parse_tot_score(&score_text).ok_or_else(|| {
                            AgentError::Other(format!(
                                "TreeOfThoughts: unparseable score at depth {depth}: {score_text}"
                            ))
                        })?;
                        states.push(ThoughtState {
                            id: next_id,
                            parent: Some(*state_id),
                            content: thought,
                            score: Some(score),
                        });
                        children.push(next_id);
                        next_id += 1;
                    }
                }

                if children.is_empty() {
                    break;
                }
                frontier = children;
            }

            let best = states
                .iter()
                .skip(1)
                .filter(|state| state.score.is_some())
                .max_by(|left, right| {
                    left.score
                        .partial_cmp(&right.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .ok_or_else(|| {
                    AgentError::Other("TreeOfThoughts: no thoughts were generated".to_string())
                })?;

            let answer = best.content.clone();
            let best_path = self.path_of(&states, best.id);
            let nodes = states.len().saturating_sub(1);
            Ok(TotResult {
                answer,
                best_path,
                states,
                nodes,
            })
        }
        .await;

        // A failed search still made decisions; record the failure so the run
        // ledger never ends without an outcome event.
        match outcome {
            Ok(result) => {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Plan)
                        .orchestrator("TreeOfThoughts")
                        .to(format!("{} nodes", result.nodes))
                        .reason(format!("best_path={}", result.best_path.len()))
                        .output_hash(content_hash(&result.answer))
                })
                .await;
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Finish)
                        .orchestrator("TreeOfThoughts")
                        .output_hash(content_hash(&result.answer))
                })
                .await;
                Ok(result)
            }
            Err(error) => {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("TreeOfThoughts")
                        .error(error.to_string())
                })
                .await;
                Err(error)
            }
        }
    }

    fn path_of(&self, states: &[ThoughtState], mut id: usize) -> Vec<String> {
        let mut path = Vec::new();
        while let Some(state) = states.get(id) {
            if state.parent.is_none() {
                break;
            }
            path.push(state.content.clone());
            match state.parent {
                Some(parent) => id = parent,
                None => break,
            }
        }
        path.reverse();
        path
    }
}

fn score_of(states: &[ThoughtState], id: usize) -> f32 {
    states.get(id).and_then(|state| state.score).unwrap_or(0.0)
}

#[async_trait]
impl Orchestrator for TreeOfThoughts {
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

    fn ctx() -> RunContext {
        RunContext::new("tot-trace")
    }

    #[tokio::test]
    async fn beam_search_keeps_the_best_path() {
        let generator = Scripted::new(vec![
            r#"{"thoughts":["bad A","good A"]}"#,
            r#"{"thoughts":["good B"]}"#,
        ]);
        let evaluator = Scripted::new(vec![
            "0.1",  // bad A
            "0.9",  // good A
            "0.95", // good B (leaf score beats good A)
        ]);
        let tot = TreeOfThoughts::new(generator.clone(), evaluator, TotConfig::new(2, 2, 1));

        let result = tot.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.nodes, 3);
        assert_eq!(result.answer, "good B");
        assert_eq!(result.best_path, vec!["good A", "good B"]);

        // Beam pruning: depth 2 expands only the best depth-1 thought.
        let calls = generator.seen();
        assert_eq!(calls.len(), 2);
        assert!(calls[1].contains("good A"), "{}", calls[1]);
        assert!(!calls[1].contains("bad A"), "{}", calls[1]);
    }

    #[tokio::test]
    async fn delimiter_thoughts_are_accepted() {
        let generator = Scripted::new(vec![
            "<<<THOUGHT>>>first<<<END_THOUGHT>>><<<THOUGHT>>>second<<<END_THOUGHT>>>",
        ]);
        let evaluator = Scripted::new(vec!["0.5", "0.7"]);
        let tot = TreeOfThoughts::new(generator, evaluator, TotConfig::new(2, 1, 1));

        let result = tot.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.answer, "second");
        assert_eq!(result.best_path, vec!["second"]);
    }

    #[tokio::test]
    async fn unparseable_thoughts_are_an_error() {
        let generator = Scripted::new(vec!["not json"]);
        let evaluator = Scripted::new(vec!["0.5"]);
        let tot = TreeOfThoughts::new(generator, evaluator, TotConfig::new(2, 1, 1));

        let err = tot.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("unparseable thoughts"), "{err}");
    }

    #[tokio::test]
    async fn breadth_limits_evaluated_thoughts_per_node() {
        // The generator returns four thoughts, but breadth is two: only two may
        // be evaluated (the evaluator script has room for exactly two).
        let generator = Scripted::new(vec![r#"{"thoughts":["a","b","c","d"]}"#]);
        let evaluator = Scripted::new(vec!["0.1", "0.2"]);
        let tot = TreeOfThoughts::new(generator, evaluator, TotConfig::new(2, 1, 2));

        let result = tot.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.nodes, 2);
        assert_eq!(result.states.len(), 3); // root + two thoughts
        assert_eq!(result.answer, "b");
    }

    #[tokio::test]
    async fn max_nodes_caps_the_tree() {
        let generator = Scripted::new(vec![
            r#"{"thoughts":["a","b","c"]}"#,
            r#"{"thoughts":["d","e","f"]}"#,
        ]);
        let evaluator = Scripted::new(vec!["0.1", "0.2", "0.3", "0.4"]);
        let tot = TreeOfThoughts::new(
            generator,
            evaluator,
            TotConfig::new(3, 5, 3).with_max_nodes(3),
        );

        let result = tot.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.nodes, 3);
    }

    #[tokio::test]
    async fn bare_number_scores_are_accepted() {
        assert_eq!(parse_tot_score("0.6"), Some(0.6));
        assert_eq!(parse_tot_score(r#"{"score":1.4}"#), Some(1.0));
        assert_eq!(parse_tot_score("nope"), None);
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let generator = Scripted::new(vec![r#"{"thoughts":["only"]}"#]);
        let evaluator = Scripted::new(vec!["1.0"]);
        let tot = TreeOfThoughts::new(generator, evaluator, TotConfig::new(1, 1, 1));

        let answer = tot
            .run_with_context("goal".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "only");
    }
}
