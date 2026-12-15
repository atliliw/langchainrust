//! Self-Discover orchestrator (A5): compose a reasoning structure, then solve.
//!
//! Instead of hard-coding one chain-of-thought shape, Self-Discover asks a
//! **composer** model to select and adapt atomic reasoning modules (critical
//! thinking, decomposition, self-refinement, ...) into one or more task-specific
//! reasoning structures. A **solver** model then executes the chosen structure.
//! Both stages are ordinary [`Orchestrator`] leaf agents, so they can carry any
//! provider behind them.
//!
//! Composer replies parse as JSON first:
//!
//! ```json
//! {"structures":[{"name":"decompose","steps":["...","..."]}]}
//! ```
//!
//! with a `<<<STRUCTURE>>>...<<<END_STRUCTURE>>>` delimiter fallback around each
//! JSON structure, so weaker models still work.

use async_trait::async_trait;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use serde_json::{json, Value};
use std::sync::Arc;

use super::{Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// One atomic reasoning module the composer may select.
#[derive(Debug, Clone, PartialEq)]
pub struct ReasoningModule {
    /// Short module name (`"decomposition"`).
    pub name: String,
    /// What the module contributes.
    pub description: String,
}

impl ReasoningModule {
    /// Creates a module.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
        }
    }
}

/// Default module set used by [`SelfDiscoverConfig::default`].
pub fn default_reasoning_modules() -> Vec<ReasoningModule> {
    vec![
        ReasoningModule::new(
            "decomposition",
            "Break the problem into smaller sub-problems.",
        ),
        ReasoningModule::new(
            "critical_thinking",
            "Challenge assumptions and look for failure modes.",
        ),
        ReasoningModule::new(
            "step_by_step",
            "Reason through the problem in ordered steps.",
        ),
        ReasoningModule::new("self_refine", "Draft, critique, then improve the draft."),
        ReasoningModule::new("analogy", "Map the problem onto a known solved problem."),
        ReasoningModule::new(
            "verification",
            "Check the answer against the original constraints.",
        ),
    ]
}

/// Self-Discover configuration.
#[derive(Debug, Clone)]
pub struct SelfDiscoverConfig {
    /// Modules offered to the composer.
    pub modules: Vec<ReasoningModule>,
    /// Cap on structures kept from the composer (at least 1).
    pub max_structures: usize,
}

impl SelfDiscoverConfig {
    /// Creates a configuration with the standard module set.
    pub fn new(max_structures: usize) -> Self {
        Self {
            modules: default_reasoning_modules(),
            max_structures: max_structures.max(1),
        }
    }

    /// Replaces the module set.
    pub fn with_modules(mut self, modules: Vec<ReasoningModule>) -> Self {
        self.modules = modules;
        self
    }
}

impl Default for SelfDiscoverConfig {
    fn default() -> Self {
        Self::new(3)
    }
}

/// One task-specific reasoning structure.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredStructure {
    /// Structure name.
    pub name: String,
    /// Ordered reasoning steps the solver should follow.
    pub steps: Vec<String>,
}

/// Self-Discover outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfDiscoverResult {
    /// Final answer from the solver.
    pub answer: String,
    /// Every structure the composer proposed (after the cap).
    pub structures: Vec<DiscoveredStructure>,
    /// Structure actually executed (the first one).
    pub used_structure: DiscoveredStructure,
}

/// Builds the composer envelope.
pub fn self_discover_envelope(
    objective: &str,
    modules: &[ReasoningModule],
    max_structures: usize,
) -> String {
    let modules: Vec<Value> = modules
        .iter()
        .map(|module| json!({"name": module.name, "description": module.description}))
        .collect();
    json!({
        "objective": objective,
        "modules": modules,
        "instruction": format!(
            "Select and adapt the most useful reasoning modules into at most \
             {max_structures} task-specific reasoning structures. Reply with \
             {{\"structures\":[{{\"name\":\"...\",\"steps\":[\"...\"]}}]}}."
        ),
    })
    .to_string()
}

/// Builds the solver envelope for the chosen structure.
pub fn self_discover_solve_envelope(objective: &str, structure: &DiscoveredStructure) -> String {
    json!({
        "objective": objective,
        "reasoning_structure": {
            "name": structure.name,
            "steps": structure.steps,
        },
        "instruction": "Solve the objective by following the reasoning structure step by step. \
                        Reply with the final answer.",
    })
    .to_string()
}

fn structure_from_value(value: &Value) -> Option<DiscoveredStructure> {
    let object = value.as_object()?;
    let steps: Vec<String> = object
        .get("steps")?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|step| !step.is_empty())
        .map(str::to_string)
        .collect();
    if steps.is_empty() {
        return None;
    }
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("reasoning")
        .to_string();
    Some(DiscoveredStructure { name, steps })
}

/// Parses composer output: JSON `{"structures":[...]}` (also accepts a single
/// `structure` object or a bare `steps` array), then repeated
/// `<<<STRUCTURE>>>{json}<<<END_STRUCTURE>>>` blocks.
pub fn parse_structures(text: &str) -> Option<Vec<DiscoveredStructure>> {
    let trimmed = text.trim();

    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        let structures: Option<Vec<DiscoveredStructure>> =
            if let Some(items) = value.get("structures").and_then(Value::as_array) {
                let parsed: Vec<DiscoveredStructure> =
                    items.iter().filter_map(structure_from_value).collect();
                (!parsed.is_empty()).then_some(parsed)
            } else if value.get("structure").is_some() {
                value
                    .get("structure")
                    .and_then(structure_from_value)
                    .map(|structure| vec![structure])
            } else {
                structure_from_value(&value).map(|structure| vec![structure])
            };
        if structures.is_some() {
            return structures;
        }
    }

    let mut structures = Vec::new();
    let mut rest = trimmed;
    while let Some(start) = rest.find("<<<STRUCTURE>>>") {
        let after = &rest[start + "<<<STRUCTURE>>>".len()..];
        let end = after.find("<<<END_STRUCTURE>>>")?;
        if let Ok(value) = serde_json::from_str::<Value>(after[..end].trim()) {
            if let Some(structure) = structure_from_value(&value) {
                structures.push(structure);
            }
        }
        rest = &after[end + "<<<END_STRUCTURE>>>".len()..];
    }
    if structures.is_empty() {
        None
    } else {
        Some(structures)
    }
}

/// Self-Discover orchestrator (A5).
pub struct SelfDiscoverAgent {
    composer: Agent,
    solver: Agent,
    config: SelfDiscoverConfig,
}

impl SelfDiscoverAgent {
    /// Builds the orchestrator.
    pub fn new(composer: Agent, solver: Agent, config: SelfDiscoverConfig) -> Self {
        Self {
            composer,
            solver,
            config: SelfDiscoverConfig {
                modules: config.modules,
                max_structures: config.max_structures.max(1),
            },
        }
    }

    /// Active configuration.
    pub fn config(&self) -> &SelfDiscoverConfig {
        &self.config
    }

    /// Composes structures, then solves with the first one.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<SelfDiscoverResult, AgentError> {
        ctx.check_governor()?;
        let envelope =
            self_discover_envelope(objective, &self.config.modules, self.config.max_structures);
        let response = match ctx
            .run_child_string("composer", envelope.clone(), || {
                self.composer
                    .run_with_context(AgentTask::new(envelope), ctx)
            })
            .await
        {
            Ok(response) => response,
            Err(error) => {
                let message = format!("SelfDiscover composer failed: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("SelfDiscover")
                        .error(message)
                })
                .await;
                return Err(error);
            }
        };
        let mut structures = match parse_structures(&response) {
            Some(structures) => structures,
            None => {
                let message = format!("SelfDiscover: unparseable reasoning structures: {response}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("SelfDiscover")
                        .error(message.clone())
                })
                .await;
                return Err(AgentError::Other(message));
            }
        };
        structures.truncate(self.config.max_structures);

        let used_structure = match structures.first() {
            Some(structure) => structure.clone(),
            None => {
                let message = "SelfDiscover: no structures".to_string();
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("SelfDiscover")
                        .error(message.clone())
                })
                .await;
                return Err(AgentError::Other(message));
            }
        };
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Plan)
                .orchestrator("SelfDiscover")
                .to(used_structure.name.clone())
                .task(objective.to_string())
                .output_hash(content_hash(&response))
        })
        .await;

        ctx.check_governor()?;
        let solve_envelope = self_discover_solve_envelope(objective, &used_structure);
        let answer = match ctx
            .run_child_string("solver", solve_envelope.clone(), || {
                self.solver
                    .run_with_context(AgentTask::new(solve_envelope), ctx)
            })
            .await
        {
            Ok(answer) => answer,
            Err(error) => {
                let message = format!("SelfDiscover solver failed: {error}");
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("SelfDiscover")
                        .error(message)
                })
                .await;
                return Err(error);
            }
        };
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Finish)
                .orchestrator("SelfDiscover")
                .output_hash(content_hash(&answer))
        })
        .await;

        Ok(SelfDiscoverResult {
            answer,
            structures,
            used_structure,
        })
    }
}

#[async_trait]
impl Orchestrator for SelfDiscoverAgent {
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
        RunContext::new("self-discover-trace")
    }

    #[test]
    fn json_structures_are_parsed() {
        let parsed = parse_structures(
            r#"{"structures":[{"name":"decompose","steps":["split","solve each"]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "decompose");
        assert_eq!(parsed[0].steps, vec!["split", "solve each"]);
    }

    #[test]
    fn single_structure_and_delimiters_are_accepted() {
        let single = parse_structures(r#"{"structure":{"steps":["a","b"]}}"#).unwrap();
        assert_eq!(single[0].steps, vec!["a", "b"]);

        let delimited = parse_structures(
            r#"<<<STRUCTURE>>>{"name":"x","steps":["one"]}<<<END_STRUCTURE>>>
               <<<STRUCTURE>>>{"name":"y","steps":["two"]}<<<END_STRUCTURE>>>"#,
        )
        .unwrap();
        assert_eq!(delimited.len(), 2);
        assert_eq!(delimited[1].name, "y");
    }

    #[test]
    fn unparseable_structures_return_none() {
        assert!(parse_structures("I cannot help with that").is_none());
        assert!(parse_structures(r#"{"structures":[{"steps":[]}]}"#).is_none());
        assert!(parse_structures("<<<STRUCTURE>>>not json<<<END_STRUCTURE>>>").is_none());
    }

    #[tokio::test]
    async fn solver_receives_the_chosen_structure() {
        let composer = Scripted::new(vec![
            r#"{"structures":[{"name":"verify","steps":["check A","check B"]},
                                {"name":"other","steps":["nope"]}]}"#,
        ]);
        let solver = Scripted::new(vec!["42"]);
        let discover = SelfDiscoverAgent::new(composer, solver.clone(), SelfDiscoverConfig::new(3));

        let result = discover.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.answer, "42");
        assert_eq!(result.structures.len(), 2);
        assert_eq!(result.used_structure.name, "verify");

        let prompts = solver.seen();
        assert!(prompts[0].contains("check A"), "{}", prompts[0]);
        assert!(prompts[0].contains("check B"), "{}", prompts[0]);
    }

    #[tokio::test]
    async fn structures_are_capped() {
        let composer = Scripted::new(vec![
            r#"{"structures":[{"steps":["a"]},{"steps":["b"]},{"steps":["c"]}]}"#,
        ]);
        let solver = Scripted::new(vec!["done"]);
        let discover = SelfDiscoverAgent::new(composer, solver, SelfDiscoverConfig::new(2));

        let result = discover.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.structures.len(), 2);
        assert_eq!(result.structures[1].steps, vec!["b"]);
    }

    #[tokio::test]
    async fn unparseable_composer_output_is_an_error() {
        let composer = Scripted::new(vec!["no structure here"]);
        let solver = Scripted::new(vec!["unused"]);
        let discover = SelfDiscoverAgent::new(composer, solver, SelfDiscoverConfig::default());

        let err = discover.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(
            err.to_string().contains("unparseable reasoning structures"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let composer = Scripted::new(vec![r#"{"steps":["only"]}"#]);
        let solver = Scripted::new(vec!["answer"]);
        let discover = SelfDiscoverAgent::new(composer, solver, SelfDiscoverConfig::default());

        let answer = discover
            .run_with_context("goal".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "answer");
    }
}
