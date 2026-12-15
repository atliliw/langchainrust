//! Swarm orchestrator (A4): decentralized handoff between agents.
//!
//! `Supervisor` keeps routing authority in one central model. A swarm has no
//! center: the active agent either answers, or hands control to one of the
//! agents it is allowed to reach. Context variables travel with the handoff, so
//! agent B sees what agent A learned without replaying the whole conversation.
//!
//! Protocol (the envelope tells the model exactly this):
//!
//! - answer in plain text → the run ends;
//! - or reply `{"handoff":"Name","reason":"...","context":{...}}` to transfer.
//!
//! Weaker models may use `<<<HANDOFF>>>Name<<<END_HANDOFF>>>` (optionally with
//! `<<<CONTEXT>>>{"k":"v"}<<<END_CONTEXT>>>`). Illegal targets are rejected;
//! handoffs are bounded by [`SwarmConfig::max_handoffs`], so a two-agent ping-pong
//! cannot loop forever.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use serde_json::{json, Map, Value};

use super::{Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// Marker used by the delimiter handoff fallback.
pub const SWARM_HANDOFF: &str = "HANDOFF";

/// One member of the swarm.
pub struct SwarmAgent {
    /// Unique name the model uses in a handoff.
    pub name: String,
    /// Optional role description forwarded in the envelope.
    pub instructions: Option<String>,
    /// The leaf orchestrator that produces text.
    pub agent: Agent,
    /// Names this agent may hand control to (empty = terminal agent).
    pub handoffs: Vec<String>,
}

impl fmt::Debug for SwarmAgent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwarmAgent")
            .field("name", &self.name)
            .field("instructions", &self.instructions)
            .field("handoffs", &self.handoffs)
            .finish_non_exhaustive()
    }
}

impl SwarmAgent {
    /// Creates a terminal agent (no outgoing handoffs).
    pub fn new(name: impl Into<String>, agent: Agent) -> Self {
        Self {
            name: name.into(),
            instructions: None,
            agent,
            handoffs: Vec::new(),
        }
    }

    /// Sets the role description.
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Replaces the handoff allowlist.
    pub fn with_handoffs(mut self, handoffs: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.handoffs = handoffs.into_iter().map(Into::into).collect();
        self
    }

    /// Appends one allowed handoff target.
    pub fn handoff_to(mut self, target: impl Into<String>) -> Self {
        self.handoffs.push(target.into());
        self
    }
}

/// Swarm configuration.
#[derive(Debug, Clone)]
pub struct SwarmConfig {
    /// Agent that receives the objective first.
    pub entry: String,
    /// Maximum number of handoffs before the run errors (at least 1).
    pub max_handoffs: usize,
}

impl SwarmConfig {
    /// Creates a configuration with the default handoff budget (8).
    pub fn new(entry: impl Into<String>) -> Self {
        Self {
            entry: entry.into(),
            max_handoffs: 8,
        }
    }

    /// Sets the handoff budget (clamped to at least 1).
    pub fn with_max_handoffs(mut self, max_handoffs: usize) -> Self {
        self.max_handoffs = max_handoffs.max(1);
        self
    }
}

/// One recorded control transfer.
#[derive(Debug, Clone, PartialEq)]
pub struct SwarmHandoff {
    /// Agent that gave up control.
    pub from: String,
    /// Agent that received it.
    pub to: String,
    /// 1-based round of the handing agent.
    pub round: usize,
    /// The model's reason, when provided.
    pub reason: Option<String>,
}

/// Swarm outcome.
#[derive(Debug, Clone)]
pub struct SwarmResult {
    /// Final answer from the agent that stopped the chain.
    pub answer: String,
    /// Name of the agent that produced the answer.
    pub agent: String,
    /// Transfers in order.
    pub handoffs: Vec<SwarmHandoff>,
    /// Context variables after all merges.
    pub context_variables: Map<String, Value>,
    /// Number of agent invocations.
    pub rounds: usize,
}

/// Swarm configuration / runtime errors.
#[derive(Debug, thiserror::Error)]
pub enum SwarmError {
    /// `Swarm::new` received no agents.
    #[error("swarm requires at least one agent")]
    EmptyAgents,
    /// Two agents share a name.
    #[error("duplicate swarm agent name: {0}")]
    DuplicateName(String),
    /// Entry or handoff target does not exist.
    #[error("unknown swarm agent: {0}")]
    UnknownAgent(String),
    /// The active agent tried to reach an agent outside its allowlist.
    #[error("agent {from} is not allowed to hand off to {to} (allowed: {allowed:?})")]
    HandoffNotAllowed {
        /// Handing agent.
        from: String,
        /// Rejected target.
        to: String,
        /// Targets the agent may reach.
        allowed: Vec<String>,
    },
    /// The handoff budget ran out.
    #[error("swarm exceeded {max} handoffs without a final answer")]
    MaxHandoffsExceeded {
        /// Configured budget.
        max: usize,
    },
    /// An agent invocation failed.
    #[error("agent {agent} failed on round {round}: {source}")]
    AgentFailed {
        /// Failing agent.
        agent: String,
        /// 1-based round.
        round: usize,
        /// Underlying error.
        source: AgentError,
    },
    /// Handoff markup was present but unusable.
    #[error("agent {agent} produced an unparseable handoff on round {round}: {response}")]
    UnparseableHandoff {
        /// Agent whose reply could not be parsed.
        agent: String,
        /// 1-based round.
        round: usize,
        /// Raw reply.
        response: String,
    },
    /// Run governor stopped the swarm (deadline, cancellation, or budget).
    #[error("swarm run stopped: {0}")]
    Governor(#[source] AgentError),
}

impl From<SwarmError> for AgentError {
    fn from(error: SwarmError) -> Self {
        AgentError::Other(error.to_string())
    }
}

/// What an agent decided to do.
#[derive(Debug, Clone, PartialEq)]
pub enum SwarmDecision {
    /// Stop and return this text.
    Answer(String),
    /// Transfer control.
    Handoff {
        /// Target agent name.
        target: String,
        /// Optional reason, forwarded in the history.
        reason: Option<String>,
        /// Context variables to merge.
        context: Map<String, Value>,
    },
}

/// Builds the envelope for one agent turn: objective, role, shared variables,
/// handoff history, and the targets this agent may reach.
pub fn swarm_envelope(
    objective: &str,
    agent: &SwarmAgent,
    context_variables: &Map<String, Value>,
    history: &[SwarmHandoff],
) -> String {
    let history: Vec<Value> = history
        .iter()
        .map(|handoff| {
            json!({
                "from": handoff.from,
                "to": handoff.to,
                "round": handoff.round,
                "reason": handoff.reason,
            })
        })
        .collect();
    let handoff_instruction = if agent.handoffs.is_empty() {
        "You are a terminal agent: answer the objective directly in plain text.".to_string()
    } else {
        format!(
            "Answer in plain text, or hand off by replying exactly \
             {{\"handoff\":\"<Name>\",\"reason\":\"...\",\"context\":{{...}}}}. \
             Allowed targets: {:?}.",
            agent.handoffs
        )
    };
    json!({
        "objective": objective,
        "agent": agent.name,
        "instructions": agent.instructions,
        "context_variables": context_variables,
        "handoff_history": history,
        "instruction": handoff_instruction,
    })
    .to_string()
}

/// Parses a swarm reply. JSON is tried first; the delimiter form is the
/// fallback. Anything without handoff markup is a final answer.
pub fn parse_swarm_decision(text: &str) -> Option<SwarmDecision> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Ok(Value::Object(object)) = serde_json::from_str::<Value>(trimmed) {
        if let Some(target) = object.get("handoff").and_then(Value::as_str) {
            let target = target.trim();
            if target.is_empty() {
                return None;
            }
            let reason = object
                .get("reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|reason| !reason.is_empty())
                .map(str::to_string);
            let context = object
                .get("context")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            return Some(SwarmDecision::Handoff {
                target: target.to_string(),
                reason,
                context,
            });
        }
        if let Some(answer) = object.get("answer").and_then(Value::as_str) {
            return Some(SwarmDecision::Answer(answer.to_string()));
        }
    }

    if let Some(start) = trimmed.find("<<<HANDOFF>>>") {
        let after = &trimmed[start + "<<<HANDOFF>>>".len()..];
        let end = after.find("<<<END_HANDOFF>>>")?;
        let target = after[..end].trim();
        if target.is_empty() {
            return None;
        }
        let rest = &after[end + "<<<END_HANDOFF>>>".len()..];
        let context = rest
            .find("<<<CONTEXT>>>")
            .and_then(|context_start| {
                let after_context = &rest[context_start + "<<<CONTEXT>>>".len()..];
                let context_end = after_context.find("<<<END_CONTEXT>>>")?;
                serde_json::from_str::<Value>(after_context[..context_end].trim()).ok()
            })
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        return Some(SwarmDecision::Handoff {
            target: target.to_string(),
            reason: None,
            context,
        });
    }

    Some(SwarmDecision::Answer(trimmed.to_string()))
}

/// Decentralized handoff orchestrator (A4).
pub struct Swarm {
    agents: Vec<SwarmAgent>,
    config: SwarmConfig,
}

impl fmt::Debug for Swarm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Swarm")
            .field("agents", &self.agents)
            .field("config", &self.config)
            .finish()
    }
}

impl Swarm {
    /// Validates names, the entry agent, and every handoff target.
    pub fn new(agents: Vec<SwarmAgent>, config: SwarmConfig) -> Result<Self, SwarmError> {
        if agents.is_empty() {
            return Err(SwarmError::EmptyAgents);
        }
        for (index, agent) in agents.iter().enumerate() {
            if agents[..index].iter().any(|other| other.name == agent.name) {
                return Err(SwarmError::DuplicateName(agent.name.clone()));
            }
        }
        if !agents.iter().any(|agent| agent.name == config.entry) {
            return Err(SwarmError::UnknownAgent(config.entry.clone()));
        }
        for agent in &agents {
            for target in &agent.handoffs {
                if !agents.iter().any(|candidate| &candidate.name == target) {
                    return Err(SwarmError::UnknownAgent(target.clone()));
                }
            }
        }
        Ok(Self { agents, config })
    }

    /// Configured agents, in declaration order.
    pub fn agents(&self) -> &[SwarmAgent] {
        &self.agents
    }

    /// Active configuration.
    pub fn config(&self) -> &SwarmConfig {
        &self.config
    }

    fn agent(&self, name: &str) -> Option<&SwarmAgent> {
        self.agents.iter().find(|agent| agent.name == name)
    }

    /// Runs the handoff chain and returns the final answer plus the history.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<SwarmResult, SwarmError> {
        let mut current = self.config.entry.clone();
        let mut current_ctx = ctx.clone();
        let mut context_variables = Map::new();
        let mut handoffs: Vec<SwarmHandoff> = Vec::new();
        let mut rounds = 0usize;

        loop {
            ctx.check_governor().map_err(SwarmError::Governor)?;
            let agent = match self.agent(&current) {
                Some(agent) => agent,
                None => {
                    let message = format!("unknown swarm agent '{current}'");
                    current_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("Swarm")
                                .from(current.clone())
                                .error(message)
                        })
                        .await;
                    return Err(SwarmError::UnknownAgent(current.clone()));
                }
            };
            rounds += 1;
            log::debug!(
                target: "lc_agents::swarm",
                "round {} agent={} trace_id={}",
                rounds,
                agent.name,
                ctx.trace_id
            );

            let envelope = swarm_envelope(objective, agent, &context_variables, &handoffs);
            let envelope_hash = ctx.ledger.is_some().then(|| content_hash(&envelope));
            let child_task = envelope.clone();
            let child_agent = agent.name.clone();
            let reply = match current_ctx
                .run_child_string_with(child_agent, child_task, |child_ctx| async move {
                    agent
                        .agent
                        .run_with_context(AgentTask::new(envelope), &child_ctx)
                        .await
                })
                .await
            {
                Ok(reply) => reply,
                Err(source) => {
                    let message = format!(
                        "swarm agent '{}' failed on round {rounds}: {source}",
                        agent.name
                    );
                    current_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("Swarm")
                                .round(rounds)
                                .from(agent.name.clone())
                                .error(message)
                        })
                        .await;
                    return Err(SwarmError::AgentFailed {
                        agent: agent.name.clone(),
                        round: rounds,
                        source,
                    });
                }
            };

            match parse_swarm_decision(&reply) {
                Some(SwarmDecision::Answer(answer)) => {
                    current_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Finish)
                                .orchestrator("Swarm")
                                .round(rounds)
                                .from(agent.name.clone())
                                .output_hash(content_hash(&answer))
                        })
                        .await;
                    return Ok(SwarmResult {
                        answer,
                        agent: agent.name.clone(),
                        handoffs,
                        context_variables,
                        rounds,
                    });
                }
                Some(SwarmDecision::Handoff {
                    target,
                    reason,
                    context,
                }) => {
                    if !agent.handoffs.iter().any(|allowed| allowed == &target) {
                        let message = format!(
                            "swarm agent '{}' may not hand off to '{target}' on round {rounds}",
                            agent.name
                        );
                        current_ctx
                            .record_with(|| {
                                DecisionEvent::new(DecisionKind::Error)
                                    .orchestrator("Swarm")
                                    .round(rounds)
                                    .from(agent.name.clone())
                                    .to(target.clone())
                                    .error(message)
                            })
                            .await;
                        return Err(SwarmError::HandoffNotAllowed {
                            from: agent.name.clone(),
                            to: target,
                            allowed: agent.handoffs.clone(),
                        });
                    }
                    if handoffs.len() >= self.config.max_handoffs {
                        let message = format!(
                            "swarm exceeded its {}-handoff budget on round {rounds}",
                            self.config.max_handoffs
                        );
                        current_ctx
                            .record_with(|| {
                                DecisionEvent::new(DecisionKind::Error)
                                    .orchestrator("Swarm")
                                    .round(rounds)
                                    .from(agent.name.clone())
                                    .to(target.clone())
                                    .error(message)
                            })
                            .await;
                        return Err(SwarmError::MaxHandoffsExceeded {
                            max: self.config.max_handoffs,
                        });
                    }
                    for (key, value) in context {
                        context_variables.insert(key, value);
                    }
                    let reason_for_event = reason.clone();
                    handoffs.push(SwarmHandoff {
                        from: agent.name.clone(),
                        to: target.clone(),
                        round: rounds,
                        reason,
                    });
                    let handoff_step = current_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Handoff)
                                .orchestrator("Swarm")
                                .round(rounds)
                                .from(agent.name.clone())
                                .to(target.clone())
                                .maybe_reason(reason_for_event)
                                .input_hash(envelope_hash.clone().unwrap_or_default())
                        })
                        .await;
                    current = target;
                    current_ctx = ctx.clone().with_parent_step(handoff_step);
                }
                None => {
                    let message = format!(
                        "swarm agent '{}' produced an unparseable handoff on round {rounds}",
                        agent.name
                    );
                    current_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("Swarm")
                                .round(rounds)
                                .from(agent.name.clone())
                                .error(message)
                        })
                        .await;
                    return Err(SwarmError::UnparseableHandoff {
                        agent: agent.name.clone(),
                        round: rounds,
                        response: reply,
                    });
                }
            }
        }
    }
}

#[async_trait]
impl Orchestrator for Swarm {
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
        RunContext::new("swarm-trace")
    }

    fn swarm(agents: Vec<SwarmAgent>, config: SwarmConfig) -> Swarm {
        Swarm::new(agents, config).unwrap()
    }

    #[tokio::test]
    async fn handoff_chain_reaches_final_answer() {
        let a = Scripted::new(vec![
            r#"{"handoff":"B","reason":"needs research","context":{"lang":"fr"}}"#,
        ]);
        let b = Scripted::new(vec![r#"<<<HANDOFF>>>C<<<END_HANDOFF>>>"#]);
        let c = Scripted::new(vec!["final answer"]);
        let chain = swarm(
            vec![
                SwarmAgent::new("A", a.clone()).handoff_to("B"),
                SwarmAgent::new("B", b.clone()).handoff_to("C"),
                SwarmAgent::new("C", c.clone()),
            ],
            SwarmConfig::new("A"),
        );

        let result = chain.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.answer, "final answer");
        assert_eq!(result.agent, "C");
        assert_eq!(result.rounds, 3);
        assert_eq!(result.handoffs.len(), 2);
        assert_eq!(result.handoffs[0].from, "A");
        assert_eq!(result.handoffs[0].to, "B");
        assert_eq!(result.context_variables["lang"], json!("fr"));
    }

    #[tokio::test]
    async fn context_variables_are_visible_to_the_next_agent() {
        let a = Scripted::new(vec![r#"{"handoff":"B","context":{"city":"Paris"}}"#]);
        let b = Scripted::new(vec!["done"]);
        let chain = swarm(
            vec![
                SwarmAgent::new("A", a.clone()).handoff_to("B"),
                SwarmAgent::new("B", b.clone()),
            ],
            SwarmConfig::new("A"),
        );

        chain.run_detailed("goal", &ctx()).await.unwrap();
        let prompts = b.seen();
        assert!(prompts[0].contains("Paris"), "{}", prompts[0]);
    }

    #[tokio::test]
    async fn handoff_loop_is_capped() {
        let a = Scripted::new(vec![r#"{"handoff":"B"}"#; 4]);
        let b = Scripted::new(vec![r#"{"handoff":"A"}"#; 4]);
        let chain = swarm(
            vec![
                SwarmAgent::new("A", a).handoff_to("B"),
                SwarmAgent::new("B", b).handoff_to("A"),
            ],
            SwarmConfig::new("A").with_max_handoffs(3),
        );

        let err = chain.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(
            matches!(err, SwarmError::MaxHandoffsExceeded { max: 3 }),
            "{err}"
        );
    }

    #[tokio::test]
    async fn handoff_must_be_allowed() {
        let a = Scripted::new(vec![r#"{"handoff":"C"}"#]);
        let b = Scripted::new(vec!["unused"]);
        let c = Scripted::new(vec!["unused"]);
        let chain = swarm(
            vec![
                SwarmAgent::new("A", a).handoff_to("B"),
                SwarmAgent::new("B", b),
                SwarmAgent::new("C", c),
            ],
            SwarmConfig::new("A"),
        );

        let err = chain.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(matches!(err, SwarmError::HandoffNotAllowed { .. }), "{err}");
    }

    #[test]
    fn unknown_handoff_target_is_rejected_at_construction() {
        let a = Scripted::new(vec!["unused"]);
        let err = Swarm::new(
            vec![SwarmAgent::new("A", a).handoff_to("missing")],
            SwarmConfig::new("A"),
        )
        .unwrap_err();
        assert!(matches!(err, SwarmError::UnknownAgent(_)), "{err}");
    }

    #[test]
    fn duplicate_agent_names_are_rejected() {
        let a = Scripted::new(vec!["unused"]);
        let b = Scripted::new(vec!["unused"]);
        let err = Swarm::new(
            vec![SwarmAgent::new("A", a), SwarmAgent::new("A", b)],
            SwarmConfig::new("A"),
        )
        .unwrap_err();
        assert!(matches!(err, SwarmError::DuplicateName(_)), "{err}");
    }

    #[test]
    fn missing_entry_is_rejected() {
        let a = Scripted::new(vec!["unused"]);
        let err = Swarm::new(vec![SwarmAgent::new("A", a)], SwarmConfig::new("nope")).unwrap_err();
        assert!(matches!(err, SwarmError::UnknownAgent(_)), "{err}");
    }

    #[test]
    fn empty_swarm_is_rejected() {
        let err = Swarm::new(Vec::new(), SwarmConfig::new("A")).unwrap_err();
        assert!(matches!(err, SwarmError::EmptyAgents), "{err}");
    }

    #[tokio::test]
    async fn plain_text_is_a_final_answer() {
        let a = Scripted::new(vec!["the answer"]);
        let chain = swarm(vec![SwarmAgent::new("A", a)], SwarmConfig::new("A"));

        let result = chain.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(result.answer, "the answer");
        assert!(result.handoffs.is_empty());
    }

    #[test]
    fn json_answer_is_unwrapped() {
        assert_eq!(
            parse_swarm_decision(r#"{"answer":"42"}"#),
            Some(SwarmDecision::Answer("42".to_string()))
        );
    }

    #[test]
    fn delimiter_context_is_parsed() {
        assert_eq!(
            parse_swarm_decision(
                r#"<<<HANDOFF>>>B<<<END_HANDOFF>>><<<CONTEXT>>>{"k":1}<<<END_CONTEXT>>>"#
            ),
            Some(SwarmDecision::Handoff {
                target: "B".to_string(),
                reason: None,
                context: json!({"k": 1}).as_object().cloned().unwrap(),
            })
        );
    }

    #[test]
    fn empty_handoff_target_is_unparseable() {
        assert_eq!(parse_swarm_decision("<<<HANDOFF>>><<<END_HANDOFF>>>"), None);
        assert_eq!(parse_swarm_decision("   "), None);
    }

    #[tokio::test]
    async fn agent_failure_keeps_agent_and_round() {
        let a = Scripted::new(Vec::new());
        let chain = swarm(vec![SwarmAgent::new("A", a)], SwarmConfig::new("A"));

        let err = chain.run_detailed("goal", &ctx()).await.unwrap_err();
        match err {
            SwarmError::AgentFailed { agent, round, .. } => {
                assert_eq!(agent, "A");
                assert_eq!(round, 1);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let a = Scripted::new(vec!["answer"]);
        let chain = swarm(vec![SwarmAgent::new("A", a)], SwarmConfig::new("A"));

        let answer = chain
            .run_with_context("goal".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "answer");
    }
}
