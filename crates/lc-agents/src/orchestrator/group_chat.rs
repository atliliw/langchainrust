//! v0.32.0: GroupChat — multi-round roundtable orchestration with a shared
//! transcript.
//!
//! [`Supervisor`](super::Supervisor) routes one objective to one worker per round
//! and feeds results back into a private scratchpad. [`GroupChat`] instead runs a
//! **shared conversation**: every participant sees everything said so far, and the
//! turn order is decided by a [`SpeakerSelector`] (round-robin, keyword rules, or a
//! router model). The discussion ends at `max_rounds`, when the router emits
//! [`GROUP_CHAT_FINISH`], or when [`Termination::Consensus`] is satisfied —
//! whichever comes first.
//!
//! Every participant is a leaf [`Orchestrator`] (its own executor / budget /
//! hooks), exactly like the Supervisor's workers. GroupChat only builds each
//! speaker's [`AgentTask`] and collects the output; it does not aggregate token
//! cost (each worker's executor already owns that).
//!
//! # Example
//!
//! ```rust,ignore
//! use lc_agents::orchestration::{
//!     GroupChat, GroupChatConfig, GroupParticipant, SpeakerSelector, Termination,
//! };
//!
//! let chat = GroupChat::new(
//!     vec![
//!         GroupParticipant::new("Planner", planner),
//!         GroupParticipant::new("Researcher", researcher).with_role("fact finder"),
//!         GroupParticipant::new("Writer", writer),
//!     ],
//!     GroupChatConfig {
//!         max_rounds: 6,
//!         selector: SpeakerSelector::RoundRobin,
//!         termination: Termination::MaxRounds,
//!     },
//! )?;
//!
//! let result = chat.run_detailed(AgentTask::new("brief on reranking"), &ctx).await?;
//! println!("{}", result.answer);
//! for message in &result.transcript {
//!     println!("[round {}] {}: {}", message.round, message.speaker, message.content);
//! }
//! ```

use async_trait::async_trait;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use super::group_chat_store::GroupChatTranscriptStore;
use super::{Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

/// Reserved speaker token: the router has concluded the discussion.
pub const GROUP_CHAT_FINISH: &str = "FINISH";

/// Marker a participant can emit to signal agreement under
/// [`Termination::Consensus`] (see [`consensus_score`]).
pub const CONSENSUS_PASS_MARKER: &str = "PASS";

/// A participant agent behind the [`Orchestrator`] trait.
type GroupAgent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// One participant at the roundtable.
///
/// `name` identifies the speaker in the transcript and is what a
/// [`SpeakerSelector`] refers to; names should be unique (the first match wins).
pub struct GroupParticipant {
    /// Display / routing name (e.g. `"Researcher"`).
    pub name: String,
    /// Optional role description handed to the agent in its prompt.
    pub role: Option<String>,
    /// The agent itself; runs a full leaf lifecycle behind the trait.
    pub agent: GroupAgent,
}

impl GroupParticipant {
    /// Creates a participant with only a name.
    pub fn new(name: impl Into<String>, agent: GroupAgent) -> Self {
        Self {
            name: name.into(),
            role: None,
            agent,
        }
    }

    /// Attaches a role description (shown to the agent in its task prompt).
    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role = Some(role.into());
        self
    }
}

impl fmt::Debug for GroupParticipant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroupParticipant")
            .field("name", &self.name)
            .field("role", &self.role)
            .finish_non_exhaustive()
    }
}

/// Chooses who speaks next.
#[derive(Clone)]
pub enum SpeakerSelector {
    /// Cycle through participants in registration order.
    RoundRobin,
    /// `(keyword, participant name)` rules, matched in order against the last
    /// message (or the objective before the first message). The first match wins;
    /// no match falls back to round-robin for that turn.
    Keyword(Vec<(String, String)>),
    /// Ask a router model, which sees the objective, participants, roles and the
    /// transcript, and answers with a decision parseable by
    /// [`parse_group_chat_decision`].
    Llm(GroupAgent),
}

impl SpeakerSelector {
    /// Convenience constructor for the LLM selector.
    pub fn llm(router: GroupAgent) -> Self {
        Self::Llm(router)
    }
}

impl fmt::Debug for SpeakerSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoundRobin => f.write_str("RoundRobin"),
            Self::Keyword(rules) => f.debug_tuple("Keyword").field(rules).finish(),
            Self::Llm(_) => f.write_str("Llm(..)"),
        }
    }
}

/// When the discussion should stop (in addition to the `max_rounds` hard cap).
///
/// The conditions are cumulative and the first one to fire wins:
///
/// - `max_rounds` always bounds the loop;
/// - a router decision of [`GROUP_CHAT_FINISH`] always stops the discussion
///   (a round-robin / keyword selector simply never produces one);
/// - [`Termination::Consensus`] additionally stops as soon as
///   [`consensus_score`] reaches `threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Termination {
    /// Stop when `max_rounds` is reached.
    MaxRounds,
    /// Stop when the router model emits `FINISH` (requires
    /// [`SpeakerSelector::Llm`]).
    ModeratorFinish,
    /// Stop when the latest messages agree, as scored by [`consensus_score`]
    /// (minimal, embedding-free first version).
    Consensus {
        /// Stop when the score is `>= threshold` (0.0..=1.0).
        threshold: f32,
    },
}

/// GroupChat configuration.
#[derive(Debug, Clone)]
pub struct GroupChatConfig {
    /// Maximum number of speaking rounds (clamped to at least 1).
    pub max_rounds: usize,
    /// Who speaks next.
    pub selector: SpeakerSelector,
    /// Additional stop condition.
    pub termination: Termination,
}

impl GroupChatConfig {
    /// Creates a configuration, clamping `max_rounds` to at least 1.
    pub fn new(max_rounds: usize, selector: SpeakerSelector, termination: Termination) -> Self {
        Self {
            max_rounds: max_rounds.max(1),
            selector,
            termination,
        }
    }
}

impl Default for GroupChatConfig {
    fn default() -> Self {
        Self {
            max_rounds: 6,
            selector: SpeakerSelector::RoundRobin,
            termination: Termination::MaxRounds,
        }
    }
}

/// What one transcript line represents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupMessageKind {
    /// A participant produced real output.
    #[default]
    Speak,
    /// A worker failed; `content` is a [`worker_failure_content`] placeholder and
    /// must not count as successful output.
    Failure,
    /// Terminal router decision; `content` is the final answer. Not a speaking
    /// turn.
    Finish,
}

impl GroupMessageKind {
    fn is_speak(&self) -> bool {
        matches!(self, Self::Speak)
    }
}

/// Prefix of the placeholder produced by [`worker_failure_content`].
const WORKER_FAILURE_PREFIX: &str = "[worker failed: ";

/// Speaker reserved for the durable terminal ([`GroupMessageKind::Finish`])
/// record. The leading NUL makes a collision with a real participant name
/// practically impossible.
const GROUP_CHAT_TERMINAL_SPEAKER: &str = "\u{0}group_chat:router";

/// One line of the shared transcript.
///
/// Serializable so durable stores ([`FileGroupChatTranscriptStore`], and any
/// third-party [`GroupChatTranscriptStore`]) can persist it as JSONL.
///
/// [`FileGroupChatTranscriptStore`]: super::FileGroupChatTranscriptStore
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GroupMessage {
    /// 1-based speaking round.
    pub round: usize,
    /// Participant name.
    pub speaker: String,
    /// What the participant produced this round (or the final answer for a
    /// terminal record).
    pub content: String,
    /// Role of this line. Transcripts written before this field existed decode
    /// as [`GroupMessageKind::Speak`], with legacy failure placeholders inferred
    /// from their content.
    #[serde(skip_serializing_if = "GroupMessageKind::is_speak")]
    pub kind: GroupMessageKind,
}

impl<'de> Deserialize<'de> for GroupMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            round: usize,
            speaker: String,
            content: String,
            #[serde(default)]
            kind: Option<GroupMessageKind>,
        }

        let raw = Raw::deserialize(deserializer)?;
        let kind = raw.kind.unwrap_or_else(|| {
            // Older transcripts have no `kind`; their failure placeholders must
            // still be distinguishable from real worker output so resume does
            // not mistake a fully failed run for a productive one.
            let is_legacy_failure =
                raw.content.starts_with(WORKER_FAILURE_PREFIX) && raw.content.ends_with(']');
            if is_legacy_failure {
                GroupMessageKind::Failure
            } else {
                GroupMessageKind::Speak
            }
        });
        Ok(Self {
            round: raw.round,
            speaker: raw.speaker,
            content: raw.content,
            kind,
        })
    }
}

/// Outcome of a full discussion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupChatResult {
    /// Final answer: the router's `FINISH` answer when it supplied one, otherwise
    /// the last successful speaker's message (failure placeholders are ignored).
    pub answer: String,
    /// Shared transcript in speaking order.
    pub transcript: Vec<GroupMessage>,
    /// Number of completed speaking rounds (`transcript.len()`).
    pub rounds: usize,
}

/// GroupChat error type.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GroupChatError {
    /// Construction requires at least one participant.
    #[error("GroupChat requires at least one participant")]
    EmptyParticipants,

    /// A selector named a participant that is not registered.
    #[error("GroupChat: unknown speaker '{0}'")]
    UnknownSpeaker(String),

    /// No round produced any content (only possible with `max_rounds == 0`,
    /// which [`GroupChatConfig`] clamps away).
    #[error("GroupChat: max rounds exceeded after {rounds} round(s)")]
    MaxRoundsExceeded {
        /// Rounds that actually ran.
        rounds: usize,
    },

    /// The LLM selector failed to call or to produce a parseable decision.
    #[error("GroupChat speaker selection failed: {0}")]
    SelectorFailed(String),

    /// A worker failed; the error keeps `speaker` and `round` so the failure is
    /// attributable instead of swallowed.
    ///
    /// Returned only when [`GroupChat::with_fail_fast`] is enabled, when every
    /// participant has failed at least once without producing a message, or when
    /// the selector / router itself fails.
    #[error("GroupChat worker '{speaker}' failed on round {round}: {source}")]
    WorkerFailed {
        /// Participant name.
        speaker: String,
        /// 1-based round.
        round: usize,
        /// Underlying agent error.
        #[source]
        source: AgentError,
    },

    /// A [`GroupChatTranscriptStore`] could not load, append or clear a message.
    #[error("GroupChat transcript store error: {0}")]
    TranscriptStore(String),

    /// Plain agent error propagated through [`From`].
    #[error(transparent)]
    Agent(#[from] AgentError),
}

/// A parsed router decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupChatDecision {
    /// The named participant speaks next.
    Next {
        /// Participant name.
        speaker: String,
    },
    /// The discussion ends with `answer`.
    Finish {
        /// Final answer (may be empty; the caller falls back to the last message).
        answer: String,
    },
}

/// Returns the text between two markers (trimmed), or `None` if a marker is missing.
fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let s = text.find(start)?;
    let rest = &text[s + start.len()..];
    let e = rest.find(end)?;
    Some(rest[..e].trim())
}

fn classify_decision(next: &str, answer: &str) -> GroupChatDecision {
    if next.eq_ignore_ascii_case(GROUP_CHAT_FINISH) {
        GroupChatDecision::Finish {
            answer: answer.to_string(),
        }
    } else {
        GroupChatDecision::Next {
            speaker: next.to_string(),
        }
    }
}

/// Parses the router model's output into a [`GroupChatDecision`].
///
/// Accepted formats (input trimmed first):
/// 1. JSON `{"next": "<participant>"}` or
///    `{"next": "FINISH", "answer": "<final answer>"}`.
/// 2. Delimited `<<<NEXT>>>name<<<END_NEXT>>>`, with an optional
///    `<<<ANSWER>>>...<<<END_ANSWER>>>` on finish.
///
/// Any other shape (including an empty `next`) returns `None`; the caller turns
/// that into [`GroupChatError::SelectorFailed`] rather than silently falling back
/// to round-robin.
pub fn parse_group_chat_decision(text: &str) -> Option<GroupChatDecision> {
    let text = text.trim();

    // 1. JSON
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        if let Some(next) = value.get("next").and_then(Value::as_str).map(str::trim) {
            if !next.is_empty() {
                let answer = value.get("answer").and_then(Value::as_str).unwrap_or("");
                return Some(classify_decision(next, answer));
            }
        }
    }

    // 2. Delimiters
    let next = between(text, "<<<NEXT>>>", "<<<END_NEXT>>>")?;
    if next.is_empty() {
        return None;
    }
    let answer = between(text, "<<<ANSWER>>>", "<<<END_ANSWER>>>").unwrap_or("");
    Some(classify_decision(next, answer))
}

/// Builds the router model's input: objective, participants, round and transcript.
///
/// The transcript is the piece that makes selection *conversational* — the router
/// chooses the next speaker from what has actually been said, not from a schedule.
pub fn group_chat_envelope(
    objective: &str,
    participants: &[GroupParticipant],
    round: usize,
    transcript: &[GroupMessage],
) -> String {
    let participants: Vec<Value> = participants
        .iter()
        .map(|p| json!({ "name": p.name, "role": p.role }))
        .collect();
    let transcript: Vec<Value> = transcript
        .iter()
        .map(|m| json!({ "round": m.round, "speaker": m.speaker, "content": m.content }))
        .collect();
    json!({
        "objective": objective,
        "participants": participants,
        "round": round,
        "transcript": transcript,
        "instruction": format!(
            "Choose the next speaker via {{\"next\":\"<participant name>\"}}, \
             or end the discussion via {{\"next\":\"{GROUP_CHAT_FINISH}\",\"answer\":\"<final answer>\"}}."
        ),
    })
    .to_string()
}

/// Normalizes text for consensus comparison (whitespace collapsed, lowercased).
fn normalize_content(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// True when the text contains a standalone [`CONSENSUS_PASS_MARKER`] token.
fn has_pass_marker(text: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .any(|token| token.eq_ignore_ascii_case(CONSENSUS_PASS_MARKER))
}

/// Minimal, embedding-free consensus score for [`Termination::Consensus`].
///
/// The first version deliberately stays deterministic and cheap:
///
/// - `1.0` when the latest message contains a standalone `PASS` marker (a
///   participant explicitly agrees);
/// - otherwise `1.0` when the two latest messages are identical after whitespace
///   collapsing and lowercasing;
/// - `0.0` in every other case (including transcripts shorter than two messages).
///
/// Anything in between is not modeled yet; a threshold in `(0.0, 1.0]` therefore
/// behaves like `1.0`. Embedding-based agreement is intentionally out of scope.
pub fn consensus_score(transcript: &[GroupMessage]) -> f32 {
    let Some(last) = transcript.last() else {
        return 0.0;
    };
    if has_pass_marker(&last.content) {
        return 1.0;
    }
    if transcript.len() < 2 {
        return 0.0;
    }
    let previous = &transcript[transcript.len() - 2];
    if normalize_content(&previous.content) == normalize_content(&last.content) {
        1.0
    } else {
        0.0
    }
}

/// Placeholder transcript line produced when a worker fails under the default
/// degradation policy.
///
/// The exact shape is `[worker failed: <speaker>: <error>]`. Because it is
/// appended to the shared transcript like any other turn, the next
/// [`SpeakerSelector`] (keyword rules in particular, on `"[worker failed:"`) can
/// see that the participant is unhealthy and route around it.
pub fn worker_failure_content(speaker: &str, error: &dyn fmt::Display) -> String {
    format!("{WORKER_FAILURE_PREFIX}{speaker}: {error}]")
}

/// Internal outcome of one selection step.
enum SpeakerChoice {
    Speak(String),
    Finish { answer: String },
}

/// Multi-round roundtable orchestrator (v0.32.0).
///
/// Each round selects a speaker, builds that participant's [`AgentTask`] with the
/// whole transcript, runs it, and appends the reply. The final answer is the last
/// message, or the router's `FINISH` answer when one was supplied.
///
/// # Durability
///
/// Attach a [`GroupChatTranscriptStore`] with
/// [`with_transcript_store`](GroupChat::with_transcript_store) and every message
/// is appended as soon as it is produced. A restarted run over the same store and
/// `run_id` reloads the transcript and resumes at `max(round) + 1`, so the
/// roundtable continues instead of restarting. `max_rounds` still bounds the
/// *global* round counter.
///
/// # Failure degradation
///
/// By default a failing worker does not abort the discussion: a
/// [`worker_failure_content`] placeholder (`[worker failed: <speaker>: <error>]`)
/// is appended and the next round proceeds, letting the selector route around the
/// participant. [`with_fail_fast(true)`](GroupChat::with_fail_fast) restores the
/// old behavior of returning [`GroupChatError::WorkerFailed`] immediately.
pub struct GroupChat {
    participants: Vec<GroupParticipant>,
    config: GroupChatConfig,
    transcript_store: Option<Arc<dyn GroupChatTranscriptStore>>,
    run_id: String,
    fail_fast: bool,
}

impl GroupChat {
    /// Builds a roundtable.
    ///
    /// # Errors
    /// Returns [`GroupChatError::EmptyParticipants`] when `participants` is empty.
    /// `config.max_rounds` is clamped to at least 1.
    pub fn new(
        participants: Vec<GroupParticipant>,
        config: GroupChatConfig,
    ) -> Result<Self, GroupChatError> {
        if participants.is_empty() {
            return Err(GroupChatError::EmptyParticipants);
        }
        Ok(Self {
            participants,
            config: GroupChatConfig::new(config.max_rounds, config.selector, config.termination),
            transcript_store: None,
            run_id: String::new(),
            fail_fast: false,
        })
    }

    /// Attaches a durable transcript store and the run id it is keyed by.
    ///
    /// With a store attached, [`run_detailed`](GroupChat::run_detailed) loads any
    /// transcript already recorded for `run_id`, resumes at `max(round) + 1`, and
    /// appends every new message as it is produced. Without one, the transcript
    /// stays confined to the returned [`GroupChatResult`].
    pub fn with_transcript_store(
        mut self,
        store: Arc<dyn GroupChatTranscriptStore>,
        run_id: impl Into<String>,
    ) -> Self {
        self.transcript_store = Some(store);
        self.run_id = run_id.into();
        self
    }

    /// Toggles hard-fail behavior for worker errors.
    ///
    /// `false` (the default) appends a [`worker_failure_content`] placeholder and
    /// keeps the roundtable going; `true` returns
    /// [`GroupChatError::WorkerFailed`] on the first failure.
    pub fn with_fail_fast(mut self, fail_fast: bool) -> Self {
        self.fail_fast = fail_fast;
        self
    }

    /// Whether worker errors abort the run (`true`) or degrade to a transcript
    /// placeholder (`false`, the default).
    pub fn fail_fast(&self) -> bool {
        self.fail_fast
    }

    /// Registered participants.
    pub fn participants(&self) -> &[GroupParticipant] {
        &self.participants
    }

    /// Active configuration.
    pub fn config(&self) -> &GroupChatConfig {
        &self.config
    }

    /// Run id the attached transcript store is keyed by (empty when no store is
    /// attached).
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Runs the full discussion and returns the transcript as well as the answer.
    ///
    /// With a transcript store attached, the existing transcript is loaded first
    /// and the discussion resumes at `max(round) + 1`. `rounds` on the result is
    /// the size of the whole transcript (prior runs included).
    pub async fn run_detailed(
        &self,
        input: AgentTask,
        ctx: &RunContext,
    ) -> Result<GroupChatResult, GroupChatError> {
        let objective = input.objective.clone();
        let max_rounds = self.config.max_rounds.max(1);
        let (mut transcript, terminal) = self.load_transcript()?;

        // A previously recorded FINISH is the run's terminal decision: return the
        // same answer without running the router or any worker again.
        if let Some(terminal) = terminal {
            let answer = terminal.content;
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Finish)
                    .orchestrator("GroupChat")
                    .output_hash(content_hash(&answer))
            })
            .await;
            return Ok(GroupChatResult {
                answer,
                rounds: transcript.len(),
                transcript,
            });
        }

        let start_round = transcript
            .iter()
            .map(|message| message.round)
            .max()
            .unwrap_or(0)
            + 1;

        // The previous run already used the whole round budget: report its
        // transcript instead of silently starting over.
        if start_round > max_rounds {
            let answer = transcript
                .iter()
                .rev()
                .find(|message| message.kind == GroupMessageKind::Speak)
                .map(|message| message.content.clone())
                .ok_or(GroupChatError::MaxRoundsExceeded {
                    rounds: transcript.len(),
                })?;
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Finish)
                    .orchestrator("GroupChat")
                    .output_hash(content_hash(&answer))
            })
            .await;
            return Ok(GroupChatResult {
                answer,
                rounds: transcript.len(),
                transcript,
            });
        }

        // Degradation bookkeeping (unused when `fail_fast` is on). Only a real
        // speaking turn counts as output: failure placeholders and terminal
        // records never do, so an all-workers-down resume still errors.
        let mut failed: HashSet<String> = HashSet::new();
        let mut produced = transcript
            .iter()
            .any(|message| message.kind == GroupMessageKind::Speak);
        let mut last_failure: Option<(String, usize, AgentError)> = None;

        for round in start_round..=max_rounds {
            if let Some(governor) = &ctx.governor {
                governor.check()?;
            }
            log::debug!(
                target: "lc_agents::orchestrator",
                "GroupChat round {}/{} participants={} trace_id={}",
                round,
                max_rounds,
                self.participants.len(),
                ctx.trace_id
            );

            let speaker = match self
                .select_speaker(&objective, round, &transcript, ctx)
                .await?
            {
                SpeakerChoice::Speak(speaker) => speaker,
                SpeakerChoice::Finish { answer } => {
                    let answer = if answer.trim().is_empty() {
                        transcript
                            .iter()
                            .rev()
                            .find(|m| m.kind == GroupMessageKind::Speak)
                            .map(|m| m.content.clone())
                            .unwrap_or_default()
                    } else {
                        answer
                    };
                    // Persist the terminal decision so a later resume returns the
                    // same answer without speaking again. Older transcripts have
                    // no such record and keep the previous resume behavior.
                    let terminal = GroupMessage {
                        round,
                        speaker: GROUP_CHAT_TERMINAL_SPEAKER.to_string(),
                        content: answer.clone(),
                        kind: GroupMessageKind::Finish,
                    };
                    self.persist_message(&terminal)?;
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Finish)
                            .orchestrator("GroupChat")
                            .output_hash(content_hash(&answer))
                    })
                    .await;
                    return Ok(GroupChatResult {
                        answer,
                        rounds: transcript.len(),
                        transcript,
                    });
                }
            };

            let select_step = ctx
                .record_with(|| {
                    DecisionEvent::new(DecisionKind::Select)
                        .orchestrator("GroupChat")
                        .round(round)
                        .to(speaker.clone())
                        .reason(self.selector_kind())
                })
                .await;
            let speaker_ctx = ctx.clone().with_parent_step(select_step);

            let participant = self
                .participant(&speaker)
                .ok_or_else(|| GroupChatError::UnknownSpeaker(speaker.clone()))?;
            let task = self.worker_task(participant, &objective, round, &transcript, &input);

            let child_task = task.objective().to_string();
            match speaker_ctx
                .run_child_string_with(speaker.clone(), child_task, |child_ctx| async move {
                    participant.agent.run_with_context(task, &child_ctx).await
                })
                .await
            {
                Ok(content) => {
                    let message = GroupMessage {
                        round,
                        speaker,
                        content,
                        kind: GroupMessageKind::Speak,
                    };
                    speaker_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Speak)
                                .orchestrator("GroupChat")
                                .round(round)
                                .from(message.speaker.clone())
                                .output_hash(content_hash(&message.content))
                        })
                        .await;
                    self.persist_message(&message)?;
                    transcript.push(message);
                    produced = true;

                    if self.reached_consensus(&transcript) {
                        log::debug!(
                            target: "lc_agents::orchestrator",
                            "GroupChat consensus reached on round {round} trace_id={}",
                            ctx.trace_id
                        );
                        let answer = transcript
                            .last()
                            .map(|m| m.content.clone())
                            .unwrap_or_default();
                        ctx.record_with(|| {
                            DecisionEvent::new(DecisionKind::Finish)
                                .orchestrator("GroupChat")
                                .round(round)
                                .output_hash(content_hash(&answer))
                        })
                        .await;
                        return Ok(GroupChatResult {
                            answer,
                            rounds: transcript.len(),
                            transcript,
                        });
                    }
                }
                Err(source) if self.fail_fast => {
                    speaker_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("GroupChat")
                                .round(round)
                                .from(speaker.clone())
                                .error(source.to_string())
                        })
                        .await;
                    return Err(GroupChatError::WorkerFailed {
                        speaker,
                        round,
                        source,
                    });
                }
                Err(source) => {
                    log::warn!(
                        target: "lc_agents::orchestrator",
                        "GroupChat worker '{speaker}' failed on round {round}; \
                         recording a placeholder and continuing: {source} trace_id={}",
                        ctx.trace_id
                    );
                    speaker_ctx
                        .record_with(|| {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("GroupChat")
                                .round(round)
                                .from(speaker.clone())
                                .error(source.to_string())
                        })
                        .await;
                    let message = GroupMessage {
                        round,
                        speaker: speaker.clone(),
                        content: worker_failure_content(&speaker, &source),
                        kind: GroupMessageKind::Failure,
                    };
                    failed.insert(speaker);
                    last_failure = Some((message.speaker.clone(), round, source));
                    self.persist_message(&message)?;
                    transcript.push(message);

                    // Every participant is down and nobody ever produced a real
                    // message: this is a failed run, not a degraded one.
                    if failed.len() >= self.participants.len() && !produced {
                        if let Some((speaker, round, source)) = last_failure.take() {
                            let message = source.to_string();
                            ctx.record_with(|| {
                                DecisionEvent::new(DecisionKind::Error)
                                    .orchestrator("GroupChat")
                                    .round(round)
                                    .from(speaker.clone())
                                    .error(message)
                            })
                            .await;
                            return Err(GroupChatError::WorkerFailed {
                                speaker,
                                round,
                                source,
                            });
                        }
                    }
                }
            }
        }

        if !produced {
            if let Some((speaker, round, source)) = last_failure.take() {
                let message = source.to_string();
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("GroupChat")
                        .round(round)
                        .from(speaker.clone())
                        .error(message)
                })
                .await;
                return Err(GroupChatError::WorkerFailed {
                    speaker,
                    round,
                    source,
                });
            }
        }

        let answer = transcript
            .iter()
            .rev()
            .find(|message| message.kind == GroupMessageKind::Speak)
            .map(|message| message.content.clone())
            .ok_or(GroupChatError::MaxRoundsExceeded {
                rounds: transcript.len(),
            })?;
        ctx.record_with(|| {
            DecisionEvent::new(DecisionKind::Finish)
                .orchestrator("GroupChat")
                .output_hash(content_hash(&answer))
        })
        .await;
        Ok(GroupChatResult {
            answer,
            rounds: transcript.len(),
            transcript,
        })
    }

    /// Loads the durable transcript when a store is attached.
    ///
    /// Returns the speaking transcript (including failure placeholders) and the
    /// last terminal decision, when the stored run already finished.
    fn load_transcript(&self) -> Result<(Vec<GroupMessage>, Option<GroupMessage>), GroupChatError> {
        let Some(store) = &self.transcript_store else {
            return Ok((Vec::new(), None));
        };
        let mut loaded = store.load(&self.run_id)?;
        // Stable sort: messages within a round keep their recorded order.
        loaded.sort_by_key(|message| message.round);
        let terminal = loaded
            .iter()
            .rev()
            .find(|message| message.kind == GroupMessageKind::Finish)
            .cloned();
        let transcript = loaded
            .into_iter()
            .filter(|message| message.kind != GroupMessageKind::Finish)
            .collect();
        Ok((transcript, terminal))
    }

    /// Appends one message to the durable transcript, if one is attached.
    fn persist_message(&self, message: &GroupMessage) -> Result<(), GroupChatError> {
        if let Some(store) = &self.transcript_store {
            store.append(&self.run_id, message)?;
        }
        Ok(())
    }

    async fn select_speaker(
        &self,
        objective: &str,
        round: usize,
        transcript: &[GroupMessage],
        ctx: &RunContext,
    ) -> Result<SpeakerChoice, GroupChatError> {
        match &self.config.selector {
            SpeakerSelector::RoundRobin => Ok(SpeakerChoice::Speak(
                self.participants[(round - 1) % self.participants.len()]
                    .name
                    .clone(),
            )),
            SpeakerSelector::Keyword(rules) => {
                let haystack = transcript
                    .last()
                    .map(|m| m.content.as_str())
                    .unwrap_or(objective);
                for (keyword, speaker) in rules {
                    if keyword.is_empty() {
                        continue;
                    }
                    if haystack.to_lowercase().contains(&keyword.to_lowercase()) {
                        if !self.has_participant(speaker) {
                            return Err(GroupChatError::UnknownSpeaker(speaker.clone()));
                        }
                        return Ok(SpeakerChoice::Speak(speaker.clone()));
                    }
                }
                // No keyword hit: fall back to round-robin for this turn.
                Ok(SpeakerChoice::Speak(
                    self.participants[(round - 1) % self.participants.len()]
                        .name
                        .clone(),
                ))
            }
            SpeakerSelector::Llm(router) => {
                let envelope =
                    group_chat_envelope(objective, &self.participants, round, transcript);
                let response = router
                    .run_with_context(AgentTask::new(envelope), ctx)
                    .await
                    .map_err(|e| {
                        GroupChatError::SelectorFailed(format!("router call (round {round}): {e}"))
                    })?;
                let decision = parse_group_chat_decision(&response).ok_or_else(|| {
                    GroupChatError::SelectorFailed(format!(
                        "unparseable decision (round {round}): {response}"
                    ))
                })?;
                match decision {
                    GroupChatDecision::Finish { answer } => Ok(SpeakerChoice::Finish { answer }),
                    GroupChatDecision::Next { speaker } => {
                        if !self.has_participant(&speaker) {
                            return Err(GroupChatError::UnknownSpeaker(speaker));
                        }
                        Ok(SpeakerChoice::Speak(speaker))
                    }
                }
            }
        }
    }

    /// Stable label of the configured speaker selector, recorded on `Select`.
    fn selector_kind(&self) -> &'static str {
        match &self.config.selector {
            SpeakerSelector::RoundRobin => "round_robin",
            SpeakerSelector::Keyword(_) => "keyword",
            SpeakerSelector::Llm(_) => "llm",
        }
    }

    fn reached_consensus(&self, transcript: &[GroupMessage]) -> bool {
        match self.config.termination {
            Termination::Consensus { threshold } => consensus_score(transcript) >= threshold,
            Termination::MaxRounds | Termination::ModeratorFinish => false,
        }
    }

    fn participant(&self, name: &str) -> Option<&GroupParticipant> {
        self.participants.iter().find(|p| p.name == name)
    }

    fn has_participant(&self, name: &str) -> bool {
        self.participant(name).is_some()
    }

    fn worker_task(
        &self,
        participant: &GroupParticipant,
        objective: &str,
        round: usize,
        transcript: &[GroupMessage],
        input: &AgentTask,
    ) -> AgentTask {
        let mut prompt = format!(
            "You are '{}'{} at a multi-agent roundtable (round {round}).\n\n",
            participant.name,
            participant
                .role
                .as_deref()
                .map(|role| format!(" ({role})"))
                .unwrap_or_default()
        );
        prompt.push_str("Overall objective:\n");
        prompt.push_str(objective);
        prompt.push_str("\n\nShared transcript so far:\n");
        if transcript.is_empty() {
            prompt.push_str("(no one has spoken yet)\n");
        } else {
            for message in transcript {
                prompt.push_str(&format!(
                    "[round {}] {}: {}\n",
                    message.round, message.speaker, message.content
                ));
            }
        }
        prompt.push_str(
            "\nContribute the next turn from your role. Build on what was said; \
             do not repeat earlier messages verbatim.",
        );

        // Keep the parent task's contract (expected output / tool allowlist) so
        // every participant stays inside the same constraints.
        let mut task = AgentTask::new(prompt);
        if let Some(expected) = &input.expected_output {
            task = task.with_expected_output(expected.clone());
        }
        task.with_allowed_tools(input.allowed_tools.clone())
    }
}

impl fmt::Debug for GroupChat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroupChat")
            .field(
                "participants",
                &self
                    .participants
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("config", &self.config)
            .field("run_id", &self.run_id)
            .field("durable_transcript", &self.transcript_store.is_some())
            .field("fail_fast", &self.fail_fast)
            .finish()
    }
}

#[async_trait]
impl Orchestrator for GroupChat {
    type Input = AgentTask;
    type Output = String;

    async fn run_with_context(
        &self,
        input: Self::Input,
        ctx: &RunContext,
    ) -> Result<Self::Output, AgentError> {
        self.run_detailed(input, ctx)
            .await
            .map(|result| result.answer)
            .map_err(|e| AgentError::Other(format!("GroupChat: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Seen {
        calls: Mutex<Vec<(String, String)>>,
    }

    impl Seen {
        fn record(&self, objective: String, trace_id: String) {
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((objective, trace_id));
        }

        fn calls(&self) -> Vec<(String, String)> {
            self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }
    }

    struct MockAgent {
        tag: &'static str,
        reply: &'static str,
        seen: Arc<Seen>,
        fail: bool,
    }

    #[async_trait]
    impl Orchestrator for MockAgent {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            task: Self::Input,
            ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            self.seen.record(task.objective, ctx.trace_id.clone());
            if self.fail {
                return Err(AgentError::Other(format!("{} exploded", self.tag)));
            }
            Ok(self.reply.to_string())
        }
    }

    fn mock_ref(tag: &'static str, reply: &'static str, seen: &Arc<Seen>) -> GroupAgent {
        Arc::new(MockAgent {
            tag,
            reply,
            seen: Arc::clone(seen),
            fail: false,
        })
    }

    fn mock(tag: &'static str, reply: &'static str) -> GroupAgent {
        mock_ref(tag, reply, &Arc::new(Seen::default()))
    }

    fn mock_fail(tag: &'static str) -> GroupAgent {
        Arc::new(MockAgent {
            tag,
            reply: "",
            seen: Arc::new(Seen::default()),
            fail: true,
        })
    }

    fn part(name: &str, tag: &'static str, reply: &'static str) -> GroupParticipant {
        GroupParticipant::new(name, mock(tag, reply))
    }

    struct MockRouter {
        response: &'static str,
    }

    #[async_trait]
    impl Orchestrator for MockRouter {
        type Input = AgentTask;
        type Output = String;

        async fn run_with_context(
            &self,
            _task: Self::Input,
            _ctx: &RunContext,
        ) -> Result<Self::Output, AgentError> {
            Ok(self.response.to_string())
        }
    }

    fn router(response: &'static str) -> GroupAgent {
        Arc::new(MockRouter { response })
    }

    fn ctx() -> RunContext {
        RunContext::new("trace-gc")
    }

    fn config(
        max_rounds: usize,
        selector: SpeakerSelector,
        termination: Termination,
    ) -> GroupChatConfig {
        GroupChatConfig {
            max_rounds,
            selector,
            termination,
        }
    }

    fn speakers(result: &GroupChatResult) -> Vec<&str> {
        result
            .transcript
            .iter()
            .map(|m| m.speaker.as_str())
            .collect()
    }

    fn four_participants() -> Vec<GroupParticipant> {
        vec![
            part("Planner", "planner", "plan"),
            part("Researcher", "researcher", "facts"),
            part("Critic", "critic", "issues"),
            part("Writer", "writer", "draft"),
        ]
    }

    #[tokio::test]
    async fn round_robin_order() {
        let chat = GroupChat::new(
            four_participants(),
            config(4, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("write a brief"), &ctx())
            .await
            .unwrap();

        assert_eq!(
            speakers(&result),
            vec!["Planner", "Researcher", "Critic", "Writer"]
        );
        assert_eq!(result.rounds, 4);
        assert_eq!(result.answer, "draft");
    }

    #[tokio::test]
    async fn keyword_selector() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Keyword(vec![
                    ("data".to_string(), "Researcher".to_string()),
                    ("draft".to_string(), "Writer".to_string()),
                ]),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("please check the DATA first"), &ctx())
            .await
            .unwrap();

        assert_eq!(speakers(&result), vec!["Researcher"]);
    }

    #[tokio::test]
    async fn keyword_fallback_round_robin() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Keyword(vec![(
                    "no-such-keyword".to_string(),
                    "Writer".to_string(),
                )]),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("unrelated objective"), &ctx())
            .await
            .unwrap();

        assert_eq!(speakers(&result), vec!["Planner"]);
    }

    #[tokio::test]
    async fn llm_selector_json() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Llm(router(r#"{"next":"Researcher"}"#)),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("find facts"), &ctx())
            .await
            .unwrap();

        assert_eq!(speakers(&result), vec!["Researcher"]);
    }

    #[tokio::test]
    async fn llm_selector_delimiter_fallback() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Llm(router("thinking... <<<NEXT>>>Critic<<<END_NEXT>>>")),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("critique the plan"), &ctx())
            .await
            .unwrap();

        assert_eq!(speakers(&result), vec!["Critic"]);
    }

    #[tokio::test]
    async fn llm_selector_invalid() {
        assert_eq!(parse_group_chat_decision("no decision here"), None);
        assert_eq!(parse_group_chat_decision(r#"{"next":""}"#), None);

        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Llm(router("I do not know")),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let err = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap_err();

        assert!(matches!(err, GroupChatError::SelectorFailed(_)), "{err:?}");
    }

    #[tokio::test]
    async fn unknown_speaker() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                1,
                SpeakerSelector::Llm(router(r#"{"next":"Ghost"}"#)),
                Termination::MaxRounds,
            ),
        )
        .unwrap();

        let err = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap_err();

        assert!(
            matches!(err, GroupChatError::UnknownSpeaker(ref name) if name == "Ghost"),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn max_rounds_stops() {
        let chat = GroupChat::new(
            four_participants(),
            config(2, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        assert_eq!(result.rounds, 2);
        assert_eq!(result.transcript.len(), 2);
        assert_eq!(speakers(&result), vec!["Planner", "Researcher"]);
    }

    #[tokio::test]
    async fn max_rounds_zero_clamps_to_one() {
        let chat = GroupChat::new(
            four_participants(),
            config(0, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        assert_eq!(chat.config().max_rounds, 1);
        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(result.rounds, 1);
    }

    #[tokio::test]
    async fn moderator_finish() {
        let chat = GroupChat::new(
            four_participants(),
            config(
                5,
                SpeakerSelector::Llm(router(r#"{"next":"FINISH","answer":"the final brief"}"#)),
                Termination::ModeratorFinish,
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        assert_eq!(result.answer, "the final brief");
        assert_eq!(result.rounds, 0);
        assert!(result.transcript.is_empty());
    }

    #[tokio::test]
    async fn fail_fast_propagates_worker_failed() {
        let chat = GroupChat::new(
            vec![
                part("Good", "good", "fine"),
                GroupParticipant::new("Bad", mock_fail("bad")),
            ],
            config(3, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap()
        .with_fail_fast(true);
        assert!(chat.fail_fast());

        let err = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap_err();

        match err {
            GroupChatError::WorkerFailed {
                speaker,
                round,
                source,
            } => {
                assert_eq!(speaker, "Bad");
                assert_eq!(round, 2);
                assert!(source.to_string().contains("bad exploded"), "{source}");
            }
            other => panic!("expected WorkerFailed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn worker_failure_degrades_and_chat_finishes() {
        let chat = GroupChat::new(
            vec![
                part("Good", "good", "fine"),
                GroupParticipant::new("Bad", mock_fail("bad")),
            ],
            config(3, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        assert_eq!(speakers(&result), vec!["Good", "Bad", "Good"]);
        assert_eq!(result.transcript[0].content, "fine");
        let degraded = &result.transcript[1].content;
        assert!(degraded.starts_with("[worker failed: Bad: "), "{degraded}");
        assert!(degraded.ends_with(']'), "{degraded}");
        assert!(degraded.contains("bad exploded"), "{degraded}");
        assert_eq!(result.rounds, 3);
        // The degraded placeholder does not replace a real answer.
        assert_eq!(result.answer, "fine");
    }

    #[tokio::test]
    async fn every_participant_failing_returns_worker_failed() {
        let chat = GroupChat::new(
            vec![
                GroupParticipant::new("A", mock_fail("a")),
                GroupParticipant::new("B", mock_fail("b")),
            ],
            config(5, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let err = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap_err();

        assert!(
            matches!(err, GroupChatError::WorkerFailed { .. }),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn transcript_store_resumes_from_next_round() {
        use crate::orchestrator::MemoryGroupChatTranscriptStore;

        let store = Arc::new(MemoryGroupChatTranscriptStore::new());

        let first = GroupChat::new(
            four_participants(),
            config(2, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap()
        .with_transcript_store(store.clone(), "resume-run");
        assert_eq!(first.run_id(), "resume-run");

        let first_result = first
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(speakers(&first_result), vec!["Planner", "Researcher"]);
        assert_eq!(store.load("resume-run").unwrap(), first_result.transcript);

        // A second instance over the same store must continue at round 3, not
        // restart the round-robin from round 1.
        let second = GroupChat::new(
            four_participants(),
            config(4, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap()
        .with_transcript_store(store.clone(), "resume-run");

        let second_result = second
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        let rounds: Vec<usize> = second_result.transcript.iter().map(|m| m.round).collect();
        assert_eq!(rounds, vec![1, 2, 3, 4]);
        assert_eq!(
            speakers(&second_result),
            vec!["Planner", "Researcher", "Critic", "Writer"]
        );
        assert_eq!(second_result.rounds, 4);
        assert_eq!(second_result.answer, "draft");
        assert_eq!(store.load("resume-run").unwrap(), second_result.transcript);

        // The round budget is exhausted: the stored transcript is reported back
        // without running another worker.
        let third = GroupChat::new(
            four_participants(),
            config(4, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap()
        .with_transcript_store(store.clone(), "resume-run");
        let third_result = third
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(third_result.transcript, second_result.transcript);
        assert_eq!(third_result.answer, "draft");
    }

    #[tokio::test]
    async fn resume_with_only_failure_placeholders_still_returns_worker_failed() {
        use crate::orchestrator::MemoryGroupChatTranscriptStore;

        let store = Arc::new(MemoryGroupChatTranscriptStore::new());
        store
            .append(
                "failed-run",
                &GroupMessage {
                    round: 1,
                    speaker: "A".to_string(),
                    content: worker_failure_content("A", &"boom"),
                    kind: GroupMessageKind::Failure,
                },
            )
            .unwrap();

        let chat = GroupChat::new(
            vec![
                GroupParticipant::new("A", mock_fail("a")),
                GroupParticipant::new("B", mock_fail("b")),
            ],
            config(3, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap()
        .with_transcript_store(store, "failed-run");

        // The loaded placeholder is not real output, so once both workers fail
        // again the all-workers-down guard must fire instead of returning the
        // placeholder as an answer.
        let err = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap_err();
        assert!(
            matches!(err, GroupChatError::WorkerFailed { .. }),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn terminal_finish_is_persisted_and_resumed_without_speaking() {
        use crate::orchestrator::MemoryGroupChatTranscriptStore;

        let store = Arc::new(MemoryGroupChatTranscriptStore::new());
        let first = GroupChat::new(
            four_participants(),
            config(
                5,
                SpeakerSelector::Llm(router(r#"{"next":"FINISH","answer":"the final brief"}"#)),
                Termination::ModeratorFinish,
            ),
        )
        .unwrap()
        .with_transcript_store(store.clone(), "finish-run");

        let first_result = first
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(first_result.answer, "the final brief");
        assert!(first_result.transcript.is_empty());

        let stored = store.load("finish-run").unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].kind, GroupMessageKind::Finish);
        assert_eq!(stored[0].content, "the final brief");

        // This router would keep Planner speaking if the terminal record were
        // ignored; the stored decision must win and no worker may run.
        let second = GroupChat::new(
            four_participants(),
            config(
                5,
                SpeakerSelector::Llm(router(r#"{"next":"Planner"}"#)),
                Termination::MaxRounds,
            ),
        )
        .unwrap()
        .with_transcript_store(store, "finish-run");

        let second_result = second
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(second_result.answer, "the final brief");
        assert!(second_result.transcript.is_empty());
    }

    #[tokio::test]
    async fn transcript_order() {
        let chat = GroupChat::new(
            vec![
                part("A", "a", "first"),
                part("B", "b", "second"),
                part("C", "c", "third"),
            ],
            config(3, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        let rounds: Vec<usize> = result.transcript.iter().map(|m| m.round).collect();
        let contents: Vec<&str> = result
            .transcript
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(rounds, vec![1, 2, 3]);
        assert_eq!(contents, vec!["first", "second", "third"]);
        assert_eq!(result.rounds, 3);
        assert_eq!(result.answer, "third");
    }

    #[test]
    fn empty_participants() {
        let err = GroupChat::new(vec![], GroupChatConfig::default()).unwrap_err();
        assert!(matches!(err, GroupChatError::EmptyParticipants), "{err:?}");
    }

    #[tokio::test]
    async fn trace_id_propagates() {
        let seen = Arc::new(Seen::default());
        let chat = GroupChat::new(
            vec![
                GroupParticipant::new("A", mock_ref("a", "first", &seen)),
                GroupParticipant::new("B", mock_ref("b", "second", &seen)),
            ],
            config(2, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        chat.run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        let calls = seen.calls();
        assert_eq!(calls.len(), 2);
        assert!(
            calls.iter().all(|(_, trace)| trace == "trace-gc"),
            "{calls:?}"
        );
    }

    #[tokio::test]
    async fn participant_sees_shared_transcript() {
        let seen = Arc::new(Seen::default());
        let chat = GroupChat::new(
            vec![
                GroupParticipant::new("A", mock_ref("a", "alpha", &seen)),
                GroupParticipant::new("B", mock_ref("b", "beta", &seen)),
            ],
            config(2, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        chat.run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        let calls = seen.calls();
        // Round 1 sees the objective; round 2's prompt contains round 1's output.
        assert!(!calls[0].0.contains("A: alpha"));
        assert!(calls[1].0.contains("[round 1] A: alpha"), "{}", calls[1].0);
    }

    #[tokio::test]
    async fn consensus_identical_messages_stops() {
        let chat = GroupChat::new(
            vec![part("A", "a", "AGREED"), part("B", "b", "AGREED")],
            config(
                5,
                SpeakerSelector::RoundRobin,
                Termination::Consensus { threshold: 1.0 },
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        // Two identical messages are needed before the score reaches 1.0.
        assert_eq!(result.rounds, 2);
        assert_eq!(result.answer, "AGREED");
    }

    #[tokio::test]
    async fn consensus_pass_marker_stops() {
        let chat = GroupChat::new(
            vec![part("A", "a", "looks good PASS"), part("B", "b", "later")],
            config(
                5,
                SpeakerSelector::RoundRobin,
                Termination::Consensus { threshold: 1.0 },
            ),
        )
        .unwrap();

        let result = chat
            .run_detailed(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();

        assert_eq!(result.rounds, 1);
        assert_eq!(result.answer, "looks good PASS");
    }

    #[test]
    fn consensus_score_basics() {
        assert_eq!(consensus_score(&[]), 0.0);

        let one = vec![GroupMessage {
            round: 1,
            speaker: "A".to_string(),
            content: "hello".to_string(),
            kind: GroupMessageKind::Speak,
        }];
        assert_eq!(consensus_score(&one), 0.0);

        let same = vec![
            GroupMessage {
                round: 1,
                speaker: "A".to_string(),
                content: "Same   Answer".to_string(),
                kind: GroupMessageKind::Speak,
            },
            GroupMessage {
                round: 2,
                speaker: "B".to_string(),
                content: "same answer".to_string(),
                kind: GroupMessageKind::Speak,
            },
        ];
        assert_eq!(consensus_score(&same), 1.0);

        let differ = vec![
            GroupMessage {
                round: 1,
                speaker: "A".to_string(),
                content: "one".to_string(),
                kind: GroupMessageKind::Speak,
            },
            GroupMessage {
                round: 2,
                speaker: "B".to_string(),
                content: "two".to_string(),
                kind: GroupMessageKind::Speak,
            },
        ];
        assert_eq!(consensus_score(&differ), 0.0);
    }

    #[test]
    fn parse_decisions() {
        assert_eq!(
            parse_group_chat_decision(r#"{"next":"Writer"}"#),
            Some(GroupChatDecision::Next {
                speaker: "Writer".to_string()
            })
        );
        assert_eq!(
            parse_group_chat_decision(r#"{"next":"finish","answer":"done"}"#),
            Some(GroupChatDecision::Finish {
                answer: "done".to_string()
            })
        );
        assert_eq!(
            parse_group_chat_decision("<<<NEXT>>>Planner<<<END_NEXT>>>"),
            Some(GroupChatDecision::Next {
                speaker: "Planner".to_string()
            })
        );
        assert_eq!(
            parse_group_chat_decision(
                "<<<NEXT>>>FINISH<<<END_NEXT>>>\n<<<ANSWER>>>ok<<<END_ANSWER>>>"
            ),
            Some(GroupChatDecision::Finish {
                answer: "ok".to_string()
            })
        );
        assert_eq!(parse_group_chat_decision(""), None);
    }

    /// The `Orchestrator` impl returns only the answer string.
    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let chat = GroupChat::new(
            vec![part("A", "a", "answer text")],
            config(1, SpeakerSelector::RoundRobin, Termination::MaxRounds),
        )
        .unwrap();

        let answer = chat
            .run_with_context(AgentTask::new("goal"), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "answer text");
    }
}
