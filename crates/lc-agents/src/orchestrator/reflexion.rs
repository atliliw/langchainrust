//! Reflexion orchestrator (A1): act → evaluate → self-reflect → retry.
//!
//! [`ReviewOrchestrator`](super::ReviewOrchestrator) retries with the reviewer's
//! feedback. Reflexion goes one step further: on failure a **reflector** model
//! turns the feedback into a concise, reusable lesson, and every later attempt
//! receives the accumulated reflections. The loop stops on the first passing
//! verdict or at `max_attempts`, and returns every attempt (answer, verdict,
//! reflection) so callers can inspect *why* it converged or did not.
//!
//! Composition:
//!
//! - **actor** — produces the answer (`Input=AgentTask, Output=String`);
//! - **evaluator** — judges it and returns a review verdict parseable by
//!   [`parse_review_verdict`](super::parse_review_verdict);
//! - **reflector** — turns the failure feedback into a lesson for the next try.

use async_trait::async_trait;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use serde_json::{json, Value};
use std::sync::Arc;

use super::{parse_review_verdict, Orchestrator, RunContext};
use crate::task::AgentTask;
use crate::AgentError;

type Agent = Arc<dyn Orchestrator<Input = AgentTask, Output = String>>;

/// Reflexion configuration.
#[derive(Debug, Clone)]
pub struct ReflexionConfig {
    /// Maximum attempts (actor runs), clamped to at least 1.
    pub max_attempts: usize,
}

impl ReflexionConfig {
    /// Creates a configuration, clamping `max_attempts` to at least 1.
    pub fn new(max_attempts: usize) -> Self {
        Self {
            max_attempts: max_attempts.max(1),
        }
    }
}

impl Default for ReflexionConfig {
    fn default() -> Self {
        Self::new(3)
    }
}

/// One completed attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflexionAttempt {
    /// 1-based attempt number.
    pub attempt: usize,
    /// The actor's answer.
    pub answer: String,
    /// Whether the evaluator accepted it.
    pub passed: bool,
    /// Evaluator score in `0.0..=1.0`, when the verdict included one.
    pub score: Option<f32>,
    /// Evaluator feedback (empty when it passed).
    pub feedback: String,
    /// Reflection produced after a failed attempt (absent on the final/passing one).
    pub reflection: Option<String>,
}

/// Full Reflexion outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct ReflexionResult {
    /// Final answer (passing answer, or the last attempt when out of attempts).
    pub answer: String,
    /// Every attempt in order.
    pub attempts: Vec<ReflexionAttempt>,
    /// Whether the final attempt passed.
    pub success: bool,
}

impl ReflexionResult {
    /// Number of attempts actually run.
    pub fn rounds(&self) -> usize {
        self.attempts.len()
    }
}

/// Builds the actor's task prompt, including every prior reflection.
pub fn reflexion_actor_envelope(objective: &str, reflections: &[String]) -> String {
    let mut prompt = format!(
        "Objective:\n{objective}\n\n\
         Previous reflections from failed attempts (learn from them):\n"
    );
    if reflections.is_empty() {
        prompt.push_str("(none yet)\n");
    } else {
        for (index, reflection) in reflections.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", index + 1, reflection));
        }
    }
    prompt.push_str("\nNow provide your best attempt at the objective.");
    prompt
}

/// Builds the evaluator's JSON envelope.
pub fn reflexion_eval_envelope(objective: &str, answer: &str) -> String {
    json!({
        "objective": objective,
        "answer": answer,
        "instruction": "Judge whether the answer fully satisfies the objective. \
                        Reply with {\"passed\": true} or \
                        {\"passed\": false, \"feedback\": \"...\", \"score\": 0.0}."
    })
    .to_string()
}

/// Builds the reflector's JSON envelope.
pub fn reflexion_reflect_envelope(
    objective: &str,
    failed_answer: &str,
    feedback: &str,
    previous_reflections: &[String],
) -> String {
    json!({
        "objective": objective,
        "failed_answer": failed_answer,
        "feedback": feedback,
        "previous_reflections": previous_reflections,
        "instruction": "Write one concise, actionable lesson for the next attempt. \
                        Do not repeat the failed answer; do not restate the feedback verbatim."
    })
    .to_string()
}

fn parse_score(text: &str) -> Option<f32> {
    let value: Value = serde_json::from_str(text.trim()).ok()?;
    value
        .get("score")
        .and_then(Value::as_f64)
        .map(|score| score as f32)
}

/// Reflexion orchestrator (A1).
pub struct ReflexionAgent {
    actor: Agent,
    evaluator: Agent,
    reflector: Agent,
    config: ReflexionConfig,
}

impl ReflexionAgent {
    /// Builds the orchestrator.
    pub fn new(actor: Agent, evaluator: Agent, reflector: Agent, config: ReflexionConfig) -> Self {
        Self {
            actor,
            evaluator,
            reflector,
            config: ReflexionConfig::new(config.max_attempts),
        }
    }

    /// Active configuration.
    pub fn config(&self) -> &ReflexionConfig {
        &self.config
    }

    /// Runs the act → evaluate → reflect loop.
    pub async fn run_detailed(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<ReflexionResult, AgentError> {
        let mut reflections: Vec<String> = Vec::new();
        let mut attempts: Vec<ReflexionAttempt> = Vec::new();

        for attempt in 1..=self.config.max_attempts {
            ctx.check_governor()?;
            log::debug!(
                target: "lc_agents::reflexion",
                "attempt {}/{} trace_id={}",
                attempt,
                self.config.max_attempts,
                ctx.trace_id
            );

            let actor_task = AgentTask::new(reflexion_actor_envelope(objective, &reflections));
            let actor_child_task = actor_task.objective().to_string();
            let answer = match ctx
                .run_child_string_with("actor", actor_child_task, |child_ctx| async move {
                    self.actor.run_with_context(actor_task, &child_ctx).await
                })
                .await
            {
                Ok(answer) => answer,
                Err(error) => {
                    let message = format!("Reflexion actor failed on attempt {attempt}: {error}");
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Reflexion")
                            .round(attempt)
                            .error(message)
                    })
                    .await;
                    return Err(error);
                }
            };

            let eval_task = AgentTask::new(reflexion_eval_envelope(objective, &answer));
            let eval_child_task = eval_task.objective().to_string();
            let verdict_text = match ctx
                .run_child_string_with("evaluator", eval_child_task, |child_ctx| async move {
                    self.evaluator.run_with_context(eval_task, &child_ctx).await
                })
                .await
            {
                Ok(verdict) => verdict,
                Err(error) => {
                    let message =
                        format!("Reflexion evaluator failed on attempt {attempt}: {error}");
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Reflexion")
                            .round(attempt)
                            .error(message)
                    })
                    .await;
                    return Err(error);
                }
            };
            let verdict = match parse_review_verdict(&verdict_text) {
                Some(verdict) => verdict,
                None => {
                    let message = format!(
                        "Reflexion: unparseable evaluation on attempt {attempt}: {verdict_text}"
                    );
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Reflexion")
                            .round(attempt)
                            .error(message.clone())
                    })
                    .await;
                    return Err(AgentError::Other(message));
                }
            };
            let score = parse_score(&verdict_text);
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Attempt)
                    .orchestrator("Reflexion")
                    .round(attempt)
                    .from("actor")
                    .reason(verdict.feedback.clone())
                    .output_hash(content_hash(&answer))
            })
            .await;

            if verdict.passed || attempt == self.config.max_attempts {
                ctx.record_with(|| {
                    DecisionEvent::new(DecisionKind::Finish)
                        .orchestrator("Reflexion")
                        .round(attempt)
                        .output_hash(content_hash(&answer))
                })
                .await;
                attempts.push(ReflexionAttempt {
                    attempt,
                    answer: answer.clone(),
                    passed: verdict.passed,
                    score,
                    feedback: verdict.feedback,
                    reflection: None,
                });
                return Ok(ReflexionResult {
                    answer,
                    attempts,
                    success: verdict.passed,
                });
            }

            let reflect_task = AgentTask::new(reflexion_reflect_envelope(
                objective,
                &answer,
                &verdict.feedback,
                &reflections,
            ));
            let reflect_child_task = reflect_task.objective().to_string();
            let reflection = match ctx
                .run_child_string_with("reflector", reflect_child_task, |child_ctx| async move {
                    self.reflector
                        .run_with_context(reflect_task, &child_ctx)
                        .await
                })
                .await
            {
                Ok(reflection) => reflection,
                Err(error) => {
                    let message =
                        format!("Reflexion reflector failed on attempt {attempt}: {error}");
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Reflexion")
                            .round(attempt)
                            .error(message)
                    })
                    .await;
                    return Err(error);
                }
            };
            reflections.push(reflection.clone());
            attempts.push(ReflexionAttempt {
                attempt,
                answer,
                passed: false,
                score,
                feedback: verdict.feedback,
                reflection: Some(reflection),
            });
        }

        // `max_attempts >= 1` and the final iteration always returns, so this is
        // only reachable if the loop bounds are ever changed incorrectly.
        Err(AgentError::Other(
            "Reflexion: loop ended without an attempt".to_string(),
        ))
    }
}

#[async_trait]
impl Orchestrator for ReflexionAgent {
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

    fn agent(script: &Arc<Scripted>) -> Agent {
        script.clone()
    }

    fn ctx() -> RunContext {
        RunContext::new("reflexion-trace")
    }

    #[tokio::test]
    async fn passes_on_first_attempt() {
        let actor = Scripted::new(vec!["answer"]);
        let evaluator = Scripted::new(vec![r#"{"passed":true,"score":1.0}"#]);
        let reflector = Scripted::new(vec!["unused"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::new(3),
        );

        let result = reflexion.run_detailed("goal", &ctx()).await.unwrap();
        assert!(result.success);
        assert_eq!(result.answer, "answer");
        assert_eq!(result.rounds(), 1);
        assert_eq!(result.attempts[0].score, Some(1.0));
        assert!(result.attempts[0].reflection.is_none());
        assert!(reflector.seen().is_empty());
    }

    #[tokio::test]
    async fn retries_with_reflection_and_succeeds() {
        let actor = Scripted::new(vec!["bad answer", "good answer"]);
        let evaluator = Scripted::new(vec![
            r#"{"passed":false,"feedback":"missing facts","score":0.2}"#,
            r#"{"passed":true,"score":0.9}"#,
        ]);
        let reflector = Scripted::new(vec!["add the missing facts"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::new(3),
        );

        let result = reflexion.run_detailed("goal", &ctx()).await.unwrap();
        assert!(result.success);
        assert_eq!(result.answer, "good answer");
        assert_eq!(result.rounds(), 2);
        assert_eq!(
            result.attempts[0].reflection.as_deref(),
            Some("add the missing facts")
        );

        // The second actor prompt carries the first reflection.
        let prompts = actor.seen();
        assert!(
            prompts[1].contains("add the missing facts"),
            "{}",
            prompts[1]
        );
    }

    #[tokio::test]
    async fn stops_at_max_attempts_without_success() {
        let actor = Scripted::new(vec!["a1", "a2"]);
        let evaluator = Scripted::new(vec![
            r#"{"passed":false,"feedback":"f1"}"#,
            r#"{"passed":false,"feedback":"f2"}"#,
        ]);
        let reflector = Scripted::new(vec!["r1"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::new(2),
        );

        let result = reflexion.run_detailed("goal", &ctx()).await.unwrap();
        assert!(!result.success);
        assert_eq!(result.answer, "a2");
        assert_eq!(result.rounds(), 2);
        assert_eq!(result.attempts[1].feedback, "f2");
        assert!(result.attempts[1].reflection.is_none());
    }

    #[tokio::test]
    async fn unparseable_evaluation_is_an_error() {
        let actor = Scripted::new(vec!["answer"]);
        let evaluator = Scripted::new(vec!["I have no idea"]);
        let reflector = Scripted::new(vec!["unused"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::new(2),
        );

        let err = reflexion.run_detailed("goal", &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("unparseable evaluation"), "{err}");
    }

    #[tokio::test]
    async fn max_attempts_is_clamped_to_one() {
        let actor = Scripted::new(vec!["only"]);
        let evaluator = Scripted::new(vec![r#"{"passed":false,"feedback":"no"}"#]);
        let reflector = Scripted::new(vec!["unused"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::new(0),
        );

        let result = reflexion.run_detailed("goal", &ctx()).await.unwrap();
        assert_eq!(reflexion.config().max_attempts, 1);
        assert_eq!(result.rounds(), 1);
        assert!(!result.success);
    }

    #[tokio::test]
    async fn orchestrator_impl_returns_answer() {
        let actor = Scripted::new(vec!["answer"]);
        let evaluator = Scripted::new(vec![r#"{"passed":true}"#]);
        let reflector = Scripted::new(vec!["unused"]);
        let reflexion = ReflexionAgent::new(
            agent(&actor),
            agent(&evaluator),
            agent(&reflector),
            ReflexionConfig::default(),
        );

        let answer = reflexion
            .run_with_context("goal".to_string(), &ctx())
            .await
            .unwrap();
        assert_eq!(answer, "answer");
    }
}
