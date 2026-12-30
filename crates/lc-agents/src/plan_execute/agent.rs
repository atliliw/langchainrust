//! PlanExecuteAgent - plan - execute - replan

use std::sync::Arc;

use crate::orchestrator::RunContext;
use crate::{AgentError, AgentExecutor, BaseAgent, FunctionCallingAgent};
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use lc_core::language_models::BaseChatModel;
use lc_core::tools::BaseTool;
use lc_providers::ProviderError;

use super::plan::{Plan, PlanStep, StepStatus};
use super::planner::Planner;

/// Records a decision when a run context is attached; a no-op otherwise.
async fn record_decision<F>(ctx: Option<&RunContext>, build: F)
where
    F: FnOnce() -> DecisionEvent,
{
    if let Some(ctx) = ctx {
        ctx.record_with(build).await;
    }
}

/// Plan-Execute Agent error type
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanExecuteError {
    /// Planning failed
    #[error("Planning failed: {0}")]
    PlanningError(String),
    /// Step execution failed
    #[error("Step execution failed: {0}")]
    StepExecutionError(String),
    /// Max replan count reached
    #[error("Max replans reached: step [{step}] failed: {reason}")]
    MaxReplansReached {
        /// The failed step
        step: String,
        /// Failure reason
        reason: String,
    },
    /// The plan is incomplete
    #[error("Plan incomplete after all replans")]
    PlanIncomplete,
}

impl From<AgentError> for PlanExecuteError {
    fn from(e: AgentError) -> Self {
        PlanExecuteError::StepExecutionError(e.to_string())
    }
}

/// Plan-Execute Agent: plans first, executes step by step, and replans on failure.
///
/// Supports any LLM provider that implements `BaseChatModel`.
pub struct PlanExecuteAgent {
    llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    tools: Vec<Arc<dyn BaseTool>>,
    max_replans: usize,
    /// Factory for the per-step execution agent (P1-2). Defaults to `FunctionCallingAgent`.
    agent_factory: Option<Arc<dyn Fn() -> Arc<dyn BaseAgent> + Send + Sync>>,
}

impl PlanExecuteAgent {
    /// Creates a new Plan-Execute Agent
    ///
    /// # Parameters
    /// * `llm` - LLM client (any type implementing `BaseChatModel`)
    /// * `tools` - available tools
    ///
    /// # Backward compatibility
    /// Legacy code `PlanExecuteAgent::new(openai_chat, tools)` still works.
    pub fn new<L>(llm: L, tools: Vec<Arc<dyn BaseTool>>) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        Self {
            llm: lc_providers::wrap_chat_model(llm),
            tools,
            max_replans: 2,
            agent_factory: None,
        }
    }

    /// Creates an agent from an already-wrapped `Arc<dyn BaseChatModel>`
    pub fn from_arc(
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
        tools: Vec<Arc<dyn BaseTool>>,
    ) -> Self {
        Self {
            llm,
            tools,
            max_replans: 2,
            agent_factory: None,
        }
    }

    /// Sets the maximum number of replans.
    pub fn with_max_replans(mut self, n: usize) -> Self {
        self.max_replans = n;
        self
    }

    /// Execute a bounded chat step with durable admission, host verification
    /// and local replanning. Supply one endpoint matching this agent's model.
    /// No tool calls returned by the model are executed implicitly. Use
    /// AdaptiveRun::chat directly when dispatching across multiple endpoints.
    /// A dropped future leaves its lease and hold for explicit reconciliation.
    pub async fn adaptive_step(
        &self,
        run: &crate::adaptive_run::AdaptiveRun,
        revision: crate::adaptive_run::Revision,
        mut call: crate::adaptive_run::Call,
        authorize: impl FnOnce(&crate::adaptive_run::Route) -> bool,
        verify: impl FnOnce(&lc_core::language_models::LLMResult) -> crate::adaptive_run::Assessment,
    ) -> crate::adaptive_run::Result<Option<crate::adaptive_run::Decision>> {
        use crate::adaptive_run::{Endpoints, Error};
        let endpoint = self.llm.model_name().to_owned();
        if call.models.len() != 1 || call.models[0].id != endpoint {
            return Err(Error::NoModel);
        }
        let branch = run.claim_step(revision, &call.step)?;
        call.branch = Some(branch.clone());
        let endpoints = Endpoints::from([(endpoint, self.llm.clone())]);
        let response = match run.chat(revision, &call, &endpoints, authorize).await {
            Ok(response) => response,
            Err(err) => {
                run.release(&branch, matches!(err, Error::Unconfirmed))?;
                return Err(err);
            }
        };
        run.assess_owned(&branch, verify(&response), self.max_replans)
    }

    /// Drive the authorized adaptive plan through this agent's model.
    /// Rebuild scoped inputs on each attempt, including after restart.
    /// The host verifies access and classifies actual responses.
    /// Call IDs must be unique across attempts. Tool proposals are never
    /// executed without a separate host authorization boundary.
    pub async fn run_adaptive(
        &self,
        run: &crate::adaptive_run::AdaptiveRun,
        prepare: impl Fn(
            &crate::adaptive_run::Branch,
        ) -> crate::adaptive_run::Result<crate::adaptive_run::Call>,
        authorize: impl Fn(&crate::adaptive_run::Branch, &crate::adaptive_run::Route) -> bool,
        verify: impl Fn(
            &crate::adaptive_run::Branch,
            &lc_core::language_models::LLMResult,
        ) -> crate::adaptive_run::Assessment,
    ) -> crate::adaptive_run::Result<crate::adaptive_run::Pass> {
        use crate::adaptive_run::{Endpoints, Error};
        let endpoint = self.llm.model_name().to_owned();
        let endpoints = Endpoints::from([(endpoint.clone(), self.llm.clone())]);
        let (prepare, authorize, verify, endpoints, endpoint) =
            (&prepare, &authorize, &verify, &endpoints, &endpoint);
        run.drive_checked(self.max_replans, |branch| async move {
            let mut call = prepare(&branch)?;
            if call.step != branch.step.id
                || call.models.len() != 1
                || call.models[0].id != *endpoint
            {
                return Err(Error::Invalid(
                    "step or endpoint does not match the claimed plan",
                ));
            }
            call.branch = Some(branch.clone());
            let result = run
                .chat(branch.revision, &call, endpoints, |route| {
                    authorize(&branch, route)
                })
                .await?;
            Ok(verify(&branch, &result))
        })
        .await
    }

    /// Custom factory for the per-step execution agent (P1-2).
    ///
    /// The `BaseAgent` returned by the factory is used for each `execute_step`
    /// of the PlanExecute. Defaults to `FunctionCallingAgent`. Useful for
    /// injecting ReAct / Streaming / custom agents as the execution agent.
    pub fn with_agent_factory(
        mut self,
        factory: Arc<dyn Fn() -> Arc<dyn BaseAgent> + Send + Sync>,
    ) -> Self {
        self.agent_factory = Some(factory);
        self
    }

    /// Runs the full task: plan -> execute each step -> replan on failure -> summarize
    pub async fn run(&self, objective: &str) -> Result<String, PlanExecuteError> {
        self.run_with_config(objective, None).await
    }

    /// Runs the full task with a [`lc_core::runnables::RunnableConfig`] so the
    /// planning/replanning
    /// LLM calls emit `on_llm_start/end` to the configured callbacks/OTel
    /// backend (T6, v0.23.0). The per-step executor was already traced in 0.22.4
    /// A18; this closes the gap on the planner side.
    pub async fn run_with_config(
        &self,
        objective: &str,
        config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<String, PlanExecuteError> {
        self.run_with_config_ctx(objective, config, None).await
    }

    /// Runs the full task and records plan/step decisions in `ctx`'s ledger.
    pub async fn run_with_context_ledger(
        &self,
        objective: &str,
        ctx: &RunContext,
    ) -> Result<String, PlanExecuteError> {
        self.run_with_config_ctx(objective, None, Some(ctx)).await
    }

    async fn run_with_config_ctx(
        &self,
        objective: &str,
        config: Option<&lc_core::runnables::RunnableConfig>,
        ctx: Option<&RunContext>,
    ) -> Result<String, PlanExecuteError> {
        let planner = Planner::new(self.llm.clone());
        let mut plan = match planner.plan(objective, config).await {
            Ok(plan) => plan,
            Err(error) => {
                let error = PlanExecuteError::PlanningError(error.to_string());
                let message = error.to_string();
                record_decision(ctx, || {
                    DecisionEvent::new(DecisionKind::Error)
                        .orchestrator("PlanExecute")
                        .error(message)
                })
                .await;
                return Err(error);
            }
        };
        record_decision(ctx, || {
            DecisionEvent::new(DecisionKind::Plan)
                .orchestrator("PlanExecute")
                .task(objective.to_string())
                .to(format!("{} steps", plan.steps.len()))
        })
        .await;

        for replan_count in 0..=self.max_replans {
            let pending_ids: Vec<usize> = plan
                .steps
                .iter()
                .filter(|s| s.status == StepStatus::Pending)
                .map(|s| s.id)
                .collect();

            let mut failed = false;
            for step_id in pending_ids {
                let step = plan.steps.iter_mut().find(|s| s.id == step_id);
                let step_desc = match step {
                    Some(s) => {
                        s.status = StepStatus::Running;
                        s.description.clone()
                    }
                    None => {
                        // step_id does not correspond to any step; skip it
                        continue;
                    }
                };

                // FA-110: carry the objective and every completed step's result
                // into this step's input so dependent steps can use earlier
                // outputs ("search for a document" → "summarize the document").
                let prior_results: Vec<(String, String)> = plan
                    .steps
                    .iter()
                    .filter(|s| s.id != step_id && s.status == StepStatus::Completed)
                    .filter_map(|s| {
                        s.result
                            .as_ref()
                            .map(|result| (s.description.clone(), result.clone()))
                    })
                    .collect();

                let durable_child = match ctx.and_then(|context| context.durable_parent.as_ref()) {
                    Some(parent) => Some(
                        parent
                            .child(format!("plan-step-{step_id}"), step_desc.clone())
                            .await
                            .map_err(|error| {
                                PlanExecuteError::StepExecutionError(format!(
                                    "could not record child run: {error}"
                                ))
                            })?,
                    ),
                    None => None,
                };
                let step_result = self
                    .execute_step_inner(
                        objective,
                        &step_desc,
                        &prior_results,
                        config,
                        durable_child.as_ref(),
                    )
                    .await;
                if let (Some(parent), Some(child)) = (
                    ctx.and_then(|context| context.durable_parent.as_ref()),
                    &durable_child,
                ) {
                    let (status, output) = match &step_result {
                        Ok(output) => {
                            (crate::durable::ChildStatus::Succeeded, Some(output.clone()))
                        }
                        Err(_) => (crate::durable::ChildStatus::Failed, None),
                    };
                    if let Err(error) = parent.finish_child(child, status, output).await {
                        log::warn!(
                            target: "lc_agents::durable",
                            "failed to record child run result: {error}"
                        );
                    }
                }

                match step_result {
                    Ok(result) => {
                        record_decision(ctx, || {
                            DecisionEvent::new(DecisionKind::Stage)
                                .orchestrator("PlanExecute")
                                .round(step_id + 1)
                                .from(step_desc.clone())
                                .output_hash(content_hash(&result))
                        })
                        .await;
                        plan.mark_completed(step_id, result)
                    }
                    Err(e) => {
                        let error_msg = e.to_string();
                        record_decision(ctx, || {
                            DecisionEvent::new(DecisionKind::Error)
                                .orchestrator("PlanExecute")
                                .round(step_id + 1)
                                .from(step_desc.clone())
                                .error(error_msg.clone())
                        })
                        .await;
                        plan.mark_failed(step_id, error_msg.clone());
                        if replan_count < self.max_replans {
                            // 0.22.0 C4 fix: carry the already-completed steps
                            // (and their results) into the replan — the prompt
                            // asks for the *remaining* work, and the completed
                            // steps are spliced back so the summary keeps the
                            // history instead of re-executing everything.
                            let completed_steps: Vec<(String, String)> = plan
                                .steps
                                .iter()
                                .filter(|s| s.status == StepStatus::Completed)
                                .filter_map(|s| {
                                    s.result
                                        .as_ref()
                                        .map(|r| (s.description.clone(), r.clone()))
                                })
                                .collect();
                            let completed_block = if completed_steps.is_empty() {
                                String::new()
                            } else {
                                completed_steps
                                    .iter()
                                    .map(|(d, r)| format!("- {d} → {r}"))
                                    .collect::<Vec<_>>()
                                    .join("\n")
                            };
                            plan = planner
                                .replan(objective, &step_desc, &error_msg, &completed_block, config)
                                .await
                                .map_err(|e| PlanExecuteError::PlanningError(e.to_string()))?;
                            record_decision(ctx, || {
                                DecisionEvent::new(DecisionKind::Plan)
                                    .orchestrator("PlanExecute")
                                    .to("replan")
                                    .reason(error_msg.clone())
                            })
                            .await;
                            // Splice the completed steps (with results) back at
                            // the front so they show up in the summary and are
                            // not re-executed (only Pending steps run).
                            let mut merged: Vec<PlanStep> = Vec::new();
                            let mut next_id = 0usize;
                            for (desc, result) in &completed_steps {
                                let mut st = PlanStep::new(next_id, desc.clone());
                                st.status = StepStatus::Completed;
                                st.result = Some(result.clone());
                                merged.push(st);
                                next_id += 1;
                            }
                            for s in plan.steps {
                                if s.status != StepStatus::Completed {
                                    merged.push(PlanStep::new(next_id, s.description));
                                    next_id += 1;
                                }
                            }
                            plan = Plan::new(objective, merged);
                            failed = true;
                            break;
                        } else {
                            record_decision(ctx, || {
                                DecisionEvent::new(DecisionKind::Error)
                                    .orchestrator("PlanExecute")
                                    .from(step_desc.clone())
                                    .error(error_msg.clone())
                            })
                            .await;
                            return Err(PlanExecuteError::MaxReplansReached {
                                step: step_desc,
                                reason: error_msg,
                            });
                        }
                    }
                }
            }

            if !failed && plan.is_complete() {
                let summary: Vec<String> = plan
                    .steps
                    .iter()
                    .map(|s| {
                        format!(
                            "{}. {}: {}",
                            s.id + 1,
                            s.description,
                            s.result.as_deref().unwrap_or("无结果")
                        )
                    })
                    .collect();
                let summary = summary.join("\n");
                record_decision(ctx, || {
                    DecisionEvent::new(DecisionKind::Finish)
                        .orchestrator("PlanExecute")
                        .output_hash(content_hash(&summary))
                })
                .await;
                return Ok(summary);
            }
        }
        record_decision(ctx, || {
            DecisionEvent::new(DecisionKind::Error)
                .orchestrator("PlanExecute")
                .error("plan incomplete")
        })
        .await;
        Err(PlanExecuteError::PlanIncomplete)
    }

    /// Executes a single step: prefers the agent from `agent_factory`, falling back to FunctionCallingAgent (P1-2)
    ///
    /// T6 (v0.23.0): `config` is forwarded to the executor so per-step LLM calls
    /// share the same callbacks/OTel trace as the planning calls.
    ///
    /// FA-110: the executor input contains the objective, the results of all
    /// previously completed steps, and the current step, so dependent steps can
    /// build on earlier outputs instead of running blind.
    #[cfg(test)]
    async fn execute_step(
        &self,
        objective: &str,
        step: &str,
        prior_results: &[(String, String)],
        config: Option<&lc_core::runnables::RunnableConfig>,
    ) -> Result<String, PlanExecuteError> {
        self.execute_step_inner(objective, step, prior_results, config, None)
            .await
    }

    /// Executes one step, optionally recording it as a durable child run.
    async fn execute_step_inner(
        &self,
        objective: &str,
        step: &str,
        prior_results: &[(String, String)],
        config: Option<&lc_core::runnables::RunnableConfig>,
        durable_child: Option<&crate::durable::RunHandle>,
    ) -> Result<String, PlanExecuteError> {
        let agent: Arc<dyn BaseAgent> = match &self.agent_factory {
            Some(factory) => factory(),
            None => Arc::new(FunctionCallingAgent::from_arc(
                self.llm.clone(),
                self.tools.clone(),
                None,
            )) as Arc<dyn BaseAgent>,
        };
        let mut executor = AgentExecutor::new(agent, self.tools.clone()).with_max_iterations(5);
        if let Some(child) = durable_child {
            executor = executor
                .with_durable_journal(child.journal())
                .with_durable_run_id(child.run_id());
            if let Ok(Some((root, parent))) = child.identity().await {
                executor = executor.with_durable_run_tree(root, parent);
            }
            if let Some(policy) = child.policy() {
                executor = executor.with_durable_policy((*policy).clone());
            }
        }
        let input = build_step_input(objective, step, prior_results);
        executor
            .invoke_with_config(input, config.cloned())
            .await
            .map_err(|e| PlanExecuteError::StepExecutionError(e.to_string()))
    }
}

/// Builds the per-step executor input (FA-110).
///
/// The objective and every completed step's result are included ahead of the
/// current step so the step agent has the context produced by earlier steps.
fn build_step_input(objective: &str, step: &str, prior_results: &[(String, String)]) -> String {
    let mut input = String::new();
    input.push_str("Objective:\n");
    input.push_str(objective.trim());
    input.push_str("\n\n");

    if !prior_results.is_empty() {
        input.push_str("Completed step results (use these as context):\n");
        for (index, (description, result)) in prior_results.iter().enumerate() {
            input.push_str(&format!(
                "{}. {}\nResult: {}\n",
                index + 1,
                description.trim(),
                result.trim()
            ));
        }
        input.push('\n');
    }

    input.push_str("Current step:\n");
    input.push_str(step.trim());
    input.push_str(
        "\n\nComplete only the current step, using the completed results above when relevant.",
    );
    input
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentFinish, AgentOutput, AgentStep};
    use crate::AgentError;
    use async_trait::async_trait;
    use lc_providers::{OpenAIChat, OpenAIConfig};
    use std::collections::HashMap;

    /// Offline-capable mock agent: returns Finish directly, to verify that agent_factory takes effect (P1-2).
    struct FakeAgent;

    #[async_trait]
    impl BaseAgent for FakeAgent {
        async fn plan(
            &self,
            _intermediate_steps: &[AgentStep],
            _inputs: &HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            Ok(AgentOutput::Finish(AgentFinish::new(
                "executed by factory".to_string(),
                String::new(),
            )))
        }
    }

    /// P1-2: execute_step should use the agent from agent_factory, not a hardcoded FunctionCallingAgent.
    #[tokio::test]
    async fn test_execute_step_uses_agent_factory() {
        let agent = PlanExecuteAgent::new(OpenAIChat::new(OpenAIConfig::default()), vec![])
            .with_agent_factory(Arc::new(|| Arc::new(FakeAgent) as Arc<dyn BaseAgent>));
        let result = agent
            .execute_step("objective", "step 1", &[], None)
            .await
            .unwrap();
        assert_eq!(result, "executed by factory");
    }

    /// Mock agent that records the `inputs` map it is invoked with.
    struct CapturingAgent {
        inputs: Arc<std::sync::Mutex<Vec<HashMap<String, String>>>>,
    }

    #[async_trait]
    impl BaseAgent for CapturingAgent {
        async fn plan(
            &self,
            _intermediate_steps: &[AgentStep],
            inputs: &HashMap<String, String>,
            _config: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            self.inputs
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(inputs.clone());
            Ok(AgentOutput::Finish(AgentFinish::new(
                "done".to_string(),
                String::new(),
            )))
        }
    }

    /// FA-110: the objective and earlier step results must reach the step agent.
    #[tokio::test]
    async fn test_execute_step_includes_objective_and_prior_results() {
        let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_for_factory = captured.clone();
        let agent = PlanExecuteAgent::new(OpenAIChat::new(OpenAIConfig::default()), vec![])
            .with_agent_factory(Arc::new(move || {
                Arc::new(CapturingAgent {
                    inputs: captured_for_factory.clone(),
                }) as Arc<dyn BaseAgent>
            }));

        let prior = vec![(
            "search for a document".to_string(),
            "document 42: the answer is 42".to_string(),
        )];
        agent
            .execute_step(
                "Find then summarize the document",
                "summarize it",
                &prior,
                None,
            )
            .await
            .unwrap();

        let captured = captured
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(captured.len(), 1);
        let input = &captured[0]["input"];
        assert!(
            input.contains("Find then summarize the document"),
            "objective missing from step input: {input}"
        );
        assert!(
            input.contains("search for a document") && input.contains("document 42"),
            "prior step description/result missing from step input: {input}"
        );
        assert!(
            input.contains("summarize it"),
            "current step missing from step input: {input}"
        );
    }

    /// The first step still receives the objective even with no prior results.
    #[test]
    fn test_build_step_input_first_step_has_objective() {
        let input = build_step_input("Objective text", "first step", &[]);
        assert!(input.contains("Objective text"));
        assert!(input.contains("first step"));
        assert!(!input.contains("Completed step results"));
    }

    #[tokio::test]
    async fn test_durable_step_executor_records_the_child_run() {
        let agent = PlanExecuteAgent::new(OpenAIChat::new(OpenAIConfig::default()), vec![])
            .with_agent_factory(Arc::new(|| Arc::new(FakeAgent) as Arc<dyn BaseAgent>));

        let journal: Arc<dyn crate::durable::RunJournal> =
            Arc::new(crate::durable::MemoryRunJournal::new());
        let parent = crate::durable::RunHandle::new(Arc::clone(&journal), "plan-parent");
        parent
            .append(crate::durable::RunEventKind::RunStarted {
                input: "objective".to_string(),
                agent: Some("plan-execute".to_string()),
                fork_of: None,
            })
            .await
            .unwrap();
        let child = parent.child("plan-step-0", "step 1").await.unwrap();

        let output = agent
            .execute_step_inner("objective", "step 1", &[], None, Some(&child))
            .await
            .unwrap();
        assert_eq!(output, "executed by factory");

        let events = child.events().await.unwrap();
        assert!(events.iter().any(|event| matches!(
            event.event,
            crate::durable::RunEventKind::RunFinished { .. }
        )));
        // The step executor keeps the child's tree identity instead of looking
        // like a new root run.
        assert!(events
            .iter()
            .all(|event| event.root_run_id == "plan-parent"));
        assert!(events
            .iter()
            .all(|event| event.parent_run_id.as_deref() == Some("plan-parent")));
        assert_eq!(
            child.replay().await.unwrap().output.as_deref(),
            Some("executed by factory")
        );
    }
}
