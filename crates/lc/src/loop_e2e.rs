//! Offline end-to-end acceptance for the 0.36.0 experience loop.
//!
//! Run â?projection â?approval feedback â?validated experience â?three-group
//! experiment â?regression case â?checkpoint branch. Everything is simulated;
//! no network, model or real tool is used.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use async_trait::async_trait;
    use lc_agents::durable::{MemoryRunJournal, RunEventKind, RunHandle, RunJournal};
    use lc_agents::{
        AgentExecutor, AgentFinish, AgentOutput, AgentRunState, AgentStep, BaseAgent,
        MemoryRunCheckpointer, RunCheckpointer,
    };
    use lc_core::runnables::RunnableConfig;
    use lc_core::tools::BaseTool;
    use lc_evaluation::ToolExpectation;
    use lc_memory::ExperienceStore as _;
    use lc_memory::{
        EvidenceRef, ExperienceDraft, ExperienceScope, ExperienceState, MemoryExperienceStore,
        SourceRef,
    };

    use crate::branch::execute_checkpoint_branch;
    use crate::durable_eval::annotate_run;
    use crate::experiment::{
        ExperimentAgent, ExperimentAgentFactory, ExperimentCase, ExperimentGroup, ExperimentOutput,
        ExperimentPlan, ExperimentRunner, ExperimentSplit,
    };
    use crate::feedback::{FeedbackKind, FeedbackService, MemoryFeedbackStore};
    use crate::regression::{
        EnvironmentSnapshotRef, RegressionAgent, RegressionAgentFactory, RegressionAssertion,
        RegressionCase, RegressionOutcome, RegressionRunner, StandardRegressionVerifier,
    };
    use lc_agents::durable::LocalWorkspaceAdapter;

    fn manager() -> MemoryExperienceStore {
        MemoryExperienceStore::new()
    }

    async fn journal() -> Arc<dyn RunJournal> {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "run-42");
        for event in [
            RunEventKind::RunStarted {
                input: "build the checkout service".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::ToolStarted {
                tool_call_id: Some("call-1".to_string()),
                tool: "cargo".to_string(),
                input: r#"{"args":["build"]}"#.to_string(),
            },
            RunEventKind::ToolFinished {
                tool_call_id: Some("call-1".to_string()),
                tool: "cargo".to_string(),
                outcome: lc_agents::durable::ToolOutcome::Ok,
                observation: Some("ok".to_string()),
                error: None,
            },
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-1".to_string()),
                approved: true,
                decision: Some(lc_agents::approval::ApprovalDecision::Allow),
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ] {
            handle.append(event).await.unwrap();
        }
        journal
    }

    struct Scripted;
    #[async_trait]
    impl ExperimentAgent for Scripted {
        async fn run(
            &self,
            input: &str,
            experiences: &[lc_memory::ExperienceRecord],
        ) -> Result<ExperimentOutput, String> {
            let answer = if experiences
                .iter()
                .any(|record| record.content.contains("1.85"))
            {
                format!("{input}:1.85")
            } else {
                input.to_string()
            };
            Ok(ExperimentOutput {
                answer,
                tool_calls: 0,
                tokens: Some(1),
                cost_usd: None,
                workspace: None,
            })
        }
    }

    struct ScriptedFactory;
    impl ExperimentAgentFactory for ScriptedFactory {
        fn create(
            &self,
            _group: ExperimentGroup,
            _case_id: &str,
        ) -> Result<Arc<dyn ExperimentAgent>, String> {
            Ok(Arc::new(Scripted))
        }
    }

    struct RegressionImpl;
    #[async_trait]
    impl RegressionAgent for RegressionImpl {
        async fn run(&self, input: &str, workspace: &std::path::Path) -> Result<String, String> {
            if !workspace.join("Cargo.toml").is_file() {
                return Err("restored workspace is missing Cargo.toml".to_string());
            }
            Ok(format!("{input}:1.85"))
        }
    }

    struct RegressionFactory;
    impl RegressionAgentFactory for RegressionFactory {
        fn create(&self, _case: &RegressionCase) -> Result<Arc<dyn RegressionAgent>, String> {
            Ok(Arc::new(RegressionImpl))
        }
    }

    struct Finish;
    #[async_trait]
    impl BaseAgent for Finish {
        async fn plan(
            &self,
            _steps: &[AgentStep],
            _inputs: &HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, lc_agents::AgentError> {
            Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
        }
    }

    struct CheckpointBoundary;
    #[async_trait]
    impl BaseAgent for CheckpointBoundary {
        async fn plan(
            &self,
            _steps: &[AgentStep],
            _inputs: &HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, lc_agents::AgentError> {
            Err(lc_agents::AgentError::Other(
                "stop after checkpoint boundary".into(),
            ))
        }
    }

    struct IsolatedTool;
    #[async_trait]
    impl BaseTool for IsolatedTool {
        fn name(&self) -> &str {
            "isolated"
        }
        fn description(&self) -> &str {
            "branch-isolated fixture"
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }

        fn branch_instance(
            &self,
            _workspace: &std::path::Path,
        ) -> Result<Arc<dyn BaseTool>, lc_core::tools::ToolError> {
            Ok(Arc::new(Self))
        }
        async fn run(&self, _input: String) -> Result<String, lc_core::tools::ToolError> {
            Ok(String::new())
        }
    }

    #[tokio::test]
    async fn run_feedback_experience_regression_and_branch() {
        let journal = journal().await;

        // 1. Read-only evaluation projection.
        let annotated = annotate_run(Arc::clone(&journal), "run-42").await.unwrap();
        assert!(annotated.completeness.complete);
        assert_eq!(
            annotated.tool_calls[0].status,
            lc_evaluation::AnnotatedToolStatus::Succeeded
        );
        let trajectory = annotated
            .project_strict(
                vec![ToolExpectation::new("cargo")
                    .with_argument("args", serde_json::json!(["build"]))],
                None,
            )
            .unwrap();
        assert_eq!(trajectory.final_answer, "done");

        // 2. Approval decisions become feedback.
        let feedback = FeedbackService::new(Arc::new(MemoryFeedbackStore::new()));
        let writes = feedback
            .import_approvals(Arc::clone(&journal), "run-42")
            .await
            .unwrap();
        assert_eq!(writes.len(), 1);
        let records = feedback.for_run("run-42").await.unwrap();
        assert_eq!(records[0].kind, FeedbackKind::Accept);

        // 3. Validate and activate one experience.
        let experiences = manager();
        let draft = ExperienceDraft {
            content: "This project must build on Rust 1.85".to_string(),
            scope: ExperienceScope {
                project: Some("checkout".to_string()),
                ..Default::default()
            },
            sources: vec![SourceRef::Feedback {
                feedback_id: records[0].feedback_id.clone(),
            }],
        };
        let record = experiences.create_candidate(draft).await.unwrap();
        experiences
            .attach_evidence(
                &record.id,
                record.version,
                EvidenceRef {
                    reference: "ci:msrv".to_string(),
                    note: None,
                },
                record.revision,
            )
            .await
            .unwrap();
        let record = experiences
            .validate(&record.id, record.version, record.revision + 1)
            .await
            .unwrap();
        let record = experiences
            .activate(&record.id, record.version, record.revision)
            .await
            .unwrap();
        assert_eq!(record.state, ExperienceState::Active);
        assert_eq!(
            experiences
                .query_active(
                    &ExperienceScope {
                        project: Some("checkout".into()),
                        ..Default::default()
                    },
                    10
                )
                .await
                .unwrap()
                .len(),
            1
        );

        // 4. Compare no/validated/incorrect experience on a fresh test case.
        let mut incorrect = record.clone();
        incorrect.content = "must move everything to Rust 2.0".to_string();
        let runner = ExperimentRunner::new(ExperimentPlan {
            validated: vec![record.clone()],
            incorrect: vec![incorrect],
        })
        .unwrap();
        let cases = vec![ExperimentCase {
            case_id: "case-1".to_string(),
            family: "msrv".to_string(),
            split: ExperimentSplit::Test,
            input: "build".to_string(),
            assertion: Arc::new(|answer: &str| answer.ends_with(":1.85")),
        }];
        let report = runner.run(&cases, &ScriptedFactory).await;
        assert_eq!(report.total, 1);
        assert_eq!(report.passed, [0, 1, 0]);

        // 5. Save a regression case from the run and re-run it.
        let temp = tempfile::tempdir().unwrap();
        let adapter = LocalWorkspaceAdapter::new(temp.path().join("managed")).unwrap();
        let work = temp.path().join("managed/work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("Cargo.toml"), "rust-version = \"1.85\"").unwrap();
        let source_state = AgentRunState {
            run_id: Some("run-42".to_string()),
            parent_run_id: None,
            source_checkpoint_id: None,
            inputs: HashMap::from([("input".to_string(), "build".to_string())]),
            steps: Vec::new(),
            iteration: 1,
            tool_calls: 0,
            tokens: None,
            completed: false,
            pending_actions: Vec::new(),
            applied_tool_calls: Vec::new(),
            task_constraints: Vec::new(),
        };
        let checkpointer: Arc<dyn RunCheckpointer> = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();
        let boundary_executor = AgentExecutor::new(Arc::new(CheckpointBoundary), Vec::new())
            .with_run_checkpointer(Arc::clone(&checkpointer), "source")
            .with_workspace_directory(&work)
            .unwrap();
        assert!(boundary_executor.invoke("checkpoint".into()).await.is_err());
        let snapshot = boundary_executor
            .capture_environment_snapshot(&adapter, 3, "policy-v1", &work)
            .await
            .unwrap();
        let case = RegressionCase::from_run(
            journal,
            "run-42",
            "msrv-case",
            vec![RegressionAssertion::Contains {
                text: "1.85".to_string(),
            }],
            Some(EnvironmentSnapshotRef {
                id: snapshot.id.clone(),
                description: "Rust 1.85 workspace".to_string(),
                artifacts: Vec::new(),
            }),
            vec![records[0].feedback_id.clone()],
        )
        .await
        .unwrap();
        assert!(matches!(
            RegressionRunner::run(
                &case,
                &RegressionFactory,
                &adapter,
                temp.path(),
                &StandardRegressionVerifier,
            )
            .await,
            RegressionOutcome::Passed { .. }
        ));

        // 6. Branch a checkpoint into an isolated workspace.
        let checkpointer = Arc::new(MemoryRunCheckpointer::new());
        checkpointer.save("source", &source_state).await.unwrap();
        let executor =
            lc_agents::AgentExecutor::new(Arc::new(Finish), vec![Arc::new(IsolatedTool)]);
        let answer = execute_checkpoint_branch(
            executor,
            checkpointer,
            "source",
            "branch",
            "run-42-branch",
            &adapter,
            &snapshot,
            &temp.path().join("managed/branch"),
        )
        .await
        .unwrap();
        assert_eq!(answer, "done");
    }
}
