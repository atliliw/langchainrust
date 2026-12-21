//! Journal-to-evaluation adapter (0.36.0, opt-in).
//!
//! Reads a durable run without calling a model or a tool and projects it into
//! [`AnnotatedRun`]. The adapter never invents missing correlations: a tool
//! event without a stable id stays isolated and is reported as ambiguous.

use std::sync::Arc;

use lc_agents::durable::{
    status_from_events, RunEvent, RunEventKind, RunJournal, RunStatus, ToolOutcome,
};
use lc_evaluation::{
    AnnotatedInput, AnnotatedRun, AnnotatedRunStatus, AnnotatedToolCall, AnnotatedToolStatus,
    Completeness, CompletenessIssue, EventRef,
};

/// Failure to read or annotate a run.
#[derive(Debug, thiserror::Error)]
pub enum RunAnnotationError {
    /// The journal could not be read.
    #[error("run journal: {0}")]
    Journal(String),
    /// The run has no events.
    #[error("run not found: {0}")]
    NotFound(String),
}

/// Reads `run_id` from `journal` and builds a read-only evaluation projection.
///
/// This is a pure journal read: no model, tool, checkpoint or scheduler is
/// touched. The caller supplies expectations and reference answers separately.
pub async fn annotate_run(
    journal: Arc<dyn RunJournal>,
    run_id: &str,
) -> Result<AnnotatedRun, RunAnnotationError> {
    let events = journal
        .events(run_id)
        .await
        .map_err(|error| RunAnnotationError::Journal(error.to_string()))?;
    annotate_events(run_id, &events)
}

/// Builds the projection from an already loaded event stream.
pub fn annotate_events(
    run_id: &str,
    events: &[RunEvent],
) -> Result<AnnotatedRun, RunAnnotationError> {
    if events.is_empty() {
        return Err(RunAnnotationError::NotFound(run_id.to_string()));
    }

    let mut issues = Vec::new();
    let mut input: Option<AnnotatedInput> = None;
    let mut output = None;
    let mut error = None;
    let mut calls: Vec<AnnotatedToolCall> = Vec::new();

    let mut has_started = false;
    let mut has_terminal = false;
    let mut tool_inputs_redacted = false;
    let mut input_redacted = false;

    if events.first().map(|event| event.seq) != Some(0) {
        issues.push(CompletenessIssue::PrunedEvents {
            first_seq: events.first().map(|event| event.seq).unwrap_or(0),
        });
    }
    for pair in events.windows(2) {
        if pair[1].seq != pair[0].seq + 1 {
            issues.push(CompletenessIssue::SequenceGap {
                expected: pair[0].seq + 1,
                found: pair[1].seq,
            });
        }
    }

    for event in events {
        let reference = EventRef {
            run_id: event.run_id.clone(),
            seq: event.seq,
        };
        // Retention truncation is an event-level property; report it directly
        // instead of folding it into an unrelated correlation issue.
        if serde_json::to_string(&event.event)
            .map(|text| text.contains("[truncated]"))
            .unwrap_or(false)
        {
            issues.push(CompletenessIssue::TruncatedPayload { seq: event.seq });
        }
        match &event.event {
            RunEventKind::RunStarted {
                input: recorded, ..
            } => {
                has_started = true;
                input = Some(annotated_input(recorded.clone()));
            }
            RunEventKind::Plan { .. } | RunEventKind::RunClaimed { .. } => {}
            RunEventKind::ToolStarted {
                tool_call_id,
                tool,
                input: recorded,
            } => {
                if tool_call_id.is_none() {
                    issues.push(CompletenessIssue::AmbiguousCorrelation {
                        event: reference.clone(),
                        reason: "ToolStarted has no tool_call_id".to_string(),
                    });
                }
                if let Some(id) = tool_call_id {
                    if calls.iter().any(|call| call.call_id.as_deref() == Some(id)) {
                        issues.push(CompletenessIssue::AmbiguousCorrelation {
                            event: reference.clone(),
                            reason: format!("duplicate ToolStarted call id '{id}'"),
                        });
                    }
                }
                calls.push(AnnotatedToolCall {
                    tool: tool.clone(),
                    call_id: tool_call_id.clone(),
                    synthetic_id: tool_call_id
                        .is_none()
                        .then(|| format!("synthetic-{}", event.seq)),
                    input: annotated_input(recorded.clone()),
                    status: AnnotatedToolStatus::Pending,
                    observation: None,
                    error: None,
                    started: Some(reference),
                    finished: None,
                    applied: None,
                });
            }
            RunEventKind::ToolFinished {
                tool_call_id,
                tool,
                outcome,
                observation,
                error: call_error,
            } => {
                let status = tool_status(*outcome);
                if let Some(id) = tool_call_id {
                    let matches: Vec<usize> = calls
                        .iter()
                        .enumerate()
                        .filter(|(_, call)| call.call_id.as_deref() == Some(id))
                        .map(|(index, _)| index)
                        .collect();
                    if matches.len() == 1 {
                        let call = &mut calls[matches[0]];
                        if call.finished.is_some() {
                            issues.push(CompletenessIssue::AmbiguousCorrelation {
                                event: reference.clone(),
                                reason: format!(
                                    "duplicate ToolFinished for id '{id}'; the first result is kept"
                                ),
                            });
                        } else {
                            call.status = status;
                            call.observation = observation.clone();
                            call.error = call_error.clone();
                            call.finished = Some(reference.clone());
                        }
                    } else {
                        issues.push(CompletenessIssue::AmbiguousCorrelation {
                            event: reference.clone(),
                            reason: if matches.is_empty() {
                                format!("ToolFinished has no matching ToolStarted for id '{id}'")
                            } else {
                                format!("ToolFinished id '{id}' matches multiple starts")
                            },
                        });
                        calls.push(AnnotatedToolCall {
                            tool: tool.clone(),
                            call_id: tool_call_id.clone(),
                            synthetic_id: Some(format!("synthetic-{}", event.seq)),
                            input: AnnotatedInput::new(String::new()),
                            status,
                            observation: observation.clone(),
                            error: call_error.clone(),
                            started: None,
                            finished: Some(reference.clone()),
                            applied: None,
                        });
                    }
                } else {
                    issues.push(CompletenessIssue::UnmatchedToolEvent {
                        event: reference.clone(),
                        tool: tool.clone(),
                    });
                    calls.push(AnnotatedToolCall {
                        tool: tool.clone(),
                        call_id: None,
                        synthetic_id: Some(format!("synthetic-{}", event.seq)),
                        input: AnnotatedInput::new(String::new()),
                        status,
                        observation: observation.clone(),
                        error: call_error.clone(),
                        started: None,
                        finished: Some(reference.clone()),
                        applied: None,
                    });
                }
                if *outcome == ToolOutcome::Unknown {
                    issues.push(CompletenessIssue::UnknownOutcome {
                        event: reference.clone(),
                    });
                }
            }
            RunEventKind::StepApplied {
                action,
                observation,
                executed,
            } => {
                if !*executed {
                    continue;
                }
                match &action.tool_call_id {
                    Some(id) => {
                        let matches: Vec<usize> = calls
                            .iter()
                            .enumerate()
                            .filter(|(_, call)| call.call_id.as_deref() == Some(id))
                            .map(|(index, _)| index)
                            .collect();
                        if matches.len() == 1 {
                            calls[matches[0]].applied = Some(reference);
                        } else {
                            issues.push(CompletenessIssue::AmbiguousCorrelation {
                                event: reference,
                                reason: if matches.is_empty() {
                                    format!("StepApplied has no matching ToolStarted for id '{id}'")
                                } else {
                                    format!("StepApplied id '{id}' matches multiple starts")
                                },
                            });
                        }
                    }
                    None => issues.push(CompletenessIssue::AmbiguousCorrelation {
                        event: reference,
                        reason: "StepApplied has no tool_call_id".to_string(),
                    }),
                }
                let _ = observation;
            }
            RunEventKind::ApprovalRequested { .. } | RunEventKind::ApprovalDecided { .. } => {}
            RunEventKind::ChildSpawned { child_run_id, .. } => {
                issues.push(CompletenessIssue::ChildRunNotExpanded {
                    child_run_id: child_run_id.clone(),
                });
            }
            RunEventKind::ChildFinished { .. } => {}
            RunEventKind::RunPaused { .. } => {}
            RunEventKind::RunResumed { .. } => {}
            RunEventKind::RunCancelled { .. } => {
                has_terminal = true;
            }
            RunEventKind::RecoveryDataIncomplete { reason } => {
                // The runtime emits a distinct reason when it processed the
                // task input itself. Only that marker makes the saved input
                // untrustworthy; other reasons concern tool/recovery payloads.
                if reason.to_ascii_lowercase().contains("run input") {
                    input_redacted = true;
                } else {
                    tool_inputs_redacted = true;
                }
                issues.push(CompletenessIssue::RedactedOrTruncated { seq: event.seq });
            }
            RunEventKind::RunFinished {
                output: recorded, ..
            } => {
                has_terminal = true;
                output = Some(recorded.clone());
            }
            RunEventKind::RunFailed { error: recorded } => {
                has_terminal = true;
                error = Some(recorded.clone());
            }
            RunEventKind::Custom { .. } => {}
        }
    }

    if !has_started {
        issues.push(CompletenessIssue::MissingStart);
    }
    let status = match status_from_events(events) {
        RunStatus::Succeeded => AnnotatedRunStatus::Succeeded,
        RunStatus::Failed => AnnotatedRunStatus::Failed,
        RunStatus::Cancelled => AnnotatedRunStatus::Cancelled,
        RunStatus::Paused => AnnotatedRunStatus::Paused,
        RunStatus::Running => AnnotatedRunStatus::Running,
        RunStatus::Unknown => AnnotatedRunStatus::Unknown,
    };
    if !has_terminal && status != AnnotatedRunStatus::Paused {
        issues.push(CompletenessIssue::MissingTerminal);
    }
    if tool_inputs_redacted {
        for call in &mut calls {
            call.input.redacted = true;
        }
    }
    if input_redacted {
        if let Some(input) = &mut input {
            input.redacted = true;
        }
    }
    Ok(AnnotatedRun {
        run_id: run_id.to_string(),
        status,
        input,
        output,
        error,
        tool_calls: calls,
        completeness: Completeness::from_issues(issues),
    })
}

fn annotated_input(raw: String) -> AnnotatedInput {
    let mut input = AnnotatedInput::new(raw);
    if input.raw.contains("[truncated]") {
        input.redacted = true;
    }
    input
}

fn tool_status(outcome: ToolOutcome) -> AnnotatedToolStatus {
    match outcome {
        ToolOutcome::Ok => AnnotatedToolStatus::Succeeded,
        ToolOutcome::Error => AnnotatedToolStatus::Failed,
        ToolOutcome::Refused => AnnotatedToolStatus::Refused,
        ToolOutcome::NotExecuted => AnnotatedToolStatus::NotExecuted,
        ToolOutcome::Unknown => AnnotatedToolStatus::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::{MemoryRunJournal, RunHandle};
    use lc_evaluation::InputStatus;
    use lc_evaluation::ToolExpectation;

    fn action(tool: &str, call_id: &str, input: &str) -> lc_agents::AgentAction {
        lc_agents::AgentAction {
            tool: tool.to_string(),
            tool_input: lc_agents::ToolInput::String {
                value: input.to_string(),
            },
            log: String::new(),
            tool_call_id: Some(call_id.to_string()),
            server_executed: false,
        }
    }

    async fn journal_with(events: Vec<RunEventKind>) -> Arc<dyn RunJournal> {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "run-1");
        for event in events {
            handle.append(event).await.unwrap();
        }
        journal
    }

    #[tokio::test]
    async fn projects_a_complete_successful_run() {
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "build it".to_string(),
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
                outcome: ToolOutcome::Ok,
                observation: Some("ok".to_string()),
                error: None,
            },
            RunEventKind::StepApplied {
                action: action("cargo", "call-1", r#"{"args":["build"]}"#),
                observation: "ok".to_string(),
                executed: true,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Succeeded);
        assert!(run.completeness.complete);
        assert_eq!(run.tool_calls[0].status, AnnotatedToolStatus::Succeeded);
        let trajectory = run
            .project_strict(
                vec![ToolExpectation::new("cargo")
                    .with_argument("args", serde_json::json!(["build"]))],
                None,
            )
            .unwrap();
        assert_eq!(trajectory.steps.len(), 1);
        assert_eq!(trajectory.final_answer, "done");
    }

    #[tokio::test]
    async fn missing_call_id_is_ambiguous_not_guessed() {
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::ToolStarted {
                tool_call_id: None,
                tool: "cargo".to_string(),
                input: r#"{"args":["build"]}"#.to_string(),
            },
            RunEventKind::ToolFinished {
                tool_call_id: None,
                tool: "cargo".to_string(),
                outcome: ToolOutcome::Ok,
                observation: None,
                error: None,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(!run.completeness.complete);
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[tokio::test]
    async fn duplicate_tool_finished_is_ambiguous_and_keeps_the_first_result() {
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::ToolStarted {
                tool_call_id: Some("call-1".to_string()),
                tool: "cargo".to_string(),
                input: "{}".to_string(),
            },
            RunEventKind::ToolFinished {
                tool_call_id: Some("call-1".to_string()),
                tool: "cargo".to_string(),
                outcome: ToolOutcome::Ok,
                observation: Some("first".to_string()),
                error: None,
            },
            RunEventKind::ToolFinished {
                tool_call_id: Some("call-1".to_string()),
                tool: "cargo".to_string(),
                outcome: ToolOutcome::Error,
                observation: Some("second".to_string()),
                error: Some("boom".to_string()),
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(!run.completeness.complete);
        assert!(
            run.completeness.issues.iter().any(|issue| matches!(
                issue,
                CompletenessIssue::AmbiguousCorrelation { reason, .. }
                    if reason.contains("duplicate ToolFinished")
            )),
            "{:?}",
            run.completeness.issues
        );
        assert_eq!(run.tool_calls.len(), 1);
        assert_eq!(run.tool_calls[0].status, AnnotatedToolStatus::Succeeded);
        assert_eq!(run.tool_calls[0].observation.as_deref(), Some("first"));
    }

    #[tokio::test]
    async fn step_applied_without_a_matching_start_is_ambiguous() {
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::StepApplied {
                action: action("cargo", "call-1", r#"{"args":["build"]}"#),
                observation: "ok".to_string(),
                executed: true,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(!run.completeness.complete);
        assert!(
            run.completeness.issues.iter().any(|issue| matches!(
                issue,
                CompletenessIssue::AmbiguousCorrelation { reason, .. }
                    if reason.contains("no matching ToolStarted")
            )),
            "{:?}",
            run.completeness.issues
        );
    }

    #[tokio::test]
    async fn step_applied_without_a_call_id_is_ambiguous() {
        let mut step = action("cargo", "unused", r#"{"args":["build"]}"#);
        step.tool_call_id = None;
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::StepApplied {
                action: step,
                observation: "ok".to_string(),
                executed: true,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(!run.completeness.complete);
        assert!(
            run.completeness.issues.iter().any(|issue| matches!(
                issue,
                CompletenessIssue::AmbiguousCorrelation { reason, .. }
                    if reason.contains("no tool_call_id")
            )),
            "{:?}",
            run.completeness.issues
        );
    }

    #[tokio::test]
    async fn paused_and_incomplete_runs_are_not_evaluable() {
        let journal = journal_with(vec![
            RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::RunPaused {
                reason: "waiting".to_string(),
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Paused);
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[tokio::test]
    async fn run_input_redaction_reason_marks_the_input_untrustworthy() {
        let journal = journal_with(vec![
            RunEventKind::RecoveryDataIncomplete {
                reason: "run input redacted or truncated".to_string(),
            },
            RunEventKind::RunStarted {
                input: "secret task".to_string(),
                agent: None,
                fork_of: None,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 0,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(
            run.input.as_ref().unwrap().redacted,
            "the run-input marker must mark the task input, even without a literal [truncated]"
        );
        assert!(!run.completeness.complete);
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[tokio::test]
    async fn redaction_marks_arguments_untrustworthy() {
        let journal = journal_with(vec![
            RunEventKind::RecoveryDataIncomplete {
                reason: "redacted".to_string(),
            },
            RunEventKind::RunStarted {
                input: "x".to_string(),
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
                outcome: ToolOutcome::Ok,
                observation: None,
                error: None,
            },
            RunEventKind::RunFinished {
                output: "done".to_string(),
                tool_calls: 1,
                tokens: None,
            },
        ])
        .await;
        let run = annotate_run(journal, "run-1").await.unwrap();
        assert!(run.tool_calls[0].input.redacted);
        assert!(!run.completeness.complete);
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    fn event(seq: u64, event: RunEventKind) -> RunEvent {
        RunEvent {
            run_id: "run-1".to_string(),
            root_run_id: "run-1".to_string(),
            parent_run_id: None,
            seq,
            at_ms: 0,
            event,
        }
    }

    fn started() -> RunEventKind {
        RunEventKind::RunStarted {
            input: "task".to_string(),
            agent: None,
            fork_of: None,
        }
    }

    fn finished() -> RunEventKind {
        RunEventKind::RunFinished {
            output: "done".to_string(),
            tool_calls: 1,
            tokens: None,
        }
    }

    #[test]
    fn duplicate_call_ids_are_reported_as_ambiguous() {
        let events = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "{}".to_string(),
                },
            ),
            event(
                2,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "{}".to_string(),
                },
            ),
            event(3, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert!(!run.completeness.complete);
        assert!(run.completeness.issues.iter().any(|issue| matches!(
            issue,
            CompletenessIssue::AmbiguousCorrelation { reason, .. } if reason.contains("duplicate")
        )));
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[test]
    fn non_json_arguments_stay_plain_text() {
        let events = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "build --release".to_string(),
                },
            ),
            event(
                2,
                RunEventKind::ToolFinished {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    outcome: ToolOutcome::Ok,
                    observation: Some("ok".to_string()),
                    error: None,
                },
            ),
            event(3, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert_eq!(run.tool_calls[0].input.status, InputStatus::PlainText);
        assert!(run.tool_calls[0].input.parsed.is_none());
        assert!(run.completeness.complete);
    }

    #[test]
    fn truncated_payloads_get_their_own_issue() {
        let events = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "build [truncated]".to_string(),
                },
            ),
            event(
                2,
                RunEventKind::ToolFinished {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    outcome: ToolOutcome::Ok,
                    observation: Some("ok".to_string()),
                    error: None,
                },
            ),
            event(3, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::TruncatedPayload { seq: 1 })));
        assert!(
            !run.completeness
                .issues
                .iter()
                .any(|issue| matches!(issue, CompletenessIssue::AmbiguousCorrelation { .. })),
            "truncation is not a correlation ambiguity: {:?}",
            run.completeness.issues
        );
        assert!(!run.completeness.complete);
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[test]
    fn pruned_history_and_sequence_gaps_are_reported() {
        let events = vec![
            event(2, started()),
            event(
                3,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "{}".to_string(),
                },
            ),
            event(5, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert!(!run.completeness.complete);
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::PrunedEvents { first_seq: 2 })));
        assert!(run.completeness.issues.iter().any(|issue| matches!(
            issue,
            CompletenessIssue::SequenceGap {
                expected: 4,
                found: 5
            }
        )));
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[test]
    fn missing_start_is_reported() {
        let events = vec![
            event(
                0,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "{}".to_string(),
                },
            ),
            event(
                1,
                RunEventKind::ToolFinished {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    outcome: ToolOutcome::Ok,
                    observation: None,
                    error: None,
                },
            ),
            event(2, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::MissingStart)));
    }

    #[test]
    fn running_journal_without_terminal_is_not_evaluable() {
        let events = vec![event(0, started())];
        let run = annotate_events("run-1", &events).unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Running);
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::MissingTerminal)));
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    #[test]
    fn failed_and_cancelled_runs_keep_their_terminal_status() {
        let failed = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::RunFailed {
                    error: "boom".to_string(),
                },
            ),
        ];
        let run = annotate_events("run-1", &failed).unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Failed);
        assert_eq!(run.error.as_deref(), Some("boom"));
        assert!(run.completeness.complete, "{:?}", run.completeness.issues);

        let cancelled = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::RunCancelled {
                    reason: "operator".to_string(),
                },
            ),
        ];
        let run = annotate_events("run-1", &cancelled).unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Cancelled);
        assert!(
            run.completeness.complete,
            "cancellation is terminal, not missing: {:?}",
            run.completeness.issues
        );
    }

    #[test]
    fn unknown_outcome_is_not_a_successful_call() {
        let events = vec![
            event(0, started()),
            event(
                1,
                RunEventKind::ToolStarted {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    input: "{}".to_string(),
                },
            ),
            event(
                2,
                RunEventKind::ToolFinished {
                    tool_call_id: Some("call-1".to_string()),
                    tool: "cargo".to_string(),
                    outcome: ToolOutcome::Unknown,
                    observation: None,
                    error: None,
                },
            ),
            event(3, finished()),
        ];
        let run = annotate_events("run-1", &events).unwrap();
        assert_eq!(run.tool_calls[0].status, AnnotatedToolStatus::Unknown);
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::UnknownOutcome { .. })));
        assert!(run.project_strict(Vec::new(), None).is_err());
    }

    /// A realistic longer run: 20 parallel calls whose finishes arrive in a
    /// different order, an approval, and a child run. Correlation must stay
    /// id-based, not positional.
    #[test]
    fn long_interleaved_runs_correlate_by_id_not_position() {
        let mut events = Vec::new();
        fn push(events: &mut Vec<RunEvent>, kind: RunEventKind) {
            let seq = events.len() as u64;
            events.push(event(seq, kind));
        }

        push(&mut events, started());
        for index in 0..20 {
            push(
                &mut events,
                RunEventKind::ToolStarted {
                    tool_call_id: Some(format!("call-{index}")),
                    tool: "cargo".to_string(),
                    input: format!(r#"{{"index":{index}}}"#),
                },
            );
        }
        for index in (0..20).rev() {
            push(
                &mut events,
                RunEventKind::ToolFinished {
                    tool_call_id: Some(format!("call-{index}")),
                    tool: "cargo".to_string(),
                    outcome: ToolOutcome::Ok,
                    observation: Some(format!("ok-{index}")),
                    error: None,
                },
            );
        }
        push(
            &mut events,
            RunEventKind::ApprovalDecided {
                tool_call_id: Some("call-3".to_string()),
                approved: true,
                decision: None,
            },
        );
        push(
            &mut events,
            RunEventKind::ChildSpawned {
                child_run_id: "child-1".to_string(),
                agent: "worker".to_string(),
                task: "sub-task".to_string(),
            },
        );
        push(
            &mut events,
            RunEventKind::ChildFinished {
                child_run_id: "child-1".to_string(),
                status: lc_agents::durable::ChildStatus::Succeeded,
                output: Some("child done".to_string()),
            },
        );
        push(&mut events, finished());

        let run = annotate_events("run-1", &events).unwrap();
        assert_eq!(run.status, AnnotatedRunStatus::Succeeded);
        assert_eq!(run.tool_calls.len(), 20);
        assert!(run
            .tool_calls
            .iter()
            .all(|call| call.status == AnnotatedToolStatus::Succeeded));
        assert!(run
            .tool_calls
            .iter()
            .all(|call| call.started.is_some() && call.finished.is_some()));
        assert!(
            !run.completeness.issues.iter().any(|issue| matches!(
                issue,
                CompletenessIssue::AmbiguousCorrelation { .. }
                    | CompletenessIssue::UnmatchedToolEvent { .. }
            )),
            "{:?}",
            run.completeness.issues
        );
        assert!(run
            .completeness
            .issues
            .iter()
            .any(|issue| matches!(issue, CompletenessIssue::ChildRunNotExpanded { .. })));
    }
}
