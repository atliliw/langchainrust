//! Neutral progress view for A2A tasks (0.37.0 F07).
//!
//! Long-running A2A tasks and local/MCP tasks can be shown in one progress
//! surface. The neutral [`AgentProgressPhase`] is the shared label from
//! `lc-core`; the original A2A wire status is preserved verbatim in
//! [`A2AProgressView::raw_status`] so callers can inspect the protocol state
//! without losing details.

pub use lc_core::AgentProgressPhase;
use lc_core::{ProgressSource, TaskProgressView};
use serde::{Deserialize, Serialize};

use crate::protocol::{A2ATask, TaskStatus};

/// Maps an A2A task status to the shared neutral phase.
pub fn phase_from_status(status: TaskStatus) -> AgentProgressPhase {
    match status {
        TaskStatus::Submitted => AgentProgressPhase::Queued,
        TaskStatus::Working => AgentProgressPhase::Running,
        TaskStatus::InputRequired => AgentProgressPhase::WaitingInput,
        TaskStatus::AuthRequired => AgentProgressPhase::WaitingAuth,
        TaskStatus::Completed => AgentProgressPhase::Succeeded,
        TaskStatus::Failed => AgentProgressPhase::Failed,
        TaskStatus::Cancelled => AgentProgressPhase::Cancelled,
        TaskStatus::Rejected => AgentProgressPhase::Rejected,
        TaskStatus::Expired => AgentProgressPhase::Expired,
    }
}

/// Read-only progress view for an A2A task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct A2AProgressView {
    /// Task id.
    pub task_id: String,
    /// Neutral phase used by a shared progress surface.
    pub phase: AgentProgressPhase,
    /// Raw A2A wire status, preserved verbatim.
    pub raw_status: String,
    /// Context id grouping related tasks, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    /// Task owner/tenant, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// Number of messages in the task history.
    pub message_count: usize,
    /// Number of artifacts attached to the task.
    pub artifact_count: usize,
    /// Whether the task reached a terminal state.
    pub terminal: bool,
}

impl A2AProgressView {
    /// Builds a view from an A2A task.
    pub fn from_task(task: &A2ATask) -> Self {
        Self {
            task_id: task.id.clone(),
            phase: phase_from_status(task.status),
            raw_status: task.status.to_string(),
            context_id: task.context_id.clone(),
            owner: task.owner.clone(),
            message_count: task.message_history().len(),
            artifact_count: task.artifacts.len(),
            terminal: task.status.is_terminal(),
        }
    }

    /// Converts this view into the shared local/MCP/A2A progress row while
    /// keeping the raw A2A wire status.
    pub fn to_common_view(&self) -> TaskProgressView {
        TaskProgressView {
            task_id: self.task_id.clone(),
            source: ProgressSource::A2ATask,
            phase: self.phase,
            raw_status: self.raw_status.clone(),
            detail: self.context_id.clone(),
            artifact_count: self.artifact_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{A2AArtifact, A2AMessage};

    #[test]
    fn maps_every_status_and_preserves_the_raw_wire_status() {
        let cases = [
            (
                TaskStatus::Submitted,
                AgentProgressPhase::Queued,
                "TASK_STATE_SUBMITTED",
            ),
            (
                TaskStatus::Working,
                AgentProgressPhase::Running,
                "TASK_STATE_WORKING",
            ),
            (
                TaskStatus::InputRequired,
                AgentProgressPhase::WaitingInput,
                "TASK_STATE_INPUT_REQUIRED",
            ),
            (
                TaskStatus::AuthRequired,
                AgentProgressPhase::WaitingAuth,
                "TASK_STATE_AUTH_REQUIRED",
            ),
            (
                TaskStatus::Completed,
                AgentProgressPhase::Succeeded,
                "TASK_STATE_COMPLETED",
            ),
            (
                TaskStatus::Failed,
                AgentProgressPhase::Failed,
                "TASK_STATE_FAILED",
            ),
            (
                TaskStatus::Cancelled,
                AgentProgressPhase::Cancelled,
                "TASK_STATE_CANCELED",
            ),
            (
                TaskStatus::Rejected,
                AgentProgressPhase::Rejected,
                "TASK_STATE_REJECTED",
            ),
            (TaskStatus::Expired, AgentProgressPhase::Expired, "expired"),
        ];
        for (status, phase, raw) in cases {
            let mut task = A2ATask::new("t-1", A2AMessage::user("hi"))
                .with_status(status)
                .with_owner("tenant-a");
            task.push_artifact(A2AArtifact::text("a-1", "result"));
            let view = A2AProgressView::from_task(&task);
            assert_eq!(view.phase, phase);
            assert_eq!(view.raw_status, raw);
            assert_eq!(view.owner.as_deref(), Some("tenant-a"));
            assert_eq!(view.artifact_count, 1);
            assert_eq!(view.message_count, 1);
            assert_eq!(view.terminal, status.is_terminal());
            let common = view.to_common_view();
            assert_eq!(common.phase, phase);
            assert_eq!(common.raw_status, raw);
            assert_eq!(common.source, ProgressSource::A2ATask);
        }
    }
}
