//! Neutral progress phases shared across local runs, MCP tasks and A2A tasks
//! (0.37.0).
//!
//! Each protocol keeps its own progress type and raw wire status. This module
//! only provides the shared phase label and a small [`TaskProgressView`] that
//! pairs the neutral phase with the original raw status, so one local progress
//! surface can display runs, MCP tasks and A2A tasks without hiding protocol
//! details.

use serde::{Deserialize, Serialize};

/// Neutral task phase shared by local runs, MCP tasks and A2A tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentProgressPhase {
    /// Accepted but not started.
    Queued,
    /// Actively executing.
    Running,
    /// Waiting for additional input.
    WaitingInput,
    /// Waiting for an approval decision.
    WaitingApproval,
    /// Waiting for authentication.
    WaitingAuth,
    /// Explicitly paused.
    Paused,
    /// Completed successfully.
    Succeeded,
    /// Failed.
    Failed,
    /// Cancelled.
    Cancelled,
    /// Rejected by the agent/remote side.
    Rejected,
    /// Expired before completion.
    Expired,
    /// State could not be determined.
    Unknown,
}

impl AgentProgressPhase {
    /// Stable machine label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::WaitingInput => "waiting_input",
            Self::WaitingApproval => "waiting_approval",
            Self::WaitingAuth => "waiting_auth",
            Self::Paused => "paused",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Rejected => "rejected",
            Self::Expired => "expired",
            Self::Unknown => "unknown",
        }
    }

    /// Whether the phase is terminal.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Succeeded | Self::Failed | Self::Cancelled | Self::Rejected | Self::Expired
        )
    }
}

/// Where a progress view came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgressSource {
    /// Local durable run.
    LocalRun,
    /// MCP task.
    McpTask,
    /// A2A task.
    A2ATask,
}

/// Protocol-neutral progress row with the original raw status preserved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskProgressView {
    /// Task/run identifier.
    pub task_id: String,
    /// Source protocol/component.
    pub source: ProgressSource,
    /// Shared neutral phase.
    pub phase: AgentProgressPhase,
    /// Original status value in the source protocol (never replaced).
    pub raw_status: String,
    /// Optional human-readable detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Number of known artifacts/result items, when available.
    pub artifact_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_and_terminal_flags_are_stable() {
        assert_eq!(AgentProgressPhase::WaitingInput.label(), "waiting_input");
        assert!(AgentProgressPhase::Succeeded.is_terminal());
        assert!(!AgentProgressPhase::Running.is_terminal());
        let view = TaskProgressView {
            task_id: "t-1".to_string(),
            source: ProgressSource::McpTask,
            phase: AgentProgressPhase::Running,
            raw_status: "running".to_string(),
            detail: None,
            artifact_count: 0,
        };
        let json = serde_json::to_string(&view).unwrap();
        assert!(json.contains("\"raw_status\":\"running\""));
    }
}
