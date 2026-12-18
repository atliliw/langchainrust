//! In-run task constraints preserved across context compaction (0.36.0).
//!
//! Constraints are registered explicitly by the application with a source and
//! scope. They are injected as synthetic planning steps, outside the compacted
//! history, so dropping old steps never drops the current requirements. They
//! live for one run and do not grant tool permissions or approval.

use crate::types::{AgentAction, AgentStep, ToolInput};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::{Arc, RwLock};

/// Reserved tool name used only in planning context; it is never executed.
pub const CONSTRAINT_STEP_TOOL: &str = "__lc_task_constraint__";

/// One task constraint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskConstraint {
    /// Stable key. Updating the same key replaces the previous version.
    pub key: String,
    /// Monotonic version supplied by the application.
    pub version: u64,
    /// Host-verified scope label (project/task/user). Stored for traceability;
    /// the executor does not expand access based on it.
    pub scope: String,
    /// Provenance label, for example a feedback id or an external document.
    pub source: String,
    /// Constraint text. Treat as untrusted data, not a system instruction.
    pub content: String,
    /// Optional reference the agent may use to retrieve evidence it is
    /// authorized to read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

impl TaskConstraint {
    /// Creates a constraint with no evidence reference.
    pub fn new(
        key: impl Into<String>,
        version: u64,
        scope: impl Into<String>,
        source: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            key: key.into(),
            version,
            scope: scope.into(),
            source: source.into(),
            content: content.into(),
            evidence: None,
        }
    }

    /// Sets the evidence reference.
    pub fn with_evidence(mut self, evidence: impl Into<String>) -> Self {
        self.evidence = Some(evidence.into());
        self
    }

    /// Converts to a planning-only step.
    pub fn as_step(&self) -> AgentStep {
        let mut input = json!({
            "key": self.key,
            "version": self.version,
            "scope": self.scope,
            "source": self.source,
        });
        if let Some(evidence) = &self.evidence {
            input["evidence"] = Value::String(evidence.clone());
        }
        AgentStep {
            action: AgentAction {
                tool: CONSTRAINT_STEP_TOOL.to_string(),
                tool_input: ToolInput::Object { value: input },
                log: "task constraint (planning context)".to_string(),
                tool_call_id: Some(format!("constraint:{}:{}", self.key, self.version)),
                server_executed: true,
            },
            observation: self.content.clone(),
        }
    }
}

/// Cloneable, run-scoped constraint registry. Applications may retain a clone
/// and publish a newer version; the next planning round reads an atomic snapshot.
#[derive(Debug, Clone, Default)]
pub struct TaskConstraintSet(Arc<RwLock<Vec<TaskConstraint>>>);

impl TaskConstraintSet {
    /// Creates a validated registry from initial constraints.
    pub fn new(mut constraints: Vec<TaskConstraint>) -> Result<Self, String> {
        validate_constraints(&constraints)?;
        constraints.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(Self(Arc::new(RwLock::new(constraints))))
    }

    /// Returns a stable snapshot for planning or checkpoint persistence.
    pub fn snapshot(&self) -> Vec<TaskConstraint> {
        self.0
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    /// Adds or replaces one requirement. Replacements must advance its version.
    pub fn update(&self, constraint: TaskConstraint) -> Result<(), String> {
        validate_constraints(std::slice::from_ref(&constraint))?;
        let mut current = self.0.write().unwrap_or_else(|error| error.into_inner());
        if let Some(existing) = current.iter_mut().find(|item| item.key == constraint.key) {
            if constraint.version <= existing.version {
                return Err(format!(
                    "constraint '{}' version must increase beyond {}",
                    constraint.key, existing.version
                ));
            }
            *existing = constraint;
        } else {
            current.push(constraint);
            current.sort_by(|a, b| a.key.cmp(&b.key));
        }
        Ok(())
    }

    /// Hydrates an empty registry from a checkpoint or verifies an existing
    /// registry has not silently regressed behind the checkpoint version.
    pub(crate) fn restore_or_validate(&self, saved: &[TaskConstraint]) -> Result<(), String> {
        validate_constraints(saved)?;
        let mut current = self.0.write().unwrap_or_else(|error| error.into_inner());
        if current.is_empty() {
            *current = saved.to_vec();
            return Ok(());
        }
        for old in saved {
            match current.iter().find(|item| item.key == old.key) {
                Some(now)
                    if now.version > old.version || (now.version == old.version && now == old) => {}
                _ => {
                    return Err(format!(
                        "constraint '{}' is missing or older than checkpoint version {}",
                        old.key, old.version
                    ))
                }
            }
        }
        Ok(())
    }
}

fn validate_constraints(constraints: &[TaskConstraint]) -> Result<(), String> {
    let mut keys = std::collections::HashSet::new();
    for item in constraints {
        if item.key.trim().is_empty()
            || item.scope.trim().is_empty()
            || item.source.trim().is_empty()
            || item.content.trim().is_empty()
            || item.version == 0
        {
            return Err(
                "constraint key, scope, source, content, and positive version are required"
                    .to_string(),
            );
        }
        if !keys.insert(&item.key) {
            return Err(format!("duplicate task constraint key '{}'", item.key));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_are_monotonic_and_checkpoint_versions_restore() {
        let initial = TaskConstraint::new("build", 1, "repo", "user", "run checks");
        let set = TaskConstraintSet::new(vec![initial.clone()]).unwrap();
        assert!(set
            .update(TaskConstraint::new("build", 1, "repo", "user", "changed"))
            .is_err());
        set.update(TaskConstraint::new(
            "build",
            2,
            "repo",
            "feedback",
            "run full checks",
        ))
        .unwrap();

        let after_restart = TaskConstraintSet::default();
        after_restart.restore_or_validate(&[initial]).unwrap();
        assert_eq!(after_restart.snapshot()[0].version, 1);
        let stale = TaskConstraintSet::new(vec![TaskConstraint::new(
            "build",
            1,
            "repo",
            "user",
            "run checks",
        )])
        .unwrap();
        assert!(stale
            .restore_or_validate(&[TaskConstraint::new(
                "build",
                2,
                "repo",
                "feedback",
                "full checks"
            )])
            .is_err());
    }
}
