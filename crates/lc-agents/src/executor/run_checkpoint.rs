//! Per-step agent-run checkpointing (AGENT-02).
//!
//! The approval [`ResumeStore`](crate::resume::ResumeStore) only persists a
//! *suspended approval*. If a ReAct / FunctionCalling run crashes between
//! steps, the completed `intermediate_steps` and the LLM calls that produced
//! them are lost, and a restarted run replays everything from scratch (and
//! re-pays for every model call).
//!
//! This module adds a run-level checkpoint: [`AgentRunState`] captures the
//! inputs, completed steps, iteration and budget counters; a
//! [`RunCheckpointer`] persists it after every planning round. Re-invoking the
//! same `thread_id` resumes from the saved state instead of starting over.
//!
//! Semantics are **at-least-once** for an ordinary in-flight step: the
//! checkpoint is written before the next planning round, so a crash during a
//! tool call replays that call. The approval journal in [`crate::resume`] only
//! protects the *approval-resume* path (which replays the recorded action and
//! its tool id); a run-checkpoint replay re-plans from the saved steps, so the
//! model may emit a different tool id and the journal cannot match it.
//!
//! 0.34.0 reliable tools add a second bridge: the checkpoint carries a stable
//! `run_id`, and the executor reconciles `ToolOperationStore` records for that
//! run **before** the next planning round. Tools that opted into reliable
//! execution therefore do not depend on the model re-emitting the same tool
//! id; ordinary tools keep the at-least-once behavior described above.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

use crate::resume::{hex_encode, ResumeError};
use crate::types::{AgentAction, AgentStep};

/// Serializable state of an in-progress agent run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunState {
    /// Stable identity of the logical run, reused after a process restart.
    /// `None` for checkpoints written before 0.34.0; such a checkpoint can
    /// still resume, but reliable-operation recovery cannot match its records.
    #[serde(default)]
    pub run_id: Option<String>,
    /// Parent run id when this state was created by a checkpoint branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_run_id: Option<String>,
    /// Source checkpoint id when this state was created by a checkpoint branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_checkpoint_id: Option<String>,
    /// Prompt variables (including `input`).
    pub inputs: HashMap<String, String>,
    /// Completed tool actions + observations.
    pub steps: Vec<AgentStep>,
    /// Next iteration index (0-based).
    pub iteration: usize,
    /// Tool calls consumed so far.
    pub tool_calls: usize,
    /// Tokens consumed so far, when the agent reports usage.
    pub tokens: Option<usize>,
    /// Set on the terminal save of a successful run. A checkpoint that could
    /// not be deleted afterwards must never be resumed as an in-progress run.
    #[serde(default)]
    pub completed: bool,
    /// Actions planned by the model but not yet applied to `steps`.
    ///
    /// A parallel batch is saved as a whole before any member starts, so a
    /// crash after only some members created operation records does not lose
    /// the rest of the batch.
    #[serde(default)]
    pub pending_actions: Vec<AgentAction>,
    /// Tool-call IDs whose observation has already been folded into the run.
    ///
    /// This survives context compaction, which may remove the corresponding
    /// `steps`; recovery must not mistake a compacted operation for an
    /// unapplied one.
    #[serde(default)]
    pub applied_tool_calls: Vec<String>,
    /// Versioned task requirements active for this run. Older checkpoints
    /// deserialize with an empty set.
    #[serde(default)]
    pub task_constraints: Vec<crate::executor::TaskConstraint>,
}

impl AgentRunState {
    /// Stable identifier for this exact checkpoint payload. Object keys are
    /// canonicalized before hashing so HashMap iteration order is irrelevant.
    pub fn stable_checkpoint_id(&self) -> Result<String, ResumeError> {
        let value = serde_json::to_value(self)
            .map_err(|error| ResumeError::Serialize(error.to_string()))?;
        let canonical = serde_json::to_string(&value)
            .map_err(|error| ResumeError::Serialize(error.to_string()))?;
        Ok(lc_shared::decision::content_hash(&canonical))
    }
}

/// Persists [`AgentRunState`] for one logical conversation thread.
#[async_trait]
pub trait RunCheckpointer: Send + Sync {
    /// Stable in-process coordination identity for independently opened stores.
    /// Backends that cannot identify shared storage may leave this unset.
    fn coordination_identity(&self) -> Option<String> {
        None
    }
    /// Optional file used to coordinate this thread across processes.
    fn coordination_lock_path(&self, _thread_id: &str) -> Option<PathBuf> {
        None
    }
    /// Saves the current run state (overwrites the previous one).
    async fn save(&self, thread_id: &str, state: &AgentRunState) -> Result<(), ResumeError>;
    /// Saves a checkpoint only when `thread_id` has no checkpoint yet.
    ///
    /// Implementations must make this atomic with respect to other saves.
    async fn save_if_absent(
        &self,
        thread_id: &str,
        state: &AgentRunState,
    ) -> Result<bool, ResumeError>;
    /// Loads a saved run state, if any.
    async fn load(&self, thread_id: &str) -> Result<Option<AgentRunState>, ResumeError>;
    /// Clears a run state (the run completed successfully).
    async fn clear(&self, thread_id: &str) -> Result<(), ResumeError>;
}

/// File-backed checkpoint store: one JSON file per thread, atomic write.
pub struct FileRunCheckpointer {
    dir: PathBuf,
}

impl FileRunCheckpointer {
    /// Creates the store, creating the directory if needed.
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self, ResumeError> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| ResumeError::Io(format!("create dir {}: {}", dir.display(), e)))?;
        Ok(Self { dir })
    }

    fn path(&self, thread_id: &str) -> PathBuf {
        let key = hex_encode(thread_id.as_bytes());
        self.dir.join(format!("{key}.json"))
    }
}

#[async_trait]
impl RunCheckpointer for FileRunCheckpointer {
    fn coordination_identity(&self) -> Option<String> {
        self.dir
            .canonicalize()
            .ok()
            .map(|path| format!("file:{}", path.display()))
    }
    fn coordination_lock_path(&self, thread_id: &str) -> Option<PathBuf> {
        Some(
            self.dir
                .join(format!("{}.run.lock", hex_encode(thread_id.as_bytes()))),
        )
    }
    async fn save(&self, thread_id: &str, state: &AgentRunState) -> Result<(), ResumeError> {
        let path = self.path(thread_id);
        // Unique temp name: a fixed `*.json.tmp` let two concurrent saves for
        // the same thread overwrite each other's in-progress bytes.
        let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4().simple()));
        let bytes = serde_json::to_vec(state)
            .map_err(|e| ResumeError::Serialize(format!("serialize run state: {e}")))?;
        tokio::fs::write(&tmp, bytes)
            .await
            .map_err(|e| ResumeError::Io(format!("write {}: {}", tmp.display(), e)))?;
        tokio::fs::rename(&tmp, &path)
            .await
            .map_err(|e| ResumeError::Io(format!("rename {}: {}", path.display(), e)))
    }

    async fn save_if_absent(
        &self,
        thread_id: &str,
        state: &AgentRunState,
    ) -> Result<bool, ResumeError> {
        let path = self.path(thread_id);
        let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4().simple()));
        let bytes = serde_json::to_vec(state)
            .map_err(|e| ResumeError::Serialize(format!("serialize run state: {e}")))?;
        tokio::fs::write(&tmp, bytes)
            .await
            .map_err(|e| ResumeError::Io(format!("write {}: {}", tmp.display(), e)))?;
        let result = match tokio::fs::hard_link(&tmp, &path).await {
            Ok(()) => Ok(true),
            Err(_error) if tokio::fs::try_exists(&path).await.unwrap_or(false) => Ok(false),
            Err(error) => Err(ResumeError::Io(format!(
                "publish checkpoint {}: {error}",
                path.display()
            ))),
        };
        let _ = tokio::fs::remove_file(&tmp).await;
        result
    }

    async fn load(&self, thread_id: &str) -> Result<Option<AgentRunState>, ResumeError> {
        let path = self.path(thread_id);
        let bytes = match tokio::fs::read(&path).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(ResumeError::Io(format!("read {}: {}", path.display(), e))),
        };
        let state = serde_json::from_slice(&bytes)
            .map_err(|e| ResumeError::Serialize(format!("parse {}: {}", path.display(), e)))?;
        Ok(Some(state))
    }

    async fn clear(&self, thread_id: &str) -> Result<(), ResumeError> {
        let path = self.path(thread_id);
        match tokio::fs::remove_file(&path).await {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(ResumeError::Io(format!("remove {}: {}", path.display(), e))),
        }
    }
}

/// In-memory checkpoint store (tests / single-process runs).
#[derive(Default)]
pub struct MemoryRunCheckpointer {
    state: tokio::sync::Mutex<HashMap<String, AgentRunState>>,
}

impl MemoryRunCheckpointer {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl RunCheckpointer for MemoryRunCheckpointer {
    async fn save(&self, thread_id: &str, state: &AgentRunState) -> Result<(), ResumeError> {
        self.state
            .lock()
            .await
            .insert(thread_id.to_string(), state.clone());
        Ok(())
    }

    async fn save_if_absent(
        &self,
        thread_id: &str,
        state: &AgentRunState,
    ) -> Result<bool, ResumeError> {
        let mut states = self.state.lock().await;
        if states.contains_key(thread_id) {
            return Ok(false);
        }
        states.insert(thread_id.to_string(), state.clone());
        Ok(true)
    }

    async fn load(&self, thread_id: &str) -> Result<Option<AgentRunState>, ResumeError> {
        Ok(self.state.lock().await.get(thread_id).cloned())
    }

    async fn clear(&self, thread_id: &str) -> Result<(), ResumeError> {
        self.state.lock().await.remove(thread_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentAction, ToolInput};

    fn state(iteration: usize) -> AgentRunState {
        let mut inputs = HashMap::new();
        inputs.insert("input".to_string(), "goal".to_string());
        AgentRunState {
            run_id: Some("run-1".to_string()),
            parent_run_id: None,
            source_checkpoint_id: None,
            inputs,
            steps: vec![AgentStep::new(
                AgentAction {
                    tool: "calc".to_string(),
                    tool_input: ToolInput::Object {
                        value: serde_json::json!({"expression": "1+1"}),
                    },
                    log: String::new(),
                    tool_call_id: Some("call_1".to_string()),
                    server_executed: false,
                },
                "2",
            )],
            iteration,
            tool_calls: 1,
            tokens: Some(42),
            completed: false,
            pending_actions: Vec::new(),
            applied_tool_calls: Vec::new(),
            task_constraints: Vec::new(),
        }
    }

    #[tokio::test]
    async fn file_checkpointer_round_trip() {
        let dir = std::env::temp_dir().join(format!("lc-run-{}", uuid::Uuid::new_v4()));
        let store = FileRunCheckpointer::new(&dir).unwrap();
        assert!(store.load("thread-1").await.unwrap().is_none());
        store.save("thread-1", &state(3)).await.unwrap();

        let reopened = FileRunCheckpointer::new(&dir).unwrap();
        let loaded = reopened.load("thread-1").await.unwrap().unwrap();
        assert_eq!(loaded.iteration, 3);
        assert_eq!(loaded.run_id.as_deref(), Some("run-1"));
        assert_eq!(loaded.steps.len(), 1);
        reopened.clear("thread-1").await.unwrap();
        assert!(reopened.load("thread-1").await.unwrap().is_none());
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn memory_checkpointer_round_trip() {
        let store = MemoryRunCheckpointer::new();
        store.save("t", &state(2)).await.unwrap();
        assert_eq!(store.load("t").await.unwrap().unwrap().tokens, Some(42));
        store.clear("t").await.unwrap();
        assert!(store.load("t").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn file_checkpointer_save_if_absent_never_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let checkpointer = FileRunCheckpointer::new(dir.path()).unwrap();
        let mut first = state(1);
        first
            .inputs
            .insert("input".to_string(), "first".to_string());
        let mut second = state(2);
        second
            .inputs
            .insert("input".to_string(), "second".to_string());
        assert!(checkpointer.save_if_absent("thread", &first).await.unwrap());
        assert!(!checkpointer
            .save_if_absent("thread", &second)
            .await
            .unwrap());
        assert_eq!(
            checkpointer.load("thread").await.unwrap().unwrap().inputs["input"],
            "first"
        );
    }
}
