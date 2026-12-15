//! Bridge a LangGraph checkpointer into the durable run journal (0.35.0).
//!
//! The wrapper delegates every checkpoint operation to the inner backend and
//! records a `Custom` event (`"langgraph_checkpoint"`) on the owning run. A
//! failed journal write fails the checkpoint save, so the graph cannot advance
//! past a state that recovery would not see.

use std::sync::Arc;

use async_trait::async_trait;
use lc_langgraph::checkpointer::Checkpointer;
use lc_langgraph::errors::{GraphError, GraphResult};
use lc_langgraph::state::StateSchema;
use serde_json::json;

use super::{RunEventKind, RunHandle, RunJournal};

/// Wraps a LangGraph checkpointer and journals its saves/deletes.
pub struct JournaledCheckpointer<S: StateSchema, C: Checkpointer<S>> {
    inner: Arc<C>,
    journal: Arc<dyn RunJournal>,
    run_id: String,
    marker: std::marker::PhantomData<S>,
}

impl<S: StateSchema, C: Checkpointer<S>> JournaledCheckpointer<S, C> {
    /// Creates the wrapper for one durable run.
    pub fn new(inner: Arc<C>, journal: Arc<dyn RunJournal>, run_id: impl Into<String>) -> Self {
        Self {
            inner,
            journal,
            run_id: run_id.into(),
            marker: std::marker::PhantomData,
        }
    }

    fn handle(&self) -> RunHandle {
        RunHandle::new(Arc::clone(&self.journal), self.run_id.clone())
    }

    async fn record(
        &self,
        operation: &str,
        checkpoint_id: &str,
        thread: Option<&str>,
        recursion_count: Option<usize>,
    ) -> GraphResult<()> {
        let payload = json!({
            "operation": operation,
            "checkpoint_id": checkpoint_id,
            "thread": thread,
            "recursion_count": recursion_count,
        });
        self.handle()
            .append(RunEventKind::Custom {
                name: "langgraph_checkpoint".to_string(),
                payload,
            })
            .await
            .map(|_| ())
            .map_err(|error| GraphError::CheckpointError(error.to_string()))
    }
}

#[async_trait]
impl<S: StateSchema, C: Checkpointer<S>> Checkpointer<S> for JournaledCheckpointer<S, C> {
    async fn save(&self, state: &S, recursion_count: usize) -> GraphResult<String> {
        let id = self.inner.save(state, recursion_count).await?;
        self.record("save", &id, None, Some(recursion_count))
            .await?;
        Ok(id)
    }

    async fn save_threaded(
        &self,
        thread: &str,
        state: &S,
        recursion_count: usize,
    ) -> GraphResult<String> {
        let id = self
            .inner
            .save_threaded(thread, state, recursion_count)
            .await?;
        self.record("save", &id, Some(thread), Some(recursion_count))
            .await?;
        Ok(id)
    }

    async fn load(&self, checkpoint_id: &str) -> GraphResult<S> {
        self.inner.load(checkpoint_id).await
    }

    async fn list(&self) -> GraphResult<Vec<String>> {
        self.inner.list().await
    }

    async fn delete(&self, checkpoint_id: &str) -> GraphResult<()> {
        self.inner.delete(checkpoint_id).await?;
        self.record("delete", checkpoint_id, None, None).await
    }

    async fn last(&self) -> GraphResult<Option<(S, usize)>> {
        self.inner.last().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_langgraph::checkpointer::MemoryCheckpointer;
    use lc_langgraph::state::AgentState;

    #[tokio::test]
    async fn checkpoint_save_and_delete_are_journaled() {
        let journal: Arc<dyn RunJournal> = Arc::new(super::super::MemoryRunJournal::new());
        let inner = Arc::new(MemoryCheckpointer::<AgentState>::new());
        let checkpointer =
            JournaledCheckpointer::new(Arc::clone(&inner), Arc::clone(&journal), "lg-run");

        let state = AgentState::new("goal");
        let id = checkpointer.save(&state, 1).await.unwrap();
        assert_eq!(checkpointer.load(&id).await.unwrap().input, "goal");
        checkpointer.delete(&id).await.unwrap();

        let run = RunHandle::new(journal, "lg-run");
        let events = run.events().await.unwrap();
        assert_eq!(events.len(), 2);
        match &events[0].event {
            RunEventKind::Custom { name, payload } => {
                assert_eq!(name, "langgraph_checkpoint");
                assert_eq!(payload["operation"], "save");
                assert_eq!(payload["checkpoint_id"], id);
            }
            other => panic!("expected custom event, got {other:?}"),
        }
        assert!(matches!(
            &events[1].event,
            RunEventKind::Custom { payload, .. } if payload["operation"] == "delete"
        ));
    }
}
