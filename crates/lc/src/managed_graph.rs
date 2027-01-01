//! A durable graph interrupt bridge for the managed task service.

use lc_langgraph::{CompiledGraph, GraphError, NodeConfig, StateSchema};
use lc_runtime::managed::{correction::CorrectionLoop, Action, ManagedTask, Next, Step, Wait};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Serialize, Deserialize)]
struct GraphWait {
    namespace: String,
    node: String,
    payload: Value,
    #[serde(default)]
    instructions: Vec<String>,
    #[serde(default)]
    trigger: ManagedGraphTrigger,
}

/// Keep graph interrupts independent of verifier state. Existing GraphWait
/// values remain valid when the host migrates a running graph.
#[derive(Default, Serialize, Deserialize)]
struct GraphCheckpoint {
    graph: Option<GraphWait>,
    correction: Value,
    repair_state: Option<Value>,
}

impl GraphCheckpoint {
    fn read(checkpoint: &Value) -> Result<Self, String> {
        if checkpoint.is_null() {
            return Ok(Self::default());
        }
        if let Some(saved) = checkpoint.get("lc.graph.v2") {
            let mut parts: Self =
                serde_json::from_value(saved.clone()).map_err(|e| e.to_string())?;
            // Option<Value> otherwise conflates a valid null state with no repair.
            if saved.get("null_repair") == Some(&Value::Bool(true)) {
                if saved.get("repair_state") != Some(&Value::Null) {
                    return Err("invalid null repair checkpoint".into());
                }
                parts.repair_state = Some(Value::Null);
            }
            if parts.graph.is_some() == parts.repair_state.is_some() {
                return Err("ambiguous graph checkpoint".into());
            }
            return Ok(parts);
        }
        Ok(Self {
            graph: Some(serde_json::from_value(checkpoint.clone()).map_err(|e| e.to_string())?),
            ..Self::default()
        })
    }

    fn encode(&self) -> Result<Value, String> {
        let mut value = serde_json::to_value(self).map_err(|e| e.to_string())?;
        if self.repair_state == Some(Value::Null) {
            value["null_repair"] = Value::Bool(true);
        }
        Ok(serde_json::json!({"lc.graph.v2": value}))
    }
}

/// Host-selected condition used to resume a node after a durable suspension.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ManagedGraphTrigger {
    /// Wait for an authorized human answer.
    #[default]
    Human,
    /// Release the worker and check the dependent run after the interval.
    Timer {
        /// Delay in milliseconds. Must be nonzero.
        delay_ms: u64,
    },
    /// Wait for a trusted source hint or the fallback timer.
    Event {
        /// Configured event source.
        source: String,
        /// Correlation key.
        key: String,
        /// Fallback delay in milliseconds. Must be nonzero.
        fallback_ms: u64,
    },
}

/// Yield the graph and release its worker until the selected condition applies.
///
/// A timer or callback only resumes the node. The node must check the actual
/// dependent state with an authorized read before acting on a hint.
pub fn wait_for_graph<T>(trigger: ManagedGraphTrigger, payload: Value) -> Result<T, GraphError> {
    let payload = serde_json::json!({(TRIGGER_KEY): trigger, "details": payload});
    Err(GraphError::InterruptRequest { payload })
}

/// Rebuild one graph in a stable, run-specific checkpoint namespace.
///
/// The factory must attach a durable checkpointer using the supplied namespace.
/// Nodes which dispatch external operations can capture the current Step and
/// use its operation API. An interrupted node may be re-entered after a crash.
type Factory<S> = dyn Fn(&str, &Step) -> Result<CompiledGraph<S>, String> + Send + Sync;
type InitialState<S> = dyn Fn(&Step) -> Result<S, String> + Send + Sync;
type Output<S> = dyn Fn(S) -> Result<String, String> + Send + Sync;
type Replan<S> = dyn Fn(S, &Step) -> Result<S, String> + Send + Sync;

type Repair<S> = dyn Fn(S, &Step, &str) -> Result<S, String> + Send + Sync;

/// Host-owned control for child work reached from a managed graph.
///
/// The runtime calls dispatch after recording the parent's cancellation.
/// Reconciliation must use reads only. Implementations should resolve their
/// own verified child receipts using the parent run and tenant.
#[async_trait::async_trait]
pub trait GraphCancellation: Send + Sync + 'static {
    /// Send cancellation to the graph's confirmed children.
    async fn dispatch(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String>;
    /// Read the current disposition without resending an uncertain request.
    async fn reconcile(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String>;
}

/// Adapt a checkpointed graph to release its worker during a human interrupt.
///
/// The bridge pins a stable definition identifier. Change that value when the
/// graph or its checkpointer contract changes. It resumes exact dynamic
/// interrupts and requires an exact checkpoint at each graph boundary.
pub struct ManagedGraph<S: StateSchema> {
    definition: String,
    build: Box<Factory<S>>,
    initial: Box<InitialState<S>>,
    output: Box<Output<S>>,
    replan: Option<Box<Replan<S>>>,
    correction: Option<(CorrectionLoop, Box<Repair<S>>)>,
    cancellation: Option<(String, Box<dyn GraphCancellation>)>,
}

impl<S: StateSchema> ManagedGraph<S> {
    /// Build a bridge around a per-run graph factory and input/output mapping.
    pub fn new(
        definition: impl Into<String>,
        build: impl Fn(&str, &Step) -> Result<CompiledGraph<S>, String> + Send + Sync + 'static,
        initial: impl Fn(&Step) -> Result<S, String> + Send + Sync + 'static,
        output: impl Fn(S) -> Result<String, String> + Send + Sync + 'static,
    ) -> Result<Self, String> {
        let definition = definition.into();
        if definition.trim().is_empty() || definition.len() > 256 {
            return Err("a stable graph definition identifier is required".into());
        }
        Ok(Self {
            definition,
            build: Box::new(build),
            initial: Box::new(initial),
            output: Box::new(output),
            replan: None,
            correction: None,
            cancellation: None,
        })
    }

    /// Allow goal edits via a host-specific transformation of the suspended state.
    ///
    /// Replanning reads the exact previous checkpoint, discards the old answer,
    /// and starts the new revision in a fresh checkpoint namespace. Graph nodes
    /// that perform external effects must use the managed operation journal.
    /// The host's replan handler decides which completed state can be retained.
    pub fn with_goal_replan(
        mut self,
        transform: impl Fn(S, &Step) -> Result<S, String> + Send + Sync + 'static,
    ) -> Self {
        self.replan = Some(Box::new(transform));
        self
    }

    /// Check each candidate with a host verifier. A repair receives the last
    /// completed graph state and bounded diagnostic, in a fresh namespace.
    /// Retain the stable definition for all workers and journal any writes.
    pub fn with_correction(
        mut self,
        policy: CorrectionLoop,
        repair: impl Fn(S, &Step, &str) -> Result<S, String> + Send + Sync + 'static,
    ) -> Self {
        self.correction = Some((policy, Box::new(repair)));
        self
    }

    /// Attach child cancellation to managed cancellation and recovery.
    ///
    /// The host selects a stable handler identity and changes it when the
    /// destination or scope contract changes.
    pub fn with_cancellation(
        mut self,
        identity: impl Into<String>,
        handler: impl GraphCancellation,
    ) -> Result<Self, String> {
        let identity = identity.into();
        if identity.trim().is_empty() || identity.len() > 256 {
            return Err("a stable graph cancellation handler identity is required".into());
        }
        self.cancellation = Some((identity, Box::new(handler)));
        Ok(self)
    }

    fn namespace(&self, step: &Step) -> String {
        let data = serde_json::json!([self.definition, step.tenant, step.run_id]);
        format!("managed-graph-{:x}", Sha256::digest(data.to_string()))
    }
}

const GRAPH_INPUT: &str = "graph-interrupt";
const CHECKPOINT_ID: &str = "__checkpoint_id";
const TRIGGER_KEY: &str = "lc.managed_graph.trigger";

#[async_trait::async_trait]
impl<S: StateSchema> ManagedTask for ManagedGraph<S> {
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        let mode = if self.replan.is_some() {
            "managed-graph/v1/replan"
        } else {
            "managed-graph/v1"
        };
        let bytes = match &self.cancellation {
            Some((identity, _)) => serde_json::to_vec(&(mode, &self.definition, identity)),
            None => serde_json::to_vec(&(mode, &self.definition)),
        }
        .map_err(|error| error.to_string())?;
        let mut hash = Sha256::new();
        hash.update(bytes);
        if let Some((policy, _)) = &self.correction {
            hash.update(
                serde_json::to_vec(&("correction/v2", policy.identity()))
                    .map_err(|e| e.to_string())?,
            );
        }
        Ok(Some(format!("{:x}", hash.finalize())))
    }

    fn validate_action(&self, action: &Action) -> Result<(), String> {
        if self.replan.is_none() && matches!(action, Action::Append { .. } | Action::Revise { .. })
        {
            return Err("graph goal edits require a definition-specific migration".into());
        }
        Ok(())
    }

    async fn cancel_remote(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        match &self.cancellation {
            Some((_, handler)) => handler.dispatch(run_id, tenant).await,
            None => Ok("local-only".into()),
        }
    }

    async fn reconcile_cancel(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        match &self.cancellation {
            Some((_, handler)) => handler.reconcile(run_id, tenant).await,
            None => Ok("unknown".into()),
        }
    }

    async fn assess_candidate(
        &self,
        step: &Step,
        output: String,
    ) -> Result<(Next, Option<lc_runtime::quality::EvidenceWindow>), String> {
        let Some((policy, _)) = &self.correction else {
            return Ok((Next::Done(output), None));
        };
        let (state, answer): (Value, String) =
            serde_json::from_str(&output).map_err(|e| e.to_string())?;
        let mut check = step.clone();
        check.checkpoint = GraphCheckpoint::read(&step.checkpoint)?.correction;
        let (mut decision, window) = policy.assess(&check, answer).await?;
        if let Next::Wait(wait) = &mut decision {
            wait.checkpoint = GraphCheckpoint {
                graph: None,
                correction: wait.checkpoint.take(),
                repair_state: Some(state),
            }
            .encode()?;
        }
        Ok((decision, window))
    }

    async fn step(&self, mut step: Step) -> Result<Next, String> {
        if !step.current().await? {
            return Err("graph invocation was superseded".into());
        }
        let mut namespace = self.namespace(&step);
        let mut config = NodeConfig::default();
        config
            .metadata
            .insert("managed_run_id".into(), step.run_id.clone().into());
        config
            .metadata
            .insert("managed_control_version".into(), step.version.into());
        let parts = GraphCheckpoint::read(&step.checkpoint)?;
        let correction = parts.correction;
        if self.correction.is_none() && !correction.is_null() {
            return Err("missing graph correction policy".into());
        }
        let result = if let Some(state) = parts.repair_state {
            let (policy, repair) = self
                .correction
                .as_ref()
                .ok_or("missing graph repair handler")?;
            let mut check = step.clone();
            check.checkpoint = correction.clone();
            let old: S = serde_json::from_value(state).map_err(|e| e.to_string())?;
            step.checkpoint = Value::Null;
            let updated = match policy.feedback(&check)? {
                Some(diagnostic) => repair(old, &step, &diagnostic)?,
                None => self
                    .replan
                    .as_ref()
                    .ok_or("graph repair revision changed")?(old, &step)?,
            };
            namespace = format!("{namespace}-repair-{}", step.generation);
            (self.build)(&namespace, &step)?
                .invoke_with_config(updated, config)
                .await
        } else if parts.graph.is_none() {
            (self.build)(&namespace, &step)?
                .invoke_with_config((self.initial)(&step)?, config)
                .await
        } else {
            let wait = parts.graph.ok_or("missing graph continuation")?;
            step.checkpoint = serde_json::to_value(&wait).map_err(|e| e.to_string())?;
            // Goal revisions preserve the originating run prefix and only add
            // a numeric version suffix. Never trust an arbitrary checkpoint path.
            let valid_revision = self.replan.is_some()
                && wait
                    .namespace
                    .strip_prefix(&namespace)
                    .and_then(|s| s.strip_prefix("-revision-"))
                    .and_then(|s| s.parse::<u64>().ok().filter(|v| v.to_string() == s))
                    .is_some_and(|v| v <= step.version);
            let valid_repair = self.correction.is_some()
                && wait
                    .namespace
                    .strip_prefix(&format!("{namespace}-repair-"))
                    .and_then(|s| s.parse::<u64>().ok().filter(|n| n.to_string() == s))
                    .is_some_and(|n| n > 0 && n < step.generation);
            if wait.namespace != namespace && !valid_revision && !valid_repair {
                return Err("graph continuation does not match its checkpoint".into());
            }
            if wait.instructions != step.instructions {
                let replan = self
                    .replan
                    .as_ref()
                    .ok_or("graph goal edits require a replan handler")?;
                let graph = (self.build)(&wait.namespace, &step)?;
                let old = graph
                    .interrupt_state(&wait.node, &wait.payload)
                    .await
                    .map_err(|error| error.to_string())?;
                let updated = replan(old, &step)?;
                namespace = format!("{namespace}-revision-{}", step.version);
                (self.build)(&namespace, &step)?
                    .invoke_with_config(updated, config)
                    .await
            } else {
                namespace = wait.namespace;
                let graph = (self.build)(&namespace, &step)?;
                let answer = match wait.trigger {
                    ManagedGraphTrigger::Human => {
                        if step.answer_key.as_deref() != Some(GRAPH_INPUT) {
                            return Err("graph answer does not match its question".into());
                        }
                        step.answer.ok_or("graph answer is missing")?
                    }
                    ManagedGraphTrigger::Timer { .. } | ManagedGraphTrigger::Event { .. } => {
                        serde_json::json!({"kind":"wake", "deadline_elapsed":step.expired})
                    }
                };
                graph
                    .resume_from_interrupt(&wait.node, &wait.payload, answer)
                    .await
            }
        };
        match result {
            Ok(result) if self.correction.is_some() => {
                let state = serde_json::to_value(&result.final_state).map_err(|e| e.to_string())?;
                let output = (self.output)(result.final_state)?;
                serde_json::to_string(&(state, output))
                    .map(Next::Done)
                    .map_err(|e| e.to_string())
            }
            Ok(result) => (self.output)(result.final_state).map(Next::Done),
            Err(GraphError::DynamicInterrupt { mut node, payload }) => {
                let checkpoint_key = if payload.get(lc_langgraph::SUBGRAPH_TERRITORY_KEY).is_some()
                {
                    node = payload
                        .get(lc_langgraph::SUBGRAPH_PARENT_NODE_KEY)
                        .and_then(Value::as_str)
                        .ok_or("managed subgraph interrupt lacks an enclosing node")?
                        .to_string();
                    lc_langgraph::SUBGRAPH_PARENT_CHECKPOINT_KEY
                } else {
                    CHECKPOINT_ID
                };
                if payload
                    .get(checkpoint_key)
                    .and_then(Value::as_str)
                    .is_none()
                {
                    return Err("managed graph interrupt lacks an exact checkpoint".into());
                }
                let trigger: ManagedGraphTrigger = payload
                    .get(TRIGGER_KEY)
                    .map(|value| serde_json::from_value(value.clone()))
                    .transpose()
                    .map_err(|error| error.to_string())?
                    .unwrap_or_default();
                let wait = GraphWait {
                    namespace,
                    node,
                    payload,
                    instructions: step.instructions,
                    trigger: trigger.clone(),
                };
                let checkpoint = if self.correction.is_some() {
                    GraphCheckpoint {
                        graph: Some(wait),
                        correction,
                        repair_state: None,
                    }
                    .encode()?
                } else {
                    serde_json::to_value(wait).map_err(|error| error.to_string())?
                };
                let condition = match trigger {
                    ManagedGraphTrigger::Human => Wait::question(GRAPH_INPUT, checkpoint),
                    ManagedGraphTrigger::Timer { delay_ms } if delay_ms > 0 => {
                        Wait::timer(delay_ms, checkpoint)
                    }
                    ManagedGraphTrigger::Event {
                        source,
                        key,
                        fallback_ms,
                    } if fallback_ms > 0 => Wait::event(source, key, fallback_ms, checkpoint),
                    _ => return Err("graph wait interval must be nonzero".into()),
                };
                Ok(Next::Wait(condition))
            }
            Err(error) => Err(error.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_langgraph::{
        AgentState, FileCheckpointer, GraphBuilder, InterruptibleNode, NodeResult, StateUpdate,
        END, START,
    };
    use lc_runtime::managed::{
        correction::{Verdict, Verifier},
        open, Command,
    };
    use std::{future::Future, pin::Pin, sync::Arc};

    #[test]
    fn managed_graph_null_state_survives_repair_checkpoint() {
        let checkpoint = GraphCheckpoint {
            repair_state: Some(Value::Null),
            ..GraphCheckpoint::default()
        };
        let mut saved = checkpoint.encode().unwrap();
        assert_eq!(
            GraphCheckpoint::read(&saved).unwrap().repair_state,
            Some(Value::Null)
        );
        saved["lc.graph.v2"]["null_repair"] = Value::Bool(false);
        assert!(GraphCheckpoint::read(&saved).is_err());
    }

    struct Check;
    #[async_trait::async_trait]
    impl Verifier for Check {
        async fn verify(&self, _: &Step, candidate: &str) -> Result<Verdict, String> {
            match candidate {
                "old" => Ok(Verdict::Repair("update".into())),
                "new" => Ok(Verdict::Passed {
                    resource: "new".into(),
                    evidence: "checked".into(),
                }),
                _ => Err("unexpected candidate".into()),
            }
        }
    }

    #[tokio::test]
    async fn managed_graph_approval_and_correction_preserve_their_own_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        let reopen = || {
            let root = dir.path().join("graph");
            let task = ManagedGraph::new(
                "graph-v1",
                move |namespace, _| {
                    let graph = GraphBuilder::new()
                        .add_node(InterruptibleNode::new(
                            "check",
                            |state: &AgentState, answer: Option<&Value>| {
                                let mut state = state.clone();
                                let answer = answer.cloned();
                                Box::pin(async move {
                                    if answer.is_none() {
                                        return Err(GraphError::InterruptRequest {
                                            payload: serde_json::json!({"question":"approve"}),
                                        });
                                    }
                                    state.set_output(state.input.clone());
                                    Ok(StateUpdate::full(state))
                                })
                                    as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
                            },
                        ))
                        .add_edge(START, "check")
                        .add_edge("check", END)
                        .compile()
                        .map_err(|e| e.to_string())?;
                    let store =
                        FileCheckpointer::new(root.join(namespace)).map_err(|e| e.to_string())?;
                    Ok(graph.with_checkpointer(store))
                },
                |step| Ok(AgentState::new(step.input.clone())),
                |state| state.output.ok_or("missing output".into()),
            )
            .unwrap()
            .with_correction(
                CorrectionLoop::new("check", 1, Arc::new(Check)).unwrap(),
                |state, _, reason| {
                    assert_eq!(state.output.as_deref(), Some("old"));
                    assert_eq!(reason, "update");
                    Ok(AgentState::new("new"))
                },
            );
            open(dir.path().join("db"), task).unwrap()
        };
        let first = reopen();
        let run = first.submit("old".into()).await.unwrap();
        drop(first);
        for index in 0..2 {
            let worker = reopen();
            worker.process_one().await.unwrap();
            let view = worker.managed_view(&run, None).await.unwrap();
            assert_eq!(view.key.as_deref(), Some(GRAPH_INPUT));
            worker
                .command(
                    &run,
                    None,
                    Command {
                        id: format!("approve-{index}"),
                        expected: view.version,
                        action: Action::Answer {
                            generation: view.generation,
                            key: GRAPH_INPUT.into(),
                            value: Value::Bool(true),
                        },
                    },
                )
                .await
                .unwrap();
            worker.process_one().await.unwrap();
            assert_eq!(
                worker.evidence_report(&run).await.unwrap().is_some(),
                index == 1
            );
        }
    }
}
