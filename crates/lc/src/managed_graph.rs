//! A durable graph interrupt bridge for the managed task service.

use lc_langgraph::{CompiledGraph, GraphError, NodeConfig, StateSchema};
use lc_runtime::managed::{Action, ManagedTask, Next, Step, Wait};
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
        Ok(Some(format!("{:x}", Sha256::digest(bytes))))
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

    async fn step(&self, step: Step) -> Result<Next, String> {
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
        let result = if step.checkpoint.is_null() {
            (self.build)(&namespace, &step)?
                .invoke_with_config((self.initial)(&step)?, config)
                .await
        } else {
            let wait: GraphWait = serde_json::from_value(step.checkpoint.clone())
                .map_err(|error| error.to_string())?;
            // Goal revisions preserve the originating run prefix and only add
            // a numeric version suffix. Never trust an arbitrary checkpoint path.
            let valid_revision = self.replan.is_some()
                && wait
                    .namespace
                    .strip_prefix(&namespace)
                    .and_then(|s| s.strip_prefix("-revision-"))
                    .and_then(|s| s.parse::<u64>().ok().filter(|v| v.to_string() == s))
                    .is_some_and(|v| v <= step.version);
            if wait.namespace != namespace && !valid_revision {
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
                let checkpoint = serde_json::to_value(wait).map_err(|error| error.to_string())?;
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
