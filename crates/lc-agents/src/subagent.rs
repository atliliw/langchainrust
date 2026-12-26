//! Subagent support: run a child agent in a **fresh context** and return only
//! its structured summary to the parent.
//!
//! This is deliberately different from the orchestrators
//! ([`crate::orchestrator::Supervisor`], [`crate::orchestrator::FanOutFanIn`],
//! [`crate::orchestrator::SequentialPipeline`]): those share one message
//! history and change *roles*; a subagent gets an empty history and only the
//! task text, so its intermediate tool calls and failures never pollute the
//! parent context.
//!
//! # Example
//!
//! ```ignore
//! use lc_agents::subagent::{SubagentConfig, SubagentTool};
//! use std::sync::Arc;
//!
//! // The factory builds a *fresh* executor for each call. It also receives the
//! // child depth so recursive subagents can enforce a depth cap.
//! let factory = Arc::new(|depth: usize| {
//!     // build an AgentExecutor with the tools/budget/approval you want the
//!     // child to have, then return it
//!     # let _ = depth; todo!()
//! });
//!
//! let tool = SubagentTool::new(
//!     SubagentConfig::new("researcher", "Delegate a research sub-task"),
//!     factory,
//! );
//! ```
//!
//! # Invariants
//!
//! 1. The child starts from an empty context; only `task` is passed in.
//! 2. Only the child's final answer is returned, wrapped in a small JSON
//!    envelope — no intermediate steps.
//! 3. `depth` is capped by [`SubagentConfig::max_depth`]; exceeding it returns
//!    a deterministic `ToolError::ExecutionFailed`, never a panic.
//! 4. Tool subset / budget / approval belong to the factory: it constructs the
//!    child executor, so the parent cannot silently grant more than it passes.

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::executor::{AgentError, AgentExecutor};
use crate::governance::ToolGovernor;
use crate::orchestrator::RunContext;
use lc_core::decision::{content_hash, DecisionEvent, DecisionKind};
use lc_core::identity::Principal;
use lc_core::tools::{BaseTool, ToolError};

/// Configuration for one subagent tool.
#[derive(Debug, Clone)]
pub struct SubagentConfig {
    /// Tool name the parent model sees.
    pub name: String,
    /// Tool description the parent model sees.
    pub description: String,
    /// Maximum nesting depth. Depth 0 is the first child; a subagent created
    /// with `depth >= max_depth` refuses to run.
    pub max_depth: usize,
    /// Optional wall-clock deadline for the child call.
    pub deadline: Option<std::time::Duration>,
    /// Optional cancellation token checked before delegating and after return.
    pub cancellation: Option<lc_core::runnables::CancellationToken>,
    /// Require the child executor to declare an isolated managed workspace.
    pub require_isolated_workspace: bool,
    /// Reject the result when the child reports more tool calls than this.
    pub max_tool_calls: Option<usize>,
    /// Reject the result when the child reports more tokens than this.
    pub max_tokens: Option<usize>,
}

impl SubagentConfig {
    /// Creates a config with the default depth cap (2).
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            max_depth: 2,
            deadline: None,
            cancellation: None,
            require_isolated_workspace: false,
            max_tool_calls: None,
            max_tokens: None,
        }
    }

    /// Sets the nesting depth cap.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets a wall-clock deadline for the child call.
    pub fn with_deadline(mut self, deadline: std::time::Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Checks this token before delegating and after the child returns.
    pub fn with_cancellation(mut self, token: lc_core::runnables::CancellationToken) -> Self {
        self.cancellation = Some(token);
        self
    }

    /// Requires the child executor to have a managed workspace.
    pub fn require_isolated_workspace(mut self) -> Self {
        self.require_isolated_workspace = true;
        self
    }

    /// Rejects results above a tool-call budget (checked after the child run).
    pub fn with_max_tool_calls(mut self, max_tool_calls: usize) -> Self {
        self.max_tool_calls = Some(max_tool_calls);
        self
    }

    /// Rejects results above a token budget (checked after the child run).
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

impl Default for SubagentConfig {
    fn default() -> Self {
        Self::new(
            "subagent",
            "Delegate a self-contained sub-task to a child agent",
        )
    }
}

/// Builds a fresh child executor for the given depth.
///
/// The factory owns the child's tool set, budget, approval handler and model;
/// `SubagentTool` only enforces depth and the summary-only contract.
pub type SubagentFactory =
    Arc<dyn Fn(usize) -> Result<Arc<AgentExecutor>, AgentError> + Send + Sync>;

/// A [`BaseTool`] that delegates to a child agent in an isolated context.
pub struct SubagentTool {
    config: SubagentConfig,
    factory: SubagentFactory,
    depth: usize,
    /// Optional parent run context used to record spawn/return decisions.
    run_context: Option<RunContext>,
    /// Optional durable parent run: each call becomes a child run in the tree.
    durable_parent: Option<crate::durable::RunHandle>,
    /// Parent workspace used to prove that an "isolated" child is not the
    /// parent directory or a sibling's directory.
    parent_workspace: Option<std::path::PathBuf>,
    /// Optional parent tool governor inherited by child executors without one.
    tool_governor: Option<Arc<dyn ToolGovernor>>,
    /// Optional parent governance principal inherited by child executors.
    governance_principal: Option<Principal>,
}

/// Process-wide workspace reservations.
///
/// Shared by every `SubagentTool` instance so two different subagent tools in
/// the same process cannot hand the same directory to concurrent children.
/// Cross-process coordination remains the caller's responsibility.
fn active_workspaces() -> &'static std::sync::Mutex<std::collections::HashSet<std::path::PathBuf>> {
    static ACTIVE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<std::path::PathBuf>>,
    > = std::sync::OnceLock::new();
    ACTIVE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

/// Releases a child workspace reservation when the delegated call returns.
struct WorkspaceReservation {
    path: std::path::PathBuf,
}

impl Drop for WorkspaceReservation {
    fn drop(&mut self) {
        if let Ok(mut active) = active_workspaces().lock() {
            active.remove(&self.path);
        }
    }
}

impl SubagentTool {
    /// Creates a root-level subagent tool (depth 0).
    pub fn new(config: SubagentConfig, factory: SubagentFactory) -> Self {
        Self {
            config,
            factory,
            depth: 0,
            run_context: None,
            durable_parent: None,
            parent_workspace: None,
            tool_governor: None,
            governance_principal: None,
        }
    }

    /// Declares the parent's managed workspace.
    ///
    /// Required with [`SubagentConfig::require_isolated_workspace`]: the child
    /// directory is canonicalized and must not equal, contain, or be contained
    /// by this directory. The same path cannot be used by two in-flight calls
    /// of any subagent tool in this process.
    pub fn with_parent_workspace(mut self, workspace: impl Into<std::path::PathBuf>) -> Self {
        self.parent_workspace = Some(workspace.into());
        self
    }

    /// Records each delegated call as a child run of `parent` (0.35.0).
    ///
    /// The parent journal gets `ChildSpawned` / `ChildFinished`; the returned
    /// child id is the same one the parent can look up later. A failed factory
    /// or child is recorded as [`crate::durable::ChildStatus::Failed`].
    pub fn with_durable_parent(mut self, parent: crate::durable::RunHandle) -> Self {
        self.durable_parent = Some(parent);
        self
    }

    /// Attaches the parent run context so spawn/return decisions are recorded.
    pub fn with_run_context(mut self, ctx: RunContext) -> Self {
        self.run_context = Some(ctx);
        self
    }

    /// Sets the current depth (used by a factory when wiring nested subagents).
    pub fn with_depth(mut self, depth: usize) -> Self {
        self.depth = depth;
        self
    }

    /// Returns the configured depth cap.
    pub fn max_depth(&self) -> usize {
        self.config.max_depth
    }

    /// Sets a parent tool governor inherited by child executors. When the tool
    /// runs inside a governed parent executor the governor/principal are
    /// inherited automatically via the task-local governance context. If the
    /// factory already attached a child governor, the parent and child
    /// governors are combined (both must allow — effective policy intersection),
    /// so the parent policy cannot be bypassed by a child-specific governor.
    pub fn with_tool_governor(mut self, governor: Arc<dyn ToolGovernor>) -> Self {
        self.tool_governor = Some(governor);
        self
    }

    /// Sets the authenticated principal inherited by child executors.
    pub fn with_governance_principal(mut self, principal: Principal) -> Self {
        self.governance_principal = Some(principal);
        self
    }

    /// Sets both parent governor and principal for child inheritance.
    pub fn with_governance(
        mut self,
        governor: Arc<dyn ToolGovernor>,
        principal: Option<Principal>,
    ) -> Self {
        self.tool_governor = Some(governor);
        if principal.is_some() {
            self.governance_principal = principal;
        }
        self
    }

    fn inherit_governance(&self, child: Arc<AgentExecutor>) -> Arc<AgentExecutor> {
        let inherited = crate::governance::current_tool_governance();
        let mut governors = Vec::with_capacity(3);
        for governor in [
            inherited.as_ref().map(|(governor, _)| governor),
            self.tool_governor.as_ref(),
            child.tool_governor.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if !governors.iter().any(|prior| Arc::ptr_eq(prior, governor)) {
                governors.push(Arc::clone(governor));
            }
        }
        let combined_governor = governors
            .into_iter()
            .reduce(crate::governance::combine_tool_governors);
        let parent_principal = inherited
            .and_then(|(_, principal)| principal)
            .or_else(|| self.governance_principal.clone());
        let attach_governor = combined_governor.is_some()
            && !matches!(
                (&combined_governor, &child.tool_governor),
                (Some(new), Some(old)) if Arc::ptr_eq(new, old)
            );
        let attach_principal =
            parent_principal.is_some() && child.governance_principal != parent_principal;
        if !attach_governor && !attach_principal {
            return child;
        }
        let mut copy = (*child).clone_for_task();
        if attach_governor {
            copy.tool_governor = combined_governor;
        }
        if attach_principal {
            copy.governance_principal = parent_principal;
        }
        Arc::new(copy)
    }
}

enum ChildCall {
    Done(Result<String, AgentError>),
    TimedOut,
    Cancelled,
}

#[derive(Debug, Deserialize)]
struct SubagentInput {
    task: String,
}

#[derive(Debug, Serialize)]
struct SubagentReport {
    status: &'static str,
    summary: String,
}

#[async_trait]
impl BaseTool for SubagentTool {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn description(&self) -> &str {
        &self.config.description
    }

    fn args_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Self-contained description of the sub-task. The child cannot see the parent conversation."
                }
            },
            "required": ["task"]
        }))
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        self.run_with_stable_id(None, input).await
    }

    async fn run_with_call_id(&self, call_id: &str, input: String) -> Result<String, ToolError> {
        self.run_with_stable_id(Some(call_id), input).await
    }

    async fn run_with_operation(
        &self,
        context: &lc_core::tools::ToolOperationContext,
        input: String,
    ) -> Result<String, ToolError> {
        self.run_with_stable_id(Some(&context.tool_call_id), input)
            .await
    }
}

impl SubagentTool {
    async fn run_with_stable_id(
        &self,
        call_id: Option<&str>,
        input: String,
    ) -> Result<String, ToolError> {
        if self.depth >= self.config.max_depth {
            return Err(ToolError::ExecutionFailed(format!(
                "subagent '{}' depth limit reached (depth={}, max_depth={})",
                self.config.name, self.depth, self.config.max_depth
            )));
        }

        let args: SubagentInput = serde_json::from_str(&input).map_err(|e| {
            ToolError::InvalidInput(format!(
                "subagent '{}' expects {{\"task\": \"...\"}}: {e}",
                self.config.name
            ))
        })?;

        // 0.35.0: every delegated call is a child run in the durable tree. A stable
        // call id gives the child a stable id, so replaying the same planned
        // call adopts the existing child instead of dispatching a second one.
        let durable_child = match &self.durable_parent {
            Some(parent) => {
                let spawned = match call_id {
                    Some(call_id) => {
                        let fingerprint = format!("{}:{call_id}", parent.run_id());
                        let child_id =
                            format!("child-{}", content_hash(&fingerprint).replace(':', "-"));
                        parent
                            .child_with_id(child_id, self.config.name.clone(), args.task.clone())
                            .await
                    }
                    None => {
                        parent
                            .child(self.config.name.clone(), args.task.clone())
                            .await
                    }
                };
                match spawned {
                    Ok(child) => Some(child),
                    Err(error) => {
                        return Err(ToolError::ExecutionFailed(format!(
                            "subagent '{}' could not record a child run: {error}",
                            self.config.name
                        )));
                    }
                }
            }
            None => None,
        };

        // Replay: if this child already reached a terminal state, reuse it
        // instead of executing the child agent again.
        if let Some(child) = &durable_child {
            let events = child.events().await.map_err(|error| {
                ToolError::ExecutionFailed(format!(
                    "subagent '{}' could not read its child run: {error}",
                    self.config.name
                ))
            })?;
            if let Some(terminal) = events.iter().rev().find(|event| {
                matches!(
                    event.event,
                    crate::durable::RunEventKind::RunFinished { .. }
                        | crate::durable::RunEventKind::RunFailed { .. }
                        | crate::durable::RunEventKind::RunPaused { .. }
                )
            }) {
                match &terminal.event {
                    crate::durable::RunEventKind::RunFinished { output, .. } => {
                        if let Some(parent) = &self.durable_parent {
                            let _ = parent
                                .finish_child(
                                    child,
                                    crate::durable::ChildStatus::Succeeded,
                                    Some(output.clone()),
                                )
                                .await;
                        }
                        return serde_json::to_string(&SubagentReport {
                            status: "ok",
                            summary: output.clone(),
                        })
                        .map_err(|error| {
                            ToolError::ExecutionFailed(format!(
                                "subagent report encode failed: {error}"
                            ))
                        });
                    }
                    crate::durable::RunEventKind::RunFailed { error } => {
                        if let Some(parent) = &self.durable_parent {
                            let _ = parent
                                .finish_child(
                                    child,
                                    crate::durable::ChildStatus::Failed,
                                    Some(error.clone()),
                                )
                                .await;
                        }
                        return Err(ToolError::ExecutionFailed(format!(
                            "subagent '{}' previously failed: {error}",
                            self.config.name
                        )));
                    }
                    crate::durable::RunEventKind::RunPaused { reason } => {
                        if let Some(parent) = &self.durable_parent {
                            let _ = parent
                                .finish_child(child, crate::durable::ChildStatus::Unknown, None)
                                .await;
                        }
                        return Err(ToolError::ExecutionFailed(format!(
                            "subagent '{}' is paused: {reason}",
                            self.config.name
                        )));
                    }
                    _ => {}
                }
            }
            // A freshly spawned child has only `RunStarted`; only a child with
            // real progress and no terminal event is an unknown-side-effect
            // history that must not be replayed blindly.
            if events.iter().any(|event| {
                !matches!(event.event, crate::durable::RunEventKind::RunStarted { .. })
            }) {
                if let Some(parent) = &self.durable_parent {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Unknown, None)
                        .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' child run has no terminal state; refusing to replay an unknown side-effect history",
                    self.config.name
                )));
            }
        }

        let spawn_step = if let Some(ctx) = &self.run_context {
            let task = args.task.clone();
            let name = self.config.name.clone();
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Handoff)
                    .orchestrator("Subagent")
                    .round(self.depth + 1)
                    .from("parent")
                    .to(name)
                    .task(task)
            })
            .await
        } else {
            String::new()
        };
        let child_ctx = match &self.run_context {
            Some(ctx) if !spawn_step.is_empty() => Some(ctx.clone().with_parent_step(spawn_step)),
            Some(ctx) => Some(ctx.clone()),
            None => None,
        };

        // A fresh executor is built per call: no parent messages, no shared
        // scratchpad. The child only sees `task`.
        let child = match (self.factory)(self.depth + 1) {
            Ok(child) => self.inherit_governance(child),
            Err(error) => {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    if let Err(error) = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await
                    {
                        log::warn!(
                            target: "lc_agents::durable",
                            "failed to record failed child run: {error}"
                        );
                    }
                }
                if let Some(ctx) = &child_ctx {
                    let message = error.to_string();
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Subagent")
                            .to(self.config.name.clone())
                            .error(message)
                    })
                    .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' factory failed: {error}",
                    self.config.name
                )));
            }
        };

        if self
            .config
            .cancellation
            .as_ref()
            .is_some_and(|token| token.is_cancelled())
        {
            if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                let _ = parent
                    .finish_child(child, crate::durable::ChildStatus::Unknown, None)
                    .await;
            }
            return Err(ToolError::ExecutionFailed(format!(
                "subagent '{}' was cancelled before delegation",
                self.config.name
            )));
        }
        if let Some(limit) = self.config.max_tool_calls {
            let enforced = child.budget().and_then(|budget| budget.max_tool_calls);
            if enforced.is_none_or(|enforced| enforced > limit) {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' requires the child executor to enforce max_tool_calls <= {limit}",
                    self.config.name
                )));
            }
        }
        if let Some(limit) = self.config.max_tokens {
            let enforced = child.budget().and_then(|budget| budget.max_tokens);
            if enforced.is_none_or(|enforced| enforced > limit) {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' requires the child executor to enforce max_tokens <= {limit}",
                    self.config.name
                )));
            }
        }
        let mut _workspace_reservation = None;
        if self.config.require_isolated_workspace {
            let reason = match (
                self.parent_workspace.as_deref(),
                child.workspace_directory(),
            ) {
                (_, None) => Some("requires an isolated managed workspace".to_string()),
                (None, Some(_)) => Some(
                    "requires with_parent_workspace so the child directory can be compared \
                     with the parent"
                        .to_string(),
                ),
                (Some(parent), Some(workspace)) => {
                    let parent = parent.canonicalize().map_err(|error| {
                        ToolError::ExecutionFailed(format!(
                            "subagent '{}' parent workspace cannot be resolved: {error}",
                            self.config.name
                        ))
                    })?;
                    let workspace = workspace.canonicalize().map_err(|error| {
                        ToolError::ExecutionFailed(format!(
                            "subagent '{}' workspace cannot be resolved: {error}",
                            self.config.name
                        ))
                    })?;
                    if parent == workspace {
                        Some(format!(
                            "child workspace {} is the parent workspace, not an isolated directory",
                            workspace.display()
                        ))
                    } else if parent.starts_with(&workspace) || workspace.starts_with(&parent) {
                        Some(format!(
                            "child workspace {} overlaps the parent workspace {}, not an \
                             isolated directory",
                            workspace.display(),
                            parent.display()
                        ))
                    } else {
                        let mut active = active_workspaces().lock().map_err(|_| {
                            ToolError::ExecutionFailed(
                                "subagent workspace registry is poisoned".to_string(),
                            )
                        })?;
                        let overlaps = active.iter().any(|existing| {
                            existing == &workspace
                                || existing.starts_with(&workspace)
                                || workspace.starts_with(existing)
                        });
                        if overlaps {
                            Some(format!(
                                "child workspace {} overlaps another in-flight subagent workspace",
                                workspace.display()
                            ))
                        } else {
                            active.insert(workspace.clone());
                            _workspace_reservation = Some(WorkspaceReservation { path: workspace });
                            None
                        }
                    }
                }
            };
            if let Some(reason) = reason {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' {reason}",
                    self.config.name
                )));
            }
        }
        if let Some(ctx) = &child_ctx {
            if let Err(error) = ctx.check_governor() {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    if let Err(error) = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await
                    {
                        log::warn!(
                            target: "lc_agents::durable",
                            "failed to record failed child run: {error}"
                        );
                    }
                }
                return Err(ToolError::ExecutionFailed(error.to_string()));
            }
        }
        // Race the child against the parent's cancellation token so a cancel
        // during execution actually stops the child loop. Without a deadline,
        // the child would otherwise run to completion before the post-check.
        let invoke_child = async {
            match self.config.deadline {
                Some(deadline) => {
                    match tokio::time::timeout(deadline, child.invoke(args.task)).await {
                        Ok(result) => ChildCall::Done(result),
                        Err(_) => ChildCall::TimedOut,
                    }
                }
                None => ChildCall::Done(child.invoke(args.task).await),
            }
        };
        let call = match &self.config.cancellation {
            Some(token) => {
                tokio::select! {
                    biased;
                    _ = token.cancelled() => ChildCall::Cancelled,
                    call = invoke_child => call,
                }
            }
            None => invoke_child.await,
        };
        let invoked = match call {
            ChildCall::Done(result) => result,
            ChildCall::TimedOut | ChildCall::Cancelled => {
                if let Some(token) = child.cancellation_token() {
                    token.cancel();
                }
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Unknown, None)
                        .await;
                }
                let reason = if matches!(call, ChildCall::TimedOut) {
                    "exceeded its deadline"
                } else {
                    "was cancelled during execution"
                };
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' {reason}; side effects are unknown",
                    self.config.name
                )));
            }
        };
        let output = match invoked {
            Ok(output) => {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    if let Err(error) = parent
                        .finish_child(
                            child,
                            crate::durable::ChildStatus::Succeeded,
                            Some(output.clone()),
                        )
                        .await
                    {
                        log::warn!(
                            target: "lc_agents::durable",
                            "failed to record successful child run: {error}"
                        );
                    }
                }
                output
            }
            Err(error) => {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    if let Err(error) = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await
                    {
                        log::warn!(
                            target: "lc_agents::durable",
                            "failed to record failed child run: {error}"
                        );
                    }
                }
                if let Some(ctx) = &child_ctx {
                    let message = error.to_string();
                    ctx.record_with(|| {
                        DecisionEvent::new(DecisionKind::Error)
                            .orchestrator("Subagent")
                            .to(self.config.name.clone())
                            .error(message)
                    })
                    .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' failed: {error}",
                    self.config.name
                )));
            }
        };

        if let Some(metrics) = child.last_metrics() {
            let tool_calls_exceeded = self
                .config
                .max_tool_calls
                .is_some_and(|limit| metrics.tool_calls > limit);
            let tokens_exceeded = self
                .config
                .max_tokens
                .is_some_and(|limit| metrics.total_tokens.is_some_and(|tokens| tokens > limit));
            if tool_calls_exceeded || tokens_exceeded {
                if let (Some(parent), Some(child)) = (&self.durable_parent, &durable_child) {
                    let _ = parent
                        .finish_child(child, crate::durable::ChildStatus::Failed, None)
                        .await;
                }
                return Err(ToolError::ExecutionFailed(format!(
                    "subagent '{}' exceeded its budget (tool_calls={}, tokens={:?})",
                    self.config.name, metrics.tool_calls, metrics.total_tokens
                )));
            }
        }
        if let Some(ctx) = &child_ctx {
            let name = self.config.name.clone();
            ctx.record_with(|| {
                DecisionEvent::new(DecisionKind::Stage)
                    .orchestrator("Subagent")
                    .from(name)
                    .output_hash(content_hash(&output))
            })
            .await;
        }

        // Only the final answer crosses the boundary. `AgentExecutor::invoke`
        // already returns the finish output (not intermediate steps), but we
        // wrap it so the parent can branch on `status` without parsing prose.
        serde_json::to_string(&SubagentReport {
            status: "ok",
            summary: output,
        })
        .map_err(|e| ToolError::ExecutionFailed(format!("subagent report encode failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::executor::BudgetConfig;
    use crate::types::{AgentFinish, AgentOutput};
    use crate::AgentStep;
    use lc_core::runnables::RunnableConfig;
    use std::pin::Pin;

    /// A minimal agent that immediately finishes with the input echoed back.
    struct EchoAgent;

    #[async_trait]
    impl crate::BaseAgent for EchoAgent {
        async fn plan(
            &self,
            _intermediate_steps: &[AgentStep],
            inputs: &HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            let input = inputs.get("input").cloned().unwrap_or_default();
            Ok(AgentOutput::Finish(AgentFinish::new(
                format!("summary: {input}"),
                String::new(),
            )))
        }

        async fn plan_stream(
            &self,
            intermediate_steps: &[AgentStep],
            inputs: &HashMap<String, String>,
            on_token: &mut (dyn FnMut(String) -> Pin<Box<dyn std::future::Future<Output = ()> + Send>>
                      + Send),
            config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            let output = self.plan(intermediate_steps, inputs, config).await?;
            if let AgentOutput::Finish(finish) = &output {
                on_token(finish.output().unwrap_or("").to_string()).await;
            }
            Ok(output)
        }
    }

    fn echoing_factory() -> SubagentFactory {
        Arc::new(|_depth| Ok(Arc::new(AgentExecutor::new(Arc::new(EchoAgent), vec![]))))
    }

    #[tokio::test]
    async fn subagent_returns_only_summary_envelope() {
        let tool = SubagentTool::new(
            SubagentConfig::new("researcher", "delegate"),
            echoing_factory(),
        );
        let out = tool
            .run(json!({"task": "find X"}).to_string())
            .await
            .expect("subagent run");
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["status"], "ok");
        assert_eq!(parsed["summary"], "summary: find X");
        // The envelope is exactly {status, summary}: no intermediate steps leak.
        assert_eq!(parsed.as_object().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn subagent_depth_limit_rejects_recursion() {
        let tool = SubagentTool::new(
            SubagentConfig::new("researcher", "delegate").with_max_depth(2),
            echoing_factory(),
        )
        .with_depth(2);
        let err = tool
            .run(json!({"task": "too deep"}).to_string())
            .await
            .unwrap_err();
        assert!(
            matches!(err, ToolError::ExecutionFailed(ref m) if m.contains("depth limit")),
            "expected depth-limit error, got {err:?}"
        );
    }

    #[tokio::test]
    async fn subagent_rejects_invalid_input() {
        let tool = SubagentTool::new(SubagentConfig::default(), echoing_factory());
        let err = tool.run("not json".to_string()).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidInput(_)));
    }

    #[tokio::test]
    async fn rejects_a_child_without_an_isolated_workspace_when_required() {
        let tool = SubagentTool::new(
            SubagentConfig::default().require_isolated_workspace(),
            echoing_factory(),
        );
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("isolated managed workspace"),
            "{error}"
        );
    }

    fn workspace_factory(
        workspace: std::path::PathBuf,
        agent: Arc<dyn crate::BaseAgent>,
        token: lc_core::runnables::CancellationToken,
    ) -> SubagentFactory {
        Arc::new(move |_| {
            Ok(Arc::new(
                AgentExecutor::new(Arc::clone(&agent), vec![])
                    .with_workspace_directory(&workspace)
                    .unwrap()
                    .with_cancellation(token.clone()),
            ))
        })
    }

    #[tokio::test]
    async fn rejects_a_child_that_reuses_the_parent_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("work");
        std::fs::create_dir_all(&workspace).unwrap();
        let tool = SubagentTool::new(
            SubagentConfig::default().require_isolated_workspace(),
            workspace_factory(
                workspace.clone(),
                Arc::new(EchoAgent),
                lc_core::runnables::CancellationToken::new(),
            ),
        )
        .with_parent_workspace(&workspace);
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("is the parent workspace"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn rejects_two_in_flight_children_with_the_same_workspace() {
        struct StartedAgent(Arc<tokio::sync::Notify>);
        #[async_trait]
        impl crate::BaseAgent for StartedAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                self.0.notify_one();
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("parent");
        let child = dir.path().join("child");
        std::fs::create_dir_all(&parent).unwrap();
        std::fs::create_dir_all(&child).unwrap();
        let tool = Arc::new(
            SubagentTool::new(
                SubagentConfig::default().require_isolated_workspace(),
                workspace_factory(
                    child.clone(),
                    Arc::new(StartedAgent(Arc::clone(&started))),
                    lc_core::runnables::CancellationToken::new(),
                ),
            )
            .with_parent_workspace(&parent),
        );
        let first = tokio::spawn({
            let tool = Arc::clone(&tool);
            async move { tool.run(json!({"task": "a"}).to_string()).await }
        });
        started.notified().await;
        let error = tool
            .run(json!({"task": "b"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("overlaps another"), "{error}");
        assert!(first.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn rejects_a_child_workspace_nested_inside_the_parent() {
        let dir = tempfile::tempdir().unwrap();
        let parent = dir.path().join("project");
        let child = parent.join("sub");
        std::fs::create_dir_all(&child).unwrap();
        let tool = SubagentTool::new(
            SubagentConfig::default().require_isolated_workspace(),
            workspace_factory(
                child,
                Arc::new(EchoAgent),
                lc_core::runnables::CancellationToken::new(),
            ),
        )
        .with_parent_workspace(&parent);
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("overlaps the parent workspace"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn workspace_reservations_are_shared_across_tool_instances() {
        struct SlowAgent(Arc<tokio::sync::Notify>);
        #[async_trait]
        impl crate::BaseAgent for SlowAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                self.0.notify_one();
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let dir = tempfile::tempdir().unwrap();
        let child = dir.path().join("child");
        let parent_a = dir.path().join("parent-a");
        let parent_b = dir.path().join("parent-b");
        for path in [&child, &parent_a, &parent_b] {
            std::fs::create_dir_all(path).unwrap();
        }
        let make_tool = |parent: &std::path::Path, token| {
            Arc::new(
                SubagentTool::new(
                    SubagentConfig::default().require_isolated_workspace(),
                    workspace_factory(
                        child.clone(),
                        Arc::new(SlowAgent(Arc::clone(&started))),
                        token,
                    ),
                )
                .with_parent_workspace(parent),
            )
        };
        let first = make_tool(&parent_a, lc_core::runnables::CancellationToken::new());
        let second = make_tool(&parent_b, lc_core::runnables::CancellationToken::new());
        let run = tokio::spawn({
            let first = Arc::clone(&first);
            async move { first.run(json!({"task": "a"}).to_string()).await }
        });
        started.notified().await;
        let error = second
            .run(json!({"task": "b"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("overlaps another"), "{error}");
        assert!(run.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn active_child_workspaces_are_checked_for_containment() {
        struct SlowAgent(Arc<tokio::sync::Notify>);
        #[async_trait]
        impl crate::BaseAgent for SlowAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                self.0.notify_one();
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let dir = tempfile::tempdir().unwrap();
        let first_workspace = dir.path().join("work/a");
        let nested_workspace = first_workspace.join("nested");
        let parent_a = dir.path().join("parent-a");
        let parent_b = dir.path().join("parent-b");
        for path in [&first_workspace, &nested_workspace, &parent_a, &parent_b] {
            std::fs::create_dir_all(path).unwrap();
        }
        let make_tool = |parent: &std::path::Path, workspace: &std::path::Path| {
            Arc::new(
                SubagentTool::new(
                    SubagentConfig::default().require_isolated_workspace(),
                    workspace_factory(
                        workspace.to_path_buf(),
                        Arc::new(SlowAgent(Arc::clone(&started))),
                        lc_core::runnables::CancellationToken::new(),
                    ),
                )
                .with_parent_workspace(parent),
            )
        };
        let first = make_tool(&parent_a, &first_workspace);
        let second = make_tool(&parent_b, &nested_workspace);
        let run = tokio::spawn({
            let first = Arc::clone(&first);
            async move { first.run(json!({"task": "a"}).to_string()).await }
        });
        started.notified().await;
        let error = second
            .run(json!({"task": "b"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("overlaps another"), "{error}");
        assert!(run.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn cancellation_stops_a_running_child_without_a_deadline() {
        struct StartedAgent(Arc<tokio::sync::Notify>);
        #[async_trait]
        impl crate::BaseAgent for StartedAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                self.0.notify_one();
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("late", "")))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let parent_token = lc_core::runnables::CancellationToken::new();
        let child_token = lc_core::runnables::CancellationToken::new();
        let dir = tempfile::tempdir().unwrap();
        let child_token_for_factory = child_token.clone();
        let tool = Arc::new(
            SubagentTool::new(
                SubagentConfig::default().with_cancellation(parent_token.clone()),
                workspace_factory(
                    dir.path().to_path_buf(),
                    Arc::new(StartedAgent(Arc::clone(&started))),
                    child_token_for_factory,
                ),
            )
            .with_parent_workspace(dir.path().join("parent")),
        );
        let started_at = std::time::Instant::now();
        let run = tokio::spawn({
            let tool = Arc::clone(&tool);
            async move { tool.run(json!({"task": "x"}).to_string()).await }
        });
        started.notified().await;
        parent_token.cancel();
        let error = tokio::time::timeout(std::time::Duration::from_secs(1), run)
            .await
            .expect("cancellation must interrupt the running child")
            .unwrap()
            .unwrap_err();
        assert!(
            error.to_string().contains("cancelled during execution"),
            "{error}"
        );
        assert!(
            child_token.is_cancelled(),
            "the child token must be cancelled"
        );
        assert!(
            started_at.elapsed() < std::time::Duration::from_secs(2),
            "the call must not wait for the child to finish"
        );
    }

    #[tokio::test]
    async fn rejects_a_child_that_does_not_enforce_the_tool_call_budget() {
        let tool = SubagentTool::new(
            SubagentConfig::default().with_max_tool_calls(3),
            echoing_factory(),
        );
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("max_tool_calls"),
            "a child without a budget would silently exceed it: {error}"
        );
    }

    #[tokio::test]
    async fn rejects_a_child_budget_looser_than_the_subagent_limit() {
        let factory: SubagentFactory = Arc::new(|_| {
            Ok(Arc::new(
                AgentExecutor::new(Arc::new(EchoAgent), vec![]).with_budget(BudgetConfig {
                    max_tool_calls: Some(10),
                    ..BudgetConfig::default()
                }),
            ))
        });
        let tool = SubagentTool::new(SubagentConfig::default().with_max_tool_calls(3), factory);
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("max_tool_calls <= 3"), "{error}");
    }

    #[tokio::test]
    async fn accepts_a_child_that_enforces_the_budget_before_any_work() {
        let factory: SubagentFactory = Arc::new(|_| {
            Ok(Arc::new(
                AgentExecutor::new(Arc::new(EchoAgent), vec![]).with_budget(BudgetConfig {
                    max_tool_calls: Some(3),
                    max_tokens: Some(100),
                    ..BudgetConfig::default()
                }),
            ))
        });
        let tool = SubagentTool::new(
            SubagentConfig::default()
                .with_max_tool_calls(3)
                .with_max_tokens(100),
            factory,
        );
        let out = tool
            .run(json!({"task": "within budget"}).to_string())
            .await
            .expect("an equal child budget must be accepted");
        assert!(out.contains("within budget"), "{out}");
    }

    #[tokio::test]
    async fn rejects_a_child_that_does_not_enforce_the_token_budget() {
        let tool = SubagentTool::new(
            SubagentConfig::default().with_max_tokens(100),
            echoing_factory(),
        );
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("max_tokens"), "{error}");
    }

    #[tokio::test]
    async fn deadline_marks_side_effects_unknown() {
        struct SlowAgent;
        #[async_trait]
        impl crate::BaseAgent for SlowAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("late", "")))
            }
        }
        let token = lc_core::runnables::CancellationToken::new();
        let child_token = token.clone();
        let factory: SubagentFactory = Arc::new(move |_| {
            Ok(Arc::new(
                AgentExecutor::new(Arc::new(SlowAgent), vec![])
                    .with_cancellation(child_token.clone()),
            ))
        });
        let tool = SubagentTool::new(
            SubagentConfig::default().with_deadline(std::time::Duration::from_millis(10)),
            factory,
        );
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("deadline"), "{error}");
        assert!(error.to_string().contains("unknown"), "{error}");
        assert!(token.is_cancelled(), "the child token must be cancelled");
    }

    #[tokio::test]
    async fn deadline_records_the_child_as_unknown_in_the_parent_journal() {
        struct SlowAgent;
        #[async_trait]
        impl crate::BaseAgent for SlowAgent {
            async fn plan(
                &self,
                _: &[AgentStep],
                _: &HashMap<String, String>,
                _: Option<&RunnableConfig>,
            ) -> Result<AgentOutput, AgentError> {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                Ok(AgentOutput::Finish(AgentFinish::new("late", "")))
            }
        }
        let factory: SubagentFactory =
            Arc::new(|_| Ok(Arc::new(AgentExecutor::new(Arc::new(SlowAgent), vec![]))));
        let journal: Arc<dyn crate::durable::RunJournal> =
            Arc::new(crate::durable::MemoryRunJournal::new());
        let parent = crate::durable::RunHandle::new(Arc::clone(&journal), "parent");
        let tool = SubagentTool::new(
            SubagentConfig::default().with_deadline(std::time::Duration::from_millis(10)),
            factory,
        )
        .with_durable_parent(parent);
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("deadline"), "{error}");
        let events = journal.events("parent").await.unwrap();
        assert!(
            events.iter().any(|event| matches!(
                event.event,
                crate::durable::RunEventKind::ChildFinished {
                    status: crate::durable::ChildStatus::Unknown,
                    ..
                }
            )),
            "{events:?}"
        );
    }

    #[tokio::test]
    async fn cancelled_parent_prevents_delegation() {
        let token = lc_core::runnables::CancellationToken::new();
        token.cancel();
        let tool = SubagentTool::new(
            SubagentConfig::default().with_cancellation(token),
            echoing_factory(),
        );
        let error = tool
            .run(json!({"task": "x"}).to_string())
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("cancelled before delegation"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn factory_receives_child_depth() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_factory = seen.clone();
        let factory: SubagentFactory = Arc::new(move |depth| {
            seen_factory.lock().unwrap().push(depth);
            Ok(Arc::new(AgentExecutor::new(Arc::new(EchoAgent), vec![])))
        });
        let tool = SubagentTool::new(SubagentConfig::default(), factory);
        tool.run(json!({"task": "x"}).to_string()).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![1]);
    }
    struct AllowGovernor;

    #[async_trait]
    impl ToolGovernor for AllowGovernor {
        async fn authorize(
            &self,
            _request: &crate::governance::ToolGovernanceRequest,
        ) -> Result<crate::governance::ToolGovernanceDecision, String> {
            Ok(crate::governance::ToolGovernanceDecision::Allow)
        }
    }

    #[test]
    fn subagent_inherits_parent_governance_and_preserves_child_governor() {
        let factory: SubagentFactory =
            Arc::new(|_| Ok(Arc::new(AgentExecutor::new(Arc::new(EchoAgent), vec![]))));
        let parent_gov: Arc<dyn ToolGovernor> = Arc::new(AllowGovernor);
        let tool = SubagentTool::new(SubagentConfig::default(), Arc::clone(&factory))
            .with_tool_governor(Arc::clone(&parent_gov))
            .with_governance_principal(Principal::new("tenant-a", "alice"));
        let child = AgentExecutor::new(Arc::new(EchoAgent), vec![]);
        let inherited = tool.inherit_governance(Arc::new(child));
        assert!(inherited.tool_governor.is_some());
        assert_eq!(
            inherited
                .governance_principal
                .as_ref()
                .map(|p| p.subject.as_str()),
            Some("alice")
        );

        // An explicitly attached child governor (e.g. narrowed via
        // attach_child) is preserved, while a missing principal is inherited.
        let mut child_exec = AgentExecutor::new(Arc::new(EchoAgent), vec![]);
        child_exec.tool_governor = Some(parent_gov);
        let inherited = tool.inherit_governance(Arc::new(child_exec));
        assert!(inherited.tool_governor.is_some());
        assert_eq!(
            inherited
                .governance_principal
                .as_ref()
                .map(|p| p.subject.as_str()),
            Some("alice")
        );
    }
    struct DenyGovernor;

    #[async_trait]
    impl ToolGovernor for DenyGovernor {
        async fn authorize(
            &self,
            _request: &crate::governance::ToolGovernanceRequest,
        ) -> Result<crate::governance::ToolGovernanceDecision, String> {
            Ok(crate::governance::ToolGovernanceDecision::Deny {
                reason: "denied by test".to_string(),
            })
        }
    }

    #[tokio::test]
    async fn parent_and_child_governors_intersect() {
        let request = crate::governance::ToolGovernanceRequest {
            run_id: "run-1".to_string(),
            tool: "write".to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: serde_json::json!({}),
            resuming: false,
            principal: None,
            operation_id: None,
            iteration: 0,
            action_index: 0,
        };
        let factory: SubagentFactory =
            Arc::new(|_| Ok(Arc::new(AgentExecutor::new(Arc::new(EchoAgent), vec![]))));
        let allow: Arc<dyn ToolGovernor> = Arc::new(AllowGovernor);
        let deny: Arc<dyn ToolGovernor> = Arc::new(DenyGovernor);

        // An explicit delegation rule cannot displace the calling executor.
        let tool = SubagentTool::new(SubagentConfig::default(), factory.clone())
            .with_governance(Arc::clone(&allow), Some(Principal::new("b", "other")));
        let child = AgentExecutor::new(Arc::new(EchoAgent), vec![])
            .with_tool_governor(Arc::clone(&allow))
            .with_governance_principal(Principal::new("c", "child"));
        let parent = Principal::new("a", "alice");
        let inherited = crate::governance::scope_tool_governance(
            Some(Arc::clone(&deny)),
            Some(parent.clone()),
            async { tool.inherit_governance(Arc::new(child)) },
        )
        .await;
        assert_eq!(inherited.governance_principal, Some(parent));
        assert!(matches!(
            inherited
                .tool_governor
                .as_ref()
                .unwrap()
                .authorize(&request)
                .await
                .unwrap(),
            crate::governance::ToolGovernanceDecision::Deny { .. }
        ));

        // Parent deny + child allow => deny.
        let tool = SubagentTool::new(SubagentConfig::default(), factory.clone())
            .with_tool_governor(Arc::clone(&deny));
        let mut child = AgentExecutor::new(Arc::new(EchoAgent), vec![]);
        child.tool_governor = Some(Arc::clone(&allow));
        let inherited = tool.inherit_governance(Arc::new(child));
        let decision = inherited
            .tool_governor
            .as_ref()
            .unwrap()
            .authorize(&request)
            .await
            .unwrap();
        assert!(matches!(
            decision,
            crate::governance::ToolGovernanceDecision::Deny { .. }
        ));

        // Parent allow + child deny => deny (child policy still applies).
        let tool = SubagentTool::new(SubagentConfig::default(), factory.clone())
            .with_tool_governor(Arc::clone(&allow));
        let mut child = AgentExecutor::new(Arc::new(EchoAgent), vec![]);
        child.tool_governor = Some(Arc::clone(&deny));
        let inherited = tool.inherit_governance(Arc::new(child));
        let decision = inherited
            .tool_governor
            .as_ref()
            .unwrap()
            .authorize(&request)
            .await
            .unwrap();
        assert!(matches!(
            decision,
            crate::governance::ToolGovernanceDecision::Deny { .. }
        ));

        // Parent allow + child allow => allow.
        let tool = SubagentTool::new(SubagentConfig::default(), factory)
            .with_tool_governor(Arc::clone(&allow));
        let mut child = AgentExecutor::new(Arc::new(EchoAgent), vec![]);
        child.tool_governor = Some(Arc::clone(&allow));
        let inherited = tool.inherit_governance(Arc::new(child));
        let decision = inherited
            .tool_governor
            .as_ref()
            .unwrap()
            .authorize(&request)
            .await
            .unwrap();
        assert_eq!(decision, crate::governance::ToolGovernanceDecision::Allow);
    }
}
