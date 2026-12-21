// src/core/tools/base.rs
//! Tool base traits.
//!
//! Python's BaseTool uses a simplified run(input: str) -> str interface.

use crate::runnables::{LcelError, Runnable, RunnableConfig};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

use super::operation::{RecoveryResult, ToolOperationContext, ToolReliability};

/// Base tool trait (object-safe version).
///
/// This is the base interface for tool registries and Agents.
/// Uses string input/output to simplify LLM calls.
///
/// All tools must implement this interface to be used by Agents.
#[async_trait]
pub trait BaseTool: Send + Sync {
    /// Returns the tool name.
    ///
    /// Name should be unique and clearly express the tool's purpose.
    fn name(&self) -> &str;

    /// Returns the tool description.
    ///
    /// Description should detail the tool's purpose, input format, and output format.
    fn description(&self) -> &str;

    /// Execute the tool (string version).
    ///
    /// This is the primary interface called by Agents.
    /// Input is typically a JSON string, output is the execution result.
    ///
    /// # Arguments
    /// * `input` - Tool input (typically JSON-formatted string).
    ///
    /// # Returns
    /// String representation of execution result.
    async fn run(&self, input: String) -> Result<String, ToolError>;

    /// Declares whether the tool supports reliable execution (0.34.0).
    ///
    /// Defaults to [`ToolReliability::Ordinary`], so existing tools keep the
    /// existing execution path with no operation record and no retry guarantee.
    /// A tool with external side effects may opt in to `Idempotent` or
    /// `Recoverable`; the executor then persists an operation record before
    /// calling [`run_with_operation`](Self::run_with_operation). The executor
    /// must be configured with an operation store; without one the call fails
    /// closed instead of running unprotected.
    fn reliability(&self) -> ToolReliability {
        ToolReliability::Ordinary
    }

    /// Declares whether a checkpoint branch can run this tool in isolation
    /// (0.36.0).
    ///
    /// Defaults to `false`: a tool with external side effects must opt in after
    /// the application has verified that its state can be captured/restored.
    /// Branch validation refuses undeclared tools before execution.
    fn supports_branch_isolation(&self) -> bool {
        false
    }

    /// Creates a tool instance bound to an isolated branch workspace.
    ///
    /// Returning `Ok` is the actual isolation contract: implementations must
    /// ensure file and local state access uses `workspace`, not the source
    /// tool's configured paths. The default refuses branch execution.
    fn branch_instance(&self, _workspace: &Path) -> Result<Arc<dyn BaseTool>, ToolError> {
        Err(ToolError::ExecutionFailed(format!(
            "tool '{}' does not provide a branch-bound instance",
            self.name()
        )))
    }

    /// Captures tool-owned state that is **not** stored in the workspace, so a
    /// checkpoint branch can reproduce it (0.36.0).
    ///
    /// The default returns `None`: the tool has no external state. Stateful
    /// test doubles (an in-memory database, a fake queue) can serialize their
    /// state here; the snapshot stores it next to the workspace copy.
    fn capture_state(&self, _workspace: &Path) -> Result<Option<serde_json::Value>, ToolError> {
        Ok(None)
    }

    /// Restores state previously returned by [`capture_state`](Self::capture_state).
    ///
    /// Called on the branch-bound instance after the workspace has been
    /// restored. The default refuses because silently ignoring external state
    /// would make the branch look reproducible when it is not.
    fn restore_state(
        &self,
        _workspace: &Path,
        _state: &serde_json::Value,
    ) -> Result<(), ToolError> {
        Err(ToolError::ExecutionFailed(format!(
            "tool '{}' does not restore external state",
            self.name()
        )))
    }

    /// Executes the tool with its stable operation context.
    ///
    /// The default delegates to [`run`](Self::run), so an `Idempotent` tool that
    /// does not need the id in its request can opt in with only
    /// [`reliability`](Self::reliability). A tool that sends the id to its
    /// external service must override this method.
    async fn run_with_operation(
        &self,
        _context: &ToolOperationContext,
        input: String,
    ) -> Result<String, ToolError> {
        self.run(input).await
    }

    /// Executes the tool with the stable id of this logical call (0.35.0).
    ///
    /// Unlike [`run_with_operation`](Self::run_with_operation), this is called
    /// for **every** tool, not only reliable ones. A tool that creates durable
    /// child runs (for example a sub-agent) can derive a stable child id from
    /// it, so replaying the same planned call does not dispatch a second child.
    /// The default ignores the id and delegates to [`run`](Self::run).
    async fn run_with_call_id(&self, _call_id: &str, input: String) -> Result<String, ToolError> {
        self.run(input).await
    }

    /// Reconciles an operation whose outcome is unknown.
    ///
    /// Only called for [`ToolReliability::Recoverable`] tools. The default is
    /// [`RecoveryResult::Unknown`], which keeps the operation paused rather than
    /// guessing. The tool must use the original `operation_id` and must not
    /// create a new external operation here.
    async fn recover_operation(
        &self,
        _context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        Ok(RecoveryResult::Unknown)
    }

    /// How long the external service remembers an operation id for
    /// de-duplication (0.35.0).
    ///
    /// An `Idempotent` tool whose provider expires its idempotency key after
    /// this window must declare it: once the window is exhausted, retrying
    /// with the same id is a new request at the provider and can duplicate the
    /// side effect. The executor then refuses the retry and keeps the operation
    /// unknown instead of guessing.
    ///
    /// The deadline (`first attempt + window - safety margin`) is computed and
    /// stored on the operation record when the first attempt starts, so
    /// changing the returned value later (config, code, corrected provider
    /// docs) does not change how long a key that was already sent remains
    /// deduplicated.
    ///
    /// `None` keeps the previous behavior: the tool's contract is treated as
    /// unqualified (the framework assumes the same id is always safe). Declare
    /// a window whenever the provider has one.
    fn idempotency_window(&self) -> Option<std::time::Duration> {
        None
    }

    /// Returns `true` only when `error` proves the tool did not reach its
    /// external side effect.
    ///
    /// Reliable execution defaults to the conservative answer (`false`):
    /// `InvalidInput`, `PermissionDenied`, `ControlAbort` and every other
    /// `ToolError` are returned *by the tool implementation*, which may have
    /// performed a partial side effect before failing. A tool that validates
    /// everything before touching external state may override this for the
    /// specific variants it can prove.
    fn error_means_not_executed(&self, _error: &ToolError) -> bool {
        false
    }

    /// Returns the input JSON Schema.
    ///
    /// Used to describe the tool's input format to the LLM.
    fn args_schema(&self) -> Option<Value> {
        None
    }

    /// Whether to return result directly to user.
    ///
    /// If true, tool output is returned directly to user, not passed to Agent.
    fn return_direct(&self) -> bool {
        false
    }

    /// Declared Rule-of-Two risk profile (A2, v0.22.1).
    ///
    /// Defaults to an all-false profile, so existing tools are never intercepted. Tools that
    /// combine an untrusted input source, sensitive access, and world-state change should
    /// override this so the agent can refuse the call before executing it (see
    /// [`ToolRiskProfile::count_armed`]).
    fn risk(&self) -> ToolRiskProfile {
        ToolRiskProfile::empty()
    }

    /// Handle execution error.
    ///
    /// Returns the structured `ToolError` so callers keep the typed source
    /// (variant, MCP `code`, etc.) instead of parsing a flattened string; format
    /// via `Display` when a human/LLM-facing message is wanted.
    ///
    /// 0.26.0 §3.6 (security boundary): the default passes the raw `ToolError`
    /// (which may embed internal paths, argv, or implementation detail) through
    /// verbatim. That is a reasonable default, but **any tool whose errors can
    /// carry sensitive information should override this** to return a sanitized
    /// error (e.g. [`ToolError::ExecutionFailed`] with a generic "failed" plus a
    /// redacted reason) so secrets do not reach the LLM.
    async fn handle_error(&self, error: ToolError) -> ToolError {
        error
    }
}

/// Generic tool trait (type-safe version).
///
/// For scenarios requiring type-safe input/output.
/// Tools implementing this trait can be automatically wrapped as BaseTool.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Input type (must support deserialization and JSON Schema).
    type Input: DeserializeOwned + JsonSchema + Send + Sync + 'static;

    /// Output type (must support serialization).
    type Output: Serialize + Send + Sync;

    /// Execute the tool.
    ///
    /// # Arguments
    /// * `input` - Tool input.
    ///
    /// # Returns
    /// Tool output.
    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError>;

    /// Returns the input JSON Schema.
    ///
    /// J9:序列化失败不再 `.ok()` 占位空 `None`——`Self::Input` 必须 derive
    /// `JsonSchema`(否则 `schema_for!` 本身是编译错误),schema 自描述必可序列化,
    /// 真失败是内部错误,直接 panic 报出。
    fn args_schema(&self) -> Option<Value> {
        use schemars::schema_for;
        Some(
            serde_json::to_value(schema_for!(Self::Input))
                .expect("[lc-core] BaseTool::args_schema: Input schema failed to serialize"),
        )
    }
}

/// Tool error type.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ToolError {
    /// Input validation error.
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Execution error.
    #[error("Execution failed: {0}")]
    ExecutionFailed(String),

    /// Timeout.
    #[error("Timeout: {0} seconds")]
    Timeout(u64),

    /// Tool not found.
    #[error("Tool not found: {0}")]
    ToolNotFound(String),

    /// MCP transport-layer error (adapted via `MCPToolAdapter`), preserving code/message/data (P1-6).
    ///
    /// Not silently downgraded to `ExecutionFailed`: the caller can distinguish connection drop /
    /// method-not-found / argument errors by `code`.
    #[error("MCP error [{code}]: {message}")]
    McpError {
        /// MCP error code
        code: i32,
        /// MCP error message
        message: String,
        /// Additional error data (optional)
        data: Option<Value>,
    },

    /// Framework-level control abort (0.20.0 S3.1).
    ///
    /// Distinct from [`ExecutionFailed`](ToolError::ExecutionFailed): this is the framework
    /// **refusing to perform** the tool call for control-flow reasons (e.g. the handoff
    /// cycle / depth guard in `lc-agents`), not the tool running and failing. Callers must
    /// propagate it **hard** — the agent cannot recover by re-planning, and softening it to
    /// an observation would defeat the guard it exists to enforce.
    #[error("Control abort: {0}")]
    ControlAbort(String),

    /// Authorization denied (0.22.4 A16): the framework refused to dispatch the
    /// tool call **before it ran** — the target server declares no unattended-execution
    /// policy (the MCP fail-closed default), its sandbox rejected the arguments, or its
    /// runtime approval gate denied this specific call.
    ///
    /// Distinct from [`ExecutionFailed`](ToolError::ExecutionFailed): the tool never
    /// executed, so (unlike [`ControlAbort`](ToolError::ControlAbort)) feeding the reason
    /// back as an observation lets the agent re-plan or ask for approval.
    #[error("Permission denied: {0}")]
    PermissionDenied(String),
}

use super::{ToolDefinition, ToolRiskProfile};

/// Converts BaseTool to ToolDefinition (for function calling).
///
/// # Arguments
/// * `tool` - Tool implementing BaseTool trait.
///
/// # Returns
/// ToolDefinition for bind_tools().
///
/// # Example
/// ```ignore
/// use langchainrust::{Calculator, BaseTool, to_tool_definition};
/// use std::sync::Arc;
///
/// let calculator = Calculator::new();
/// let tool_def = to_tool_definition(&calculator);
/// ```
pub fn to_tool_definition(tool: &dyn BaseTool) -> ToolDefinition {
    // 0.26.0 §3.3: `args_schema()` never returns `None` on a *serialization*
    // failure — it panics (J9). This fallback therefore only mirrors a tool
    // that intentionally exposes no parameter schema, which is described by an
    // empty object (matches LangChain tools without named args). Internal
    // failures and intentional absence are two distinct cases with two distinct
    // outcomes: panic vs empty object.
    ToolDefinition::new(tool.name(), tool.description()).with_parameters(
        tool.args_schema()
            .unwrap_or(serde_json::json!({"type": "object"})),
    )
}

// Runnable form: lets a tool enter an LCEL chain, so `tool.pipe(...)` works.
// Receives a String (usually JSON input), delegates to `run`; errors go into `LcelError::Tool` via `From<ToolError>`.
#[async_trait]
impl Runnable<String, String> for Arc<dyn BaseTool> {
    type Error = LcelError;

    async fn invoke(
        &self,
        input: String,
        _config: Option<RunnableConfig>,
    ) -> Result<String, LcelError> {
        BaseTool::run(&**self, input).await.map_err(LcelError::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Simple echo tool: returns `echo: {input}`.
    struct EchoTool;

    #[async_trait]
    impl BaseTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn description(&self) -> &str {
            "回显输入"
        }
        async fn run(&self, input: String) -> Result<String, ToolError> {
            Ok(format!("echo: {input}"))
        }
    }

    #[tokio::test]
    async fn arc_tool_is_runnable() {
        let tool: Arc<dyn BaseTool> = Arc::new(EchoTool);
        let result = tool.invoke("hi".to_string(), None).await.unwrap();
        assert_eq!(result, "echo: hi");
    }

    #[tokio::test]
    async fn arc_tool_pipes() {
        use crate::runnables::{RunnableExt, RunnableLambda};

        let tool: Arc<dyn BaseTool> = Arc::new(EchoTool);
        let chain = tool.pipe(RunnableLambda::new_sync(|s: String| s.to_uppercase()));
        let result = chain.invoke("hi".to_string(), None).await.unwrap();
        assert_eq!(result, "ECHO: HI");
    }

    #[tokio::test]
    async fn arc_tool_error_maps_to_lcel() {
        struct FailingTool;
        #[async_trait]
        impl BaseTool for FailingTool {
            fn name(&self) -> &str {
                "fail"
            }
            fn description(&self) -> &str {
                "总是失败"
            }
            async fn run(&self, _input: String) -> Result<String, ToolError> {
                Err(ToolError::ExecutionFailed("boom".to_string()))
            }
        }

        let tool: Arc<dyn BaseTool> = Arc::new(FailingTool);
        let err = tool.invoke("x".to_string(), None).await.unwrap_err();
        assert!(matches!(err, LcelError::Tool(ref msg) if msg.contains("boom")));
    }
}
