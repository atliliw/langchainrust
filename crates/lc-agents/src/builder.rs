// src/agents/builder.rs
//! AgentBuilder — create an Agent in 3 lines
//!
//! Provides a fluent Builder API, modeled on rig's
//! `client.agent(model).preamble(...).build()`.
//!
//! **This is the default, all-purpose agent entry point.** If you are new to
//! the framework and are not sure which agent to use, start here: give it an
//! LLM and a tool, and it builds a capable [`FunctionCallingAgent`] that
//! reasons and calls tools in a loop.
//!
//! When to reach for more specialized agents instead:
//! - **planning / multi-step execution** → [`crate::plan_execute::PlanExecuteAgent`] (not built here);
//! - **supervised orchestration / role division** → [`crate::orchestrator::Orchestrator`];
//! - **hand an explicit sub-task to a teammate** → [`crate::handoffs::HandoffManager`];
//! - **tool-aware reflection / self-correction** → `react` / executor hooks.
//!
//! The 80% case is just this builder — the specialized agents exist for when a
//! single free-form tool loop is not enough.
//!
//! # Example
//!
//! ```ignore
//! let agent = AgentBuilder::new()
//!     .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
//!     .system("You are a helpful assistant.")
//!     .tool(Calculator::new())
//!     .build()?;
//! ```

use crate::{AgentError, AgentExecutor, BaseAgent, FunctionCallingAgent, ToolCallingMode};
use lc_core::language_models::BaseChatModel;
use lc_core::tools::BaseTool;
use lc_providers::ProviderError;
use std::sync::Arc;

mod catalog;
pub(crate) use catalog::ToolSnapshot;
pub use catalog::{ToolBinding, ToolCatalog, ToolScope};

/// Agent Builder — fluent API to create a FunctionCallingAgent
///
/// Uses the Builder pattern so users can create and run an Agent in just 3
/// lines.
///
/// # Basic usage
///
/// ```ignore
/// let agent = AgentBuilder::new()
///     .llm(OpenAIChat::new(OpenAIConfig::new("sk-...")))
///     .system("You are a helpful assistant.")
///     .tool(Calculator::new())
///     .build()?;
/// ```
///
/// # Using `Arc<dyn BaseChatModel>`
///
/// ```ignore
/// let llm = wrap_chat_model(OpenAIChat::new(config));
/// let agent = AgentBuilder::new()
///     .llm_from_arc(llm)
///     .system("You are a helpful assistant.")
///     .build()?;
/// ```
pub struct AgentBuilder {
    llm: Option<Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>>,
    system_prompt: Option<String>,
    tools: Vec<Arc<dyn BaseTool>>,
    strict_tools: bool,
    tool_mode: Option<ToolCallingMode>,
    catalog: Option<Arc<ToolSnapshot>>,
    max_iterations: usize,
}

impl AgentBuilder {
    /// Creates a new AgentBuilder
    pub fn new() -> Self {
        Self {
            llm: None,
            system_prompt: None,
            tools: Vec::new(),
            strict_tools: false,
            tool_mode: None,
            catalog: None,
            max_iterations: 10,
        }
    }

    /// Sets the LLM (any type implementing `BaseChatModel`)
    ///
    /// Automatically wraps it as `Arc<dyn BaseChatModel<Error = ProviderError>>`.
    pub fn llm<L>(mut self, llm: L) -> Self
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        self.llm = Some(lc_providers::wrap_chat_model(llm));
        self
    }

    /// Attach a model after verifying exact declared requirements.
    ///
    /// An optional budget requires a valid model price. Runtime limits and
    /// usage collection are configured separately on the executor.
    pub fn checked_llm<L>(
        self,
        llm: L,
        provider: &str,
        registry: &lc_core::model_registry::ModelRegistry,
        required: &[lc_core::model_registry::Capability],
        require_price: bool,
    ) -> Result<Self, lc_providers::request_readiness::ReadinessError>
    where
        L: BaseChatModel + Send + Sync + 'static,
        L::Error: Into<ProviderError>,
    {
        lc_providers::request_readiness::check_model_readiness(
            registry,
            provider,
            llm.model_name(),
            required,
            require_price,
        )?;
        Ok(self.llm(llm))
    }

    /// Sets the LLM (from an already-wrapped `Arc<dyn BaseChatModel>`)
    ///
    /// For LLM instances already created via `wrap_chat_model()` or `LLMClient`.
    pub fn llm_from_arc(
        mut self,
        llm: Arc<dyn BaseChatModel<Error = ProviderError> + Send + Sync>,
    ) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Sets the system prompt
    pub fn system(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Choose the tool protocol before building the model request.
    /// Use [ToolCallingMode::Json] with an unbound model to embed schemas
    /// in the prompt without registering native tools. By default the model
    /// may request the JSON protocol when native binding is unsupported.
    pub fn tool_mode(mut self, mode: ToolCallingMode) -> Self {
        self.tool_mode = Some(mode);
        self
    }

    /// Adds a single tool
    pub fn tool<T: BaseTool + 'static>(mut self, tool: T) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Adds multiple tools
    pub fn tools(mut self, tools: Vec<Arc<dyn BaseTool>>) -> Self {
        self.tools.extend(tools);
        self
    }

    /// Sets max iterations (clamped to [1, 100] to prevent 0 or runaway limits)
    pub fn max_iterations(mut self, n: usize) -> Self {
        const MIN_MAX_ITERATIONS: usize = 1;
        const MAX_MAX_ITERATIONS: usize = 100;
        self.max_iterations = n.clamp(MIN_MAX_ITERATIONS, MAX_MAX_ITERATIONS);
        if n > MAX_MAX_ITERATIONS {
            log::warn!("max_iterations {} clamped to {}", n, MAX_MAX_ITERATIONS);
        }
        self
    }

    /// Builds a FunctionCallingAgent
    ///
    /// # Errors
    ///
    /// Returns `AgentError::Other` if no LLM was set.
    pub fn build(self) -> Result<FunctionCallingAgent, AgentError> {
        if self.catalog.is_some() {
            return Err(AgentError::Other(
                "a scoped tool catalog requires build_executor".into(),
            ));
        }
        let mut names = std::collections::HashSet::new();
        for tool in &self.tools {
            if !names.insert(tool.name()) {
                if self.strict_tools {
                    return Err(AgentError::Other(format!(
                        "duplicate tool declaration: {}",
                        tool.name()
                    )));
                }
                log::warn!(
                    "duplicate tool {}, dispatch uses the first registration",
                    tool.name()
                );
            }
        }
        let llm = self.llm.ok_or_else(|| {
            AgentError::Other("AgentBuilder: LLM is required. Call .llm() first.".into())
        })?;

        Ok(FunctionCallingAgent::from_arc_with_mode(
            llm,
            self.tools,
            self.system_prompt,
            self.tool_mode,
        )
        .with_max_iterations(self.max_iterations))
    }

    /// Builds and wraps as `Arc<dyn BaseAgent>` for direct use with `AgentExecutor`
    ///
    /// # Errors
    ///
    /// Returns `AgentError::Other` if no LLM was set.
    pub fn build_as_agent(self) -> Result<Arc<dyn BaseAgent>, AgentError> {
        let agent = self.build()?;
        Ok(Arc::new(agent) as Arc<dyn BaseAgent>)
    }

    /// Builds an [`AgentExecutor`] with the same tools, system prompt and
    /// iteration cap configured on this builder.
    ///
    /// This is the blessed main path: one builder call returns something that
    /// can be invoked directly, without re-creating the tool list.
    ///
    /// Tool handles are cloned as `Arc`s, so the executor and the agent share
    /// the same tool instances (any internal tool state is not duplicated).
    ///
    /// # Errors
    ///
    /// Returns `AgentError::Other` if no LLM was set.
    pub fn build_executor(mut self) -> Result<AgentExecutor, AgentError> {
        let snapshot = self.catalog.take();
        // Clone the Arc list before `self` is consumed by `build_as_agent`.
        // `Vec<Arc<dyn BaseTool>>` clone is only refcount bumps.
        let tools = self.tools.clone();
        let max_iterations = self.max_iterations;
        let agent = self.build_as_agent()?;
        let mut executor = AgentExecutor::new(agent, tools).with_max_iterations(max_iterations);
        if let Some(snapshot) = snapshot {
            executor = executor.with_governance_principal(catalog::principal(&snapshot));
            executor.catalog = Some(snapshot);
        }
        Ok(executor)
    }

    /// Returns the max iterations
    pub fn get_max_iterations(&self) -> usize {
        self.max_iterations
    }
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_providers::{OpenAIChat, OpenAIConfig};
    use lc_tools::Calculator;

    #[test]
    fn test_builder_with_openai() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .system("You are a test assistant.")
            .tool(Calculator::new())
            .build()
            .unwrap();

        assert_eq!(agent.tools_count(), 1);
        assert_eq!(agent.system_prompt(), Some("You are a test assistant."));
    }

    #[test]
    fn test_builder_missing_llm() {
        let result = AgentBuilder::new().system("test").build();

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("LLM is required"));
    }

    #[test]
    fn test_builder_multiple_tools() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .tool(Calculator::new())
            .tool(Calculator::new())
            .build()
            .unwrap();

        assert_eq!(agent.tools_count(), 2);
    }

    #[test]
    fn test_builder_tools_vec() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let tools: Vec<Arc<dyn BaseTool>> =
            vec![Arc::new(Calculator::new()), Arc::new(Calculator::new())];
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .tools(tools)
            .build()
            .unwrap();

        assert_eq!(agent.tools_count(), 2);
    }

    #[test]
    fn test_builder_build_as_agent() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .system("test")
            .build_as_agent()
            .unwrap();

        let allowed = agent.get_allowed_tools();
        assert!(allowed.is_some());
    }

    #[test]
    fn api_dx_max_concurrency_clamps_instead_of_panicking() {
        let executor = AgentBuilder::new()
            .llm(OpenAIChat::new(OpenAIConfig::new("test_key")))
            .build_executor()
            .unwrap()
            .with_max_concurrency(usize::MAX);
        assert_eq!(
            executor.max_concurrency,
            tokio::sync::Semaphore::MAX_PERMITS
        );
        assert_eq!(executor.with_max_concurrency(0).max_concurrency, 1);
    }

    #[test]
    fn test_builder_max_iterations() {
        let builder = AgentBuilder::new().max_iterations(5);
        assert_eq!(builder.get_max_iterations(), 5);
    }

    #[test]
    fn test_builder_max_iterations_clamped_to_min() {
        let builder = AgentBuilder::new().max_iterations(0);
        assert_eq!(builder.get_max_iterations(), 1);
    }

    #[test]
    fn test_builder_max_iterations_clamped_to_max() {
        let builder = AgentBuilder::new().max_iterations(1_000_000_000);
        assert_eq!(builder.get_max_iterations(), 100);
    }

    #[test]
    fn test_builder_default() {
        let builder = AgentBuilder::default();
        assert_eq!(builder.get_max_iterations(), 10);
        assert!(builder.llm.is_none());
    }

    /// §8.2.2 regression: `AgentBuilder::max_iterations` must actually reach the
    /// executor (previously a silent no-op — the value was stored but never
    /// passed to `FunctionCallingAgent`/`AgentExecutor`).
    #[test]
    fn test_builder_max_iterations_reaches_executor() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .max_iterations(5)
            .build()
            .unwrap();
        // The configured cap must surface on the agent...
        assert_eq!(BaseAgent::max_iterations(&agent), Some(5));
        // ...and the executor must pick it up by default.
        let executor = AgentExecutor::new(Arc::new(agent), Vec::new());
        assert_eq!(executor.max_iterations(), 5);
    }

    /// §8.2.2 companion: an explicit executor override must still win over the
    /// agent-declared cap.
    #[test]
    fn test_executor_with_max_iterations_overrides_agent() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let agent = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .max_iterations(5)
            .build()
            .unwrap();
        let executor = AgentExecutor::new(Arc::new(agent), Vec::new()).with_max_iterations(20);
        assert_eq!(executor.max_iterations(), 20);
    }

    /// v0.31.0: the builder must hand back an executor whose cap is the one
    /// configured on the builder — no second `AgentExecutor::new` call by the user.
    #[test]
    fn test_build_executor_preserves_max_iterations() {
        let config = OpenAIConfig::new("test_key").with_base_url("http://localhost:8080/v1");
        let executor = AgentBuilder::new()
            .llm(OpenAIChat::new(config))
            .system("test")
            .tool(Calculator::new())
            .max_iterations(5)
            .build_executor()
            .expect("build_executor should succeed");

        assert_eq!(executor.max_iterations(), 5);
    }

    /// v0.31.0: same precondition as `build()` — no LLM is an error, not a panic.
    #[test]
    fn test_build_executor_without_llm_errors() {
        let err = AgentBuilder::new()
            .build_executor()
            .expect_err("missing LLM must fail");

        assert!(err.to_string().contains("LLM is required"));
    }
}
