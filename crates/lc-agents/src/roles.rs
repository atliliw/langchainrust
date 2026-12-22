//! Role-based model configuration (0.36.0).
//!
//! The host owns credentials and provider clients through
//! [`RoleModelFactory`]. The framework resolves the role, calls the factory to
//! build that model, applies the role's limits to the executor budget, and can
//! build a main/sub-agent executor around it ([`RoleConfig::executor_for`]).
//! A missing role or a factory failure is an error, never a silent fallback.
//! The same configuration can be recorded in experiment/regression reports so
//! comparisons state which model and limits were used.

use std::collections::BTreeMap;
use std::sync::Arc;

use lc_core::language_models::BaseChatModel;

use crate::executor::{AgentExecutor, BaseAgent, BudgetConfig};

/// Limits attached to a role.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelLimits {
    /// Cumulative output-token budget for the run.
    ///
    /// Enforced from usage the model reports after each call. A model that
    /// reports no usage cannot trigger this gate.
    pub max_tokens: Option<u32>,
    /// Provider-side per-request output-token cap.
    ///
    /// The executor cannot set this on an arbitrary model; `RoleModelFactory`
    /// must apply it to the provider request (for example the model's
    /// `max_tokens` setting) when it builds the role model.
    pub request_max_tokens: Option<u32>,
    /// Maximum spend for the run, when the host enforces cost.
    pub max_cost_usd: Option<f64>,
    /// Wall-clock deadline. A single model request is also bounded by the
    /// remaining duration, not just the loop boundary.
    pub deadline_ms: Option<u64>,
}

impl ModelLimits {
    /// Merges these limits into an execution budget, keeping the stricter cap.
    ///
    /// A role can tighten the host's budget but never loosen it: token, cost
    /// and duration limits take the smaller of the two values.
    /// `max_tool_calls` and `max_iterations` are left untouched; they belong to
    /// the executor, not to the model role.
    pub fn apply_to_budget(&self, budget: &mut BudgetConfig) {
        if let Some(max_tokens) = self.max_tokens {
            budget.max_tokens = Some(budget.max_tokens.map_or(max_tokens as usize, |existing| {
                existing.min(max_tokens as usize)
            }));
        }
        if let Some(max_cost_usd) = self.max_cost_usd {
            budget.max_cost_usd = Some(
                budget
                    .max_cost_usd
                    .map_or(max_cost_usd, |existing| existing.min(max_cost_usd)),
            );
        }
        if let Some(deadline_ms) = self.deadline_ms {
            let role = std::time::Duration::from_millis(deadline_ms);
            budget.max_duration = Some(
                budget
                    .max_duration
                    .map_or(role, |existing| existing.min(role)),
            );
        }
    }

    /// Sets the cumulative output-token budget.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the provider-side per-request output-token cap.
    pub fn with_request_max_tokens(mut self, max_tokens: u32) -> Self {
        self.request_max_tokens = Some(max_tokens);
        self
    }

    /// Sets the cost limit.
    pub fn with_max_cost_usd(mut self, max_cost_usd: f64) -> Self {
        self.max_cost_usd = Some(max_cost_usd);
        self
    }

    /// Sets the deadline.
    pub fn with_deadline_ms(mut self, deadline_ms: u64) -> Self {
        self.deadline_ms = Some(deadline_ms);
        self
    }
}

/// One role's provider/model and limits.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleModel {
    /// Role name (for example `planner`, `executor`, `reviewer`).
    pub role: String,
    /// Provider selector understood by the host.
    pub provider: Option<String>,
    /// Model id.
    pub model: String,
    /// Limits.
    pub limits: ModelLimits,
}

impl RoleModel {
    /// Creates a role entry.
    pub fn new(role: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            provider: None,
            model: model.into(),
            limits: ModelLimits::default(),
        }
    }

    /// Sets the provider selector.
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// Sets the limits.
    pub fn with_limits(mut self, limits: ModelLimits) -> Self {
        self.limits = limits;
        self
    }
}

/// Error returned by [`RoleConfig`].
#[derive(Debug, thiserror::Error)]
pub enum RoleConfigError {
    /// Empty role or model id.
    #[error("role and model must not be empty")]
    Empty,
    /// Duplicate role.
    #[error("role '{0}' is already configured")]
    Duplicate(String),
    /// The requested role is not configured.
    #[error("role '{0}' is not configured")]
    MissingRole(String),
    /// The host model factory could not build the model.
    #[error("model factory for role '{role}' failed: {message}")]
    ModelFactory {
        /// Role being built.
        role: String,
        /// Host-supplied failure detail.
        message: String,
    },
}

/// Builds the provider model for a role.
///
/// The host owns credentials and provider selection. The framework calls this
/// once per role and applies the role's limits to the executor it builds, so a
/// configured role cannot silently fall back to the default model.
///
/// The returned trait object is fixed to `lc_providers::ProviderError`,
/// matching the provider clients this crate already depends on. A host using a
/// different provider should wrap it so the error type is mapped at the factory
/// boundary.
pub trait RoleModelFactory: Send + Sync {
    /// Creates the model described by `role`.
    fn create_model(
        &self,
        role: &RoleModel,
    ) -> Result<Arc<dyn BaseChatModel<Error = lc_providers::ProviderError>>, RoleConfigError>;
}

/// Role → model configuration.
#[derive(Debug, Clone, Default)]
pub struct RoleConfig {
    roles: BTreeMap<String, RoleModel>,
    default_role: Option<String>,
}

impl RoleConfig {
    /// Creates an empty configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a role; duplicate roles are rejected.
    pub fn insert(mut self, role: RoleModel) -> Result<Self, RoleConfigError> {
        if role.role.trim().is_empty() || role.model.trim().is_empty() {
            return Err(RoleConfigError::Empty);
        }
        if self.roles.contains_key(&role.role) {
            return Err(RoleConfigError::Duplicate(role.role));
        }
        self.roles.insert(role.role.clone(), role);
        Ok(self)
    }

    /// Sets the fallback role used when no role is specified.
    pub fn with_default_role(mut self, role: impl Into<String>) -> Result<Self, RoleConfigError> {
        let role = role.into();
        if !self.roles.contains_key(&role) {
            return Err(RoleConfigError::Empty);
        }
        self.default_role = Some(role);
        Ok(self)
    }

    /// Selects an explicit role, falling back to the default.
    pub fn select(&self, role: Option<&str>) -> Option<&RoleModel> {
        match role {
            Some(role) => self.roles.get(role),
            None => self
                .default_role
                .as_deref()
                .and_then(|role| self.roles.get(role)),
        }
    }

    /// All configured roles.
    pub fn roles(&self) -> impl Iterator<Item = &RoleModel> {
        self.roles.values()
    }

    /// Resolves a role and builds its model through the host factory.
    pub fn model_for(
        &self,
        role: Option<&str>,
        factory: &dyn RoleModelFactory,
    ) -> Result<Arc<dyn BaseChatModel<Error = lc_providers::ProviderError>>, RoleConfigError> {
        let selected = self
            .select(role)
            .ok_or_else(|| RoleConfigError::MissingRole(role.unwrap_or("<default>").to_string()))?;
        factory.create_model(selected).map_err(|error| match error {
            RoleConfigError::ModelFactory { .. } => error,
            other => RoleConfigError::ModelFactory {
                role: selected.role.clone(),
                message: other.to_string(),
            },
        })
    }

    /// Resolves a role and applies its limits to `base`.
    pub fn budget_for(
        &self,
        role: Option<&str>,
        mut base: BudgetConfig,
    ) -> Result<BudgetConfig, RoleConfigError> {
        let selected = self
            .select(role)
            .ok_or_else(|| RoleConfigError::MissingRole(role.unwrap_or("<default>").to_string()))?;
        selected.limits.apply_to_budget(&mut base);
        Ok(base)
    }

    /// Builds an executor for `role`: the host factory creates the model, the
    /// callback builds the agent around it, and the role's limits become the
    /// executor budget.
    pub fn executor_for<F>(
        &self,
        role: Option<&str>,
        factory: &dyn RoleModelFactory,
        tools: Vec<Arc<dyn lc_core::tools::BaseTool>>,
        build_agent: F,
    ) -> Result<AgentExecutor, RoleConfigError>
    where
        F: FnOnce(
            Arc<dyn BaseChatModel<Error = lc_providers::ProviderError>>,
        ) -> Arc<dyn BaseAgent>,
    {
        let model = self.model_for(role, factory)?;
        let budget = self.budget_for(role, BudgetConfig::default())?;
        Ok(AgentExecutor::new(build_agent(model), tools).with_budget(budget))
    }

    /// Flat configuration map suitable for experiment/regression reports.
    pub fn config_map(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for role in self.roles.values() {
            let prefix = &role.role;
            map.insert(format!("{prefix}.model"), role.model.clone());
            if let Some(provider) = &role.provider {
                map.insert(format!("{prefix}.provider"), provider.clone());
            }
            if let Some(max_tokens) = role.limits.max_tokens {
                map.insert(format!("{prefix}.max_tokens"), max_tokens.to_string());
            }
            if let Some(max_tokens) = role.limits.request_max_tokens {
                map.insert(
                    format!("{prefix}.request_max_tokens"),
                    max_tokens.to_string(),
                );
            }
            if let Some(max_cost) = role.limits.max_cost_usd {
                map.insert(format!("{prefix}.max_cost_usd"), max_cost.to_string());
            }
            if let Some(deadline) = role.limits.deadline_ms {
                map.insert(format!("{prefix}.deadline_ms"), deadline.to_string());
            }
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RoleConfig {
        RoleConfig::new()
            .insert(
                RoleModel::new("planner", "gpt-4.1")
                    .with_provider("openai")
                    .with_limits(
                        ModelLimits::default()
                            .with_max_tokens(512)
                            .with_request_max_tokens(256),
                    ),
            )
            .unwrap()
            .insert(RoleModel::new("executor", "qwen3-8b").with_provider("vllm"))
            .unwrap()
            .with_default_role("executor")
            .unwrap()
    }

    #[test]
    fn selects_explicit_and_default_roles() {
        let config = config();
        assert_eq!(config.select(Some("planner")).unwrap().model, "gpt-4.1");
        assert_eq!(config.select(None).unwrap().model, "qwen3-8b");
        assert_eq!(config.select(Some("missing")), None);
    }

    struct MockFactory;
    impl RoleModelFactory for MockFactory {
        fn create_model(
            &self,
            role: &RoleModel,
        ) -> Result<Arc<dyn BaseChatModel<Error = lc_providers::ProviderError>>, RoleConfigError>
        {
            Ok(Arc::new(lc_providers::OpenAICompatibleChat::new(
                lc_providers::OpenAICompatibleConfig::new(
                    "http://127.0.0.1:1/v1",
                    role.model.clone(),
                ),
            )))
        }
    }

    struct FinishAgent;
    #[async_trait::async_trait]
    impl crate::executor::BaseAgent for FinishAgent {
        async fn plan(
            &self,
            _: &[crate::types::AgentStep],
            _: &std::collections::HashMap<String, String>,
            _: Option<&lc_core::runnables::RunnableConfig>,
        ) -> Result<crate::types::AgentOutput, crate::executor::AgentError> {
            Ok(crate::types::AgentOutput::Finish(
                crate::types::AgentFinish::new("ok", ""),
            ))
        }
    }

    #[test]
    fn builds_each_role_model_and_applies_its_limits_to_the_executor_budget() {
        let config = config();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_in_builder = Arc::clone(&seen);
        let planner = config
            .executor_for(Some("planner"), &MockFactory, Vec::new(), move |model| {
                seen_in_builder
                    .lock()
                    .unwrap()
                    .push(model.model_name().to_string());
                Arc::new(FinishAgent)
            })
            .unwrap();
        let seen_in_builder = Arc::clone(&seen);
        let executor = config
            .executor_for(Some("executor"), &MockFactory, Vec::new(), move |model| {
                seen_in_builder
                    .lock()
                    .unwrap()
                    .push(model.model_name().to_string());
                Arc::new(FinishAgent)
            })
            .unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["gpt-4.1".to_string(), "qwen3-8b".to_string()],
            "each role must build its own model"
        );
        let budget = planner.budget().expect("role budget");
        assert_eq!(budget.max_tokens, Some(512));
        assert!(executor.budget().expect("role budget").max_tokens.is_none());
    }

    #[test]
    fn role_limits_tighten_an_existing_budget_but_never_loosen_it() {
        let limits = ModelLimits {
            max_tokens: Some(512),
            request_max_tokens: Some(256),
            max_cost_usd: Some(10.0),
            deadline_ms: Some(5_000),
        };
        let mut host_budget = BudgetConfig {
            max_tokens: Some(100),
            max_cost_usd: Some(1.0),
            max_duration: Some(std::time::Duration::from_secs(1)),
            ..BudgetConfig::default()
        };
        limits.apply_to_budget(&mut host_budget);
        assert_eq!(host_budget.max_tokens, Some(100));
        assert_eq!(host_budget.max_cost_usd, Some(1.0));
        assert_eq!(
            host_budget.max_duration,
            Some(std::time::Duration::from_secs(1)),
            "a role must not widen the host's deadline"
        );

        let mut empty = BudgetConfig::default();
        limits.apply_to_budget(&mut empty);
        assert_eq!(empty.max_tokens, Some(512));
        assert_eq!(empty.max_cost_usd, Some(10.0));
        assert_eq!(empty.max_duration, Some(std::time::Duration::from_secs(5)));
    }

    #[test]
    fn an_unknown_role_fails_instead_of_falling_back() {
        let config = config();
        assert!(matches!(
            config.model_for(Some("missing"), &MockFactory),
            Err(RoleConfigError::MissingRole(role)) if role == "missing"
        ));
    }

    #[test]
    fn rejects_empty_and_duplicate_roles() {
        let config = config();
        assert!(matches!(
            config.clone().insert(RoleModel::new("", "m")),
            Err(RoleConfigError::Empty)
        ));
        assert!(matches!(
            config.insert(RoleModel::new("planner", "m")),
            Err(RoleConfigError::Duplicate(_))
        ));
    }

    #[test]
    fn config_map_records_models_and_limits() {
        let map = config().config_map();
        assert_eq!(map["planner.model"], "gpt-4.1");
        assert_eq!(map["planner.provider"], "openai");
        assert_eq!(map["planner.max_tokens"], "512");
        assert_eq!(map["planner.request_max_tokens"], "256");
        assert_eq!(map["executor.model"], "qwen3-8b");
        assert_eq!(map["executor.provider"], "vllm");
    }
}
