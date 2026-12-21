//! Role-based model configuration (0.36.0).
//!
//! The framework does not construct provider clients here; the host selects a
//! role, builds the model it has credentials for, and applies the role's
//! limits. The same configuration can be recorded in experiment/regression
//! reports so comparisons state which model and limits were used.

use std::collections::BTreeMap;

/// Limits attached to a role.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelLimits {
    /// Maximum output tokens.
    pub max_tokens: Option<u32>,
    /// Maximum spend for the run, when the host enforces cost.
    pub max_cost_usd: Option<f64>,
    /// Wall-clock deadline.
    pub deadline_ms: Option<u64>,
}

impl ModelLimits {
    /// Sets the output-token limit.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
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
                    .with_limits(ModelLimits::default().with_max_tokens(512)),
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
        assert_eq!(map["executor.model"], "qwen3-8b");
        assert_eq!(map["executor.provider"], "vllm");
    }
}
