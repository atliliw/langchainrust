//! Host governance adapter for `AgentExecutor` tool dispatch (0.37.0 F04).
//!
//! [`GovernedExecutorConfig`] is the explicit host opt-in: it implements
//! [`lc_agents::ToolGovernor`] by combining the runtime [`ExecutionPolicy`],
//! [`DynamicApprovals`] and [`CredentialBroker`] and wires itself into an
//! [`lc_agents::AgentExecutor`] with
//! [`AgentExecutor::with_tool_governor`]. The existing
//! [`lc_agents::ApprovalHandler`] keeps collecting human decisions; this layer
//! re-checks the final tool name/arguments, resource/policy versions, expiry
//! and credential availability immediately before execution on invoke, stream,
//! recovery, parallel batches and child executors created through
//! [`GovernedExecutorConfig::attach_child`].
//!
//! When governance is enabled but a resumed run is missing its policy or the
//! credential resolver required for a call, the governor returns
//! [`ToolGovernanceDecision::Pause`] so the executor stops with
//! `AgentError::Resume` instead of executing. Resolved secrets are validated
//! and dropped; they never enter prompts, tool arguments or persistent records.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::Value;

use lc_agents::{AgentExecutor, ToolGovernanceDecision, ToolGovernanceRequest, ToolGovernor};
use lc_core::identity::Principal;

use crate::governance::{
    ApprovalContext, ApprovalError, ApprovalStore, CredentialBroker, CredentialError,
    CredentialResolver, DynamicApprovals, ExecutionPolicy, ResolvedCredential,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn argument_string(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// How `ExecutionPolicy` should check a governed tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum GovernedToolClass {
    /// Tool-name check only.
    #[default]
    General,
    /// File access: the arguments field named by `path_field` (default
    /// `"path"`) must stay inside an allowed root.
    FileSystem {
        /// Argument field containing the target path.
        path_field: Option<String>,
    },
    /// Network egress tool.
    Network,
    /// Script execution tool; `sandboxed` must be true because a plain process
    /// is not an isolation boundary.
    Script {
        /// Whether the execution environment provides isolation.
        sandboxed: bool,
    },
    /// Tool that modifies the agent's own configuration.
    SelfModify,
}

/// Per-tool governance rule.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolGovernanceRule {
    /// Execution-policy classification.
    pub class: GovernedToolClass,
    /// Require a dynamic approval; the id comes from this rule or the
    /// `approval_id` argument.
    pub require_approval: bool,
    /// Fixed approval id (overrides the `approval_id` argument).
    pub approval_id: Option<String>,
    /// Resource id checked against the approval (falls back to the
    /// `resource_id` argument).
    pub resource_id: Option<String>,
    /// Expected resource version (falls back to `resource_version` argument).
    pub resource_version: Option<String>,
    /// Expected policy version (falls back to `policy_version` argument).
    pub policy_version: Option<String>,
    /// Credential reference id resolved through the broker (falls back to the
    /// `credential_reference` argument).
    pub credential_reference: Option<String>,
    /// Target service for the credential reference.
    pub credential_service: Option<String>,
    /// Required scope for the credential reference.
    pub credential_scope: Option<String>,
}

impl ToolGovernanceRule {
    /// Creates a rule with the given class.
    pub fn new(class: GovernedToolClass) -> Self {
        Self {
            class,
            ..Self::default()
        }
    }

    /// Requires an approval id for this tool.
    pub fn with_approval(mut self, approval_id: impl Into<String>) -> Self {
        self.require_approval = true;
        self.approval_id = Some(approval_id.into());
        self
    }

    /// Sets a fixed resource id.
    pub fn with_resource_id(mut self, resource_id: impl Into<String>) -> Self {
        self.resource_id = Some(resource_id.into());
        self
    }

    /// Sets the expected resource version.
    pub fn with_resource_version(mut self, resource_version: impl Into<String>) -> Self {
        self.resource_version = Some(resource_version.into());
        self
    }

    /// Sets the expected policy version.
    pub fn with_policy_version(mut self, policy_version: impl Into<String>) -> Self {
        self.policy_version = Some(policy_version.into());
        self
    }

    /// Requires a credential reference resolved for this service/scope.
    pub fn with_credential(
        mut self,
        reference_id: impl Into<String>,
        service: impl Into<String>,
        scope: impl Into<String>,
    ) -> Self {
        self.credential_reference = Some(reference_id.into());
        self.credential_service = Some(service.into());
        self.credential_scope = Some(scope.into());
        self
    }
}

/// Credential-broker adapter used by [`RuntimeToolGovernor`]; implemented for
/// any [`CredentialBroker`].
#[async_trait]
pub trait ToolCredentialProvider: Send + Sync {
    /// Resolves a short-lived credential for one governed tool operation.
    async fn resolve_tool_credential(
        &self,
        reference_id: &str,
        principal: Option<&Principal>,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, CredentialError>;
}

#[async_trait]
impl<R: CredentialResolver + 'static> ToolCredentialProvider for CredentialBroker<R> {
    async fn resolve_tool_credential(
        &self,
        reference_id: &str,
        principal: Option<&Principal>,
        target_service: &str,
        operation_id: &str,
        required_scope: &str,
        now_ms: u64,
    ) -> Result<ResolvedCredential, CredentialError> {
        match principal {
            Some(principal) => {
                self.resolve_for_operation_for_tenant(
                    reference_id,
                    &principal.tenant_id,
                    &principal.subject,
                    target_service,
                    operation_id,
                    required_scope,
                    now_ms,
                )
                .await
            }
            None => {
                self.resolve_for_operation(
                    reference_id,
                    target_service,
                    operation_id,
                    required_scope,
                    now_ms,
                )
                .await
            }
        }
    }
}

/// Explicit host opt-in that constructs and attaches the tool governor.
#[derive(Clone, Default)]
pub struct GovernedExecutorConfig {
    /// Execution policy; required whenever governance is enabled.
    pub policy: Option<ExecutionPolicy>,
    /// Dynamic approval store; required for tools with approval rules.
    pub approvals: Option<Arc<dyn ApprovalStore>>,
    /// Credential broker/source; required for tools with credential rules.
    pub credentials: Option<Arc<dyn ToolCredentialProvider>>,
    /// Per-tool rules.
    pub rules: HashMap<String, ToolGovernanceRule>,
    /// Authenticated principal stamped on governance requests.
    pub principal: Option<Principal>,
}

impl GovernedExecutorConfig {
    /// Creates an empty governance configuration (policy must be set).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the execution policy.
    pub fn with_policy(mut self, policy: ExecutionPolicy) -> Self {
        self.policy = Some(policy);
        self
    }

    /// Sets the dynamic approval store.
    pub fn with_approvals(mut self, store: Arc<dyn ApprovalStore>) -> Self {
        self.approvals = Some(store);
        self
    }

    /// Sets the credential provider/broker.
    pub fn with_credentials(mut self, credentials: Arc<dyn ToolCredentialProvider>) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// Adds a per-tool rule.
    pub fn with_rule(mut self, tool: impl Into<String>, rule: ToolGovernanceRule) -> Self {
        self.rules.insert(tool.into(), rule);
        self
    }

    /// Sets the authenticated principal.
    pub fn with_principal(mut self, principal: Principal) -> Self {
        self.principal = Some(principal);
        self
    }

    /// Builds the governor.
    pub fn governor(&self) -> Arc<dyn ToolGovernor> {
        Arc::new(RuntimeToolGovernor {
            policy: self.policy.clone(),
            approvals: self.approvals.clone(),
            credentials: self.credentials.clone(),
            rules: self.rules.clone(),
            principal: self.principal.clone(),
        })
    }

    /// Attaches the governor (and principal) to an executor.
    pub fn attach(&self, executor: AgentExecutor) -> AgentExecutor {
        let executor = executor.with_tool_governor(self.governor());
        match &self.principal {
            Some(principal) => executor.with_governance_principal(principal.clone()),
            None => executor,
        }
    }

    /// Computes the policy for a child executor: the parent policy intersected
    /// with the delegated child policy (a child can only narrow permissions).
    pub fn child_policy(&self, delegated: &ExecutionPolicy) -> ExecutionPolicy {
        match &self.policy {
            Some(parent) => parent.intersect(delegated),
            None => ExecutionPolicy::deny_all(),
        }
    }

    /// Attaches governance to a child executor using the intersected policy.
    pub fn attach_child(&self, child: AgentExecutor, delegated: &ExecutionPolicy) -> AgentExecutor {
        let mut child_config = self.clone();
        child_config.policy = Some(self.child_policy(delegated));
        child_config.attach(child)
    }
}

/// Adapter implementing `lc-agents`'s [`ToolGovernor`] over runtime
/// governance primitives.
pub struct RuntimeToolGovernor {
    policy: Option<ExecutionPolicy>,
    approvals: Option<Arc<dyn ApprovalStore>>,
    credentials: Option<Arc<dyn ToolCredentialProvider>>,
    rules: HashMap<String, ToolGovernanceRule>,
    principal: Option<Principal>,
}

impl RuntimeToolGovernor {
    fn rule(&self, tool: &str) -> Option<&ToolGovernanceRule> {
        self.rules.get(tool)
    }
}

fn deny(reason: impl Into<String>) -> ToolGovernanceDecision {
    ToolGovernanceDecision::Deny {
        reason: reason.into(),
    }
}

fn pause(reason: impl Into<String>) -> ToolGovernanceDecision {
    ToolGovernanceDecision::Pause {
        reason: reason.into(),
    }
}

#[async_trait]
impl ToolGovernor for RuntimeToolGovernor {
    async fn authorize(
        &self,
        request: &ToolGovernanceRequest,
    ) -> Result<ToolGovernanceDecision, String> {
        let Some(policy) = &self.policy else {
            return Ok(pause(if request.resuming {
                "execution policy is missing for a resumed run"
            } else {
                "execution policy is not configured"
            }));
        };
        let rule = self.rule(&request.tool);

        // 1. Execution policy: tool name and its risk class.
        if let Err(reason) = policy.authorize_tool(&request.tool) {
            return Ok(deny(reason));
        }
        let class = rule.map(|rule| rule.class.clone()).unwrap_or_default();
        let class_result = match &class {
            GovernedToolClass::General => Ok(()),
            GovernedToolClass::FileSystem { path_field } => {
                let field = path_field.as_deref().unwrap_or("path");
                match argument_string(&request.arguments, field) {
                    Some(path) => policy.authorize_path(Path::new(&path)),
                    None => Err(format!(
                        "tool '{}' requires a path argument '{}' for policy check",
                        request.tool, field
                    )),
                }
            }
            GovernedToolClass::Network => policy.authorize_network(),
            GovernedToolClass::Script { sandboxed } => policy.authorize_scripts(*sandboxed),
            GovernedToolClass::SelfModify => policy.authorize_self_modify(),
        };
        if let Err(reason) = class_result {
            return Ok(deny(reason));
        }

        // 2. Dynamic approval bound to action, parameter digest, resource and
        //    policy versions and expiry.
        let approval_id = rule
            .and_then(|rule| rule.approval_id.clone())
            .or_else(|| argument_string(&request.arguments, "approval_id"));
        let approval_required =
            rule.is_some_and(|rule| rule.require_approval) || approval_id.is_some();
        if approval_required {
            let Some(approval_id) = approval_id else {
                return Ok(deny(format!(
                    "tool '{}' requires an approval id",
                    request.tool
                )));
            };
            let Some(store) = &self.approvals else {
                return Ok(pause(format!(
                    "dynamic approval store is not configured for tool '{}'",
                    request.tool
                )));
            };
            let principal = request.principal.as_ref().or(self.principal.as_ref());
            let Some(principal) = principal else {
                return Ok(pause(format!(
                    "authenticated principal is required for approval of tool '{}'",
                    request.tool
                )));
            };
            let resource_id = rule
                .and_then(|rule| rule.resource_id.clone())
                .or_else(|| argument_string(&request.arguments, "resource_id"))
                .unwrap_or_default();
            let resource_version = rule
                .and_then(|rule| rule.resource_version.clone())
                .or_else(|| argument_string(&request.arguments, "resource_version"))
                .unwrap_or_default();
            let policy_version = rule
                .and_then(|rule| rule.policy_version.clone())
                .or_else(|| argument_string(&request.arguments, "policy_version"))
                .unwrap_or_default();
            let operation_id = request
                .operation_id
                .clone()
                .unwrap_or_else(|| format!("{}:{}", request.run_id, request.tool_call_id));
            let context = ApprovalContext {
                tenant: principal.tenant_id.clone(),
                subject: principal.subject.clone(),
                action: request.tool.clone(),
                params_hash: request.arguments_digest(),
                resource_id,
                resource_version,
                policy_version,
                now_ms: now_ms(),
            };
            match DynamicApprovals::new(Arc::clone(store))
                .authorize_operation(&approval_id, &operation_id, &context)
                .await
            {
                Ok(_) => {}
                Err(
                    ApprovalError::Invalid(reason)
                    | ApprovalError::Expired(reason)
                    | ApprovalError::NotApproved(reason)
                    | ApprovalError::NotFound(reason)
                    | ApprovalError::AlreadyConsumed {
                        approval_id: reason,
                        ..
                    },
                ) => {
                    return Ok(deny(format!("dynamic approval rejected: {reason}")));
                }
                Err(error) => {
                    return Ok(pause(format!("dynamic approval check failed: {error}")));
                }
            }
        }

        // 3. Credential availability (validated and dropped; never injected
        //    into prompts/arguments or persisted here).
        let credential_reference = rule
            .and_then(|rule| rule.credential_reference.clone())
            .or_else(|| argument_string(&request.arguments, "credential_reference"));
        if let Some(reference_id) = credential_reference {
            let Some(provider) = &self.credentials else {
                return Ok(pause(format!(
                    "credential resolver is not configured for tool '{}'",
                    request.tool
                )));
            };
            let service = rule
                .and_then(|rule| rule.credential_service.clone())
                .or_else(|| argument_string(&request.arguments, "credential_service"))
                .unwrap_or_else(|| request.tool.clone());
            let scope = rule
                .and_then(|rule| rule.credential_scope.clone())
                .or_else(|| argument_string(&request.arguments, "credential_scope"))
                .unwrap_or_else(|| "invoke".to_string());
            let operation_id = request
                .operation_id
                .clone()
                .unwrap_or_else(|| format!("{}:{}", request.run_id, request.tool_call_id));
            let principal = request.principal.as_ref().or(self.principal.as_ref());
            match provider
                .resolve_tool_credential(
                    &reference_id,
                    principal,
                    &service,
                    &operation_id,
                    &scope,
                    now_ms(),
                )
                .await
            {
                Ok(resolved) => {
                    if resolved.secret.is_empty() {
                        return Ok(pause(format!(
                            "credential resolver returned an empty secret for tool '{}'",
                            request.tool
                        )));
                    }
                    // Drop the short-lived secret immediately; trusted
                    // connectors resolve their own credential for the send.
                    drop(resolved);
                }
                Err(CredentialError::Expired(reason) | CredentialError::Rejected(reason)) => {
                    return Ok(deny(format!("tool credential rejected: {reason}")));
                }
                Err(CredentialError::Resolver(reason)) => {
                    return Ok(pause(format!(
                        "tool credential resolver failed for '{}': {reason}",
                        request.tool
                    )));
                }
            }
        }

        Ok(ToolGovernanceDecision::Allow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::{
        AgentAction, AgentError, AgentFinish, AgentOutput, AgentStep, BaseAgent, ToolInput,
    };
    use lc_core::runnables::RunnableConfig;
    use lc_core::tools::{BaseTool, ToolError};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::governance::{
        ApprovalSnapshot, ApprovalState, ApprovalVerdict, CredentialReference, MemoryApprovalStore,
    };

    struct OneToolAgent;

    #[async_trait]
    impl BaseAgent for OneToolAgent {
        async fn plan(
            &self,
            steps: &[AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            if steps.is_empty() {
                Ok(AgentOutput::Action(AgentAction {
                    tool: "write".to_string(),
                    tool_input: ToolInput::Object {
                        value: serde_json::json!({"path": "file.txt", "resource_id": "doc-1"}),
                    },
                    log: String::new(),
                    tool_call_id: Some("call-1".to_string()),
                    server_executed: false,
                }))
            } else {
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
    }

    struct CountingTool {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl BaseTool for CountingTool {
        fn name(&self) -> &str {
            "write"
        }
        fn description(&self) -> &str {
            "writes"
        }
        async fn run(&self, _input: String) -> Result<String, ToolError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok("written".to_string())
        }
    }

    fn executor(calls: Arc<AtomicUsize>, config: &GovernedExecutorConfig) -> AgentExecutor {
        let base = AgentExecutor::new(
            Arc::new(OneToolAgent),
            vec![Arc::new(CountingTool { calls })],
        )
        .with_durable_run_id("run-fixture");
        config.attach(base)
    }

    fn allowed_policy() -> ExecutionPolicy {
        let root = std::env::current_dir().unwrap();
        ExecutionPolicy::deny_all()
            .allow_tool("write")
            .allow_root(root)
    }

    fn expected_params_hash() -> String {
        lc_agents::arguments_digest(&serde_json::json!({
            "path": "file.txt",
            "resource_id": "doc-1"
        }))
    }

    async fn approved_store(approval_id: &str) -> Arc<MemoryApprovalStore> {
        let store = Arc::new(MemoryApprovalStore::new());
        let approvals = DynamicApprovals::new(Arc::clone(&store));
        let now = now_ms();
        approvals
            .request(ApprovalSnapshot {
                approval_id: approval_id.to_string(),
                tenant: "tenant-a".to_string(),
                subject: "alice".to_string(),
                run_id: Some("run-fixture".to_string()),
                action: "write".to_string(),
                params_hash: expected_params_hash(),
                resource_id: "doc-1".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "run-fixture:call-1".to_string(),
                expires_at_ms: now + 60_000,
                state: ApprovalState::Pending,
                verdict: None,
                decided_by: None,
                consumed_by_operation_id: None,
                created_at_ms: now,
                updated_at_ms: now,
                revision: 0,
            })
            .await
            .unwrap();
        approvals
            .decide(approval_id, ApprovalVerdict::Allow, "alice", now)
            .await
            .unwrap();
        store
    }

    #[tokio::test]
    async fn governed_invoke_denies_tool_outside_policy_and_does_not_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new().with_policy(ExecutionPolicy::deny_all());
        let governed = executor(Arc::clone(&calls), &config);
        let output = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        // The denied tool observation is fed back to the model, which then
        // finishes normally without executing the tool.
        assert!(!output.is_empty());
    }

    #[tokio::test]
    async fn governed_invoke_pauses_when_approval_store_or_policy_missing() {
        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-1"),
            )
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = executor(Arc::clone(&calls), &config);
        let error = governed.invoke("do it".to_string()).await.unwrap_err();
        assert!(error.is_resume(), "expected pause, got {error:?}");
        assert!(error.to_string().contains("approval store"));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn governed_invoke_consumes_matching_approval_and_rejects_stale_version() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = approved_store("ap-write").await;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(store.clone())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-write")
                .with_resource_id("doc-1")
                .with_resource_version("v1")
                .with_policy_version("p1"),
            )
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.load("ap-write").await.unwrap().unwrap().state,
            ApprovalState::Consumed
        );

        // A stale resource version is rejected and the tool never runs.
        let stale_calls = Arc::new(AtomicUsize::new(0));
        let stale_store = approved_store("ap-stale").await;
        let stale_config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(stale_store)
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::General)
                    .with_approval("ap-stale")
                    .with_resource_id("doc-1")
                    .with_resource_version("v2")
                    .with_policy_version("p1"),
            )
            .with_principal(Principal::new("tenant-a", "alice"));
        let stale_governed = executor(Arc::clone(&stale_calls), &stale_config);
        let _ = stale_governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(stale_calls.load(Ordering::SeqCst), 0);
    }

    struct FixedResolver;

    #[async_trait]
    impl CredentialResolver for FixedResolver {
        async fn resolve(
            &self,
            reference: &CredentialReference,
            target_service: &str,
            _operation_id: &str,
            required_scope: &str,
            _now_ms: u64,
        ) -> Result<ResolvedCredential, String> {
            Ok(ResolvedCredential {
                reference_id: reference.id.clone(),
                secret: format!("short-lived-{target_service}-{required_scope}"),
                expires_at_ms: None,
            })
        }
    }

    async fn credential_broker() -> Arc<CredentialBroker<FixedResolver>> {
        let broker = Arc::new(CredentialBroker::new(Arc::new(FixedResolver)));
        broker
            .register(CredentialReference {
                id: "cred-1".to_string(),
                tenant_id: Some("tenant-a".to_string()),
                owner: Some("alice".to_string()),
                service: "write".to_string(),
                scopes: vec!["invoke".to_string()],
                expires_at_ms: None,
                description: None,
            })
            .await;
        broker
    }

    #[tokio::test]
    async fn governed_invoke_pauses_without_credential_resolver_and_allows_with_one() {
        let calls = Arc::new(AtomicUsize::new(0));
        let rule = ToolGovernanceRule::new(GovernedToolClass::FileSystem {
            path_field: Some("path".to_string()),
        })
        .with_credential("cred-1", "write", "invoke");
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_rule("write", rule)
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = executor(Arc::clone(&calls), &config);
        let error = governed.invoke("do it".to_string()).await.unwrap_err();
        assert!(error.is_resume(), "expected pause, got {error:?}");
        assert!(error.to_string().contains("credential resolver"));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let calls = Arc::new(AtomicUsize::new(0));
        let broker = credential_broker().await;
        let config = config.with_credentials(broker);
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn resumed_governance_without_policy_pauses_and_child_policy_intersects() {
        let governor = GovernedExecutorConfig::new().governor();
        let request = ToolGovernanceRequest {
            run_id: "run-1".to_string(),
            tool: "write".to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: serde_json::json!({}),
            resuming: true,
            principal: None,
            operation_id: None,
        };
        let decision = governor.authorize(&request).await.unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Pause { .. }));

        let parent = allowed_policy();
        let delegated = ExecutionPolicy::deny_all().allow_tool("write");
        let config = GovernedExecutorConfig::new().with_policy(parent.clone());
        let child = config.child_policy(&delegated);
        assert!(child.authorize_tool("write").is_ok());
        // A child cannot widen the parent's tool set.
        let widened = config.child_policy(&parent.clone().allow_tool("shell"));
        assert!(widened.authorize_tool("shell").is_err());
    }

    #[tokio::test]
    async fn governed_stream_path_enforces_policy_before_tool_execution() {
        use futures_util::StreamExt;

        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new().with_policy(ExecutionPolicy::deny_all());
        let governed = executor(Arc::clone(&calls), &config);
        let mut stream = governed.stream("do it".to_string());
        while stream.next().await.is_some() {}
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
}
