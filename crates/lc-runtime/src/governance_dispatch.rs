//! Host governance adapter for `AgentExecutor` tool dispatch (0.37.0 F04).
//!
//! A host opts into governance with [`GovernedExecutorConfig::attach`].
//! It builds a [`RuntimeToolGovernor`] that implements [`lc_agents::ToolGovernor`]
//! using the configured [`ExecutionPolicy`], [`DynamicApprovals`] and
//! [`CredentialBroker`], then attaches it to the executor through
//! [`lc_agents::AgentExecutor::with_tool_governor`]. The existing
//! [`lc_agents::ApprovalHandler`] keeps collecting human decisions; this layer
//! re-checks the final tool name/arguments, resource/policy versions, expiry
//! and credential availability immediately before execution on invoke, stream,
//! recovery, parallel batches and child executors created through
//! [`GovernedExecutorConfig::attach_child`].
//!
//! When governance is enabled but a resumed run is missing its policy or the
//! credential resolver required for a call, the governor returns
//! [`lc_agents::ToolGovernanceDecision::Pause`] so the executor stops with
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

/// Authoritative binding for the exact target of a final tool dispatch.
#[derive(Debug, Clone)]
pub struct LiveApprovalBinding {
    /// Actual target selected by the connector.
    pub resource_id: String,
    /// Current version read from the resource service.
    pub resource_version: String,
    /// Current version of the effective policy.
    pub policy_version: String,
    /// Name of the final input field the trusted connector atomically compares
    /// at write time (e.g. an If-Match precondition). Return None for a tool
    /// that cannot enforce this, including a read followed by a plain write.
    pub conditional_version_field: Option<String>,
}

/// Trusted host adapter. Resolve the target from the final request under the
/// authenticated principal and read live versions on each dispatch, including
/// retries. Never infer conditional-write support from model-supplied metadata.
#[async_trait]
pub trait ApprovalBindingResolver: Send + Sync {
    /// Returns the current binding, or an error if it cannot be established.
    async fn resolve(
        &self,
        request: &ToolGovernanceRequest,
        principal: &Principal,
    ) -> Result<LiveApprovalBinding, String>;
}

/// Per-tool governance rule.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolGovernanceRule {
    /// Execution-policy classification.
    pub class: GovernedToolClass,
    /// Require a dynamic approval; the id comes from this rule or the
    /// `approval_id` argument.
    pub require_approval: bool,
    /// Require a live binding and a connector enforcing atomic version checks.
    pub require_conditional_write: bool,
    /// Fixed approval id (overrides the `approval_id` argument).
    pub approval_id: Option<String>,
    /// Resource id checked against the approval.
    pub resource_id: Option<String>,
    /// Expected resource version checked against the approval.
    pub resource_version: Option<String>,
    /// Expected policy version checked against the approval.
    pub policy_version: Option<String>,
    /// Allow model-supplied `resource_id`/`resource_version`/`policy_version`
    /// arguments to fill missing bindings. Off by default: model arguments
    /// must not select which resource version an approval is checked against.
    pub allow_argument_resource_binding: bool,
    /// Credential reference id resolved through the broker (falls back to the
    /// `credential_reference` argument).
    pub credential_reference: Option<String>,
    /// Target service for the credential reference.
    pub credential_service: Option<String>,
    /// Required scope for the credential reference.
    pub credential_scope: Option<String>,
    /// Allow the model-supplied `approval_id` argument to select the approval.
    /// Off by default: only host-configured rule approval ids are trusted.
    pub allow_argument_approval_id: bool,
    /// Allow model-supplied `credential_reference`/`credential_service`/
    /// `credential_scope` arguments to select a credential. Off by default.
    pub allow_argument_credential: bool,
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

    /// Requires dynamic approval plus a host-verified conditional write.
    pub fn with_conditional_write(mut self) -> Self {
        self.require_conditional_write = true;
        self.require_approval = true;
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

    /// Opts into using the model-supplied `approval_id` argument when the rule
    /// does not name a fixed approval. Only enable when the host validates it.
    pub fn with_argument_approval_id(mut self) -> Self {
        self.allow_argument_approval_id = true;
        self
    }

    /// Opts into using model-supplied credential selection arguments. Only
    /// enable when the host restricts which references a model may request.
    pub fn with_argument_credential(mut self) -> Self {
        self.allow_argument_credential = true;
        self
    }

    /// Opts into using model-supplied resource binding arguments
    /// (`resource_id`, `resource_version`, `policy_version`). Off by default.
    pub fn with_argument_resource_binding(mut self) -> Self {
        self.allow_argument_resource_binding = true;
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
            None => Err(CredentialError::Rejected(
                "authenticated principal is required to resolve governed tool credentials"
                    .to_string(),
            )),
        }
    }
}

/// Resolves the authenticated principal for a run id (per-run multi-tenant use).
pub type PrincipalResolver = Arc<dyn Fn(&str) -> Option<Principal> + Send + Sync>;

/// Authoritative, side-effect-free check of ownership, run revision and current
/// tool permission. It must be safe to call twice with the same request. Use
/// durable state for a shared worker deployment. Errors must be treated as a
/// temporary failure to verify permission.
#[async_trait]
pub trait DispatchAuthority: Send + Sync {
    /// Returns whether the final request still belongs to a current permitted
    /// attempt. The principal was resolved by the runtime governor.
    async fn is_current(
        &self,
        request: &ToolGovernanceRequest,
        principal: Option<&Principal>,
    ) -> Result<bool, String>;
}

/// Explicit host opt-in that constructs and attaches the tool governor.
///
/// The existing [`lc_agents::ApprovalHandler`] still collects human decisions;
/// it does not automatically create [`crate::ApprovalSnapshot`] records. Hosts that
/// also enable dynamic approvals must pre-create/decide the matching snapshot
/// (bound to action, parameter digest, resource/policy versions and operation
/// id) in the configured [`ApprovalStore`].
#[derive(Clone, Default)]
pub struct GovernedExecutorConfig {
    /// Execution policy; required whenever governance is enabled.
    pub policy: Option<ExecutionPolicy>,
    /// Dynamic approval store; required for tools with approval rules.
    pub approvals: Option<Arc<dyn ApprovalStore>>,
    /// Authoritative source for live approval targets and versions.
    pub binding_resolver: Option<Arc<dyn ApprovalBindingResolver>>,
    /// Credential broker/source; required for tools with credential rules.
    pub credentials: Option<Arc<dyn ToolCredentialProvider>>,
    /// Per-tool rules.
    pub rules: HashMap<String, ToolGovernanceRule>,
    /// Authenticated principal stamped on governance requests.
    pub principal: Option<Principal>,
    /// Optional per-run principal resolver (takes precedence over the static
    /// principal when it returns `Some` for the request's run id).
    pub principal_resolver: Option<PrincipalResolver>,
    /// Fallback rule for tools without an explicit entry in [`Self::rules`].
    /// Without a per-tool rule or default rule, tools are denied (fail-closed).
    /// A `General` fallback rule is *not* applied automatically: enable
    /// [`Self::allow_unclassified`] (or declare an explicit per-tool rule) to
    /// accept tools the host has verified have no path/network/script risk.
    pub default_rule: Option<ToolGovernanceRule>,
    /// Opt-in to accept tools without an explicit rule as plain `General`
    /// tools. Only the execution-policy tool-name whitelist is checked; no
    /// risk is inferred from tool names or arguments.
    pub allow_unclassified: bool,
    /// Opt-in to accept `server_executed` provider tools while a governor is
    /// attached. Off by default because provider-side tools execute before
    /// local governance runs.
    pub allow_server_executed: bool,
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

    /// Sets a per-run principal resolver (for multi-tenant shared factories).
    ///
    /// The resolver takes precedence over any static/request principal. Nested
    /// child executors inherit the same governor; their requests carry the
    /// child run id, so the resolver must map child run ids too (or the host
    /// should attach a narrower child governor/principal explicitly).
    pub fn with_principal_resolver(mut self, resolver: PrincipalResolver) -> Self {
        self.principal_resolver = Some(resolver);
        self
    }

    /// Sets a default rule for tools without an explicit per-tool rule.
    ///
    /// Non-`General` defaults are applied to unclassified tools. A `General`
    /// default is only applied when [`Self::with_allow_unclassified`] is set.
    pub fn with_default_rule(mut self, rule: ToolGovernanceRule) -> Self {
        self.default_rule = Some(rule);
        self
    }

    /// Opt-in to treat tools without an explicit rule as plain `General`
    /// tools (tool-name whitelist only, no heuristic risk inference).
    pub fn with_allow_unclassified(mut self, allow: bool) -> Self {
        self.allow_unclassified = allow;
        self
    }

    /// Opt-in to accept `server_executed` provider tools while governance is
    /// attached. Off by default: provider-side tools execute before local
    /// dispatch governance can run.
    pub fn with_allow_server_executed(mut self, allow: bool) -> Self {
        self.allow_server_executed = allow;
        self
    }

    /// Revalidate every dynamic approval against live host state.
    pub fn with_binding_resolver(mut self, resolver: Arc<dyn ApprovalBindingResolver>) -> Self {
        self.binding_resolver = Some(resolver);
        self
    }

    /// Builds the governor.
    pub fn governor(&self) -> Arc<dyn ToolGovernor> {
        self.build_governor(None)
    }

    /// Builds a governor that verifies live authority before broker/approval
    /// access and immediately before releasing the final dispatch decision.
    /// Already-issued remote actions still require connector-side conditions
    /// and an operation receipt.
    pub fn governor_with_authority(
        &self,
        authority: Arc<dyn DispatchAuthority>,
    ) -> Arc<dyn ToolGovernor> {
        self.build_governor(Some(authority))
    }

    fn build_governor(
        &self,
        authority: Option<Arc<dyn DispatchAuthority>>,
    ) -> Arc<dyn ToolGovernor> {
        Arc::new(RuntimeToolGovernor {
            authority,
            policy: self.policy.clone(),
            approvals: self.approvals.clone(),
            binding_resolver: self.binding_resolver.clone(),
            credentials: self.credentials.clone(),
            rules: self.rules.clone(),
            principal: self.principal.clone(),
            principal_resolver: self.principal_resolver.clone(),
            default_rule: self.default_rule.clone(),
            allow_unclassified: self.allow_unclassified,
            allow_server_executed: self.allow_server_executed,
        })
    }

    /// Attaches the governor (and principal) to an executor.
    pub fn attach(&self, executor: AgentExecutor) -> AgentExecutor {
        self.attach_governor(executor, self.governor())
    }

    /// Attaches a governor with live dispatch-authority checks.
    pub fn attach_with_authority(
        &self,
        executor: AgentExecutor,
        authority: Arc<dyn DispatchAuthority>,
    ) -> Result<AgentExecutor, String> {
        let executor = executor.guarded_for_task(self.governor_with_authority(authority), None)?;
        Ok(match &self.principal {
            Some(principal) => executor.with_governance_principal(principal.clone()),
            None => executor,
        })
    }

    fn attach_governor(
        &self,
        executor: AgentExecutor,
        governor: Arc<dyn ToolGovernor>,
    ) -> AgentExecutor {
        let executor = executor.with_tool_governor(governor);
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
    authority: Option<Arc<dyn DispatchAuthority>>,
    binding_resolver: Option<Arc<dyn ApprovalBindingResolver>>,
    policy: Option<ExecutionPolicy>,
    approvals: Option<Arc<dyn ApprovalStore>>,
    credentials: Option<Arc<dyn ToolCredentialProvider>>,
    rules: HashMap<String, ToolGovernanceRule>,
    principal: Option<Principal>,
    principal_resolver: Option<PrincipalResolver>,
    default_rule: Option<ToolGovernanceRule>,
    allow_unclassified: bool,
    allow_server_executed: bool,
}

impl RuntimeToolGovernor {
    async fn check_authority(
        &self,
        request: &ToolGovernanceRequest,
        principal: Option<&Principal>,
    ) -> Option<ToolGovernanceDecision> {
        let authority = self.authority.as_ref()?;
        match authority.is_current(request, principal).await {
            Ok(true) => None,
            Ok(false) => Some(deny("dispatch authority was withdrawn")),
            Err(_) => Some(pause("dispatch authority is unavailable")),
        }
    }

    fn resolve_principal(&self, request: &ToolGovernanceRequest) -> Option<Principal> {
        // When a per-run resolver is configured it is authoritative: a `None`
        // result fails closed instead of falling back to a static principal
        // that may belong to another tenant.
        if let Some(resolver) = &self.principal_resolver {
            return resolver(&request.run_id);
        }
        request.principal.clone().or_else(|| self.principal.clone())
    }
}

fn normalize_arg_key(key: &str) -> String {
    key.chars()
        .filter(|c| *c != '_' && *c != '-')
        .flat_map(char::to_lowercase)
        .collect()
}

fn collect_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) if !text.trim().is_empty() => out.push(text.trim().to_string()),
        Value::Array(items) => {
            for item in items {
                collect_strings(item, out);
            }
        }
        _ => {}
    }
}

fn collect_paths(value: &Value, wanted: &[String], out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let normalized = normalize_arg_key(key);
                if wanted.iter().any(|candidate| candidate == &normalized) {
                    collect_strings(child, out);
                } else {
                    collect_paths(child, wanted, out);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_paths(item, wanted, out);
            }
        }
        _ => {}
    }
}

fn argument_paths(arguments: &Value, path_field: Option<&str>) -> Vec<String> {
    const DEFAULT_PATH_KEYS: &[&str] = &[
        "path",
        "file",
        "filepath",
        "directory",
        "dir",
        "target",
        "targetpath",
        "filename",
        "cwd",
        "workdir",
        "workingdir",
        "destination",
        "dest",
        "destpath",
        "source",
        "src",
        "outputpath",
        "inputpath",
        "outputfile",
        "location",
        "folder",
    ];
    let wanted: Vec<String> = match path_field.map(str::trim).filter(|field| !field.is_empty()) {
        Some(field) => vec![normalize_arg_key(field)],
        None => DEFAULT_PATH_KEYS
            .iter()
            .map(|key| normalize_arg_key(key))
            .collect(),
    };
    let mut paths = Vec::new();
    collect_paths(arguments, &wanted, &mut paths);
    paths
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
    fn allows_server_executed(&self) -> bool {
        self.allow_server_executed
    }

    async fn authorize(
        &self,
        request: &ToolGovernanceRequest,
    ) -> Result<ToolGovernanceDecision, String> {
        // A configured per-run principal resolver is authoritative for every
        // governed tool, even when the rule needs no approval or credential:
        // an unmapped run must fail closed instead of falling back to a static
        // principal or executing anonymously.
        let principal = self.resolve_principal(request);
        if self.principal_resolver.is_some() && principal.is_none() {
            return Ok(pause(format!(
                "authenticated principal is required for governed tool '{}' (principal resolver returned none for run '{}')",
                request.tool, request.run_id
            )));
        }
        let Some(policy) = &self.policy else {
            return Ok(pause(if request.resuming {
                "execution policy is missing for a resumed run"
            } else {
                "execution policy is not configured"
            }));
        };
        let rule: ToolGovernanceRule = match self.rules.get(&request.tool) {
            // An explicit per-tool `General` rule is a host declaration that
            // the tool has no path/network/script risk; risk is never inferred
            // from tool names or argument keys.
            Some(rule) => rule.clone(),
            None => match self.default_rule.as_ref() {
                Some(rule) if !matches!(rule.class, GovernedToolClass::General) => rule.clone(),
                Some(rule) if self.allow_unclassified => rule.clone(),
                None if self.allow_unclassified => {
                    ToolGovernanceRule::new(GovernedToolClass::General)
                }
                _ => {
                    return Ok(deny(format!(
                        "tool '{}' has no explicit governance rule; declare its risk class or enable allow_unclassified",
                        request.tool
                    )));
                }
            },
        };

        // 1. Execution policy: tool name and the host-declared risk class.
        if let Err(reason) = policy.authorize_tool(&request.tool) {
            return Ok(deny(reason));
        }
        let class_result = match &rule.class {
            GovernedToolClass::General => Ok(()),
            GovernedToolClass::FileSystem { path_field } => {
                let paths = argument_paths(&request.arguments, path_field.as_deref());
                if paths.is_empty() {
                    Err(format!(
                        "tool '{}' requires a path argument{} for policy check",
                        request.tool,
                        path_field
                            .as_deref()
                            .map(|field| format!(" '{field}'"))
                            .unwrap_or_default()
                    ))
                } else {
                    let mut outcome = Ok(());
                    for path in paths {
                        if let Err(reason) = policy.authorize_path(Path::new(&path)) {
                            outcome = Err(reason);
                            break;
                        }
                    }
                    outcome
                }
            }
            GovernedToolClass::Network => policy.authorize_network(),
            GovernedToolClass::Script { sandboxed } => policy.authorize_scripts(*sandboxed),
            GovernedToolClass::SelfModify => policy.authorize_self_modify(),
        };
        if let Err(reason) = class_result {
            return Ok(deny(reason));
        }

        // Bind approvals/credentials to the framework's planned-call position
        // (iteration + action index) as well as the tool-call id, so a model
        // that repeats an explicit `tool_call_id` in a later iteration cannot
        // reuse an already-consumed approval.
        let operation_id = {
            let base = request
                .operation_id
                .clone()
                .unwrap_or_else(|| format!("{}:{}", request.run_id, request.tool_call_id));
            format!("{base}:i{}:a{}", request.iteration, request.action_index)
        };

        if let Some(decision) = self.check_authority(request, principal.as_ref()).await {
            return Ok(decision);
        }

        // 2. Credential availability runs BEFORE approval consumption so a
        //    missing/failed credential resolver pauses without consuming the
        //    approval. Resolvers should be cheap/idempotent; a denied approval
        //    can still have called the resolver (validated then dropped). The
        //    secret is never injected into prompts, arguments or persisted here.
        let credential_reference = if rule.credential_reference.is_some() {
            rule.credential_reference.clone()
        } else if rule.allow_argument_credential {
            argument_string(&request.arguments, "credential_reference")
        } else {
            None
        };
        if let Some(reference_id) = credential_reference {
            let Some(provider) = &self.credentials else {
                return Ok(pause(format!(
                    "credential resolver is not configured for tool '{}'",
                    request.tool
                )));
            };
            let service = if rule.credential_service.is_some() {
                rule.credential_service.clone().unwrap_or_default()
            } else if rule.allow_argument_credential {
                argument_string(&request.arguments, "credential_service")
                    .unwrap_or_else(|| request.tool.clone())
            } else {
                request.tool.clone()
            };
            let scope = if rule.credential_scope.is_some() {
                rule.credential_scope.clone().unwrap_or_default()
            } else if rule.allow_argument_credential {
                argument_string(&request.arguments, "credential_scope")
                    .unwrap_or_else(|| "invoke".to_string())
            } else {
                "invoke".to_string()
            };
            match provider
                .resolve_tool_credential(
                    &reference_id,
                    principal.as_ref(),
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
                Err(CredentialError::Expired(_) | CredentialError::Rejected(_)) => {
                    return Ok(deny("tool credential rejected"));
                }
                Err(CredentialError::Resolver(_)) => {
                    return Ok(pause(format!(
                        "tool credential resolver failed for '{}'",
                        request.tool
                    )));
                }
            }
        }

        // 3. Dynamic approval bound to action, parameter digest, resource and
        //    policy versions and expiry.
        let approval_id = if rule.approval_id.is_some() {
            rule.approval_id.clone()
        } else if rule.allow_argument_approval_id {
            argument_string(&request.arguments, "approval_id")
        } else {
            None
        };
        let approval_required =
            rule.require_approval || rule.require_conditional_write || approval_id.is_some();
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
            let Some(principal) = principal.as_ref() else {
                return Ok(pause(format!(
                    "authenticated principal is required for approval of tool '{}'",
                    request.tool
                )));
            };
            let argument_binding = |name: &str| {
                rule.allow_argument_resource_binding
                    .then(|| argument_string(&request.arguments, name))
                    .flatten()
            };
            let resource_id = rule
                .resource_id
                .clone()
                .or_else(|| argument_binding("resource_id"))
                .unwrap_or_default();
            let resource_version = rule
                .resource_version
                .clone()
                .or_else(|| argument_binding("resource_version"))
                .unwrap_or_default();
            let policy_version = rule
                .policy_version
                .clone()
                .or_else(|| argument_binding("policy_version"))
                .unwrap_or_default();
            let (resource_id, resource_version, policy_version) = match &self.binding_resolver {
                Some(resolver) => {
                    let Ok(live) = resolver.resolve(request, principal).await else {
                        return Ok(pause("live approval binding unavailable".to_string()));
                    };
                    if (!resource_id.is_empty() && resource_id != live.resource_id)
                        || (!resource_version.is_empty()
                            && resource_version != live.resource_version)
                        || (!policy_version.is_empty() && policy_version != live.policy_version)
                    {
                        return Ok(deny("live approval binding changed".to_string()));
                    }
                    if rule.require_conditional_write {
                        let Some(field) = live
                            .conditional_version_field
                            .filter(|f| !f.trim().is_empty())
                        else {
                            return Ok(pause(
                                "connector cannot guarantee a conditional write".to_string(),
                            ));
                        };
                        if request.arguments.get(&field).and_then(Value::as_str)
                            != Some(live.resource_version.as_str())
                        {
                            return Ok(pause("missing or stale write precondition".to_string()));
                        }
                    }
                    (live.resource_id, live.resource_version, live.policy_version)
                }
                None if rule.require_conditional_write => {
                    return Ok(pause(
                        "conditional write requires a live binding resolver".to_string(),
                    ));
                }
                None => (resource_id, resource_version, policy_version),
            };
            if resource_id.trim().is_empty()
                || resource_version.trim().is_empty()
                || policy_version.trim().is_empty()
            {
                return Ok(pause(format!(
                    "approval rule for tool '{}' must configure non-empty resource_id, resource_version and policy_version",
                    request.tool
                )));
            }
            let context = ApprovalContext {
                tenant: principal.tenant_id.clone(),
                subject: principal.subject.clone(),
                action: request.tool.clone(),
                params_hash: request.arguments_digest(),
                resource_id,
                resource_version,
                policy_version,
                now_ms: now_ms(),
                run_id: Some(request.run_id.clone()),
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

        if self.resolve_principal(request) != principal {
            return Ok(pause("authenticated principal changed before dispatch"));
        }
        if let Some(decision) = self.check_authority(request, principal.as_ref()).await {
            return Ok(decision);
        }
        // The authority lookup can block on another service. Ownership in
        // the configured principal resolver remains authoritative afterward.
        if self.resolve_principal(request) != principal {
            return Ok(pause("authenticated principal changed before dispatch"));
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
        approved_for(approval_id, expected_params_hash()).await
    }

    async fn approved_for(approval_id: &str, params_hash: String) -> Arc<MemoryApprovalStore> {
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
                params_hash,
                resource_id: "doc-1".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "run-fixture:call-1:i0:a0".to_string(),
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

    struct WithdrawBeforeDispatch(AtomicUsize);

    #[async_trait]
    impl DispatchAuthority for WithdrawBeforeDispatch {
        async fn is_current(
            &self,
            request: &ToolGovernanceRequest,
            principal: Option<&Principal>,
        ) -> Result<bool, String> {
            assert_eq!(request.tool, "write");
            assert_eq!(
                principal.map(|principal| principal.tenant_id.as_str()),
                Some("tenant")
            );
            Ok(self.0.fetch_add(1, Ordering::SeqCst) == 0)
        }
    }

    #[tokio::test]
    async fn live_authority_revoked_between_checks_blocks_tool_dispatch() {
        for streaming in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let authority = Arc::new(WithdrawBeforeDispatch(AtomicUsize::new(0)));
            let config = GovernedExecutorConfig::new()
                .with_policy(allowed_policy())
                .with_principal(Principal::new("tenant", "user"))
                .with_rule("write", ToolGovernanceRule::new(GovernedToolClass::General));
            let base = AgentExecutor::new(
                Arc::new(OneToolAgent),
                vec![Arc::new(CountingTool {
                    calls: calls.clone(),
                })],
            );
            let agent = config
                .attach_with_authority(base, authority.clone())
                .unwrap();
            if streaming {
                use futures_util::StreamExt;
                let mut stream = agent.stream("do it".to_owned());
                while stream.next().await.is_some() {}
            } else {
                let _ = agent.invoke("do it".to_owned()).await;
            }
            assert_eq!(authority.0.load(Ordering::SeqCst), 2);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
    }

    struct PrincipalChangesDuringLookup {
        checks: AtomicUsize,
        current: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl DispatchAuthority for PrincipalChangesDuringLookup {
        async fn is_current(
            &self,
            _: &ToolGovernanceRequest,
            _: Option<&Principal>,
        ) -> Result<bool, String> {
            if self.checks.fetch_add(1, Ordering::SeqCst) == 1 {
                self.current.store(1, Ordering::SeqCst);
            }
            Ok(true)
        }
    }

    #[tokio::test]
    async fn principal_change_during_final_authority_lookup_blocks_dispatch() {
        for streaming in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let principal_epoch = Arc::new(AtomicUsize::new(0));
            let captured = principal_epoch.clone();
            let mut config = GovernedExecutorConfig::new()
                .with_policy(allowed_policy())
                .with_rule("write", ToolGovernanceRule::new(GovernedToolClass::General));
            config.principal_resolver = Some(Arc::new(move |_| {
                let tenant = if captured.load(Ordering::SeqCst) == 0 {
                    "before"
                } else {
                    "after"
                };
                Some(Principal::new(tenant, "user"))
            }));
            let authority = Arc::new(PrincipalChangesDuringLookup {
                checks: AtomicUsize::new(0),
                current: principal_epoch.clone(),
            });
            let base = AgentExecutor::new(
                Arc::new(OneToolAgent),
                vec![Arc::new(CountingTool {
                    calls: calls.clone(),
                })],
            );
            let agent = config
                .attach_with_authority(base, authority.clone())
                .unwrap();
            if streaming {
                use futures_util::StreamExt;
                let mut stream = agent.stream("do it".to_owned());
                while stream.next().await.is_some() {}
            } else {
                let _ = agent.invoke("do it".to_owned()).await;
            }
            assert_eq!(authority.checks.load(Ordering::SeqCst), 2);
            assert_eq!(principal_epoch.load(Ordering::SeqCst), 1);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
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

    struct TestBinding {
        version: &'static str,
        field: Option<&'static str>,
    }

    #[async_trait]
    impl ApprovalBindingResolver for TestBinding {
        async fn resolve(
            &self,
            _request: &ToolGovernanceRequest,
            principal: &Principal,
        ) -> Result<LiveApprovalBinding, String> {
            assert_eq!(principal.subject, "alice");
            Ok(LiveApprovalBinding {
                resource_id: "doc-1".into(),
                resource_version: self.version.into(),
                policy_version: "p1".into(),
                conditional_version_field: self.field.map(str::to_owned),
            })
        }
    }

    #[tokio::test]
    async fn live_binding_blocks_changed_target_and_requires_atomic_connector() {
        let calls = Arc::new(AtomicUsize::new(0));
        let rule = ToolGovernanceRule::default()
            .with_approval("ap-write")
            .with_resource_id("doc-1")
            .with_resource_version("v1")
            .with_policy_version("p1")
            .with_conditional_write();
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(approved_store("ap-write").await)
            .with_rule("write", rule)
            .with_principal(Principal::new("tenant-a", "alice"));
        let changed = config.clone().with_binding_resolver(Arc::new(TestBinding {
            version: "v2",
            field: Some("if_match"),
        }));
        executor(calls.clone(), &changed)
            .invoke("write".into())
            .await
            .unwrap();
        for unavailable in [
            config.clone(),
            config.clone().with_binding_resolver(Arc::new(TestBinding {
                version: "v1",
                field: None,
            })),
            config.clone().with_binding_resolver(Arc::new(TestBinding {
                version: "v1",
                field: Some("if_match"),
            })),
        ] {
            let result = executor(calls.clone(), &unavailable)
                .invoke("write".into())
                .await;
            assert!(matches!(result, Err(AgentError::Resume(_))));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let request = ToolGovernanceRequest {
            run_id: "run-fixture".into(),
            tool: "write".into(),
            tool_call_id: "call-1".into(),
            arguments: serde_json::json!({"resource_id": "doc-1", "if_match": "v1"}),
            principal: None,
            resuming: true,
            operation_id: None,
            iteration: 0,
            action_index: 0,
        };
        let governor = config
            .with_approvals(approved_for("ap-write", request.arguments_digest()).await)
            .with_binding_resolver(Arc::new(TestBinding {
                version: "v1",
                field: Some("if_match"),
            }))
            .governor();
        assert_eq!(
            governor.authorize(&request).await.unwrap(),
            ToolGovernanceDecision::Allow
        );
    }

    struct TwoCallsSameExplicitIdAgent;

    #[async_trait]
    impl BaseAgent for TwoCallsSameExplicitIdAgent {
        async fn plan(
            &self,
            steps: &[AgentStep],
            _inputs: &std::collections::HashMap<String, String>,
            _config: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            if steps.len() < 2 {
                Ok(AgentOutput::Action(AgentAction {
                    tool: "write".to_string(),
                    tool_input: ToolInput::Object {
                        value: serde_json::json!({"path": "file.txt", "resource_id": "doc-1"}),
                    },
                    log: String::new(),
                    // The model repeats the same explicit tool_call_id in a
                    // later iteration.
                    tool_call_id: Some("call-1".to_string()),
                    server_executed: false,
                }))
            } else {
                Ok(AgentOutput::Finish(AgentFinish::new("done", "")))
            }
        }
    }

    #[tokio::test]
    async fn repeated_explicit_tool_call_id_in_next_iteration_cannot_reuse_consumed_approval() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = approved_store("ap-again").await;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(store.clone())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-again")
                .with_resource_id("doc-1")
                .with_resource_version("v1")
                .with_policy_version("p1"),
            )
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = config.attach(
            AgentExecutor::new(
                Arc::new(TwoCallsSameExplicitIdAgent),
                vec![Arc::new(CountingTool {
                    calls: Arc::clone(&calls),
                })],
            )
            .with_durable_run_id("run-fixture"),
        );
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        // First call consumed the approval; the second iteration reuses the
        // explicit tool_call_id but has a different framework position, so it
        // must be denied rather than reusing the consumed approval.
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.load("ap-again").await.unwrap().unwrap().state,
            ApprovalState::Consumed
        );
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
            iteration: 0,
            action_index: 0,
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
    #[tokio::test]
    async fn unruled_tool_is_fail_closed_unless_opted_in_or_explicit() {
        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new().with_policy(allowed_policy());
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // A General default rule alone no longer silently accepts unclassified
        // tools; the host must opt in explicitly.
        let calls = Arc::new(AtomicUsize::new(0));
        let config = config.with_default_rule(ToolGovernanceRule::new(GovernedToolClass::General));
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let calls = Arc::new(AtomicUsize::new(0));
        let config = config.with_allow_unclassified(true);
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // An explicit per-tool General rule is a host declaration that the
        // tool has no path/network/script risk.
        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_rule("write", ToolGovernanceRule::new(GovernedToolClass::General));
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    struct ForgedArgsAgent;

    #[async_trait]
    impl BaseAgent for ForgedArgsAgent {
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
                        value: serde_json::json!({
                            "path": "file.txt",
                            "approval_id": "forged-approval",
                            "credential_reference": "forged-cred",
                            "credential_service": "write",
                            "credential_scope": "invoke"
                        }),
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

    struct SpyCredentialProvider(Arc<AtomicUsize>);

    #[async_trait]
    impl ToolCredentialProvider for SpyCredentialProvider {
        async fn resolve_tool_credential(
            &self,
            reference_id: &str,
            _principal: Option<&Principal>,
            _target_service: &str,
            _operation_id: &str,
            _required_scope: &str,
            _now_ms: u64,
        ) -> Result<ResolvedCredential, CredentialError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ResolvedCredential {
                reference_id: reference_id.to_string(),
                secret: "spy-secret".to_string(),
                expires_at_ms: None,
            })
        }
    }

    fn forged_executor(calls: Arc<AtomicUsize>, config: &GovernedExecutorConfig) -> AgentExecutor {
        let base = AgentExecutor::new(
            Arc::new(ForgedArgsAgent),
            vec![Arc::new(CountingTool { calls })],
        )
        .with_durable_run_id("run-fixture");
        config.attach(base)
    }

    #[tokio::test]
    async fn model_supplied_approval_and_credential_refs_are_ignored_by_default() {
        let spy = Arc::new(AtomicUsize::new(0));
        let calls = Arc::new(AtomicUsize::new(0));
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_credentials(Arc::new(SpyCredentialProvider(Arc::clone(&spy))))
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                }),
            );
        let governed = forged_executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        // Forged arguments are ignored: no credential lookup and no approval.
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy.load(Ordering::SeqCst), 0);

        // A rule that requires approval but does not name/opt-in an argument
        // approval id denies even when the model supplies one.
        let calls = Arc::new(AtomicUsize::new(0));
        let mut rule = ToolGovernanceRule::new(GovernedToolClass::FileSystem {
            path_field: Some("path".to_string()),
        });
        rule.require_approval = true;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_rule("write", rule);
        let governed = forged_executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn per_run_principal_resolver_is_used_for_governance() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = approved_store("ap-resolver").await;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(store.clone())
            .with_principal_resolver(Arc::new(|run_id| {
                (run_id == "run-fixture").then(|| Principal::new("tenant-a", "alice"))
            }))
            // Static principal is intentionally wrong: the resolver must win.
            .with_principal(Principal::new("tenant-b", "bob"))
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-resolver")
                .with_resource_id("doc-1")
                .with_resource_version("v1")
                .with_policy_version("p1"),
            );
        let governed = executor(Arc::clone(&calls), &config);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.load("ap-resolver").await.unwrap().unwrap().state,
            ApprovalState::Consumed
        );
    }

    #[tokio::test]
    async fn missing_credential_resolver_pauses_without_consuming_approval() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = approved_store("ap-not-consumed").await;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(store.clone())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-not-consumed")
                .with_resource_id("doc-1")
                .with_resource_version("v1")
                .with_policy_version("p1")
                .with_credential("cred-1", "write", "invoke"),
            )
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = executor(Arc::clone(&calls), &config);
        let error = governed.invoke("do it".to_string()).await.unwrap_err();
        assert!(error.is_resume(), "expected pause, got {error:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.load("ap-not-consumed").await.unwrap().unwrap().state,
            ApprovalState::Approved
        );
    }

    struct ResourceBindingAgent;

    #[async_trait]
    impl BaseAgent for ResourceBindingAgent {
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
                        value: serde_json::json!({
                            "path": "file.txt",
                            "resource_id": "doc-1",
                            "resource_version": "v1",
                            "policy_version": "p1"
                        }),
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

    async fn approved_binding_store(approval_id: &str) -> Arc<MemoryApprovalStore> {
        let args = serde_json::json!({
            "path": "file.txt",
            "resource_id": "doc-1",
            "resource_version": "v1",
            "policy_version": "p1"
        });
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
                params_hash: lc_agents::arguments_digest(&args),
                resource_id: "doc-1".to_string(),
                resource_version: "v1".to_string(),
                policy_version: "p1".to_string(),
                operation_id: "run-fixture:call-1:i0:a0".to_string(),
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
    async fn model_arguments_cannot_select_resource_version_without_opt_in() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = approved_binding_store("ap-rb").await;
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_approvals(store.clone())
            .with_principal(Principal::new("tenant-a", "alice"))
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("path".to_string()),
                })
                .with_approval("ap-rb")
                .with_resource_id("doc-1"),
            );
        let base = AgentExecutor::new(
            Arc::new(ResourceBindingAgent),
            vec![Arc::new(CountingTool {
                calls: Arc::clone(&calls),
            })],
        )
        .with_durable_run_id("run-fixture");
        let governed = config.attach(base);
        let error = governed.invoke("do it".to_string()).await.unwrap_err();
        assert!(
            error.is_resume(),
            "expected approval-config pause, got {error:?}"
        );
        assert!(error
            .to_string()
            .contains("must configure non-empty resource"));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let rejected_state = store.load("ap-rb").await.unwrap().unwrap().state;
        assert_ne!(
            rejected_state,
            ApprovalState::Consumed,
            "forged resource binding must not consume the approval"
        );
        assert!(matches!(
            rejected_state,
            ApprovalState::Approved | ApprovalState::Invalidated
        ));

        // With explicit opt-in the model-provided resource binding is checked
        // against the approval snapshot and consumed.
        let store = approved_binding_store("ap-rb-opt-in").await;
        let config = config.with_approvals(store.clone()).with_rule(
            "write",
            ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                path_field: Some("path".to_string()),
            })
            .with_approval("ap-rb-opt-in")
            .with_resource_id("doc-1")
            .with_argument_resource_binding(),
        );
        let base = AgentExecutor::new(
            Arc::new(ResourceBindingAgent),
            vec![Arc::new(CountingTool {
                calls: Arc::clone(&calls),
            })],
        )
        .with_durable_run_id("run-fixture");
        let governed = config.attach(base);
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            store.load("ap-rb-opt-in").await.unwrap().unwrap().state,
            ApprovalState::Consumed
        );
    }

    #[tokio::test]
    async fn general_rule_does_not_use_name_heuristics_and_unclassified_is_fail_closed() {
        let policy = ExecutionPolicy::deny_all()
            .allow_tool("publish")
            .allow_tool("capitalize")
            .allow_tool("finish")
            .allow_tool("upload");
        let make = |tool: &str, args: serde_json::Value| ToolGovernanceRequest {
            run_id: "run-1".to_string(),
            tool: tool.to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: args,
            resuming: false,
            principal: Some(Principal::new("tenant-a", "alice")),
            operation_id: None,
            iteration: 0,
            action_index: 0,
        };

        // Explicit General rules are host declarations: names like `publish`,
        // `finish` or `capitalize` must not be rejected by substring guessing.
        let explicit = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_rule(
                "publish",
                ToolGovernanceRule::new(GovernedToolClass::General),
            )
            .with_rule(
                "capitalize",
                ToolGovernanceRule::new(GovernedToolClass::General),
            )
            .with_rule(
                "finish",
                ToolGovernanceRule::new(GovernedToolClass::General),
            );
        let governor = explicit.governor();
        for tool in ["publish", "capitalize", "finish"] {
            let decision = governor
                .authorize(&make(tool, serde_json::json!({"text": "hi"})))
                .await
                .unwrap();
            assert!(
                matches!(decision, ToolGovernanceDecision::Allow),
                "explicit General tool '{tool}' should be allowed: {decision:?}"
            );
        }

        // Without a per-tool rule, a General default rule is not enough; only
        // an explicit allow_unclassified opt-in applies the name whitelist.
        let default_governor = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_default_rule(ToolGovernanceRule::new(GovernedToolClass::General))
            .governor();
        let decision = default_governor
            .authorize(&make("publish", serde_json::json!({})))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Deny { .. }));

        let opted_in = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_default_rule(ToolGovernanceRule::new(GovernedToolClass::General))
            .with_allow_unclassified(true)
            .governor();
        let decision = opted_in
            .authorize(&make("upload", serde_json::json!({})))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Allow));

        // A tool not on the policy whitelist still fails even when opted in.
        let decision = opted_in
            .authorize(&make("shell", serde_json::json!({})))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Deny { .. }));
    }

    #[tokio::test]
    async fn filesystem_rule_checks_nested_and_aliased_paths() {
        let root = std::env::current_dir().unwrap();
        let outside = std::env::temp_dir().join("lc-governance-outside.txt");
        let policy = ExecutionPolicy::deny_all()
            .allow_tool("write")
            .allow_root(&root);
        let make = |args: serde_json::Value| ToolGovernanceRequest {
            run_id: "run-1".to_string(),
            tool: "write".to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: args,
            resuming: false,
            principal: Some(Principal::new("tenant-a", "alice")),
            operation_id: None,
            iteration: 0,
            action_index: 0,
        };

        // Default path field: nested arrays and camelCase aliases are scanned.
        let governor = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem { path_field: None }),
            )
            .governor();
        for args in [
            serde_json::json!({"files": [{"path": outside.to_string_lossy()}]}),
            serde_json::json!({"destPath": outside.to_string_lossy()}),
            serde_json::json!({"input": {"targetPath": outside.to_string_lossy()}}),
        ] {
            let decision = governor.authorize(&make(args.clone())).await.unwrap();
            assert!(
                matches!(decision, ToolGovernanceDecision::Deny { .. }),
                "outside nested path must be denied for {args}: {decision:?}"
            );
        }
        let inside = root.join("nested-ok.txt");
        let decision = governor
            .authorize(&make(
                serde_json::json!({"files": [{"path": inside.to_string_lossy()}]}),
            ))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Allow));

        // Explicit path_field matches nested keys of that name only.
        let governor = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem {
                    path_field: Some("target".to_string()),
                }),
            )
            .governor();
        let decision = governor
            .authorize(&make(
                serde_json::json!({"job": {"target": outside.to_string_lossy()}}),
            ))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Deny { .. }));
        // A missing required path field is denied rather than silently skipping.
        let decision = governor
            .authorize(&make(serde_json::json!({"path": inside.to_string_lossy()})))
            .await
            .unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Deny { .. }));
    }

    #[tokio::test]
    async fn principal_resolver_returning_none_fails_closed_instead_of_static_fallback() {
        let store: Arc<dyn ApprovalStore> = approved_store("ap-resolver").await;
        let policy = ExecutionPolicy::deny_all()
            .allow_tool("write")
            .allow_root(std::env::current_dir().unwrap());
        let config = GovernedExecutorConfig::new()
            .with_policy(policy)
            .with_approvals(Arc::clone(&store))
            .with_rule(
                "write",
                ToolGovernanceRule::new(GovernedToolClass::FileSystem { path_field: None })
                    .with_approval("ap-resolver")
                    .with_resource_id("doc-1")
                    .with_resource_version("v1")
                    .with_policy_version("p1"),
            )
            .with_principal(Principal::new("tenant-a", "alice"))
            .with_principal_resolver(Arc::new(|_run_id: &str| None));
        let request = ToolGovernanceRequest {
            run_id: "run-1".to_string(),
            tool: "write".to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: serde_json::json!({"path": "file.txt"}),
            resuming: false,
            principal: Some(Principal::new("tenant-a", "alice")),
            operation_id: Some("op-1".to_string()),
            iteration: 0,
            action_index: 0,
        };
        let decision = config.governor().authorize(&request).await.unwrap();
        assert!(
            matches!(decision, ToolGovernanceDecision::Pause { .. }),
            "unmapped run must fail closed, not use static principal: {decision:?}"
        );
        assert_eq!(
            store.load("ap-resolver").await.unwrap().unwrap().state,
            ApprovalState::Approved
        );
    }
    struct CountingCredentialResolver {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl CredentialResolver for CountingCredentialResolver {
        async fn resolve(
            &self,
            reference: &CredentialReference,
            _target_service: &str,
            operation_id: &str,
            _required_scope: &str,
            _now_ms: u64,
        ) -> Result<ResolvedCredential, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ResolvedCredential {
                reference_id: reference.id.clone(),
                secret: format!("secret:{operation_id}"),
                expires_at_ms: Some(10_000),
            })
        }
    }

    #[tokio::test]
    async fn resolver_none_blocks_general_rule_without_approval_or_credentials() {
        let policy = ExecutionPolicy::deny_all().allow_tool("echo");
        let config = GovernedExecutorConfig::new()
            .with_policy(policy.clone())
            .with_rule("echo", ToolGovernanceRule::new(GovernedToolClass::General))
            .with_principal(Principal::new("tenant-a", "alice"))
            .with_principal_resolver(Arc::new(|_run_id: &str| None));
        let request = ToolGovernanceRequest {
            run_id: "run-unmapped".to_string(),
            tool: "echo".to_string(),
            tool_call_id: "call-1".to_string(),
            arguments: serde_json::json!({"text": "hi"}),
            resuming: false,
            principal: Some(Principal::new("tenant-a", "alice")),
            operation_id: None,
            iteration: 0,
            action_index: 0,
        };
        let decision = config.governor().authorize(&request).await.unwrap();
        assert!(
            matches!(decision, ToolGovernanceDecision::Pause { .. }),
            "an unmapped run must pause even for a General rule with no approval/credential: {decision:?}"
        );

        // A mapped run still works for the same rule.
        let mapped = GovernedExecutorConfig::new()
            .with_policy(policy)
            .with_rule("echo", ToolGovernanceRule::new(GovernedToolClass::General))
            .with_principal_resolver(Arc::new(|run_id: &str| {
                (run_id == "run-mapped").then(|| Principal::new("tenant-a", "alice"))
            }));
        let request = ToolGovernanceRequest {
            run_id: "run-mapped".to_string(),
            ..request
        };
        let decision = mapped.governor().authorize(&request).await.unwrap();
        assert!(matches!(decision, ToolGovernanceDecision::Allow));
    }

    #[tokio::test]
    async fn credential_provider_rejects_missing_principal_without_unscoped_fallback() {
        let calls = Arc::new(AtomicUsize::new(0));
        let resolver = Arc::new(CountingCredentialResolver {
            calls: Arc::clone(&calls),
        });
        let broker = CredentialBroker::new(resolver);
        broker
            .register(CredentialReference {
                id: "ref-1".to_string(),
                tenant_id: None,
                owner: None,
                service: "svc".to_string(),
                scopes: vec!["invoke".to_string()],
                expires_at_ms: Some(10_000),
                description: None,
            })
            .await;
        let error = broker
            .resolve_tool_credential("ref-1", None, "svc", "op-1", "invoke", 1)
            .await
            .expect_err("missing principal must be rejected");
        assert!(
            matches!(error, CredentialError::Rejected(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn governance_deny_does_not_journal_an_allow_approval() {
        use lc_agents::durable::{MemoryRunJournal, RunEventKind, RunJournal};
        use lc_agents::AllowAll;

        let calls = Arc::new(AtomicUsize::new(0));
        let journal = Arc::new(MemoryRunJournal::new());
        let config = GovernedExecutorConfig::new()
            .with_policy(ExecutionPolicy::deny_all())
            .with_rule("write", ToolGovernanceRule::new(GovernedToolClass::General))
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = config.attach(
            AgentExecutor::new(
                Arc::new(OneToolAgent),
                vec![Arc::new(CountingTool {
                    calls: Arc::clone(&calls),
                })],
            )
            .with_durable_journal(Arc::clone(&journal) as Arc<dyn RunJournal>)
            .with_durable_run_id("run-fixture")
            .with_approval(Arc::new(AllowAll)),
        );
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let events = journal.events("run-fixture").await.unwrap();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::ApprovalDecided { .. })),
            "governance denial must not journal an Allow approval decision"
        );
    }

    #[tokio::test]
    async fn governance_allow_journals_the_approval_once() {
        use lc_agents::durable::{MemoryRunJournal, RunEventKind, RunJournal};
        use lc_agents::AllowAll;

        let calls = Arc::new(AtomicUsize::new(0));
        let journal = Arc::new(MemoryRunJournal::new());
        let config = GovernedExecutorConfig::new()
            .with_policy(allowed_policy())
            .with_rule("write", ToolGovernanceRule::new(GovernedToolClass::General))
            .with_principal(Principal::new("tenant-a", "alice"));
        let governed = config.attach(
            AgentExecutor::new(
                Arc::new(OneToolAgent),
                vec![Arc::new(CountingTool {
                    calls: Arc::clone(&calls),
                })],
            )
            .with_durable_journal(Arc::clone(&journal) as Arc<dyn RunJournal>)
            .with_durable_run_id("run-fixture")
            .with_approval(Arc::new(AllowAll)),
        );
        let _ = governed.invoke("do it".to_string()).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let events = journal.events("run-fixture").await.unwrap();
        let decisions = events
            .iter()
            .filter(|event| matches!(event.event, RunEventKind::ApprovalDecided { .. }))
            .count();
        assert_eq!(decisions, 1);
    }
}
