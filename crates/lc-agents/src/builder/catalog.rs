//! Host-authorized discovery with immutable, revalidated tool declarations.
use super::{AgentBuilder, AgentError, AgentExecutor, Arc, BaseTool};
use crate::governance::{
    arguments_digest, combine_tool_governors, ToolGovernanceDecision, ToolGovernanceRequest,
    ToolGovernor,
};
use async_trait::async_trait;
use lc_core::{tools::ToolRegistry, Principal};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

/// Authenticated discovery scope supplied by the host for one task step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolScope {
    /// Host-authenticated owner.
    pub principal: Principal,
    /// Stable logical run key.
    pub run: String,
    /// Step or role allowed to use the tools.
    pub step: String,
}

/// A selected local, remote, or skill-backed tool with a trusted implementation digest.
#[derive(Clone)]
pub struct ToolBinding {
    /// Stable source identity (including server or namespace).
    pub source: String,
    /// Immutable implementation version.
    pub version: String,
    /// Implementation or content digest, verified by the catalog.
    pub digest: String,
    /// Shared declaration and execution handle.
    pub tool: Arc<dyn BaseTool>,
}

impl ToolBinding {
    /// Adapt an authorized registry. Update the bundle digest on any implementation change.
    pub fn registry(
        registry: &ToolRegistry,
        source: &str,
        version: &str,
        digest: &str,
    ) -> Vec<Self> {
        registry
            .tools()
            .into_iter()
            .map(|tool| Self {
                source: source.into(),
                version: version.into(),
                digest: digest.into(),
                tool: Arc::clone(tool),
            })
            .collect()
    }
}

/// The host decides which tools this scope can currently use. Called when
/// building, before each model round and after approvals at dispatch.
#[async_trait]
pub trait ToolCatalog: Send + Sync {
    /// Return only active, authorized declarations. Fail closed on lookup errors.
    async fn discover(&self, scope: &ToolScope) -> Result<Vec<ToolBinding>, String>;
}

#[derive(Clone)]
pub(crate) struct ToolSnapshot {
    scope: ToolScope,
    catalog: Arc<dyn ToolCatalog>,
    id: String,
    pinned: Vec<ToolBinding>,
}

fn tool_contract(tool: &dyn BaseTool) -> serde_json::Value {
    use lc_core::tools::ToolReliability;
    let mut descriptor = json!({"description":tool.description(),"schema":tool.args_schema()});
    // Preserve catalog fingerprints when a tool has no declared risks.
    let risk = tool.risk();
    if risk != lc_core::tools::ToolRiskProfile::empty() {
        descriptor["risk"] = json!({
            "untrusted_input": risk.untrusted_input,
            "sensitive_access": risk.sensitive_access,
            "state_changing": risk.state_changing
        });
    }
    match tool.reliability() {
        ToolReliability::Ordinary => {}
        ToolReliability::Idempotent => descriptor["reliability"] = json!("idempotent"),
        ToolReliability::Recoverable => descriptor["reliability"] = json!("recoverable"),
    }
    if let Some(window) = tool.idempotency_window() {
        descriptor["idempotency_window"] = json!([window.as_secs(), window.subsec_nanos()]);
    }
    descriptor
}

fn fingerprint(scope: &ToolScope, entries: &[ToolBinding]) -> Result<String, String> {
    let mut descriptors = BTreeMap::new();
    for item in entries {
        let name = item.tool.name();
        if [name, &item.source, &item.version, &item.digest]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err("tool catalog requires name, source, version and digest".into());
        }
        let mut descriptor = tool_contract(item.tool.as_ref());
        descriptor["source"] = json!(item.source);
        descriptor["version"] = json!(item.version);
        descriptor["digest"] = json!(item.digest);
        if let Some(previous) = descriptors.insert(name, descriptor) {
            return Err(format!(
                "duplicate tool {name} from {} and {}",
                previous["source"], item.source
            ));
        }
    }
    Ok(arguments_digest(&json!([
        scope.principal,
        scope.run,
        scope.step,
        descriptors
    ])))
}

impl ToolSnapshot {
    pub(crate) fn rebind(
        &mut self,
        tools: &HashMap<String, Arc<dyn BaseTool>>,
    ) -> Result<(), AgentError> {
        for item in &mut self.pinned {
            item.tool = tools
                .get(item.tool.name())
                .cloned()
                .ok_or_else(|| AgentError::Resume("missing catalog tool in branch".into()))?;
        }
        if fingerprint(&self.scope, &self.pinned).map_err(AgentError::Resume)? != self.id {
            return Err(AgentError::Resume(
                "branch tool differs from pinned catalog".into(),
            ));
        }
        Ok(())
    }

    async fn check(&self, principal: Option<&Principal>) -> Result<(), String> {
        if principal != Some(&self.scope.principal) {
            return Err("tool catalog principal changed".into());
        }
        let current = self.catalog.discover(&self.scope).await?;
        // Discovery may return fresh handles. Also validate the ones we actually execute.
        if fingerprint(&self.scope, &current)? != self.id
            || fingerprint(&self.scope, &self.pinned)? != self.id
        {
            return Err("tool catalog changed or access revoked; rebuild the step".into());
        }
        Ok(())
    }
}

#[async_trait]
impl ToolGovernor for ToolSnapshot {
    async fn authorize(
        &self,
        request: &ToolGovernanceRequest,
    ) -> Result<ToolGovernanceDecision, String> {
        self.check(request.principal.as_ref()).await?;
        Ok(ToolGovernanceDecision::Allow)
    }
}

impl AgentBuilder {
    /// Reject duplicate names, even for statically registered tools.
    pub fn strict_tools(mut self) -> Self {
        self.strict_tools = true;
        self
    }

    /// Pin a step's authorized catalog. Use build_executor to retain the
    /// mandatory revalidation guard. Rebuild for another scope or version.
    pub async fn catalog(
        mut self,
        scope: ToolScope,
        catalog: Arc<dyn ToolCatalog>,
    ) -> Result<Self, AgentError> {
        if self.catalog.is_some()
            || [
                &scope.run,
                &scope.step,
                &scope.principal.tenant_id,
                &scope.principal.subject,
            ]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err(AgentError::Other(
                "invalid or duplicate tool catalog scope".into(),
            ));
        }
        let mut entries = catalog.discover(&scope).await.map_err(AgentError::Other)?;
        let id = fingerprint(&scope, &entries).map_err(AgentError::Other)?;
        entries.sort_by(|a, b| a.tool.name().cmp(b.tool.name()));
        self.tools
            .extend(entries.iter().map(|item| item.tool.clone()));
        self.catalog = Some(Arc::new(ToolSnapshot {
            scope,
            catalog,
            id,
            pinned: entries,
        }));
        Ok(self.strict_tools())
    }
}

impl AgentExecutor {
    /// Trusted owner, run and step associated with the pinned catalog.
    pub fn tool_scope(&self) -> Option<&ToolScope> {
        self.catalog.as_ref().map(|snapshot| &snapshot.scope)
    }

    /// Stable snapshot fingerprint suitable for a versioned task definition.
    pub fn tool_snapshot_id(&self) -> Option<String> {
        self.catalog.as_ref().map(|snapshot| snapshot.id.clone())
    }

    /// Bind managed worker definitions to the effective tools and business
    /// operation identity policy. Hosts still version tool implementations,
    /// authorization policy, prompts and model configuration explicitly.
    pub fn managed_tool_contract(&self) -> Option<String> {
        let mut tools = BTreeMap::new();
        for (name, tool) in &self.tools_by_name {
            if self.catalog.as_ref().is_some_and(|catalog| {
                catalog
                    .pinned
                    .binary_search_by(|entry| entry.tool.name().cmp(name.as_str()))
                    .is_ok_and(|index| Arc::ptr_eq(&catalog.pinned[index].tool, tool))
            }) {
                continue;
            }
            tools.insert(name, tool_contract(tool.as_ref()));
        }
        let fields = self.business_operation_fields();
        if tools.is_empty() && fields.is_empty() {
            return self.tool_snapshot_id();
        }
        Some(arguments_digest(&json!([
            "managed-tools/v1",
            self.tool_snapshot_id(),
            tools,
            fields
        ])))
    }

    pub(crate) async fn check_catalog(&self) -> Result<(), AgentError> {
        if let Some(snapshot) = &self.catalog {
            snapshot
                .check(self.governance_principal.as_ref())
                .await
                .map_err(AgentError::Resume)?;
        }
        Ok(())
    }

    pub(crate) fn dispatch_governor(&self) -> Option<Arc<dyn ToolGovernor>> {
        let Some(catalog) = &self.catalog else {
            return self.tool_governor.clone();
        };
        let guard: Arc<dyn ToolGovernor> = catalog.clone();
        Some(match &self.tool_governor {
            Some(prior) => combine_tool_governors(prior.clone(), guard),
            None => guard,
        })
    }

    pub(crate) fn bind_catalog(
        &self,
        inputs: &mut HashMap<String, String>,
        resumed: bool,
    ) -> Result<(), AgentError> {
        const KEY: &str = "__lc_catalog_snapshot";
        const INTENT_KEY: &str = "__lc_business_contract";
        let expected = self.tool_snapshot_id();
        // Bind local run and approval checkpoints before any operation exists.
        // In particular, removing the binding must not silently switch a
        // pending payment back to a provider-generated call ID.
        let intent = if self.business_operation_fields().is_empty() {
            None
        } else {
            self.managed_tool_contract()
        };
        if resumed && inputs.get(KEY) != expected.as_ref() {
            return Err(AgentError::Resume(
                "tool catalog differs from checkpoint".into(),
            ));
        }
        if resumed && inputs.get(INTENT_KEY) != intent.as_ref() {
            return Err(AgentError::Resume(
                "business operation contract differs from checkpoint".into(),
            ));
        }
        if let Some(id) = intent {
            inputs.insert(INTENT_KEY.into(), id);
        } else {
            inputs.remove(INTENT_KEY);
        }
        if let Some(id) = expected {
            inputs.insert(KEY.into(), id);
        }
        Ok(())
    }
}

pub(super) fn principal(snapshot: &ToolSnapshot) -> Principal {
    snapshot.scope.principal.clone()
}
