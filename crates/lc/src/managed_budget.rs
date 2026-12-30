//! Share one durable model budget across authorized managed task services.

use lc_agents::adaptive_run::{AdaptiveRun, Call, Endpoints, Revision, Route};
use lc_runtime::managed::{Action, ManagedTask, Next, Step};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

/// Trusted binding to one parent's file-backed adaptive budget.
#[derive(Clone)]
pub struct SharedManagedBudget {
    path: PathBuf,
    tenant: String,
    parent: String,
}

impl SharedManagedBudget {
    /// Open an existing parent ledger in a trusted local directory.
    ///
    /// Every worker must reach the same directory with reliable file locking
    /// and atomic replacement. Keep this directory outside agent workspaces.
    pub fn open(path: impl AsRef<Path>, tenant: String, parent: String) -> Result<Self, String> {
        let path = path
            .as_ref()
            .canonicalize()
            .map_err(|error| error.to_string())?;
        AdaptiveRun::open(&path, &tenant, &parent).map_err(|error| error.to_string())?;
        Ok(Self {
            path,
            tenant,
            parent,
        })
    }

    async fn ledger(&self) -> Result<AdaptiveRun, String> {
        let authority = self.clone();
        tokio::task::spawn_blocking(move || {
            AdaptiveRun::open(authority.path, &authority.tenant, &authority.parent)
        })
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())
    }

    /// Create a one-model-call child task for a specific admitted run.
    ///
    /// The host binds the child ID, parent revision and ledger step outside
    /// user-controlled data. The destination service must authenticate the
    /// tenant. It should pass the original ID on submission so the child
    /// can reject a run created for another destination or authorization.
    ///
    /// Use trusted model metadata and endpoints that enforce their output
    /// limits. The verifier must re-check live permissions and source versions.
    pub fn model_task<F, V>(
        &self,
        policy: ModelTaskPolicy,
        endpoints: Arc<Endpoints>,
        build: F,
        verify: V,
    ) -> Result<impl ManagedTask, String>
    where
        F: Fn(&Step) -> Result<Call, String> + Send + Sync + 'static,
        V: Fn(&Step, &Route) -> bool + Send + Sync + 'static,
    {
        if [&policy.child_run, &policy.step, &policy.profile]
            .into_iter()
            .any(|id| id.trim().is_empty() || id.len() > 256)
        {
            return Err("invalid managed model budget binding".into());
        }
        if !lc_agents::durable::is_valid_run_id(&policy.child_run) {
            return Err("invalid managed child run id".into());
        }
        let ledger_path = self
            .path
            .to_str()
            .ok_or("budget path must be valid UTF-8")?;
        let identity = serde_json::json!([
            "budget-managed-model/v1",
            ledger_path,
            self.tenant,
            self.parent,
            policy.child_run,
            policy.step,
            policy.profile,
            policy.revision
        ]);
        let digest = format!("{:x}", Sha256::digest(identity.to_string()));
        Ok(ModelTask {
            authority: self.clone(),
            policy,
            endpoints,
            build,
            verify,
            digest,
        })
    }

    /// Close the shared budget after the host has committed parent cancellation.
    ///
    /// Dispatched calls retain their conservative holds until their owners
    /// reconcile the provider outcome.
    pub async fn cancel(&self) -> Result<(), String> {
        let ledger = self.ledger().await?;
        tokio::task::spawn_blocking(move || ledger.cancel())
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
    }
}

/// Immutable authorization for a single managed child model call.
pub struct ModelTaskPolicy {
    /// Managed run ID allocated by the host.
    pub child_run: String,
    /// Step authorized in the parent's adaptive plan.
    pub step: String,
    /// Stable endpoint and routing profile selected by the host.
    pub profile: String,
    /// Authorized parent budget revision.
    pub revision: Revision,
}

struct ModelTask<F, V> {
    authority: SharedManagedBudget,
    policy: ModelTaskPolicy,
    endpoints: Arc<Endpoints>,
    build: F,
    verify: V,
    digest: String,
}

#[async_trait::async_trait]
impl<F, V> ManagedTask for ModelTask<F, V>
where
    F: Fn(&Step) -> Result<Call, String> + Send + Sync + 'static,
    V: Fn(&Step, &Route) -> bool + Send + Sync + 'static,
{
    fn dispatch_identity(&self) -> Result<Option<String>, String> {
        Ok(Some(self.digest.clone()))
    }

    fn validate_action(&self, action: &Action) -> Result<(), String> {
        if matches!(
            action,
            Action::Append { .. } | Action::Revise { .. } | Action::Answer { .. }
        ) {
            return Err("managed model authorization must be reissued for an edit".into());
        }
        Ok(())
    }

    async fn step(&self, step: Step) -> Result<Next, String> {
        if step.tenant.as_deref() != Some(self.authority.tenant.as_str())
            || step.run_id != self.policy.child_run
        {
            return Err("managed model call is outside the authorized tenant or child run".into());
        }
        let ledger = self.authority.ledger().await?;
        if !step.current().await? {
            return Err("managed model call has a stale lease".into());
        }
        let mut call = (self.build)(&step)?;
        if call.step != self.policy.step {
            return Err("managed model call does not match its authorized budget step".into());
        }
        // A crashed or replayed child cannot manufacture a fresh provider
        // request ID through its payload or call builder.
        call.id = format!("managed-budget:{}", self.digest);
        let provider = ledger.chat(self.policy.revision, &call, &self.endpoints, |route| {
            (self.verify)(&step, route)
        });
        let lost_lease = async {
            loop {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if !step.current().await.unwrap_or(false) {
                    break;
                }
            }
        };
        tokio::select! {
            result = provider => result.map(|answer| Next::Done(answer.content)).map_err(|e| e.to_string()),
            () = lost_lease => Err("managed model lease ended; any dispatched charge requires reconciliation".into()),
        }
    }
}

#[cfg(feature = "graph")]
#[async_trait::async_trait]
impl crate::managed_graph::GraphCancellation for SharedManagedBudget {
    async fn dispatch(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        if run_id != self.parent || tenant != Some(self.tenant.as_str()) {
            return Err("managed cancellation does not match shared budget".into());
        }
        self.cancel().await?;
        Ok("shared-budget-closed".into())
    }

    async fn reconcile(&self, run_id: &str, tenant: Option<&str>) -> Result<String, String> {
        if run_id != self.parent || tenant != Some(self.tenant.as_str()) {
            return Err("managed cancellation does not match shared budget".into());
        }
        let ledger = self.ledger().await?;
        if ledger.is_cancelled().map_err(|error| error.to_string())? {
            Ok("shared-budget-closed".into())
        } else {
            Ok("unknown".into())
        }
    }
}
