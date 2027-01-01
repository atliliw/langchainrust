//! Local child runs initiated from a managed workflow step.

use lc_core::Principal;
use lc_runtime::{
    managed::{Permit, Step},
    runs::RunService,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Host-selected managed service for local child work.
pub struct ManagedChildService<'a> {
    service: &'a RunService,
    principal: &'a Principal,
    profile: &'a str,
}

/// A confirmed submission of a local child run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedChildRun {
    /// Stable child run ID.
    pub run_id: String,
    parent: String,
    tenant: String,
    profile: String,
    goal: u64,
}

impl<'a> ManagedChildService<'a> {
    /// Attach a host-authorized principal and a stable destination identity.
    ///
    /// The destination must be a managed service with tenant authorization
    /// enabled. The host must authorize the supplied principal for this child
    /// work before constructing this adapter.
    pub fn new(
        service: &'a RunService,
        principal: &'a Principal,
        profile: &'a str,
    ) -> Result<Self, String> {
        if service.managed_metrics().is_none() || !service.is_multi_tenant() {
            return Err("local children require a multi-tenant managed destination".into());
        }
        if profile.is_empty() || profile.len() > 256 {
            return Err("a stable child service profile is required".into());
        }
        Ok(Self {
            service,
            principal,
            profile,
        })
    }

    fn tenant(&self, parent: &Step) -> Result<String, String> {
        let tenant = self.principal.ownership().tenant_id;
        if parent.tenant.as_deref() != Some(tenant.as_str()) {
            return Err("child service principal does not match the managed tenant".into());
        }
        Ok(tenant)
    }

    fn authorize(&self, parent: &Step, child: &ManagedChildRun) -> Result<(), String> {
        if child.parent != parent.run_id
            || child.tenant != self.tenant(parent)?
            || child.profile != self.profile
            || child.goal != parent.version
        {
            return Err("child receipt belongs to a different parent, profile, or revision".into());
        }
        Ok(())
    }

    /// Submit once under a stable operation key for this branch and attempt.
    ///
    /// Use the same input for retries. An unknown operation must be reconciled
    /// by an authorized operator before it can be considered a submission.
    /// Even though the ID is deterministic, an existing run with that ID
    /// does not prove the original payload reached the expected destination.
    pub async fn start_or_recover(
        &self,
        parent: &Step,
        branch: &str,
        attempt: u64,
        input: String,
    ) -> Result<ManagedChildRun, String> {
        let tenant = self.tenant(parent)?;
        if branch.trim().is_empty() || branch.len() > 256 || !parent.current().await? {
            return Err("a valid child branch and current managed lease are required".into());
        }

        let identity = json!([tenant, parent.run_id, parent.version, branch, attempt]);
        let run_id = format!("child-{:x}", Sha256::digest(identity.to_string()));
        let arguments = json!([identity, self.profile, input]);
        match parent.reserve(&run_id, &arguments).await? {
            Permit::Confirmed(receipt) => {
                let child: ManagedChildRun =
                    serde_json::from_value(receipt).map_err(|e| e.to_string())?;
                self.authorize(parent, &child)?;
                if child.run_id != run_id {
                    return Err("child receipt has the wrong run ID".into());
                }
                Ok(child)
            }
            Permit::Unknown => Err(format!(
                "child admission is indeterminate; reconcile {run_id}"
            )),
            Permit::Send => {
                self.service
                    .submit_with_id_as(self.principal, run_id.clone(), input)
                    .await
                    .map_err(|e| e.to_string())?;
                let child = ManagedChildRun {
                    run_id: run_id.clone(),
                    parent: parent.run_id.clone(),
                    tenant,
                    profile: self.profile.into(),
                    goal: parent.version,
                };
                let receipt = serde_json::to_value(&child).map_err(|e| e.to_string())?;
                parent.confirm(&run_id, receipt).await?;
                Ok(child)
            }
        }
    }

    /// Read the child run's durable status after a wake hint.
    pub async fn inspect(
        &self,
        parent: &Step,
        child: &ManagedChildRun,
    ) -> Result<Option<Value>, String> {
        self.authorize(parent, child)?;
        if !parent.current().await? {
            return Err("child inspection attempted after a control update".into());
        }
        self.service
            .inspect_as(&child.run_id, Some(self.principal))
            .await
            .map_err(|e| e.to_string())
    }
    /// Cancel a confirmed child after its parent committed cancellation.
    ///
    /// Pass a confirmed receipt obtained from the trusted parent operation
    /// journal. This validates the parent's durable status using its authorized
    /// principal and requires matching tenant and destination profile.
    pub async fn cancel_after_parent(
        &self,
        parent_service: &RunService,
        parent_principal: &Principal,
        child: &ManagedChildRun,
    ) -> Result<lc_runtime::progress::TaskPhase, String> {
        use lc_runtime::progress::TaskPhase;
        if child.tenant != self.principal.tenant_id
            || child.tenant != parent_principal.tenant_id
            || child.profile != self.profile
        {
            return Err("cancelled parent or child receipt scope mismatch".into());
        }
        let parent = parent_service
            .progress_as(&child.parent, Some(parent_principal))
            .await
            .map_err(|e| e.to_string())?
            .ok_or("parent run missing")?;
        if parent.phase != TaskPhase::Cancelled {
            return Err("parent run has not committed cancellation".into());
        }
        let progress = self
            .service
            .progress_as(&child.run_id, Some(self.principal))
            .await
            .map_err(|e| e.to_string())?
            .ok_or("child run missing")?;
        if matches!(
            progress.phase,
            TaskPhase::Cancelled | TaskPhase::Succeeded | TaskPhase::Failed
        ) {
            return Ok(progress.phase);
        }
        self.service
            .cancel_as(&child.run_id, Some(self.principal))
            .await
            .map_err(|e| e.to_string())?;
        let progress = self
            .service
            .progress_as(&child.run_id, Some(self.principal))
            .await
            .map_err(|e| e.to_string())?
            .ok_or("child run missing after cancellation")?;
        Ok(progress.phase)
    }
}

impl ManagedChildService<'_> {
    /// Register this attempt with the parent plan before local submission.
    /// After authoritative completion call finish_child on the plan ledger.
    pub async fn start_for_plan(
        &self,
        ctx: &crate::managed_plan::PlanBranch,
        input: String,
    ) -> Result<ManagedChildRun, String> {
        ctx.current().await?;
        self.tenant(&ctx.parent)?;
        ctx.ledger
            .track_child(&ctx.branch, self.profile)
            .map_err(|e| e.to_string())?;
        let child = self
            .start_or_recover(
                &ctx.parent,
                &ctx.branch.step.id,
                ctx.branch.attempt as u64,
                input,
            )
            .await?;
        ctx.ledger
            .record_child(
                &ctx.branch,
                serde_json::to_value(&child).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        Ok(child)
    }

    /// Handle a retirement from PlanWorker::retire. Send only on the first claim.
    pub async fn retire_for_plan(
        &self,
        parent: &str,
        tenant: Option<&str>,
        link: &lc_agents::adaptive_run::ManagedLink,
        send: bool,
    ) -> Result<bool, String> {
        use lc_runtime::progress::TaskPhase;
        let Some(value) = &link.receipt else {
            return Ok(false);
        };
        let child: ManagedChildRun =
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        let key = json!([
            tenant,
            parent,
            link.control,
            link.branch.step.id,
            link.branch.attempt
        ]);
        let expected = format!("child-{:x}", Sha256::digest(key.to_string()));
        if Some(child.tenant.as_str()) != tenant
            || self.principal.tenant_id != child.tenant
            || self.profile != link.profile
            || child.profile != self.profile
            || child.parent != parent
            || child.goal != link.control
            || child.run_id != expected
        {
            return Err("local plan child identity mismatch".into());
        }
        let terminal = || async {
            let view = self
                .service
                .progress_as(&child.run_id, Some(self.principal))
                .await
                .map_err(|e| e.to_string())?
                .ok_or("plan child missing")?;
            Ok::<_, String>(matches!(
                view.phase,
                TaskPhase::Succeeded | TaskPhase::Failed | TaskPhase::Cancelled
            ))
        };
        if terminal().await? {
            return Ok(true);
        }
        if !send {
            return Ok(false);
        }
        self.service
            .cancel_as(&child.run_id, Some(self.principal))
            .await
            .map_err(|e| e.to_string())?;
        terminal().await
    }
}
