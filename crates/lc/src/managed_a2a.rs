//! A2A child dispatch backed by a managed step's durable operation receipts.

use lc_a2a::{
    client::delegation::{Branch, Delegation, ObservationResult},
    A2AClient, A2AMessage,
};
use lc_runtime::managed::{Permit, Step};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// A host-authorized A2A connection used by a managed workflow node.
pub struct ManagedA2aChild<'a> {
    client: &'a A2AClient,
    profile: &'a str,
}

impl<'a> ManagedA2aChild<'a> {
    /// Bind a connection to a stable profile ID selected by the host.
    ///
    /// Use a distinct profile after changing the destination or credentials.
    pub fn new(client: &'a A2AClient, profile: &'a str) -> Result<Self, String> {
        if profile.trim().is_empty() || profile.len() > 256 {
            return Err("a stable A2A connection profile is required".into());
        }
        Ok(Self { client, profile })
    }

    fn authorize(&self, step: &Step, branch: &Branch) -> Result<(), String> {
        if step.tenant.as_deref() != Some(branch.tenant.as_str())
            || step.run_id != branch.parent
            || step.version != branch.goal
        {
            return Err("A2A child does not belong to the current managed revision".into());
        }
        Ok(())
    }

    /// Start a child using a stable message ID, or recover its confirmed handle.
    ///
    /// Existing handles are read without sending a new create. If a prior
    /// send is indeterminate, the run must reconcile the operation with the
    /// destination before continuing.
    pub async fn start_or_recover(
        &self,
        step: &Step,
        branch: Branch,
        message: A2AMessage,
    ) -> Result<Delegation, String> {
        self.authorize(step, &branch)?;
        if message.task_id.is_some() || !step.current().await? {
            return Err("A2A child creation requires a new message and a current lease".into());
        }
        let identity = serde_json::to_vec(&branch).map_err(|e| e.to_string())?;
        let key = format!("a2a-child-{:x}", Sha256::digest(identity));
        let message = message.with_message_id(&key);
        let payload = serde_json::to_value(&message).map_err(|e| e.to_string())?;
        let parameters = json!({"branch":branch, "profile":self.profile, "message":payload});
        match step.reserve(&key, &parameters).await? {
            Permit::Confirmed(receipt) => recover_receipt(receipt, self.profile, &branch),
            Permit::Unknown => Err(format!(
                "A2A child creation is indeterminate; reconcile operation {key}"
            )),
            Permit::Send => {
                let (binding, _) = Delegation::start_v1(self.client, branch.clone(), message, &key)
                    .await
                    .map_err(|e| e.to_string())?;
                step.confirm(
                    &key,
                    json!({"profile":self.profile,"branch":branch,"binding":binding}),
                )
                .await?;
                Ok(binding)
            }
        }
    }

    /// Observe a child using the current authoritative task, never a callback payload.
    pub async fn observe(
        &self,
        step: &Step,
        branch: &Branch,
        binding: &mut Delegation,
    ) -> Result<ObservationResult, String> {
        self.authorize(step, branch)?;
        if !step.current().await? {
            return Err("A2A observation attempted after a control update".into());
        }
        binding
            .reconcile(self.client, branch)
            .await
            .map_err(|e| e.to_string())
    }
    /// Send one cancellation attempt for a confirmed A2A binding after the
    /// authorized parent commits cancellation.
    ///
    /// Invoke this from the dispatch phase of a durable cancellation handler.
    /// To reconcile an uncertain send, read the remote status via the binding
    /// instead of calling this function again.
    pub async fn cancel_after_parent(
        &self,
        parent_service: &lc_runtime::runs::RunService,
        principal: &lc_core::Principal,
        branch: &Branch,
        binding: &mut Delegation,
    ) -> Result<(ObservationResult, Option<lc_a2a::A2AError>), String> {
        if principal.tenant_id != branch.tenant {
            return Err("cancelled parent principal does not match the branch tenant".into());
        }
        let progress = parent_service
            .progress_as(&branch.parent, Some(principal))
            .await
            .map_err(|error| error.to_string())?
            .ok_or("parent run missing")?;
        if progress.phase != lc_runtime::progress::TaskPhase::Cancelled {
            return Err("parent run has not committed cancellation".into());
        }
        binding
            .cancel(self.client, branch)
            .await
            .map_err(|e| e.to_string())
    }
}

#[derive(Deserialize)]
struct Receipt {
    profile: String,
    branch: Branch,
    binding: Delegation,
}

fn recover_receipt(value: Value, profile: &str, branch: &Branch) -> Result<Delegation, String> {
    let receipt: Receipt = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if receipt.profile != profile || receipt.branch != *branch {
        return Err("A2A receipt does not match the current authorized profile and branch".into());
    }
    Ok(receipt.binding)
}

impl ManagedA2aChild<'_> {
    /// Submit an A2A branch with a durable parent association and cancellation intent.
    pub async fn start_for_plan(
        &self,
        ctx: &crate::managed_plan::PlanBranch,
        message: A2AMessage,
    ) -> Result<(Branch, Delegation), String> {
        ctx.current().await?;
        let branch = Branch {
            tenant: ctx
                .parent
                .tenant
                .clone()
                .ok_or("A2A plan requires a managed tenant")?,
            parent: ctx.parent.run_id.clone(),
            goal: ctx.parent.version,
            attempt: ctx.branch.attempt as u64,
            branch: ctx.branch.step.id.clone(),
        };
        if message.task_id.is_some() {
            return Err("new A2A plan submission requires an unbound message".into());
        }
        ctx.ledger
            .track_child(&ctx.branch, self.profile)
            .map_err(|e| e.to_string())?;
        let binding = self
            .start_or_recover(&ctx.parent, branch.clone(), message)
            .await?;
        ctx.ledger
            .record_child(
                &ctx.branch,
                json!({"profile":self.profile,"branch":branch,"binding":binding}),
            )
            .map_err(|e| e.to_string())?;
        Ok((branch, binding))
    }

    /// Handle a retirement from PlanWorker::retire, reading the bound destination
    /// to resolve a cancellation whose result was not recorded.
    pub async fn retire_for_plan(
        &self,
        parent: &str,
        tenant: Option<&str>,
        link: &lc_agents::adaptive_run::ManagedLink,
        send: bool,
    ) -> Result<bool, String> {
        if self.profile != link.profile {
            return Err("A2A plan profile mismatch".into());
        }
        let Some(value) = &link.receipt else {
            return Ok(false);
        };
        let branch = Branch {
            tenant: tenant
                .ok_or("A2A plan requires a managed tenant")?
                .to_string(),
            parent: parent.into(),
            goal: link.control,
            attempt: link.branch.attempt as u64,
            branch: link.branch.step.id.clone(),
        };
        let mut binding = recover_receipt(value.clone(), self.profile, &branch)?;
        let observed = binding
            .reconcile(self.client, &branch)
            .await
            .map_err(|e| e.to_string())?;
        if observed.snapshot.status.is_terminal() {
            return Ok(true);
        }
        if !send {
            return Ok(false);
        }
        let (result, _) = binding
            .cancel(self.client, &branch)
            .await
            .map_err(|e| e.to_string())?;
        Ok(result.snapshot.status.is_terminal())
    }
}
