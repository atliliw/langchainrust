use super::{ClaudeCodeTask, Next, Step, GENERATION_TIMEOUT};
use crate::managed::Permit;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Stdio};
use tokio::{io::AsyncWriteExt, process::Command};

/// Host grants or proposals requiring explicit approval in a trusted workspace.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ClaudeOperation {
    /// Append UTF-8 text to an existing regular file in the workspace.
    Append {
        /// Existing file inside the trusted workspace.
        path: PathBuf,
        /// Approved UTF-8 content.
        text: String,
    },
    /// Replace the contents of an existing regular file.
    Replace {
        /// Existing file inside the trusted workspace.
        path: PathBuf,
        /// Approved UTF-8 content.
        text: String,
    },
    /// Execute an absolute program with fixed arguments in the workspace.
    Command {
        /// Absolute path of the trusted executable.
        program: PathBuf,
        /// Literal arguments passed directly to the executable.
        args: Vec<String>,
    },
}

impl ClaudeOperation {
    fn tool_name(&self) -> &'static str {
        match self {
            Self::Append { .. } => "claude.append",
            Self::Replace { .. } => "claude.replace",
            Self::Command { .. } => "claude.command",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan<T> {
    operations: Vec<T>,
    answer: String,
}

impl ClaudeCodeTask {
    /// Authorize an operation for every run of this task definition.
    /// Use descriptive names. Identical grants share a receipt within a run.
    pub fn with_operation(
        mut self,
        name: impl Into<String>,
        mut op: ClaudeOperation,
    ) -> Result<Self, String> {
        let name = name.into();
        if !super::super::valid(&name) || self.operations.contains_key(&name) {
            return Err("invalid or duplicate Claude Code operation name".into());
        }
        if self.approval.is_some() {
            return Err("cannot mix fixed grants with dynamic approval".into());
        }
        self.normalize(&mut op)?;
        self.operations.insert(name, op);
        Ok(self)
    }

    fn normalize(&self, op: &mut ClaudeOperation) -> Result<(), String> {
        match op {
            ClaudeOperation::Command { program, args } => {
                if args.iter().any(|arg| arg.contains('\0')) {
                    return Err("Claude Code command argument contains a null byte".into());
                }
                if !program.is_absolute() || !program.is_file() {
                    return Err("expected an absolute executable path".into());
                }
                *program = program.canonicalize().map_err(|e| e.to_string())?;
            }
            ClaudeOperation::Append { path, .. } | ClaudeOperation::Replace { path, .. } => {
                let target = self
                    .workdir
                    .join(&*path)
                    .canonicalize()
                    .map_err(|e| e.to_string())?;
                if !target.starts_with(&self.workdir) || !target.is_file() {
                    return Err("expected a workspace file".into());
                }
                *path = target;
            }
        }
        serde_json::to_value(op).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub(super) async fn apply_plan(&self, step: &Step, raw: &str) -> Result<Next, String> {
        if let Some(handler) = &self.approval {
            return self.dynamic_plan(step, raw, handler.as_ref()).await;
        }
        let plan: Plan<String> =
            serde_json::from_str(raw.trim()).map_err(|_| "invalid Claude Code operation plan")?;
        if plan.operations.len() > 128
            || plan
                .operations
                .iter()
                .any(|k| !self.operations.contains_key(k))
        {
            return Err("unapproved or oversized Claude Code operation plan".into());
        }
        for (index, name) in plan.operations.into_iter().enumerate() {
            let op = &self.operations[&name];
            if let Some(next) = self.dispatch(step, op, &name, index, None).await? {
                return Ok(next);
            }
        }
        if !step.current().await? {
            return Err("Claude Code plan superseded".into());
        }
        Ok(Next::Done(plan.answer))
    }

    async fn dispatch(
        &self,
        step: &Step,
        op: &ClaudeOperation,
        name: &str,
        index: usize,
        approval: Option<&lc_agents::ToolCallContext>,
    ) -> Result<Option<Next>, String> {
        let params = serde_json::to_value(op).map_err(|e| e.to_string())?;
        // Stable across control revisions, retries, workers and name aliases.
        let key = format!("claude:{:x}", Sha256::digest(params.to_string().as_bytes()));
        if let Some((version, governor)) = &self.governor {
            use lc_agents::{ToolGovernanceDecision, ToolGovernanceRequest};
            let request = ToolGovernanceRequest {
                run_id: step.run_id.clone(),
                tool: op.tool_name().into(),
                tool_call_id: approval.map(|ctx| ctx.tool_id.clone()).unwrap_or_else(|| {
                    format!("{}:{}:{index}:{key}", step.version, step.generation)
                }),
                arguments: json!({"operation":params,"workspace":self.workdir,"run_id":step.run_id,
                    "tenant":step.tenant,"revision":step.version,"generation":step.generation,
                    "policy_version":version}),
                resuming: step.generation > 1,
                principal: None,
                operation_id: Some(format!("{}:{key}", step.run_id)),
                iteration: step.generation as usize,
                action_index: index,
            };
            let decision = tokio::select! {
                biased;
                changed=step.wait_until_invalidated()=>{
                    changed?;
                    return Err("Claude Code authorization superseded".into());
                }
                decision=tokio::time::timeout(GENERATION_TIMEOUT,governor.authorize(&request))=>{
                    decision.map_err(|_|"Claude Code governance timed out")??
                }
            };
            log::info!(target:"lc_runtime::audit", "run={} operation={} policy={} allowed={}",step.run_id,key,version,matches!(decision,ToolGovernanceDecision::Allow));
            match decision {
                ToolGovernanceDecision::Allow => {}
                ToolGovernanceDecision::Deny { reason } => {
                    return Err(format!("Claude Code operation denied: {reason}"))
                }
                ToolGovernanceDecision::Pause { .. } => {
                    return Ok(Some(Next::Wait(super::super::Wait::question(
                        format!("governance:{key}"),
                        step.checkpoint.clone(),
                    ))));
                }
            }
        }
        let receipt = match step.reserve(&key, &params).await? {
            Permit::Confirmed(receipt) => receipt,
            Permit::Unknown => return Err("verify Claude Code operation before continuing".into()),
            Permit::Send => {
                // Once admitted, finish collecting evidence even if a revision arrives.
                // Errors without a definitive outcome leave the reservation unresolved.
                let receipt = self
                    .execute_operation(op)
                    .await
                    .map_err(|e| e.to_string())?;
                step.confirm(&key, receipt.clone()).await?;
                receipt
            }
        };
        if receipt["success"] != true {
            if let (Some(policy), Some(code)) = (&self.correction, receipt["exit_code"].as_i64()) {
                return policy.repair(step,format!("Operation {name} exited with code {code}. Its receipt is final. Choose a different repair.")).await.map(Some);
            }
            return Err(format!("Claude Code operation {name} did not succeed"));
        }

        Ok(None)
    }

    async fn execute_operation(&self, op: &ClaudeOperation) -> std::io::Result<serde_json::Value> {
        match op {
            ClaudeOperation::Command { program, args } => {
                if tokio::fs::canonicalize(program).await? != *program {
                    return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
                }
                let mut command = Command::new(program);
                command
                    .args(args)
                    .current_dir(&self.workdir)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .kill_on_drop(true);
                let mut child = command.spawn()?;
                let status = match tokio::time::timeout(GENERATION_TIMEOUT, child.wait()).await {
                    Ok(status) => status?,
                    Err(_) => {
                        // Reap the direct child before handing the unknown effect
                        // back to the host. A timeout cannot prove it did no work.
                        child.kill().await?;
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "Claude Code command timed out; verify its effects before retrying",
                        ));
                    }
                };
                Ok(json!({"success": status.success(), "exit_code": status.code()}))
            }
            ClaudeOperation::Append { path, text } | ClaudeOperation::Replace { path, text } => {
                if tokio::fs::canonicalize(path).await? != *path
                    || !tokio::fs::metadata(path).await?.is_file()
                {
                    return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
                }
                let append = matches!(op, ClaudeOperation::Append { .. });
                let mut file = tokio::fs::OpenOptions::new()
                    .write(true)
                    .append(append)
                    .truncate(!append)
                    .open(path)
                    .await?;
                file.write_all(text.as_bytes()).await?;
                file.flush().await?;
                file.sync_data().await?;
                Ok(json!({"success": true, "bytes": text.len()}))
            }
        }
    }
}

pub(super) const DYNAMIC_PROMPT: &str = r#"Propose operations for the host to approve and execute. Return only a JSON object with fields "operations" (array) and "answer" (string). No markdown. Each array item has exactly one of these shapes:
{"Append":{"path":"relative-file","text":"exact text"}}
{"Replace":{"path":"relative-file","text":"full content"}}
{"Command":{"program":"absolute executable path","args":["literal argument"]}}
Choose existing workspace files and direct commands based on the user request. Preserve the exact arguments of any repeated operation so the host can reuse its receipt."#;

impl ClaudeCodeTask {
    /// Let Claude propose edits and commands. Every new action requires the handler's
    /// explicit permission. Commands run as the worker, without a shell or sandbox.
    /// Use a dedicated trusted workspace. Do not combine this mode with fixed grants.
    pub fn with_approval(
        mut self,
        handler: std::sync::Arc<dyn lc_agents::ApprovalHandler>,
    ) -> Result<Self, String> {
        if !self.operations.is_empty() || self.approval.is_some() {
            return Err("Claude Code authorization is already configured".into());
        }
        self.approval = Some(handler);
        Ok(self)
    }

    async fn dynamic_plan(
        &self,
        step: &Step,
        raw: &str,
        handler: &dyn lc_agents::ApprovalHandler,
    ) -> Result<Next, String> {
        use lc_agents::{ApprovalDecision, ToolCallContext};
        let mut plan: Plan<ClaudeOperation> =
            serde_json::from_str(raw.trim()).map_err(|_| "invalid Claude Code proposal")?;
        if plan.operations.len() > 128 {
            return Err("oversized Claude Code proposal".into());
        }
        for op in &mut plan.operations {
            self.normalize(op)?;
        }
        for (index, mut op) in plan.operations.into_iter().enumerate() {
            let mut rewrites = 0;
            loop {
                if !step.current().await? {
                    return Err("superseded Claude Code approval".into());
                }
                let name = op.tool_name();
                let mut arguments = json!({
                    "operation": op, "workspace": self.workdir, "run_id": step.run_id,
                    "tenant": step.tenant, "revision": step.version, "generation": step.generation
                });
                if let Some((version, _)) = &self.governor {
                    arguments["policy_version"] = json!(version);
                }
                let digest = Sha256::digest(arguments.to_string().as_bytes());
                let ctx = ToolCallContext {
                    name: name.to_owned(),
                    arguments,
                    tool_id: format!("claude-{index}-{rewrites}-{digest:x}"),
                };
                let decision = tokio::select! {
                    biased;
                    changed = step.wait_until_invalidated() => {
                        changed?;
                        return Err("superseded Claude Code approval".into());
                    }
                    decision = handler.approve(&ctx) => decision
                };
                match decision {
                    ApprovalDecision::Allow => {
                        if let Some(next) =
                            self.dispatch(step, &op, name, index, Some(&ctx)).await?
                        {
                            return Ok(next);
                        }
                        break;
                    }
                    ApprovalDecision::Deny { reason } => {
                        return Err(format!("Claude Code operation denied: {reason}"))
                    }
                    ApprovalDecision::Modify { arguments, .. } => {
                        rewrites += 1;
                        if rewrites > 2 {
                            return Err("too many Claude Code approval rewrites".into());
                        }
                        op = serde_json::from_value(arguments["operation"].clone())
                            .map_err(|_| "invalid rewritten Claude Code operation")?;
                        self.normalize(&mut op)?;
                    }
                }
            }
        }
        if !step.current().await? {
            return Err("Claude Code plan superseded".into());
        }
        Ok(Next::Done(plan.answer))
    }
}
