//! Tenant-scoped session history and idempotent projection of completed runs.

use lc_agents::durable::RunEventKind;
use lc_core::Principal;
use lc_runtime::runs::RunService;
use lc_schema::{Message, MessageType};
use lc_sessions::EventSessionManager;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// A session binding selected by the host for a tenant-wide managed agent.
#[derive(Clone)]
pub struct ManagedSession {
    sessions: Arc<EventSessionManager>,
    tenant: String,
    session_id: String,
    source: String,
    owner: Option<String>,
    archive: Option<lc_memory::layered_file::FileLayeredMemory>,
    context_bytes: usize,
}

impl ManagedSession {
    /// Bind an already authorized session to a trusted run namespace.
    ///
    /// Choose a distinct source ID for each run service or database that
    /// projects into this session. Do not multiplex private per-user or
    /// project sessions through this tenant-wide binding.
    pub fn new(
        sessions: Arc<EventSessionManager>,
        tenant: String,
        session_id: String,
        source: String,
        context_bytes: usize,
    ) -> Result<Self, String> {
        if [&tenant, &session_id, &source]
            .into_iter()
            .any(|s| s.trim().is_empty() || s.len() > 256)
            || !(64..=256 * 1024).contains(&context_bytes)
        {
            return Err("invalid managed session binding".into());
        }
        Ok(Self {
            sessions,
            tenant,
            session_id,
            source,
            owner: None,
            archive: None,
            context_bytes,
        })
    }

    /// Restrict this session to one subject. Use with an authorized application scope.
    pub fn with_owner(mut self, subject: impl Into<String>) -> Result<Self, String> {
        let subject = subject.into();
        if subject.trim().is_empty() || self.archive.is_some() || self.owner.is_some() {
            return Err("invalid private session binding".into());
        }
        self.owner = Some(subject);
        Ok(self)
    }

    pub(crate) fn is_private(&self) -> bool {
        self.owner.is_some()
    }

    pub(crate) fn matches_subject(&self, subject: &str) -> bool {
        self.owner.as_deref() == Some(subject)
    }

    /// Opt into consolidation of authorized, successful tenant-wide turns.
    /// A separate activation decision is required before generated entries can be recalled.
    pub fn with_archive(
        mut self,
        store: lc_memory::layered_file::FileLayeredMemory,
    ) -> Result<Self, String> {
        if self.is_private()
            || self.archive.is_some()
            || store.scope().tenant != self.tenant
            || store.scope().project.is_some()
        {
            return Err("archive must match the tenant-wide session scope".into());
        }
        self.archive = Some(store);
        Ok(self)
    }

    /// Project the first eligible PostgreSQL turn. Supply a run ID for targeted recovery.
    /// A restart may replay an interrupted delivery safely, including a partially completed
    /// session/archive write. Returns the acknowledged ID or None if no work is due.
    #[cfg(feature = "managed-postgres")]
    pub async fn project_postgres_pending(
        &self,
        service: &lc_runtime::managed::postgres::PostgresService,
        principal: &Principal,
        run: Option<&str>,
    ) -> Result<Option<String>, String> {
        self.check_principal(principal)?;
        let target = self.projection_target();
        let Some(turn) = service
            .pending_turn(principal, &target, run)
            .await
            .map_err(|e| e.to_string())?
        else {
            return Ok(None);
        };
        self.deliver(
            &turn.run_id,
            turn.request.clone(),
            &turn.output,
            turn.revision,
            turn.completed_at_ms,
        )
        .await?;
        service
            .acknowledge_turn(principal, &turn)
            .await
            .map_err(|e| e.to_string())?;
        Ok(Some(turn.run_id))
    }

    /// Drain a previously interrupted delivery before processing one PostgreSQL run.
    /// Pending turns belonging to other actors remain available for their authorized worker.
    #[cfg(feature = "managed-postgres")]
    pub async fn process_and_project_postgres(
        &self,
        service: &lc_runtime::managed::postgres::PostgresService,
        principal: &Principal,
    ) -> Result<Option<String>, String> {
        self.check_principal(principal)?;
        if let Some(id) = self
            .project_postgres_pending(service, principal, None)
            .await?
        {
            return Ok(Some(id));
        }
        let Some((id, outcome)) = service.process_one().await.map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        if matches!(outcome, lc_runtime::runs::RunOutcome::Succeeded { .. }) {
            return self
                .project_postgres_pending(service, principal, Some(&id))
                .await;
        }
        // A shared worker can claim another owner's task. Do not expose its ID.
        match service.view(principal, &id).await {
            Ok(_) => Ok(Some(id)),
            Err(lc_runtime::managed::postgres::PostgresError::NotFound) => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Process a single-session worker and project a successful turn after its commit.
    /// On delivery failure, retry project_completed with the returned error's run ID.
    pub async fn process_and_project(
        &self,
        service: &RunService,
        principal: &Principal,
    ) -> Result<Option<String>, String> {
        self.check_principal(principal)?;
        if service
            .projection_target()
            .map_err(|e| e.to_string())?
            .as_deref()
            != Some(self.projection_target().as_str())
        {
            return Err("worker belongs to another session".into());
        }
        let Some(run) = service.process_one().await.map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let view = service
            .managed_view(&run, Some(principal))
            .await
            .map_err(|e| e.to_string())?;
        if view.status == "completed" {
            self.project_completed(service, principal, &run)
                .await
                .map_err(|e| format!("projection pending for {run}: {e}"))?;
        }
        Ok(Some(run))
    }

    pub(crate) fn identity(&self) -> (&str, &str, &str, &str, usize) {
        (
            &self.tenant,
            &self.session_id,
            self.sessions.branch_name(),
            &self.source,
            self.context_bytes,
        )
    }

    pub(crate) async fn transcript(&self, tenant: Option<&str>) -> Result<Option<String>, String> {
        if tenant != Some(self.tenant.as_str()) {
            return Err("managed run is outside the session tenant".into());
        }
        let history = self
            .sessions
            .history(&self.session_id)
            .await
            .map_err(|e| e.to_string())?;
        Ok(render(&history, self.context_bytes))
    }

    /// Add an authorized, successfully finished managed run to the session.
    ///
    /// Projection occurs after the runtime commits completion. It performs no
    /// model invocation and is safe on repeated deliveries. Tools and partial
    /// drafts are not copied. Retain the source run's initiating and completion
    /// events until projection has succeeded.
    pub async fn project_completed(
        &self,
        service: &RunService,
        principal: &Principal,
        run: &str,
    ) -> Result<bool, String> {
        self.check_principal(principal)?;
        if service
            .projection_target()
            .map_err(|e| e.to_string())?
            .as_deref()
            != Some(self.projection_target().as_str())
        {
            return Err("worker belongs to another session".into());
        }
        let ownership = service
            .run_ownership(run)
            .await
            .map_err(|e| e.to_string())?
            .ok_or("the managed session cannot project an ownerless run")?;
        if !ownership.is_owned_by(principal) {
            return Err("run not authorized for the managed session".into());
        }
        let events = service
            .events_as(run, Some(principal))
            .await
            .map_err(|e| e.to_string())?;
        let input = events
            .iter()
            .find_map(|entry| match &entry.event {
                RunEventKind::RunStarted { input, .. } => Some(input.as_str()),
                _ => None,
            })
            .ok_or("run input is missing from the journal")?;
        let terminal = events
            .iter()
            .rev()
            .find(|entry| {
                matches!(
                    &entry.event,
                    RunEventKind::RunFinished { .. }
                        | RunEventKind::RunFailed { .. }
                        | RunEventKind::RunCancelled { .. }
                )
            })
            .ok_or("managed run is not terminal")?;
        let RunEventKind::RunFinished { output, .. } = &terminal.event else {
            return Err("managed session projects only successful runs".into());
        };
        let (revision, controls) = service
            .completed_controls(run, principal)
            .await
            .map_err(|e| e.to_string())?;
        let input = match controls {
            Some(controls) => {
                format!("{input}\nApplied controls for revision {revision}: {controls}")
            }
            None => input.to_string(),
        };
        self.deliver(run, input, output, revision, terminal.at_ms)
            .await
    }

    fn check_principal(&self, principal: &Principal) -> Result<(), String> {
        if principal.tenant_id != self.tenant
            || self
                .owner
                .as_ref()
                .is_some_and(|owner| owner != &principal.subject)
        {
            return Err("managed run is outside the session tenant".into());
        }

        Ok(())
    }

    pub(crate) fn archives_turns(&self) -> bool {
        self.archive.is_some()
    }

    pub(crate) fn projection_target(&self) -> String {
        let binding = serde_json::json!([self.identity(), self.owner, self.archive.is_some()]);
        format!("session:{:x}", Sha256::digest(binding.to_string()))
    }

    async fn deliver(
        &self,
        run: &str,
        input: String,
        output: &str,
        revision: u64,
        completed_at_ms: u64,
    ) -> Result<bool, String> {
        // A terminal run cannot accept further controls. Preserve the original
        // source/run deduplication key so existing projections remain idempotent.
        let identity = serde_json::json!([self.tenant, self.source, run]);
        let receipt = format!("managed:{:x}", Sha256::digest(identity.to_string()));
        let added = self
            .sessions
            .record_confirmed_turn(&self.session_id, &receipt, input.clone(), output.to_owned())
            .await
            .map_err(|e| e.to_string())?;
        if let Some(store) = &self.archive {
            let record = lc_memory::layered::RunRecord {
                run_id: receipt.clone(),
                scope: store.scope().clone(),
                topic: None,
                version: revision.saturating_add(1),
                content: serde_json::json!({"request":input,"answer":output}).to_string(),
                authorized: true,
                updated_at_ms: completed_at_ms,
            };
            store
                .enqueue(receipt, vec![record])
                .await
                .map_err(|e| e.to_string())?;
        }
        Ok(added)
    }
}

// Keep tool activity together with the corresponding turn. All entries are
// passed as low-trust quoted data rather than elevated system instructions.
fn render(history: &[Message], budget: usize) -> Option<String> {
    let mut entries = Vec::new();
    let mut user = None;
    let mut tools = Vec::new();
    for message in history {
        let content = message.content.as_str();
        match message.message_type {
            MessageType::Human => {
                user = Some(content);
                tools.clear();
            }
            MessageType::System if content.starts_with("[context summary] ") => {
                entries.push(serde_json::json!({"summary":content}).to_string());
            }
            MessageType::System if user.is_some() && content.starts_with("[tool ") => {
                tools.push(content)
            }
            MessageType::AI if !content.is_empty() => {
                if let Some(input) = user.take() {
                    let mut turn = serde_json::json!({"user":input,"assistant":content});
                    if !tools.is_empty() {
                        turn["activity"] = serde_json::json!(tools);
                    }
                    entries.push(turn.to_string());
                    tools.clear();
                }
            }
            _ => {}
        }
    }
    let mut kept = Vec::new();
    let mut used = 2usize;
    for entry in entries.into_iter().rev() {
        let next = used
            .saturating_add(usize::from(!kept.is_empty()))
            .saturating_add(entry.len());
        if next <= budget {
            used = next;
            kept.push(entry);
        }
    }
    kept.reverse();
    (!kept.is_empty()).then(|| format!("[{}]", kept.join(",")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn summary_and_tool_activity_survive_an_oversized_turn() {
        let messages = vec![
            Message::system("[context summary] use 1.85"),
            Message::human("first"),
            Message::system("[tool call] inspect"),
            Message::system("[tool result] 1.85"),
            Message::ai("yes"),
            Message::human("oversized"),
            Message::ai("x".repeat(4096)),
        ];
        let rendered = render(&messages, 512).unwrap();
        assert!(
            rendered.contains("use 1.85")
                && rendered.contains("inspect")
                && rendered.contains("tool result")
        );
        assert!(!rendered.contains("oversized"));
        assert!(rendered.len() <= 512);
    }
}
