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
            context_bytes,
        })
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
        if principal.tenant_id != self.tenant {
            return Err("managed run is outside the session tenant".into());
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
        let identity = serde_json::json!([self.tenant, self.source, run]);
        let receipt = format!("managed:{:x}", Sha256::digest(identity.to_string()));
        self.sessions
            .record_confirmed_turn(&self.session_id, &receipt, input.into(), output.clone())
            .await
            .map_err(|e| e.to_string())
    }
}

// Only serialize complete recent text turns. The runtime receives this as
// quoted reference data, separate from the actual request and its tool inputs.
fn render(history: &[Message], budget: usize) -> Option<String> {
    let mut pairs = Vec::new();
    let mut user = None;
    for message in history {
        match message.message_type {
            MessageType::Human => user = Some(message.content.as_str()),
            MessageType::AI if !message.content.is_empty() => {
                if let Some(input) = user.take() {
                    pairs.push((input, message.content.as_str()));
                }
            }
            _ => {}
        }
    }
    let mut result = Vec::new();
    let mut bytes = 2;
    for (user, assistant) in pairs.into_iter().rev() {
        let entry = serde_json::json!({"user":user,"assistant":assistant}).to_string();
        let next = bytes + usize::from(!result.is_empty()) + entry.len();
        if next > budget {
            break;
        }
        bytes = next;
        result.push(entry);
    }
    if result.is_empty() {
        return None;
    }
    result.reverse();
    Some(format!("[{}]", result.join(",")))
}
