//! Per-task push-notification configuration (PROTO-02).
//!
//! The A2A protocol lets a client register a webhook URL (plus an optional
//! shared token) for a task so the server can push status/artifact updates
//! instead of the client polling `tasks/get`. This module stores that
//! configuration in memory; actual webhook delivery is out of scope — the
//! HTTP layer (or the embedding application) may read the config through
//! [`A2AServer::get_push_notification_config`] and deliver events itself.
//!
//! Dispatch exposes the four A2A methods:
//! `tasks/pushNotificationConfig/set|get|list|delete`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::*;

/// Push-notification webhook configuration for one task (PROTO-02).
///
/// `url` is the endpoint the server would POST task updates to; `token` is an
/// optional opaque credential the server includes so the receiver can verify
/// the caller. Nothing here triggers delivery — it is configuration only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushNotificationConfig {
    /// Webhook endpoint URL.
    pub url: String,
    /// Optional shared token/credential for the receiver to validate pushes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

impl PushNotificationConfig {
    /// Creates a configuration for `url` with no token.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            token: None,
        }
    }

    /// Attaches a shared token (chainable).
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }
}

impl A2AServer {
    /// Registers (or replaces) the push-notification config for `task_id`.
    ///
    /// This is the in-process entry point; the JSON-RPC method is
    /// `tasks/pushNotificationConfig/set`. No webhook delivery is attempted.
    pub fn set_push_notification_config(
        &self,
        task_id: impl Into<String>,
        config: PushNotificationConfig,
    ) {
        let mut guard = self.push_configs.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(task_id.into(), config);
    }

    /// Returns the config registered for `task_id`, if any.
    pub fn get_push_notification_config(&self, task_id: &str) -> Option<PushNotificationConfig> {
        self.push_configs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(task_id)
            .cloned()
    }

    /// Returns every registered `(task_id, config)` pair, ordered by task id
    /// for deterministic output.
    pub fn list_push_notification_configs(&self) -> Vec<(String, PushNotificationConfig)> {
        let guard = self.push_configs.read().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<(String, PushNotificationConfig)> = guard
            .iter()
            .map(|(id, config)| (id.clone(), config.clone()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Removes the config for `task_id`, returning `true` when one existed.
    pub fn delete_push_notification_config(&self, task_id: &str) -> bool {
        self.push_configs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(task_id)
            .is_some()
    }

    /// Resolves `taskId` from the request params and enforces that the task
    /// exists and belongs to the caller (mirrors `tasks/get` authorization).
    #[allow(clippy::result_large_err)] // A2AResponse is the server's wire type
    async fn push_task_guard(
        &self,
        req_id: u64,
        params: &Value,
        owner: Option<&str>,
    ) -> Result<String, A2AResponse> {
        let task_id = params
            .get("taskId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if task_id.is_empty() {
            return Err(A2AResponse::from_error_data(
                req_id,
                A2AErrorData::invalid_params("Missing taskId parameter"),
            ));
        }
        match self.store.get(&task_id).await {
            Ok(Some(stored)) => {
                if !self.caller_owns(owner, &stored.task) {
                    return Err(forbidden(req_id, "caller does not own this task"));
                }
                Ok(task_id)
            }
            Ok(None) | Err(_) => Err(task_not_found(req_id, &task_id)),
        }
    }

    /// Handle `tasks/pushNotificationConfig/set`.
    ///
    /// Params: `{ "taskId": "...", "pushNotificationConfig": { "url": "...",
    /// "token": "..." } }` (a flat `{taskId, url, token}` body is accepted
    /// too). No webhook delivery is attempted.
    pub(crate) async fn handle_push_config_set(
        &self,
        req: A2ARequest,
        owner: Option<&str>,
    ) -> A2AResponse {
        let params = match req.params.clone() {
            Some(p) => p,
            None => {
                return A2AResponse::from_error_data(
                    req.id,
                    A2AErrorData::invalid_params("Missing params"),
                )
            }
        };
        let task_id = match self.push_task_guard(req.id, &params, owner).await {
            Ok(id) => id,
            Err(resp) => return resp,
        };
        let config_value = params
            .get("pushNotificationConfig")
            .cloned()
            .unwrap_or_else(|| params.clone());
        let config: PushNotificationConfig = match serde_json::from_value(config_value) {
            Ok(c) => c,
            Err(e) => {
                return A2AResponse::from_error_data(
                    req.id,
                    A2AErrorData::invalid_params(format!("Invalid pushNotificationConfig: {e}")),
                )
            }
        };
        if config.url.trim().is_empty() {
            return A2AResponse::from_error_data(
                req.id,
                A2AErrorData::invalid_params("pushNotificationConfig.url must not be empty"),
            );
        }
        self.set_push_notification_config(task_id.clone(), config.clone());
        A2AResponse::ok(
            req.id,
            json!({ "taskId": task_id, "pushNotificationConfig": config }),
        )
    }

    /// Handle `tasks/pushNotificationConfig/get`.
    pub(crate) async fn handle_push_config_get(
        &self,
        req: A2ARequest,
        owner: Option<&str>,
    ) -> A2AResponse {
        let params = match req.params.clone() {
            Some(p) => p,
            None => {
                return A2AResponse::from_error_data(
                    req.id,
                    A2AErrorData::invalid_params("Missing params"),
                )
            }
        };
        let task_id = match self.push_task_guard(req.id, &params, owner).await {
            Ok(id) => id,
            Err(resp) => return resp,
        };
        match self.get_push_notification_config(&task_id) {
            Some(config) => A2AResponse::ok(
                req.id,
                json!({ "taskId": task_id, "pushNotificationConfig": config }),
            ),
            None => A2AResponse::from_error_data(
                req.id,
                A2AErrorData::new(
                    -32000,
                    format!("No push notification config for task {task_id}"),
                ),
            ),
        }
    }

    /// Handle `tasks/pushNotificationConfig/list`.
    ///
    /// With a `taskId` param, returns that task's config (0 or 1 entry);
    /// without one, returns every config the caller may see.
    pub(crate) async fn handle_push_config_list(
        &self,
        req: A2ARequest,
        owner: Option<&str>,
    ) -> A2AResponse {
        let params = req.params.clone().unwrap_or(Value::Null);
        let mut configs = Vec::new();
        if params.get("taskId").and_then(Value::as_str).is_some() {
            match self.push_task_guard(req.id, &params, owner).await {
                Ok(id) => {
                    if let Some(config) = self.get_push_notification_config(&id) {
                        configs.push(json!({ "taskId": id, "pushNotificationConfig": config }));
                    }
                }
                Err(resp) => return resp,
            }
        } else {
            for (task_id, config) in self.list_push_notification_configs() {
                // Per-task ownership, as with `tasks/list`: an evicted task is
                // hidden rather than leaked.
                match self.store.get(&task_id).await {
                    Ok(Some(stored)) if self.caller_owns(owner, &stored.task) => {
                        configs
                            .push(json!({ "taskId": task_id, "pushNotificationConfig": config }));
                    }
                    _ => continue,
                }
            }
        }
        A2AResponse::ok(req.id, json!({ "configs": configs }))
    }

    /// Handle `tasks/pushNotificationConfig/delete`.
    pub(crate) async fn handle_push_config_delete(
        &self,
        req: A2ARequest,
        owner: Option<&str>,
    ) -> A2AResponse {
        let params = match req.params.clone() {
            Some(p) => p,
            None => {
                return A2AResponse::from_error_data(
                    req.id,
                    A2AErrorData::invalid_params("Missing params"),
                )
            }
        };
        let task_id = match self.push_task_guard(req.id, &params, owner).await {
            Ok(id) => id,
            Err(resp) => return resp,
        };
        let deleted = self.delete_push_notification_config(&task_id);
        A2AResponse::ok(req.id, json!({ "taskId": task_id, "deleted": deleted }))
    }
}
