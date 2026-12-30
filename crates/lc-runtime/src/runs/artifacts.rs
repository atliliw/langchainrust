//! Read-only downloads from a host-configured workspace artifact store.
use super::{request_principal, run_error_response, RunError, RunService};
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use lc_tools::execution_env::{EnvironmentError, WorkspaceArtifactStore};
use std::sync::Arc;

impl RunService {
    /// Enable authenticated downloads of immutable artifacts registered by the host.
    pub fn with_workspace_artifacts(mut self, store: Arc<WorkspaceArtifactStore>) -> Self {
        self.workspace_artifacts = Some(store);
        self
    }
}

pub(super) async fn download(
    State(service): State<Arc<RunService>>,
    Path((run_id, version)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let Some(store) = service.workspace_artifacts.clone() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let principal = match request_principal(&service, &headers) {
        Ok(Some(principal)) => principal,
        Ok(None) => {
            return run_error_response(RunError::Forbidden("authentication required".into()))
        }
        Err(err) => return run_error_response(err),
    };
    if service
        .authorize_run(&run_id, Some(&principal))
        .await
        .is_err()
        || version.len() != 64
        || !version
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    let (_, content) = match tokio::task::spawn_blocking({
        let principal = principal.clone();
        let run_id = run_id.clone();
        move || store.read(&principal, &run_id, &version)
    })
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(EnvironmentError::SessionNotFound(_))) => {
            return StatusCode::NOT_FOUND.into_response()
        }
        _ => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    };
    // Recheck after disk I/O in case the host changed the run owner mid-read.
    if service
        .authorize_run(&run_id, Some(&principal))
        .await
        .is_err()
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    (
        [
            (header::CONTENT_TYPE, "application/octet-stream"),
            (header::CONTENT_DISPOSITION, "attachment"),
            (header::CACHE_CONTROL, "private, no-store"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        content,
    )
        .into_response()
}
