//! Minimal read/act UI for controlled experience (0.36.0).

use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{Query, State},
    response::Html,
    routing::{get, post},
    Json, Router,
};
use langchainrust::{ExperienceRecord, ExperienceScope, ExperienceStore, FileExperienceStore};
use serde::Deserialize;

#[derive(Clone)]
struct UiState {
    dir: Arc<PathBuf>,
}

#[derive(Deserialize)]
struct ScopeQuery {
    project: Option<String>,
    user: Option<String>,
}

#[derive(Deserialize)]
struct ActivateRequest {
    id: String,
    version: u64,
    revision: u64,
}

#[derive(Deserialize)]
struct RevokeRequest {
    id: String,
    version: u64,
    revision: u64,
    reason: String,
}

async fn root() -> Html<&'static str> {
    Html(include_str!("ui.html"))
}

async fn list(
    State(state): State<UiState>,
    Query(query): Query<ScopeQuery>,
) -> Result<Json<Vec<ExperienceRecord>>, String> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(|error| error.to_string())?;
    let scope = ExperienceScope {
        project: query.project,
        user: query.user,
        ..Default::default()
    };
    let mut records = store.list_all().await.map_err(|error| error.to_string())?;
    records.retain(|record| {
        scope
            .project
            .as_ref()
            .is_none_or(|project| record.scope.project.as_ref() == Some(project))
            && scope
                .user
                .as_ref()
                .is_none_or(|user| record.scope.user.as_ref() == Some(user))
    });
    Ok(Json(records))
}

async fn activate(
    State(state): State<UiState>,
    Json(request): Json<ActivateRequest>,
) -> Result<Json<ExperienceRecord>, String> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(|error| error.to_string())?;
    store
        .activate(&request.id, request.version, request.revision)
        .await
        .map(Json)
        .map_err(|error| error.to_string())
}

async fn revoke(
    State(state): State<UiState>,
    Json(request): Json<RevokeRequest>,
) -> Result<Json<ExperienceRecord>, String> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(|error| error.to_string())?;
    store
        .revoke(
            &request.id,
            request.version,
            &request.reason,
            request.revision,
        )
        .await
        .map(Json)
        .map_err(|error| error.to_string())
}

/// Starts the minimal UI on `127.0.0.1:port`.
pub async fn run(dir: PathBuf, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let state = UiState { dir: Arc::new(dir) };
    let app = Router::new()
        .route("/", get(root))
        .route("/api/experience", get(list))
        .route("/api/activate", post(activate))
        .route("/api/revoke", post(revoke))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("experience UI: http://127.0.0.1:{port}");
    axum::serve(listener, app).await?;
    Ok(())
}
