//! Minimal read/act UI for controlled experience (0.36.0).

use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::Html,
    routing::{get, post},
    Json, Router,
};

type UiResult<T> = Result<T, (StatusCode, String)>;

fn bad_request(message: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, message.into())
}

fn internal(error: impl std::fmt::Display) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
}

fn read_error(error: std::io::Error) -> (StatusCode, String) {
    if error.kind() == std::io::ErrorKind::NotFound {
        (StatusCode::NOT_FOUND, error.to_string())
    } else {
        internal(error)
    }
}
use langchainrust::{ExperienceRecord, ExperienceScope, ExperienceStore, FileExperienceStore};
use serde::Deserialize;

#[derive(Clone)]
struct UiState {
    dir: Arc<PathBuf>,
    journal_dir: Option<Arc<PathBuf>>,
    reports_dir: Option<Arc<PathBuf>>,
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
) -> UiResult<Json<Vec<ExperienceRecord>>> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(internal)?;
    let scope = ExperienceScope {
        project: query.project,
        user: query.user,
        ..Default::default()
    };
    let mut records = store.list_all().await.map_err(internal)?;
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
) -> UiResult<Json<ExperienceRecord>> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(internal)?;
    store
        .activate(&request.id, request.version, request.revision)
        .await
        .map(Json)
        .map_err(internal)
}

async fn revoke(
    State(state): State<UiState>,
    Json(request): Json<RevokeRequest>,
) -> UiResult<Json<ExperienceRecord>> {
    let store = FileExperienceStore::new(state.dir.as_ref()).map_err(internal)?;
    store
        .revoke(
            &request.id,
            request.version,
            &request.reason,
            request.revision,
        )
        .await
        .map(Json)
        .map_err(internal)
}

fn safe_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value != ".."
        && value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "-_.".contains(character))
}

fn list_files(dir: &std::path::Path, extension: &str) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|error| error.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(extension) && !name.starts_with('.') {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

async fn runs(State(state): State<UiState>) -> UiResult<Json<Vec<String>>> {
    let Some(dir) = state.journal_dir else {
        return Ok(Json(Vec::new()));
    };
    list_files(dir.as_ref(), ".jsonl")
        .map(Json)
        .map_err(internal)
}

async fn run_events(
    State(state): State<UiState>,
    Path(run_id): Path<String>,
) -> UiResult<Json<serde_json::Value>> {
    if !safe_name(&run_id) {
        return Err(bad_request("invalid run id"));
    }
    let Some(dir) = state.journal_dir else {
        return Err(bad_request("no journal directory configured"));
    };
    let text = std::fs::read_to_string(dir.join(format!("{run_id}.jsonl"))).map_err(read_error)?;
    let events: Vec<serde_json::Value> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(internal)?;
    Ok(Json(serde_json::json!({
        "run_id": run_id,
        "events": events,
    })))
}

async fn reports(State(state): State<UiState>) -> UiResult<Json<Vec<String>>> {
    let Some(dir) = state.reports_dir else {
        return Ok(Json(Vec::new()));
    };
    list_files(dir.as_ref(), ".json")
        .map(Json)
        .map_err(internal)
}

async fn report_detail(
    State(state): State<UiState>,
    Path(name): Path<String>,
) -> UiResult<Json<serde_json::Value>> {
    if !safe_name(&name) {
        return Err(bad_request("invalid report name"));
    }
    let Some(dir) = state.reports_dir else {
        return Err(bad_request("no reports directory configured"));
    };
    let text = std::fs::read_to_string(dir.join(name)).map_err(read_error)?;
    serde_json::from_str(&text).map(Json).map_err(internal)
}

#[cfg(test)]
mod tests {
    use super::safe_name;

    #[test]
    fn rejects_path_traversal_in_run_and_report_names() {
        assert!(!safe_name("../secret"));
        assert!(!safe_name("a/b"));
        assert!(!safe_name(".."));
        assert!(!safe_name(""));
        assert!(safe_name("run-01.jsonl"));
        assert!(safe_name("report_1.json"));
    }
}

/// Starts the minimal UI on `127.0.0.1:port`.
pub async fn run(
    dir: PathBuf,
    journal_dir: Option<PathBuf>,
    reports_dir: Option<PathBuf>,
    port: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let state = UiState {
        dir: Arc::new(dir),
        journal_dir: journal_dir.map(Arc::new),
        reports_dir: reports_dir.map(Arc::new),
    };
    let app = Router::new()
        .route("/", get(root))
        .route("/api/experience", get(list))
        .route("/api/activate", post(activate))
        .route("/api/revoke", post(revoke))
        .route("/api/runs", get(runs))
        .route("/api/runs/{run_id}", get(run_events))
        .route("/api/reports", get(reports))
        .route("/api/reports/{name}", get(report_detail))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("experience UI: http://127.0.0.1:{port}");
    axum::serve(listener, app).await?;
    Ok(())
}
